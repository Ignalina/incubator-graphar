//! The run: the reader core fills the slots, the workers empty them.

mod ask;
mod files;
mod reading;

use std::{
    sync::{
        Arc, Mutex, MutexGuard,
        atomic::{AtomicUsize, Ordering::Relaxed},
    },
    time::Instant,
};

use arrow_array::RecordBatch;
use bytes::Bytes;
use gatling::{
    chunk_revolver::{ChunkRevolver, PackedSlice},
    gatling_forkjoin::default_workers,
    gatling_map::Pool,
    rotary::{self, Failed, Notes, Rotary, Turn},
};

use super::{
    Error, Request, Result,
    buffer::{Pages, Spare},
    column::{Output, Place, Table},
    decode::{self, Counted, Kept},
    plan::{Cut, Plan},
    source::FileSource,
};
use reading::{Reading, Worker};

/// The reads in flight when the caller does not say it. With one, 8 workers stand 40 % of the
/// time on a cold cache; more than 4 gain less than 3 % on a local NVMe disk.
const READS: usize = 4;

/// Slots a worker, beside those of the threads and requests that read or write: the one it works
/// on, and the next.
pub(super) const SLOTS: usize = 2;

/// Slots a worker where files are read and not asked for. The reading seats have theirs, so the
/// next part lies ready with one. A new slot costs page faults: with 10 slots and not 16 (6
/// workers, 4 reads) a new engine took 0.98 of the time, and files that are not in the page cache
/// were not slower.
const SLOTS_READ: usize = 1;

/// A place that is asked gets slots of at least this size when a file is cut, so that
/// neighbouring parts of the file come with one request.
const TOGETHER: usize = 4 << 20;

/// The bytes of slots that stay with an engine when the caller does not say it.
const KEEP: usize = 256 << 20;

/// The settings of an engine.
///
/// ```
/// # use parquetrotaryengine::Options;
/// let options = Options::default().workers(8).reads(4);
/// ```
#[derive(Debug, Clone, Default)]
#[non_exhaustive]
pub struct Options {
    /// The workers; 0 is one for each core.
    pub workers: usize,
    /// The reads in flight at the same time; 0 is 4. In a write: the seats that write whole
    /// files at the same time.
    pub reads: usize,
    /// The memory pages of the outputs. As it stands a large buffer asks for 2 MiB pages while
    /// the host has them free ([`Pages::WhenFree`]).
    pub pages: Pages,
    /// The most encoded bytes that a write holds in memory for the seats that write; with more, a
    /// worker takes no new piece. `None` is 90 % of the memory that is free when the write
    /// starts, and it is never more than that.
    pub hold_at_most: Option<usize>,
    /// The most bytes of slots that stay with the engine after a read or a write, for the next one
    /// (with more, all are given back), and beside them the most bytes of tables that are dropped,
    /// for the next output (with more, the oldest are given back). `None` is 256 MiB of each.
    pub keep: Option<usize>,
    /// Have each seat read the kernel's clocks of its thread at its start and its end
    /// (`/proc/thread-self/schedstat`, Linux): [`Stats::worker_cpu`] and the fields after it.
    /// Two small reads a seat and run.
    pub thread_clocks: bool,
}

impl Options {
    /// The workers; 0 is one for each core.
    pub fn workers(mut self, workers: usize) -> Self {
        self.workers = workers;
        self
    }

    /// The reads in flight at the same time; 0 is 4.
    pub fn reads(mut self, reads: usize) -> Self {
        self.reads = reads;
        self
    }

    /// The memory pages of the outputs.
    pub fn pages(mut self, pages: Pages) -> Self {
        self.pages = pages;
        self
    }

    /// The most encoded bytes that a write holds in memory.
    pub fn hold_at_most(mut self, bytes: usize) -> Self {
        self.hold_at_most = Some(bytes);
        self
    }

    /// The most bytes of slots, and beside them of dropped tables, that stay with the engine for
    /// its next run.
    pub fn keep(mut self, bytes: usize) -> Self {
        self.keep = Some(bytes);
        self
    }

    /// Whether each seat reads the kernel's clocks of its thread.
    pub fn thread_clocks(mut self, on: bool) -> Self {
        self.thread_clocks = on;
        self
    }
}

/// What a run did, in nanoseconds and counts.
#[derive(Debug, Clone, Default)]
#[non_exhaustive]
pub struct Stats {
    pub parts: u64,
    pub slots: u64,
    pub slot_bytes: u64,
    /// The slots that were made for this run. 0: it used those of a run before.
    pub new_slots: u64,
    /// The pieces of memory that the output of this run had to map anew. 0: they are all of tables
    /// that were dropped, or the output was used before. The marks of rows without a value are
    /// always new and not counted.
    pub new_mappings: u64,
    /// The time the reads took, all of them added up.
    pub reading: u64,
    /// The reads: a request each, where the place is asked.
    pub reads: u64,
    /// The time the reader core waited for a free slot.
    pub no_slot: u64,
    /// The time the workers decoded, all of them added up.
    pub decoding: u64,
    /// When the last part was read.
    pub read_done: u64,
    /// The time before the seats started: the slots, and the output cut into the parts' ranges.
    pub setup: u64,
    /// The time of the seats, from the start of the first to the end of the last.
    pub run: u64,
    /// When the first part reached a worker, since the seats started.
    pub first_part: u64,
    /// The time the workers waited for a part that then came, all of them added up.
    pub starved: u64,
    /// The time the workers had nothing left to do before the last one ended, added up.
    pub idle: u64,
    /// From the first worker with nothing left to the end of the last one.
    pub tail: u64,
    /// The decoding time of the worker that decoded least, and of the one that decoded most.
    pub busy_min: u64,
    pub busy_max: u64,
    /// The shortest, the median and the longest decoding time of a part.
    pub part_min: u64,
    pub part_median: u64,
    pub part_max: u64,
    /// The thread clocks of the workers, added up: time on a core, and time waiting for one.
    /// 0 unless [`Options::thread_clocks`] asked for them.
    pub worker_cpu: u64,
    pub worker_queued: u64,
    /// The same of the reading seats.
    pub reader_cpu: u64,
    pub reader_queued: u64,
    /// The counts. They do not depend on the load of the machine, as the times do.
    ///
    /// The times a reading seat asked for a slot and found none free.
    pub no_slot_times: u64,
    /// The times a reading seat handed parts to the workers, the parts of the first time, and
    /// the most parts of one time. The first time is one part: no worker has anything then.
    /// Where the place is asked, each time is the parts of one answer.
    pub packs: u64,
    pub first_pack: u64,
    pub pack_most: u64,
    /// The parts that lay read in a slot while another part was read into it.
    pub lay: u64,
    /// The times a worker asked for a part and found none while parts were not yet handed
    /// over, and how many of these times it had decoded a part before: at its first ask
    /// nothing can be read yet.
    pub found_none: u64,
    pub stood: u64,
    /// How many of the times in `stood` a part lay read in a slot that was not handed over
    /// yet: the part was in memory, and the worker stood all the same.
    pub stood_beside: u64,
    /// The times the workers asked for a part, the parts that lay ready for them at these
    /// times, added up, and the most parts that lay ready at one time: how far the reading
    /// was ahead.
    pub asks: u64,
    pub ahead: u64,
    pub ahead_most: u64,
    /// The fewest, the median and the most over the workers: the parts one decoded, the
    /// weight the plan gave them, and the bytes it put into the output.
    pub worker_parts: (u64, u64, u64),
    pub worker_weight: (u64, u64, u64),
    pub worker_decoded: (u64, u64, u64),
    /// The same of the time on a core, when the thread clocks are asked for.
    pub worker_cpus: (u64, u64, u64),
    /// The footers the workers parsed; those of the plan are [`Plan::footers`].
    pub footers: u64,
    /// The bytes the seats read into slots, and the bytes of the wanted columns among them,
    /// as the footers say.
    pub read_bytes: u64,
    pub needed: u64,
    /// The bytes the workers put into the output, and those of them that lay in a buffer of
    /// the decoder first and were copied.
    pub decoded: u64,
    pub copied: u64,
    /// The bytes of byte arrays that were moved after the run, to close the gaps that deleted rows
    /// left between them. 0 without rows to skip.
    pub moved: u64,
}

/// The end of a run on the threads of an engine.
pub(super) fn ended<E: From<Error>>(
    ran: std::result::Result<(), Failed<E>>,
) -> std::result::Result<(), E> {
    ran.map_err(|failed| match failed {
        Failed::Busy => Error::Busy.into(),
        Failed::Error(e) => e,
    })
}

pub(super) fn since(start: Instant) -> u64 {
    start.elapsed().as_nanos() as u64
}

/// Whether a reading seat hands its slot over now, with the parts it has read so far: when
/// fewer parts are ready than there are workers, so that a worker could stand while a part
/// that is read waits in the slot for the parts read after it. With enough parts ready the
/// seat goes on filling the slot, and a slot serves many small parts.
pub(super) fn hand_over(ready: usize, workers: usize) -> bool {
    ready < workers
}

/// A slice of a slot as the owner of a `Bytes`: the slot goes back when the last is dropped.
pub(super) struct Held(pub PackedSlice);

impl AsRef<[u8]> for Held {
    fn as_ref(&self) -> &[u8] {
        self.0.as_slice()
    }
}

/// The engine: its threads, its slots and the buffers of its workers live as long as it does.
pub struct ParquetRotaryEngine {
    /// The seats beside the workers: they read in a read run, and write in a write.
    pub(super) reads: usize,
    pub(super) pool: Arc<Pool>,
    /// The buffers of each worker.
    kept: Vec<Mutex<Kept>>,
    pub(super) slots: Option<ChunkRevolver>,
    pub(super) slot_size: usize,
    /// The slots that were made since the last run ended.
    made: usize,
    /// The most bytes of slots that stay between two runs.
    keep: usize,
    /// The most workers of a run.
    most: usize,
    /// What the seats of the last run did.
    pub(super) notes: Notes,
    /// The most encoded bytes a write may hold in memory, when the caller has said it.
    hold: Option<usize>,
    /// The memory pages of the outputs.
    pages: Pages,
    /// The memory of tables that are gone, for the next output.
    pub(super) spare: Arc<Spare>,
    /// How many of the slots a sink has now, see [`Lent`].
    pub(super) lent: Arc<AtomicUsize>,
}

/// A slot that a sink has. A store may keep the bytes for ever (one in memory does), and then
/// the slot does not come back: the engine counts what it lends, and keeps slots for itself.
pub(super) struct Lent {
    slot: Held,
    all: Arc<AtomicUsize>,
}

impl Lent {
    pub fn new(slot: PackedSlice, all: &Arc<AtomicUsize>) -> Self {
        all.fetch_add(1, Relaxed);
        let (slot, all) = (Held(slot), all.clone());
        Self { slot, all }
    }
}

impl AsRef<[u8]> for Lent {
    fn as_ref(&self) -> &[u8] {
        self.slot.as_ref()
    }
}

impl Drop for Lent {
    fn drop(&mut self) {
        self.all.fetch_sub(1, Relaxed);
    }
}

pub(super) fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    // the buffers in it are cleared before they are used
    mutex.lock().unwrap_or_else(|p| p.into_inner())
}

impl ParquetRotaryEngine {
    /// An engine with its threads, which stand between its runs.
    pub fn new(options: Options) -> Self {
        let workers = match options.workers {
            0 => default_workers(),
            n => n,
        };
        let reads = match options.reads {
            0 => READS,
            n => n,
        };
        Self {
            reads,
            pool: Arc::new(Pool::new(workers + reads)),
            kept: (0..workers).map(|_| Mutex::default()).collect(),
            slots: None,
            slot_size: 0,
            made: 0,
            keep: options.keep.unwrap_or(KEEP),
            most: usize::MAX,
            notes: Notes::default().thread_clocks(options.thread_clocks),
            hold: options.hold_at_most,
            pages: options.pages,
            lent: Arc::default(),
            spare: Arc::new(Spare::new(options.keep.unwrap_or(KEEP))),
        }
    }

    /// The threads of the engine, for other work of the same program: `workers + reads` of them.
    ///
    /// A read or a write needs all of them at the same time. One that finds other work on them
    /// does nothing and returns [`Error::Busy`]. A plan can be made beside other work.
    pub fn pool(&self) -> Arc<Pool> {
        self.pool.clone()
    }

    /// The next reads and writes use at most `workers` of the workers, at least one, and slots for
    /// so many. `None` is all of them. The seats that read files, or write whole ones, stay beside
    /// them ([`Options::reads`]).
    pub fn at_most(&mut self, workers: Option<usize>) -> &mut Self {
        self.most = workers.map_or(usize::MAX, |n| n.max(1));
        self
    }

    /// The workers of the next run: those of the [`Options`], or fewer after
    /// [`at_most`](Self::at_most).
    pub fn workers(&self) -> usize {
        self.kept.len().min(self.most)
    }

    /// The slots a run made; those that are more than the engine keeps are given back.
    pub(super) fn end_run(&mut self) -> usize {
        let here = self.slots.as_ref().map_or(0, ChunkRevolver::num_slots);
        if here.saturating_mul(self.slot_size) > self.keep {
            self.slots = None;
            self.lent = Arc::default();
        }
        std::mem::take(&mut self.made)
    }

    /// The plan of `requests`. The footers it needs are read on the threads of this engine,
    /// which stand between its runs: no thread is started for a plan.
    pub fn plan<S: FileSource>(&self, source: &S, requests: &[Request]) -> Result<Plan> {
        Plan::new(source, requests, &self.pool)
    }

    /// The buffers for a run of `plan`, in the pages the [`Options`] say. They are those of tables
    /// that were read by this engine and dropped, where these have the size.
    pub fn output(&self, plan: &Plan) -> Result<Output> {
        Output::new(plan, self.pages, Some(&self.spare))
    }

    /// The columns of each request, whole and in the order of its files.
    pub fn read<S: FileSource>(&mut self, source: &S, requests: &[Request]) -> Result<Vec<Table>> {
        let plan = self.plan(source, requests)?;
        let mut output = self.output(&plan)?;
        self.run(source, &plan, &mut output)?;
        Ok(output.into_tables())
    }

    /// Each request as Arrow record batches, one for each of its files in their order: a
    /// [`plan`](Self::plan), its [`arrow_schema`](Plan::arrow_schema), a [`run`](Self::run) and
    /// [`Table::into_batches`]. A column that gives no Arrow array is told before a part is read.
    pub fn read_batches<S: FileSource>(
        &mut self,
        source: &S,
        requests: &[Request],
    ) -> Result<Vec<Vec<RecordBatch>>> {
        let plan = self.plan(source, requests)?;
        for request in 0..requests.len() {
            plan.arrow_schema(request)?;
        }
        let mut output = self.output(&plan)?;
        self.run(source, &plan, &mut output)?;
        let tables = output.into_tables().into_iter();
        tables.map(|t| t.into_batches(&self.pool)).collect()
    }

    /// The slots of a run: `size` bytes for its largest part, and `count` of them, but no more
    /// than it has `parts` and than fit in 90 % of the memory that is free. With fewer than `least`
    /// it could not go on. They are kept for the next run.
    pub(super) fn slots(
        &mut self,
        size: usize,
        parts: usize,
        count: usize,
        least: usize,
    ) -> Result<()> {
        let size = size.max(1);
        let mut count = count.min(parts.max(1));
        let here = self.slots.as_ref().map_or(0, ChunkRevolver::num_slots);
        // no run is under way: what is still lent is kept
        let kept = self.lent.load(Relaxed);
        if self.slot_size >= size && here >= count && kept <= here / 2 {
            return Ok(());
        }
        self.slots = None;
        self.lent = Arc::default();
        if let Some(free) = free_memory() {
            let most = free / 10 * 9 / size;
            if most < least {
                return Err(Error::Memory(format!("a slot of {size} bytes")));
            }
            count = count.min(most);
        }
        self.slots = Some(ChunkRevolver::with_coalescing(count, size, size));
        self.slot_size = size;
        self.made = count;
        Ok(())
    }

    /// The encoded bytes a write may hold in memory for the core that writes. The memory rule:
    /// 90 % of the memory that is free now, so that a worker stands only when the disk is
    /// slower than all cores together for that long. Where the free memory is not known it is
    /// `size` for each slot a run would have. Never more than the caller has said
    /// ([`Options::hold_at_most`]).
    pub(super) fn may_hold(&self, size: usize, parts: usize) -> usize {
        let count = (self.workers() * SLOTS + 1).min(parts.max(1));
        let slots = count.saturating_mul(size.max(1));
        let most = free_memory().map_or(slots, |free| free / 10 * 9);
        self.hold.map_or(most, |hold| hold.min(most))
    }

    /// Read every part of `plan` from `source` into `output`, which was made for this plan.
    ///
    /// An output that is used again costs no page faults: 82 ms in place of 135 ms for 120
    /// million values on 8 cores.
    pub fn run<S: FileSource>(
        &mut self,
        source: &S,
        plan: &Plan,
        output: &mut Output,
    ) -> Result<Stats> {
        let stats = self.run_into(source, plan, output);
        let new_slots = self.end_run() as u64;
        let loose = self.kept.iter_mut().flat_map(|kept| {
            let kept = kept.get_mut().unwrap_or_else(|p| p.into_inner());
            std::mem::take(&mut kept.loose)
        });
        let loose = loose.collect();
        let stats = stats?;
        let moved = output.close(loose, Some(&self.pool))?;
        output.settle();
        Ok(Stats {
            new_slots,
            new_mappings: std::mem::take(&mut output.mapped),
            moved,
            ..stats
        })
    }

    fn run_into<S: FileSource>(
        &mut self,
        source: &S,
        plan: &Plan,
        output: &mut Output,
    ) -> Result<Stats> {
        let called = Instant::now();
        let reads = self.begin(source, plan, 1)?;
        let workers = self.workers();
        let places = output.cut(plan)?.into_iter().map(Mutex::new).collect();
        let slots = (self.slots.as_ref(), self.slot_size);
        let kept = &self.kept[..workers];
        let reading = Reading::new((source, plan), slots, kept, reads, plan.parts.len())?;
        let run = Run { reading, places };
        let setup = since(called);
        let ran = rotary::run(&run, &self.pool, reads, workers, &mut self.notes);
        let took = run.reading.turn.since();
        ended(ran)?;
        Ok(run.reading.stats(&self.notes, (setup, took)))
    }

    /// The slots for a read of `plan`, of which a worker takes `each` parts at a time, and the buffers
    /// of the workers, without what they counted. Returns the seats that read.
    fn begin<S: FileSource>(&mut self, source: &S, plan: &Plan, each: usize) -> Result<usize> {
        let (mut size, mut reads) = (plan.largest(), self.reads);
        let mut count = self.workers() * SLOTS_READ * each + reads;
        if source.requests() > 0 {
            let whole = plan.parts.iter().all(|p| p.cut == Cut::WholeFile);
            size = if whole { size } else { size.max(TOGETHER) };
            count = self.workers() * SLOTS * each + source.requests();
            // one thread is enough to ask: it does not wait for the answers one by one
            reads = 1;
        }
        self.slots(size, plan.parts.len(), count, each)?;
        let workers = self.workers();
        for kept in &mut self.kept[..workers] {
            let kept = kept.get_mut().unwrap_or_else(|p| p.into_inner());
            kept.loose.clear();
            kept.counted = Counted::default();
        }
        Ok(reads)
    }
}

/// The memory that can be taken without swapping.
pub(super) fn free_memory() -> Option<usize> {
    let all = std::fs::read_to_string("/proc/meminfo").ok()?;
    let line = all.lines().find_map(|l| l.strip_prefix("MemAvailable:"))?;
    let kib: usize = line.trim().strip_suffix("kB")?.trim().parse().ok()?;
    kib.checked_mul(1024)
}

/// A read into one output. The first seats are the reader core, each with one read in flight, and the
/// workers decode. A unit is a part of the plan; it goes to the worker that asks first.
struct Run<'a, S: FileSource> {
    reading: Reading<'a, S, Error, (usize, PackedSlice)>,
    /// The places of each part in the output, until its worker takes them.
    places: Vec<Mutex<Vec<Place<'a>>>>,
}

impl<'a, S: FileSource> Rotary for Run<'a, S> {
    type Unit = (usize, PackedSlice);
    type Worker = Worker<'a>;
    type Error = Error;

    fn turn(&self) -> &Turn<Error> {
        &self.reading.turn
    }

    fn beside(&self, seat: usize) {
        let unit = |part, slice| Some((part, slice));
        self.reading.read(self, seat, unit);
    }

    fn sit(&self, worker: usize) -> Worker<'a> {
        self.reading.sit(worker)
    }

    fn next(&self, worker: &mut Worker<'a>) -> Option<Self::Unit> {
        self.reading.next(worker)
    }

    fn work(&self, worker: &mut Worker<'a>, (number, slice): Self::Unit) -> Result<u64> {
        let (plan, kept) = (self.reading.plan, &mut *worker.kept);
        let before = kept.counted.decoded;
        let places = std::mem::take(&mut *lock(&self.places[number]));
        let bytes = Bytes::from_owner(Held(slice));
        decode::part(plan, &plan.parts[number], bytes, places, kept)?;
        Ok(kept.counted.decoded - before)
    }

    fn rise(&self, worker: Worker<'a>) {
        self.reading.rise(worker);
    }

    fn weight(&self, (part, _): &Self::Unit) -> u64 {
        let plan = self.reading.plan;
        plan.weight(&plan.parts[*part]) as u64
    }
}
