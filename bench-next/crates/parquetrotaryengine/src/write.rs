//! Tables to Parquet files: workers that only encode, and seats that only write.

use std::{
    collections::{HashMap, VecDeque},
    ops::Range,
    sync::{
        Arc, Condvar, Mutex,
        atomic::{AtomicU64, AtomicUsize, Ordering::Relaxed},
        mpsc::{Receiver, Sender, channel},
    },
    time::Instant,
};

use arrow_array::{Array, ArrayRef, RecordBatch, UInt64Array};
use arrow_schema::{ArrowError, SchemaRef};
use bytes::Bytes;
use gatling::{
    chunk_revolver::{ChunkRevolver, PackedSlice},
    rotary::{self, Rotary, Seat, Turn},
};
use parquet::arrow::{
    ArrowWriter,
    arrow_writer::{ArrowColumnChunk, ArrowWriterOptions},
};

use super::{
    Error, ParquetRotaryEngine, Result, SMALL,
    encode::{self, Encoded, Split},
    plan::FLOOR,
    run::{Lent, SLOTS, ended, lock, since},
    sink::FileSink,
};

/// The rows of a file that is written. A worker asks for those it encodes, so they can be made
/// then.
pub trait Rows: Sync {
    fn schema(&self) -> SchemaRef;

    /// The number of rows.
    fn len(&self) -> usize;

    fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// The rows `rows` of the column `column`.
    fn column(
        &self,
        column: usize,
        rows: Range<usize>,
    ) -> std::result::Result<ArrayRef, ArrowError>;

    /// About how many bytes the values of a row of this column take.
    fn width(&self, column: usize) -> usize;

    /// `false` when no value of this column is missing.
    fn has_nulls(&self, _column: usize) -> bool {
        true
    }
}

/// The bytes a row of `array` takes, rounded up: a [`Rows::width`] for columns that are at hand.
pub fn width(array: &dyn Array) -> usize {
    let data = array.data_type();
    let bytes = || array.to_data().get_slice_memory_size().ok();
    let rows = array.len().max(1);
    let fixed = data.primitive_width();
    fixed
        .unwrap_or_else(|| bytes().unwrap_or(0).div_ceil(rows))
        .max(1)
}

impl Rows for RecordBatch {
    fn schema(&self) -> SchemaRef {
        RecordBatch::schema(self)
    }

    fn len(&self) -> usize {
        self.num_rows()
    }

    fn column(
        &self,
        column: usize,
        rows: Range<usize>,
    ) -> std::result::Result<ArrayRef, ArrowError> {
        Ok(self.columns()[column].slice(rows.start, rows.len()))
    }

    fn width(&self, column: usize) -> usize {
        width(&self.columns()[column])
    }

    fn has_nulls(&self, column: usize) -> bool {
        self.columns()[column].null_count() > 0
    }
}

/// Rows that are lent.
impl<R: Rows + ?Sized> Rows for &R {
    fn schema(&self) -> SchemaRef {
        (**self).schema()
    }

    fn len(&self) -> usize {
        (**self).len()
    }

    fn is_empty(&self) -> bool {
        (**self).is_empty()
    }

    fn column(
        &self,
        column: usize,
        rows: Range<usize>,
    ) -> std::result::Result<ArrayRef, ArrowError> {
        (**self).column(column, rows)
    }

    fn width(&self, column: usize) -> usize {
        (**self).width(column)
    }

    fn has_nulls(&self, column: usize) -> bool {
        (**self).has_nulls(column)
    }
}

/// The rows of a table at these places, in this order.
#[non_exhaustive]
pub struct Picked {
    pub table: RecordBatch,
    pub places: UInt64Array,
}

impl Picked {
    /// The rows `places` of `table`.
    pub fn new(table: RecordBatch, places: UInt64Array) -> Self {
        Self { table, places }
    }
}

impl Rows for Picked {
    fn schema(&self) -> SchemaRef {
        self.table.schema()
    }

    fn len(&self) -> usize {
        self.places.len()
    }

    fn column(
        &self,
        column: usize,
        rows: Range<usize>,
    ) -> std::result::Result<ArrayRef, ArrowError> {
        let places = self.places.slice(rows.start, rows.len());
        arrow_select::take::take(&self.table.columns()[column], &places, None)
    }

    fn width(&self, column: usize) -> usize {
        width(&self.table.columns()[column])
    }

    fn has_nulls(&self, column: usize) -> bool {
        self.table.columns()[column].null_count() > 0
    }
}

/// A file to write.
#[non_exhaustive]
pub struct NewFile<'a> {
    /// Its path, as a [`FileSink`] makes it.
    pub path: String,
    pub rows: &'a dyn Rows,
    pub options: ArrowWriterOptions,
}

impl<'a> NewFile<'a> {
    /// The file `path` with these rows.
    pub fn new(path: impl Into<String>, rows: &'a dyn Rows, options: ArrowWriterOptions) -> Self {
        let path = path.into();
        Self {
            path,
            rows,
            options,
        }
    }
}

/// What a run that wrote files did, in nanoseconds and counts.
#[derive(Debug, Clone, Default)]
#[non_exhaustive]
pub struct Written {
    pub files: u64,
    pub parts: u64,
    /// The seats that write: one for the files that are cut, and the whole files are written
    /// by all of them.
    pub writers: u64,
    pub slots: u64,
    pub slot_bytes: u64,
    /// The slots that were made for this run. 0: it used those of a run before.
    pub new_slots: u64,
    /// The time of the whole run.
    pub run: u64,
    /// The time the workers encoded, all of them added up.
    pub encoding: u64,
    /// The time the workers stood because of the writing side, all of them added up: more
    /// encoded bytes than the run may hold were on the heap, and some waited to be written.
    pub no_slot: u64,
    /// The time the seats that write were at it, all of them added up.
    pub writing: u64,
    /// The time they had nothing to write.
    pub waiting: u64,
    /// The time the run waited at its end, when all seats had ended, for the files to be at
    /// their place.
    pub finishing: u64,
    /// The bytes of whole files that found no room in a slot, or no slot.
    pub beside: u64,
    /// The most encoded bytes on the heap at one time: those that waited to be written, and
    /// those the sink had taken and not let go. And how many the run may hold before a worker
    /// stands.
    pub held_most: u64,
    pub may_hold: u64,
    /// The time before the seats started: how each file is cut, and the slots.
    pub setup: u64,
    /// The time the workers had nothing left to do before the last one ended, added up.
    pub idle: u64,
    /// From the first worker with nothing left to the end of the last one.
    pub tail: u64,
    /// The time the core that writes still needed after the last worker had ended.
    pub written_after: u64,
    /// The encoding time of the worker that encoded least, and of the one that encoded most.
    pub busy_min: u64,
    pub busy_max: u64,
    /// The shortest, the median and the longest encoding time of a part.
    pub part_min: u64,
    pub part_median: u64,
    pub part_max: u64,
    /// The thread clocks of the workers, added up: time on a core, and time waiting for one.
    /// 0 unless [`Options::thread_clocks`](super::Options::thread_clocks) asked for them.
    pub worker_cpu: u64,
    pub worker_queued: u64,
    /// The same of the seats that write.
    pub writer_cpu: u64,
    pub writer_queued: u64,
    /// The counts. They do not depend on the load of the machine, as the times do.
    ///
    /// The times a worker stood before it took a piece, because more encoded bytes were on the
    /// heap than the run may hold, and some waited to be written. No worker stands for a slot.
    pub blocked: u64,
    /// The whole files that found no free slot and were encoded on the heap.
    pub no_slot_files: u64,
    /// The most pieces that lay encoded and waited for an earlier piece of their file.
    pub early_most: u64,
    /// The bytes that were encoded, and those of them that the workers copied into a slot.
    pub encoded: u64,
    pub copied: u64,
    /// The bytes that were copied out of a slot for the sink, because it had half of the slots.
    pub copied_for_sink: u64,
    /// The fewest, the median and the most over the workers: the pieces one encoded, the
    /// bytes their values take, and the bytes it made of them.
    pub worker_parts: (u64, u64, u64),
    pub worker_weight: (u64, u64, u64),
    pub worker_bytes: (u64, u64, u64),
}

#[derive(Default)]
struct Clocks {
    no_slot: AtomicU64,
    writing: AtomicU64,
    waiting: AtomicU64,
    beside: AtomicU64,
    blocked: AtomicU64,
    no_slot_files: AtomicU64,
    early_most: AtomicU64,
    copied: AtomicU64,
    copied_for_sink: AtomicU64,
    /// When the last seat had ended, and the time the sink took for its end after that.
    seats: AtomicU64,
    finishing: AtomicU64,
}

/// The most values of a file that is encoded whole, in bytes: it lies encoded in memory until it
/// is written.
const WHOLE: usize = 32 << 20;

/// The bytes of values that a worker encodes while the seat that writes puts one tiny piece in its
/// place (12 to 18 µs).
const PLACING: usize = 4 << 10;

/// Whether a file with `values` bytes of values is cut into `pieces`, in a run of `all` bytes on
/// so many workers. If not, one worker encodes all of it.
///
/// One seat puts the pieces of all files that are cut in their places. With thousands of tiny
/// pieces it takes longer than the workers. So a file above [`SMALL`] is cut when one of these
/// holds:
/// - its pieces are worth it: they have [`FLOOR`] bytes of values on average;
/// - it is too large to lie encoded in memory ([`WHOLE`]);
/// - it is heavy against the run: one worker alone with it at the end would keep the others
///   waiting for long. And the seat has put the pieces of the run in their places, as if all
///   files were like this one, before one worker would have encoded all of this file.
pub(super) fn is_cut(values: usize, pieces: usize, all: usize, workers: usize) -> bool {
    let each = (values / pieces.max(1)).max(1);
    let heavy = values > all / workers.saturating_mul(4).max(1);
    let in_time = (all / each).saturating_mul(PLACING) < values;
    values as u64 > SMALL && (each >= FLOOR || values > WHOLE || heavy && in_time)
}

/// What one worker encodes.
#[derive(Clone, Copy)]
enum Piece {
    /// A file, all of it.
    Whole(usize),
    /// A column of a row group of a file that is cut.
    Column {
        file: usize,
        group: usize,
        column: usize,
    },
}

/// A piece that is encoded. The chunks of a column come with the bytes of their pages.
enum Done {
    Whole(usize, Encoded),
    Column(usize, Vec<ArrowColumnChunk>, usize),
}

/// More than the values take: the header and footer of a small file, and the headers of pages.
const BESIDE_VALUES: usize = 64 << 10;

/// The pieces that are encoded before the core that writes has come to them: their chunks, and
/// the bytes of their pages. They are on the heap and take no slot.
type Early = HashMap<usize, (Vec<ArrowColumnChunk>, usize)>;

/// The two ways of a worker to the seats that write: that of the pieces of the files that are
/// cut, and that of the whole files.
type Ways = (Sender<Done>, Sender<Done>);

/// The encoded bytes of a run that are on the heap.
struct Heap {
    now: Mutex<OnHeap>,
    /// With more bytes than this a worker takes no new piece, see [`Heap::full`].
    may_hold: usize,
    /// Told when a worker that stands can go on, and when the run stops.
    room: Condvar,
}

#[derive(Default)]
struct OnHeap {
    /// All of them: until they are written to a file, or until the sink drops them.
    bytes: usize,
    /// Those that the seats that write are not done with.
    unwritten: usize,
    /// The most `bytes` at one time.
    most: usize,
}

impl Heap {
    /// Whether a worker stands. It waits only while a seat still has bytes to write: these get
    /// fewer for sure. What the sink has may stay for ever (a store in memory keeps it), so
    /// nobody waits for that. The heap never has more than `may_hold`, or than what the sink
    /// keeps when that is more, and one piece of each worker.
    fn full(&self, now: &OnHeap) -> bool {
        now.bytes > self.may_hold && now.unwritten > 0
    }

    /// `bytes` more are on the heap, and a seat has `unwritten` of them to write.
    fn more(&self, bytes: usize, unwritten: usize) {
        let mut now = lock(&self.now);
        now.bytes += bytes;
        now.unwritten += unwritten;
        now.most = now.most.max(now.bytes);
    }

    /// `bytes` are no longer on the heap, and the seats are done with `unwritten`.
    fn less(&self, bytes: usize, unwritten: usize) {
        if bytes == 0 && unwritten == 0 {
            return;
        }
        let mut now = lock(&self.now);
        now.bytes = now.bytes.saturating_sub(bytes);
        now.unwritten = now.unwritten.saturating_sub(unwritten);
        if !self.full(&now) {
            self.room.notify_all();
        }
    }
}

/// Encoded bytes on the heap that a sink has. They are counted until it drops them, as a slot
/// is ([`Lent`]).
struct Given {
    bytes: Vec<u8>,
    heap: Arc<Heap>,
}

impl AsRef<[u8]> for Given {
    fn as_ref(&self) -> &[u8] {
        &self.bytes
    }
}

impl Drop for Given {
    fn drop(&mut self) {
        self.heap.less(self.bytes.len(), 0);
    }
}

/// The run has ended with an error that is noted, or with a panic.
struct Stopped;

struct Run<'a, S: FileSink> {
    turn: Turn<Error>,
    sink: &'a S,
    files: &'a [NewFile<'a>],
    /// How each file is cut; `None` is a file that is one piece.
    splits: Vec<Option<Split>>,
    /// The files that are cut, in the order of their pieces.
    cut: Vec<usize>,
    /// The seats that write. The first writes the files that are cut; with more than one, the
    /// whole files come to all of them on a way of their own.
    writers: usize,
    pieces: Vec<Piece>,
    slots: &'a ChunkRevolver,
    lent: &'a Arc<AtomicUsize>,
    /// The pieces nobody encodes yet, in the order the core that writes takes them.
    waiting: Mutex<VecDeque<usize>>,
    /// The encoded bytes on the heap. A worker takes no new piece while they are too many
    /// ([`Heap::full`]), and never stands with a piece in its hands: so the piece the core that
    /// writes waits for is always encoded to its end.
    heap: Arc<Heap>,
    clocks: Clocks,
    /// The ways of each worker to the seats that write, until it begins.
    ways: Vec<Mutex<Option<Ways>>>,
    /// The other end of them: the pieces of the files that are cut, and the whole files.
    from: Mutex<Receiver<Done>>,
    wholes: Mutex<Receiver<Done>>,
}

impl ParquetRotaryEngine {
    /// Write `files` to `sink`: the bytes are those the `parquet` crate's `ArrowWriter` makes of
    /// each.
    ///
    /// The values of a file decide: at most [`SMALL`] bytes and one worker encodes it whole. A
    /// larger one is cut at its row groups and columns, when these pieces are worth the work of
    /// putting them in order: of several files with many tiny columns each is encoded whole too.
    /// One seat more than the workers writes the files that are cut, one after the other. Whole
    /// files are written by as many seats as read in a read run
    /// ([`Options::reads`](super::Options::reads)): many files do not wait in a row for one core.
    ///
    /// A worker never waits for a slot. A column of a row group stays in the pages the `parquet`
    /// crate allocated for it until it is written. A whole file is encoded straight into a slot
    /// when one is free, and onto the heap when none is. A worker takes no new piece only while
    /// more encoded bytes are on the heap than the run may hold ([`Written::may_hold`]) and some of
    /// them still wait to be written.
    ///
    /// The sink is told of the end once ([`FileSink::finish`]), when all seats have ended, also
    /// after an error. The call returns after that.
    pub fn write<S: FileSink>(&mut self, sink: &S, files: &[NewFile]) -> Result<Written> {
        let written = self.write_into(sink, files);
        let new_slots = self.end_run() as u64;
        Ok(Written {
            new_slots,
            ..written?
        })
    }

    fn write_into<S: FileSink>(&mut self, sink: &S, files: &[NewFile]) -> Result<Written> {
        let start = Instant::now();
        let workers = self.workers();
        let columns = |file: &NewFile| 0..file.rows.schema().fields().len();
        // the bytes of the values of each file
        let values = |file: &NewFile| {
            let widths = columns(file).map(|c| file.rows.width(c));
            widths.sum::<usize>().saturating_mul(file.rows.len())
        };
        let values: Vec<usize> = files.iter().map(values).collect();
        let all = values.iter().copied().fold(0, usize::saturating_add);
        // the weight of each file that is cut, and of each that is not
        let (mut cut, mut wholes) = (Vec::new(), Vec::new());
        let mut splits = Vec::with_capacity(files.len());
        let (mut largest, mut largest_whole) = (0, 0);
        for (number, (file, values)) in files.iter().zip(values).enumerate() {
            let columns = columns(file);
            let is_cut = |pieces| is_cut(values, pieces, all, workers);
            // the pieces are largest with one row group: when they are not worth it then, the
            // settings of the file need no look
            let split = match is_cut(columns.len()) {
                true => Split::new(file)?.filter(|s| is_cut(s.columns * s.groups.len())),
                false => None,
            };
            let heaviest = match &split {
                Some(split) => {
                    let rows = split.groups.iter().map(Range::len).max().unwrap_or(0);
                    let widest = columns.map(|c| file.rows.width(c)).max().unwrap_or(0);
                    cut.push((rows.saturating_mul(widest), number));
                    rows.saturating_mul(widest)
                }
                None => {
                    wholes.push((values, number));
                    largest_whole = largest_whole.max(values);
                    values
                }
            };
            largest = largest.max(heaviest);
            splits.push(split);
        }
        // the heaviest first, so that no core is left alone with one of them at the end
        cut.sort_by_key(|(weight, _)| std::cmp::Reverse(*weight));
        wholes.sort_by_key(|(weight, _)| std::cmp::Reverse(*weight));
        let cut: Vec<usize> = cut.into_iter().map(|(_, file)| file).collect();
        let mut pieces = Vec::new();
        for file in cut.iter().copied() {
            let Some(split) = &splits[file] else { continue };
            for group in 0..split.groups.len() {
                let columns = 0..split.columns;
                pieces.extend(columns.map(|column| Piece::Column {
                    file,
                    group,
                    column,
                }));
            }
        }
        // the whole files above `SMALL` come before the pieces: none of them is begun as the last
        let large = |(values, _): &&(usize, usize)| *values as u64 > SMALL;
        let large = wholes.iter().take_while(large).count();
        let mut waiting: VecDeque<usize> = (0..pieces.len() + large).collect();
        waiting.rotate_right(large);
        waiting.extend(waiting.len()..pieces.len() + wholes.len());
        let whole = wholes.len();
        pieces.extend(wholes.into_iter().map(|(_, file)| Piece::Whole(file)));
        if pieces.is_empty() {
            return Ok(Written::default());
        }
        // whole files are written side by side, by the seats that read in a read run
        let writers = match whole {
            0 => 1,
            files => self.reads.clamp(1, files),
        };
        // only a whole file is encoded into a slot; one that is on its way keeps its slot
        let count = self.workers() * SLOTS + writers + sink.requests();
        self.slots(largest_whole.saturating_add(BESIDE_VALUES), whole, count, 1)?;
        let may_hold = self.may_hold(largest.saturating_add(BESIDE_VALUES), pieces.len());
        let slots = self.slots.as_ref();
        let slots = slots.ok_or_else(|| Error::Run("no slots".into()))?;
        let (to, from) = channel::<Done>();
        let (to_wholes, wholes) = channel::<Done>();
        let ways = |_| {
            // one seat that writes takes the whole files on the way of the pieces
            let whole = if writers == 1 { &to } else { &to_wholes };
            Mutex::new(Some((to.clone(), whole.clone())))
        };
        let ways = (0..workers).map(ways).collect();
        drop((to, to_wholes));
        let setup = since(start);
        let run = Run {
            turn: Turn::new(),
            sink,
            files,
            splits,
            cut,
            writers,
            waiting: Mutex::new(waiting),
            heap: Arc::new(Heap {
                now: Mutex::default(),
                may_hold,
                room: Condvar::new(),
            }),
            pieces,
            slots,
            lent: &self.lent,
            clocks: Clocks::default(),
            ways,
            from: Mutex::new(from),
            wholes: Mutex::new(wholes),
        };
        let ran = rotary::run(&run, &self.pool, writers, workers, &mut self.notes);
        ended(ran)?;
        let (clocks, notes) = (run.clocks, &self.notes);
        let of_workers = |f: fn(&Seat) -> u64| notes.workers().map(f).sum::<u64>();
        let of_writers = |f: fn(&Seat) -> u64| notes.beside().map(f).sum::<u64>();
        let last = notes.workers().map(|s| s.last).max().unwrap_or(0);
        let balance = notes.balance();
        let (part_min, part_median, part_max) = notes.unit_times();
        Ok(Written {
            files: files.len() as u64,
            parts: run.pieces.len() as u64,
            writers: writers as u64,
            slots: slots.num_slots() as u64,
            slot_bytes: self.slot_size as u64,
            new_slots: 0,
            run: since(start),
            encoding: of_workers(|s| s.busy),
            no_slot: clocks.no_slot.into_inner(),
            writing: clocks.writing.into_inner(),
            waiting: clocks.waiting.into_inner(),
            finishing: clocks.finishing.into_inner(),
            beside: clocks.beside.into_inner(),
            held_most: lock(&run.heap.now).most as u64,
            may_hold: may_hold as u64,
            setup,
            idle: balance.idle,
            tail: balance.tail,
            written_after: clocks.seats.into_inner().saturating_sub(last),
            busy_min: balance.busy_min,
            busy_max: balance.busy_max,
            part_min,
            part_median,
            part_max,
            worker_cpu: of_workers(|s| s.cpu),
            worker_queued: of_workers(|s| s.queued),
            writer_cpu: of_writers(|s| s.cpu),
            writer_queued: of_writers(|s| s.queued),
            blocked: clocks.blocked.into_inner(),
            no_slot_files: clocks.no_slot_files.into_inner(),
            early_most: clocks.early_most.into_inner(),
            encoded: of_workers(|s| s.bytes),
            copied: clocks.copied.into_inner(),
            copied_for_sink: clocks.copied_for_sink.into_inner(),
            worker_parts: notes.of_workers(|s| s.units),
            worker_weight: notes.of_workers(|s| s.weight),
            worker_bytes: notes.of_workers(|s| s.bytes),
        })
    }
}

impl<S: FileSink> Run<'_, S> {
    /// The run stops with `error`.
    fn wrong(&self, error: Error) -> Stopped {
        self.fail(error);
        Stopped
    }

    /// Encode a piece. Also returns the bytes it became.
    fn encode(&self, number: usize, slices: &mut Vec<PackedSlice>) -> Result<(Done, u64)> {
        match self.pieces[number] {
            Piece::Whole(file) => {
                // straight into a slot when one is free; never a wait for one
                let slot = self.slots.try_claim_slot();
                if slot.is_none() {
                    self.clocks.no_slot_files.fetch_add(1, Relaxed);
                }
                let encoded = encode::whole(&self.files[file], slot, slices)?;
                let beside = encoded.rest.len();
                let moved = encoded.slot.as_ref().map_or(0, |s| s.as_slice().len());
                self.clocks.beside.fetch_add(beside as u64, Relaxed);
                self.clocks.copied.fetch_add(moved as u64, Relaxed);
                self.heap.more(beside, beside);
                Ok((Done::Whole(file, encoded), (moved + beside) as u64))
            }
            Piece::Column {
                file,
                group,
                column,
            } => {
                let split = self.splits[file].as_ref();
                let split = split.ok_or_else(|| Error::Run("a file without a plan".into()))?;
                let (chunks, bytes) = split.encode(&self.files[file], group, column)?;
                self.heap.more(bytes, bytes);
                Ok((Done::Column(number, chunks, bytes), bytes as u64))
            }
        }
    }

    /// The first seat that writes: the files that are cut one after the other, as their pieces
    /// come in this order from the workers. Alone, it writes each whole file as soon as it is
    /// there, between the pieces too. With other seats it leaves the whole files to them until
    /// the last file that is cut is written, and then writes them as they do.
    fn write(&self, from: &Receiver<Done>) -> std::result::Result<(), Stopped> {
        let mut early = HashMap::new();
        let mut piece = 0;
        for file in &self.cut {
            self.write_cut(*file, &mut piece, &mut early, from)?;
        }
        if self.writers > 1 {
            return self.write_wholes();
        }
        while let Some(done) = self.receive(from) {
            if let Done::Whole(file, encoded) = done {
                self.write_whole(file, encoded)?;
            }
        }
        Ok(())
    }

    /// A seat that writes whole files, each as soon as it is there, until the workers have
    /// ended. The seats take turns to take a file; none keeps the turn while it writes.
    fn write_wholes(&self) -> std::result::Result<(), Stopped> {
        loop {
            let start = Instant::now();
            let done = lock(&self.wholes).recv().ok();
            self.clocks.waiting.fetch_add(since(start), Relaxed);
            match done {
                // after an error nothing more is written
                Some(Done::Whole(file, encoded)) if !self.turn.stopped() => {
                    self.write_whole(file, encoded)?;
                }
                Some(_) => {}
                None => return Ok(()),
            }
        }
    }

    fn receive(&self, from: &Receiver<Done>) -> Option<Done> {
        let start = Instant::now();
        let done = from.recv().ok();
        self.clocks.waiting.fetch_add(since(start), Relaxed);
        done
    }

    /// The chunks of `piece` and their bytes; what comes before them is written or kept.
    fn wait_for(
        &self,
        piece: usize,
        early: &mut Early,
        from: &Receiver<Done>,
    ) -> std::result::Result<(Vec<ArrowColumnChunk>, usize), Stopped> {
        loop {
            if let Some(chunks) = early.remove(&piece) {
                return Ok(chunks);
            }
            match self.receive(from) {
                Some(Done::Whole(file, encoded)) => self.write_whole(file, encoded)?,
                Some(Done::Column(number, chunks, bytes)) => {
                    early.insert(number, (chunks, bytes));
                    let lie = early.len() as u64;
                    self.clocks.early_most.fetch_max(lie, Relaxed);
                }
                None => return Err(Stopped),
            }
        }
    }

    fn write_cut(
        &self,
        file: usize,
        piece: &mut usize,
        early: &mut Early,
        from: &Receiver<Done>,
    ) -> std::result::Result<(), Stopped> {
        let NewFile {
            path,
            rows,
            options,
        } = &self.files[file];
        let Some(split) = &self.splits[file] else {
            return Ok(());
        };
        let io = |e| self.wrong(Error::io(path)(e));
        let wrong = |e| self.wrong(Error::parquet(path)(e));
        let clock = &self.clocks.writing;
        let mut start = Instant::now();
        let out = self.sink.create(path).map_err(io)?;
        let writer = ArrowWriter::try_new_with_options(out, rows.schema(), options.clone());
        let writer = writer.and_then(ArrowWriter::into_serialized_writer);
        let (mut writer, _) = writer.map_err(wrong)?;
        for _ in &split.groups {
            let mut group = writer.next_row_group().map_err(wrong)?;
            for _ in 0..split.columns {
                clock.fetch_add(since(start), Relaxed);
                let (chunks, bytes) = self.wait_for(*piece, early, from)?;
                *piece += 1;
                start = Instant::now();
                for chunk in chunks {
                    chunk.append_to_row_group(&mut group).map_err(wrong)?;
                }
                self.heap.less(bytes, bytes);
            }
            group.close().map_err(wrong)?;
        }
        let out = writer.into_inner().map_err(wrong)?;
        self.sink.close(out).map_err(io)?;
        clock.fetch_add(since(start), Relaxed);
        Ok(())
    }

    /// The bytes of a slot for the sink: the slot itself, or a copy when a sink that is not done
    /// with a file when `put` returns has half of the slots, and files are left that can use
    /// them.
    fn lend(&self, slot: PackedSlice) -> Bytes {
        let slot = Lent::new(slot, self.lent);
        // this one is counted, so that no two seats take the last one of the half
        let few = self.lent.load(Relaxed) > self.slots.num_slots() / 2;
        if self.sink.requests() > 0 && few && !lock(&self.waiting).is_empty() {
            let bytes = slot.as_ref().to_vec();
            let copied = &self.clocks.copied_for_sink;
            copied.fetch_add(bytes.len() as u64, Relaxed);
            self.heap.more(bytes.len(), 0);
            return self.give(bytes);
        }
        Bytes::from_owner(slot)
    }

    /// Bytes on the heap for the sink.
    fn give(&self, bytes: Vec<u8>) -> Bytes {
        let heap = self.heap.clone();
        Bytes::from_owner(Given { bytes, heap })
    }

    fn write_whole(&self, file: usize, encoded: Encoded) -> std::result::Result<(), Stopped> {
        let start = Instant::now();
        let beside = encoded.rest.len();
        let slot = encoded.slot.map(|slot| self.lend(slot));
        let rest = (beside > 0).then(|| self.give(encoded.rest));
        let bytes = slot.into_iter().chain(rest).collect();
        let written = self.sink.put(&self.files[file].path, bytes);
        self.heap.less(0, beside);
        self.clocks.writing.fetch_add(since(start), Relaxed);
        written.map_err(|e| self.wrong(e))
    }
}

/// A worker of a write: its ways to the seats that write, and the list a slot is published into.
struct Worker {
    /// Dropped when this worker has ended: the writing ends when the last one is gone.
    ways: Option<Ways>,
    slices: Vec<PackedSlice>,
}

/// The first seats write, and the workers encode.
impl<S: FileSink> Rotary for Run<'_, S> {
    /// The number of a piece.
    type Unit = usize;
    type Worker = Worker;
    type Error = Error;

    fn turn(&self) -> &Turn<Error> {
        &self.turn
    }

    fn beside(&self, seat: usize) {
        if seat == 0 {
            let from = lock(&self.from);
            self.guarded(|| self.write(&from));
            // after an error: the slots go back
            from.iter().for_each(drop);
        } else {
            self.guarded(|| self.write_wholes());
        }
        lock(&self.wholes).iter().for_each(drop);
    }

    fn sit(&self, worker: usize) -> Worker {
        let ways = lock(&self.ways[worker]).take();
        let slices = Vec::new();
        Worker { ways, slices }
    }

    /// The next piece. A worker stands here only while the heap is full ([`Heap::full`]). It
    /// takes no slot here, and with a piece in its hands it waits for nothing.
    fn next(&self, _: &mut Worker) -> Option<usize> {
        let heap = &*self.heap;
        let mut now = lock(&heap.now);
        if heap.full(&now) {
            let start = Instant::now();
            self.clocks.blocked.fetch_add(1, Relaxed);
            while heap.full(&now) && !self.turn.stopped() {
                now = heap.room.wait(now).unwrap_or_else(|p| p.into_inner());
            }
            self.clocks.no_slot.fetch_add(since(start), Relaxed);
        }
        drop(now);
        if self.turn.stopped() {
            return None;
        }
        lock(&self.waiting).pop_front()
    }

    fn work(&self, worker: &mut Worker, number: usize) -> Result<u64> {
        let (done, bytes) = self.encode(number, &mut worker.slices)?;
        let ways = worker.ways.as_ref();
        let (to, whole) = ways.ok_or_else(|| Error::Run("a worker without a way".into()))?;
        let to = match done {
            Done::Whole(..) => whole,
            Done::Column(..) => to,
        };
        // nobody takes it only when the run has ended
        let _ = to.send(done);
        Ok(bytes)
    }

    /// The bytes the values of a piece take: what the plan orders the files by.
    fn weight(&self, number: &usize) -> u64 {
        let (file, columns, rows) = match self.pieces[*number] {
            Piece::Whole(file) => {
                let rows = self.files[file].rows;
                (file, 0..rows.schema().fields().len(), rows.len())
            }
            Piece::Column {
                file,
                group,
                column,
            } => {
                let rows = self.splits[file].as_ref().map(|s| s.groups[group].len());
                (file, column..column + 1, rows.unwrap_or(0))
            }
        };
        let width: usize = columns.map(|c| self.files[file].rows.width(c)).sum();
        width.saturating_mul(rows) as u64
    }

    /// No new piece is taken, and a worker that waits for room goes on to its end.
    fn wake(&self) {
        // with the lock: a worker that has just seen that the run goes on waits by now
        let _now = lock(&self.heap.now);
        self.heap.room.notify_all();
    }

    /// No seat puts or closes a file any more; after an error too nothing is on its way when the
    /// call returns.
    fn close(&self) -> Result<()> {
        self.clocks.seats.store(self.turn.since(), Relaxed);
        let start = Instant::now();
        let finished = self.sink.finish();
        self.clocks.finishing.store(since(start), Relaxed);
        finished
    }
}
