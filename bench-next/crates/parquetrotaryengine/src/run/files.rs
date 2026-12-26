//! A read that gives each file as soon as it is decoded, on the worker that decoded it.

use std::{
    ops::Range,
    sync::{Arc, Mutex},
    time::Instant,
};

use arrow_array::RecordBatch;
use bytes::Bytes;
use gatling::{
    chunk_revolver::PackedSlice,
    rotary::{self, Notes, Rotary, Turn},
};

use super::{
    Error, FileSource, Held, ParquetRotaryEngine, Request, Stats, ended, lock,
    reading::{Reading, Worker},
    since,
};
use crate::{
    buffer::{Pages, Spare},
    column::Output,
    decode::{self, Kept},
    plan::{Part, Plan},
};

type Told<T, E> = std::result::Result<T, E>;

impl ParquetRotaryEngine {
    /// Give each file to `f` as soon as it is decoded, on the worker that decoded it: for a sum, a
    /// count or a filter over tables whose rows are not kept. The next file is decoded into the
    /// memory of the one before, so there is no output of all rows, and tables that do not fit in
    /// memory can be read.
    ///
    /// Each request has the same number of files, and `f` gets the number of a file and a batch of
    /// each request: the rows of its file with that number. It is called once for each number, by
    /// all workers side by side and in any order. A batch can be kept: its memory is then not used
    /// again.
    ///
    /// ```no_run
    /// use std::sync::atomic::{AtomicI64, Ordering::Relaxed};
    ///
    /// use parquetrotaryengine::{
    ///     Error, FileHints, Folder, Options, ParquetRotaryEngine, Request,
    ///     arrow_array::{cast::AsArray, types::Int64Type},
    /// };
    ///
    /// let mut engine = ParquetRotaryEngine::new(Options::default());
    /// let files: Vec<_> = (0..100).map(|n| (format!("part{n}.parquet"), FileHints::default())).collect();
    /// let sum = AtomicI64::new(0);
    /// engine.for_each_file(&Folder::new("/data"), &[Request::new(&files, &["age"])], |_, batches| {
    ///     let ages = batches[0].column(0).as_primitive::<Int64Type>();
    ///     sum.fetch_add(ages.values().iter().sum(), Relaxed);
    ///     Ok::<_, Error>(())
    /// })?;
    /// # Ok::<_, Error>(())
    /// ```
    ///
    /// The time of `f` is in [`Stats::decoding`]. Files that would leave workers without work, few
    /// large ones or one that is much larger than the others, are not given one by one: all are read
    /// as [`read_batches`](Self::read_batches) reads them, and `f` gets them after that.
    ///
    /// # Errors
    /// The first error of `f` or of the read; files that no worker has begun are not given any more.
    /// After [`Error::Busy`] and [`Error::Unsupported`] `f` was not called.
    pub fn for_each_file<S: FileSource, E: From<Error> + Send>(
        &mut self,
        source: &S,
        requests: &[Request],
        f: impl Fn(usize, &[RecordBatch]) -> Told<(), E> + Sync,
    ) -> Told<Stats, E> {
        let plan = Plan::of_files(source, requests, &self.pool, self.workers())?;
        for request in 0..requests.len() {
            plan.arrow_schema(request)?;
        }
        if !plan.alone {
            return self.after_all(source, &plan, f);
        }
        let stats = self.alone(source, &plan, f);
        let new_slots = self.end_run() as u64;
        stats.map(|stats| Stats { new_slots, ..stats })
    }

    fn alone<S: FileSource, E: From<Error> + Send>(
        &mut self,
        source: &S,
        plan: &Plan,
        f: impl Fn(usize, &[RecordBatch]) -> Told<(), E> + Sync,
    ) -> Told<Stats, E> {
        let called = Instant::now();
        let each = plan.tables.len();
        let units = plan.parts.len() / each.max(1);
        let reads = self.begin(source, plan, each)?;
        let workers = self.workers();
        let slots = (self.slots.as_ref(), self.slot_size);
        let kept = &self.kept[..workers];
        let run = Files {
            reading: Reading::new((source, plan), slots, kept, reads, units)?,
            each,
            read: (0..units).map(|_| Mutex::default()).collect(),
            pages: self.pages,
            spare: &self.spare,
            f,
        };
        let setup = since(called);
        let ran = rotary::run(&run, &self.pool, reads, workers, &mut self.notes);
        let took = run.reading.turn.since();
        ended(ran)?;
        Ok(run.reading.stats(&self.notes, (setup, took)))
    }

    /// Read all files first, each cut for many workers, and then call `f` for them.
    fn after_all<S: FileSource, E: From<Error> + Send>(
        &mut self,
        source: &S,
        plan: &Plan,
        f: impl Fn(usize, &[RecordBatch]) -> Told<(), E> + Sync,
    ) -> Told<Stats, E> {
        let mut output = self.output(plan)?;
        let stats = self.run(source, plan, &mut output)?;
        let tables = output.into_tables().into_iter();
        let tables = tables.map(|table| table.into_batches(&self.pool));
        let tables = tables.collect::<crate::Result<Vec<_>>>()?;
        let calls = Calls {
            turn: Turn::new(),
            left: Mutex::new(0..tables.first().map_or(0, Vec::len)),
            tables,
            f,
        };
        let workers = self.workers();
        ended(rotary::run(
            &calls,
            &self.pool,
            0,
            workers,
            &mut Notes::default(),
        ))?;
        Ok(stats)
    }
}

/// The files with one number: the number of the unit in the plan, and what was read of each file.
type Unit = (usize, Vec<PackedSlice>);

/// A read of files that are given alone. A unit is the files with one number, one of each request;
/// its worker decodes them and calls `f`.
struct Files<'a, S: FileSource, E, F> {
    reading: Reading<'a, S, E, Unit>,
    /// The parts of a unit, neighbours in the plan: a file of each request.
    each: usize,
    /// The parts of each unit that are read, until all of them are. The reading goes on with slots
    /// for the parts of one unit: they are taken in the order of the plan, so only one unit waits for
    /// parts that nobody reads yet.
    read: Vec<Mutex<Vec<(usize, PackedSlice)>>>,
    pages: Pages,
    spare: &'a Arc<Spare>,
    f: F,
}

impl<S: FileSource, E, F> Files<'_, S, E, F> {
    /// A part is read: its unit, when it was the last one of it.
    fn whole(&self, part: usize, slice: PackedSlice) -> Option<Unit> {
        let unit = part / self.each;
        let mut read = lock(&self.read[unit]);
        read.push((part, slice));
        if read.len() < self.each {
            // the others do not come any more: see `wake`
            if self.reading.turn.stopped() {
                read.clear();
            }
            return None;
        }
        let mut read = std::mem::take(&mut *read);
        read.sort_unstable_by_key(|(part, _)| *part);
        Some((unit, read.into_iter().map(|(_, slice)| slice).collect()))
    }

    fn parts(&self, unit: usize) -> &[Part] {
        let first = unit * self.each;
        &self.reading.plan.parts[first..first + self.each]
    }

    fn batches(&self, (unit, slices): Unit, kept: &mut Kept) -> crate::Result<Vec<RecordBatch>> {
        let (plan, parts) = (self.reading.plan, self.parts(unit));
        let mut output = Output::of_files(plan, parts, self.pages, self.spare)?;
        for (part, slice) in parts.iter().zip(slices) {
            let bytes = Bytes::from_owner(Held(slice));
            decode::part(plan, part, bytes, output.whole(part.table), kept)?;
        }
        kept.counted.moved += output.close(std::mem::take(&mut kept.loose), None)?;
        output.settle();
        kept.counted.mapped += output.mapped;
        let tables = output.into_tables().into_iter();
        tables.map(|table| table.one_batch(None)).collect()
    }
}

impl<'a, S: FileSource, E: From<Error> + Send, F> Rotary for Files<'a, S, E, F>
where
    F: Fn(usize, &[RecordBatch]) -> Told<(), E> + Sync,
{
    type Unit = Unit;
    type Worker = Worker<'a>;
    type Error = E;

    fn turn(&self) -> &Turn<E> {
        &self.reading.turn
    }

    fn beside(&self, seat: usize) {
        let unit = |part, slice| self.whole(part, slice);
        self.reading.read(self, seat, unit);
    }

    fn sit(&self, worker: usize) -> Worker<'a> {
        self.reading.sit(worker)
    }

    fn next(&self, worker: &mut Worker<'a>) -> Option<Unit> {
        self.reading.next(worker)
    }

    fn work(&self, worker: &mut Worker<'a>, unit: Unit) -> Told<u64, E> {
        let kept = &mut *worker.kept;
        let before = kept.counted.decoded;
        let number = self.parts(unit.0).first().map_or(0, |part| part.file);
        let batches = self.batches(unit, kept)?;
        (self.f)(number, &batches)?;
        Ok(kept.counted.decoded - before)
    }

    fn rise(&self, worker: Worker<'a>) {
        self.reading.rise(worker);
    }

    fn weight(&self, (unit, _): &Unit) -> u64 {
        let plan = self.reading.plan;
        let weights = self.parts(*unit).iter().map(|part| plan.weight(part));
        weights.sum::<usize>() as u64
    }

    /// The slots of a unit that never gets whole now go back: a seat can wait for one.
    fn wake(&self) {
        for read in &self.read {
            lock(read).clear();
        }
    }
}

/// The calls of `f` when all files are read: a unit is the number of one.
struct Calls<E, F> {
    turn: Turn<E>,
    left: Mutex<Range<usize>>,
    /// The batches of the files of each request.
    tables: Vec<Vec<RecordBatch>>,
    f: F,
}

impl<E: Send, F> Rotary for Calls<E, F>
where
    F: Fn(usize, &[RecordBatch]) -> Told<(), E> + Sync,
{
    type Unit = usize;
    type Worker = ();
    type Error = E;

    fn turn(&self) -> &Turn<E> {
        &self.turn
    }

    fn beside(&self, _seat: usize) {}

    fn sit(&self, _worker: usize) {}

    fn next(&self, _worker: &mut ()) -> Option<usize> {
        lock(&self.left).next()
    }

    fn work(&self, _worker: &mut (), number: usize) -> Told<u64, E> {
        let batches = self.tables.iter().map(|its| its[number].clone());
        let batches: Vec<RecordBatch> = batches.collect();
        (self.f)(number, &batches).map(|()| 0)
    }
}
