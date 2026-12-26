//! What every read has in common: the reader core, its slots, and what lies ready for the workers.

use std::{
    ops::Range,
    sync::{
        Mutex, MutexGuard,
        atomic::{AtomicU64, AtomicUsize, Ordering::Relaxed},
        mpsc::{Receiver, Sender, TryRecvError, channel},
    },
    time::Instant,
};

use gatling::{
    chunk_revolver::{ChunkRevolver, PackedSlice},
    rotary::{Notes, Rotary, Seat, Turn},
};

use super::{Error, FileSource, Result, Stats, hand_over, lock, since};
use crate::{
    decode::{Counted, Kept},
    plan::Plan,
};

/// What the threads of one read share. The first seats read the parts of the plan into slots, in
/// their order; of what they read the run makes its units, which lie ready for the workers.
pub(super) struct Reading<'a, S: FileSource, E, U> {
    pub turn: Turn<E>,
    pub source: &'a S,
    pub plan: &'a Plan,
    pub slots: &'a ChunkRevolver,
    pub slot_size: usize,
    /// The buffers of each worker.
    kept: &'a [Mutex<Kept>],
    pub clocks: Clocks,
    /// The parts nobody reads yet, in the order of the plan.
    pub waiting: Mutex<Range<usize>>,
    /// The way of each reading seat to the workers, until it begins.
    to: Vec<Mutex<Option<Sender<U>>>>,
    /// The units that are read, for the workers.
    from: Mutex<Receiver<U>>,
    /// The units that are not yet handed to the workers.
    left: AtomicUsize,
    /// The units that are handed over and that no worker has taken yet.
    ready: AtomicUsize,
    /// The parts that are read into a slot that is not handed over yet.
    in_slots: AtomicUsize,
}

#[derive(Default)]
pub(super) struct Clocks {
    pub reading: AtomicU64,
    pub reads: AtomicU64,
    pub no_slot: AtomicU64,
    pub read_done: AtomicU64,
    pub no_slot_times: AtomicU64,
    packs: AtomicU64,
    first_pack: AtomicU64,
    pack_most: AtomicU64,
    lay: AtomicU64,
    ahead_most: AtomicU64,
    pub read_bytes: AtomicU64,
    /// What the workers saw when they asked for a unit, added up as each of them ends.
    asked: Mutex<Asked>,
}

/// What a worker saw when it asked for a unit.
#[derive(Clone, Copy, Default)]
struct Asked {
    /// The times it found none while some were left, and how many of them after its first unit.
    found_none: u64,
    stood: u64,
    stood_beside: u64,
    /// The times it asked, and the units that lay ready then, added up.
    asks: u64,
    ahead: u64,
}

impl Asked {
    fn add(&mut self, other: &Self) {
        self.found_none += other.found_none;
        self.stood += other.stood;
        self.stood_beside += other.stood_beside;
        self.asks += other.asks;
        self.ahead += other.ahead;
    }
}

/// A worker of a read: its buffers, and what it saw.
pub(super) struct Worker<'a> {
    pub kept: MutexGuard<'a, Kept>,
    asked: Asked,
    /// Whether it has had a unit.
    began: bool,
}

impl<'a, S: FileSource, E, U> Reading<'a, S, E, U> {
    /// For `reads` seats that read, and a worker for each of `kept`. Of the parts of the plan come
    /// `units` units.
    pub fn new(
        (source, plan): (&'a S, &'a Plan),
        (slots, slot_size): (Option<&'a ChunkRevolver>, usize),
        kept: &'a [Mutex<Kept>],
        reads: usize,
        units: usize,
    ) -> Result<Self> {
        let slots = slots.ok_or_else(|| Error::Run("no slots".into()))?;
        let (to, from) = channel();
        Ok(Self {
            turn: Turn::new(),
            source,
            plan,
            slots,
            slot_size,
            kept,
            clocks: Clocks::default(),
            waiting: Mutex::new(0..plan.parts.len()),
            to: (0..reads).map(|_| Mutex::new(Some(to.clone()))).collect(),
            from: Mutex::new(from),
            left: AtomicUsize::new(units),
            ready: AtomicUsize::new(0),
            in_slots: AtomicUsize::new(0),
        })
    }

    /// The reading seat `seat` of `run`, from its start to its end. `unit` gets each part that is
    /// read, by its number in the plan, and gives the unit that is whole with it.
    pub fn read<R: Rotary<Error = E>>(
        &self,
        run: &R,
        seat: usize,
        unit: impl Fn(usize, PackedSlice) -> Option<U>,
    ) where
        E: From<Error>,
    {
        // dropped at the end of this seat: the workers end when the last one is gone
        let Some(to) = lock(&self.to[seat]).take() else {
            return;
        };
        let mut units = Vec::new();
        // the parts of a slot lie ready all at the same time
        let mut out = |parts: &mut dyn Iterator<Item = (usize, PackedSlice)>| {
            units.extend(parts.filter_map(|(part, slice)| unit(part, slice)));
            self.left.fetch_sub(units.len(), Relaxed);
            // before they are sent: a worker counts each off when it takes it
            let ready = self.ready.fetch_add(units.len(), Relaxed) + units.len();
            self.clocks.ahead_most.fetch_max(ready as u64, Relaxed);
            for unit in units.drain(..) {
                let _ = to.send(unit);
            }
        };
        let fail = |e: Error| run.fail(e.into());
        if self.source.requests() > 0 {
            self.source.wait(self.ask_all(out, fail));
        } else {
            let (mut open, mut slices, mut parts) = (None, Vec::new(), Vec::new());
            while self.fill(&mut open, &mut slices, &mut parts, &mut out, fail) {}
        }
    }

    /// The next part of the plan. A slot that holds a part already takes it only when it
    /// finds room in what is left of the slot, `room` bytes.
    fn next_part(&self, room: Option<usize>) -> Option<usize> {
        let mut waiting = lock(&self.waiting);
        if self.turn.stopped() {
            return None;
        }
        let part = waiting.clone().next()?;
        if room.is_some_and(|room| self.plan.parts[part].len() > room) {
            return None;
        }
        waiting.next()
    }

    /// Read the next parts into a slot and hand each to `out`. `false`: nothing is left.
    ///
    /// A slot can only be handed over whole. So it is handed over when the next part finds no
    /// room in it, and at once when a worker could stand ([`hand_over`]): a part that is read
    /// does not wait in a slot for the parts read after it. The parts are taken one by one, in
    /// the order of the plan, by all seats: the reads are in the order of the work, and no
    /// seat reads a row of small files alone beside a large part.
    fn fill(
        &self,
        open: &mut Option<((usize, usize), S::File)>,
        slices: &mut Vec<PackedSlice>,
        parts: &mut Vec<usize>,
        out: &mut impl FnMut(&mut dyn Iterator<Item = (usize, PackedSlice)>),
        fail: impl Fn(Error),
    ) -> bool {
        if lock(&self.waiting).is_empty() {
            return false;
        }
        let start = Instant::now();
        let slot = self.slots.try_claim_slot().or_else(|| {
            self.clocks.no_slot_times.fetch_add(1, Relaxed);
            self.slots.claim_slot()
        });
        self.clocks.no_slot.fetch_add(since(start), Relaxed);
        let Some(mut slot) = slot else { return false };
        let start = Instant::now();
        loop {
            let room = (!parts.is_empty()).then(|| slot.remaining());
            let Some(number) = self.next_part(room) else {
                break;
            };
            let part = &self.plan.parts[number];
            let path = &self.plan.tables[part.table].files[part.file].path;
            let read = (|| {
                let key = (part.table, part.file);
                let file = match open.take() {
                    Some((is, file)) if is == key => file,
                    _ => self.source.open(path)?,
                };
                let to = slot.writable(part.len());
                self.source.read(&file, to, part.bytes.start)?;
                *open = Some((key, file));
                Ok(())
            })();
            if let Err(e) = read {
                fail(Error::io(path)(e));
                parts.clear();
                return false;
            }
            slot.commit_slice(part.len(), false, part.file as u64, part.bytes.start, 0);
            self.in_slots.fetch_add(1, Relaxed);
            parts.push(number);
            if hand_over(self.ready.load(Relaxed), self.kept.len()) {
                break;
            }
        }
        if parts.is_empty() {
            // another seat took the last part; the slot goes back as it is dropped
            return false;
        }
        self.clocks.reads.fetch_add(parts.len() as u64, Relaxed);
        self.clocks.reading.fetch_add(since(start), Relaxed);
        self.clocks.read_done.fetch_max(self.turn.since(), Relaxed);
        let bytes: usize = parts.iter().map(|n| self.plan.parts[*n].len()).sum();
        self.clocks.read_bytes.fetch_add(bytes as u64, Relaxed);
        self.handed(parts.len());
        self.in_slots.fetch_sub(parts.len(), Relaxed);
        slot.publish_into(slices);
        out(&mut parts.drain(..).zip(slices.drain(..)));
        true
    }

    /// Count `parts` that a reading seat hands on at one time.
    pub fn handed(&self, parts: usize) {
        let parts = parts as u64;
        if self.clocks.packs.fetch_add(1, Relaxed) == 0 {
            self.clocks.first_pack.store(parts, Relaxed);
        }
        self.clocks.pack_most.fetch_max(parts, Relaxed);
        // all but the last one lay there while the next was read
        self.clocks.lay.fetch_add(parts.saturating_sub(1), Relaxed);
    }

    /// The worker `worker` takes its seat.
    pub fn sit(&self, worker: usize) -> Worker<'a> {
        Worker {
            // nobody else takes the buffers of this worker during the run
            kept: lock(&self.kept[worker]),
            asked: Asked::default(),
            began: false,
        }
    }

    /// The next unit for a worker: the one that is ready first.
    pub fn next(&self, worker: &mut Worker<'a>) -> Option<U> {
        let asked = &mut worker.asked;
        asked.asks += 1;
        asked.ahead += self.ready.load(Relaxed) as u64;
        let from = lock(&self.from);
        let next = match from.try_recv() {
            Err(TryRecvError::Empty) => {
                // a unit is still with the seats that read: this worker stands
                if self.left.load(Relaxed) > 0 {
                    let beside = self.in_slots.load(Relaxed) > 0;
                    asked.found_none += 1;
                    asked.stood += u64::from(worker.began);
                    asked.stood_beside += u64::from(worker.began && beside);
                }
                from.recv().ok()
            }
            next => next.ok(),
        };
        drop(from);
        let next = next?;
        self.ready.fetch_sub(1, Relaxed);
        worker.began = true;
        Some(next)
    }

    /// The worker has nothing left to do.
    pub fn rise(&self, worker: Worker<'a>) {
        lock(&self.clocks.asked).add(&worker.asked);
    }

    /// What the run did, when it has ended well: the seats with these `notes` took `run`.
    pub fn stats(self, notes: &Notes, (setup, run): (u64, u64)) -> Stats {
        let clocks = self.clocks;
        let asked = clocks.asked.into_inner().unwrap_or_else(|p| p.into_inner());
        let mut counted = Counted::default();
        for kept in self.kept {
            counted.add(&lock(kept).counted);
        }
        let of_workers = |f: fn(&Seat) -> u64| notes.workers().map(f).sum::<u64>();
        let of_readers = |f: fn(&Seat) -> u64| notes.beside().map(f).sum::<u64>();
        let had_units = notes.workers().filter(|s| s.units > 0);
        let first_part = had_units.map(|s| s.first).min().unwrap_or(0);
        let balance = notes.balance();
        let (part_min, part_median, part_max) = notes.unit_times();
        Stats {
            parts: self.plan.parts.len() as u64,
            slots: self.slots.num_slots() as u64,
            slot_bytes: self.slot_size as u64,
            new_slots: 0,
            new_mappings: counted.mapped,
            reading: clocks.reading.into_inner(),
            reads: clocks.reads.into_inner(),
            no_slot: clocks.no_slot.into_inner(),
            decoding: of_workers(|s| s.busy),
            read_done: clocks.read_done.into_inner(),
            setup,
            run,
            first_part,
            starved: of_workers(|s| s.starved),
            idle: balance.idle,
            tail: balance.tail,
            busy_min: balance.busy_min,
            busy_max: balance.busy_max,
            part_min,
            part_median,
            part_max,
            worker_cpu: of_workers(|s| s.cpu),
            worker_queued: of_workers(|s| s.queued),
            reader_cpu: of_readers(|s| s.cpu),
            reader_queued: of_readers(|s| s.queued),
            no_slot_times: clocks.no_slot_times.into_inner(),
            packs: clocks.packs.into_inner(),
            first_pack: clocks.first_pack.into_inner(),
            pack_most: clocks.pack_most.into_inner(),
            lay: clocks.lay.into_inner(),
            found_none: asked.found_none,
            stood: asked.stood,
            stood_beside: asked.stood_beside,
            asks: asked.asks,
            ahead: asked.ahead,
            ahead_most: clocks.ahead_most.into_inner(),
            worker_parts: notes.of_workers(|s| s.units),
            worker_weight: notes.of_workers(|s| s.weight),
            worker_decoded: notes.of_workers(|s| s.bytes),
            worker_cpus: notes.of_workers(|s| s.cpu),
            footers: counted.footers,
            read_bytes: clocks.read_bytes.into_inner(),
            needed: counted.needed,
            decoded: counted.decoded,
            copied: counted.copied,
            moved: counted.moved,
        }
    }
}
