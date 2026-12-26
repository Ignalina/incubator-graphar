//! **The PARKED pool** — workers that live on the cores and pick up work, for the same
//! shaped job run over and over.
//!
//! # Why this exists
//! [`gatling_forkjoin`](crate::gatling_forkjoin) is the ONE-SHOT fan-out: it calls
//! `std::thread::scope` and spawns fresh OS threads **on every call**, then joins them.
//! That is right for a job you run once — a file to decode, a planet to convert.
//!
//! It is wrong for a job you run **sixty times a second**. Measured on oden
//! (Threadripper PRO 3975WX, 32 threads), `facett-graph3d`'s per-frame point
//! projection:
//!
//! | lane | 100 000 items |
//! |---|---|
//! | serial, one core | **0.093 ms** |
//! | `gatling_for_each` (grain 1) | 4.202 ms |
//! | static contiguous split, threads spawned per call | 0.639 ms |
//! | **32 threads spawned + joined doing NOTHING** | **0.559 ms** |
//!
//! Two separate costs, and the fix for one does not touch the other:
//!
//! * **grain** — `gatling_for_each` claims ONE index per contended `fetch_add`, so a
//!   100k map pays 100 000 atomics on a single cache line across every core. Fixing the
//!   grain alone is worth 6.6× (4.202 → 0.639 ms).
//! * **spawn** — and then 0.559 ms of that 0.639 ms is *thread creation*. At 60 fps that
//!   is ~1900 OS threads per second created and destroyed to do 5.6 ms of actual work.
//!   No split can fix it, because the floor is paid before the split is even reached.
//!
//! # What this is
//! Workers are spawned **once** and park on a condvar. A call publishes the job and wakes
//! them; they take a **contiguous range each** (static split, so **zero atomics inside the
//! loop**) and park again. The threads outlive the call, so a render loop pays the spawn
//! cost once for the process instead of once per frame.
//!
//! # The split, and why it is trivial here
//! A `&[T]` of fixed-stride items has **no border problem**: every index is already a
//! valid boundary. The 32-offset-candidates-then-scan-to-a-real-border dance is for
//! *variable-length records in a byte stream* (XML/JSON/PBF), where a cut can land
//! mid-record. Fixed-stride data is pre-split by construction, so the split is
//! `n.div_ceil(workers)` and nothing more.
//!
//! # Not a replacement
//! This does NOT deprecate `gatling_forkjoin`. Use that when the job runs once, when
//! items cost wildly different amounts (its per-item claim IS the load balancer), or when
//! you want no long-lived threads. Use this when the SAME shaped job repeats and items
//! cost about the same.
//!
//! # Jobs inside jobs: open jobs, seats and hands
//! A pool holds MANY jobs at the same time. What a MAKING call does is decided by the
//! pool's state when the call comes, never by where the calling thread is:
//!
//! * **A free pool** (no job of this pool is open). [`for_each_worker`](Pool::for_each_worker)
//!   and [`for_some_workers`](Pool::for_some_workers) are PLAIN jobs, as they always were:
//!   a thread of its own for each index.
//! * **A busy pool** (a job is open: the call comes from inside it, or from another
//!   thread). Every making verb is then one more OPEN JOB.
//!
//! An **open job** ([`for_seats`](Pool::for_seats), [`for_some_seats`](Pool::for_some_seats),
//! and every making verb on a busy pool) has SEATS `0..n`, taken one by one from a counter.
//! Its maker takes seat 0, then every seat nobody came for, and waits only for the seats
//! other threads hold. The other seats go to the pool's HANDS: its parked workers, and the
//! threads that wait in [`wait_helping`](Pool::wait_helping) and may take them. Each seat
//! runs exactly once; the call returns when the last has ended. Nothing is started and
//! nothing is allocated for a job: the threads, the list of open jobs and the table of
//! sleeping threads are made in [`Pool::new`].
//!
//! **The rule of help.** Jobs form trees: a job made by a thread that is INSIDE job P (it
//! runs one of P's indices) is a child of P, whichever pool it is made on. A PLAIN job is
//! a job of the tree like an open one: its indices are inside it, and the jobs made from
//! inside it lie below it. A thread that
//! waits in `wait_helping` takes only seats of jobs BELOW the job whose index it runs:
//! never a seat of a job it is itself inside, never a seat of another caller's job. A
//! thread in no job (a parked worker, a thread outside every job) takes any seat. A maker
//! that waits for its seats helps nobody. So every wait the pool makes points down one
//! tree, and the pool alone can close no ring of waits. Where a thread is, the pool keeps
//! in one `thread_local` of fixed size (the only one in this crate).
//!
//! A job whose indices WAIT FOR EACH OTHER (a reader, a writer and workers with a bounded
//! channel between them) needs a thread for each index, and a busy pool cannot promise
//! one: such a job calls [`try_for_some_workers`](Pool::try_for_some_workers), which runs
//! nothing and says [`Busy`] when the pool is not free.
//!
//! Until 0.2.1 the pool had ONE place for a job, and a call that came while a job ran
//! wrote over it: the first call could return while workers still ran its closure, or wait
//! for ever (`tests/pool_callers.rs`).
//!
//! # wasm
//! Same rule as the rest of gatling: [`workers`](Pool::workers) collapses to 1 where
//! `available_parallelism` is unsupported, and the map then runs inline on the caller —
//! no pool is created, no thread is spawned.

use std::any::Any;
use std::cell::Cell;
use std::iter::Enumerate;
use std::panic::{AssertUnwindSafe, catch_unwind, resume_unwind};
use std::slice::ChunksMut;
use std::sync::atomic::Ordering::{Acquire, Relaxed, Release, SeqCst};
use std::sync::atomic::{AtomicBool, AtomicPtr, AtomicU64, AtomicUsize};
use std::sync::{Arc, Condvar, Mutex, MutexGuard};

/// A job's closure as the pool's threads call it: `job(index, count)`.
type Job<'a> = dyn Fn(usize, usize) + Sync + 'a;

/// What a panic carries.
type Payload = Box<dyn Any + Send>;

/// A lock of the pool. Its poison is ignored: these locks guard counts, and a job's panic
/// is caught before any of them is taken again.
fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(|p| p.into_inner())
}

/// Sleep on `cv`, giving `guard`'s lock up in the same step.
fn sleep<'a, T>(cv: &Condvar, guard: MutexGuard<'a, T>) -> MutexGuard<'a, T> {
    cv.wait(guard).unwrap_or_else(|p| p.into_inner())
}

/// Drops what a second panic of the same job carried; a panic of that drop is dropped too.
fn forget_quietly(panic: Payload) {
    let _ = catch_unwind(AssertUnwindSafe(move || drop(panic)));
}

/// How many levels of jobs inside jobs the pool keeps, for a thread and for a job. A thread
/// that is deeper takes no seat while it waits (it only sleeps); nothing else changes with
/// depth.
const LEVELS: usize = 12;

/// The name of a job: the address of its place in its pool (a [`Slot`] of the list for an
/// open job, the pool's one [`Plain`] for its plain job). No two jobs that are open at the
/// same time have the same name, also not jobs of two pools: a place holds one job at a
/// time, and a pool lives as long as a job of it is open. A name is only compared, never
/// followed.
fn name<T>(place: &T) -> usize {
    std::ptr::from_ref(place).addr()
}

/// Set in the name of a level that is NOT a job with a place: a call that the pool ran on
/// its caller (a job of one index, a pool of one worker, a full list). Such a level is
/// named by its pool (the address of the pool's [`Core`]) with this bit; a place is never
/// at an odd address, so no job has such a name. [`Pool::inside`] sees these levels, and
/// for the rule of help such a call is a job like any other: a thread inside it takes only
/// what lies below it. That is never anything ([`At::here`]).
const ON_THE_CALLER: usize = 1;

/// **Where a thread is**: the jobs it is inside, from the root down to the job whose index
/// it runs now, a level each. (A call that a pool runs on its caller is a level too: see
/// [`ON_THE_CALLER`].)
struct Place {
    /// How many levels the thread is inside (it can be more than [`LEVELS`]).
    depth: Cell<usize>,
    /// The names of the first [`LEVELS`] of them, the root first.
    jobs: [Cell<usize>; LEVELS],
}

thread_local! {
    /// The one thread-local of gatling. Made by a `const` block: no start-up code, no
    /// allocation, no destructor. It is not a place for state between calls: it is empty
    /// whenever the thread runs no index of a job. The pool writes it when it starts an
    /// index on a thread ([`Path::enter`]) and puts it back when the index returns.
    static PLACE: Place = const {
        Place {
            depth: Cell::new(0),
            jobs: [const { Cell::new(0) }; LEVELS],
        }
    };
}

/// **Where a job is in the tree of jobs**: a job made by a thread that is inside job P is
/// a child of P, whichever pool it is made on; a job made by a thread in no job is a root.
/// Kept in the job's place in its pool: written by the maker before the job is given out,
/// read by the threads that look for a seat, not written again while the job is open.
struct Path {
    /// 1 for a root, one more for each job above.
    depth: AtomicUsize,
    /// The names of the jobs from the root down to this one: the first [`LEVELS`] of them.
    jobs: [AtomicUsize; LEVELS],
}

impl Path {
    const fn new() -> Self {
        Self {
            depth: AtomicUsize::new(0),
            jobs: [const { AtomicUsize::new(0) }; LEVELS],
        }
    }

    /// The path of a job that the calling thread makes now, in the place called `name`:
    /// the jobs the thread is inside, and then the job itself.
    fn make(&self, name: usize) {
        PLACE.with(|place| {
            let depth = place.depth.get();
            for (mine, theirs) in self.jobs.iter().zip(&place.jobs).take(depth) {
                mine.store(theirs.get(), Relaxed);
            }
            if let Some(own) = self.jobs.get(depth) {
                own.store(name, Relaxed);
            }
            self.depth.store(depth + 1, Relaxed);
        });
    }

    /// The calling thread starts an index of this job: it is INSIDE the job until the
    /// value this gives is dropped.
    ///
    /// The job is the thread's own (it made it), or one the thread may take a seat of
    /// ([`At::may_take`]). Either way the job's path is the thread's own path and then
    /// more, so only the part below the thread's depth is written, and the way back is the
    /// depth alone.
    fn enter(&self) -> Inside {
        PLACE.with(|place| {
            let back = place.depth.get();
            let depth = self.depth.load(Relaxed);
            debug_assert!(
                depth > back,
                "an index of a job that is not below this thread"
            );
            debug_assert!(
                self.jobs
                    .iter()
                    .zip(&place.jobs)
                    .take(back)
                    .all(|(job, mine)| job.load(Relaxed) == mine.get()),
                "an index of a job of another tree"
            );
            for (mine, job) in place.jobs.iter().zip(&self.jobs).take(depth).skip(back) {
                mine.set(job.load(Relaxed));
            }
            place.depth.set(depth);
            Inside { back }
        })
    }
}

/// A thread inside a job, from the start of one of its indices to the index's return
/// (also when it unwinds): the drop puts the thread's place back.
struct Inside {
    /// The thread's depth before the index.
    back: usize,
}

impl Drop for Inside {
    fn drop(&mut self) {
        PLACE.with(|place| place.depth.set(self.back));
    }
}

/// Where a thread is, as far as the rule of help needs it.
#[derive(Clone, Copy, Default, PartialEq, Eq)]
struct At {
    /// The level of the thread's innermost job: 1 for a root, at most [`LEVELS`]; 0 for a
    /// thread in no job.
    depth: usize,
    /// That job: the one whose index the thread runs now. (0 for a thread in no job.)
    inside: usize,
}

impl At {
    /// A thread in no job: a parked worker, a thread outside every job.
    const NO_JOB: Self = Self {
        depth: 0,
        inside: 0,
    };

    /// Where the calling thread is: its innermost job and that job's level. `None`: the
    /// thread takes no seat at all while it waits, for one of two reasons.
    ///
    /// * It is deeper than [`LEVELS`]: the pool does not keep which job it is in.
    /// * Its innermost level is a call that a pool runs on its caller
    ///   ([`ON_THE_CALLER`]). Every job made from inside that call at this level was made
    ///   by this very thread, which came back from it only when it was over; so nothing
    ///   that lies below the call is open now. A seat of the job AROUND the call would be
    ///   a seat BESIDE it: that one could wait for what the call does after this wait.
    fn here() -> Option<Self> {
        PLACE.with(|place| {
            let depth = place.depth.get();
            if depth == 0 {
                return Some(Self::NO_JOB);
            }
            let inside = place.jobs.get(depth - 1)?.get();
            (inside & ON_THE_CALLER == 0).then_some(Self { depth, inside })
        })
    }

    /// **THE RULE OF HELP: whether a thread that is here may take a seat of the job at
    /// `path`.** A thread in no job: any job. A thread inside a job: only a job BELOW its
    /// innermost job J, which is a job that has J in its path at J's own depth. Never J
    /// itself, never a job it is inside, never a job of another tree or beside J.
    ///
    /// Why: what the pool makes a thread wait for then always lies DOWN the tree. A maker
    /// waits for seats of its own job, which it made from inside the job above (or from no
    /// job); a thread that took a seat while it waits has that seat on top of its frame,
    /// and the seat is of a job below its own. No wait of the pool points up or sideways,
    /// so the pool alone can close no ring of waits, whatever the jobs do.
    ///
    /// One read of the job's depth and one of its path is the whole test, because a job's
    /// name is its own for as long as it is open, and a job is open for as long as a job
    /// below it is.
    fn may_take(self, path: &Path) -> bool {
        // (A thread in a job is at most `LEVELS` deep here: `At::here` gives no other.)
        self.depth == 0
            || path.depth.load(Relaxed) > self.depth
                && path.jobs[self.depth - 1].load(Relaxed) == self.inside
    }
}

/// How many cells a map keeps the pieces of its output in.
const CELLS: usize = 64;

/// **The output of a map, cut in one piece for each worker, with no allocation**: the
/// pieces lie in a fixed number of cells on the caller's stack, one piece a cell on a pool
/// of up to [`CELLS`] workers and a run of pieces a cell on a larger one. `chunks_mut`
/// proves the pieces disjoint to the compiler, so the write side needs no unsafe at all.
struct Pieces<'a, B> {
    cells: [Mutex<Enumerate<ChunksMut<'a, B>>>; CELLS],
    /// Items in a piece (the last can have fewer).
    chunk: usize,
    /// Pieces in a cell.
    run: usize,
}

impl<'a, B> Pieces<'a, B> {
    /// `out` (not empty) in `workers` pieces of `out.len().div_ceil(workers)` items.
    fn cut(out: &'a mut [B], workers: usize) -> Self {
        let chunk = out.len().div_ceil(workers);
        let run = workers.div_ceil(CELLS);
        let mut runs = out.chunks_mut(chunk * run);
        Self {
            cells: std::array::from_fn(|_| {
                let run = runs.next().unwrap_or_default();
                Mutex::new(run.chunks_mut(chunk).enumerate())
            }),
            chunk,
            run,
        }
    }

    /// The piece for index `worker`, and where in the output it begins. `None` when the
    /// output has fewer pieces than the pool has workers. Each index asks once, so every
    /// piece is given out: up to [`CELLS`] workers index `w` gets piece `w`; on a larger
    /// pool the indices that share a cell get its pieces in the order they come. The lock
    /// is held for the asking only, never while the piece is filled.
    fn piece(&self, worker: usize) -> Option<(usize, &'a mut [B])> {
        let cell = worker / self.run;
        let (nth, piece) = lock(&self.cells[cell]).next()?;
        Some(((cell * self.run + nth) * self.chunk, piece))
    }
}

/// **A thread that looks for a seat.**
#[derive(Clone, Copy)]
struct Hand {
    /// A worker: the newest plain job it has dealt with. A job made under a later one is
    /// passed over (the worker's share of that plain job comes first). `None`: a thread
    /// that waits.
    seen: Option<u64>,
    at: At,
}

impl Hand {
    /// A worker of the pool between two seats: in no job.
    fn worker(seen: u64) -> Self {
        Self {
            seen: Some(seen),
            at: At::NO_JOB,
        }
    }

    /// Whether it may take a seat of the job in `slot`.
    fn may_take(self, slot: &Slot) -> bool {
        self.seen
            .is_none_or(|seen| slot.under.load(Relaxed) <= seen)
            && self.at.may_take(&slot.path)
    }
}

/// **A job lent to the pool's threads for the length of one call**: a thin pointer to the
/// maker's own `&Job`, which is a local of the maker's call. Null when nothing is lent.
///
/// The lifetime of the job is not in the type any more: [`call`](Self::call) is `unsafe`
/// and its contract is the one place that says when the pointer may be followed.
struct Lent(AtomicPtr<()>);

impl Lent {
    const fn nothing() -> Self {
        Self(AtomicPtr::new(std::ptr::null_mut()))
    }

    /// Lends `job`. The maker calls it before it gives out the first index, and calls
    /// [`take_back`](Self::take_back) after the last index has ended.
    fn lend(&self, job: &&Job<'_>) {
        self.0
            .store(std::ptr::from_ref(job).cast_mut().cast(), Release);
    }

    fn take_back(&self) {
        self.0.store(std::ptr::null_mut(), Release);
    }

    /// Calls `job(index, count)` of the job lent here.
    ///
    /// # Safety
    /// The calling thread HOLDS an index of the job that is lent here, and has not reported
    /// its end yet: a seat it claimed from the job's counter ([`Core::claim`]), or a share
    /// it took of the plain job under the pool's lock. Both are given out only between
    /// `lend` and the maker's wait, and the maker waits for the end of every index that
    /// was given out before it calls `take_back` and returns. So for the whole of this
    /// call the maker is still inside its own call: the `&Job` this points to is a live
    /// local of it, and what that borrows is alive too. Each of the two call sites shows
    /// in its own `SAFETY` note how it holds this.
    unsafe fn call(&self, index: usize, count: usize) {
        let job = self.0.load(Acquire).cast::<&Job<'_>>();
        debug_assert!(!job.is_null(), "an index of a job that is not lent");
        // SAFETY: by this function's contract the pointer was stored by `lend` from a
        // `&&Job` whose target is a live local of the maker's call, not written while the
        // job is lent; a `&Job` is `Copy`, so this reads it and moves nothing.
        let job: &Job<'_> = unsafe { *job };
        job(index, count);
    }
}

/// The bits of a slot's state word that count the seats nobody has taken yet.
const SEAT_BITS: u32 = 24;
const SEATS_LEFT: u64 = (1 << SEAT_BITS) - 1;
/// The most seats one open job holds. A call for more is run as several jobs in turn.
const MOST_SEATS: usize = 1 << SEAT_BITS;

/// **One place in the pool's list of open jobs.** Made in [`Pool::new`], used again and
/// again: a job takes a free slot when its call starts and gives it back before the call
/// returns. Alone on its cache lines, so two jobs do not slow each other.
#[repr(align(128))]
struct Slot {
    /// `use << 24 | seats nobody has taken yet`. A seat is taken by one compare-and-swap
    /// that lowers the count by one: the seat's number is the job's seats less the count
    /// it found, so no two threads ever get the same seat. The upper bits count the uses
    /// of the slot; they change when the slot is freed, so a thread that read the word for
    /// an earlier job cannot take a seat of a later one on what it read then (the order
    /// of help rests on that; memory safety does not, see [`Core::claim`]).
    state: AtomicU64,
    /// Seats that have not ended yet. The job is over when it is 0.
    left: AtomicUsize,
    /// The job's seats.
    seats: AtomicUsize,
    /// The job's number: lower is older.
    made: AtomicU64,
    /// The plain job that was the pool's newest when this job was made (its generation).
    /// A worker that has not dealt with that plain job yet takes no seat here: its own
    /// share of the plain job comes first.
    under: AtomicU64,
    /// Where the job is in the tree of jobs: which waiting threads may take its seats.
    path: Path,
    job: Lent,
    /// A seat of this job panicked, and `panic` holds the first.
    panicked: AtomicBool,
    panic: Mutex<Option<Payload>>,
    /// While the maker sleeps for the seats others hold: the use of the slot that is its
    /// job (the upper bits of `state`), so that a wake meant for an earlier job's maker
    /// cannot reach it.
    waits: Mutex<Option<u64>>,
    ended: Condvar,
}

impl Slot {
    fn new() -> Self {
        Self {
            state: AtomicU64::new(0),
            left: AtomicUsize::new(0),
            seats: AtomicUsize::new(0),
            made: AtomicU64::new(0),
            under: AtomicU64::new(0),
            path: Path::new(),
            job: Lent::nothing(),
            panicked: AtomicBool::new(false),
            panic: Mutex::new(None),
            waits: Mutex::new(None),
            ended: Condvar::new(),
        }
    }

    /// Keeps the first panic of the job's seats for its maker.
    fn keep(&self, panic: Payload) {
        let mut first = lock(&self.panic);
        if first.is_none() {
            *first = Some(panic);
            self.panicked.store(true, Release);
        } else {
            drop(first);
            forget_quietly(panic);
        }
    }

    /// A seat that another thread than the maker ran has ended (`used`: the use of the
    /// slot that the seat was claimed in). After the count is lowered the thread does not
    /// touch the job any more. The end of the job's last seat wakes its maker, if it
    /// sleeps for it, and nobody else: not the maker of a later job in this slot either.
    fn seat_ended(&self, used: u64) {
        if self.left.fetch_sub(1, SeqCst) == 1 {
            // (woken with the lock given up: the maker needs it first. Should a later job's
            // maker sleep here by then, it looks at its own count and sleeps on.)
            let sleeps = *lock(&self.waits) == Some(used);
            if sleeps {
                self.ended.notify_one();
            }
        }
    }

    /// Takes every seat nobody has taken, without running it: how many there were. (None
    /// in a normal run: the maker takes seats until none is left.)
    fn close(&self) -> usize {
        let mut state = self.state.load(SeqCst);
        loop {
            let left = state & SEATS_LEFT;
            if left == 0 {
                return 0;
            }
            match self
                .state
                .compare_exchange_weak(state, state & !SEATS_LEFT, SeqCst, SeqCst)
            {
                Ok(_) => return left as usize,
                Err(now) => state = now,
            }
        }
    }
}

/// A value alone on its cache lines.
#[repr(align(128))]
struct Apart<T>(T);

/// The open jobs of a pool, counted in the low bits of its book.
const OPEN_JOBS: u64 = (1 << 20) - 1;
/// The bit of the book that is set while a plain job holds the pool.
const PLAIN: u64 = 1 << 20;
/// Above it: the plain jobs so far (the low 43 bits of their count).
const GENERATION: u32 = 21;

/// Which jobs a pool holds.
struct Jobs {
    /// **The book**, one word: `plain jobs so far << 21 | a plain job holds the pool << 20
    /// | open jobs`. The pool is FREE when the low 21 bits are 0.
    ///
    /// One word, so that each of these is ONE step that no other thread can come between:
    /// a plain job takes the pool only when it is free, and tells its generation in the
    /// same step; an open job counts itself in, and learns in the same step whether a
    /// plain job holds the pool and which.
    book: AtomicU64,
    /// Open jobs made so far: a job's number is its age (lower is older).
    numbers: AtomicU64,
}

/// The plain job (`for_each_worker` or `for_some_workers` on a free pool): one at a time.
struct Plain {
    job: Lent,
    /// The number of the newest plain job (`Desk::generation`, readable with no lock).
    generation: AtomicU64,
    /// Where the plain job is in the tree of jobs (as [`Slot::path`]).
    path: Path,
}

struct Sleepers {
    /// Threads asleep that can take a seat: parked workers, and threads in `wait_helping`
    /// that have a place in the pool's table of sleeping threads.
    idle: AtomicUsize,
    /// Threads asleep in `wait_helping` and `wait_alone`.
    waiters: AtomicUsize,
    /// The count of wakes (`wake_waiters`, `wake_some_waiters`).
    wakes: AtomicU64,
}

struct Tally {
    list_full: AtomicU64,
    lent: AtomicU64,
    /// Threads woken one by one for seats of open jobs.
    wakes: AtomicU64,
}

/// What the pool's lock guards.
#[derive(Default)]
struct Desk {
    /// Bumped once for each plain job; a worker deals with each generation once.
    generation: u64,
    /// How the plain job is shared out. [`ALL`]: every worker runs it with its own
    /// index. Otherwise: `open` seats, indices `1..=open`, taken by the first workers to
    /// come, one each; the caller is 0.
    open: usize,
    /// Seats of the plain job taken so far.
    taken: usize,
    /// Set at shutdown so parked workers wake and exit.
    stop: bool,
    /// Workers that have started and reached the lock ([`Pool::new`] waits for all).
    started: usize,
    /// Workers asleep that nobody has told to wake.
    parked: usize,
    /// Workers told to wake that do not have the lock again yet. They are not sleepers any
    /// more: a wake spent on one of them would reach nobody ([`Desk::call`]).
    called: usize,
    /// Threads asleep in `wait_alone`, and threads in `wait_helping` that found the table
    /// below full.
    alone: usize,
    /// Waits in `wait_helping` that found the table below full.
    no_bed: u64,
    /// **The table of the threads asleep in `wait_helping`**, made with the pool: a bit
    /// for each bed, set while a thread lies in it.
    lying: Box<[u64]>,
    /// For each bed: who lies in it ([`Core::beds`] has the bed's condvar).
    sleepers: Box<[Sleeper]>,
}

/// A thread asleep in `wait_helping`, as the pool's lock guards it.
#[derive(Clone, Copy, Default)]
struct Sleeper {
    /// Where the thread is: which seats it may take, and whose `wake_some_waiters` is for
    /// it.
    at: At,
    /// Told to wake and not awake yet: it is not told a second time.
    woken: bool,
}

impl Desk {
    /// A free bed, taken for a thread that is `at`: its number. `None`: the table is full.
    fn lie_down(&mut self, at: At) -> Option<usize> {
        let (w, word) = self
            .lying
            .iter_mut()
            .enumerate()
            .find(|(_, word)| **word != u64::MAX)?;
        let bit = (!*word).trailing_zeros();
        *word |= 1 << bit;
        let bed = w * 64 + bit as usize;
        self.sleepers[bed] = Sleeper { at, woken: false };
        Some(bed)
    }

    fn get_up(&mut self, bed: usize) {
        self.lying[bed / 64] &= !(1 << (bed % 64));
    }

    /// CALLS at most `most` of the parked workers: how many. They leave the count of
    /// sleepers here, under the lock, and the caller wakes that many when it has given the
    /// lock up. If they left it only when they wake, the next maker would count a worker
    /// that is on its way to something else (its share of a plain job), spend its wake on
    /// it, and leave a thread asleep beside an open seat.
    ///
    /// Which worker answers a call does not matter: `parked + called` is the number of
    /// workers between going to sleep and having the lock again.
    fn call(&mut self, most: usize) -> usize {
        let many = most.min(self.parked);
        self.parked -= many;
        self.called += many;
        many
    }

    /// A worker that slept has the lock again: called, or awake by itself.
    fn answer(&mut self) {
        if self.called > 0 {
            self.called -= 1;
        } else {
            self.parked -= 1;
        }
    }

    /// TELLS at most `most` of the sleeping threads that `whom` picks, each once: a bit for
    /// each bed told, and how many. It goes through the table's words `from..from + TOLD`.
    /// The caller wakes them when it has given the lock up ([`Core::wake_told`]). A thread
    /// that was told and is not awake yet is passed over (it asks its `ready` and looks for
    /// a seat when it has the lock again, which is after this).
    fn tell(
        &mut self,
        from: usize,
        most: usize,
        whom: impl Fn(At) -> bool,
    ) -> ([u64; TOLD], usize) {
        let (mut told, mut many) = ([0; TOLD], 0);
        for (w, told) in (from..self.lying.len()).zip(&mut told) {
            let mut bits = self.lying[w];
            while bits != 0 && many < most {
                let bit = bits.trailing_zeros();
                bits &= bits - 1;
                let sleeper = &mut self.sleepers[w * 64 + bit as usize];
                if !sleeper.woken && whom(sleeper.at) {
                    sleeper.woken = true;
                    *told |= 1 << bit;
                    many += 1;
                }
            }
        }
        (told, many)
    }
}

/// The words of the table of sleeping threads that one hold of the pool's lock goes
/// through (64 beds a word: enough at once for a pool of up to 120 workers).
const TOLD: usize = 4;

/// `Desk::open` of a plain job that every worker runs.
const ALL: usize = usize::MAX;

/// The reports of the plain job's workers: how many have finished, and the first panic.
#[derive(Default)]
struct Done {
    finished: usize,
    panic: Option<Payload>,
}

/// What the pool and its workers share.
struct Core {
    workers: usize,
    /// The list of open jobs.
    slots: Box<[Slot]>,
    /// A bit for each slot: set while the slot is free.
    free: Box<[Apart<AtomicU64>]>,
    /// A bit for each slot: set while it holds a job that may have a seat left.
    open: Box<[Apart<AtomicU64>]>,
    jobs: Apart<Jobs>,
    plain: Apart<Plain>,
    sleepers: Apart<Sleepers>,
    tally: Apart<Tally>,
    desk: Mutex<Desk>,
    /// Where the workers sleep.
    parked: Condvar,
    /// Where the threads in `wait_helping` sleep: a bed each ([`Desk::lying`]), so that a
    /// wake reaches the thread it is meant for and no other.
    beds: Box<[Condvar]>,
    /// Where threads in `wait_alone` sleep.
    alone: Condvar,
    /// Where `Pool::new` waits for the workers to start.
    started: Condvar,
    done: Mutex<Done>,
    reported: Condvar,
}

/// The pool held by one plain job, from its start to its end (also when it unwinds): the
/// pool counts as busy for that time.
struct Turn<'a>(&'a Core);

impl Drop for Turn<'_> {
    fn drop(&mut self) {
        self.0.jobs.0.book.fetch_sub(PLAIN, SeqCst);
    }
}

impl Core {
    /// The calling thread runs indices of a job of this pool ON ITSELF, with no place for
    /// the job in the list: it is inside a call of this pool until the value this gives is
    /// dropped. One more level of where the thread is, named by the pool
    /// ([`ON_THE_CALLER`]).
    fn on_itself(&self) -> Inside {
        let level = name(self) | ON_THE_CALLER;
        PLACE.with(|place| {
            let back = place.depth.get();
            if let Some(here) = place.jobs.get(back) {
                here.set(level);
            }
            place.depth.set(back + 1);
            Inside { back }
        })
    }

    /// `f()` on the calling thread, as the one index of a job of this pool.
    fn alone<R>(&self, f: impl FnOnce() -> R) -> R {
        let _inside = self.on_itself();
        f()
    }

    /// `job(i, count)` for every `i` in `0..count` on the calling thread, one after
    /// another. A panic in an index is held until the last index has run and raised then
    /// (the first one, when there are more), as a job on the pool's threads does.
    fn on_the_caller(&self, count: usize, job: &Job<'_>) {
        let inside = self.on_itself();
        let mut first = None;
        for i in 0..count {
            if let Err(p) = catch_unwind(AssertUnwindSafe(|| job(i, count))) {
                match first {
                    None => first = Some(p),
                    Some(_) => forget_quietly(p),
                }
            }
        }
        drop(inside);
        if let Some(p) = first {
            resume_unwind(p);
        }
    }

    /// Whether the calling thread is inside a call of this pool ([`Pool::inside`]).
    fn inside(&self) -> bool {
        let list = self.slots.as_ptr_range();
        let (first, end) = (list.start.addr(), list.end.addr());
        let (plain, on_the_caller) = (name(&self.plain), name(self) | ON_THE_CALLER);
        PLACE.with(|place| {
            let depth = place.depth.get();
            depth > LEVELS
                || place.jobs[..depth].iter().any(|level| {
                    let level = level.get();
                    level == plain || level == on_the_caller || (first..end).contains(&level)
                })
        })
    }

    fn new(workers: usize, open_jobs: usize) -> Self {
        let beds = (2 * workers + 16).next_multiple_of(64);
        let words = open_jobs.div_ceil(64);
        let free = (0..words)
            .map(|w| {
                let slots = (open_jobs - w * 64).min(64);
                Apart(AtomicU64::new(if slots == 64 {
                    u64::MAX
                } else {
                    (1 << slots) - 1
                }))
            })
            .collect();
        Self {
            workers,
            slots: (0..open_jobs).map(|_| Slot::new()).collect(),
            free,
            open: (0..words).map(|_| Apart(AtomicU64::new(0))).collect(),
            jobs: Apart(Jobs {
                book: AtomicU64::new(0),
                numbers: AtomicU64::new(0),
            }),
            plain: Apart(Plain {
                job: Lent::nothing(),
                generation: AtomicU64::new(0),
                path: Path::new(),
            }),
            sleepers: Apart(Sleepers {
                idle: AtomicUsize::new(0),
                waiters: AtomicUsize::new(0),
                wakes: AtomicU64::new(0),
            }),
            tally: Apart(Tally {
                list_full: AtomicU64::new(0),
                lent: AtomicU64::new(0),
                wakes: AtomicU64::new(0),
            }),
            desk: Mutex::new(Desk {
                lying: vec![0; beds / 64].into(),
                sleepers: vec![Sleeper::default(); beds].into(),
                ..Desk::default()
            }),
            parked: Condvar::new(),
            beds: (0..beds).map(|_| Condvar::new()).collect(),
            alone: Condvar::new(),
            started: Condvar::new(),
            done: Mutex::new(Done::default()),
            reported: Condvar::new(),
        }
    }

    /// The pool for one plain job, if it is free now: no job of either kind is open. The
    /// same step counts the plain job in the book, so every open job that counts itself in
    /// from now on knows that it is made under this plain job (see [`Core::seats`]).
    fn turn(&self) -> Option<Turn<'_>> {
        let mut book = self.jobs.0.book.load(SeqCst);
        loop {
            if book & (PLAIN | OPEN_JOBS) != 0 {
                return None;
            }
            let mine = book.wrapping_add(1 << GENERATION) | PLAIN;
            match self
                .jobs
                .0
                .book
                .compare_exchange(book, mine, SeqCst, SeqCst)
            {
                Ok(_) => return Some(Turn(self)),
                // (the book moved: a job was opened, or one was opened and has ended)
                Err(now) => book = now,
            }
        }
    }

    /// **The plain job**: `count` is the workers (every worker its own index, the caller
    /// none) when `all`, else the indices (the caller 0, a worker each for `1..count`).
    /// The caller holds the pool's [`Turn`], so no open job and no other plain job is
    /// there when it starts.
    fn plain(&self, _turn: &Turn<'_>, count: usize, all: bool, job: &Job<'_>) {
        let woken = if all { count } else { count - 1 };
        *lock(&self.done) = Done::default();
        // The job is lent from here to `take_back` below. Between the two, nothing in this
        // function can unwind: the caller's own index is caught, and the locks ignore
        // poison. The wait in the middle is what keeps `job` alive for the workers.
        self.plain.0.job.lend(&job);
        self.plain.0.path.make(name(&self.plain));
        let (broadcast, called) = {
            let mut desk = lock(&self.desk);
            desk.generation += 1;
            self.plain.0.generation.store(desk.generation, SeqCst);
            desk.open = if all { ALL } else { woken };
            desk.taken = 0;
            // (read after the generation is told, see below)
            let opened_meanwhile = self.jobs.0.book.load(SeqCst) & OPEN_JOBS != 0;
            let broadcast = all || 2 * woken >= self.workers || opened_meanwhile;
            let called = desk.call(if broadcast { usize::MAX } else { woken });
            if all {
                // A job for EVERY worker is told with the lock still held, as it always was.
                // Told after it, the empty call on 32 workers took 2.4 times as long on a
                // loaded machine (395 us against 164, `examples/pool_cores.rs`): the woken
                // workers then go to other cores and each waits there for its turn, where
                // they otherwise come one after another on the caller's. (Long shares gain
                // by it, short ones lose, and this verb is for both.)
                self.wake_called(broadcast, called);
                (broadcast, 0)
            } else {
                (broadcast, called)
            }
        };
        // The other wakes go out after the lock is released, so the first woken workers can
        // take their seats while the rest are still being woken. A worker that is not
        // parked yet takes its share when it gets to the lock. When most of the pool is
        // wanted, one broadcast is cheaper than a wake per seat; the workers that find no
        // seat park again. And when another thread has opened a job since this one took
        // the pool, every worker is woken: one that was woken for that job's seats before
        // the lines above could not take them yet (its share of this job comes first) and
        // has gone back to sleep.
        self.wake_called(broadcast, called);
        // The caller is index 0 of `for_some_workers`. Its panic is held until the woken
        // workers are done, because they still use `job`.
        let mine = if all {
            Ok(())
        } else {
            let _inside = self.plain.0.path.enter();
            catch_unwind(AssertUnwindSafe(|| job(0, count)))
        };
        // NOT optional: this wait is the lifetime guarantee behind `Lent::call`. A share is
        // taken under the pool's lock, one for each report awaited here, so when all have
        // reported no worker holds one and none can take one.
        let mut done = lock(&self.done);
        while done.finished < woken {
            done = sleep(&self.reported, done);
        }
        debug_assert_eq!(done.finished, woken, "a worker reported twice");
        let theirs = done.panic.take();
        drop(done);
        self.plain.0.job.take_back();
        match (mine, theirs) {
            (Err(p), theirs) => {
                theirs.into_iter().for_each(forget_quietly);
                resume_unwind(p);
            }
            (Ok(()), Some(p)) => resume_unwind(p),
            (Ok(()), None) => {}
        }
    }

    /// A free slot of the list, taken.
    fn take_slot(&self) -> Option<usize> {
        for (w, word) in self.free.iter().enumerate() {
            let mut bits = word.0.load(Relaxed);
            while bits != 0 {
                let bit = bits.trailing_zeros();
                match word
                    .0
                    .compare_exchange_weak(bits, bits & !(1 << bit), SeqCst, Relaxed)
                {
                    Ok(_) => return Some(w * 64 + bit as usize),
                    Err(now) => bits = now,
                }
            }
        }
        None
    }

    /// **An open job** of `n` seats (2 at least, [`MOST_SEATS`] at most): the body of
    /// every making verb that does not run a plain job.
    fn seats(&self, n: usize, job: &Job<'_>) {
        debug_assert!((2..=MOST_SEATS).contains(&n), "{n} seats");
        let Some(at) = self.take_slot() else {
            // The list is full: sound without it, only not spread.
            self.tally.0.list_full.fetch_add(1, Relaxed);
            return self.on_the_caller(n, job);
        };
        let slot = &self.slots[at];
        // Counted in: from this step to the end of the job no plain job can take the pool.
        let before = self.jobs.0.book.fetch_add(1, SeqCst);
        let on_a_free_pool = before & (PLAIN | OPEN_JOBS) == 0;
        // The plain job that holds the pool, if one does: a worker deals with it before
        // it takes a seat here. The book showed the low bits of its generation; the whole
        // number is the one the pool has told, or the next one (when that plain job has
        // taken the pool and not told its generation yet: no other can come between).
        let under = if before & PLAIN == 0 {
            0
        } else {
            let told = self.plain.0.generation.load(SeqCst);
            if (told ^ (before >> GENERATION)) << GENERATION == 0 {
                told
            } else {
                told + 1
            }
        };
        slot.made
            .store(self.jobs.0.numbers.fetch_add(1, Relaxed), Relaxed);
        slot.under.store(under, Relaxed);
        slot.path.make(name(slot));
        slot.seats.store(n, Relaxed);
        slot.left.store(n, Relaxed);
        slot.job.lend(&job);
        // From here the job is OPEN, and `open` ends it on every way out of this function:
        // it waits for every seat that was given out before the job is taken back.
        let used = slot.state.load(Relaxed) & !SEATS_LEFT;
        let mut open = Open {
            core: self,
            at,
            used,
            ran: 0,
            over: false,
        };
        // Seat 0 is the maker's; the seats `1..n` go out in this one store.
        slot.state.store(used | (n as u64 - 1), SeqCst);
        self.open[at / 64].0.fetch_or(1 << (at % 64), SeqCst);
        self.wake_for_seats(&slot.path, n - 1, on_a_free_pool);
        {
            // The maker is inside its own job while it runs its seats, and only then: when
            // it waits for the seats others hold (`Open::end`) it is where it was before.
            let _inside = slot.path.enter();
            let mut seat = 0;
            loop {
                if let Err(p) = catch_unwind(AssertUnwindSafe(|| job(seat, n))) {
                    slot.keep(p);
                }
                open.ran += 1;
                match self.claim_own(at, n) {
                    Some(next) => seat = next,
                    None => break,
                }
            }
        }
        if let Some(p) = open.end() {
            resume_unwind(p);
        }
    }

    /// The maker's next seat of its own job in slot `at`, if nobody took it.
    fn claim_own(&self, at: usize, n: usize) -> Option<usize> {
        let slot = &self.slots[at];
        let mut state = slot.state.load(SeqCst);
        loop {
            let left = state & SEATS_LEFT;
            if left == 0 {
                return None;
            }
            match slot
                .state
                .compare_exchange_weak(state, state - 1, SeqCst, SeqCst)
            {
                Ok(_) => {
                    if left == 1 {
                        self.open[at / 64].0.fetch_and(!(1 << (at % 64)), SeqCst);
                    }
                    return Some(n - left as usize);
                }
                Err(now) => state = now,
            }
        }
    }

    /// Wakes sleeping hands for the `others` seats that the new job at `path` leaves to
    /// them: one for each seat, and no more than sleep and MAY take a seat of this job.
    /// The parked workers first (a worker has no frame of its own under the seat), then
    /// the threads asleep in `wait_helping` that the rule of help lets take it
    /// ([`At::may_take`]). A thread that may not take a seat of this job is not woken.
    /// `on_a_free_pool`: the job was made on a free pool, and may wake all parked workers
    /// at once when it wants half of them or more (as the plain job does).
    ///
    /// No seat is slept through: a hand on its way to sleep counts itself in `idle` and
    /// THEN looks once more for a seat it may take (under the lock); the maker stores its
    /// seats and THEN reads `idle`. So the hand sees the seats, or the maker sees the hand
    /// and takes the lock, which it gets only when the hand sleeps, and then the hand is
    /// among the parked or in the table. And no wake goes to a thread that was told before
    /// and is only not awake yet, for that one may be on its way to something else: a
    /// parked worker leaves the count when it is called ([`Desk::call`]), a thread in the
    /// table is marked ([`Desk::tell`]). (One wake can still come to nothing: a thread
    /// told in `wait_helping` whose `ready` holds by then goes its way without the seat.
    /// The job ends all the same: its maker takes every seat nobody came for.)
    ///
    /// Whom to wake is settled under the lock, and the wakes go out when it is given up: a
    /// thread that wakes needs the lock first. Woken under it, it would sleep again at the
    /// lock, and the maker would pay a second system call to hand the lock on. (With the
    /// wakes under the lock a job of two empty seats cost 3.2 us, and 1.8 us in 0.2.1.)
    fn wake_for_seats(&self, path: &Path, others: usize, on_a_free_pool: bool) {
        if self.sleepers.0.idle.load(SeqCst) == 0 {
            return;
        }
        let may_take = |at: At| at.may_take(path);
        let broadcast = on_a_free_pool && 2 * others >= self.workers;
        let (called, left, (told, mut waiting)) = {
            let mut desk = lock(&self.desk);
            let called = desk.call(if broadcast { usize::MAX } else { others });
            let left = others.saturating_sub(called);
            (called, left, desk.tell(0, left, may_take))
        };
        self.wake_called(broadcast, called);
        self.wake_told(0, told);
        waiting += self.wake_beds(TOLD, left - waiting, may_take);
        let one_by_one = waiting + if broadcast { 0 } else { called };
        self.tally.0.wakes.fetch_add(one_by_one as u64, Relaxed);
    }

    /// Wakes the `called` workers that [`Desk::call`] called, with the lock given up (a plain
    /// job for every worker does it with the lock held, see [`Core::plain`]).
    /// `broadcast`: those were all that slept.
    fn wake_called(&self, broadcast: bool, called: usize) {
        if broadcast && called > 0 {
            self.parked.notify_all();
        } else {
            for _ in 0..called {
                self.parked.notify_one();
            }
        }
    }

    /// Wakes the threads in the beds that [`Desk::tell`] told, with the lock given up.
    /// The threads slept when they were told, so the wake reaches them. (A told thread that
    /// woke by itself meanwhile may have left its bed to another: that one then asks its
    /// `ready` once more than it had to.)
    fn wake_told(&self, from: usize, told: [u64; TOLD]) {
        for (w, mut bits) in told.into_iter().enumerate() {
            while bits != 0 {
                self.beds[(from + w) * 64 + bits.trailing_zeros() as usize].notify_one();
                bits &= bits - 1;
            }
        }
    }

    /// Wakes at most `most` of the threads asleep in `wait_helping` that `whom` picks, in
    /// the table's words `from..`: how many.
    fn wake_beds(&self, from: usize, most: usize, whom: impl Fn(At) -> bool) -> usize {
        let mut woken = 0;
        for from in (from..self.beds.len() / 64).step_by(TOLD) {
            if woken == most {
                break;
            }
            let (told, many) = lock(&self.desk).tell(from, most - woken, &whom);
            self.wake_told(from, told);
            woken += many;
        }
        woken
    }

    /// The oldest open job that has a seat left which `hand` may take: its slot and the
    /// state word read there.
    ///
    /// What is read of a job after its state word (under which plain job it was made,
    /// where it is in the tree, its number) is that job's if the word is still there when
    /// the seat is taken ([`claim`](Self::claim)): those are written before the job is
    /// given out and not again before the slot has a later job, which has another word.
    fn oldest(&self, hand: Hand) -> Option<(usize, u64)> {
        let mut best: Option<(u64, usize, u64)> = None;
        for (w, word) in self.open.iter().enumerate() {
            let mut bits = word.0.load(SeqCst);
            while bits != 0 {
                let at = w * 64 + bits.trailing_zeros() as usize;
                bits &= bits - 1;
                let slot = &self.slots[at];
                let state = slot.state.load(SeqCst);
                if state & SEATS_LEFT == 0 {
                    continue;
                }
                if !hand.may_take(slot) {
                    continue;
                }
                let made = slot.made.load(Relaxed);
                if best.is_none_or(|(oldest, ..)| made < oldest) {
                    best = Some((made, at, state));
                }
            }
        }
        best.map(|(_, at, state)| (at, state))
    }

    /// **One seat for a hand**: of the oldest open job that has a seat left which the
    /// hand may take. Gives the slot and its use, the seat and the job's seats.
    ///
    /// The seat is this thread's alone: the compare-and-swap lowers the count of seats
    /// left by one, and the seat's number is the job's seats less the count it found.
    /// And the job it belongs to is the one in the slot at the moment of the swap, which
    /// is open then (its count was not 0) and stays open until this seat has ended: so
    /// what the thread reads from the slot after the swap (the seats, the job) is that
    /// job's, also if the word it read first was an earlier job's with the same bits.
    ///
    /// That is what memory safety rests on. WHICH job a hand takes (the rule of help, the
    /// oldest first) rests on more: on the word being the same job's at the look and at
    /// the swap. The upper 40 bits of the word count the uses of the slot, so that fails
    /// only if the slot is used 2^40 times between the two, with the same count of seats
    /// left at the end.
    fn claim(&self, hand: Hand) -> Option<Claim> {
        loop {
            let (at, state) = self.oldest(hand)?;
            if let Some((seat, seats)) = self.take(at, state) {
                return Some(Claim {
                    at,
                    used: state & !SEATS_LEFT,
                    seat,
                    seats,
                    hand,
                });
            }
        }
    }

    /// Takes a seat of the job in slot `at`, IF the slot still holds the word `state` that
    /// was read there when the job was looked at: the seat's number and the job's seats.
    /// One compare-and-swap against that very word, never against a word read again: this
    /// is what ties the claim to the check. `None`: another thread took a seat meanwhile,
    /// or the job is over (then the slot has another use count, whatever is in it now).
    fn take(&self, at: usize, state: u64) -> Option<(usize, usize)> {
        let slot = &self.slots[at];
        slot.state
            .compare_exchange(state, state - 1, SeqCst, SeqCst)
            .ok()?;
        let left = (state & SEATS_LEFT) as usize;
        if left == 1 {
            self.open[at / 64].0.fetch_and(!(1 << (at % 64)), SeqCst);
        }
        let seats = slot.seats.load(Relaxed);
        Some((seats - left, seats))
    }

    /// Runs a seat a hand claimed ([`claim`](Self::claim)), and reports its end.
    fn run_seat(&self, claim: Claim) {
        let Claim {
            at,
            used,
            seat,
            seats,
            hand,
        } = claim;
        let slot = &self.slots[at];
        let ran = catch_unwind(AssertUnwindSafe(|| {
            // (The pool's own checks, in debug builds, stand inside the catch: one that
            // fails reaches the job's maker as this seat's panic. Outside it the seat would
            // never be reported and the maker would wait for ever.)
            debug_assert!(seat < seats, "seat {seat} of {seats}");
            debug_assert!(slot.left.load(SeqCst) > 0, "a seat of a job that is over");
            debug_assert_eq!(
                slot.state.load(SeqCst) & !SEATS_LEFT,
                used,
                "a seat of a job that is not in its slot"
            );
            debug_assert!(hand.may_take(slot), "a seat this thread may not take");
            // The thread is inside the job from here to the end of the seat.
            let _inside = slot.path.enter();
            // SAFETY: this thread claimed seat `seat` of the job in `slot` from the job's
            // counter and has not reported its end (`seat_ended` below is the report), so
            // the maker still waits in `Open::end` and the job is lent.
            unsafe { slot.job.call(seat, seats) }
        }));
        if let Err(p) = ran {
            slot.keep(p);
        }
        slot.seat_ended(used);
    }

    /// One seat that `hand` may take, run on this thread: whether there was one.
    fn help(&self, hand: Hand) -> bool {
        match self.claim(hand) {
            Some(claim) => {
                self.run_seat(claim);
                true
            }
            None => false,
        }
    }
}

/// A seat a hand took from a job's counter.
struct Claim {
    /// The job's slot.
    at: usize,
    /// The use of the slot that is the job (the upper bits of its state word).
    used: u64,
    seat: usize,
    /// The job's seats.
    seats: usize,
    /// Who took it (for the check in a debug build that it was allowed to).
    hand: Hand,
}

/// **An open job, from the store that gives its seats out to its end.** Its drop ends the
/// job on every way out of [`Core::seats`], also an unwind nobody expects: no thread is in
/// the job, and none can come into it, when the maker's call is left.
struct Open<'a> {
    core: &'a Core,
    at: usize,
    /// The use of the slot that is this job (the upper bits of its state word).
    used: u64,
    /// Seats the maker ran to their end.
    ran: usize,
    over: bool,
}

impl Open<'_> {
    /// Waits for the seats others hold, gives the slot back, and hands out the first panic
    /// of the job's seats.
    fn end(&mut self) -> Option<Payload> {
        if self.over {
            return None;
        }
        self.over = true;
        let (core, at) = (self.core, self.at);
        let slot = &core.slots[at];
        let n = slot.seats.load(Relaxed);
        // Seats nobody took and the maker did not reach: none unless this call unwinds.
        // (Whoever takes a job's last seat takes the job out of the scan of open jobs.)
        let unreached = slot.close();
        if unreached > 0 {
            core.open[at / 64].0.fetch_and(!(1 << (at % 64)), SeqCst);
        }
        let gone = self.ran + unreached;
        // NOT optional: this wait is the lifetime guarantee behind `Lent::call`. `left`
        // counts the seats not ended; a seat is taken only from the job's counter, which
        // is at 0 now, so when `left` is 0 no thread holds a seat and none can take one.
        if slot.left.fetch_sub(gone, SeqCst) != gone {
            let mut waits = lock(&slot.waits);
            while slot.left.load(SeqCst) != 0 {
                *waits = Some(self.used);
                waits = sleep(&slot.ended, waits);
            }
            *waits = None;
        }
        slot.job.take_back();
        let panic = if slot.panicked.load(Acquire) {
            slot.panicked.store(false, Release);
            lock(&slot.panic).take()
        } else {
            None
        };
        let lent = n - gone;
        if lent > 0 {
            core.tally.0.lent.fetch_add(lent as u64, Relaxed);
        }
        // Counted out, and then the slot is free again, as a new use. (In this order, so
        // that the book never counts more open jobs than the list has slots.)
        core.jobs.0.book.fetch_sub(1, SeqCst);
        slot.state
            .store(self.used.wrapping_add(1 << SEAT_BITS), SeqCst);
        core.free[at / 64].0.fetch_or(1 << (at % 64), SeqCst);
        panic
    }
}

impl Drop for Open<'_> {
    fn drop(&mut self) {
        if let Some(p) = self.end() {
            forget_quietly(p);
        }
    }
}

/// What a worker does from its start to the pool's end.
fn work(core: &Core, w: usize) {
    {
        lock(&core.desk).started += 1;
        core.started.notify_all();
    }
    // The newest plain job this worker has dealt with.
    let mut seen: u64 = 0;
    loop {
        // Seats of open jobs, the oldest first, with no lock. A plain job this worker has
        // not dealt with goes first.
        while core.plain.0.generation.load(SeqCst) == seen {
            let Some(claim) = core.claim(Hand::worker(seen)) else {
                break;
            };
            core.run_seat(claim);
        }
        // Under the lock: this worker's share of a new plain job, or sleep.
        let share = {
            let mut desk = lock(&core.desk);
            loop {
                if desk.stop {
                    return;
                }
                if desk.generation != seen {
                    seen = desk.generation;
                    if desk.open == ALL {
                        break Some((w, core.workers));
                    }
                    if desk.taken < desk.open {
                        desk.taken += 1;
                        break Some((desk.taken, desk.open + 1));
                    }
                    // Every seat of that plain job is taken: nothing of it for this
                    // worker, and it reports nothing for it.
                }
                // On the way to sleep: counted first, then one more look for a seat (see
                // `wake_for_seats`).
                desk.parked += 1;
                core.sleepers.0.idle.fetch_add(1, SeqCst);
                let seat = core.oldest(Hand::worker(seen)).is_some();
                if seat {
                    desk.parked -= 1;
                } else {
                    desk = sleep(&core.parked, desk);
                    desk.answer();
                }
                core.sleepers.0.idle.fetch_sub(1, SeqCst);
                if seat {
                    // It is taken with no lock.
                    break None;
                }
                // Awake again, and round again with the lock still held: for the end of the
                // pool, a plain job or a seat. A worker that comes too late for its seat
                // is asleep again after this one hold.
            }
        };
        if let Some((index, count)) = share {
            // CAUGHT, and this is not defensive dressing: without it a panicking job never
            // reaches the report below, the caller waits on the condvar forever, and the
            // failure presents as a HANG rather than an error. `thread::scope` (which
            // `gatling_forkjoin` uses) propagates panics on join for free; a parked pool
            // has to do it itself.
            let inside = core.plain.0.path.enter();
            let ran = catch_unwind(AssertUnwindSafe(|| {
                // SAFETY: this worker took a share of the plain job of generation `seen`
                // under the pool's lock and has not reported it (the report is below), so
                // the maker still waits in `Core::plain` and the job is lent.
                unsafe { core.plain.0.job.call(index, count) }
            }));
            drop(inside);
            let mut done = lock(&core.done);
            done.finished += 1;
            // (the first panic is kept for the caller; a later one is dropped, off the lock)
            let later = match ran {
                Err(p) if done.panic.is_none() => {
                    done.panic = Some(p);
                    None
                }
                Err(p) => Some(p),
                Ok(()) => None,
            };
            drop(done);
            core.reported.notify_all();
            later.into_iter().for_each(forget_quietly);
        }
    }
}

/// **A pool of parked workers**, spawned once and reused for every call.
pub struct Pool {
    workers: usize,
    core: Arc<Core>,
    handles: Vec<std::thread::JoinHandle<()>>,
}

/// What [`Pool::try_for_some_workers`] and [`Pool::try_for_each_worker`] say when a job of
/// the pool is open: nothing was run.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Busy;

impl std::fmt::Display for Busy {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("a job of this pool is open: no thread for each index, nothing was run")
    }
}

impl std::error::Error for Busy {}

/// Counts of one [`Pool`] since it was made ([`Pool::counts`]).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Counts {
    /// Open jobs put in the list.
    pub open_jobs: u64,
    /// Calls that found the list full and ran every seat on their own thread.
    pub list_full: u64,
    /// Seats of open jobs that a thread other than their maker ran.
    pub lent: u64,
    /// Threads woken one by one for seats of open jobs: for each job made on a busy pool
    /// at most `min(seats - 1, sleepers that may take its seats)`. (The one broadcast of a
    /// job made on a free pool that wants half the workers or more is not counted here.)
    pub wakes: u64,
    /// Waits in [`wait_helping`](Pool::wait_helping) that found the pool's table of
    /// sleeping threads full and slept as [`wait_alone`](Pool::wait_alone) does.
    pub no_bed: u64,
    /// Not a count since the pool was made, but the state now: the threads asleep in
    /// [`wait_helping`](Pool::wait_helping) and [`wait_alone`](Pool::wait_alone) on this
    /// pool at this moment. (A test waits for it where it must know that a thread sleeps.)
    pub waiting: usize,
}

/// The most jobs a pool's list holds, whatever is asked for.
const MOST_OPEN_JOBS: usize = 1 << 16;

impl Pool {
    /// Spawn `workers` parked threads (`0` => one per core) and return when every one
    /// of them has started. A pool of one spawns nothing and runs every call inline on
    /// the caller.
    ///
    /// Everything the pool will ever need is made here: the threads, the list of open jobs
    /// (room for `4 * workers` jobs open at the same time, at least 16) and the table of
    /// the threads asleep in [`wait_helping`](Self::wait_helping). After this a job starts
    /// no thread and allocates nothing, and neither do the waits and the wakes.
    #[must_use]
    pub fn new(workers: usize) -> Self {
        let workers = Self::resolve(workers);
        Self::make(workers, (4 * workers).max(16))
    }

    /// As [`new`](Self::new), with room for `open_jobs` jobs open at the same time (at
    /// least 1). A job is open from its call to its return, so the room a program needs
    /// is its threads times the depth of its jobs inside jobs. A call that finds the list
    /// full is sound all the same: it runs every seat on its own thread.
    #[must_use]
    pub fn with_open_jobs(workers: usize, open_jobs: usize) -> Self {
        Self::make(Self::resolve(workers), open_jobs.clamp(1, MOST_OPEN_JOBS))
    }

    fn resolve(workers: usize) -> usize {
        if workers == 0 {
            crate::gatling_forkjoin::default_workers()
        } else {
            workers.max(1)
        }
    }

    fn make(workers: usize, open_jobs: usize) -> Self {
        // One worker means the caller does the work itself — spawning a thread to hand
        // the job straight back is the exact waste this module exists to remove. This is
        // also the wasm arm: `available_parallelism` is unsupported there, so
        // `default_workers()` is 1 and no thread is ever created. Such a pool puts no job
        // in a list, so it keeps none.
        let threads = if workers > 1 { workers } else { 0 };
        let core = Arc::new(Core::new(workers, if threads > 0 { open_jobs } else { 0 }));
        let handles = (0..threads)
            .map(|w| {
                let core = Arc::clone(&core);
                std::thread::spawn(move || work(&core, w))
            })
            .collect();
        // Ready only when every worker has started: what a thread's own start-up does
        // (the runtime's setup, which allocates) then never runs beside a job.
        let mut desk = lock(&core.desk);
        while desk.started < threads {
            desk = sleep(&core.started, desk);
        }
        drop(desk);
        Self {
            workers,
            core,
            handles,
        }
    }

    /// The number of workers actually parked (1 => everything runs inline).
    #[must_use]
    pub fn workers(&self) -> usize {
        self.workers
    }

    /// How many jobs can be open at the same time: the length of the list made in
    /// [`new`](Self::new). 0 for a pool of one, which runs every call on its caller.
    #[must_use]
    pub fn open_jobs(&self) -> usize {
        self.core.slots.len()
    }

    /// **Whether the calling thread is inside a job of THIS pool**: it runs an index of a
    /// job that was made on this pool, or an index of a job (on any pool) that was made,
    /// at any depth, from inside one. One read of the thread's own place: no lock, no
    /// atomic.
    ///
    /// It is the one bit a GATE of the caller's own needs. A caller that wants every
    /// thread of the pool for its top-level jobs, one job at a time, puts a lock of its
    /// own around its top-level calls; a call that comes from INSIDE a job of the pool
    /// must not wait at that lock (the job above it holds it). [`Busy`] cannot tell the
    /// two apart; this can:
    ///
    /// ```
    /// use gatling::gatling_map::Pool;
    /// use std::sync::Mutex;
    /// fn run(pool: &Pool, gate: &Mutex<()>, n: usize, job: &(dyn Fn(usize, usize) + Sync)) {
    ///     if pool.inside() {
    ///         pool.for_some_seats(n, job); // from inside: one more open job
    ///     } else {
    ///         let _turn = gate.lock().unwrap(); // top level: in turn, then every thread
    ///         pool.for_some_workers(n, job);
    ///     }
    /// }
    /// let (pool, gate) = (Pool::new(4), Mutex::new(()));
    /// run(&pool, &gate, 4, &|_, _| run(&pool, &gate, 2, &|_, _| {}));
    /// ```
    ///
    /// * True in every index of every job of this pool, whichever way the pool ran it:
    ///   an index of a plain job, a seat (on its maker or on a hand), and an index the
    ///   pool ran on its caller with no job in the list (a job of one index, a pool of
    ///   one worker, a full list). So a gated call that the pool happens to run on its
    ///   caller is seen from inside it too.
    /// * True on a thread of ANOTHER pool that runs a seat of a job made from inside a
    ///   job of this pool (the chain of jobs above an index is kept across pools).
    /// * False for a thread in no job, and for a thread whose jobs are all of other
    ///   pools.
    /// * On the safe side when it cannot know: a thread that is more than 12 levels deep
    ///   is told `true` (the pool keeps 12 levels). A call that is told `true` wrongly
    ///   skips the gate and shares the pool as an open job: sound, only not in turn.
    #[must_use]
    pub fn inside(&self) -> bool {
        self.core.inside()
    }

    /// What this pool has counted since it was made (for tests and benches; reading it
    /// takes the pool's lock once).
    #[must_use]
    pub fn counts(&self) -> Counts {
        let core = &*self.core;
        let desk = lock(&core.desk);
        Counts {
            open_jobs: core.jobs.0.numbers.load(Relaxed),
            list_full: core.tally.0.list_full.load(Relaxed),
            lent: core.tally.0.lent.load(Relaxed),
            wakes: core.tally.0.wakes.load(Relaxed),
            no_bed: desk.no_bed,
            waiting: desk.alone
                + desk
                    .lying
                    .iter()
                    .map(|beds| beds.count_ones() as usize)
                    .sum::<usize>(),
        }
    }

    /// **Run `f(seat, seats)` once for every seat in `0..seats`: an OPEN JOB.** Any
    /// number of seats (not clamped to the workers; 0 runs nothing, 1 runs `f(0, 1)` on
    /// the caller and wakes nobody). From a free pool, from inside a job of this pool,
    /// from a second thread: always the same, one more open job in the pool's list.
    ///
    /// What an open job promises:
    ///
    /// 1. **A seat's number is its own.** Every seat of `0..seats` runs exactly once. No
    ///    seat is ever given to two threads, so at most `seats` threads are in the job at
    ///    one time, each with another number: a caller may index a buffer by the seat.
    /// 2. **The maker** takes seat 0 first, on its own thread. Then it takes every seat
    ///    nobody else came for, one by one. Then it waits, and only for the seats other
    ///    threads hold. WHILE IT WAITS IT HELPS NOBODY: it runs no seat of any job, it
    ///    only sleeps until the last seat of its own job has ended.
    /// 3. **The hands** take the other seats, one seat a claim, from the job's counter:
    ///    the parked workers of this pool, and the threads in
    ///    [`wait_helping`](Self::wait_helping) on this pool that MAY take a seat of this
    ///    job: a thread that is in no job, and a thread inside a job ABOVE this one (this
    ///    job was opened from inside the job whose index that thread runs, at any depth).
    ///    No other thread ever runs a seat of this job: not a thread that waits inside
    ///    this job itself, not a thread inside another caller's job. Of the jobs it may
    ///    take a seat of, a hand takes the OLDEST that has a seat left. A hand that comes
    ///    late finds no seat and nobody waits for it.
    /// 4. **The call returns only when every seat has ended.** `f` is borrowed for the
    ///    call: nothing is copied and nothing is allocated, whatever the depth (a seat
    ///    may make a job of its own, and a seat of that one again).
    /// 5. **A panic in a seat** is caught where it happens: the other seats still run, the
    ///    thread that ran the seat goes on unharmed, and the first panic is raised again
    ///    from the maker's call after the last seat has ended.
    /// 6. **Wakes are counted.** A job of `n` seats made on a busy pool wakes at most
    ///    `min(n - 1, sleepers)` threads, one for each seat it leaves to others, and none
    ///    when nobody sleeps. `sleepers`: the threads asleep that MAY take a seat of this
    ///    job (promise 3): the parked workers first, then the threads asleep in
    ///    `wait_helping`. A thread that may not take its seats is not woken for it. It
    ///    never wakes them all. The end of a seat wakes nobody but the maker of the job
    ///    it ended, and only when that maker waits. (Only a job made on a FREE pool that
    ///    wants half the workers or more may wake all parked workers at once.)
    /// 7. **The list is full** ([`open_jobs`](Self::open_jobs) jobs are open): the call
    ///    runs every seat on its own thread, `0..seats` in order, each once, and then
    ///    returns. Sound, only not spread.
    /// 8. **Two pools.** A job belongs to the pool it was made on, and only that pool's
    ///    hands take its seats. A call on pool B from inside a job of pool A is a call on
    ///    B like any other (plain when B is free). A call on A from a seat of B that runs
    ///    inside a job of A finds A busy and becomes one more open job of A. No call ever
    ///    waits for a turn, so A -> B -> A and A -> B -> A -> B end. (Which job is BELOW
    ///    which is counted across pools: a job made on B from inside a job of A lies below
    ///    that job of A.)
    pub fn for_seats<F>(&self, seats: usize, f: F)
    where
        F: Fn(usize, usize) + Send + Sync,
    {
        match seats {
            0 => {}
            1 => self.core.alone(|| f(0, 1)),
            _ if self.workers <= 1 => self.core.on_the_caller(seats, &f),
            _ if seats <= MOST_SEATS => self.core.seats(seats, &f),
            _ => {
                // More seats than one job's counter holds: several jobs, one after the
                // other, and the first panic of them all raised after the last.
                let (mut first, mut panic) = (0, None);
                while first < seats {
                    let part = (seats - first).min(MOST_SEATS);
                    let ran = catch_unwind(AssertUnwindSafe(|| match part {
                        1 => self.core.alone(|| f(first, seats)),
                        _ => self.core.seats(part, &|seat, _| f(first + seat, seats)),
                    }));
                    if let Err(p) = ran {
                        match panic {
                            None => panic = Some(p),
                            Some(_) => forget_quietly(p),
                        }
                    }
                    first += part;
                }
                if let Some(p) = panic {
                    resume_unwind(p);
                }
            }
        }
    }

    /// **Run `f(worker_index, worker_count)` once for every worker**, then return: on
    /// every parked worker, each its own index, on a FREE pool; as SEATS on a busy one
    /// (the calling thread may then run several indices, one after another). A job whose
    /// indices wait for each other calls
    /// [`try_for_each_worker`](Self::try_for_each_worker), which says no on a busy pool.
    ///
    /// **A free pool** (a plain job): each worker computes its own contiguous slice of the
    /// problem from the two numbers, so the caller does the splitting and this function
    /// does the waking. The caller runs no index and waits for every worker.
    ///
    /// **A busy pool** (a job is open: this call comes from inside it, or from another
    /// thread): one more OPEN JOB of `worker_count` seats (see
    /// [`for_seats`](Self::for_seats)): every index still runs exactly once and the call
    /// returns after the last has ended, the calling thread takes index 0 and the indices
    /// nobody came for.
    pub fn for_each_worker<F>(&self, f: F)
    where
        F: Fn(usize, usize) + Send + Sync,
    {
        if self.workers <= 1 {
            return self.core.alone(|| f(0, 1));
        }
        match self.core.turn() {
            Some(turn) => self.core.plain(&turn, self.workers, true, &f),
            None => self.core.seats(self.workers, &f),
        }
    }

    /// **Run `f(worker_index, worker_count)` once on every parked worker, each its own
    /// index, or run nothing and say [`Busy`].** As
    /// [`try_for_some_workers`](Self::try_for_some_workers): `Ok(())` when the pool was
    /// free (the plain job of [`for_each_worker`](Self::for_each_worker)), `Err(Busy)`
    /// and no index run when a job of this pool was open.
    ///
    /// # Errors
    /// [`Busy`] when a job of this pool is open; `f` was not called then.
    pub fn try_for_each_worker<F>(&self, f: F) -> Result<(), Busy>
    where
        F: Fn(usize, usize) + Send + Sync,
    {
        if self.workers <= 1 {
            self.core.alone(|| f(0, 1));
            return Ok(());
        }
        let turn = self.core.turn().ok_or(Busy)?;
        self.core.plain(&turn, self.workers, true, &f);
        Ok(())
    }

    /// **Run `f(index, count)` on `count` workers, the calling thread being index 0**,
    /// then return: a thread of its own for each index on a FREE pool, SEATS on a busy
    /// one (the calling thread may then run several indices, one after another). A job
    /// whose indices wait for each other must not be run as seats: it calls
    /// [`try_for_some_workers`](Self::try_for_some_workers), which says no on a busy
    /// pool. `count` is clamped to `1..=workers()`, and a count of 1 runs `f(0, 1)` on
    /// the caller without waking anyone.
    ///
    /// **A free pool** (a plain job): only `count - 1` parked workers are woken, and they
    /// take the indices `1..count` in the order they wake, one index each; the others
    /// stay parked. The caller waits for every one of them. Use it when the work in hand
    /// cannot feed every worker (a small input should not wake 32 threads) and when the
    /// caller has nothing better to do than wait. Unlike
    /// [`for_each_worker`](Self::for_each_worker), an index says nothing about which
    /// thread runs it, so split the work by index or let the workers claim it.
    ///
    /// **A busy pool** (a job is open: this call comes from inside it, or from another
    /// thread): one more OPEN JOB of `count` seats (see [`for_seats`](Self::for_seats)).
    /// Every index still runs exactly once and the call returns after the last has
    /// ended, but an index is then not a thread of its own. The caller of a shared pool
    /// cannot know that it is free (another thread can open a job between its look and
    /// its call), so this verb is for indices that do NOT wait for each other.
    pub fn for_some_workers<F>(&self, count: usize, f: F)
    where
        F: Fn(usize, usize) + Send + Sync,
    {
        let count = count.clamp(1, self.workers);
        if count == 1 {
            return self.core.alone(|| f(0, 1));
        }
        match self.core.turn() {
            Some(turn) => self.core.plain(&turn, count, false, &f),
            None => self.core.seats(count, &f),
        }
    }

    /// **Run `f(index, count)` with a thread of its own for each index, or run nothing
    /// and say [`Busy`].** For a job whose indices wait for each other: a reader, a writer
    /// and workers with a bounded channel between them. Run as seats, such a job never
    /// ends (its caller is inside index 0 and the other indices have no thread), so it
    /// must be able to ask and be told no.
    ///
    /// * `Ok(())`: the pool was free. The job ran as the plain job of
    ///   [`for_some_workers`](Self::for_some_workers) on a free pool: the calling thread
    ///   is index 0, `count - 1` parked workers took the indices `1..count`, one index
    ///   each, and the call returned after all of them (a panic in an index raised then).
    ///   The pool is busy for that time, so no other call gets its threads meanwhile: a
    ///   call that comes then is an open job (seats), or is told `Busy`.
    /// * `Err(Busy)`: a job of this pool was open (this call came from inside it, or
    ///   another thread's job ran). NOTHING ran: `f` was not called for any index. The
    ///   caller runs the job on a pool of its own, or later.
    ///
    /// `count` is clamped to `1..=workers()`; a count of 1 runs `f(0, 1)` on the caller
    /// and is `Ok`. A caller that holds the pool by `&mut` (no other reference to it
    /// exists) is never told `Busy`.
    ///
    /// ```
    /// use gatling::gatling_map::Pool;
    /// let shared = Pool::new(4);
    /// let job = |index: usize, count: usize| {
    ///     let _ = (index, count); // here: work that waits for the other indices
    /// };
    /// if shared.try_for_some_workers(4, &job).is_err() {
    ///     // told no: a pool of its own, where every index has a thread
    ///     Pool::new(4).for_some_workers(4, &job);
    /// }
    /// ```
    ///
    /// # Errors
    /// [`Busy`] when a job of this pool is open; `f` was not called then.
    pub fn try_for_some_workers<F>(&self, count: usize, f: F) -> Result<(), Busy>
    where
        F: Fn(usize, usize) + Send + Sync,
    {
        let count = count.clamp(1, self.workers);
        if count == 1 {
            self.core.alone(|| f(0, 1));
            return Ok(());
        }
        let turn = self.core.turn().ok_or(Busy)?;
        self.core.plain(&turn, count, false, &f);
        Ok(())
    }

    /// **Run `f(index, count)` once for every index in `0..count`, the calling
    /// thread taking index 0 and every seat no worker came for**, then return.
    /// `count` is clamped to `1..=workers()`; a count of 1 runs `f(0, 1)` on the
    /// caller and wakes nobody.
    ///
    /// It is [`for_seats`](Self::for_seats) with the clamped count: an OPEN JOB, with
    /// all that an open job promises, on a free pool and on a busy pool alike. The
    /// woken workers each take the next seat nobody has taken; when its own index is
    /// done, the caller takes the seats still open, one by one, and then waits only
    /// for the seats others hold: a worker slow to wake (a busy machine) finds no
    /// seat and parks again, and nobody waits for it.
    ///
    /// Unlike `for_some_workers`, two indices may run on the same thread (the
    /// caller's), so use it when the work is claimed from a shared counter or
    /// split by index, never when an index stands for a thread of its own. A
    /// panic in any index reaches the caller after every seat is done.
    pub fn for_some_seats<F>(&self, count: usize, f: F)
    where
        F: Fn(usize, usize) + Send + Sync,
    {
        let count = count.clamp(1, self.workers);
        if count == 1 {
            return self.core.alone(|| f(0, 1));
        }
        self.core.seats(count, &f);
    }

    /// **Wait until `ready` gives a value, and meanwhile run seats of the jobs that lie
    /// BELOW the job this thread is in.** For a thread that has nothing to do until
    /// something another thread makes is there. Any thread may call it, inside a job or
    /// not.
    ///
    /// Which seats it takes (THE RULE OF HELP):
    ///
    /// * Called from inside a job (the thread runs a seat or an index of job J, on this
    ///   pool or on another): only seats of open jobs of this pool that lie BELOW J: jobs
    ///   opened from inside J, by this thread before or by any other thread, at any depth.
    ///   Of those the oldest that has a seat left.
    /// * NEVER a seat of J itself, nor of any other job this thread is inside. NEVER a
    ///   seat of a job that is not below J: another caller's job, a job beside J, a job
    ///   above J. Those seats go to the parked workers, to threads in no job, and to
    ///   their makers.
    /// * Called by a thread that is in no job: a seat of ANY open job of this pool, the
    ///   oldest first. Such a thread has nothing of the pool under it; it is a hand like
    ///   a parked worker until the call returns.
    /// * Seats of open jobs only: never an index of a plain `for_each_worker` or
    ///   `for_some_workers` job.
    ///
    /// What follows from the rule: a seat that this call puts on top of the thread
    /// belongs to a job that the thread's own job opened (itself or through its seats).
    /// It runs to its end before `ready` is asked again. So call `wait_helping` only
    /// where no job below yours can wait for what this thread holds while it waits (work
    /// it will finish only after the wait, a lock). Where one can, call
    /// [`wait_alone`](Self::wait_alone). What other callers do on the same pool cannot
    /// reach this thread.
    ///
    /// What `ready` is, and what it may do:
    ///
    /// * It is called on the waiting thread, with NO lock of the pool held. So it may
    ///   call the pool (wake, make a job), and two waiting threads may be in their
    ///   `ready` at the same time: what it reads must be shared the usual way (atomics,
    ///   a lock of its own).
    /// * It is asked first when the call starts; again after every seat this thread ran
    ///   here; again after every wake that reaches this thread. Before EVERY ask the
    ///   thread reads the pool's wake count anew (also after a seat), so a wake that came
    ///   while it ran a seat is not missed.
    /// * When it gives `Some(x)` the call returns `x` at once. So a `ready` that TAKES
    ///   something (pops the next piece of work from a queue) loses nothing. A condition
    ///   that is only true or false is `|| done.load(Acquire).then_some(())`.
    /// * Between two asks the thread takes ONE seat and runs it to its end. With no seat
    ///   it may take, it sleeps.
    /// * A panic in `ready` leaves the call and the pool unharmed.
    ///
    /// **Whoever changes what `ready` reads calls [`wake_waiters`](Self::wake_waiters)
    /// or [`wake_some_waiters`](Self::wake_some_waiters) AFTER the change.**
    ///
    /// **No wake is lost.** The pool has a WAKE COUNT and a COUNT OF WAITERS, two
    /// atomics. The waiting thread: (w1) reads the wake count; (w2) asks `ready`, gets
    /// nothing, and finds no seat it may take; (w3) takes the pool's lock; (w4) adds
    /// itself to the count of waiters; (w5) reads the wake count again; (w6) only if it
    /// is the count of (w1), sleeps, which gives the lock up in the same step; (w7) awake
    /// again (or at once, when (w6) did not sleep) and with the lock, it takes itself out
    /// of the count of waiters and gives the lock up, and only THEN goes back to (w1):
    /// `ready` is never asked with the lock held or with the thread still counted. The
    /// waker: (k1) makes its change; (k2) adds one to the wake count; (k3) reads the
    /// count of waiters and, if it is 0, is done: no lock, no system call; (k4) else
    /// takes the pool's lock, marks the threads that sleep, gives the lock up and wakes
    /// the marked ones.
    ///
    /// (w1), (w4), (w5), (k2) and (k3) are sequentially consistent: they have one order,
    /// and in it (w4) is before (w5) and (k2) before (k3). Three cases, by where (k2)
    /// falls. BEFORE (w1): (w1) reads the count that (k2) wrote (or a later one), and a
    /// sequentially consistent read is an acquiring one, so everything the waker did
    /// before (k2), the change (k1) with it, has happened before (w2): `ready` sees it,
    /// also when the change itself was a relaxed store. BETWEEN (w1) and (w5): the count
    /// read in (w5) is not the count of (w1), the thread does not sleep and asks again.
    /// AFTER (w5): then (w4) is before (k3), so the waker reads a count of waiters that
    /// is not 0 and takes the lock; the waiting thread holds that lock from (w3) until
    /// its sleep gives it up, so the waker has it only when the thread sleeps, and its
    /// wake reaches the thread. (`wake_some_waiters` makes (k2) as `wake_waiters` does;
    /// it differs only in whom (k4) wakes.)
    ///
    /// The same holds for a SEAT, with its own four operations, all sequentially
    /// consistent: the thread on its way to sleep (s1) adds itself to the count of
    /// sleeping hands and (s2) looks once more for a seat it may take (it reads the word
    /// of each open job); a maker (m1) stores the word that gives its seats out and sets
    /// the job's bit in the list, and (m2) reads the count of sleeping hands. Either (s1)
    /// is before (m2): the maker reads a count that is not 0, takes the lock (which it
    /// has only when the thread sleeps) and wakes it if it may take the seat. Or (m2) is
    /// before (s1): then (m1) is before (s2), and the look finds the seat (or another
    /// thread has taken it, and there is nothing to sleep through).
    ///
    /// ONE sleep has both causes, so ONE thread makes BOTH adds, (w4) and (s1), before
    /// BOTH looks, (w5) and (s2), all under the lock of (w3), and it sleeps only if both
    /// looks find nothing. Each pair is then as above. And a job never hangs on a wake:
    /// its maker takes every seat nobody came for.
    ///
    /// **In a call that the pool runs on its caller** (a job of one index, a pool of one
    /// worker, a call that found the list of open jobs full) this verb takes no seat and
    /// waits as [`wait_alone`](Self::wait_alone) does. Such a call is a job like any
    /// other for the rule: only what lies below it may be taken, and that is never
    /// anything, because this thread made it all and came back when it was over.
    ///
    /// Two bounds. A thread that is more than 12 levels deep takes no seat here: the pool
    /// keeps 12 levels of where a thread is, and such a thread waits as in
    /// [`wait_alone`](Self::wait_alone). (A JOB may be at any depth: it keeps the first
    /// 12 names of its chain, from the root down, so a waiter 3 deep sees a job 13 deep as
    /// below it.) And the pool has room for `2 * workers() + 16`
    /// threads asleep in this verb (rounded up to a multiple of 64); a thread that finds
    /// it full sleeps as in `wait_alone` too: woken by `wake_waiters`, not for a seat
    /// and not by `wake_some_waiters` ([`Counts::no_bed`] counts it).
    pub fn wait_helping<T>(&self, mut ready: impl FnMut() -> Option<T>) -> T {
        let core = &*self.core;
        // Where this thread is does not change between two asks: every seat it runs here
        // puts its place back before it returns.
        let Some(at) = At::here() else {
            return self.wait_alone(ready);
        };
        let hand = Hand { seen: None, at };
        loop {
            // (w1)
            let wakes = core.sleepers.0.wakes.load(SeqCst);
            // (w2)
            if let Some(value) = ready() {
                return value;
            }
            if core.help(hand) {
                continue;
            }
            // (w3)
            let mut desk = lock(&core.desk);
            if let Some(bed) = desk.lie_down(at) {
                // Both adds, (s1) and (w4), THEN both looks, (w5) and (s2).
                core.sleepers.0.idle.fetch_add(1, SeqCst);
                core.sleepers.0.waiters.fetch_add(1, SeqCst);
                // (w6)
                if core.sleepers.0.wakes.load(SeqCst) == wakes && core.oldest(hand).is_none() {
                    desk = sleep(&core.beds[bed], desk);
                }
                // (w7): out of the counts, and the lock given up (the end of this block)
                // before `ready` is asked again.
                desk.get_up(bed);
                core.sleepers.0.idle.fetch_sub(1, SeqCst);
                core.sleepers.0.waiters.fetch_sub(1, SeqCst);
            } else {
                // No bed: as `wait_alone`, for this one sleep.
                desk.no_bed += 1;
                desk.alone += 1;
                core.sleepers.0.waiters.fetch_add(1, SeqCst);
                if core.sleepers.0.wakes.load(SeqCst) == wakes {
                    desk = sleep(&core.alone, desk);
                }
                desk.alone -= 1;
                core.sleepers.0.waiters.fetch_sub(1, SeqCst);
            }
        }
    }

    /// **Wait until `ready` gives a value, and run NO seat meanwhile**: the thread only
    /// sleeps. For a thread that holds something a job below its own job can wait for
    /// (it builds what their seats need, it holds a lock they need): a seat taken on top
    /// of it could wait for that very thing, and then neither ends.
    ///
    /// `ready` as in [`wait_helping`](Self::wait_helping): called with no lock of the
    /// pool held, asked first at the call and again after every wake, the value returned
    /// at once, no wake lost (the same steps (w1) to (w6), without the seats). It is
    /// woken by [`wake_waiters`](Self::wake_waiters) only: a change it waits for must be
    /// told by that verb, not by `wake_some_waiters`.
    ///
    /// What it waits for must not itself need a seat only this thread could take: an
    /// open job always ends without it (its maker takes the seats nobody came for).
    pub fn wait_alone<T>(&self, mut ready: impl FnMut() -> Option<T>) -> T {
        let core = &*self.core;
        loop {
            let wakes = core.sleepers.0.wakes.load(SeqCst);
            if let Some(value) = ready() {
                return value;
            }
            let mut desk = lock(&core.desk);
            desk.alone += 1;
            core.sleepers.0.waiters.fetch_add(1, SeqCst);
            if core.sleepers.0.wakes.load(SeqCst) == wakes {
                desk = sleep(&core.alone, desk);
            }
            desk.alone -= 1;
            core.sleepers.0.waiters.fetch_sub(1, SeqCst);
        }
    }

    /// **Have every thread in `wait_helping` and in `wait_alone` on this pool ask its
    /// `ready` again**, whichever job it is in. Call it after the change they wait for.
    /// It wakes no parked worker. When no thread waits it costs one atomic add and one
    /// atomic read: no lock, no system call.
    pub fn wake_waiters(&self) {
        let core = &*self.core;
        // (k2), (k3), (k4)
        core.sleepers.0.wakes.fetch_add(1, SeqCst);
        if core.sleepers.0.waiters.load(SeqCst) > 0 {
            let ((told, _), alone) = {
                let mut desk = lock(&core.desk);
                (desk.tell(0, usize::MAX, |_| true), desk.alone > 0)
            };
            core.wake_told(0, told);
            core.wake_beds(TOLD, usize::MAX, |_| true);
            if alone {
                core.alone.notify_all();
            }
        }
    }

    /// **Have at most `k` of the threads asleep in `wait_helping` INSIDE THE SAME JOB AS
    /// THE CALLER ask their `ready` again** (the threads whose innermost job is the
    /// caller's innermost job: the other seats of the job whose seat the caller runs;
    /// for a caller in no job: the threads in no job). For a change that `k` of them can
    /// act on (`k` pieces of work came ready), made by a thread that asks its own `ready`
    /// next. Its `k` is never spent on a thread of another job.
    ///
    /// It is an economy, not a promise that the work is taken: a thread woken that finds
    /// nothing sleeps again, and what was left is taken by the next thread that asks. So
    /// the caller must be a thread that asks next itself. A change that must reach every
    /// waiting thread (the end of the work), a thread in another job, or a thread in
    /// `wait_alone`, is told by [`wake_waiters`](Self::wake_waiters). `k` of 0 wakes
    /// nobody; the wake count is added to all the same.
    pub fn wake_some_waiters(&self, k: usize) {
        let core = &*self.core;
        core.sleepers.0.wakes.fetch_add(1, SeqCst);
        if k > 0
            && core.sleepers.0.waiters.load(SeqCst) > 0
            && let Some(here) = At::here()
        {
            core.wake_beds(0, k, |at| at == here);
        }
    }

    /// **Map a fixed-stride slice into an output slice, in parallel, in index order.**
    ///
    /// The split is `n.div_ceil(workers)` contiguous items per worker — the only split a
    /// fixed-stride array needs, because every index is already a valid boundary.
    ///
    /// One chunk for each worker, through [`for_each_worker`](Self::for_each_worker): on a
    /// busy pool the chunks are the seats of one more open job, and the output is the same.
    /// Allocates nothing.
    pub fn map_slice<A, B, F>(&self, src: &[A], dst: &mut [B], f: F)
    where
        A: Sync,
        B: Send,
        F: Fn(&A) -> B + Send + Sync,
    {
        assert_eq!(src.len(), dst.len(), "map_slice needs matching lengths");
        let n = src.len();
        if n == 0 {
            return;
        }
        if self.workers <= 1 || n < 2 {
            return self.core.alone(|| {
                for (d, s) in dst.iter_mut().zip(src) {
                    *d = f(s);
                }
            });
        }
        let pieces = Pieces::cut(dst, self.workers);
        self.for_each_worker(|w, _| {
            if let Some((start, out)) = pieces.piece(w) {
                let from = &src[start..start + out.len()];
                for (d, s) in out.iter_mut().zip(from) {
                    *d = f(s);
                }
            }
        });
    }

    /// **Fill `dst[i]` with `f(i)`, in parallel, in index order.**
    ///
    /// The index-aware sibling of [`map_slice`](Self::map_slice), for the common case
    /// where the work needs the position and not just one input element — gathering from
    /// two arrays at once, say, or reading a neighbour. Same static contiguous split, so
    /// each worker owns a `[start, end)` and writes only its own slots. On a busy pool
    /// the chunks are the seats of one more open job, and the output is the same.
    /// Allocates nothing.
    pub fn map_indexed<B, F>(&self, dst: &mut [B], f: F)
    where
        B: Send,
        F: Fn(usize) -> B + Send + Sync,
    {
        if dst.is_empty() {
            return;
        }
        if self.workers <= 1 {
            return self.core.alone(|| {
                for (i, d) in dst.iter_mut().enumerate() {
                    *d = f(i);
                }
            });
        }
        let pieces = Pieces::cut(dst, self.workers);
        self.for_each_worker(|w, _| {
            if let Some((start, out)) = pieces.piece(w) {
                for (k, d) in out.iter_mut().enumerate() {
                    *d = f(start + k);
                }
            }
        });
    }
}

impl Drop for Pool {
    fn drop(&mut self) {
        // (`&mut self`: no call is in the pool, so no job is open and no thread waits)
        lock(&self.core.desk).stop = true;
        self.core.parked.notify_all();
        for h in self.handles.drain(..) {
            let _ = h.join();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// **The claim is tied to the check**, step by step (kleene's NOTE-48-K3, point 2). A
    /// thread T inside job P looks at the list and finds a seat of K, which lies below P.
    /// It comes to the claim late: K is over, and the same place holds a job of ANOTHER
    /// caller with as many seats left. The claim with the word of the look takes nothing.
    ///
    /// The stress form (`tests/pool_open_jobs.rs`, the check and the claim) meets this
    /// moment by chance; here it is made.
    #[test]
    fn a_claim_that_comes_late_takes_no_seat_of_the_next_job_in_the_place() {
        // one place in the list, so K and the other caller's job have the same one; both
        // workers are in the plain job P the whole time
        let pool = Pool::with_open_jobs(2, 1);
        let core = &*pool.core;
        let (k_is_over, other_open, tried) = (
            AtomicBool::new(false),
            AtomicBool::new(false),
            AtomicBool::new(false),
        );
        let wait_for = |flag: &AtomicBool| {
            while !flag.load(SeqCst) {
                std::thread::yield_now();
            }
        };
        let late = Mutex::new(None);
        std::thread::scope(|sc| {
            sc.spawn(|| {
                wait_for(&k_is_over);
                pool.for_seats(2, |seat, _| {
                    if seat == 0 {
                        other_open.store(true, SeqCst);
                        wait_for(&tried);
                    }
                });
            });
            pool.for_each_worker(|index, _| {
                if index == 1 {
                    return wait_for(&tried);
                }
                // T, inside P
                let at = At::here().expect("one level deep");
                let hand = Hand { seen: None, at };
                let look = Mutex::new(None);
                pool.for_seats(2, |seat, _| {
                    if seat == 0 {
                        // (T asks as it would in a wait at P's level)
                        *lock(&look) = core.oldest(hand);
                    }
                });
                let (place, word) = lock(&look).take().expect("K's second seat is free");
                assert_eq!((place, word & SEATS_LEFT), (0, 1));
                k_is_over.store(true, SeqCst);
                wait_for(&other_open);
                let now = core.slots[place].state.load(SeqCst);
                let seat = core.take(place, word);
                if seat.is_some() {
                    // (a red, not a hang: the seat taken against the rule is given back)
                    core.slots[place].seat_ended(now & !SEATS_LEFT);
                }
                *lock(&late) = Some((now & SEATS_LEFT, seat, core.oldest(hand)));
                tried.store(true, SeqCst);
            });
        });
        let (left, seat, found) = lock(&late).take().expect("T tried");
        assert_eq!(
            left, 1,
            "the other caller's job had as many seats left as K"
        );
        assert_eq!(
            seat, None,
            "a claim with K's word took a seat of the job that came after K in its place"
        );
        assert_eq!(found, None, "the other caller's job is not below P");
        assert_eq!(pool.counts().open_jobs, 2);
    }

    /// The pieces of a map: each item of the output in exactly one piece, each piece at its
    /// own place, for pools of one cell a piece and of more (above 64 workers).
    #[test]
    fn the_pieces_of_a_map_cover_the_output_once() {
        for workers in [2, 3, 63, 64, 65, 127, 128, 129, 200, 1000] {
            for n in [1, 2, 63, 64, 65, 199, 200, 201, 1000, 4097] {
                let mut out = vec![usize::MAX; n];
                let chunk = n.div_ceil(workers);
                let pieces = Pieces::cut(&mut out, workers);
                // the indices come in any order: here from the last to the first
                for w in (0..workers).rev() {
                    let Some((start, piece)) = pieces.piece(w) else {
                        continue;
                    };
                    assert!(piece.len() <= chunk);
                    if workers <= CELLS {
                        assert_eq!(start, w * chunk, "index w gets piece w");
                    }
                    for (k, d) in piece.iter_mut().enumerate() {
                        assert_eq!(*d, usize::MAX, "an item in two pieces");
                        *d = start + k;
                    }
                }
                assert!(
                    out.iter().enumerate().all(|(i, d)| i == *d),
                    "{workers} workers, {n} items"
                );
            }
        }
    }

    /// Small enough for Miri: the parked pool's job pointer through every dispatch (all
    /// workers, some workers, seats), a panicking job, and the pool dropped at the end.
    #[test]
    fn miri_pool_small() {
        let pool = Pool::new(3);
        let src: Vec<u64> = (0..50).collect();
        let mut dst = vec![0u64; 50];
        pool.map_slice(&src, &mut dst, |v| v * 3);
        assert!(dst.iter().enumerate().all(|(i, &d)| d == 3 * i as u64));
        let hits: Vec<std::sync::atomic::AtomicUsize> = (0..3)
            .map(|_| std::sync::atomic::AtomicUsize::new(0))
            .collect();
        pool.for_some_seats(3, |i, _| {
            hits[i].fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        });
        pool.for_some_workers(2, |i, _| {
            hits[i].fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        });
        let hits: Vec<usize> = hits
            .iter()
            .map(|h| h.load(std::sync::atomic::Ordering::SeqCst))
            .collect();
        assert_eq!(hits, vec![2, 2, 1]);
        let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            pool.map_slice(&src, &mut dst, |v| {
                assert!(*v != 30, "job 30");
                *v
            })
        }));
        assert!(r.is_err());
        drop(pool);
    }

    /// Small enough for Miri: every verb that dispatches, called from inside a job of the
    /// same pool (from the maker's seat and from the workers'): each index once, and each
    /// call's job pointer alive at every use.
    #[test]
    fn miri_pool_nested_small() {
        use std::sync::atomic::{AtomicUsize, Ordering::SeqCst};
        let pool = Pool::new(3);
        let outer: Vec<AtomicUsize> = (0..3).map(|_| AtomicUsize::new(0)).collect();
        let inner = AtomicUsize::new(0);
        pool.for_some_seats(3, |i, _| {
            outer[i].fetch_add(1, SeqCst);
            pool.for_some_seats(3, |_, _| {
                inner.fetch_add(1, SeqCst);
            });
            pool.for_some_workers(2, |_, _| {
                inner.fetch_add(1, SeqCst);
            });
            pool.for_each_worker(|_, _| {
                inner.fetch_add(1, SeqCst);
            });
            let src = [1u64, 2, 3, 4, 5];
            let mut dst = [0u64; 5];
            pool.map_slice(&src, &mut dst, |v| v + 1);
            assert_eq!(dst, [2, 3, 4, 5, 6]);
            pool.map_indexed(&mut dst, |k| 2 * k as u64);
            assert_eq!(dst, [0, 2, 4, 6, 8]);
        });
        assert!(outer.iter().all(|h| h.load(SeqCst) == 1));
        assert_eq!(inner.load(SeqCst), 3 * (3 + 2 + 3));
    }

    /// Small enough for Miri: two threads call one pool at once, with every verb that
    /// dispatches.
    #[test]
    fn miri_pool_two_callers_small() {
        use std::sync::atomic::{AtomicUsize, Ordering::SeqCst};
        let pool = Pool::new(3);
        std::thread::scope(|sc| {
            for t in 0..2u64 {
                let pool = &pool;
                sc.spawn(move || {
                    for round in 0..2u64 {
                        let hits: Vec<AtomicUsize> = (0..3).map(|_| AtomicUsize::new(0)).collect();
                        pool.for_some_seats(3, |i, _| {
                            hits[i].fetch_add(1, SeqCst);
                        });
                        pool.for_each_worker(|w, _| {
                            hits[w].fetch_add(1, SeqCst);
                        });
                        pool.for_some_workers(2, |i, _| {
                            hits[i].fetch_add(1, SeqCst);
                        });
                        let hits: Vec<usize> = hits.iter().map(|h| h.load(SeqCst)).collect();
                        assert_eq!(hits, vec![3, 3, 2]);
                        let src = [t, round, 7];
                        let mut dst = [0u64; 3];
                        pool.map_slice(&src, &mut dst, |v| v * 2);
                        assert_eq!(dst, [2 * t, 2 * round, 14]);
                        pool.map_indexed(&mut dst, |k| k as u64 + t);
                        assert_eq!(dst, [t, 1 + t, 2 + t]);
                    }
                });
            }
        });
    }

    /// **The pool must compute exactly what one core computes** — same values, same
    /// index order — across worker counts and sizes that do NOT divide evenly, which is
    /// where a contiguous split gets its off-by-one wrong (last chunk short, or a worker
    /// with no work at all when `workers > n`).
    #[test]
    fn a_pooled_map_equals_the_serial_map() {
        for &n in &[0usize, 1, 2, 7, 31, 32, 33, 1000, 4097] {
            for &w in &[1usize, 2, 3, 8, 32, 64] {
                let src: Vec<u64> = (0..n as u64).map(|i| i * 7 + 1).collect();
                let want: Vec<u64> = src.iter().map(|v| v * v).collect();
                let pool = Pool::new(w);
                let mut got = vec![0u64; n];
                pool.map_slice(&src, &mut got, |v| v * v);
                assert_eq!(
                    got,
                    want,
                    "n={n} workers={w} (pool reported {})",
                    pool.workers()
                );
            }
        }
    }

    /// Every index is visited **exactly once** — the property a contiguous split can
    /// break silently by overlapping or skipping a chunk. A value check alone would not
    /// catch a double-write of the same correct value.
    #[test]
    fn every_index_is_covered_exactly_once() {
        let n = 5_000usize;
        for &w in &[2usize, 7, 32] {
            let pool = Pool::new(w);
            let src: Vec<usize> = (0..n).collect();
            let mut got = vec![0usize; n];
            pool.map_slice(&src, &mut got, |i| *i + 1);
            for (i, g) in got.iter().enumerate() {
                assert_eq!(
                    *g,
                    i + 1,
                    "index {i} not written exactly once (workers={w})"
                );
            }
        }
    }

    /// **A panicking job must FAIL the caller, not hang it.** `gatling_forkjoin` gets
    /// this free from `thread::scope`, which propagates on join; a parked pool has to
    /// count the worker as finished even when its job unwound, or the caller waits on the
    /// condvar forever. Found the hard way: driving the split guards above red made the
    /// whole test binary HANG instead of fail, because an out-of-range slice panicked a
    /// worker that then never reported done.
    #[test]
    fn a_panicking_job_raises_in_the_caller_instead_of_hanging() {
        let pool = Pool::new(0);
        let src: Vec<u64> = (0..1_000).collect();
        let mut got = vec![0u64; src.len()];
        let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            pool.map_slice(&src, &mut got, |v| {
                assert!(*v < 500, "deliberate job panic");
                *v
            });
        }));
        assert!(r.is_err(), "a panicking job must raise in the caller");
        // And the pool is still USABLE afterwards — a failed dispatch must not poison the
        // parked workers, or one bad frame would kill every frame after it.
        let mut ok = vec![0u64; src.len()];
        pool.map_slice(&src, &mut ok, |v| v + 1);
        assert_eq!(
            ok[999], 1000,
            "the pool still serves work after a panicking dispatch"
        );
    }

    /// `map_indexed` must agree with the serial `(0..n).map(f)`, at sizes and worker
    /// counts that do not divide evenly — the index arithmetic is `w * chunk + k`, which
    /// is exactly where a contiguous split gets its off-by-one.
    #[test]
    fn an_indexed_map_equals_the_serial_indexed_map() {
        for &n in &[0usize, 1, 5, 31, 32, 33, 999, 4097] {
            for &w in &[1usize, 3, 8, 32] {
                let want: Vec<usize> = (0..n).map(|i| i * 3 + 1).collect();
                let pool = Pool::new(w);
                let mut got = vec![0usize; n];
                pool.map_indexed(&mut got, |i| i * 3 + 1);
                assert_eq!(got, want, "n={n} workers={w}");
            }
        }
    }

    /// The pool is REUSED: many dispatches through one pool, each correct. This is the
    /// whole point — if generation/park bookkeeping were wrong, the second call would
    /// hang or return the first call's results.
    #[test]
    fn the_same_pool_serves_many_dispatches() {
        let pool = Pool::new(0);
        let src: Vec<u64> = (0..10_000).collect();
        let mut got = vec![0u64; src.len()];
        for round in 1..=50u64 {
            pool.map_slice(&src, &mut got, |v| v * round);
            assert_eq!(
                got[9_999],
                9_999 * round,
                "round {round} returned a stale generation"
            );
            assert_eq!(got[0], 0);
        }
    }

    /// `for_some_workers` runs every index `0..count` exactly once, index 0 on the
    /// calling thread, the rest on `count - 1` distinct parked threads, and wakes
    /// no more than that. Mixed with `for_each_worker` on the same pool, so the
    /// two kinds of generation cannot confuse each other.
    #[test]
    fn some_workers_run_each_index_once_on_distinct_threads() {
        use std::collections::HashSet;
        use std::sync::atomic::{AtomicUsize, Ordering};
        for &w in &[1usize, 2, 3, 8, 32] {
            let pool = Pool::new(w);
            for round in 0..40usize {
                let count = round % (w + 3);
                let seen = Mutex::new(Vec::new());
                let calls = AtomicUsize::new(0);
                let me = std::thread::current().id();
                pool.for_some_workers(count, |i, n| {
                    calls.fetch_add(1, Ordering::SeqCst);
                    seen.lock()
                        .unwrap()
                        .push((i, n, std::thread::current().id()));
                });
                let want = count.clamp(1, pool.workers());
                let seen = seen.into_inner().unwrap();
                assert_eq!(calls.load(Ordering::SeqCst), want, "w={w} count={count}");
                let idx: HashSet<usize> = seen.iter().map(|s| s.0).collect();
                assert_eq!(
                    idx,
                    (0..want).collect::<HashSet<_>>(),
                    "w={w} count={count}"
                );
                assert!(seen.iter().all(|s| s.1 == want));
                let caller = seen.iter().find(|s| s.0 == 0).unwrap();
                assert_eq!(caller.2, me, "index 0 runs on the caller");
                let threads: HashSet<_> = seen.iter().map(|s| s.2).collect();
                assert_eq!(threads.len(), want, "one thread per index");
                // A full dispatch in between still reaches every worker once.
                let full = AtomicUsize::new(0);
                pool.for_each_worker(|_, _| {
                    full.fetch_add(1, Ordering::SeqCst);
                });
                assert_eq!(full.load(Ordering::SeqCst), pool.workers());
            }
        }
    }

    /// A panic in a woken worker, or in the caller's own index 0, reaches the caller
    /// after every woken worker is done, and the pool still works afterwards.
    #[test]
    fn some_workers_raise_panics_and_the_pool_survives() {
        let pool = Pool::new(4);
        for bad in [0usize, 2] {
            let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                pool.for_some_workers(3, |i, _| {
                    if i == bad {
                        panic!("index {i} fails");
                    }
                });
            }));
            assert!(r.is_err(), "index {bad}: the panic must reach the caller");
        }
        let n = std::sync::atomic::AtomicUsize::new(0);
        pool.for_some_workers(4, |_, _| {
            n.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        });
        assert_eq!(n.into_inner(), 4);
    }
    /// A worker that was called and is not awake yet is no sleeper: a job made then tells
    /// the next one. Both workers are called here and the wakes are held back, so the job's
    /// one wake must go to the thread that waits in `wait_helping`, and THAT thread must get
    /// the seat. (When a called worker still counted as asleep, the job's one wake went to a
    /// worker. Here that one would come; in a program it is on its way to something else.)
    #[test]
    fn a_wake_is_not_spent_on_a_worker_that_was_called_before() {
        use std::sync::atomic::AtomicBool;
        use std::time::{Duration, Instant};
        let pool = Pool::new(2);
        let (came, over) = (std::sync::Mutex::new(None), AtomicBool::new(false));
        let until = |cond: &dyn Fn() -> bool| {
            let start = Instant::now();
            while !cond() && start.elapsed() < Duration::from_secs(20) {
                std::thread::yield_now();
            }
            cond()
        };
        let (ready, waits) = std::thread::scope(|sc| {
            let waits = sc.spawn(|| pool.wait_helping(|| over.load(SeqCst).then_some(())));
            let waits = waits.thread().id();
            let ready = until(&|| lock(&pool.core.desk).parked == 2 && pool.counts().waiting == 1);
            // called, and not woken yet
            let called = lock(&pool.core.desk).call(usize::MAX);
            pool.for_seats(2, |seat, _| {
                if seat == 0 {
                    until(&|| lock(&came).is_some());
                } else {
                    *lock(&came) = Some(std::thread::current().id());
                }
            });
            // the wakes that were held back
            pool.core.wake_called(true, called);
            over.store(true, SeqCst);
            pool.wake_waiters();
            (ready && called == 2, waits)
        });
        assert!(
            ready,
            "the scene: two parked workers and one waiting thread"
        );
        assert_eq!(
            *lock(&came),
            Some(waits),
            "the seat did not go to the thread that waits: the job's wake went to a worker \
             that was called before"
        );
        assert!(until(&|| {
            let desk = lock(&pool.core.desk);
            desk.parked == 2 && desk.called == 0
        }));
    }

    /// `for_some_seats` must not wait for a seat no worker took: with the workers held
    /// back (here: stopped, so none ever comes), the caller takes every seat itself and
    /// returns, each index run once. `for_some_workers` would wait for them forever.
    #[test]
    fn some_seats_end_when_no_worker_comes() {
        let pool = Pool::new(4);
        lock(&pool.core.desk).stop = true;
        pool.core.parked.notify_all();
        let (tx, rx) = std::sync::mpsc::channel();
        std::thread::scope(|sc| {
            sc.spawn(|| {
                let hits: Vec<std::sync::atomic::AtomicUsize> = (0..4)
                    .map(|_| std::sync::atomic::AtomicUsize::new(0))
                    .collect();
                pool.for_some_seats(4, |i, n| {
                    assert_eq!(n, 4);
                    hits[i].fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                });
                let got: Vec<usize> = hits
                    .iter()
                    .map(|h| h.load(std::sync::atomic::Ordering::SeqCst))
                    .collect();
                let _ = tx.send(got);
            });
            let got = rx.recv_timeout(std::time::Duration::from_secs(20));
            if got.is_err() {
                // the call hangs: let the waiting caller go, so the test fails instead of hanging
                for slot in &pool.core.slots {
                    slot.left.store(0, SeqCst);
                    let _waits = lock(&slot.waits);
                    slot.ended.notify_all();
                }
            }
            assert_eq!(
                got.ok(),
                Some(vec![1, 1, 1, 1]),
                "the call must end, each index once"
            );
        });
    }

    /// A pool is ready when `new` returns: every worker has started (its thread's own
    /// start-up is done before the first job, never beside one).
    #[test]
    fn a_new_pool_has_every_worker_started() {
        for &w in &[2usize, 8, 32] {
            for _ in 0..20 {
                let pool = Pool::new(w);
                let started = lock(&pool.core.desk).started;
                assert_eq!(started, w, "workers={w}: started when new returned");
            }
        }
    }

    /// `for_some_seats` runs every index `0..count` once (the caller and whichever
    /// workers come), many times on one pool, mixed with the other dispatches, and
    /// a panic in any seat reaches the caller after the others.
    #[test]
    fn some_seats_run_each_index_once_and_raise_panics() {
        use std::sync::atomic::{AtomicUsize, Ordering};
        for &w in &[1usize, 2, 3, 8, 32] {
            let pool = Pool::new(w);
            for round in 0..200usize {
                let count = round % (w + 3);
                let want = count.clamp(1, pool.workers());
                let hits: Vec<AtomicUsize> = (0..want).map(|_| AtomicUsize::new(0)).collect();
                pool.for_some_seats(count, |i, n| {
                    assert_eq!(n, want);
                    hits[i].fetch_add(1, Ordering::SeqCst);
                });
                assert!(
                    hits.iter().all(|h| h.load(Ordering::SeqCst) == 1),
                    "w={w} count={count}"
                );
                if round % 50 == 0 {
                    let full = AtomicUsize::new(0);
                    pool.for_each_worker(|_, _| {
                        full.fetch_add(1, Ordering::SeqCst);
                    });
                    assert_eq!(full.load(Ordering::SeqCst), pool.workers());
                }
            }
            for bad in 0..w.min(4) {
                let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    pool.for_some_seats(4, |i, _| {
                        if i == bad {
                            panic!("seat {i} fails");
                        }
                    });
                }));
                assert!(
                    r.is_err(),
                    "w={w} seat {bad}: the panic must reach the caller"
                );
            }
            let n = AtomicUsize::new(0);
            pool.for_some_seats(w, |_, _| {
                n.fetch_add(1, Ordering::SeqCst);
            });
            assert_eq!(
                n.into_inner(),
                w,
                "the pool still serves seats after a panic"
            );
        }
    }
}
