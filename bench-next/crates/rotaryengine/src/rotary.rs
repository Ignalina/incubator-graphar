//! What all rotary engines have in common: the trait [`Rotary`], and its [`run`].
//!
//! A rotary engine has workers, and some seats beside them that read, split, collect or write.
//! Each has a thread for itself, of a standing [`Pool`] ([`run`]) or started for the run
//! ([`run_scoped`]). A worker takes a unit of work, does it, and takes the next; with a unit in its
//! hands it waits for nothing.
//!
//! ```text
//! read:    seats that read -> slots -> N workers -> each its own range of the output
//! write:   N workers -> slots -> seats that write
//! stream:  reader, splitter -> slots -> N workers -> collector -> sink
//! ```
//!
//! What a unit is, and how it is done, is the engine's: it says so with [`Rotary`]. The rest is the
//! same for all of them and is here: the threads, the end after an error or a panic, and the notes
//! that tell whether the work was spread evenly ([`Notes`]).

#![forbid(unsafe_code)]

use std::any::Any;
use std::convert::Infallible;
use std::panic::{AssertUnwindSafe, catch_unwind, resume_unwind};
use std::sync::atomic::{AtomicBool, Ordering::Relaxed};
use std::sync::{Mutex, MutexGuard};
use std::time::Instant;
use std::{fmt, io};

use crate::gatling_map::{Busy, Pool};

/// One run of a rotary engine: what its seats do. [`run`] or [`run_scoped`] runs it.
///
/// ```
/// use std::num::ParseIntError;
/// use std::sync::Mutex;
/// use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
/// use std::sync::mpsc::{Receiver, Sender, channel};
///
/// use gatling::gatling_map::Pool;
/// use gatling::rotary::{self, Notes, Rotary, Turn};
///
/// /// One seat hands out lines, and the workers add up the numbers in them.
/// struct Sum<'a> {
///     turn: Turn<ParseIntError>,
///     lines: &'a str,
///     to: Mutex<Option<Sender<&'a str>>>,
///     from: Mutex<Receiver<&'a str>>,
///     sum: AtomicU64,
/// }
///
/// impl<'a> Rotary for Sum<'a> {
///     type Unit = &'a str;
///     type Worker = u64;
///     type Error = ParseIntError;
///
///     fn turn(&self) -> &Turn<ParseIntError> {
///         &self.turn
///     }
///
///     fn beside(&self, _seat: usize) {
///         // dropped at the end of this seat: the workers see by it that no line comes any more
///         let to = self.to.lock().unwrap().take().unwrap();
///         for line in self.lines.lines().take_while(|_| !self.turn.stopped()) {
///             to.send(line).unwrap();
///         }
///     }
///
///     fn sit(&self, _worker: usize) -> u64 {
///         0
///     }
///
///     fn next(&self, _sum: &mut u64) -> Option<&'a str> {
///         self.from.lock().unwrap().recv().ok()
///     }
///
///     fn work(&self, sum: &mut u64, line: &'a str) -> Result<u64, ParseIntError> {
///         for number in line.split(' ') {
///             *sum += number.parse::<u64>()?;
///         }
///         Ok(0)
///     }
///
///     fn rise(&self, sum: u64) {
///         self.sum.fetch_add(sum, Relaxed);
///     }
/// }
///
/// let pool = Pool::new(3);
/// let add = |lines| {
///     let (to, from) = channel();
///     let sum = Sum {
///         turn: Turn::new(),
///         lines,
///         to: Mutex::new(Some(to)),
///         from: Mutex::new(from),
///         sum: AtomicU64::new(0),
///     };
///     // one seat beside two workers
///     rotary::run(&sum, &pool, 1, 2, &mut Notes::default()).map(|()| sum.sum.into_inner())
/// };
/// assert_eq!(add("1 2 3\n4 5\n6").unwrap(), 21);
/// assert_eq!(add("1 2\nthree").unwrap_err().to_string(), "invalid digit found in string");
/// ```
pub trait Rotary: Sync {
    /// One unit of work, with all that a worker needs to do it.
    type Unit;
    /// What a worker has for one run: its buffers, its way to the seats beside it, its counts.
    type Worker;
    /// What can go wrong.
    type Error: Send;

    /// What the seats of this run share.
    fn turn(&self) -> &Turn<Self::Error>;

    /// The seat `seat` beside the workers, counted from 0, from its start to its end.
    fn beside(&self, seat: usize);

    /// The worker `worker`, counted from 0, takes its seat.
    fn sit(&self, worker: usize) -> Self::Worker;

    /// The next unit for a worker, or `None` when nothing is left for it. This is the only place
    /// where a worker may wait. After the run has stopped ([`Turn::stopped`]) it is still asked,
    /// until it says `None`, and the units are dropped: a slot that is in one goes back, and a seat
    /// that waits for a slot goes on.
    fn next(&self, worker: &mut Self::Worker) -> Option<Self::Unit>;

    /// Do `unit`, without a wait, and say how many bytes it made.
    fn work(&self, worker: &mut Self::Worker, unit: Self::Unit) -> Result<u64, Self::Error>;

    /// The worker leaves its seat: nothing is left for it. As it stands `worker` is dropped, and
    /// with it its ends of channels.
    fn rise(&self, worker: Self::Worker) {
        drop(worker);
    }

    /// The weight the plan gave `unit`, for the notes.
    fn weight(&self, _unit: &Self::Unit) -> u64 {
        0
    }

    /// The run stops before its end. This wakes whoever waits for a thing that does not come any
    /// more. It can be called more than once.
    fn wake(&self) {}

    /// The system did not give a thread for each seat ([`run_scoped`]), and the others never begin.
    /// This lets go of what they had to take, such as their ends of channels, so that nobody waits
    /// for them. The run has stopped before. [`run`] never needs it: a pool has its threads.
    fn dismiss(&self) {}

    /// All seats have ended. It is called once for each run, on the thread that called [`run`]:
    /// also after an error, and when the pool was busy and no seat began. Its error is told when
    /// there was none before.
    fn close(&self) -> Result<(), Self::Error> {
        Ok(())
    }

    /// Stop the run with `error`. The first error is the one that is told.
    fn fail(&self, error: Self::Error) {
        let turn = self.turn();
        lock(&turn.wrong).get_or_insert(error);
        turn.stop.store(true, Relaxed);
        self.wake();
    }

    /// Do `f`. A panic in it stops the run, and goes on in the caller of [`run`] when all seats have
    /// ended. [`run`] does each seat and each unit this way; a seat that has something left to do
    /// after a panic calls it itself.
    fn guarded<T>(&self, f: impl FnOnce() -> T) -> Option<T> {
        let panic = match catch_unwind(AssertUnwindSafe(f)) {
            Ok(done) => return Some(done),
            Err(panic) => panic,
        };
        let turn = self.turn();
        lock(&turn.panic).get_or_insert(panic);
        turn.stop.store(true, Relaxed);
        self.wake();
        None
    }
}

/// What the seats of one run share: when it began, and whether it stopped before its end. Each run
/// has a new one.
pub struct Turn<E> {
    start: Instant,
    stop: AtomicBool,
    wrong: Mutex<Option<E>>,
    panic: Mutex<Option<Box<dyn Any + Send>>>,
}

impl<E> Turn<E> {
    /// The clock of the run begins now.
    #[allow(clippy::new_without_default)]
    pub fn new() -> Self {
        Self {
            start: Instant::now(),
            stop: AtomicBool::new(false),
            wrong: Mutex::new(None),
            panic: Mutex::new(None),
        }
    }

    /// Whether an error or a panic has stopped the run: what is left is not done.
    pub fn stopped(&self) -> bool {
        self.stop.load(Relaxed)
    }

    /// The nanoseconds since the run began.
    pub fn since(&self) -> u64 {
        nanos(self.start, Instant::now())
    }

    /// The end of the run: its panic goes on in the caller, or its error is told.
    fn end(&self) -> Result<(), E> {
        let panic = lock(&self.panic).take();
        if let Some(panic) = panic {
            resume_unwind(panic);
        }
        lock(&self.wrong).take().map_or(Ok(()), Err)
    }
}

/// Why a run did not come to its end.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Failed<E> {
    /// The pool was at other work. Nothing ran.
    Busy,
    /// The first error of the run.
    Error(E),
}

impl<E: fmt::Display> fmt::Display for Failed<E> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Busy => f.write_str("the threads of the pool are at other work"),
            Self::Error(e) => e.fmt(f),
        }
    }
}

impl<E: std::error::Error + 'static> std::error::Error for Failed<E> {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Busy => None,
            Self::Error(e) => e.source(),
        }
    }
}

/// Run `rotary` with `beside` seats and `workers` workers, and return when all of them have ended.
/// What they did stands in `notes` then. Each seat has a thread for itself: the first one the
/// calling thread, the others threads of `pool`.
///
/// After an error or a panic no unit is worked on any more, and the seats come to their end. The
/// first error is returned; a panic goes on in the caller.
///
/// # Panics
/// When there is no worker, or when `pool` has fewer threads than the run has seats.
pub fn run<R: Rotary>(
    rotary: &R,
    pool: &Pool,
    beside: usize,
    workers: usize,
    notes: &mut Notes,
) -> Result<(), Failed<R::Error>> {
    assert!(
        beside + workers <= pool.workers(),
        "a rotary run needs a thread for each seat: {beside} seats and {workers} workers on a pool \
         of {}",
        pool.workers()
    );
    let ran = seats(rotary, beside, workers, notes, |count, seat| {
        pool.try_for_some_workers(count, |n, _| seat(n))
    });
    match ran {
        Ok(ended) => ended.map_err(Failed::Error),
        Err(Busy) => Err(Failed::Busy),
    }
}

/// [`run`] on threads that are started for this run and end with it: for a long run of a program
/// that has no pool. A seat begins as soon as it has its thread, before the last one is started. The
/// first seat is on the calling thread.
///
/// # Panics
/// When there is no worker, or when the system gives fewer threads than the run has seats. The seats
/// that had begun have ended then ([`Rotary::dismiss`]).
pub fn run_scoped<R: Rotary>(
    rotary: &R,
    beside: usize,
    workers: usize,
    notes: &mut Notes,
) -> Result<(), R::Error> {
    let new = || Ok(std::thread::Builder::new());
    let ran = seats(rotary, beside, workers, notes, |count, seat| {
        scoped(rotary, count, seat, new);
        Ok::<_, Infallible>(())
    });
    ran.unwrap_or_else(|never| match never {})
}

/// `seat(n)` for each `n` below `count` on a thread of its own, made by `new`.
fn scoped<R: Rotary>(
    rotary: &R,
    count: usize,
    seat: &(dyn Fn(usize) + Sync),
    new: impl Fn() -> io::Result<std::thread::Builder>,
) {
    std::thread::scope(|scope| {
        for n in 1..count {
            let thread = new().and_then(|new| new.spawn_scoped(scope, move || seat(n)));
            if let Err(e) = thread {
                rotary.guarded(|| panic!("a rotary run needs {count} threads, and has {n}: {e}"));
                rotary.dismiss();
                return;
            }
        }
        seat(0);
    });
}

/// The seats of a run, on the threads that `threads` gives them: it calls the seat with each number
/// below the count, or says why it calls none.
fn seats<R: Rotary, B>(
    rotary: &R,
    beside: usize,
    workers: usize,
    notes: &mut Notes,
    threads: impl FnOnce(usize, &(dyn Fn(usize) + Sync)) -> Result<(), B>,
) -> Result<Result<(), R::Error>, B> {
    assert!(workers > 0, "a rotary run needs a worker");
    let count = beside + workers;
    let clocks = notes.clocks;
    notes.begin(beside, count);
    let places: Vec<Mutex<&mut Seat>> = notes.seats.iter_mut().map(Mutex::new).collect();
    let seat = |seat: usize| {
        // on the stack of its own thread: two seats never write to the same cache line
        let mut notes = std::mem::take(&mut **lock(&places[seat]));
        let before = thread_clock(clocks);
        rotary.guarded(|| match seat.checked_sub(beside) {
            None => rotary.beside(seat),
            Some(worker) => work(rotary, worker, &mut notes),
        });
        let now = thread_clock(clocks);
        notes.cpu = now.0.saturating_sub(before.0);
        notes.queued = now.1.saturating_sub(before.1);
        **lock(&places[seat]) = notes;
    };
    let ran = threads(count, &seat);
    if let Some(Err(e)) = rotary.guarded(|| rotary.close()) {
        rotary.fail(e);
    }
    let ended = rotary.turn().end();
    ran.map(|()| ended)
}

/// A worker, from its first unit to its last.
fn work<R: Rotary>(rotary: &R, worker: usize, notes: &mut Seat) {
    let turn = rotary.turn();
    let mut worker = rotary.sit(worker);
    let mut asked = Instant::now();
    while let Some(unit) = rotary.next(&mut worker) {
        if turn.stopped() {
            continue;
        }
        let start = Instant::now();
        notes.starved += nanos(asked, start);
        if notes.units == 0 {
            notes.first = nanos(turn.start, start);
        }
        notes.units += 1;
        notes.weight += rotary.weight(&unit);
        // a worker that ended here would leave its slots with nobody, and a seat waiting for them
        match rotary.guarded(|| rotary.work(&mut worker, unit)) {
            Some(Ok(bytes)) => notes.bytes += bytes,
            Some(Err(e)) => rotary.fail(e),
            None => {}
        }
        asked = Instant::now();
        let took = nanos(start, asked);
        notes.times.push(took);
        notes.busy += took;
        notes.last = nanos(turn.start, asked);
    }
    rotary.rise(worker);
}

fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(|p| p.into_inner())
}

fn nanos(from: Instant, to: Instant) -> u64 {
    to.saturating_duration_since(from).as_nanos() as u64
}

/// The clocks the kernel keeps of the calling thread: its time on a core and its time waiting for
/// one, in nanoseconds. Linux only; (0, 0) elsewhere.
fn thread_clock(asked: bool) -> (u64, u64) {
    if !asked {
        return (0, 0);
    }
    let text = std::fs::read_to_string("/proc/thread-self/schedstat").unwrap_or_default();
    let mut numbers = text.split_whitespace().map(|n| n.parse().unwrap_or(0));
    (numbers.next().unwrap_or(0), numbers.next().unwrap_or(0))
}

/// What one seat of a run did. The times are in nanoseconds.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
#[non_exhaustive]
pub struct Seat {
    /// Whether it is a worker. The fields from `units` to `last` are those of a worker.
    pub worker: bool,
    /// Its units, the weight the plan gave them, and the bytes they made.
    pub units: u64,
    pub weight: u64,
    pub bytes: u64,
    /// The time each of them took, in their order.
    pub times: Vec<u64>,
    /// These times, added up.
    pub busy: u64,
    /// The time it waited for a unit that then came.
    pub starved: u64,
    /// When its first unit began and its last one ended, since the run began.
    pub first: u64,
    pub last: u64,
    /// The time its thread was on a core, and the time it waited for one. 0 unless
    /// [`Notes::thread_clocks`] asked for them.
    pub cpu: u64,
    pub queued: u64,
}

impl Seat {
    /// The notes of a seat before its run, with the memory it has.
    fn begin(&mut self, worker: bool) {
        let mut times = std::mem::take(&mut self.times);
        times.clear();
        *self = Self {
            worker,
            times,
            ..Self::default()
        };
    }
}

/// What the seats of the last run did. The next run can use the same: its memory stays.
#[derive(Debug, Clone, Default)]
pub struct Notes {
    clocks: bool,
    seats: Vec<Seat>,
}

/// How evenly the workers of a run were at work, in nanoseconds.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
#[non_exhaustive]
pub struct Balance {
    /// How long the worker was busy that was so least, and the one that was so most.
    pub busy_min: u64,
    pub busy_max: u64,
    /// The time the workers had nothing left before the last one ended, added up.
    pub idle: u64,
    /// The longest such time of one worker.
    pub tail: u64,
}

impl Notes {
    /// Have each seat read the kernel's clocks of its thread at its start and its end
    /// (`/proc/thread-self/schedstat`, Linux): two small reads a seat and run.
    pub fn thread_clocks(mut self, on: bool) -> Self {
        self.clocks = on;
        self
    }

    fn begin(&mut self, beside: usize, count: usize) {
        self.seats.resize_with(count, Seat::default);
        for (n, seat) in self.seats.iter_mut().enumerate() {
            seat.begin(n >= beside);
        }
    }

    /// The seats: those beside the workers first.
    pub fn seats(&self) -> &[Seat] {
        &self.seats
    }

    pub fn workers(&self) -> impl Iterator<Item = &Seat> {
        self.seats.iter().filter(|s| s.worker)
    }

    pub fn beside(&self) -> impl Iterator<Item = &Seat> {
        self.seats.iter().filter(|s| !s.worker)
    }

    /// The least, the median and the most that a worker has in `f`.
    pub fn of_workers(&self, f: impl Fn(&Seat) -> u64) -> (u64, u64, u64) {
        spread(&mut self.workers().map(f).collect::<Vec<_>>())
    }

    /// The shortest, the median and the longest time of a unit.
    pub fn unit_times(&self) -> (u64, u64, u64) {
        let times = self.workers().flat_map(|s| s.times.iter().copied());
        spread(&mut times.collect::<Vec<_>>())
    }

    pub fn balance(&self) -> Balance {
        let end = self.workers().map(|s| s.last).max().unwrap_or(0);
        Balance {
            busy_min: self.workers().map(|s| s.busy).min().unwrap_or(0),
            busy_max: self.workers().map(|s| s.busy).max().unwrap_or(0),
            idle: self.workers().map(|s| end - s.last).sum(),
            tail: self.workers().map(|s| end - s.last).max().unwrap_or(0),
        }
    }
}

/// The least, the median and the most of `all`, which is sorted here. 0 when there are none.
fn spread(all: &mut [u64]) -> (u64, u64, u64) {
    all.sort_unstable();
    let at = |i: usize| all.get(i).copied().unwrap_or(0);
    (at(0), at(all.len() / 2), at(all.len().saturating_sub(1)))
}

#[cfg(test)]
mod tests {
    use std::sync::mpsc::{Receiver, Sender, channel};

    use super::*;

    /// The seat beside the workers hands out ten numbers. All ends of the channel are here until
    /// their seats begin.
    struct Ten {
        turn: Turn<()>,
        to: Mutex<Option<Sender<u32>>>,
        from: Mutex<Receiver<u32>>,
        sum: Mutex<u32>,
    }

    impl Ten {
        fn new() -> Self {
            let (to, from) = channel();
            Self {
                turn: Turn::new(),
                to: Mutex::new(Some(to)),
                from: Mutex::new(from),
                sum: Mutex::new(0),
            }
        }
    }

    impl Rotary for Ten {
        type Unit = u32;
        type Worker = ();
        type Error = ();

        fn turn(&self) -> &Turn<()> {
            &self.turn
        }

        fn beside(&self, _seat: usize) {
            let to = lock(&self.to).take();
            to.into_iter()
                .for_each(|to| (0..10).for_each(|n| to.send(n).unwrap()));
        }

        fn sit(&self, _worker: usize) {}

        fn next(&self, _: &mut ()) -> Option<u32> {
            lock(&self.from).recv().ok()
        }

        fn work(&self, _: &mut (), n: u32) -> Result<u64, ()> {
            *lock(&self.sum) += n;
            Ok(0)
        }

        fn dismiss(&self) {
            lock(&self.to).take();
        }
    }

    #[test]
    fn a_run_on_threads_of_its_own() {
        for workers in [1, 4] {
            let (ten, mut notes) = (Ten::new(), Notes::default());
            assert_eq!(run_scoped(&ten, 1, workers, &mut notes), Ok(()));
            assert_eq!(*lock(&ten.sum), 45);
            assert_eq!(notes.workers().map(|s| s.units).sum::<u64>(), 10);
        }
    }

    /// The workers that have begun wait for the seat beside them, which never does.
    #[test]
    fn a_thread_that_is_refused_ends_the_run() {
        for threads in 0..4 {
            let ten = Ten::new();
            let left = Mutex::new(threads);
            let new = || match &mut *lock(&left) {
                0 => Err(io::Error::other("no more")),
                left => {
                    *left -= 1;
                    Ok(std::thread::Builder::new())
                }
            };
            let ran = catch_unwind(AssertUnwindSafe(|| {
                seats(&ten, 1, 4, &mut Notes::default(), |count, seat| {
                    scoped(&ten, count, seat, new);
                    Ok::<_, Infallible>(())
                })
            }));
            let said = ran.unwrap_err().downcast::<String>().unwrap();
            let has = threads + 1;
            assert_eq!(
                *said,
                format!("a rotary run needs 5 threads, and has {has}: no more")
            );
        }
    }

    #[test]
    fn the_spread_of_the_workers_and_their_balance() {
        let notes = |seats: Vec<Seat>| Notes {
            seats,
            clocks: false,
        };
        let seat = |worker, busy, last| Seat {
            worker,
            busy,
            last,
            ..Seat::default()
        };
        // a seat beside the workers is left out
        let four = notes(vec![
            seat(false, 0, 500),
            seat(true, 40, 100),
            seat(true, 10, 60),
            seat(true, 0, 0),
        ]);
        // nothing left for 0 + 40 + 100; the first worker stood 100
        let balance = Balance {
            busy_min: 0,
            busy_max: 40,
            idle: 140,
            tail: 100,
        };
        assert_eq!(four.balance(), balance);
        assert_eq!(four.of_workers(|s| s.busy), (0, 10, 40));
        assert_eq!(notes(Vec::new()).balance(), Balance::default());
        assert_eq!(notes(Vec::new()).of_workers(|s| s.busy), (0, 0, 0));
        assert_eq!(spread(&mut []), (0, 0, 0));
        assert_eq!(spread(&mut [7]), (7, 7, 7));
        assert_eq!(spread(&mut [9, 1, 5, 3]), (1, 5, 9));
    }
}
