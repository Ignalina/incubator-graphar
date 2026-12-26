// Licensed to the Apache Software Foundation (ASF) under one
// or more contributor license agreements.  See the NOTICE file
// distributed with this work for additional information
// regarding copyright ownership.  The ASF licenses this file
// to you under the Apache License, Version 2.0 (the
// "License"); you may not use this file except in compliance
// with the License.  You may obtain a copy of the License at
//
//   http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing,
// software distributed under the License is distributed on an
// "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY
// KIND, either express or implied.  See the License for the
// specific language governing permissions and limitations
// under the License.

//! The threads of a location. [`Cores::par_map`] runs what the readers, the writers and the
//! validator do file by file.

use std::sync::{
    Arc, Mutex, MutexGuard, OnceLock, PoisonError,
    atomic::{AtomicUsize, Ordering::Relaxed},
};

use gatling::{background::Job, gatling_forkjoin::gatling_for_each, gatling_map::Pool};

use crate::{Result, engine::Engine};

/// The threads of the engine. All work of a location is done on them, or by the caller alone when it
/// is little. They are started by the first call for the engine, or when the calls together have
/// started as many threads for themselves, and kept until the last clone is dropped.
#[derive(Clone, Default)]
pub(crate) struct Cores(Arc<Shared>);

#[derive(Default)]
struct Shared {
    engine: OnceLock<Engine>,
    /// How many cores there are, asked for once.
    count: OnceLock<usize>,
    /// The threads that calls have started for themselves, before there was an engine.
    lent: AtomicUsize,
    /// Gives memory back beside the work of the location.
    dropping: Mutex<Option<Job<()>>>,
}

/// The pieces of a job, and about how much work they are. It is counted in bytes of a Parquet file,
/// of which a core reads and decodes about 250 in a microsecond.
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct Load {
    pieces: usize,
    all: u64,
    largest: u64,
}

/// To see whether a file is there.
pub(crate) const LOOK: u64 = 1 << 10;
/// To open a file and read what it says of itself.
pub(crate) const OPEN: u64 = 8 << 10;
/// To make a file.
pub(crate) const MAKE: u64 = 16 << 10;
/// A row of a chunk file, which has two values or more: an index and a property, or the ends of an
/// edge. Numbers that rise are next to nothing in a file, and each of them is made all the same.
pub(crate) const ROW: u64 = 4;

/// So much work must be there for each thread beside the caller. To start one takes 20 to 45
/// microseconds, a third of the time of this at most.
const THREAD: u64 = 32 << 10;

impl Load {
    /// Pieces of these sizes.
    pub(crate) fn of(pieces: impl IntoIterator<Item = u64>) -> Self {
        pieces
            .into_iter()
            .fold(Self::default(), |load, piece| Self {
                pieces: load.pieces + 1,
                all: load.all.saturating_add(piece),
                largest: load.largest.max(piece),
            })
    }

    /// `pieces` of the same size.
    pub(crate) fn even(pieces: usize, size: u64) -> Self {
        Self {
            pieces,
            all: size.saturating_mul(pieces as u64),
            largest: size,
        }
    }

    /// The same pieces when each of them waits, for a store.
    pub(crate) fn waiting(self) -> Self {
        Self::even(self.pieces, u64::from(u32::MAX))
    }

    /// The threads that have enough to do, with the caller: the largest piece is work for one.
    fn threads(&self) -> usize {
        let others = self.all.saturating_sub(self.largest) / THREAD;
        usize::try_from(others).map_or(self.pieces, |n| self.pieces.min(n.saturating_add(1)))
    }
}

/// The cores that this process may use.
fn workers() -> usize {
    // the same in the unit tests on every machine, also on one with a single core
    #[cfg(test)]
    return 3;
    #[cfg(not(test))]
    gatling::gatling_forkjoin::default_workers()
}

impl Cores {
    /// The engine. It is made here, with its threads, when there is none yet.
    pub(crate) fn engine(&self) -> &Engine {
        self.0.engine.get_or_init(|| Engine::new(self.count()))
    }

    pub(crate) fn pool(&self) -> &Arc<Pool> {
        self.engine().pool()
    }

    /// Whether the threads have been started.
    pub(crate) fn started(&self) -> bool {
        self.0.engine.get().is_some()
    }

    /// The most threads that work for one call: as many as there are cores.
    pub(crate) fn count(&self) -> usize {
        *self.0.count.get_or_init(workers)
    }

    /// Drop `memory` beside the work that comes next. To give much of it back is long work, which
    /// the system does for one thread of a program at a time.
    pub(crate) fn drop_aside(&self, memory: impl Send + 'static) {
        self.dropped();
        // when there is no thread for it, it is dropped here
        let job = Job::try_spawn(move || drop(memory)).ok();
        *self.dropping() = job;
    }

    /// Wait until that memory is given back: before so much is asked for again.
    pub(crate) fn dropped(&self) {
        let job = self.dropping().take();
        // to drop it has no result
        let _ = job.map(Job::join);
    }

    fn dropping(&self) -> MutexGuard<'_, Option<Job<()>>> {
        let job = &self.0.dropping;
        job.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// `f` of each piece of `load`, by its number, the results in this order. At most `threads`
    /// threads work at the same time, the caller being one of them, never more than
    /// [`count`](Self::count), and only those that have enough to do: a job of little work is done by
    /// the caller.
    ///
    /// The threads take the next piece from one counter, as files differ in cost. The error of the
    /// first piece that has one is returned; later ones may have been run. A panic of `f` is raised
    /// again here. `f` can call this itself: the caller does what no other thread has time for.
    pub(crate) fn par_map<T: Send>(
        &self,
        load: Load,
        threads: Option<usize>,
        f: impl Fn(usize) -> Result<T> + Sync,
    ) -> Result<Vec<T>> {
        let n = load.pieces;
        let mut threads = threads.unwrap_or(usize::MAX).min(load.threads());
        if threads > 1 {
            threads = threads.min(self.count());
        }
        if threads <= 1 {
            return (0..n).map(f).collect();
        }
        if !self.started() {
            // All threads of the engine are many for one call of a program that makes no other. A
            // few calls that start their own have paid for them.
            let lent = self.0.lent.fetch_add(threads - 1, Relaxed) + threads - 1;
            if lent < Engine::threads(self.count()) {
                return gatling_for_each(n, threads, f).into_iter().collect();
            }
        }
        let results: Vec<Mutex<Option<Result<T>>>> = (0..n).map(|_| Mutex::new(None)).collect();
        let next = AtomicUsize::new(0);
        self.pool().for_some_seats(threads, |_, _| {
            loop {
                let i = next.fetch_add(1, Relaxed);
                let Some(result) = results.get(i) else { break };
                let done = f(i);
                *result.lock().unwrap_or_else(PoisonError::into_inner) = Some(done);
            }
        });
        let results = results.into_iter().map(|result| {
            let result = result.into_inner().unwrap_or_else(PoisonError::into_inner);
            result.expect("every index was run")
        });
        results.collect()
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use std::{
        collections::HashSet,
        panic::{AssertUnwindSafe, catch_unwind},
        thread::{self, ThreadId},
    };

    use super::*;
    use crate::{
        GraphArError, Location,
        location::{ChunkFile, Found},
    };

    /// So many pieces, each worth a thread.
    pub(crate) fn much(pieces: usize) -> Load {
        Load::even(pieces, THREAD)
    }

    /// The threads that ran something.
    #[derive(Default)]
    struct Ran(Mutex<HashSet<ThreadId>>);

    impl Ran {
        fn here(&self) {
            self.0.lock().unwrap().insert(thread::current().id());
        }

        fn count(self) -> usize {
            self.0.into_inner().unwrap().len()
        }
    }

    #[test]
    fn results_are_in_order_and_the_first_error_wins() {
        let cores = Cores::default();
        for threads in [None, Some(1), Some(2), Some(1000)] {
            for n in [0, 1, 2, 100] {
                let got = cores.par_map(much(n), threads, |i| Ok(i * i)).unwrap();
                assert_eq!(got, (0..n).map(|i| i * i).collect::<Vec<_>>());
            }
            let wrong = |i| match i {
                17 | 60 => Err(GraphArError::Other(format!("{i} is wrong"))),
                i => Ok(i),
            };
            let error = cores.par_map(much(100), threads, wrong).unwrap_err();
            assert_eq!(error.to_string(), "17 is wrong");
        }
    }

    #[test]
    fn a_panic_is_passed_on_and_the_threads_go_on() {
        let cores = Cores::default();
        for threads in [None, Some(1), Some(3), None, None, Some(2)] {
            let run = || {
                cores.par_map(much(50), threads, |i| {
                    assert_ne!(i, 33, "thirty-three");
                    Ok(i)
                })
            };
            let panic = catch_unwind(AssertUnwindSafe(run)).unwrap_err();
            let text = panic.downcast_ref::<String>().unwrap();
            assert!(text.contains("thirty-three"), "{text}");
            assert_eq!(cores.par_map(much(50), threads, Ok).unwrap().len(), 50);
        }
        assert!(cores.started());
    }

    #[test]
    fn a_thread_has_enough_to_do() {
        let threads = |sizes: &[u64]| Load::of(sizes.iter().copied()).threads();
        assert_eq!(threads(&[]), 0);
        assert_eq!(threads(&[1 << 40]), 1);
        assert_eq!(threads(&[THREAD, THREAD]), 2);
        assert_eq!(threads(&[THREAD, THREAD - 1]), 1);
        // the caller does the little ones too
        assert_eq!(threads(&[1 << 40, 1, 1, 1]), 1);
        assert_eq!(threads(&[THREAD / 8; 80]), 10);
        assert_eq!(threads(&[1 << 40; 80]), 80);
        // a file has its rows to decode, however few bytes they are
        let threads = |rows: u64| {
            let files = [1437, 158_719].map(|size| ChunkFile {
                file: Found {
                    path: "chunk0".into(),
                    size,
                },
                rows: rows..=rows,
            });
            Load::of(files.iter().map(ChunkFile::work)).threads()
        };
        assert_eq!((threads(1000), threads(100_000)), (1, 2));
        assert_eq!(Load::even(80, THREAD / 8).threads(), 10);
        assert_eq!(Load::of([1, 2, 3]).waiting().threads(), 3);
    }

    #[test]
    fn one_thread_one_piece_and_little_work_are_for_the_caller() {
        let (cores, ran) = (Cores::default(), Ran::default());
        for (load, threads) in [
            (much(100), Some(1)),
            (much(1), None),
            (much(0), None),
            (Load::even(1000, 10), None),
        ] {
            let here = |_| {
                ran.here();
                Ok(())
            };
            for _ in 0..20 {
                cores.par_map(load, threads, here).unwrap();
            }
        }
        assert_eq!(ran.count(), 1);
        assert!(!cores.started());
    }

    /// A few calls start the threads they have work for and end them. After that all calls have
    /// those of the engine.
    #[test]
    fn threads_are_kept_when_they_are_worth_it() {
        // of 3 cores each call starts 2 threads, and the engine has 7
        let cores = Cores::default();
        for _ in 0..3 {
            cores.par_map(much(50), None, Ok).unwrap();
            assert!(!cores.started());
        }
        let ran = Ran::default();
        for _ in 0..50 {
            let here = |_| {
                ran.here();
                Ok(())
            };
            cores.par_map(much(50), None, here).unwrap();
            assert!(cores.started());
        }
        // the caller and the same ones each time
        assert!(ran.count() <= Engine::threads(3) + 1);
    }

    #[test]
    fn at_most_so_many_work_at_the_same_time() {
        let (cores, ran) = (Cores::default(), Ran::default());
        let here = |_| {
            ran.here();
            Ok(())
        };
        cores.par_map(much(10_000), Some(2), here).unwrap();
        assert!(ran.count() <= 2);
    }

    #[test]
    fn calls_inside_calls_end_and_start_no_threads() {
        for started in [false, true] {
            let (cores, ran) = (Cores::default(), Ran::default());
            if started {
                cores.engine();
            }
            let sum = |all: Vec<usize>| all.into_iter().sum::<usize>();
            let got = cores.par_map(much(40), None, |i| {
                let middle = cores.par_map(much(10), None, |j| {
                    let inner = cores.par_map(much(10), Some(4), |k| {
                        ran.here();
                        Ok(i + j + k)
                    });
                    inner.map(sum)
                });
                middle.map(sum)
            });
            let want = |i: usize| (0..10).map(move |j| (0..10).map(|k| i + j + k).sum::<usize>());
            let want: Vec<usize> = (0..40).map(|i| want(i).sum()).collect();
            assert_eq!(got.unwrap(), want);
            // the caller, the threads of the engine, and before these as many at most
            let threads = Engine::threads(3);
            let before = if started { 0 } else { threads };
            assert!(ran.count() <= 1 + threads + before);
        }
    }

    /// The clones of a location, and the places below it, have the same threads; two callers have
    /// them at the same time, each inside its call while the other one is.
    #[test]
    fn clones_have_the_same_threads_at_the_same_time() {
        let place = Location::folder("graph");
        let other = place.clone();
        place.cores().engine();
        let both = std::sync::Barrier::new(2);
        let run = |place: &Location| {
            let result = place.cores().par_map(much(100), None, |i| {
                if i == 0 {
                    both.wait();
                }
                Ok(i)
            });
            assert_eq!(result.unwrap(), (0..100).collect::<Vec<_>>());
        };
        thread::scope(|scope| {
            scope.spawn(|| run(&place));
            scope.spawn(|| run(&other));
        });
        let pool = place.cores().pool();
        let below = [place.join("part"), place.join("/other/graph")];
        for same in below.into_iter().map(Result::unwrap).chain([other]) {
            assert!(Arc::ptr_eq(pool, same.cores().pool()));
        }
        let apart = Location::folder("graph");
        assert!(!Arc::ptr_eq(pool, apart.cores().pool()));
    }
}
