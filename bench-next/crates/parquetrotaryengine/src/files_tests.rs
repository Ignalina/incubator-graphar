//! Files that are given one by one, each as soon as it is decoded.

use std::{
    collections::BTreeMap,
    fs::File,
    io,
    panic::{AssertUnwindSafe, catch_unwind},
    path::Path,
    sync::{
        Arc, Mutex,
        atomic::{AtomicUsize, Ordering::SeqCst},
        mpsc::channel,
    },
    time::Duration,
};

use arrow_array::{ArrayRef, FixedSizeBinaryArray, RecordBatch};
use parquet::arrow::ArrowWriter;

use super::{
    Error, FileHints, FileSource, Folder, Options, ParquetRotaryEngine, Pool, Request, SMALL,
    Stats,
    plan::Plan,
    tests::{COLUMNS, Files, folder, rows},
};

/// Long past what any machine needs: the end of a test that would wait for ever.
const FOR_EVER: Duration = Duration::from_secs(120);

/// `f`, and an end of the test when `f` has none.
fn ends<T: Send + 'static>(f: impl FnOnce() -> T + Send + 'static) -> T {
    let (to, from) = channel();
    std::thread::spawn(move || to.send(catch_unwind(AssertUnwindSafe(f))));
    match from.recv_timeout(FOR_EVER).expect("the run has no end") {
        Ok(done) => done,
        Err(panic) => std::panic::resume_unwind(panic),
    }
}

/// The options with so many workers and seats that read.
fn with(workers: usize, reads: usize) -> Options {
    Options::default().workers(workers).reads(reads)
}

/// The files with their batches, all of them kept.
fn given<S: FileSource>(
    engine: &mut ParquetRotaryEngine,
    source: &S,
    requests: &[Request],
) -> super::Result<(Stats, BTreeMap<usize, Vec<RecordBatch>>)> {
    let all = Mutex::new(BTreeMap::new());
    let stats = engine.for_each_file(source, requests, |number, batches| {
        let twice = all.lock().unwrap().insert(number, batches.to_vec());
        assert!(twice.is_none(), "file {number} twice");
        Ok::<_, Error>(())
    })?;
    Ok((stats, all.into_inner().unwrap()))
}

/// Small files, one with a single row, some with row groups, and four that are cut when there are
/// more workers than one.
const MANY: [(i64, usize); 9] = [
    (1000, 1000),
    (300_000, 70_000),
    (9000, 2000),
    (4, 3),
    (300_000, 70_000),
    (300_000, 100_000),
    (5000, 5000),
    (300_000, 70_000),
    (20_000, 20_000),
];

fn alone(source: &Folder, requests: &[Request], workers: usize) -> bool {
    let plan = Plan::of_files(source, requests, &Pool::new(2), workers);
    plan.unwrap().alone
}

/// The same rows as [`read_batches`](ParquetRotaryEngine::read_batches), each file once, by one
/// request and by three with other columns, whether the files are given alone or after all of them.
#[test]
fn each_file_is_given_once_with_its_rows() {
    let (dir, files) = folder(&MANY);
    let source = Folder::new(dir.path());
    let backwards: Files = files.iter().rev().cloned().collect();
    let one = [Request::new(&files, &COLUMNS)];
    let three = [
        Request::new(&files, &["far", "maybe"]),
        Request::new(&backwards, &["name", "ok"]),
        Request::all(&files).without(&["rate", "name"]),
    ];
    let mut ways = Vec::new();
    for requests in [&one[..], &three[..]] {
        for (workers, reads) in [(1, 1), (1, 4), (3, 2), (8, 4)] {
            ways.push(alone(&source, requests, workers));
            let mut engine = ParquetRotaryEngine::new(with(workers, reads));
            let want = engine.read_batches(&source, requests).unwrap();
            // all kept, and none: the next is then decoded into the same memory
            let (stats, got) = given(&mut engine, &source, requests).unwrap();
            assert!(got.keys().copied().eq(0..files.len()));
            for (request, want) in want.iter().enumerate() {
                assert!(want.iter().eq(got.values().map(|its| &its[request])));
            }
            let calls = AtomicUsize::new(0);
            let again = engine.for_each_file(&source, requests, |number, batches| {
                calls.fetch_add(1, SeqCst);
                assert!(batches.iter().eq(want.iter().map(|its| &its[number])));
                Ok::<_, Error>(())
            });
            assert_eq!(calls.into_inner(), files.len());
            assert_eq!(again.unwrap().decoded, stats.decoded);
        }
    }
    // both ways were taken
    assert!(ways.contains(&true) && ways.contains(&false), "{ways:?}");
}

/// When files are given alone, and when all are read first.
#[test]
fn few_large_files_are_cut_before_they_are_given() {
    let large = (300_000, 70_000);
    let (dir, files) = folder(&[large; 9]);
    assert!(std::fs::metadata(dir.path().join("part0")).unwrap().len() > SMALL);
    let source = Folder::new(dir.path());
    let first = |n: usize, workers: usize, columns: &[&str]| {
        let files = files[..n].to_vec();
        alone(&source, &[Request::new(&files, columns)], workers)
    };
    // each worker has as much to do as the others, or nearly
    assert!(first(1, 1, &COLUMNS));
    assert!(first(4, 4, &COLUMNS));
    assert!(first(8, 4, &COLUMNS));
    assert!(first(9, 4, &COLUMNS));
    // one worker of four has all there is, or half of them have nothing
    assert!(!first(1, 4, &COLUMNS));
    assert!(!first(2, 4, &COLUMNS));
    assert!(!first(5, 4, &COLUMNS));
    // the bytes between the wanted columns are left out when the files are cut
    assert!(!first(8, 4, &["ok"]));
    // nothing small is cut
    let (dir, files) = folder(&[(5000, 5000), (10, 10)]);
    assert!(alone(&Folder::new(dir.path()), &[Request::all(&files)], 8));
}

/// Without a batch that is kept, a worker needs the memory of one file.
#[test]
fn the_memory_of_a_file_is_used_for_the_next() {
    // 160 KB for each of two columns
    let (dir, files) = folder(&[(20_000, 20_000); 30]);
    let source = Folder::new(dir.path());
    let requests = [Request::new(&files, &["id", "far"])];
    let nothing = |_: usize, _: &[RecordBatch]| Ok::<_, Error>(());
    for workers in [1, 4] {
        let mut engine = ParquetRotaryEngine::new(with(workers, 2));
        let first = engine.for_each_file(&source, &requests, nothing).unwrap();
        let most = 2 * workers as u64;
        assert!((2..=most).contains(&first.new_mappings), "{first:?}");
        assert_eq!((first.parts, first.decoded), (30, 30 * 20_000 * 16));
        // the same engine again: what the first run left is there
        let again = engine.for_each_file(&source, &requests, nothing).unwrap();
        assert!(again.new_mappings <= most - first.new_mappings);
    }
    let mut engine = ParquetRotaryEngine::new(with(1, 1).keep(0));
    let none = engine.for_each_file(&source, &requests, nothing).unwrap();
    assert_eq!(none.new_mappings, 60);
}

/// No more calls side by side than there are workers.
#[test]
fn the_calls_are_made_by_the_workers() {
    let (dir, files) = folder(&MANY);
    let source = Folder::new(dir.path());
    let requests = [Request::new(&files, &["id"])];
    let mut engine = ParquetRotaryEngine::new(with(6, 4));
    for most in [1, 2, 6] {
        engine.at_most(Some(most));
        let (now, highest) = (AtomicUsize::new(0), AtomicUsize::new(0));
        let ran = engine.for_each_file(&source, &requests, |_, _| {
            highest.fetch_max(now.fetch_add(1, SeqCst) + 1, SeqCst);
            std::thread::yield_now();
            now.fetch_sub(1, SeqCst);
            Ok::<_, Error>(())
        });
        ran.unwrap();
        assert!((1..=most).contains(&highest.into_inner()));
    }
}

#[derive(Debug)]
enum Mine {
    Engine(Error),
    Enough(usize),
}

impl From<Error> for Mine {
    fn from(e: Error) -> Self {
        Self::Engine(e)
    }
}

/// The error of the closure comes back as it is, and ends the run before the last file.
#[test]
fn an_error_of_the_closure_is_told() {
    let (dir, files) = folder(&[(3000, 1000); 200]);
    let source = Folder::new(dir.path());
    let requests = [
        Request::new(&files, &["id"]),
        Request::new(&files, &["name"]),
    ];
    for workers in [1, 4] {
        let mut engine = ParquetRotaryEngine::new(with(workers, 4));
        let calls = AtomicUsize::new(0);
        let ran = engine.for_each_file(&source, &requests, |_, _| {
            match calls.fetch_add(1, SeqCst) + 1 {
                call @ 5.. => Err(Mine::Enough(call)),
                _ => Ok(()),
            }
        });
        // one of those of the workers that had begun
        let Err(Mine::Enough(call)) = ran else {
            panic!("{ran:?}");
        };
        assert!((5..5 + workers).contains(&call), "{call}");
        assert!(calls.into_inner() < 5 + workers);
        // and that of the engine as one of the closure's kind
        let ran = engine.for_each_file(&source, &[Request::new(&files, &["ids"])], |_, _| {
            Err(Mine::Enough(0))
        });
        assert!(matches!(ran, Err(Mine::Engine(Error::File { .. }))));
        assert_eq!(given(&mut engine, &source, &requests).unwrap().1.len(), 200);
    }
}

/// A panic of the closure goes on in the caller, and the engine is as before.
#[test]
fn a_panic_of_the_closure_goes_on_in_the_caller() {
    // given alone, and after all of them
    for (sizes, workers) in [(&[(3000, 1000); 20][..], 4), (&[(300_000, 70_000)][..], 4)] {
        let (dir, files) = folder(sizes);
        let source = Folder::new(dir.path());
        let requests = [Request::new(&files, &["id"])];
        let mut engine = ParquetRotaryEngine::new(with(workers, 2));
        let last = files.len() - 1;
        let ran = catch_unwind(AssertUnwindSafe(|| {
            engine.for_each_file(&source, &requests, |number, _| {
                assert!(number != last, "not this one");
                Ok::<_, Error>(())
            })
        }));
        let said = ran.unwrap_err().downcast::<&str>().unwrap();
        assert_eq!(*said, "not this one");
        let again = given(&mut engine, &source, &requests).unwrap();
        assert_eq!(again.1.len(), files.len());
    }
}

/// Files with one number come from many requests, and one worker has a slot for each of them. The
/// reading goes on with that few, and comes to its end when a file cannot be read.
#[test]
fn many_requests_and_few_slots_come_to_an_end() {
    let sizes = [(2000, 500), (9000, 9000), (10, 10), (700, 700), (9000, 400)];
    let sizes: Vec<_> = sizes.iter().cycle().take(60).copied().collect();
    let (dir, files) = folder(&sizes);
    for reads in [1, 2, 8] {
        for missing in [None, Some(0), Some(30), Some(59)] {
            let (dir, files) = (dir.path().to_path_buf(), files.clone());
            let ran = ends(move || {
                let mut other: Files = files.iter().rev().cloned().collect();
                if let Some(missing) = missing {
                    // the hints say all that the plan wants to know, so that a worker finds out
                    let hints = FileHints {
                        size: Some(1000),
                        ..FileHints::default().rows(1)
                    };
                    other[missing] = ("nowhere".into(), hints);
                }
                let requests = [&files, &files, &files, &files, &other];
                let requests = requests.map(|files| Request::new(files, &["id", "far"]));
                let mut engine = ParquetRotaryEngine::new(with(1, reads));
                let got = given(&mut engine, &Folder::new(&dir), &requests);
                got.map(|(_, got)| got.len())
            });
            match missing {
                None => assert_eq!(ran.unwrap(), 60),
                Some(_) => {
                    assert!(matches!(&ran, Err(Error::Io { file, .. }) if file == "nowhere"))
                }
            }
        }
    }
}

/// A folder in which the reading of one file is a panic.
struct Panics(Folder, &'static str);

impl FileSource for Panics {
    type File = (bool, File);

    fn open(&self, path: &str) -> io::Result<Self::File> {
        Ok((path == self.1, self.0.open(path)?))
    }

    fn size(&self, file: &Self::File) -> io::Result<u64> {
        self.0.size(&file.1)
    }

    fn read(&self, file: &Self::File, into: &mut [u8], at: u64) -> io::Result<()> {
        assert!(!file.0, "a broken disk");
        self.0.read(&file.1, into, at)
    }
}

/// The unit of that file never gets whole. Its slots go back all the same, so that no seat waits
/// for one of them.
#[test]
fn a_panic_of_the_source_goes_on_in_the_caller() {
    let (dir, files) = folder(&[(9000, 9000); 40]);
    let hinted = |path: &Path| {
        let files = files.iter().map(|(name, _)| {
            let size = std::fs::metadata(path.join(name)).unwrap().len();
            let hints = FileHints {
                size: Some(size),
                ..FileHints::default().rows(9000)
            };
            (name.clone(), hints)
        });
        files.collect::<Files>()
    };
    let hinted = hinted(dir.path());
    for reads in [1, 2, 8] {
        for broken in ["part1", "part20", "part39"] {
            let (files, source) = (hinted.clone(), Panics(Folder::new(dir.path()), broken));
            let ran = ends(move || {
                let requests = [(); 4].map(|()| Request::new(&files, &["far"]));
                let mut engine = ParquetRotaryEngine::new(with(1, reads));
                let ran = catch_unwind(AssertUnwindSafe(|| {
                    given(&mut engine, &source, &requests).map(drop)
                }));
                *ran.unwrap_err().downcast::<&str>().unwrap()
            });
            assert_eq!(ran, "a broken disk");
        }
    }
}

/// Deleted rows are not given, and the values of byte arrays lie without gaps.
#[test]
fn deleted_rows_are_left_out() {
    let sizes = [(1000, 1000), (9000, 2000), (300_000, 70_000), (50, 50)];
    let (dir, files) = folder(&sizes);
    let source = Folder::new(dir.path());
    let files = files
        .into_iter()
        .zip(sizes)
        .map(|((name, hints), (rows, _))| {
            let rows = rows as u64;
            let hints = hints.skip_positions(rows, (0..rows).filter(|n| n % 7 < 3));
            (name, hints.unwrap())
        });
    let files: Files = files.collect();
    let requests = [
        Request::new(&files, &COLUMNS),
        Request::all(&files).without(&["id"]),
    ];
    let mut ways = Vec::new();
    for workers in [1, 8] {
        ways.push(alone(&source, &requests, workers));
        let mut engine = ParquetRotaryEngine::new(with(workers, 2));
        let want = engine.read_batches(&source, &requests).unwrap();
        let (stats, got) = given(&mut engine, &source, &requests).unwrap();
        assert!(stats.moved > 0);
        for (request, want) in want.iter().enumerate() {
            assert!(want.iter().eq(got.values().map(|its| &its[request])));
        }
    }
    assert_eq!(ways, [true, false]);
}

/// What the engine cannot give is told before the first call.
#[test]
fn nothing_is_given_before_an_error_of_the_plan() {
    let (dir, mut files) = folder(&[(100, 100); 3]);
    let source = Folder::new(dir.path());
    let mut engine = ParquetRotaryEngine::new(with(2, 1));
    let never = |_: usize, _: &[RecordBatch]| -> super::Result<()> { panic!("a call") };
    let fewer = files[..2].to_vec();
    let requests = [Request::new(&files, &["id"]), Request::new(&fewer, &["id"])];
    let ran = engine.for_each_file(&source, &requests, never);
    let told = ran.unwrap_err().to_string();
    assert_eq!(told, "requests with different numbers of files");
    let ran = engine.for_each_file(&source, &[Request::new(&files, &["ids"])], never);
    assert!(matches!(ran, Err(Error::File { .. })), "{ran:?}");
    // while the threads are at other work
    let pool = engine.pool();
    let engine = Mutex::new(engine);
    pool.for_some_workers(2, |seat, _| {
        if seat == 0 {
            let requests = [Request::new(&files, &["id"])];
            let mut engine = engine.lock().unwrap();
            let ran = engine.for_each_file(&source, &requests, never);
            assert!(matches!(ran, Err(Error::Busy)), "{ran:?}");
        }
    });
    let mut engine = engine.into_inner().unwrap();
    // a type that is not read here, in the last file and in the first
    let keys = [[1u8; 16], [2; 16]];
    let keys: ArrayRef = Arc::new(FixedSizeBinaryArray::try_from_iter(keys.iter()).unwrap());
    let batch = RecordBatch::try_from_iter([("id", keys)]).unwrap();
    let file = File::create(dir.path().join("keys")).unwrap();
    let mut writer = ArrowWriter::try_new(file, batch.schema(), None).unwrap();
    writer.write(&batch).unwrap();
    writer.close().unwrap();
    files.insert(0, ("keys".into(), FileHints::default()));
    let ran = engine.for_each_file(&source, &[Request::new(&files, &["id"])], never);
    assert!(matches!(ran, Err(Error::Unsupported { .. })), "{ran:?}");
}

/// Without a request there is nothing to give, and without a row a batch without rows.
#[test]
fn nothing_and_no_rows() {
    let dir = tempfile::tempdir().unwrap();
    let source = Folder::new(dir.path());
    let mut engine = ParquetRotaryEngine::new(with(2, 1));
    assert!(given(&mut engine, &source, &[]).unwrap().1.is_empty());
    let none = rows(0, 10).slice(0, 0);
    let file = File::create(dir.path().join("none")).unwrap();
    let mut writer = ArrowWriter::try_new(file, none.schema(), None).unwrap();
    writer.write(&none).unwrap();
    writer.close().unwrap();
    let files: Files = vec![("none".into(), FileHints::default()); 2];
    let (_, got) = given(&mut engine, &source, &[Request::all(&files)]).unwrap();
    assert_eq!(got.len(), 2);
    assert!(
        got.values()
            .all(|its| its[0].num_rows() == 0 && its[0].num_columns() == 8)
    );
}
