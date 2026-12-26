use std::{
    collections::{BTreeMap, HashMap},
    fmt::{Debug, Display, Formatter},
    sync::{
        Arc, Mutex,
        atomic::{AtomicUsize, Ordering::SeqCst},
    },
    time::Duration,
};

use arrow_array::RecordBatch;
use futures_util::{TryStreamExt, stream::BoxStream};
use object_store::{
    CopyOptions, GetOptions, GetResult, ListResult, MultipartUpload, ObjectMeta, ObjectStore,
    ObjectStoreExt, PutMultipartOptions, PutOptions, PutPayload, PutResult, UploadPart,
    memory::InMemory, path::Path,
};
use parquet::{arrow::arrow_writer::ArrowWriterOptions, file::properties::WriterProperties};
use tokio::{runtime::Runtime, sync::Barrier};

use super::{
    Error, FileHints, FileSink, Folder, NewFile, Options, Output, Pages, ParquetRotaryEngine, Plan,
    Pool, Request, SMALL, Store, StoreOptions, Table,
    tests::{COLUMNS, SIZES, folder, rows},
};

type Files = Vec<(String, FileHints)>;
type Answer<T> = object_store::Result<T>;

/// Long past what any machine needs: the end of a test that would wait for ever.
const FOR_EVER: Duration = Duration::from_secs(120);

/// Holds the first `of` requests until all of these are under way. Made one after the other they
/// get no answer.
#[derive(Debug)]
struct Gate {
    of: usize,
    /// A file that is asked for before the others and not held.
    before: Option<Path>,
    came: AtomicUsize,
    all: Barrier,
}

impl Gate {
    async fn pass(&self, file: &Path) -> Answer<()> {
        if self.before.as_ref() == Some(file) || self.came.fetch_add(1, SeqCst) >= self.of {
            return Ok(());
        }
        let all = tokio::time::timeout(FOR_EVER, self.all.wait()).await;
        all.map(drop).map_err(|_| object_store::Error::Generic {
            store: "slow",
            source: "the requests come one after the other".into(),
        })
    }
}

/// A store in memory that counts its requests, can hold them and can refuse to take files.
#[derive(Debug, Default)]
struct Slow {
    files: InMemory,
    gates: Mutex<HashMap<Kind, Arc<Gate>>>,
    gets: AtomicUsize,
    puts: AtomicUsize,
    parts: Arc<AtomicUsize>,
    /// The requests that are under way.
    now: AtomicUsize,
    /// The files it takes before it is full; 0 is no end.
    room: usize,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
enum Kind {
    Head,
    Get,
    Put,
}

impl Slow {
    /// The number of a request, when it may go on.
    async fn answer(&self, kind: Kind, file: &Path) -> Answer<usize> {
        let counter = match kind {
            Kind::Put => &self.puts,
            Kind::Head | Kind::Get => &self.gets,
        };
        let number = counter.fetch_add(1, SeqCst);
        self.now.fetch_add(1, SeqCst);
        let gate = self.gates.lock().unwrap().get(&kind).cloned();
        let passed = match gate {
            Some(gate) => gate.pass(file).await,
            // others get their turn in between
            None => {
                tokio::task::yield_now().await;
                Ok(())
            }
        };
        self.now.fetch_sub(1, SeqCst);
        passed.map(|()| number)
    }

    /// Hold the next `of` requests of a kind until they are under way together.
    fn hold(&self, kind: Kind, of: usize) {
        self.hold_but(kind, of, None);
    }

    fn hold_but(&self, kind: Kind, of: usize, before: Option<Path>) {
        let gate = Gate {
            of,
            before,
            came: AtomicUsize::new(0),
            all: Barrier::new(of),
        };
        self.gates.lock().unwrap().insert(kind, Arc::new(gate));
    }

    /// Hold no more; every gate has had the requests it was made for.
    fn let_go(&self) {
        for (kind, gate) in self.gates.lock().unwrap().drain() {
            let came = gate.came.load(SeqCst);
            assert!(came >= gate.of, "{came} of {} {kind:?}", gate.of);
        }
    }

    fn taken(&self, counter: &AtomicUsize) -> usize {
        counter.swap(0, SeqCst)
    }
}

impl Display for Slow {
    fn fmt(&self, f: &mut Formatter) -> std::fmt::Result {
        f.write_str("slow")
    }
}

/// Counts the parts of a file.
#[derive(Debug)]
struct Counted(Box<dyn MultipartUpload>, Arc<AtomicUsize>);

#[async_trait::async_trait]
impl MultipartUpload for Counted {
    fn put_part(&mut self, part: PutPayload) -> UploadPart {
        self.1.fetch_add(1, SeqCst);
        self.0.put_part(part)
    }

    async fn complete(&mut self) -> Answer<PutResult> {
        self.0.complete().await
    }

    async fn abort(&mut self) -> Answer<()> {
        self.0.abort().await
    }
}

#[async_trait::async_trait]
impl ObjectStore for Slow {
    async fn put_opts(&self, to: &Path, bytes: PutPayload, how: PutOptions) -> Answer<PutResult> {
        let number = self.answer(Kind::Put, to).await?;
        if self.room > 0 && number >= self.room {
            return Err(object_store::Error::Generic {
                store: "slow",
                source: "full".into(),
            });
        }
        self.files.put_opts(to, bytes, how).await
    }

    async fn put_multipart_opts(
        &self,
        to: &Path,
        how: PutMultipartOptions,
    ) -> Answer<Box<dyn MultipartUpload>> {
        let upload = self.files.put_multipart_opts(to, how).await?;
        Ok(Box::new(Counted(upload, self.parts.clone())))
    }

    async fn get_opts(&self, from: &Path, how: GetOptions) -> Answer<GetResult> {
        let kind = if how.head { Kind::Head } else { Kind::Get };
        self.answer(kind, from).await?;
        self.files.get_opts(from, how).await
    }

    fn delete_stream(
        &self,
        all: BoxStream<'static, Answer<Path>>,
    ) -> BoxStream<'static, Answer<Path>> {
        self.files.delete_stream(all)
    }

    fn list(&self, below: Option<&Path>) -> BoxStream<'static, Answer<ObjectMeta>> {
        self.files.list(below)
    }

    async fn list_with_delimiter(&self, below: Option<&Path>) -> Answer<ListResult> {
        self.files.list_with_delimiter(below).await
    }

    async fn copy_opts(&self, from: &Path, to: &Path, how: CopyOptions) -> Answer<()> {
        self.files.copy_opts(from, to, how).await
    }
}

/// The files of `dir` below `g` in a store, with their sizes as hints.
fn stored(io: &Runtime, dir: &std::path::Path, files: &Files) -> (Arc<Slow>, Files) {
    let slow = Slow::default();
    let mut hinted = Files::new();
    for (name, _) in files {
        let bytes = std::fs::read(dir.join(name)).unwrap();
        let hints = FileHints {
            size: Some(bytes.len() as u64),
            ..FileHints::default()
        };
        hinted.push((name.clone(), hints));
        let to = Path::from(format!("g/{name}"));
        io.block_on(slow.files.put(&to, bytes.into())).unwrap();
    }
    (Arc::new(slow), hinted)
}

fn runtime() -> Runtime {
    let mut io = tokio::runtime::Builder::new_multi_thread();
    io.worker_threads(2).enable_all().build().unwrap()
}

fn place(io: &Runtime, slow: &Arc<Slow>) -> Store {
    Store::new(slow.clone(), Path::from("g"), io.handle().clone())
}

fn read(
    engine: &mut ParquetRotaryEngine,
    store: &Store,
    files: &Files,
    columns: &[&str],
) -> super::Result<Table> {
    let tables = engine.read(store, &[Request::new(files, columns)])?;
    Ok(tables.into_iter().next().unwrap())
}

#[test]
fn a_store_gives_what_a_folder_gives() {
    let io = runtime();
    let (dir, files) = folder(&SIZES);
    let (slow, hinted) = stored(&io, dir.path(), &files);
    for workers in [1, 8] {
        let options = Options::default().workers(workers).reads(1);
        let mut engine = ParquetRotaryEngine::new(options);
        for columns in [&COLUMNS[..], &["far", "maybe"], &["name"]] {
            let request = Request::new(&files, columns);
            let want = engine.read(&Folder::new(dir.path()), &[request]).unwrap();
            // with the sizes, and without them
            for files in [&hinted, &files] {
                let got = read(&mut engine, &place(&io, &slow), files, columns).unwrap();
                assert!(got == want[0], "{columns:?}");
            }
        }
    }
    // from a thread that is in async code
    let store = place(&io, &slow);
    let rows = io.block_on(async {
        read(
            &mut ParquetRotaryEngine::new(Options::default()),
            &store,
            &hinted,
            &["id"],
        )
    });
    assert_eq!(
        rows.unwrap().rows as i64,
        SIZES.iter().map(|s| s.0).sum::<i64>()
    );
}

#[test]
fn requests_are_few_and_under_way_together() {
    let io = runtime();
    let small = vec![(1000, 1000); 40];
    for (sizes, columns, most_requests) in [
        (&small[..], &COLUMNS[..], 40),
        // a file of 12 row groups, of which a request brings several
        (&[(600_000, 50_000)], &COLUMNS[..], 12),
        // one column of eight: the bytes between are not asked for
        (&[(600_000, 50_000)], &["far"], 12),
    ] {
        let (dir, files) = folder(sizes);
        let (slow, hinted) = stored(&io, dir.path(), &files);
        let store = place(&io, &slow);
        let request = Request::new(&hinted, columns);
        let mut engine = ParquetRotaryEngine::new(Options::default());
        let plan = Plan::new(&store, &[request], &Pool::new(8)).unwrap();
        let cut = hinted[0].1.size > Some(SMALL);
        assert_eq!(cut, sizes.len() == 1);
        slow.taken(&slow.gets);
        let mut output = Output::new(&plan, Pages::default(), None).unwrap();
        let did = engine.run(&store, &plan, &mut output).unwrap();
        let gets = slow.taken(&slow.gets);
        assert_eq!(did.reads as usize, gets);
        assert!(
            gets <= most_requests,
            "{gets} requests of {}",
            plan.parts.len()
        );
        // the same requests again, 16 of them or all together
        slow.hold(Kind::Get, gets.min(16));
        engine.run(&store, &plan, &mut output).unwrap();
        slow.let_go();
        assert_eq!(slow.taken(&slow.gets), gets);
    }
}

/// Files of a store that are given one by one: the rows of a folder, each file once, and as many
/// requests under way as in a read of whole tables. The columns of a file come from two requests.
#[test]
fn the_files_of_a_store_are_given_one_by_one() {
    let io = runtime();
    let small = vec![(1000, 1000); 40];
    // small files, and large ones that are cut
    for sizes in [&small[..], &SIZES[..]] {
        let (dir, files) = folder(sizes);
        let (slow, hinted) = stored(&io, dir.path(), &files);
        let store = place(&io, &slow);
        let requests = |files| [&["far", "id"][..], &["name"]].map(|c| Request::new(files, c));
        let mut engine = ParquetRotaryEngine::new(Options::default().workers(4));
        let want = engine.read_batches(&Folder::new(dir.path()), &requests(&files));
        let want = want.unwrap();
        for together in [None, Some(16)] {
            slow.taken(&slow.gets);
            if let Some(together) = together.filter(|_| sizes.len() == 40) {
                slow.hold(Kind::Get, together);
            }
            let calls = AtomicUsize::new(0);
            let requests = requests(&hinted);
            let did = engine.for_each_file(&store, &requests, |number, its| {
                calls.fetch_add(1, SeqCst);
                assert!(
                    its.iter().eq(want.iter().map(|all| &all[number])),
                    "{number}"
                );
                Ok::<_, Error>(())
            });
            slow.let_go();
            assert_eq!(calls.into_inner(), files.len());
            assert_eq!(did.unwrap().reads as usize, slow.taken(&slow.gets));
        }
    }
}

/// Without hints the sizes and the footers are asked for, those of many files together.
#[test]
fn a_plan_without_hints_asks_for_the_files_together() {
    let io = runtime();
    let (dir, files) = folder(&[(1000, 1000); 40]);
    let (slow, _) = stored(&io, dir.path(), &files);
    let request = Request::new(&files, &["id"]);
    // the first file is asked for before the others: it says what types the columns have
    for kind in [Kind::Head, Kind::Get] {
        slow.hold_but(kind, 16, Some(Path::from("g/part0")));
    }
    Plan::new(&place(&io, &slow), &[request], &Pool::new(8)).unwrap();
    slow.let_go();
    assert_eq!(slow.taken(&slow.gets), 2 * files.len());
}

#[test]
fn an_object_that_is_absent_or_short_is_an_error_and_no_hang() {
    let io = runtime();
    let (dir, files) = folder(&SIZES);
    let (slow, hinted) = stored(&io, dir.path(), &files);
    let mut engine = ParquetRotaryEngine::new(Options::default());
    for name in ["part1", "part3"] {
        let at = Path::from(format!("g/{name}"));
        let good = io
            .block_on(async { slow.files.get(&at).await.unwrap().bytes().await })
            .unwrap();
        // shorter than its hint: the end that is there is no footer, or a part is not whole
        let short = good.slice(..good.len() / 2);
        io.block_on(slow.files.put(&at, short.into())).unwrap();
        let got = read(&mut engine, &place(&io, &slow), &hinted, &["id"]);
        assert!(got.is_err(), "{name}");
        io.block_on(slow.files.delete(&at)).unwrap();
        let got = read(&mut engine, &place(&io, &slow), &hinted, &["id"]);
        let Err(Error::Io { file, source }) = got else {
            panic!("{name}: {:?}", got.map(|t| t.rows));
        };
        assert_eq!(
            (file.as_str(), source.kind()),
            (name, std::io::ErrorKind::NotFound)
        );
        // the same for files that are given one by one
        let given = |engine: &mut ParquetRotaryEngine, name: &str| {
            let request = [Request::new(&hinted, &["id"])];
            let its = |number: usize, _: &[RecordBatch]| {
                assert_ne!(hinted[number].0, name);
                Ok::<_, Error>(())
            };
            engine.for_each_file(&place(&io, &slow), &request, its)
        };
        assert!(matches!(given(&mut engine, name), Err(Error::Io { file, .. }) if file == name));
        io.block_on(slow.files.put(&at, good.into())).unwrap();
        given(&mut engine, "").unwrap();
        read(&mut engine, &place(&io, &slow), &hinted, &["id"]).unwrap();
    }
}

fn all(io: &Runtime, slow: &Slow) -> BTreeMap<String, Vec<u8>> {
    io.block_on(async {
        let files: Vec<_> = slow.files.list(None).try_collect().await.unwrap();
        let mut out = BTreeMap::new();
        for file in files {
            let bytes = slow.files.get(&file.location).await.unwrap().bytes().await;
            out.insert(file.location.to_string(), bytes.unwrap().to_vec());
        }
        out
    })
}

fn cut_at(group: usize) -> ArrowWriterOptions {
    let properties = WriterProperties::builder().set_max_row_group_row_count(Some(group));
    ArrowWriterOptions::new().with_properties(properties.build())
}

/// Whole files and files that are cut, sent whole and sent in parts.
#[test]
fn a_store_gets_the_bytes_a_folder_gets() {
    let io = runtime();
    let (small, large) = (rows(0, 3000), rows(5, 200_000));
    let files: Vec<_> = (0..40)
        .map(|i| NewFile {
            path: format!("a{i}/chunk"),
            rows: if i % 8 == 0 { &large } else { &small },
            options: cut_at(70_000),
        })
        .collect();
    let dir = tempfile::tempdir().unwrap();
    let mut engine = ParquetRotaryEngine::new(Options::default());
    engine.write(&Folder::new(dir.path()), &files).unwrap();
    for (whole, part) in [(16 << 20, 8 << 20), (1 << 20, 300_000), (0, 100_000)] {
        let slow = Arc::new(Slow::default());
        // the writing seat goes on while files are sent
        if whole > 0 {
            slow.hold(Kind::Put, 3);
        }
        let options = StoreOptions {
            whole,
            part,
            ..StoreOptions::default()
        };
        let store = place(&io, &slow).with_options(options);
        engine.write(&store, &files).unwrap();
        slow.let_go();
        let got = all(&io, &slow);
        assert_eq!(got.len(), files.len());
        for file in &files {
            let want = std::fs::read(dir.path().join(&file.path)).unwrap();
            assert!(got[&format!("g/{}", file.path)] == want, "{}", file.path);
        }
        assert_eq!(slow.taken(&slow.parts) > 0, whole < 16 << 20);
    }
}

#[test]
fn a_store_that_takes_no_more_is_an_error_and_no_hang() {
    let io = runtime();
    let (small, large) = (rows(0, 3000), rows(5, 200_000));
    let files: Vec<_> = (0..60)
        .map(|i| NewFile {
            path: format!("chunk{i}"),
            rows: if i == 0 { &large } else { &small },
            options: cut_at(70_000),
        })
        .collect();
    let mut engine = ParquetRotaryEngine::new(Options::default());
    for room in [1, 30, 59] {
        let slow = Arc::new(Slow {
            room,
            ..Slow::default()
        });
        let e = engine.write(&place(&io, &slow), &files).unwrap_err();
        assert!(e.to_string().contains("full"), "{e}");
        // nothing is under way any more
        assert_eq!(slow.now.load(SeqCst), 0);
    }
    engine.write(&place(&io, &Arc::default()), &files).unwrap();
}

/// The runtime of the store has ended: told, and not waited for.
#[test]
fn a_store_without_its_runtime_is_an_error() {
    let io = runtime();
    let store = place(&io, &Arc::default());
    io.shutdown_background();
    assert!(
        store
            .put("x", vec!["y".into()])
            .and_then(|()| store.finish())
            .is_err()
    );
}
