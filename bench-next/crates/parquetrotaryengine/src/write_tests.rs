use std::{
    collections::{HashMap, VecDeque},
    fs::File,
    io::{self, Write},
    ops::Range,
    path::Path,
    sync::{
        Arc, Condvar, Mutex,
        atomic::{AtomicBool, AtomicUsize, Ordering::Relaxed},
    },
    time::{Duration, Instant},
};

use arrow_array::{
    ArrayRef, BinaryArray, Int64Array, RecordBatch, StringArray, StructArray, UInt64Array,
    builder::{Int32Builder, ListBuilder, StringBuilder},
};
use arrow_schema::{ArrowError, Schema, SchemaRef};
use bytes::Bytes;
use parquet::{
    arrow::{
        ArrowWriter, arrow_reader::ParquetRecordBatchReaderBuilder,
        arrow_writer::ArrowWriterOptions,
    },
    basic::{Compression, Encoding},
    file::properties::{WriterProperties, WriterPropertiesBuilder},
};

use super::{
    Error, FileHints, FileSink, Folder, NewFile, Options, ParquetRotaryEngine, Picked, Request,
    Rows, SMALL, Written,
    plan::FLOOR,
    tests::{COLUMNS, column_of, mixed, rows},
    write::is_cut,
};

fn settings() -> WriterPropertiesBuilder {
    WriterProperties::builder().set_compression(Compression::SNAPPY)
}

fn options(properties: WriterPropertiesBuilder) -> ArrowWriterOptions {
    ArrowWriterOptions::new().with_properties(properties.build())
}

/// The file the `parquet` crate's own writer makes.
fn plain(batch: &RecordBatch, options: &ArrowWriterOptions) -> Vec<u8> {
    let mut out = Vec::new();
    let writer = ArrowWriter::try_new_with_options(&mut out, batch.schema(), options.clone());
    let mut writer = writer.unwrap();
    writer.write(batch).unwrap();
    writer.close().unwrap();
    out
}

fn read(path: &Path) -> RecordBatch {
    let reader = ParquetRecordBatchReaderBuilder::try_new(File::open(path).unwrap()).unwrap();
    let schema = reader.schema().clone();
    let rows = reader.metadata().file_metadata().num_rows() as usize;
    let batches = reader.with_batch_size(rows.max(1)).build().unwrap();
    let batches: Vec<_> = batches.collect::<Result<_, _>>().unwrap();
    arrow_select::concat::concat_batches(&schema, &batches).unwrap()
}

/// Lists, texts and a column with two leaves.
fn nested(n: i32) -> RecordBatch {
    let mut lists = ListBuilder::new(Int32Builder::new());
    let mut names = StringBuilder::new();
    for i in 0..n {
        for k in 0..i % 4 {
            lists.values().append_value(i * k);
        }
        lists.append(i % 7 != 0);
        names.append_option((i % 3 != 0).then(|| format!("name {}", i % 1000)));
    }
    let ids: ArrayRef = Arc::new(Int64Array::from_iter_values((0..i64::from(n)).map(mixed)));
    let names: ArrayRef = Arc::new(names.finish());
    let both = StructArray::try_from(vec![("id", ids.clone()), ("name", names.clone())]).unwrap();
    RecordBatch::try_from_iter([
        ("id", ids),
        ("list", Arc::new(lists.finish()) as ArrayRef),
        ("both", Arc::new(both)),
        ("name", names),
    ])
    .unwrap()
}

/// The same rows, every column one that can have nulls.
fn nullable(rows: &RecordBatch) -> RecordBatch {
    let schema = rows.schema();
    let fields = schema.fields().iter();
    let fields: Vec<_> = fields
        .map(|f| f.as_ref().clone().with_nullable(true))
        .collect();
    RecordBatch::try_new(Arc::new(Schema::new(fields)), rows.columns().to_vec()).unwrap()
}

fn tables() -> Vec<(&'static str, RecordBatch, ArrowWriterOptions)> {
    let group = |rows| settings().set_max_row_group_row_count(Some(rows));
    let delta = group(170_000)
        .set_column_dictionary_enabled("far".into(), false)
        .set_column_encoding("far".into(), Encoding::DELTA_BINARY_PACKED)
        .set_data_page_row_count_limit(7000);
    vec![
        ("small", rows(0, 1000), options(settings())),
        ("groups", rows(5, 1000), options(group(300))),
        ("none", rows(0, 0), options(settings())),
        ("large", rows(3, 200_000), options(group(70_000))),
        ("even", rows(3, 150_000), options(group(50_000))),
        ("nullable", nullable(&rows(3, 200_000)), options(delta)),
        ("nested", nested(150_000), options(group(50_000))),
        (
            "plain",
            rows(9, 100_000),
            options(settings().set_dictionary_enabled(false)),
        ),
        (
            "bare",
            rows(1, 120_000),
            options(settings()).with_skip_arrow_metadata(true),
        ),
    ]
}

#[test]
fn the_files_are_those_of_the_arrow_writer() {
    let tables = tables();
    let want: Vec<_> = tables.iter().map(|(_, rows, o)| plain(rows, o)).collect();
    for workers in [1, 3, 8] {
        let dir = tempfile::tempdir().unwrap();
        let mut engine = ParquetRotaryEngine::new(Options::default().workers(workers).reads(1));
        let files: Vec<_> = tables
            .iter()
            .map(|(name, rows, options)| NewFile {
                path: format!("a/{name}/chunk0"),
                rows,
                options: options.clone(),
            })
            .collect();
        // a second time over the first, with the slots that are there
        for _ in 0..2 {
            let written = engine.write(&Folder::new(dir.path()), &files).unwrap();
            // 8 columns in 3 groups, two times, and in 2; 4 in 3; 8 and 8 in one; 3 files are whole
            assert_eq!(
                (written.files, written.parts),
                (9, 24 + 24 + 16 + 12 + 8 + 8 + 3)
            );
            for ((file, (name, rows, _)), want) in files.iter().zip(&tables).zip(&want) {
                let path = dir.path().join(&file.path);
                assert!(std::fs::read(&path).unwrap() == *want, "{name}");
                let back = read(&path);
                assert_eq!(back.columns(), rows.columns(), "{name}");
            }
        }
    }
}

/// What a write notes of its workers: each part has a time, and no worker was busy for longer
/// than the run took.
#[test]
fn a_write_notes_what_its_workers_did() {
    let tables = tables();
    let dir = tempfile::tempdir().unwrap();
    let files: Vec<_> = tables
        .iter()
        .map(|(name, rows, options)| NewFile {
            path: format!("{name}/chunk0"),
            rows,
            options: options.clone(),
        })
        .collect();
    for clocks in [false, true] {
        let options = Options::default().workers(3).reads(1);
        let mut engine = ParquetRotaryEngine::new(options.thread_clocks(clocks));
        let w = engine.write(&Folder::new(dir.path()), &files).unwrap();
        assert!(w.part_min <= w.part_median && w.part_median <= w.part_max);
        assert!(w.part_max > 0 && w.part_max <= w.busy_max);
        assert!(w.busy_min <= w.busy_max && w.busy_max <= w.run);
        assert!(w.busy_max <= w.encoding && w.encoding <= 3 * w.run);
        assert!(w.tail <= w.idle && w.idle <= 3 * w.run);
        assert!(w.setup <= w.run && w.written_after <= w.run);
        // the kernel's clocks are read only when they are asked for
        let read = w.worker_cpu + w.worker_queued + w.writer_cpu > 0;
        let kept = std::fs::read_to_string("/proc/thread-self/schedstat").is_ok();
        assert_eq!(read, clocks && kept);
        // the counts: the pieces of the workers are those of the run, and what they made is
        // what lies in the files
        let (fewest, median, most) = w.worker_parts;
        assert!(fewest <= median && median <= most && most <= w.parts);
        assert!(most * 3 >= w.parts, "{w:?}");
        let on_disk = |file: &NewFile| std::fs::metadata(dir.path().join(&file.path)).unwrap();
        let on_disk: u64 = files.iter().map(|f| on_disk(f).len()).sum();
        // a file that is cut has its footer and the start of the file beside its pieces
        assert!(w.encoded > 0 && w.encoded <= on_disk, "{w:?}");
        assert!(w.worker_bytes.2 <= w.encoded && w.worker_bytes.2 * 3 >= w.encoded);
        assert!(w.worker_weight.0 <= w.worker_weight.2 && w.worker_weight.2 > 0);
        assert!(w.copied + w.beside <= w.encoded);
        // no worker stands for a slot: a whole file that finds none is encoded on the heap
        assert!(w.no_slot_files <= w.files);
        assert_eq!(w.blocked, 0);
        assert!(w.early_most <= w.parts);
    }
}

/// When a file is cut, by the sizes alone.
#[test]
fn a_file_is_cut_when_its_pieces_are_worth_it() {
    const MB: usize = 1_000_000;
    let small = SMALL as usize;
    // files, the values of each, its columns, its row groups, the workers: cut
    let table = [
        // tiny pieces, one file of many: whole
        (40, 5 * MB, 500, 1, 6, false),
        (40, 5 * MB, 100, 5, 6, false),
        // alone, one worker would be at it while the others stand
        (1, 5 * MB, 500, 1, 6, true),
        // too large to lie in memory
        (2, 100 * MB, 500, 1, 6, true),
        (1000, 34 * MB, 500, 1, 6, true),
        (1000, 33 * MB, 500, 1, 6, false),
        // pieces of 2.5 MB, and of just the least that is worth it
        (40, 5 * MB, 2, 1, 6, true),
        (1000, 20 * FLOOR, 10, 2, 6, true),
        (1000, 20 * FLOOR - 1, 10, 2, 6, false),
        // a small file is never cut
        (1, small, 1, 1, 6, false),
        (1, small + 1, 1, 1, 6, true),
        // heavy: more than a quarter of what each worker has to do
        (8, 5 * MB, 50, 1, 2, false),
        (7, 5 * MB, 50, 1, 2, true),
        // heavy, but the seat that writes needs longer for all pieces than a worker for one file
        (3, 5 * MB, 500, 1, 6, false),
        (2, 5 * MB, 500, 1, 6, true),
        (13, 5 * MB, 100, 1, 6, false),
        (12, 5 * MB, 100, 1, 6, true),
        (1, 5 * MB, 2000, 1, 6, false),
        // on many cores too
        (40, 5 * MB, 500, 1, 64, false),
        (40, 5 * MB, 2, 1, 64, true),
    ];
    for (files, values, columns, groups, workers, cut) in table {
        assert_eq!(
            is_cut(values, columns * groups, files * values, workers),
            cut,
            "{files} files of {values} bytes, {columns} columns, {groups} row groups, {workers} workers"
        );
    }
}

/// Eight files of many tiny columns: above [`SMALL`], and each is one piece, which any of the
/// seats writes. One of them alone is cut.
#[test]
fn large_files_of_tiny_pieces_are_whole() {
    let columns = |file: i64| {
        let ids = move |c: i64| (0..1500).map(move |row| (row * c + file) % 97);
        let column = move |c| Arc::new(Int64Array::from_iter_values(ids(c))) as ArrayRef;
        (0..400).map(move |c| (format!("c{c}"), column(c)))
    };
    let tables: Vec<_> = (0..8)
        .map(|file| RecordBatch::try_from_iter(columns(file)).unwrap())
        .collect();
    let files = plain_files(&tables);
    let mut engine = ParquetRotaryEngine::new(Options::default().workers(2).reads(4));
    for some in [&files[..], &files[..1]] {
        let dir = tempfile::tempdir().unwrap();
        let written = engine.write(&Folder::new(dir.path()), some).unwrap();
        let whole = some.len() > 1;
        let (parts, writers) = if whole { (8, 4) } else { (400, 1) };
        assert_eq!((written.parts, written.writers), (parts, writers));
        // a slot has room for the values of a whole file
        assert!(written.slot_bytes > SMALL || !whole);
        assert_eq!((written.no_slot_files, written.blocked), (0, 0));
        for (file, table) in some.iter().zip(&tables) {
            let got = std::fs::read(dir.path().join(&file.path)).unwrap();
            assert!(got == plain(table, &as_they_are()), "{}", file.path);
        }
    }
}

/// Ten rows that say of their width what they like, and note when they are asked for.
struct Noted<'a> {
    rows: RecordBatch,
    name: &'static str,
    width: usize,
    asked: &'a Mutex<Vec<&'static str>>,
}

impl Rows for Noted<'_> {
    fn schema(&self) -> SchemaRef {
        self.rows.schema()
    }

    fn len(&self) -> usize {
        self.rows.num_rows()
    }

    fn column(&self, column: usize, rows: Range<usize>) -> Result<ArrayRef, ArrowError> {
        self.asked.lock().unwrap().push(self.name);
        Rows::column(&self.rows, column, rows)
    }

    fn width(&self, _: usize) -> usize {
        self.width
    }
}

/// The largest pieces come first: whole files above [`SMALL`], then the pieces of files that are
/// cut, then the small files.
#[test]
fn no_large_file_is_the_last() {
    let asked = Mutex::default();
    let noted = |name, columns: usize, width| {
        let ids = |_| Arc::new(Int64Array::from_iter_values(0..10)) as ArrayRef;
        let columns = (0..columns).map(|c| (format!("c{c}"), ids(c)));
        Noted {
            rows: RecordBatch::try_from_iter(columns).unwrap(),
            name,
            width,
            asked: &asked,
        }
    };
    let rows = [
        noted("small", 1, 8),
        noted("cut", 2, 1_000_000),
        noted("whole", 100, 5000),
    ];
    let files: Vec<_> = rows
        .iter()
        .map(|rows| NewFile {
            path: rows.name.into(),
            rows,
            options: options(settings()),
        })
        .collect();
    let dir = tempfile::tempdir().unwrap();
    let one = Options::default().workers(1).reads(1);
    let written = ParquetRotaryEngine::new(one).write(&Folder::new(dir.path()), &files);
    assert_eq!(written.unwrap().parts, 4);
    let mut asked = asked.into_inner().unwrap();
    asked.dedup();
    assert_eq!(asked, ["whole", "cut", "small"]);
}

/// The `parquet` crate ends these row groups by their bytes, and only in a file as a whole.
#[test]
fn a_file_that_cannot_be_cut_is_one_part() {
    let dir = tempfile::tempdir().unwrap();
    let rows = rows(9, 100_000);
    let file = NewFile {
        path: "x".into(),
        rows: &rows,
        options: options(settings().set_max_row_group_bytes(Some(1 << 20))),
    };
    let want = plain(&rows, &file.options);
    let mut engine = ParquetRotaryEngine::new(Options::default());
    let written = engine.write(&Folder::new(dir.path()), &[file]).unwrap();
    assert!(written.parts == 1 && std::fs::read(dir.path().join("x")).unwrap() == want);
}

#[test]
fn what_is_written_is_read_by_the_engine() {
    let dir = tempfile::tempdir().unwrap();
    let place = Folder::new(dir.path());
    let table = rows(0, 200_000);
    let places = UInt64Array::from_iter_values((0..200_000).map(|i| i * 7919 % 200_000));
    let want = arrow_select::take::take_record_batch(&table, &places).unwrap();
    let picked = Picked { table, places };
    let mut engine = ParquetRotaryEngine::new(Options::default());
    let options = options(settings().set_max_row_group_row_count(Some(64_000)));
    let file = |path: &str| NewFile {
        path: path.into(),
        rows: &picked,
        options: options.clone(),
    };
    engine.write(&place, &[file("x"), file("y")]).unwrap();
    assert!(read(&dir.path().join("y")) == want);
    let files = vec![
        ("x".to_string(), FileHints::default()),
        ("y".to_string(), FileHints::default()),
    ];
    let request = Request::new(&files, &COLUMNS);
    let tables = engine.read(&place, &[request]).unwrap();
    let twice = arrow_select::concat::concat_batches(&want.schema(), [&want, &want]).unwrap();
    for (got, name) in tables[0].columns.iter().zip(COLUMNS) {
        assert!(*got == column_of(&twice, name), "{name}");
    }
}

/// Rows with something wrong in them.
struct Odd {
    rows: RecordBatch,
    how: How,
}

#[derive(Clone, Copy, PartialEq)]
enum How {
    /// The width is far too small, so nothing finds room in a slot.
    Narrow,
    Fails,
    Panics,
}

impl Rows for Odd {
    fn schema(&self) -> SchemaRef {
        self.rows.schema()
    }

    fn len(&self) -> usize {
        self.rows.num_rows()
    }

    fn column(&self, column: usize, rows: Range<usize>) -> Result<ArrayRef, ArrowError> {
        let at_fault = column == 1 && rows.end == self.rows.num_rows();
        match self.how {
            How::Fails if at_fault => Err(ArrowError::ComputeError("no such rows".into())),
            How::Panics if at_fault => panic!("rows that panic"),
            _ => Rows::column(&self.rows, column, rows),
        }
    }

    fn width(&self, column: usize) -> usize {
        match self.how {
            How::Narrow => 5,
            _ => self.rows.width(column),
        }
    }
}

fn one(engine: &mut ParquetRotaryEngine, dir: &Path, rows: &dyn Rows) -> super::Result<Written> {
    let group = settings().set_max_row_group_row_count(Some(20_000));
    let file = |path: String| NewFile {
        path,
        rows,
        options: options(group.clone()),
    };
    let files: Vec<_> = (0..3).map(|i| file(format!("f{i}"))).collect();
    engine.write(&Folder::new(dir), &files)
}

#[test]
fn a_page_that_finds_no_room_in_a_slot_is_written_too() {
    let dir = tempfile::tempdir().unwrap();
    let mut engine = ParquetRotaryEngine::new(Options::default());
    for (n, cut) in [(100_000, true), (60_000, false)] {
        let how = How::Narrow;
        let ids = Int64Array::from_iter_values((0..n).map(mixed));
        let columns = (0..9).map(|i| (format!("c{i}"), Arc::new(ids.clone()) as ArrayRef));
        let rows = RecordBatch::try_from_iter(columns).unwrap();
        let written = one(
            &mut engine,
            dir.path(),
            &Odd {
                rows: rows.clone(),
                how,
            },
        )
        .unwrap();
        assert_eq!(written.parts > 3, cut);
        // a whole file beside its slot, which is too small here; a column never takes a slot
        assert_eq!(written.beside > 0, !cut);
        assert!(written.held_most > 0);
        let group = settings().set_max_row_group_row_count(Some(20_000));
        let got = std::fs::read(dir.path().join("f1")).unwrap();
        assert!(got == plain(&rows, &options(group)));
    }
}

#[test]
fn an_error_ends_the_run_and_the_next_one_works() {
    let dir = tempfile::tempdir().unwrap();
    for workers in [1, 8] {
        let mut engine = ParquetRotaryEngine::new(Options::default().workers(workers).reads(1));
        for n in [100, 90_000] {
            let rows = rows(0, n);
            let how = How::Fails;
            let e = one(
                &mut engine,
                dir.path(),
                &Odd {
                    rows: rows.clone(),
                    how,
                },
            )
            .unwrap_err();
            assert!(e.to_string().contains("no such rows"), "{e}");
            let how = How::Panics;
            let odd = Odd {
                rows: rows.clone(),
                how,
            };
            let run = std::panic::AssertUnwindSafe(|| one(&mut engine, dir.path(), &odd));
            assert!(std::panic::catch_unwind(run).is_err());
            one(&mut engine, dir.path(), &rows).unwrap();
            assert!(read(&dir.path().join("f2")) == rows);
        }
    }
}

/// What a test shares with its rows and its place: how many pieces the workers have started,
/// and how many they were when the first bytes went to the file.
struct Gate {
    /// The pieces that open it when they are started.
    all: usize,
    /// No piece was started for this long: the workers stand. It opens then too.
    quiet: Duration,
    started: AtomicUsize,
    open: AtomicBool,
    at_open: AtomicUsize,
}

/// Long past what any machine needs: the end of a test that would wait for ever.
const FOR_EVER: Duration = Duration::from_secs(120);

impl Gate {
    fn new(all: usize, quiet: Duration) -> Self {
        Self {
            all,
            quiet,
            started: AtomicUsize::new(0),
            open: AtomicBool::new(false),
            at_open: AtomicUsize::new(0),
        }
    }

    /// The first call waits until the workers have started all pieces, or start no more.
    fn pass(&self) {
        if self.open.load(Relaxed) {
            return;
        }
        let mut seen = self.started.load(Relaxed);
        let mut last = Instant::now();
        while seen < self.all && last.elapsed() < self.quiet {
            std::thread::sleep(Duration::from_millis(5));
            let now = self.started.load(Relaxed);
            if now != seen {
                (seen, last) = (now, Instant::now());
            }
        }
        self.at_open.store(seen, Relaxed);
        self.open.store(true, Relaxed);
    }
}

/// Rows that count the pieces: a worker asks for the rows of a piece once.
struct Counted<'a>(&'a RecordBatch, &'a Gate);

impl Rows for Counted<'_> {
    fn schema(&self) -> SchemaRef {
        self.0.schema()
    }

    fn len(&self) -> usize {
        self.0.num_rows()
    }

    fn column(&self, column: usize, rows: Range<usize>) -> Result<ArrayRef, ArrowError> {
        self.1.started.fetch_add(1, Relaxed);
        Rows::column(self.0, column, rows)
    }

    fn width(&self, column: usize) -> usize {
        Rows::width(self.0, column)
    }

    fn has_nulls(&self, column: usize) -> bool {
        Rows::has_nulls(self.0, column)
    }
}

/// A folder whose files take no byte before the gate is open: a disk that does not answer.
struct Gated<'a>(Folder, &'a Gate);

struct GatedFile<'a>(File, &'a Gate);

impl Write for GatedFile<'_> {
    fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
        self.1.pass();
        self.0.write(bytes)
    }

    fn flush(&mut self) -> io::Result<()> {
        self.0.flush()
    }
}

impl<'a> FileSink for Gated<'a> {
    type File = GatedFile<'a>;

    fn create(&self, path: &str) -> io::Result<GatedFile<'a>> {
        let file = FileSink::create(&self.0, path)?;
        Ok(GatedFile(file, self.1))
    }

    fn close(&self, file: GatedFile<'a>) -> io::Result<()> {
        FileSink::close(&self.0, file.0)
    }
}

/// One wide column beside 40 narrow ones, in three row groups: 123 pieces, many more than the
/// slots. The disk takes nothing, and the workers encode every piece all the same: no worker
/// waits for the core that writes. (A worker that took a slot before it encoded stood here
/// after the first few pieces.)
#[test]
fn no_worker_waits_for_the_core_that_writes() {
    let n = 60_000;
    let wide = StringArray::from_iter_values((0..n).map(|i| format!("{:0>200}", mixed(i))));
    let narrow = Int64Array::from_iter_values((0..n).map(|i| i % 7));
    let mut columns = vec![("wide".to_string(), Arc::new(wide) as ArrayRef)];
    columns.extend((0..40).map(|i| (format!("c{i}"), Arc::new(narrow.clone()) as ArrayRef)));
    let rows = RecordBatch::try_from_iter(columns).unwrap();
    let settings = settings().set_max_row_group_row_count(Some(20_000));
    let gate = Gate::new(3 * 41, FOR_EVER);
    let counted = Counted(&rows, &gate);
    let file = NewFile {
        path: "f".into(),
        rows: &counted,
        options: options(settings.clone()),
    };
    let want = plain(&rows, &options(settings));
    let dir = tempfile::tempdir().unwrap();
    let mut engine = ParquetRotaryEngine::new(Options::default().workers(4).reads(1));
    let place = Gated(Folder::new(dir.path()), &gate);
    let written = engine.write(&place, &[file]).unwrap();
    assert_eq!(written.parts, 3 * 41);
    assert!(std::fs::read(dir.path().join("f")).unwrap() == want);
    // every piece was started before the first byte went to the file
    assert_eq!(gate.at_open.load(Relaxed), 3 * 41);
    // all of the file is less than the run may hold, so nothing could stop a worker
    assert!(written.may_hold as usize > want.len());
    assert_eq!((written.no_slot, written.blocked), (0, 0));
    // a piece of a file that is cut goes into no slot
    assert_eq!(written.copied, 0);
    assert!(written.encoded > 0 && written.encoded < want.len() as u64);
    assert!(written.held_most > 0 && written.held_most <= want.len() as u64);
}

/// The disk takes nothing, and the files are more than the run may hold: the workers go on
/// until that much waits to be written, and then they stand. The memory of a run has a limit.
#[test]
fn the_workers_stand_when_more_waits_than_the_run_may_hold() {
    let rows = rows(0, 200_000);
    let settings = settings().set_max_row_group_row_count(Some(10_000));
    let gate = Gate::new(usize::MAX, Duration::from_millis(1500));
    let counted = Counted(&rows, &gate);
    let files: Vec<_> = (0..2)
        .map(|i| NewFile {
            path: format!("f{i}"),
            rows: &counted,
            options: options(settings.clone()),
        })
        .collect();
    let want = plain(&rows, &options(settings.clone()));
    let dir = tempfile::tempdir().unwrap();
    let workers = 4;
    // less than one of the files, and more than the pieces that four workers have in hand
    let mut engine = ParquetRotaryEngine::new(
        Options::default()
            .workers(workers)
            .reads(1)
            .hold_at_most(1 << 20),
    );
    let place = Gated(Folder::new(dir.path()), &gate);
    let written = engine.write(&place, &files).unwrap();
    assert_eq!(written.may_hold, 1 << 20);
    for i in 0..2 {
        assert!(std::fs::read(dir.path().join(format!("f{i}"))).unwrap() == want);
    }
    let pieces = 2 * 20 * COLUMNS.len();
    assert_eq!(written.parts as usize, pieces);
    assert!(
        want.len() as u64 > written.may_hold,
        "the files are too small for this"
    );
    // the workers went on while nothing was written, and stopped before the end
    let started = gate.at_open.load(Relaxed);
    assert!(
        started > workers && started < pieces,
        "{started} of {pieces} pieces"
    );
    assert!(written.no_slot > 0 && written.blocked > 0);
    assert!(written.held_most > written.may_hold);
    assert!(written.held_most <= 2 * written.may_hold);
}

/// A folder that notes how many of its files are open at the same time. With `wait`, a file is
/// closed only when two have been open at the same time, or after `ALONE`: one seat that writes
/// file after file never has two open.
struct Together {
    folder: Folder,
    wait: bool,
    /// The files that are open now, and the most at one time.
    open: Mutex<(usize, usize)>,
    more: Condvar,
}

/// How long a file waits for a second one to be open: far longer than a seat needs to wake.
const ALONE: Duration = Duration::from_secs(20);

impl FileSink for Together {
    type File = File;

    fn create(&self, path: &str) -> io::Result<File> {
        let file = FileSink::create(&self.folder, path)?;
        let mut open = self.open.lock().unwrap();
        open.0 += 1;
        open.1 = open.1.max(open.0);
        self.more.notify_all();
        Ok(file)
    }

    fn close(&self, file: File) -> io::Result<()> {
        let open = self.open.lock().unwrap();
        let alone = |open: &mut (usize, usize)| self.wait && open.1 < 2;
        let (mut open, _) = self.more.wait_timeout_while(open, ALONE, alone).unwrap();
        open.0 -= 1;
        drop(open);
        FileSink::close(&self.folder, file)
    }
}

/// Whole files, 12 in 3 folders.
fn small_files(tables: &[RecordBatch]) -> Vec<NewFile<'_>> {
    let files = tables.iter().enumerate();
    files
        .map(|(i, table)| NewFile {
            path: format!("d{}/f{i}", i % 3),
            rows: table,
            options: options(settings()),
        })
        .collect()
}

/// Whole files are written by more than one seat: two of them are open at the same time, and never
/// more than there are seats that write. The files are those of the `parquet` crate's writer all
/// the same. With one seat beside the workers (`reads: 1`), and when every file is cut, one seat
/// writes.
#[test]
fn whole_files_are_written_by_more_than_one_seat() {
    let tables: Vec<RecordBatch> = (0..12).map(|i| rows(i * 100, 300 + i)).collect();
    let want: Vec<_> = tables
        .iter()
        .map(|table| plain(table, &options(settings())))
        .collect();
    for (reads, writers) in [(0, 4), (2, 2), (1, 1)] {
        let dir = tempfile::tempdir().unwrap();
        let place = Together {
            folder: Folder::new(dir.path()),
            wait: writers > 1,
            open: Mutex::new((0, 0)),
            more: Condvar::new(),
        };
        let mut engine = ParquetRotaryEngine::new(Options::default().workers(3).reads(reads));
        let files = small_files(&tables);
        let written = engine.write(&place, &files).unwrap();
        assert_eq!((written.files, written.parts), (12, 12));
        assert_eq!(written.writers, writers as u64);
        for (file, want) in files.iter().zip(&want) {
            assert!(std::fs::read(dir.path().join(&file.path)).unwrap() == *want);
        }
        let (open, most) = *place.open.lock().unwrap();
        assert_eq!(open, 0);
        let seats = if writers == 1 { 1..=1 } else { 2..=writers };
        assert!(seats.contains(&most), "{most} open, {writers} seats");
    }
    // fewer whole files than seats: a seat for each
    let dir = tempfile::tempdir().unwrap();
    let mut engine = ParquetRotaryEngine::new(Options::default());
    let two = small_files(&tables[..2]);
    let written = engine.write(&Folder::new(dir.path()), &two).unwrap();
    assert_eq!(written.writers, 2);
    // every file is cut: they are written one after the other, by one seat
    let large = rows(0, 90_000);
    let settings = settings().set_max_row_group_row_count(Some(20_000));
    let file = NewFile {
        path: "large".into(),
        rows: &large,
        options: options(settings.clone()),
    };
    let written = engine.write(&Folder::new(dir.path()), &[file]).unwrap();
    assert_eq!(written.writers, 1);
    assert!(written.parts > 1);
    let large = plain(&large, &options(settings));
    assert!(std::fs::read(dir.path().join("large")).unwrap() == large);
}

/// A folder that notes how many files are open and done, and what these were at each
/// [`FileSink::finish`]. The first file stays open until `others` are done and for some turns of
/// the scheduler more: a seat that ends meanwhile has no file left, and the run has.
struct Ends {
    folder: Folder,
    others: usize,
    now: Mutex<Files>,
    done: Condvar,
}

#[derive(Default)]
struct Files {
    made: usize,
    open: usize,
    done: usize,
    finished: Vec<(usize, usize)>,
}

/// A file and its number.
struct Numbered(File, usize);

impl Write for Numbered {
    fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
        self.0.write(bytes)
    }

    fn flush(&mut self) -> io::Result<()> {
        self.0.flush()
    }
}

impl Ends {
    fn new(dir: &Path, others: usize) -> Self {
        Self {
            folder: Folder::new(dir),
            others,
            now: Mutex::default(),
            done: Condvar::new(),
        }
    }
}

impl FileSink for Ends {
    type File = Numbered;

    fn create(&self, path: &str) -> io::Result<Numbered> {
        let file = FileSink::create(&self.folder, path)?;
        let mut now = self.now.lock().unwrap();
        now.open += 1;
        now.made += 1;
        Ok(Numbered(file, now.made))
    }

    fn close(&self, Numbered(file, number): Numbered) -> io::Result<()> {
        let mut now = self.now.lock().unwrap();
        if number == 1 {
            let early = |now: &mut Files| now.done < self.others;
            drop(self.done.wait_while(now, early).unwrap());
            (0..1000).for_each(|_| std::thread::yield_now());
            now = self.now.lock().unwrap();
        }
        now.open -= 1;
        now.done += 1;
        drop(now);
        self.done.notify_all();
        FileSink::close(&self.folder, file)
    }

    fn finish(&self) -> super::Result<()> {
        let mut now = self.now.lock().unwrap();
        let state = (now.open, now.done);
        now.finished.push(state);
        Ok(())
    }
}

/// The place is told of the end once, whatever the number of seats that write, and when no
/// file is open any more; after an error and after a panic too.
#[test]
fn the_place_is_told_of_the_end_once_after_the_last_file() {
    let tables: Vec<RecordBatch> = (0..12).map(|i| rows(i * 100, 300 + i)).collect();
    let large = rows(0, 90_000);
    let cut = || NewFile {
        path: "large".into(),
        rows: &large,
        options: options(settings().set_max_row_group_row_count(Some(20_000))),
    };
    for (reads, writers) in [(4, 4), (2, 2), (1, 1)] {
        let mut engine = ParquetRotaryEngine::new(Options::default().workers(3).reads(reads));
        for with_cut in [false, true] {
            let dir = tempfile::tempdir().unwrap();
            let mut files = small_files(&tables);
            if with_cut {
                files.push(cut());
            }
            // one seat alone could not wait for the others
            let others = if writers > 1 { files.len() - 1 } else { 0 };
            let place = Ends::new(dir.path(), others);
            let written = engine.write(&place, &files).unwrap();
            assert_eq!(written.writers, writers);
            let now = place.now.into_inner().unwrap();
            assert_eq!(now.finished, [(0, files.len())], "{writers} seats");
        }
        // a file that cannot be made, and rows that panic: the run ends, and tells it
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join("d1"), "a file and no folder").unwrap();
        let place = Ends::new(dir.path(), 0);
        let e = engine.write(&place, &small_files(&tables)).unwrap_err();
        assert!(matches!(e, Error::Io { .. }), "{e}");
        let now = place.now.into_inner().unwrap();
        assert_eq!((now.finished.len(), now.open), (1, 0));
        let odd = Odd {
            rows: tables[0].clone(),
            how: How::Panics,
        };
        let mut files = small_files(&tables);
        files[5].rows = &odd;
        let place = Ends::new(&dir.path().join("other"), 0);
        let run = std::panic::AssertUnwindSafe(|| engine.write(&place, &files));
        assert!(std::panic::catch_unwind(run).is_err());
        let now = place.now.into_inner().unwrap();
        assert_eq!((now.finished.len(), now.open), (1, 0));
    }
}

/// A store in memory that takes the bytes as they are and keeps those of the last `most` files:
/// of all files when there are no more.
struct Keeps {
    requests: usize,
    most: usize,
    has: Mutex<VecDeque<(String, Vec<Bytes>)>>,
}

impl Keeps {
    fn new(requests: usize, most: usize) -> Self {
        let has = Mutex::default();
        Self {
            requests,
            most,
            has,
        }
    }
}

impl FileSink for Keeps {
    type File = Vec<u8>;

    fn create(&self, _: &str) -> io::Result<Vec<u8>> {
        Err(io::Error::other("a file that is cut"))
    }

    fn close(&self, _: Vec<u8>) -> io::Result<()> {
        Ok(())
    }

    fn put(&self, path: &str, bytes: Vec<Bytes>) -> super::Result<()> {
        let mut has = self.has.lock().unwrap();
        has.push_back((path.to_string(), bytes));
        while has.len() > self.most {
            has.pop_front();
        }
        Ok(())
    }

    fn requests(&self) -> usize {
        self.requests
    }
}

/// Rows of 304 bytes that no compression makes smaller.
fn blobs(first: i64, n: i64) -> RecordBatch {
    let bytes = |row: i64| (0..38).flat_map(move |i| mixed(38 * row + i).to_le_bytes());
    let rows = (first..first + n).map(|row| bytes(row).collect::<Vec<u8>>());
    let column = Arc::new(BinaryArray::from_iter_values(rows)) as ArrayRef;
    RecordBatch::try_from_iter([("bytes", column)]).unwrap()
}

/// The values lie in the file as they are.
fn as_they_are() -> ArrowWriterOptions {
    let settings = settings().set_compression(Compression::UNCOMPRESSED);
    options(settings.set_dictionary_enabled(false))
}

/// A file of each of `tables`, whose values lie there as they are.
fn plain_files(tables: &[RecordBatch]) -> Vec<NewFile<'_>> {
    let mut files = small_files(tables);
    files.iter_mut().for_each(|f| f.options = as_they_are());
    files
}

/// The rows of `tables`, which seem to take so few bytes that a file finds no room in a slot.
fn narrow(tables: &[RecordBatch]) -> Vec<Odd> {
    let how = How::Narrow;
    let tables = tables.iter().cloned();
    tables.map(|rows| Odd { rows, how }).collect()
}

/// A place that never lets go of the bytes it has. They count as held to the end, and a run that
/// may hold one byte ends all the same: no worker waits for the place. The next run has slots.
#[test]
fn a_run_ends_when_the_place_keeps_every_byte() {
    let tables: Vec<RecordBatch> = (0..60).map(|i| blobs(i * 250, 250)).collect();
    let odd = narrow(&tables);
    let want: Vec<_> = tables
        .iter()
        .map(|table| plain(table, &options(settings())))
        .collect();
    let all: u64 = want.iter().map(|file| file.len() as u64).sum();
    for (workers, reads) in [(1, 1), (3, 1), (2, 4), (8, 4)] {
        let options = Options::default().workers(workers).reads(reads);
        let mut engine = ParquetRotaryEngine::new(options.hold_at_most(1));
        // the slots of a round stay away in the next
        let mut kept = Vec::new();
        for on_heap in [true, false, false] {
            let place = Keeps::new(4, usize::MAX);
            let mut files = small_files(&tables);
            for (file, odd) in files.iter_mut().zip(&odd).filter(|_| on_heap) {
                file.rows = odd;
            }
            let written = engine.write(&place, &files).unwrap();
            assert_eq!(written.may_hold, 1);
            // for the workers, the seats that write, and the files that are on their way
            assert_eq!(written.slots as usize, 2 * workers + reads + 4);
            // what the workers copied into a slot, and what was copied out of one for the
            // place, are two counts. There are more files than slots and workers, so some are
            // left when the place has half of the slots
            assert_eq!(written.copied + written.beside, all);
            assert!(written.copied_for_sink <= written.copied);
            assert!(written.copied_for_sink > 0);
            assert!(!on_heap || written.beside > all / 2);
            // all that was on the heap at any time is there at the end
            assert_eq!(written.held_most, written.beside + written.copied_for_sink);
            let has = place.has.into_inner().unwrap();
            let has: HashMap<String, Vec<Bytes>> = has.into_iter().collect();
            assert_eq!(has.len(), files.len());
            for (file, want) in files.iter().zip(&want) {
                assert!(has[&file.path].concat() == *want, "{}", file.path);
            }
            kept.push(has);
        }
    }
}

/// A place that has the last files at a time: the bytes on the heap have a limit, and it does
/// not grow with the number of files.
#[test]
fn the_heap_has_a_limit_when_the_place_lets_go_late() {
    let tables: Vec<RecordBatch> = (0..100).map(|i| blobs(i * 250, 250)).collect();
    let odd = narrow(&tables);
    let mut files = small_files(&tables);
    files.iter_mut().zip(&odd).for_each(|(f, odd)| f.rows = odd);
    let largest = tables
        .iter()
        .map(|table| plain(table, &options(settings())).len())
        .max();
    for (workers, reads) in [(1, 1), (4, 1), (4, 4)] {
        let options = Options::default().workers(workers).reads(reads);
        let mut engine = ParquetRotaryEngine::new(options.hold_at_most(1));
        let written = engine.write(&Keeps::new(5, 5), &files).unwrap();
        // what the place has, and one from each worker that saw that no seat had any to write
        let most = (5 + workers) * largest.unwrap();
        assert!(written.held_most as usize <= most, "{written:?}");
        assert!(written.beside as usize > 5 * most);
    }
}

/// A folder is done with a file when it has written it: no slot is copied for it, however few
/// there are, and the slots are those of the workers and the seats.
#[test]
fn a_folder_gets_the_slots_themselves() {
    let tables: Vec<RecordBatch> = (0..40).map(|i| rows(i * 100, 300 + i)).collect();
    let dir = tempfile::tempdir().unwrap();
    for (workers, reads) in [(1, 1), (1, 4), (3, 2)] {
        let mut engine = ParquetRotaryEngine::new(Options::default().workers(workers).reads(reads));
        let files = small_files(&tables);
        let written = engine.write(&Folder::new(dir.path()), &files).unwrap();
        assert_eq!(written.copied_for_sink, 0);
        assert_eq!(written.slots as usize, 2 * workers + reads);
        assert_eq!(written.copied + written.beside, written.encoded);
        for (file, table) in files.iter().zip(&tables) {
            let got = std::fs::read(dir.path().join(&file.path)).unwrap();
            assert!(got == plain(table, &options(settings())));
        }
    }
}

/// A place that is full after some bytes.
struct Full(AtomicUsize);

struct Part<'a>(&'a Full);

impl Write for Part<'_> {
    fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
        // several seats write at the same time
        let take = |left: usize| left.checked_sub(bytes.len());
        match self.0.0.try_update(Relaxed, Relaxed, take) {
            Ok(_) => Ok(bytes.len()),
            Err(_) => Err(io::Error::new(io::ErrorKind::StorageFull, "full")),
        }
    }

    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

/// `FileSink` for a borrowed place, whose files borrow it too.
impl<'a> FileSink for &'a Full {
    type File = Part<'a>;

    fn create(&self, _: &str) -> io::Result<Part<'a>> {
        Ok(Part(self))
    }

    fn close(&self, _: Part<'a>) -> io::Result<()> {
        Ok(())
    }
}

#[test]
fn a_full_disk_is_an_error_and_no_hang() {
    for n in [1000, 90_000] {
        let rows = rows(0, n);
        let settings = settings().set_max_row_group_row_count(Some(20_000));
        let file = |i: usize| NewFile {
            path: format!("f{i}"),
            rows: &rows,
            options: options(settings.clone()),
        };
        // many more parts than slots
        let files: Vec<_> = (0..24).map(file).collect();
        let bytes = plain(&rows, &options(settings.clone())).len();
        let mut engine = ParquetRotaryEngine::new(Options::default());
        for room in [0, bytes / 2, 3 * bytes + 5] {
            let e = engine.write(&&Full(room.into()), &files).unwrap_err();
            assert!(e.to_string().contains("full"), "{e}");
        }
        engine.write(&&Full((24 * bytes).into()), &files).unwrap();
    }
    let dir = tempfile::tempdir().unwrap();
    std::fs::write(dir.path().join("f0"), "a file and no folder").unwrap();
    let rows = rows(0, 10);
    let file = NewFile {
        path: "f0/x".into(),
        rows: &rows,
        options: options(settings()),
    };
    let e = ParquetRotaryEngine::new(Options::default()).write(&Folder::new(dir.path()), &[file]);
    assert!(matches!(e, Err(Error::Io { .. })));
}

/// A large file with encryption keys is written whole, and is read with its keys. (Cut, it could be
/// read by nobody.)
#[cfg(feature = "encryption")]
#[test]
fn an_encrypted_file_is_whole_and_can_be_read() {
    use parquet::{
        arrow::arrow_reader::ArrowReaderOptions,
        encryption::{decrypt::FileDecryptionProperties, encrypt::FileEncryptionProperties},
    };
    let key = b"0123456789abcdef".to_vec();
    let rows = rows(0, 200_000);
    for plain_footer in [false, true] {
        let keys = FileEncryptionProperties::builder(key.clone());
        let keys = keys.with_plaintext_footer(plain_footer).build().unwrap();
        let settings = settings()
            .set_max_row_group_row_count(Some(50_000))
            .with_file_encryption_properties(keys);
        let dir = tempfile::tempdir().unwrap();
        let mut engine = ParquetRotaryEngine::new(Options::default());
        let file = NewFile::new("x", &rows, options(settings));
        let written = engine.write(&Folder::new(dir.path()), &[file]).unwrap();
        assert_eq!(written.parts, 1);
        let keys = FileDecryptionProperties::builder(key.clone())
            .build()
            .unwrap();
        let how = ArrowReaderOptions::new().with_file_decryption_properties(keys);
        let file = File::open(dir.path().join("x")).unwrap();
        let reader = ParquetRecordBatchReaderBuilder::try_new_with_options(file, how).unwrap();
        let batches = reader.build().unwrap().map(Result::unwrap);
        let batches: Vec<_> = batches.collect();
        let back = arrow_select::concat::concat_batches(&rows.schema(), &batches).unwrap();
        assert!(back == rows);
        // without its keys it is an error
        let files = vec![("x".to_string(), FileHints::default())];
        let got = engine.read(&Folder::new(dir.path()), &[Request::new(&files, &["id"])]);
        assert!(matches!(got, Err(Error::Parquet { .. })), "{:?}", got.err());
    }
}
