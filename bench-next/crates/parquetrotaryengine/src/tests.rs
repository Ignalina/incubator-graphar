use std::{
    collections::HashSet,
    fs::File,
    future::Future,
    io,
    ops::Range,
    path::Path,
    pin::Pin,
    sync::{Arc, Mutex},
    thread::ThreadId,
};

use arrow_array::{
    Array, ArrayRef, BooleanArray, Float32Array, Float64Array, Int32Array, Int64Array, RecordBatch,
    StringArray, cast::AsArray, types::*,
};
use parquet::{
    arrow::{
        ArrowWriter,
        arrow_reader::{ParquetRecordBatchReaderBuilder, RowSelection, RowSelector},
    },
    basic::Compression,
    file::{
        metadata::{ParquetMetaData, ParquetMetaDataReader},
        properties::WriterProperties,
    },
};

use super::{
    Buffer, Column, Error, FileHints, FileSource, Folder, NewFile, Options, Output, Pages,
    ParquetRotaryEngine, Plan, Pool, Request, SMALL, Table, Values,
    buffer::{BLOCK, Blocks, Supply, free_blocks},
    plan::{Cut, FLOOR, PAGE, Part},
};

pub(super) type Files = Vec<(String, FileHints)>;

pub(super) const COLUMNS: [&str; 8] = ["id", "far", "day", "mark", "rate", "ok", "maybe", "name"];

/// Numbers with no order in them, so that they do not become small.
pub(super) fn mixed(n: i64) -> i64 {
    let x = (n as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15);
    ((x ^ (x >> 29)).wrapping_mul(0xbf58_476d_1ce4_e5b9) >> 1) as i64
}

/// The rows `first..first + n` of one table: every type, with and without nulls.
pub(super) fn rows(first: i64, n: i64) -> RecordBatch {
    let at = first..first + n;
    let some = |i: i64| i % 3 != 0;
    let columns: Vec<(&str, ArrayRef)> = vec![
        ("id", Arc::new(Int64Array::from_iter_values(at.clone()))),
        (
            "far",
            Arc::new(Int64Array::from_iter_values(at.clone().map(mixed))),
        ),
        (
            "day",
            Arc::new(Int32Array::from_iter_values(
                at.clone().map(|i| i as i32 - 7),
            )),
        ),
        (
            "mark",
            Arc::new(Float32Array::from_iter_values(at.clone().map(|i| i as f32))),
        ),
        (
            "rate",
            Arc::new(Float64Array::from_iter_values(
                at.clone().map(|i| i as f64 / 3.0),
            )),
        ),
        (
            "ok",
            Arc::new(BooleanArray::from_iter(
                at.clone().map(|i| Some(i % 5 == 0)),
            )),
        ),
        (
            "maybe",
            Arc::new(Int64Array::from_iter(
                at.clone().map(|i| some(i).then_some(i)),
            )),
        ),
        (
            "name",
            Arc::new(StringArray::from_iter(
                at.map(|i| some(i).then(|| format!("n{i}"))),
            )),
        ),
    ];
    // nullable where a null is, required elsewhere
    let nullable = |c: &(&str, ArrayRef)| (c.0.to_string(), c.1.clone(), c.1.null_count() > 0);
    RecordBatch::try_from_iter_with_nullable(columns.iter().map(nullable)).unwrap()
}

fn write(path: &Path, batch: &RecordBatch, group: usize) -> ParquetMetaData {
    write_with(path, batch, group, Compression::SNAPPY)
}

fn write_with(path: &Path, batch: &RecordBatch, group: usize, how: Compression) -> ParquetMetaData {
    let properties = WriterProperties::builder()
        .set_compression(how)
        .set_max_row_group_row_count(Some(group))
        .set_dictionary_enabled(false)
        .build();
    let file = File::create(path).unwrap();
    let mut writer = ArrowWriter::try_new(file, batch.schema(), Some(properties)).unwrap();
    writer.write(batch).unwrap();
    writer.close().unwrap()
}

/// A folder with files of these rows, `(rows, rows of a row group)`, and their names.
pub(super) fn folder(sizes: &[(i64, usize)]) -> (tempfile::TempDir, Files) {
    let dir = tempfile::tempdir().unwrap();
    let mut first = 0;
    let mut files = Files::new();
    for (i, (n, group)) in sizes.iter().enumerate() {
        let name = format!("part{i}");
        write(&dir.path().join(&name), &rows(first, *n), *group);
        files.push((name, FileHints::default()));
        first += n;
    }
    (dir, files)
}

fn read_with(
    options: Options,
    dir: &Path,
    files: &Files,
    columns: &[&str],
) -> super::Result<Table> {
    let request = Request::new(files, columns);
    let tables = ParquetRotaryEngine::new(options).read(&Folder::new(dir), &[request])?;
    Ok(tables.into_iter().next().unwrap())
}

fn read(dir: &Path, files: &Files, columns: &[&str]) -> super::Result<Table> {
    read_with(Options::default(), dir, files, columns)
}

/// What the `parquet` crate's own Arrow reader gives, as a column of ours, without the rows that
/// the hints say to skip.
pub(super) fn by_arrow(dir: &Path, files: &Files, name: &str) -> Column {
    let mut batches = Vec::new();
    for (file, hints) in files {
        let file = File::open(dir.join(file)).unwrap();
        let mut reader = ParquetRecordBatchReaderBuilder::try_new(file).unwrap();
        batches.push(RecordBatch::new_empty(reader.schema().clone()));
        if let Some(rows) = &hints.skip_rows {
            reader = reader.with_row_selection(rows.clone());
        }
        batches.extend(reader.build().unwrap().map(Result::unwrap));
    }
    let schema = batches[0].schema();
    column_of(
        &arrow_select::concat::concat_batches(&schema, &batches).unwrap(),
        name,
    )
}

/// A column of `all` as one of ours.
pub(super) fn column_of(all: &RecordBatch, name: &str) -> Column {
    let array = all.column_by_name(name).unwrap();
    let nulls: Vec<u8> = (0..array.len())
        .map(|i| u8::from(array.is_null(i)))
        .collect();
    macro_rules! numbers {
        ($kind:ident, $arrow:ty) => {
            Values::$kind({
                let values = array.as_primitive::<$arrow>().iter();
                values
                    .map(Option::unwrap_or_default)
                    .collect::<Vec<_>>()
                    .into()
            })
        };
    }
    let values = match array.data_type() {
        arrow_schema::DataType::Int64 => numbers!(Int64, Int64Type),
        arrow_schema::DataType::Int32 => numbers!(Int32, Int32Type),
        arrow_schema::DataType::Float32 => numbers!(Float, Float32Type),
        arrow_schema::DataType::Float64 => numbers!(Double, Float64Type),
        arrow_schema::DataType::Boolean => {
            let values = array.as_boolean().iter();
            let values: Vec<u8> = values.map(|v| u8::from(v == Some(true))).collect();
            Values::Bool(values.into())
        }
        _ => {
            let (mut offsets, mut data) = (vec![0], Vec::new());
            for value in array.as_string::<i32>().iter() {
                data.extend_from_slice(value.unwrap_or_default().as_bytes());
                offsets.push(data.len() as i64);
            }
            Values::Bytes {
                offsets: offsets.into(),
                data: data.into(),
            }
        }
    };
    Column::made(name, values, nulls)
}

fn plan(dir: &Path, files: &Files, columns: &[&str]) -> Plan {
    Plan::new(
        &Folder::new(dir),
        &[Request::new(files, columns)],
        &Pool::new(2),
    )
    .unwrap()
}

/// Every row of every column is in one part, and in one only.
fn covers(plan: &Plan, columns: usize) {
    for column in 0..columns {
        let mut parts: Vec<_> = plan
            .parts
            .iter()
            .filter(|p| p.columns(columns).contains(&column))
            .map(|p| p.rows.clone())
            .collect();
        parts.sort_by_key(|r| (r.start, r.end));
        let mut at = 0;
        for rows in parts {
            assert_eq!(rows.start, at);
            at = rows.end;
        }
        assert_eq!(at, plan.tables[0].rows);
    }
}

/// Small files, files of several row groups, one large file and an empty one.
pub(super) const SIZES: [(i64, usize); 6] = [
    (1000, 1000),
    (300_000, 70_000),
    (1, 10),
    (50_000, 9_000),
    (0, 10),
    (20_001, 20_000),
];

#[test]
fn the_plan_covers_every_row_once_and_a_large_file_is_cut() {
    let (dir, files) = folder(&SIZES);
    let plan = plan(dir.path(), &files, &COLUMNS);
    covers(&plan, COLUMNS.len());
    let of = |file: usize| plan.parts.iter().filter(move |p| p.file == file);
    // 300000 rows in groups of 70000 are 5 row groups: each column of each is in one part,
    // alone, or with its neighbours where it is tiny (the last row group has 20000 rows)
    assert!(std::fs::metadata(dir.path().join("part1")).unwrap().len() > SMALL);
    let columns = of(1).map(|p| p.columns(COLUMNS.len()).len());
    assert_eq!(columns.sum::<usize>(), 5 * COLUMNS.len());
    let parts = of(1).count();
    assert!(
        (4 * COLUMNS.len() + 1..=5 * COLUMNS.len()).contains(&parts),
        "{parts} parts"
    );
    assert!(of(1).all(|p| p.cut != Cut::WholeFile));
    let places: Vec<u64> = of(1).map(|p| p.bytes.start).collect();
    assert!(places.is_sorted(), "as they lie in the file");
    for file in [0, 2, 3, 4, 5] {
        let cuts: Vec<Cut> = of(file).map(|p| p.cut).collect();
        assert_eq!(cuts, [Cut::WholeFile]);
    }
    // the files with the heaviest parts first: a whole file has all columns in its part, so it is
    // heavier than one column of a row group of the largest file
    let mut order: Vec<usize> = plan.parts.iter().map(|p| p.file).collect();
    order.dedup();
    assert_eq!(order, [3, 5, 1, 0, 2, 4]);
}

/// Numbers in order take next to nothing in a file and as much as others in the output.
#[test]
fn the_heaviest_part_is_that_with_the_most_output() {
    let dir = tempfile::tempdir().unwrap();
    let mut files = Files::new();
    for (name, n, order) in [("dense", 40_000, false), ("sparse", 500_000, true)] {
        let numbers = (0..n).map(|i| if order { 7 } else { mixed(i) });
        let array: ArrayRef = Arc::new(Int64Array::from_iter_values(numbers));
        let batch = RecordBatch::try_from_iter([("id", array)]).unwrap();
        write(&dir.path().join(name), &batch, 1 << 20);
        files.push((name.into(), FileHints::default()));
    }
    let plan = plan(dir.path(), &files, &["id"]);
    let size = |i: usize| plan.parts[i].bytes.end;
    assert_eq!((plan.parts[0].file, plan.parts[1].file), (1, 0));
    assert!(size(0) < size(1), "{} {}", size(0), size(1));
}

#[test]
fn a_file_of_4_mb_is_whole_and_one_byte_more_is_cut() {
    let (dir, mut files) = folder(&[(1000, 100)]);
    let cuts = |files: &Files| plan(dir.path(), files, &["id", "far"]).parts.len();
    assert_eq!(SMALL, 4 * 1024 * 1024);
    // zeros in front of the footer's length would break the file, so the footer is moved: the
    // file is made longer in front of it
    let path = dir.path().join("part0");
    let bytes = std::fs::read(&path).unwrap();
    let length = u32::from_le_bytes(bytes[bytes.len() - 8..][..4].try_into().unwrap());
    let at = bytes.len() - 8 - length as usize;
    // cut: 10 row groups, and the two tiny columns of each, neighbours in the file, in one part
    for (size, parts) in [(SMALL, 1), (SMALL + 1, 10)] {
        let mut long = bytes[..at].to_vec();
        long.resize(size as usize - (bytes.len() - at), 0);
        long.extend_from_slice(&bytes[at..]);
        std::fs::write(&path, long).unwrap();
        assert_eq!(cuts(&files), parts, "{size} bytes");
        files[0].1.size = Some(size);
        assert_eq!(cuts(&files), parts, "{size} bytes, hinted");
        files[0].1.size = None;
        let table = read(dir.path(), &files, &["far"]).unwrap();
        assert_eq!(table.columns, [by_arrow(dir.path(), &files, "far")]);
    }
}

#[test]
fn every_part_fits_a_slot() {
    let (dir, files) = folder(&SIZES);
    let plan = plan(dir.path(), &files, &COLUMNS);
    let mut output = Output::new(&plan, Pages::default(), None).unwrap();
    let mut engine = ParquetRotaryEngine::new(Options::default());
    let stats = engine
        .run(&Folder::new(dir.path()), &plan, &mut output)
        .unwrap();
    let largest = plan.parts.iter().map(|p| p.bytes.end - p.bytes.start).max();
    assert_eq!(largest, Some(plan.largest() as u64));
    assert!(stats.slot_bytes >= plan.largest() as u64);
}

/// What a run notes of its workers: each part has a time, the least busy worker is not busier
/// than the most busy one, and no worker waited longer than the run took.
#[test]
fn a_run_notes_what_its_workers_did() {
    let (dir, files) = folder(&SIZES);
    let plan = plan(dir.path(), &files, &COLUMNS);
    let mut output = Output::new(&plan, Pages::default(), None).unwrap();
    let options = Options::default().workers(3);
    for clocks in [false, true] {
        let mut engine = ParquetRotaryEngine::new(options.clone().thread_clocks(clocks));
        let stats = engine
            .run(&Folder::new(dir.path()), &plan, &mut output)
            .unwrap();
        assert_eq!(stats.parts, plan.parts.len() as u64);
        assert!(stats.part_min <= stats.part_median && stats.part_median <= stats.part_max);
        assert!(stats.part_max > 0 && stats.part_max <= stats.busy_max);
        assert!(stats.busy_min <= stats.busy_max && stats.busy_max <= stats.run);
        assert!(stats.busy_max <= stats.decoding && stats.decoding <= 3 * stats.run);
        assert!(stats.first_part > 0 && stats.first_part <= stats.run);
        assert!(stats.tail <= stats.run && stats.tail <= stats.idle);
        assert!(stats.idle <= 3 * stats.run && stats.starved <= 3 * stats.run);
        // the kernel's clocks are read only when they are asked for
        let read = stats.worker_cpu + stats.worker_queued + stats.reader_cpu > 0;
        let kept = std::fs::read_to_string("/proc/thread-self/schedstat").is_ok();
        assert_eq!(read, clocks && kept);
    }
}

/// The counts of a run, which do not depend on the clock: every part is handed over once, the
/// parts of the workers are those of the plan, a footer is parsed once a file (by the plan or
/// by a worker, never by both), the bytes that are read are those of the parts, and what is
/// decoded is the output.
#[test]
fn a_run_counts_what_does_not_depend_on_the_clock() {
    let (dir, mut files) = folder(&SIZES);
    let options = Options::default().workers(3).reads(2);
    let mut engine = ParquetRotaryEngine::new(options);
    for hinted in [false, true] {
        // without a column of byte arrays a small file with hints needs no footer in the plan
        let columns = &COLUMNS[..7];
        let plan = plan(dir.path(), &files, columns);
        let mut output = Output::new(&plan, Pages::default(), None).unwrap();
        let parts = plan.parts.len() as u64;
        let weight: usize = plan.parts.iter().map(|p| plan.weight(p)).sum();
        let read: usize = plan.parts.iter().map(|p| p.len()).sum();
        for _ in 0..2 {
            let stats = engine
                .run(&Folder::new(dir.path()), &plan, &mut output)
                .unwrap();
            // handed over: all parts, and all but the last of each time lay and waited
            assert!((1..=parts).contains(&stats.packs), "{stats:?}");
            assert_eq!(stats.lay, parts - stats.packs);
            assert!((1..=stats.pack_most).contains(&stats.first_pack));
            assert!(stats.pack_most * stats.packs >= parts);
            // each worker asks once for each of its parts, and once more at the end
            assert_eq!(stats.asks, parts + 3);
            assert!(stats.stood <= stats.found_none && stats.found_none <= stats.asks);
            assert!(stats.stood_beside <= stats.stood);
            assert!((1..=parts).contains(&stats.ahead_most));
            assert!(stats.ahead <= stats.asks * stats.ahead_most);
            // a slot is asked for once each time, and once more by a seat that then finds the
            // last part taken
            assert!(stats.no_slot_times <= stats.packs + 2);
            let (fewest, median, most) = stats.worker_parts;
            assert!(fewest <= median && median <= most && most <= parts);
            assert!(most * 3 >= parts);
            assert!(stats.worker_weight.2 as usize <= weight);
            assert!(stats.worker_weight.2 * 3 >= weight as u64);
            // the plan's weight is the room in the output: the workers fill exactly that
            // and one byte for each row without a value
            let nulls = output.tables[0].columns.iter().filter_map(Column::nulls);
            let nulls: usize = nulls.map(|n| n.iter().filter(|n| **n == 1).count()).sum();
            assert_eq!(stats.decoded, (weight + nulls) as u64);
            assert_eq!(stats.copied, weight as u64);
            assert!(stats.worker_decoded.2 <= stats.decoded);
            assert_eq!(stats.read_bytes, read as u64);
            assert!(stats.needed > 0 && stats.needed <= stats.read_bytes);
            // once a file
            assert_eq!(plan.footers() as u64 + stats.footers, files.len() as u64);
            assert_eq!(stats.footers, if hinted { 4 } else { 0 });
        }
        for (name, hints) in &mut files {
            let path = dir.path().join(name);
            let footer = File::open(&path).unwrap();
            let footer = ParquetMetaDataReader::new()
                .parse_and_finish(&footer)
                .unwrap();
            hints.size = Some(std::fs::metadata(&path).unwrap().len());
            hints.rows = Some(footer.file_metadata().num_rows() as u64);
        }
    }
}

/// A part is read from the start of the page of the file that holds its first byte: a column of
/// a row group of a large file, and the wanted columns of a small one.
#[test]
fn a_part_is_read_from_the_start_of_its_page() {
    assert_eq!(PAGE, 4096);
    // a file that is cut, with 4 row groups, and a small one
    let (dir, files) = folder(&[(300_000, 75_000), (9_000, 9_000)]);
    let footer = |i: usize| {
        let file = File::open(dir.path().join(&files[i].0)).unwrap();
        ParquetMetaDataReader::new()
            .parse_and_finish(&file)
            .unwrap()
    };
    let (large, small) = (footer(0), footer(1));
    for columns in [&COLUMNS[..], &["rate"][..], &["ok", "name"][..]] {
        let plan = plan(dir.path(), &files, columns);
        covers(&plan, columns.len());
        // where a column of the request starts in a row group
        let leaf = |column: usize| COLUMNS.iter().position(|c| *c == columns[column]);
        let start = |footer: &ParquetMetaData, group: usize, column: usize| {
            let chunk = footer.row_group(group).column(leaf(column).unwrap());
            chunk.byte_range().0
        };
        let mut inside = 0;
        for part in &plan.parts {
            let first = match part.cut {
                Cut::ColumnChunk { row_group, column } => start(&large, row_group, column),
                Cut::ColumnChunks {
                    row_group, first, ..
                } => start(&large, row_group, first),
                Cut::WholeFile => {
                    let starts = (0..columns.len()).map(|c| start(&small, 0, c));
                    starts.min().unwrap()
                }
            };
            assert_eq!(part.bytes.start, first - first % PAGE, "{part:?}");
            assert!(part.bytes.end > first);
            inside += usize::from(first % PAGE != 0);
        }
        assert!(inside > 0, "no part starts inside a page");
        let table = read(dir.path(), &files, columns).unwrap();
        for (got, name) in table.columns.iter().zip(columns) {
            assert_eq!(*got, by_arrow(dir.path(), &files, name));
        }
    }
}

/// Of a small file whose footer the plan has read, only the wanted columns are read: one column
/// of eight is a part of the file, and all eight are all but its footer.
#[test]
fn of_a_small_file_only_the_wanted_columns_are_read() {
    let dir = tempfile::tempdir().unwrap();
    let mut files = Files::new();
    let (mut sizes, mut chunks) = (0, 0);
    for i in 0..6 {
        let name = format!("part{i}");
        let path = dir.path().join(&name);
        write(&path, &rows(i * 9000, 9000), 9000);
        let footer = File::open(&path).unwrap();
        let footer = ParquetMetaDataReader::new()
            .parse_and_finish(&footer)
            .unwrap();
        assert_eq!(footer.num_row_groups(), 1);
        sizes += std::fs::metadata(&path).unwrap().len();
        // "ok" is the sixth column; it is read from the start of its page
        let (first, length) = footer.row_group(0).column(5).byte_range();
        chunks += first % PAGE + length;
        files.push((name, FileHints::default()));
    }
    let one = plan(dir.path(), &files, &["ok"]);
    for part in &one.parts {
        assert_eq!(part.cut, Cut::WholeFile);
        assert!(part.bytes.start > 0);
    }
    let read: u64 = one.parts.iter().map(|p| p.bytes.end - p.bytes.start).sum();
    assert_eq!(read, chunks);
    assert!(read * 3 < sizes, "{read} of {sizes} bytes");
    // all columns: all of the file but its footer
    let all = plan(dir.path(), &files, &COLUMNS);
    let most: u64 = all.parts.iter().map(|p| p.bytes.end - p.bytes.start).sum();
    assert!(most > read && most < sizes);
    for (columns, bytes) in [(&["ok"][..], read), (&COLUMNS[..], most)] {
        let request = [Request::new(&files, columns)];
        let source = Folder::new(dir.path());
        let mut engine = ParquetRotaryEngine::new(Options::default().workers(3).reads(2));
        let plan = engine.plan(&source, &request).unwrap();
        let mut output = Output::new(&plan, Pages::default(), None).unwrap();
        let stats = engine.run(&source, &plan, &mut output).unwrap();
        assert_eq!(stats.read_bytes, bytes);
        let tables = output.tables();
        for (got, name) in tables[0].columns.iter().zip(columns) {
            assert_eq!(*got, by_arrow(dir.path(), &files, name));
        }
    }
}

/// With hints the plan needs no footer of a small file. It reads the footer all the same when
/// the wanted columns are a small share of a file that is not tiny, and then not the file.
#[test]
fn a_hinted_small_file_is_read_narrow_when_that_is_less() {
    use super::plan::narrow;
    // a file that the read of the footer takes whole is never narrow
    assert!(!narrow(60_000, (1, 100)));
    assert!(!narrow(128 << 10, (1, 100)));
    // a tenth of a small file is, and all of it is not
    assert!(narrow(200 << 10, (1, 10)));
    assert!(!narrow(200 << 10, (10, 10)));
    // half of one is when that leaves out enough bytes
    assert!(!narrow(512 << 10, (5, 10)));
    assert!(narrow(1 << 20, (5, 10)));
    assert!(narrow(SMALL, (9, 10)));
    assert!(!narrow(SMALL, (95, 100)));
    assert!(!narrow(0, (0, 0)));
    assert!(!narrow(u64::MAX, (u64::MAX, 1)));
    // a first file without rows says nothing of the others
    assert!(!narrow(1 << 20, (0, 0)));

    let dir = tempfile::tempdir().unwrap();
    let mut files = Files::new();
    let mut sizes = 0;
    for i in 0..4 {
        let name = format!("part{i}");
        let path = dir.path().join(&name);
        write(&path, &rows(i * 40_000, 40_000), 40_000);
        let size = std::fs::metadata(&path).unwrap().len();
        assert!(size > 300_000 && size <= SMALL, "{size} bytes");
        sizes += size;
        let hints = FileHints {
            size: Some(size),
            rows: Some(40_000),
            ..FileHints::default()
        };
        files.push((name, hints));
    }
    // "ok" is a bit a row: narrow. All columns: the files whole, but the first, whose footer
    // the plan always reads.
    let one = plan(dir.path(), &files, &["ok"]);
    assert!(one.parts.iter().all(|p| p.bytes.start > 0));
    let bytes: u64 = one.parts.iter().map(|p| p.bytes.end - p.bytes.start).sum();
    assert!(bytes * 20 < sizes, "{bytes} of {sizes} bytes");
    let all = plan(dir.path(), &files, &COLUMNS[..7]);
    let whole = |p: &&Part| p.bytes.start == 0 && Some(p.bytes.end) == files[p.file].1.size;
    assert_eq!(all.parts.iter().filter(whole).count(), 3);
    let table = read(dir.path(), &files, &["ok"]).unwrap();
    assert_eq!(table.columns, [by_arrow(dir.path(), &files, "ok")]);
}

/// A column of a row group that writes little shares its part with its neighbours in the file.
/// One with no neighbour among the wanted columns has a part of its own, and so has one that
/// writes much.
#[test]
fn tiny_columns_of_a_large_file_share_a_part() {
    // 30 row groups of 10000 rows: no column of one writes as much as the floor
    let groups = 30;
    let (dir, files) = folder(&[(300_000, 10_000)]);
    assert!(std::fs::metadata(dir.path().join("part0")).unwrap().len() > SMALL);
    assert_eq!(FLOOR, 256 * 1024);
    let all = plan(dir.path(), &files, &COLUMNS);
    covers(&all, COLUMNS.len());
    let parts = all.parts.len();
    assert!(
        (groups..=groups * COLUMNS.len() / 2).contains(&parts),
        "{parts} parts"
    );
    for part in &all.parts {
        let columns = part.columns(COLUMNS.len()).len();
        match part.cut {
            Cut::ColumnChunks { count, .. } => assert!(count >= 2 && count == columns),
            Cut::ColumnChunk { .. } => assert_eq!(columns, 1),
            Cut::WholeFile => panic!("a large file is cut"),
        }
    }
    // "id", "day" and "rate" do not lie one after the other in the file
    let apart = plan(dir.path(), &files, &["id", "day", "rate"]);
    assert_eq!(apart.parts.len(), groups * 3);
    let alone = |p: &Part| matches!(p.cut, Cut::ColumnChunk { .. });
    assert!(apart.parts.iter().all(alone));
    // row groups of 75000 rows: 4 bytes a row are more than the floor, and "ok" between "rate"
    // and "maybe" has a byte a row and no tiny neighbour
    let (wide, wide_files) = folder(&[(300_000, 75_000)]);
    assert!(std::fs::metadata(wide.path().join("part0")).unwrap().len() > SMALL);
    let large = plan(wide.path(), &wide_files, &COLUMNS);
    assert_eq!(large.parts.len(), 4 * COLUMNS.len());
    assert!(large.parts.iter().all(alone));
    // the values are the same
    let table = read(dir.path(), &files, &COLUMNS).unwrap();
    for (got, name) in table.columns.iter().zip(COLUMNS) {
        assert_eq!(*got, by_arrow(dir.path(), &files, name));
    }
}

/// A folder that notes which threads open its files.
struct Noting<'a>(Folder, &'a Mutex<HashSet<ThreadId>>);

impl FileSource for Noting<'_> {
    type File = File;

    fn open(&self, path: &str) -> io::Result<File> {
        self.1.lock().unwrap().insert(std::thread::current().id());
        self.0.open(path)
    }

    fn size(&self, file: &File) -> io::Result<u64> {
        self.0.size(file)
    }

    fn read(&self, file: &File, into: &mut [u8], at: u64) -> io::Result<()> {
        self.0.read(file, into, at)
    }
}

/// The footers of a plan are read by the threads of the engine, the same ones in every call:
/// no thread is started for a plan.
#[test]
fn the_footers_are_read_on_the_standing_threads() {
    let (dir, files) = folder(&[(300, 100); 40]);
    let request = [Request::new(&files, &COLUMNS)];
    let (workers, reads) = (3, 2);
    let engine = ParquetRotaryEngine::new(Options::default().workers(workers).reads(reads));
    let seen = Mutex::new(HashSet::new());
    let source = Noting(Folder::new(dir.path()), &seen);
    let want = plan(dir.path(), &files, &COLUMNS);
    for _ in 0..4 {
        let got = engine.plan(&source, &request).unwrap();
        assert_eq!(got.parts, want.parts);
    }
    // the caller, which reads the first footer itself, and the threads of the pool: no more
    // in all four calls together
    let standing = seen.lock().unwrap().len();
    assert!(
        (1..=workers + reads + 1).contains(&standing),
        "{standing} threads"
    );
}

/// The threads of the engine do other work of the program, and the engine goes on afterwards. A
/// read and a write that come while other work is on them say so and do nothing; a plan is made.
#[test]
fn the_threads_of_the_engine_do_other_work() {
    let (dir, files) = folder(&[(300, 100); 5]);
    let source = Folder::new(dir.path());
    let request = [Request::new(&files, &COLUMNS)];
    let mut engine = ParquetRotaryEngine::new(Options::default().workers(3).reads(2));
    let want = engine.read(&source, &request).unwrap();
    let pool = engine.pool();
    assert_eq!(pool.workers(), 5);
    let mut squares = vec![0; 1000];
    pool.map_indexed(&mut squares, |i| i * i);
    assert!(squares.iter().enumerate().all(|(i, n)| *n == i * i));
    let engine = Mutex::new(engine);
    let new = rows(0, 10);
    pool.for_some_workers(2, |seat, _| {
        if seat == 0 {
            let mut engine = engine.lock().unwrap();
            assert!(engine.plan(&source, &request).is_ok());
            let read = engine.read(&source, &request);
            assert!(matches!(read, Err(Error::Busy)), "{:?}", read.err());
            let file = NewFile::new("new", &new, Default::default());
            let written = engine.write(&source, &[file]);
            assert!(matches!(written, Err(Error::Busy)), "{:?}", written.err());
        }
    });
    assert!(!dir.path().join("new").exists());
    let mut engine = engine.into_inner().unwrap();
    assert_eq!(engine.read(&source, &request).unwrap(), want);
}

/// What is asked for: a file, and its bytes. `None` is the size of the file.
type Ask = (String, Option<Range<u64>>);

/// A folder that is asked as a store is, and notes what is asked for, by which thread.
struct Asked {
    folder: Folder,
    asks: Mutex<Vec<(Ask, ThreadId)>>,
}

impl Asked {
    fn new(dir: &Path) -> Self {
        let (folder, asks) = (Folder::new(dir), Mutex::default());
        Self { folder, asks }
    }

    fn note(&self, path: &str, bytes: Option<Range<u64>>) {
        let ask = (path.to_string(), bytes);
        let by = std::thread::current().id();
        self.asks.lock().unwrap().push((ask, by));
    }

    /// What was asked since the last call; `thread` asked all of it, or any one thread did.
    fn taken(&self, thread: Option<ThreadId>) -> Vec<Ask> {
        let asks = std::mem::take(&mut *self.asks.lock().unwrap());
        let (asks, by): (Vec<Ask>, HashSet<ThreadId>) = asks.into_iter().unzip();
        assert!(by.len() == 1 && thread.is_none_or(|one| by.contains(&one)));
        asks
    }
}

impl FileSource for Asked {
    type File = File;

    fn open(&self, path: &str) -> io::Result<File> {
        self.folder.open(path)
    }

    fn size(&self, file: &File) -> io::Result<u64> {
        self.folder.size(file)
    }

    fn read(&self, file: &File, into: &mut [u8], at: u64) -> io::Result<()> {
        self.folder.read(file, into, at)
    }

    fn requests(&self) -> usize {
        8
    }

    fn ask<'a>(
        &'a self,
        path: &'a str,
        into: &'a mut [u8],
        at: u64,
    ) -> Pin<Box<dyn Future<Output = io::Result<()>> + Send + 'a>> {
        self.note(path, Some(at..at + into.len() as u64));
        self.folder.ask(path, into, at)
    }

    fn ask_size<'a>(
        &'a self,
        path: &'a str,
    ) -> Pin<Box<dyn Future<Output = io::Result<u64>> + Send + 'a>> {
        self.note(path, None);
        self.folder.ask_size(path)
    }
}

/// The parts of a place that is asked start at their first byte, so that neighbours do not
/// overlap and come with one request, and none shares its part. A folder has the start of a
/// page and shared parts for the same files.
#[test]
fn the_parts_of_a_place_that_is_asked_are_its_column_chunks() {
    // tiny columns, large ones, and a small file
    let (dir, files) = folder(&[(300_000, 10_000), (300_000, 75_000), (9_000, 9_000)]);
    let asked = Asked::new(dir.path());
    assert_eq!((asked.page(), asked.folder.page()), (1, PAGE));
    let request = [Request::new(&files, &COLUMNS)];
    let mut engine = ParquetRotaryEngine::new(Options::default());
    let plan = engine.plan(&asked, &request).unwrap();
    covers(&plan, COLUMNS.len());
    assert_eq!(plan.parts.len(), (30 + 4) * COLUMNS.len() + 1);
    for part in &plan.parts {
        let footer = File::open(dir.path().join(&files[part.file].0)).unwrap();
        let footer = ParquetMetaDataReader::new()
            .parse_and_finish(&footer)
            .unwrap();
        let chunk = |group: usize, column: usize| {
            let (first, length) = footer.row_group(group).column(column).byte_range();
            first..first + length
        };
        let bytes = match part.cut {
            Cut::ColumnChunk { row_group, column } => chunk(row_group, column),
            // the plan has read the footer, for the column of byte arrays
            Cut::WholeFile => chunk(0, 0).start..chunk(0, COLUMNS.len() - 1).end,
            Cut::ColumnChunks { .. } => panic!("two columns share a part"),
        };
        assert_eq!(part.bytes, bytes, "{part:?}");
    }
    // the folder: other parts, the same values
    let folder = engine.plan(&asked.folder, &request).unwrap();
    assert!(folder.parts.len() < plan.parts.len());
    let shared = |p: &Part| matches!(p.cut, Cut::ColumnChunks { .. });
    assert!(folder.parts.iter().any(shared));
    asked.taken(None);
    let mut output = Output::new(&plan, Pages::default(), None).unwrap();
    let stats = engine.run(&asked, &plan, &mut output).unwrap();
    for (got, name) in output.tables()[0].columns.iter().zip(COLUMNS) {
        assert!(*got == by_arrow(dir.path(), &files, name), "{name}");
    }
    // one thread asks. No byte is asked for twice, and a request brings the parts of several
    // row groups, so there are fewer than row groups
    let mut asks = asked.taken(None);
    assert_eq!(stats.reads as usize, asks.len());
    assert!(asks.len() < 30, "{} requests", asks.len());
    asks.sort_by_key(|(path, bytes)| (path.clone(), bytes.clone().map(|b| b.start)));
    for two in asks.windows(2) {
        let [(file, Some(bytes)), (next, Some(more))] = two else {
            panic!("a size is asked for in a run");
        };
        assert!(file != next || bytes.end <= more.start);
    }
    // the counts of the run are those of the requests
    let bytes = |ask: &Ask| ask.1.clone().map_or(0, |b| b.end - b.start);
    assert_eq!(stats.read_bytes, asks.iter().map(bytes).sum::<u64>());
    assert_eq!(stats.parts as usize, plan.parts.len());
    assert_eq!(stats.packs, stats.reads);
    assert_eq!(stats.packs + stats.lay, stats.parts);
    assert!(stats.ahead_most >= stats.pack_most && stats.ahead_most <= stats.parts);
    assert_eq!(stats.stood_beside, 0);
}

/// What a plan asks for is asked by the thread that calls. Of a place that is asked no footer
/// is asked for only to read less of a small file: the footer would be one more request. Where
/// the plan needs the footer all the same, less is read of the file, with as many requests.
#[test]
fn a_place_that_is_asked_gets_no_request_more_to_read_less() {
    let (dir, plain) = folder(&[(40_000, 40_000); 5]);
    let mut files = plain.clone();
    let mut sizes = 0;
    for (name, hints) in &mut files {
        let size = std::fs::metadata(dir.path().join(name)).unwrap().len();
        (hints.size, hints.rows) = (Some(size), Some(40_000));
        // "ok" is the sixth column
        hints.never_null = vec![5];
        sizes += size;
    }
    let me = Some(std::thread::current().id());
    let asked = Asked::new(dir.path());
    let mut engine = ParquetRotaryEngine::new(Options::default());
    // "ok" is narrow: a folder reads the footer of each file, and then little of it
    let request = [Request::new(&files, &["ok"])];
    let narrow = engine.plan(&asked.folder, &request).unwrap();
    assert_eq!(narrow.footers(), 5);
    let whole = engine.plan(&asked, &request).unwrap();
    assert_eq!(whole.footers(), 1);
    // the end of the first file, in one request
    assert_eq!(asked.taken(me).len(), 1);
    let all = |p: &&Part| p.bytes.start == 0 && Some(p.bytes.end) == files[p.file].1.size;
    assert_eq!(whole.parts.iter().filter(all).count(), 4);
    let mut output = Output::new(&whole, Pages::default(), None).unwrap();
    let stats = engine.run(&asked, &whole, &mut output).unwrap();
    assert_eq!((stats.reads, stats.first_pack, stats.pack_most), (5, 1, 1));
    assert_eq!(asked.taken(None).len(), 5);
    let ok = by_arrow(dir.path(), &files, "ok");
    assert!(output.tables()[0].columns[0] == ok);
    // without hints every footer is asked for, each after its size, and "ok" alone is read
    let request = [Request::new(&plain, &["ok"])];
    let plan = engine.plan(&asked, &request).unwrap();
    assert_eq!(plan.footers(), 5);
    assert_eq!(asked.taken(me).len(), 2 * 5);
    let mut output = Output::new(&plan, Pages::default(), None).unwrap();
    let stats = engine.run(&asked, &plan, &mut output).unwrap();
    assert_eq!(asked.taken(None).len(), 5);
    assert!(stats.read_bytes * 20 < sizes, "{} bytes", stats.read_bytes);
    assert_eq!(stats.read_bytes, stats.needed);
    assert!(output.tables()[0].columns[0] == ok);
}

/// One large part makes the slot large, and many small files find room in one slot. The first
/// part that is read is handed over alone, and not after the others of its slot are read.
#[test]
fn a_part_that_is_read_does_not_wait_for_a_full_slot() {
    use super::run::hand_over;
    // fewer parts ready than workers: now; as many, or no worker at all: go on filling
    assert_eq!([hand_over(0, 1), hand_over(7, 8)], [true, true]);
    assert_eq!(
        [hand_over(8, 8), hand_over(9, 8), hand_over(0, 0)],
        [false, false, false]
    );
    // 60 small files beside one that is cut: its parts are larger than a small file
    let mut sizes = vec![(200, 200); 60];
    sizes.push((300_000, 70_000));
    let (dir, files) = folder(&sizes);
    let plan = plan(dir.path(), &files, &["far"]);
    let largest = plan.largest();
    let small = plan.parts.iter().filter(|p| p.cut == Cut::WholeFile);
    let small: Vec<usize> = small
        .map(|p| (p.bytes.end - p.bytes.start) as usize)
        .collect();
    assert_eq!(small.len(), 60);
    // several small files find room in one slot
    assert!(small.iter().all(|bytes| 4 * bytes <= largest));
    let mut output = Output::new(&plan, Pages::default(), None).unwrap();
    for workers in [1, 3] {
        let options = Options::default().workers(workers).reads(2);
        let mut engine = ParquetRotaryEngine::new(options);
        let stats = engine
            .run(&Folder::new(dir.path()), &plan, &mut output)
            .unwrap();
        assert_eq!(stats.first_pack, 1);
        assert!(stats.pack_most >= 1 && stats.packs <= stats.parts);
        assert!(stats.packs * stats.pack_most >= stats.parts);
        let far = by_arrow(dir.path(), &files, "far");
        assert_eq!(output.tables()[0].columns, [far]);
    }
}

#[test]
fn the_columns_are_those_of_the_arrow_reader() {
    let (dir, files) = folder(&SIZES);
    let want = COLUMNS.map(|name| by_arrow(dir.path(), &files, name));
    for workers in [1, 2, 8] {
        for reads in [1, 4] {
            let options = Options::default().workers(workers).reads(reads);
            let table = read_with(options.clone(), dir.path(), &files, &COLUMNS).unwrap();
            assert_eq!(table.rows, 371_002);
            for (got, want) in table.columns.iter().zip(&want) {
                assert!(got == want, "{} with {options:?}", got.name);
            }
        }
    }
}

#[test]
fn a_page_that_is_not_compressed_gives_its_slot_back() {
    let dir = tempfile::tempdir().unwrap();
    let mut files = Files::new();
    for i in 0..60 {
        let name = format!("part{i}");
        let path = dir.path().join(&name);
        write_with(&path, &rows(i * 500, 500), 200, Compression::UNCOMPRESSED);
        files.push((name, FileHints::default()));
    }
    let options = Options::default().workers(2);
    let table = read_with(options, dir.path(), &files, &COLUMNS).unwrap();
    for (got, name) in table.columns.iter().zip(COLUMNS) {
        assert!(*got == by_arrow(dir.path(), &files, name), "{name}");
    }
}

#[test]
fn two_requests_and_two_runs_of_one_engine() {
    let (dir, files) = folder(&SIZES);
    let (other, more) = folder(&[(777, 100)]);
    let more: Files = more
        .into_iter()
        .map(|(name, hints)| (other.path().join(name).to_str().unwrap().to_string(), hints))
        .collect();
    let requests = [
        Request::new(&files, &["name", "far"]),
        Request::new(&more, &["day"]),
    ];
    let mut engine = ParquetRotaryEngine::new(Options::default());
    let source = Folder::new(dir.path());
    let first = engine.read(&source, &requests).unwrap();
    assert_eq!(first.len(), 2);
    assert_eq!(first[0].columns[1], by_arrow(dir.path(), &files, "far"));
    assert_eq!(first[1].columns, [by_arrow(other.path(), &more, "day")]);
    assert_eq!(first[0].files[2], 301_000..301_001);
    assert_eq!(engine.read(&source, &requests).unwrap(), first);
    // the same plan into the same output
    let plan = Plan::new(&source, &requests, &Pool::new(2)).unwrap();
    let mut output = Output::new(&plan, Pages::default(), None).unwrap();
    for _ in 0..2 {
        engine.run(&source, &plan, &mut output).unwrap();
    }
    assert_eq!(output.into_tables(), first);
}

#[test]
fn hints_that_are_true_change_nothing() {
    let (dir, mut files) = folder(&SIZES);
    let columns = ["id", "far", "rate"];
    let want = read(dir.path(), &files, &columns).unwrap();
    for (name, hints) in &mut files {
        let path = dir.path().join(name);
        let footer = File::open(&path).unwrap();
        let footer = ParquetMetaDataReader::new()
            .parse_and_finish(&footer)
            .unwrap();
        let groups = || footer.row_groups().iter();
        let bytes = |leaf: usize| {
            groups()
                .map(|g| g.column(leaf).compressed_size() as u64)
                .sum()
        };
        *hints = FileHints {
            size: Some(std::fs::metadata(&path).unwrap().len()),
            rows: Some(footer.file_metadata().num_rows() as u64),
            row_group_offsets: Some(groups().map(|g| g.column(0).byte_range().0).collect()),
            column_bytes: Some(vec![(0, bytes(0)), (6, bytes(6))]),
            never_null: vec![0, 1, 4],
            skip_rows: None,
        };
    }
    assert_eq!(read(dir.path(), &files, &columns).unwrap(), want);
}

#[test]
fn a_hint_that_disagrees_with_the_footer_is_an_error() {
    // the second file, so that its footer is not read for the types; small, and large
    for size in [(1000, 100), (300_000, 70_000)] {
        let (dir, files) = folder(&[(10, 10), size]);
        let rows = size.0 as u64;
        let maybe = COLUMNS.iter().position(|c| *c == "maybe").unwrap() as u32;
        let wrong: [FileHints; 6] = [
            FileHints {
                rows: Some(rows - 1),
                ..Default::default()
            },
            FileHints {
                rows: Some(rows + 1),
                ..Default::default()
            },
            FileHints {
                row_group_offsets: Some(vec![4, 5]),
                ..Default::default()
            },
            FileHints {
                column_bytes: Some(vec![(1, 7)]),
                ..Default::default()
            },
            FileHints {
                never_null: vec![maybe],
                ..Default::default()
            },
            FileHints {
                skip_rows: Some(vec![RowSelector::select(3)].into()),
                ..Default::default()
            },
        ];
        for hints in wrong {
            let with_rows = FileHints {
                rows: hints.rows.or(Some(rows)),
                ..hints.clone()
            };
            // with the rows known the footer is read by the worker, and without before the run
            for hints in [hints, with_rows] {
                let mut files = files.clone();
                files[1].1 = hints.clone();
                let got = read(dir.path(), &files, &["far", "maybe"]);
                assert!(
                    matches!(got, Err(Error::Hint { .. })),
                    "{hints:?}: {:?}",
                    got.err()
                );
            }
        }
        for size in [100, 1 << 40] {
            let mut files = files.clone();
            files[1].1.size = Some(size);
            assert!(read(dir.path(), &files, &["far"]).is_err());
        }
    }
}

#[test]
fn skipped_rows_are_not_in_the_output() {
    for n in [1000i64, 300_000] {
        let (dir, mut files) = folder(&[(10, 10), (n, 70_000), (20, 20)]);
        let skip = [
            (false, 5),
            (true, 17),
            (false, 300),
            (true, 78),
            (false, n as usize - 400),
        ];
        let selectors = skip.map(|(skip, row_count)| RowSelector { row_count, skip });
        files[1].1.skip_rows = Some(RowSelection::from(selectors.to_vec()));
        let table = read(dir.path(), &files, &["far", "maybe"]).unwrap();
        let kept = |i: &i64| {
            let row = i - 10;
            !(5..22).contains(&row) && !(322..400).contains(&row)
        };
        let want: Vec<i64> = (0..n + 30).filter(kept).collect();
        assert_eq!(table.rows, want.len());
        let far: Vec<i64> = want.iter().map(|i| mixed(*i)).collect();
        assert!(table.columns[0].values == Values::Int64(far.into()));
        let nulls: Vec<u8> = want.iter().map(|i| u8::from(i % 3 == 0)).collect();
        assert!(table.columns[1].nulls() == Some(&nulls[..]));
    }
}

/// The marks of rows without a value: a column in which all rows have one gives none and its
/// marks are not touched, and an output that is used again keeps no mark of an earlier run, also
/// not of one that ended with an error.
#[test]
fn a_used_output_keeps_no_mark_of_an_earlier_run() {
    let (dir, files) = folder(&SIZES);
    let plan = plan(dir.path(), &files, &["maybe"]);
    let mut output = Output::new(&plan, Pages::default(), None).unwrap();
    // what a run does: some parts have a row without a value, then the run ends well or not
    let run = |output: &mut Output, with: &[usize], well: bool| {
        for (part, places) in output.cut(&plan).unwrap().into_iter().enumerate() {
            for place in places {
                let mut marks = place.marks.unwrap().cleared();
                if with.contains(&part) {
                    marks.rows()[0] = 1;
                }
            }
        }
        if well {
            output.settle();
        }
    };
    let marks = |output: &Output| {
        let nulls = output.tables()[0].columns[0].nulls();
        nulls.map(|n| n.iter().filter(|n| **n == 1).count())
    };
    assert!(output.tables().is_empty());
    run(&mut output, &[], true);
    assert_eq!(marks(&output), None);
    run(&mut output, &[0, 2], true);
    assert_eq!(marks(&output), Some(2));
    run(&mut output, &[1], true);
    assert_eq!(marks(&output), Some(1));
    run(&mut output, &[], true);
    assert_eq!(marks(&output), None);
    run(&mut output, &[0, 1, 2], false);
    run(&mut output, &[2], true);
    assert_eq!(marks(&output), Some(1));
    run(&mut output, &[0], false);
    run(&mut output, &[], true);
    assert_eq!(marks(&output), None);
    assert!(output.into_tables()[0].columns[0].nulls().is_none());
}

#[test]
fn what_cannot_be_read_is_an_error_and_no_hang() {
    let (dir, mut files) = folder(&SIZES);
    assert!(read(dir.path(), &files, &["nothing"]).is_err());
    assert!(read(dir.path(), &Files::new(), &["id"]).is_err());
    // a damaged page header in a small and in a large file: found by a worker while others read
    for name in ["part1", "part3"] {
        let path = dir.path().join(name);
        let good = std::fs::read(&path).unwrap();
        let mut bad = good.clone();
        bad[4..60].fill(0xff);
        std::fs::write(&path, bad).unwrap();
        let options = Options::default().workers(2);
        assert!(read_with(options, dir.path(), &files, &COLUMNS).is_err());
        std::fs::write(&path, good).unwrap();
    }
    files.push((
        "absent".into(),
        FileHints {
            rows: Some(1),
            size: Some(9),
            ..Default::default()
        },
    ));
    let got = read(dir.path(), &files, &["id"]);
    assert!(matches!(got, Err(Error::Io { .. })), "{:?}", got.err());
}

/// `/proc/buddyinfo` of a host whose free memory is in small pieces: 201 free blocks of 2 MiB
/// and 70 of 4 MiB in its largest zone.
const PIECES: &str = "\
Node 0, zone      DMA      1      1      0      0      0      0      0      0      1      1      2
Node 0, zone    DMA32    772    751    711    857    566    403    230    112     75     68    112
Node 0, zone   Normal 239993 156168  55355  76685  64942  39553  21192   7352    396    201     70
";

/// 2 MiB pages are asked for only while the host has free blocks for them: the blocks are
/// counted from the kernel's text, each large buffer takes its pages from what is left, and a
/// buffer that finds no room has small pages. `Small` never asks and `Huge` always does.
#[test]
fn large_pages_are_asked_for_only_while_the_host_has_them_free() {
    // 68 + 2 * 112 and 201 + 2 * 70; the 1 + 2 * 2 of the zone DMA are not for a program
    assert_eq!(free_blocks(PIECES), 292 + 341);
    // a second node with 7 + 2 * 1 blocks: a thread gets its pages where it runs
    let two = format!("{PIECES}Node 1, zone   Normal 5 5 5 5 5 5 5 5 5 7 1\n");
    assert_eq!(free_blocks(&two), 2 * 9);
    assert_eq!(free_blocks(""), 0);
    assert_eq!(free_blocks("MemFree: 12 kB\nNode 0, zone Normal 4 4\n"), 0);
    let linux = cfg!(target_os = "linux");
    // each buffer takes whole pages from what is left
    let mut blocks = Blocks::Left(5 * BLOCK);
    assert!(blocks.take(4 << 20));
    assert!(!blocks.take((6 << 20) + 1));
    assert!(blocks.take(6 << 20));
    assert!(!blocks.take(1));
    assert_eq!(blocks, Blocks::Left(0));
    assert!(!Pages::Small.blocks().take(1));
    assert!(Pages::Huge.blocks().take(usize::MAX));
    // the host is looked at when the first large buffer comes, not before
    let buffer = |n, supply: &mut Supply| Buffer::<i64>::zeros(n, supply).unwrap();
    let mut supply = Supply::new(Pages::WhenFree, None);
    assert_eq!(buffer(1000, &mut supply).asked_huge(), 0);
    assert_eq!(supply.blocks, Blocks::AsFree);
    let large = buffer(1 << 20, &mut supply);
    let blocks = &supply.blocks;
    assert_eq!(matches!(blocks, Blocks::Left(_)), linux, "{blocks:?}");
    assert!(large.asked_huge() == 0 || linux);
    // a buffer says whether it asked; what is in it does not depend on its pages
    let starts = [
        (Blocks::Left(0), false),
        (Blocks::Left(4 * BLOCK), linux),
        (Blocks::All, linux),
    ];
    for (blocks, asked) in starts {
        supply.blocks = blocks;
        let mut large = buffer(1 << 20, &mut supply);
        assert_eq!(large.asked_huge(), if asked { 8 << 20 } else { 0 });
        // the room that was there is used up: the next large buffer has small pages
        let next = buffer(1 << 20, &mut supply);
        let all = supply.blocks == Blocks::All && linux;
        assert_eq!(next.asked_huge(), if all { 8 << 20 } else { 0 });
        // a small buffer never asks, and takes nothing
        assert_eq!(buffer(1000, &mut supply).asked_huge(), 0);
        large.values_mut()[77] = 5;
        assert_eq!(
            (large.len(), large[76], large[77], next[77]),
            (1 << 20, 0, 5, 0)
        );
    }
    // an output: 600000 rows of 8 bytes are large, the column of 4 bytes is not
    let (dir, files) = folder(&[(600_000, 100_000)]);
    let source = Folder::new(dir.path());
    let request = [Request::new(&files, &["id", "day", "rate"])];
    let mut engine = ParquetRotaryEngine::new(Options::default());
    let plan = engine.plan(&source, &request).unwrap();
    let mut tables = Vec::new();
    for (pages, asked) in [(Pages::Small, 0), (Pages::Huge, 2 * 4_800_000)] {
        let mut output = Output::new(&plan, pages, None).unwrap();
        assert_eq!(output.asked_huge(), if linux { asked } else { 0 });
        engine.run(&source, &plan, &mut output).unwrap();
        tables.push(output.into_tables());
    }
    // the default asks as the host is now: for both large columns, for one or for none
    let asked = Output::new(&plan, Pages::default(), None)
        .unwrap()
        .asked_huge();
    assert!(
        asked <= 2 * 4_800_000 && asked.is_multiple_of(4_800_000),
        "{asked}"
    );
    let mut engine = ParquetRotaryEngine::new(Options::default().pages(Pages::Small));
    tables.push(engine.read(&source, &request).unwrap());
    assert!(tables[0] == tables[1] && tables[1] == tables[2]);
    assert_eq!(tables[0][0].columns[0], by_arrow(dir.path(), &files, "id"));
}

/// Above and below the sizes that are mapped and that take large pages, and at them.
#[test]
fn a_buffer_is_zeros_and_keeps_what_is_written() {
    let supply = &mut Supply::new(Pages::default(), None);
    for n in [
        0,
        1,
        1000,
        8191,
        8192,
        (4 << 20) / 8 - 1,
        (4 << 20) / 8,
        1_000_001,
    ] {
        for mut buffer in [Buffer::zeros(n, supply), Buffer::room(n, supply)].map(Result::unwrap) {
            assert_eq!(buffer.len(), n);
            assert!(buffer.iter().all(|v| *v == 0));
            for (i, v) in buffer.values_mut().iter_mut().enumerate() {
                *v = i as i64;
            }
            assert!(buffer.iter().enumerate().all(|(i, v)| *v == i as i64));
        }
    }
    // one of each size from 64 KiB on is counted
    assert_eq!(supply.mapped, 4);
    for n in [usize::MAX / 4, usize::MAX / 16] {
        assert!(Buffer::<i64>::zeros(n, supply).is_err());
        assert!(Buffer::<i64>::room(n, supply).is_err());
    }
}
