//! The memory of tables that are dropped serves the next output of the same engine.

use std::{fs::File, path::Path, sync::Arc};

use arrow_array::{
    Array, ArrayRef, BooleanArray, Float64Array, Int64Array, RecordBatch, StringArray,
};
use parquet::{arrow::ArrowWriter, file::properties::WriterProperties};

use super::{
    Buffer, Error, FileHints, FileSource, Folder, Options, Pages, ParquetRotaryEngine, Request,
    Table, Values,
    buffer::{Spare, Supply},
};

/// Every third row of each column misses its value when `nulls`.
fn batch(rows: usize, nulls: bool) -> RecordBatch {
    let has = |i: &usize| !nulls || i % 3 != 1;
    let numbers = (0..rows).map(|i| has(&i).then_some(i as i64 + 1));
    let rates = (0..rows).map(|i| has(&i).then_some(i as f64 + 0.5));
    let is = (0..rows).map(|i| has(&i).then_some(true));
    let texts = (0..rows).map(|i| has(&i).then(|| format!("text {}", i * 7919)));
    RecordBatch::try_from_iter_with_nullable([
        (
            "number",
            Arc::new(Int64Array::from_iter(numbers)) as ArrayRef,
            true,
        ),
        ("rate", Arc::new(Float64Array::from_iter(rates)), true),
        ("is", Arc::new(BooleanArray::from_iter(is)), true),
        ("text", Arc::new(StringArray::from_iter(texts)), true),
    ])
    .unwrap()
}

fn write(dir: &Path, name: &str, batch: &RecordBatch) {
    let properties = WriterProperties::builder().set_max_row_group_row_count(Some(20_000));
    let file = File::create(dir.join(name)).unwrap();
    let mut file = ArrowWriter::try_new(file, batch.schema(), Some(properties.build())).unwrap();
    file.write(batch).unwrap();
    file.close().unwrap();
}

/// `full` has a value in every row, `holes` has not; `few` has a quarter of the rows.
fn files() -> (tempfile::TempDir, Folder) {
    let dir = tempfile::tempdir().unwrap();
    write(dir.path(), "full", &batch(100_000, false));
    write(dir.path(), "holes", &batch(100_000, true));
    write(dir.path(), "few", &batch(25_000, true));
    let source = Folder::new(dir.path());
    (dir, source)
}

/// One table by a plan, an output and a run, and the pieces of memory the run had to map.
fn read<S: FileSource>(engine: &mut ParquetRotaryEngine, source: &S, file: &str) -> (Table, u64) {
    let files = vec![(file.to_string(), FileHints::default())];
    let plan = engine.plan(source, &[Request::all(&files)]).unwrap();
    let mut output = engine.output(&plan).unwrap();
    let stats = engine.run(source, &plan, &mut output).unwrap();
    (output.into_tables().remove(0), stats.new_mappings)
}

/// The values are those of `batch`, as slices and as Arrow arrays, with 0 and no bytes under a row
/// without a value.
fn check(table: Table, want: &RecordBatch, engine: &ParquetRotaryEngine) {
    let nulls = |c: usize| (0..want.num_rows()).map(move |i| want.column(c).is_null(i));
    for (c, column) in table.columns.iter().enumerate() {
        let zero: Box<dyn Fn(usize) -> bool> = match &column.values {
            Values::Int64(v) => Box::new(|i| v[i] == 0),
            Values::Double(v) => Box::new(|i| v[i].to_bits() == 0),
            Values::Bool(v) => Box::new(|i| v[i] == 0),
            Values::Bytes { offsets, .. } => Box::new(|i| offsets[i] == offsets[i + 1]),
            other => panic!("{other:?}"),
        };
        assert!(
            nulls(c).enumerate().all(|(i, null)| zero(i) == null),
            "column {c}"
        );
        let marks = column
            .nulls()
            .map(|n| n.iter().map(|n| *n == 1).collect::<Vec<_>>());
        let marks = marks.unwrap_or_else(|| vec![false; want.num_rows()]);
        assert!(marks.into_iter().eq(nulls(c)), "column {c}");
    }
    let got = table.into_batch(&engine.pool()).unwrap();
    assert!(got == *want);
    // under the nulls of an Arrow array too
    let numbers = got.column(0).as_any().downcast_ref::<Int64Array>().unwrap();
    let under = nulls(0).zip(numbers.values()).filter(|(null, _)| *null);
    assert!(under.into_iter().all(|(_, v)| *v == 0));
}

fn engine(options: Options) -> ParquetRotaryEngine {
    ParquetRotaryEngine::new(options.workers(3))
}

/// The second and the third read map nothing, and what is under a null is never what was in the
/// memory before.
#[test]
fn the_memory_of_a_dropped_table_serves_the_next_one() {
    let (_dir, source) = files();
    let (full, holes) = (batch(100_000, false), batch(100_000, true));
    let mut engine = engine(Options::default());
    let mut new = Vec::new();
    for (file, want) in [
        ("full", &full),
        ("holes", &holes),
        ("full", &full),
        ("holes", &holes),
    ] {
        let (table, mapped) = read(&mut engine, &source, file);
        check(table, want, &engine);
        new.push(mapped);
    }
    // numbers, rates, booleans, and the ends and the bytes of the texts
    assert_eq!(new, [5, 0, 0, 0]);
    // and by the short way
    let files = vec![("holes".to_string(), FileHints::default())];
    for _ in 0..3 {
        let batches = engine
            .read_batches(&source, &[Request::all(&files)])
            .unwrap();
        assert!(batches[0][0] == holes);
    }
    assert_eq!(engine.spare.count().0, 5);
}

/// A table that its caller holds, or an array of it, keeps its memory. The last owner gives it
/// back, on whatever thread it is dropped.
#[test]
fn a_table_that_is_held_is_not_touched() {
    let (_dir, source) = files();
    let (full, holes) = (batch(100_000, false), batch(100_000, true));
    let mut engine = engine(Options::default());
    let (held, _) = read(&mut engine, &source, "full");
    let (table, mapped) = read(&mut engine, &source, "holes");
    assert_eq!(mapped, 5);
    let arrow = table.into_batch(&engine.pool()).unwrap();
    // Arrow has the bits of booleans and shorter ends: these two went back, the others are held
    assert_eq!(engine.spare.count().0, 2);
    let number = arrow.column(0).slice(50_000, 10);
    let (third, mapped) = read(&mut engine, &source, "full");
    assert_eq!(mapped, 3);
    assert!(arrow == holes && held == third);
    drop((arrow, third));
    // one slice of one column still holds the whole of it
    assert_eq!(engine.spare.count().0, 7);
    assert!(number.as_ref() == holes.column(0).slice(50_000, 10).as_ref());
    std::thread::spawn(move || drop(number)).join().unwrap();
    assert_eq!(engine.spare.count().0, 8);
    check(held, &full, &engine);
}

#[test]
fn a_table_outlives_its_engine() {
    let (_dir, source) = files();
    let mut engine = engine(Options::default());
    let (table, _) = read(&mut engine, &source, "holes");
    let pool = engine.pool();
    drop(engine);
    let got = table.into_batch(&pool).unwrap();
    assert!(got == batch(100_000, true));
    drop(got);
}

/// Without a limit above 0 nothing is kept. Two sizes in turns each find their own. Of more than
/// the limit the oldest go.
#[test]
fn what_is_kept_has_a_limit() {
    let (_dir, source) = files();
    let mut none = engine(Options::default().keep(0));
    for _ in 0..3 {
        let (table, mapped) = read(&mut none, &source, "full");
        assert_eq!(mapped, 5);
        drop(table);
        assert_eq!(none.spare.count(), (0, 0));
    }
    let mut turns = engine(Options::default());
    let mut new = Vec::new();
    for file in ["full", "few", "full", "few", "full", "few"] {
        new.push(read(&mut turns, &source, file).1);
    }
    // the booleans of `few` are 25000 bytes, which are not mapped
    assert_eq!(new, [5, 4, 0, 0, 0, 0]);
    let mut small = engine(Options::default().keep(1 << 20));
    for file in ["full", "few", "holes", "full"] {
        drop(read(&mut small, &source, file));
        let (count, bytes) = small.spare.count();
        assert!(count > 0 && bytes <= 1 << 20, "{count} {bytes}");
    }
}

/// The smallest that is large enough and at most twice as large; the oldest go first; the lengths
/// are those that are asked for.
#[test]
fn a_mapping_is_taken_by_its_size() {
    let page = 4096;
    let spare = Arc::new(Spare::new(100 * page));
    let supply = &mut Supply::new(Pages::Small, Some(&spare));
    let mut made = [20, 30, 40].map(|n| Buffer::<u8>::room(n * page, supply).unwrap());
    for (n, buffer) in made.iter_mut().enumerate() {
        buffer.values_mut().fill(n as u8 + 1);
    }
    assert_eq!(supply.mapped, 3);
    drop(made);
    assert_eq!(spare.count(), (3, 90 * page));
    // 19 pages would fit in 20, 30 and not in 40
    let first = Buffer::<u8>::room(19 * page, supply).unwrap();
    assert_eq!((first.len(), first[0]), (19 * page, 1));
    let second = Buffer::<u8>::room(19 * page, supply).unwrap();
    assert_eq!((second.len(), second[0]), (19 * page, 2));
    let third = Buffer::<u8>::room(19 * page, supply).unwrap();
    assert_eq!((third[0], supply.mapped), (0, 4));
    // memory that must be 0 is never taken from there
    let zeros = Buffer::<u8>::zeros(40 * page, supply).unwrap();
    assert!(zeros.iter().all(|v| *v == 0));
    drop(zeros);
    assert_eq!(spare.count(), (1, 40 * page));
    // 40, 30 and 20 pages, and then 40 more: the first goes
    drop(second);
    drop(first);
    let more = Buffer::<u8>::room(41 * page, supply).unwrap();
    drop(more);
    assert_eq!(spare.count(), (3, 91 * page));
    drop(Buffer::<u8>::room(101 * page, supply).unwrap());
    assert_eq!(spare.count(), (3, 91 * page));
}

/// A run that ends with an error gives its memory back, and shows nothing of it.
#[test]
fn an_output_without_a_good_run_shows_nothing() {
    let (dir, source) = files();
    let mut engine = engine(Options::default());
    drop(read(&mut engine, &source, "full"));
    let files = vec![("holes".to_string(), FileHints::default())];
    let plan = engine.plan(&source, &[Request::all(&files)]).unwrap();
    let mut output = engine.output(&plan).unwrap();
    assert!(output.tables().is_empty());
    let whole = std::fs::read(dir.path().join("holes")).unwrap();
    std::fs::write(dir.path().join("holes"), &whole[..whole.len() / 2]).unwrap();
    let error = engine.run(&source, &plan, &mut output).unwrap_err();
    assert!(!matches!(error, Error::Busy), "{error}");
    assert!(output.tables().is_empty());
    assert!(output.into_tables().is_empty());
    assert_eq!(engine.spare.count().0, 5);
    std::fs::write(dir.path().join("holes"), whole).unwrap();
    let (table, mapped) = read(&mut engine, &source, "holes");
    assert_eq!(mapped, 0);
    check(table, &batch(100_000, true), &engine);
}
