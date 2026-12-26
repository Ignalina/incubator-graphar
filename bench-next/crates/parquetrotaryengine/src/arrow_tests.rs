//! The Arrow output against the `parquet` crate's own Arrow reader: the same schema and values.

use std::{fs::File, path::Path, sync::Arc};

use arrow_array::{
    ArrayRef, BinaryArray, BooleanArray, Date32Array, Float32Array, Float64Array, Int8Array,
    Int16Array, Int32Array, Int64Array, LargeBinaryArray, LargeStringArray, RecordBatch,
    StringArray, StringViewArray, Time32MillisecondArray, Time32SecondArray,
    Time64MicrosecondArray, Time64NanosecondArray, TimestampMicrosecondArray,
    TimestampMillisecondArray, TimestampNanosecondArray, TimestampSecondArray, UInt8Array,
    UInt16Array, UInt32Array, UInt64Array,
};
use arrow_schema::{Field, Schema};
use arrow_select::concat::concat_batches;
use parquet::{
    arrow::{
        ArrowWriter,
        arrow_reader::{ArrowReaderMetadata, ArrowReaderOptions, ParquetRecordBatchReaderBuilder},
        arrow_writer::ArrowWriterOptions,
    },
    basic::{Compression, Encoding},
    data_type::{ByteArray, ByteArrayType},
    file::{properties::WriterProperties, writer::SerializedFileWriter},
    schema::parser::parse_message_type,
};

use crate::{Error, FileHints, Folder, Options, ParquetRotaryEngine, Request, SMALL};

type Files = Vec<(String, FileHints)>;

/// Numbers with no order in them.
fn mixed(i: usize) -> i64 {
    (i as i64 + 1).wrapping_mul(0x9e37_79b9_7f4a_7c15_u64 as i64)
}

/// A column of every type that is made, `rows` rows; with `nulls` every third row has no value.
fn table(from: usize, rows: usize, nulls: bool) -> RecordBatch {
    let rows = from..from + rows;
    let has = |i: usize| !(nulls && i.is_multiple_of(3));
    macro_rules! make {
        ($array:ty, $value:expr) => {
            Arc::new(<$array>::from_iter(
                rows.clone().map(|i| has(i).then(|| $value(mixed(i)))),
            )) as ArrayRef
        };
    }
    let word = |v: i64| "åäö-0123456789"[..].repeat((v & 3) as usize) + &v.to_string();
    let day = |v: i64| v.rem_euclid(86_400);
    let columns: Vec<(&str, ArrayRef)> = vec![
        ("bool", make!(BooleanArray, |v: i64| v & 1 == 1)),
        ("i8", make!(Int8Array, |v| v as i8)),
        ("i16", make!(Int16Array, |v| v as i16)),
        ("i32", make!(Int32Array, |v| v as i32)),
        ("i64", make!(Int64Array, |v| v)),
        ("u8", make!(UInt8Array, |v| v as u8)),
        ("u16", make!(UInt16Array, |v| v as u16)),
        ("u32", make!(UInt32Array, |v| v as u32)),
        ("u64", make!(UInt64Array, |v| v as u64)),
        ("f32", make!(Float32Array, |v| v as f32)),
        ("f64", make!(Float64Array, |v| v as f64)),
        ("date", make!(Date32Array, |v| v as i32)),
        ("time_s", make!(Time32SecondArray, |v| day(v) as i32)),
        ("time_ms", make!(Time32MillisecondArray, |v| day(v) as i32)),
        ("time_us", make!(Time64MicrosecondArray, day)),
        ("time_ns", make!(Time64NanosecondArray, day)),
        ("at_s", make!(TimestampSecondArray, |v| v >> 32)),
        ("at_ms", make!(TimestampMillisecondArray, |v| v)),
        ("at_us", make!(TimestampMicrosecondArray, |v| v)),
        ("at_ns", make!(TimestampNanosecondArray, |v| v)),
        (
            "at_utc",
            Arc::new(
                TimestampMicrosecondArray::from_iter(
                    rows.clone().map(|i| has(i).then(|| mixed(i))),
                )
                .with_timezone("UTC"),
            ),
        ),
        (
            "at_sthlm",
            Arc::new(
                TimestampNanosecondArray::from_iter(rows.clone().map(|i| has(i).then(|| mixed(i))))
                    .with_timezone("Europe/Stockholm"),
            ),
        ),
        ("text", make!(StringArray, word)),
        ("large_text", make!(LargeStringArray, word)),
        (
            "bytes",
            make!(BinaryArray, |v: i64| v.to_le_bytes()[..(v & 7) as usize]
                .to_vec()),
        ),
        (
            "large_bytes",
            make!(LargeBinaryArray, |v: i64| v.to_le_bytes().to_vec()),
        ),
    ];
    let field =
        |(name, array): &(&str, ArrayRef)| Field::new(*name, array.data_type().clone(), nulls);
    let schema = Schema::new(columns.iter().map(field).collect::<Vec<_>>());
    RecordBatch::try_new(
        Arc::new(schema),
        columns.into_iter().map(|(_, a)| a).collect(),
    )
    .unwrap()
}

/// A file of `batch` with row groups of `group` rows, with or without the Arrow schema in it.
fn write(path: &Path, batch: &RecordBatch, group: usize, embedded: bool) {
    let properties = WriterProperties::builder()
        .set_max_row_group_row_count(Some(group))
        .set_compression(Compression::SNAPPY)
        .build();
    let options = ArrowWriterOptions::new()
        .with_properties(properties)
        .with_skip_arrow_metadata(!embedded);
    let file = File::create(path).unwrap();
    let mut writer = ArrowWriter::try_new_with_options(file, batch.schema(), options).unwrap();
    writer.write(batch).unwrap();
    writer.close().unwrap();
}

/// What the `parquet` crate's Arrow reader gives.
fn theirs(path: &Path) -> RecordBatch {
    let reader = ParquetRecordBatchReaderBuilder::try_new(File::open(path).unwrap()).unwrap();
    let reader = reader.build().unwrap();
    let schema = arrow_array::RecordBatchReader::schema(&reader);
    let all: Vec<RecordBatch> = reader.map(Result::unwrap).collect();
    concat_batches(&schema, &all).unwrap()
}

fn names(n: usize) -> Files {
    let hints = FileHints::default;
    (0..n).map(|i| (format!("f{i}"), hints())).collect()
}

/// Every type, with and without nulls and an Arrow schema in the file: small files, a file that
/// is cut, a file without rows in the middle; a batch a file, and one of all rows.
#[test]
fn batches_are_those_of_the_parquet_crate() {
    let mut engine = ParquetRotaryEngine::new(Options::default().workers(3).reads(2));
    for (nulls, embedded) in [(false, false), (false, true), (true, false), (true, true)] {
        let dir = tempfile::tempdir().unwrap();
        // the second is over SMALL and has 3 row groups
        let sizes = [1_000, 60_000, 0, 7, 2_000];
        let mut from = 0;
        for (i, rows) in sizes.into_iter().enumerate() {
            let path = dir.path().join(format!("f{i}"));
            write(&path, &table(from, rows, nulls), 25_000, embedded);
            from += rows;
        }
        let large = std::fs::metadata(dir.path().join("f1")).unwrap().len();
        assert!(large > SMALL, "{large}");
        let (files, source) = (names(sizes.len()), Folder::new(dir.path()));
        let want: Vec<RecordBatch> = files
            .iter()
            .map(|(f, _)| theirs(&dir.path().join(f)))
            .collect();
        let request = [Request::all(&files)];
        let got = engine.read_batches(&source, &request).unwrap().remove(0);
        assert_eq!(got.len(), want.len());
        for (got, want) in got.iter().zip(&want) {
            assert_eq!(got.schema(), want.schema());
            assert!(got == want, "nulls {nulls}, embedded {embedded}");
        }
        let plan = engine.plan(&source, &request).unwrap();
        assert_eq!(plan.arrow_schema(0).unwrap(), want[0].schema());
        let one = engine.read(&source, &request).unwrap().remove(0);
        let one = one.into_batch(&engine.pool()).unwrap();
        assert!(one == concat_batches(&want[0].schema(), &want).unwrap());
        // some columns, in another order than the file has them, one of them twice
        let some = ["text", "at_utc", "bool", "i8", "text"];
        let got = engine.read_batches(&source, &[Request::new(&files, &some)]);
        let got = got.unwrap().remove(0);
        let order: Vec<usize> = some.map(|c| want[0].schema().index_of(c).unwrap()).to_vec();
        for (got, want) in got.iter().zip(&want) {
            assert!(*got == want.project(&order).unwrap());
        }
    }
}

/// Numbers of all files lie in one buffer: a batch is a slice of it and no copy.
#[test]
fn numbers_are_not_copied() {
    let dir = tempfile::tempdir().unwrap();
    for i in 0..3 {
        write(
            &dir.path().join(format!("f{i}")),
            &table(i * 500, 500, false),
            500,
            true,
        );
    }
    let (files, source) = (names(3), Folder::new(dir.path()));
    let mut engine = ParquetRotaryEngine::new(Options::default().workers(2));
    let columns = ["i64", "u32", "f64", "at_utc", "date"];
    let table = engine.read(&source, &[Request::new(&files, &columns)]);
    let table = table.unwrap().remove(0);
    let crate::Values::Int64(values) = &table.columns[0].values else {
        panic!("not an int64");
    };
    let at = values.as_ptr() as usize;
    let batches = table.into_batches(&engine.pool()).unwrap();
    for (i, batch) in batches.iter().enumerate() {
        let data = batch.column(0).to_data();
        assert_eq!(data.buffers()[0].as_ptr() as usize, at + i * 500 * 8);
        let first =
            |b: &RecordBatch, c: usize| b.column(c).to_data().buffers()[0].as_ptr() as usize;
        for c in 1..columns.len() {
            let width = if c == 1 || c == 4 { 4 } else { 8 };
            assert_eq!(first(batch, c), first(&batches[0], c) + i * 500 * width);
        }
    }
}

/// A source that counts the reads.
struct Counting {
    folder: Folder,
    reads: std::sync::atomic::AtomicUsize,
}

impl crate::FileSource for Counting {
    type File = File;
    fn open(&self, path: &str) -> std::io::Result<File> {
        self.folder.open(path)
    }
    fn size(&self, file: &File) -> std::io::Result<u64> {
        self.folder.size(file)
    }
    fn read(&self, file: &File, to: &mut [u8], at: u64) -> std::io::Result<()> {
        self.reads
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        self.folder.read(file, to, at)
    }
}

fn counting(dir: &Path) -> Counting {
    let reads = std::sync::atomic::AtomicUsize::new(0);
    let folder = Folder::new(dir);
    Counting { folder, reads }
}

/// What is not read here is told by the plan, with one footer read: nested columns, INT96, fixed
/// bytes, decimals of any length, and byte arrays of an unknown size.
#[test]
fn what_is_not_supported_costs_one_footer() {
    use parquet::{data_type as t, file::writer::SerializedFileWriter, schema::parser};
    let engine = ParquetRotaryEngine::new(Options::default().workers(2));
    let said = |dir: &Path, request: &Request| {
        let source = counting(dir);
        let error = engine.plan(&source, std::slice::from_ref(request)).err();
        (error, source.reads.into_inner())
    };
    // column `odd` of each is not read; `id` beside it is
    let schemas = [
        "message m { required int64 id; required int96 odd; }",
        "message m { required int64 id; required fixed_len_byte_array(4) odd; }",
        "message m { required int64 id; required binary odd (DECIMAL(9, 2)); }",
        "message m { required int64 id; required group odd { required int32 x; } }",
        "message m { required int64 id; repeated int32 odd; }",
    ];
    for schema in schemas {
        let dir = tempfile::tempdir().unwrap();
        for i in 0..3 {
            let file = File::create(dir.path().join(format!("f{i}"))).unwrap();
            let schema = Arc::new(parser::parse_message_type(schema).unwrap());
            let mut file = SerializedFileWriter::new(file, schema, Default::default()).unwrap();
            let mut group = file.next_row_group().unwrap();
            let mut id = group.next_column().unwrap().unwrap();
            id.typed::<t::Int64Type>()
                .write_batch(&[1, 2], None, None)
                .unwrap();
            id.close().unwrap();
            let mut odd = group.next_column().unwrap().unwrap();
            let (levels, none) = ([0, 0], Some(&[0i16, 0][..]));
            use parquet::column::writer::ColumnWriter::*;
            match odd.untyped() {
                Int96ColumnWriter(w) => w.write_batch(&[t::Int96::new(); 2], None, None).unwrap(),
                FixedLenByteArrayColumnWriter(w) => {
                    let value = t::FixedLenByteArray::from(vec![1u8; 4]);
                    w.write_batch(&[value.clone(), value], None, None).unwrap()
                }
                ByteArrayColumnWriter(w) => {
                    let value = t::ByteArray::from(vec![1u8; 4]);
                    w.write_batch(&[value.clone(), value], None, None).unwrap()
                }
                Int32ColumnWriter(w) if schema_repeats(w.get_descriptor()) => {
                    w.write_batch(&[], Some(&levels), none).unwrap()
                }
                Int32ColumnWriter(w) => w.write_batch(&[1, 2], None, None).unwrap(),
                _ => panic!("another type"),
            };
            odd.close().unwrap();
            group.close().unwrap();
            file.close().unwrap();
        }
        let files = names(3);
        for request in [Request::new(&files, &["id", "odd"]), Request::all(&files)] {
            let (error, reads) = said(dir.path(), &request);
            let error = error.expect(schema);
            assert!(
                matches!(&error, Error::Unsupported { file, .. } if file == "f0"),
                "{error}"
            );
            assert_eq!(reads, 1, "{schema}");
        }
        // without it the file is read
        for request in [
            Request::new(&files, &["id"]),
            Request::all(&files).without(&["odd"]),
        ] {
            let mut engine = ParquetRotaryEngine::new(Options::default().workers(2));
            let table = engine
                .read(&Folder::new(dir.path()), &[request])
                .unwrap()
                .remove(0);
            assert_eq!((table.rows, table.columns.len()), (6, 1));
        }
        // a column that does not exist is not one of another form
        let (error, _) = said(dir.path(), &Request::new(&files, &["none"]));
        assert!(matches!(error, Some(Error::File { .. })), "{error:?}");
    }
}

fn schema_repeats(column: &parquet::schema::types::ColumnDescriptor) -> bool {
    column.max_rep_level() > 0
}

/// A type that has a column here and no array: told before a part is read, and the columns can
/// be read all the same.
#[test]
fn a_type_without_an_array_is_told_by_the_schema() {
    let dir = tempfile::tempdir().unwrap();
    let words = StringViewArray::from(vec!["one", "a word of more than twelve bytes"]);
    let batch = RecordBatch::try_from_iter([("word", Arc::new(words) as ArrayRef)]).unwrap();
    write(&dir.path().join("f0"), &batch, 10, true);
    let (files, source) = (names(1), counting(dir.path()));
    let mut engine = ParquetRotaryEngine::new(Options::default().workers(2));
    let request = [Request::all(&files)];
    let error = engine.read_batches(&source, &request).unwrap_err();
    assert!(matches!(error, Error::Unsupported { .. }), "{error}");
    assert_eq!(source.reads.load(std::sync::atomic::Ordering::Relaxed), 1);
    assert_eq!(engine.read(&source, &request).unwrap()[0].rows, 2);
}

/// `Request::all` reads what the files hold, and does not leave a column out in silence.
#[test]
fn all_columns_are_those_of_every_file() {
    let dir = tempfile::tempdir().unwrap();
    let whole = table(0, 100, false);
    let at = |i: usize| dir.path().join(format!("f{i}"));
    let index = |name: &str| whole.schema().index_of(name).unwrap();
    let some = |names: &[&str]| {
        let order: Vec<usize> = names.iter().map(|n| index(n)).collect();
        whole.project(&order).unwrap()
    };
    write(&at(0), &some(&["i64", "u32", "f64"]), 100, true);
    let mut engine = ParquetRotaryEngine::new(Options::default().workers(2));
    let source = Folder::new(dir.path());
    // the plan reads the footer of the second file, or with the hints its worker does
    for hinted in [false, true] {
        let mut files = names(2);
        if hinted {
            files[1].1 = FileHints::default().rows(100);
        }
        let mut read = |second: &RecordBatch, without: &[&str]| {
            write(&at(1), second, 100, true);
            let read = engine.read_batches(&source, &[Request::all(&files).without(without)]);
            read.map(|mut b| b.remove(0))
        };
        // in another order
        let got = read(&some(&["f64", "i64", "u32"]), &[]).unwrap();
        assert!(got[1] == some(&["i64", "u32", "f64"]));
        let wrong = |error: crate::Result<_>, column: &str| {
            let error: Error = error.map(|_: Vec<RecordBatch>| ()).unwrap_err();
            let Error::File { file, what } = &error else {
                panic!("{error}");
            };
            assert_eq!(file, "f1");
            assert!(what.contains(&format!("`{column}`")), "{what}");
        };
        wrong(read(&some(&["i64", "u32"]), &[]), "f64");
        wrong(read(&some(&["i64", "u32", "f64", "u16"]), &[]), "u16");
        wrong(read(&some(&["i64", "u32", "u16"]), &[]), "f64");
        // a column that is left out may be missing, or be in one of the files
        let got = read(&some(&["u32", "f64"]), &["i64", "nowhere"]).unwrap();
        assert!(got[0] == some(&["u32", "f64"]) && got[1] == got[0]);
        let got = read(&some(&["i64", "u32", "f64", "u16"]), &["u16"]).unwrap();
        assert!(got[1] == some(&["i64", "u32", "f64"]));
    }
}

/// Of the footers after the first only the statistics of the wanted columns are parsed. A file that
/// has these elsewhere is parsed whole: its nulls and the bytes of its texts are known all the
/// same.
#[test]
fn only_the_statistics_of_the_wanted_columns_are_parsed() {
    let dir = tempfile::tempdir().unwrap();
    let at = |i: usize| dir.path().join(format!("f{i}"));
    let some = |from, names: &[&str]| {
        let whole = table(from, 100, true);
        let order = names.iter().map(|n| whole.schema().index_of(n).unwrap());
        whole.project(&order.collect::<Vec<_>>()).unwrap()
    };
    write(&at(0), &some(0, &["i64", "text", "f64", "u32"]), 100, true);
    write(
        &at(1),
        &some(100, &["i64", "text", "f64", "u32"]),
        100,
        true,
    );
    write(
        &at(2),
        &some(200, &["f64", "u32", "text", "i64"]),
        100,
        true,
    );
    let mut engine = ParquetRotaryEngine::new(Options::default().workers(2));
    let source = Folder::new(dir.path());
    let files = names(3);
    let columns = ["i64", "text"];
    let request = [Request::new(&files, &columns)];
    let plan = engine.plan(&source, &request).unwrap();
    let known = |file: usize| {
        let footer = plan.tables[0].files[file].footer.as_ref().unwrap();
        let columns = footer.row_group(0).columns().iter();
        columns
            .map(|c| c.statistics().is_some())
            .collect::<Vec<_>>()
    };
    assert_eq!(known(0), [true; 4]);
    assert_eq!(known(1), [true, true, false, false]);
    assert_eq!(known(2), [true; 4]);
    let got = engine.read_batches(&source, &request).unwrap().remove(0);
    for (i, got) in got.iter().enumerate() {
        assert!(*got == some(i * 100, &columns), "file {i}");
    }
    // the same where a worker parses the footers
    let mut files = names(3);
    for (_, hints) in &mut files[1..] {
        *hints = FileHints::default().rows(100);
    }
    let got = engine.read_batches(&source, &[Request::new(&files, &["i64", "f64"])]);
    for (i, got) in got.unwrap().remove(0).iter().enumerate() {
        assert!(*got == some(i * 100, &["i64", "f64"]), "file {i}");
    }
}

/// The same bytes with another meaning are not the same column.
#[test]
fn a_column_has_one_meaning_in_all_files() {
    let whole = table(0, 100, false);
    let one = |name: &str| {
        let array = whole.column_by_name(name).unwrap().clone();
        RecordBatch::try_from_iter([("c", array)]).unwrap()
    };
    let mut engine = ParquetRotaryEngine::new(Options::default().workers(2));
    for hinted in [false, true] {
        let mut files = names(2);
        if hinted {
            files[1].1 = FileHints::default().rows(100);
        }
        let mut both = |first: &str, second: &str, embedded: bool| {
            let dir = tempfile::tempdir().unwrap();
            write(&dir.path().join("f0"), &one(first), 100, embedded);
            write(&dir.path().join("f1"), &one(second), 100, embedded);
            engine.read_batches(&Folder::new(dir.path()), &[Request::all(&files)])
        };
        let pairs = [
            ("i32", "date"),
            ("i32", "u32"),
            ("i8", "i32"),
            ("i64", "at_us"),
            ("at_us", "at_utc"),
            ("at_ms", "at_us"),
            ("i64", "u64"),
            ("text", "bytes"),
            ("i64", "f64"),
        ];
        for (first, second) in pairs {
            let error = both(first, second, false).unwrap_err();
            let Error::File { file, what } = &error else {
                panic!("{first} {second}: {error}");
            };
            assert!(file == "f1" && what.contains("`c`"), "{what}");
        }
        for name in ["i32", "date", "text", "at_utc"] {
            assert_eq!(both(name, name, true).unwrap()[0].len(), 2);
        }
    }
}

/// `LogicalType` String and the older `ConvertedType` UTF8 alone are one meaning.
#[test]
fn an_older_note_of_the_same_type_is_the_same_type() {
    use crate::plan::same_type;
    use parquet::{
        basic::{ConvertedType, LogicalType, Type as Physical},
        file::metadata::{FileMetaData, ParquetMetaData},
        schema::types::{SchemaDescriptor, Type},
    };
    let footer = |new: Option<LogicalType>, old: ConvertedType, physical| {
        let column = Type::primitive_type_builder("c", physical);
        let column = column
            .with_logical_type(new)
            .with_converted_type(old)
            .build();
        let root = Type::group_type_builder("m").with_fields(vec![Arc::new(column.unwrap())]);
        let columns = SchemaDescriptor::new(Arc::new(root.build().unwrap()));
        let file = FileMetaData::new(2, 0, None, None, Arc::new(columns), None);
        ParquetMetaData::new(file, vec![])
    };
    let text = footer(
        Some(LogicalType::String),
        ConvertedType::NONE,
        Physical::BYTE_ARRAY,
    );
    let utf8 = footer(None, ConvertedType::UTF8, Physical::BYTE_ARRAY);
    let bytes = footer(None, ConvertedType::NONE, Physical::BYTE_ARRAY);
    assert!(same_type("f", (&utf8, 0), (&text, 0)).is_ok());
    assert!(same_type("f", (&text, 0), (&utf8, 0)).is_ok());
    assert!(same_type("f", (&bytes, 0), (&text, 0)).is_err());
    let date = footer(None, ConvertedType::DATE, Physical::INT32);
    let days = footer(
        Some(LogicalType::Date),
        ConvertedType::NONE,
        Physical::INT32,
    );
    assert!(same_type("f", (&date, 0), (&days, 0)).is_ok());
}

/// A column without nulls by the schema of the first file, with nulls in the second.
#[test]
fn a_null_in_a_later_file_makes_the_column_nullable() {
    let dir = tempfile::tempdir().unwrap();
    write(&dir.path().join("f0"), &table(0, 50, false), 50, true);
    write(&dir.path().join("f1"), &table(50, 50, true), 50, true);
    let mut engine = ParquetRotaryEngine::new(Options::default().workers(2));
    let files = names(2);
    let batches = engine.read_batches(&Folder::new(dir.path()), &[Request::all(&files)]);
    let batches = batches.unwrap().remove(0);
    assert!(batches[0].schema().fields().iter().all(|f| f.is_nullable()));
    assert_eq!(batches[1].columns(), table(50, 50, true).columns());
    assert_eq!(batches[0].columns(), table(0, 50, false).columns());
}

/// More bytes than 32 bits count: said, and no wrong offset. The bytes are counted and not made.
#[test]
fn text_of_more_than_two_gib_is_not_supported() {
    use arrow_schema::DataType::{Binary, LargeUtf8, Utf8};
    let most = i32::MAX as usize;
    let field = |data| Field::new("c", data, false);
    for data in [Utf8, Binary] {
        assert!(crate::arrow_out::room("f", &field(data.clone()), most).is_ok());
        let error = crate::arrow_out::room("f", &field(data), most + 1);
        assert!(matches!(error, Err(Error::Unsupported { .. })));
    }
    assert!(crate::arrow_out::room("f", &field(LargeUtf8), most + 1).is_ok());
}

/// Fewer workers for a while, with slots for so many, and all of them again.
#[test]
fn a_run_uses_no_more_workers_than_are_asked_for() {
    let dir = tempfile::tempdir().unwrap();
    for i in 0..40 {
        write(
            &dir.path().join(format!("f{i}")),
            &table(i * 300, 300, true),
            300,
            true,
        );
    }
    let (files, source) = (names(40), Folder::new(dir.path()));
    let request = [Request::all(&files)];
    let options = Options::default().workers(4).reads(2);
    let mut slots = Vec::new();
    let mut before = None;
    for most in [Some(1), Some(2), None, Some(9)] {
        let mut engine = ParquetRotaryEngine::new(options.clone());
        let plan = engine.plan(&source, &request).unwrap();
        let mut output = engine.output(&plan).unwrap();
        let stats = engine
            .at_most(most)
            .run(&source, &plan, &mut output)
            .unwrap();
        let workers = most.unwrap_or(4).min(4) as u64;
        // each worker asks once for each of its parts, and once more at the end
        assert_eq!(stats.asks, stats.parts + workers);
        slots.push(stats.slots);
        let tables = output.into_tables();
        assert!(before.is_none_or(|b| b == tables));
        before = Some(tables);
        // and all of them again
        let mut output = engine.output(&plan).unwrap();
        let stats = engine
            .at_most(None)
            .run(&source, &plan, &mut output)
            .unwrap();
        assert_eq!(stats.asks, stats.parts + 4);
    }
    // one for each worker, and one for each of the two reads
    assert_eq!(slots, [3, 4, 6, 6]);
}

/// The slots stay for the next run while they are at most what the engine keeps.
#[test]
fn slots_over_the_limit_are_given_back() {
    let dir = tempfile::tempdir().unwrap();
    write(&dir.path().join("f0"), &table(0, 3_000, true), 3_000, true);
    let (files, source) = (names(1), Folder::new(dir.path()));
    let request = [Request::all(&files)];
    let made = |keep: Option<usize>| {
        let options = Options::default().workers(2);
        let options = keep.map_or(options.clone(), |bytes| options.keep(bytes));
        let mut engine = ParquetRotaryEngine::new(options);
        let plan = engine.plan(&source, &request).unwrap();
        let mut output = engine.output(&plan).unwrap();
        let mut run = || engine.run(&source, &plan, &mut output).unwrap();
        let (first, second) = (run(), run());
        assert!(first.new_slots == first.slots && second.slots == first.slots);
        (first.slot_bytes * first.slots, second.new_slots)
    };
    let (bytes, new) = made(None);
    assert_eq!(new, 0);
    assert_eq!(made(Some(bytes as usize)).1, 0);
    assert!(made(Some(bytes as usize - 1)).1 > 0);
    // the same for a write, whose slots hold whole files
    let batch = table(0, 3_000, true);
    for (keep, stay) in [(None, true), (Some(0), false)] {
        let options = Options::default().workers(2);
        let options = keep.map_or(options.clone(), |bytes| options.keep(bytes));
        let mut engine = ParquetRotaryEngine::new(options);
        let mut write = || {
            let new = [crate::NewFile::new("w", &batch, ArrowWriterOptions::new())];
            engine.write(&source, &new).unwrap()
        };
        assert!(write().new_slots > 0);
        assert_eq!(write().new_slots == 0, stay);
    }
}

/// The types that the tests hold against the reader are those the reader itself has.
#[test]
fn the_schema_in_the_file_is_the_one_that_counts() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("f0");
    write(&path, &table(0, 10, false), 10, true);
    let footer = ParquetRecordBatchReaderBuilder::try_new(File::open(&path).unwrap()).unwrap();
    let footer = footer.metadata().clone();
    let types = |options| {
        let its = ArrowReaderMetadata::try_new(footer.clone(), options).unwrap();
        its.schema()
            .fields()
            .iter()
            .map(|f| f.data_type().clone())
            .collect::<Vec<_>>()
    };
    let with = types(ArrowReaderOptions::new());
    assert_ne!(
        with,
        types(ArrowReaderOptions::new().with_skip_arrow_metadata(true))
    );
    let engine = ParquetRotaryEngine::new(Options::default().workers(1));
    let files = names(1);
    let plan = engine
        .plan(&Folder::new(dir.path()), &[Request::all(&files)])
        .unwrap();
    let schema = plan.arrow_schema(0).unwrap();
    let ours: Vec<_> = schema
        .fields()
        .iter()
        .map(|f| f.data_type().clone())
        .collect();
    assert_eq!(ours, with);
}

/// Bytes that are not text never become a string array. `parquet` 60.2 hands some of them out:
/// all of a JSON column, and a letter that two values of `DELTA_LENGTH_BYTE_ARRAY` share. The
/// cure is apache/arrow-rs#11144, in no release yet, so the Arrow output checks the text itself.
#[test]
fn bytes_that_are_not_text_are_refused() {
    // a letter of two bytes, cut by two values; a byte that no text has
    let split: [&[u8]; 2] = [&[0xc3], &[0xa9]];
    let never: [&[u8]; 2] = [&[0xff], b"a"];
    let encodings = [
        None, // a dictionary
        Some(Encoding::PLAIN),
        Some(Encoding::DELTA_LENGTH_BYTE_ARRAY),
        Some(Encoding::DELTA_BYTE_ARRAY),
    ];
    let dir = tempfile::tempdir().unwrap();
    let (files, source) = (names(1), Folder::new(dir.path()));
    let refused = |kind: &str, values: [&[u8]; 2], encoding: Option<Encoding>| {
        let schema = format!("message m {{ required binary t ({kind}); }}");
        let schema = Arc::new(parse_message_type(&schema).unwrap());
        let properties = WriterProperties::builder().set_dictionary_enabled(encoding.is_none());
        let properties = Arc::new(match encoding {
            Some(encoding) => properties.set_encoding(encoding).build(),
            None => properties.build(),
        });
        let file = File::create(dir.path().join("f0")).unwrap();
        let mut file = SerializedFileWriter::new(file, schema, properties).unwrap();
        let mut group = file.next_row_group().unwrap();
        let mut column = group.next_column().unwrap().unwrap();
        let values = values.map(|v| ByteArray::from(v.to_vec()));
        let typed = column.typed::<ByteArrayType>();
        typed.write_batch(&values, None, None).unwrap();
        column.close().unwrap();
        group.close().unwrap();
        file.close().unwrap();
        // a debug build of `parquet` panics where a release build hands the bytes out
        let read = std::panic::catch_unwind(|| {
            let mut engine = ParquetRotaryEngine::new(Options::default().workers(1));
            let read = engine.read_batches(&source, &[Request::all(&files)]);
            read.map(|batches| batches[0][0].num_rows())
        });
        !matches!(read, Ok(Ok(_)))
    };
    for kind in ["UTF8", "STRING", "JSON"] {
        for encoding in encodings {
            assert!(!refused(kind, [b"a", "é".as_bytes()], encoding));
            for values in [split, never] {
                assert!(refused(kind, values, encoding), "{kind} {encoding:?}");
            }
        }
    }
}
