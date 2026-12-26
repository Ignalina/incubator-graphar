//! Deleted rows, as Iceberg says them: by their numbers in the file.

use std::{fs::File, path::Path, sync::Arc};

use arrow_array::{ArrayRef, BinaryArray, Int64Array, RecordBatch, StringArray};
use parquet::{
    arrow::{
        ArrowWriter,
        arrow_reader::{ParquetRecordBatchReaderBuilder, RowSelector},
    },
    basic::Compression,
    file::properties::WriterProperties,
};

use super::{
    Error, FileHints, Folder, Options, ParquetRotaryEngine, Request, Table, Values,
    tests::{COLUMNS, Files, by_arrow, folder},
};

fn selectors(hints: &FileHints) -> Vec<(usize, bool)> {
    let rows = hints.skip_rows.iter().flat_map(|rows| rows.iter());
    rows.map(|run| (run.row_count, run.skip)).collect()
}

#[test]
fn positions_become_runs_of_rows() {
    let runs = |rows: u64, positions: &[u64]| {
        let hints = FileHints::default().skip_positions(rows, positions.iter().copied());
        let hints = hints.unwrap();
        assert_eq!(hints.rows, Some(rows));
        selectors(&hints)
    };
    assert_eq!(runs(10, &[]), []);
    assert_eq!(runs(0, &[]), []);
    assert_eq!(runs(10, &[0]), [(1, true), (9, false)]);
    assert_eq!(runs(10, &[9]), [(9, false), (1, true)]);
    assert_eq!(runs(3, &[0, 1, 2]), [(3, true)]);
    assert_eq!(
        runs(10, &[2, 3, 4, 8]),
        [(2, false), (3, true), (3, false), (1, true), (1, false)]
    );
    // what was said of the rows before stays, and the last word on the rows to skip counts
    let hints = FileHints::default().rows(7);
    let hints = hints.skip_rows(vec![RowSelector::skip(7)].into());
    let hints = hints.skip_positions(9, []).unwrap();
    assert_eq!((hints.rows, hints.skip_rows), (Some(7), None));
}

#[test]
fn positions_out_of_order_or_past_the_end_are_an_error() {
    let wrong: [(u64, &[u64]); 7] = [
        (10, &[10]),
        (10, &[3, 11]),
        (10, &[u64::MAX]),
        (0, &[0]),
        (10, &[3, 3]),
        (10, &[3, 2]),
        (10, &[0, 0]),
    ];
    for (rows, positions) in wrong {
        let got = FileHints::default().skip_positions(rows, positions.iter().copied());
        assert!(
            matches!(got, Err(Error::Positions(_))),
            "{rows} {positions:?}"
        );
    }
}

/// The rows of each file: one row group, some, and enough for a file that is cut.
const SIZES: [(i64, usize); 4] = [(1000, 1000), (9000, 2000), (300_000, 70_000), (1, 1)];

/// The files with the rows deleted that `deleted` says of a file with so many.
fn without(files: &Files, deleted: impl Fn(u64) -> Vec<u64>) -> Files {
    let files = files.iter().zip(SIZES);
    let each = files.map(|((name, hints), (rows, _))| {
        let rows = rows as u64;
        let hints = hints.clone().skip_positions(rows, deleted(rows));
        (name.clone(), hints.unwrap())
    });
    each.collect()
}

type Deleted = fn(u64) -> Vec<u64>;

/// Which rows of a file with so many are deleted.
const WAYS: [(&str, Deleted); 8] = [
    ("none", |_| Vec::new()),
    ("all", |rows| (0..rows).collect()),
    ("the first", |_| vec![0]),
    ("the last", |rows| vec![rows - 1]),
    ("one in every three", |rows| (0..rows).step_by(3).collect()),
    ("runs", |rows| {
        let run = |row: &u64| row % 1000 < 400 || row.is_multiple_of(7919);
        (0..rows).filter(run).collect()
    }),
    // over the borders of the row groups of 2000 and of 70000 rows, and one group whole
    ("borders", |rows| {
        let run = |row: &u64| {
            (1990..2010).contains(row)
                || (4000..6000).contains(row)
                || (69_000..141_000).contains(row)
        };
        (0..rows).filter(run).collect()
    }),
    ("all but one", |rows| {
        (0..rows).filter(|r| *r != rows / 2).collect()
    }),
];

#[test]
fn the_rows_are_those_of_the_arrow_reader_with_the_same_selection() {
    let (dir, files) = folder(&SIZES);
    let source = Folder::new(dir.path());
    let mut engine = ParquetRotaryEngine::new(Options::default().workers(3));
    // the third file is cut, the others are whole
    assert!(std::fs::metadata(dir.path().join("part2")).unwrap().len() > crate::SMALL);
    for (way, deleted) in WAYS {
        let files = without(&files, deleted);
        let left: u64 = SIZES
            .iter()
            .map(|(rows, _)| *rows as u64 - deleted(*rows as u64).len() as u64)
            .sum();
        let tables = engine
            .read(&source, &[Request::new(&files, &COLUMNS)])
            .unwrap();
        assert_eq!(tables[0].rows as u64, left, "{way}");
        for (got, name) in tables[0].columns.iter().zip(COLUMNS) {
            assert!(*got == by_arrow(dir.path(), &files, name), "{name}, {way}");
        }
    }
}

/// The columns of one table in several files, as Iceberg v4 plans it: a request for each set of
/// files, all with the same deleted rows. Row `i` of the one is row `i` of the other, also where
/// their row groups end at other rows.
#[test]
fn two_requests_with_the_same_deleted_rows_stay_in_step() {
    let (one, files) = folder(&SIZES);
    let (other, _) = folder(&SIZES.map(|(rows, group)| (rows, group / 3 + 1)));
    let source = Folder::new(one.path());
    let mut engine = ParquetRotaryEngine::new(Options::default().workers(3));
    for (way, deleted) in WAYS {
        let files = without(&files, deleted);
        let absolute = |(name, hints): &(String, FileHints)| {
            let path = other.path().join(name);
            (path.to_str().unwrap().to_string(), hints.clone())
        };
        let more: Files = files.iter().map(absolute).collect();
        let requests = [
            Request::new(&files, &["id", "maybe"]),
            Request::new(&more, &["rate", "id"]),
        ];
        let tables = engine.read(&source, &requests).unwrap();
        let [a, b]: [Table; 2] = tables.try_into().unwrap();
        assert_eq!((a.rows, &a.files), (b.rows, &b.files), "{way}");
        assert!(a.columns[0] == b.columns[1], "{way}");
        assert!(
            b.columns[0] == by_arrow(one.path(), &files, "rate"),
            "{way}"
        );
    }
}

/// A row count that is not that of the file is found, with and without a deleted row.
#[test]
fn positions_of_another_file_are_an_error() {
    let (dir, mut files) = folder(&SIZES);
    let source = Folder::new(dir.path());
    let mut engine = ParquetRotaryEngine::new(Options::default());
    for deleted in [vec![], vec![5]] {
        for (file, rows) in [(1, 9001), (2, 299_999)] {
            let hints = FileHints::default().skip_positions(rows, deleted.clone());
            let before = std::mem::replace(&mut files[file].1, hints.unwrap());
            let got = engine.read(&source, &[Request::new(&files, &COLUMNS)]);
            assert!(matches!(got, Err(Error::Hint { .. })), "{:?}", got.err());
            files[file].1 = before;
        }
    }
}

/// Texts of 0 to 2000 bytes, every fifth row without one, beside numbers and bytes without nulls.
fn texts(from: usize, rows: usize) -> RecordBatch {
    let letters = |i: usize| -> String {
        let mut word = (i as u64 + 1).wrapping_mul(0x9e37_79b9_7f4a_7c15);
        let length = (word >> 40) as usize % 2001;
        let next = |_| {
            word = word.wrapping_mul(0xd134_2543_de82_ef95).wrapping_add(1);
            char::from(b'a' + (word >> 59) as u8 % 26)
        };
        (0..length).map(next).collect()
    };
    let rows = from..from + rows;
    let text = rows.clone().map(|i| (i % 5 > 0).then(|| letters(i)));
    let bytes = rows.clone().map(|i| {
        letters(i + 7).into_bytes()[..]
            .iter()
            .take(9)
            .copied()
            .collect()
    });
    let numbers = rows.map(|i| (i % 4 > 0).then_some(i as i64));
    RecordBatch::try_from_iter_with_nullable([
        (
            "text",
            Arc::new(StringArray::from_iter(text)) as ArrayRef,
            true,
        ),
        (
            "bytes",
            Arc::new(BinaryArray::from_iter_values(
                bytes.collect::<Vec<Vec<u8>>>(),
            )),
            false,
        ),
        ("number", Arc::new(Int64Array::from_iter(numbers)), true),
    ])
    .unwrap()
}

/// What the `parquet` crate's Arrow reader gives with the rows that the hints skip.
fn selected(path: &Path, hints: &FileHints) -> RecordBatch {
    let reader = ParquetRecordBatchReaderBuilder::try_new(File::open(path).unwrap()).unwrap();
    let reader = match hints.skip_rows.clone() {
        Some(rows) => reader.with_row_selection(rows),
        None => reader,
    };
    let reader = reader.build().unwrap();
    let schema = arrow_array::RecordBatchReader::schema(&reader);
    let all: Vec<RecordBatch> = reader.map(Result::unwrap).collect();
    arrow_select::concat::concat_batches(&schema, &all).unwrap()
}

/// The footer says the bytes of all texts, so those of the rows that are left do not fill their
/// room: the gaps are closed after the run. Small files, a file that is cut, one row group whose
/// rows are all deleted, a file without a deleted row between them, and a second request with the
/// same rows deleted.
#[test]
fn texts_of_the_rows_that_are_left_lie_together() {
    let dir = tempfile::tempdir().unwrap();
    let source = Folder::new(dir.path());
    let sizes = [(700, 300), (12_000, 2_000), (50, 50), (900, 900)];
    let mut from = 0;
    for (i, (rows, group)) in sizes.into_iter().enumerate() {
        let properties = WriterProperties::builder()
            .set_max_row_group_row_count(Some(group))
            .set_compression(Compression::SNAPPY);
        let file = File::create(dir.path().join(format!("t{i}"))).unwrap();
        let batch = texts(from, rows);
        let mut file =
            ArrowWriter::try_new(file, batch.schema(), Some(properties.build())).unwrap();
        file.write(&batch).unwrap();
        file.close().unwrap();
        from += rows;
    }
    assert!(std::fs::metadata(dir.path().join("t1")).unwrap().len() > crate::SMALL);
    let mut engine = ParquetRotaryEngine::new(Options::default().workers(3));
    for (way, deleted) in WAYS {
        let files = sizes.iter().enumerate().map(|(i, (rows, _))| {
            let hints = match i {
                // nothing is deleted in one of them
                3 => FileHints::default(),
                _ => {
                    let hints = FileHints::default();
                    let rows = *rows as u64;
                    hints.skip_positions(rows, deleted(rows)).unwrap()
                }
            };
            (format!("t{i}"), hints)
        });
        let files: Files = files.collect();
        let want = files
            .iter()
            .map(|(f, hints)| selected(&dir.path().join(f), hints));
        let want: Vec<RecordBatch> = want.collect();
        let requests = [
            Request::all(&files),
            Request::new(&files, &["number"]),
            Request::new(&files, &["bytes"]),
        ];
        let got = engine.read_batches(&source, &requests).unwrap();
        for (i, want) in want.iter().enumerate() {
            assert!(got[0][i] == *want, "{way}, file {i}");
            assert!(got[1][i] == want.project(&[2]).unwrap(), "{way}, file {i}");
            assert!(got[2][i] == want.project(&[1]).unwrap(), "{way}, file {i}");
        }
        // an output that is used again, and what was moved
        let plan = engine.plan(&source, &requests[..1]).unwrap();
        let mut output = engine.output(&plan).unwrap();
        let first = engine.run(&source, &plan, &mut output).unwrap();
        let second = engine.run(&source, &plan, &mut output).unwrap();
        assert_eq!(first.moved, second.moved, "{way}");
        // without a row that is left a row group has no room, and so no gap
        let gaps = !["none", "all"].contains(&way);
        assert_eq!(first.moved > 0, gaps, "{way}: {}", first.moved);
        let table = output.into_tables().remove(0);
        let Values::Bytes { offsets, data } = &table.columns[0].values else {
            panic!("no texts");
        };
        assert_eq!(offsets.last(), Some(&(data.len() as i64)));
        let one = table.into_batch(&engine.pool()).unwrap();
        let schema = want[0].schema();
        assert!(one == arrow_select::concat::concat_batches(&schema, &want).unwrap());
    }
}
