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

//! The writers: nothing is lost in silence, a store gets the files a folder gets, the
//! settings of each format, and a graph written in parts.

use std::{
    collections::{BTreeMap, BTreeSet, HashMap},
    fs::File,
    path::{Path, PathBuf},
    sync::{Arc, Mutex},
};

use arrow_array::{
    Array, ArrayRef, Float32Array, Float64Array, Int32Array, Int64Array, LargeStringArray,
    ListArray, RecordBatch, StringArray, TimestampMillisecondArray, TimestampNanosecondArray,
    UInt64Array,
    cast::AsArray,
    types::{Float64Type, Int64Type, TimestampMillisecondType},
};
use object_store::memory::InMemory;
use parquetrotaryengine::{Disk, Durable, Folder};

use crate::{
    AdjListInfo, AdjListType, Cardinality, CsvOptions, DST_INDEX_COL, DataType, Edge, EdgeInfo,
    EdgeReader, EdgeWriter, EdgesBuilder, FileType, Graph, LABEL_COL, Location, Property,
    PropertyGroup, PropertyValue, SRC_INDEX_COL, ValidateLevel, Vertex, VertexInfo, VertexReader,
    VertexWriter, VerticesBuilder, WriterOptions, io, storage::ChunkStore, write_edge_table,
    write_vertex_table,
};

const T: AdjListType = AdjListType::OrderedBySource;

fn formats() -> Vec<FileType> {
    let mut all = vec![FileType::Parquet, FileType::Csv, FileType::Json];
    if cfg!(feature = "orc") {
        all.push(FileType::Orc);
    }
    all
}

fn person(ft: &FileType) -> VertexInfo {
    let group = |p: Vec<Property>| PropertyGroup::new(p, ft.clone());
    VertexInfo::new("person", 4)
        .with_labels(["admin", "guest"])
        .with_property_group(group(vec![Property::new("id", DataType::Int64)]))
        .with_property_group(group(vec![
            Property::new("name", DataType::String),
            Property::new("age", DataType::Int32),
        ]))
}

fn people() -> RecordBatch {
    let names = (0..10).map(|i| (i % 4 != 3).then(|| format!("p{i}")));
    let labels = (0..10).map(|i| ["admin", "guest;admin", ""][i % 3].to_string());
    RecordBatch::try_from_iter_with_nullable([
        (
            "id",
            Arc::new(Int64Array::from_iter_values(100..110)) as ArrayRef,
            true,
        ),
        (
            "name",
            Arc::new(StringArray::from_iter(names)) as ArrayRef,
            true,
        ),
        (
            "age",
            Arc::new(Int32Array::from_iter_values(20..30)) as ArrayRef,
            true,
        ),
        (
            LABEL_COL,
            Arc::new(StringArray::from_iter_values(labels)) as ArrayRef,
            true,
        ),
    ])
    .unwrap()
}

fn knows(ft: &FileType, t: &AdjListType) -> EdgeInfo {
    EdgeInfo::new("person", "knows", "person", 3, 4, 4, true)
        .with_adj_list(AdjListInfo {
            ordered: t.is_ordered(),
            aligned_by: if t.aligned_by_src() { "src" } else { "dst" }.into(),
            file_type: ft.clone(),
            prefix: None,
        })
        .with_property_group(PropertyGroup::new(
            vec![Property::new("since", DataType::Int64)],
            ft.clone(),
        ))
}

const ENDS: [(i64, i64); 9] = [
    (9, 0),
    (0, 1),
    (0, 5),
    (3, 3),
    (0, 1),
    (2, 7),
    (0, 0),
    (8, 5),
    (0, 6),
];

fn friends(ends: &[(i64, i64)]) -> RecordBatch {
    let ids = |f: fn(&(i64, i64)) -> i64| -> ArrayRef {
        Arc::new(Int64Array::from_iter_values(ends.iter().map(f)))
    };
    RecordBatch::try_from_iter([
        (SRC_INDEX_COL, ids(|e| e.0)),
        (DST_INDEX_COL, ids(|e| e.1)),
        (
            "since",
            Arc::new(Int64Array::from_iter_values(0..ends.len() as i64)) as ArrayRef,
        ),
    ])
    .unwrap()
}

/// Every file of a place with its bytes.
fn content(place: &Location) -> Vec<(String, Vec<u8>)> {
    let files = place.files("").unwrap();
    let read = |f: String| (f.clone(), place.read(&f).unwrap().to_vec());
    files.into_iter().map(read).collect()
}

fn memory() -> Location {
    Location::from(ChunkStore::new(Arc::new(InMemory::new()), "some/graph"))
}

fn column(name: &str, values: ArrayRef) -> RecordBatch {
    RecordBatch::try_from_iter_with_nullable([(name, values, true)]).unwrap()
}

// ------------------------------------------------------------- nothing is lost in silence

#[test]
fn an_edge_of_a_vertex_that_does_not_exist_is_an_error() {
    let info = knows(&FileType::Parquet, &T);
    for (bad, what) in [
        ((10, 0), "a source that is not in 0..10"),
        ((-1, 0), "a source that is not in 0..10"),
        ((0, -1), "an end that is negative"),
    ] {
        let dir = tempfile::tempdir().unwrap();
        let mut ends = ENDS.to_vec();
        ends.insert(4, bad);
        let e = write_edge_table(&info, dir.path(), &T, &friends(&ends), 10).unwrap_err();
        let e = e.to_string();
        let edge = format!("row 4: the edge ({}, {}) has {what}", bad.0, bad.1);
        assert!(e.contains(&edge), "{e}");
        assert!(!dir.path().join("edge").exists(), "half an edge type");
        let mut b = EdgesBuilder::new(info.clone(), dir.path(), T, 10);
        for (s, d) in &ends {
            b.add_edge(Edge::new(*s, *d));
        }
        assert!(b.dump().is_err());
    }
    // asked for no checks, what does not fit is left out
    let dir = tempfile::tempdir().unwrap();
    let mut ends = ENDS.to_vec();
    ends.push((10, 0));
    let writer = EdgeWriter::new(info, dir.path(), T).with_validate(ValidateLevel::None);
    assert_eq!(writer.write_table(&friends(&ends), 10).unwrap(), 9);
}

/// Asked for no checks, an edge with a negative end is left out as one of no vertex is: a reader
/// would take the end for another number.
#[test]
fn without_checks_an_edge_with_a_negative_end_is_left_out() {
    for t in [
        T,
        AdjListType::OrderedByDest,
        AdjListType::UnorderedBySource,
        AdjListType::UnorderedByDest,
    ] {
        let info = knows(&FileType::Parquet, &t);
        let write = |table: &RecordBatch, level| {
            let place = memory();
            let writer = EdgeWriter::new(info.clone(), place.clone(), t.clone());
            let written = writer.with_validate(level).write_table(table, 10).unwrap();
            (written, content(&place))
        };
        for wrong in [(0, -1), (-1, 0), (-1, -1), (i64::MIN, 3), (3, i64::MIN)] {
            let mut ends = ENDS.to_vec();
            ends.insert(4, wrong);
            let all = friends(&ends);
            let rows = arrow_array::UInt64Array::from(vec![0, 1, 2, 3, 5, 6, 7, 8, 9]);
            let right = arrow::compute::take_record_batch(&all, &rows).unwrap();
            let want = write(&right, ValidateLevel::Weak);
            assert_eq!(want.0, 9);
            let got = write(&all, ValidateLevel::None);
            assert_eq!(got.0, 9, "{t:?} {wrong:?}");
            assert!(got == want, "{t:?} {wrong:?}");
        }
    }
}

#[test]
fn a_value_the_property_cannot_hold_is_an_error() {
    let info = person(&FileType::Parquet);
    let bad = [
        Vertex::new().add_property("age", PropertyValue::String("forty".into())),
        Vertex::new().add_property("age", PropertyValue::Int64(40)),
        Vertex::new().add_property("agee", PropertyValue::Int32(40)),
        Vertex::new().add_property("name", PropertyValue::List(vec![])),
    ];
    for v in bad {
        let dir = tempfile::tempdir().unwrap();
        let mut b = VerticesBuilder::new(info.clone(), dir.path());
        b.add_vertex(Vertex::new().add_property("id", PropertyValue::Int64(1)));
        b.add_vertex(v.clone());
        let e = b.dump().unwrap_err().to_string();
        assert!(
            e.contains("row 1") && (e.contains("age") || e.contains("name")),
            "{e}"
        );
        assert!(!dir.path().join("vertex").exists(), "half a vertex type");
        let mut b =
            VerticesBuilder::new(info.clone(), dir.path()).with_validate(ValidateLevel::None);
        b.add_vertex(v);
        b.dump().unwrap();
        let read = VertexReader::open(info.clone(), dir.path())
            .unwrap()
            .read_merged()
            .unwrap();
        assert!(read.column_by_name("age").unwrap().is_null(0));
    }
}

/// `values` written as the property `x` of type `ty`, and read back.
fn write(ty: DataType, values: ArrayRef, level: ValidateLevel) -> crate::Result<RecordBatch> {
    let group = PropertyGroup::new(vec![Property::new("x", ty)], FileType::Parquet);
    let info = VertexInfo::new("v", 4).with_property_group(group);
    let dir = tempfile::tempdir().unwrap();
    let writer = VertexWriter::new(info.clone(), dir.path()).with_validate(level);
    writer.write_table(&column("x", values))?;
    VertexReader::open(info, dir.path())?.read_merged()
}

#[test]
fn a_column_is_cast_only_when_every_value_survives() {
    let text: ArrayRef = Arc::new(StringArray::from(vec!["1", "two"]));
    let big: ArrayRef = Arc::new(Int64Array::from(vec![1, 1 << 40]));
    let half: ArrayRef = Arc::new(Float64Array::from(vec![1.0, 1.5]));
    let small: ArrayRef = Arc::new(Int32Array::from(vec![1, 2]));
    let long: ArrayRef = Arc::new(LargeStringArray::from(vec!["a", "b"]));
    let (weak, strong) = (ValidateLevel::Weak, ValidateLevel::Strong);
    assert!(write(DataType::Int64, text.clone(), weak).is_err());
    assert!(write(DataType::Int32, big, weak).is_err());
    assert!(write(DataType::Int64, half, weak).is_err());
    let wide = write(DataType::Int64, small.clone(), weak).unwrap();
    assert_eq!(
        wide.column_by_name("x")
            .unwrap()
            .as_primitive::<Int64Type>()
            .values(),
        &[1, 2]
    );
    // strong: the column has the type the info file says, not one that can be cast
    let e = write(DataType::Int64, small, strong)
        .unwrap_err()
        .to_string();
    assert!(e.contains("int32") && e.contains("int64"), "{e}");
    assert!(write(DataType::String, long, strong).is_ok());
    let lost = write(DataType::Int64, text, ValidateLevel::None).unwrap();
    assert!(lost.column_by_name("x").unwrap().is_null(1));
}

/// A number that is another one in the declared type, or a time that is cut, is an error as the
/// other values that do not fit are.
#[test]
fn a_cast_that_rounds_is_an_error() {
    let (weak, none) = (ValidateLevel::Weak, ValidateLevel::None);
    let int = |values: Vec<Option<i64>>| Arc::new(Int64Array::from(values)) as ArrayRef;
    let double = |values: Vec<Option<f64>>| Arc::new(Float64Array::from(values)) as ArrayRef;
    let nano = |values: Vec<Option<i64>>| Arc::new(TimestampNanosecondArray::from(values));
    let nan = f64::NAN;
    let list = |items: Vec<Option<Vec<Option<f64>>>>| {
        let lists = items.into_iter();
        let lists = ListArray::from_iter_primitive::<Float64Type, _, _>(lists);
        Arc::new(lists) as ArrayRef
    };
    let floats = DataType::List(Box::new(DataType::Float));
    let big = (1 << 53) + 1;
    // the row of the first value that is lost, and what is right
    for (ty, values, lost) in [
        (
            DataType::Double,
            int(vec![Some(1), None, Some(big)]),
            Some(2),
        ),
        (
            DataType::Double,
            int(vec![Some(1), None, Some(1 << 60)]),
            None,
        ),
        (DataType::Float, int(vec![Some((1 << 24) + 1)]), Some(0)),
        (DataType::Float, int(vec![Some(1 << 24)]), None),
        (DataType::Float, double(vec![Some(1.0), Some(0.1)]), Some(1)),
        (DataType::Float, double(vec![Some(1e300)]), Some(0)),
        (
            DataType::Float,
            double(vec![Some(nan), None, Some(-0.0), Some(f64::INFINITY)]),
            None,
        ),
        (
            DataType::Int64,
            double(vec![Some(1.0), None, Some(1.5)]),
            Some(2),
        ),
        (DataType::Int64, double(vec![Some(-3.0), None]), None),
        (
            DataType::Timestamp,
            nano(vec![Some(1_000_000), None, Some(1_000_001)]),
            Some(2),
        ),
        (
            DataType::Timestamp,
            nano(vec![Some(-1_000_000), None]),
            None,
        ),
        (
            floats.clone(),
            list(vec![
                Some(vec![Some(0.5), None]),
                None,
                Some(vec![Some(0.1)]),
            ]),
            Some(2),
        ),
        (
            floats.clone(),
            list(vec![Some(vec![Some(0.5), None]), None, Some(vec![])]),
            None,
        ),
        // a part of a column
        (
            floats.clone(),
            list(vec![Some(vec![Some(0.1)]), None, Some(vec![Some(0.5)])]).slice(1, 2),
            None,
        ),
        (
            floats,
            list(vec![Some(vec![Some(0.5)]), None, Some(vec![Some(0.1)])]).slice(1, 2),
            Some(1),
        ),
        (
            DataType::Double,
            Arc::new(UInt64Array::from(vec![0, u64::MAX])),
            Some(1),
        ),
    ] {
        let what = format!("{values:?} as {ty:?}");
        let got = write(ty.clone(), values.clone(), weak);
        match lost {
            None => assert!(got.is_ok(), "{what}: {:?}", got.err()),
            Some(row) => {
                let e = got.map(|_| what.clone()).unwrap_err().to_string();
                let words = [
                    &format!("row {row}: the value "),
                    " of the column `x` does not survive the cast from ",
                    "; change the column or the type of the property, or write with \
                     `ValidateLevel::None`, which rounds, cuts or drops it",
                ];
                assert!(words.iter().all(|word| e.contains(word)), "{what}: {e}");
            }
        }
        // asked for no checks, the nearest value is written
        assert!(write(ty, values, none).is_ok(), "{what}");
    }
}

/// A time zone is dropped: the instant stays.
#[test]
fn a_time_with_a_zone_is_the_same_instant() {
    let times = TimestampMillisecondArray::from(vec![Some(1_700_000_000_123), None]);
    let zoned: ArrayRef = Arc::new(times.clone().with_timezone("+02:00"));
    let read = write(DataType::Timestamp, zoned, ValidateLevel::Weak).unwrap();
    let read = read.column_by_name("x").unwrap();
    assert_eq!(read.as_primitive::<TimestampMillisecondType>(), &times);
}

/// A column of a type that every value of the source has is not cast back: a few values of each.
#[test]
fn a_wider_type_takes_every_value() {
    let int = |values: Vec<i32>| Arc::new(Int32Array::from(values)) as ArrayRef;
    let all = || int(vec![i32::MIN, -1, 0, 1, i32::MAX]);
    let float: ArrayRef = Arc::new(Float32Array::from(vec![f32::NAN, 0.1, f32::MAX, -0.0]));
    for (ty, values) in [
        (DataType::Int64, all()),
        (DataType::Double, all()),
        (DataType::Double, float),
        (DataType::String, all()),
    ] {
        let read = write(ty.clone(), values.clone(), ValidateLevel::Weak).unwrap();
        let back = read.column_by_name("x").unwrap();
        let back = arrow::compute::cast(back, values.data_type()).unwrap();
        assert_eq!(&back, &values, "{ty:?}");
    }
}

#[test]
fn a_set_holds_no_value_twice() {
    let tags = Property::new("tags", DataType::String).with_cardinality(Cardinality::Set);
    let group = PropertyGroup::new(vec![tags], FileType::Parquet);
    let info = VertexInfo::new("v", 4).with_property_group(group);
    let dir = tempfile::tempdir().unwrap();
    let text = |s: &str| PropertyValue::String(s.into());
    for (items, good) in [(vec!["a", "b"], true), (vec!["a", "b", "a"], false)] {
        let v = items
            .iter()
            .fold(Vertex::new(), |v, t| v.append_property("tags", text(t)));
        let mut b =
            VerticesBuilder::new(info.clone(), dir.path()).with_validate(ValidateLevel::Strong);
        b.add_vertex(v);
        assert_eq!(b.dump().is_ok(), good);
    }
}

// ----------------------------------------------------------------- a folder or a store

#[test]
fn a_store_gets_the_files_a_folder_gets() {
    for ft in formats() {
        let dir = tempfile::tempdir().unwrap();
        let (folder, store) = (Location::folder(dir.path()), memory());
        for place in [&folder, &store] {
            let info = person(&ft);
            place.write_info("person.vertex.yml", &info).unwrap();
            assert_eq!(
                write_vertex_table(&info, place.clone(), &people()).unwrap(),
                10
            );
            for t in [
                T,
                AdjListType::OrderedByDest,
                AdjListType::UnorderedBySource,
            ] {
                let info = knows(&ft, &t);
                write_edge_table(&info, place.clone(), &t, &friends(&ENDS), 10).unwrap();
            }
        }
        let (a, b) = (content(&folder), content(&store));
        assert!(a.len() > 30, "{ft:?}: {} files", a.len());
        assert_eq!(a, b, "{ft:?}");
        let far = VertexReader::open(store.read_info("person.vertex.yml").unwrap(), store.clone());
        let far = far.unwrap();
        assert_eq!(far.read_merged().unwrap().num_rows(), 10);
        assert_eq!(far.vertices_with_label("guest").unwrap(), [1, 4, 7]);
        let edges = EdgeReader::open(knows(&ft, &T), store, &T).unwrap();
        assert_eq!(edges.neighbors(&T, 0).unwrap(), [0, 1, 1, 5, 6]);
    }
}

/// `./vertex/person/` is the folder `vertex/person/`, in a folder and on a store, by the engine and
/// file by file.
#[test]
fn a_prefix_with_a_dot_is_the_same_place_on_a_store() {
    let mut vertices = person(&FileType::Parquet);
    vertices.prefix = "./vertex/person/".into();
    let mut edges = knows(&FileType::Parquet, &T);
    edges.prefix = "./edge/person_knows_person/".into();
    for run in [Some(true), Some(false)] {
        crate::engine::tests::with_runs(run, || {
            let dir = tempfile::tempdir().unwrap();
            let (folder, store) = (Location::folder(dir.path()), memory());
            for place in [&folder, &store] {
                write_vertex_table(&vertices, place.clone(), &people()).unwrap();
                write_edge_table(&edges, place.clone(), &T, &friends(&ENDS), 10).unwrap();
                let read = VertexReader::open(vertices.clone(), place.clone()).unwrap();
                assert_eq!(read.read_merged().unwrap().num_rows(), 10);
                let given = Mutex::new(0);
                let count = |_, people: RecordBatch| {
                    *given.lock().unwrap() += people.num_rows();
                    Ok(())
                };
                read.for_each_batch(&["age"], None, count).unwrap();
                assert_eq!(given.into_inner().unwrap(), 10);
                let read = EdgeReader::open(edges.clone(), place.clone(), &T).unwrap();
                assert_eq!(read.read_csr(&T).unwrap().1.len(), ENDS.len());
                let since = read.select_all(&T, &["since"], None).unwrap();
                let rows = since.iter().map(RecordBatch::num_rows);
                assert_eq!(rows.sum::<usize>(), ENDS.len());
            }
            assert_eq!(content(&folder), content(&store), "{run:?}");
        });
    }
}

#[test]
fn the_builders_write_to_a_store() {
    let place = memory();
    let info = person(&FileType::Parquet);
    let mut b = VerticesBuilder::new(info.clone(), place.clone());
    b.add_vertex(
        Vertex::new()
            .add_property("id", PropertyValue::Int64(7))
            .add_label("guest"),
    );
    b.dump().unwrap();
    let mut e = EdgesBuilder::new(knows(&FileType::Parquet, &T), place.clone(), T, 1);
    e.add_edge(Edge::new(0, 0).add_property("since", PropertyValue::Int64(3)));
    e.dump().unwrap();
    assert_eq!(
        VertexReader::open(info, place.clone())
            .unwrap()
            .labels_of(0)
            .unwrap(),
        ["guest"]
    );
    let edges = EdgeReader::open(knows(&FileType::Parquet, &T), place, &T).unwrap();
    assert_eq!(edges.neighbors(&T, 0).unwrap(), [0]);
}

#[test]
fn files_are_listed_and_copied() {
    let dir = tempfile::tempdir().unwrap();
    for place in [Location::folder(dir.path()), memory()] {
        place.write("a/b/one", b"1".to_vec()).unwrap();
        place.write("a/two", b"22".to_vec()).unwrap();
        assert_eq!(place.files("a").unwrap(), ["a/b/one", "a/two"]);
        assert_eq!(place.files("nothing").unwrap(), [""; 0]);
        place.copy("a/two", "c/d/two").unwrap();
        assert_eq!(place.read("c/d/two").unwrap(), "22");
        assert!(place.copy("a/three", "c/three").is_err());
        assert_eq!(place.files("").unwrap().len(), 3);
    }
}

// ----------------------------------------------------------------------- the settings

#[test]
fn csv_settings_are_written_and_read() {
    let info = person(&FileType::Csv);
    for header in [true, false] {
        let csv = CsvOptions {
            header,
            delimiter: b'|',
            null: "NA".into(),
            ..Default::default()
        };
        let options = WriterOptions::default().with_csv(csv.clone());
        let place = memory();
        let writer = VertexWriter::new(info.clone(), place.clone()).with_options(options.clone());
        writer.write_table(&people()).unwrap();
        let text = place.read("vertex/person/name_age/chunk0").unwrap();
        let text = std::str::from_utf8(&text).unwrap();
        assert_eq!(
            text.starts_with("_graphArVertexIndex|name|age\n"),
            header,
            "{text}"
        );
        assert!(
            text.contains("0|p0|20\n") && text.contains("3|NA|23\n"),
            "{text}"
        );
        let reader = VertexReader::open(info.clone(), place.clone())
            .unwrap()
            .with_csv(csv.clone());
        let read = reader.read_merged().unwrap();
        for name in ["id", "name", "age"] {
            assert_eq!(
                read.column_by_name(name),
                people().column_by_name(name),
                "{name}"
            );
        }
        let rows = reader.select(&["age", "name"], None).unwrap();
        assert_eq!(rows.iter().map(RecordBatch::num_rows).sum::<usize>(), 10);
        let edges = EdgeWriter::new(knows(&FileType::Csv, &T), place.clone(), T);
        edges
            .with_options(options)
            .write_table(&friends(&ENDS), 10)
            .unwrap();
        let edges = EdgeReader::open(knows(&FileType::Csv, &T), place, &T)
            .unwrap()
            .with_csv(csv);
        assert_eq!(edges.neighbors(&T, 0).unwrap(), [0, 1, 1, 5, 6]);
        assert_eq!(
            edges.degrees(&T, 0..10).unwrap(),
            [5, 0, 1, 1, 0, 0, 0, 0, 1, 1]
        );
        assert_eq!(edges.select(&T, 0, &["since"], None).unwrap().len(), 3);
    }
}

#[test]
fn parquet_settings_are_used() {
    use crate::writer::options::parquet::{Compression, WriterProperties};
    use parquet::file::reader::{FileReader, SerializedFileReader};
    let properties = WriterProperties::builder()
        .set_compression(Compression::SNAPPY)
        .set_max_row_group_row_count(Some(2))
        .build();
    let options = WriterOptions::default().with_parquet(properties);
    let place = memory();
    let info = person(&FileType::Parquet);
    let writer = VertexWriter::new(info.clone(), place.clone()).with_options(options);
    writer.write_table(&people()).unwrap();
    let file = SerializedFileReader::new(place.read("vertex/person/id/chunk0").unwrap()).unwrap();
    assert_eq!(file.metadata().num_row_groups(), 2);
    assert_eq!(
        file.metadata().row_group(0).column(0).compression(),
        Compression::SNAPPY
    );
    let read = VertexReader::open(info, place)
        .unwrap()
        .read_merged()
        .unwrap();
    assert_eq!(read.num_rows(), 10);
}

#[cfg(feature = "encryption")]
#[test]
fn parquet_is_written_encrypted() {
    use crate::writer::options::parquet::{FileEncryptionProperties, WriterProperties};
    use parquet::{arrow::arrow_reader, encryption::decrypt::FileDecryptionProperties};
    let key = b"0123456789012345".to_vec();
    let secret = FileEncryptionProperties::builder(key.clone())
        .build()
        .unwrap();
    let secret = WriterProperties::builder()
        .with_file_encryption_properties(secret)
        .build();
    let place = memory();
    let options = WriterOptions::default().with_parquet(secret);
    let writer = VertexWriter::new(person(&FileType::Parquet), place.clone());
    writer.with_options(options).write_table(&people()).unwrap();
    let file = place.read("vertex/person/id/chunk0").unwrap();
    assert_eq!(&file[..4], b"PARE", "an encrypted footer");
    let plain = arrow_reader::ParquetRecordBatchReaderBuilder::try_new(file.clone());
    assert!(plain.is_err(), "nobody reads it without the key");
    let with_key = arrow_reader::ArrowReaderOptions::new()
        .with_file_decryption_properties(FileDecryptionProperties::builder(key).build().unwrap());
    let read = arrow_reader::ParquetRecordBatchReaderBuilder::try_new_with_options(file, with_key);
    let read: Vec<_> = read.unwrap().build().unwrap().map(Result::unwrap).collect();
    assert_eq!(read[0].num_rows(), 4);
}

#[cfg(feature = "orc")]
#[test]
fn orc_settings_are_used() {
    use crate::{OrcCompression, OrcOptions};
    let info = person(&FileType::Orc);
    let mut sizes = std::collections::BTreeSet::new();
    let all = [
        OrcCompression::None,
        OrcCompression::Zlib,
        OrcCompression::Snappy,
        OrcCompression::Lz4,
        OrcCompression::Zstd,
    ];
    for compression in all {
        let orc = OrcOptions {
            compression,
            stripe_size: Some(1 << 20),
            batch_size: Some(2),
            bloom_filters: vec!["name".into()],
            bloom_filter_fpp: None,
        };
        let place = memory();
        let writer = VertexWriter::new(info.clone(), place.clone())
            .with_options(WriterOptions::default().with_orc(orc));
        writer.write_table(&people()).unwrap();
        sizes.insert(
            place
                .read("vertex/person/name_age/chunk0")
                .unwrap()
                .to_vec(),
        );
        let read = VertexReader::open(info.clone(), place)
            .unwrap()
            .read_merged()
            .unwrap();
        assert_eq!(read.column_by_name("name"), people().column_by_name("name"));
    }
    assert_eq!(sizes.len(), 5, "each compression gives another file");
}

// ------------------------------------------------------------------------- in parts

#[test]
fn vertices_written_in_parts_are_those_written_at_once() {
    let info = person(&FileType::Parquet);
    let (whole, parts, groups) = (memory(), memory(), memory());
    write_vertex_table(&info, whole.clone(), &people()).unwrap();
    let w = VertexWriter::new(info.clone(), parts.clone());
    assert_eq!(w.write_table_from(&people().slice(8, 2), 2).unwrap(), 1);
    assert_eq!(w.write_table_from(&people().slice(0, 8), 0).unwrap(), 2);
    w.write_count(10).unwrap();
    assert_eq!(content(&whole), content(&parts));
    let w = VertexWriter::new(info.clone(), groups.clone());
    for group in &info.property_groups {
        w.write_group(group, &people(), 0).unwrap();
    }
    w.write_labels(&people(), 0).unwrap();
    w.write_count(10).unwrap();
    assert_eq!(content(&whole), content(&groups));
    let other = PropertyGroup::new(
        vec![Property::new("age", DataType::Int32)],
        FileType::Parquet,
    );
    assert!(
        w.write_group(&other, &people(), 0).is_err(),
        "not a group of this type"
    );
}

#[test]
fn edges_written_in_parts_are_those_written_at_once() {
    for t in [
        T,
        AdjListType::OrderedByDest,
        AdjListType::UnorderedBySource,
        AdjListType::UnorderedByDest,
    ] {
        let info = knows(&FileType::Parquet, &t);
        let (whole, chunks, pieces) = (memory(), memory(), memory());
        write_edge_table(&info, whole.clone(), &t, &friends(&ENDS), 10).unwrap();
        let w = EdgeWriter::new(info.clone(), chunks.clone(), t.clone());
        let p = EdgeWriter::new(info.clone(), pieces.clone(), t.clone());
        for vc in 0..3u64 {
            let of =
                |e: &&(i64, i64)| (if t.aligned_by_src() { e.0 } else { e.1 }) as u64 / 4 == vc;
            let rows: Vec<u64> = (0..9).filter(|i| of(&&ENDS[*i as usize])).collect();
            let rows = arrow_array::UInt64Array::from(rows);
            let here = arrow::compute::take_record_batch(&friends(&ENDS), &rows).unwrap();
            assert_eq!(
                w.write_vertex_chunk(&here, vc, 10).unwrap(),
                here.num_rows() as u64
            );
            if here.num_rows() > 0 {
                assert!(w.write_vertex_chunk(&here, vc + 1, 10).is_err());
            }
            // the same by hand: sort, then each kind of file
            let sorted = p.sort(&here).unwrap();
            p.write_adj_list(&sorted, vc, 0).unwrap();
            p.write_group(&info.property_groups[0], &sorted, vc, 0)
                .unwrap();
            if t.is_ordered() {
                let key = if t.aligned_by_src() { 0 } else { 1 };
                let key = sorted.column(key).as_primitive::<Int64Type>();
                let len = (10 - vc * 4).min(4) as i64;
                let before = |v: i64| {
                    key.values()
                        .iter()
                        .filter(move |k| **k - 4 * (vc as i64) < v)
                };
                let offsets: Vec<i64> = (0..=len).map(|v| before(v).count() as i64).collect();
                p.write_offsets(vc, &offsets).unwrap();
            } else {
                assert!(p.write_offsets(vc, &[0]).is_err());
            }
            p.write_edge_count(vc, here.num_rows() as u64).unwrap();
        }
        w.write_vertex_count(10).unwrap();
        p.write_vertex_count(10).unwrap();
        assert_eq!(content(&whole), content(&chunks), "{t:?}");
        assert_eq!(content(&whole), content(&pieces), "{t:?}");
    }
    let other = AdjListType::OrderedByDest;
    let w = EdgeWriter::new(knows(&FileType::Parquet, &T), memory(), other);
    assert!(
        w.write_table(&friends(&ENDS), 10).is_err(),
        "a list the edge type has not"
    );
}

/// The files do not depend on the order of the table, on the number of threads, or on how the
/// edges are spread: one vertex here has a third of them.
#[test]
fn a_table_in_any_order_gives_the_same_files() {
    let count = 60_000i64;
    let ends = |e: i64| {
        let v = e * 7919 % count;
        (if v % 3 == 0 { 1000 } else { v % 3000 }, v)
    };
    let table = |mut all: Vec<(i64, i64)>, sorted: bool| {
        if sorted {
            all.sort_unstable();
        }
        let column = |f: fn(&(i64, i64)) -> i64| -> ArrayRef {
            Arc::new(Int64Array::from_iter_values(all.iter().map(f)))
        };
        let text = all.iter().map(|e| format!("{} to {}", e.0, e.1));
        RecordBatch::try_from_iter([
            (SRC_INDEX_COL, column(|e| e.0)),
            (DST_INDEX_COL, column(|e| e.1)),
            (
                "text",
                Arc::new(StringArray::from_iter_values(text)) as ArrayRef,
            ),
        ])
        .unwrap()
    };
    let mut info = knows(&FileType::Parquet, &T);
    (info.chunk_size, info.src_chunk_size) = (7000, 1024);
    let text = vec![Property::new("text", DataType::String)];
    info.property_groups = vec![PropertyGroup::new(text, FileType::Parquet)];
    let files = |table: &RecordBatch, threads: usize, level: ValidateLevel| {
        let place = memory();
        let w = EdgeWriter::new(info.clone(), place.clone(), T)
            .with_threads(threads)
            .with_validate(level);
        assert_eq!(w.write_table(table, 3000).unwrap(), count as u64);
        content(&place)
    };
    let all: Vec<_> = (0..count).map(ends).collect();
    let want = files(&table(all.clone(), true), 1, ValidateLevel::Weak);
    assert!(want.len() > 20, "{} files", want.len());
    for threads in [1, 4] {
        let mixed = files(&table(all.clone(), false), threads, ValidateLevel::Weak);
        assert!(mixed == want, "{threads} threads");
    }
    // without checks an edge of no vertex is left out, at the end and in the middle
    let mut more = all.clone();
    more.push((3000, 1));
    let at_the_end = table(more.clone(), true);
    assert!(files(&at_the_end, 4, ValidateLevel::None) == want);
    more.extend([(17, -1), (2999, i64::MIN)]);
    more.insert(17, (-1, 5));
    let within = table(more, false);
    assert!(files(&within, 4, ValidateLevel::None) == want);
}

#[test]
fn an_ordered_list_written_as_it_is_must_be_in_order() {
    let w = EdgeWriter::new(knows(&FileType::Parquet, &T), memory(), T);
    let e = w
        .write_adj_list(&friends(&[(1, 0), (0, 0)]), 0, 0)
        .unwrap_err();
    assert!(e.to_string().contains("order"), "{e}");
}

// ---------------------------------------------------------------------- the builders

#[test]
fn a_builder_can_start_at_a_later_vertex_and_take_columns() {
    let info = person(&FileType::Parquet);
    let place = memory();
    let mut b = VerticesBuilder::new(info.clone(), place.clone());
    for i in 0..8 {
        b.add_vertex(Vertex::new().add_property("id", PropertyValue::Int64(i)));
    }
    assert_eq!(b.vertex_count(), 8);
    b.dump().unwrap();
    b.add_vertex(Vertex::new());
    let e = b.dump().unwrap_err().to_string();
    assert!(
        e.contains("dump"),
        "a second dump would write over the first: {e}"
    );

    let mut later = VerticesBuilder::new(info.clone(), place.clone()).starting_at(8);
    later
        .add_vertex_at(9, Vertex::new().add_property("id", PropertyValue::Int64(9)))
        .unwrap();
    later.add_vertex_at(8, Vertex::new()).unwrap();
    assert!(later.add_vertex_at(7, Vertex::new()).is_err());
    assert!(
        later
            .add_property_column("age", vec![PropertyValue::Int32(1)])
            .is_err()
    );
    let ages = vec![PropertyValue::Int32(1), PropertyValue::Int32(2)];
    later.add_property_column("age", ages).unwrap();
    later.dump().unwrap();
    let reader = VertexReader::open(info.clone(), place.clone()).unwrap();
    assert_eq!(reader.vertex_count(), 10);
    let last = reader.vertices().find(9).unwrap().unwrap();
    assert_eq!(last.get::<i64>("id").unwrap(), Some(9));
    assert_eq!(last.get::<i32>("age").unwrap(), Some(2));
    assert_eq!(
        reader
            .vertices()
            .find(7)
            .unwrap()
            .unwrap()
            .get::<i64>("id")
            .unwrap(),
        Some(7)
    );
    let mut odd = VerticesBuilder::new(info, place).starting_at(3);
    odd.add_vertex(Vertex::new());
    assert!(odd.dump().is_err(), "vertex 3 is inside a chunk of 4");
}

#[test]
fn an_edges_builder_takes_columns() {
    let place = memory();
    let info = knows(&FileType::Parquet, &T);
    let mut b = EdgesBuilder::new(info.clone(), place.clone(), T, 4);
    b.add_edge(Edge::new(1, 0));
    b.add_edge(Edge::new(0, 2));
    assert_eq!(b.edge_count(), 2);
    let since = |v: &[i64]| {
        v.iter()
            .map(|v| PropertyValue::Int64(*v))
            .collect::<Vec<_>>()
    };
    assert!(b.add_property_column("since", since(&[1])).is_err());
    b.add_property_column("since", since(&[10, 20])).unwrap();
    let by_ends = HashMap::from([((1, 0), PropertyValue::Int64(11))]);
    b.add_property_by_ends("since", &by_ends);
    b.dump().unwrap();
    let edges = EdgeReader::open(info.clone(), place, &T).unwrap();
    let read = edges
        .read_property_group(&T, &info.property_groups[0], 0)
        .unwrap();
    assert_eq!(
        read[0].column(0).as_primitive::<Int64Type>().values(),
        &[20, 11]
    );
}

#[test]
fn a_row_tells_what_it_holds() {
    let v = Vertex::new();
    assert!(v.is_empty());
    let v = v
        .add_property("a", PropertyValue::Bool(true))
        .append_property("l", PropertyValue::Int32(1))
        .append_property("l", PropertyValue::Int32(2));
    let names: Vec<&str> = v.properties().map(|(n, _)| n).collect();
    assert_eq!(names, ["a", "l"]);
    let two = PropertyValue::List(vec![PropertyValue::Int32(1), PropertyValue::Int32(2)]);
    assert_eq!(v.get("l"), Some(&two));
    let e = Edge::new(0, 1).add_property("w", PropertyValue::Double(0.5));
    assert!(!e.is_empty());
    assert_eq!(e.properties().count(), 1);
}

/// A format registered by a user, which knows no settings, is still written to a store.
#[test]
fn a_registered_format_is_written_to_a_store() {
    struct Plain;
    impl crate::PayloadFormat for Plain {
        fn name(&self) -> &str {
            "plain_csv_for_this_test"
        }
        fn extension(&self) -> &str {
            "plain"
        }
        fn write_bytes(&self, batches: &[RecordBatch]) -> crate::Result<Vec<u8>> {
            crate::format_for(&FileType::Csv)?.write_bytes(batches)
        }
        fn read_bytes(
            &self,
            bytes: bytes::Bytes,
            declared: Option<&arrow_schema::Schema>,
        ) -> crate::Result<Vec<RecordBatch>> {
            crate::format_for(&FileType::Csv)?.read_bytes(bytes, declared)
        }
    }
    let ft = crate::register_format(Arc::new(Plain));
    let dir = tempfile::tempdir().unwrap();
    let (folder, store) = (Location::folder(dir.path()), memory());
    for place in [&folder, &store] {
        write_vertex_table(&person(&ft), place.clone(), &people()).unwrap();
    }
    assert_eq!(content(&folder), content(&store));
    let path = dir.path().join(Path::new("vertex/person/id/chunk0"));
    assert_eq!(io::read_chunk(path, &ft).unwrap()[0].num_rows(), 4);
}

/// What was put on the disk: how long each file was then, and the folders.
#[derive(Default)]
struct OnDisk {
    files: Mutex<BTreeMap<PathBuf, u64>>,
    folders: Mutex<BTreeSet<PathBuf>>,
}

impl Disk for OnDisk {
    fn sync(&self, path: &Path, file: &File) -> std::io::Result<()> {
        let about = file.metadata()?;
        if about.is_dir() {
            self.folders.lock().unwrap().insert(path.into());
        } else {
            self.files.lock().unwrap().insert(path.into(), about.len());
        }
        Ok(())
    }
}

/// The files and folders below `dir`; a file with its bytes.
fn tree(dir: &Path) -> BTreeMap<PathBuf, Option<Vec<u8>>> {
    let mut all = BTreeMap::from([(dir.to_path_buf(), None)]);
    let mut folders = vec![dir.to_path_buf()];
    while let Some(folder) = folders.pop() {
        for entry in std::fs::read_dir(folder).unwrap() {
            let path = entry.unwrap().path();
            let bytes = path.is_file().then(|| std::fs::read(&path).unwrap());
            if bytes.is_none() {
                folders.push(path.clone());
            }
            all.insert(path, bytes);
        }
    }
    all
}

impl OnDisk {
    /// What `write` changes below `dir` is on the disk when it returns: each file that is new or
    /// has other bytes, and each folder that has a name more or less. Returns how many files.
    #[track_caller]
    fn has_all(&self, dir: &Path, write: impl FnOnce()) -> usize {
        let before = tree(dir);
        self.files.lock().unwrap().clear();
        self.folders.lock().unwrap().clear();
        write();
        let after = tree(dir);
        let (files, folders) = (self.files.lock().unwrap(), self.folders.lock().unwrap());
        let mut changed = 0;
        for (path, bytes) in after
            .iter()
            .filter(|(path, bytes)| before.get(*path) != Some(*bytes))
        {
            if let Some(bytes) = bytes {
                assert_eq!(files.get(path), Some(&(bytes.len() as u64)), "{path:?}");
                changed += 1;
            }
        }
        let new = after.keys().filter(|path| !before.contains_key(*path));
        let gone = before.keys().filter(|path| !after.contains_key(*path));
        for path in new.chain(gone) {
            assert!(folders.contains(path.parent().unwrap()), "{path:?}");
        }
        changed
    }
}

/// Every way to write, each format, tables that the engine writes and small ones: when the call
/// returns the files are on the disk, with the bytes they have without `durable`. A store has its files
/// when it has answered: `durable` changes nothing there.
#[test]
fn a_durable_folder_has_all_on_the_disk() {
    let (dir, plain) = (tempfile::tempdir().unwrap(), tempfile::tempdir().unwrap());
    let disk = Arc::new(OnDisk::default());
    let durable = |place: Location| place.durable_by(Durable::by(Folder::new(""), disk.clone()));
    let (place, store) = (durable(Location::folder(dir.path())), durable(memory()));
    let usual = Location::folder(plain.path());
    let all = |write: &dyn Fn(&Location)| {
        write(&usual);
        assert_eq!(disk.has_all(dir.path(), || write(&store)), 0);
        assert!(disk.files.lock().unwrap().is_empty());
        disk.has_all(dir.path(), || write(&place))
    };
    let many: Vec<_> = (0..100_000).map(|i| (i * 7919 % 1000, i % 1000)).collect();
    let (many, few) = (friends(&many), friends(&ENDS));
    for ft in formats() {
        let name = format!("{ft:?}/").to_lowercase();
        let mut info = person(&ft);
        info.prefix = format!("{name}person/");
        let files = all(&|place| {
            write_vertex_table(&info, place.clone(), &people()).unwrap();
        });
        // 3 chunks of 2 groups and the labels, and the count
        assert_eq!(files, 10);
        for t in [AdjListType::OrderedBySource, AdjListType::UnorderedByDest] {
            let mut info = knows(&ft, &t);
            info.prefix = format!("{name}knows/");
            for (table, vertices) in [(&many, 1000), (&few, 10)] {
                let mut info = info.clone();
                // with chunks of 100 the first table has 10 parts, and the second one: 9 go
                (info.src_chunk_size, info.dst_chunk_size) = (100, 100);
                info.chunk_size = 1 << 16;
                let files = all(&|place| {
                    write_edge_table(&info, place.clone(), &t, table, vertices).unwrap();
                });
                assert!(files > 2, "{files}");
            }
        }
    }
    let info = person(&FileType::Parquet);
    let pieces = all(&|place| {
        let place = place.join("deep/er").unwrap();
        place.write_info("person.yml", &info).unwrap();
        place.copy("person.yml", "a/copy.yml").unwrap();
        place.write_count("count", 7).unwrap();
        let mut some = VerticesBuilder::new(info.clone(), place.clone());
        some.add_vertex(Vertex::new().add_property("id", PropertyValue::Int64(1)));
        some.dump().unwrap();
        VertexWriter::new(info.clone(), place.clone())
            .begin()
            .unwrap();
        let graph = Graph::new("g", place.join("graph").unwrap());
        graph
            .with_vertex_type(info.clone())
            .unwrap()
            .save()
            .unwrap();
    });
    assert!(pieces > 5, "{pieces}");
    assert_eq!(content(&place), content(&usual));
    assert_eq!(content(&store), content(&usual));
    // a path of its own is durable too
    let other = tempfile::tempdir().unwrap();
    let there = place.join(other.path().to_str().unwrap()).unwrap();
    assert_eq!(
        disk.has_all(other.path(), || there.write("x/y", "z").unwrap()),
        1
    );
}
