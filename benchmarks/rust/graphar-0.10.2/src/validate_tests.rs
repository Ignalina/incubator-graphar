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

//! The validator reads the count files and the chunks of a graph: a graph as the writers
//! write it has no issue, and each kind of damage is found and named with its file.

use std::{path::Path, sync::Arc};

use arrow::compute::{concat_batches, take_record_batch};
use arrow_array::{ArrayRef, BooleanArray, Int32Array, Int64Array, RecordBatch, StringArray};
use object_store::memory::InMemory;

use crate::{
    AdjListInfo, AdjListType, DST_INDEX_COL, DataType, EdgeInfo, FileType, Graph, GraphInfo,
    LABEL_COL, Location, OFFSET_COL, Property, PropertyGroup, SRC_INDEX_COL, Severity,
    VERTEX_INDEX_COL, ValidateOptions, VertexInfo, WriterOptions, io, storage::ChunkStore,
    validate_graph_dir, validate_graph_dir_with, validate_graph_info,
};

const LISTS: [AdjListType; 4] = [
    AdjListType::OrderedBySource,
    AdjListType::OrderedByDest,
    AdjListType::UnorderedBySource,
    AdjListType::UnorderedByDest,
];

fn column(values: impl IntoIterator<Item = i64>) -> ArrayRef {
    Arc::new(Int64Array::from_iter_values(values))
}

fn formats() -> Vec<FileType> {
    let mut all = vec![FileType::Parquet, FileType::Csv, FileType::Json];
    if cfg!(feature = "orc") {
        all.push(FileType::Orc);
    }
    all
}

/// Ten people, four in a chunk, and thirteen edges, two in a chunk: vertices 4 to 7 have none
/// in either direction, and no one knows a city.
fn write(place: Location, prefix: &str, ft: &FileType) {
    let group = |names: &[(&str, DataType)]| {
        let all = names.iter().map(|(n, t)| Property::new(*n, t.clone()));
        PropertyGroup::new(all.collect(), ft.clone())
    };
    let vertex = |name: &str| {
        VertexInfo::new(name, 4)
            .with_property_group(group(&[("id", DataType::Int64)]))
            .with_property_group(group(&[
                ("name", DataType::String),
                ("born", DataType::Date),
                ("seen", DataType::Timestamp),
            ]))
    };
    let edge = |name: &str, dst: &str| {
        let info = EdgeInfo::new("person", name, dst, 2, 4, 4, true);
        let info = LISTS.iter().fold(info, |info, t| {
            info.with_adj_list(AdjListInfo::new(t, ft.clone()))
        });
        info.with_property_group(group(&[("since", DataType::Int64)]))
    };
    let graph = Graph::new("g", place.clone())
        .with_vertex_type(vertex("person").with_labels(["a", "b"]))
        .and_then(|g| g.with_vertex_type(vertex("city")))
        .and_then(|g| g.with_edge_type(edge("knows", "person")))
        .and_then(|g| g.with_edge_type(edge("likes", "city")))
        .unwrap();
    graph.save().unwrap();
    let mut info = graph.info().clone();
    info.prefix = prefix.to_string();
    place.write_info("g.graph.yml", &info).unwrap();
    let data = place.join(prefix).unwrap();

    let table = |n: i64| {
        let names = (0..n).map(|i| format!("n{i}"));
        let dates = (0..n as i32).map(|i| 10_000 + i);
        let times = (0..n).map(|i| 1_700_000_000_000 + i);
        RecordBatch::try_from_iter(vec![
            ("id", column(100..100 + n)),
            (
                "name",
                Arc::new(StringArray::from_iter_values(names)) as ArrayRef,
            ),
            (
                "born",
                Arc::new(arrow_array::Date32Array::from_iter_values(dates)) as _,
            ),
            (
                "seen",
                Arc::new(arrow_array::TimestampMillisecondArray::from_iter_values(
                    times,
                )) as _,
            ),
            (
                LABEL_COL,
                Arc::new(StringArray::from_iter_values((0..n).map(|_| "a;b"))) as _,
            ),
        ])
        .unwrap()
    };
    for (info, n) in graph.vertex_infos().zip([10, 3]) {
        crate::write_vertex_table(info, data.clone(), &table(n)).unwrap();
    }
    let ends = [
        (0, 1),
        (0, 2),
        (0, 9),
        (1, 0),
        (2, 3),
        (3, 0),
        (3, 8),
        (8, 0),
        (8, 1),
        (8, 9),
        (9, 0),
        (9, 2),
        (9, 8),
    ];
    for (info, edges) in graph.edge_infos().zip([&ends[..], &[]]) {
        let edges = RecordBatch::try_from_iter(vec![
            (SRC_INDEX_COL, column(edges.iter().map(|e| e.0))),
            (DST_INDEX_COL, column(edges.iter().map(|e| e.1))),
            ("since", column(0..edges.len() as i64)),
        ])
        .unwrap();
        for t in &LISTS {
            let n = match (info.edge_type.as_str(), t.aligned_by_src()) {
                ("likes", false) => 3,
                _ => 10,
            };
            crate::write_edge_table(info, data.clone(), t, &edges, n).unwrap();
        }
    }
}

/// A graph in Parquet in a folder, to be damaged.
struct Damaged(tempfile::TempDir);

const KNOWS: &str = "edge/person_knows_person/ordered_by_source";

impl Damaged {
    fn new() -> Self {
        let dir = tempfile::tempdir().unwrap();
        write(Location::folder(dir.path()), "", &FileType::Parquet);
        Self(dir)
    }

    fn path(&self, rel: &str) -> std::path::PathBuf {
        self.0.path().join(rel)
    }

    /// Write a Parquet chunk again with `change` done to its rows.
    fn change(self, rel: &str, change: impl Fn(RecordBatch) -> RecordBatch) -> Self {
        let batches = io::read_chunk(self.path(rel), &FileType::Parquet).unwrap();
        let all = concat_batches(&batches[0].schema(), &batches).unwrap();
        let place = Location::folder(self.0.path());
        place
            .write_chunk(
                rel,
                &FileType::Parquet,
                &[change(all)],
                &WriterOptions::default(),
            )
            .unwrap();
        self
    }

    /// Write a Parquet chunk again with these values in its column `name`.
    fn set(self, rel: &str, name: &str, values: ArrayRef) -> Self {
        self.change(rel, |b| {
            let schema = b.schema();
            let columns = schema.fields().iter().zip(b.columns());
            let columns = columns.map(|(f, c)| {
                let c = if f.name() == name { &values } else { c };
                (f.name().clone(), c.clone())
            });
            RecordBatch::try_from_iter(columns).unwrap()
        })
    }

    fn write(self, rel: &str, bytes: &[u8]) -> Self {
        std::fs::write(self.path(rel), bytes).unwrap();
        self
    }

    fn copy(self, from: &str, to: &str) -> Self {
        std::fs::create_dir_all(self.path(to).parent().unwrap()).unwrap();
        std::fs::copy(self.path(from), self.path(to)).unwrap();
        self
    }

    fn remove(self, rel: &str) -> Self {
        std::fs::remove_file(self.path(rel)).unwrap();
        self
    }

    fn issues(&self, options: &ValidateOptions) -> Vec<(Severity, String)> {
        let issues = validate_graph_dir_with(self.path("g.graph.yml"), options);
        issues.iter().map(|i| (i.severity, i.to_string())).collect()
    }

    /// The validator finds one issue, of this severity, with these words.
    #[track_caller]
    fn gives(&self, severity: Severity, words: &[&str]) {
        let issues = self.issues(&ValidateOptions::default());
        assert_eq!(issues.len(), 1, "{words:?}: {issues:#?}");
        assert_eq!(issues[0].0, severity, "{issues:?}");
        for word in words {
            assert!(issues[0].1.contains(word), "`{word}` in {issues:?}");
        }
    }

    #[track_caller]
    fn error(&self, words: &[&str]) {
        self.gives(Severity::Error, words);
    }
}

// --------------------------------------------------------------------------- right graphs

#[test]
fn a_graph_as_it_is_written_has_no_issue() {
    for ft in formats() {
        for prefix in ["", "data/"] {
            let dir = tempfile::tempdir().unwrap();
            write(Location::folder(dir.path()), prefix, &ft);
            let issues = validate_graph_dir(dir.path().join("g.graph.yml"));
            assert!(issues.is_empty(), "{ft:?} `{prefix}`: {issues:#?}");
            let url = format!("file://{}/g.graph.yml", dir.path().display());
            assert!(validate_graph_dir(url).is_empty(), "{ft:?} `{prefix}`");

            let store = Location::from(ChunkStore::new(Arc::new(InMemory::new()), "x"));
            write(store.clone(), prefix, &ft);
            let info: GraphInfo = store.read_info("g.graph.yml").unwrap();
            let issues = validate_graph_info(&info, store, &ValidateOptions::default());
            assert!(
                issues.is_empty(),
                "{ft:?} `{prefix}` in a store: {issues:#?}"
            );
        }
    }
}

#[test]
fn an_older_layout_is_a_warning() {
    // vertices 8 and 9 are the last chunk: three offsets, and five when padded
    let rel = format!("{KNOWS}/offset/chunk2");
    let padded = |b: RecordBatch| {
        let rows = arrow_array::UInt32Array::from(vec![0, 1, 2, 2, 2]);
        take_record_batch(&b, &rows).unwrap()
    };
    Damaged::new()
        .change(&rel, padded)
        .gives(Severity::Warning, &["offset/chunk2", "padded"]);
    let int32: ArrayRef = Arc::new(Int32Array::from(vec![0, 3, 6]));
    Damaged::new()
        .set(&rel, OFFSET_COL, int32)
        .gives(Severity::Warning, &["offset/chunk2", "Int32"]);
    let id = "vertex/person/id/chunk1";
    Damaged::new()
        .change(id, |b| b.project(&[1]).unwrap())
        .gives(Severity::Warning, &[VERTEX_INDEX_COL, id]);
}

/// The graphs other libraries wrote, in the upstream test data.
#[test]
fn the_graphs_of_the_upstream_test_data_are_right() {
    let Some(root) = crate::tests::upstream_testing_dir() else {
        return;
    };
    let mut wrong = Vec::new();
    for rel in [
        "ldbc_sample/parquet/ldbc_sample.graph.yml",
        "ldbc_sample/parquet/ldbc_sample_date.graph.yml",
        "ldbc_sample/parquet/ldbc_sample_timestamp.graph.yml",
        "ldbc_sample/csv/ldbc_sample.graph.yml",
        "ldbc_sample/orc/ldbc_sample.graph.yml",
        "ldbc_sample/json/LdbcSample.graph.yml",
        "modern_graph/modern_graph.graph.yml",
        "nebula/basketballplayergraph.graph.yml",
        "neo4j/MovieGraph.graph.yml",
    ] {
        let yml = root.join(rel);
        let mut info = GraphInfo::load(&yml).unwrap();
        // one was written to a folder in /tmp and then moved
        info.prefix.clear();
        let issues = validate_graph_info(&info, yml.parent().unwrap(), &Default::default());
        let errors = issues.iter().filter(|i| i.severity == Severity::Error);
        wrong.extend(errors.map(|i| format!("{rel}: {i}")));
    }
    // of ldbc/parquet only the two vertex types with labels are there
    for rel in ["person.vertex.yml", "organisation.vertex.yml"] {
        let base = root.join("ldbc/parquet");
        let info = VertexInfo::load(base.join(rel)).unwrap();
        let issues = crate::validate_vertex_info(&info, &base, &Default::default());
        wrong.extend(issues.iter().map(|i| format!("{rel}: {i}")));
    }
    assert!(wrong.is_empty(), "{wrong:#?}");
}

/// Without the feature `orc` no ORC chunk is read: that is told, and is no fault of the graph.
#[test]
#[cfg(not(feature = "orc"))]
fn orc_that_is_not_read_is_a_warning() {
    let Some(root) = crate::tests::upstream_testing_dir() else {
        return;
    };
    let issues = validate_graph_dir(root.join("ldbc_sample/orc/ldbc_sample.graph.yml"));
    assert!(!issues.is_empty() && issues.len() < 5, "{issues:#?}");
    for i in &issues {
        assert!(
            i.severity == Severity::Warning && i.message.contains("feature `orc`"),
            "{i}"
        );
    }
}

// --------------------------------------------------------------------------- count files

#[test]
fn a_wrong_count_file_is_an_error() {
    let vertices = "vertex/person/vertex_count";
    let damaged = Damaged::new;
    damaged().remove(vertices).error(&["missing", vertices]);
    damaged()
        .write(vertices, b"1234567")
        .error(&["8 bytes", vertices]);
    let minus = (-1i64).to_le_bytes();
    damaged()
        .write(vertices, &minus)
        .error(&["negative", vertices]);

    let layout = format!("{KNOWS}/vertex_count");
    damaged().remove(&layout).error(&["missing", &layout]);
    let nine = 9i64.to_le_bytes();
    damaged().write(&layout, &nine).error(&["9", "10", &layout]);

    let edges = format!("{KNOWS}/edge_count1");
    damaged().remove(&edges).error(&["edge_count1", "missing"]);
    damaged()
        .copy(&edges, &format!("{KNOWS}/edge_count3"))
        .error(&["edge_count3", "more than the 3"]);
}

#[test]
fn a_count_no_graph_can_have_does_not_keep_the_validator_busy() {
    let huge = (i64::MAX - 1).to_le_bytes();
    for rel in [
        "vertex/person/vertex_count",
        &format!("{KNOWS}/vertex_count"),
        &format!("{KNOWS}/edge_count0"),
    ] {
        let issues = Damaged::new()
            .write(rel, &huge)
            .issues(&ValidateOptions::default());
        assert!(
            issues.iter().any(|i| i.0 == Severity::Error),
            "{rel}: {issues:?}"
        );
        assert!(issues.len() < 30, "{rel}: {} issues", issues.len());
    }
}

// --------------------------------------------------------------------------- chunk files

#[test]
fn a_chunk_that_is_not_there_or_too_many_is_an_error() {
    for rel in [
        "vertex/person/id/chunk1".to_string(),
        "vertex/person/labels/chunk1".to_string(),
        format!("{KNOWS}/offset/chunk1"),
        format!("{KNOWS}/adj_list/part2/chunk1"),
        format!("{KNOWS}/since/part2/chunk1"),
    ] {
        Damaged::new().remove(&rel).error(&["chunk1", "missing"]);
    }
    for (from, to) in [
        (
            "vertex/person/id/chunk1".to_string(),
            "vertex/person/id/chunk3".to_string(),
        ),
        (
            format!("{KNOWS}/offset/chunk1"),
            format!("{KNOWS}/offset/chunk3"),
        ),
        (
            format!("{KNOWS}/adj_list/part2/chunk1"),
            format!("{KNOWS}/adj_list/part2/chunk3"),
        ),
        // vertices 4 to 7 have no edges, so there is no part1
        (
            format!("{KNOWS}/adj_list/part2/chunk1"),
            format!("{KNOWS}/adj_list/part1/chunk0"),
        ),
        (
            format!("{KNOWS}/adj_list/part2/chunk1"),
            format!("{KNOWS}/adj_list/part3/chunk0"),
        ),
    ] {
        let (_, name) = to.rsplit_once('/').unwrap();
        Damaged::new().copy(&from, &to).error(&[name, "more than"]);
    }
}

#[test]
fn a_chunk_that_cannot_be_read_is_an_error() {
    let rel = format!("{KNOWS}/adj_list/part2/chunk1");
    for ft in formats() {
        let dir = tempfile::tempdir().unwrap();
        write(Location::folder(dir.path()), "", &ft);
        let good = std::fs::read(dir.path().join(&rel)).unwrap();
        let mut damaged = Damaged(dir);
        for bytes in [&b"{damaged"[..], &good[..good.len() / 2], b""] {
            damaged = damaged.write(&rel, bytes);
            let issues = damaged.issues(&ValidateOptions::default());
            let found = |i: &(Severity, String)| i.0 == Severity::Error && i.1.contains(&rel);
            assert!(issues.iter().any(found), "{ft:?} {bytes:?}: {issues:?}");
            // without a look inside, the file is there and that is all
            let quick = ValidateOptions {
                read_chunks: false,
                ..Default::default()
            };
            assert!(damaged.issues(&quick).is_empty(), "{ft:?}");
        }
    }
}

// --------------------------------------------------------------------------- columns and rows

#[test]
fn a_chunk_with_other_columns_is_an_error() {
    let id = "vertex/person/id/chunk1";
    let without = |name: &'static str| {
        move |b: RecordBatch| {
            let keep: Vec<_> = (0..b.num_columns())
                .filter(|i| b.schema().field(*i).name() != name)
                .collect();
            b.project(&keep).unwrap()
        }
    };
    Damaged::new()
        .change("vertex/person/name_born_seen/chunk1", without("born"))
        .error(&["no column `born`", "name_born_seen/chunk1"]);
    let small: ArrayRef = Arc::new(Int32Array::from(vec![104, 105, 106, 107]));
    Damaged::new()
        .set(id, "id", small)
        .error(&["`id`", "Int32", "Int64", id]);
    let ends = format!("{KNOWS}/adj_list/part0/chunk0");
    Damaged::new()
        .change(&ends, without(DST_INDEX_COL))
        .error(&["no column `_graphArDstIndex`", &ends]);
    let labels = "vertex/person/labels/chunk1";
    Damaged::new()
        .change(labels, without("b"))
        .error(&["no column `b`", labels]);
    Damaged::new()
        .set(labels, "b", column([0, 1, 1, 0]))
        .error(&["`b`", "Boolean", labels]);
    let more = |b: RecordBatch| {
        let flag: ArrayRef = Arc::new(BooleanArray::from(vec![true; b.num_rows()]));
        let schema = b.schema();
        let columns = schema.fields().iter().zip(b.columns());
        let mut columns: Vec<_> = columns
            .map(|(f, c)| (f.name().clone(), c.clone()))
            .collect();
        columns.push(("extra".into(), flag));
        RecordBatch::try_from_iter(columns).unwrap()
    };
    Damaged::new()
        .change(id, more)
        .gives(Severity::Warning, &["`extra`", id]);
}

#[test]
fn a_chunk_with_the_wrong_rows_is_an_error() {
    let id = "vertex/person/id/chunk1";
    let cut = |b: RecordBatch| b.slice(0, b.num_rows() - 1);
    Damaged::new()
        .change(id, cut)
        .error(&["3 rows, 4 needed", id]);
    for rel in ["adj_list/part0/chunk0", "since/part0/chunk0"] {
        let rel = format!("{KNOWS}/{rel}");
        Damaged::new()
            .change(&rel, cut)
            .error(&["1 rows, 2 needed", &rel]);
    }
    Damaged::new()
        .change("vertex/person/labels/chunk0", cut)
        .error(&["3 rows, 4 needed", "labels/chunk0"]);
    // chunk 0 in the place of chunk 1
    Damaged::new().copy("vertex/person/id/chunk0", id).error(&[
        VERTEX_INDEX_COL,
        "0",
        "4 needed",
        id,
    ]);
}

#[test]
fn wrong_offsets_are_an_error() {
    let rel = format!("{KNOWS}/offset/chunk0");
    let set = |values: &[i64]| Damaged::new().set(&rel, OFFSET_COL, column(values.to_vec()));
    // vertices 0 to 3 have 3, 1, 1 and 2 edges
    set(&[0, 3, 4, 5, 6]).error(&["6", "7 edges", &rel]);
    set(&[1, 3, 4, 5, 7]).error(&["starts at 1", &rel]);
    set(&[0, 3, 2, 5, 7]).error(&["2 after 3", &rel]);
    let cut = |b: RecordBatch| b.slice(1, 4);
    let issues = Damaged::new()
        .change(&rel, cut)
        .issues(&ValidateOptions::default());
    assert!(
        issues.iter().any(|i| i.1.contains("4 rows, 5 needed")),
        "{issues:?}"
    );
}

/// A Parquet file without a row group is read to no batch.
#[test]
fn an_offset_chunk_without_a_row_is_an_error() {
    let rel = format!("{KNOWS}/offset/chunk0");
    let offsets = RecordBatch::try_from_iter([(OFFSET_COL, column([]))]).unwrap();
    let mut file = Vec::new();
    let writer = parquet::arrow::ArrowWriter::try_new(&mut file, offsets.schema(), None);
    writer.unwrap().close().unwrap();
    Damaged::new()
        .write(&rel, &file)
        .error(&["0 rows, 5 needed", &rel]);
}

#[test]
fn edges_in_the_wrong_place_are_an_error() {
    let rel = format!("{KNOWS}/adj_list/part2/chunk0");
    let set = |name: &str, values: [i64; 2]| Damaged::new().set(&rel, name, column(values));
    // the chunk holds 8 -> 0 and 8 -> 1
    set(DST_INDEX_COL, [0, 10]).error(&["no vertex 10", &rel]);
    set(DST_INDEX_COL, [-1, 1]).error(&["no vertex -1", &rel]);
    set(SRC_INDEX_COL, [3, 8]).error(&["vertex 3", "part2", &rel]);
    set(SRC_INDEX_COL, [9, 8]).error(&["8 after 9", &rel]);
    // in order inside each chunk, not from one to the next: chunk 1 is 8 -> 9 and 9 -> 0
    set(SRC_INDEX_COL, [9, 9]).error(&["8 after 9", "part2/chunk1"]);
    // an unordered list has no order to keep
    let unordered = "edge/person_knows_person/unordered_by_source/adj_list/part2/chunk0";
    let issues = Damaged::new()
        .set(unordered, SRC_INDEX_COL, column([9, 8]))
        .issues(&ValidateOptions::default());
    assert!(issues.is_empty(), "{issues:?}");
}

#[test]
fn without_chunks_needed_the_data_may_be_elsewhere() {
    let dir = tempfile::tempdir().unwrap();
    write(Location::folder(dir.path()), "", &FileType::Parquet);
    for folder in ["vertex", "edge"] {
        std::fs::remove_dir_all(dir.path().join(folder)).unwrap();
    }
    let yml: &Path = &dir.path().join("g.graph.yml");
    let issues = validate_graph_dir_with(yml, &ValidateOptions::corpus());
    assert!(!issues.is_empty());
    assert!(
        issues.iter().all(|i| i.severity == Severity::Warning),
        "{issues:?}"
    );
    let issues = validate_graph_dir(yml);
    assert!(
        issues.iter().all(|i| i.severity == Severity::Error),
        "{issues:?}"
    );
}
