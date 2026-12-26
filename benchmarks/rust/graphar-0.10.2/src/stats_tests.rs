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

//! The numbers of `stats`: degrees, different values, and the trial of saving them.

use std::{collections::HashSet, path::Path, sync::Arc};

use arrow_array::{
    Array, ArrayRef, Float64Array, Int64Array, RecordBatch, StringArray,
    builder::{Int64Builder, ListBuilder},
};
use arrow_schema::{DataType as ArrowType, Field, Schema};

use crate::{
    AdjListInfo, AdjListType, DST_INDEX_COL, DataType, EdgeInfo, EdgeReader, FileType, Graph,
    OFFSET_COL, Property, PropertyGroup, SRC_INDEX_COL, VertexInfo, VertexReader, io,
    stats::{DegreeStats, STATS_KEY, distinct::Sketch},
    write_edge_table, write_vertex_table,
};

const OUT: AdjListType = AdjListType::OrderedBySource;
const IN: AdjListType = AdjListType::OrderedByDest;

// ------------------------------------------------------------------------------- degrees

/// What `degrees` gives, summed up here.
fn summed(degrees: &[u64]) -> DegreeStats {
    let edges: u64 = degrees.iter().sum();
    DegreeStats {
        max: degrees.iter().copied().max().unwrap_or(0),
        average: match degrees.len() {
            0 => 0.0,
            n => edges as f64 / n as f64,
        },
        vertices_with_edges: degrees.iter().filter(|d| **d > 0).count() as u64,
    }
}

fn copy(from: &Path, to: &Path) {
    std::fs::create_dir_all(to).unwrap();
    for entry in std::fs::read_dir(from).unwrap() {
        let (from, name) = (entry.as_ref().unwrap().path(), entry.unwrap().file_name());
        match from.is_dir() {
            true => copy(&from, &to.join(name)),
            false => drop(std::fs::copy(&from, to.join(name)).unwrap()),
        }
    }
}

/// Write rubbish over every chunk below `dir` but the offsets. Returns how many.
fn break_all_but_offsets(dir: &Path) -> usize {
    let mut broken = 0;
    for entry in std::fs::read_dir(dir).unwrap() {
        let path = entry.unwrap().path();
        let name = path.file_name().unwrap().to_str().unwrap().to_owned();
        if path.is_dir() {
            broken += match name.as_str() {
                "offset" => 0,
                _ => break_all_but_offsets(&path),
            };
        } else if name.starts_with("chunk") {
            std::fs::write(&path, b"broken").unwrap();
            broken += 1;
        }
    }
    broken
}

/// The shared test graph in every format, with the same answer from each, and with every
/// file but the counts and the offsets broken.
#[test]
fn the_degrees_of_the_shared_graph_need_only_its_offsets() {
    let Some(root) = crate::tests::upstream_testing_dir() else {
        return;
    };
    for yml in SHARED {
        let dir = tempfile::tempdir().unwrap();
        let from = root.join("ldbc_sample").join(yml);
        copy(from.parent().unwrap(), dir.path());
        let graph = Graph::open(dir.path().join(from.file_name().unwrap())).unwrap();
        let ei = graph.edge_infos().next().unwrap();
        let open = |t| graph.edges(&ei.src_type, &ei.edge_type, &ei.dst_type, t);
        let lists = [OUT, IN];
        let want = lists
            .each_ref()
            .map(|t| summed(&open(t).unwrap().degrees(t, 0..903).unwrap()));
        assert!(break_all_but_offsets(dir.path()) > 20);
        for (t, want) in lists.iter().zip(&want) {
            let er = open(t).unwrap();
            assert_eq!(er.degree_stats(t).unwrap(), *want, "{yml} {t:?}");
            assert_eq!(want.average, 6626.0 / 903.0);
            assert!(
                er.read_adj_list(t, 0).is_err(),
                "its adjacency list is broken"
            );
        }
    }
}

const SHARED: &[&str] = &[
    "parquet/ldbc_sample.graph.yml",
    "csv/ldbc_sample.graph.yml",
    "json/LdbcSample.graph.yml",
    #[cfg(feature = "orc")]
    "orc/ldbc_sample.graph.yml",
];

fn knows(vertex_chunk: u64) -> EdgeInfo {
    let mut ei = EdgeInfo::new("p", "knows", "p", 4, vertex_chunk, vertex_chunk, true);
    for t in [OUT, IN] {
        ei = ei.with_adj_list(AdjListInfo::new(&t, FileType::Parquet));
    }
    ei
}

/// `n` vertices, of which vertex `v` has `degree(v)` edges.
fn fans(dir: &Path, ei: &EdgeInfo, n: u64, degree: impl Fn(u64) -> u64) -> Vec<u64> {
    let want: Vec<u64> = (0..n).map(degree).collect();
    let ends = (0..n).flat_map(|v| (0..want[v as usize]).map(move |d| (v as i64, (d % n) as i64)));
    let (src, dst): (Vec<i64>, Vec<i64>) = ends.unzip();
    let columns = [(SRC_INDEX_COL, src), (DST_INDEX_COL, dst)];
    let columns = columns.map(|(n, c)| (n, Arc::new(Int64Array::from(c)) as ArrayRef));
    let table = RecordBatch::try_from_iter(columns).unwrap();
    write_edge_table(ei, dir, &OUT, &table, n).unwrap();
    want
}

#[test]
fn degrees_per_vertex_chunk_and_of_chunks_without_edges() {
    let dir = tempfile::tempdir().unwrap();
    let ei = knows(10);
    // the second chunk of three has no edges, the last is not full
    let want = fans(dir.path(), &ei, 25, |v| if v / 10 == 1 { 0 } else { v % 7 });
    let parts: Vec<_> = want.chunks(10).map(summed).collect();
    for threads in [1, 3] {
        let er = EdgeReader::open(ei.clone(), dir.path(), &OUT).unwrap();
        let er = er.with_threads(threads);
        assert_eq!(er.degree_stats(&OUT).unwrap(), summed(&want));
        assert_eq!(er.degree_stats_per_chunk(&OUT).unwrap(), parts);
        assert_eq!(parts[1], DegreeStats::default());
    }
    // no offset chunk is right where the count says that there are no edges, only there
    let offsets = |part| dir.path().join(ei.offset_chunk_path(&OUT, part).unwrap());
    std::fs::remove_file(offsets(1)).unwrap();
    let er = EdgeReader::open(ei.clone(), dir.path(), &OUT).unwrap();
    assert_eq!(er.degree_stats_per_chunk(&OUT).unwrap(), parts);
    std::fs::remove_file(offsets(0)).unwrap();
    assert!(er.degree_stats(&OUT).is_err());
}

#[test]
fn degrees_of_an_older_layout_and_of_wrong_offsets() {
    let dir = tempfile::tempdir().unwrap();
    let ei = knows(10);
    let want = fans(dir.path(), &ei, 13, |v| v % 3);
    let path = dir.path().join(ei.offset_chunk_path(&OUT, 1).unwrap());
    let set = |offsets: ArrayRef| {
        let field = Field::new(OFFSET_COL, offsets.data_type().clone(), false);
        let batch = RecordBatch::try_new(Arc::new(Schema::new(vec![field])), vec![offsets]);
        io::write_chunk(&path, &[batch.unwrap()], &FileType::Parquet).unwrap();
        EdgeReader::open(ei.clone(), dir.path(), &OUT)
            .unwrap()
            .degree_stats(&OUT)
    };
    // vertices 10, 11 and 12 have 1, 2 and 0 edges; int32, padded to a full chunk
    let mut padded = vec![0, 1, 3, 3];
    padded.resize(11, 3);
    let int32 = arrow_array::Int32Array::from(padded);
    assert_eq!(set(Arc::new(int32)).unwrap(), summed(&want));
    for wrong in [vec![0, 2, 1, 3], vec![0, 1, 3], vec![-1, 1, 3, 3]] {
        let what = format!("{wrong:?}");
        assert!(set(Arc::new(Int64Array::from(wrong))).is_err(), "{what}");
    }
}

#[test]
fn degrees_of_no_vertices_and_of_a_list_without_offsets() {
    let dir = tempfile::tempdir().unwrap();
    let er = EdgeReader::new(knows(10), dir.path(), 0, 0);
    assert_eq!(er.degree_stats(&OUT).unwrap(), DegreeStats::default());
    assert!(er.degree_stats_per_chunk(&OUT).unwrap().is_empty());
    assert!(er.degree_stats(&AdjListType::UnorderedBySource).is_err());
    let one = EdgeInfo::new("p", "knows", "p", 4, 10, 10, true);
    let one = one.with_adj_list(AdjListInfo::new(&OUT, FileType::Parquet));
    let er = EdgeReader::new(one, dir.path(), 0, 0);
    assert!(er.degree_stats(&IN).is_err(), "not in the edge info");
}

// ----------------------------------------------------------------------- different values

fn near(got: u64, want: u64, what: &str) {
    // the standard error is 0.8 %; four of them, and one or two for small numbers
    let room = (want as f64 * 0.033).max(2.0);
    let off = (got as f64 - want as f64).abs();
    assert!(off <= room, "{what}: {got}, not {want}");
}

/// Numbers that follow each other, numbers from all over, and texts, at every size.
#[test]
fn the_estimate_is_near_at_every_size() {
    let mut x = 0x9E37_79B9_7F4A_7C15u64;
    for n in [
        0, 1, 2, 3, 10, 100, 903, 5_000, 20_000, 50_000, 100_000, 1_000_000,
    ] {
        let row: ArrayRef = Arc::new(Int64Array::from_iter_values(0..n));
        let wide: ArrayRef = Arc::new(Int64Array::from_iter_values((0..n).map(|_| {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            x as i64
        })));
        let text = StringArray::from_iter_values((0..n).map(|i| format!("person {i}")));
        let real = Float64Array::from_iter_values((0..n).map(|i| i as f64 / 7.0));
        for column in [row, wide, Arc::new(text), Arc::new(real)] {
            let mut sketch = Sketch::default();
            sketch.add(&column).unwrap();
            let what = format!("{n} of {}", column.data_type());
            near(sketch.distinct(), n as u64, &what);
            if n < 4 {
                assert_eq!(sketch.distinct(), n as u64, "{what}");
            }
            // the same values again are no other values
            sketch.add(&column).unwrap();
            near(sketch.distinct(), n as u64, &what);
        }
    }
}

fn distinct(column: ArrayRef) -> (u64, u64) {
    let mut sketch = Sketch::default();
    sketch.add(&column).unwrap();
    (sketch.distinct(), sketch.nulls())
}

#[test]
fn what_is_one_value() {
    // NaN is one value whatever its bits, and 0.0 and -0.0 are one
    let nan = f64::from_bits(f64::NAN.to_bits() ^ 1);
    assert!(nan.is_nan());
    let reals = [
        Some(f64::NAN),
        Some(nan),
        Some(0.0),
        Some(-0.0),
        None,
        Some(1.5),
    ];
    assert_eq!(distinct(Arc::new(Float64Array::from_iter(reals))), (3, 1));
    // no text is not the empty text
    let texts = [Some(""), None, Some("a"), Some("a"), None, Some("a\0")];
    assert_eq!(distinct(Arc::new(StringArray::from_iter(texts))), (3, 2));
    assert_eq!(
        distinct(arrow_array::new_null_array(&ArrowType::Null, 4)),
        (0, 4)
    );
    let bools = arrow_array::BooleanArray::from(vec![Some(true), Some(false), None, Some(true)]);
    assert_eq!(distinct(Arc::new(bools)), (2, 1));
    // a list is one value: its items, their order and the missing ones count
    let mut lists = ListBuilder::new(Int64Builder::new());
    let items: [Option<&[Option<i64>]>; 8] = [
        Some(&[Some(1), Some(2)]),
        Some(&[Some(1), Some(2)]),
        Some(&[Some(2), Some(1)]),
        Some(&[Some(1)]),
        Some(&[Some(1), None]),
        Some(&[]),
        Some(&[]),
        None,
    ];
    for list in items {
        lists.append_option(list.map(|l| l.iter().copied()));
    }
    let lists = lists.finish();
    assert_eq!(distinct(Arc::new(lists.clone())), (5, 1));
    // a part of an array is only that part
    assert_eq!(distinct(Arc::new(lists.slice(2, 2))), (2, 0));
    // a type with no values to compare is an error
    let no = arrow_array::new_null_array(&ArrowType::Struct(Default::default()), 1);
    assert!(Sketch::default().add(&no).is_err());
}

fn exact(batches: &[RecordBatch], name: &str) -> (u64, u64) {
    let (mut seen, mut nulls) = (HashSet::new(), 0);
    for b in batches {
        let column = b.column_by_name(name).unwrap();
        for row in 0..column.len() {
            match column.is_null(row) {
                true => nulls += 1,
                false => {
                    let text = arrow::util::display::array_value_to_string(column, row);
                    seen.insert(text.unwrap());
                }
            }
        }
    }
    (seen.len() as u64, nulls)
}

/// Every property of the shared graph, vertices and edges, in every format.
#[test]
fn the_values_of_the_shared_graph() {
    let Some(root) = crate::tests::upstream_testing_dir() else {
        return;
    };
    for yml in SHARED {
        let graph = Graph::open(root.join("ldbc_sample").join(yml)).unwrap();
        let vi = graph.vertex_infos().next().unwrap();
        let people = graph.vertices(&vi.vertex_type).unwrap();
        // in another order than in the file, and one twice
        let names = ["gender", "id", "lastName", "firstName", "id"];
        let got = people.property_stats(&names).unwrap();
        assert_eq!(got[1], got[4]);
        for (stats, name) in got.iter().zip(names) {
            let (want, nulls) = exact(&people.read_property(name).unwrap(), name);
            assert_eq!((stats.name.as_str(), stats.null_count), (name, nulls));
            near(stats.distinct_count, want, &format!("{yml} {name}"));
        }
        assert_eq!(got[0].distinct_count, 2, "{yml}");
        assert!(people.property_stats(&["shoe size"]).is_err());
        let ei = graph.edge_infos().next().unwrap();
        for t in [OUT, IN] {
            let edges = graph.edges(&ei.src_type, &ei.edge_type, &ei.dst_type, &t);
            let edges = edges.unwrap();
            let got = edges.property_stats(&t, &["creationDate"]).unwrap();
            let group = &ei.property_groups[0];
            let parts = (0..edges.vertex_chunk_count(&t))
                .flat_map(|part| edges.read_property_group(&t, group, part).unwrap());
            let (want, nulls) = exact(&parts.collect::<Vec<_>>(), "creationDate");
            assert_eq!(got[0].null_count, nulls);
            near(got[0].distinct_count, want, &format!("{yml} creationDate"));
        }
        assert!(
            graph
                .edges(&ei.src_type, &ei.edge_type, &ei.dst_type, &OUT)
                .unwrap()
                .property_stats(&OUT, &["id"])
                .is_err()
        );
    }
}

/// How the vertices are cut into chunks, and how many threads read them, changes nothing.
#[test]
fn chunks_and_threads_give_the_same_estimate() {
    let n = 5_000;
    let columns: [(&str, ArrayRef); 2] = [
        ("id", Arc::new(Int64Array::from_iter_values(0..n))),
        (
            "name",
            Arc::new(StringArray::from_iter(
                (0..n).map(|i| (i % 5 != 0).then(|| format!("n{}", i % 1234))),
            )),
        ),
    ];
    let table =
        RecordBatch::try_from_iter_with_nullable(columns.map(|(n, c)| (n, c, true))).unwrap();
    let mut seen = Vec::new();
    for size in [5_000, 700, 64] {
        let dir = tempfile::tempdir().unwrap();
        let group = PropertyGroup::new(
            vec![
                Property::new("id", DataType::Int64),
                Property::new("name", DataType::String),
            ],
            FileType::Parquet,
        );
        let vi = VertexInfo::new("p", size).with_property_group(group);
        write_vertex_table(&vi, dir.path(), &table).unwrap();
        for threads in [1, 4] {
            let vr = VertexReader::open(vi.clone(), dir.path()).unwrap();
            let stats = vr.with_threads(threads).property_stats(&["id", "name"]);
            seen.push(stats.unwrap());
        }
    }
    near(seen[0][0].distinct_count, 5_000, "id");
    near(seen[0][1].distinct_count, 1234, "name");
    assert_eq!((seen[0][0].null_count, seen[0][1].null_count), (0, 1000));
    assert!(seen.iter().all(|s| *s == seen[0]), "{seen:?}");
}

#[test]
fn no_vertices_have_no_values() {
    let dir = tempfile::tempdir().unwrap();
    let group = PropertyGroup::new(
        vec![Property::new("id", DataType::Int64)],
        FileType::Parquet,
    );
    let vi = VertexInfo::new("p", 4).with_property_group(group);
    let vr = VertexReader::new(vi, dir.path(), 0);
    let got = vr.property_stats(&["id"]).unwrap();
    assert_eq!((got[0].distinct_count, got[0].null_count), (0, 0));
    assert!(vr.property_stats(&["name"]).is_err());
}

// --------------------------------------------------------------------------------- saving

#[test]
fn saved_numbers_come_back() {
    let Some(root) = crate::tests::upstream_testing_dir() else {
        return;
    };
    let dir = tempfile::tempdir().unwrap();
    copy(&root.join("ldbc_sample/parquet"), dir.path());
    let yml = dir.path().join("ldbc_sample.graph.yml");
    let graph = Graph::open(&yml).unwrap();
    let graph = graph.with_extra_info("statistics", "what another library wrote");
    assert_eq!(graph.saved_stats().unwrap(), None);
    let stats = graph.compute_stats().unwrap();
    assert_eq!(stats.vertices[0].properties.len(), 4);
    let knows = &stats.edges[0];
    let open = |t| graph.edges("person", "knows", "person", t).unwrap();
    assert_eq!(
        knows.out_degree,
        Some(open(&OUT).degree_stats(&OUT).unwrap())
    );
    assert_eq!(knows.in_degree, Some(open(&IN).degree_stats(&IN).unwrap()));
    assert_eq!(knows.properties[0].name, "creationDate");
    // nothing is written before it is asked for
    assert!(!std::fs::read_to_string(&yml).unwrap().contains(STATS_KEY));

    let graph = graph.with_stats(&stats).unwrap();
    graph.save().unwrap();
    let again = Graph::open(&yml).unwrap();
    assert_eq!(again.saved_stats().unwrap().unwrap(), stats);
    // the entry of another library stays, and ours is not there twice
    let twice = again.with_stats(&stats).unwrap();
    let keys: Vec<_> = twice.info().extra_info.iter().map(|e| &e.key).collect();
    assert_eq!(keys, ["statistics", STATS_KEY]);
    // GraphAr C++ writes quotes in an extra text so that no one can read it
    let text = twice.info().extra(STATS_KEY).unwrap();
    assert!(
        !text.contains(['"', '\'']) && !text.ends_with('\n'),
        "{text}"
    );
    assert!(
        text.contains("max: ") && text.contains("distinct_count: "),
        "{text}"
    );
}

#[test]
fn a_saved_text_that_is_no_statistics_is_an_error() {
    let graph = Graph::new("g", "nowhere").with_extra_info(STATS_KEY, "vertices: 7");
    assert!(graph.saved_stats().is_err());
}
