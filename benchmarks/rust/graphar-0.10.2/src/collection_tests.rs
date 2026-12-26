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

//! Walking over the vertices and edges one by one.

use std::{path::Path, sync::Arc};

use arrow_array::{ArrayRef, Int64Array, RecordBatch};
use tempfile::tempdir;

use crate::{
    AdjListInfo, AdjListType, DST_INDEX_COL, DataType, Edge, EdgeInfo, EdgeReader, EdgeWriter,
    EdgesBuilder, FileType, GraphArError, Property, PropertyGroup, PropertyValue, SRC_INDEX_COL,
    ValidateLevel, Vertex, VertexInfo, VertexReader, VerticesBuilder, property,
};

fn formats() -> Vec<FileType> {
    let mut all = vec![FileType::Parquet, FileType::Csv, FileType::Json];
    if cfg!(feature = "orc") {
        all.push(FileType::Orc);
    }
    all
}

fn people_info(ft: &FileType) -> VertexInfo {
    let group = |name: &str, t| PropertyGroup::new(vec![Property::new(name, t)], ft.clone());
    VertexInfo::new("person", 4)
        .with_labels(["admin", "guest"])
        .with_property_group(group("age", DataType::Int32))
        .with_property_group(group("name", DataType::String))
}

/// Ten people: an age for all but number 3, `admin` for the even ones, `guest` for 4 and 5.
fn people(ft: &FileType, dir: &Path) -> VertexReader {
    let mut vb = VerticesBuilder::new(people_info(ft), dir);
    for i in 0..10 {
        let mut v = Vertex::new().add_property("name", format!("p{i}").into());
        if i != 3 {
            v = v.add_property("age", (i * 10).into());
        }
        if i % 2 == 0 {
            v = v.add_label("admin");
        }
        if i == 4 || i == 5 {
            v = v.add_label("guest");
        }
        vb.add_vertex(v);
    }
    vb.dump().unwrap();
    VertexReader::open(people_info(ft), dir).unwrap()
}

#[test]
fn every_vertex_is_walked_in_order() {
    for ft in formats() {
        let dir = tempdir().unwrap();
        let vr = people(&ft, dir.path());
        let mut seen = 0;
        for v in vr.vertices().iter() {
            let v = v.unwrap();
            assert_eq!(v.id(), seen, "{ft:?}");
            let name: Option<String> = v.get("name").unwrap();
            assert_eq!(name, Some(format!("p{seen}")), "{ft:?}");
            let age: Option<i32> = v.get("age").unwrap();
            assert_eq!(age, (seen != 3).then_some(seen as i32 * 10), "{ft:?}");
            let wide: Option<i64> = v.get("age").unwrap();
            assert_eq!(wide, age.map(i64::from), "an int32 fits in an int64");
            assert!(v.get::<bool>("age").is_err() || age.is_none(), "{ft:?}");
            assert!(v.get::<i32>("nobody").is_err(), "{ft:?}");
            assert_eq!(v.has_label("admin").unwrap(), seen % 2 == 0);
            assert!(v.has_label("nobody").is_err());
            seen += 1;
        }
        assert_eq!((seen, vr.vertices().size()), (10, 10));
    }
}

#[test]
fn vertices_are_narrowed_by_label_and_property() {
    for ft in formats() {
        let dir = tempdir().unwrap();
        let vr = people(&ft, dir.path());
        let admins = vr.vertices().with_label("admin").unwrap();
        assert_eq!(admins.size(), 5);
        let old = admins.filter(&property("age").gt(30)).unwrap();
        assert_eq!(old.ids().collect::<Vec<_>>(), [4, 6, 8]);
        let names = old.columns(&["name"]).unwrap();
        let rows: Vec<_> = names.iter().collect::<Result<_, _>>().unwrap();
        let got: Vec<_> = rows
            .iter()
            .map(|v| (v.id(), v.value("name").unwrap()))
            .collect();
        let want = [4, 6, 8].map(|i| (i, Some(PropertyValue::String(format!("p{i}")))));
        assert_eq!(got, want, "{ft:?}");
        assert!(rows[0].value("age").is_err(), "not one of the columns");
        assert_eq!(rows[0].labels().unwrap(), ["admin", "guest"]);
        assert_eq!(names.find(6).unwrap().unwrap().id(), 6);
        assert!(names.find(5).unwrap().is_none(), "not in the collection");
        assert!(vr.vertices().find(10).unwrap().is_none());
        assert!(vr.vertices().with_labels(&["admin", "nobody"]).is_err());
        assert!(vr.vertices().columns(&["nobody"]).is_err());
        let none = vr.vertices().filter(&property("age").gt(1000)).unwrap();
        assert_eq!((none.size(), none.iter().count()), (0, 0));
    }
}

#[test]
fn a_walk_gives_the_vertices_before_a_damaged_chunk_then_one_error() {
    let dir = tempdir().unwrap();
    let vr = people(&FileType::Parquet, dir.path());
    let vi = people_info(&FileType::Parquet);
    let chunk = dir.path().join(vi.chunk_path(&vi.property_groups[0], 1));
    std::fs::write(chunk, "damaged").unwrap();
    let all = vr.vertices();
    let mut walk = all.iter();
    assert!(walk.by_ref().take(4).all(|v| v.is_ok()));
    assert!(walk.next().unwrap().is_err());
    assert!(walk.next().is_none(), "it ends after an error");
    assert!(all.find(9).unwrap().is_some(), "chunk 2 is whole");
}

#[test]
fn every_kind_of_value_is_given_back() {
    let list = DataType::List(Box::new(DataType::Int64));
    let values = [
        ("b", DataType::Bool, PropertyValue::Bool(true)),
        ("i", DataType::Int32, PropertyValue::Int32(-5)),
        ("l", DataType::Int64, PropertyValue::Int64(1 << 40)),
        ("f", DataType::Float, PropertyValue::Float(0.5)),
        ("d", DataType::Double, PropertyValue::Double(0.25)),
        ("s", DataType::String, PropertyValue::String("å".into())),
        ("day", DataType::Date, PropertyValue::Date(20000)),
        ("at", DataType::Timestamp, PropertyValue::Timestamp(1234567)),
        (
            "n",
            list,
            PropertyValue::List(vec![7i64.into(), 8i64.into()]),
        ),
    ];
    let dir = tempdir().unwrap();
    let properties = values.iter().map(|(n, t, _)| Property::new(*n, t.clone()));
    let group = PropertyGroup::new(properties.collect(), FileType::Parquet);
    let vi = VertexInfo::new("v", 4).with_property_group(group);
    let mut vb = VerticesBuilder::new(vi.clone(), dir.path());
    let full = values
        .iter()
        .fold(Vertex::new(), |v, (n, _, x)| v.add_property(*n, x.clone()));
    vb.add_vertex(full);
    vb.add_vertex(Vertex::new());
    vb.dump().unwrap();
    let vr = VertexReader::open(vi, dir.path()).unwrap();
    let all = vr.vertices();
    let (full, empty) = (all.find(0).unwrap().unwrap(), all.find(1).unwrap().unwrap());
    for (name, _, want) in values {
        assert_eq!(full.value(name).unwrap(), Some(want), "{name}");
        assert_eq!(empty.value(name).unwrap(), None, "{name}");
    }
    assert_eq!(
        full.get::<f64>("f").unwrap(),
        Some(0.5),
        "a float fits in a double"
    );
    let e = full.get::<i32>("l").unwrap_err();
    assert!(matches!(e, GraphArError::Other(_)), "no silent cut: {e}");
}

const EDGES: [(u64, u64); 9] = [
    (0, 1),
    (0, 5),
    (0, 7),
    (1, 0),
    (1, 2),
    (1, 5),
    (5, 5),
    (5, 6),
    (9, 5),
];

fn edges(ft: &FileType, dir: &Path, t: &AdjListType) -> EdgeReader {
    let by_source = t.aligned_by_src();
    let ei = EdgeInfo::new("person", "knows", "person", 2, 4, 4, true)
        .with_adj_list(AdjListInfo {
            ordered: t.is_ordered(),
            aligned_by: if by_source { "src" } else { "dst" }.into(),
            file_type: ft.clone(),
            prefix: None,
        })
        .with_property_group(PropertyGroup::new(
            vec![Property::new("weight", DataType::Double)],
            ft.clone(),
        ));
    let mut eb = EdgesBuilder::new(ei.clone(), dir, t.clone(), 10);
    for (s, d) in EDGES {
        eb.add_edge(
            Edge::new(s as i64, d as i64).add_property("weight", ((s * 10 + d) as f64).into()),
        );
    }
    eb.dump().unwrap();
    EdgeReader::open(ei, dir, t).unwrap()
}

#[test]
fn edges_are_walked_and_found_by_either_end() {
    use AdjListType::*;
    for ft in formats() {
        for t in [
            OrderedBySource,
            OrderedByDest,
            UnorderedBySource,
            UnorderedByDest,
        ] {
            let dir = tempdir().unwrap();
            let er = edges(&ft, dir.path(), &t);
            let walk = |c: &crate::EdgesCollection| {
                let mut out = Vec::new();
                for e in c.iter() {
                    let e = e.unwrap();
                    let weight: Option<f64> = e.get("weight").unwrap();
                    assert_eq!(weight, Some((e.source() * 10 + e.destination()) as f64));
                    out.push((e.source(), e.destination()));
                }
                assert_eq!(c.size().unwrap(), out.len() as u64, "{ft:?} {t:?}");
                out.sort_unstable();
                out
            };
            let all = || er.edges(&t).unwrap();
            assert_eq!(walk(&all()), EDGES, "{ft:?} {t:?}");
            for v in 0..12 {
                let from = EDGES.iter().copied().filter(|e| e.0 == v);
                assert_eq!(
                    walk(&all().source(v)),
                    from.collect::<Vec<_>>(),
                    "{ft:?} {t:?}"
                );
                let to = EDGES.iter().copied().filter(|e| e.1 == v);
                assert_eq!(
                    walk(&all().destination(v)),
                    to.collect::<Vec<_>>(),
                    "{ft:?} {t:?}"
                );
            }
            let heavy = all().filter(property("weight").gt(14.0)).unwrap();
            assert_eq!(walk(&heavy), EDGES[5..], "{ft:?} {t:?}");
            assert_eq!(walk(&heavy.destination(5)), [(1, 5), (5, 5), (9, 5)]);
            assert_eq!(walk(&all().source(5).destination(6)), [(5, 6)]);
            let side = |e: &(u64, u64)| if t.aligned_by_src() { e.0 } else { e.1 };
            let part = all().vertex_chunks(1..2);
            let want = EDGES.iter().copied().filter(|e| side(e) / 4 == 1);
            assert_eq!(walk(&part), want.collect::<Vec<_>>(), "{ft:?} {t:?}");
            assert!(all().filter(property("nobody").gt(1)).is_err());
            assert!(all().columns(&["nobody"]).is_err());
            let ends_only = all().columns(&[]).unwrap();
            assert!(
                ends_only
                    .iter()
                    .all(|e| e.unwrap().value("weight").is_err())
            );
        }
    }
    let dir = tempdir().unwrap();
    let er = edges(&FileType::Parquet, dir.path(), &OrderedBySource);
    assert!(er.edges(&OrderedByDest).is_err(), "no such list");
}

/// The offsets say where the edges of a vertex are. Without them the edges are looked for, and
/// offsets that point at the edges of another vertex are an error.
#[test]
fn the_edges_of_a_vertex_are_found_with_and_without_offsets() {
    let t = AdjListType::OrderedBySource;
    let dir = tempdir().unwrap();
    let reader = edges(&FileType::Parquet, dir.path(), &t);
    let ei = reader.edge_info().clone();
    let of = |v: u64| -> crate::Result<Vec<u64>> {
        let er = EdgeReader::open(ei.clone(), dir.path(), &t)?;
        let all = er.edges(&t)?.source(v);
        all.iter().map(|e| Ok(e?.destination())).collect()
    };
    let first = |v: u64| EDGES.iter().filter(move |e| e.0 == v).map(|e| e.1);
    let offsets = dir.path().join(ei.offset_chunk_path(&t, 0).unwrap());
    let good = std::fs::read(&offsets).unwrap();
    std::fs::remove_file(&offsets).unwrap();
    for v in 0..12 {
        assert_eq!(of(v).unwrap(), first(v).collect::<Vec<_>>(), "vertex {v}");
    }
    let wrong = RecordBatch::try_from_iter([(
        crate::general_params::OFFSET_COL,
        Arc::new(Int64Array::from(vec![0, 3, 3, 5, 6])) as ArrayRef,
    )])
    .unwrap();
    crate::io::write_chunk(&offsets, &[wrong], &FileType::Parquet).unwrap();
    assert!(of(0).is_ok() && of(2).is_err(), "edges of vertex 1");
    std::fs::write(&offsets, b"damaged").unwrap();
    assert!(of(0).is_err(), "damaged offsets");
    std::fs::write(&offsets, good).unwrap();
    assert_eq!(of(0).unwrap(), first(0).collect::<Vec<_>>());
}

/// A walk gives the ends of an edge as `u64`: a negative one in a damaged file is no vertex.
#[test]
fn an_edge_with_a_negative_end_ends_the_walk_with_an_error() {
    let t = AdjListType::OrderedBySource;
    let column = |values: [i64; 2]| Arc::new(Int64Array::from(values.to_vec())) as ArrayRef;
    for (sources, destinations) in [([0, 1], [7, -1]), ([-1, 1], [7, 0])] {
        let dir = tempdir().unwrap();
        let er = edges(&FileType::Parquet, dir.path(), &t);
        let wrong = [
            (SRC_INDEX_COL, column(sources)),
            (DST_INDEX_COL, column(destinations)),
        ];
        let wrong = RecordBatch::try_from_iter(wrong).unwrap();
        let writer = EdgeWriter::new(er.edge_info().clone(), dir.path(), t.clone());
        let writer = writer.with_validate(ValidateLevel::None);
        // the second of three edge chunks
        writer.write_adj_list(&wrong, 0, 1).unwrap();
        let all = er.edges(&t).unwrap();
        let mut walk = all.iter();
        let first: Vec<_> = walk.by_ref().take(2).map(|e| e.unwrap()).collect();
        assert_eq!(first[1].destination(), 5);
        let e = walk.next().unwrap().err().map(|e| e.to_string());
        assert!(e.as_ref().is_some_and(|e| e.contains("chunk1")), "{e:?}");
        assert!(walk.next().is_none(), "it ends after an error");
    }
}

/// The upstream sample graph: a walk gives what the CSR read gives.
#[test]
fn upstream_edges_are_walked() {
    let Some(root) = crate::tests::upstream_testing_dir() else {
        return;
    };
    let base = root.join("ldbc_sample/parquet");
    let vi = VertexInfo::load(base.join("person.vertex.yml")).unwrap();
    let vr = VertexReader::open(vi, &base).unwrap();
    let ei = EdgeInfo::load(base.join("person_knows_person.edge.yml")).unwrap();
    let t = AdjListType::OrderedBySource;
    let er = EdgeReader::open(ei, &base, &t).unwrap();
    let (offsets, targets) = er.read_csr(&t).unwrap();
    let mut got = vec![0u64; offsets.len() - 1];
    let mut ends = Vec::new();
    let all = er.edges(&t).unwrap();
    for e in all.iter() {
        let e = e.unwrap();
        got[e.source() as usize] += 1;
        ends.push(e.destination() as i64);
        assert!(e.get::<String>("creationDate").unwrap().is_some());
    }
    assert_eq!(ends, targets);
    assert!(
        offsets
            .windows(2)
            .zip(got)
            .all(|(w, n)| (w[1] - w[0]) as u64 == n)
    );
    assert_eq!(all.size().unwrap(), targets.len() as u64);
    assert_eq!(vr.vertices().size(), vr.vertices().iter().count() as u64);
}
