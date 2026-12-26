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

//! The readers on a store: what `VertexReader` and `EdgeReader` give from a `ChunkStore` is
//! what they give from the folder the store holds a copy of.

#![cfg(feature = "spec")]

use std::{
    path::{Path, PathBuf},
    sync::Arc,
};

use arrow_array::{ArrayRef, Int64Array, RecordBatch, StringArray};
use graphar::{
    AdjListType, DataType, EdgeInfo, EdgeReader, FileType, GraphInfo, LABEL_COL, Location,
    Property, PropertyGroup, VertexInfo, VertexReader, property, storage::ChunkStore,
    write_vertex_table,
};
use object_store::memory::InMemory;

fn data() -> PathBuf {
    let dir = std::env::var_os("GAR_TEST_DATA").unwrap_or("testing".into());
    PathBuf::from(dir).join("ldbc_sample")
}

fn files(dir: &Path, out: &mut Vec<PathBuf>) {
    for entry in std::fs::read_dir(dir).unwrap() {
        let path = entry.unwrap().path();
        if path.is_dir() {
            files(&path, out);
        } else {
            out.push(path);
        }
    }
}

/// A copy of the folder `local` in a store held in memory, under the prefix `graph`: no
/// file of it is on disk.
async fn copy(local: &Path) -> ChunkStore {
    let store = ChunkStore::new(Arc::new(InMemory::new()), "graph");
    let mut all = Vec::new();
    files(local, &mut all);
    for path in all {
        let rel = path.strip_prefix(local).unwrap().to_str().unwrap();
        let bytes = std::fs::read(&path).unwrap();
        store.put_bytes(rel, bytes).await.unwrap();
    }
    store
}

fn in_memory(local: &Path) -> ChunkStore {
    let runtime = tokio::runtime::Builder::new_current_thread()
        .build()
        .unwrap();
    runtime.block_on(copy(local))
}

/// The ldbc sample in each format the build reads.
fn formats() -> Vec<&'static str> {
    if cfg!(feature = "orc") {
        vec!["parquet", "csv", "orc"]
    } else {
        vec!["parquet", "csv"]
    }
}

fn ids(batches: &[RecordBatch]) -> Vec<i64> {
    let column = |b: &RecordBatch| b.column(0).as_any().downcast_ref::<Int64Array>().cloned();
    batches
        .iter()
        .flat_map(|b| column(b).unwrap().values().to_vec())
        .collect()
}

/// Every read of the vertex and edge types of the graph `graph` in the folder `local`
/// gives the same from `there`.
fn same(local: &Path, graph: &str, there: &Location) {
    let info = GraphInfo::load(local.join(graph)).unwrap();
    let far: GraphInfo = there.read_info(graph).unwrap();
    assert_eq!((&far.vertices, &far.edges), (&info.vertices, &info.edges));
    for rel in &info.vertices {
        let vi: VertexInfo = there.read_info(rel).unwrap();
        let here = VertexReader::open(vi.clone(), local).unwrap();
        let far = VertexReader::open(vi.clone(), there.clone()).unwrap();
        assert!(far.vertex_count() > 0);
        assert_eq!(far.vertex_count(), here.vertex_count());
        assert_eq!(far.read_merged().unwrap(), here.read_merged().unwrap());
        assert_eq!(far.read_labels().unwrap(), here.read_labels().unwrap());
        for label in &vi.labels {
            let got = far.vertices_with_label(label).unwrap();
            assert_eq!(got, here.vertices_with_label(label).unwrap());
        }
        let name = &vi.property_groups.last().unwrap().properties[0].name;
        let all = here.read_property(name).unwrap();
        assert_eq!(far.read_property(name).unwrap(), all);
        let filter = property(name.as_str()).ne("Bo");
        let kept = far.select(&[name], Some(&filter)).unwrap();
        assert_eq!(kept, here.select(&[name], Some(&filter)).unwrap());
        let walked: Vec<u64> = far.vertices().ids().collect();
        assert_eq!(walked, here.vertices().ids().collect::<Vec<_>>());
        let last = far.vertex_count() - 1;
        let row = far.vertices().find(last).unwrap().unwrap();
        let near = here.vertices().find(last).unwrap().unwrap();
        assert_eq!(row.value(name).unwrap(), near.value(name).unwrap());
    }
    for rel in &info.edges {
        let ei: EdgeInfo = there.read_info(rel).unwrap();
        for a in &ei.adj_lists {
            let t = a.adj_list_type().unwrap();
            let here = EdgeReader::open(ei.clone(), local, &t).unwrap();
            let far = EdgeReader::open(ei.clone(), there.clone(), &t).unwrap();
            assert_eq!(far.read_csr(&t).unwrap(), here.read_csr(&t).unwrap());
            assert_eq!(
                far.read_adj_list(&t, 0).unwrap(),
                here.read_adj_list(&t, 0).unwrap()
            );
            let ends = far.select(&t, 0, &[], None).unwrap();
            assert_eq!(ids(&ends), ids(&here.select(&t, 0, &[], None).unwrap()));
            let size = far.edges(&t).unwrap().size().unwrap();
            assert!(size > 0);
            assert_eq!(size, here.edges(&t).unwrap().size().unwrap());
            for group in &ei.property_groups {
                let got = far.read_property_group(&t, group, 0).unwrap();
                assert_eq!(got, here.read_property_group(&t, group, 0).unwrap());
            }
            if !t.is_ordered() {
                continue;
            }
            let n = if t.aligned_by_src() { "src" } else { "dst" };
            let (offsets, _) = here.read_csr(&t).unwrap();
            let count = offsets.len() as u64 - 1;
            let degrees = far.degrees(&t, 0..count).unwrap();
            assert_eq!(degrees, here.degrees(&t, 0..count).unwrap(), "{n}");
            assert_eq!(
                far.read_offset(&t, 0).unwrap(),
                here.read_offset(&t, 0).unwrap()
            );
            for v in [0, count / 2, count - 1] {
                assert_eq!(
                    far.neighbors(&t, v).unwrap(),
                    here.neighbors(&t, v).unwrap()
                );
            }
        }
    }
}

#[test]
fn the_readers_read_a_store_as_they_read_a_folder() {
    for format in formats() {
        let local = data().join(format);
        let on_disk = Location::from(ChunkStore::local(&local).unwrap());
        same(&local, "ldbc_sample.graph.yml", &on_disk);
        let held = Location::from(in_memory(&local));
        same(&local, "ldbc_sample.graph.yml", &held);
    }
}

/// A small graph with labels, written here and copied into a store.
#[test]
fn labels_are_read_from_a_store() {
    let dir = tempfile::tempdir().unwrap();
    let group = PropertyGroup::new(
        vec![Property::new("name", DataType::String)],
        FileType::Parquet,
    );
    let vi = VertexInfo::new("person", 2)
        .with_labels(["admin", "guest"])
        .with_property_group(group);
    let table = RecordBatch::try_from_iter([
        (
            "name",
            Arc::new(StringArray::from(vec!["a", "b", "c"])) as ArrayRef,
        ),
        (
            LABEL_COL,
            Arc::new(StringArray::from(vec![
                Some("admin"),
                None,
                Some("guest;admin"),
            ])),
        ),
    ])
    .unwrap();
    write_vertex_table(&vi, dir.path(), &table).unwrap();
    vi.save(dir.path().join("person.vertex.yml")).unwrap();
    let mut graph = GraphInfo::new("labels", "");
    graph.vertices.push("person.vertex.yml".into());
    graph.save(dir.path().join("labels.graph.yml")).unwrap();
    let held = Location::from(in_memory(dir.path()));
    same(dir.path(), "labels.graph.yml", &held);
    let far = VertexReader::open(vi, held).unwrap();
    assert_eq!(far.vertices_with_label("admin").unwrap(), [0, 2]);
    assert_eq!(far.labels_of(2).unwrap(), ["admin", "guest"]);
}

/// A reader on a store does its reads on its own threads, so it works from inside an async
/// task too, and is dropped there without harm.
#[tokio::test]
async fn a_reader_on_a_store_works_inside_an_async_task() {
    let local = data().join("parquet");
    let held = Location::from(copy(&local).await);
    let vi: VertexInfo = held.read_info("person.vertex.yml").unwrap();
    let far = VertexReader::open(vi.clone(), held).unwrap();
    let here = VertexReader::open(vi, &local).unwrap();
    assert_eq!(far.read_merged().unwrap(), here.read_merged().unwrap());
    drop(far);
}

/// A file missing in the store is an error that names it, as on disk.
#[test]
fn a_missing_file_in_a_store_is_an_error() {
    let held = Location::from(in_memory(&data().join("parquet")));
    let mut vi: VertexInfo = held.read_info("person.vertex.yml").unwrap();
    vi.prefix = "nothing/".into();
    let far = VertexReader::open(vi, held.clone())
        .err()
        .unwrap()
        .to_string();
    assert!(far.contains("nothing/vertex_count"), "{far}");
    assert!(held.read_count("nothing/here").is_err());
    let ei: EdgeInfo = held.read_info("person_knows_person.edge.yml").unwrap();
    let t = AdjListType::OrderedBySource;
    let far = EdgeReader::open(ei, held, &t).unwrap();
    let error = far.read_offset(&t, 99).err().unwrap();
    assert!(
        matches!(error, graphar::GraphArError::ChunkOutOfRange(99, _)),
        "{error}"
    );
}
