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

//! What an info file leaves out gets what GraphAr C++ gives it, and labels a vertex type
//! does not declare are left out when written, as C++ does.

use std::{path::PathBuf, sync::Arc};

use arrow_array::{ArrayRef, RecordBatch, StringArray, cast::AsArray};

use crate::{
    AdjListType, DataType, EdgeInfo, FileType, GraphArError, GraphInfo, LABEL_COL, Property,
    PropertyGroup, VertexInfo, VertexReader, metadata::yaml::from_str, write_vertex_table,
};

const EDGE: &str = "src_type: person
edge_type: knows
dst_type: city
chunk_size: 1024
src_chunk_size: 100
dst_chunk_size: 100
adj_lists:
  - ordered: true
    aligned_by: src
    file_type: parquet
";

#[test]
fn a_vertex_type_without_a_prefix_gets_the_one_of_cpp() {
    let vertex: VertexInfo = from_str("type: person\nchunk_size: 100\n").unwrap();
    assert_eq!(vertex.prefix, "person/");
    let empty: VertexInfo = from_str("type: person\nchunk_size: 100\nprefix: ''\n").unwrap();
    assert_eq!(empty.prefix, "person/");
    let given: VertexInfo = from_str("type: person\nchunk_size: 100\nprefix: v/p/\n").unwrap();
    assert_eq!(given.prefix, "v/p/");
}

#[test]
fn an_edge_type_without_a_prefix_gets_the_one_of_cpp() {
    let edge: EdgeInfo = from_str(EDGE).unwrap();
    assert_eq!(edge.prefix, "person_knows_city/");
    let t = AdjListType::OrderedBySource;
    let path = edge.adj_list_chunk_path(&t, 0, 0).unwrap();
    assert_eq!(
        path,
        PathBuf::from("person_knows_city/ordered_by_source/adj_list/part0/chunk0")
    );
}

#[test]
fn a_graph_without_a_name_is_called_graph() {
    let graph: GraphInfo = from_str("vertices: []\nedges: []\n").unwrap();
    assert_eq!(graph.name, "graph");
}

/// C++ takes a missing chunk size as 0, which no check lets through; here it is an error
/// when the file is loaded, the step #1063 lets an SDK choose.
#[test]
fn a_chunk_size_must_be_given() {
    let vertex = from_str::<VertexInfo>("type: person\nprefix: p/\n");
    assert!(matches!(vertex, Err(GraphArError::MissingField(ref f)) if f == "chunk_size"));
    let edge = from_str::<EdgeInfo>(&EDGE.replace("chunk_size: 1024\n", ""));
    assert!(matches!(edge, Err(GraphArError::MissingField(ref f)) if f == "chunk_size"));
}

/// An adjacency list with a prefix of its own has its files there, as in C++.
#[test]
fn the_prefix_of_an_adjacency_list_is_used() {
    let text = format!("{EDGE}    prefix: by_source/\nprefix: e/\n");
    let mut edge: EdgeInfo = from_str(&text).unwrap();
    let group = PropertyGroup::new(
        vec![Property::new("since", DataType::Int64)],
        FileType::Parquet,
    );
    edge.property_groups.push(group.clone());
    let t = AdjListType::OrderedBySource;
    let at = |p: PathBuf| p.to_str().unwrap().to_string();
    assert_eq!(
        at(edge.adj_list_chunk_path(&t, 1, 2).unwrap()),
        "e/by_source/adj_list/part1/chunk2"
    );
    assert_eq!(
        at(edge.offset_chunk_path(&t, 1).unwrap()),
        "e/by_source/offset/chunk1"
    );
    assert_eq!(at(edge.vertex_count_path(&t)), "e/by_source/vertex_count");
    assert_eq!(at(edge.edge_count_path(&t, 3)), "e/by_source/edge_count3");
    assert_eq!(
        at(edge.property_chunk_path(&t, &group, 0, 1)),
        "e/by_source/since/part0/chunk1"
    );
}

#[test]
fn labels_the_vertex_type_does_not_declare_are_left_out() {
    let dir = tempfile::tempdir().unwrap();
    let group = PropertyGroup::new(
        vec![Property::new("name", DataType::String)],
        FileType::Parquet,
    );
    let vertex = VertexInfo::new("person", 4)
        .with_labels(["admin"])
        .with_property_group(group);
    let labels = vec![Some("admin;boss"), Some("boss"), None];
    let table = RecordBatch::try_from_iter([
        (
            "name",
            Arc::new(StringArray::from(vec!["a", "b", "c"])) as ArrayRef,
        ),
        (LABEL_COL, Arc::new(StringArray::from(labels)) as ArrayRef),
    ])
    .unwrap();
    write_vertex_table(&vertex, dir.path(), &table).unwrap();
    let reader = VertexReader::open(vertex, dir.path()).unwrap();
    let read = reader.read_labels().unwrap();
    let admin: Vec<bool> = read[0]
        .column(0)
        .as_boolean()
        .iter()
        .map(|v| v.unwrap())
        .collect();
    assert_eq!(admin, [true, false, false]);
    assert_eq!(read[0].num_columns(), 1);
    assert_eq!(reader.labels_of(0).unwrap(), ["admin"]);
}
