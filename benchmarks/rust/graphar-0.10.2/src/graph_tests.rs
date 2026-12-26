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

//! A graph opened by its graph file, label filters, versions with types of their own, and
//! the parts of the API that tell where files are and how many there are.

use std::sync::Arc;

use arrow_array::{ArrayRef, Int64Array, RecordBatch, StringArray, cast::AsArray};
use object_store::memory::InMemory;

use crate::{
    AdjListInfo, AdjListType, Cardinality, DST_INDEX_COL, DataType, Edge, EdgeInfo, FileType,
    Graph, GraphInfo, InfoVersion, LABEL_COL, Location, Property, PropertyGroup, PropertyValue,
    SRC_INDEX_COL, Vertex, VertexInfo, VertexReader, VertexWriter, check_edge_info,
    check_vertex_info, label, metadata::yaml::from_str, property, storage::ChunkStore,
    validate_graph_dir,
};

const T: AdjListType = AdjListType::OrderedBySource;

fn memory() -> Location {
    Location::from(ChunkStore::new(Arc::new(InMemory::new()), "g"))
}

fn person() -> VertexInfo {
    VertexInfo::new("person", 4)
        .with_labels(["admin", "guest", "staff"])
        .with_property_group(PropertyGroup::new(
            vec![
                Property::new("id", DataType::Int64).primary(),
                Property::new("name", DataType::String),
            ],
            FileType::Parquet,
        ))
}

fn knows() -> EdgeInfo {
    EdgeInfo::new("person", "knows", "person", 2, 4, 4, true)
        .with_adj_list(AdjListInfo::new(&T, FileType::Parquet))
        .with_property_group(PropertyGroup::new(
            vec![Property::new("since", DataType::Int64)],
            FileType::Parquet,
        ))
}

fn people() -> RecordBatch {
    let labels = [
        "admin",
        "guest",
        "admin;guest",
        "",
        "staff",
        "staff;guest",
        "",
        "",
        "admin",
    ];
    RecordBatch::try_from_iter([
        (
            "id",
            Arc::new(Int64Array::from_iter_values(0..9)) as ArrayRef,
        ),
        (
            "name",
            Arc::new(StringArray::from_iter_values(
                (0..9).map(|i| format!("p{i}")),
            )) as _,
        ),
        (
            LABEL_COL,
            Arc::new(StringArray::from(labels.to_vec())) as ArrayRef,
        ),
    ])
    .unwrap()
}

const ENDS: [(i64, i64); 7] = [(0, 1), (0, 2), (0, 3), (1, 0), (5, 0), (8, 8), (8, 1)];

fn friends() -> RecordBatch {
    let ids = |f: fn(&(i64, i64)) -> i64| -> ArrayRef {
        Arc::new(Int64Array::from_iter_values(ENDS.iter().map(f)))
    };
    RecordBatch::try_from_iter([
        (SRC_INDEX_COL, ids(|e| e.0)),
        (DST_INDEX_COL, ids(|e| e.1)),
        (
            "since",
            Arc::new(Int64Array::from_iter_values(0..7)) as ArrayRef,
        ),
    ])
    .unwrap()
}

/// The graph of this file, written to `place` through [`Graph`].
fn written(place: Location) -> Graph {
    let graph = Graph::new("social", place)
        .with_vertex_type(person())
        .unwrap()
        .with_edge_type(knows())
        .unwrap()
        .with_extra_info("made by", "a test");
    graph.save().unwrap();
    graph
        .vertex_writer("person")
        .unwrap()
        .write_table(&people())
        .unwrap();
    let edges = graph.edge_writer("person", "knows", "person", &T).unwrap();
    edges.write_table(&friends(), 9).unwrap();
    graph
}

// --------------------------------------------------------------------------- the graph

#[test]
fn a_graph_is_opened_by_its_file_in_a_folder_or_a_store() {
    let dir = tempfile::tempdir().unwrap();
    written(Location::folder(dir.path()));
    assert!(validate_graph_dir(dir.path().join("social.graph.yml")).is_empty());
    let place = memory();
    written(place.clone());
    let path = dir.path().join("social.graph.yml");
    let url = format!("file://{}", path.display());
    for graph in [
        Graph::open(&path).unwrap(),
        Graph::open(url).unwrap(),
        Graph::open_at(place, "social.graph.yml").unwrap(),
    ] {
        assert_eq!(graph.name(), "social");
        assert_eq!(graph.info().extra("made by"), Some("a test"));
        assert_eq!(graph.vertex_infos().count(), 1);
        assert_eq!(graph.edge_infos().count(), 1);
        assert_eq!(graph.vertex_info("person").unwrap().chunk_size, 4);
        assert!(graph.vertex_info("city").is_none());
        assert!(graph.edge_info("person", "knows", "person").is_some());
        assert!(graph.edge_info("person", "likes", "person").is_none());
        let people = graph.vertices("person").unwrap();
        assert_eq!(people.vertex_count(), 9);
        let friends = graph.edges("person", "knows", "person", &T).unwrap();
        assert_eq!(friends.neighbors(&T, 0).unwrap(), [1, 2, 3]);
        assert!(graph.vertices("city").is_err());
        assert!(graph.edges("person", "likes", "person", &T).is_err());
    }
}

#[test]
fn the_prefix_of_a_graph_says_where_its_data_is() {
    let place = memory();
    for (rel, info) in [
        ("a/person.vertex.yml", person()),
        ("a/b/c/person.vertex.yml", person()),
    ] {
        place.write_info(rel, &info).unwrap();
    }
    let data = place.join("a/data").unwrap();
    VertexWriter::new(person(), data)
        .write_table(&people())
        .unwrap();
    let info = GraphInfo::new("g", "data/").with_vertex("person.vertex.yml");
    place.write_info("a/g.graph.yml", &info).unwrap();
    let graph = Graph::open_at(place.join("a").unwrap(), "g.graph.yml").unwrap();
    assert_eq!(graph.vertices("person").unwrap().vertex_count(), 9);
    // a prefix can also be a place of its own
    let dir = tempfile::tempdir().unwrap();
    VertexWriter::new(person(), dir.path())
        .write_table(&people())
        .unwrap();
    for prefix in [
        dir.path().display().to_string(),
        format!("file://{}", dir.path().display()),
    ] {
        let info = GraphInfo::new("g", prefix).with_vertex("person.vertex.yml");
        place.write_info("a/h.graph.yml", &info).unwrap();
        let graph = Graph::open_at(place.join("a").unwrap(), "h.graph.yml").unwrap();
        assert_eq!(graph.vertices("person").unwrap().vertex_count(), 9);
    }
}

#[test]
fn a_graph_changes_its_types() {
    let graph = Graph::new("g", memory())
        .with_vertex_type(person())
        .unwrap();
    assert!(
        graph.clone().with_vertex_type(person()).is_err(),
        "person is there"
    );
    let graph = graph.with_edge_type(knows()).unwrap();
    assert!(graph.clone().with_edge_type(knows()).is_err());
    assert_eq!(graph.vertex_index("person"), Some(0));
    assert_eq!(graph.edge_index("person", "knows", "person"), Some(0));
    let less = graph
        .clone()
        .without_edge_type("person", "knows", "person")
        .unwrap();
    assert_eq!(less.edge_infos().count(), 0);
    assert!(
        less.clone()
            .without_edge_type("person", "knows", "person")
            .is_err()
    );
    let none = less.without_vertex_type("person").unwrap();
    assert_eq!(none.vertex_infos().count(), 0);
    assert!(none.without_vertex_type("person").is_err());
}

#[test]
fn a_graph_with_a_fault_is_not_saved() {
    let mut bad = person();
    bad.chunk_size = 0;
    let place = memory();
    let graph = Graph::new("g", place.clone())
        .with_vertex_type(bad)
        .unwrap();
    assert!(!graph.check().is_empty());
    let e = graph.save().unwrap_err().to_string();
    assert!(e.contains("chunk_size"), "{e}");
    assert!(place.files("").unwrap().is_empty());
}

#[test]
fn the_builders_come_from_the_graph() {
    let graph = written(memory());
    let mut v = graph.vertices_builder("person").unwrap();
    v.add_vertex(Vertex::new().add_property("id", PropertyValue::Int64(5)));
    v.dump().unwrap();
    let mut e = graph
        .edges_builder("person", "knows", "person", &T, 1)
        .unwrap();
    e.add_edge(Edge::new(0, 0));
    e.dump().unwrap();
    assert_eq!(graph.vertices("person").unwrap().vertex_count(), 1);
    let edges = graph.edges("person", "knows", "person", &T).unwrap();
    assert_eq!(edges.neighbors(&T, 0).unwrap(), [0]);
}

#[test]
fn a_place_is_made_from_a_path_or_a_url() {
    let dir = tempfile::tempdir().unwrap();
    std::fs::write(dir.path().join("x"), "1").unwrap();
    let path = dir.path().display().to_string();
    for text in [path.clone(), format!("file://{path}")] {
        let place = Location::from_path_or_url(&text).unwrap();
        assert_eq!(place.read("x").unwrap(), "1");
        assert_eq!(place.join("./").unwrap().read("./x").unwrap(), "1");
    }
    assert!(Location::from_path_or_url("nothing://here/a").is_err());
}

// ------------------------------------------------------------------------------ labels

#[test]
fn labels_are_searched_with_and_or_and_not() {
    let graph = written(memory());
    let people = graph.vertices("person").unwrap();
    let find = |e| people.vertices_where_labels(&e).unwrap();
    assert_eq!(find(label("admin").or(label("staff"))), [0, 2, 4, 5, 8]);
    assert_eq!(find(label("guest").and(!label("admin"))), [1, 5]);
    let none = !(label("admin").or(label("guest")).or(label("staff")));
    assert_eq!(find(none.clone()), [3, 6, 7]);
    assert_eq!(find(label("admin").and(label("guest"))), [2]);
    let e = people.vertices_where_labels(&label("boss")).unwrap_err();
    assert!(e.to_string().contains("boss"), "{e}");
    let walked = people.vertices().filter_labels(&none).unwrap();
    assert_eq!(walked.ids().collect::<Vec<_>>(), [3, 6, 7]);
    let both = walked.filter(&property("name").eq("p6")).unwrap();
    assert_eq!(both.ids().collect::<Vec<_>>(), [6]);
}

// --------------------------------------------------------------- chunks, files and numbers

#[test]
fn a_vertex_chunk_is_read_alone() {
    let graph = written(memory());
    let people = graph.vertices("person").unwrap();
    let labels = people.read_label_chunk(1).unwrap();
    assert_eq!(labels[0].num_rows(), 4);
    let old = people
        .select_chunk(1, &["name"], Some(&property("id").gt(5)))
        .unwrap();
    assert_eq!(
        old.column(1)
            .as_string::<i32>()
            .iter()
            .flatten()
            .collect::<Vec<_>>(),
        ["p6", "p7"]
    );
    assert!(people.select_chunk(3, &["name"], None).is_err());
    let group = &people.vertex_info().property_groups[0];
    let rows = people.read_group_rows(group, 3..9).unwrap();
    let ids: Vec<i64> = rows
        .iter()
        .flat_map(|b| {
            let ids = b.column_by_name("id").unwrap();
            ids.as_primitive::<arrow_array::types::Int64Type>()
                .values()
                .to_vec()
        })
        .collect();
    assert_eq!(ids, [3, 4, 5, 6, 7, 8]);
    assert!(people.read_group_rows(group, 3..10).is_err());
}

#[test]
fn the_files_of_a_type_and_their_numbers() {
    let place = memory();
    let graph = written(place.clone());
    let people = graph.vertices("person").unwrap();
    let group = &people.vertex_info().property_groups[0];
    let files = people.chunk_files(group).unwrap();
    assert_eq!(files.len(), 3);
    assert_eq!(files[2], "vertex/person/id_name/chunk2");
    assert_eq!(people.chunk_file_of(group, 8).unwrap(), files[2]);
    assert!(people.chunk_file_of(group, 9).is_err());

    let edges = graph.edges("person", "knows", "person", &T).unwrap();
    let list = "edge/person_knows_person/ordered_by_source";
    assert_eq!(edges.vertex_chunk_count(&T), 3);
    assert_eq!(edges.edge_count(&T, 0).unwrap(), Some(4));
    assert_eq!(edges.edge_chunk_count(&T, 0).unwrap(), 2);
    let names = edges.adj_list_files(&T, 0).unwrap();
    assert_eq!(
        names,
        [
            format!("{list}/adj_list/part0/chunk0"),
            format!("{list}/adj_list/part0/chunk1")
        ]
    );
    let since = &edges.edge_info().property_groups[0];
    assert_eq!(
        edges.property_files(&T, since, 2).unwrap(),
        [format!("{list}/since/part2/chunk0")]
    );
    assert_eq!(
        edges.offset_file(&T, 1).unwrap(),
        format!("{list}/offset/chunk1")
    );
    // the file with the first edge of a vertex
    assert_eq!(
        edges.adj_list_file_of(&T, 1).unwrap(),
        Some(format!("{list}/adj_list/part0/chunk1"))
    );
    assert_eq!(edges.adj_list_file_of(&T, 2).unwrap(), None);
    for name in names {
        assert!(!place.read(name).unwrap().is_empty());
    }
    // edge chunks numbered over the whole list
    let chunks = edges.edge_chunk_numbers(&T).unwrap();
    assert_eq!(chunks.len(), 4);
    let pairs = [(0, 0), (0, 1), (1, 0), (2, 0)];
    for (n, (vc, ec)) in pairs.into_iter().enumerate() {
        assert_eq!(chunks.number(vc, ec), Some(n as u64));
        assert_eq!(chunks.place(n as u64), Some((vc, ec)));
    }
    assert_eq!(
        (chunks.number(0, 2), chunks.number(3, 0), chunks.place(4)),
        (None, None, None)
    );
}

/// The error for a chunk that is not there says how many there are.
#[test]
fn a_chunk_that_does_not_exist_is_told_with_their_number() {
    let dir = tempfile::tempdir().unwrap();
    let graph = written(Location::folder(dir.path()));
    let people = graph.vertices("person").unwrap();
    let e = people.select_chunk(3, &["name"], None).unwrap_err();
    assert_eq!(e.to_string(), "Chunk 3 does not exist: there are 3 chunks");
    let group = &people.vertex_info().property_groups[0];
    let e = people.read_property_group_chunk(group, 7).unwrap_err();
    assert_eq!(e.to_string(), "Chunk 7 does not exist: there are 3 chunks");
    // the second of the two edge chunks of vertex chunk 0
    let gone = "edge/person_knows_person/ordered_by_source/adj_list/part0/chunk1";
    std::fs::remove_file(dir.path().join(gone)).unwrap();
    let edges = graph.edges("person", "knows", "person", &T).unwrap();
    for e in [
        edges.read_adj_list_rows(&T, 0, 0, 4, None).unwrap_err(),
        edges.neighbors_of(&T, &[0, 1]).unwrap_err(),
    ] {
        assert_eq!(e.to_string(), "Chunk 1 does not exist: there are 2 chunks");
    }
}

#[test]
fn ready_files_are_put_in_place() {
    let from = memory();
    let ready = written(from.clone());
    let to = memory();
    let graph = Graph::new("g", to.clone())
        .with_vertex_type(person())
        .unwrap();
    let graph = graph.with_edge_type(knows()).unwrap();
    let people = graph.vertex_writer("person").unwrap();
    let group = &person().property_groups[0];
    let files = ready
        .vertices("person")
        .unwrap()
        .chunk_files(group)
        .unwrap();
    for (chunk, file) in files.iter().enumerate() {
        people.put_chunk(&from, file, group, chunk as u64).unwrap();
    }
    let edges = ready.edges("person", "knows", "person", &T).unwrap();
    let writer = graph.edge_writer("person", "knows", "person", &T).unwrap();
    let file = &edges.adj_list_files(&T, 0).unwrap()[1];
    writer.put_adj_list_chunk(&from, file, 0, 1).unwrap();
    writer
        .put_offset_chunk(&from, &edges.offset_file(&T, 0).unwrap(), 0)
        .unwrap();
    let since = &knows().property_groups[0];
    let file = &edges.property_files(&T, since, 0).unwrap()[0];
    writer.put_property_chunk(&from, file, since, 0, 0).unwrap();
    let there = to.files("").unwrap();
    assert_eq!(there.len(), 6);
    for name in there {
        assert_eq!(to.read(&name).unwrap(), from.read(&name).unwrap(), "{name}");
    }
    let other = PropertyGroup::new(vec![Property::new("x", DataType::Bool)], FileType::Parquet);
    assert!(people.put_chunk(&from, &files[0], &other, 0).is_err());
}

// ------------------------------------------------------------------------- the info files

#[test]
fn an_info_tells_of_its_properties() {
    let v = person();
    let id = v.property("id").unwrap();
    assert!(id.is_primary && !id.is_nullable);
    assert!(v.property("age").is_none());
    assert_eq!(
        v.group_path(&v.property_groups[0]).to_str(),
        Some("vertex/person/id_name")
    );
    let group = v.property_groups[0].clone();
    let less = v.clone().without_property_group(&group).unwrap();
    assert!(less.property_groups.is_empty());
    assert!(less.without_property_group(&group).is_err());
    let e = knows();
    assert_eq!(e.property("since").unwrap().data_type, DataType::Int64);
    let at = "edge/person_knows_person/ordered_by_source";
    assert_eq!(
        e.adj_list_path(&T).to_str().unwrap(),
        format!("{at}/adj_list")
    );
    assert_eq!(e.offset_path(&T).to_str().unwrap(), format!("{at}/offset"));
    let since = e.property_groups[0].clone();
    assert_eq!(
        e.group_path(&T, &since).to_str().unwrap(),
        format!("{at}/since")
    );
    assert_eq!(
        (e.vertex_chunk_size(&T), e.vertex_chunk_count(&T, 9)),
        (4, 3)
    );
    assert!(e.clone().without_adj_list(&T).unwrap().adj_lists.is_empty());
    assert!(
        e.clone()
            .without_property_group(&since)
            .unwrap()
            .property_groups
            .is_empty()
    );
    assert!(e.without_adj_list(&AdjListType::OrderedByDest).is_err());
    let text = v.to_yaml().unwrap();
    assert_eq!(
        VertexInfo::from_yaml(&text).unwrap().to_yaml().unwrap(),
        text
    );
    let text = knows().to_yaml().unwrap();
    assert_eq!(EdgeInfo::from_yaml(&text).unwrap().to_yaml().unwrap(), text);
}

/// As C++ reads it.
#[test]
fn a_primary_property_is_never_nullable() {
    let read = |text: &str| from_str::<Property>(text).unwrap();
    let base = "name: id\ndata_type: int64\nis_primary: ";
    assert!(!read(&format!("{base}true\n")).is_nullable);
    assert!(read(&format!("{base}false\n")).is_nullable);
    assert!(!read(&format!("{base}true\nis_nullable: true\n")).is_nullable);
    for p in [
        read(&format!("{base}true\n")),
        read(&format!("{base}false\n")),
    ] {
        let text = crate::metadata::to_yaml(&p).unwrap();
        assert_eq!(from_str::<Property>(&text).unwrap(), p);
    }
}

#[test]
fn the_checks_of_the_info_alone() {
    assert!(check_vertex_info(&person()).is_empty());
    assert!(check_edge_info(&knows()).is_empty());
    let list = DataType::List(Box::new(DataType::Int64));
    let csv = PropertyGroup::new(vec![Property::new("l", list)], FileType::Csv);
    let found = check_vertex_info(&person().with_property_group(csv));
    assert!(
        found.iter().any(|i| i.to_string().contains("CSV")),
        "{found:?}"
    );
    let twice = knows().with_adj_list(AdjListInfo::new(&T, FileType::Parquet));
    let found = check_edge_info(&twice);
    assert!(
        found
            .iter()
            .any(|i| i.to_string().contains("ordered_by_source")),
        "{found:?}"
    );
    // GraphAr C++ takes no edge property with many values
    let many = Property::new("tags", DataType::String).with_cardinality(Cardinality::List);
    let many = knows().with_property_group(PropertyGroup::new(vec![many], FileType::Parquet));
    let found = check_edge_info(&many);
    assert!(
        found.iter().any(|i| i.severity == crate::Severity::Warning),
        "{found:?}"
    );
}

#[test]
fn a_version_can_name_types_of_its_own() {
    let v = InfoVersion::parse("gar/v1 (t1, t2)").unwrap();
    assert_eq!(
        (v.version(), v.user_types()),
        (1, &["t1".to_string(), "t2".to_string()][..])
    );
    assert_eq!(v.to_string(), "gar/v1 (t1,t2)");
    assert!(v.has_type("t2") && v.has_type("int64") && !v.has_type("t3"));
    assert_eq!(InfoVersion::default().to_string(), "gar/v1");
    for bad in ["gar/v2", "v1", "gar/v", ""] {
        assert!(InfoVersion::parse(bad).is_err(), "{bad}");
    }
    let text = |version: &str, ty: &str| {
        format!(
            "type: p\nchunk_size: 4\nproperty_groups:\n  - file_type: parquet\n    properties:\n      \
             - name: x\n        data_type: {ty}\n        is_primary: false\nversion: {version}\n"
        )
    };
    let own: VertexInfo = from_str(&text("gar/v1 (t1,t2)", "t2")).unwrap();
    assert_eq!(
        own.property("x").unwrap().data_type,
        DataType::UserDefined("t2".into())
    );
    assert!(
        check_vertex_info(&own).is_empty(),
        "{:?}",
        check_vertex_info(&own)
    );
    assert_eq!(
        from_str::<VertexInfo>(&own.to_yaml().unwrap())
            .unwrap()
            .property("x"),
        own.property("x")
    );
    let e = from_str::<VertexInfo>(&text("gar/v1", "t2"))
        .unwrap_err()
        .to_string();
    assert!(e.contains("t2"), "a type no one declared: {e}");
    // its column is kept as it is
    let dir = tempfile::tempdir().unwrap();
    let blob = arrow_array::BinaryArray::from_iter_values([b"ab", b"cd"]);
    let table = RecordBatch::try_from_iter([("x", Arc::new(blob) as ArrayRef)]).unwrap();
    VertexWriter::new(own.clone(), dir.path())
        .write_table(&table)
        .unwrap();
    let read = VertexReader::open(own, dir.path())
        .unwrap()
        .read_merged()
        .unwrap();
    assert_eq!(read.column_by_name("x").unwrap(), table.column(0));
}

#[test]
fn a_graph_with_a_file_of_another_version_is_not_opened() {
    let dir = tempfile::tempdir().unwrap();
    written(Location::folder(dir.path()));
    let graph = dir.path().join("social.graph.yml");
    for file in [
        "social.graph.yml",
        "person.vertex.yml",
        "person_knows_person.edge.yml",
    ] {
        let path = dir.path().join(file);
        let right = std::fs::read_to_string(&path).unwrap();
        std::fs::write(&path, right.replace("gar/v1", "gar/v2")).unwrap();
        let e = Graph::open(&graph).err().map(|e| e.to_string());
        assert!(
            e.as_ref().is_some_and(|e| e.contains("gar/v2")),
            "{file}: {e:?}"
        );
        let issues = validate_graph_dir(&graph);
        let named = issues.iter().any(|i| i.to_string().contains("gar/v2"));
        assert!(named, "{file}: {issues:?}");
        std::fs::write(&path, right).unwrap();
    }
    assert!(Graph::open(&graph).is_ok());
}

/// A second info file of a type that is there already would never be used.
#[test]
fn a_type_that_is_there_twice_is_an_error() {
    let dir = tempfile::tempdir().unwrap();
    written(Location::folder(dir.path()));
    let path = dir.path().join("social.graph.yml");
    let right = GraphInfo::load(&path).unwrap();
    for (file, name) in [
        ("person.vertex.yml", "`person`"),
        ("person_knows_person.edge.yml", "`person_knows_person`"),
    ] {
        let again = format!("again.{file}");
        std::fs::copy(dir.path().join(file), dir.path().join(&again)).unwrap();
        let twice = match file.contains(".vertex.") {
            true => right.clone().with_vertex(again),
            false => right.clone().with_edge(again),
        };
        twice.save(&path).unwrap();
        let is_named = |issues: Vec<crate::ValidationIssue>| {
            let error = |i: &&crate::ValidationIssue| i.severity == crate::Severity::Error;
            let errors: Vec<_> = issues.iter().filter(error).map(|i| i.to_string()).collect();
            let named = errors.iter().any(|e| e.contains(name));
            assert!(named && errors.len() == 1, "{file}: {errors:?}");
        };
        is_named(validate_graph_dir(&path));
        let graph = Graph::open(&path).unwrap();
        is_named(graph.check());
        assert!(graph.save().is_err(), "{file}");
    }
}
