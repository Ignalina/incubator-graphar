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

//! What the info files hold beside the plain schema: `labels`, `cardinality` and
//! `extra_info`, in the form the GraphAr C++ library reads and writes.

use arrow_schema::DataType as ArrowDataType;

use crate::{
    metadata::{EdgeInfo, GraphInfo, Property, PropertyGroup, VertexInfo},
    types::{Cardinality, DataType, FileType},
};

/// Load `text`, save it and load that again: the saved text and the second load.
fn saved(text: &str) -> (String, GraphInfo) {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("g.graph.yml");
    std::fs::write(&path, text).unwrap();
    GraphInfo::load(&path).unwrap().save(&path).unwrap();
    let out = std::fs::read_to_string(&path).unwrap();
    (out, GraphInfo::load(&path).unwrap())
}

#[test]
fn graph_labels_and_extra_info_survive_a_save() {
    // the form `GraphInfo::Dump` of C++ writes
    let text = "name: g\nvertices:\n  - person.vertex.yml\nlabels:\n  - a\n  - b\n\
                version: gar/v1\nextra_info:\n  - key: category\n    value: test graph\n  \
                - key: build\n    value: 42\n";
    let (out, g) = saved(text);
    assert_eq!(g.labels, ["a", "b"]);
    assert_eq!(g.extra("category"), Some("test graph"));
    assert_eq!(g.extra("build"), Some("42"), "a value is text, as in C++");
    assert_eq!(g.extra("none"), None);
    assert!(
        out.contains("labels:\n  - a\n  - b\n"),
        "a list as C++ writes it:\n{out}"
    );
    assert!(
        out.contains("extra_info:\n  - key: category\n    value: test graph\n"),
        "{out}"
    );
}

#[test]
fn info_files_without_the_new_fields_stay_as_they_were() {
    let (out, g) = saved("name: g\nvertices:\n  - person.vertex.yml\nversion: gar/v1\n");
    assert!(g.labels.is_empty() && g.extra_info.is_empty());
    assert!(
        !out.contains("labels") && !out.contains("extra_info"),
        "{out}"
    );
    let v = VertexInfo::new("person", 10).with_property_group(PropertyGroup::new(
        vec![Property::new("id", DataType::Int64).primary()],
        FileType::Parquet,
    ));
    let out = crate::metadata::to_yaml(&v).unwrap();
    assert!(
        !out.contains("labels") && !out.contains("cardinality"),
        "{out}"
    );
}

#[test]
fn extra_info_values_of_every_shape_survive_a_save() {
    // The C++ reader takes a quoted text as it stands, with no escapes, so a text with
    // lines is a block and one with quotes or backslashes is in single quotes.
    let values = [
        ("lines", "a:\n  min: '0'\n\n  max: '9'"),
        ("lines_end", "one\ntwo\n"),
        ("json", r#"{"a": [1, "b"]}"#),
        ("path", r"C:\data"),
        ("apostrophe", "it's"),
        ("both_quotes", "it's \"so\""),
        ("space_first", "  a\n b"),
        ("blank_last", "a\n\n"),
        ("crlf", "a\r\nb"),
        ("tab", "a\tb"),
        ("empty", ""),
        ("number", "1.10"),
        ("bool", "true"),
        ("null", "null"),
        ("comment", "a # b"),
        ("dash", "- a"),
        ("colon", "a: b"),
        ("pipe", "| x"),
        ("swedish", "räksmörgås"),
    ];
    let mut g = GraphInfo::new("g", "");
    for (k, v) in values {
        g = g.with_extra_info(k, v);
    }
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("g.graph.yml");
    g.save(&path).unwrap();
    let out = std::fs::read_to_string(&path).unwrap();
    let back = GraphInfo::load(&path).unwrap_or_else(|e| panic!("{e}:\n{out}"));
    for (k, v) in values {
        assert_eq!(back.extra(k), Some(v), "{k}:\n{out}");
    }
    assert!(
        out.contains("value: |-\n      a:\n        min: '0'\n"),
        "{out}"
    );
    assert!(out.contains("value: |\n      one\n      two\n"), "{out}");
    assert!(out.contains(r#"value: '{"a": [1, "b"]}'"#), "{out}");
    assert!(out.contains(r"value: C:\data"), "{out}");
    // the C++ reader rejects a quote in a plain text
    assert!(out.contains("value: \"it's\"\n"), "{out}");
    assert!(out.contains("value: |-\n      it's \"so\"\n"), "{out}");
    assert!(
        !out.contains(r#"value: """#),
        "nor an empty quoted text:\n{out}"
    );
}

#[test]
fn vertex_labels_and_cardinality_survive_a_save() {
    let text = "type: person\nchunk_size: 1024\nprefix: vertex/person/\nlabels:\n  - student\n  \
                - teacher\nproperty_groups:\n  - file_type: parquet\n    properties:\n      \
                - name: emails\n        data_type: string\n        is_primary: false\n        \
                cardinality: list\n      - name: tags\n        data_type: int32\n        \
                is_primary: false\n        cardinality: set\n      - name: age\n        \
                data_type: int64\n        is_primary: false\n        cardinality: single\n\
                version: gar/v1\n";
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("person.vertex.yml");
    std::fs::write(&path, text).unwrap();
    VertexInfo::load(&path).unwrap().save(&path).unwrap();
    let out = std::fs::read_to_string(&path).unwrap();
    let v = VertexInfo::load(&path).unwrap();
    assert_eq!(v.labels, ["student", "teacher"]);
    let p = &v.property_groups[0].properties;
    let cardinality: Vec<_> = p.iter().map(|p| p.cardinality).collect();
    let want = [Cardinality::List, Cardinality::Set, Cardinality::Single];
    assert_eq!(cardinality, want);
    assert!(out.contains("cardinality: list") && out.contains("cardinality: set"));
    assert!(
        !out.contains("single"),
        "the default is not written:\n{out}"
    );

    let bad = text.replace("cardinality: set", "cardinality: bag");
    std::fs::write(&path, bad).unwrap();
    assert!(VertexInfo::load(&path).is_err(), "no such cardinality");
}

#[test]
fn a_property_with_many_values_is_a_list_column() {
    let emails = Property::new("emails", DataType::String).with_cardinality(Cardinality::List);
    assert_eq!(
        emails.value_type(),
        DataType::List(Box::new(DataType::String))
    );
    let tags = Property::new("tags", DataType::Int32).with_cardinality(Cardinality::Set);
    let age = Property::new("age", DataType::Int64);
    assert_eq!(age.value_type(), DataType::Int64);
    let schema = PropertyGroup::new(vec![emails, tags, age], FileType::Parquet).arrow_schema();
    let is_list = |i: usize| matches!(schema.field(i).data_type(), ArrowDataType::List(_));
    assert!(is_list(0) && is_list(1) && !is_list(2), "{schema}");
}

#[test]
fn a_chunk_size_of_zero_is_an_error_at_load() {
    let person = VertexInfo::new("person", 4).to_yaml().unwrap();
    assert!(VertexInfo::from_yaml(&person).is_ok());
    let zero = person.replace("chunk_size: 4", "chunk_size: 0");
    let e = VertexInfo::from_yaml(&zero).unwrap_err().to_string();
    assert!(e.contains("`chunk_size`"), "{e}");
    let knows = EdgeInfo::new("person", "knows", "person", 2, 3, 4, true);
    let knows = knows.to_yaml().unwrap();
    assert!(EdgeInfo::from_yaml(&knows).is_ok());
    for (name, size) in [
        ("chunk_size", 2),
        ("src_chunk_size", 3),
        ("dst_chunk_size", 4),
    ] {
        let zero = knows.replace(&format!("{name}: {size}"), &format!("{name}: 0"));
        let e = EdgeInfo::from_yaml(&zero).unwrap_err().to_string();
        assert!(e.contains(&format!("`{name}`")), "{e}");
    }
}

/// The version says how the files are laid out: one that this crate does not know is an error.
#[test]
fn an_unknown_version_is_an_error_at_load() {
    let person = VertexInfo::new("person", 4).to_yaml().unwrap();
    let knows = EdgeInfo::new("person", "knows", "person", 2, 4, 4, true);
    let knows = knows.to_yaml().unwrap();
    let graph = GraphInfo::new("g", "").to_yaml().unwrap();
    type Load = fn(&str) -> crate::Result<String>;
    let loads: [(&str, Load); 3] = [
        (&person, |text| Ok(VertexInfo::from_yaml(text)?.version)),
        (&knows, |text| Ok(EdgeInfo::from_yaml(text)?.version)),
        (&graph, |text| Ok(GraphInfo::from_yaml(text)?.version)),
    ];
    for (text, load) in loads {
        let version = |line: &str| load(&text.replace("version: gar/v1\n", line));
        assert_eq!(version("version: gar/v1\n").unwrap(), "gar/v1");
        let own = "gar/v1 (money,point)";
        assert_eq!(version(&format!("version: {own}\n")).unwrap(), own);
        assert_eq!(version("").unwrap(), "gar/v1", "none is this one");
        for wrong in ["gar/v2", "gar/v0", "v1", "gar/v1 (money"] {
            let e = version(&format!("version: {wrong}\n"));
            let e = e.unwrap_err().to_string();
            assert!(e.contains(wrong), "{e}");
        }
    }
}

/// Files and the validator need the whole library.
#[cfg(feature = "spec")]
mod files {
    use arrow_array::{Array, cast::AsArray};

    use super::*;
    use crate::{
        Edge, EdgeInfo, EdgeReader, EdgesBuilder, PropertyValue, Severity, ValidateOptions, Vertex,
        VertexReader, VerticesBuilder, metadata::AdjListInfo, types::AdjListType,
        validate::validate_vertex_info,
    };

    fn texts(a: &dyn Array) -> Vec<String> {
        let a = arrow::compute::cast(a, &ArrowDataType::Utf8).unwrap();
        let a = a.as_string::<i32>();
        (0..a.len()).map(|i| a.value(i).to_string()).collect()
    }

    fn text_list(items: &[&str]) -> PropertyValue {
        PropertyValue::List(
            items
                .iter()
                .map(|s| PropertyValue::String((*s).into()))
                .collect(),
        )
    }

    #[test]
    fn many_values_of_a_property_are_written_and_read() {
        let emails =
            || Property::new("emails", DataType::String).with_cardinality(Cardinality::List);
        for ft in [FileType::Parquet, FileType::Json] {
            let dir = tempfile::tempdir().unwrap();
            let group = PropertyGroup::new(vec![emails()], ft.clone());
            let vi = VertexInfo::new("person", 4).with_property_group(group.clone());
            let mut vb = VerticesBuilder::new(vi.clone(), dir.path());
            vb.add_vertex(Vertex::new().add_property("emails", text_list(&["a@x", "b@x"])));
            vb.add_vertex(Vertex::new().add_property("emails", text_list(&["c@x"])));
            vb.dump().unwrap();
            let b = VertexReader::open(vi, dir.path())
                .unwrap()
                .read_property("emails")
                .unwrap();
            let lists = b[0].column(0).as_list::<i32>();
            assert_eq!(texts(&lists.value(0)), ["a@x", "b@x"], "{ft:?}");
            assert_eq!(texts(&lists.value(1)), ["c@x"], "{ft:?}");

            let t = AdjListType::OrderedBySource;
            let ei = EdgeInfo::new("person", "knows", "person", 8, 4, 4, true)
                .with_adj_list(AdjListInfo {
                    ordered: true,
                    aligned_by: "src".into(),
                    file_type: ft.clone(),
                    prefix: None,
                })
                .with_property_group(group.clone());
            let mut eb = EdgesBuilder::new(ei.clone(), dir.path(), t.clone(), 2);
            eb.add_edge(Edge::new(0, 1).add_property("emails", text_list(&["d@x", "e@x"])));
            eb.dump().unwrap();
            let er = EdgeReader::open(ei, dir.path(), &t).unwrap();
            let b = er.read_property_group(&t, &group, 0).unwrap();
            let lists = b[0].column_by_name("emails").unwrap().clone();
            assert_eq!(texts(&lists.as_list::<i32>().value(0)), ["d@x", "e@x"]);
        }
    }

    #[test]
    fn many_values_in_csv_are_refused() {
        // C++: "list cardinality is not supported in csv file"
        let p = Property::new("emails", DataType::String).with_cardinality(Cardinality::List);
        let vi = VertexInfo::new("person", 4)
            .with_property_group(PropertyGroup::new(vec![p], FileType::Csv));
        let dir = tempfile::tempdir().unwrap();
        let issues = validate_vertex_info(&vi, dir.path(), &ValidateOptions::corpus());
        let error = |i: &crate::ValidationIssue| {
            i.severity == Severity::Error && i.message.contains("cardinality")
        };
        assert!(issues.iter().any(error), "{issues:?}");
    }

    /// `ldbc/parquet` upstream declares labels, and `emails` with `cardinality: list`.
    #[test]
    fn upstream_cardinality_is_read() {
        let Some(root) = crate::tests::upstream_testing_dir() else {
            return;
        };
        let base = root.join("ldbc/parquet");
        let organisation = VertexInfo::load(base.join("organisation.vertex.yml")).unwrap();
        assert_eq!(organisation.labels, ["university", "company", "public"]);
        let person = VertexInfo::load(base.join("person.vertex.yml")).unwrap();
        let group = person.find_property_group("emails").unwrap().clone();
        assert_eq!(group.properties[0].cardinality, Cardinality::List);
        let vr = VertexReader::open(person, &base).unwrap();
        let emails = vr.read_property("emails").unwrap();
        let rows: usize = emails.iter().map(|b| b.num_rows()).sum();
        assert_eq!(rows as u64, vr.vertex_count());
        let ty = emails[0].schema().field(0).data_type().clone();
        assert!(
            matches!(ty, ArrowDataType::List(_) | ArrowDataType::LargeList(_)),
            "{ty}"
        );
    }
}
