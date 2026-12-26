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

//! The conformance cases every GraphAr implementation runs (`conformance/` in the upstream
//! testing repository, see its README).

use std::path::{Path, PathBuf};

use serde_json::{Value, json};

use crate::{
    AdjListType, EdgeReader, GraphArError, GraphInfo, PropertyGroup, Result, Severity,
    ValidateOptions, validate_graph_info,
};

/// The operations of the cases that read data, and those that do not.
const OPERATIONS: [&str; 2] = ["load_graph_info", "degrees"];

fn cases(dir: &Path, found: &mut Vec<PathBuf>) {
    let mut entries: Vec<_> = std::fs::read_dir(dir)
        .unwrap()
        .map(|e| e.unwrap().path())
        .collect();
    entries.sort();
    if entries.iter().any(|p| p.ends_with("case.json")) {
        found.push(dir.to_path_buf());
        return;
    }
    for path in entries.iter().filter(|p| p.is_dir()) {
        cases(path, found);
    }
}

fn int64(n: u64) -> Value {
    json!({"type": "int64", "value": n.to_string()})
}

fn number(v: &Value) -> u64 {
    assert_eq!(v["type"], "int64");
    v["value"].as_str().unwrap().parse().unwrap()
}

fn groups(groups: &[PropertyGroup]) -> Value {
    let property = |p: &crate::Property| json!({"name": p.name, "data_type": p.data_type.name(), "is_primary": p.is_primary});
    let group = |g: &PropertyGroup| {
        let properties: Vec<_> = g.properties.iter().map(property).collect();
        json!({"file_type": g.file_type, "properties": properties})
    };
    groups.iter().map(group).collect()
}

fn run(dir: &Path, case: &Value) -> Result<Value> {
    let yml = dir.join(case["graph"].as_str().unwrap());
    let base = yml.parent().unwrap();
    let graph = GraphInfo::load(&yml)?;
    let vertices = graph.all_vertex_infos(base)?;
    let edges = graph.all_edge_infos(base)?;
    for v in &vertices {
        v.validate()?;
    }
    let issues = validate_graph_info(&graph, base, &ValidateOptions::corpus());
    let errors = issues.iter().filter(|i| i.severity == Severity::Error);
    assert_eq!(errors.count(), 0, "{}: {issues:?}", dir.display());
    if case["operation"] == "degrees" {
        let edge = &case["edge"];
        let is = |e: &&crate::EdgeInfo| {
            let names = [(&e.src_type, "src_type"), (&e.edge_type, "edge_type")];
            let dst = (&e.dst_type, "dst_type");
            names
                .into_iter()
                .chain([dst])
                .all(|(name, key)| edge[key] == **name)
        };
        let info = edges.iter().find(is).unwrap().clone();
        use AdjListType::*;
        let mut lists = [
            OrderedBySource,
            OrderedByDest,
            UnorderedBySource,
            UnorderedByDest,
        ]
        .into_iter();
        let t = lists.find(|t| case["adj_list"] == t.dir_name()).unwrap();
        let reader = EdgeReader::open(info, base, &t)?;
        let range = number(&case["range"]["begin"])..number(&case["range"]["end"]);
        let degrees = reader.degrees(&t, range)?;
        // a damaged file that is read must be an error
        if case["damaged_files"]
            .as_array()
            .is_some_and(|f| !f.is_empty())
        {
            let v = degrees.iter().position(|d| *d > 0).unwrap();
            assert!(reader.neighbors(&t, v as u64).is_err());
        }
        let texts: Vec<_> = degrees.iter().map(u64::to_string).collect();
        return Ok(json!({"degrees": texts, "sum": int64(degrees.iter().sum())}));
    }
    let vertices = vertices.iter().map(|v| {
        json!({
            "type": v.vertex_type,
            "chunk_size": int64(v.chunk_size),
            "property_groups": groups(&v.property_groups),
        })
    });
    let edges = edges.iter().map(|e| {
        let lists = e.adj_lists.iter().map(|a| a.adj_list_type());
        let mut lists: Vec<_> = lists.map(|t| t.unwrap().dir_name()).collect();
        lists.sort_unstable();
        json!({
            "src_type": e.src_type,
            "edge_type": e.edge_type,
            "dst_type": e.dst_type,
            "chunk_size": int64(e.chunk_size),
            "src_chunk_size": int64(e.src_chunk_size),
            "dst_chunk_size": int64(e.dst_chunk_size),
            "directed": e.directed,
            "adj_lists": lists,
            "property_groups": groups(&e.property_groups),
        })
    });
    Ok(json!({
        "name": graph.name,
        "vertices": vertices.collect::<Vec<_>>(),
        "edges": edges.collect::<Vec<_>>(),
    }))
}

/// The kind the cases give an error.
fn kind(e: &GraphArError) -> Option<&'static str> {
    match e {
        GraphArError::MissingField(_) => Some("missing_required_field"),
        _ => None,
    }
}

#[test]
fn conformance_cases_pass() {
    let Some(root) = crate::tests::upstream_testing_dir() else {
        return;
    };
    let mut found = Vec::new();
    cases(&root.join("conformance"), &mut found);
    assert!(found.len() >= 5, "{} cases", found.len());
    let json = |dir: &Path, name: &str| -> Value {
        serde_json::from_slice(&std::fs::read(dir.join(name)).unwrap()).unwrap()
    };
    let mut wrong = Vec::new();
    for dir in &found {
        let (case, expected) = (json(dir, "case.json"), json(dir, "expected.json"));
        let name = case["name"].as_str().unwrap();
        assert!(dir.ends_with(name), "{name} is in {}", dir.display());
        let operation = case["operation"].as_str().unwrap();
        if !OPERATIONS.contains(&operation) || case["stage"].is_string() {
            wrong.push(format!("{name}: this runner does not know the case's form"));
            continue;
        }
        let got = match run(dir, &case) {
            Ok(result) => json!({"result": result}),
            Err(e) => match kind(&e) {
                Some(kind) => json!({"error": kind}),
                None => json!({"error": e.to_string()}),
            },
        };
        if got != expected {
            wrong.push(format!("{name}:\n  got {got}\n  expected {expected}"));
        }
    }
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
}

#[test]
fn a_missing_field_is_named() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("x.yml");
    let load = |text: &str| {
        std::fs::write(&path, text).unwrap();
        crate::VertexInfo::load(&path)
    };
    let name = |e: GraphArError| match e {
        GraphArError::MissingField(name) => name,
        e => panic!("{e}"),
    };
    let good = "type: v\nchunk_size: 4\nprefix: v/\nproperty_groups:\n  - file_type: csv\n    \
                properties:\n      - name: a\n        data_type: int32\n        \
                is_primary: false\n";
    assert!(load(good).unwrap().validate().is_ok());
    let without = |line: &str| load(&good.replace(line, "")).unwrap_err();
    assert_eq!(name(without("type: v\n")), "type");
    assert_eq!(name(without("        data_type: int32\n")), "data_type");
    let empty = load(&good.replace("type: v\n", "type: ''\n")).unwrap();
    assert_eq!(name(empty.validate().unwrap_err()), "type");
    let wrong_type = load(&good.replace("chunk_size: 4", "chunk_size: x")).unwrap_err();
    assert!(matches!(wrong_type, GraphArError::Yaml(_)), "{wrong_type}");
}
