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

//! Vertex labels: a vertex type names the labels its vertices can have, and
//! `labels/chunk<N>` holds one boolean column per label.

use std::sync::Arc;

use arrow_array::{
    Array, ArrayRef, Int64Array, RecordBatch, StringArray,
    builder::{ListBuilder, StringBuilder},
    cast::AsArray,
};
use arrow_schema::{DataType as ArrowDataType, Field, Schema};
use tempfile::tempdir;

use crate::{
    DataType, FileType, LABEL_COL, Property, PropertyGroup, Severity, ValidateOptions, Vertex,
    VertexInfo, VertexReader, VerticesBuilder, io, validate_vertex_info, write_vertex_table,
    writer::PropertyValue,
};

/// Vertices with an id, four in a chunk, and the labels `a`, `b` and `c`.
fn info() -> VertexInfo {
    VertexInfo::new("v", 4)
        .with_labels(["a", "b", "c"])
        .with_property_group(PropertyGroup::new(
            vec![Property::new("id", DataType::Int64).primary()],
            FileType::Parquet,
        ))
}

/// The labels of ten vertices; no vertex has `c`.
const LABELS: [&str; 10] = ["a", "", "a;b", "b", "b;a", "", "", "a", "b", "a"];

fn table(labels: ArrayRef) -> RecordBatch {
    let ids: ArrayRef = Arc::new(Int64Array::from_iter_values(0..labels.len() as i64));
    let schema = Schema::new(vec![
        Field::new("id", ArrowDataType::Int64, false),
        Field::new(LABEL_COL, labels.data_type().clone(), true),
    ]);
    RecordBatch::try_new(Arc::new(schema), vec![ids, labels]).unwrap()
}

fn check(vr: &VertexReader, how: &str) {
    let of = |names: &[&str]| vr.vertices_with_labels(names).unwrap();
    assert_eq!(of(&["a"]), [0, 2, 4, 7, 9], "{how}");
    assert_eq!(of(&["b"]), [2, 3, 4, 8], "{how}");
    assert_eq!(of(&["a", "b"]), [2, 4], "{how}: all of the labels");
    assert!(of(&["c"]).is_empty() && of(&["c", "a"]).is_empty(), "{how}");
    assert_eq!(of(&[]).len(), 10, "{how}: no label asked for");
    assert_eq!(vr.vertices_with_label("b").unwrap(), of(&["b"]), "{how}");
    for (v, want) in LABELS.iter().enumerate() {
        let mut want: Vec<_> = want.split(';').filter(|l| !l.is_empty()).collect();
        want.sort_unstable();
        assert_eq!(vr.labels_of(v as u64).unwrap(), want, "{how}: vertex {v}");
    }
    assert!(vr.labels_of(10).is_err(), "{how}: vertex 10 does not exist");
    assert!(vr.vertices_with_label("d").is_err(), "{how}: no label d");
    assert!(vr.vertices_with_labels(&["a", "d"]).is_err(), "{how}");
}

#[test]
fn labels_written_from_a_table_are_read_back() {
    let text = StringArray::from(LABELS.map(|l| Some(l).filter(|l| !l.is_empty())).to_vec());
    let large = arrow::compute::cast(&text, &ArrowDataType::LargeUtf8).unwrap();
    let mut lists = ListBuilder::new(StringBuilder::new());
    for l in LABELS {
        for name in l.split(';').filter(|l| !l.is_empty()) {
            lists.values().append_value(name);
        }
        lists.append(true);
    }
    let columns: [(&str, ArrayRef); 3] = [
        ("text", Arc::new(text)),
        ("large text", large),
        ("lists", Arc::new(lists.finish())),
    ];
    for (how, column) in columns {
        let dir = tempdir().unwrap();
        write_vertex_table(&info(), dir.path(), &table(column)).unwrap();
        check(&VertexReader::open(info(), dir.path()).unwrap(), how);
        let chunk = dir.path().join("vertex/v/labels/chunk2");
        let b = &io::read_chunk(&chunk, &FileType::Parquet).unwrap()[0];
        let names: Vec<_> = b
            .schema()
            .fields()
            .iter()
            .map(|f| f.name().clone())
            .collect();
        assert_eq!(names, ["a", "b", "c"], "the columns of C++, no index");
        assert_eq!(b.num_rows(), 2, "ten vertices, four in a chunk");
    }
}

#[test]
fn labels_written_from_rows_are_read_back() {
    let dir = tempdir().unwrap();
    let mut vb = VerticesBuilder::new(info(), dir.path());
    for (i, labels) in LABELS.iter().enumerate() {
        let mut v = Vertex::new().add_property("id", PropertyValue::Int64(i as i64));
        for l in labels.split(';').filter(|l| !l.is_empty()) {
            v = v.add_label(l);
        }
        vb.add_vertex(v);
    }
    vb.dump().unwrap();
    check(&VertexReader::open(info(), dir.path()).unwrap(), "rows");
}

/// As in GraphAr C++: a label the vertex type does not declare is left out, and a table with
/// no label column for a vertex type with labels is an error.
#[test]
fn a_label_that_is_not_declared_is_left_out() {
    let dir = tempdir().unwrap();
    let t = table(Arc::new(StringArray::from(vec!["a", "a;typo"])));
    write_vertex_table(&info(), dir.path(), &t).unwrap();
    let vr = VertexReader::open(info(), dir.path()).unwrap();
    assert_eq!(vr.labels_of(1).unwrap(), ["a"]);
    let no_column = t.project(&[0]).unwrap();
    let other = tempdir().unwrap();
    assert!(write_vertex_table(&info(), other.path(), &no_column).is_err());
    let built = tempdir().unwrap();
    let mut vb = VerticesBuilder::new(info(), built.path());
    vb.add_vertex(
        Vertex::new()
            .add_property("id", PropertyValue::Int64(0))
            .add_label("typo"),
    );
    vb.dump().unwrap();
    let vr = VertexReader::open(info(), built.path()).unwrap();
    assert!(vr.labels_of(0).unwrap().is_empty());
}

#[test]
fn a_damaged_label_chunk_is_an_error() {
    let dir = tempdir().unwrap();
    let t = table(Arc::new(StringArray::from(LABELS.to_vec())));
    write_vertex_table(&info(), dir.path(), &t).unwrap();
    let chunk = dir.path().join(info().label_chunk_path(1));
    let good = io::read_chunk(&chunk, &FileType::Parquet).unwrap();
    let vr = VertexReader::open(info(), dir.path()).unwrap();
    let all_fail = |what: &str| {
        assert!(vr.vertices_with_label("a").is_err(), "{what}");
        assert!(vr.read_labels().is_err(), "{what}");
        assert!(vr.labels_of(5).is_err(), "{what}");
        assert_eq!(vr.labels_of(0).unwrap(), ["a"], "{what}: chunk 0 is whole");
    };
    io::write_chunk(&chunk, &[good[0].slice(0, 3)], &FileType::Parquet).unwrap();
    all_fail("one row short");
    std::fs::write(&chunk, b"damaged").unwrap();
    all_fail("damaged");
    std::fs::remove_file(&chunk).unwrap();
    all_fail("missing");
}

#[test]
fn the_validator_looks_at_labels() {
    let dir = tempdir().unwrap();
    let t = table(Arc::new(StringArray::from(LABELS.to_vec())));
    write_vertex_table(&info(), dir.path(), &t).unwrap();
    let errors = |vi: &VertexInfo| {
        validate_vertex_info(vi, dir.path(), &ValidateOptions::default())
            .iter()
            .filter(|i| i.severity == Severity::Error)
            .count()
    };
    assert_eq!(errors(&info()), 0);
    for bad in [["a", "a"], ["a", ""], ["a", "b;c"]] {
        assert_eq!(errors(&info().with_labels(bad)), 1, "{bad:?}");
    }
    std::fs::remove_dir_all(dir.path().join("vertex/v/labels")).unwrap();
    assert_eq!(errors(&info()), 1, "labels without files");
}

/// `ldbc/parquet` upstream: C++ wrote its label chunks from `organisation_0_0.csv`.
#[test]
fn upstream_labels_are_read_and_written_as_cpp_does() {
    let Some(root) = crate::tests::upstream_testing_dir() else {
        return;
    };
    let base = root.join("ldbc/parquet");
    let vi = VertexInfo::load(base.join("organisation.vertex.yml")).unwrap();
    let theirs = VertexReader::open(vi.clone(), &base).unwrap();
    assert_eq!(theirs.vertex_count(), 7955);
    // counted in the CSV with cut, sort and uniq
    let count = |l: &[&str]| theirs.vertices_with_labels(l).unwrap().len();
    assert_eq!(count(&["university"]), 6380);
    assert_eq!(count(&["company"]), 1575);
    assert_eq!(count(&["public"]), 10);
    assert_eq!(count(&["company", "public"]), 5);
    assert_eq!(count(&["company", "university"]), 0);
    assert_eq!(theirs.labels_of(0).unwrap(), ["company", "public"]);

    let csv = std::fs::read_to_string(root.join("ldbc/organisation_0_0.csv")).unwrap();
    let mut columns: [Vec<&str>; 4] = Default::default();
    for line in csv.lines().skip(1) {
        for (c, text) in columns.iter_mut().zip(line.split('|')) {
            c.push(text);
        }
    }
    let fields = ["id", LABEL_COL, "name", "url"].map(|n| Field::new(n, ArrowDataType::Utf8, true));
    let arrays = columns.map(|c| Arc::new(StringArray::from(c)) as ArrayRef);
    let t = RecordBatch::try_new(Arc::new(Schema::new(fields.to_vec())), arrays.to_vec()).unwrap();
    let dir = tempdir().unwrap();
    write_vertex_table(&vi, dir.path(), &t).unwrap();
    let ours = VertexReader::open(vi.clone(), dir.path()).unwrap();
    for chunk in 0..2 {
        let read = |b: &std::path::Path| {
            io::read_chunk(b.join(vi.label_chunk_path(chunk)), &FileType::Parquet).unwrap()
        };
        let (a, b) = (read(dir.path()), read(&base));
        assert_eq!(a, b, "chunk {chunk}: the batches of C++");
    }
    let total = |vr: &VertexReader| {
        let b = vr.read_labels().unwrap();
        b.iter()
            .flat_map(|b| b.columns().to_vec())
            .map(|c| c.as_boolean().true_count())
            .sum::<usize>()
    };
    assert_eq!((total(&ours), total(&theirs)), (7965, 7965));
}
