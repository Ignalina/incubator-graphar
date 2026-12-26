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

//! Reading only some columns, and only the rows a filter keeps.

use std::path::Path;

use arrow_array::{Array, Int64Array, RecordBatch, cast::AsArray};
use tempfile::tempdir;

use crate::{
    AdjListInfo, AdjListType, DST_INDEX_COL, DataType, Edge, EdgeInfo, EdgeReader, EdgesBuilder,
    Expr, FileType, Property, PropertyGroup, SRC_INDEX_COL, VERTEX_INDEX_COL, Vertex, VertexInfo,
    VertexReader, VerticesBuilder, io, property, writer::PropertyValue,
};

fn formats() -> Vec<FileType> {
    let mut all = vec![FileType::Parquet, FileType::Csv, FileType::Json];
    if cfg!(feature = "orc") {
        all.push(FileType::Orc);
    }
    all
}

/// `id` and `age` in one group, `name` and `score` in another, four vertices in a chunk.
fn info(ft: &FileType) -> VertexInfo {
    VertexInfo::new("v", 4)
        .with_property_group(PropertyGroup::new(
            vec![
                Property::new("id", DataType::Int64).primary(),
                Property::new("age", DataType::Int32),
            ],
            ft.clone(),
        ))
        .with_property_group(PropertyGroup::new(
            vec![
                Property::new("name", DataType::String),
                Property::new("score", DataType::Double),
            ],
            ft.clone(),
        ))
}

const AGES: [Option<i32>; 10] = [
    Some(10),
    Some(20),
    None,
    Some(40),
    Some(50),
    Some(60),
    Some(70),
    Some(30),
    Some(31),
    None,
];

fn graph(ft: &FileType, dir: &Path) -> VertexReader {
    let mut vb = VerticesBuilder::new(info(ft), dir);
    for (i, age) in AGES.iter().enumerate() {
        let mut v = Vertex::new()
            .add_property("id", (100 + i as i64).into())
            .add_property("name", format!("n{}", i % 3).into())
            .add_property("score", (i as f64 * 10.0).into());
        if let Some(age) = age {
            v = v.add_property("age", (*age).into());
        }
        vb.add_vertex(v);
    }
    vb.dump().unwrap();
    VertexReader::open(info(ft), dir).unwrap()
}

fn numbers(batches: &[RecordBatch], column: &str) -> Vec<i64> {
    let mut out = Vec::new();
    for b in batches {
        let c = arrow::compute::cast(
            b.column_by_name(column).unwrap(),
            &arrow_schema::DataType::Int64,
        );
        out.extend_from_slice(
            c.unwrap()
                .as_any()
                .downcast_ref::<Int64Array>()
                .unwrap()
                .values(),
        );
    }
    out
}

fn kept_by(vr: &VertexReader, filter: &Expr) -> Vec<i64> {
    let kept = vr.vertices_where(filter).unwrap();
    kept.into_iter().map(|v| v as i64).collect()
}

#[test]
fn a_filter_keeps_the_same_vertices_in_every_format() {
    let age = || property("age");
    let cases: Vec<(Expr, Vec<i64>)> = vec![
        (age().gt(30), vec![3, 4, 5, 6, 8]),
        (age().ge(30), vec![3, 4, 5, 6, 7, 8]),
        (age().lt(30), vec![0, 1]),
        (age().le(30), vec![0, 1, 7]),
        (age().eq(30), vec![7]),
        // a vertex with no age is not kept, by `!=` and `!` neither
        (age().ne(30), vec![0, 1, 3, 4, 5, 6, 8]),
        (!age().gt(30), vec![0, 1, 7]),
        (age().gt(30.5), vec![3, 4, 5, 6, 8]),
        (age().gt(30).and(property("name").eq("n0")), vec![3, 6]),
        (age().gt(60).or(property("name").eq("n2")), vec![2, 5, 6, 8]),
        // two columns, of two groups and two number types
        (property("score").gt(age()), vec![7, 8]),
        (Expr::from(30).lt(age()), vec![3, 4, 5, 6, 8]),
        (age().gt(1000), vec![]),
        (Expr::from(true), (0..10).collect()),
    ];
    for ft in formats() {
        let dir = tempdir().unwrap();
        let vr = graph(&ft, dir.path());
        for (filter, want) in &cases {
            assert_eq!(&kept_by(&vr, filter), want, "{ft:?} {filter:?}");
            let b = vr.select(&["score", "id"], Some(filter)).unwrap();
            let schema = b[0].schema();
            let names: Vec<_> = schema.fields().iter().map(|f| f.name().as_str()).collect();
            assert_eq!(
                names,
                [VERTEX_INDEX_COL, "score", "id"],
                "in the order asked"
            );
            assert_eq!(&numbers(&b, VERTEX_INDEX_COL), want, "{ft:?} {filter:?}");
            let ids: Vec<_> = want.iter().map(|v| v + 100).collect();
            let scores: Vec<_> = want.iter().map(|v| v * 10).collect();
            assert_eq!(numbers(&b, "id"), ids, "{ft:?} {filter:?}");
            assert_eq!(numbers(&b, "score"), scores, "{ft:?} {filter:?}");
        }
        let all = vr.select(&["name"], None).unwrap();
        assert_eq!(all.iter().map(|b| b.num_rows()).sum::<usize>(), 10);
        assert_eq!(all[0].num_columns(), 2);
    }
}

#[test]
fn a_filter_that_makes_no_sense_is_an_error() {
    for ft in formats() {
        let dir = tempdir().unwrap();
        let vr = graph(&ft, dir.path());
        let bad = [
            property("nobody").gt(1),
            property("age").gt("thirty"),
            property("name").lt(5),
            property("age"),
            !property("age"),
            property("age").and(true),
            // the first half keeps no vertex, the second half is still wrong
            property("age").gt(1000).and(property("name").lt(5)),
        ];
        for filter in bad {
            assert!(vr.vertices_where(&filter).is_err(), "{ft:?} {filter:?}");
        }
        assert!(vr.select(&["nobody"], None).is_err());
    }
}

#[test]
fn a_damaged_chunk_is_an_error_for_a_filter_too() {
    for ft in formats() {
        let dir = tempdir().unwrap();
        let vr = graph(&ft, dir.path());
        for group in &info(&ft).property_groups {
            let path = dir.path().join(info(&ft).chunk_path(group, 1));
            let good = std::fs::read(&path).unwrap();
            let b = io::read_chunk_typed(&path, &ft, &group.arrow_schema()).unwrap();
            io::write_chunk(&path, &[b[0].slice(0, 3)], &ft).unwrap();
            // `age` is in the first group and `score` in the second
            let got = vr.select(&["score"], Some(&property("age").gt(0)));
            assert!(got.is_err(), "{ft:?}: one row short");
            std::fs::remove_file(&path).unwrap();
            let got = vr.select(&["score"], Some(&property("age").gt(0)));
            assert!(got.is_err(), "{ft:?}: missing");
            std::fs::write(&path, good).unwrap();
        }
        assert!(vr.select(&["score"], Some(&property("age").gt(0))).is_ok());
    }
}

/// Make the pages of a Parquet file unreadable; the footer stays.
fn break_pages(path: &Path) {
    use parquet::file::{reader::FileReader, serialized_reader::SerializedFileReader};
    let mut bytes = std::fs::read(path).unwrap();
    let file = SerializedFileReader::new(std::fs::File::open(path).unwrap()).unwrap();
    for column in file.metadata().row_group(0).columns() {
        let (start, len) = column.byte_range();
        bytes[start as usize..(start + len) as usize].fill(0xff);
    }
    std::fs::write(path, bytes).unwrap();
}

#[test]
fn parquet_pages_that_cannot_match_are_not_read() {
    let dir = tempdir().unwrap();
    let vr = graph(&FileType::Parquet, dir.path());
    let vi = info(&FileType::Parquet);
    // chunk 0: ids 100 to 103, names n0 to n2
    break_pages(&dir.path().join(vi.chunk_path(&vi.property_groups[0], 0)));
    break_pages(&dir.path().join(vi.chunk_path(&vi.property_groups[1], 0)));
    let id = || property("id");
    for (filter, want) in [
        (id().ge(108), vec![8, 9]),
        (id().eq(105), vec![5]),
        (Expr::from(107).lt(id()), vec![8, 9]),
        (id().gt(108).or(id().eq(104)), vec![4, 9]),
        (id().gt(103).and(id().lt(105)), vec![4]),
        (id().gt(106.5).and(property("name").eq("n0")), vec![9]),
    ] {
        let b = vr.select(&["id"], Some(&filter)).unwrap();
        assert_eq!(numbers(&b, VERTEX_INDEX_COL), want, "{filter:?}");
    }
    for filter in [id().ge(103), id().le(100), id().ne(105), !id().lt(103)] {
        let got = vr.vertices_where(&filter);
        assert!(got.is_err(), "{filter:?} needs the broken pages");
    }
}

#[test]
fn edges_are_read_by_column_and_filter() {
    for ft in formats() {
        for ordered in [true, false] {
            let dir = tempdir().unwrap();
            let t = if ordered {
                AdjListType::OrderedBySource
            } else {
                AdjListType::UnorderedBySource
            };
            let ei = EdgeInfo::new("v", "to", "v", 3, 4, 4, true)
                .with_adj_list(AdjListInfo {
                    ordered,
                    aligned_by: "src".into(),
                    file_type: ft.clone(),
                    prefix: None,
                })
                .with_property_group(PropertyGroup::new(
                    vec![
                        Property::new("weight", DataType::Double),
                        Property::new("kind", DataType::String),
                    ],
                    ft.clone(),
                ));
            let mut eb = EdgesBuilder::new(ei.clone(), dir.path(), t.clone(), 8);
            // vertex 0 and 1 of chunk 0 and vertex 5 of chunk 1
            let edges = [(0, 1), (0, 5), (0, 7), (1, 0), (1, 2), (5, 5), (5, 6)];
            for (i, (s, d)) in edges.into_iter().enumerate() {
                eb.add_edge(
                    Edge::new(s, d)
                        .add_property("weight", (i as f64).into())
                        .add_property("kind", ["a", "b"][i % 2].into()),
                );
            }
            eb.dump().unwrap();
            let er = EdgeReader::open(ei, dir.path(), &t).unwrap();
            let get = |vc: u64, columns: &[&str], filter: Expr| {
                let b = er.select(&t, vc, columns, Some(&filter)).unwrap();
                let ends = numbers(&b, SRC_INDEX_COL)
                    .into_iter()
                    .zip(numbers(&b, DST_INDEX_COL));
                let mut ends: Vec<_> = ends.collect();
                ends.sort_unstable();
                (ends, b)
            };
            let (ends, b) = get(0, &["kind"], property("weight").gt(1.0));
            assert_eq!(ends, [(0, 7), (1, 0), (1, 2)], "{ft:?} {ordered}");
            assert_eq!(b[0].num_columns(), 3, "source, destination and kind");
            let (ends, _) = get(0, &[], property(DST_INDEX_COL).ge(5));
            assert_eq!(ends, [(0, 5), (0, 7)], "{ft:?} {ordered}");
            let both = property("kind").eq("b").and(property(SRC_INDEX_COL).eq(5));
            assert_eq!(get(1, &["weight"], both).0, [(5, 5)], "{ft:?} {ordered}");
            let all = er.select(&t, 0, &["weight"], None).unwrap();
            assert_eq!(all.iter().map(|b| b.num_rows()).sum::<usize>(), 5);
            let none = property("nobody").eq(1);
            assert!(er.select(&t, 0, &[], Some(&none)).is_err());
        }
    }
}

/// One random vertex: an int64, a double and a text, each of them perhaps missing.
type Row = (Option<i64>, Option<f64>, Option<&'static str>);

const INTS: [i64; 8] = [-1, 0, 1, 2, 3, (1 << 53) + 1, i64::MAX, i64::MIN];
const DOUBLES: [f64; 9] = [
    -1.0,
    -0.0,
    0.0,
    1.5,
    2.0,
    9007199254740992.0, // 2^53
    f64::NAN,
    f64::INFINITY,
    9223372036854775808.0, // 2^63
];
const TEXTS: [&str; 5] = ["", "a", "ab", "b", "å"];

/// `i` against `f` with no rounding: `None` for a NaN.
fn exact(i: i64, f: f64) -> Option<std::cmp::Ordering> {
    if f.is_nan() {
        return None;
    }
    let big = 9223372036854775808.0;
    if f >= big {
        return Some(std::cmp::Ordering::Less);
    }
    if f < -big {
        return Some(std::cmp::Ordering::Greater);
    }
    // a double in this range is an i128 and a rest
    let whole = f.floor();
    let rest = if f > whole { 1 } else { 0 };
    Some((i as i128 * 2).cmp(&(whole as i128 * 2 + rest)))
}

/// A random filter and its answer for one row, worked out with plain Rust (`None` = no
/// answer, because a value is missing).
type Answer = Box<dyn Fn(&Row) -> Option<bool>>;

fn random_filter(next: &mut impl FnMut(usize) -> usize, depth: usize) -> (Expr, Answer) {
    use std::cmp::Ordering;
    if depth > 0 && next(3) > 0 {
        let (a, fa) = random_filter(next, depth - 1);
        match next(3) {
            0 => return (!a, Box::new(move |r| fa(r).map(|x| !x))),
            n => {
                let (b, fb) = random_filter(next, depth - 1);
                // the value that decides alone, also when the other side is missing
                let decides = n == 2;
                let f: Answer = Box::new(move |r| match (fa(r), fb(r)) {
                    (Some(x), _) | (_, Some(x)) if x == decides => Some(decides),
                    (Some(_), Some(_)) => Some(!decides),
                    _ => None,
                });
                return (if decides { a.or(b) } else { a.and(b) }, f);
            }
        }
    }
    let op = next(6);
    let apply = move |a: Expr, b: Expr| match op {
        0 => a.eq(b),
        1 => a.ne(b),
        2 => a.lt(b),
        3 => a.le(b),
        4 => a.gt(b),
        _ => a.ge(b),
    };
    let holds = move |o: Option<Ordering>| match op {
        0 => o == Some(Ordering::Equal),
        1 => o != Some(Ordering::Equal),
        2 => o == Some(Ordering::Less),
        3 => matches!(o, Some(Ordering::Less | Ordering::Equal)),
        4 => o == Some(Ordering::Greater),
        _ => matches!(o, Some(Ordering::Greater | Ordering::Equal)),
    };
    let (i, d, t) = (INTS[next(8)], DOUBLES[next(9)], TEXTS[next(5)]);
    let col = property;
    let back = |o: Option<Ordering>| o.map(Ordering::reverse);
    match next(8) {
        0 => (
            apply(col("i"), i.into()),
            Box::new(move |r| r.0.map(|x| holds(Some(x.cmp(&i))))),
        ),
        1 => (
            apply(col("i"), d.into()),
            Box::new(move |r| r.0.map(|x| holds(exact(x, d)))),
        ),
        2 => (
            apply(col("d"), i.into()),
            Box::new(move |r| r.1.map(|x| holds(back(exact(i, x))))),
        ),
        3 => (
            apply(col("d"), d.into()),
            Box::new(move |r| r.1.map(|x| holds(x.partial_cmp(&d)))),
        ),
        4 => (
            apply(d.into(), col("d")),
            Box::new(move |r| r.1.map(|x| holds(d.partial_cmp(&x)))),
        ),
        5 => (
            apply(col("t"), t.into()),
            Box::new(move |r| r.2.map(|x| holds(Some(x.cmp(t))))),
        ),
        6 => (
            apply(t.into(), col("t")),
            Box::new(move |r| r.2.map(|x| holds(Some(t.cmp(x))))),
        ),
        _ => (
            apply(col("i"), col("d")),
            Box::new(move |r| Some(holds(exact(r.0?, r.1?)))),
        ),
    }
}

#[test]
fn random_filters_give_the_rows_that_plain_rust_gives() {
    let mut x = 0x9e37_79b9_7f4a_7c15u64;
    let mut next = move |n: usize| {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        (x >> 20) as usize % n
    };
    let group = |name: &str, t: DataType| {
        PropertyGroup::new(vec![Property::new(name, t)], FileType::Parquet)
    };
    let (mut kept, mut dropped) = (0, 0);
    for _ in 0..12 {
        // few values in a chunk, so that its least and greatest value decide often
        let vi = VertexInfo::new("v", 3)
            .with_property_group(group("i", DataType::Int64))
            .with_property_group(group("d", DataType::Double))
            .with_property_group(group("t", DataType::String));
        let dir = tempdir().unwrap();
        let mut vb = VerticesBuilder::new(vi.clone(), dir.path());
        let mut rows: Vec<Row> = Vec::new();
        for _ in 0..20 {
            let row = (
                (next(5) > 0).then(|| INTS[next(8)]),
                (next(5) > 0).then(|| DOUBLES[next(9)]),
                (next(5) > 0).then(|| TEXTS[next(5)]),
            );
            let mut v = Vertex::new();
            if let Some(i) = row.0 {
                v = v.add_property("i", i.into());
            }
            if let Some(d) = row.1 {
                v = v.add_property("d", d.into());
            }
            if let Some(t) = row.2 {
                v = v.add_property("t", t.into());
            }
            vb.add_vertex(v);
            rows.push(row);
        }
        vb.dump().unwrap();
        let vr = VertexReader::open(vi, dir.path()).unwrap().with_threads(1);
        for _ in 0..60 {
            let (filter, answer) = random_filter(&mut next, 3);
            let want: Vec<i64> = (0..20)
                .filter(|&r| answer(&rows[r]) == Some(true))
                .map(|r| r as i64)
                .collect();
            let got = kept_by(&vr, &filter);
            assert_eq!(got, want, "{filter:?}\n{rows:?}");
            kept += want.len();
            dropped += 20 - want.len();
        }
    }
    assert!(kept > 2000 && dropped > 2000, "{kept} kept, {dropped} not");
}

#[test]
fn dates_and_timestamps_are_compared() {
    let dir = tempdir().unwrap();
    let vi = VertexInfo::new("v", 4).with_property_group(PropertyGroup::new(
        vec![
            Property::new("day", DataType::Date),
            Property::new("at", DataType::Timestamp),
            Property::new("ok", DataType::Bool),
        ],
        FileType::Parquet,
    ));
    let mut vb = VerticesBuilder::new(vi.clone(), dir.path());
    for i in 0..6 {
        vb.add_vertex(
            Vertex::new()
                .add_property("day", PropertyValue::Date(20000 + i))
                .add_property("at", PropertyValue::Timestamp(i as i64 * 1000))
                .add_property("ok", (i % 2 == 0).into()),
        );
    }
    vb.dump().unwrap();
    let vr = VertexReader::open(vi, dir.path()).unwrap();
    let keeps = |f: Expr| vr.vertices_where(&f).unwrap();
    let day = |d| Expr::from(PropertyValue::Date(d));
    assert_eq!(keeps(property("day").ge(day(20004))), [4, 5]);
    let at = |t| Expr::from(PropertyValue::Timestamp(t));
    assert_eq!(keeps(property("at").lt(at(1001))), [0, 1]);
    assert_eq!(keeps(property("ok")), [0, 2, 4], "a bool is a filter");
    assert_eq!(keeps(property("ok").eq(false)), [1, 3, 5]);
    assert!(vr.vertices_where(&property("day").gt(5)).is_err());
}

/// The upstream sample graph, against a count over the whole columns.
#[test]
fn upstream_persons_are_filtered() {
    let Some(root) = crate::tests::upstream_testing_dir() else {
        return;
    };
    let mut counts = Vec::new();
    for ft in ["parquet", "csv", "orc"] {
        if ft == "orc" && !cfg!(feature = "orc") {
            continue;
        }
        let base = root.join("ldbc_sample").join(ft);
        let vi = VertexInfo::load(base.join("person.vertex.yml")).unwrap();
        let vr = VertexReader::open(vi, &base).unwrap();
        let filter = property("gender")
            .eq("female")
            .and(property("firstName").lt("D"));
        let got = vr
            .select(&["firstName", "gender", "id"], Some(&filter))
            .unwrap();
        let all = vr.select(&["firstName", "gender"], None).unwrap();
        let mut want = Vec::new();
        for b in &all {
            let utf8 = &arrow_schema::DataType::Utf8;
            let first = arrow::compute::cast(b.column(1), utf8).unwrap();
            let gender = arrow::compute::cast(b.column(2), utf8).unwrap();
            let index = numbers(std::slice::from_ref(b), VERTEX_INDEX_COL);
            let (first, gender) = (first.as_string::<i32>(), gender.as_string::<i32>());
            for (r, v) in index.into_iter().enumerate() {
                if gender.value(r) == "female" && first.value(r) < "D" {
                    want.push(v);
                }
            }
        }
        assert_eq!(numbers(&got, VERTEX_INDEX_COL), want, "{ft}");
        assert!(want.len() > 10, "{ft}");
        assert!(
            got.iter()
                .all(|b| b.num_columns() == 4 && b.column(3).null_count() == 0)
        );
        counts.push(want);
    }
    assert!(
        counts.windows(2).all(|w| w[0] == w[1]),
        "the same in every format"
    );
}
