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
//! `EdgeReader::neighbors_of`: the neighbours of many vertices in one call, row 4 of
//! <https://github.com/apache/incubator-graphar/issues/1065>.

#![cfg(feature = "spec")]

use std::{path::Path, sync::Arc};

use arrow_array::{ArrayRef, Int64Array, RecordBatch};
use graphar::{
    AdjListInfo, AdjListType, DST_INDEX_COL, EdgeInfo, EdgeReader, EdgeWriter, FileType, Location,
    OFFSET_COL, SRC_INDEX_COL, WriterOptions,
};

const BOTH: [AdjListType; 2] = [AdjListType::OrderedBySource, AdjListType::OrderedByDest];
/// Vertex chunks of 10, the last of them half full.
const VERTICES: u64 = 45;
/// A vertex whose edges fill more than one edge chunk of 8.
const LARGE: u64 = 33;

/// Vertices 20 to 29, a whole vertex chunk, have no edges.
fn edges_of(v: u64) -> u64 {
    match v {
        20..30 => 0,
        LARGE => 21,
        _ => v % 4,
    }
}

fn formats() -> Vec<FileType> {
    let mut all = vec![FileType::Parquet, FileType::Csv, FileType::Json];
    if cfg!(feature = "orc") {
        all.push(FileType::Orc);
    }
    all
}

fn info(file_type: &FileType) -> EdgeInfo {
    let list = |aligned_by: &str| AdjListInfo {
        ordered: true,
        aligned_by: aligned_by.into(),
        file_type: file_type.clone(),
        prefix: None,
    };
    EdgeInfo::new("a", "to", "a", 8, 10, 10, true)
        .with_adj_list(list("src"))
        .with_adj_list(list("dst"))
}

/// The graph with both lists: vertex `v` has `edges_of(v)` edges at the end a list is ordered
/// by, so both lists have the same shape.
fn graph(dir: &Path, file_type: &FileType) -> EdgeInfo {
    let info = info(file_type);
    let near: Vec<i64> = (0..VERTICES)
        .flat_map(|v| (0..edges_of(v)).map(move |_| v as i64))
        .collect();
    let far: Vec<i64> = (0..near.len() as i64).map(|e| e * 7 % 45).collect();
    let column = |ids: &[i64]| Arc::new(Int64Array::from(ids.to_vec())) as ArrayRef;
    for t in BOTH {
        let (src, dst) = match t.aligned_by_src() {
            true => (&near, &far),
            false => (&far, &near),
        };
        let table = RecordBatch::try_from_iter([
            (SRC_INDEX_COL, column(src)),
            (DST_INDEX_COL, column(dst)),
        ]);
        let writer = EdgeWriter::new(info.clone(), dir, t);
        writer.write_table(&table.unwrap(), VERTICES).unwrap();
    }
    info
}

/// The answer taken apart: the neighbours of each vertex asked for.
fn rows((offsets, ids): (Vec<i64>, Vec<i64>)) -> Vec<Vec<i64>> {
    assert_eq!(offsets[0], 0);
    assert_eq!(offsets[offsets.len() - 1], ids.len() as i64);
    let row = |w: &[i64]| ids[w[0] as usize..w[1] as usize].to_vec();
    offsets.windows(2).map(row).collect()
}

fn one_by_one(reader: &EdgeReader, t: &AdjListType, vertices: &[u64]) -> Vec<Vec<i64>> {
    let of = |v: &u64| reader.neighbors(t, *v).unwrap();
    vertices.iter().map(of).collect()
}

fn damage(dir: &Path, file: impl AsRef<Path>) {
    let file = dir.join(file);
    assert!(file.is_file(), "{}", file.display());
    std::fs::write(file, b"no chunk at all").unwrap();
}

#[test]
fn many_are_what_one_by_one_gives() {
    let all: Vec<u64> = (0..VERTICES).collect();
    let asked: [&[u64]; 9] = [
        &all,
        &[],
        &[7],
        &[20],
        &[LARGE],
        &[44, 3, 31, 0, 25, 11],
        // a vertex asked for more than once has its place each time
        &[7, 33, 7, 7, 2, 33],
        &[20, 29, 20],
        &[30, 31, 32, 33, 34],
    ];
    for file_type in formats() {
        let dir = tempfile::tempdir().unwrap();
        let info = graph(dir.path(), &file_type);
        for t in BOTH {
            for threads in [1, 4] {
                let reader = EdgeReader::open(info.clone(), dir.path(), &t).unwrap();
                let reader = reader.with_threads(threads);
                for vertices in asked {
                    let got = rows(reader.neighbors_of(&t, vertices).unwrap());
                    let want = one_by_one(&reader, &t, vertices);
                    assert_eq!(got, want, "{file_type:?} {t:?} {vertices:?}");
                }
                let (offsets, ids) = reader.read_csr(&t).unwrap();
                let csr = (offsets.to_vec(), ids.to_vec());
                assert_eq!(reader.neighbors_of(&t, &all).unwrap(), csr);
            }
        }
    }
}

#[test]
fn a_vertex_that_is_not_there_is_an_error_before_a_file_is_read() {
    let dir = tempfile::tempdir().unwrap();
    let info = graph(dir.path(), &FileType::Parquet);
    let t = AdjListType::OrderedBySource;
    let reader = EdgeReader::open(info.clone(), dir.path(), &t).unwrap();
    for vc in 0..5 {
        damage(dir.path(), info.offset_chunk_path(&t, vc).unwrap());
    }
    // 45 to 49 would be in the last vertex chunk
    for v in [45, 49, 50, u64::MAX] {
        let e = reader.neighbors_of(&t, &[1, v, 2]).unwrap_err().to_string();
        assert!(e.contains(&format!("vertex {v} ")), "{e}");
    }
}

#[test]
fn an_unordered_list_or_one_that_is_not_there_is_an_error() {
    let dir = tempfile::tempdir().unwrap();
    let mut info = graph(dir.path(), &FileType::Parquet);
    info.adj_lists.pop();
    let t = AdjListType::OrderedBySource;
    let reader = EdgeReader::open(info, dir.path(), &t).unwrap();
    for t in [
        AdjListType::OrderedByDest,
        AdjListType::UnorderedBySource,
        AdjListType::UnorderedByDest,
    ] {
        assert!(reader.neighbors_of(&t, &[1]).is_err(), "{t:?}");
        assert!(reader.neighbors_of(&t, &[]).is_err(), "{t:?}");
    }
}

/// The files that the call must not open are damaged first: to open one is an error.
#[test]
fn files_without_an_edge_asked_for_stay_closed() {
    for file_type in formats() {
        let dir = tempfile::tempdir().unwrap();
        let info = graph(dir.path(), &file_type);
        for t in BOTH {
            let reader = EdgeReader::open(info.clone(), dir.path(), &t).unwrap();
            // in the last of the four edge chunks with edges asked for
            let (_, begin, end) = reader.edge_range(&t, 35).unwrap();
            assert_eq!((begin, end), (28, 31));
            let vertices = [35, 1, 22];
            let want = one_by_one(&reader, &t, &vertices);

            let offsets = |vc| info.offset_chunk_path(&t, vc).unwrap();
            let edges = |vc, ec| info.adj_list_chunk_path(&t, vc, ec).unwrap();
            damage(dir.path(), offsets(1));
            damage(dir.path(), offsets(4));
            damage(dir.path(), edges(0, 1));
            damage(dir.path(), edges(1, 0));
            for ec in 0..3 {
                damage(dir.path(), edges(3, ec));
            }
            let reader = EdgeReader::open(info.clone(), dir.path(), &t).unwrap();
            let got = rows(reader.neighbors_of(&t, &vertices).unwrap());
            assert_eq!(got, want, "{file_type:?} {t:?}");
            // and a damaged one that is needed is an error, not fewer neighbours
            for v in [33, 11, 41] {
                let got = reader.neighbors_of(&t, &[35, v]);
                assert!(got.is_err(), "{file_type:?} {t:?} {v}: {got:?}");
            }
        }
    }
}

#[test]
fn a_missing_or_short_edge_chunk_is_an_error() {
    let t = AdjListType::OrderedBySource;
    for file_type in formats() {
        let dir = tempfile::tempdir().unwrap();
        let info = graph(dir.path(), &file_type);
        let here = Location::folder(dir.path());
        // the edges 24 to 31 of vertex chunk 3, cut to four: two of 33, then the two of 34
        let last = info.adj_list_chunk_path(&t, 3, 3).unwrap();
        let column = |ids: [i64; 4]| Arc::new(Int64Array::from(ids.to_vec())) as ArrayRef;
        let cut = RecordBatch::try_from_iter([
            (SRC_INDEX_COL, column([33, 33, 34, 34])),
            (DST_INDEX_COL, column([1, 2, 5, 6])),
        ]);
        here.write_chunk(
            &last,
            &file_type,
            &[cut.unwrap()],
            &WriterOptions::default(),
        )
        .unwrap();
        let open = || EdgeReader::open(info.clone(), dir.path(), &t).unwrap();
        assert_eq!(rows(open().neighbors_of(&t, &[34]).unwrap()), [[5, 6]]);
        assert!(open().neighbors_of(&t, &[34, 35]).is_err(), "{file_type:?}");
        std::fs::remove_file(dir.path().join(last)).unwrap();
        assert!(open().neighbors_of(&t, &[35]).is_err(), "{file_type:?}");
        assert!(open().neighbors_of(&t, &[31]).is_ok(), "{file_type:?}");
    }
}

#[test]
fn wrong_offsets_are_an_error() {
    let t = AdjListType::OrderedBySource;
    let dir = tempfile::tempdir().unwrap();
    let info = graph(dir.path(), &FileType::Parquet);
    let here = Location::folder(dir.path());
    let chunk = info.offset_chunk_path(&t, 0).unwrap();
    let try_with = |offsets: Vec<i64>, vertices: &[u64]| {
        let column = Arc::new(Int64Array::from(offsets)) as ArrayRef;
        let batch = RecordBatch::try_from_iter([(OFFSET_COL, column)]).unwrap();
        here.write_chunk(
            &chunk,
            &FileType::Parquet,
            &[batch],
            &WriterOptions::default(),
        )
        .unwrap();
        let reader = EdgeReader::open(info.clone(), dir.path(), &t).unwrap();
        reader.neighbors_of(&t, vertices)
    };
    let right = vec![0, 0, 1, 3, 6, 6, 7, 9, 12, 12, 13];
    assert_eq!(try_with(right.clone(), &[1, 2]).unwrap().0, [0, 1, 3]);
    for (slot, offset) in [(3, 0), (3, -1), (10, 40), (10, i64::MAX)] {
        let mut wrong = right.clone();
        wrong[slot] = offset;
        let got = try_with(wrong, &[2, 9]);
        assert!(got.is_err(), "row {slot} is {offset}: {got:?}");
    }
    assert!(try_with(right[..5].to_vec(), &[2, 9]).is_err(), "short");
}

/// An older writer makes no offset file where a vertex chunk has no edges.
#[test]
fn a_vertex_chunk_without_edges_and_offsets_gives_none() {
    let t = AdjListType::OrderedBySource;
    let dir = tempfile::tempdir().unwrap();
    let info = graph(dir.path(), &FileType::Parquet);
    let remove = |file: &Path| std::fs::remove_file(dir.path().join(file)).unwrap();
    remove(&info.offset_chunk_path(&t, 2).unwrap());
    let open = || EdgeReader::open(info.clone(), dir.path(), &t).unwrap();
    let got = rows(open().neighbors_of(&t, &[22, 7, 29]).unwrap());
    assert_eq!(got, [vec![], open().neighbors(&t, 7).unwrap(), vec![]]);
    // the count file must say so
    remove(&info.edge_count_path(&t, 2));
    assert!(open().neighbors_of(&t, &[22]).is_err());
}

#[test]
fn a_graph_without_vertices_has_no_neighbours() {
    let t = AdjListType::OrderedBySource;
    let dir = tempfile::tempdir().unwrap();
    let reader = EdgeReader::new(info(&FileType::Parquet), dir.path(), 0, 0);
    assert_eq!(reader.neighbors_of(&t, &[]).unwrap(), (vec![0], vec![]));
    assert!(reader.neighbors_of(&t, &[0]).is_err());
}
