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

//! What a program with an engine of its own takes from a list: its files, and a CSR.

use parquetrotaryengine::{FileHints, ParquetRotaryEngine};

use super::{Csr, PART};
use crate::{
    AdjListType, EdgeReader, FileType, GraphArError, PropertyGroup, Result, cores::Load,
    engine::Batches, location::ChunkFile,
};

/// The files of a table with what the info files say of each.
type Files = Vec<(String, FileHints)>;

pub(in crate::reader) fn parquet_only(file_type: &FileType) -> Result<()> {
    match file_type {
        FileType::Parquet => Ok(()),
        other => Err(GraphArError::UnsupportedFileType(format!(
            "{other:?}: the engine reads Parquet"
        ))),
    }
}

impl EdgeReader {
    /// The files with the ends of the edges, of all vertex chunks in order, as an engine takes
    /// them.
    pub fn adj_list_catalog(&self, adj_type: &AdjListType) -> Result<Files> {
        self.parquet_list(adj_type)?;
        let chunks = self.all_adj_chunks(adj_type)?;
        chunks.iter().flatten().map(ChunkFile::hinted).collect()
    }

    /// The files with a property group of the edges, of all vertex chunks in order.
    pub fn property_catalog(&self, adj_type: &AdjListType, group: &PropertyGroup) -> Result<Files> {
        parquet_only(&group.file_type)?;
        let parts = Load::even(self.vertex_chunk_count(adj_type) as usize, PART);
        let chunks = self.par_map(parts, |vc| self.property_chunks(adj_type, group, vc as u64))?;
        chunks.iter().flatten().map(ChunkFile::hinted).collect()
    }

    /// An error when the list is not in Parquet.
    fn parquet_list(&self, adj_type: &AdjListType) -> Result<()> {
        let info = self.info.get_adj_list_info(adj_type).ok_or_else(|| {
            GraphArError::AdjListTypeNotConfigured(adj_type.dir_name().to_string())
        })?;
        parquet_only(&info.file_type)
    }

    /// [`read_csr`](Self::read_csr) of an ordered list of Parquet chunks, read by `engine`.
    pub fn read_csr_by(
        &self,
        engine: &mut ParquetRotaryEngine,
        adj_type: &AdjListType,
    ) -> Result<Csr> {
        if !adj_type.is_ordered() {
            let what = "offsets only exist for ordered adjacency lists";
            return Err(GraphArError::Other(what.into()));
        }
        self.parquet_list(adj_type)?;
        self.ordered_csr(adj_type, |tables| {
            let location = &self.location;
            let read = location.read_tables_by(engine, tables, Batches::OfTables)?;
            Ok(Some(read))
        })
    }
}

#[cfg(test)]
mod tests {
    use parquetrotaryengine::{Options, ParquetRotaryEngine, SMALL};

    use crate::{
        AdjListInfo, AdjListType, Edge, EdgeInfo, EdgeReader, EdgesBuilder, FileType, GraphInfo,
    };

    fn list(aligned_by: &str) -> AdjListInfo {
        AdjListInfo {
            ordered: true,
            aligned_by: aligned_by.into(),
            file_type: FileType::Parquet,
            prefix: None,
        }
    }

    fn same(
        engine: &mut ParquetRotaryEngine,
        reader: &EdgeReader,
        t: &AdjListType,
    ) -> (usize, usize) {
        let want = reader.read_csr(t).unwrap();
        let got = reader.read_csr_by(engine, t).unwrap();
        assert!(got.0[..] == want.0[..] && got.1[..] == want.1[..]);
        (want.0.len() - 1, want.1.len())
    }

    fn numbers() -> impl FnMut(u64) -> i64 {
        let mut x = 0x9e37_79b9_7f4a_7c15u64;
        move |below| {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            (x % below) as i64
        }
    }

    /// Small chunks, vertex chunks without an edge, no edge at all; by source and by
    /// destination.
    #[test]
    fn a_csr_of_small_chunks_is_that_of_read_csr() {
        let mut next = numbers();
        let mut engine = ParquetRotaryEngine::new(Options::default());
        for (n, edges, vertex_chunk, edge_chunk) in [
            (40, 0, 7, 3),
            (1, 5, 1, 2),
            (40, 3, 3, 100),
            (100, 900, 8, 5),
            (999, 5000, 100, 64),
        ] {
            for t in [AdjListType::OrderedBySource, AdjListType::OrderedByDest] {
                let dir = tempfile::tempdir().unwrap();
                let by = if t.aligned_by_src() { "src" } else { "dst" };
                let info =
                    EdgeInfo::new("a", "e", "a", edge_chunk, vertex_chunk, vertex_chunk, true)
                        .with_adj_list(list(by));
                let mut b = EdgesBuilder::new(info.clone(), dir.path(), t.clone(), n);
                for _ in 0..edges {
                    b.add_edge(Edge::new(next(n), next(n)));
                }
                b.dump().unwrap();
                let reader = EdgeReader::new(info, dir.path(), n, n);
                assert_eq!(same(&mut engine, &reader, &t), (n as usize, edges));
            }
        }
    }

    /// One edge chunk larger than [`SMALL`], cut at its row groups, beside small ones.
    #[test]
    fn a_csr_of_a_large_chunk_is_that_of_read_csr() {
        let mut next = numbers();
        let dir = tempfile::tempdir().unwrap();
        let (n, edges, t) = (1u64 << 40, 1_300_000, AdjListType::OrderedBySource);
        let info = EdgeInfo::new("a", "e", "a", 1 << 21, 1 << 10, 1 << 10, true)
            .with_adj_list(list("src"));
        let sources = 1 << 11;
        let mut b = EdgesBuilder::new(info.clone(), dir.path(), t.clone(), sources);
        for i in 0..edges {
            // nearly all edges in the first of two vertex chunks
            let source = if i % 50 == 0 { sources } else { sources / 2 };
            b.add_edge(Edge::new(next(source), next(n)));
        }
        b.dump().unwrap();
        let reader = EdgeReader::new(info, dir.path(), sources, n);
        let files = reader.adj_list_catalog(&t).unwrap();
        let large = files.iter().filter(|(_, hints)| hints.size > Some(SMALL));
        assert_eq!((files.len(), large.count()), (2, 1));
        let mut engine = ParquetRotaryEngine::new(Options::default());
        assert_eq!(same(&mut engine, &reader, &t), (sources as usize, edges));
    }

    /// Every ordered list of Parquet chunks in the upstream test data.
    #[test]
    fn a_csr_of_the_upstream_data_is_that_of_read_csr() {
        let Some(root) = crate::tests::upstream_testing_dir() else {
            return;
        };
        let mut engine = ParquetRotaryEngine::new(Options::default());
        let (mut folders, mut lists) = (vec![root], 0);
        while let Some(folder) = folders.pop() {
            for entry in std::fs::read_dir(&folder).unwrap() {
                let path = entry.unwrap().path();
                if path.is_dir() {
                    folders.push(path);
                    continue;
                }
                if !path.to_string_lossy().ends_with(".graph.yml") {
                    continue;
                }
                let Ok(graph) = GraphInfo::load(&path) else {
                    continue;
                };
                let Ok(edges) = graph.all_edge_infos(&folder) else {
                    continue;
                };
                for info in edges {
                    for list in &info.adj_lists {
                        let Ok(t) = list.adj_list_type() else {
                            continue;
                        };
                        if !t.is_ordered() || list.file_type != FileType::Parquet {
                            continue;
                        }
                        let Ok(reader) = EdgeReader::open(info.clone(), &folder, &t) else {
                            continue;
                        };
                        if reader.read_csr(&t).is_ok() {
                            same(&mut engine, &reader, &t);
                            lists += 1;
                        }
                    }
                }
            }
        }
        assert!(lists > 3, "{lists} lists");
    }
}
