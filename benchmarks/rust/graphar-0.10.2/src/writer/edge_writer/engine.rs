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

//! An adjacency list written by an engine of the caller.

use arrow_array::RecordBatch;
use parquetrotaryengine::{ParquetRotaryEngine, Written};

use super::sort::Crew;
use crate::{EdgeWriter, Result, writer::engine::write_files_by};

impl EdgeWriter {
    /// [`write_table`](Self::write_table) with the Parquet files written by `engine`, and a list of
    /// 1048576 edges or more sorted on its threads: the same files with the same bytes. Also returns
    /// what the run did. When the engine has other work the files are written one by one, and
    /// [`Written::files`] is 0.
    pub fn write_table_by(
        &self,
        engine: &mut ParquetRotaryEngine,
        edges: &RecordBatch,
        vertex_count: u64,
    ) -> Result<(u64, Written)> {
        self.list()?;
        let (cores, threads) = (self.location.cores(), self.threads);
        let (pool, workers) = (engine.pool(), engine.workers());
        let crew = Crew {
            cores,
            threads,
            lent: Some((&*pool, workers)),
        };
        let sorted = self.sorted_by(&crew, edges, 0..vertex_count)?;
        let files = self.ready_table(&sorted, vertex_count)?;
        self.begin_whole(files.iter())?;
        let written = write_files_by(engine, &self.location, &files, &self.options, threads)?;
        Ok((self.close(files, sorted), written))
    }
}
