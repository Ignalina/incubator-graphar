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

//! A vertex type written by an engine of the caller.

use arrow_array::RecordBatch;
use parquetrotaryengine::{ParquetRotaryEngine, Written};

use crate::{Result, VertexWriter, writer::engine::write_files_by};

impl VertexWriter {
    /// [`write_table`](Self::write_table) with the Parquet files written by `engine`: the same files
    /// with the same bytes. Also returns what the run did. When the engine has other work the files
    /// are written one by one, and [`Written::files`] is 0.
    pub fn write_table_by(
        &self,
        engine: &mut ParquetRotaryEngine,
        table: &RecordBatch,
    ) -> Result<(u64, Written)> {
        let files = self.ready_table(table)?;
        self.begin_whole(files.iter())?;
        let (place, options) = (&self.location, &self.options);
        let written = write_files_by(engine, place, &files, options, self.threads)?;
        Ok((table.num_rows() as u64, written))
    }
}
