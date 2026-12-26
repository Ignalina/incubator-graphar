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

//! What a program with an engine of its own takes from a vertex type: its files.

use parquetrotaryengine::FileHints;

use crate::{
    PropertyGroup, Result, VertexReader, location::ChunkFile,
    reader::edge_reader::engine::parquet_only,
};

impl VertexReader {
    /// The files of a property group, in the order of the vertices, as an engine takes them: with
    /// what the info files say of each.
    pub fn property_catalog(&self, group: &PropertyGroup) -> Result<Vec<(String, FileHints)>> {
        parquet_only(&group.file_type)?;
        let files = self.files(&[group], self.chunk_count())?;
        files.iter().flatten().map(ChunkFile::hinted).collect()
    }
}
