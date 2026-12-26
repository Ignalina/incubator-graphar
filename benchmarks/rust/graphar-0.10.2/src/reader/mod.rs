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

//! The readers: [`VertexReader`] reads a vertex type and [`EdgeReader`] an edge type, from a folder or
//! from a store.

pub mod edge_reader;
pub(crate) mod scan;
pub mod vertex_reader;

pub use edge_reader::{EdgeChunkNumbers, EdgeReader};
pub use vertex_reader::{VertexChunkIter, VertexReader};

/// `batches`, read from the chunk `name`, when they have as many rows as the chunk must
/// hold. A damaged or cut chunk can decode without an error and give fewer.
pub(crate) fn whole(
    name: &str,
    rows: &std::ops::RangeInclusive<u64>,
    batches: Vec<arrow_array::RecordBatch>,
) -> crate::Result<Vec<arrow_array::RecordBatch>> {
    let got = batches.iter().map(|b| b.num_rows() as u64).sum();
    if rows.contains(&got) {
        return Ok(batches);
    }
    let (min, max) = (rows.start(), rows.end());
    let needed = if min == max {
        format!("{min}")
    } else {
        format!("{min} to {max}")
    };
    Err(crate::GraphArError::Other(format!(
        "{name}: {got} rows, {needed} needed"
    )))
}
