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

//! //! The info files of a graph, which are YAML: [`GraphInfo`], [`VertexInfo`] and [`EdgeInfo`], read,
//! //! written, and asked for the paths of the data files.

pub mod edge_info;
pub mod graph_info;
pub mod property;
pub mod version;
pub mod vertex_info;
pub(crate) mod yaml;

pub use edge_info::{AdjListInfo, EdgeInfo};
pub use graph_info::{ExtraInfo, GraphInfo};
pub use property::{Property, PropertyGroup};
pub use version::InfoVersion;
pub use vertex_info::VertexInfo;
/// An info file as YAML, in the form the readers of every GraphAr library take.
pub use yaml::to_string as to_yaml;

/// What is wrong when one of the chunk sizes of an info file, given with their names, is 0.
fn size_of_zero(sizes: &[(&str, u64)]) -> Option<String> {
    let (name, _) = sizes.iter().find(|(_, size)| *size == 0)?;
    Some(format!("`{name}` must be greater than 0"))
}
