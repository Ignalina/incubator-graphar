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

//! //! The info file of an edge type, its adjacency lists, and the paths of its data files.

use serde::{Deserialize, Deserializer, Serialize, Serializer};
use std::path::PathBuf;

use crate::{
    error::{GraphArError, Result},
    metadata::property::{Property, PropertyGroup},
    types::{AdjListType, FileType},
};

pub const DEFAULT_EDGE_CHUNK_SIZE: u64 = 4_194_304; // 2^22

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AdjListInfo {
    pub ordered: bool,
    pub aligned_by: String,
    pub file_type: FileType,
    /// Relative prefix for adjacency list data files.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub prefix: Option<String>,
}

impl AdjListInfo {
    pub fn new(adj_type: &AdjListType, file_type: FileType) -> Self {
        let aligned_by = if adj_type.aligned_by_src() {
            "src"
        } else {
            "dst"
        };
        Self {
            ordered: adj_type.is_ordered(),
            aligned_by: aligned_by.into(),
            file_type,
            prefix: None,
        }
    }

    pub fn adj_list_type(&self) -> Result<AdjListType> {
        AdjListType::try_from((
            if self.ordered { "true" } else { "false" },
            self.aligned_by.as_str(),
        ))
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(remote = "Self")]
pub struct EdgeInfo {
    pub src_type: String,
    pub edge_type: String,
    pub dst_type: String,
    pub chunk_size: u64,
    pub src_chunk_size: u64,
    pub dst_chunk_size: u64,
    #[serde(default)]
    pub directed: bool,
    /// Relative path prefix for data files. Without one in the info file it is
    /// `<src>_<edge>_<dst>/`, as in GraphAr C++.
    #[serde(default)]
    pub prefix: String,
    #[serde(default)]
    pub adj_lists: Vec<AdjListInfo>,
    #[serde(default)]
    pub property_groups: Vec<PropertyGroup>,
    #[serde(
        default = "super::vertex_info::default_version",
        deserialize_with = "super::version::known"
    )]
    pub version: String,
}

impl Serialize for EdgeInfo {
    fn serialize<S: Serializer>(&self, s: S) -> std::result::Result<S::Ok, S::Error> {
        EdgeInfo::serialize(self, s)
    }
}

impl<'de> Deserialize<'de> for EdgeInfo {
    fn deserialize<D: Deserializer<'de>>(d: D) -> std::result::Result<Self, D::Error> {
        let mut info = EdgeInfo::deserialize(d)?;
        if info.prefix.is_empty() {
            info.prefix = format!("{}_{}_{}/", info.src_type, info.edge_type, info.dst_type);
        }
        let sizes = [
            ("chunk_size", info.chunk_size),
            ("src_chunk_size", info.src_chunk_size),
            ("dst_chunk_size", info.dst_chunk_size),
        ];
        let wrong = super::size_of_zero(&sizes)
            .or_else(|| super::version::unknown_type(&info.version, &info.property_groups));
        match wrong {
            Some(what) => Err(serde::de::Error::custom(what)),
            None => Ok(info),
        }
    }
}

impl EdgeInfo {
    pub fn new(
        src_type: impl Into<String>,
        edge_type: impl Into<String>,
        dst_type: impl Into<String>,
        chunk_size: u64,
        src_chunk_size: u64,
        dst_chunk_size: u64,
        directed: bool,
    ) -> Self {
        let (src, edge, dst) = (src_type.into(), edge_type.into(), dst_type.into());
        let prefix = format!("edge/{}_{}_{}/", src, edge, dst);
        Self {
            src_type: src,
            edge_type: edge,
            dst_type: dst,
            chunk_size,
            src_chunk_size,
            dst_chunk_size,
            directed,
            prefix,
            adj_lists: Vec::new(),
            property_groups: Vec::new(),
            version: super::vertex_info::GAR_VERSION.to_string(),
        }
    }

    pub fn with_adj_list(mut self, info: AdjListInfo) -> Self {
        self.adj_lists.push(info);
        self
    }

    /// Whether `group` is one of its property groups.
    pub fn has_property_group(&self, group: &PropertyGroup) -> bool {
        self.property_groups.contains(group)
    }

    pub fn with_property_group(mut self, group: PropertyGroup) -> Self {
        self.property_groups.push(group);
        self
    }

    /// Vertex chunk size of the side `adj_type` is aligned by.
    pub fn vertex_chunk_size(&self, adj_type: &AdjListType) -> u64 {
        if adj_type.aligned_by_src() {
            self.src_chunk_size
        } else {
            self.dst_chunk_size
        }
    }

    /// The vertices of a full vertex chunk of `adj_type` and the edges of a full edge chunk. An
    /// error when one is 0, which an info that is built in code can have.
    #[cfg(feature = "spec")]
    pub(crate) fn checked_sizes(&self, adj_type: &AdjListType) -> Result<(u64, u64)> {
        match (self.vertex_chunk_size(adj_type), self.chunk_size) {
            (0, _) | (_, 0) => Err(GraphArError::Other("chunk sizes must be > 0".into())),
            sizes => Ok(sizes),
        }
    }

    /// The number of vertex chunks of a list whose aligned side has `vertex_count` vertices.
    pub fn vertex_chunk_count(&self, adj_type: &AdjListType, vertex_count: u64) -> u64 {
        vertex_count.div_ceil(self.vertex_chunk_size(adj_type).max(1))
    }

    /// The property called `name`.
    pub fn property(&self, name: &str) -> Option<&Property> {
        let all = self.property_groups.iter().flat_map(|g| &g.properties);
        all.into_iter().find(|p| p.name == name)
    }

    /// Take the property group `group` out.
    pub fn without_property_group(mut self, group: &PropertyGroup) -> Result<Self> {
        let at = self.property_groups.iter().position(|g| g == group);
        let at = at.ok_or_else(|| {
            let what = format!("there is no property group `{}`", group.dir_name());
            GraphArError::Other(what)
        })?;
        self.property_groups.remove(at);
        Ok(self)
    }

    /// Read an info file from its text.
    pub fn from_yaml(text: &str) -> Result<Self> {
        super::yaml::from_str(text)
    }

    /// The text of the info file.
    pub fn to_yaml(&self) -> Result<String> {
        super::yaml::to_string(self)
    }

    /// Take the adjacency list `adj_type` out.
    pub fn without_adj_list(mut self, adj_type: &AdjListType) -> Result<Self> {
        let is = |a: &AdjListInfo| a.adj_list_type().is_ok_and(|t| t == *adj_type);
        let at = self.adj_lists.iter().position(is).ok_or_else(|| {
            GraphArError::AdjListTypeNotConfigured(adj_type.dir_name().to_string())
        })?;
        self.adj_lists.remove(at);
        Ok(self)
    }

    /// The folder of an adjacency list.
    pub(crate) fn list_path(&self, adj_type: &AdjListType) -> PathBuf {
        PathBuf::from(&self.prefix).join(self.adj_list_dir(adj_type))
    }

    /// The folder of the ends of the edges of a list.
    pub fn adj_list_path(&self, adj_type: &AdjListType) -> PathBuf {
        self.list_path(adj_type).join("adj_list")
    }

    /// The folder of the offsets of an ordered list.
    pub fn offset_path(&self, adj_type: &AdjListType) -> PathBuf {
        self.list_path(adj_type).join("offset")
    }

    /// The folder of a property group in a list.
    pub fn group_path(&self, adj_type: &AdjListType, group: &PropertyGroup) -> PathBuf {
        self.list_path(adj_type).join(group.dir_name())
    }

    pub fn get_adj_list_info(&self, adj_type: &AdjListType) -> Option<&AdjListInfo> {
        self.adj_lists
            .iter()
            .find(|a| a.adj_list_type().ok().as_ref() == Some(adj_type))
    }

    /// The folder of an adjacency list under the edge type's prefix: the prefix the list
    /// gives, else its name (`ordered_by_source/`, ...), as in GraphAr C++.
    pub fn adj_list_dir(&self, adj_type: &AdjListType) -> String {
        let given = self
            .get_adj_list_info(adj_type)
            .and_then(|a| a.prefix.clone());
        given.unwrap_or_else(|| format!("{}/", adj_type.dir_name()))
    }

    /// Path of a file with the ends of edges: the chunk `edge_chunk` of the part of the vertex chunk
    /// `vertex_chunk`.
    pub fn adj_list_chunk_path(
        &self,
        adj_type: &AdjListType,
        vertex_chunk: u64,
        edge_chunk: u64,
    ) -> Result<PathBuf> {
        self.get_adj_list_info(adj_type).ok_or_else(|| {
            GraphArError::AdjListTypeNotConfigured(adj_type.dir_name().to_string())
        })?;
        Ok(PathBuf::from(&self.prefix)
            .join(self.adj_list_dir(adj_type))
            .join("adj_list")
            .join(format!("part{vertex_chunk}"))
            .join(format!("chunk{edge_chunk}")))
    }

    /// Path to the offset chunk for a given vertex chunk (ordered adj lists only).
    pub fn offset_chunk_path(&self, adj_type: &AdjListType, vertex_chunk: u64) -> Result<PathBuf> {
        self.get_adj_list_info(adj_type).ok_or_else(|| {
            GraphArError::AdjListTypeNotConfigured(adj_type.dir_name().to_string())
        })?;
        if !adj_type.is_ordered() {
            return Err(GraphArError::Other(
                "offset files only exist for ordered adjacency lists".into(),
            ));
        }
        Ok(PathBuf::from(&self.prefix)
            .join(self.adj_list_dir(adj_type))
            .join("offset")
            .join(format!("chunk{vertex_chunk}")))
    }

    /// Path of the adjacency list's `vertex_count` file (vertex count of the
    /// aligned side).
    pub fn vertex_count_path(&self, adj_type: &AdjListType) -> PathBuf {
        self.list_file(adj_type, crate::general_params::VERTEX_COUNT_FILE)
    }

    /// Path of the `edge_count<N>` file of the vertex chunk `vertex_chunk`.
    pub fn edge_count_path(&self, adj_type: &AdjListType, vertex_chunk: u64) -> PathBuf {
        let name = crate::general_params::EDGE_COUNT_FILE_PREFIX;
        let mut path = self.list_file(adj_type, name);
        path.as_mut_os_string().push(vertex_chunk.to_string());
        path
    }

    /// The file `name` of a list, in one allocation: a graph has one count file for each vertex
    /// chunk.
    fn list_file(&self, adj_type: &AdjListType, name: &str) -> PathBuf {
        /// The digits of the largest number after a name.
        const DIGITS: usize = 20;
        let given = self.get_adj_list_info(adj_type);
        let given = given.and_then(|a| a.prefix.as_deref());
        let dir = given.unwrap_or(adj_type.dir_name());
        let separators = 2;
        let size = self.prefix.len() + dir.len() + name.len() + separators + DIGITS;
        let mut path = PathBuf::with_capacity(size);
        path.extend([self.prefix.as_str(), dir, name]);
        path
    }

    /// Path to an edge property group chunk file.
    pub fn property_chunk_path(
        &self,
        adj_type: &AdjListType,
        group: &PropertyGroup,
        vertex_chunk: u64,
        edge_chunk: u64,
    ) -> PathBuf {
        PathBuf::from(&self.prefix)
            .join(self.adj_list_dir(adj_type))
            .join(group.dir_name())
            .join(format!("part{vertex_chunk}"))
            .join(format!("chunk{edge_chunk}"))
    }

    pub fn find_property_group(&self, property_name: &str) -> Option<&PropertyGroup> {
        self.property_groups
            .iter()
            .find(|g| g.has_property(property_name))
    }

    pub fn load(path: impl AsRef<std::path::Path>) -> Result<Self> {
        let content = std::fs::read_to_string(path)?;
        super::yaml::from_str(&content)
    }

    pub fn save(&self, path: impl AsRef<std::path::Path>) -> Result<()> {
        let content = super::yaml::to_string(self)?;
        std::fs::write(path, content)?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use std::path::Path;

    use super::{AdjListInfo, EdgeInfo};
    use crate::types::{AdjListType, FileType};

    #[test]
    fn the_count_files_are_in_the_folder_of_the_list() {
        let t = AdjListType::OrderedBySource;
        for (given, dir) in [
            (None, "ordered_by_source"),
            (Some("mine/"), "mine"),
            (Some("a/b"), "a/b"),
        ] {
            let mut list = AdjListInfo::new(&t, FileType::Parquet);
            list.prefix = given.map(String::from);
            let mut info = EdgeInfo::new("a", "e", "b", 1, 1, 1, true).with_adj_list(list);
            for prefix in ["edge/a_e_b/", "x", ""] {
                info.prefix = prefix.into();
                let at = Path::new(prefix).join(dir);
                assert_eq!(info.vertex_count_path(&t), at.join("vertex_count"));
                for (chunk, name) in [
                    (0, "edge_count0"),
                    (u64::MAX, "edge_count18446744073709551615"),
                ] {
                    assert_eq!(info.edge_count_path(&t, chunk), at.join(name));
                }
                // a list the type does not have is named by its usual folder
                let other = AdjListType::OrderedByDest;
                let at = Path::new(prefix).join("ordered_by_dest/vertex_count");
                assert_eq!(info.vertex_count_path(&other), at);
            }
        }
    }
}
