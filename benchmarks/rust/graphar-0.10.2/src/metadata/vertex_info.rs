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

//! //! The info file of a vertex type, and the paths of its data files.

use serde::{Deserialize, Deserializer, Serialize, Serializer};
use std::path::PathBuf;

use crate::{
    error::{GraphArError, Result},
    metadata::property::{Property, PropertyGroup},
};

pub const DEFAULT_VERTEX_CHUNK_SIZE: u64 = 262_144; // 2^18
pub const GAR_VERSION: &str = "gar/v1";

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(remote = "Self")]
pub struct VertexInfo {
    /// The name of the vertex type.
    #[serde(rename = "type")]
    pub vertex_type: String,
    pub chunk_size: u64,
    /// Relative path prefix for data files. Without one in the info file it is `<type>/`, as
    /// in GraphAr C++.
    #[serde(default)]
    pub prefix: String,
    /// The labels a vertex of this type can have, beside its type.
    #[serde(default)]
    pub labels: Vec<String>,
    #[serde(default)]
    pub property_groups: Vec<PropertyGroup>,
    #[serde(
        default = "default_version",
        deserialize_with = "super::version::known"
    )]
    pub version: String,
}

impl Serialize for VertexInfo {
    fn serialize<S: Serializer>(&self, s: S) -> std::result::Result<S::Ok, S::Error> {
        VertexInfo::serialize(self, s)
    }
}

impl<'de> Deserialize<'de> for VertexInfo {
    fn deserialize<D: Deserializer<'de>>(d: D) -> std::result::Result<Self, D::Error> {
        let mut info = VertexInfo::deserialize(d)?;
        if info.prefix.is_empty() {
            info.prefix = format!("{}/", info.vertex_type);
        }
        let wrong = super::size_of_zero(&[("chunk_size", info.chunk_size)])
            .or_else(|| super::version::unknown_type(&info.version, &info.property_groups));
        match wrong {
            Some(what) => Err(serde::de::Error::custom(what)),
            None => Ok(info),
        }
    }
}

pub fn default_version() -> String {
    GAR_VERSION.to_string()
}

impl VertexInfo {
    pub fn new(vertex_type: impl Into<String>, chunk_size: u64) -> Self {
        let vertex_type = vertex_type.into();
        let prefix = format!("vertex/{}/", vertex_type);
        Self {
            vertex_type,
            chunk_size,
            prefix,
            labels: Vec::new(),
            property_groups: Vec::new(),
            version: GAR_VERSION.to_string(),
        }
    }

    /// Whether `group` is one of its property groups.
    pub fn has_property_group(&self, group: &PropertyGroup) -> bool {
        self.property_groups.contains(group)
    }

    pub fn with_property_group(mut self, group: PropertyGroup) -> Self {
        self.property_groups.push(group);
        self
    }

    pub fn with_labels<S: Into<String>>(mut self, labels: impl IntoIterator<Item = S>) -> Self {
        self.labels = labels.into_iter().map(Into::into).collect();
        self
    }

    /// Number of chunks needed for `vertex_count` vertices.
    pub fn chunk_count(&self, vertex_count: u64) -> u64 {
        vertex_count.div_ceil(self.chunk_size.max(1))
    }

    /// The vertices of a full chunk. An error for 0, which an info that is built in code can have.
    pub(crate) fn checked_chunk_size(&self) -> Result<u64> {
        match self.chunk_size {
            0 => Err(GraphArError::Other("chunk_size must be > 0".into())),
            size => Ok(size),
        }
    }

    /// The folder of a property group.
    pub fn group_path(&self, group: &PropertyGroup) -> PathBuf {
        PathBuf::from(&self.prefix).join(group.dir_name())
    }

    /// Path to a specific vertex property chunk file (no leading slash). Chunk
    /// files carry no extension, as in the upstream layout.
    pub fn chunk_path(&self, group: &PropertyGroup, chunk_index: u64) -> PathBuf {
        PathBuf::from(&self.prefix)
            .join(group.dir_name())
            .join(format!("chunk{chunk_index}"))
    }

    /// Path of a label chunk: a Parquet file with one boolean column per label.
    pub fn label_chunk_path(&self, chunk_index: u64) -> PathBuf {
        PathBuf::from(&self.prefix)
            .join(crate::general_params::LABELS_DIR)
            .join(format!("chunk{chunk_index}"))
    }

    /// Path of the `vertex_count` file (8-byte little-endian int64).
    pub fn vertex_count_path(&self) -> PathBuf {
        PathBuf::from(&self.prefix).join(crate::general_params::VERTEX_COUNT_FILE)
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

    pub fn find_property_group(&self, property_name: &str) -> Option<&PropertyGroup> {
        self.property_groups
            .iter()
            .find(|g| g.has_property(property_name))
    }

    pub fn primary_key_group(&self) -> Option<&PropertyGroup> {
        self.property_groups
            .iter()
            .find(|g| g.primary_key().is_some())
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

    pub fn validate(&self) -> Result<()> {
        if self.vertex_type.is_empty() {
            return Err(GraphArError::MissingField("type".into()));
        }
        self.checked_chunk_size()?;
        super::InfoVersion::parse(&self.version)?;
        Ok(())
    }
}
