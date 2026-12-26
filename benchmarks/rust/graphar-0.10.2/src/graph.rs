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

//! A whole graph, opened by its graph file: its types by name, and the readers, writers and
//! builders of each.
//!
//! ```no_run
//! use graphar::{AdjListType, Graph, property};
//!
//! # fn main() -> graphar::Result<()> {
//! let graph = Graph::open("s3://bucket/graphs/social/social.graph.yml")?;
//! let old = graph.vertices("person")?.vertices_where(&property("age").gt(30))?;
//! let t = AdjListType::OrderedBySource;
//! let friends = graph.edges("person", "knows", "person", &t)?.neighbors(&t, old[0])?;
//! # Ok(()) }
//! ```

use std::path::Path;

use crate::{
    error::{GraphArError, Result},
    location::{IntoLocation, Location},
    metadata::{EdgeInfo, GraphInfo, InfoVersion, VertexInfo},
    reader::{EdgeReader, VertexReader},
    types::AdjListType,
    validate::{Severity, ValidationIssue, check_edge_info, check_vertex_info, twice},
    writer::{EdgeWriter, EdgesBuilder, VertexWriter, VerticesBuilder},
};

/// A graph: the [`GraphInfo`] of its graph file with the info of every type in it, and where
/// its data is.
#[derive(Clone)]
pub struct Graph {
    /// Its `vertices` and `edges` name the files of `vertices` and `edges` here, in order.
    info: GraphInfo,
    vertices: Vec<VertexInfo>,
    edges: Vec<EdgeInfo>,
    /// The name of the graph file.
    file: String,
    /// Where the info files are.
    home: Location,
    /// Where the data is: the prefix of the graph, seen from `home`.
    data: Location,
}

impl Graph {
    /// A graph with no types yet, whose files are at `location`.
    pub fn new(name: impl Into<String>, location: impl IntoLocation) -> Self {
        let info = GraphInfo::new(name, "");
        let home = location.into_location();
        Self {
            file: format!("{}.graph.yml", info.name),
            info,
            vertices: Vec::new(),
            edges: Vec::new(),
            data: home.clone(),
            home,
        }
    }

    /// Open a graph by its graph file, a path or a URL
    /// (see [`ChunkStore::from_url`](crate::storage::ChunkStore::from_url)).
    pub fn open(graph_file: impl AsRef<Path>) -> Result<Self> {
        let (location, file) = place_of(graph_file.as_ref())?;
        Self::open_at(location, &file)
    }

    /// Open a graph by the name of its graph file in `location`.
    pub fn open_at(location: impl IntoLocation, graph_file: &str) -> Result<Self> {
        let home = location.into_location();
        let info: GraphInfo = home.read_info(graph_file)?;
        let vertices = info.vertices.iter().map(|f| home.read_info(f));
        let edges = info.edges.iter().map(|f| home.read_info(f));
        Ok(Self {
            vertices: vertices.collect::<Result<_>>()?,
            edges: edges.collect::<Result<_>>()?,
            file: graph_file.to_string(),
            data: home.join(&info.prefix)?,
            home,
            info,
        })
    }

    pub fn name(&self) -> &str {
        &self.info.name
    }

    /// The graph file: labels, version, extra info and the names of the info files.
    pub fn info(&self) -> &GraphInfo {
        &self.info
    }

    /// Where the data is.
    pub fn location(&self) -> &Location {
        &self.data
    }

    /// Every vertex type, in the order of the graph file.
    pub fn vertex_infos(&self) -> impl Iterator<Item = &VertexInfo> {
        self.vertices.iter()
    }

    /// Every edge type, in the order of the graph file.
    pub fn edge_infos(&self) -> impl Iterator<Item = &EdgeInfo> {
        self.edges.iter()
    }

    /// The place of a vertex type among [`vertex_infos`](Self::vertex_infos).
    pub fn vertex_index(&self, vertex_type: &str) -> Option<usize> {
        let mut all = self.vertices.iter();
        all.position(|v| v.vertex_type == vertex_type)
    }

    /// The place of an edge type among [`edge_infos`](Self::edge_infos).
    pub fn edge_index(&self, src: &str, edge: &str, dst: &str) -> Option<usize> {
        let mut all = self.edges.iter();
        all.position(|e| e.src_type == src && e.edge_type == edge && e.dst_type == dst)
    }

    pub fn vertex_info(&self, vertex_type: &str) -> Option<&VertexInfo> {
        self.vertex_index(vertex_type).map(|i| &self.vertices[i])
    }

    pub fn edge_info(&self, src: &str, edge: &str, dst: &str) -> Option<&EdgeInfo> {
        self.edge_index(src, edge, dst).map(|i| &self.edges[i])
    }

    /// Add a vertex type, whose info file is `<type>.vertex.yml`.
    pub fn with_vertex_type(mut self, info: VertexInfo) -> Result<Self> {
        let ty = &info.vertex_type;
        if self.vertex_index(ty).is_some() {
            let what = format!("the graph has a vertex type `{ty}`");
            return Err(GraphArError::Other(what));
        }
        self.info.vertices.push(format!("{ty}.vertex.yml"));
        self.vertices.push(info);
        Ok(self)
    }

    /// Add an edge type, whose info file is `<src>_<edge>_<dst>.edge.yml`.
    pub fn with_edge_type(mut self, info: EdgeInfo) -> Result<Self> {
        let (src, edge, dst) = (&info.src_type, &info.edge_type, &info.dst_type);
        if self.edge_index(src, edge, dst).is_some() {
            let what = format!("the graph has an edge type `{src}_{edge}_{dst}`");
            return Err(GraphArError::Other(what));
        }
        self.info.edges.push(format!("{src}_{edge}_{dst}.edge.yml"));
        self.edges.push(info);
        Ok(self)
    }

    /// Take a vertex type out of the graph; its files stay where they are.
    pub fn without_vertex_type(mut self, vertex_type: &str) -> Result<Self> {
        let at = self
            .vertex_index(vertex_type)
            .ok_or_else(|| GraphArError::VertexTypeNotFound(vertex_type.to_string()))?;
        self.info.vertices.remove(at);
        self.vertices.remove(at);
        Ok(self)
    }

    /// Take an edge type out of the graph; its files stay where they are.
    pub fn without_edge_type(mut self, src: &str, edge: &str, dst: &str) -> Result<Self> {
        let at = self.edge_index(src, edge, dst);
        let at = at.ok_or_else(|| no_edge_type(src, edge, dst))?;
        self.info.edges.remove(at);
        self.edges.remove(at);
        Ok(self)
    }

    /// The labels of the graph itself.
    pub fn with_labels<L: Into<String>>(mut self, labels: impl IntoIterator<Item = L>) -> Self {
        self.info.labels = labels.into_iter().map(Into::into).collect();
        self
    }

    pub fn with_extra_info(mut self, key: impl Into<String>, value: impl Into<String>) -> Self {
        self.info = self.info.with_extra_info(key, value);
        self
    }

    /// The same graph with another text in its graph file.
    pub(crate) fn with_info(self, info: GraphInfo) -> Self {
        Self { info, ..self }
    }

    /// What is wrong in the info files, without a look at the data.
    pub fn check(&self) -> Vec<ValidationIssue> {
        let mut issues = Vec::new();
        if self.info.name.is_empty() {
            issues.push(ValidationIssue::error("graph `name` must not be empty"));
        }
        if let Err(e) = InfoVersion::parse(&self.info.version) {
            issues.push(ValidationIssue::error(format!("graph `version`: {e}")));
        }
        issues.extend(self.vertices.iter().flat_map(check_vertex_info));
        issues.extend(self.edges.iter().flat_map(check_edge_info));
        for (i, VertexInfo { vertex_type, .. }) in self.vertices.iter().enumerate() {
            if self.vertex_index(vertex_type) != Some(i) {
                issues.push(ValidationIssue::error(twice("vertex", vertex_type)));
            }
        }
        for (i, info) in self.edges.iter().enumerate() {
            let (src, edge, dst) = (&info.src_type, &info.edge_type, &info.dst_type);
            if self.edge_index(src, edge, dst) != Some(i) {
                let name = format!("{src}_{edge}_{dst}");
                issues.push(ValidationIssue::error(twice("edge", &name)));
            }
        }
        issues
    }

    /// Write the graph file and the info file of every type. Nothing is written when
    /// [`check`](Self::check) finds an error.
    pub fn save(&self) -> Result<()> {
        let errors = self.check().into_iter();
        let errors: Vec<_> = errors
            .filter(|i| i.severity == Severity::Error)
            .map(|i| i.to_string())
            .collect();
        if !errors.is_empty() {
            return Err(GraphArError::Other(errors.join("; ")));
        }
        for (file, info) in self.info.vertices.iter().zip(&self.vertices) {
            self.home.write_info(file, info)?;
        }
        for (file, info) in self.info.edges.iter().zip(&self.edges) {
            self.home.write_info(file, info)?;
        }
        self.home.write_info(&self.file, &self.info)
    }

    fn vertex_type(&self, vertex_type: &str) -> Result<VertexInfo> {
        let info = self.vertex_info(vertex_type).cloned();
        info.ok_or_else(|| GraphArError::VertexTypeNotFound(vertex_type.to_string()))
    }

    fn edge_type(&self, src: &str, edge: &str, dst: &str) -> Result<EdgeInfo> {
        let info = self.edge_info(src, edge, dst).cloned();
        info.ok_or_else(|| no_edge_type(src, edge, dst))
    }

    /// The vertices of a type.
    pub fn vertices(&self, vertex_type: &str) -> Result<VertexReader> {
        VertexReader::open(self.vertex_type(vertex_type)?, self.data.clone())
    }

    /// The edges of a type, read through the list `adj_type`.
    pub fn edges(
        &self,
        src: &str,
        edge: &str,
        dst: &str,
        adj_type: &AdjListType,
    ) -> Result<EdgeReader> {
        EdgeReader::open(self.edge_type(src, edge, dst)?, self.data.clone(), adj_type)
    }

    /// Writes the vertices of a type from tables.
    pub fn vertex_writer(&self, vertex_type: &str) -> Result<VertexWriter> {
        let info = self.vertex_type(vertex_type)?;
        Ok(VertexWriter::new(info, self.data.clone()))
    }

    /// Writes the list `adj_type` of an edge type from tables.
    pub fn edge_writer(
        &self,
        src: &str,
        edge: &str,
        dst: &str,
        adj_type: &AdjListType,
    ) -> Result<EdgeWriter> {
        let info = self.edge_type(src, edge, dst)?;
        Ok(EdgeWriter::new(info, self.data.clone(), adj_type.clone()))
    }

    /// Builds the vertices of a type one by one.
    pub fn vertices_builder(&self, vertex_type: &str) -> Result<VerticesBuilder> {
        let info = self.vertex_type(vertex_type)?;
        Ok(VerticesBuilder::new(info, self.data.clone()))
    }

    /// Builds the list `adj_type` of an edge type one edge at a time. `vertex_count` is the
    /// number of vertices of the aligned side.
    pub fn edges_builder(
        &self,
        src: &str,
        edge: &str,
        dst: &str,
        adj_type: &AdjListType,
        vertex_count: u64,
    ) -> Result<EdgesBuilder> {
        let info = self.edge_type(src, edge, dst)?;
        let (data, adj_type) = (self.data.clone(), adj_type.clone());
        Ok(EdgesBuilder::new(info, data, adj_type, vertex_count))
    }
}

/// The folder of a graph file, given by its path or URL, and its name there.
pub(crate) fn place_of(graph_file: &Path) -> Result<(Location, String)> {
    let text = graph_file.to_str();
    if let Some((folder, file)) = text.and_then(|text| text.rsplit_once('/'))
        && folder.contains("://")
    {
        return Ok((Location::from_path_or_url(folder)?, file.to_string()));
    }
    let wrong = || GraphArError::Other(format!("{}: not a graph file", graph_file.display()));
    let file = graph_file.file_name().and_then(|f| f.to_str());
    let file = file.ok_or_else(wrong)?.to_string();
    let folder = graph_file.parent().unwrap_or(Path::new(""));
    Ok((Location::folder(folder), file))
}

fn no_edge_type(src: &str, edge: &str, dst: &str) -> GraphArError {
    GraphArError::EdgeTypeNotFound {
        src: src.to_string(),
        edge: edge.to_string(),
        dst: dst.to_string(),
    }
}
