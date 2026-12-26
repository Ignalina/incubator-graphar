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

//! Validation of a written GraphAr graph against the Apache GraphAr `gar/v1` spec.
//!
//! A graph is described by YAML info files (`*.graph.yml` / `*.vertex.yml` / `*.edge.yml`),
//! and its data lives in *chunks* under the prefixes these give
//! (`<vertex prefix>/<group>/chunk<N>`, `<edge prefix>/<list>/adj_list/part<P>/chunk<N>`, offsets
//! for ordered adjacency lists), counted by `vertex_count` and `edge_count<P>` files.
//! The validator reports every place a graph deviates from that:
//!
//! - the info files: names, types, versions, chunk sizes;
//! - the count files, and that there is a chunk for every row they count and no more;
//! - inside each chunk: the columns and their types, the number of rows, the vertex index,
//!   that edges name vertices that are there, stand in the right part and in order, and that
//!   the offsets fit the edges. [`ValidateOptions::read_chunks`] turns this off.
//!
//! The entry points are [`validate_graph_dir`] (validate a whole graph from its
//! `*.graph.yml`, a path or a URL) and the convenience wrappers [`GraphInfo::validate`],
//! [`VertexInfo::validate_dir`] and [`EdgeInfo::validate_dir`]. Each returns a
//! `Vec<`[`ValidationIssue`]`>`: empty means conformant. The validator is read-only.
//!
//! Chunk files are named `chunk<N>`. With [`ValidateOptions::legacy_extensions`]
//! `chunk<N>.<extension>` is accepted too.

mod data;

use std::{
    collections::{HashMap, HashSet, hash_map::Entry},
    path::{Path, PathBuf},
};

use crate::{
    graph::place_of,
    location::IntoLocation,
    metadata::{EdgeInfo, GraphInfo, InfoVersion, PropertyGroup, VertexInfo},
    types::{DataType, FileType},
    writer::options::CsvOptions,
};

/// How serious a single validation finding is.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Severity {
    /// A spec violation: the directory does not conform to `gar/v1`.
    Error,
    /// A non-fatal deviation worth surfacing (e.g. an extra unreferenced file).
    Warning,
}

/// One finding from validating a GraphAr directory.
#[derive(Debug, Clone)]
pub struct ValidationIssue {
    pub severity: Severity,
    /// Human-readable description of what is wrong.
    pub message: String,
    /// The info file, count file, chunk or folder the issue concerns: its path, or its key in
    /// the store.
    pub path: Option<PathBuf>,
}

impl ValidationIssue {
    pub(crate) fn error(message: impl Into<String>) -> Self {
        Self {
            severity: Severity::Error,
            message: message.into(),
            path: None,
        }
    }

    fn error_at(message: impl Into<String>, path: impl Into<PathBuf>) -> Self {
        Self {
            severity: Severity::Error,
            message: message.into(),
            path: Some(path.into()),
        }
    }

    fn warn_at(message: impl Into<String>, path: impl Into<PathBuf>) -> Self {
        Self {
            severity: Severity::Warning,
            message: message.into(),
            path: Some(path.into()),
        }
    }
}

impl std::fmt::Display for ValidationIssue {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let kind = match self.severity {
            Severity::Error => "error",
            Severity::Warning => "warning",
        };
        match &self.path {
            Some(p) => write!(f, "{kind}: {} ({})", self.message, p.display()),
            None => write!(f, "{kind}: {}", self.message),
        }
    }
}

/// Tunables for the validator.
#[derive(Debug, Clone)]
pub struct ValidateOptions {
    /// Also accept the file names `chunk<N>.<extension>`. `chunk<N>` is always accepted.
    pub legacy_extensions: bool,
    /// If `false`, a count file or chunk that is missing is only a warning rather than an
    /// error. Useful for info files whose data is not there.
    pub require_chunks: bool,
    /// Read every chunk and check what it holds. If `false`, only the info files, the count
    /// files and the names of the chunk files are looked at.
    pub read_chunks: bool,
    /// How CSV chunks are written, when not with the default.
    pub csv: CsvOptions,
}

impl Default for ValidateOptions {
    fn default() -> Self {
        Self {
            legacy_extensions: false,
            require_chunks: true,
            read_chunks: true,
            csv: CsvOptions::default(),
        }
    }
}

impl ValidateOptions {
    /// For info files whose data may be elsewhere: the names `chunk<N>.<extension>` are accepted, a
    /// missing count file or chunk is a warning, and no chunk is read.
    pub fn corpus() -> Self {
        Self {
            legacy_extensions: true,
            require_chunks: false,
            read_chunks: false,
            ..Self::default()
        }
    }
}

/// Validate a whole graph from its `*.graph.yml` info file with the default options: a missing
/// count file or chunk is an error, and every chunk is read. `graph_yml` is the path or the URL of
/// the `.graph.yml`; the info files it names are looked for from its directory.
pub fn validate_graph_dir(graph_yml: impl AsRef<Path>) -> Vec<ValidationIssue> {
    validate_graph_dir_with(graph_yml, &ValidateOptions::default())
}

/// Validate a whole graph with explicit options.
pub fn validate_graph_dir_with(
    graph_yml: impl AsRef<Path>,
    opts: &ValidateOptions,
) -> Vec<ValidationIssue> {
    let graph_yml = graph_yml.as_ref();
    let loaded = place_of(graph_yml).and_then(|(place, file)| {
        let info: GraphInfo = place.read_info(&file)?;
        Ok((place, info))
    });
    match loaded {
        Ok((place, info)) => validate_graph_info(&info, place, opts),
        Err(e) => vec![ValidationIssue::error_at(
            format!("failed to load graph info: {e}"),
            graph_yml,
        )],
    }
}

/// Validate a loaded [`GraphInfo`] and everything it references. `base` is where its info
/// files are: a path, a [`ChunkStore`](crate::storage::ChunkStore) or a
/// [`Location`](crate::Location). Its data is at the prefix of the graph, seen from there.
pub fn validate_graph_info(
    gi: &GraphInfo,
    base: impl IntoLocation,
    opts: &ValidateOptions,
) -> Vec<ValidationIssue> {
    let home = base.into_location();
    let mut issues = Vec::new();

    if gi.name.is_empty() {
        issues.push(ValidationIssue::error("graph `name` must not be empty"));
    }
    if InfoVersion::parse(&gi.version).is_err() {
        issues.push(ValidationIssue::error(format!(
            "graph `version` must be `gar/v1`, found `{}`",
            gi.version
        )));
    }
    let data = match home.join(&gi.prefix) {
        Ok(data) => data,
        Err(e) => {
            issues.push(ValidationIssue::error(format!("graph `prefix`: {e}")));
            return issues;
        }
    };

    // Every referenced vertex info must load and validate.
    let mut counts = HashMap::new();
    for rel in &gi.vertices {
        match home.read_info::<VertexInfo>(rel) {
            Ok(vi) => {
                issues.extend(check_vertex_info(&vi));
                let (found, count) = data::vertex(&data, &vi, opts);
                issues.extend(found);
                match counts.entry(vi.vertex_type) {
                    Entry::Vacant(first) => {
                        first.insert(count);
                    }
                    Entry::Occupied(first) => {
                        let what = twice("vertex", first.key());
                        issues.push(ValidationIssue::error_at(what, home.name(rel)));
                    }
                }
            }
            Err(e) => issues.push(ValidationIssue::error_at(
                format!("referenced vertex info failed to load: {e}"),
                home.name(rel),
            )),
        }
    }

    let mut types = HashSet::new();
    for rel in &gi.edges {
        match home.read_info::<EdgeInfo>(rel) {
            Ok(ei) => {
                issues.extend(check_edge_info(&ei));
                let count = |ty: &String| counts.get(ty).copied().flatten();
                let ends = (count(&ei.src_type), count(&ei.dst_type));
                issues.extend(data::edge(&data, &ei, opts, ends));
                let name = format!("{}_{}_{}", ei.src_type, ei.edge_type, ei.dst_type);
                if !types.insert((ei.src_type, ei.edge_type, ei.dst_type)) {
                    let what = twice("edge", &name);
                    issues.push(ValidationIssue::error_at(what, home.name(rel)));
                }
            }
            Err(e) => issues.push(ValidationIssue::error_at(
                format!("referenced edge info failed to load: {e}"),
                home.name(rel),
            )),
        }
    }

    issues
}

/// What is wrong when a graph has two info files of the type `name`.
pub(crate) fn twice(kind: &str, name: &str) -> String {
    format!("the {kind} type `{name}` is there twice, and only its first info file is used")
}

/// Validate a single vertex type: its info, its count file and its chunks under `base`.
pub fn validate_vertex_info(
    vi: &VertexInfo,
    base: impl IntoLocation,
    opts: &ValidateOptions,
) -> Vec<ValidationIssue> {
    let mut issues = check_vertex_info(vi);
    issues.extend(data::vertex(&base.into_location(), vi, opts).0);
    issues
}

/// Check the info file of a vertex type alone, without its data.
pub fn check_vertex_info(vi: &VertexInfo) -> Vec<ValidationIssue> {
    let mut issues = Vec::new();

    if vi.vertex_type.is_empty() {
        issues.push(ValidationIssue::error("vertex `type` must not be empty"));
    }
    if vi.chunk_size == 0 {
        issues.push(ValidationIssue::error(format!(
            "vertex `{}` chunk_size must be > 0",
            vi.vertex_type
        )));
    }
    if InfoVersion::parse(&vi.version).is_err() {
        issues.push(ValidationIssue::error(format!(
            "vertex `{}` version must be `gar/v1`, found `{}`",
            vi.vertex_type, vi.version
        )));
    }
    if vi.property_groups.is_empty() {
        issues.push(ValidationIssue::error(format!(
            "vertex `{}` declares no property groups",
            vi.vertex_type
        )));
    }

    issues.extend(check_property_groups(&vi.property_groups, &vi.vertex_type));

    for (i, label) in vi.labels.iter().enumerate() {
        let what = if label.is_empty() {
            "is empty"
        } else if label.contains(';') {
            "holds `;`, which separates labels"
        } else if vi.labels[..i].contains(label) {
            "is declared twice"
        } else {
            continue;
        };
        issues.push(ValidationIssue::error(format!(
            "vertex `{}`: label `{label}` {what}",
            vi.vertex_type
        )));
    }

    issues
}

/// Validate a single edge type: its info, its count files, and the adjacency, offset and
/// property chunks of each of its lists under `base`. How many vertices its two types have is
/// not known here; [`validate_graph_info`] knows and checks the edges against it.
pub fn validate_edge_info(
    ei: &EdgeInfo,
    base: impl IntoLocation,
    opts: &ValidateOptions,
) -> Vec<ValidationIssue> {
    let mut issues = check_edge_info(ei);
    issues.extend(data::edge(&base.into_location(), ei, opts, (None, None)));
    issues
}

/// Check the info file of an edge type alone, without its data.
pub fn check_edge_info(ei: &EdgeInfo) -> Vec<ValidationIssue> {
    let mut issues = Vec::new();

    if ei.src_type.is_empty() || ei.edge_type.is_empty() || ei.dst_type.is_empty() {
        issues.push(ValidationIssue::error(
            "edge `src_type`/`edge_type`/`dst_type` must all be non-empty",
        ));
    }
    let triple = format!("{}_{}_{}", ei.src_type, ei.edge_type, ei.dst_type);
    if ei.chunk_size == 0 {
        issues.push(ValidationIssue::error(format!(
            "edge `{triple}` chunk_size must be > 0"
        )));
    }
    if ei.src_chunk_size == 0 || ei.dst_chunk_size == 0 {
        issues.push(ValidationIssue::error(format!(
            "edge `{triple}` src_chunk_size and dst_chunk_size must be > 0"
        )));
    }
    if InfoVersion::parse(&ei.version).is_err() {
        issues.push(ValidationIssue::error(format!(
            "edge `{triple}` version must be `gar/v1`, found `{}`",
            ei.version
        )));
    }
    if ei.adj_lists.is_empty() {
        issues.push(ValidationIssue::error(format!(
            "edge `{triple}` declares no adjacency lists"
        )));
    }

    issues.extend(check_property_groups(&ei.property_groups, &triple));

    let mut seen = Vec::new();
    for adj in &ei.adj_lists {
        issues.extend(check_format(&adj.file_type, &triple));
        match adj.adj_list_type() {
            Ok(t) if seen.contains(&t) => issues.push(ValidationIssue::error(format!(
                "edge `{triple}` declares the list {} twice",
                t.dir_name()
            ))),
            Ok(t) => seen.push(t),
            Err(e) => issues.push(ValidationIssue::error(format!(
                "edge `{triple}` has invalid adj_list type: {e}"
            ))),
        }
    }
    for p in ei.property_groups.iter().flat_map(|g| &g.properties) {
        if !p.cardinality.is_single() {
            issues.push(ValidationIssue {
                severity: Severity::Warning,
                message: format!(
                    "edge `{triple}` property `{}`: GraphAr C++ takes no edge property with \
                     many values",
                    p.name
                ),
                path: None,
            });
        }
    }

    issues
}

/// A `file_type` must be a format of the spec or a registered one.
fn check_format(file_type: &FileType, owner: &str) -> Option<ValidationIssue> {
    crate::format::format_for(file_type)
        .err()
        .map(|e| ValidationIssue::error(format!("`{owner}`: {e}")))
}

/// The checks of the property groups of a vertex or edge type, on its info alone.
fn check_property_groups(groups: &[PropertyGroup], owner: &str) -> Vec<ValidationIssue> {
    let mut issues = Vec::new();
    let mut primaries = 0usize;
    let mut seen_names = std::collections::HashSet::new();

    for group in groups {
        issues.extend(check_format(&group.file_type, owner));
        if group.properties.is_empty() {
            issues.push(ValidationIssue::error(format!(
                "`{owner}` has a property group with no properties"
            )));
        }
        for p in &group.properties {
            if p.name.is_empty() {
                issues.push(ValidationIssue::error(format!(
                    "`{owner}` has a property with an empty name"
                )));
            }
            if !seen_names.insert(p.name.clone()) {
                issues.push(ValidationIssue::error(format!(
                    "`{owner}` declares property `{}` in more than one group; a property must \
                     belong to exactly one group",
                    p.name
                )));
            }
            if p.is_primary {
                primaries += 1;
            }
            let many = !p.cardinality.is_single() || matches!(p.data_type, DataType::List(_));
            if many && group.file_type == FileType::Csv {
                issues.push(ValidationIssue::error(format!(
                    "`{owner}` property `{}`: CSV has no form for a cardinality of many values",
                    p.name
                )));
            }
        }
    }

    if primaries > 1 {
        issues.push(ValidationIssue::error(format!(
            "`{owner}` declares {primaries} primary properties; at most one is allowed"
        )));
    }

    issues
}

impl GraphInfo {
    /// Validate this graph and everything it references under `base` against the `gar/v1`
    /// spec. Returns the (possibly empty) list of issues; an empty list means the graph
    /// conforms.
    pub fn validate(&self, base: impl IntoLocation) -> Vec<ValidationIssue> {
        validate_graph_info(self, base, &ValidateOptions::default())
    }
}

impl VertexInfo {
    /// Validate this vertex type and its chunks under `base`.
    pub fn validate_dir(&self, base: impl IntoLocation) -> Vec<ValidationIssue> {
        validate_vertex_info(self, base, &ValidateOptions::default())
    }
}

impl EdgeInfo {
    /// Validate this edge type and its chunks under `base`.
    pub fn validate_dir(&self, base: impl IntoLocation) -> Vec<ValidationIssue> {
        validate_edge_info(self, base, &ValidateOptions::default())
    }
}
