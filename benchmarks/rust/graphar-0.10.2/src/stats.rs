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

//! Numbers of a graph for a query planner: the largest and the average degree of the edge
//! types, and how many different values a property has.
//!
//! ```no_run
//! use graphar::{AdjListType, Graph};
//!
//! # fn main() -> graphar::Result<()> {
//! let graph = Graph::open("social/social.graph.yml")?;
//! let t = AdjListType::OrderedBySource;
//! let out = graph.edges("person", "knows", "person", &t)?.degree_stats(&t)?;
//! println!("{} at most, {} on average", out.max, out.average);
//! let names = graph.vertices("person")?.property_stats(&["firstName"])?;
//! println!("about {} different names", names[0].distinct_count);
//!
//! // a trial: all of it in the graph file, for other programs
//! let stats = graph.compute_stats()?;
//! graph.with_stats(&stats)?.save()?;
//! # Ok(()) }
//! ```
//!
//! `gar/v1` has no place for such numbers yet, so they are
//! saved as a text in the `extra_info` of the graph file, which every library loads. The key
//! [`STATS_KEY`] and the form of the text are not final.
//! They are only saved when asked for, and **nothing keeps them up to date**: who changes
//! the data computes and saves them again, or takes the entry away.

pub(crate) mod distinct;

use std::sync::Mutex;

use arrow_array::RecordBatch;
use serde::{Deserialize, Serialize};

use crate::{
    error::{GraphArError, Result},
    graph::Graph,
    metadata::{ExtraInfo, PropertyGroup, yaml},
    types::AdjListType,
};
use distinct::Sketch;

/// The `extra_info` key of [`Graph::with_stats`]. The DuckDB extension of lithium-tech keeps
/// the smallest and largest values under `statistics`, in a form of its own.
pub const STATS_KEY: &str = "statistics_trial";

/// The degrees of the vertices of an ordered adjacency list, or of one vertex chunk of it.
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
pub struct DegreeStats {
    /// The edges of the vertex that has most of them.
    pub max: u64,
    /// Edges per vertex, those without edges too. 0 when there are no vertices.
    pub average: f64,
    pub vertices_with_edges: u64,
}

/// What is known of the values of a property.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PropertyStats {
    pub name: String,
    /// The rows without a value.
    pub null_count: u64,
    /// How many different values there are, an estimate (HyperLogLog): the standard error is
    /// 0.8 %, less for small numbers. The same values always give the same number, whatever
    /// the chunks. No value is not counted as one; NaN is one value, 0.0 and -0.0 are one,
    /// and a list is one value with its items in their order.
    ///
    /// For a primary key, ask for no count: it is the number of vertices.
    pub distinct_count: u64,
}

/// The numbers of every type of a graph ([`Graph::compute_stats`]).
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct GraphStats {
    #[serde(default)]
    pub vertices: Vec<VertexStats>,
    #[serde(default)]
    pub edges: Vec<EdgeStats>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct VertexStats {
    #[serde(rename = "type")]
    pub vertex_type: String,
    #[serde(default)]
    pub properties: Vec<PropertyStats>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EdgeStats {
    pub src_type: String,
    pub edge_type: String,
    pub dst_type: String,
    /// Of the source vertices, when there is a list ordered by source.
    #[serde(default)]
    pub out_degree: Option<DegreeStats>,
    /// Of the destination vertices, when there is a list ordered by destination.
    #[serde(default)]
    pub in_degree: Option<DegreeStats>,
    #[serde(default)]
    pub properties: Vec<PropertyStats>,
}

impl Graph {
    /// Compute the numbers of every type. The degrees need only the offsets; for the
    /// properties every value is read.
    pub fn compute_stats(&self) -> Result<GraphStats> {
        let names = |groups: &[PropertyGroup]| -> Vec<String> {
            let all = groups.iter().flat_map(|g| &g.properties);
            all.map(|p| p.name.clone()).collect()
        };
        let mut stats = GraphStats::default();
        for info in self.vertex_infos() {
            let names = names(&info.property_groups);
            let names: Vec<_> = names.iter().map(String::as_str).collect();
            let reader = self.vertices(&info.vertex_type)?;
            stats.vertices.push(VertexStats {
                vertex_type: info.vertex_type.clone(),
                properties: reader.property_stats(&names)?,
            });
        }
        for info in self.edge_infos() {
            let (src, edge, dst) = (&info.src_type, &info.edge_type, &info.dst_type);
            let degrees = |t: AdjListType| match info.get_adj_list_info(&t) {
                Some(_) => self.edges(src, edge, dst, &t)?.degree_stats(&t).map(Some),
                None => Ok(None),
            };
            // every list has the same edges, so one is enough
            let names = names(&info.property_groups);
            let names: Vec<_> = names.iter().map(String::as_str).collect();
            let properties = match info.adj_lists.first() {
                Some(list) if !names.is_empty() => {
                    let t = list.adj_list_type()?;
                    self.edges(src, edge, dst, &t)?.property_stats(&t, &names)?
                }
                _ => Vec::new(),
            };
            stats.edges.push(EdgeStats {
                src_type: src.clone(),
                edge_type: edge.clone(),
                dst_type: dst.clone(),
                out_degree: degrees(AdjListType::OrderedBySource)?,
                in_degree: degrees(AdjListType::OrderedByDest)?,
                properties,
            });
        }
        Ok(stats)
    }

    /// Put `stats` in the [`extra_info`](crate::GraphInfo::extra_info) of the graph, in the
    /// place of those there under [`STATS_KEY`]; [`save`](Self::save) writes them.
    pub fn with_stats(self, stats: &GraphStats) -> Result<Self> {
        // no quotes but around a name that needs them: when GraphAr C++ saves a graph, an
        // `extra_info` text with quotes becomes YAML that no one can load
        let value = yaml::to_string(stats)?.trim_end().to_string();
        let mut info = self.info().clone();
        info.extra_info.retain(|e| e.key != STATS_KEY);
        info.extra_info.push(ExtraInfo {
            key: STATS_KEY.into(),
            value,
        });
        Ok(self.with_info(info))
    }

    /// The numbers [`with_stats`](Self::with_stats) put in the graph file, as they were then.
    /// `None` when there are none.
    pub fn saved_stats(&self) -> Result<Option<GraphStats>> {
        let text = self.info().extra(STATS_KEY);
        text.map(yaml::from_str).transpose()
    }
}

/// The degrees seen so far.
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct Tally {
    vertices: u64,
    edges: u64,
    with_edges: u64,
    max: u64,
}

impl Tally {
    /// Of `vertices` vertices, with no edges yet.
    pub fn of(vertices: u64) -> Self {
        Self {
            vertices,
            ..Self::default()
        }
    }

    pub fn vertices(&self) -> u64 {
        self.vertices
    }

    /// One of the `vertices` has `degree` edges.
    pub fn add(&mut self, degree: u64) {
        self.edges += degree;
        self.with_edges += u64::from(degree > 0);
        self.max = self.max.max(degree);
    }

    pub fn and(self, other: &Self) -> Self {
        Self {
            vertices: self.vertices + other.vertices,
            edges: self.edges + other.edges,
            with_edges: self.with_edges + other.with_edges,
            max: self.max.max(other.max),
        }
    }

    pub fn stats(&self) -> DegreeStats {
        DegreeStats {
            max: self.max,
            average: match self.vertices {
                0 => 0.0,
                n => self.edges as f64 / n as f64,
            },
            vertices_with_edges: self.with_edges,
        }
    }
}

/// The properties asked for, by the groups that hold them, and what was seen of each.
pub(crate) struct Values<'a> {
    names: &'a [&'a str],
    /// The groups to read and which of `names` are in each.
    pub groups: Vec<(&'a PropertyGroup, Vec<&'a str>)>,
    seen: Vec<Mutex<Sketch>>,
}

impl<'a> Values<'a> {
    pub fn new(groups: &'a [PropertyGroup], names: &'a [&'a str]) -> Result<Self> {
        let mut wanted: Vec<(&PropertyGroup, Vec<&str>)> = Vec::new();
        for name in names {
            let group = groups.iter().find(|g| g.has_property(name));
            let group = group.ok_or_else(|| GraphArError::PropertyNotFound(name.to_string()))?;
            match wanted.iter_mut().find(|(g, _)| std::ptr::eq(*g, group)) {
                Some((_, columns)) if columns.contains(name) => {}
                Some((_, columns)) => columns.push(name),
                None => wanted.push((group, vec![name])),
            }
        }
        Ok(Self {
            names,
            groups: wanted,
            seen: names.iter().map(|_| Mutex::default()).collect(),
        })
    }

    /// The place of a name; one asked for twice has the first.
    fn at(&self, name: &str) -> usize {
        let at = self.names.iter().position(|n| *n == name);
        at.expect("a name of `names`")
    }

    /// Count the `columns` of a chunk.
    pub fn add(&self, columns: &[&str], batches: &[RecordBatch]) -> Result<()> {
        for name in columns {
            let mut sketch = Sketch::default();
            for batch in batches {
                let column = batch
                    .column_by_name(name)
                    .ok_or_else(|| GraphArError::Other(format!("chunk has no column `{name}`")))?;
                let added = sketch.add(column);
                added.map_err(|e| GraphArError::Other(format!("property `{name}`: {e}")))?;
            }
            self.seen[self.at(name)].lock().unwrap().merge(&sketch);
        }
        Ok(())
    }

    pub fn stats(&self) -> Vec<PropertyStats> {
        let stats = |name: &&str| {
            let seen = self.seen[self.at(name)].lock().unwrap();
            PropertyStats {
                name: name.to_string(),
                null_count: seen.nulls(),
                distinct_count: seen.distinct(),
            }
        };
        self.names.iter().map(stats).collect()
    }
}
