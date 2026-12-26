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

//! Native Rust reader and writer for the Apache GraphAr `gar/v1` file format.
//!
//! Info files are modelled in [`metadata`]; chunks are read and written as
//! Arrow `RecordBatch`es by [`reader`] and [`writer`], in Parquet, CSV, ORC
//! (feature `orc`) or JSON, on local disk or through
//! [`storage::ChunkStore`] on any `object_store` backend; the readers and writers take
//! either ([`Location`]). The on-disk layout
//! is the one the GraphAr C++, Java and Spark libraries use.
//!
//! Features: `spec` (default) is the library above. `info` is the info files' model
//! ([`metadata`], [`types`]) and YAML alone, with no Parquet, object store, network code or C.
//! `engine` is for a program with a rotary engine of its own (crate `parquetrotaryengine`, which
//! reads and writes the Parquet tables here): it can read and write by that one.
//! `orc` adds ORC chunks, `hdfs` stores on HDFS, `encryption` the encryption of Parquet (it brings
//! `ring`, which is C and assembly).
//!
//! Integer graphs read in place from mapped Arrow IPC chunks, a format outside the GraphAr
//! spec, are the crate `graphar-mapped`.
#![forbid(unsafe_code)]

#[cfg(all(test, feature = "spec"))]
mod collection_tests;
#[cfg(all(test, feature = "spec"))]
mod conformance_tests;
#[cfg(all(test, feature = "spec"))]
mod cpp_defaults_tests;
#[cfg(all(test, feature = "spec"))]
mod filter_tests;
#[cfg(feature = "spec")]
mod format_tests;
#[cfg(all(test, feature = "spec"))]
mod graph_tests;
#[cfg(all(test, feature = "info"))]
mod info_tests;
#[cfg(all(test, feature = "spec"))]
mod label_tests;
#[cfg(feature = "spec")]
mod spec_tests;
#[cfg(all(test, feature = "spec"))]
mod stats_tests;
#[cfg(feature = "spec")]
mod tests;
#[cfg(feature = "spec")]
mod type_tests;
#[cfg(all(test, feature = "spec"))]
mod validate_tests;
#[cfg(all(test, feature = "spec"))]
mod writer_tests;

#[cfg(feature = "spec")]
pub mod collection;
#[cfg(feature = "spec")]
mod cores;
#[cfg(feature = "spec")]
mod engine;
pub mod error;
#[cfg(feature = "spec")]
pub mod filter;
#[cfg(feature = "spec")]
pub mod format;
pub mod general_params;
#[cfg(feature = "spec")]
pub mod graph;
#[cfg(feature = "spec")]
pub mod io;
#[cfg(feature = "spec")]
pub mod location;
#[cfg(feature = "spec")]
pub mod merge;
#[cfg(feature = "info")]
pub mod metadata;
#[cfg(feature = "spec")]
pub mod reader;
#[cfg(feature = "spec")]
pub mod stats;
#[cfg(feature = "spec")]
pub mod storage;
#[cfg(feature = "info")]
pub mod types;
#[cfg(feature = "spec")]
pub mod validate;
#[cfg(feature = "spec")]
pub mod writer;

#[cfg(feature = "spec")]
pub use collection::{EdgeRow, EdgesCollection, VertexRow, VerticesCollection};
pub use error::{GraphArError, Result};
#[cfg(feature = "spec")]
pub use filter::{CompareOp, Expr, label, property};
#[cfg(feature = "spec")]
pub use format::{PayloadFormat, format_for, register_format};
pub use general_params::{DST_INDEX_COL, LABEL_COL, OFFSET_COL, SRC_INDEX_COL, VERTEX_INDEX_COL};
#[cfg(feature = "spec")]
pub use graph::Graph;
#[cfg(feature = "spec")]
pub use location::{IntoLocation, Location};
#[cfg(feature = "spec")]
pub use merge::merge_property_groups;
#[cfg(feature = "info")]
pub use metadata::{
    AdjListInfo, EdgeInfo, ExtraInfo, GraphInfo, InfoVersion, Property, PropertyGroup, VertexInfo,
};
/// The crate of the engine, in the version the readers and writers take.
#[cfg(feature = "engine")]
pub use parquetrotaryengine;
#[cfg(feature = "spec")]
pub use reader::{EdgeReader, VertexReader};
#[cfg(feature = "spec")]
pub use stats::{DegreeStats, EdgeStats, GraphStats, PropertyStats, VertexStats};
#[cfg(feature = "info")]
pub use types::{AdjListType, Cardinality, DataType, FileType};
#[cfg(feature = "spec")]
pub use validate::{
    Severity, ValidateOptions, ValidationIssue, check_edge_info, check_vertex_info,
    validate_edge_info, validate_graph_dir, validate_graph_dir_with, validate_graph_info,
    validate_vertex_info,
};
#[cfg(feature = "spec")]
pub use writer::{
    CsvOptions, Edge, EdgeWriter, EdgesBuilder, OrcCompression, OrcOptions, ParquetOptions,
    PropertyValue, ValidateLevel, Vertex, VertexWriter, VerticesBuilder, WriterOptions,
    write_edge_table, write_vertex_table,
};
