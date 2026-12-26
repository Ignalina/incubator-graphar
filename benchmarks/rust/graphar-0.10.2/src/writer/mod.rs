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

//! The writers: [`VertexWriter`] and [`EdgeWriter`] take tables, [`VerticesBuilder`] and
//! [`EdgesBuilder`] single vertices and edges. They write to a folder or to a store.

#[cfg(test)]
mod cut_tests;
pub mod edge_writer;
mod engine;
mod lost;
pub mod options;
mod order;
pub mod row;
pub mod vertex_writer;

pub use edge_writer::{Edge, EdgeWriter, EdgesBuilder, write_edge_table};
pub use options::{
    CsvOptions, OrcCompression, OrcOptions, ParquetOptions, ValidateLevel, WriterOptions,
};
pub use row::PropertyValue;
pub use vertex_writer::{Vertex, VertexWriter, VerticesBuilder, write_vertex_table};

use std::{
    collections::HashSet,
    path::{Path, PathBuf},
};

use arrow_array::RecordBatch;

use crate::{
    cores::{Load, MAKE, OPEN},
    error::Result,
    io::parquet::label_options,
    location::{Location, key, legacy},
    types::FileType,
};

use engine::by_engine;
use order::Listed;

/// A file that is ready to be written.
pub(crate) struct Ready {
    path: PathBuf,
    content: Content,
}

pub(crate) enum Content {
    Rows(FileType, RecordBatch),
    /// The labels of a vertex chunk: Parquet, with the settings GraphAr C++ gives them.
    Labels(RecordBatch),
    /// Edges of a list that is in another order than its table.
    Listed(FileType, Listed),
    /// The rows of a vertex chunk, whose first vertex is this.
    Vertices(FileType, RecordBatch, u64),
    /// The number of edges of a vertex chunk.
    Count(u64),
    /// The number of vertices of a whole table. A reader takes it that all is there, so this is
    /// written when all other files are.
    Last(u64),
}

impl Ready {
    pub(crate) fn new(path: PathBuf, content: Content) -> Self {
        Self { path, content }
    }

    /// How much work it is to write it, as a [`Load`] counts it: with 8 bytes a value.
    fn work(&self) -> u64 {
        let values = match &self.content {
            Content::Rows(_, all) | Content::Labels(all) | Content::Vertices(_, all, _) => {
                all.num_columns() * all.num_rows()
            }
            Content::Listed(_, edges) => edges.table().num_columns() * edges.len(),
            Content::Count(_) | Content::Last(_) => 0,
        };
        MAKE + 8 * values as u64
    }
}

/// The files below `folder` that the new table `files` does not write over and `layout` knows:
/// it gives the path a file has in the layout, `None` for a file that is not of this table.
pub(crate) fn left_over<'a>(
    location: &Location,
    folder: &Path,
    files: impl Iterator<Item = &'a Ready>,
    layout: impl Fn(&str) -> Option<PathBuf>,
) -> Result<Vec<String>> {
    let new: HashSet<&Path> = files.map(|f| f.path.as_path()).collect();
    let mut there = location.files(folder)?;
    there.retain(|file| layout(file).is_some_and(|path| !new.contains(path.as_path())));
    Ok(there)
}

/// `path(N)` when `file` is that chunk file, `chunk<N>` with or without the extension of its
/// format.
pub(crate) fn chunk_path(
    file: &str,
    file_type: &FileType,
    path: impl Fn(u64) -> Option<PathBuf>,
) -> Option<PathBuf> {
    let name = file.rsplit('/').next()?.strip_prefix("chunk")?;
    let path = path(name.split('.').next()?.parse().ok()?)?;
    let is_it = key(&path) == file || key(&legacy(&path, file_type)) == file;
    is_it.then_some(path)
}

/// Remove `files`, several at the same time.
pub(crate) fn remove_files(
    location: &Location,
    files: &[String],
    threads: Option<usize>,
) -> Result<()> {
    location.together(|place| {
        let remove = |i: usize| place.remove(Path::new(&files[i]));
        place.par_map(Load::even(files.len(), OPEN), threads, remove)?;
        Ok(())
    })
}

/// Write `files`: a table of Parquet files on all cores, by the engine; other files, a small table and
/// one that comes while the engine has work, file by file. The bytes of a file are the same either way.
fn write_files(
    location: &Location,
    files: &[Ready],
    options: &WriterOptions,
    threads: Option<usize>,
) -> Result<()> {
    if by_engine(location, files, options, threads)? {
        return Ok(());
    }
    file_by_file(
        location,
        &files.iter().collect::<Vec<_>>(),
        options,
        threads,
    )
}

/// Write `files`, several at the same time: a store answers each write late, and a chunk takes
/// time to encode.
fn file_by_file(
    location: &Location,
    files: &[&Ready],
    options: &WriterOptions,
    threads: Option<usize>,
) -> Result<()> {
    let is_last = |file: &&Ready| matches!(file.content, Content::Last(_));
    let (last, files): (Vec<&Ready>, Vec<&Ready>) = files.iter().copied().partition(is_last);
    for files in [files, last] {
        let load = Load::of(files.iter().map(|file| file.work()));
        location.together(|place| {
            let write = |i: usize| write_file(place, files[i], options);
            place.par_map(load, threads, write)
        })?;
    }
    Ok(())
}

fn write_file(location: &Location, file: &Ready, options: &WriterOptions) -> Result<()> {
    let Ready { path, content } = file;
    match content {
        Content::Rows(file_type, rows) => {
            location.write_chunk(path, file_type, std::slice::from_ref(rows), options)
        }
        Content::Labels(rows) => {
            let options = WriterOptions::default().with_parquet(label_options());
            let rows = std::slice::from_ref(rows);
            location.write_chunk(path, &FileType::Parquet, rows, &options)
        }
        Content::Listed(file_type, edges) => {
            location.write_chunk(path, file_type, &[edges.rows()?], options)
        }
        Content::Vertices(file_type, rows, first) => {
            let rows = vertex_writer::with_vertex_index(rows.clone(), *first)?;
            location.write_chunk(path, file_type, &[rows], options)
        }
        Content::Count(count) | Content::Last(count) => location.write_count(path, *count),
    }
}
