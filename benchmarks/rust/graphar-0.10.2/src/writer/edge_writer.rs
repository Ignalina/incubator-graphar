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

//! The writer of an adjacency list of an edge type: [`EdgeWriter`] takes tables, [`EdgesBuilder`]
//! single edges.

#[cfg(feature = "engine")]
mod engine;
mod sort;

use std::{
    collections::HashMap,
    ops::Range,
    path::PathBuf,
    sync::{Arc, Mutex},
};

use arrow::compute::take_record_batch;
use arrow_array::{Array, ArrayRef, Int64Array, RecordBatch, UInt64Array};
use arrow_schema::{DataType as ArrowDataType, Field, Schema};

use crate::{
    cores::{Cores, Load},
    error::{GraphArError, Result},
    general_params::{DST_INDEX_COL, EDGE_COUNT_FILE_PREFIX, OFFSET_COL, SRC_INDEX_COL},
    location::{IntoLocation, Location, key},
    metadata::{AdjListInfo, EdgeInfo, PropertyGroup},
    types::{AdjListType, FileType},
    writer::{
        Content, Ready, chunk_path, left_over,
        options::{ValidateLevel, WriterOptions},
        order::{Listed, Order},
        remove_files,
        row::{self, HasProperties, Properties, PropertyValue},
        write_files,
    },
};
use sort::{Crew, Edges, Seen};

/// An edge with its two ends and its property values. The properties are a `Vec` of names and
/// values, which is searched by name: an edge has few of them.
#[derive(Debug, Clone)]
pub struct Edge {
    pub src: i64,
    pub dst: i64,
    properties: Properties,
}

impl Edge {
    pub fn new(src: i64, dst: i64) -> Self {
        Self {
            src,
            dst,
            properties: Vec::new(),
        }
    }

    /// Set a property; setting an existing name replaces its value.
    pub fn add_property(mut self, name: impl Into<String>, value: PropertyValue) -> Self {
        row::set(&mut self.properties, name.into(), value);
        self
    }

    pub fn get(&self, name: &str) -> Option<&PropertyValue> {
        self.get_property(name)
    }

    /// The properties in the order they were added.
    pub fn properties(&self) -> impl Iterator<Item = (&str, &PropertyValue)> {
        self.properties.iter().map(|(n, v)| (n.as_str(), v))
    }

    /// Whether it has no property.
    pub fn is_empty(&self) -> bool {
        self.properties.is_empty()
    }
}

impl HasProperties for Edge {
    #[inline]
    fn property_list(&self) -> &[(String, PropertyValue)] {
        &self.properties
    }
}

/// Builds one adjacency list of an edge type from single edges and writes it to a folder or a
/// store, with the properties and the offsets.
pub struct EdgesBuilder {
    writer: EdgeWriter,
    /// Total number of vertices in the aligned dimension (src or dst).
    vertex_count: u64,
    edges: Vec<Edge>,
    written: bool,
}

impl EdgesBuilder {
    /// Give each writer of a graph a clone of one [`Location`]: the clones share one set of
    /// threads.
    pub fn new(
        info: EdgeInfo,
        location: impl IntoLocation,
        adj_type: AdjListType,
        vertex_count: u64,
    ) -> Self {
        Self {
            writer: EdgeWriter::new(info, location, adj_type),
            vertex_count,
            edges: Vec::new(),
            written: false,
        }
    }

    /// The settings of the chunk files.
    pub fn with_options(mut self, options: WriterOptions) -> Self {
        self.writer = self.writer.with_options(options);
        self
    }

    /// How much [`dump`](Self::dump) checks.
    pub fn with_validate(mut self, level: ValidateLevel) -> Self {
        self.writer = self.writer.with_validate(level);
        self
    }

    /// Write with at most `threads` threads.
    pub fn with_threads(mut self, threads: usize) -> Self {
        self.writer = self.writer.with_threads(threads);
        self
    }

    pub fn add_edge(&mut self, edge: Edge) {
        self.edges.push(edge);
    }

    /// The number of edges added and not written yet.
    pub fn edge_count(&self) -> usize {
        self.edges.len()
    }

    /// Set the property `name` of every edge added so far, one value for each, in the order
    /// they were added.
    pub fn add_property_column(&mut self, name: &str, values: Vec<PropertyValue>) -> Result<()> {
        if values.len() != self.edges.len() {
            let (values, edges) = (values.len(), self.edges.len());
            let what = format!("`{name}`: {values} values for {edges} edges");
            return Err(GraphArError::Other(what));
        }
        for (edge, value) in self.edges.iter_mut().zip(values) {
            row::set(&mut edge.properties, name.to_string(), value);
        }
        Ok(())
    }

    /// Set the property `name` of every edge added so far whose `(source, destination)` is in
    /// `values`.
    pub fn add_property_by_ends(
        &mut self,
        name: &str,
        values: &HashMap<(i64, i64), PropertyValue>,
    ) {
        for edge in &mut self.edges {
            if let Some(value) = values.get(&(edge.src, edge.dst)) {
                row::set(&mut edge.properties, name.to_string(), value.clone());
            }
        }
    }

    /// Sort the edges and write them, as [`EdgeWriter::write_table`] does. Nothing is written
    /// when a check fails.
    pub fn dump(&mut self) -> Result<()> {
        let (groups, level) = (&self.writer.info.property_groups, self.writer.level);
        if self.written && level != ValidateLevel::None {
            let what = "dump: this builder has written its edges, another would write over them";
            return Err(GraphArError::Other(what.into()));
        }
        row::check_rows(&self.edges, 0, groups, level)?;
        let (mut fields, mut columns) = row::table_of(&self.edges, groups)?;
        let ends = |f: fn(&Edge) -> i64| -> ArrayRef {
            Arc::new(Int64Array::from_iter_values(self.edges.iter().map(f)))
        };
        columns.splice(0..0, [ends(|e| e.src), ends(|e| e.dst)]);
        fields.splice(0..0, ends_schema().fields().iter().cloned());
        let table = RecordBatch::try_new(Arc::new(Schema::new(fields)), columns)?;
        self.writer.write_table(&table, self.vertex_count)?;
        self.edges.clear();
        self.written = true;
        Ok(())
    }
}

fn ends_schema() -> Schema {
    crate::reader::edge_reader::ends_schema()
}

/// The two ends of the edges of a table.
fn ends_of(table: &RecordBatch) -> Result<(&Int64Array, &Int64Array)> {
    let column = |name: &str| {
        table
            .column_by_name(name)
            .and_then(|c| c.as_any().downcast_ref::<Int64Array>())
            .filter(|c| c.null_count() == 0)
            .ok_or_else(|| {
                let what = format!("edge table needs an int64 column `{name}` with no nulls");
                GraphArError::Other(what)
            })
    };
    Ok((column(SRC_INDEX_COL)?, column(DST_INDEX_COL)?))
}

/// Writes one adjacency list of an edge type from tables, with the properties of the edges, to
/// a folder or a store: all at once, a vertex chunk at a time, or each kind of file alone.
///
/// A table has the columns `_graphArSrcIndex` and `_graphArDstIndex` (int64) and one per edge
/// property, by name. Nothing of a table is written before all of it is checked.
#[derive(Clone)]
pub struct EdgeWriter {
    info: EdgeInfo,
    location: Location,
    adj_type: AdjListType,
    options: WriterOptions,
    level: ValidateLevel,
    threads: Option<usize>,
}

/// The list that a table is put in the order of, and in the table of the ends the column of the
/// aligned ones.
type Put<'a> = (&'a Arc<Order>, Option<usize>);

/// Checked edges and their list.
struct Sorted {
    ends: RecordBatch,
    groups: Vec<RecordBatch>,
    /// Each file takes its own piece of it when it is written.
    order: Arc<Order>,
}

impl EdgeWriter {
    /// Give each writer of a graph a clone of one [`Location`]: the clones share one set of
    /// threads.
    pub fn new(info: EdgeInfo, location: impl IntoLocation, adj_type: AdjListType) -> Self {
        Self {
            info,
            location: location.into_location(),
            adj_type,
            options: WriterOptions::default(),
            level: ValidateLevel::default(),
            threads: None,
        }
    }

    /// Write with at most `threads` threads (`1` = one file after the other).
    pub fn with_threads(mut self, threads: usize) -> Self {
        self.threads = Some(threads.max(1));
        self
    }

    /// The settings of the chunk files.
    pub fn with_options(mut self, options: WriterOptions) -> Self {
        self.options = options;
        self
    }

    /// How much is checked before something is written.
    pub fn with_validate(mut self, level: ValidateLevel) -> Self {
        self.level = level;
        self
    }

    pub fn edge_info(&self) -> &EdgeInfo {
        &self.info
    }

    fn list(&self) -> Result<&AdjListInfo> {
        self.info.get_adj_list_info(&self.adj_type).ok_or_else(|| {
            GraphArError::AdjListTypeNotConfigured(self.adj_type.dir_name().to_string())
        })
    }

    /// The vertices of a vertex chunk of the aligned side, and the edges of an edge chunk.
    fn sizes(&self) -> Result<(u64, usize)> {
        let (vertices, edges) = self.info.checked_sizes(&self.adj_type)?;
        Ok((vertices, usize::try_from(edges).unwrap_or(usize::MAX)))
    }

    /// Take away the `vertex_count` of a list that is there already. Until
    /// [`write_vertex_count`](Self::write_vertex_count) the list is then an error for a reader,
    /// so one that is written over it piece by piece and is cut off is not read as a mix of both.
    /// [`write_table`](Self::write_table) does this by itself; no method that writes a piece does.
    /// On a store the credentials need the right to delete (S3: `DeleteObject`).
    pub fn begin(&self) -> Result<()> {
        self.list()?;
        self.location
            .remove(&self.info.vertex_count_path(&self.adj_type))
    }

    /// [`begin`](Self::begin) for a list whose files are `files`: with it go the files of the
    /// older one that they do not write over. Readers that go by the folder would read these.
    fn begin_whole<'a>(&self, files: impl Iterator<Item = &'a Ready>) -> Result<()> {
        // asked first: when it is refused the older list is still whole
        let folder = self.info.list_path(&self.adj_type);
        let old = left_over(&self.location, &folder, files, |file| self.in_layout(file))?;
        self.begin()?;
        remove_files(&self.location, &old, self.threads)
    }

    /// The path of `file` when it is a chunk file, an offset file or an `edge_count<N>` of this
    /// list.
    fn in_layout(&self, file: &str) -> Option<PathBuf> {
        let (info, t) = (&self.info, &self.adj_type);
        let list = &self.list().ok()?.file_type;
        let mut names = file.rsplit('/');
        let (name, folder) = (names.next()?, names.next()?);
        if let Some(part) = name.strip_prefix(EDGE_COUNT_FILE_PREFIX) {
            let path = info.edge_count_path(t, part.parse().ok()?);
            return (key(&path) == file).then_some(path);
        }
        if let Some(path) = chunk_path(file, list, |n| info.offset_chunk_path(t, n).ok()) {
            return Some(path);
        }
        let part = folder.strip_prefix("part")?.parse().ok()?;
        chunk_path(file, list, |n| info.adj_list_chunk_path(t, part, n).ok()).or_else(|| {
            let mut groups = info.property_groups.iter();
            groups.find_map(|g| {
                let path = |n| Some(info.property_chunk_path(t, g, part, n));
                chunk_path(file, &g.file_type, path)
            })
        })
    }

    /// Write the whole adjacency list: edge chunks, property groups, offsets of an ordered
    /// list, `edge_count<N>` and `vertex_count`.
    ///
    /// The edges are sorted by the aligned end, in an ordered list then by the other end.
    /// `vertex_count` is the number of vertices of the aligned side (the sources of a list by
    /// source); an edge of another vertex is an error. Returns the number of edges.
    ///
    /// The `vertex_count` of an older list is taken away first, and with it the files of that list
    /// that this one does not write over. On a store the credentials need the rights to list and
    /// to delete for that (S3: `ListBucket`, `DeleteObject`): when it is refused that is the
    /// error, and nothing is written.
    pub fn write_table(&self, edges: &RecordBatch, vertex_count: u64) -> Result<u64> {
        self.list()?;
        let sorted = self.sorted_by(&self.crew(), edges, 0..vertex_count)?;
        let files = self.ready_table(&sorted, vertex_count)?;
        self.begin_whole(files.iter())?;
        self.write(files, sorted)
    }

    /// Write the edges of one vertex chunk, all its files, but no `vertex_count`: a large list
    /// comes a vertex chunk at a time, after [`begin`](Self::begin) when it is written over an
    /// older one. `vertex_count` is that of the whole aligned side.
    /// Returns the number of edges.
    pub fn write_vertex_chunk(
        &self,
        edges: &RecordBatch,
        vertex_chunk: u64,
        vertex_count: u64,
    ) -> Result<u64> {
        self.list()?;
        let (size, _) = self.sizes()?;
        let first = vertex_chunk.saturating_mul(size);
        if first >= vertex_count {
            let chunks = vertex_count.div_ceil(size);
            return Err(GraphArError::ChunkOutOfRange(vertex_chunk, chunks));
        }
        let last = (first + size).min(vertex_count);
        let sorted = self.sorted_by(&self.crew(), edges, first..last)?;
        let mut files = Vec::new();
        let vertices = 0..(last - first) as usize;
        self.ready_part(&sorted, vertex_chunk, vertices, &mut files)?;
        self.write(files, sorted)
    }

    /// `edges` in the order of the list: by the aligned end, in an ordered list then by the
    /// other end. Edges with the same ends stay in their order. The table is copied, on one thread,
    /// and every edge is kept, also one of a vertex that does not exist.
    pub fn sort(&self, edges: &RecordBatch) -> Result<RecordBatch> {
        let (src, dst) = ends_of(edges)?;
        let (key, other) = self.aligned(src, dst);
        let mut rows: Vec<u64> = (0..edges.num_rows() as u64).collect();
        let ordered = self.adj_type.is_ordered();
        rows.sort_by_key(|&r| {
            let r = r as usize;
            (key.value(r), if ordered { other.value(r) } else { 0 })
        });
        Ok(take_record_batch(edges, &UInt64Array::from(rows))?)
    }

    /// Write the ends of `edges` as they stand, as edge chunks of a vertex chunk from the edge
    /// chunk `start_chunk` on. Returns the number of edge chunks.
    pub fn write_adj_list(
        &self,
        edges: &RecordBatch,
        vertex_chunk: u64,
        start_chunk: u64,
    ) -> Result<u64> {
        let file_type = &self.list()?.file_type;
        let (size, _) = self.sizes()?;
        let (src, dst) = ends_of(edges)?;
        if self.level != ValidateLevel::None {
            let first = vertex_chunk.saturating_mul(size);
            let edges = self.edges(src, dst, first..first.saturating_add(size));
            self.checked(&self.crew(), &edges, (src, dst))?;
            let key = self.aligned(src, dst).0.values();
            if self.adj_type.is_ordered() && !key.is_sorted() {
                let list = self.adj_type.dir_name();
                let what = format!("the edges are not in the order of {list}");
                return Err(GraphArError::Other(what));
            }
        }
        let columns: Vec<ArrayRef> = vec![Arc::new(src.clone()), Arc::new(dst.clone())];
        let ends = RecordBatch::try_new(Arc::new(ends_schema()), columns)?;
        let path = |chunk| {
            self.info
                .adj_list_chunk_path(&self.adj_type, vertex_chunk, chunk)
        };
        let rows = 0..ends.num_rows();
        let files = self.ready_rows((&ends, None), rows, file_type, start_chunk, path)?;
        write_files(&self.location, &files, &self.options, self.threads)?;
        Ok(files.len() as u64)
    }

    /// Write one property group of `edges` as they stand, as edge chunks of a vertex chunk
    /// from the edge chunk `start_chunk` on. Returns the number of edge chunks.
    pub fn write_group(
        &self,
        group: &PropertyGroup,
        edges: &RecordBatch,
        vertex_chunk: u64,
        start_chunk: u64,
    ) -> Result<u64> {
        self.list()?;
        self.check_group(group)?;
        let columns = row::group_columns(edges, group, self.level)?;
        let path = |chunk| {
            Ok(self
                .info
                .property_chunk_path(&self.adj_type, group, vertex_chunk, chunk))
        };
        let (rows, file_type) = (0..columns.num_rows(), &group.file_type);
        let files = self.ready_rows((&columns, None), rows, file_type, start_chunk, path)?;
        write_files(&self.location, &files, &self.options, self.threads)?;
        Ok(files.len() as u64)
    }

    /// Write the offsets of a vertex chunk of an ordered list: where the edges of each vertex
    /// start, and the number of edges at the end.
    pub fn write_offsets(&self, vertex_chunk: u64, offsets: &[i64]) -> Result<()> {
        let file_type = &self.list()?.file_type;
        let path = self.info.offset_chunk_path(&self.adj_type, vertex_chunk)?;
        if self.level != ValidateLevel::None {
            let (size, _) = self.sizes()?;
            let rows = offsets.len() as u64;
            let grows = offsets.first() == Some(&0) && offsets.is_sorted();
            if !(2..=size + 1).contains(&rows) || !grows {
                let what = format!(
                    "offsets start at 0, do not fall and are 2 to {}: {rows} given",
                    size + 1
                );
                return Err(GraphArError::Other(what));
            }
        }
        let batch = offset_batch_from(offsets.to_vec());
        self.location
            .write_chunk(&path, file_type, &[batch], &self.options)
    }

    /// Put a file with the ends of edges that is ready, `file` of `from`, in the place of an
    /// edge chunk. The file is not read for what it holds, here and in the next two.
    pub fn put_adj_list_chunk(
        &self,
        from: &Location,
        file: &str,
        vertex_chunk: u64,
        edge_chunk: u64,
    ) -> Result<()> {
        let path = self
            .info
            .adj_list_chunk_path(&self.adj_type, vertex_chunk, edge_chunk)?;
        self.location.write(path, from.read(file)?)
    }

    /// Put a file with offsets that is ready in the place of a vertex chunk.
    pub fn put_offset_chunk(&self, from: &Location, file: &str, vertex_chunk: u64) -> Result<()> {
        let path = self.info.offset_chunk_path(&self.adj_type, vertex_chunk)?;
        self.location.write(path, from.read(file)?)
    }

    /// Put a file with a property group that is ready in the place of an edge chunk.
    pub fn put_property_chunk(
        &self,
        from: &Location,
        file: &str,
        group: &PropertyGroup,
        vertex_chunk: u64,
        edge_chunk: u64,
    ) -> Result<()> {
        self.list()?;
        self.check_group(group)?;
        let path = self
            .info
            .property_chunk_path(&self.adj_type, group, vertex_chunk, edge_chunk);
        self.location.write(path, from.read(file)?)
    }

    fn check_group(&self, group: &PropertyGroup) -> Result<()> {
        if self.info.has_property_group(group) {
            return Ok(());
        }
        let (ty, group) = (&self.info.edge_type, group.dir_name());
        let what = format!("`{group}` is no property group of {ty}");
        Err(GraphArError::Other(what))
    }

    /// Write `edge_count<N>` of a vertex chunk.
    pub fn write_edge_count(&self, vertex_chunk: u64, count: u64) -> Result<()> {
        self.list()?;
        let path = self.info.edge_count_path(&self.adj_type, vertex_chunk);
        self.location.write_count(path, count)
    }

    /// Write `vertex_count`, the number of vertices of the aligned side.
    pub fn write_vertex_count(&self, count: u64) -> Result<()> {
        self.list()?;
        let path = self.info.vertex_count_path(&self.adj_type);
        self.location.write_count(path, count)
    }

    /// The aligned end and the other one.
    fn aligned<'a>(
        &self,
        src: &'a Int64Array,
        dst: &'a Int64Array,
    ) -> (&'a Int64Array, &'a Int64Array) {
        if self.adj_type.aligned_by_src() {
            (src, dst)
        } else {
            (dst, src)
        }
    }

    /// The edges of the list whose aligned vertices are `vertices`.
    fn edges<'a>(
        &self,
        src: &'a Int64Array,
        dst: &'a Int64Array,
        vertices: Range<u64>,
    ) -> Edges<'a> {
        let (key, other) = self.aligned(src, dst);
        Edges {
            key: key.values(),
            other: other.values(),
            vertices,
            ordered: self.adj_type.is_ordered(),
        }
    }

    /// The threads of the location.
    fn crew(&self) -> Crew<'_> {
        Crew {
            cores: self.location.cores(),
            threads: self.threads,
            lent: None,
        }
    }

    /// Look at the edges. An error when an aligned end is not in their list or an end is negative.
    fn checked(
        &self,
        crew: &Crew,
        edges: &Edges,
        (src, dst): (&Int64Array, &Int64Array),
    ) -> Result<Seen> {
        let seen = sort::look(crew, edges);
        let Some(row) = seen.wrong.filter(|_| self.level != ValidateLevel::None) else {
            return Ok(seen);
        };
        let what = match edges.vertex(edges.key[row]) {
            Some(_) => "an end that is negative".into(),
            None => {
                let side = match self.adj_type.aligned_by_src() {
                    true => "source",
                    false => "destination",
                };
                let Range { start, end } = edges.vertices;
                format!("a {side} that is not in {start}..{end}")
            }
        };
        let (src, dst) = (src.value(row), dst.value(row));
        let what = format!("row {row}: the edge ({src}, {dst}) has {what}");
        Err(GraphArError::Other(what))
    }

    /// The edges of the aligned vertices `vertices`, sorted by `crew`, with their properties.
    fn sorted_by(&self, crew: &Crew, table: &RecordBatch, vertices: Range<u64>) -> Result<Sorted> {
        let (src, dst) = ends_of(table)?;
        let edges = self.edges(src, dst, vertices);
        let seen = self.checked(crew, &edges, (src, dst))?;
        let groups = self.info.property_groups.iter();
        let groups = groups.map(|g| row::group_columns(table, g, self.level));
        let groups = groups.collect::<Result<Vec<_>>>()?;
        let properties: Vec<_> = groups.iter().flat_map(|g| g.columns()).collect();
        let order = sort::sort(crew, &edges, &seen, &properties)?;
        let columns: Vec<ArrayRef> = vec![Arc::new(src.clone()), Arc::new(dst.clone())];
        Ok(Sorted {
            ends: RecordBatch::try_new(Arc::new(ends_schema()), columns)?,
            groups,
            order: Arc::new(order),
        })
    }

    /// Write the files of `sorted`. Returns the number of edges.
    fn write(&self, files: Vec<Ready>, sorted: Sorted) -> Result<u64> {
        write_files(&self.location, &files, &self.options, self.threads)?;
        Ok(self.close(files, sorted))
    }

    /// Give the memory of a list back when its files are written. Returns the number of its edges.
    fn close(&self, files: Vec<Ready>, sorted: Sorted) -> u64 {
        // they have clones of the list and of the tables
        drop(files);
        let Sorted { order, .. } = sorted;
        let edges = order.starts()[order.starts().len() - 1];
        if let Some(order) = Arc::into_inner(order) {
            order.free(self.location.cores(), self.threads);
        }
        edges as u64
    }

    /// The files of the list `sorted` of all vertices.
    fn ready_table(&self, sorted: &Sorted, vertex_count: u64) -> Result<Vec<Ready>> {
        let (size, _) = self.sizes()?;
        let chunks = vertex_count.div_ceil(size) as usize;
        // an offset is as much work as a byte of a file
        let load = Load::even(chunks, size.min(vertex_count));
        let parts = self.location.cores().par_map(load, self.threads, |chunk| {
            let chunk = chunk as u64;
            let last = (chunk * size).saturating_add(size).min(vertex_count);
            let vertices = (chunk * size) as usize..last as usize;
            let mut files = Vec::new();
            self.ready_part(sorted, chunk, vertices, &mut files)?;
            Ok(files)
        })?;
        let mut files: Vec<_> = parts.into_iter().flatten().collect();
        let path = self.info.vertex_count_path(&self.adj_type);
        files.push(Ready::new(path, Content::Last(vertex_count)));
        Ok(files)
    }

    /// Add every file of a vertex chunk, whose vertices are `vertices` of `sorted`.
    fn ready_part(
        &self,
        sorted: &Sorted,
        chunk: u64,
        vertices: Range<usize>,
        files: &mut Vec<Ready>,
    ) -> Result<()> {
        let starts = &sorted.order.starts()[vertices.start..=vertices.end];
        let first = starts[0];
        let count = starts[starts.len() - 1] - first;
        let file_type = &self.list()?.file_type;
        let rows = first..first + count;
        let order = Some(&sorted.order).filter(|order| order.is_moved());
        let aligned = Some(usize::from(!self.adj_type.aligned_by_src()));
        let path = |ec| self.info.adj_list_chunk_path(&self.adj_type, chunk, ec);
        let of = |table, aligned| (table, order.map(|order| (order, aligned)));
        let ends = of(&sorted.ends, aligned);
        files.extend(self.ready_rows(ends, rows.clone(), file_type, 0, path)?);
        for (group, all) in self.info.property_groups.iter().zip(&sorted.groups) {
            let path = |ec| {
                Ok(self
                    .info
                    .property_chunk_path(&self.adj_type, group, chunk, ec))
            };
            let all = of(all, None);
            files.extend(self.ready_rows(all, rows.clone(), &group.file_type, 0, path)?);
        }
        if self.adj_type.is_ordered() {
            let offsets = starts.iter().map(|s| (s - first) as i64).collect();
            let path = self.info.offset_chunk_path(&self.adj_type, chunk)?;
            let content = Content::Rows(file_type.clone(), offset_batch_from(offsets));
            files.push(Ready::new(path, content));
        }
        let path = self.info.edge_count_path(&self.adj_type, chunk);
        files.push(Ready::new(path, Content::Count(count as u64)));
        Ok(())
    }

    /// The rows `rows` of `all` as edge chunks at `path(start)`, `path(start + 1)`, ... When the
    /// list is in another order than this table, they are those edges of it; for the table of the
    /// ends with the column of the aligned ones.
    fn ready_rows(
        &self,
        (all, list): (&RecordBatch, Option<Put>),
        rows: Range<usize>,
        file_type: &FileType,
        start: u64,
        path: impl Fn(u64) -> Result<PathBuf>,
    ) -> Result<Vec<Ready>> {
        let (_, size) = self.sizes()?;
        let starts = rows.clone().step_by(size);
        starts
            .enumerate()
            .map(|(i, from)| {
                let (file_type, count) = (file_type.clone(), size.min(rows.end - from));
                let content = match list {
                    None => Content::Rows(file_type, all.slice(from, count)),
                    Some((order, aligned)) => {
                        let edges = from..from + count;
                        let edges = Listed::new(order.clone(), edges, all.clone(), aligned);
                        Content::Listed(file_type, edges)
                    }
                };
                Ok(Ready::new(path(start + i as u64)?, content))
            })
            .collect()
    }
}

/// Write one adjacency list of an edge type from a table of edges: [`EdgeWriter::write_table`]
/// with the default settings and checks. Returns the number of edges.
pub fn write_edge_table(
    info: &EdgeInfo,
    location: impl IntoLocation,
    adj_type: &AdjListType,
    edges: &RecordBatch,
    vertex_count: u64,
) -> Result<u64> {
    EdgeWriter::new(info.clone(), location, adj_type.clone()).write_table(edges, vertex_count)
}

/// The runs of the vertices are sorted in this many pieces at most, when there is enough to sort.
/// With fewer threads than pieces none waits long for the last piece.
const SORT_PIECES: usize = 128;
/// Fewer edges than this are not worth a piece.
const MIN_SORT_PIECE: usize = 1 << 13;
/// What it is to put an edge in its place among those of its vertex, as a [`Load`] counts it.
const SORT_EDGE: u64 = 4;

/// Counting sort of the edge rows by `key` into a permutation, then (for
/// ordered lists) each vertex's run by `other`, on up to `threads` threads of `cores`.
///
/// Returns `(perm, starts)`: `perm` lists the kept rows (key `< vertex_count`)
/// sorted by `(key, other)` — or by key with insertion order within a vertex
/// when `ordered` is false — and `starts` has `vertex_count + 1` entries,
/// `starts[v]..starts[v + 1]` being vertex v's range in `perm`. O(E + V) for
/// the bucket pass plus O(Σ d_v log d_v) for the per-vertex runs; the edge
/// columns are never moved, each file takes its rows of `perm` when it is written.
fn sort_edges(
    cores: &Cores,
    key: &[i64],
    other: &[i64],
    vertex_count: u64,
    ordered: bool,
    threads: Option<usize>,
) -> Result<(Vec<u64>, Vec<usize>)> {
    let v = vertex_count as usize;
    let mut starts = vec![0usize; v + 1];
    for &k in key {
        if (k as u64) < vertex_count {
            starts[k as usize + 1] += 1;
        }
    }
    for i in 1..=v {
        starts[i] += starts[i - 1];
    }
    let mut perm = vec![0u64; starts[v]];
    let mut next = starts.clone();
    for (i, &k) in key.iter().enumerate() {
        if (k as u64) < vertex_count {
            perm[next[k as usize]] = i as u64;
            next[k as usize] += 1;
        }
    }
    if ordered {
        let edges = perm.len();
        let pieces = (edges / MIN_SORT_PIECE).clamp(1, SORT_PIECES);
        // about as many edges in each, cut where a vertex starts
        let (mut rest, mut from) = (&mut perm[..], 0);
        let mut jobs = Vec::with_capacity(pieces);
        let mut sizes = Vec::with_capacity(pieces);
        for piece in 1..=pieces {
            let to = match piece == pieces {
                true => v,
                false => starts.partition_point(|s| *s <= edges / pieces * piece) - 1,
            };
            let (runs, after) = rest.split_at_mut(starts[to] - starts[from]);
            sizes.push(runs.len() as u64 * SORT_EDGE);
            jobs.push(Mutex::new((from..to, runs)));
            (rest, from) = (after, to);
        }
        cores.par_map(Load::of(sizes), threads, |job| {
            let mut job = jobs[job].lock().unwrap_or_else(|e| e.into_inner());
            let (vertices, runs) = &mut *job;
            let first = starts[vertices.start];
            for w in starts[vertices.start..=vertices.end].windows(2) {
                let run = &mut runs[w[0] - first..w[1] - first];
                if run.len() > 1 {
                    run.sort_unstable_by_key(|&i| (other[i as usize], i));
                }
            }
            Ok(())
        })?;
    }
    Ok((perm, starts))
}

fn offset_batch_from(offsets: Vec<i64>) -> RecordBatch {
    let schema = Arc::new(Schema::new(vec![Field::new(
        OFFSET_COL,
        ArrowDataType::Int64,
        false,
    )]));
    RecordBatch::try_new(schema, vec![Arc::new(Int64Array::from(offsets))])
        .expect("one non-null int64 column")
}

/// CSR offsets of one vertex chunk `[v_start, v_end)`: `v_end - v_start + 1`
/// prefix sums over the (aligned-side) keys of the chunk's edges. The plain
/// way, for the tests: the writer cuts the offsets from the `starts` of the list ([`Order`]).
#[cfg(test)]
fn build_offset_batch(keys: &[u64], v_start: u64, v_end: u64) -> Result<RecordBatch> {
    let mut hist = vec![0i64; (v_end - v_start) as usize];
    for &k in keys {
        let slot = k.saturating_sub(v_start) as usize;
        if slot < hist.len() {
            hist[slot] += 1;
        }
    }
    let mut offsets = Vec::with_capacity(hist.len() + 1);
    let mut running = 0i64;
    offsets.push(0);
    for count in hist {
        running += count;
        offsets.push(running);
    }
    let schema = Arc::new(Schema::new(vec![Field::new(
        OFFSET_COL,
        ArrowDataType::Int64,
        false,
    )]));
    Ok(RecordBatch::try_new(
        schema,
        vec![Arc::new(Int64Array::from(offsets))],
    )?)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn offsets_of(batch: &RecordBatch) -> Vec<i64> {
        batch
            .column(0)
            .as_any()
            .downcast_ref::<Int64Array>()
            .unwrap()
            .values()
            .to_vec()
    }

    #[test]
    fn offset_batch_is_prefix_sum_over_aligned_keys() {
        // keys of a chunk [0, 3): two edges on 0, one on 1, one on 2.
        let batch = build_offset_batch(&[0, 0, 1, 2], 0, 3).unwrap();
        assert_eq!(offsets_of(&batch), vec![0, 2, 3, 4]);
        assert_eq!(batch.schema().field(0).name(), OFFSET_COL);
    }

    #[test]
    fn offset_batch_is_relative_to_chunk_start() {
        let batch = build_offset_batch(&[10, 11, 11], 10, 12).unwrap();
        assert_eq!(offsets_of(&batch), vec![0, 1, 3]);
    }

    /// Property test: `sort_edges` agrees with the plain tuple sort
    /// `(key, other, row).sort_unstable()` on the permutation, and its
    /// `starts` equals the histogram offsets, for random inputs with
    /// out-of-range (dropped) keys.
    #[test]
    fn counting_sort_matches_plain_sort() {
        let mut x = 0x9E37_79B9_7F4A_7C15u64;
        let mut rnd = move || {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            x
        };
        for round in 0..300 {
            let vertex_count = 1 + rnd() % 50;
            let n = (rnd() % 300) as usize;
            let ordered = rnd() % 2 == 0;
            let key: Vec<i64> = (0..n)
                .map(|_| {
                    if rnd() % 20 == 0 {
                        (rnd() % 100) as i64 - 50
                    } else {
                        (rnd() % vertex_count) as i64
                    }
                })
                .collect();
            let other: Vec<i64> = (0..n).map(|_| (rnd() % 7) as i64).collect();

            let (perm, starts) =
                sort_edges(&Cores::default(), &key, &other, vertex_count, ordered, None).unwrap();

            let mut plain: Vec<(u64, i64, usize)> = (0..n)
                .filter(|&i| (key[i] as u64) < vertex_count)
                .map(|i| (key[i] as u64, if ordered { other[i] } else { 0 }, i))
                .collect();
            plain.sort_unstable();
            let want: Vec<u64> = plain.iter().map(|p| p.2 as u64).collect();
            assert_eq!(perm, want, "round {round} (ordered {ordered}): permutation");

            let kept: Vec<u64> = plain.iter().map(|p| p.0).collect();
            let hist = build_offset_batch(&kept, 0, vertex_count).unwrap();
            let want: Vec<usize> = offsets_of(&hist).into_iter().map(|o| o as usize).collect();
            assert_eq!(starts, want, "round {round}: starts");
        }
    }

    #[test]
    fn add_property_replaces_an_existing_name() {
        let e = Edge::new(1, 2)
            .add_property("w", PropertyValue::Int64(1))
            .add_property("w", PropertyValue::Int64(2))
            .add_property("x", PropertyValue::Bool(true));
        assert!(matches!(e.get("w"), Some(PropertyValue::Int64(2))));
        assert!(matches!(e.get("x"), Some(PropertyValue::Bool(true))));
        assert!(e.get("missing").is_none());
        assert_eq!(e.properties.len(), 2);
    }
}
