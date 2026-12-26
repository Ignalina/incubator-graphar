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

#[cfg(feature = "engine")]
mod engine;

use std::{
    path::{Path, PathBuf},
    sync::Arc,
};

use arrow_array::{Array, ArrayRef, BooleanArray, Int64Array, RecordBatch, cast::AsArray};
use arrow_schema::{DataType as ArrowDataType, Field, Schema};

use crate::{
    error::{GraphArError, Result},
    general_params::LABEL_COL,
    location::{IntoLocation, Location},
    metadata::{PropertyGroup, VertexInfo},
    types::FileType,
    writer::{
        Content, Ready, chunk_path, left_over,
        options::{ValidateLevel, WriterOptions},
        remove_files,
        row::{self, HasProperties, Properties, PropertyValue},
        write_files,
    },
};

/// In-memory vertex with typed property values.
///
/// Properties live in a small `Vec` rather than a `HashMap`: a vertex carries
/// a handful of them, a linear scan over a few names beats hashing, and it is
/// one allocation per vertex instead of a hash table (see `docs/perf.md`).
#[derive(Debug, Clone, Default)]
pub struct Vertex {
    properties: Properties,
    labels: Vec<String>,
}

impl Vertex {
    pub fn new() -> Self {
        Self::default()
    }

    /// Set a property; setting an existing name replaces its value.
    pub fn add_property(mut self, name: impl Into<String>, value: PropertyValue) -> Self {
        row::set(&mut self.properties, name.into(), value);
        self
    }

    /// Add one value to a property that holds a list or a set.
    pub fn append_property(mut self, name: impl Into<String>, value: PropertyValue) -> Self {
        row::append(&mut self.properties, name.into(), value);
        self
    }

    /// Give the vertex a label, one of those its [`VertexInfo`] declares.
    pub fn add_label(mut self, label: impl Into<String>) -> Self {
        self.labels.push(label.into());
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

impl HasProperties for Vertex {
    #[inline]
    fn property_list(&self) -> &[(String, PropertyValue)] {
        &self.properties
    }
}

/// Builds a vertex type from single vertices and writes it to a folder or a store.
pub struct VerticesBuilder {
    writer: VertexWriter,
    /// The index of the first vertex.
    start: u64,
    vertices: Vec<Vertex>,
    written: bool,
}

impl VerticesBuilder {
    /// Give each writer of a graph a clone of one [`Location`]: the clones share one set of
    /// threads.
    pub fn new(info: VertexInfo, location: impl IntoLocation) -> Self {
        Self {
            writer: VertexWriter::new(info, location),
            start: 0,
            vertices: Vec::new(),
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

    /// The first vertex has the index `vertex`, the first of a vertex chunk: the vertices
    /// before it are written by another builder.
    ///
    /// Write such parts in the order of their vertices: each [`dump`](Self::dump) sets
    /// `vertex_count` to the end of its own part, so one that comes after a later part hides the
    /// vertices of that.
    pub fn starting_at(mut self, vertex: u64) -> Self {
        self.start = vertex;
        self
    }

    pub fn add_vertex(&mut self, vertex: Vertex) {
        self.vertices.push(vertex);
    }

    /// Put `vertex` at the index `index`. Indices before it with no vertex yet get one
    /// without properties.
    pub fn add_vertex_at(&mut self, index: u64, vertex: Vertex) -> Result<()> {
        let Some(at) = index.checked_sub(self.start) else {
            let what = format!("vertex {index} is before {}, the first here", self.start);
            return Err(GraphArError::Other(what));
        };
        let at = at as usize;
        if at >= self.vertices.len() {
            self.vertices.resize(at + 1, Vertex::default());
        }
        self.vertices[at] = vertex;
        Ok(())
    }

    /// Set the property `name` of every vertex added so far, one value for each.
    pub fn add_property_column(&mut self, name: &str, values: Vec<PropertyValue>) -> Result<()> {
        if values.len() != self.vertices.len() {
            let (values, vertices) = (values.len(), self.vertices.len());
            let what = format!("`{name}`: {values} values for {vertices} vertices");
            return Err(GraphArError::Other(what));
        }
        for (vertex, value) in self.vertices.iter_mut().zip(values) {
            row::set(&mut vertex.properties, name.to_string(), value);
        }
        Ok(())
    }

    /// Write the vertices as chunks of every property group, the label chunks when the vertex
    /// type declares labels, and `vertex_count`. Nothing is written when a check fails.
    /// Returns the number of vertex chunks written.
    pub fn dump(&mut self) -> Result<u64> {
        let (info, level) = (&self.writer.info, self.writer.level);
        if self.written && level != ValidateLevel::None {
            let what = "dump: this builder has written its vertices, another would write over them";
            return Err(GraphArError::Other(what.into()));
        }
        let size = self.writer.chunk_size()?;
        if !self.start.is_multiple_of(size) {
            let what = format!("vertex {} is inside a chunk of {size}", self.start);
            return Err(GraphArError::Other(what));
        }
        row::check_rows(&self.vertices, self.start, &info.property_groups, level)?;
        let mut labels = LabelColumns::new(&info.labels, self.vertices.len());
        for (row, v) in self.vertices.iter().enumerate() {
            for label in &v.labels {
                labels.set(row, label);
            }
        }
        let labels = labels.into_batch()?;
        let groups = info.property_groups.iter();
        let groups = groups
            .map(|g| {
                row::group_columns(
                    &row::build_record_batch_for_edges(&self.vertices, g)?,
                    g,
                    level,
                )
            })
            .collect::<Result<Vec<_>>>()?;
        let first = self.start / size;
        // vertices after all that are there write over no file: the older ones stay readable
        let place = &self.writer.location;
        let older = match self.start {
            0 => Some(u64::MAX),
            _ => place.count_if_any(&info.vertex_count_path())?,
        };
        if older.is_some_and(|older| older > self.start) {
            self.writer.begin()?;
        }
        let chunks = self.writer.write_all(&groups, labels.as_ref(), first)?;
        self.writer
            .write_count(self.start + self.vertices.len() as u64)?;
        self.vertices.clear();
        self.written = true;
        Ok(chunks)
    }

    /// The number of vertices added and not written yet.
    pub fn vertex_count(&self) -> usize {
        self.vertices.len()
    }
}

/// One boolean column per declared label, a row per vertex.
struct LabelColumns<'a> {
    names: &'a [String],
    columns: Vec<Vec<bool>>,
}

impl<'a> LabelColumns<'a> {
    fn new(names: &'a [String], rows: usize) -> Self {
        Self {
            names,
            columns: vec![vec![false; rows]; names.len()],
        }
    }

    /// Give vertex `row` the label `label`. A label the vertex type does not declare is
    /// left out, as GraphAr C++ does.
    fn set(&mut self, row: usize, label: &str) {
        if let Some(i) = self.names.iter().position(|n| n == label) {
            self.columns[i][row] = true;
        }
    }

    /// The labels of a [`LABEL_COL`] column.
    fn from_column(names: &'a [String], column: &ArrayRef) -> Result<Self> {
        let mut out = Self::new(names, column.len());
        if matches!(
            column.data_type(),
            ArrowDataType::List(_) | ArrowDataType::LargeList(_)
        ) {
            let item = Arc::new(Field::new("item", ArrowDataType::Utf8, true));
            let lists = arrow::compute::cast(column, &ArrowDataType::List(item))?;
            let lists = lists.as_list::<i32>();
            let (items, ends) = (lists.values().as_string::<i32>(), lists.value_offsets());
            for row in (0..lists.len()).filter(|row| lists.is_valid(*row)) {
                let items = (ends[row] as usize..ends[row + 1] as usize)
                    .filter(|i| items.is_valid(*i))
                    .map(|i| items.value(i));
                for label in items {
                    out.set(row, label);
                }
            }
        } else {
            let texts = arrow::compute::cast(column, &ArrowDataType::Utf8)?;
            for (row, text) in texts.as_string::<i32>().iter().enumerate() {
                let labels = text.unwrap_or_default().split(';');
                for label in labels.filter(|l| !l.is_empty()) {
                    out.set(row, label);
                }
            }
        }
        Ok(out)
    }

    /// The columns in the declared order and no index column, as the C++ writer has them.
    /// `None` when no label is declared.
    fn into_batch(self) -> Result<Option<RecordBatch>> {
        if self.names.is_empty() {
            return Ok(None);
        }
        let fields = self.names.iter();
        let fields: Vec<_> = fields
            .map(|n| Field::new(n, ArrowDataType::Boolean, true))
            .collect();
        let columns = self.columns.into_iter();
        let columns = columns
            .map(|c| Arc::new(BooleanArray::from(c)) as ArrayRef)
            .collect();
        let schema = Arc::new(Schema::new(fields));
        Ok(Some(RecordBatch::try_new(schema, columns)?))
    }
}

/// Prepend the absolute `_graphArVertexIndex` column (`start..start+rows`).
pub(crate) fn with_vertex_index(batch: RecordBatch, start: u64) -> Result<RecordBatch> {
    let rows = batch.num_rows() as i64;
    let start = start as i64;
    let index: ArrayRef = Arc::new(Int64Array::from_iter_values(start..start + rows));
    let mut fields = vec![Arc::new(Field::new(
        crate::general_params::VERTEX_INDEX_COL,
        ArrowDataType::Int64,
        false,
    ))];
    fields.extend(batch.schema().fields().iter().cloned());
    let mut columns = vec![index];
    columns.extend(batch.columns().iter().cloned());
    Ok(RecordBatch::try_new(
        Arc::new(Schema::new(fields)),
        columns,
    )?)
}

/// Writes the chunks of a vertex type from tables, to a folder or a store: all at once, or a
/// part at a time.
///
/// A table has a column per property, by name and in any order; other columns are ignored.
/// Nothing of a table is written before all of it is checked.
#[derive(Clone)]
pub struct VertexWriter {
    info: VertexInfo,
    location: Location,
    options: WriterOptions,
    level: ValidateLevel,
    threads: Option<usize>,
}

impl VertexWriter {
    /// Give each writer of a graph a clone of one [`Location`]: the clones share one set of
    /// threads.
    pub fn new(info: VertexInfo, location: impl IntoLocation) -> Self {
        Self {
            info,
            location: location.into_location(),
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

    pub fn vertex_info(&self) -> &VertexInfo {
        &self.info
    }

    fn chunk_size(&self) -> Result<u64> {
        match self.info.chunk_size {
            0 => Err(GraphArError::Other("chunk_size must be > 0".into())),
            size => Ok(size),
        }
    }

    /// Take away the `vertex_count` of vertices that are there already. Until
    /// [`write_count`](Self::write_count) they are then an error for a reader, so vertices that are
    /// written over them piece by piece and are cut off are not read as a mix of both.
    /// [`write_table`](Self::write_table) does this by itself; no method that writes a piece does.
    /// On a store the credentials need the right to delete (S3: `DeleteObject`).
    pub fn begin(&self) -> Result<()> {
        self.location.remove(&self.info.vertex_count_path())
    }

    /// [`begin`](Self::begin) for vertices whose files are `files`: with it go the files of the
    /// older ones that they do not write over. Readers that go by the folder would read these.
    fn begin_whole<'a>(&self, files: impl Iterator<Item = &'a Ready>) -> Result<()> {
        // asked first: when it is refused the older vertices are still whole
        let folder = Path::new(&self.info.prefix);
        let old = left_over(&self.location, folder, files, |file| self.in_layout(file))?;
        self.begin()?;
        remove_files(&self.location, &old, self.threads)
    }

    /// The path of `file` when it is a chunk file of a property group or of the labels.
    fn in_layout(&self, file: &str) -> Option<PathBuf> {
        let info = &self.info;
        let mut groups = info.property_groups.iter();
        let of_group = groups.find_map(|g| {
            let path = |n| Some(info.chunk_path(g, n));
            chunk_path(file, &g.file_type, path)
        });
        of_group.or_else(|| {
            let path = |n| (!info.labels.is_empty()).then(|| info.label_chunk_path(n));
            chunk_path(file, &FileType::Parquet, path)
        })
    }

    /// Write the whole vertex type: row `i` is vertex `i`. Returns the number of vertices.
    ///
    /// When labels are declared, the column [`LABEL_COL`] gives those of each vertex, as a
    /// list or as text with `;` between them. A label that is not declared is left out, as
    /// GraphAr C++ does.
    ///
    /// The `vertex_count` of older vertices is taken away first, and with it the files of these
    /// that the new ones do not write over. On a store the credentials need the rights to list
    /// and to delete for that (S3: `ListBucket`, `DeleteObject`): when it is refused that is the
    /// error, and nothing is written.
    pub fn write_table(&self, table: &RecordBatch) -> Result<u64> {
        let files = self.ready_table(table)?;
        self.begin_whole(files.iter())?;
        self.write(&files)?;
        Ok(table.num_rows() as u64)
    }

    /// The files of the whole vertex type `table`.
    fn ready_table(&self, table: &RecordBatch) -> Result<Vec<Ready>> {
        let (groups, labels) = self.checked(table)?;
        let (_, mut files) = self.ready_all(&groups, labels.as_ref(), 0)?;
        let count = Content::Last(table.num_rows() as u64);
        files.push(Ready::new(self.info.vertex_count_path(), count));
        Ok(files)
    }

    /// Write the vertices that start with the vertex chunk `start_chunk`, every property group
    /// and the labels, but no `vertex_count`: a large table comes a part at a time, each part
    /// but the last of whole chunks, after [`begin`](Self::begin) when it is written over an older
    /// one. Returns the number of vertex chunks.
    pub fn write_table_from(&self, table: &RecordBatch, start_chunk: u64) -> Result<u64> {
        let (groups, labels) = self.checked(table)?;
        self.write_all(&groups, labels.as_ref(), start_chunk)
    }

    /// The columns of every property group and of the labels.
    fn checked(&self, table: &RecordBatch) -> Result<(Vec<RecordBatch>, Option<RecordBatch>)> {
        self.chunk_size()?;
        let groups = self.info.property_groups.iter();
        let groups = groups.map(|g| row::group_columns(table, g, self.level));
        Ok((groups.collect::<Result<_>>()?, self.labels_of(table)?))
    }

    /// Write one property group of the vertices that start with the chunk `start_chunk`.
    pub fn write_group(
        &self,
        group: &PropertyGroup,
        table: &RecordBatch,
        start_chunk: u64,
    ) -> Result<u64> {
        self.check_group(group)?;
        let columns = row::group_columns(table, group, self.level)?;
        self.write_columns(group, &columns, start_chunk)
    }

    /// Write the labels alone, from the column [`LABEL_COL`] of the vertices that start with
    /// the chunk `start_chunk`.
    pub fn write_labels(&self, table: &RecordBatch, start_chunk: u64) -> Result<u64> {
        match self.labels_of(table)? {
            Some(labels) => self.write_label_columns(&labels, start_chunk),
            None => Ok(0),
        }
    }

    /// Put a chunk file that is ready, `file` of `from`, in the place of the chunk `chunk` of
    /// `group`. The file is not read for what it holds.
    pub fn put_chunk(
        &self,
        from: &Location,
        file: &str,
        group: &PropertyGroup,
        chunk: u64,
    ) -> Result<()> {
        self.check_group(group)?;
        let bytes = from.read(file)?;
        self.location
            .write(self.info.chunk_path(group, chunk), bytes)
    }

    fn check_group(&self, group: &PropertyGroup) -> Result<()> {
        if self.info.has_property_group(group) {
            return Ok(());
        }
        let (ty, group) = (&self.info.vertex_type, group.dir_name());
        let what = format!("`{group}` is no property group of {ty}");
        Err(GraphArError::Other(what))
    }

    /// Write `vertex_count`.
    pub fn write_count(&self, count: u64) -> Result<()> {
        let path = self.info.vertex_count_path();
        self.location.write_count(path, count)
    }

    fn labels_of(&self, table: &RecordBatch) -> Result<Option<RecordBatch>> {
        if self.info.labels.is_empty() {
            return Ok(None);
        }
        let column = table
            .column_by_name(LABEL_COL)
            .ok_or_else(|| GraphArError::PropertyNotFound(LABEL_COL.into()))?;
        LabelColumns::from_column(&self.info.labels, column)?.into_batch()
    }

    /// Write checked columns, those of each group in the order of the info file.
    fn write_all(
        &self,
        groups: &[RecordBatch],
        labels: Option<&RecordBatch>,
        start_chunk: u64,
    ) -> Result<u64> {
        let (chunks, files) = self.ready_all(groups, labels, start_chunk)?;
        self.write(&files)?;
        Ok(chunks)
    }

    /// The number of vertex chunks, and the files of the groups and of the labels.
    fn ready_all(
        &self,
        groups: &[RecordBatch],
        labels: Option<&RecordBatch>,
        start: u64,
    ) -> Result<(u64, Vec<Ready>)> {
        let (mut files, mut chunks) = (Vec::new(), 0);
        for (group, columns) in self.info.property_groups.iter().zip(groups) {
            chunks = self.ready(group, columns, start, &mut files)?;
        }
        if let Some(labels) = labels {
            chunks = self.ready_labels(labels, start, &mut files)?;
        }
        Ok((chunks, files))
    }

    fn write(&self, files: &[Ready]) -> Result<()> {
        write_files(&self.location, files, &self.options, None, self.threads)
    }

    fn write_columns(&self, group: &PropertyGroup, all: &RecordBatch, start: u64) -> Result<u64> {
        let mut files = Vec::new();
        let chunks = self.ready(group, all, start, &mut files)?;
        self.write(&files)?;
        Ok(chunks)
    }

    fn write_label_columns(&self, all: &RecordBatch, start: u64) -> Result<u64> {
        let mut files = Vec::new();
        let chunks = self.ready_labels(all, start, &mut files)?;
        self.write(&files)?;
        Ok(chunks)
    }

    /// Add the chunk files of the labels to `files`. Returns the number of chunks.
    fn ready_labels(&self, all: &RecordBatch, start: u64, files: &mut Vec<Ready>) -> Result<u64> {
        let before = files.len();
        files.extend(self.each_chunk(all, start)?.map(|(chunk, rows)| {
            Ready::new(self.info.label_chunk_path(chunk), Content::Labels(rows))
        }));
        Ok((files.len() - before) as u64)
    }

    /// Add the chunk files of a group to `files`. Returns the number of chunks.
    fn ready(
        &self,
        group: &PropertyGroup,
        all: &RecordBatch,
        start: u64,
        files: &mut Vec<Ready>,
    ) -> Result<u64> {
        let before = files.len();
        files.extend(self.each_chunk(all, start)?.map(|(chunk, rows)| {
            let first = chunk * self.info.chunk_size;
            let content = Content::Vertices(group.file_type.clone(), rows, first);
            Ready::new(self.info.chunk_path(group, chunk), content)
        }));
        Ok((files.len() - before) as u64)
    }

    /// The rows of each vertex chunk, with its number, from `start` on.
    fn each_chunk<'a>(
        &self,
        all: &'a RecordBatch,
        start: u64,
    ) -> Result<impl Iterator<Item = (u64, RecordBatch)> + use<'a>> {
        let size = usize::try_from(self.chunk_size()?).unwrap_or(usize::MAX);
        let starts = (0..all.num_rows()).step_by(size);
        Ok(starts.enumerate().map(move |(i, from)| {
            let rows = all.slice(from, size.min(all.num_rows() - from));
            (start + i as u64, rows)
        }))
    }
}

/// Write a whole vertex type from a table: [`VertexWriter::write_table`] with the default
/// settings and checks. Returns the number of vertices.
pub fn write_vertex_table(
    info: &VertexInfo,
    location: impl IntoLocation,
    table: &RecordBatch,
) -> Result<u64> {
    VertexWriter::new(info.clone(), location).write_table(table)
}
