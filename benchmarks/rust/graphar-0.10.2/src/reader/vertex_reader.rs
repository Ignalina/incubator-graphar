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

//! The reader of a vertex type: its property groups and its labels.

#[cfg(feature = "engine")]
mod engine;

use std::{
    ops::{Range, RangeInclusive},
    sync::Arc,
};

use arrow_array::{Array, BooleanArray, RecordBatch, cast::AsArray, types::Int64Type};
use arrow_schema::{DataType, Field, Schema};

use crate::{
    collection::VerticesCollection,
    cores::{LOOK, Load, OPEN},
    engine::{Batches, Wanted},
    error::{GraphArError, Result},
    filter::Expr,
    general_params::VERTEX_INDEX_COL,
    io::parquet::MetadataCache,
    location::{ChunkFile, Found, IntoLocation, Location, Reading, key},
    metadata::{PropertyGroup, VertexInfo},
    reader::scan::{self, Chunk, Part, Rows},
    stats::{PropertyStats, Values},
    types::FileType,
    writer::options::CsvOptions,
};

/// The batches of all tables; one was asked for.
fn flat(tables: Vec<Vec<RecordBatch>>) -> Vec<RecordBatch> {
    tables.into_iter().flatten().collect()
}

/// Reads the vertex chunks of a vertex type, from a folder or a store (see [`Location`]).
pub struct VertexReader {
    info: VertexInfo,
    location: Location,
    vertex_count: u64,
    /// Decode threads for multi-chunk reads; `None` = all cores.
    threads: Option<usize>,
    csv: CsvOptions,
}

impl VertexReader {
    /// A reader of the vertex type `info` with `vertex_count` vertices.
    /// [`open`](Self::open) takes this number from the `vertex_count` file.
    pub fn new(info: VertexInfo, location: impl IntoLocation, vertex_count: u64) -> Self {
        Self {
            info,
            location: location.into_location(),
            vertex_count,
            threads: None,
            csv: CsvOptions::default(),
        }
    }

    /// Read CSV chunks written with `csv`: what
    /// [`WriterOptions::csv`](crate::WriterOptions::csv) was.
    pub fn with_csv(mut self, csv: CsvOptions) -> Self {
        self.csv = csv;
        self
    }

    /// Cap the decode threads used by the multi-chunk reads (`1` = serial).
    pub fn with_threads(mut self, threads: usize) -> Self {
        self.threads = Some(threads.max(1));
        self
    }

    /// Open a vertex type, taking the vertex count from its `vertex_count` file. Give each reader
    /// of a graph a clone of one [`Location`]: the clones share one set of threads.
    pub fn open(info: VertexInfo, location: impl IntoLocation) -> Result<Self> {
        let location = location.into_location();
        let vertex_count = location.read_count(info.vertex_count_path())?;
        Ok(Self::new(info, location, vertex_count))
    }

    pub fn vertex_count(&self) -> u64 {
        self.vertex_count
    }

    pub fn vertex_info(&self) -> &VertexInfo {
        &self.info
    }

    pub fn chunk_count(&self) -> u64 {
        self.info.chunk_count(self.vertex_count)
    }

    /// Read all chunks for a property group, one batch a Parquet chunk, in the order of the
    /// vertices. All cores work on them (see [`with_threads`](Self::with_threads)).
    pub fn read_property_group(&self, group: &PropertyGroup) -> Result<Vec<RecordBatch>> {
        let chunks = self.chunk_count();
        self.read_chunks(chunks, &[(group, None)], Batches::OfFiles)
            .map(flat)
    }

    /// The first `chunks` chunks of each of `groups`: every column, or those that are named.
    fn read_chunks(
        &self,
        chunks: u64,
        groups: &[(&PropertyGroup, Option<&[&str]>)],
        batches: Batches,
    ) -> Result<Vec<Vec<RecordBatch>>> {
        let names: Vec<_> = groups.iter().map(|(group, _)| *group).collect();
        let files = self.files(&names, chunks)?;
        let tables = groups.iter().zip(&files);
        let tables = tables.map(|((group, columns), files)| Wanted {
            files: files.iter().collect(),
            file_type: &group.file_type,
            columns: *columns,
        });
        let tables: Vec<Wanted> = tables.collect();
        let whole = self.location.read_tables(self.threads, &tables, batches)?;
        let left = files.iter().zip(&whole).enumerate();
        let left = left.filter(|(_, (_, whole))| whole.is_none());
        let left: Vec<_> = left
            .flat_map(|(group, (files, _))| files.iter().map(move |file| (group, file)))
            .collect();
        let load = Load::of(left.iter().map(|(_, file)| file.work()));
        let read = self.par_map(load, |i| {
            let (group, file) = left[i];
            let (group, columns) = groups[group];
            self.read_file(group, file, columns)
        })?;
        let whole = whole.into_iter();
        let mut out: Vec<_> = whole
            .map(|table| table.map_or_else(Vec::new, |table| table.batches))
            .collect();
        for ((group, _), batches) in left.into_iter().zip(read) {
            out[group].extend(batches);
        }
        Ok(out)
    }

    /// The files of the first `chunks` chunks of each of `groups`, all looked for at the same
    /// time.
    fn files(&self, groups: &[&PropertyGroup], chunks: u64) -> Result<Vec<Vec<ChunkFile>>> {
        let place = match chunks {
            // to list a folder is one request too
            0 | 1 => self.location.clone(),
            _ => {
                let folders = groups.iter().map(|group| self.info.group_path(group));
                self.location.listed(&folders.collect::<Vec<_>>())
            }
        };
        let chunks = chunks as usize;
        let files = self.par_map(Load::even(groups.len() * chunks, LOOK), |i| {
            self.chunk_file_in(&place, groups[i / chunks], (i % chunks) as u64)
        })?;
        let mut files = files.into_iter();
        let mut of_a_group = |_| files.by_ref().take(chunks).collect();
        Ok(groups.iter().map(&mut of_a_group).collect())
    }

    /// A chunk file of a property group: every column, or only `columns`.
    fn read_file(
        &self,
        group: &PropertyGroup,
        chunk: &ChunkFile,
        columns: Option<&[&str]>,
    ) -> Result<Vec<RecordBatch>> {
        let ChunkFile { file, rows } = chunk;
        let schema = group.arrow_schema();
        let (location, how) = (&self.location, self.how(&schema));
        let read = match columns {
            None => location.read_chunk(&file.path, &group.file_type, how)?,
            Some(columns) => location.read_columns(file, &group.file_type, columns, how)?,
        };
        super::whole(&location.name(&file.path), rows, read)
    }

    /// `f` of each piece of `load`, on the threads of the location.
    fn par_map<T: Send>(
        &self,
        load: Load,
        f: impl Fn(usize) -> Result<T> + Sync,
    ) -> Result<Vec<T>> {
        self.location.par_map(load, self.threads, f)
    }

    /// Chunk files of which only their number is known, a column or two of each to be read.
    fn load_of(&self, files: usize) -> Load {
        let rows = self.info.chunk_size.min(self.vertex_count);
        Load::even(files, OPEN + rows.saturating_mul(8))
    }

    fn how<'a>(&'a self, declared: &'a Schema) -> Reading<'a> {
        let csv = &self.csv;
        Reading { declared, csv }
    }

    /// The rows a chunk must hold: a full chunk, the last one what is left of the vertex
    /// count.
    fn chunk_rows(&self, chunk_index: u64) -> RangeInclusive<u64> {
        let size = self.info.chunk_size;
        let before = chunk_index.saturating_mul(size);
        let rows = self.vertex_count.saturating_sub(before).min(size);
        rows..=rows
    }

    /// The file of a property group's chunk, in its location, and the rows it must hold.
    fn chunk_file(&self, group: &PropertyGroup, chunk_index: u64) -> Result<ChunkFile> {
        self.chunk_file_in(&self.location, group, chunk_index)
    }

    /// The same, looked for in `place`: this location, or what it has listed of itself.
    fn chunk_file_in(
        &self,
        place: &Location,
        group: &PropertyGroup,
        chunk_index: u64,
    ) -> Result<ChunkFile> {
        self.info.checked_chunk_size()?;
        let rel = self.info.chunk_path(group, chunk_index);
        let file = place
            .find_chunk(&rel, &group.file_type)?
            .ok_or_else(|| GraphArError::ChunkOutOfRange(chunk_index, self.chunk_count()))?;
        let rows = self.chunk_rows(chunk_index);
        Ok(ChunkFile { file, rows })
    }

    /// Read a single chunk for a property group. A chunk with another number of rows than
    /// the vertex count gives it is an error, here and in every read of this type.
    pub fn read_property_group_chunk(
        &self,
        group: &PropertyGroup,
        chunk_index: u64,
    ) -> Result<Vec<RecordBatch>> {
        self.read_file(group, &self.chunk_file(group, chunk_index)?, None)
    }

    /// The vertices `vertices` of a property group, read from the chunks that hold them; of
    /// Parquet only the pages with those rows.
    pub fn read_group_rows(
        &self,
        group: &PropertyGroup,
        vertices: Range<u64>,
    ) -> Result<Vec<RecordBatch>> {
        if vertices.start > vertices.end || vertices.end > self.vertex_count {
            return Err(GraphArError::Other(format!(
                "vertices {}..{} are not a range within the {}",
                vertices.start, vertices.end, self.vertex_count
            )));
        }
        let (size, schema) = (self.info.checked_chunk_size()?, group.arrow_schema());
        let cache = MetadataCache::new();
        let mut out = Vec::new();
        let mut at = vertices.start;
        while at < vertices.end {
            let row = at % size;
            let take = (vertices.end - at).min(size - row);
            let ChunkFile { file, .. } = self.chunk_file(group, at / size)?;
            let rows = (row as usize, take as usize);
            let how = self.how(&schema);
            let read = self
                .location
                .read_rows(&file, &group.file_type, rows, None, &cache, how)?;
            out.extend(super::whole(
                &self.location.name(&file.path),
                &(take..=take),
                read,
            )?);
            at += take;
        }
        Ok(out)
    }

    /// The chunk files of a property group, in order, as paths from the place of the graph.
    pub fn chunk_files(&self, group: &PropertyGroup) -> Result<Vec<String>> {
        let chunks = 0..self.chunk_count();
        chunks
            .map(|chunk| Ok(key(&self.chunk_file(group, chunk)?.file.path)))
            .collect()
    }

    /// The chunk file of a property group that holds vertex `v`.
    pub fn chunk_file_of(&self, group: &PropertyGroup, v: u64) -> Result<String> {
        if v >= self.vertex_count {
            let what = format!("vertex {v} is not one of the {}", self.vertex_count);
            return Err(GraphArError::Other(what));
        }
        let chunk = v / self.info.checked_chunk_size()?;
        Ok(key(&self.chunk_file(group, chunk)?.file.path))
    }

    /// Read every property group and merge them into one row-aligned batch
    /// holding all columns of this vertex type.
    pub fn read_merged(&self) -> Result<RecordBatch> {
        let groups = self.info.property_groups.clone();
        self.read_merged_groups(&groups)
    }

    /// Read the given property groups and merge them into one batch. All cores work on the files
    /// of all groups together.
    pub fn read_merged_groups(&self, groups: &[PropertyGroup]) -> Result<RecordBatch> {
        let groups: Vec<_> = groups.iter().map(|group| (group, None)).collect();
        // of no vertices the first chunk, when there is one: it has the columns
        let chunks = self.chunk_count().max(1);
        let per_group = self.read_chunks(chunks, &groups, Batches::OfTables)?;
        crate::merge::merge_property_groups(&per_group)
    }

    /// Only the named property, chunk by chunk: the other columns of its group
    /// are not decoded.
    pub fn read_property(&self, property_name: &str) -> Result<Vec<RecordBatch>> {
        let group = self
            .info
            .find_property_group(property_name)
            .ok_or_else(|| GraphArError::PropertyNotFound(property_name.to_string()))?;
        let columns = [property_name];
        let (chunks, groups) = (self.chunk_count(), [(group, Some(&columns[..]))]);
        self.read_chunks(chunks, &groups, Batches::OfFiles)
            .map(flat)
    }

    /// Only `columns` of a chunk of a property group.
    fn read_columns(
        &self,
        group: &PropertyGroup,
        chunk_index: u64,
        columns: &[&str],
    ) -> Result<Vec<RecordBatch>> {
        self.read_file(group, &self.chunk_file(group, chunk_index)?, Some(columns))
    }

    /// How many rows have no value, and about how many different values there are, for each
    /// of `properties`. Reads all values of these and of no other, a chunk per thread at a
    /// time, and needs 16 KiB for each. See [`PropertyStats`] for what one value is.
    pub fn property_stats(&self, properties: &[&str]) -> Result<Vec<PropertyStats>> {
        let values = Values::new(&self.info.property_groups, properties)?;
        let n = self.chunk_count() as usize;
        self.par_map(self.load_of(values.groups.len() * n), |j| {
            let (group, columns) = &values.groups[j / n];
            let chunk = self.read_columns(group, (j % n) as u64, columns)?;
            values.add(columns, &chunk)
        })?;
        Ok(values.stats())
    }

    /// The properties `columns` of the vertices `filter` keeps (all without one), one batch
    /// per vertex chunk. The first column is the index of each vertex,
    /// [`VERTEX_INDEX_COL`]; the others are in the order asked for, whatever property
    /// groups they are in. Only these columns and those of the filter are read, and what
    /// the filter rules out is skipped where the format allows it.
    ///
    /// ```no_run
    /// # fn f(people: &graphar::VertexReader) -> graphar::Result<()> {
    /// let old = graphar::property("age").gt(30);
    /// let names = people.select(&["name"], Some(&old))?;
    /// # Ok(()) }
    /// ```
    pub fn select(&self, columns: &[&str], filter: Option<&Expr>) -> Result<Vec<RecordBatch>> {
        let (wanted, names) = self.selected(columns, filter)?;
        let mut chunks = self.chunks(&names)?;
        let (location, threads) = (&self.location, self.threads);
        if filter.is_none() {
            scan::read_together(location, threads, &mut chunks, &wanted)?;
        }
        scan::each(location, threads, chunks, &wanted, filter, |_, vertices| {
            Ok(vertices)
        })
    }

    /// The vertices of [`select`](Self::select), given to `f` batch by batch as soon as they are read.
    /// They are not kept, and what `f` does is done by all threads, each with vertices it has just
    /// read: see [`EdgeReader::for_each_batch`](crate::EdgeReader::for_each_batch).
    ///
    /// A batch is a vertex chunk, or a part of a large one. `f` gets with it the index of the first
    /// vertex that was read for it. It is called by several threads side by side and in any order, and
    /// not for a batch without vertices. The first error ends the walk.
    pub fn for_each_batch(
        &self,
        columns: &[&str],
        filter: Option<&Expr>,
        f: impl Fn(u64, RecordBatch) -> Result<()> + Sync,
    ) -> Result<()> {
        let (wanted, names) = self.selected(columns, filter)?;
        let chunks = self.chunks(&names)?;
        let give = |i: usize, first: u64, vertices: RecordBatch| match vertices.num_rows() {
            0 => Ok(()),
            _ => f(i as u64 * self.info.chunk_size + first, vertices),
        };
        let (location, threads) = (&self.location, self.threads);
        if filter.is_none() && scan::give_pieces(location, threads, &chunks, &wanted, give)? {
            return Ok(());
        }
        let give = |i, vertices| give(i, 0, vertices);
        scan::each(location, threads, chunks, &wanted, filter, give).map(drop)
    }

    /// [`select`](Self::select) in one vertex chunk.
    pub fn select_chunk(
        &self,
        chunk_index: u64,
        columns: &[&str],
        filter: Option<&Expr>,
    ) -> Result<RecordBatch> {
        let (wanted, names) = self.selected(columns, filter)?;
        if chunk_index >= self.chunk_count() {
            return Err(GraphArError::ChunkOutOfRange(
                chunk_index,
                self.chunk_count(),
            ));
        }
        self.chunk(chunk_index, &names)?
            .read(&wanted, filter.into())
    }

    /// The columns to give, and those and the filter's to read.
    fn selected<'a>(
        &self,
        columns: &[&'a str],
        filter: Option<&'a Expr>,
    ) -> Result<(Vec<&'a str>, Vec<&'a str>)> {
        let mut wanted = vec![VERTEX_INDEX_COL];
        wanted.extend(columns.iter().copied().filter(|c| *c != VERTEX_INDEX_COL));
        // an unknown name is an error also when there is no chunk
        let mut names = wanted.clone();
        if let Some(filter) = filter {
            filter.properties(&mut names);
        }
        self.check_properties(&names[1..])?;
        Ok((wanted, names))
    }

    /// An error when one of `names` is no property of the vertex type.
    pub(crate) fn check_properties(&self, names: &[&str]) -> Result<()> {
        match names
            .iter()
            .find(|n| self.info.find_property_group(n).is_none())
        {
            Some(name) => Err(GraphArError::PropertyNotFound(name.to_string())),
            None => Ok(()),
        }
    }

    /// A vertex chunk with the files that hold the properties `names`.
    fn chunk(&self, chunk_index: u64, names: &[&str]) -> Result<Chunk<'_>> {
        let groups = scan::groups_of(&self.info.property_groups, names);
        let parts = groups.into_iter().map(|group| {
            let file = self.chunk_file(group, chunk_index)?.file;
            Ok(Part::of(group, file))
        });
        Ok(self.chunk_with(chunk_index, parts.collect::<Result<_>>()?))
    }

    /// Every vertex chunk with these files, which are all looked for at the same time.
    fn chunks(&self, names: &[&str]) -> Result<Vec<Chunk<'_>>> {
        let groups = scan::groups_of(&self.info.property_groups, names);
        let files = self.files(&groups, self.chunk_count())?;
        let chunks = (0..self.chunk_count()).map(|i| {
            let parts = groups.iter().zip(&files);
            let parts = parts.map(|(group, files)| Part::of(group, files[i as usize].file.clone()));
            self.chunk_with(i, parts.collect())
        });
        Ok(chunks.collect())
    }

    fn chunk_with<'a>(&'a self, chunk_index: u64, parts: Vec<Part<'a>>) -> Chunk<'a> {
        Chunk {
            location: &self.location,
            csv: &self.csv,
            parts,
            rows: self.chunk_rows(chunk_index),
            index: Some((VERTEX_INDEX_COL, chunk_index * self.info.chunk_size)),
        }
    }

    /// The index and the properties `columns` of the vertices `keep` selects in a vertex
    /// chunk, all without it.
    pub(crate) fn read_rows(
        &self,
        chunk_index: u64,
        columns: &[String],
        keep: Option<&BooleanArray>,
    ) -> Result<RecordBatch> {
        let mut wanted = vec![VERTEX_INDEX_COL];
        wanted.extend(columns.iter().map(String::as_str));
        let rows = keep.map_or(Rows::All, Rows::These);
        self.chunk(chunk_index, &wanted)?.read(&wanted, rows)
    }

    /// The number of vertices in a vertex chunk.
    pub(crate) fn rows_of(&self, chunk_index: u64) -> u64 {
        *self.chunk_rows(chunk_index).end()
    }

    /// All vertices, to walk over one by one or to narrow by label and property.
    pub fn vertices(&self) -> VerticesCollection<'_> {
        VerticesCollection::new(self)
    }

    /// The indices of the vertices `filter` keeps, in order.
    pub fn vertices_where(&self, filter: &Expr) -> Result<Vec<u64>> {
        let batches = self.select(&[], Some(filter))?;
        let columns = batches
            .iter()
            .map(|b| b.column(0).as_primitive::<Int64Type>());
        Ok(columns
            .flat_map(|c| c.values())
            .map(|v| *v as u64)
            .collect())
    }

    /// The columns `labels` of one label chunk, each whole chunk or an error.
    fn label_columns(&self, chunk_index: u64, labels: &[&str]) -> Result<Vec<RecordBatch>> {
        if let Some(l) = labels
            .iter()
            .find(|l| !self.info.labels.iter().any(|n| n == *l))
        {
            return Err(GraphArError::LabelNotFound(l.to_string()));
        }
        self.info.checked_chunk_size()?;
        let file = self.label_file(chunk_index)?;
        let batches = self.location.read_columns(
            &file,
            &FileType::Parquet,
            labels,
            self.how(&Schema::empty()),
        )?;
        let name = self.location.name(&file.path);
        let batches = super::whole(&name, &self.chunk_rows(chunk_index), batches)?;
        for b in &batches {
            check_labels(&name, b)?;
        }
        Ok(batches)
    }

    fn label_file(&self, chunk_index: u64) -> Result<Found> {
        let rel = self.info.label_chunk_path(chunk_index);
        self.location
            .find_chunk(&rel, &FileType::Parquet)?
            .ok_or_else(|| GraphArError::ChunkOutOfRange(chunk_index, self.chunk_count()))
    }

    /// The labels of every vertex: one boolean column per declared label, in that order.
    pub fn read_labels(&self) -> Result<Vec<RecordBatch>> {
        if self.info.labels.is_empty() {
            return Ok(Vec::new());
        }
        let labels: Vec<_> = self.info.labels.iter().map(String::as_str).collect();
        let per_chunk = self.par_map(self.load_of(self.chunk_count() as usize), |i| {
            self.label_columns(i as u64, &labels)
        })?;
        Ok(per_chunk.into_iter().flatten().collect())
    }

    /// The vertices that have `label`, in order.
    pub fn vertices_with_label(&self, label: &str) -> Result<Vec<u64>> {
        self.vertices_with_labels(&[label])
    }

    /// The vertices that have all of `labels`, in order. Only the columns of these labels
    /// are read; with none it is every vertex.
    pub fn vertices_with_labels(&self, labels: &[&str]) -> Result<Vec<u64>> {
        if labels.is_empty() {
            return Ok((0..self.vertex_count).collect());
        }
        // a label asked for twice is one column
        let mut wanted = labels.to_vec();
        wanted.sort_unstable();
        wanted.dedup();
        self.vertices_by_labels(&wanted, |b| {
            let columns: Vec<&BooleanArray> = b.columns().iter().map(|c| c.as_boolean()).collect();
            let has = |row: usize| columns.iter().all(|c| c.is_valid(row) && c.value(row));
            Ok((0..b.num_rows()).filter(|&r| has(r)).collect())
        })
    }

    /// The vertices whose labels `filter` keeps, in order. The filter is made of
    /// [`label`](crate::label) with `and`, `or` and `!`; only the columns of the labels in it
    /// are read.
    ///
    /// ```no_run
    /// # use graphar::label;
    /// # fn f(people: &graphar::VertexReader) -> graphar::Result<()> {
    /// let found = people.vertices_where_labels(&label("admin").or(label("staff")))?;
    /// # Ok(()) }
    /// ```
    pub fn vertices_where_labels(&self, filter: &Expr) -> Result<Vec<u64>> {
        let mut wanted = Vec::new();
        filter.properties(&mut wanted);
        self.vertices_by_labels(&wanted, |b| {
            let mask = filter.mask(b)?;
            Ok(mask.values().set_indices().collect())
        })
    }

    /// The vertices `rows` finds in the columns `labels` of each label chunk.
    fn vertices_by_labels(
        &self,
        labels: &[&str],
        rows: impl Fn(&RecordBatch) -> Result<Vec<usize>> + Sync,
    ) -> Result<Vec<u64>> {
        let per_chunk = self.par_map(self.load_of(self.chunk_count() as usize), |i| {
            let mut out = Vec::new();
            let mut first = i as u64 * self.info.chunk_size;
            for b in self.label_columns(i as u64, labels)? {
                out.extend(rows(&b)?.into_iter().map(|r| first + r as u64));
                first += b.num_rows() as u64;
            }
            Ok(out)
        })?;
        Ok(per_chunk.concat())
    }

    /// The labels of vertex `v`, in the order the vertex type declares them. Only its row of
    /// the label chunk is read.
    pub fn labels_of(&self, v: u64) -> Result<Vec<String>> {
        if v >= self.vertex_count {
            let what = format!("vertex {v} is not one of the {}", self.vertex_count);
            return Err(GraphArError::Other(what));
        }
        if self.info.labels.is_empty() {
            return Ok(Vec::new());
        }
        let size = self.info.checked_chunk_size()?;
        let (chunk, row) = (v / size, v % size);
        let (file, rows) = (self.label_file(chunk)?, self.chunk_rows(chunk));
        let name = self.location.name(&file.path);
        let keep = scan::only(*rows.end(), row..row + 1);
        let field = |l: &String| Field::new(l, DataType::Boolean, true);
        let fields: Vec<_> = self.info.labels.iter().map(field).collect();
        let names: Vec<_> = self.info.labels.iter().map(String::as_str).collect();
        let file_type = FileType::Parquet;
        let chunk = Chunk {
            location: &self.location,
            csv: &self.csv,
            parts: vec![Part::new(file, &file_type, Arc::new(Schema::new(fields)))],
            rows,
            index: None,
        };
        let batch = chunk.read(&names, Rows::These(&keep))?;
        check_labels(&name, &batch)?;
        Ok(self.labels_in(&batch, 0).cloned().collect())
    }

    /// One label chunk, a boolean column per declared label; no batches when the vertex type
    /// declares none.
    pub fn read_label_chunk(&self, chunk_index: u64) -> Result<Vec<RecordBatch>> {
        if self.info.labels.is_empty() {
            return Ok(Vec::new());
        }
        let labels: Vec<_> = self.info.labels.iter().map(String::as_str).collect();
        self.label_columns(chunk_index, &labels)
    }

    /// The labels of vertex `v` in its label chunk.
    pub(crate) fn labels_at<'a>(
        &'a self,
        batches: &'a [RecordBatch],
        v: u64,
    ) -> impl Iterator<Item = &'a String> {
        let mut row = (v % self.info.chunk_size) as usize;
        let batch = batches.iter().find(|b| {
            let here = row < b.num_rows();
            if !here {
                row -= b.num_rows();
            }
            here
        });
        batch.into_iter().flat_map(move |b| self.labels_in(b, row))
    }

    /// The labels that are set in a row of `batch`, a column for each of the vertex type.
    fn labels_in<'a>(
        &'a self,
        batch: &'a RecordBatch,
        row: usize,
    ) -> impl Iterator<Item = &'a String> {
        let columns = self.info.labels.iter().zip(batch.columns());
        let has = move |c: &BooleanArray| c.is_valid(row) && c.value(row);
        let found = columns.filter(move |(_, c)| has(c.as_boolean()));
        found.map(|(label, _)| label)
    }

    /// Read chunks for the property group containing the named property.
    pub fn read_by_property(&self, property_name: &str) -> Result<Vec<RecordBatch>> {
        let group = self
            .info
            .find_property_group(property_name)
            .ok_or_else(|| GraphArError::PropertyNotFound(property_name.to_string()))?
            .clone();
        self.read_property_group(&group)
    }
}

/// An error when a column of the label chunk `name` is not of booleans.
fn check_labels(name: &str, batch: &RecordBatch) -> Result<()> {
    match batch
        .columns()
        .iter()
        .find(|c| c.as_boolean_opt().is_none())
    {
        Some(c) => Err(GraphArError::Other(format!(
            "{name}: a label column of {}",
            c.data_type()
        ))),
        None => Ok(()),
    }
}

/// Iterator over vertex chunks for a property group.
pub struct VertexChunkIter<'a> {
    reader: &'a VertexReader,
    group: &'a PropertyGroup,
    current: u64,
    total: u64,
}

impl<'a> VertexChunkIter<'a> {
    pub fn new(reader: &'a VertexReader, group: &'a PropertyGroup) -> Self {
        let total = reader.chunk_count();
        Self {
            reader,
            group,
            current: 0,
            total,
        }
    }
}

impl Iterator for VertexChunkIter<'_> {
    type Item = Result<Vec<RecordBatch>>;

    fn next(&mut self) -> Option<Self::Item> {
        if self.current >= self.total {
            return None;
        }
        let idx = self.current;
        self.current += 1;
        Some(self.reader.read_property_group_chunk(self.group, idx))
    }
}
