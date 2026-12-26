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

//! The reader of an edge type: its adjacency lists, their offsets and the properties of the edges.

#[cfg(feature = "engine")]
pub(super) mod engine;

use std::{
    collections::HashMap,
    ops::Range,
    path::PathBuf,
    sync::{Arc, Mutex, OnceLock, PoisonError},
};

use arrow::buffer::ScalarBuffer;
use arrow_array::{
    Array, ArrayRef, BooleanArray, Int64Array, RecordBatch, builder::BooleanBufferBuilder,
};
use arrow_schema::{DataType, Field, Schema};

use crate::{
    collection::EdgesCollection,
    cores::{LOOK, Load, OPEN},
    engine::{Batches, Wanted, Whole},
    error::{GraphArError, Result},
    filter::Expr,
    general_params::{DST_INDEX_COL, OFFSET_COL, SRC_INDEX_COL},
    io,
    location::{ChunkFile, Found, IntoLocation, Location, Reading, key},
    metadata::{EdgeInfo, PropertyGroup},
    reader::scan::{self, Chunk, Part, Rows},
    stats::{DegreeStats, PropertyStats, Tally, Values},
    types::{AdjListType, FileType},
    writer::options::CsvOptions,
};

/// Reads the edge chunks (adjacency lists, properties, offsets) of an edge type, from a
/// folder or a store (see [`Location`]).
pub struct EdgeReader {
    info: EdgeInfo,
    location: Location,
    /// Total number of source vertices (used to derive vertex chunk count).
    src_vertex_count: u64,
    /// Total number of destination vertices.
    dst_vertex_count: u64,
    /// Whether these numbers are the caller's ([`new`](Self::new)), not those of the files.
    given: bool,
    stated: Stated,
    /// Decode threads for multi-chunk reads; `None` = all cores.
    threads: Option<usize>,
    /// Parsed parquet footers of the chunk files touched by point lookups.
    meta_cache: io::parquet::MetadataCache,
    /// Decoded offset arrays per (adj dir, vertex chunk), filled by
    /// [`edge_range`](Self::edge_range) and [`degrees`](Self::degrees) on first use
    /// (8 B per vertex).
    offsets: Mutex<OffsetsCache>,
    csv: CsvOptions,
}

/// Decoded offset arrays keyed by (adjacency dir name, vertex chunk).
type OffsetsCache = HashMap<(&'static str, u64), Arc<Vec<i64>>>;

/// What the `vertex_count` file of each kind of list says, `None` for one without that file. Each
/// is read once, and there is no lock after that.
#[derive(Default)]
struct Stated {
    counts: [OnceLock<Option<u64>>; 4],
    /// Held by the thread that reads a file: the others wait and do not ask for it too.
    first: Mutex<()>,
}

impl Stated {
    fn of(&self, adj_type: &AdjListType) -> &OnceLock<Option<u64>> {
        let ordered = usize::from(adj_type.is_ordered());
        &self.counts[2 * ordered + usize::from(adj_type.aligned_by_src())]
    }

    /// What `adj_type` has, by `read` when it is not known yet. An error is not kept.
    fn get(
        &self,
        adj_type: &AdjListType,
        read: impl FnOnce() -> Result<Option<u64>>,
    ) -> Result<Option<u64>> {
        let known = self.of(adj_type);
        if let Some(count) = known.get() {
            return Ok(*count);
        }
        let _first = self.first.lock().unwrap_or_else(PoisonError::into_inner);
        if let Some(count) = known.get() {
            return Ok(*count);
        }
        let count = read()?;
        Ok(*known.get_or_init(|| count))
    }
}

impl Clone for Stated {
    fn clone(&self) -> Self {
        Self {
            counts: self.counts.clone(),
            first: Mutex::default(),
        }
    }
}

/// Where the edges of each vertex start, and the other end of each edge.
type Csr = (ScalarBuffer<i64>, ScalarBuffer<i64>);

/// To find the files of a vertex chunk of a list: its number of edges, and a look for each.
const PART: u64 = 4 * LOOK;

/// To read these files.
fn load_of<'a>(files: impl IntoIterator<Item = &'a ChunkFile>) -> Load {
    Load::of(files.into_iter().map(ChunkFile::work))
}

/// The offsets that one core adds up at a time.
const ADDED: usize = 64 << 10;

/// What is wrong when they do not: two that follow each other are where the edges of a vertex start
/// and end.
const MUST_RISE: &str = "the offsets must start at 0 and must not fall";

/// An ordered list as it is in its files.
struct Ordered {
    /// The end that is not aligned, of all edges.
    indices: ScalarBuffer<i64>,
    /// Where the edges of each vertex chunk end in it.
    ends: Vec<usize>,
    /// The offsets of each vertex chunk, `None` for one without a file.
    offsets: Vec<Option<Vec<Int64Array>>>,
}

/// Edges of one vertex in an edge chunk: the row of the first, and where their far ends go.
struct Piece<'a> {
    at: u64,
    to: &'a mut [i64],
}

/// The edge chunks of a list counted from 0 over all its vertex chunks
/// ([`EdgeReader::edge_chunk_numbers`]).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EdgeChunkNumbers {
    /// The number of the first edge chunk of each vertex chunk, and the end of the last.
    starts: Vec<u64>,
}

impl EdgeChunkNumbers {
    /// The number of edge chunks.
    pub fn len(&self) -> u64 {
        self.starts[self.starts.len() - 1]
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// The number of the edge chunk `edge_chunk` of `vertex_chunk`, `None` when there is none.
    pub fn number(&self, vertex_chunk: u64, edge_chunk: u64) -> Option<u64> {
        let at = usize::try_from(vertex_chunk).ok()?;
        let end = *self.starts.get(at.checked_add(1)?)?;
        let number = self.starts[at].checked_add(edge_chunk)?;
        (number < end).then_some(number)
    }

    /// The vertex chunk and the edge chunk in it that have the number `number`.
    pub fn place(&self, number: u64) -> Option<(u64, u64)> {
        if number >= self.len() {
            return None;
        }
        let at = self.starts.partition_point(|start| *start <= number) - 1;
        Some((at as u64, number - self.starts[at]))
    }
}

impl EdgeReader {
    /// A reader that is given the numbers of vertices, for lists that may have no `vertex_count`
    /// file. A list that has one must have the same number there. In a list without one every
    /// vertex chunk must say how many edges it has, in its `edge_count<N>` file or its offsets.
    /// Anything else is an error: that is a list that is not all there.
    pub fn new(
        info: EdgeInfo,
        location: impl IntoLocation,
        src_vertex_count: u64,
        dst_vertex_count: u64,
    ) -> Self {
        Self {
            info,
            location: location.into_location(),
            src_vertex_count,
            dst_vertex_count,
            given: true,
            stated: Stated::default(),
            threads: None,
            meta_cache: io::parquet::MetadataCache::new(),
            offsets: Mutex::new(HashMap::new()),
            csv: CsvOptions::default(),
        }
    }

    /// Read CSV chunks written with `csv`: what
    /// [`WriterOptions::csv`](crate::WriterOptions::csv) was.
    pub fn with_csv(mut self, csv: CsvOptions) -> Self {
        self.csv = csv;
        self
    }

    /// `f` of each piece of `load`, on the threads of the location.
    fn par_map<T: Send>(
        &self,
        load: Load,
        f: impl Fn(usize) -> Result<T> + Sync,
    ) -> Result<Vec<T>> {
        self.location.par_map(load, self.threads, f)
    }

    /// The offsets of `chunks` vertex chunks of a list.
    fn load_of_offsets(&self, adj_type: &AdjListType, chunks: usize) -> Load {
        let (count, size) = self.aligned_vertices(adj_type);
        Load::even(chunks, OPEN + size.min(count).saturating_mul(8))
    }

    fn how<'a>(&'a self, declared: &'a Schema) -> Reading<'a> {
        let csv = &self.csv;
        Reading { declared, csv }
    }

    /// Cap the decode threads used by the multi-chunk reads (`1` = serial).
    pub fn with_threads(mut self, threads: usize) -> Self {
        self.threads = Some(threads.max(1));
        self
    }

    /// Open an edge type, taking the vertex counts from the `vertex_count`
    /// files of its adjacency lists. `adj_type` must be configured and have its
    /// `vertex_count` file; the other side's count comes from any other
    /// adjacency list aligned by that side. To read a list of this type without that file, or
    /// with another number in it, is an error.
    ///
    /// Give each reader of a graph a clone of one [`Location`]: the clones share one set of
    /// threads.
    pub fn open(
        info: EdgeInfo,
        location: impl IntoLocation,
        adj_type: &AdjListType,
    ) -> Result<Self> {
        let location = location.into_location();
        let needed = location.read_count(info.vertex_count_path(adj_type))?;
        let stated = Stated::default();
        stated.get(adj_type, || Ok(Some(needed)))?;
        let mut other = 0;
        for a in &info.adj_lists {
            let Ok(t) = a.adj_list_type() else { continue };
            // the count of this side is known
            if t.aligned_by_src() == adj_type.aligned_by_src() {
                continue;
            }
            // an error comes again when that list is read
            let read = || location.count_if_any(&info.vertex_count_path(&t));
            if let Ok(Some(count)) = stated.get(&t, read) {
                other = count;
            }
        }
        let (src, dst) = match adj_type.aligned_by_src() {
            true => (needed, other),
            false => (other, needed),
        };
        Ok(Self {
            given: false,
            stated,
            ..Self::new(info, location, src, dst)
        })
    }

    /// Whether the list has its `vertex_count` file. An error when that has another number than
    /// this reader, or is not there and the number is from another list, and when a chunk size is
    /// 0. The file is read at the first use of the list.
    pub(crate) fn is_stated(&self, adj_type: &AdjListType) -> Result<bool> {
        self.info.checked_sizes(adj_type)?;
        let path = || self.info.vertex_count_path(adj_type);
        let read = || self.location.count_if_any(&path());
        let there = self.stated.get(adj_type, read)?;
        let count = self.vertices(adj_type);
        match there {
            Some(there) if there == count => Ok(true),
            None if self.given => Ok(false),
            _ => Err(GraphArError::Other(format!(
                "{}: {}, the reader has {count}",
                self.location.name(path()),
                match there {
                    Some(there) => format!("{there} vertices"),
                    None => "no such file, so the list is not all there".into(),
                }
            ))),
        }
    }

    /// The number of vertices of the aligned side, as it was given or found.
    fn vertices(&self, adj_type: &AdjListType) -> u64 {
        match adj_type.aligned_by_src() {
            true => self.src_vertex_count,
            false => self.dst_vertex_count,
        }
    }

    pub fn edge_info(&self) -> &EdgeInfo {
        &self.info
    }

    /// This reader, which on a store has asked already for the number of edges of every vertex
    /// chunk of `adj_type`, all at the same time: [`edge_count`](Self::edge_count) is then no
    /// request. What is written there later it does not see. In a folder it is a reader like
    /// this one.
    pub fn ask_edge_counts(&self, adj_type: &AdjListType) -> Result<Self> {
        self.asked(adj_type, &[])
    }

    /// [`ask_edge_counts`](Self::ask_edge_counts), and which files there are of the list, its
    /// offsets and `groups`, with their sizes.
    pub fn ask_ahead(&self, adj_type: &AdjListType, groups: &[&PropertyGroup]) -> Result<Self> {
        let mut folders = vec![self.info.adj_list_path(adj_type)];
        if adj_type.is_ordered() {
            folders.push(self.info.offset_path(adj_type));
        }
        folders.extend(groups.iter().map(|g| self.info.group_path(adj_type, g)));
        self.asked(adj_type, &folders)
    }

    fn asked(&self, adj_type: &AdjListType, folders: &[PathBuf]) -> Result<Self> {
        self.info.checked_sizes(adj_type)?;
        let location = match self.location.is_store() {
            true => {
                let vertices = self.vertices(adj_type);
                let chunks = 0..self.info.vertex_chunk_count(adj_type, vertices);
                let counts = chunks.map(|vc| self.info.edge_count_path(adj_type, vc));
                let mut files: Vec<_> = counts.collect();
                if self.stated.of(adj_type).get().is_none() {
                    files.push(self.info.vertex_count_path(adj_type));
                }
                self.location.ask_ahead(folders, &files)?
            }
            false => self.location.clone(),
        };
        Ok(Self {
            given: self.given,
            stated: self.stated.clone(),
            threads: self.threads,
            csv: self.csv.clone(),
            ..Self::new(
                self.info.clone(),
                location,
                self.src_vertex_count,
                self.dst_vertex_count,
            )
        })
    }

    /// The number of vertex chunks of the aligned side. A list that has none because it is not
    /// all there (see [`open`](Self::open)) has one here: to read that gives the error.
    pub fn vertex_chunk_count(&self, adj_type: &AdjListType) -> u64 {
        let (count, size) = self.aligned_vertices(adj_type);
        count.div_ceil(size)
    }

    /// The number of vertices of the aligned side, and of a vertex chunk of it. Not 0 when that
    /// is wrong: with no vertex chunk nothing would be read, and there would be no error. A size
    /// of 0, for which every read is an error too, is 1 here.
    pub(crate) fn aligned_vertices(&self, adj_type: &AdjListType) -> (u64, u64) {
        let count = match self.vertices(adj_type) {
            0 if self.is_stated(adj_type).is_err() => 1,
            count => count,
        };
        (count, self.info.vertex_chunk_size(adj_type).max(1))
    }

    /// The number of edges of a vertex chunk: its `edge_count<N>` file, or without one the
    /// last offset of an ordered list (the padding of a padded chunk repeats it). `None`
    /// when there is neither.
    pub fn edge_count(&self, adj_type: &AdjListType, vertex_chunk: u64) -> Result<Option<u64>> {
        self.is_stated(adj_type)?;
        let path = self.info.edge_count_path(adj_type, vertex_chunk);
        if let Some(count) = self.location.count_if_any(&path)? {
            return Ok(Some(count));
        }
        if !adj_type.is_ordered() {
            return Ok(None);
        }
        let batches = match self.read_offset(adj_type, vertex_chunk) {
            Err(GraphArError::ChunkOutOfRange(..)) => return Ok(None),
            batches => batches?,
        };
        let mut last = 0;
        for b in &batches {
            last = i64_col(b, OFFSET_COL)?
                .values()
                .last()
                .copied()
                .unwrap_or(last);
        }
        match u64::try_from(last) {
            Ok(count) => Ok(Some(count)),
            Err(_) => Err(offset_error(
                adj_type,
                vertex_chunk,
                &format!("ends at {last}"),
            )),
        }
    }

    /// The files at `path(0)`, `path(1)`, … of a vertex chunk, in edge-chunk order, each
    /// with the rows it must hold. Fewer files than the edges of the vertex chunk fill are
    /// an error; a file after those must hold no rows. When nothing says how many edges
    /// there are, every file but the last must be full and the last must hold at least one; in a
    /// list without `vertex_count` that is an error.
    fn edge_chunks(
        &self,
        adj_type: &AdjListType,
        vertex_chunk: u64,
        file_type: &FileType,
        path: impl Fn(u64) -> Result<PathBuf>,
    ) -> Result<Vec<ChunkFile>> {
        let size = self.info.chunk_size;
        let count = self.edge_count(adj_type, vertex_chunk)?;
        if count.is_none() && !self.is_stated(adj_type)? {
            let name = |path| self.location.name(path);
            return Err(GraphArError::Other(format!(
                "neither {} nor {} is there: nothing says that the list is whole",
                name(self.info.vertex_count_path(adj_type)),
                name(self.info.edge_count_path(adj_type, vertex_chunk)),
            )));
        }
        let mut files = Vec::new();
        while let Some(file) = self
            .location
            .find_chunk(&path(files.len() as u64)?, file_type)?
        {
            files.push(file);
        }
        let found = files.len() as u64;
        if let Some(count) = count
            && found < count.div_ceil(size)
        {
            return Err(GraphArError::Other(format!(
                "{}: {found} chunk files from here on, {count} edges need {}",
                self.location.name(path(0)?),
                count.div_ceil(size)
            )));
        }
        let rows = |edge_chunk: u64| match count {
            Some(count) => {
                let rows = count.saturating_sub(edge_chunk * size).min(size);
                rows..=rows
            }
            None if edge_chunk + 1 == found => 1..=size,
            None => size..=size,
        };
        Ok(files
            .into_iter()
            .enumerate()
            .map(|(ec, file)| ChunkFile {
                file,
                rows: rows(ec as u64),
            })
            .collect())
    }

    /// The number of edge chunks of a vertex chunk.
    pub fn edge_chunk_count(&self, adj_type: &AdjListType, vertex_chunk: u64) -> Result<u64> {
        match self.edge_count(adj_type, vertex_chunk)? {
            Some(edges) => Ok(edges.div_ceil(self.info.chunk_size.max(1))),
            None => Ok(self.adj_chunks(adj_type, vertex_chunk)?.len() as u64),
        }
    }

    /// The numbers the edge chunks have when they are counted over all vertex chunks.
    pub fn edge_chunk_numbers(&self, adj_type: &AdjListType) -> Result<EdgeChunkNumbers> {
        let mut starts = vec![0];
        for vertex_chunk in 0..self.vertex_chunk_count(adj_type) {
            let before = starts[starts.len() - 1];
            starts.push(before + self.edge_chunk_count(adj_type, vertex_chunk)?);
        }
        Ok(EdgeChunkNumbers { starts })
    }

    /// The files with the ends of the edges of a vertex chunk, in order, as paths from the
    /// place of the graph.
    pub fn adj_list_files(&self, adj_type: &AdjListType, vertex_chunk: u64) -> Result<Vec<String>> {
        let chunks = self.adj_chunks(adj_type, vertex_chunk)?;
        Ok(chunks.iter().map(|c| key(&c.file.path)).collect())
    }

    /// The file with the first edge of vertex `v` of an ordered list, `None` when it has no
    /// edge.
    pub fn adj_list_file_of(&self, adj_type: &AdjListType, v: u64) -> Result<Option<String>> {
        let (vertex_chunk, begin, end) = self.edge_range(adj_type, v)?;
        if begin == end {
            return Ok(None);
        }
        let mut files = self.adj_list_files(adj_type, vertex_chunk)?;
        let at = (begin / self.info.chunk_size) as usize;
        Ok((at < files.len()).then(|| files.swap_remove(at)))
    }

    /// The file with the offsets of a vertex chunk of an ordered list.
    pub fn offset_file(&self, adj_type: &AdjListType, vertex_chunk: u64) -> Result<String> {
        Ok(key(&self.offset_chunk(adj_type, vertex_chunk)?))
    }

    /// The files with a property group of the edges of a vertex chunk, in order.
    pub fn property_files(
        &self,
        adj_type: &AdjListType,
        group: &PropertyGroup,
        vertex_chunk: u64,
    ) -> Result<Vec<String>> {
        let chunks = self.property_chunks(adj_type, group, vertex_chunk)?;
        Ok(chunks.iter().map(|c| key(&c.file.path)).collect())
    }

    fn property_chunks(
        &self,
        adj_type: &AdjListType,
        group: &PropertyGroup,
        vertex_chunk: u64,
    ) -> Result<Vec<ChunkFile>> {
        self.edge_chunks(adj_type, vertex_chunk, &group.file_type, |ec| {
            Ok(self
                .info
                .property_chunk_path(adj_type, group, vertex_chunk, ec))
        })
    }

    /// The adjacency chunks of a vertex chunk, in edge-chunk order.
    pub(crate) fn adj_chunks(
        &self,
        adj_type: &AdjListType,
        vertex_chunk: u64,
    ) -> Result<Vec<ChunkFile>> {
        let info = self.info.get_adj_list_info(adj_type).ok_or_else(|| {
            GraphArError::AdjListTypeNotConfigured(adj_type.dir_name().to_string())
        })?;
        self.edge_chunks(adj_type, vertex_chunk, &info.file_type, |ec| {
            self.info.adj_list_chunk_path(adj_type, vertex_chunk, ec)
        })
    }

    /// The name of a chunk file, for an error.
    pub(crate) fn name(&self, chunk: &ChunkFile) -> String {
        self.location.name(&chunk.file.path)
    }

    /// Read all adjacency list chunks for a given vertex chunk. The chunk
    /// files decode in parallel (see [`with_threads`](Self::with_threads)).
    ///
    /// Gives every edge or an error, as all reads of whole chunks do: `edge_count<N>`, or
    /// without that file the last offset, says how many there are.
    pub fn read_adj_list(
        &self,
        adj_type: &AdjListType,
        vertex_chunk: u64,
    ) -> Result<Vec<RecordBatch>> {
        let info = self.info.get_adj_list_info(adj_type).ok_or_else(|| {
            GraphArError::AdjListTypeNotConfigured(adj_type.dir_name().to_string())
        })?;
        let chunks = self.adj_chunks(adj_type, vertex_chunk)?;
        let read = self.read_chunks(&chunks, &info.file_type, &ends_schema())?;
        Ok(read.into_iter().flatten().collect())
    }

    /// The batches of each of `chunks`, all rows and columns.
    fn read_chunks(
        &self,
        chunks: &[ChunkFile],
        file_type: &FileType,
        declared: &Schema,
    ) -> Result<Vec<Vec<RecordBatch>>> {
        let table = Wanted {
            files: chunks.iter().collect(),
            file_type,
            columns: None,
        };
        let read = self
            .location
            .read_tables(self.threads, &[table], Batches::OfFiles)?;
        if let Some(Some(table)) = read.into_iter().next() {
            let batches = table.batches.into_iter();
            return Ok(batches.map(|batch| vec![batch]).collect());
        }
        self.par_map(load_of(chunks), |i| {
            self.read_whole(&chunks[i], file_type, declared)
        })
    }

    /// All rows and columns of an edge chunk.
    fn read_whole(
        &self,
        chunk: &ChunkFile,
        file_type: &FileType,
        declared: &Schema,
    ) -> Result<Vec<RecordBatch>> {
        let ChunkFile { file, rows } = chunk;
        let how = self.how(declared);
        let batches = self.location.read_chunk(&file.path, file_type, how)?;
        super::whole(&self.location.name(&file.path), rows, batches)
    }

    /// One end of the edges of an edge chunk; a CSR needs only the
    /// far endpoint, so the near one is never decoded.
    fn read_ends_column(
        &self,
        adj_type: &AdjListType,
        chunk: &ChunkFile,
        column: &str,
    ) -> Result<Vec<Int64Array>> {
        let info = self.info.get_adj_list_info(adj_type).ok_or_else(|| {
            GraphArError::AdjListTypeNotConfigured(adj_type.dir_name().to_string())
        })?;
        let ChunkFile { file, rows } = chunk;
        let (schema, location) = (ends_schema(), &self.location);
        let how = self.how(&schema);
        let batches = location.read_columns(file, &info.file_type, &[column], how)?;
        let batches = super::whole(&location.name(&file.path), rows, batches)?;
        batches.iter().map(|b| i64_col(b, column)).collect()
    }

    /// Every vertex chunk's adjacency list, `(vertex_chunk, batches)` in
    /// order, one batch a Parquet chunk; all cores work on the files of the whole list. The
    /// parallel form of [`iter_vertex_chunks`](Self::iter_vertex_chunks).
    pub fn read_all_adj_lists(
        &self,
        adj_type: &AdjListType,
    ) -> Result<Vec<(u64, Vec<RecordBatch>)>> {
        let info = self.info.get_adj_list_info(adj_type).ok_or_else(|| {
            GraphArError::AdjListTypeNotConfigured(adj_type.dir_name().to_string())
        })?;
        let asked = self.listed(adj_type, &[self.info.adj_list_path(adj_type)]);
        let files = asked.as_ref().unwrap_or(self).all_adj_chunks(adj_type)?;
        let chunks = files.iter().map(Vec::len).collect::<Vec<_>>();
        let files: Vec<_> = files.into_iter().flatten().collect();
        let mut read = self
            .read_chunks(&files, &info.file_type, &ends_schema())?
            .into_iter();
        let lists = (0..).zip(chunks).map(|(vertex_chunk, chunks)| {
            let batches = read.by_ref().take(chunks).flatten();
            (vertex_chunk, batches.collect())
        });
        Ok(lists.collect())
    }

    /// The adjacency chunks of each vertex chunk.
    fn all_adj_chunks(&self, adj_type: &AdjListType) -> Result<Vec<Vec<ChunkFile>>> {
        let parts = Load::even(self.vertex_chunk_count(adj_type) as usize, PART);
        self.par_map(parts, |vc| self.adj_chunks(adj_type, vc as u64))
    }

    /// On a store this reader when it has asked which files are below `folders` and for the
    /// `edge_count` files of the list. `None` in a folder, and on a store that does not let its
    /// files be listed: there each look for one is a request.
    fn listed(&self, adj_type: &AdjListType, folders: &[PathBuf]) -> Option<Self> {
        let store = self.location.is_store();
        store.then(|| self.asked(adj_type, folders).ok()).flatten()
    }

    /// The decoded offset array of a vertex chunk (`vertex_chunk_size + 1`
    /// entries, padding included), read once and kept. It starts at 0 and does not fall.
    fn offsets_of(&self, adj_type: &AdjListType, vertex_chunk: u64) -> Result<Arc<Vec<i64>>> {
        let key = (adj_type.dir_name(), vertex_chunk);
        if let Some(o) = self.offsets.lock().unwrap().get(&key) {
            return Ok(o.clone());
        }
        let batches = self.read_offset(adj_type, vertex_chunk)?;
        let mut off = Vec::new();
        for b in &batches {
            off.extend_from_slice(i64_col(b, OFFSET_COL)?.values());
        }
        if off.first() != Some(&0) || !off.is_sorted() {
            return Err(offset_error(adj_type, vertex_chunk, MUST_RISE));
        }
        let off = Arc::new(off);
        self.offsets.lock().unwrap().insert(key, off.clone());
        Ok(off)
    }

    /// The edge rows of vertex `v` in an ordered adjacency list:
    /// `(vertex_chunk, begin, end)` where `[begin, end)` indexes the rows of
    /// that vertex chunk's adjacency list (edge chunks concatenated).
    ///
    /// The vertex chunk's offset array is decoded on first touch and kept
    /// (8 B per vertex of that chunk), so this is an array index afterwards:
    /// `slot = v mod vertex_chunk_size`, range `offsets[slot]..offsets[slot + 1]`.
    ///
    /// A vertex past the vertex count is an error, also where a padded offset chunk has
    /// rows for it.
    pub fn edge_range(&self, adj_type: &AdjListType, v: u64) -> Result<(u64, u64, u64)> {
        if !adj_type.is_ordered() {
            return Err(GraphArError::Other(
                "edge_range needs an ordered adjacency list (offsets)".into(),
            ));
        }
        self.is_stated(adj_type)?;
        let (count, vchunk_size) = self.aligned_vertices(adj_type);
        if v >= count {
            return Err(no_vertex(adj_type, v, count));
        }
        let (vc, slot) = (v / vchunk_size, (v % vchunk_size) as usize);
        let off = self.offsets_of(adj_type, vc)?;
        if slot + 1 >= off.len() {
            let what = format!("{} rows, vertex {v} needs slot {slot}", off.len());
            return Err(offset_error(adj_type, vc, &what));
        }
        let rows = offset_range(off[slot], off[slot + 1])
            .map_err(|what| offset_error(adj_type, vc, &what))?;
        Ok((vc, rows.start, rows.end))
    }

    /// The rows of vertex `v` in the edge chunk `edge_chunk` of its vertex chunk, and how many
    /// rows that has. `None` when the files do not say it: no offsets, or no number of edges.
    pub(crate) fn rows_of(
        &self,
        adj_type: &AdjListType,
        v: u64,
        edge_chunk: u64,
        file: &ChunkFile,
    ) -> Result<Option<(u64, Range<u64>)>> {
        let rows = *file.rows.end();
        if *file.rows.start() != rows {
            return Ok(None);
        }
        let (_, begin, end) = match self.edge_range(adj_type, v) {
            Err(GraphArError::ChunkOutOfRange(..)) => return Ok(None),
            range => range?,
        };
        let first = edge_chunk * self.info.chunk_size;
        let at = |row: u64| row.saturating_sub(first).min(rows);
        Ok(Some((rows, at(begin)..at(end))))
    }

    /// The number of edges of each vertex in `vertices`, in order: the outgoing edges in
    /// an ordered-by-source list, the incoming ones in an ordered-by-dest list.
    ///
    /// Opens the offset chunks the range touches (kept, as by
    /// [`edge_range`](Self::edge_range), and decoded in parallel), and for a vertex chunk
    /// without one its `edge_count<N>` file: no edges there means degrees of 0, anything
    /// else is an error. It never opens an adjacency or property file.
    ///
    /// The range must lie within the vertex count: a padded offset chunk has rows for
    /// vertices that do not exist.
    pub fn degrees(&self, adj_type: &AdjListType, vertices: Range<u64>) -> Result<Vec<u64>> {
        self.has_offsets(adj_type)?;
        let (count, size) = self.aligned_vertices(adj_type);
        let Range { start, end } = vertices;
        if start > end || end > count {
            return Err(GraphArError::Other(format!(
                "vertices {start}..{end} are not a range within the {count} vertices of {}",
                adj_type.dir_name()
            )));
        }
        if start == end {
            return Ok(Vec::new());
        }
        let first = start / size;
        let chunks = (end - 1) / size - first + 1;
        let load = self.load_of_offsets(adj_type, chunks as usize);
        let per_chunk = self.par_map(load, |i| {
            let vc = first + i as u64;
            let begins = vc * size;
            let slots = start.saturating_sub(begins)..(end - begins).min(size);
            self.chunk_degrees(adj_type, vc, slots.start as usize..slots.end as usize)
        })?;
        Ok(per_chunk.concat())
    }

    /// An error when `adj_type` is no list of this type with offsets.
    fn has_offsets(&self, adj_type: &AdjListType) -> Result<()> {
        if !adj_type.is_ordered() {
            return Err(GraphArError::Other(
                "an ordered adjacency list is needed (offsets)".into(),
            ));
        }
        self.has_list(adj_type)
    }

    fn has_list(&self, adj_type: &AdjListType) -> Result<()> {
        match self.info.get_adj_list_info(adj_type) {
            Some(_) => self.is_stated(adj_type).map(drop),
            None => Err(GraphArError::AdjListTypeNotConfigured(
                adj_type.dir_name().to_string(),
            )),
        }
    }

    /// Right when the offsets of a vertex chunk gave `error` because it has none, and its
    /// `edge_count<N>` file says that it has no edges.
    fn no_edges_or(
        &self,
        adj_type: &AdjListType,
        vertex_chunk: u64,
        error: GraphArError,
    ) -> Result<()> {
        let count = self.info.edge_count_path(adj_type, vertex_chunk);
        match error {
            GraphArError::ChunkOutOfRange(..)
                if matches!(self.location.read_count(count), Ok(0)) =>
            {
                Ok(())
            }
            _ => Err(error),
        }
    }

    /// The largest and the average of the [`degrees`](Self::degrees) of all vertices, and how
    /// many have edges.
    ///
    /// Reads what `degrees` reads, the offsets and where those are not there the count of a
    /// vertex chunk, but a vertex chunk per thread at a time, and keeps none.
    pub fn degree_stats(&self, adj_type: &AdjListType) -> Result<DegreeStats> {
        let parts = self.tallies(adj_type)?;
        let all = parts.iter().fold(Tally::default(), |all, t| all.and(t));
        Ok(all.stats())
    }

    /// [`degree_stats`](Self::degree_stats) of each vertex chunk, in order: where the
    /// vertices with very many edges are.
    pub fn degree_stats_per_chunk(&self, adj_type: &AdjListType) -> Result<Vec<DegreeStats>> {
        Ok(self.tallies(adj_type)?.iter().map(Tally::stats).collect())
    }

    fn tallies(&self, adj_type: &AdjListType) -> Result<Vec<Tally>> {
        self.has_offsets(adj_type)?;
        let chunks = self.vertex_chunk_count(adj_type) as usize;
        let load = self.load_of_offsets(adj_type, chunks);
        self.par_map(load, |i| self.tally(adj_type, i as u64))
    }

    fn tally(&self, adj_type: &AdjListType, vertex_chunk: u64) -> Result<Tally> {
        let (count, size) = self.aligned_vertices(adj_type);
        let mut tally = Tally::of((count - vertex_chunk * size).min(size));
        // no fewer rows than the vertices need, or an error
        let batches = match self.read_offset(adj_type, vertex_chunk) {
            Ok(batches) => batches,
            Err(e) => {
                self.no_edges_or(adj_type, vertex_chunk, e)?;
                return Ok(tally);
            }
        };
        let (mut rows, mut before) = (tally.vertices() as usize + 1, None);
        for batch in &batches {
            let offsets = i64_col(batch, OFFSET_COL)?;
            if before.is_none() && offsets.values().first().is_some_and(|first| *first != 0) {
                return Err(offset_error(adj_type, vertex_chunk, MUST_RISE));
            }
            let take = rows.min(offsets.len());
            rows -= take;
            for offset in &offsets.values()[..take] {
                let begin = before.replace(*offset).unwrap_or(*offset);
                let edges = offset_range(begin, *offset)
                    .map_err(|what| offset_error(adj_type, vertex_chunk, &what))?;
                tally.add(edges.end - edges.start);
            }
        }
        Ok(tally)
    }

    /// The degrees of the vertices at `slots` of one vertex chunk.
    fn chunk_degrees(
        &self,
        adj_type: &AdjListType,
        vertex_chunk: u64,
        slots: Range<usize>,
    ) -> Result<Vec<u64>> {
        let off = match self.offsets_of(adj_type, vertex_chunk) {
            Ok(off) => off,
            Err(e) => {
                self.no_edges_or(adj_type, vertex_chunk, e)?;
                return Ok(vec![0; slots.len()]);
            }
        };
        let rows = off.get(slots.start..=slots.end).ok_or_else(|| {
            let what = format!("{} rows, {} needed", off.len(), slots.end + 1);
            offset_error(adj_type, vertex_chunk, &what)
        })?;
        rows.windows(2)
            .map(|w| match offset_range(w[0], w[1]) {
                Ok(rows) => Ok(rows.end - rows.start),
                Err(what) => Err(offset_error(adj_type, vertex_chunk, &what)),
            })
            .collect()
    }

    /// Rows `[begin, end)` of a vertex chunk's adjacency list, projected to
    /// `columns` (`None` = both index columns). The range may span several
    /// edge chunks; each is read through the pushdown path
    /// (only the pages that hold them), O(pages touched).
    pub fn read_adj_list_rows(
        &self,
        adj_type: &AdjListType,
        vertex_chunk: u64,
        begin: u64,
        end: u64,
        columns: Option<&[&str]>,
    ) -> Result<Vec<RecordBatch>> {
        let info = self.info.get_adj_list_info(adj_type).ok_or_else(|| {
            GraphArError::AdjListTypeNotConfigured(adj_type.dir_name().to_string())
        })?;
        let (part, rows, schema) = ((adj_type, vertex_chunk), begin..end, ends_schema());
        self.read_rows(part, rows, &info.file_type, &schema, columns, |ec| {
            self.info.adj_list_chunk_path(adj_type, vertex_chunk, ec)
        })
    }

    /// Rows `rows` of the edge chunks at `path(edge chunk)`, projected to `columns`: all
    /// of them. `part` is their list and its vertex chunk. A chunk that gives fewer rows than it
    /// must hold (damaged, or cut short) is an error.
    fn read_rows(
        &self,
        part: (&AdjListType, u64),
        rows: Range<u64>,
        file_type: &FileType,
        declared: &Schema,
        columns: Option<&[&str]>,
        path: impl Fn(u64) -> Result<PathBuf>,
    ) -> Result<Vec<RecordBatch>> {
        let mut out = Vec::new();
        self.each_chunk(part, rows, file_type, path, |file, rows| {
            let (place, kept) = (&self.location, &self.meta_cache);
            let how = self.how(declared);
            let batches = place.read_rows(file, file_type, rows, columns, kept, how)?;
            let got = batches.iter().map(RecordBatch::num_rows).sum();
            out.extend(batches);
            Ok(got)
        })?;
        Ok(out)
    }

    /// `read` the rows `rows` of the edge chunks at `path(edge chunk)`, a file after the other:
    /// it is given the file with the first row and the number of rows in it, and says how many
    /// it got. Too few are an error.
    fn each_chunk(
        &self,
        (adj_type, vertex_chunk): (&AdjListType, u64),
        rows: Range<u64>,
        file_type: &FileType,
        path: impl Fn(u64) -> Result<PathBuf>,
        mut read: impl FnMut(&Found, (usize, usize)) -> Result<usize>,
    ) -> Result<()> {
        self.is_stated(adj_type)?;
        let mut row = rows.start;
        while row < rows.end {
            let ec = row / self.info.chunk_size;
            let in_chunk = row % self.info.chunk_size;
            let take = (rows.end - row).min(self.info.chunk_size - in_chunk);
            let Some(file) = self.location.find_chunk(&path(ec)?, file_type)? else {
                let chunks = self.edge_chunk_count(adj_type, vertex_chunk)?;
                return Err(GraphArError::ChunkOutOfRange(ec, chunks));
            };
            let got = read(&file, (in_chunk as usize, take as usize))?;
            if got as u64 != take {
                return Err(GraphArError::Other(format!(
                    "{}: {got} of the {take} rows from row {in_chunk} on",
                    self.location.name(&file.path)
                )));
            }
            row += take;
        }
        Ok(())
    }

    /// Rows `[begin, end)` of a property group of a vertex chunk's edges
    /// (row-aligned with the adjacency list), projected to `columns`.
    pub fn read_property_rows(
        &self,
        adj_type: &AdjListType,
        group: &PropertyGroup,
        vertex_chunk: u64,
        begin: u64,
        end: u64,
        columns: Option<&[&str]>,
    ) -> Result<Vec<RecordBatch>> {
        self.read_rows(
            (adj_type, vertex_chunk),
            begin..end,
            &group.file_type,
            &group.arrow_schema(),
            columns,
            |ec| {
                Ok(self
                    .info
                    .property_chunk_path(adj_type, group, vertex_chunk, ec))
            },
        )
    }

    /// The neighbours of vertex `v`: the destination ids of its edges in an
    /// ordered-by-source list, or the source ids in an ordered-by-dest list.
    /// A point lookup through [`edge_range`](Self::edge_range): O(pages touched). The
    /// dictionaries of the files, when they have any, are kept: 64 MiB at most.
    pub fn neighbors(&self, adj_type: &AdjListType, v: u64) -> Result<Vec<i64>> {
        let (vc, begin, end) = self.edge_range(adj_type, v)?;
        let col = if adj_type.aligned_by_src() {
            DST_INDEX_COL
        } else {
            SRC_INDEX_COL
        };
        let info = self.info.get_adj_list_info(adj_type).ok_or_else(|| {
            GraphArError::AdjListTypeNotConfigured(adj_type.dir_name().to_string())
        })?;
        let (file_type, schema) = (&info.file_type, ends_schema());
        let path = |ec| self.info.adj_list_chunk_path(adj_type, vc, ec);
        let mut out = Vec::new();
        self.each_chunk((adj_type, vc), begin..end, file_type, path, |file, rows| {
            let (place, kept) = (&self.location, &self.meta_cache);
            if let Some(numbers) = place.read_numbers(file, file_type, rows, col, kept)? {
                out.extend_from_slice(&numbers);
                return Ok(numbers.len());
            }
            let how = self.how(&schema);
            let batches = place.read_rows(file, file_type, rows, Some(&[col]), kept, how)?;
            for b in &batches {
                out.extend_from_slice(i64_col(b, col)?.values());
            }
            Ok(batches.iter().map(RecordBatch::num_rows).sum())
        })?;
        Ok(out)
    }

    /// The [`neighbors`](Self::neighbors) of many vertices, in the layout of
    /// [`read_csr`](Self::read_csr): those of `vertices[i]` are
    /// `indices[offsets[i]..offsets[i + 1]]`, in file order.
    ///
    /// The vertices come in any order. One asked for more than once has its neighbours in
    /// each of its places, and is read once. A vertex past the vertex count is an error
    /// before a file is read.
    ///
    /// Opens the offset chunks of the vertices (kept, as by
    /// [`edge_range`](Self::edge_range)), with the rule of [`degrees`](Self::degrees) for a
    /// vertex chunk without one, and of the adjacency chunks those with one of the edges:
    /// each once, several at the same time, and of Parquet only the pages that hold them. A
    /// store is asked for the pages of a file in one round.
    pub fn neighbors_of(
        &self,
        adj_type: &AdjListType,
        vertices: &[u64],
    ) -> Result<(Vec<i64>, Vec<i64>)> {
        self.has_offsets(adj_type)?;
        let (count, size) = self.aligned_vertices(adj_type);
        if let Some(v) = vertices.iter().find(|v| **v >= count) {
            return Err(no_vertex(adj_type, *v, count));
        }
        let mut sorted = vertices.to_vec();
        sorted.sort_unstable();
        sorted.dedup();
        let chunks: Vec<&[u64]> = sorted.chunk_by(|a, b| a / size == b / size).collect();
        // a page of the offsets or two
        let load = Load::even(chunks.len(), 2 * OPEN);
        let ranges = self.par_map(load, |i| self.edge_ranges(adj_type, chunks[i]))?;
        let ranges = ranges.concat();

        // where the edges of each of `vertices` go
        let mut offsets = Vec::with_capacity(vertices.len() + 1);
        offsets.push(0i64);
        let mut places = Vec::with_capacity(vertices.len());
        let mut end = 0i64;
        for v in vertices {
            let place = sorted.partition_point(|s| s < v);
            let edges = ranges[place].end - ranges[place].start;
            let more = i64::try_from(edges).ok().and_then(|n| end.checked_add(n));
            end = more.ok_or_else(|| GraphArError::Other("too many edges".into()))?;
            offsets.push(end);
            places.push(place);
        }
        let mut indices = zeros(end as usize)?;
        let mut first: Vec<Option<&mut [i64]>> = sorted.iter().map(|_| None).collect();
        let mut again = Vec::new();
        let mut rest = &mut indices[..];
        for (i, place) in places.iter().enumerate() {
            let (here, after) = rest.split_at_mut((offsets[i + 1] - offsets[i]) as usize);
            rest = after;
            match &mut first[*place] {
                Some(_) => again.push(i),
                place => *place = Some(here),
            }
        }

        // the same in the order of the files
        let mut files: Vec<(u64, u64, Vec<Piece>)> = Vec::new();
        for ((v, range), to) in sorted.iter().zip(&ranges).zip(first) {
            let (vertex_chunk, mut row, mut to) = (v / size, range.start, to.unwrap_or_default());
            while !to.is_empty() {
                let edge_chunk = row / self.info.chunk_size;
                let at = row % self.info.chunk_size;
                let left = usize::try_from(self.info.chunk_size - at).unwrap_or(usize::MAX);
                let (here, after) = to.split_at_mut(left.min(to.len()));
                row += here.len() as u64;
                to = after;
                let piece = Piece { at, to: here };
                match files.last_mut() {
                    Some((vc, ec, pieces)) if (*vc, *ec) == (vertex_chunk, edge_chunk) => {
                        pieces.push(piece);
                    }
                    _ => files.push((vertex_chunk, edge_chunk, vec![piece])),
                }
            }
        }
        let files: Vec<_> = files.into_iter().map(Mutex::new).collect();
        // a few pages of each
        self.par_map(Load::even(files.len(), 4 * OPEN), |i| {
            let mut file = files[i].lock().unwrap_or_else(|e| e.into_inner());
            let (vertex_chunk, edge_chunk, pieces) = &mut *file;
            self.read_pieces(adj_type, *vertex_chunk, *edge_chunk, pieces)
        })?;
        drop(files);

        if !again.is_empty() {
            let mut at = vec![0; sorted.len()];
            for (i, place) in places.iter().enumerate().rev() {
                at[*place] = offsets[i] as usize;
            }
            for i in again {
                let from = at[places[i]];
                let edges = (offsets[i + 1] - offsets[i]) as usize;
                indices.copy_within(from..from + edges, offsets[i] as usize);
            }
        }
        Ok((offsets, indices))
    }

    /// The edge rows of `vertices`, which are in order and in one vertex chunk.
    fn edge_ranges(&self, adj_type: &AdjListType, vertices: &[u64]) -> Result<Vec<Range<u64>>> {
        let (_, size) = self.aligned_vertices(adj_type);
        let vertex_chunk = vertices[0] / size;
        let off = match self.offsets_of(adj_type, vertex_chunk) {
            Ok(off) => off,
            Err(e) => {
                self.no_edges_or(adj_type, vertex_chunk, e)?;
                return Ok(vec![0..0; vertices.len()]);
            }
        };
        let rows = vertices.iter().map(|v| {
            let slot = (v % size) as usize;
            let [begin, end] = off.get(slot..slot + 2).and_then(|o| o.try_into().ok())?;
            Some(offset_range(begin, end))
        });
        rows.zip(vertices)
            .map(|(rows, v)| match rows {
                Some(Ok(rows)) => Ok(rows),
                Some(Err(what)) => Err(offset_error(adj_type, vertex_chunk, &what)),
                None => {
                    let what = format!("{} rows, too few for vertex {v}", off.len());
                    Err(offset_error(adj_type, vertex_chunk, &what))
                }
            })
            .collect()
    }

    /// Fill `pieces`, which are in order, with the far ends of these edges of an edge chunk.
    fn read_pieces(
        &self,
        adj_type: &AdjListType,
        vertex_chunk: u64,
        edge_chunk: u64,
        pieces: &mut [Piece],
    ) -> Result<()> {
        let info = self.info.get_adj_list_info(adj_type).ok_or_else(|| {
            GraphArError::AdjListTypeNotConfigured(adj_type.dir_name().to_string())
        })?;
        let column = if adj_type.aligned_by_src() {
            DST_INDEX_COL
        } else {
            SRC_INDEX_COL
        };
        let path = self
            .info
            .adj_list_chunk_path(adj_type, vertex_chunk, edge_chunk)?;
        let Some(file) = self.location.find_chunk(&path, &info.file_type)? else {
            let chunks = self.edge_chunk_count(adj_type, vertex_chunk)?;
            return Err(GraphArError::ChunkOutOfRange(edge_chunk, chunks));
        };
        let name = self.location.name(&file.path);
        let needed = pieces.last().map_or(0, |p| p.at + p.to.len() as u64);
        let short = |rows: u64| match rows < needed {
            true => Err(GraphArError::Other(format!(
                "{name}: {rows} rows, {needed} needed"
            ))),
            false => Ok(()),
        };
        // Parquet gives the rows of the pieces, one after the other, the others all rows
        let (batches, only_these) = if let FileType::Parquet = info.file_type {
            let chunk = io::parquet::ChunkFile::open_kept(&self.location, &file, &self.meta_cache)?;
            let rows = chunk.rows();
            short(rows)?;
            if rows > self.info.chunk_size {
                let size = self.info.chunk_size;
                let what = format!("{name}: {rows} rows in a chunk of {size}");
                return Err(GraphArError::Other(what));
            }
            let mut keep = BooleanBufferBuilder::new(rows as usize);
            for piece in &*pieces {
                keep.append_n(piece.at as usize - keep.len(), false);
                keep.append_n(piece.to.len(), true);
            }
            keep.append_n(rows as usize - keep.len(), false);
            let keep = BooleanArray::from(keep.finish());
            (vec![chunk.read(&[column], Some(&keep))?], true)
        } else {
            let (schema, location) = (ends_schema(), &self.location);
            let how = self.how(&schema);
            let batches = location.read_columns(&file, &info.file_type, &[column], how)?;
            short(batches.iter().map(|b| b.num_rows() as u64).sum())?;
            (batches, false)
        };
        let columns = batches.iter().map(|b| i64_col(b, column));
        let columns = columns.collect::<Result<Vec<_>>>()?;
        let mut parts = columns.iter().map(|c| &c.values()[..]);
        let (mut part, mut row) = (parts.next().unwrap_or_default(), 0);
        for piece in pieces {
            let mut skip = match only_these {
                true => 0,
                false => piece.at as usize - row,
            };
            let mut done = 0;
            while done < piece.to.len() {
                let left = part.len().min(skip);
                (part, skip, row) = (&part[left..], skip - left, row + left);
                let n = part.len().min(piece.to.len() - done);
                piece.to[done..done + n].copy_from_slice(&part[..n]);
                (part, done, row) = (&part[n..], done + n, row + n);
                if part.is_empty() && done < piece.to.len() {
                    // there are as many rows as the pieces need: that was looked at
                    part = parts
                        .next()
                        .ok_or_else(|| GraphArError::Other(format!("{name}: too few rows")))?;
                }
            }
        }
        Ok(())
    }

    fn offset_chunk(&self, adj_type: &AdjListType, vertex_chunk: u64) -> Result<PathBuf> {
        let info = self.info.get_adj_list_info(adj_type).ok_or_else(|| {
            GraphArError::AdjListTypeNotConfigured(adj_type.dir_name().to_string())
        })?;
        self.is_stated(adj_type)?;
        let rel = self.info.offset_chunk_path(adj_type, vertex_chunk)?;
        let chunks = self.vertex_chunk_count(adj_type);
        self.location
            .find_chunk(&rel, &info.file_type)?
            .map(|file| file.path)
            .ok_or(GraphArError::ChunkOutOfRange(vertex_chunk, chunks))
    }

    /// Read the offset chunk for a vertex chunk (ordered adj lists only). It has at least
    /// one row more than the vertex chunk has vertices; a padded one has more.
    pub fn read_offset(
        &self,
        adj_type: &AdjListType,
        vertex_chunk: u64,
    ) -> Result<Vec<RecordBatch>> {
        if !adj_type.is_ordered() {
            return Err(GraphArError::Other(
                "offsets only exist for ordered adjacency lists".into(),
            ));
        }
        let info = self.info.get_adj_list_info(adj_type).ok_or_else(|| {
            GraphArError::AdjListTypeNotConfigured(adj_type.dir_name().to_string())
        })?;
        let path = self.offset_chunk(adj_type, vertex_chunk)?;
        let batches =
            self.location
                .read_chunk(&path, &info.file_type, self.how(&offset_schema()))?;
        let (count, size) = self.aligned_vertices(adj_type);
        let before = vertex_chunk.saturating_mul(size);
        let needed = count.saturating_sub(before).min(size) + 1;
        let rows: usize = batches.iter().map(RecordBatch::num_rows).sum();
        if (rows as u64) < needed {
            let what = format!("{rows} rows, {needed} needed");
            return Err(offset_error(adj_type, vertex_chunk, &what));
        }
        Ok(batches)
    }

    /// Read all edge property chunks for a given vertex chunk, decoded in parallel as those
    /// of [`read_adj_list`](Self::read_adj_list).
    pub fn read_property_group(
        &self,
        adj_type: &AdjListType,
        group: &PropertyGroup,
        vertex_chunk: u64,
    ) -> Result<Vec<RecordBatch>> {
        let chunks = self.property_chunks(adj_type, group, vertex_chunk)?;
        let read = self.read_chunks(&chunks, &group.file_type, &group.arrow_schema())?;
        Ok(read.into_iter().flatten().collect())
    }

    /// How many edges have no value, and about how many different values there are, for each
    /// of `properties`, read from the list `adj_type`; every list has the same edges. Reads
    /// all values of these and of no other, an edge chunk per thread at a time, and needs
    /// 16 KiB for each. See [`PropertyStats`] for what one value is.
    pub fn property_stats(
        &self,
        adj_type: &AdjListType,
        properties: &[&str],
    ) -> Result<Vec<PropertyStats>> {
        self.has_list(adj_type)?;
        let values = Values::new(&self.info.property_groups, properties)?;
        let parts = self.vertex_chunk_count(adj_type) as usize;
        let chunks = self.par_map(Load::even(values.groups.len() * parts, PART), |j| {
            let (group, _) = values.groups[j / parts];
            let chunks = self.property_chunks(adj_type, group, (j % parts) as u64)?;
            Ok(chunks
                .into_iter()
                .map(|c| (j / parts, c))
                .collect::<Vec<_>>())
        })?;
        let chunks: Vec<_> = chunks.into_iter().flatten().collect();
        self.par_map(load_of(chunks.iter().map(|(_, chunk)| chunk)), |i| {
            let (group, ChunkFile { file, rows }) = &chunks[i];
            let (group, columns) = &values.groups[*group];
            let (schema, name) = (group.arrow_schema(), self.location.name(&file.path));
            let how = self.how(&schema);
            let read = self
                .location
                .read_columns(file, &group.file_type, columns, how)?;
            values.add(columns, &super::whole(&name, rows, read)?)
        })?;
        Ok(values.stats())
    }

    /// The ends of the edges of a vertex chunk that `filter` keeps (all without one), and
    /// their properties `columns`: one batch per edge chunk, with the columns
    /// [`SRC_INDEX_COL`], [`DST_INDEX_COL`] and then those asked for, in that order. A
    /// filter can use the ends too. See
    /// [`VertexReader::select`](crate::VertexReader::select).
    pub fn select(
        &self,
        adj_type: &AdjListType,
        vertex_chunk: u64,
        columns: &[&str],
        filter: Option<&Expr>,
    ) -> Result<Vec<RecordBatch>> {
        let (wanted, names) = self.selected(columns, filter)?;
        let files = self.adj_chunks(adj_type, vertex_chunk)?;
        self.select_in(adj_type, &[(vertex_chunk, files)], &wanted, &names, filter)
    }

    /// The edges of [`select_all`](Self::select_all), given to `f` batch by batch as soon as they are
    /// read. For a sum, a count or any other walk over all edges: they are not kept, so that a list
    /// can be larger than the memory, and what `f` does is done by all threads, each with edges it has
    /// just read.
    ///
    /// A batch is an edge chunk, or a part of a large one. `f` gets with it the number of its vertex
    /// chunk, and that of the first edge that was read for it in the list of this chunk: they are
    /// counted from 0, as the offsets count them. It is called by several threads side by side and in
    /// any order, and not for a batch without edges. The first error ends the walk.
    ///
    /// ```no_run
    /// # use graphar::{AdjListType, EdgeReader};
    /// use std::sync::atomic::{AtomicI64, Ordering::Relaxed};
    ///
    /// use arrow_array::{cast::AsArray, types::Int64Type};
    /// # fn f(knows: &EdgeReader) -> graphar::Result<()> {
    /// let sum = AtomicI64::new(0);
    /// knows.for_each_batch(&AdjListType::OrderedBySource, &["since"], None, |_, edges| {
    ///     let since = edges.column(2).as_primitive::<Int64Type>();
    ///     sum.fetch_add(since.values().iter().sum(), Relaxed);
    ///     Ok(())
    /// })?;
    /// # Ok(()) }
    /// ```
    pub fn for_each_batch(
        &self,
        adj_type: &AdjListType,
        columns: &[&str],
        filter: Option<&Expr>,
        f: impl Fn((u64, u64), RecordBatch) -> Result<()> + Sync,
    ) -> Result<()> {
        let (wanted, names) = self.selected(columns, filter)?;
        self.in_all_chunks(adj_type, &names, |here, lists| {
            let (numbers, chunks) = here.chunks_in(adj_type, lists, &names)?;
            let give = |i: usize, first: u64, edges: RecordBatch| {
                let (vertex_chunk, edge_chunk) = numbers[i];
                match edges.num_rows() {
                    0 => Ok(()),
                    _ => f(
                        (vertex_chunk, edge_chunk * here.info.chunk_size + first),
                        edges,
                    ),
                }
            };
            let (location, threads) = (&here.location, here.threads);
            if filter.is_none() && scan::give_pieces(location, threads, &chunks, &wanted, give)? {
                return Ok(());
            }
            let give = |i, edges| give(i, 0, edges);
            scan::each(location, threads, chunks, &wanted, filter, give).map(drop)
        })
    }

    /// [`select`](Self::select) in all vertex chunks: the edges of the whole list, in its order.
    /// All cores work on its files, and on a store these are asked for at the same time.
    ///
    /// ```no_run
    /// # use graphar::{AdjListType, EdgeReader};
    /// # fn f(knows: &EdgeReader) -> graphar::Result<()> {
    /// let batches = knows.select_all(&AdjListType::OrderedBySource, &["since"], None)?;
    /// # Ok(()) }
    /// ```
    pub fn select_all(
        &self,
        adj_type: &AdjListType,
        columns: &[&str],
        filter: Option<&Expr>,
    ) -> Result<Vec<RecordBatch>> {
        let (wanted, names) = self.selected(columns, filter)?;
        self.in_all_chunks(adj_type, &names, |here, lists| {
            here.select_in(adj_type, lists, &wanted, &names, filter)
        })
    }

    /// `f` of the adjacency files of all vertex chunks, and of this reader, or one that knows already
    /// which files are there: also those of the properties `names`.
    fn in_all_chunks<T>(
        &self,
        adj_type: &AdjListType,
        names: &[&str],
        f: impl FnOnce(&Self, &[(u64, Vec<ChunkFile>)]) -> Result<T>,
    ) -> Result<T> {
        let mut folders = vec![self.info.adj_list_path(adj_type)];
        let groups = scan::groups_of(&self.info.property_groups, names);
        folders.extend(groups.iter().map(|g| self.info.group_path(adj_type, g)));
        let asked = self.listed(adj_type, &folders);
        let here = asked.as_ref().unwrap_or(self);
        let lists: Vec<_> = (0..).zip(here.all_adj_chunks(adj_type)?).collect();
        f(here, &lists)
    }

    /// The columns to give, the ends first, and the properties to read for them and the filter.
    fn selected<'a>(
        &self,
        columns: &[&'a str],
        filter: Option<&'a Expr>,
    ) -> Result<(Vec<&'a str>, Vec<&'a str>)> {
        let ends = [SRC_INDEX_COL, DST_INDEX_COL];
        let mut wanted = ends.to_vec();
        wanted.extend(columns.iter().filter(|c| !ends.contains(c)));
        let mut names = wanted.clone();
        if let Some(filter) = filter {
            filter.properties(&mut names);
        }
        names.retain(|n| !ends.contains(n));
        self.check_properties(&names)?;
        Ok((wanted, names))
    }

    /// The columns `wanted` of the edges that `filter` keeps in `lists`: vertex chunks, each with
    /// its adjacency files. The properties of both are `names`.
    fn select_in(
        &self,
        adj_type: &AdjListType,
        lists: &[(u64, Vec<ChunkFile>)],
        wanted: &[&str],
        names: &[&str],
        filter: Option<&Expr>,
    ) -> Result<Vec<RecordBatch>> {
        let (_, mut chunks) = self.chunks_in(adj_type, lists, names)?;
        let (location, threads) = (&self.location, self.threads);
        if filter.is_none() {
            scan::read_together(location, threads, &mut chunks, wanted)?;
        }
        scan::each(location, threads, chunks, wanted, filter, |_, edges| {
            Ok(edges)
        })
    }

    /// The edge chunks of `lists`, vertex chunks with their adjacency files, each with the files that
    /// hold the properties `names`; and the numbers of its vertex chunk and its own in that.
    #[allow(clippy::type_complexity)]
    fn chunks_in(
        &self,
        adj_type: &AdjListType,
        lists: &[(u64, Vec<ChunkFile>)],
        names: &[&str],
    ) -> Result<(Vec<(u64, u64)>, Vec<Chunk<'_>>)> {
        let files = lists.iter().flat_map(|(vertex_chunk, files)| {
            let files = (0..).zip(files);
            files.map(|(edge_chunk, file)| ((*vertex_chunk, edge_chunk), file))
        });
        let (numbers, files): (Vec<(u64, u64)>, Vec<&ChunkFile>) = files.unzip();
        let chunk = |i: usize| {
            let (vertex_chunk, edge_chunk) = numbers[i];
            self.chunk(adj_type, vertex_chunk, edge_chunk, files[i], names)
        };
        let groups = scan::groups_of(&self.info.property_groups, names);
        let chunks = match groups.len() as u64 {
            // no file to look for
            0 => (0..files.len()).map(chunk).collect::<Result<_>>()?,
            groups => self.par_map(Load::even(files.len(), groups * LOOK), chunk)?,
        };
        Ok((numbers, chunks))
    }

    /// An error when one of `names` is no property of the edge type.
    pub(crate) fn check_properties(&self, names: &[&str]) -> Result<()> {
        let groups = &self.info.property_groups;
        let known = |n: &&str| {
            groups
                .iter()
                .any(|g| g.properties.iter().any(|p| p.name == **n))
        };
        match names.iter().find(|n| !known(n)) {
            Some(name) => Err(GraphArError::PropertyNotFound(name.to_string())),
            None => Ok(()),
        }
    }

    /// The columns `wanted`, ends or properties, of the edges `which` keeps in one edge
    /// chunk, whose adjacency file is `file`.
    pub(crate) fn select_chunk(
        &self,
        adj_type: &AdjListType,
        vertex_chunk: u64,
        edge_chunk: u64,
        file: &ChunkFile,
        wanted: &[&str],
        which: Rows,
    ) -> Result<RecordBatch> {
        let mut names = wanted.to_vec();
        if let Rows::Where(filter) = which {
            filter.properties(&mut names);
        }
        self.chunk(adj_type, vertex_chunk, edge_chunk, file, &names)?
            .read(wanted, which)
    }

    /// An edge chunk, whose adjacency file is `file`, with the files that hold the properties
    /// `names`.
    fn chunk(
        &self,
        adj_type: &AdjListType,
        vertex_chunk: u64,
        edge_chunk: u64,
        file: &ChunkFile,
        names: &[&str],
    ) -> Result<Chunk<'_>> {
        let info = self.info.get_adj_list_info(adj_type).ok_or_else(|| {
            GraphArError::AdjListTypeNotConfigured(adj_type.dir_name().to_string())
        })?;
        let mut parts = vec![Part::new(
            file.file.clone(),
            &info.file_type,
            Arc::new(ends_schema()),
        )];
        for group in scan::groups_of(&self.info.property_groups, names) {
            let path = self
                .info
                .property_chunk_path(adj_type, group, vertex_chunk, edge_chunk);
            let file = self.location.find_chunk(&path, &group.file_type)?;
            let file = file.ok_or_else(|| {
                let name = self.location.name(&path);
                GraphArError::Other(format!("{name}: no such chunk file"))
            })?;
            parts.push(Part::of(group, file));
        }
        Ok(Chunk {
            location: &self.location,
            csv: &self.csv,
            parts,
            rows: file.rows.clone(),
            index: None,
        })
    }

    /// All edges of an adjacency list, to walk over one by one or to narrow by an end or a
    /// property.
    pub fn edges(&self, adj_type: &AdjListType) -> Result<EdgesCollection<'_>> {
        EdgesCollection::new(self, adj_type)
    }

    /// Read one adjacency list as CSR: `offsets` (aligned-side vertex count + 1
    /// entries, global) and `indices` (the other endpoint of every edge, by the
    /// aligned vertex). This is the layout GraphBLAS and most graph kernels take directly.
    ///
    /// An ordered list has offset chunks, and its edges stay in the order of its files. An
    /// unordered list is put in the order of the vertices by a counting sort.
    ///
    /// Both are Arrow's buffers, which are read as slices. The engine reads the indices of an
    /// ordered list in Parquet into their place. They are copied once when the list is read file by
    /// file, as a small one and one in CSV, ORC or JSON is, or when it is unordered.
    pub fn read_csr(
        &self,
        adj_type: &AdjListType,
    ) -> Result<(ScalarBuffer<i64>, ScalarBuffer<i64>)> {
        if adj_type.is_ordered() {
            let (location, threads) = (&self.location, self.threads);
            return self.ordered_csr(adj_type, |tables| {
                let read = location.read_tables(threads, tables, Batches::OfTables)?;
                Ok(read.into_iter().collect())
            });
        }
        let (offsets, indices) = self.unordered_csr(adj_type)?;
        Ok((offsets.into(), indices.into()))
    }

    /// The files of all vertex chunks are read at the same time, each into its own place: by
    /// `read`, or file by file when that gives `None`.
    fn ordered_csr(
        &self,
        adj_type: &AdjListType,
        read: impl FnOnce(&[Wanted]) -> Result<Option<Vec<Whole>>>,
    ) -> Result<Csr> {
        let (n, chunk) = self.aligned_vertices(adj_type);
        let vertex_chunks = n.div_ceil(chunk) as usize;
        let other_col = if adj_type.aligned_by_src() {
            DST_INDEX_COL
        } else {
            SRC_INDEX_COL
        };
        let folders = [
            self.info.adj_list_path(adj_type),
            self.info.offset_path(adj_type),
        ];
        let asked = self.listed(adj_type, &folders);
        let here = asked.as_ref().unwrap_or(self);
        let files = here.all_adj_chunks(adj_type)?;
        let read = match here.read_ordered(adj_type, &files, other_col, read)? {
            Some(read) => read,
            None => {
                let (indices, ends) = here.read_end(adj_type, &files, other_col)?;
                let load = here.load_of_offsets(adj_type, vertex_chunks);
                let offsets = here.par_map(load, |vc| {
                    match here.read_offset(adj_type, vc as u64) {
                        Ok(batches) => {
                            let columns = batches.iter().map(|b| i64_col(b, OFFSET_COL));
                            Ok(Some(columns.collect::<Result<Vec<_>>>()?))
                        }
                        // no file where there are no edges
                        Err(GraphArError::ChunkOutOfRange(..)) => Ok(None),
                        Err(e) => Err(e),
                    }
                })?;
                Ordered {
                    indices: indices.into(),
                    ends,
                    offsets,
                }
            }
        };
        let offsets = self.offsets_of_all(n as usize, chunk as usize, &read)?;
        Ok((offsets.into(), read.indices))
    }

    /// Where the edges of each of `count` vertices end in the whole list, after a 0: the offsets of
    /// each vertex chunk, which has `size` vertices, and the edges of the chunks before it. An error
    /// when those of a chunk do not start at 0 or fall.
    fn offsets_of_all(&self, count: usize, size: usize, read: &Ordered) -> Result<Vec<i64>> {
        let wrong = |vc: usize| GraphArError::Other(format!("offset chunk {vc}: {MUST_RISE}"));
        let mut offsets = zeros(count + 1)?;
        let (mut parts, mut base) = (Vec::new(), 0i64);
        let chunks = offsets[1..].chunks_mut(size).zip(&read.offsets);
        for (vc, ((mut to, columns), edges)) in chunks.zip(&read.ends).enumerate() {
            // where the last vertex ends in its chunk; without a file there are no edges
            let mut last = 0;
            if columns.is_none() {
                parts.extend(to.chunks_mut(ADDED).map(|to| (to, None, base)));
                to = &mut [];
            }
            let columns = columns.as_deref().unwrap_or_default();
            let rows = to.len() + 1;
            // the first row says where the first vertex starts
            let (mut first, mut right) = (1, true);
            for column in columns {
                let (start, ends) = column.values().split_at(first.min(column.len()));
                first -= start.len();
                if start.iter().any(|start| *start != 0) {
                    return Err(wrong(vc));
                }
                let (ends, padding) = ends.split_at(ends.len().min(to.len()));
                let (here, after) = to.split_at_mut(ends.len());
                to = after;
                let pieces = here.chunks_mut(ADDED).zip(ends.chunks(ADDED));
                parts.extend(pieces.map(|(to, ends)| {
                    // the last one here, all others by the core that adds the part up
                    let before = std::mem::replace(&mut last, ends[ends.len() - 1]);
                    (to, Some((ends, before, vc)), base)
                }));
                // The C++ table writer pads the last chunk's offsets to chunk_size + 1 rows; the
                // padding repeats the final offset.
                right &= padding.iter().all(|end| *end == last);
            }
            if !to.is_empty() || !right {
                let found: usize = columns.iter().map(|c| c.len()).sum();
                return Err(GraphArError::Other(format!(
                    "offset chunk {vc}: expected {rows} rows, found {found}"
                )));
            }
            base = base.wrapping_add(last);
            if base as usize != *edges {
                return Err(GraphArError::Other(format!(
                    "vertex chunk {vc}: offsets end at {base} but {edges} edges were read"
                )));
            }
        }
        // to add is half the work of a byte of a file
        let load = Load::of(parts.iter().map(|(to, ..)| to.len() as u64 / 2));
        let parts: Vec<_> = parts.into_iter().map(Mutex::new).collect();
        self.location.cores().par_map(load, self.threads, |i| {
            let mut part = parts[i].lock().unwrap_or_else(PoisonError::into_inner);
            let (to, ends, base) = &mut *part;
            match ends {
                None => to.fill(*base),
                Some((ends, before, vc)) => {
                    if *before > ends[0] || !ends.is_sorted() {
                        return Err(wrong(*vc));
                    }
                    let both = to.iter_mut().zip(*ends);
                    both.for_each(|(to, end)| *to = base.wrapping_add(*end));
                }
            }
            Ok(())
        })?;
        drop(parts);
        Ok(offsets)
    }

    /// The column `column` of an ordered list, whose files for each vertex chunk are `lists`, and
    /// its offsets, both by one call of `read`. `None` when they are to be read file by file.
    fn read_ordered(
        &self,
        adj_type: &AdjListType,
        lists: &[Vec<ChunkFile>],
        column: &str,
        read: impl FnOnce(&[Wanted]) -> Result<Option<Vec<Whole>>>,
    ) -> Result<Option<Ordered>> {
        let info = self.info.get_adj_list_info(adj_type).ok_or_else(|| {
            GraphArError::AdjListTypeNotConfigured(adj_type.dir_name().to_string())
        })?;
        let (count, size) = self.aligned_vertices(adj_type);
        let offsets = self.par_map(Load::even(lists.len(), LOOK), |vc| {
            let rel = self.info.offset_chunk_path(adj_type, vc as u64)?;
            let file = self.location.find_chunk(&rel, &info.file_type)?;
            let vertices = count.saturating_sub(vc as u64 * size).min(size);
            // the last chunk can be padded
            let most = if vertices == size { size + 1 } else { u64::MAX };
            let rows = vertices + 1..=most;
            Ok(file.map(|file| ChunkFile { file, rows }))
        })?;
        let (other, offset) = ([column], [OFFSET_COL]);
        let of_list = Wanted {
            files: lists.iter().flatten().collect(),
            file_type: &info.file_type,
            columns: Some(&other),
        };
        let of_offsets = Wanted {
            files: offsets.iter().flatten().collect(),
            file_type: &info.file_type,
            columns: Some(&offset),
        };
        let tables = [of_list, of_offsets];
        // a table without files has no types, and no rows
        if tables.iter().any(|table| table.files.is_empty()) {
            return Ok(None);
        }
        let read = read(&tables)?.map(<[Whole; 2]>::try_from);
        let Some(Ok([list, of_vertices])) = read else {
            return Ok(None);
        };
        let one = |table: &Whole, name| match &table.batches[..] {
            [batch] => i64_col(batch, name),
            all => {
                let what = format!("a table was read to {} batches", all.len());
                Err(GraphArError::Other(what))
            }
        };
        let (indices, values) = (one(&list, column)?, one(&of_vertices, OFFSET_COL)?);
        let (mut files, mut end) = (list.files.into_iter(), 0);
        let ends = lists.iter().map(|chunks| {
            end = files
                .by_ref()
                .take(chunks.len())
                .last()
                .map_or(end, |f| f.end);
            end
        });
        let ends = ends.collect();
        let mut files = of_vertices.files.into_iter();
        let offsets = offsets.iter().map(|file| {
            let rows = file.as_ref().and_then(|_| files.next())?;
            Some(vec![values.slice(rows.start, rows.len())])
        });
        Ok(Some(Ordered {
            indices: indices.values().clone(),
            ends,
            offsets: offsets.collect(),
        }))
    }

    /// The column `column` of every edge chunk of a list, whose files for each vertex chunk are
    /// `files`, one after the other, and where the edges of each vertex chunk end in it.
    fn read_end(
        &self,
        adj_type: &AdjListType,
        files: &[Vec<ChunkFile>],
        column: &str,
    ) -> Result<(Vec<i64>, Vec<usize>)> {
        let mut ends = Vec::with_capacity(files.len());
        let mut all = files.iter().flatten();
        if !all.all(|c| c.rows.start() == c.rows.end()) {
            // nothing says how many edges there are before they are read
            let mut out = Vec::new();
            for files in files {
                let read = self.par_map(load_of(files), |i| {
                    self.read_ends_column(adj_type, &files[i], column)
                })?;
                for values in read.iter().flatten() {
                    out.extend_from_slice(values.values());
                }
                ends.push(out.len());
            }
            return Ok((out, ends));
        }
        let mut edges = 0usize;
        for files in files {
            for file in files {
                let rows = usize::try_from(*file.rows.end()).unwrap_or(usize::MAX);
                edges = edges.saturating_add(rows);
            }
            ends.push(edges);
        }
        let mut out = zeros(edges)?;
        let mut rest = &mut out[..];
        let mut places = Vec::new();
        for file in files.iter().flatten() {
            let (place, after) = rest.split_at_mut(*file.rows.end() as usize);
            places.push(Mutex::new((file, place)));
            rest = after;
        }
        self.par_map(load_of(files.iter().flatten()), |i| {
            let mut place = places[i].lock().unwrap_or_else(|e| e.into_inner());
            let (file, place) = &mut *place;
            let mut at = 0;
            for values in self.read_ends_column(adj_type, file, column)? {
                place[at..at + values.len()].copy_from_slice(values.values());
                at += values.len();
            }
            Ok(())
        })?;
        Ok((out, ends))
    }

    fn unordered_csr(&self, adj_type: &AdjListType) -> Result<(Vec<i64>, Vec<i64>)> {
        let (n, chunk) = self.aligned_vertices(adj_type);
        let (key_col, other_col) = if adj_type.aligned_by_src() {
            (SRC_INDEX_COL, DST_INDEX_COL)
        } else {
            (DST_INDEX_COL, SRC_INDEX_COL)
        };
        let mut offsets = Vec::with_capacity(n as usize + 1);
        offsets.push(0i64);
        let mut indices: Vec<i64> = Vec::new();
        for vc in 0..n.div_ceil(chunk) {
            let v_start = vc * chunk;
            let len = chunk.min(n - v_start) as usize;
            let base = *offsets.last().unwrap_or(&0);
            let batches = self.read_adj_list(adj_type, vc)?;
            let columns = batches
                .iter()
                .map(|b| Ok((i64_col(b, key_col)?, i64_col(b, other_col)?)))
                .collect::<Result<Vec<_>>>()?;
            let mut counts = vec![0i64; len];
            for &k in columns.iter().flat_map(|(keys, _)| keys.values()) {
                let slot = (k as u64).wrapping_sub(v_start) as usize;
                if slot >= len {
                    return Err(GraphArError::Other(format!(
                        "edge key {k} outside vertex chunk {vc}"
                    )));
                }
                counts[slot] += 1;
            }
            // where the next edge of each vertex goes
            let mut next = counts;
            let mut running = 0i64;
            for slot in &mut next {
                let count = std::mem::replace(slot, running);
                running += count;
                offsets.push(base + running);
            }
            let start = indices.len();
            indices.resize(start + running as usize, 0);
            let here = &mut indices[start..];
            for (keys, others) in &columns {
                for (&k, &other) in keys.values().iter().zip(others.values()) {
                    // every key was seen to be in the chunk
                    let slot = &mut next[(k as u64 - v_start) as usize];
                    here[*slot as usize] = other;
                    *slot += 1;
                }
            }
        }
        Ok((offsets, indices))
    }

    /// Iterate over all vertex chunks, yielding adj list + optionally offset batches.
    pub fn iter_vertex_chunks<'a>(
        &'a self,
        adj_type: &'a AdjListType,
    ) -> impl Iterator<Item = Result<(u64, Vec<RecordBatch>)>> + 'a {
        let count = self.vertex_chunk_count(adj_type);
        (0..count).map(move |vc| {
            let batches = self.read_adj_list(adj_type, vc)?;
            Ok((vc, batches))
        })
    }
}

/// The columns of an adjacency list chunk.
pub(crate) fn ends_schema() -> Schema {
    let end = |name: &str| Field::new(name, DataType::Int64, false);
    Schema::new(vec![end(SRC_INDEX_COL), end(DST_INDEX_COL)])
}

/// The column of an offset chunk.
pub(crate) fn offset_schema() -> Schema {
    Schema::new(vec![Field::new(OFFSET_COL, DataType::Int64, false)])
}

/// So many zeros, or an error when no memory holds them: the number comes from a count file.
fn zeros(n: usize) -> Result<Vec<i64>> {
    let room = Vec::<i64>::new().try_reserve_exact(n);
    room.map_err(|e| GraphArError::Other(format!("{n} edges: {e}")))?;
    Ok(vec![0; n])
}

/// The edge rows between two offsets that follow each other, or what is wrong with them.
fn offset_range(begin: i64, end: i64) -> std::result::Result<Range<u64>, String> {
    match (u64::try_from(begin), u64::try_from(end)) {
        (Ok(b), Ok(e)) if b <= e => Ok(b..e),
        _ => Err(format!("offset {end} after {begin}")),
    }
}

fn no_vertex(adj_type: &AdjListType, v: u64, count: u64) -> GraphArError {
    GraphArError::Other(format!(
        "vertex {v} is not one of the {count} vertices of {}",
        adj_type.dir_name()
    ))
}

pub(crate) fn offset_error(adj_type: &AdjListType, vertex_chunk: u64, what: &str) -> GraphArError {
    GraphArError::Other(format!(
        "offset chunk {vertex_chunk} of {}: {what}",
        adj_type.dir_name()
    ))
}

/// An int64 view of an index or offset column; int32 and unsigned columns
/// (written by some producers, e.g. Spark for offsets) are widened. A row with
/// no number in it is an error.
pub(crate) fn i64_col(b: &RecordBatch, name: &str) -> Result<Int64Array> {
    let col = b
        .column_by_name(name)
        .ok_or_else(|| GraphArError::Other(format!("chunk has no column `{name}`")))?;
    let numbers = widen(col, name)?;
    match numbers.null_count() {
        0 => Ok(numbers),
        n => Err(GraphArError::Other(format!(
            "column `{name}`: {n} of {} rows have no number",
            numbers.len()
        ))),
    }
}

fn widen(col: &ArrayRef, name: &str) -> Result<Int64Array> {
    if let Some(a) = col.as_any().downcast_ref::<Int64Array>() {
        return Ok(a.clone());
    }
    match col.data_type() {
        DataType::Int32
        | DataType::UInt32
        | DataType::Int16
        | DataType::UInt16
        | DataType::UInt64 => {
            let cast = arrow::compute::cast(col, &DataType::Int64)?;
            Ok(cast.as_any().downcast_ref::<Int64Array>().unwrap().clone())
        }
        other => Err(GraphArError::Other(format!(
            "column `{name}` is {other}, not an integer index column"
        ))),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        metadata::{AdjListInfo, Property, PropertyGroup},
        types::{DataType, FileType},
        writer::{Edge, EdgeWriter, EdgesBuilder, PropertyValue, ValidateLevel},
    };

    fn col(batches: &[RecordBatch], name: &str) -> Vec<i64> {
        let mut out = Vec::new();
        for b in batches {
            out.extend_from_slice(i64_col(b, name).unwrap().values());
        }
        out
    }

    fn xorshift(seed: u64) -> impl FnMut() -> u64 {
        let mut x = seed;
        move || {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            x
        }
    }

    fn small_info(vchunk: u64, echunk: u64, with_prop: bool) -> EdgeInfo {
        let info =
            EdgeInfo::new("a", "e", "a", echunk, vchunk, vchunk, true).with_adj_list(AdjListInfo {
                ordered: true,
                aligned_by: "src".into(),
                file_type: FileType::Parquet,
                prefix: None,
            });
        if with_prop {
            info.with_property_group(PropertyGroup::new(
                vec![Property::new("w", DataType::Int64)],
                FileType::Parquet,
            ))
        } else {
            info
        }
    }

    /// The offsets of `count` vertices in chunks of `size`: some chunks without a file, the others
    /// in several batches, the last one with `padding` more rows. And where each vertex ends.
    fn offsets(count: usize, size: usize, padding: usize) -> (Ordered, Vec<i64>) {
        let mut rnd = xorshift(count as u64 + 1);
        let mut all = vec![0];
        let (mut ends, mut offsets) = (Vec::new(), Vec::new());
        while all.len() <= count {
            let vertices = size.min(count + 1 - all.len());
            let base = all[all.len() - 1];
            let none = rnd().is_multiple_of(4);
            let mut rows = vec![0];
            for _ in 0..vertices {
                let degree = if none { 0 } else { rnd() % 5 };
                rows.push(rows[rows.len() - 1] + degree as i64);
            }
            all.extend(rows[1..].iter().map(|end| base + end));
            ends.push(all[all.len() - 1] as usize);
            if all.len() > count {
                rows.resize(rows.len() + padding, rows[vertices]);
            }
            let batches = rows.chunks(1 + rnd() as usize % rows.len());
            let batches = batches.map(|rows| Int64Array::from(rows.to_vec()));
            offsets.push((!none).then(|| batches.collect()));
        }
        let indices = Vec::new().into();
        let read = Ordered {
            indices,
            ends,
            offsets,
        };
        (read, all)
    }

    #[test]
    fn the_offsets_of_all_chunks_follow_each_other() {
        for (count, size) in [
            (0, 3),
            (1, 3),
            (3, 3),
            (100, 1),
            (1000, 7),
            (300_000, 100_000),
        ] {
            for (padding, threads) in [(0, 1), (0, 8), (5, 8)] {
                let (read, all) = offsets(count, size, padding);
                let list = EdgeReader::new(small_info(1, 1, false), "nowhere", 1, 1);
                let list = list.with_threads(threads);
                assert_eq!(list.offsets_of_all(count, size, &read).unwrap(), all);
            }
        }
    }

    #[test]
    fn offsets_that_do_not_fit_the_edges() {
        let list = EdgeReader::new(small_info(1, 1, false), "nowhere", 1, 1);
        let read = |offsets: &[&[i64]], ends: &[usize]| {
            let batches = offsets
                .iter()
                .map(|rows| Some(vec![Int64Array::from(rows.to_vec())]));
            let read = Ordered {
                indices: Vec::new().into(),
                ends: ends.to_vec(),
                offsets: batches.collect(),
            };
            let all = list.offsets_of_all(4, 2, &read);
            all.map_err(|e| e.to_string())
        };
        assert_eq!(
            read(&[&[0, 1, 2], &[0, 0, 3]], &[2, 5]).unwrap(),
            [0, 1, 2, 2, 5]
        );
        for (offsets, ends, wrong) in [
            (
                [&[0, 1][..], &[0, 0, 3]],
                [2, 5],
                "offset chunk 0: expected 3 rows, found 2",
            ),
            (
                [&[0, 1, 2], &[]],
                [2, 5],
                "offset chunk 1: expected 3 rows, found 0",
            ),
            (
                [&[0, 1, 2], &[0, 0, 3, 3, 4]],
                [2, 5],
                "offset chunk 1: expected 3 rows, found 5",
            ),
            (
                [&[0, 1, 2], &[0, 0, 3]],
                [2, 6],
                "vertex chunk 1: offsets end at 5 but 6 edges were read",
            ),
            (
                [&[0, 1, 1], &[0, 0, 3]],
                [2, 5],
                "vertex chunk 0: offsets end at 1 but 2 edges were read",
            ),
        ] {
            assert_eq!(read(&offsets, &ends).unwrap_err(), wrong);
        }
    }

    /// The offsets of a vertex chunk start at 0 and do not fall, also from one batch to the next and
    /// where the part of another core begins.
    #[test]
    fn offsets_that_fall_or_do_not_start_at_0() {
        let list = EdgeReader::new(small_info(1, 1, false), "nowhere", 1, 1);
        let read = |batches: &[&[i64]]| {
            let all = batches.concat();
            let vertices = all.len() - 1;
            let batches = batches.iter().map(|rows| Int64Array::from(rows.to_vec()));
            let read = Ordered {
                indices: Vec::new().into(),
                ends: vec![all[vertices] as usize],
                offsets: vec![Some(batches.collect())],
            };
            let all = list.offsets_of_all(vertices, vertices, &read);
            all.map_err(|e| e.to_string())
        };
        let right = [0, 3, 3, 5];
        for at in 0..=4 {
            let (one, two) = right.split_at(at);
            assert_eq!(read(&[one, two]).unwrap(), right, "cut at {at}");
        }
        for wrong in [[0, 3, 2, 5], [0, 5, 5, 3], [1, 3, 3, 5], [0, -1, 3, 5]] {
            for at in 0..=4 {
                let (one, two) = wrong.split_at(at);
                let got = read(&[one, two]);
                assert!(got.is_err(), "{wrong:?} cut at {at}: {got:?}");
            }
        }
        let mut long: Vec<i64> = (0..=2 * ADDED as i64).collect();
        assert_eq!(read(&[&long]).unwrap(), long);
        long[ADDED + 1] = long[ADDED] - 1;
        assert!(read(&[&long]).is_err(), "a fall between two parts");
    }

    /// Offsets that another program wrote wrong, of 3 vertices and 10 edges, all of the first one.
    #[test]
    fn wrong_offsets_are_an_error_and_no_panic() {
        let (t, info) = (AdjListType::OrderedBySource, small_info(3, 100, false));
        for wrong in [[0, 10, 4, 10], [2, 3, 4, 10]] {
            let dir = tempfile::tempdir().unwrap();
            let mut edges = EdgesBuilder::new(info.clone(), dir.path(), t.clone(), 3);
            (0..10).for_each(|dst| edges.add_edge(Edge::new(0, dst)));
            edges.dump().unwrap();
            let writer = EdgeWriter::new(info.clone(), dir.path(), t.clone());
            let writer = writer.with_validate(ValidateLevel::None);
            writer.write_offsets(0, &wrong).unwrap();
            let is_wrong = |what: &str, read: &dyn Fn(&EdgeReader) -> Result<()>| {
                let list = EdgeReader::open(info.clone(), dir.path(), &t).unwrap();
                assert!(read(&list).is_err(), "{what} with {wrong:?}");
            };
            is_wrong("neighbors_of", &|l| l.neighbors_of(&t, &[0, 2]).map(drop));
            is_wrong("neighbors", &|l| l.neighbors(&t, 1).map(drop));
            is_wrong("degrees", &|l| l.degrees(&t, 0..1).map(drop));
            is_wrong("degree_stats", &|l| l.degree_stats(&t).map(drop));
            is_wrong("read_csr", &|l| l.read_csr(&t).map(drop));
        }
    }

    /// Property test: for random small graphs (tiny chunks, so ranges cross
    /// edge-chunk borders), `neighbors(v)` through the pushdown path equals
    /// the plain full read + offset slice, for every vertex, and the property
    /// rows line up with the adjacency rows.
    #[test]
    fn neighbors_pushdown_matches_plain_read() {
        let mut rnd = xorshift(0xD1B5_4A32_D192_ED03);
        for round in 0..30 {
            let dir = tempfile::tempdir().unwrap();
            let vertex_count = 1 + rnd() % 40;
            let vchunk = 1 + rnd() % 8;
            let echunk = 1 + rnd() % 6;
            let info = small_info(vchunk, echunk, true);
            let mut b = EdgesBuilder::new(
                info.clone(),
                dir.path(),
                AdjListType::OrderedBySource,
                vertex_count,
            );
            let n = rnd() % 200;
            for i in 0..n {
                let (s, d) = (rnd() % vertex_count, rnd() % vertex_count);
                b.add_edge(
                    Edge::new(s as i64, d as i64).add_property("w", PropertyValue::Int64(i as i64)),
                );
            }
            b.dump().unwrap();

            let r = EdgeReader::new(info.clone(), dir.path(), vertex_count, vertex_count);
            let t = AdjListType::OrderedBySource;
            for v in 0..vertex_count {
                let vc = v / vchunk;
                let off = col(&r.read_offset(&t, vc).unwrap(), OFFSET_COL);
                let slot = (v % vchunk) as usize;
                let (lo, hi) = (off[slot] as usize, off[slot + 1] as usize);
                let adj = r.read_adj_list(&t, vc).unwrap();
                let plain: Vec<i64> = col(&adj, DST_INDEX_COL)[lo..hi].to_vec();
                assert!(
                    col(&adj, SRC_INDEX_COL)[lo..hi]
                        .iter()
                        .all(|&s| s == v as i64),
                    "round {round}: src column"
                );

                let fast = r.neighbors(&t, v).unwrap();
                assert_eq!(fast, plain, "round {round}: neighbors of {v}");

                let (vc2, b2, e2) = r.edge_range(&t, v).unwrap();
                assert_eq!((vc2, b2 as usize, e2 as usize), (vc, lo, hi));
                let group = &info.property_groups[0];
                let w = col(
                    &r.read_property_rows(&t, group, vc, b2, e2, None).unwrap(),
                    "w",
                );
                let w_plain =
                    col(&r.read_property_group(&t, group, vc).unwrap(), "w")[lo..hi].to_vec();
                assert_eq!(w, w_plain, "round {round}: property rows of {v}");
            }
        }
    }

    /// Property test: for random small graphs and random ranges, `degrees` equals the
    /// differences of the CSR offsets, for both ordered lists, serial and parallel.
    #[test]
    fn degrees_match_the_csr() {
        let mut rnd = xorshift(0x9E37_79B9_7F4A_7C15);
        for round in 0..30 {
            let dir = tempfile::tempdir().unwrap();
            let vertex_count = 1 + rnd() % 40;
            let (vchunk, echunk) = (1 + rnd() % 8, 1 + rnd() % 6);
            let info = small_info(vchunk, echunk, false).with_adj_list(AdjListInfo {
                ordered: true,
                aligned_by: "dst".into(),
                file_type: FileType::Parquet,
                prefix: None,
            });
            let edges: Vec<(i64, i64)> = (0..rnd() % 200)
                .map(|_| ((rnd() % vertex_count) as i64, (rnd() % vertex_count) as i64))
                .collect();
            for t in [AdjListType::OrderedBySource, AdjListType::OrderedByDest] {
                let mut b = EdgesBuilder::new(info.clone(), dir.path(), t.clone(), vertex_count);
                for &(s, d) in &edges {
                    b.add_edge(Edge::new(s, d));
                }
                b.dump().unwrap();
                let open = |threads| {
                    EdgeReader::new(info.clone(), dir.path(), vertex_count, vertex_count)
                        .with_threads(threads)
                };
                let (offsets, _) = open(1).read_csr(&t).unwrap();
                let all: Vec<u64> = offsets.windows(2).map(|w| (w[1] - w[0]) as u64).collect();
                for threads in [1, 5] {
                    let r = open(threads);
                    assert_eq!(
                        r.degrees(&t, 0..vertex_count).unwrap(),
                        all,
                        "round {round}"
                    );
                    for _ in 0..10 {
                        let from = rnd() % (vertex_count + 1);
                        let to = from + rnd() % (vertex_count - from + 1);
                        assert_eq!(
                            r.degrees(&t, from..to).unwrap(),
                            all[from as usize..to as usize],
                            "round {round}: {from}..{to}"
                        );
                    }
                }
            }
        }
    }

    /// A list whose `vertex_count` is not there or has another number is an error that names the
    /// file and both numbers, also when the reader has no vertices for it.
    #[test]
    fn a_list_has_the_number_of_vertices_of_its_reader() {
        let dir = tempfile::tempdir().unwrap();
        let by = |aligned_by: &str| AdjListInfo {
            ordered: true,
            aligned_by: aligned_by.into(),
            file_type: FileType::Parquet,
            prefix: None,
        };
        let info = small_info(4, 3, false).with_adj_list(by("dst"));
        let (t, other) = (AdjListType::OrderedBySource, AdjListType::OrderedByDest);
        for t in [&t, &other] {
            let mut b = EdgesBuilder::new(info.clone(), dir.path(), t.clone(), 10);
            (0..9).for_each(|v| b.add_edge(Edge::new(v, v + 1)));
            b.dump().unwrap();
        }
        let new = |n| EdgeReader::new(info.clone(), dir.path(), n, n);
        let open = || EdgeReader::open(info.clone(), dir.path(), &other).unwrap();
        let csr = open().read_csr(&t).unwrap();
        assert_eq!(new(10).read_csr(&t).unwrap(), csr);

        let file = dir.path().join(info.vertex_count_path(&t));
        let wrong = |reader: EdgeReader, texts: &[&str]| {
            let collection = reader.edges(&t).map(|_| ());
            let errors = [
                reader.read_csr(&t).map(drop).unwrap_err(),
                reader.read_all_adj_lists(&t).map(drop).unwrap_err(),
                reader.degrees(&t, 0..0).map(drop).unwrap_err(),
                reader.neighbors(&t, 0).map(drop).unwrap_err(),
                reader.edge_count(&t, 0).map(drop).unwrap_err(),
                reader
                    .iter_vertex_chunks(&t)
                    .next()
                    .unwrap()
                    .map(drop)
                    .unwrap_err(),
                collection.unwrap_err(),
            ];
            for e in errors.map(|e| e.to_string()) {
                assert!(e.contains(file.to_str().unwrap()), "{e}");
                assert!(texts.iter().all(|text| e.contains(text)), "{e}");
            }
        };
        wrong(new(8), &["10 vertices", "has 8"]);
        wrong(new(0), &["10 vertices", "has 0"]);

        std::fs::remove_file(&file).unwrap();
        wrong(open(), &["no such file", "has 0"]);
        // with the caller's number each vertex chunk says itself how many edges it has
        assert_eq!(new(10).read_csr(&t).unwrap(), csr);
        let count = |vc| dir.path().join(info.edge_count_path(&t, vc));
        std::fs::remove_file(count(1)).unwrap();
        assert_eq!(new(10).read_csr(&t).unwrap(), csr);
        std::fs::remove_file(dir.path().join(open().info.offset_path(&t)).join("chunk1")).unwrap();
        let e = new(10).read_csr(&t).unwrap_err().to_string();
        assert!(e.contains(count(1).to_str().unwrap()), "{e}");
    }

    /// Property test: parallel decode returns exactly what the serial path
    /// returns, chunk by chunk, for random graphs with several edge chunks
    /// per vertex chunk.
    #[test]
    fn parallel_reads_match_serial() {
        let mut rnd = xorshift(0x2545_F491_4F6C_DD1D);
        for round in 0..20 {
            let dir = tempfile::tempdir().unwrap();
            let vertex_count = 1 + rnd() % 30;
            let vchunk = 1 + rnd() % 8;
            let echunk = 1 + rnd() % 4;
            let info = small_info(vchunk, echunk, false);
            let mut b = EdgesBuilder::new(
                info.clone(),
                dir.path(),
                AdjListType::OrderedBySource,
                vertex_count,
            );
            for _ in 0..rnd() % 300 {
                b.add_edge(Edge::new(
                    (rnd() % vertex_count) as i64,
                    (rnd() % vertex_count) as i64,
                ));
            }
            b.dump().unwrap();
            let t = AdjListType::OrderedBySource;
            let serial = EdgeReader::new(info.clone(), dir.path(), vertex_count, vertex_count)
                .with_threads(1);
            let par = EdgeReader::new(info.clone(), dir.path(), vertex_count, vertex_count)
                .with_threads(5);
            let want: Vec<(u64, Vec<i64>, Vec<i64>)> = serial
                .iter_vertex_chunks(&t)
                .map(|r| {
                    let (vc, b) = r.unwrap();
                    (vc, col(&b, SRC_INDEX_COL), col(&b, DST_INDEX_COL))
                })
                .collect();
            let got: Vec<(u64, Vec<i64>, Vec<i64>)> = par
                .read_all_adj_lists(&t)
                .unwrap()
                .into_iter()
                .map(|(vc, b)| (vc, col(&b, SRC_INDEX_COL), col(&b, DST_INDEX_COL)))
                .collect();
            assert_eq!(got, want, "round {round}: read_all_adj_lists");
            for vc in 0..vertex_count.div_ceil(vchunk) {
                let a = par.read_adj_list(&t, vc).unwrap();
                let s = serial.read_adj_list(&t, vc).unwrap();
                assert_eq!(
                    col(&a, DST_INDEX_COL),
                    col(&s, DST_INDEX_COL),
                    "round {round}: chunk {vc}"
                );
            }
        }
    }
}
