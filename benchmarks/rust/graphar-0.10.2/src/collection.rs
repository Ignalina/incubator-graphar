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

//! The vertices and edges of a graph one by one, as the `VerticesCollection` and
//! `EdgesCollection` of GraphAr C++ give them.
//!
//! ```no_run
//! # use graphar::{AdjListType, EdgeReader, VertexReader, property};
//! # fn f(people: &VertexReader, knows: &EdgeReader) -> graphar::Result<()> {
//! let old = people.vertices().with_label("student")?.filter(&property("age").gt(30))?;
//! for v in old.iter() {
//!     let v = v?;
//!     println!("{} is {:?}", v.id(), v.get::<String>("name")?);
//! }
//! for e in knows.edges(&AdjListType::OrderedBySource)?.source(7).iter() {
//!     println!("7 knows {}", e?.destination());
//! }
//! # Ok(()) }
//! ```
//!
//! A walk reads one chunk at a time, when it comes to it. It gives every vertex or edge; a
//! chunk that cannot be read whole is an error, and the walk ends there.

use std::{
    ops::Range,
    sync::{Arc, OnceLock},
};

use arrow::compute::cast;
use arrow_array::{
    Array, ArrayRef, BooleanArray, Int64Array, RecordBatch,
    cast::AsArray,
    types::{Date32Type, Float32Type, Float64Type, Int32Type, Int64Type, TimestampMillisecondType},
};
use arrow_schema::{DataType as ArrowType, TimeUnit};

use crate::{
    error::{GraphArError, Result},
    filter::{Expr, property},
    general_params::{DST_INDEX_COL, SRC_INDEX_COL, VERTEX_INDEX_COL},
    location::ChunkFile,
    reader::{
        EdgeReader, VertexReader,
        edge_reader::{i64_col, offset_error},
        scan::{Rows, only},
    },
    types::AdjListType,
    writer::PropertyValue,
};

/// Some or all vertices of a type. [`VertexReader::vertices`] gives all.
#[derive(Clone)]
pub struct VerticesCollection<'a> {
    reader: &'a VertexReader,
    /// The vertices of the collection in order, `None` for all.
    kept: Option<Vec<u64>>,
    columns: Vec<String>,
}

impl<'a> VerticesCollection<'a> {
    pub(crate) fn new(reader: &'a VertexReader) -> Self {
        let groups = reader.vertex_info().property_groups.iter();
        let properties = groups.flat_map(|g| &g.properties);
        Self {
            reader,
            kept: None,
            columns: properties.map(|p| p.name.clone()).collect(),
        }
    }

    /// Read only the properties `names` of each vertex (all without this call).
    pub fn columns(mut self, names: &[&str]) -> Result<Self> {
        self.reader.check_properties(names)?;
        self.columns = names.iter().map(|n| n.to_string()).collect();
        Ok(self)
    }

    /// Only the vertices that have `label`.
    pub fn with_label(self, label: &str) -> Result<Self> {
        self.with_labels(&[label])
    }

    /// Only the vertices that have all of `labels`.
    pub fn with_labels(self, labels: &[&str]) -> Result<Self> {
        let found = self.reader.vertices_with_labels(labels)?;
        Ok(self.among(found))
    }

    /// Only the vertices whose labels `filter` keeps, made of [`label`](crate::label).
    pub fn filter_labels(self, filter: &Expr) -> Result<Self> {
        let found = self.reader.vertices_where_labels(filter)?;
        Ok(self.among(found))
    }

    /// Only the vertices `filter` keeps. It can use any property of the vertex type.
    pub fn filter(self, filter: &Expr) -> Result<Self> {
        let found = self.reader.vertices_where(filter)?;
        Ok(self.among(found))
    }

    fn among(mut self, mut found: Vec<u64>) -> Self {
        if let Some(kept) = &self.kept {
            found.retain(|v| kept.binary_search(v).is_ok());
        }
        self.kept = Some(found);
        self
    }

    /// The number of vertices.
    pub fn size(&self) -> u64 {
        match &self.kept {
            Some(kept) => kept.len() as u64,
            None => self.reader.vertex_count(),
        }
    }

    /// The indices of the vertices, in order.
    pub fn ids(&self) -> impl Iterator<Item = u64> + '_ {
        (0..self.size()).map(|i| self.kept.as_ref().map_or(i, |kept| kept[i as usize]))
    }

    /// Vertex `v`, or `None` when it is not in the collection.
    pub fn find(&self, v: u64) -> Result<Option<VertexRow<'a>>> {
        let here = match &self.kept {
            Some(kept) => kept.binary_search(&v).is_ok(),
            None => v < self.reader.vertex_count(),
        };
        if !here {
            return Ok(None);
        }
        let size = self.reader.vertex_info().checked_chunk_size()?;
        let chunk = self.load(v / size, Some(&[v]))?;
        Ok(Some(VertexRow { chunk, row: 0 }))
    }

    /// Walk over the vertices, in the order of their indices.
    pub fn iter(&self) -> Vertices<'_, 'a> {
        Vertices {
            of: self,
            next_chunk: 0,
            current: None,
        }
    }

    /// The vertices `ids` of a vertex chunk, all without them.
    fn load(&self, chunk: u64, ids: Option<&[u64]>) -> Result<Arc<VertexChunk<'a>>> {
        let first = chunk * self.reader.vertex_info().checked_chunk_size()?;
        let keep = ids.map(|ids| {
            let rows = self.reader.rows_of(chunk) as usize;
            let mut keep = vec![false; rows];
            for v in ids {
                keep[(v - first) as usize] = true;
            }
            BooleanArray::from(keep)
        });
        let batch = self.reader.read_rows(chunk, &self.columns, keep.as_ref())?;
        Ok(Arc::new(VertexChunk {
            ids: i64_col(&batch, VERTEX_INDEX_COL)?,
            reader: self.reader,
            chunk,
            batch,
            labels: OnceLock::new(),
        }))
    }
}

struct VertexChunk<'a> {
    reader: &'a VertexReader,
    chunk: u64,
    ids: Int64Array,
    batch: RecordBatch,
    /// The whole label chunk, read when a vertex is first asked for its labels.
    labels: OnceLock<Vec<RecordBatch>>,
}

/// The walk of [`VerticesCollection::iter`].
pub struct Vertices<'c, 'a> {
    of: &'c VerticesCollection<'a>,
    next_chunk: u64,
    current: Option<(Arc<VertexChunk<'a>>, usize)>,
}

impl<'a> Iterator for Vertices<'_, 'a> {
    type Item = Result<VertexRow<'a>>;

    fn next(&mut self) -> Option<Self::Item> {
        let reader = self.of.reader;
        loop {
            if let Some((chunk, row)) = &mut self.current {
                if *row < chunk.ids.len() {
                    *row += 1;
                    return Some(Ok(VertexRow {
                        chunk: chunk.clone(),
                        row: *row - 1,
                    }));
                }
                self.current = None;
            }
            if self.next_chunk >= reader.chunk_count() {
                return None;
            }
            let chunk = self.next_chunk;
            self.next_chunk += 1;
            let ids = self.of.kept.as_deref().map(|kept| {
                // a size of 0 is an error of `load`
                let size = reader.vertex_info().chunk_size.max(1);
                let start = kept.partition_point(|v| v / size < chunk);
                let end = kept.partition_point(|v| v / size <= chunk);
                &kept[start..end]
            });
            if ids.is_some_and(<[u64]>::is_empty) {
                continue;
            }
            match self.of.load(chunk, ids) {
                Ok(rows) => self.current = Some((rows, 0)),
                Err(e) => {
                    self.next_chunk = u64::MAX;
                    return Some(Err(e));
                }
            }
        }
    }
}

/// One vertex.
#[derive(Clone)]
pub struct VertexRow<'a> {
    chunk: Arc<VertexChunk<'a>>,
    row: usize,
}

impl VertexRow<'_> {
    /// The index of the vertex in its type.
    pub fn id(&self) -> u64 {
        self.chunk.ids.value(self.row) as u64
    }

    /// The property `name`, `None` when the vertex has no value for it.
    pub fn value(&self, name: &str) -> Result<Option<PropertyValue>> {
        value_of(&self.chunk.batch, name, self.row)
    }

    /// The property `name` as a Rust value. An int32 can be taken as an int64 and a float
    /// as a double; any other type than the property's own is an error. A `date` and a `timestamp`
    /// are taken with [`value`](Self::value).
    pub fn get<T>(&self, name: &str) -> Result<Option<T>>
    where
        T: TryFrom<PropertyValue, Error = GraphArError>,
    {
        self.value(name)?.map(T::try_from).transpose()
    }

    /// The labels of the vertex, in the order the vertex type declares them.
    pub fn labels(&self) -> Result<Vec<String>> {
        Ok(self.label_names()?.cloned().collect())
    }

    fn label_names(&self) -> Result<impl Iterator<Item = &String>> {
        let chunk = &self.chunk;
        let batches = match chunk.labels.get() {
            Some(batches) => batches,
            None => {
                let read = chunk.reader.read_label_chunk(chunk.chunk)?;
                chunk.labels.get_or_init(|| read)
            }
        };
        Ok(chunk.reader.labels_at(batches, self.id()))
    }

    /// Whether the vertex has `label`; an error when its type does not declare it.
    pub fn has_label(&self, label: &str) -> Result<bool> {
        if !self
            .chunk
            .reader
            .vertex_info()
            .labels
            .iter()
            .any(|l| l == label)
        {
            return Err(GraphArError::LabelNotFound(label.to_string()));
        }
        Ok(self.label_names()?.any(|l| l == label))
    }
}

/// Some or all edges of an adjacency list. [`EdgeReader::edges`] gives all.
#[derive(Clone)]
pub struct EdgesCollection<'a> {
    reader: &'a EdgeReader,
    adj_type: AdjListType,
    vertex_chunks: Range<u64>,
    /// The vertex whose edges `filter` keeps, when the offsets can say where they are and
    /// `filter` asks for nothing else.
    vertex: Option<u64>,
    filter: Option<Expr>,
    columns: Vec<String>,
}

impl<'a> EdgesCollection<'a> {
    pub(crate) fn new(reader: &'a EdgeReader, adj_type: &AdjListType) -> Result<Self> {
        let info = reader.edge_info();
        if info.get_adj_list_info(adj_type).is_none() {
            let name = adj_type.dir_name().to_string();
            return Err(GraphArError::AdjListTypeNotConfigured(name));
        }
        reader.is_stated(adj_type)?;
        let properties = info.property_groups.iter().flat_map(|g| &g.properties);
        Ok(Self {
            reader,
            adj_type: adj_type.clone(),
            vertex_chunks: 0..reader.vertex_chunk_count(adj_type),
            vertex: None,
            filter: None,
            columns: properties.map(|p| p.name.clone()).collect(),
        })
    }

    /// Read only the properties `names` of each edge (all without this call). Its ends are
    /// always read.
    pub fn columns(mut self, names: &[&str]) -> Result<Self> {
        self.reader.check_properties(names)?;
        self.columns = names.iter().map(|n| n.to_string()).collect();
        Ok(self)
    }

    /// Only the edges of these vertex chunks of the list.
    pub fn vertex_chunks(mut self, chunks: Range<u64>) -> Self {
        let Range { start, end } = self.vertex_chunks;
        self.vertex_chunks = start.max(chunks.start)..end.min(chunks.end);
        self
    }

    /// Only the edges that start at vertex `v`. A list aligned by source is read only where
    /// they are.
    pub fn source(self, v: u64) -> Self {
        let size = self.reader.edge_info().src_chunk_size;
        self.end(SRC_INDEX_COL, v, size, true)
    }

    /// Only the edges that end at vertex `v`. A list aligned by destination is read only
    /// where they are.
    pub fn destination(self, v: u64) -> Self {
        let size = self.reader.edge_info().dst_chunk_size;
        self.end(DST_INDEX_COL, v, size, false)
    }

    fn end(self, column: &str, v: u64, chunk_size: u64, by_source: bool) -> Self {
        let aligned = self.adj_type.aligned_by_src() == by_source;
        // no file holds an index past an int64
        let Ok(index) = i64::try_from(v) else {
            return self.vertex_chunks(0..0);
        };
        // a padded offset chunk has rows for vertices that do not exist: those have no edge
        let by_offsets = aligned
            && self.filter.is_none()
            && self.adj_type.is_ordered()
            && v < self.reader.aligned_vertices(&self.adj_type).0;
        let mut kept = self.keep(property(column).eq(index));
        kept.vertex = by_offsets.then_some(v);
        if aligned {
            let chunk = v / chunk_size;
            kept.vertex_chunks(chunk..chunk + 1)
        } else {
            kept
        }
    }

    /// Only the edges `filter` keeps. It can use the properties of the edge type, and its
    /// ends as [`SRC_INDEX_COL`] and [`DST_INDEX_COL`].
    pub fn filter(self, filter: Expr) -> Result<Self> {
        let mut names = Vec::new();
        filter.properties(&mut names);
        names.retain(|n| ![SRC_INDEX_COL, DST_INDEX_COL].contains(n));
        self.reader.check_properties(&names)?;
        Ok(self.keep(filter))
    }

    fn keep(mut self, filter: Expr) -> Self {
        self.vertex = None;
        self.filter = Some(match self.filter.take() {
            Some(old) => old.and(filter),
            None => filter,
        });
        self
    }

    /// The number of edges. Without a filter the count files give it.
    pub fn size(&self) -> Result<u64> {
        let mut edges = 0;
        for vc in self.vertex_chunks.clone() {
            let known = match self.filter {
                None => self.reader.edge_count(&self.adj_type, vc)?,
                Some(_) => None,
            };
            edges += match known {
                Some(count) => count,
                None => {
                    let filter = self.filter.as_ref();
                    let batches = self.reader.select(&self.adj_type, vc, &[], filter)?;
                    batches.iter().map(|b| b.num_rows() as u64).sum()
                }
            };
        }
        Ok(edges)
    }

    /// Walk over the edges, in the order of the adjacency list. A chunk with an end that is
    /// negative, which is no vertex, is an error.
    pub fn iter(&self) -> Edges<'_, 'a> {
        Edges {
            of: self,
            vertex_chunks: self.vertex_chunks.clone(),
            files: (0, Vec::new().into_iter().enumerate()),
            current: None,
        }
    }
}

struct EdgeRows {
    batch: RecordBatch,
    sources: Int64Array,
    destinations: Int64Array,
}

/// The walk of [`EdgesCollection::iter`].
pub struct Edges<'c, 'a> {
    of: &'c EdgesCollection<'a>,
    /// The vertex chunks still to come.
    vertex_chunks: Range<u64>,
    /// A vertex chunk and its edge chunks still to come.
    files: (u64, std::iter::Enumerate<std::vec::IntoIter<ChunkFile>>),
    current: Option<(Arc<EdgeRows>, usize)>,
}

impl Edges<'_, '_> {
    /// Go to the next edge chunk; `false` when there is none.
    fn load(&mut self) -> Result<bool> {
        let EdgesCollection {
            reader,
            adj_type,
            vertex,
            filter,
            columns,
            ..
        } = self.of;
        loop {
            if let Some((ec, file)) = self.files.1.next() {
                let mut wanted = vec![SRC_INDEX_COL, DST_INDEX_COL];
                wanted.extend(columns.iter().map(String::as_str));
                let (vc, ec) = (self.files.0, ec as u64);
                let place = match vertex {
                    Some(v) => reader.rows_of(adj_type, *v, ec, &file)?,
                    None => None,
                };
                if place.as_ref().is_some_and(|(_, rows)| rows.is_empty()) {
                    continue;
                }
                let keep = place.map(|(all, rows)| only(all, rows));
                let which = match &keep {
                    Some(keep) => Rows::These(keep),
                    None => filter.as_ref().into(),
                };
                let batch = reader.select_chunk(adj_type, vc, ec, &file, &wanted, which)?;
                let rows = EdgeRows {
                    sources: i64_col(&batch, SRC_INDEX_COL)?,
                    destinations: i64_col(&batch, DST_INDEX_COL)?,
                    batch,
                };
                let ends = rows
                    .sources
                    .values()
                    .iter()
                    .chain(rows.destinations.values());
                if ends.fold(0, |all, end| all | end) < 0 {
                    let what = format!("{}: an end of an edge is negative", reader.name(&file));
                    return Err(GraphArError::Other(what));
                }
                let near = match adj_type.aligned_by_src() {
                    true => &rows.sources,
                    false => &rows.destinations,
                };
                if let Some(v) = vertex
                    && near.values().iter().any(|near| *near as u64 != *v)
                {
                    let what = format!("the edges of vertex {v} are not where it says");
                    return Err(offset_error(adj_type, vc, &what));
                }
                self.current = Some((Arc::new(rows), 0));
                return Ok(true);
            }
            let Some(vc) = self.vertex_chunks.next() else {
                return Ok(false);
            };
            let files = reader.adj_chunks(adj_type, vc)?;
            self.files = (vc, files.into_iter().enumerate());
        }
    }
}

impl Iterator for Edges<'_, '_> {
    type Item = Result<EdgeRow>;

    fn next(&mut self) -> Option<Self::Item> {
        loop {
            if let Some((rows, row)) = &mut self.current {
                if *row < rows.sources.len() {
                    *row += 1;
                    return Some(Ok(EdgeRow {
                        rows: rows.clone(),
                        row: *row - 1,
                    }));
                }
                self.current = None;
            }
            match self.load() {
                Ok(true) => {}
                Ok(false) => return None,
                Err(e) => {
                    self.vertex_chunks = 0..0;
                    self.files = (0, Vec::new().into_iter().enumerate());
                    return Some(Err(e));
                }
            }
        }
    }
}

/// One edge.
#[derive(Clone)]
pub struct EdgeRow {
    rows: Arc<EdgeRows>,
    row: usize,
}

impl EdgeRow {
    /// The index of the vertex the edge starts at.
    pub fn source(&self) -> u64 {
        self.rows.sources.value(self.row) as u64
    }

    /// The index of the vertex the edge ends at.
    pub fn destination(&self) -> u64 {
        self.rows.destinations.value(self.row) as u64
    }

    /// The property `name`, `None` when the edge has no value for it.
    pub fn value(&self, name: &str) -> Result<Option<PropertyValue>> {
        value_of(&self.rows.batch, name, self.row)
    }

    /// The property `name` as a Rust value, as [`VertexRow::get`].
    pub fn get<T>(&self, name: &str) -> Result<Option<T>>
    where
        T: TryFrom<PropertyValue, Error = GraphArError>,
    {
        self.value(name)?.map(T::try_from).transpose()
    }
}

fn value_of(batch: &RecordBatch, name: &str, row: usize) -> Result<Option<PropertyValue>> {
    let column = batch
        .column_by_name(name)
        .ok_or_else(|| GraphArError::PropertyNotFound(name.to_string()))?;
    value_at(column, row)
}

fn value_at(array: &ArrayRef, row: usize) -> Result<Option<PropertyValue>> {
    use PropertyValue::*;
    if array.is_null(row) {
        return Ok(None);
    }
    let list = |items: ArrayRef| -> Result<PropertyValue> {
        let item = |i| {
            let none = || GraphArError::Other("a list with an item that has no value".into());
            value_at(&items, i)?.ok_or_else(none)
        };
        Ok(List((0..items.len()).map(item).collect::<Result<_>>()?))
    };
    Ok(Some(match array.data_type() {
        ArrowType::Boolean => Bool(array.as_boolean().value(row)),
        ArrowType::Int32 => Int32(array.as_primitive::<Int32Type>().value(row)),
        ArrowType::Int64 => Int64(array.as_primitive::<Int64Type>().value(row)),
        ArrowType::Float32 => Float(array.as_primitive::<Float32Type>().value(row)),
        ArrowType::Float64 => Double(array.as_primitive::<Float64Type>().value(row)),
        ArrowType::Utf8 => String(array.as_string::<i32>().value(row).into()),
        ArrowType::LargeUtf8 => String(array.as_string::<i64>().value(row).into()),
        ArrowType::Utf8View => String(array.as_string_view().value(row).into()),
        ArrowType::Date32 => Date(array.as_primitive::<Date32Type>().value(row)),
        ArrowType::Timestamp(TimeUnit::Millisecond, _) => {
            Timestamp(array.as_primitive::<TimestampMillisecondType>().value(row))
        }
        ArrowType::Timestamp(unit, _) => {
            // another unit, when the time is a whole number of milliseconds
            let one = cast(&array.slice(row, 1), &ArrowType::Timestamp(*unit, None))?;
            let ms = cast(&one, &ArrowType::Timestamp(TimeUnit::Millisecond, None))?;
            if cast(&ms, one.data_type())? != one {
                let what = "a timestamp that is no whole number of milliseconds";
                return Err(GraphArError::Other(what.into()));
            }
            Timestamp(ms.as_primitive::<TimestampMillisecondType>().value(0))
        }
        ArrowType::List(_) => list(array.as_list::<i32>().value(row))?,
        ArrowType::LargeList(_) => list(array.as_list::<i64>().value(row))?,
        other => {
            let what = format!("a property value cannot hold {other}");
            return Err(GraphArError::Other(what));
        }
    }))
}

macro_rules! take {
    ($($to:ty: $($variant:ident)|+;)*) => {$(
        impl TryFrom<PropertyValue> for $to {
            type Error = GraphArError;
            fn try_from(value: PropertyValue) -> Result<Self> {
                match value {
                    $(PropertyValue::$variant(v) => Ok(v.into()),)+
                    other => Err(GraphArError::Other(format!(
                        "{other:?} is not of type {}",
                        stringify!($to)
                    ))),
                }
            }
        }
    )*};
}
take! {
    bool: Bool;
    i32: Int32;
    i64: Int32 | Int64;
    f32: Float;
    f64: Float | Double;
    String: String;
    Vec<PropertyValue>: List;
}
