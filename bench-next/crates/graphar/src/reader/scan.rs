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

//! One chunk of rows whose columns are in several files: only the columns asked for, and
//! only the rows a filter keeps.

use std::{
    ops::{Range, RangeInclusive},
    sync::Arc,
};

use arrow::compute::{concat_batches, filter_record_batch};
use arrow_array::{
    ArrayRef, BooleanArray, Int64Array, RecordBatch, RecordBatchOptions,
    builder::BooleanBufferBuilder,
};
use arrow_schema::{DataType, Field, Schema, SchemaRef};

use crate::{
    engine::{Batches, Given, Wanted},
    error::{GraphArError, Result},
    filter::Expr,
    io,
    location::{ChunkFile, Found, Location, Reading},
    metadata::PropertyGroup,
    types::FileType,
    writer::options::CsvOptions,
};

/// A file that holds some columns of the chunk, one row for each row of the chunk.
#[derive(Clone)]
pub(crate) struct Part<'a> {
    pub file: Found,
    pub file_type: &'a FileType,
    /// Its columns, as the info files declare them.
    pub schema: SchemaRef,
    /// All rows of the columns that are wanted of it, when [`read_together`] has read them.
    pub read: Option<RecordBatch>,
}

impl<'a> Part<'a> {
    pub(crate) fn new(file: Found, file_type: &'a FileType, schema: SchemaRef) -> Self {
        Self {
            file,
            file_type,
            schema,
            read: None,
        }
    }

    /// The file of a property group.
    pub(crate) fn of(group: &'a PropertyGroup, file: Found) -> Self {
        Self::new(file, &group.file_type, group.arrow_schema())
    }
}

/// Those of `groups` that hold one of the properties `names`.
pub(crate) fn groups_of<'a>(groups: &'a [PropertyGroup], names: &[&str]) -> Vec<&'a PropertyGroup> {
    let holds = |group: &&PropertyGroup| names.iter().any(|name| group.has_property(name));
    groups.iter().filter(holds).collect()
}

/// The rows of a chunk and the files of its columns.
#[derive(Clone)]
pub(crate) struct Chunk<'a> {
    pub location: &'a Location,
    pub csv: &'a CsvOptions,
    pub parts: Vec<Part<'a>>,
    pub rows: RangeInclusive<u64>,
    /// A column that counts the rows up from a number; it is in no file.
    pub index: Option<(&'a str, u64)>,
}

/// Which rows of a chunk to read.
#[derive(Clone, Copy)]
pub(crate) enum Rows<'a> {
    All,
    Where(&'a Expr),
    /// One value per row of the chunk, none of them null.
    These(&'a BooleanArray),
}

impl<'a> From<Option<&'a Expr>> for Rows<'a> {
    fn from(filter: Option<&'a Expr>) -> Self {
        filter.map_or(Rows::All, Rows::Where)
    }
}

/// [`Rows::These`] for the rows `range` of `rows`.
pub(crate) fn only(rows: u64, range: Range<u64>) -> BooleanArray {
    let mut keep = BooleanBufferBuilder::new(rows as usize);
    keep.append_n(range.start as usize, false);
    keep.append_n((range.end - range.start) as usize, true);
    keep.append_n((rows - range.end) as usize, false);
    BooleanArray::from(keep.finish())
}

/// An open [`Part`]. Parquet reads its columns when they are asked for.
enum Open {
    Parquet(io::parquet::ChunkFile),
    Whole(RecordBatch),
}

impl Open {
    fn new(location: &Location, part: &Part, csv: &CsvOptions) -> Result<Self> {
        if let Some(read) = &part.read {
            return Ok(Open::Whole(read.clone()));
        }
        if let FileType::Parquet = part.file_type {
            return Ok(Open::Parquet(io::parquet::ChunkFile::open(
                location, &part.file,
            )?));
        }
        let declared = &part.schema;
        let batches =
            location.read_chunk(&part.file.path, part.file_type, Reading { declared, csv })?;
        let schema = match batches.first() {
            Some(b) => b.schema(),
            None => part.schema.clone(),
        };
        Ok(Open::Whole(concat_batches(&schema, &batches)?))
    }

    fn rows(&self) -> u64 {
        match self {
            Open::Parquet(file) => file.rows(),
            Open::Whole(batch) => batch.num_rows() as u64,
        }
    }

    fn schema(&self) -> SchemaRef {
        match self {
            Open::Parquet(file) => file.schema(),
            Open::Whole(batch) => batch.schema(),
        }
    }

    /// The rows `keep` selects, all without it.
    fn read(&self, columns: &[&str], keep: Option<&BooleanArray>) -> Result<RecordBatch> {
        match self {
            Open::Parquet(file) => file.read(columns, keep),
            Open::Whole(batch) => {
                let schema = batch.schema();
                let find = |c: &&str| {
                    let found = schema.index_of(c);
                    found.map_err(|_| GraphArError::PropertyNotFound(c.to_string()))
                };
                let batch =
                    batch.project(&columns.iter().map(find).collect::<Result<Vec<_>>>()?)?;
                Ok(match keep {
                    Some(keep) => filter_record_batch(&batch, keep)?,
                    None => batch,
                })
            }
        }
    }
}

type Named = Vec<(String, Arc<Field>, ArrayRef)>;

fn batch(columns: &Named, rows: usize) -> Result<RecordBatch> {
    let fields: Vec<_> = columns.iter().map(|(_, f, _)| f.clone()).collect();
    let arrays = columns.iter().map(|(_, _, a)| a.clone()).collect();
    let rows = RecordBatchOptions::new().with_row_count(Some(rows));
    let schema = Arc::new(Schema::new(fields));
    Ok(RecordBatch::try_new_with_options(schema, arrays, &rows)?)
}

/// The files of all chunks of a table that hold the columns wanted of it.
struct Table<'a> {
    /// The number of the files in [`Chunk::parts`].
    part: usize,
    file_type: &'a FileType,
    columns: Vec<&'a str>,
    /// One of each chunk.
    files: Vec<ChunkFile>,
}

impl<'a> Table<'a> {
    /// Those of `chunks`, which are all chunks of one table, for the columns `wanted`. A file is in
    /// one of them alone: it is read once.
    fn all(chunks: &'a [Chunk], wanted: &[&'a str]) -> Result<Vec<Self>> {
        let mut tables: Vec<Self> = Vec::new();
        let Some(first) = chunks.first() else {
            return Ok(tables);
        };
        for column in wanted {
            let Some(part) = first.part_of(column)? else {
                continue;
            };
            match tables.iter_mut().find(|table| table.part == part) {
                Some(table) if table.columns.contains(column) => {}
                Some(table) => table.columns.push(column),
                None => tables.push(Self {
                    part,
                    file_type: first.parts[part].file_type,
                    columns: vec![column],
                    files: Vec::new(),
                }),
            }
        }
        for table in &mut tables {
            let files = chunks.iter().map(|chunk| ChunkFile {
                file: chunk.parts[table.part].file.clone(),
                rows: chunk.rows.clone(),
            });
            table.files = files.collect();
        }
        Ok(tables)
    }

    fn wanted(&self) -> Wanted<'_> {
        Wanted {
            files: self.files.iter().collect(),
            file_type: self.file_type,
            columns: Some(&self.columns),
        }
    }
}

/// The columns `wanted` of `chunks`, which are all chunks of one table and are wanted with every row,
/// read by the engine, the files of all chunks together. What it does not take is left to
/// [`Chunk::read`].
pub(crate) fn read_together(
    location: &Location,
    threads: Option<usize>,
    chunks: &mut [Chunk],
    wanted: &[&str],
) -> Result<()> {
    let tables = Table::all(chunks, wanted)?;
    let files: Vec<Wanted> = tables.iter().map(Table::wanted).collect();
    let read = location.read_tables(threads, &files, Batches::OfFiles)?;
    let parts: Vec<usize> = tables.iter().map(|table| table.part).collect();
    for (part, table) in parts.into_iter().zip(read) {
        let batches = table.into_iter().flat_map(|table| table.batches);
        for (chunk, batch) in chunks.iter_mut().zip(batches) {
            chunk.parts[part].read = Some(batch);
        }
    }
    Ok(())
}

/// The columns `wanted` of each of `chunks`, which are all chunks of one table and are wanted with
/// every row, given to `f` with the number of the chunk as soon as they are read, by the thread that
/// read them. `false` when the engine takes nothing of them: `f` was not called.
pub(crate) fn give_each(
    location: &Location,
    threads: Option<usize>,
    chunks: &[Chunk],
    wanted: &[&str],
    f: impl Fn(usize, RecordBatch) -> Result<()> + Sync,
) -> Result<bool> {
    let tables = Table::all(chunks, wanted)?;
    let files: Vec<Wanted> = tables.iter().map(Table::wanted).collect();
    let given = location.give_files(threads, &files, |number, read| {
        let mut chunk = chunks[number].clone();
        for (table, batch) in read {
            chunk.parts[tables[table].part].read = Some(batch);
        }
        f(number, chunk.read(wanted, Rows::All)?)
    });
    match given? {
        Given::None => Ok(false),
        Given::All => Ok(true),
        Given::But(file, e) => {
            // the error is the one that its chunk gives when it is read alone
            let is = |part: &Part| part.file.path.to_str() == Some(&file);
            for chunk in chunks.iter().filter(|chunk| chunk.parts.iter().any(is)) {
                chunk.read(wanted, Rows::All)?;
            }
            Err(e)
        }
    }
}

impl Chunk<'_> {
    /// What is left to do for [`read`](Self::read), as [`Load`](crate::cores::Load) counts it.
    pub(crate) fn work(&self) -> u64 {
        // the index column is made
        let index = self.index.map_or(0, |_| *self.rows.end());
        let left = self.parts.iter().filter(|part| part.read.is_none());
        left.map(|part| part.file.work(&self.rows))
            .fold(index, u64::saturating_add)
    }

    /// The part that holds `column`, or `None` for the index column.
    fn part_of(&self, column: &str) -> Result<Option<usize>> {
        if self.index.is_some_and(|(name, _)| name == column) {
            return Ok(None);
        }
        let holds = |p: &Part| p.schema.field_with_name(column).is_ok();
        match self.parts.iter().position(holds) {
            Some(part) => Ok(Some(part)),
            None => Err(GraphArError::PropertyNotFound(column.to_string())),
        }
    }

    /// The columns `columns` of the rows `which` keeps, in the order asked for.
    ///
    /// A filter's columns are read first, and of the others only the rows it keeps. When
    /// the least and greatest values a Parquet file states rule every row out, none of its
    /// pages are read. Each file read must have all the rows of the chunk, or it is an
    /// error.
    pub(crate) fn read(&self, columns: &[&str], which: Rows) -> Result<RecordBatch> {
        let filter = match which {
            Rows::Where(filter) => Some(filter),
            _ => None,
        };
        let mut tested = Vec::new();
        if let Some(filter) = filter {
            filter.properties(&mut tested);
        }
        let mut open: Vec<Option<Open>> = self.parts.iter().map(|_| None).collect();
        let mut rows = None;
        for column in tested.iter().chain(columns) {
            let Some(p) = self.part_of(column)? else {
                continue;
            };
            if open[p].is_some() {
                continue;
            }
            let part = Open::new(self.location, &self.parts[p], self.csv)?;
            let got = part.rows();
            if !self.rows.contains(&got) || rows.is_some_and(|rows| rows != got) {
                let path = self.location.name(&self.parts[p].file.path);
                let (min, max) = (self.rows.start(), self.rows.end());
                let needed = match rows {
                    Some(rows) => format!("{rows}"),
                    None if min == max => format!("{min}"),
                    None => format!("{min} to {max}"),
                };
                return Err(GraphArError::Other(format!(
                    "{path}: {got} rows, {needed} needed"
                )));
            }
            rows = Some(got);
            open[p] = Some(part);
        }
        let rows = rows.unwrap_or(*self.rows.end()) as usize;

        let mut have: Named = Vec::new();
        let mut keep = match which {
            Rows::These(keep) if keep.len() == rows => Some(keep.clone()),
            Rows::These(keep) => {
                let what = format!("{rows} rows in a chunk of {}", keep.len());
                return Err(GraphArError::Other(what));
            }
            _ => None,
        };
        if let Some(filter) = filter {
            // a filter with a wrong type is an error also when no row is tested
            let mut none = Vec::new();
            for column in &tested {
                let field = match self.part_of(column)?.and_then(|p| open[p].as_ref()) {
                    Some(part) => part
                        .schema()
                        .field_with_name(column)
                        .cloned()
                        .map_err(|_| GraphArError::PropertyNotFound(column.to_string()))?,
                    None => Field::new(*column, DataType::Int64, false),
                };
                let empty = arrow_array::new_empty_array(field.data_type());
                none.push((column.to_string(), Arc::new(field), empty));
            }
            filter.mask(&batch(&none, 0)?)?;
            let range = |column: &str| match self.part_of(column)?.and_then(|p| open[p].as_ref()) {
                Some(Open::Parquet(file)) => file.range(column),
                _ => Ok(None),
            };
            let mask = if filter.may_keep(&range)? {
                have = self.columns(&open, &tested, None, rows)?;
                filter.mask(&batch(&have, rows)?)?
            } else {
                BooleanArray::from(vec![false; rows])
            };
            let kept = mask.true_count();
            if kept < rows {
                for (_, _, array) in &mut have {
                    *array = arrow::compute::filter(array, &mask)?;
                }
                keep = Some(mask);
            }
        }
        let kept = keep.as_ref().map_or(rows, BooleanArray::true_count);
        let missing: Vec<&str> = columns
            .iter()
            .copied()
            .filter(|c| !have.iter().any(|(name, _, _)| name == c))
            .collect();
        have.extend(self.columns(&open, &missing, keep.as_ref(), rows)?);
        let wanted = columns.iter().filter_map(|c| {
            let found = have.iter().find(|(name, _, _)| name == c);
            found.cloned()
        });
        batch(&wanted.collect(), kept)
    }

    /// Read `columns`, each file once.
    fn columns(
        &self,
        open: &[Option<Open>],
        columns: &[&str],
        keep: Option<&BooleanArray>,
        rows: usize,
    ) -> Result<Named> {
        let mut out = Named::new();
        if let Some((name, first)) = self.index
            && columns.contains(&name)
        {
            let all = Int64Array::from_iter_values((0..rows as i64).map(|r| first as i64 + r));
            let array = match keep {
                Some(keep) => arrow::compute::filter(&all, keep)?,
                None => Arc::new(all),
            };
            let field = Field::new(name, DataType::Int64, false);
            out.push((name.to_string(), Arc::new(field), array));
        }
        for (p, part) in open.iter().enumerate() {
            let Some(part) = part else { continue };
            let mut here: Vec<&str> = Vec::new();
            for c in columns {
                if self.part_of(c)? == Some(p) && !here.contains(c) {
                    here.push(c);
                }
            }
            if here.is_empty() {
                continue;
            }
            let b = part.read(&here, keep)?;
            for (i, name) in here.iter().enumerate() {
                let field = Arc::new(b.schema().field(i).clone());
                out.push((name.to_string(), field, b.column(i).clone()));
            }
        }
        Ok(out)
    }
}
