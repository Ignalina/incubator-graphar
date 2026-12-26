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
    sync::{
        Arc,
        atomic::{AtomicU64, Ordering::Relaxed},
    },
};

use arrow::compute::{concat_batches, filter_record_batch};
use arrow_array::{
    ArrayRef, BooleanArray, Int64Array, RecordBatch, RecordBatchOptions,
    builder::BooleanBufferBuilder,
};
use arrow_schema::{DataType, Field, Schema, SchemaRef};

use crate::{
    cores::Load,
    engine::{Batches, Given, Wanted},
    error::{GraphArError, Result},
    filter::Expr,
    io,
    location::{ChunkFile, Found, Location, Reading, key},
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
    /// All rows of the columns that are wanted of it, when [`read_together`] or [`each`] has read them.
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

/// The columns `wanted` of `chunks`, which are all chunks of one table and are wanted with every row,
/// given to `f` as soon as they are read, by the thread that read them: with the number of their chunk
/// and that of the first of these rows in it. `false` when the engine does not read all of them: `f`
/// was not called.
pub(crate) fn give_pieces(
    location: &Location,
    threads: Option<usize>,
    chunks: &[Chunk],
    wanted: &[&str],
    f: impl Fn(usize, u64, RecordBatch) -> Result<()> + Sync,
) -> Result<bool> {
    let tables = Table::all(chunks, wanted)?;
    let files: Vec<Wanted> = tables.iter().map(Table::wanted).collect();
    let given: Vec<AtomicU64> = chunks.iter().map(|_| AtomicU64::new(0)).collect();
    let ran = location.give_pieces(threads, &files, |piece| {
        let (number, first) = (piece.file, piece.first_row as u64);
        let rows = piece.batches.first().map_or(0, RecordBatch::num_rows) as u64;
        given[number].fetch_add(rows, Relaxed);
        let mut its = chunks[number].clone();
        its.rows = rows..=rows;
        its.index = its.index.map(|(name, start)| (name, start + first));
        for (table, batch) in tables.iter().zip(piece.batches) {
            its.parts[table.part].read = Some(batch);
        }
        f(number, first, its.read(wanted, Rows::All)?)
    });
    // the error is the one that a chunk gives when it is read alone
    let alone = |chunk: &Chunk| chunk.read(wanted, Rows::All).map(drop);
    match ran? {
        Given::None => return Ok(false),
        Given::All => {}
        Given::But(file, e) => {
            let is = |part: &Part| key(&part.file.path) == file;
            let mut its = chunks.iter().filter(|chunk| chunk.parts.iter().any(is));
            its.try_for_each(alone)?;
            return Err(e);
        }
    }
    for (chunk, given) in chunks.iter().zip(given) {
        if !chunk.rows.contains(&given.into_inner()) {
            alone(chunk)?;
        }
    }
    Ok(true)
}

/// `f` of each of `chunks`, which are all chunks of one table, by its number, with the columns `wanted`
/// of the rows that `filter` keeps, all without one. The results are in the order of the chunks.
pub(crate) fn each<T: Send>(
    location: &Location,
    threads: Option<usize>,
    mut chunks: Vec<Chunk>,
    wanted: &[&str],
    filter: Option<&Expr>,
    f: impl Fn(usize, RecordBatch) -> Result<T> + Sync,
) -> Result<Vec<T>> {
    if filter.is_none()
        && chunks.len() < threads.unwrap_or(usize::MAX).min(location.cores().count())
    {
        read_apart(location, threads, &mut chunks, wanted)?;
    }
    let load = Load::of(chunks.iter().map(Chunk::work));
    location.par_map(load, threads, |i| {
        f(i, chunks[i].read(wanted, filter.into())?)
    })
}

/// The columns `wanted` of `chunks` read file by file, the files of a chunk side by side: a small graph
/// has fewer chunks than there are cores, often one, with its columns in several files. An error is left
/// to [`Chunk::read`], which finds it again and says it as it does without this.
fn read_apart(
    location: &Location,
    threads: Option<usize>,
    chunks: &mut [Chunk],
    wanted: &[&str],
) -> Result<()> {
    let read = {
        let tables = Table::all(chunks, wanted)?;
        let mut files = Vec::new();
        for (number, chunk) in chunks.iter().enumerate() {
            let left = tables.iter().filter(|t| chunk.parts[t.part].read.is_none());
            files.extend(left.map(|table| (number, table)));
        }
        if files.len() <= chunks.len() {
            return Ok(());
        }
        let sizes = files
            .iter()
            .map(|(number, table)| table.files[*number].work());
        let read = location.par_map(Load::of(sizes), threads, |i| {
            let (number, table) = files[i];
            let chunk = &chunks[number];
            let file = Open::new(location, &chunk.parts[table.part], chunk.csv)?;
            Ok((number, table.part, file.read(&table.columns, None)?))
        });
        read.unwrap_or_default()
    };
    for (number, part, batch) in read {
        chunks[number].parts[part].read = Some(batch);
    }
    Ok(())
}

impl Chunk<'_> {
    /// What is left to do for [`read`](Self::read), as [`Load`] counts it.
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::writer::options::WriterOptions;

    const PARQUET: &FileType = &FileType::Parquet;
    const CSV: &FileType = &FileType::Csv;

    fn numbers(names: &[&str], rows: usize) -> RecordBatch {
        let column = |c| (0..rows as i64).map(move |row| (row * 7919 + c) % 1_000_003);
        let columns = names.iter().zip(0..).map(|(name, c)| {
            let values = Int64Array::from_iter_values(column(c));
            (*name, Arc::new(values) as ArrayRef)
        });
        RecordBatch::try_from_iter(columns).unwrap()
    }

    /// A file of a chunk: its name, its type, its columns and how many rows it has.
    type File<'a> = (&'a str, &'a FileType, &'a [&'a str], usize);

    /// Chunks that must have `rows` rows, each in the files `files`.
    fn chunks<'a>(
        at: &'a Location,
        csv: &'a CsvOptions,
        rows: u64,
        all: &[&[File<'a>]],
    ) -> Vec<Chunk<'a>> {
        let part = |(name, file_type, names, has): &File<'a>| {
            let table = numbers(names, *has);
            let schema = table.schema();
            at.write_chunk(name, file_type, &[table], &WriterOptions::default())
                .unwrap();
            let file = at.find_chunk(name.as_ref(), file_type).unwrap().unwrap();
            Part::new(file, file_type, schema)
        };
        let chunk = |files: &&[File<'a>]| Chunk {
            location: at,
            csv,
            parts: files.iter().map(part).collect(),
            rows: rows..=rows,
            index: Some(("index", 0)),
        };
        all.iter().map(chunk).collect()
    }

    const ROWS: usize = 20_000;
    const WANTED: [&str; 4] = ["c", "index", "a", "d"];

    #[test]
    fn the_files_of_few_chunks_are_read_apart() {
        let dir = tempfile::tempdir().unwrap();
        let (at, csv) = (Location::folder(dir.path()), CsvOptions::default());
        let files: [&[File]; 2] = [
            &[
                ("ab0", PARQUET, &["a", "b"], ROWS),
                ("c0", CSV, &["c"], ROWS),
                ("d0", PARQUET, &["d"], ROWS),
            ],
            &[
                ("ab1", PARQUET, &["a", "b"], ROWS),
                ("c1", CSV, &["c"], ROWS),
                ("d1", PARQUET, &["d"], ROWS),
            ],
        ];
        let mut both = chunks(&at, &csv, ROWS as u64, &files);
        let read = |chunks: &[Chunk], wanted: &[&str]| -> Vec<RecordBatch> {
            let read = chunks.iter().map(|chunk| chunk.read(wanted, Rows::All));
            read.collect::<Result<_>>().unwrap()
        };
        let (alone, one_file) = (read(&both, &WANTED), read(&both, &["b", "a"]));
        assert_eq!(alone[0].project(&[2]).unwrap(), numbers(&["a"], ROWS));

        // of one file there is nothing to read beside it
        read_apart(&at, None, &mut both, &["b", "a"]).unwrap();
        assert!(
            both.iter()
                .all(|chunk| chunk.parts.iter().all(|part| part.read.is_none()))
        );

        for threads in [Some(1), Some(2), None] {
            let mut both = both.clone();
            read_apart(&at, threads, &mut both, &WANTED).unwrap();
            let names = |part: &Part| {
                let schema = part.read.as_ref().unwrap().schema();
                schema
                    .fields()
                    .iter()
                    .map(|f| f.name().clone())
                    .collect::<Vec<_>>()
            };
            for chunk in &both {
                // only the columns that are wanted
                assert_eq!(
                    chunk.parts.iter().map(names).collect::<Vec<_>>(),
                    [["a"], ["c"], ["d"]]
                );
            }
            assert_eq!(read(&both, &WANTED), alone);
        }
        let few = crate::property("a").lt(100);
        let given = |threads, wanted: &[&str], filter| {
            each(&at, threads, both.clone(), wanted, filter, |i, rows| {
                Ok((i, rows))
            })
            .unwrap()
        };
        for threads in [Some(1), None] {
            let numbered =
                |all: &[RecordBatch]| all.iter().cloned().enumerate().collect::<Vec<_>>();
            assert_eq!(given(threads, &WANTED, None), numbered(&alone));
            assert_eq!(given(threads, &["b", "a"], None), numbered(&one_file));
            let kept: Vec<usize> = given(threads, &WANTED, Some(&few))
                .iter()
                .map(|(_, rows)| rows.num_rows())
                .collect();
            let right = alone.iter().map(|rows| {
                let a = rows
                    .column(2)
                    .as_any()
                    .downcast_ref::<Int64Array>()
                    .unwrap();
                a.values().iter().filter(|a| **a < 100).count()
            });
            assert_eq!(kept, right.collect::<Vec<_>>());
        }
    }

    /// The error is the one of the chunk that is read alone: its first file that is wrong, by the order
    /// of the columns.
    #[test]
    fn an_error_is_the_same_when_the_files_are_read_apart() {
        let dir = tempfile::tempdir().unwrap();
        let (at, csv) = (Location::folder(dir.path()), CsvOptions::default());
        let files: [&[File]; 2] = [
            &[
                ("ab0", PARQUET, &["a", "b"], ROWS),
                ("c0", CSV, &["c"], ROWS),
                ("d0", PARQUET, &["d"], ROWS),
            ],
            &[
                ("ab1", PARQUET, &["a", "b"], ROWS),
                ("c1", CSV, &["c"], ROWS - 1),
                ("d1", PARQUET, &["d"], ROWS),
            ],
        ];
        let few = chunks(&at, &csv, ROWS as u64, &files);
        for damaged in [None, Some("d1"), Some("ab0")] {
            if let Some(name) = damaged {
                std::fs::write(dir.path().join(name), "not a Parquet file").unwrap();
            }
            let alone = few.iter().map(|chunk| chunk.read(&WANTED, Rows::All));
            let alone = alone.collect::<Result<Vec<_>>>().unwrap_err().to_string();
            for threads in [Some(1), Some(2), None] {
                let apart = each(&at, threads, few.clone(), &WANTED, None, |_, _| Ok(()));
                assert_eq!(apart.unwrap_err().to_string(), alone);
            }
        }
    }
}
