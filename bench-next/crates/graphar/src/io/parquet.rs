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

use std::{
    collections::HashMap,
    fs::File,
    io::Write,
    ops::Range,
    path::Path,
    sync::{Arc, Mutex},
};

use arrow::{array::BooleanBufferBuilder, buffer::BooleanBuffer};
use arrow_array::{ArrayRef, BooleanArray, RecordBatch};
use arrow_schema::{DataType, Schema, SchemaRef};
use object_store::OBJECT_STORE_COALESCE_DEFAULT;
use parquet::{
    arrow::{
        ArrowWriter, ProjectionMask,
        arrow_reader::{
            ArrowReaderMetadata, ArrowReaderOptions, ParquetRecordBatchReaderBuilder, RowSelection,
            RowSelectionPolicy, statistics::StatisticsConverter,
        },
        arrow_writer::ArrowWriterOptions,
    },
    basic::{Compression, Encoding, ZstdLevel},
    file::reader::ChunkReader,
    file::{metadata::PageIndexPolicy, properties::WriterProperties},
    schema::types::ColumnPath,
};

use crate::{
    error::{GraphArError, Result},
    io::lookup::{self, Dictionaries},
    location::{Found, Location, RandomAccess},
    writer::options::ParquetOptions,
};

/// Rows per batch of a whole-chunk read, at most. The reader's default is 1024,
/// which turns a chunk of `r` rows into `r / 1024` batches of small buffers per
/// column; one batch per chunk is `c` buffers. The cap keeps a string column
/// inside the 2 GiB of its 32-bit offsets at any plausible row width.
const MAX_BATCH_ROWS: usize = 1 << 20;

pub(crate) fn whole_chunk<R: ChunkReader + 'static>(
    builder: ParquetRecordBatchReaderBuilder<R>,
) -> Result<Vec<RecordBatch>> {
    let rows = builder.metadata().file_metadata().num_rows().max(1) as usize;
    let reader = builder.with_batch_size(rows.min(MAX_BATCH_ROWS)).build()?;
    reader.map(|b| Ok(b?)).collect()
}

pub fn read(path: impl AsRef<Path>) -> Result<Vec<RecordBatch>> {
    whole_chunk(ParquetRecordBatchReaderBuilder::try_new(File::open(path)?)?)
}

/// A whole chunk, decoding only the named `columns`.
pub fn read_columns(path: impl AsRef<Path>, columns: &[&str]) -> Result<Vec<RecordBatch>> {
    read_columns_from(&RandomAccess::file(path.as_ref())?, columns)
}

/// A whole chunk read from `file`, with only the named `columns`: of a store the footer comes
/// in one request and these columns in the next.
pub(crate) fn read_columns_from(file: &RandomAccess, columns: &[&str]) -> Result<Vec<RecordBatch>> {
    let file = file.with_tail()?;
    let meta = ArrowReaderMetadata::load(&file, ArrowReaderOptions::new())?;
    let mask = projection(&meta, columns)?;
    let file = with_columns(&file, &meta, &mask)?;
    let builder = ParquetRecordBatchReaderBuilder::new_with_metadata(file, meta);
    whole_chunk(builder.with_projection(mask))
}

/// `file` with the columns `mask` selects read, in all row groups.
fn with_columns(
    file: &RandomAccess,
    meta: &ArrowReaderMetadata,
    mask: &ProjectionMask,
) -> Result<RandomAccess> {
    let groups = meta.metadata().row_groups().iter();
    let columns = groups.flat_map(|g| g.columns().iter().enumerate());
    let wanted = columns.filter(|(i, _)| mask.leaf_included(*i));
    file.with_ranges(wanted.map(|(_, column)| {
        let (start, length) = column.byte_range();
        start..start + length
    }))
}

fn projection(meta: &ArrowReaderMetadata, columns: &[&str]) -> Result<ProjectionMask> {
    let schema = meta.schema();
    let idx = columns
        .iter()
        .map(|c| {
            schema
                .index_of(c)
                .map_err(|_| GraphArError::PropertyNotFound((*c).to_string()))
        })
        .collect::<Result<Vec<_>>>()?;
    Ok(ProjectionMask::roots(meta.parquet_schema(), idx))
}

/// Read rows `[offset, offset + limit)` of `path`, and only the named
/// `columns` (all columns when `None`).
///
/// This is the pushdown path: the parquet reader skips every row group and,
/// via the offset index the writer emits by default, every data page that
/// holds none of the requested rows, and decodes only the projected columns.
/// Cost is O(pages touched), not O(rows in the file) — a point lookup in a
/// 4M-row adjacency chunk reads a couple of pages instead of the chunk.
pub fn read_rows(
    path: impl AsRef<Path>,
    offset: usize,
    limit: usize,
    columns: Option<&[&str]>,
) -> Result<Vec<RecordBatch>> {
    let file = File::open(path)?;
    let meta = ArrowReaderMetadata::load(&file, page_index_options())?;
    read_rows_with(file, meta, offset, limit, columns)
}

fn page_index_options() -> ArrowReaderOptions {
    ArrowReaderOptions::new().with_page_index_policy(PageIndexPolicy::Optional)
}

fn read_rows_with<R: ChunkReader + 'static>(
    file: R,
    meta: ArrowReaderMetadata,
    offset: usize,
    limit: usize,
    columns: Option<&[&str]>,
) -> Result<Vec<RecordBatch>> {
    let mask = columns.map(|c| projection(&meta, c)).transpose()?;
    let mut builder = ParquetRecordBatchReaderBuilder::new_with_metadata(file, meta);
    if let Some(mask) = mask {
        builder = builder.with_projection(mask);
    }
    let reader = builder.with_offset(offset).with_limit(limit).build()?;
    let mut batches = Vec::new();
    for batch in reader {
        batches.push(batch?);
    }
    Ok(batches)
}

/// An open chunk whose footer is read and whose columns are read when asked for.
pub(crate) struct ChunkFile {
    name: String,
    file: RandomAccess,
    meta: ArrowReaderMetadata,
}

/// A row group some rows of which are read.
struct Group {
    number: usize,
    /// One bit for each of its rows.
    keep: BooleanBuffer,
}

/// Two parts of a file this near come in one request: the bytes between them take less time
/// than another request. It is what `object_store` does with the ranges it is given.
const NEAR: u64 = OBJECT_STORE_COALESCE_DEFAULT;

/// `parts`, which are in order, with near ones made one.
fn joined(parts: Vec<Range<u64>>) -> Vec<Range<u64>> {
    let mut out: Vec<Range<u64>> = Vec::new();
    for part in parts {
        match out.last_mut() {
            Some(last) if part.start <= last.end.saturating_add(NEAR) => {
                last.end = last.end.max(part.end);
            }
            _ => out.push(part),
        }
    }
    out
}

impl ChunkFile {
    pub(crate) fn open(location: &Location, found: &Found) -> Result<Self> {
        let file = location.open(found)?.with_tail()?;
        let meta = ArrowReaderMetadata::load(&file, page_index_options())?;
        Ok(Self {
            name: location.name(&found.path),
            file,
            meta,
        })
    }

    /// [`open`](Self::open) with the footer from `cache`, or kept there.
    pub(crate) fn open_kept(
        location: &Location,
        found: &Found,
        cache: &MetadataCache,
    ) -> Result<Self> {
        let name = location.name(&found.path);
        let (file, meta) = cache.footer(&name, location.open(found)?)?;
        let meta = (*meta).clone();
        Ok(Self { name, file, meta })
    }

    pub(crate) fn rows(&self) -> u64 {
        self.meta.metadata().file_metadata().num_rows().max(0) as u64
    }

    pub(crate) fn schema(&self) -> SchemaRef {
        self.meta.schema().clone()
    }

    /// `columns` in this order, of the rows `keep` selects (all without it): one batch with
    /// every one of those rows, or an error. Pages that hold none of them are skipped.
    pub(crate) fn read(
        &self,
        columns: &[&str],
        keep: Option<&BooleanArray>,
    ) -> Result<RecordBatch> {
        let rows = keep.map_or(self.rows() as usize, BooleanArray::true_count);
        let mask = projection(&self.meta, columns)?;
        let chosen = keep.map(|keep| self.chosen(keep)).transpose()?;
        let (file, holes) = match &chosen {
            None => (with_columns(&self.file, &self.meta, &mask)?, false),
            Some(groups) => self.with_pages(&mask, groups)?,
        };
        // the rows become one batch here, so they are read as one
        let mut builder =
            ParquetRecordBatchReaderBuilder::new_with_metadata(file, self.meta.clone())
                .with_projection(mask)
                .with_batch_size(rows.max(1));
        if let Some(groups) = chosen {
            let mut keep = BooleanBufferBuilder::new(0);
            for group in &groups {
                keep.append_buffer(&group.keep);
            }
            builder = builder
                .with_row_groups(groups.iter().map(|g| g.number).collect())
                .with_row_selection(RowSelection::from_boolean_buffer(keep.finish()));
            if holes {
                // the other way decodes all rows between the first and the last one kept, and
                // would ask the store for each page in a hole
                builder = builder.with_row_selection_policy(RowSelectionPolicy::Selectors);
            }
        }
        let reader = builder.build()?;
        let schema = arrow_array::RecordBatchReader::schema(&reader);
        let batches = reader.collect::<std::result::Result<Vec<_>, _>>()?;
        let all = arrow::compute::concat_batches(&schema, &batches)?;
        if all.num_rows() != rows {
            return Err(GraphArError::Other(format!(
                "{}: {} of the {rows} rows",
                self.name,
                all.num_rows()
            )));
        }
        let order = columns.iter().map(|c| schema.index_of(c));
        Ok(all.project(&order.collect::<std::result::Result<Vec<_>, _>>()?)?)
    }

    /// The row groups that hold a row of `keep`, which has one value for each row of the file.
    fn chosen(&self, keep: &BooleanArray) -> Result<Vec<Group>> {
        let mut groups = Vec::new();
        let mut first = 0;
        for (number, group) in self.meta.metadata().row_groups().iter().enumerate() {
            let rows = group.num_rows().max(0) as usize;
            if rows > keep.len() - first {
                first = usize::MAX;
                break;
            }
            let keep = keep.values().slice(first, rows);
            if keep.count_set_bits() > 0 {
                groups.push(Group { number, keep });
            }
            first += rows;
        }
        if first != keep.len() {
            let what = "its row groups do not have the rows of the file";
            return Err(GraphArError::Other(format!("{}: {what}", self.name)));
        }
        Ok(groups)
    }

    /// The file with what the rows of `groups` need of the columns in `mask` read in one round,
    /// and whether pages between two of them are left out. Pages without such a row stay in the
    /// store, unless they lie between two near ones. Without an index of its pages a column is
    /// read whole in these row groups.
    fn with_pages(&self, mask: &ProjectionMask, groups: &[Group]) -> Result<(RandomAccess, bool)> {
        if !self.file.is_remote() {
            return Ok((self.file.clone(), false));
        }
        let meta = self.meta.metadata();
        let (mut wanted, mut holes) = (Vec::new(), false);
        for (g, group) in groups.iter().enumerate() {
            let index = meta.page_index_for_row_group(group.number);
            let keep = RowSelection::from_boolean_buffer(group.keep.clone());
            let columns = meta.row_group(group.number).columns().iter().enumerate();
            for (i, column) in columns.filter(|(i, _)| mask.leaf_included(*i)) {
                let (start, length) = column.byte_range();
                let pages = index.page_locations(i).filter(|pages| !pages.is_empty());
                let Some(pages) = pages else {
                    wanted.push(start..start + length);
                    continue;
                };
                let (first, last) = (&pages[0], &pages[pages.len() - 1]);
                let first = first.offset as u64;
                let end = last.offset as u64 + last.compressed_page_size as u64;
                let mut parts = keep.scan_ranges(pages);
                if start < first {
                    // the dictionary, which stands before the pages with rows
                    parts.insert(0, start..first);
                }
                let parts = joined(parts);
                let rows = match &parts[..] {
                    [alone, rows @ ..] if alone.end == first => rows,
                    all => all,
                };
                holes |= rows.len() > 1
                    || (g > 0 && rows.first().is_some_and(|p| p.start > first))
                    || (g + 1 < groups.len() && rows.last().is_some_and(|p| p.end < end));
                wanted.extend(parts);
            }
        }
        Ok((self.file.with_ranges(wanted.into_iter())?, holes))
    }

    /// The least and the greatest value of `column` in each row group, null where the file
    /// does not say. `None` when it says nothing to go by.
    pub(crate) fn range(&self, column: &str) -> Result<Option<(ArrayRef, ArrayRef)>> {
        let meta = self.meta.metadata();
        let schema = meta.file_metadata().schema_descr();
        let known = StatisticsConverter::try_new(column, self.meta.schema(), schema)?;
        let Some(i) = known.parquet_column_index() else {
            return Ok(None);
        };
        // the old fields of the format do not say in which order they compare
        let old = |g: &parquet::file::metadata::RowGroupMetaData| {
            let stats = g.column(i).statistics();
            stats.is_some_and(|s| s.is_min_max_deprecated())
        };
        if meta.row_groups().iter().any(old) {
            return Ok(None);
        }
        let min = known.row_group_mins(meta.row_groups())?;
        let max = known.row_group_maxes(meta.row_groups())?;
        Ok(Some((min, max)))
    }
}

/// Parsed parquet footers (schema, row groups, page index) keyed by file, so
/// repeated point lookups into the same chunk file skip the footer read and
/// thrift decode. Entries are small (a few KB per chunk file) and immutable;
/// GraphAr chunks never change once written. The dictionaries of the columns the neighbours of a
/// vertex are read from are kept too, 64 MiB of them at most.
#[derive(Default)]
pub struct MetadataCache {
    inner: Mutex<HashMap<String, Arc<ArrowReaderMetadata>>>,
    dictionaries: Dictionaries,
}

impl MetadataCache {
    pub fn new() -> Self {
        Self::default()
    }

    /// [`read_rows`] with the footer served from the cache after first use.
    pub fn read_rows(
        &self,
        path: impl AsRef<Path>,
        offset: usize,
        limit: usize,
        columns: Option<&[&str]>,
    ) -> Result<Vec<RecordBatch>> {
        let path = path.as_ref();
        let key = path.display().to_string();
        self.read_rows_from(key, RandomAccess::file(path)?, offset, limit, columns)
    }

    /// [`read_rows`] of `file`, whose footer is kept under `key`.
    pub(crate) fn read_rows_from(
        &self,
        key: String,
        file: RandomAccess,
        offset: usize,
        limit: usize,
        columns: Option<&[&str]>,
    ) -> Result<Vec<RecordBatch>> {
        let (file, meta) = self.footer(&key, file)?;
        read_rows_with(file, (*meta).clone(), offset, limit, columns)
    }

    /// The numbers of `column` in the rows `[offset, offset + limit)` of `file`, whose footer is
    /// kept under `key`, and so are the dictionaries of the columns. `None` when these are for
    /// [`read_rows`] to read: another type, a null, a file without a page index.
    pub(crate) fn read_numbers_from(
        &self,
        key: &str,
        file: &RandomAccess,
        offset: usize,
        limit: usize,
        column: &str,
    ) -> Result<Option<Vec<i64>>> {
        let (file, footer) = self.footer(key, file.clone())?;
        let rows = offset..offset.saturating_add(limit);
        lookup::numbers(&file, &footer, column, rows, &self.dictionaries)
    }

    /// The footer of `file`, kept under `key`, and the file with what was read for it.
    fn footer(
        &self,
        key: &str,
        file: RandomAccess,
    ) -> Result<(RandomAccess, Arc<ArrowReaderMetadata>)> {
        if let Some(meta) = self.inner.lock().unwrap().get(key) {
            return Ok((file, meta.clone()));
        }
        let file = file.with_tail()?;
        let meta = Arc::new(ArrowReaderMetadata::load(&file, page_index_options())?);
        let mut kept = self.inner.lock().unwrap();
        kept.insert(key.to_string(), meta.clone());
        Ok((file, meta))
    }

    #[cfg(test)]
    pub(super) fn dictionaries(&self) -> &Dictionaries {
        &self.dictionaries
    }

    pub fn len(&self) -> usize {
        self.inner.lock().unwrap().len()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

/// Parquet writer settings for chunks: ZSTD at the default level (the GraphAr
/// C++ writer's default), and integer columns (`_graphAr*` indexes, offsets,
/// integer properties) `DELTA_BINARY_PACKED` with the dictionary off.
///
/// The default dictionary encoding puts a dictionary page of up to 1 MiB in
/// front of every column chunk of ids (a million distinct values before the
/// size fallback), and a point lookup has to read and decompress that page
/// before it can decode the one page it wants. Delta packing has no such
/// preamble, and the sorted `_graphArSrcIndex` and `_graphArOffset` columns
/// shrink to a few bits per row. Still plain parquet for any reader.
pub(crate) fn writer_properties(schema: &Schema) -> WriterProperties {
    let mut b =
        WriterProperties::builder().set_compression(Compression::ZSTD(ZstdLevel::default()));
    for f in schema.fields() {
        if matches!(f.data_type(), DataType::Int32 | DataType::Int64) {
            let col = ColumnPath::from(f.name().as_str());
            b = b
                .set_column_dictionary_enabled(col.clone(), false)
                .set_column_encoding(col, Encoding::DELTA_BINARY_PACKED);
        }
    }
    b.build()
}

pub fn write(path: impl AsRef<Path>, batches: &[RecordBatch]) -> Result<()> {
    if batches.is_empty() {
        return Ok(());
    }
    write_to(File::create(path)?, batches, &ParquetOptions::default())
}

/// The settings of a label chunk, boolean columns only, as the C++ writer has them: ZSTD and
/// run lengths.
pub(crate) fn label_options() -> ParquetOptions {
    WriterProperties::builder()
        .set_compression(Compression::ZSTD(ZstdLevel::default()))
        .set_dictionary_enabled(false)
        .set_encoding(Encoding::RLE)
        .build()
        .into()
}

pub(crate) fn write_to<W: Write + Send>(
    out: W,
    batches: &[RecordBatch],
    options: &ParquetOptions,
) -> Result<()> {
    let schema = batches[0].schema();
    let properties = options.properties.clone();
    let properties = properties.unwrap_or_else(|| writer_properties(&schema));
    let arrow = ArrowWriterOptions::new()
        .with_properties(properties)
        .with_skip_arrow_metadata(options.skip_arrow_schema);
    let mut writer = ArrowWriter::try_new_with_options(out, schema, arrow)?;
    for batch in batches {
        writer.write(batch)?;
    }
    writer.close()?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use arrow_array::Int64Array;
    use arrow_schema::{DataType, Field, Schema};
    use parquet::{basic::Compression, file::reader::FileReader};
    use std::sync::Arc;

    /// Parquet chunks are ZSTD-compressed by default, as the GraphAr C++
    /// writer does (`WriterOptions::ParquetOption::compression`).
    #[test]
    fn parquet_chunks_default_to_zstd() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("chunk0");
        let schema = Arc::new(Schema::new(vec![Field::new("v", DataType::Int64, false)]));
        let batch = RecordBatch::try_new(
            schema,
            vec![Arc::new(Int64Array::from_iter_values(0..1000))],
        )
        .unwrap();
        write(&path, &[batch]).unwrap();
        let reader =
            parquet::file::reader::SerializedFileReader::new(File::open(&path).unwrap()).unwrap();
        let col = reader.metadata().row_group(0).column(0).compression();
        assert!(matches!(col, Compression::ZSTD(_)), "got {col:?}");
    }
}
