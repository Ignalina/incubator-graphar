//! A part of a table to encoded pages in a slot.

use std::{
    io::{self, Write},
    ops::Range,
    sync::{Arc, Mutex},
};

use arrow_array::RecordBatch;
use arrow_schema::Schema;
use bytes::Bytes;
use gatling::chunk_revolver::{Filler, PackedSlice};
use parquet::{
    arrow::{
        ArrowWriter,
        arrow_writer::{
            ArrowColumnChunk, ArrowColumnWriter, ArrowRowGroupWriterFactory, ArrowWriterOptions,
            PageKey, PageStore, PageStoreArgs, PageStoreFactory, compute_leaves,
        },
    },
    errors::ParquetError,
    file::properties::WriterProperties,
};

use super::{Error, Result, run::lock, write::NewFile};

/// The encoded pages of one column chunk. The `parquet` crate puts each here when it is full, and
/// takes it back when the chunk is written to the file. They stay where the `parquet` crate
/// allocated them: a slot could only hold a copy.
type Pages = Arc<Mutex<Vec<Bytes>>>;

struct Store(Pages);

impl PageStore for Store {
    fn put(&mut self, page: Bytes) -> parquet::errors::Result<PageKey> {
        let mut pages = lock(&self.0);
        pages.push(page);
        Ok(PageKey::new(pages.len() as u64 - 1))
    }

    fn take(&mut self, key: PageKey) -> parquet::errors::Result<Bytes> {
        let mut pages = lock(&self.0);
        let page = pages.get_mut(key.get() as usize).map(std::mem::take);
        page.ok_or_else(|| ParquetError::General(format!("no page {}", key.get())))
    }
}

/// Makes the stores of a file and keeps a hand on each of them.
#[derive(Debug, Default)]
struct Stores(Mutex<Vec<Pages>>);

impl PageStoreFactory for Stores {
    fn create(&self, _: &PageStoreArgs<'_>) -> parquet::errors::Result<Box<dyn PageStore>> {
        let pages = Pages::default();
        lock(&self.0).push(pages.clone());
        Ok(Box::new(Store(pages)))
    }
}

/// A column is made and encoded about this many rows at a time, so that its values are still in
/// the cache of the core when they are encoded.
const STEP: usize = 64 << 10;

/// The encoders of a column of a row group, one for each of its leaves.
type Encoders = Vec<(ArrowColumnWriter, Pages)>;

/// A file that is cut: each column of each row group is encoded by itself.
pub(super) struct Split {
    /// The rows of each row group.
    pub groups: Vec<Range<usize>>,
    /// The number of columns, a nested one counted once.
    pub columns: usize,
    /// Which leaves belong to each column.
    leaves: Vec<Range<usize>>,
    /// The rows of each column that are encoded at a time.
    steps: Vec<usize>,
    schema: Arc<Schema>,
    factory: ArrowRowGroupWriterFactory,
    stores: Arc<Stores>,
    /// The encoders of each row group. The `parquet` crate makes those of all columns at once, so
    /// the first worker that comes makes them.
    encoders: Vec<Mutex<Option<Vec<Option<Encoders>>>>>,
    encoders_made: Mutex<()>,
}

/// Row groups that end where a number of bytes is reached, pages that end where the content says
/// it, and encrypted files: the `parquet` crate does these only with a file as a whole. (The writer
/// of an encrypted file makes a random number for it that every page is bound to. The encoders of
/// a file that is cut come from another writer, so nobody could read it.)
fn only_whole(properties: &WriterProperties) -> bool {
    encrypted(properties)
        || properties.max_row_group_bytes().is_some()
        || properties.content_defined_chunking().is_some()
}

#[cfg(feature = "encryption")]
fn encrypted(properties: &WriterProperties) -> bool {
    properties.file_encryption_properties().is_some()
}

/// Another crate of the program can turn the `parquet` crate's feature `encryption` on without that
/// of this crate. The settings then have a field that has no name here: only their text shows it.
#[cfg(not(feature = "encryption"))]
fn encrypted(properties: &WriterProperties) -> bool {
    format!("{properties:?}").contains("file_encryption_properties: Some")
}

impl Split {
    /// How `file` is cut, or `None` when its settings do not allow it.
    pub fn new(file: &NewFile) -> Result<Option<Self>> {
        let wrong = Error::parquet(&file.path);
        let (schema, rows) = (file.rows.schema(), file.rows.len());
        // nothing is written here: only the `parquet` crate's plan of the columns is taken from it
        let probe =
            ArrowWriter::try_new_with_options(io::sink(), schema.clone(), file.options.clone());
        let parts = probe.and_then(ArrowWriter::into_serialized_writer);
        let (writer, factory) = parts.map_err(&wrong)?;
        let properties = writer.properties();
        if only_whole(properties) || rows == 0 {
            return Ok(None);
        }
        let most = properties.max_row_group_row_count().unwrap_or(rows).max(1);
        let groups = (0..rows).step_by(most);
        let groups: Vec<_> = groups.map(|at| at..rows.min(at + most)).collect();
        let descriptor = writer.schema_descr();
        let columns = schema.fields().len();
        let mut leaves = vec![0..0; columns];
        for leaf in 0..descriptor.num_columns() {
            let of = &mut leaves[descriptor.get_column_root_idx(leaf)];
            let first = if of.end == 0 { leaf } else { of.start };
            *of = first..leaf + 1;
        }
        // The `parquet` crate looks after each batch of rows whether a page is full, so steps of
        // whole batches give the same pages. A batch of a column that can have nulls and has none
        // is the most rows of a page. With nulls, and in a list, the batches follow the values.
        let step = |(column, leaves): (usize, &Range<usize>)| {
            let leaf = descriptor.column(leaves.start);
            let (levels, lists) = (leaf.max_def_level(), leaf.max_rep_level());
            let batch = match (leaves.len(), lists, levels) {
                (1, 0, 0) => properties.write_batch_size(),
                (1, 0, _) if !file.rows.has_nulls(column) => {
                    properties.column_data_page_row_count_limit(leaf.path())
                }
                _ => return usize::MAX,
            };
            batch.max(1).saturating_mul((STEP / batch.max(1)).max(1))
        };
        let steps = leaves.iter().enumerate().map(step).collect();
        let stores = Arc::new(Stores::default());
        Ok(Some(Self {
            encoders: groups.iter().map(|_| Mutex::new(None)).collect(),
            groups,
            columns,
            leaves,
            steps,
            schema,
            factory: factory.with_page_store_factory(stores.clone()),
            stores,
            encoders_made: Mutex::new(()),
        }))
    }

    fn encoders(&self, group: usize, column: usize) -> parquet::errors::Result<Encoders> {
        let mut all = lock(&self.encoders[group]);
        let all = match &mut *all {
            Some(all) => all,
            none => {
                // two row groups at once would mix their stores
                let _alone = lock(&self.encoders_made);
                let writers = self.factory.create_column_writers(group)?;
                let stores = std::mem::take(&mut *lock(&self.stores.0));
                let mut both = writers.into_iter().zip(stores);
                let columns = self.leaves.iter();
                let columns = columns.map(|l| Some(both.by_ref().take(l.len()).collect()));
                none.insert(columns.collect())
            }
        };
        Ok(all[column].take().unwrap_or_default())
    }

    /// Encode a column of a row group. Also returns the bytes of its pages, which wait on the
    /// heap for the core that writes.
    pub fn encode(
        &self,
        file: &NewFile,
        group: usize,
        column: usize,
    ) -> Result<(Vec<ArrowColumnChunk>, usize)> {
        let wrong = Error::parquet(&file.path);
        let mut encoders = self.encoders(group, column).map_err(&wrong)?;
        let mut rows = self.groups[group].clone();
        while !rows.is_empty() {
            let end = rows.end.min(rows.start.saturating_add(self.steps[column]));
            let array = file.rows.column(column, rows.start..end);
            let array = array.map_err(|e| wrong(e.into()))?;
            let leaves = compute_leaves(self.schema.field(column), &array).map_err(&wrong)?;
            for ((encoder, _), leaf) in encoders.iter_mut().zip(&leaves) {
                encoder.write(leaf).map_err(&wrong)?;
            }
            rows.start = end;
        }
        let mut chunks = Vec::with_capacity(encoders.len());
        let mut bytes = 0;
        for (encoder, pages) in encoders {
            chunks.push(encoder.close().map_err(&wrong)?);
            bytes += lock(&pages).iter().map(Bytes::len).sum::<usize>();
        }
        Ok((chunks, bytes))
    }
}

/// A whole file in memory: in a slot, and what found no room there after it.
#[derive(Default)]
pub(super) struct Encoded {
    pub slot: Option<PackedSlice>,
    pub rest: Vec<u8>,
}

/// Writes to a slot, and to the heap when there is none or it is full.
struct Fill<'a> {
    slot: Option<Filler<'a>>,
    used: usize,
    rest: Vec<u8>,
}

impl Write for Fill<'_> {
    fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
        let end = self.used + bytes.len();
        match &mut self.slot {
            Some(slot) if self.rest.is_empty() && end <= slot.remaining() => {
                slot.writable(end)[self.used..].copy_from_slice(bytes);
                self.used = end;
            }
            _ => self.rest.extend_from_slice(bytes),
        }
        Ok(bytes.len())
    }

    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

/// Encode all of `file` into `slot`; without a slot, onto the heap.
pub(super) fn whole(
    file: &NewFile,
    slot: Option<Filler<'_>>,
    slices: &mut Vec<PackedSlice>,
) -> Result<Encoded> {
    let wrong = Error::parquet(&file.path);
    let (schema, rows) = (file.rows.schema(), file.rows.len());
    let columns = (0..schema.fields().len()).map(|c| file.rows.column(c, 0..rows));
    let columns = columns.collect::<std::result::Result<Vec<_>, _>>();
    let batch = columns.and_then(|columns| RecordBatch::try_new(schema.clone(), columns));
    let batch = batch.map_err(|e| wrong(e.into()))?;
    let mut out = Fill {
        slot,
        used: 0,
        rest: Vec::new(),
    };
    (|| {
        let options = ArrowWriterOptions::clone(&file.options);
        let mut writer = ArrowWriter::try_new_with_options(&mut out, schema, options)?;
        writer.write(&batch)?;
        writer.close()
    })()
    .map_err(&wrong)?;
    let Fill { slot, used, rest } = out;
    let slot = slot.and_then(|mut slot| {
        slot.commit_slice(used, false, 0, 0, 0);
        slot.publish_into(slices);
        slices.pop()
    });
    Ok(Encoded { slot, rest })
}
