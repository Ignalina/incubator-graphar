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

//! A few values of one column of 64-bit integers of a Parquet file: the neighbours of a vertex.
//!
//! The Arrow reader reads, unpacks and copies the dictionary of a column again for every read of
//! a page that needs it: in the files of GraphAr C++ 1 MiB for a handful of values. Here a
//! dictionary is kept, and of a page only the values asked for are copied.

use std::{
    collections::HashMap,
    ops::Range,
    sync::{Arc, Mutex, PoisonError},
};

use arrow_schema::DataType as ArrowDataType;
use parquet::{
    arrow::arrow_reader::ArrowReaderMetadata,
    basic::{Encoding, Type},
    column::{
        page::{Page, PageMetadata, PageReader},
        reader::ColumnReaderImpl,
    },
    data_type::Int64Type,
    file::{
        metadata::ColumnChunkMetaData, page_index::offset_index::PageLocation,
        serialized_reader::SerializedPageReader,
    },
    schema::types::ColumnDescPtr,
};

use crate::{
    error::{GraphArError, Result},
    location::RandomAccess,
};

/// The dictionaries a reader keeps, in bytes: those of the files used last.
const KEPT: usize = 64 << 20;

/// A file by its footer, a row group and a column.
type Key = (usize, usize, usize);

struct Dictionary {
    /// The time of its last use.
    used: u64,
    /// Held, for its address is in the key.
    _footer: Arc<ArrowReaderMetadata>,
    values: Arc<[i64]>,
}

#[derive(Default)]
struct Kept {
    all: HashMap<Key, Dictionary>,
    bytes: usize,
    time: u64,
}

/// Dictionaries of columns of 64-bit integers, shared by the threads of a reader.
#[derive(Default)]
pub(super) struct Dictionaries(Mutex<Kept>);

impl Dictionaries {
    fn get(&self, key: Key) -> Option<Arc<[i64]>> {
        let mut kept = self.0.lock().unwrap_or_else(PoisonError::into_inner);
        kept.time += 1;
        let time = kept.time;
        let dictionary = kept.all.get_mut(&key)?;
        dictionary.used = time;
        Some(dictionary.values.clone())
    }

    fn put(&self, key: Key, footer: &Arc<ArrowReaderMetadata>, values: &Arc<[i64]>) {
        self.put_in(KEPT, key, footer, values);
    }

    fn put_in(&self, room: usize, key: Key, footer: &Arc<ArrowReaderMetadata>, new: &Arc<[i64]>) {
        let size = size_of_val::<[i64]>(new);
        let mut kept = self.0.lock().unwrap_or_else(PoisonError::into_inner);
        // another thread may have read it at the same time
        if size > room || kept.all.contains_key(&key) {
            return;
        }
        while kept.bytes + size > room {
            let oldest = kept.all.iter().min_by_key(|(_, one)| one.used);
            let Some(oldest) = oldest.map(|(key, _)| *key) else {
                break;
            };
            let gone = kept.all.remove(&oldest);
            kept.bytes -= gone.map_or(0, |one| size_of_val::<[i64]>(&one.values));
        }
        kept.time += 1;
        kept.bytes += size;
        let new = Dictionary {
            used: kept.time,
            _footer: footer.clone(),
            values: new.clone(),
        };
        kept.all.insert(key, new);
    }
}

/// The values of `column` in the rows `rows` of `file`, by the pages that hold them; fewer when
/// the file ends before. `None` when the column is not one of 64-bit integers without a null in
/// these pages, the file has no page index, or a page is not as it must be: the Arrow reader
/// reads such rows or tells what is wrong.
pub(super) fn numbers(
    file: &RandomAccess,
    footer: &Arc<ArrowReaderMetadata>,
    column: &str,
    rows: Range<usize>,
    kept: &Dictionaries,
) -> Result<Option<Vec<i64>>> {
    let (schema, columns) = (footer.schema(), footer.parquet_schema());
    let Ok(at) = schema.index_of(column) else {
        return Ok(None);
    };
    // a flat file has a column of Parquet for each field
    let flat = schema.fields().len() == columns.num_columns();
    if !flat || *schema.field(at).data_type() != ArrowDataType::Int64 {
        return Ok(None);
    }
    let about = columns.column(at);
    let nested = about.max_rep_level() > 0 || about.max_def_level() > 1;
    if nested || about.physical_type() != Type::INT64 {
        return Ok(None);
    }
    let (mut out, mut first) = (Vec::new(), 0);
    for (group, about) in footer.metadata().row_groups().iter().enumerate() {
        let count = usize::try_from(about.num_rows()).unwrap_or(0);
        let from = rows.start.max(first) - first;
        let to = rows.end.min(first + count).saturating_sub(first);
        first += count;
        if from >= to {
            continue;
        }
        let index = footer.metadata().page_index_for_row_group(group);
        let Some(pages) = index.page_locations(at).filter(|pages| !pages.is_empty()) else {
            return Ok(None);
        };
        let start = |i: usize| pages.get(i).map_or(count, |p| p.first_row_index as usize);
        let after = pages.partition_point(|p| p.first_row_index as usize <= from);
        let chunk = Chunk {
            file,
            footer,
            about: about.column(at),
            key: (Arc::as_ptr(footer) as usize, group, at),
            first_page: pages[0].offset,
            kept,
        };
        for (i, place) in pages.iter().enumerate().skip(after.saturating_sub(1)) {
            let page = start(i)..start(i + 1);
            if page.start >= to {
                break;
            }
            if page.end <= page.start || page.end <= from {
                return Ok(None);
            }
            let wanted = from.max(page.start) - page.start..to.min(page.end) - page.start;
            let bytes = chunk.page(place.offset, i64::from(place.compressed_page_size))?;
            if chunk.values(bytes, wanted, &mut out)?.is_none() {
                return Ok(None);
            }
        }
    }
    Ok(Some(out))
}

/// A column in a row group.
struct Chunk<'a> {
    file: &'a RandomAccess,
    footer: &'a Arc<ArrowReaderMetadata>,
    about: &'a ColumnChunkMetaData,
    key: Key,
    /// Where the first page with values starts: a dictionary stands before it.
    first_page: i64,
    kept: &'a Dictionaries,
}

impl Chunk<'_> {
    /// The page of `length` bytes at `offset`, by one read of these bytes.
    fn page(&self, offset: i64, length: i64) -> Result<Page> {
        let none = || GraphArError::Other(format!("no page at byte {offset}"));
        let about = ColumnChunkMetaData::builder(self.about.column_descr_ptr())
            .set_compression_codec(self.about.compression_codec())
            .set_data_page_offset(offset)
            .set_total_compressed_size(length)
            .build()?;
        let page = PageLocation {
            offset,
            compressed_page_size: i32::try_from(length).map_err(|_| none())?,
            first_row_index: 0,
        };
        let file = Arc::new(self.file.clone());
        let mut pages = SerializedPageReader::new(file, &about, 0, Some(vec![page]))?;
        pages.get_next_page()?.ok_or_else(none)
    }

    fn dictionary(&self) -> Result<Option<Arc<[i64]>>> {
        if let Some(values) = self.kept.get(self.key) {
            return Ok(Some(values));
        }
        let start = i64::try_from(self.about.byte_range().0).unwrap_or(i64::MAX);
        if start >= self.first_page {
            return Ok(None);
        }
        let Page::DictionaryPage {
            buf, num_values, ..
        } = self.page(start, self.first_page - start)?
        else {
            return Ok(None);
        };
        let Some(bytes) = buf.get(..num_values as usize * 8) else {
            return Ok(None);
        };
        let values: Arc<[i64]> = plain(bytes).collect();
        self.kept.put(self.key, self.footer, &values);
        Ok(Some(values))
    }

    /// Add the values `wanted` of `page` to `out`.
    fn values(&self, page: Page, wanted: Range<usize>, out: &mut Vec<i64>) -> Result<Option<()>> {
        let nullable = self.about.column_descr().max_def_level() > 0;
        let (levels, bytes, count, encoding) = match &page {
            Page::DataPage {
                buf,
                num_values,
                encoding,
                def_level_encoding,
                ..
            } => {
                let split = match (nullable, def_level_encoding) {
                    (false, _) => Some((&buf[..0], &buf[..])),
                    (true, Encoding::RLE) => levels_and_values(buf),
                    _ => None,
                };
                let Some((levels, bytes)) = split else {
                    return Ok(None);
                };
                (levels, bytes, *num_values, *encoding)
            }
            Page::DataPageV2 {
                buf,
                num_values,
                encoding,
                def_levels_byte_len,
                rep_levels_byte_len: 0,
                ..
            } => match buf.split_at_checked(*def_levels_byte_len as usize) {
                Some((levels, bytes)) => (levels, bytes, *num_values, *encoding),
                None => return Ok(None),
            },
            _ => return Ok(None),
        };
        let count = count as usize;
        if wanted.end > count || (nullable && !all_there(levels, count)) {
            return Ok(None);
        }
        match encoding {
            Encoding::PLAIN => {
                let bytes = bytes.get(wanted.start * 8..wanted.end * 8);
                Ok(bytes.map(|bytes| out.extend(plain(bytes))))
            }
            Encoding::RLE_DICTIONARY | Encoding::PLAIN_DICTIONARY => {
                let (Some(dictionary), Some((width, bytes))) =
                    (self.dictionary()?, bytes.split_first())
                else {
                    return Ok(None);
                };
                Ok(runs(bytes, u32::from(*width), wanted, |place, times| {
                    let value = *dictionary.get(place as usize)?;
                    out.extend(std::iter::repeat_n(value, times));
                    Some(())
                }))
            }
            _ => decode(self.about.column_descr_ptr(), nullable, page, wanted, out),
        }
    }
}

/// The definition levels of a page of version 1, and what is after them.
fn levels_and_values(page: &[u8]) -> Option<(&[u8], &[u8])> {
    let (length, rest) = page.split_first_chunk()?;
    rest.split_at_checked(u32::from_le_bytes(*length) as usize)
}

/// Whether none of `count` values is null.
fn all_there(levels: &[u8], count: usize) -> bool {
    runs(levels, 1, 0..count, |level, _| (level == 1).then_some(())).is_some()
}

fn plain(bytes: &[u8]) -> impl ExactSizeIterator<Item = i64> {
    let values = bytes.as_chunks().0.iter();
    values.map(|value| i64::from_le_bytes(*value))
}

/// Give `to` the numbers `wanted` of `bytes`, each with how often it comes: the encoding `RLE` of
/// Parquet, runs of one number and groups of 8 packed ones of `width` bits. `None` when they are
/// not there, or by the word of `to`.
fn runs(
    mut bytes: &[u8],
    width: u32,
    wanted: Range<usize>,
    mut to: impl FnMut(u64, usize) -> Option<()>,
) -> Option<()> {
    if width > 32 {
        return None;
    }
    let mut at = 0usize;
    while at < wanted.end {
        let head = var_int(&mut bytes)?;
        let count = usize::try_from(head >> 1).ok()?;
        if head & 1 == 0 {
            let (value, rest) = bytes.split_at_checked(width.div_ceil(8) as usize)?;
            bytes = rest;
            let end = at.checked_add(count)?;
            let times = wanted.end.min(end).saturating_sub(wanted.start.max(at));
            if times > 0 {
                to(packed(value, 0, width)?, times)?;
            }
            at = end;
        } else {
            // the last group may be cut off after its last number
            let length = count.checked_mul(width as usize)?.min(bytes.len());
            let (group, rest) = bytes.split_at(length);
            bytes = rest;
            let end = at.checked_add(count.checked_mul(8)?)?;
            for i in wanted.start.max(at)..wanted.end.min(end) {
                to(packed(group, i - at, width)?, 1)?;
            }
            at = end;
        }
    }
    Some(())
}

/// The number `i` of `width` bits in `bytes`.
fn packed(bytes: &[u8], i: usize, width: u32) -> Option<u64> {
    let bit = i.checked_mul(width as usize)?;
    let (rest, shift) = (bytes.get(bit / 8..)?, bit % 8);
    let here = rest.len().min(8);
    if shift + width as usize > here * 8 {
        return None;
    }
    let mut word = [0; 8];
    word[..here].copy_from_slice(&rest[..here]);
    Some((u64::from_le_bytes(word) >> shift) & ((1 << width) - 1))
}

fn var_int(bytes: &mut &[u8]) -> Option<u64> {
    let mut number = 0;
    for shift in (0..35).step_by(7) {
        let (byte, rest) = bytes.split_first()?;
        *bytes = rest;
        number |= u64::from(byte & 127) << shift;
        if *byte < 128 {
            return Some(number);
        }
    }
    None
}

/// The values `wanted` of a page in another encoding, by the decoder of the parquet crate.
fn decode(
    about: ColumnDescPtr,
    nullable: bool,
    page: Page,
    wanted: Range<usize>,
    out: &mut Vec<i64>,
) -> Result<Option<()>> {
    let mut reader = ColumnReaderImpl::<Int64Type>::new(about, Box::new(One(Some(page))));
    let skipped = reader.skip_records(wanted.start)?;
    let (mut levels, before) = (Vec::new(), out.len());
    while out.len() - before < wanted.len() {
        let left = wanted.len() - (out.len() - before);
        let levels = nullable.then_some(&mut levels);
        if reader.read_records(left, levels, None, out)?.1 == 0 {
            return Ok(None);
        }
    }
    Ok((skipped == wanted.start).then_some(()))
}

/// One page as all there are.
struct One(Option<Page>);

impl Iterator for One {
    type Item = parquet::errors::Result<Page>;

    fn next(&mut self) -> Option<Self::Item> {
        self.0.take().map(Ok)
    }
}

impl PageReader for One {
    fn get_next_page(&mut self) -> parquet::errors::Result<Option<Page>> {
        Ok(self.0.take())
    }

    fn peek_next_page(&mut self) -> parquet::errors::Result<Option<PageMetadata>> {
        Ok(self.0.as_ref().map(|page| PageMetadata {
            num_rows: Some(page.num_values() as usize),
            num_levels: Some(page.num_values() as usize),
            is_dict: false,
        }))
    }

    fn skip_next_page(&mut self) -> parquet::errors::Result<()> {
        self.0 = None;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use arrow_array::{Array, Int64Array, RecordBatch, StringArray};
    use arrow_schema::{Field, Schema};
    use parquet::{
        arrow::ArrowWriter,
        basic::{Compression, ZstdLevel},
        file::properties::{WriterProperties, WriterVersion},
    };

    use super::*;
    use crate::io::parquet::MetadataCache;

    /// Rows of a file: two row groups of 700 and 300.
    const ROWS: usize = 1000;

    fn write(file: &std::path::Path, how: WriterProperties, nullable: bool, null: Option<usize>) {
        let numbers = (0..ROWS).map(|i| match i {
            // a run, a few numbers in any order, and many
            0..250 => 7,
            250..600 => (i as i64 * 7919) % 13 - 6,
            _ => (i as i64).wrapping_mul(0x9E37_79B9_7F4A_7C15_u64 as i64),
        });
        let numbers = numbers
            .enumerate()
            .map(|(i, n)| (null != Some(i)).then_some(n));
        let numbers: Int64Array = numbers.collect();
        let texts = StringArray::from_iter_values((0..ROWS).map(|i| i.to_string()));
        let schema = Arc::new(Schema::new(vec![
            Field::new("text", ArrowDataType::Utf8, false),
            Field::new("n", ArrowDataType::Int64, nullable),
        ]));
        let rows = RecordBatch::try_new(schema.clone(), vec![Arc::new(texts), Arc::new(numbers)]);
        let to = std::fs::File::create(file).unwrap();
        let mut writer = ArrowWriter::try_new(to, schema, Some(how)).unwrap();
        writer.write(&rows.unwrap()).unwrap();
        writer.close().unwrap();
    }

    /// The numbers, and those of the Arrow reader.
    fn both(
        kept: &MetadataCache,
        path: &std::path::Path,
        from: usize,
        n: usize,
    ) -> [Option<Vec<i64>>; 2] {
        let file = RandomAccess::file(path).unwrap();
        let numbers = kept.read_numbers_from("f", &file, from, n, "n").unwrap();
        let rows = kept.read_rows_from("f".into(), file, from, n, Some(&["n"]));
        let mut want = Vec::new();
        for rows in rows.unwrap() {
            let rows = rows
                .column(0)
                .as_any()
                .downcast_ref::<Int64Array>()
                .unwrap()
                .clone();
            if rows.null_count() > 0 {
                return [numbers, None];
            }
            want.extend_from_slice(rows.values());
        }
        [numbers, Some(want)]
    }

    #[test]
    fn the_numbers_are_those_of_the_arrow_reader() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("f");
        let zstd = Compression::ZSTD(ZstdLevel::default());
        let encodings = [
            None,
            Some(Encoding::PLAIN),
            Some(Encoding::DELTA_BINARY_PACKED),
            Some(Encoding::BYTE_STREAM_SPLIT),
        ];
        let mut dictionaries = 0;
        for version in [WriterVersion::PARQUET_1_0, WriterVersion::PARQUET_2_0] {
            for (compression, encoding) in [zstd, Compression::UNCOMPRESSED]
                .iter()
                .flat_map(|c| encodings.map(|e| (*c, e)))
            {
                for (nullable, null) in [(false, None), (true, None), (true, Some(620))] {
                    let how = WriterProperties::builder()
                        .set_writer_version(version)
                        .set_compression(compression)
                        .set_max_row_group_row_count(Some(700))
                        .set_data_page_row_count_limit(100)
                        .set_write_batch_size(50)
                        // room for a part of the numbers: the pages after them have none
                        .set_dictionary_page_size_limit(600)
                        .set_dictionary_enabled(encoding.is_none());
                    let how = match encoding {
                        Some(encoding) => how.set_column_encoding("n".into(), encoding),
                        None => how,
                    };
                    write(&path, how.build(), nullable, null);
                    let kept = MetadataCache::new();
                    let case =
                        format!("{version:?} {compression:?} {encoding:?} {nullable} {null:?}");
                    for from in (0..ROWS + 40).step_by(23) {
                        for n in [0, 1, 7, 99, 100, 333, ROWS] {
                            let [got, want] = both(&kept, &path, from, n);
                            // a null in one of these pages is for the Arrow reader, wherever it is
                            let near = null.is_some_and(|i| from < i + 100 && from + n + 100 > i);
                            if got.is_some() || !near {
                                assert_eq!(got, want, "{case}: {n} rows from {from}");
                            }
                        }
                    }
                    dictionaries += kept.dictionaries().0.lock().unwrap().all.len();
                }
            }
        }
        // one for each row group of the files with a dictionary
        assert_eq!(dictionaries, 2 * 2 * 3 * 2);
    }

    /// Bytes that are not what they must be are no answer, and no panic.
    #[test]
    fn damaged_runs_are_told() {
        let got = |bytes: &[u8], width, wanted| {
            let mut all = Vec::new();
            let end = runs(bytes, width, wanted, |n, times| {
                all.extend(std::iter::repeat_n(n, times));
                Some(())
            });
            end.map(|()| all)
        };
        // the numbers 0 to 7 in 3 bits, as in the text of the format; then 5 times 4
        let bytes = [0b11, 0b1000_1000, 0b1100_0110, 0b1111_1010, 10, 4];
        assert_eq!(
            got(&bytes, 3, 0..13).unwrap(),
            [0, 1, 2, 3, 4, 5, 6, 7, 4, 4, 4, 4, 4]
        );
        assert_eq!(got(&bytes, 3, 6..10).unwrap(), [6, 7, 4, 4]);
        assert_eq!(got(&bytes, 3, 0..14), None);
        for length in 0..bytes.len() {
            assert_eq!(got(&bytes[..length], 3, 0..13), None, "{length}");
        }
        assert_eq!(got(&bytes, 33, 0..1), None);
        assert_eq!(got(&[255; 9], 32, 0..1), None);
        assert_eq!(got(&[0xFE, 0xFF, 0xFF, 0xFF, 0xFF, 0x7F], 0, 0..3), None);
        assert_eq!(got(&[6], 0, 0..3).unwrap(), [0, 0, 0]);
        let mut n = 1u64;
        for _ in 0..20_000 {
            let bytes = std::array::from_fn::<u8, 12, _>(|_| {
                n = n.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
                (n >> 56) as u8 >> (n >> 61)
            });
            got(&bytes, u32::from(bytes[0] % 34), 3..40);
        }
    }

    /// No more than fits is kept, and what is used last stays.
    #[test]
    fn the_oldest_dictionary_goes_first() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("f");
        write(&path, WriterProperties::default(), false, None);
        let file = std::fs::File::open(&path).unwrap();
        let footer = Arc::new(ArrowReaderMetadata::load(&file, Default::default()).unwrap());
        let all = Dictionaries::default();
        let ten: Arc<[i64]> = (0..10).collect();
        for column in 0..3 {
            all.put_in(240, (1, 0, column), &footer, &ten);
        }
        assert!(all.get((1, 0, 0)).is_some());
        all.put_in(240, (1, 0, 3), &footer, &ten);
        all.put_in(240, (1, 0, 3), &footer, &ten);
        all.put_in(79, (1, 0, 4), &footer, &ten);
        let there: Vec<_> = (0..5).map(|c| all.get((1, 0, c)).is_some()).collect();
        assert_eq!(there, [true, false, true, true, false]);
        assert_eq!(all.0.lock().unwrap().bytes, 240);
    }
}
