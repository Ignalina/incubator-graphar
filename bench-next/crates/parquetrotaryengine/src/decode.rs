//! What a worker does with a part: decompress and decode it into its places in the output.

use std::{
    slice::{from_mut, from_ref},
    sync::Arc,
};

use arrow_array::{Array, cast::AsArray};
use bytes::{Buf, Bytes, buf::Reader};
use parquet::{
    arrow::{
        ProjectionMask,
        arrow_reader::{
            ArrowReaderMetadata, ArrowReaderOptions, ParquetRecordBatchReaderBuilder, RowSelection,
        },
    },
    column::reader::{ColumnReaderImpl, get_column_reader, get_typed_column_reader},
    data_type::{BoolType, DataType, DoubleType, FloatType, Int32Type, Int64Type},
    errors::ParquetError,
    file::{
        metadata::{ParquetMetaData, ParquetMetaDataReader, RowGroupMetaData},
        reader::{ChunkReader, Length},
        serialized_reader::SerializedPageReader,
    },
};

use super::{
    Error, Result,
    column::{Loose, Marks, Place, Room},
    plan::{Cut, FilePlan, Part, Plan, agree, parsed},
};

/// Rows decoded at a time, between the decoder and the output: 64 KiB of the widest numbers.
const STEP: usize = 8 << 10;

/// The buffers of a worker, used again for every part.
#[derive(Default)]
pub(super) struct Kept {
    bools: Vec<bool>,
    ints: Vec<i32>,
    longs: Vec<i64>,
    floats: Vec<f32>,
    doubles: Vec<f64>,
    levels: Vec<i16>,
    /// What it wrote of byte arrays in tables with deleted rows.
    pub loose: Vec<Loose>,
    /// What this worker counted in the last run.
    pub counted: Counted,
}

/// What a worker counts while it decodes.
#[derive(Debug, Clone, Copy, Default)]
pub(super) struct Counted {
    /// The footers it parsed.
    pub footers: u64,
    /// The bytes the column chunks it decoded have in their files.
    pub needed: u64,
    /// The bytes it put into the output: values, the ends of byte arrays, and the marks of
    /// the rows without a value.
    pub decoded: u64,
    /// Those of them that lay in a buffer of the decoder first.
    pub copied: u64,
    /// Of the files that it gave alone: the pieces of memory it had to map anew, and the bytes of
    /// byte arrays it moved to close gaps.
    pub mapped: u64,
    pub moved: u64,
}

impl Counted {
    pub fn add(&mut self, other: &Self) {
        self.footers += other.footers;
        self.needed += other.needed;
        self.decoded += other.decoded;
        self.copied += other.copied;
        self.mapped += other.mapped;
        self.moved += other.moved;
    }
}

/// The bytes of a part, at their place in the file.
#[derive(Clone)]
struct Window {
    at: u64,
    bytes: Bytes,
}

impl Window {
    fn from(&self, start: u64) -> parquet::errors::Result<Bytes> {
        let from = start.checked_sub(self.at).map(usize::try_from);
        match from {
            Some(Ok(from)) if from <= self.bytes.len() => Ok(self.bytes.slice(from..)),
            _ => Err(ParquetError::EOF(format!(
                "byte {start} is not in the part"
            ))),
        }
    }
}

impl Length for Window {
    fn len(&self) -> u64 {
        self.at + self.bytes.len() as u64
    }
}

impl ChunkReader for Window {
    type T = Reader<Bytes>;

    fn get_read(&self, start: u64) -> parquet::errors::Result<Self::T> {
        Ok(self.from(start)?.reader())
    }

    fn get_bytes(&self, start: u64, length: usize) -> parquet::errors::Result<Bytes> {
        let rest = self.from(start)?;
        if length > rest.len() {
            let what = format!("{length} bytes at {start} are not in the part");
            return Err(ParquetError::EOF(what));
        }
        Ok(rest.slice(..length))
    }
}

/// A column of a row group.
struct Chunk<'a> {
    file: &'a FilePlan,
    window: &'a Arc<Window>,
    footer: &'a Arc<ParquetMetaData>,
    number: usize,
    group: &'a RowGroupMetaData,
    leaf: usize,
    skip: Option<RowSelection>,
    /// The table and the column in it, and the first row of the output it writes.
    table: usize,
    column: usize,
    row: usize,
    /// [`TablePlan::skips`](super::plan::TablePlan::skips).
    loose: bool,
}

/// Decode `part`, whose bytes are `bytes`, into `places`: one for each of its columns.
pub(super) fn part(
    plan: &Plan,
    part: &Part,
    bytes: Bytes,
    places: Vec<Place>,
    kept: &mut Kept,
) -> Result<()> {
    let table = &plan.tables[part.table];
    let file = &table.files[part.file];
    let at = part.bytes.start;
    let window = &Arc::new(Window { at, bytes });
    let (read, its);
    let (footer, leaves) = match &file.footer {
        Some(footer) => (footer, &file.leaves),
        None => {
            let parse = |reader: ParquetMetaDataReader| reader.parse_and_finish(&**window);
            let its_own = parsed(Some(&table.columns), &file.hints, parse, |read| Some(read));
            let its_own = its_own.map_err(Error::parquet(&file.path))?;
            agree(&file.path, &file.hints, &its_own)?;
            kept.counted.footers += 1;
            read = Arc::new(its_own);
            its = table.leaves(&file.path, &read)?;
            (&read, &its)
        }
    };
    let columns = part.columns(table.columns.len());
    for (c, mut place) in columns.zip(places) {
        let leaf = leaves.as_ref().map_or(table.columns[c].leaf, |its| its[c]);
        let mut skip = file.hints.skip_rows.clone();
        let mut row = part.rows.start;
        for (number, group) in footer.row_groups().iter().enumerate() {
            let rows = group.num_rows().max(0) as usize;
            let skip = skip.as_mut().map(|s| s.split_off(rows));
            let chunk = Chunk {
                file,
                window,
                footer,
                number,
                group,
                leaf,
                skip,
                table: part.table,
                column: c,
                row,
                loose: table.skips,
            };
            match part.cut {
                Cut::ColumnChunk { row_group, .. } | Cut::ColumnChunks { row_group, .. }
                    if row_group == number =>
                {
                    chunk.read(place, kept)?;
                    break;
                }
                Cut::ColumnChunk { .. } | Cut::ColumnChunks { .. } => {}
                Cut::WholeFile => {
                    let rows = chunk.skip.as_ref().map_or(rows, RowSelection::row_count);
                    let text = group.column(leaf).unencoded_byte_array_data_bytes();
                    // a row group without a row that is left has no room either
                    let text = text.filter(|_| rows > 0).map_or(0, |n| n.max(0) as usize);
                    let (here, rest) = place.split(rows, text)?;
                    row += rows;
                    chunk.read(here, kept)?;
                    place = rest;
                    if number + 1 == footer.num_row_groups() && place.rows() > 0 {
                        return Err(chunk.wrong("fewer rows than the footer says"));
                    }
                }
            }
        }
    }
    Ok(())
}

impl Chunk<'_> {
    fn wrong(&self, what: &str) -> Error {
        let column = self.group.column(self.leaf).column_path();
        Error::file(&self.file.path, format!("column `{column}`: {what}"))
    }

    fn read(&self, place: Place, kept: &mut Kept) -> Result<()> {
        let Kept {
            levels, counted, ..
        } = kept;
        let Place { values, marks } = place;
        let marks = marks.map(Marks::cleared);
        let chunk = self.group.column(self.leaf).compressed_size().max(0) as u64;
        counted.needed += chunk;
        let wide = |rows: usize, width: usize| (rows * width) as u64;
        // the values go from the decoder's buffer to the output; so do the byte arrays
        let moved = match &values {
            Room::Bool(out) => wide(out.len(), 1),
            Room::Int32(out) => wide(out.len(), 4),
            Room::Int64(out) => wide(out.len(), 8),
            Room::Float(out) => wide(out.len(), 4),
            Room::Double(out) => wide(out.len(), 8),
            // and the bytes of the values, when they are counted
            Room::Bytes { ends, .. } => wide(ends.len(), 8),
        };
        counted.decoded += moved;
        counted.copied += moved;
        let missing = match values {
            Room::Bool(out) => {
                self.numbers::<BoolType, _>(out, marks, (&mut kept.bools, levels), |out, values| {
                    for (out, value) in out.iter_mut().zip(values) {
                        *out = u8::from(*value);
                    }
                })
            }
            Room::Int32(out) => self.numbers::<Int32Type, _>(
                out,
                marks,
                (&mut kept.ints, levels),
                <[_]>::copy_from_slice,
            ),
            Room::Int64(out) => self.numbers::<Int64Type, _>(
                out,
                marks,
                (&mut kept.longs, levels),
                <[_]>::copy_from_slice,
            ),
            Room::Float(out) => self.numbers::<FloatType, _>(
                out,
                marks,
                (&mut kept.floats, levels),
                <[_]>::copy_from_slice,
            ),
            Room::Double(out) => self.numbers::<DoubleType, _>(
                out,
                marks,
                (&mut kept.doubles, levels),
                <[_]>::copy_from_slice,
            ),
            Room::Bytes { ends, start, data } => {
                let rows = self.row..self.row + ends.len();
                let read = self.texts((ends, start, data), marks);
                read.map(|(missing, used)| {
                    counted.decoded += used as u64;
                    counted.copied += used as u64;
                    if self.loose {
                        kept.loose.push(Loose {
                            table: self.table,
                            column: self.column,
                            rows,
                            start,
                            used,
                        });
                    }
                    missing
                })
            }
        }?;
        // one byte for each row without a value; the marks of the others are 0 as they are
        counted.decoded += missing as u64;
        Ok(())
    }

    /// The rows of the chunk that are read, [`STEP`] at a time: `put` gets the row of the first,
    /// how many they are, the values of those that have one, and the levels that say which do.
    fn walk<T: DataType>(
        &self,
        values: &mut Vec<T::T>,
        levels: &mut Vec<i16>,
        mut put: impl FnMut(usize, usize, &[T::T], &[i16]) -> Result<()>,
    ) -> Result<()> {
        let parquet = Error::parquet(&self.file.path);
        let column = self.group.column(self.leaf);
        let rows = self.group.num_rows().max(0) as usize;
        let pages = SerializedPageReader::new(self.window.clone(), column, rows, None);
        let pages = Box::new(pages.map_err(&parquet)?);
        let reader = get_column_reader(column.column_descr_ptr(), pages);
        let mut reader: ColumnReaderImpl<T> = get_typed_column_reader(reader);
        let all = [(false, rows)];
        let some = self.skip.iter().flat_map(|s| s.iter());
        let some = some.map(|s| (s.skip, s.row_count));
        let runs = all.into_iter().filter(|_| self.skip.is_none()).chain(some);
        let mut at = 0;
        for (skip, mut left) in runs {
            while left > 0 {
                let n = if skip {
                    reader.skip_records(left).map_err(&parquet)?
                } else {
                    values.clear();
                    levels.clear();
                    let step = left.min(STEP);
                    let read = reader.read_records(step, Some(levels), None, values);
                    let (n, ..) = read.map_err(&parquet)?;
                    put(at, n, values, levels)?;
                    at += n;
                    n
                };
                if n == 0 {
                    return Err(self.wrong("fewer rows than the footer says"));
                }
                left -= n;
            }
        }
        Ok(())
    }

    /// Numbers and booleans, written to the output by `put`: numbers as one copy of a slice, not one
    /// by one. Returns how many rows have no value.
    fn numbers<T: DataType, O: Copy + Default>(
        &self,
        out: &mut [O],
        mut marks: Option<Marks>,
        (values, levels): (&mut Vec<T::T>, &mut Vec<i16>),
        put: impl Fn(&mut [O], &[T::T]),
    ) -> Result<usize>
    where
        T::T: Copy,
    {
        let full = self.group.column(self.leaf).column_descr().max_def_level();
        let mut missing = 0;
        self.walk::<T>(values, levels, |at, rows, values, levels| {
            let out = &mut out[at..at + rows];
            if values.len() == rows {
                put(out, values);
                return Ok(());
            }
            missing += rows - values.len();
            let marks = marks.as_mut().ok_or_else(|| self.null())?;
            let marks = &mut marks.rows()[at..at + rows];
            let mut values = values.iter();
            for ((out, mark), level) in out.iter_mut().zip(marks).zip(levels) {
                let value = (*level == full).then(|| values.next()).flatten();
                *mark = u8::from(value.is_none());
                match value {
                    Some(value) => put(from_mut(out), from_ref(value)),
                    None => *out = O::default(),
                }
            }
            Ok(())
        })?;
        Ok(missing)
    }

    fn null(&self) -> Error {
        let column = self.group.column(self.leaf).column_path();
        let what = format!("a null in column `{column}`, which has none");
        Error::hint(&self.file.path, what)
    }

    /// Byte arrays by the `parquet` crate's Arrow reader: its public column reader makes an owned
    /// value of each, and 10 million names among 120 million values doubled the user time of a
    /// read.
    fn texts(
        &self,
        (ends, start, data): (&mut [i64], usize, &mut [u8]),
        mut marks: Option<Marks>,
    ) -> Result<(usize, usize)> {
        let parquet = Error::parquet(&self.file.path);
        // the types of the file, not those an Arrow writer noted beside them
        let options = ArrowReaderOptions::new().with_skip_arrow_metadata(true);
        let footer = ArrowReaderMetadata::try_new(self.footer.clone(), options);
        let window = Window::clone(self.window);
        let reader =
            ParquetRecordBatchReaderBuilder::new_with_metadata(window, footer.map_err(&parquet)?);
        let column = ProjectionMask::leaves(reader.parquet_schema(), [self.leaf]);
        let reader = reader
            .with_row_groups(vec![self.number])
            .with_projection(column)
            .with_batch_size(STEP);
        let reader = match &self.skip {
            Some(skip) => reader.with_row_selection(skip.clone()),
            None => reader,
        };
        let (mut at, mut used, mut missing) = (0, 0, 0);
        for batch in reader.build().map_err(&parquet)? {
            let batch = batch.map_err(|e| parquet(e.into()))?;
            let column = batch.column(0);
            let (offsets, bytes) = match column.data_type() {
                arrow_schema::DataType::Utf8 => {
                    let column = column.as_string::<i32>();
                    (column.value_offsets(), column.value_data())
                }
                arrow_schema::DataType::Binary => {
                    let column = column.as_binary::<i32>();
                    (column.value_offsets(), column.value_data())
                }
                other => return Err(self.wrong(&format!("{other} is not read here"))),
            };
            let rows = at..at + column.len();
            let (first, last) = (offsets[0], offsets[column.len()]);
            let bytes = &bytes[first as usize..last as usize];
            let (Some(ends), Some(to)) = (
                ends.get_mut(rows.clone()),
                data.get_mut(used..used + bytes.len()),
            ) else {
                return Err(self.wrong(LONGER));
            };
            to.copy_from_slice(bytes);
            let base = (start + used) as i64 - i64::from(first);
            for (end, offset) in ends.iter_mut().zip(&offsets[1..]) {
                *end = base + i64::from(*offset);
            }
            let nulls = column.nulls().filter(|nulls| nulls.null_count() > 0);
            if let Some(nulls) = nulls {
                missing += nulls.null_count();
                let marks = marks.as_mut().ok_or_else(|| self.null())?;
                for (mark, is) in marks.rows()[rows.clone()].iter_mut().zip(nulls) {
                    *mark = u8::from(!is);
                }
            }
            (at, used) = (rows.end, used + bytes.len());
        }
        // the footer says the bytes of all rows, also of those that are skipped
        let all = used == data.len() || (self.skip.is_some() && used < data.len());
        if at == ends.len() && all {
            Ok((missing, used))
        } else {
            Err(self.wrong(LONGER))
        }
    }
}

const LONGER: &str = "it does not have the rows and the bytes the footer says";
