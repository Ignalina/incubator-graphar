//! The tables as Arrow record batches, over the memory they were read into.

use std::{
    ops::Range,
    sync::{Arc, OnceLock},
};

use arrow_array::{
    Array, ArrayRef, ArrowPrimitiveType, BooleanArray, GenericBinaryArray, GenericStringArray,
    OffsetSizeTrait, PrimitiveArray, RecordBatch, RecordBatchOptions,
    types::{
        Date32Type, Float32Type, Float64Type, Int8Type, Int16Type, Int32Type, Int64Type,
        Time32MillisecondType, Time32SecondType, Time64MicrosecondType, Time64NanosecondType,
        TimestampMicrosecondType, TimestampMillisecondType, TimestampNanosecondType,
        TimestampSecondType, UInt8Type, UInt16Type, UInt32Type, UInt64Type,
    },
};
use arrow_buffer::{BooleanBuffer, NullBuffer, OffsetBuffer, ScalarBuffer};
use arrow_schema::{DataType, Field, Schema, SchemaRef, TimeUnit};
use bytemuck::Pod;
use bytes::Bytes;
use gatling::gatling_map::Pool;
use parquet::{
    arrow::{ProjectionMask, parquet_to_arrow_schema_by_columns},
    file::metadata::ParquetMetaData,
    schema::types::SchemaDescriptor,
};

use super::{
    Error, Result, Table,
    buffer::Buffer,
    column::{Column, Values},
    plan::{Kind, each},
};

/// The first file of a table: its Arrow schema is that of the table.
pub(super) struct Origin {
    path: String,
    pub footer: Arc<ParquetMetaData>,
    /// The numbers of the wanted columns in it, and the types of their values.
    columns: Vec<(usize, Kind)>,
    /// Made when somebody asks.
    schema: OnceLock<SchemaRef>,
}

impl std::fmt::Debug for Origin {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "Origin({})", self.path)
    }
}

/// The Arrow type that the `parquet` crate gives the column `leaf` without an Arrow schema in the
/// file.
pub(super) fn plain_type(columns: &SchemaDescriptor, leaf: usize) -> Option<DataType> {
    let mask = ProjectionMask::leaves(columns, [leaf]);
    let schema = parquet_to_arrow_schema_by_columns(columns, mask, None).ok()?;
    schema.fields().first().map(|f| f.data_type().clone())
}

/// Whether the ends of the values of this type are 32 bits.
pub(super) fn short_ends(data: &DataType) -> bool {
    matches!(data, DataType::Utf8 | DataType::Binary)
}

/// Whether an array of the type of `field` has room for values of `bytes` bytes.
pub(super) fn room(path: &str, field: &Field, bytes: usize) -> Result<()> {
    if !short_ends(field.data_type()) || i32::try_from(bytes).is_ok() {
        return Ok(());
    }
    let (name, data) = (field.name(), field.data_type());
    let what = format!("column `{name}`: {bytes} bytes are more than one {data} array holds");
    Err(Error::unsupported(path, what))
}

/// Whether an array of the type `data` can be made of values of this kind.
fn made(kind: Kind, data: &DataType) -> bool {
    use DataType::*;
    match kind {
        Kind::Bool => matches!(data, Boolean),
        Kind::Int32 => matches!(
            data,
            Int8 | Int16
                | Int32
                | UInt8
                | UInt16
                | UInt32
                | Date32
                | Time32(TimeUnit::Second | TimeUnit::Millisecond)
        ),
        Kind::Int64 => matches!(
            data,
            Int64 | UInt64 | Time64(TimeUnit::Microsecond | TimeUnit::Nanosecond) | Timestamp(..)
        ),
        Kind::Float => matches!(data, Float32),
        Kind::Double => matches!(data, Float64),
        Kind::Bytes => matches!(data, Utf8 | LargeUtf8 | Binary | LargeBinary),
    }
}

impl Origin {
    pub fn new(path: String, footer: Arc<ParquetMetaData>, columns: Vec<(usize, Kind)>) -> Self {
        Self {
            path,
            footer,
            columns,
            schema: OnceLock::new(),
        }
    }

    /// The wanted columns as Arrow has them, in the order of the request.
    pub fn schema(&self) -> Result<SchemaRef> {
        if let Some(schema) = self.schema.get() {
            return Ok(schema.clone());
        }
        let its = self.footer.file_metadata();
        let columns = its.schema_descr();
        // the fields come in the order of the file, each once
        let mut leaves: Vec<usize> = self.columns.iter().map(|(leaf, _)| *leaf).collect();
        leaves.sort_unstable();
        leaves.dedup();
        let mask = ProjectionMask::leaves(columns, leaves.iter().copied());
        let known = its.key_value_metadata();
        let all = parquet_to_arrow_schema_by_columns(columns, mask, known);
        let all = all.map_err(Error::parquet(&self.path))?;
        let mut fields = Vec::with_capacity(self.columns.len());
        for (leaf, kind) in &self.columns {
            let field = leaves.binary_search(leaf).ok();
            let field = field.and_then(|i| all.fields().get(i));
            let field = field.ok_or_else(|| Error::Run("a column without a field".into()))?;
            if !made(*kind, field.data_type()) {
                let (name, data) = (field.name(), field.data_type());
                let what = format!("column `{name}`: no {data} array is made here");
                return Err(Error::unsupported(&self.path, what));
            }
            fields.push(field.clone());
        }
        let schema = Arc::new(Schema::new(fields));
        Ok(self.schema.get_or_init(|| schema).clone())
    }
}

/// The same memory as a buffer of Arrow.
fn shared<T: Pod + Send>(buffer: Buffer<T>) -> arrow_buffer::Buffer {
    if buffer.is_empty() {
        // Arrow asks for the right alignment, which its own empty buffer has
        return arrow_buffer::Buffer::from_vec(Vec::<u64>::new());
    }
    Bytes::from(buffer).into()
}

/// The values of a column whose arrays are made.
enum Whole {
    Bool(Buffer<u8>),
    Numbers(Kind, arrow_buffer::Buffer),
    Bytes {
        offsets: Buffer<i64>,
        data: arrow_buffer::Buffer,
    },
}

/// A column, ready for the arrays of its files to be made side by side.
struct Source {
    marks: Option<Buffer<u8>>,
    whole: Whole,
}

impl Source {
    fn of(column: Column) -> Self {
        let (values, marks) = column.into_parts();
        let whole = match values {
            Values::Bool(v) => Whole::Bool(v),
            Values::Int32(v) => Whole::Numbers(Kind::Int32, shared(v)),
            Values::Int64(v) => Whole::Numbers(Kind::Int64, shared(v)),
            Values::Float(v) => Whole::Numbers(Kind::Float, shared(v)),
            Values::Double(v) => Whole::Numbers(Kind::Double, shared(v)),
            Values::Bytes { offsets, data } => Whole::Bytes {
                offsets,
                data: shared(data),
            },
        };
        Self { marks, whole }
    }

    /// Which of `rows` have a value, `None` when all have one.
    fn nulls(&self, rows: Range<usize>) -> Option<NullBuffer> {
        let marks = &self.marks.as_ref()?[rows];
        let is = BooleanBuffer::collect_bool(marks.len(), |i| marks[i] == 0);
        Some(NullBuffer::new(is)).filter(|nulls| nulls.null_count() > 0)
    }

    /// The array of `rows` with the type of `field`.
    fn array(&self, path: &str, rows: Range<usize>, field: &Field) -> Result<ArrayRef> {
        let nulls = self.nulls(rows.clone());
        let data = field.data_type();
        match &self.whole {
            Whole::Bool(values) => {
                let values = &values[rows];
                let bits = BooleanBuffer::collect_bool(values.len(), |i| values[i] != 0);
                Ok(Arc::new(BooleanArray::new(bits, nulls)))
            }
            Whole::Numbers(kind, values) => {
                let array = numbers(*kind, values, rows, nulls, data);
                array.ok_or_else(|| {
                    let what = format!("column `{}`: no {data} array is made here", field.name());
                    Error::unsupported(path, what)
                })
            }
            Whole::Bytes { offsets, data } => {
                let ends = &offsets[rows.start..=rows.end];
                let (from, to) = (ends[0] as usize, ends[ends.len() - 1] as usize);
                room(path, field, to - from)?;
                let values = data.slice_with_length(from, to - from);
                bytes(path, ends, values, nulls, field.data_type())
            }
        }
    }
}

/// An array over the same memory.
fn over<T: ArrowPrimitiveType>(
    values: &arrow_buffer::Buffer,
    rows: Range<usize>,
    nulls: Option<NullBuffer>,
) -> PrimitiveArray<T> {
    let values = ScalarBuffer::new(values.clone(), rows.start, rows.len());
    PrimitiveArray::new(values, nulls)
}

/// An array of integers of 8 or 16 bits: a copy, the file has them as 32 bits.
fn narrow<T: ArrowPrimitiveType>(
    values: &arrow_buffer::Buffer,
    rows: Range<usize>,
    nulls: Option<NullBuffer>,
    into: impl Fn(i32) -> T::Native,
) -> ArrayRef {
    let values = ScalarBuffer::<i32>::new(values.clone(), rows.start, rows.len());
    let values: Vec<T::Native> = values.iter().map(|v| into(*v)).collect();
    Arc::new(PrimitiveArray::<T>::new(values.into(), nulls))
}

fn numbers(
    kind: Kind,
    v: &arrow_buffer::Buffer,
    rows: Range<usize>,
    nulls: Option<NullBuffer>,
    data: &DataType,
) -> Option<ArrayRef> {
    use DataType::*;
    macro_rules! over {
        ($type:ty) => {
            Arc::new(over::<$type>(v, rows, nulls))
        };
        ($type:ty, $zone:expr) => {
            Arc::new(over::<$type>(v, rows, nulls).with_timezone_opt($zone.clone()))
        };
    }
    Some(match (kind, data) {
        (Kind::Int32, Int8) => narrow::<Int8Type>(v, rows, nulls, |v| v as i8),
        (Kind::Int32, Int16) => narrow::<Int16Type>(v, rows, nulls, |v| v as i16),
        (Kind::Int32, UInt8) => narrow::<UInt8Type>(v, rows, nulls, |v| v as u8),
        (Kind::Int32, UInt16) => narrow::<UInt16Type>(v, rows, nulls, |v| v as u16),
        (Kind::Int32, Int32) => over!(Int32Type),
        (Kind::Int32, UInt32) => over!(UInt32Type),
        (Kind::Int32, Date32) => over!(Date32Type),
        (Kind::Int32, Time32(TimeUnit::Second)) => over!(Time32SecondType),
        (Kind::Int32, Time32(TimeUnit::Millisecond)) => over!(Time32MillisecondType),
        (Kind::Int64, Int64) => over!(Int64Type),
        (Kind::Int64, UInt64) => over!(UInt64Type),
        (Kind::Int64, Time64(TimeUnit::Microsecond)) => over!(Time64MicrosecondType),
        (Kind::Int64, Time64(TimeUnit::Nanosecond)) => over!(Time64NanosecondType),
        (Kind::Int64, Timestamp(TimeUnit::Second, zone)) => over!(TimestampSecondType, zone),
        (Kind::Int64, Timestamp(TimeUnit::Millisecond, zone)) => {
            over!(TimestampMillisecondType, zone)
        }
        (Kind::Int64, Timestamp(TimeUnit::Microsecond, zone)) => {
            over!(TimestampMicrosecondType, zone)
        }
        (Kind::Int64, Timestamp(TimeUnit::Nanosecond, zone)) => {
            over!(TimestampNanosecondType, zone)
        }
        (Kind::Float, Float32) => over!(Float32Type),
        (Kind::Double, Float64) => over!(Float64Type),
        _ => return None,
    })
}

/// The ends counted from the first of them. That the last one fits is checked by [`room`].
fn offsets<O: OffsetSizeTrait>(ends: &[i64]) -> OffsetBuffer<O> {
    let from = ends[0];
    let ends = ends.iter().map(|end| O::usize_as((end - from) as usize));
    OffsetBuffer::new(ends.collect())
}

fn bytes(
    path: &str,
    ends: &[i64],
    values: arrow_buffer::Buffer,
    nulls: Option<NullBuffer>,
    data: &DataType,
) -> Result<ArrayRef> {
    let array: std::result::Result<ArrayRef, _> = match data {
        DataType::Utf8 => GenericStringArray::<i32>::try_new(offsets(ends), values, nulls)
            .map(|a| Arc::new(a) as _),
        DataType::LargeUtf8 => GenericStringArray::<i64>::try_new(offsets(ends), values, nulls)
            .map(|a| Arc::new(a) as _),
        DataType::Binary => GenericBinaryArray::<i32>::try_new(offsets(ends), values, nulls)
            .map(|a| Arc::new(a) as _),
        _ => GenericBinaryArray::<i64>::try_new(offsets(ends), values, nulls)
            .map(|a| Arc::new(a) as _),
    };
    array.map_err(|e| Error::parquet(path)(e.into()))
}

impl Table {
    /// The rows of each file as a batch of its own, in the order of the files. A file without rows
    /// gives a batch without rows.
    ///
    /// Numbers are not copied: the batches are slices of the memory the table was read into, which
    /// lives until the last of them is dropped. What is made anew are booleans and the marks of
    /// rows without a value (one bit a row), integers of 8 and 16 bits, and the offsets of byte
    /// arrays; the work is done on `pool`, a file and column at a time.
    ///
    /// The schema is that of [`Plan::arrow_schema`](crate::Plan::arrow_schema). One thing can
    /// differ: a column that the first file says has no nulls can have some in another file, and is
    /// then nullable.
    ///
    /// # Errors
    /// [`Error::Unsupported`] when a column has an Arrow type that is not made here, or a file has
    /// more than 2 GiB of values in a `Utf8` or `Binary` column.
    pub fn into_batches(self, pool: &Pool) -> Result<Vec<RecordBatch>> {
        let files = self.files.clone();
        self.batches(files, Some(pool))
    }

    /// All rows as one batch, made as [`into_batches`](Self::into_batches) makes them.
    ///
    /// # Errors
    /// Those of [`into_batches`](Self::into_batches), with the 2 GiB counted over all files.
    pub fn into_batch(self, pool: &Pool) -> Result<RecordBatch> {
        self.one_batch(Some(pool))
    }

    /// All rows as one batch, made on `pool`, or by the calling thread alone.
    pub(super) fn one_batch(self, pool: Option<&Pool>) -> Result<RecordBatch> {
        let rows = 0..self.rows;
        let mut one = self.batches(vec![rows], pool)?;
        one.pop().ok_or_else(|| Error::Run("no batch".into()))
    }

    fn batches(self, batches: Vec<Range<usize>>, pool: Option<&Pool>) -> Result<Vec<RecordBatch>> {
        let path = &self.origin.path;
        let schema = self.origin.schema()?;
        let columns: Vec<Source> = self.columns.into_iter().map(Source::of).collect();
        let width = columns.len();
        let arrays = each(pool, batches.len() * width, |i| {
            let (rows, c) = (batches[i / width].clone(), i % width);
            columns[c].array(path, rows, schema.field(c))
        })?;
        let mut arrays = arrays
            .into_iter()
            .collect::<Result<Vec<ArrayRef>>>()?
            .into_iter();
        let mut its: Vec<Vec<ArrayRef>> = batches
            .iter()
            .map(|_| arrays.by_ref().take(width).collect())
            .collect();
        // nullable where a file has a null and the first file said it has none
        let missing = |c: usize| its.iter().any(|arrays| arrays[c].null_count() > 0);
        let fields = schema.fields().iter().enumerate();
        let wrong = |(c, field): (usize, &Arc<Field>)| !field.is_nullable() && missing(c);
        let schema = if fields.clone().any(wrong) {
            let fields = fields.map(|(c, field)| match wrong((c, field)) {
                true => Arc::new(field.as_ref().clone().with_nullable(true)),
                false => field.clone(),
            });
            Arc::new(Schema::new(fields.collect::<Vec<_>>()))
        } else {
            schema
        };
        let all = batches.iter().zip(its.drain(..)).map(|(rows, arrays)| {
            let options = RecordBatchOptions::new().with_row_count(Some(rows.len()));
            RecordBatch::try_new_with_options(schema.clone(), arrays, &options)
                .map_err(|e| Error::parquet(path)(e.into()))
        });
        all.collect()
    }
}
