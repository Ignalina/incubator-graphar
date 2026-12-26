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

//! Chunk files and count files on the local disk, one file at a time. [`reader`](crate::reader) and
//! [`writer`](crate::writer) read and write whole graphs, also on stores.

pub mod csv;
pub mod json;
mod lookup;
#[cfg(feature = "orc")]
pub mod orc;
pub mod parquet;

use arrow_array::RecordBatch;
use arrow_schema::{DataType as ArrowDataType, Field, Schema};
use std::{
    fmt::Display,
    fs::File,
    io::Read,
    path::{Path, PathBuf},
    sync::Arc,
};

use crate::{error::Result, format::format_for, types::FileType};

pub fn read_chunk(path: impl AsRef<Path>, file_type: &FileType) -> Result<Vec<RecordBatch>> {
    format_for(file_type)?.read_chunk(path.as_ref(), None)
}

/// Read a chunk, giving a format without its own types (CSV, JSON) the column
/// types of `declared`, a property group's schema.
pub fn read_chunk_typed(
    path: impl AsRef<Path>,
    file_type: &FileType,
    declared: &Schema,
) -> Result<Vec<RecordBatch>> {
    format_for(file_type)?.read_chunk(path.as_ref(), Some(declared))
}

/// A whole chunk with only the named `columns`. Parquet decodes just those;
/// the other formats read the chunk and project it, so the result is the same
/// and only the cost differs.
pub fn read_chunk_columns(
    path: impl AsRef<Path>,
    file_type: &FileType,
    columns: &[&str],
) -> Result<Vec<RecordBatch>> {
    if let FileType::Parquet = file_type {
        return parquet::read_columns(path, columns);
    }
    project(read_chunk(path, file_type)?, columns)
}

/// `batches` with only the named `columns`, in that order.
pub(crate) fn project(batches: Vec<RecordBatch>, columns: &[&str]) -> Result<Vec<RecordBatch>> {
    batches
        .iter()
        .map(|b| {
            let schema = b.schema();
            let idx = columns
                .iter()
                .map(|c| {
                    schema
                        .index_of(c)
                        .map_err(|_| crate::error::GraphArError::PropertyNotFound((*c).to_string()))
                })
                .collect::<Result<Vec<_>>>()?;
            Ok(b.project(&idx)?)
        })
        .collect()
}

/// `batches` with the columns named in `declared` cast to the declared types.
#[cfg_attr(not(feature = "orc"), allow(dead_code))]
pub(crate) fn cast_all(
    batches: Vec<RecordBatch>,
    declared: Option<&Schema>,
) -> Result<Vec<RecordBatch>> {
    match declared {
        Some(d) => batches.iter().map(|b| cast_to_declared(b, d)).collect(),
        None => Ok(batches),
    }
}

/// `batch` with every column named in `declared` cast to the declared type.
#[cfg_attr(not(feature = "orc"), allow(dead_code))]
fn cast_to_declared(batch: &RecordBatch, declared: &Schema) -> Result<RecordBatch> {
    let schema = batch.schema();
    let mut fields = Vec::with_capacity(schema.fields().len());
    let mut columns = Vec::with_capacity(schema.fields().len());
    for (f, c) in schema.fields().iter().zip(batch.columns()) {
        match declared.field_with_name(f.name()) {
            Ok(d) if d.data_type() != f.data_type() => {
                columns.push(arrow::compute::cast(c, d.data_type())?);
                fields.push(f.as_ref().clone().with_data_type(d.data_type().clone()));
            }
            _ => {
                columns.push(c.clone());
                fields.push(f.as_ref().clone());
            }
        }
    }
    Ok(RecordBatch::try_new(
        Arc::new(Schema::new(fields)),
        columns,
    )?)
}

/// Read rows `[offset, offset + limit)` of a chunk, projected to `columns`
/// (all when `None`). Parquet gets the real pushdown ([`parquet::read_rows`]);
/// the other formats read the chunk and slice it, so the result is the same
/// and only the cost differs.
pub fn read_chunk_rows(
    path: impl AsRef<Path>,
    file_type: &FileType,
    offset: usize,
    limit: usize,
    columns: Option<&[&str]>,
) -> Result<Vec<RecordBatch>> {
    read_chunk_rows_cached(path, file_type, offset, limit, columns, None)
}

/// [`read_chunk_rows`] with an optional parquet [`parquet::MetadataCache`]
/// for repeated lookups into the same files.
pub fn read_chunk_rows_cached(
    path: impl AsRef<Path>,
    file_type: &FileType,
    offset: usize,
    limit: usize,
    columns: Option<&[&str]>,
    cache: Option<&parquet::MetadataCache>,
) -> Result<Vec<RecordBatch>> {
    if let FileType::Parquet = file_type {
        return match cache {
            Some(c) => c.read_rows(path, offset, limit, columns),
            None => parquet::read_rows(path, offset, limit, columns),
        };
    }
    slice_rows(read_chunk(path, file_type)?, offset, limit, columns)
}

/// Rows `[offset, offset + limit)` of `batches`, projected to `columns` (all when `None`).
pub(crate) fn slice_rows(
    batches: Vec<RecordBatch>,
    offset: usize,
    limit: usize,
    columns: Option<&[&str]>,
) -> Result<Vec<RecordBatch>> {
    let mut out = Vec::new();
    let (mut skip, mut want) = (offset, limit);
    for batch in batches {
        if want == 0 {
            break;
        }
        let n = batch.num_rows();
        if skip >= n {
            skip -= n;
            continue;
        }
        let take = (n - skip).min(want);
        let mut b = batch.slice(skip, take);
        if let Some(cols) = columns {
            let idx = cols
                .iter()
                .map(|c| {
                    b.schema()
                        .index_of(c)
                        .map_err(|_| crate::error::GraphArError::PropertyNotFound((*c).to_string()))
                })
                .collect::<Result<Vec<_>>>()?;
            b = b.project(&idx)?;
        }
        out.push(b);
        skip = 0;
        want -= take;
    }
    Ok(out)
}

/// `inferred` with the types of `declared` for the columns it names, and
/// int64 for the reserved `_graphAr*` index columns.
pub(crate) fn apply_declared_types(inferred: &Schema, declared: Option<&Schema>) -> Schema {
    use crate::general_params::{DST_INDEX_COL, OFFSET_COL, SRC_INDEX_COL, VERTEX_INDEX_COL};
    let fields: Vec<Field> = inferred
        .fields()
        .iter()
        .map(|f| {
            let name = f.name().as_str();
            if let Some(d) = declared.and_then(|d| d.field_with_name(name).ok()) {
                Field::new(name, d.data_type().clone(), true)
            } else if [VERTEX_INDEX_COL, SRC_INDEX_COL, DST_INDEX_COL, OFFSET_COL].contains(&name) {
                Field::new(name, ArrowDataType::Int64, true)
            } else {
                f.as_ref().clone()
            }
        })
        .collect();
    Schema::new(fields)
}

/// Write `batches` as the chunk file `path`, whose folder is made when it is not there. Without
/// batches no file is written.
pub fn write_chunk(
    path: impl AsRef<Path>,
    batches: &[RecordBatch],
    file_type: &FileType,
) -> Result<()> {
    if let Some(parent) = path.as_ref().parent() {
        std::fs::create_dir_all(parent)?;
    }
    format_for(file_type)?.write_chunk(path.as_ref(), batches)
}

/// Find a chunk file on disk. The `gar/v1` layout names chunks `chunk<N>`
/// with no extension. The name with the extension of the format
/// (`chunk<N>.parquet`) is tried second.
pub fn resolve_chunk(path: impl AsRef<Path>, file_type: &FileType) -> Option<PathBuf> {
    let path = path.as_ref();
    if path.is_file() {
        return Some(path.to_path_buf());
    }
    let mut legacy = path.as_os_str().to_owned();
    legacy.push(".");
    legacy.push(file_type.extension().as_str());
    let legacy = PathBuf::from(legacy);
    legacy.is_file().then_some(legacy)
}

/// Read a `vertex_count` / `edge_count<N>` file: one little-endian int64.
pub fn read_count(path: impl AsRef<Path>) -> Result<u64> {
    let path = path.as_ref();
    let mut file = File::open(path)?;
    // one read with room for a byte more than a count: 8 bytes are then all of the file
    let mut raw = [0; COUNT_BYTES + 1];
    let read = loop {
        match file.read(&mut raw) {
            Err(e) if e.kind() == std::io::ErrorKind::Interrupted => {}
            read => break read?,
        }
    };
    if read == COUNT_BYTES {
        return count_from(&raw[..read], path.display());
    }
    // no count file, or a read that ended early: all of it
    count_from(&std::fs::read(path)?, path.display())
}

/// The size of a count file.
const COUNT_BYTES: usize = size_of::<i64>();

/// The count in the bytes of a count file called `name`.
pub(crate) fn count_from(raw: &[u8], name: impl Display) -> Result<u64> {
    let bytes: [u8; COUNT_BYTES] = raw.try_into().map_err(|_| {
        crate::error::GraphArError::Other(format!(
            "{name}: a count file holds 8 bytes, found {}",
            raw.len()
        ))
    })?;
    let n = i64::from_le_bytes(bytes);
    u64::try_from(n)
        .map_err(|_| crate::error::GraphArError::Other(format!("{name}: negative count {n}")))
}

/// The bytes of a count file.
pub(crate) fn count_bytes(count: u64) -> Result<[u8; 8]> {
    let n = i64::try_from(count)
        .map_err(|_| crate::error::GraphArError::Other(format!("count {count} exceeds i64")))?;
    Ok(n.to_le_bytes())
}

/// Write a count file as one little-endian int64, creating parent dirs.
pub fn write_count(path: impl AsRef<Path>, count: u64) -> Result<()> {
    let path = path.as_ref();
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    std::fs::write(path, count_bytes(count)?)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::{read_count, write_count};

    #[test]
    fn a_count_file_is_8_bytes_or_an_error() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("a/edge_count0");
        for count in [0, 1, 10_000_000, i64::MAX as u64] {
            write_count(&path, count).unwrap();
            assert_eq!(read_count(&path).unwrap(), count);
        }
        assert!(write_count(&path, 1 << 63).is_err());
        for bytes in [0, 1, 7, 9, 10, 5000] {
            std::fs::write(&path, vec![0; bytes]).unwrap();
            let e = read_count(&path).unwrap_err().to_string();
            assert!(e.contains(&format!("8 bytes, found {bytes}")), "{e}");
            assert!(e.contains("edge_count0"), "{e}");
        }
        std::fs::write(&path, (-1i64).to_le_bytes()).unwrap();
        let e = read_count(&path).unwrap_err().to_string();
        assert!(e.contains("negative count -1"), "{e}");
        for absent in [dir.path().join("none"), dir.path().join("a")] {
            assert!(matches!(
                read_count(absent),
                Err(crate::GraphArError::Io(_))
            ));
        }
    }
}
