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
    fs::File,
    io::{BufWriter, Cursor, Write},
    path::Path,
    sync::Arc,
};

use arrow_array::RecordBatch;
use arrow_csv::{ReaderBuilder, WriterBuilder, reader::Format};
use arrow_schema::{Field, Schema};
use bytes::Bytes;

use crate::{
    error::{GraphArError, Result},
    writer::options::CsvOptions,
};

pub fn read(path: impl AsRef<Path>) -> Result<Vec<RecordBatch>> {
    read_typed(path, None)
}

/// Read a CSV chunk. Column types are inferred from the first 100 rows, then
/// every column named in `declared` takes the declared type and the reserved
/// `_graphAr*` index columns are int64.
pub fn read_typed(path: impl AsRef<Path>, declared: Option<&Schema>) -> Result<Vec<RecordBatch>> {
    read_bytes(
        std::fs::read(path)?.into(),
        declared,
        &CsvOptions::default(),
    )
}

/// [`read_typed`] of the bytes of a file written with `options`. Without a header line the
/// columns are those of `declared`, in that order, after the index column if there is one.
pub(crate) fn read_bytes(
    bytes: Bytes,
    declared: Option<&Schema>,
    options: &CsvOptions,
) -> Result<Vec<RecordBatch>> {
    let mut format = Format::default()
        .with_header(options.header)
        .with_delimiter(options.delimiter);
    if !options.null.is_empty() {
        let null = regex::Regex::new(&format!("^{}$", regex::escape(&options.null)));
        let null = null.map_err(|e| GraphArError::Other(format!("the CSV null text: {e}")))?;
        format = format.with_null_regex(null);
    }
    let (mut inferred, _) = format.infer_schema(Cursor::new(&bytes), Some(100))?;
    if !options.header {
        let declared = declared.ok_or_else(|| {
            GraphArError::Other("a CSV file without a header needs a declared schema".into())
        })?;
        let mut names: Vec<&str> = declared
            .fields()
            .iter()
            .map(|f| f.name().as_str())
            .collect();
        if names.len() + 1 == inferred.fields().len() {
            names.insert(0, crate::general_params::VERTEX_INDEX_COL);
        }
        if names.len() != inferred.fields().len() && !bytes.is_empty() {
            let found = inferred.fields().len();
            let what = format!("a CSV file of {found} columns, {} declared", names.len());
            return Err(GraphArError::Other(what));
        }
        let fields = names.iter().zip(inferred.fields());
        inferred = Schema::new(
            fields
                .map(|(n, f)| Field::new(*n, f.data_type().clone(), true))
                .collect::<Vec<_>>(),
        );
    }
    let schema = super::apply_declared_types(&inferred, declared);
    let reader = ReaderBuilder::new(Arc::new(schema))
        .with_format(format)
        .build(Cursor::new(&bytes))?;
    reader.map(|b| Ok(b?)).collect()
}

pub fn write(path: impl AsRef<Path>, batches: &[RecordBatch]) -> Result<()> {
    if batches.is_empty() {
        return Ok(());
    }
    let file = BufWriter::new(File::create(path)?);
    write_to(file, batches, &CsvOptions::default())
}

/// Write `batches` as CSV into an arbitrary writer, then **flush it
/// explicitly** so a flush error (e.g. ENOSPC) surfaces here rather than being
/// silently swallowed when the buffer is dropped — mirroring `json::write`.
/// Without the explicit flush a partial/failed CSV write could be reported as
/// success. Generic over the writer so the flush-error path is unit-testable.
pub(crate) fn write_to<W: Write>(
    w: W,
    batches: &[RecordBatch],
    options: &CsvOptions,
) -> Result<()> {
    let mut builder = WriterBuilder::new()
        .with_header(options.header)
        .with_delimiter(options.delimiter)
        .with_null(options.null.clone())
        .with_quote_style(options.quote_style);
    if options.crlf {
        builder = builder.with_line_terminator(arrow_csv::writer::Terminator::CRLF);
    }
    let mut writer = builder.build(w);
    for batch in batches {
        writer.write(batch)?;
    }
    writer.into_inner().flush()?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use arrow_array::Int64Array;
    use arrow_schema::{DataType, Field, Schema};
    use std::io::{self, Write};

    /// A writer that accepts all bytes but always fails on `flush`, emulating a
    /// device that errors only when the buffer is drained (e.g. ENOSPC).
    struct FlushFails;
    impl Write for FlushFails {
        fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
            Ok(buf.len())
        }
        fn flush(&mut self) -> io::Result<()> {
            Err(io::Error::other("flush failed"))
        }
    }

    fn sample() -> Vec<RecordBatch> {
        let schema = Arc::new(Schema::new(vec![Field::new("id", DataType::Int64, false)]));
        vec![RecordBatch::try_new(schema, vec![Arc::new(Int64Array::from(vec![1, 2]))]).unwrap()]
    }

    #[test]
    fn flush_error_is_propagated_not_swallowed() {
        // FAIL-ON-BUG: the old code never flushed explicitly, so the drop-time
        // flush error was discarded and this returned Ok. PASS-ON-FIX: the
        // explicit `into_inner().flush()?` propagates the error.
        let res = write_to(FlushFails, &sample(), &CsvOptions::default());
        assert!(
            res.is_err(),
            "flush failure must propagate as an error, got {res:?}"
        );
    }

    #[test]
    fn successful_write_still_ok() {
        // A writer that succeeds on flush still returns Ok (no regression).
        let res = write_to(Vec::<u8>::new(), &sample(), &CsvOptions::default());
        assert!(res.is_ok());
    }
}
