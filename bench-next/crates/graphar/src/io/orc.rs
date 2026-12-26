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

use std::{fs::File, io::Write, path::Path, sync::Arc};

use arrow_array::RecordBatch;
use arrow_schema::Schema;
use orc_rust::{
    ArrowReaderBuilder, ArrowWriterBuilder, compression::CompressionType, reader::ChunkReader,
};

use crate::{
    error::Result,
    writer::options::{OrcCompression, OrcOptions},
};

pub fn read(path: impl AsRef<Path>) -> Result<Vec<RecordBatch>> {
    read_from(File::open(path)?)
}

/// The batches of an ORC file. Every column can hold a null, as ORC has it: orc-rust says so
/// only of the columns of a batch that do, and batches of one column must have one type.
pub(crate) fn read_from<R: ChunkReader>(file: R) -> Result<Vec<RecordBatch>> {
    let reader = ArrowReaderBuilder::try_new(file)?.build();
    let mut batches = Vec::new();
    for batch in reader {
        let batch = batch?;
        let schema = batch.schema();
        let fields = schema.fields().iter();
        let fields: Vec<_> = fields
            .map(|f| f.as_ref().clone().with_nullable(true))
            .collect();
        let columns = batch.columns().to_vec();
        batches.push(RecordBatch::try_new(
            Arc::new(Schema::new(fields)),
            columns,
        )?);
    }
    Ok(batches)
}

pub fn write(path: impl AsRef<Path>, batches: &[RecordBatch]) -> Result<()> {
    if batches.is_empty() {
        return Ok(());
    }
    write_to(File::create(path)?, batches, &OrcOptions::default())
}

/// Encode `batches` as ORC. orc-rust 0.9 writes strings directly (it has no dictionary
/// encoder); list columns are written as ORC LIST columns.
pub(crate) fn write_to<W: Write>(
    out: W,
    batches: &[RecordBatch],
    options: &OrcOptions,
) -> Result<()> {
    let compression = match options.compression {
        OrcCompression::None => None,
        OrcCompression::Zlib => Some(CompressionType::Zlib),
        OrcCompression::Snappy => Some(CompressionType::Snappy),
        OrcCompression::Lz4 => Some(CompressionType::Lz4),
        OrcCompression::Zstd => Some(CompressionType::Zstd),
    };
    let mut builder = ArrowWriterBuilder::new(out, batches[0].schema());
    if let Some(compression) = compression {
        builder = builder.with_compression(compression);
    }
    if let Some(size) = options.stripe_size {
        builder = builder.with_stripe_byte_size(size);
    }
    if let Some(rows) = options.batch_size {
        builder = builder.with_batch_size(rows);
    }
    let schema = batches[0].schema();
    let blooms = options.bloom_filters.iter().map(String::as_str);
    let blooms: Vec<&str> = blooms.filter(|c| schema.index_of(c).is_ok()).collect();
    if !blooms.is_empty() {
        builder = builder.with_bloom_filters(&blooms, options.bloom_filter_fpp.unwrap_or(0.05));
    }
    let mut writer = builder.try_build()?;
    for batch in batches {
        writer.write(batch)?;
    }
    writer.close()?;
    Ok(())
}
