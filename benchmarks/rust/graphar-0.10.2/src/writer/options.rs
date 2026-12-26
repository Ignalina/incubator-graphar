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

//! How the writers write: the settings of each format, and how much is checked.
//!
//! ```no_run
//! use graphar::{CsvOptions, ValidateLevel, VertexInfo, VertexWriter, WriterOptions};
//! use graphar::writer::options::parquet::{Compression, WriterProperties};
//!
//! # fn f(person: VertexInfo, table: &arrow_array::RecordBatch) -> graphar::Result<()> {
//! let snappy = WriterProperties::builder().set_compression(Compression::SNAPPY).build();
//! let options = WriterOptions::default()
//!     .with_parquet(snappy)
//!     .with_csv(CsvOptions { delimiter: b'|', ..Default::default() });
//! VertexWriter::new(person, "out/social")
//!     .with_options(options)
//!     .with_validate(ValidateLevel::Strong)
//!     .write_table(table)?;
//! # Ok(()) }
//! ```

pub use arrow_csv::QuoteStyle;

/// What the settings of a Parquet file are made of, from the `parquet` crate.
pub mod parquet {
    pub use parquet::{
        basic::{BrotliLevel, Compression, Encoding, GzipLevel, ZstdLevel},
        file::{
            metadata::SortingColumn,
            properties::{
                EnabledStatistics, WriterProperties, WriterPropertiesBuilder, WriterVersion,
            },
        },
        schema::types::ColumnPath,
    };

    /// What [`WriterPropertiesBuilder::with_file_encryption_properties`] takes.
    #[cfg(feature = "encryption")]
    pub use parquet::encryption::encrypt::FileEncryptionProperties;
}

/// The settings of each format. The default is what the writers do without them.
#[derive(Debug, Clone, Default)]
pub struct WriterOptions {
    pub csv: CsvOptions,
    pub parquet: ParquetOptions,
    pub orc: OrcOptions,
}

impl WriterOptions {
    pub fn with_csv(mut self, csv: CsvOptions) -> Self {
        self.csv = csv;
        self
    }

    /// Write Parquet with `parquet`: a `WriterProperties` or [`ParquetOptions`].
    pub fn with_parquet(mut self, parquet: impl Into<ParquetOptions>) -> Self {
        self.parquet = parquet.into();
        self
    }

    pub fn with_orc(mut self, orc: OrcOptions) -> Self {
        self.orc = orc;
        self
    }
}

/// How CSV is written. A reader of files that are not written with the default needs the
/// same ([`VertexReader::with_csv`](crate::VertexReader::with_csv)): the info files have no
/// place for it.
#[derive(Debug, Clone)]
pub struct CsvOptions {
    /// Write the column names as the first line.
    pub header: bool,
    pub delimiter: u8,
    /// The text of a missing value.
    pub null: String,
    pub quote_style: QuoteStyle,
    /// End a line with `\r\n`, not `\n`.
    pub crlf: bool,
}

impl Default for CsvOptions {
    fn default() -> Self {
        Self {
            header: true,
            delimiter: b',',
            null: String::new(),
            quote_style: QuoteStyle::Necessary,
            crlf: false,
        }
    }
}

/// How Parquet is written.
#[derive(Debug, Clone, Default)]
pub struct ParquetOptions {
    /// Compression, encodings, dictionary, sizes of pages and row groups, statistics, page
    /// index, sort order, format version, for all columns or one. Without it: ZSTD, and
    /// delta encoding for integers.
    pub properties: Option<parquet::WriterProperties>,
    /// Leave the Arrow schema out of the file.
    pub skip_arrow_schema: bool,
}

impl From<parquet::WriterProperties> for ParquetOptions {
    fn from(properties: parquet::WriterProperties) -> Self {
        Self {
            properties: Some(properties),
            skip_arrow_schema: false,
        }
    }
}

/// How ORC is written (feature `orc`).
#[derive(Debug, Clone, Default)]
pub struct OrcOptions {
    pub compression: OrcCompression,
    /// The size of a stripe in bytes, about 64 MiB without it.
    pub stripe_size: Option<usize>,
    /// The rows encoded at a time.
    pub batch_size: Option<usize>,
    /// The columns that get a Bloom filter in each file that has them. A reader that looks for
    /// one value can leave out a stripe that does not hold it.
    pub bloom_filters: Vec<String>,
    /// How often a Bloom filter may say a value is there when it is not, 0.05 without it.
    pub bloom_filter_fpp: Option<f64>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum OrcCompression {
    None,
    Zlib,
    Snappy,
    Lz4,
    #[default]
    Zstd,
}

/// How much a writer checks before it writes anything. At every level a label that the info file
/// does not name and a column of a table that is no property are left out.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Default)]
pub enum ValidateLevel {
    /// What does not fit is left out: an edge is dropped when its aligned end is no vertex of the
    /// list or an end is negative, a value of another type becomes a missing value, a property
    /// that is not declared is ignored. A number or a time of a column of another type is rounded
    /// or cut to one that its declared type has, and is a missing value when there is none.
    None,
    /// All that [`None`](Self::None) leaves out is an error. A column of another type is cast
    /// when every value survives it: a number that would be rounded or a time that would be cut is
    /// an error too. The time zone of a timestamp is dropped, its instant stays. A builder that has
    /// written cannot write again.
    #[default]
    Weak,
    /// Also an error: a column whose type is not the declared one, a value that stands twice
    /// in a `set`.
    Strong,
}
