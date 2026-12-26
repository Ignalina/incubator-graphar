//! Parquet files to decoded columns, and tables to Parquet files, on all cores.
//!
//! [`ParquetRotaryEngine`] is the engine: its threads, its slots and the buffers of its workers
//! live as long as it does. A program makes one and uses it for every read and write.
//!
//! ```text
//! plan (footers, hints) -> seats that read -> slots -> N workers -> its own range each
//! ```
//!
//! - The plan ([`Plan`]) has one entrance and the size of a file decides: at most [`SMALL`]
//!   bytes and it is one part, whole, for one worker; a larger one is cut at its row groups and
//!   columns, by its footer. Every part knows its place in the output before it is read.
//! - The slots are gatling's revolver (`ChunkRevolver::with_coalescing`, crate `rotaryengine`). A
//!   part lies whole in one slot, and its bytes reach the decoder without a copy.
//! - The threads are gatling's. A worker writes only its own range of the output, and keeps its
//!   buffers from part to part.
//! - What is known of a file before it is opened comes in by a [`FileCatalog`]. It is for the
//!   plan only: a [`FileHints`] that disagrees with the footer is an error.
//!
//! Columns are flat: numbers, booleans and byte arrays, with or without nulls. What a request
//! holds beside them is told by the plan ([`Error::Unsupported`]), before a part is read. The
//! tables are plain columns ([`Values`]), or Arrow record batches over the same memory
//! ([`ParquetRotaryEngine::read_batches`]).
//!
//! The other way ([`ParquetRotaryEngine::write`]), on the same threads:
//!
//! ```text
//! plan (rows) -> N workers encode -> slots -> the seats beside them write the files
//! ```
//!
//! A small file is encoded whole by one worker; of a larger one each column of each row group is a
//! part, when such a part is worth it. A worker waits for no slot and for no write. Whole files are
//! written by several seats at the same time. Every Arrow type that the `parquet` crate writes can
//! be written, nested ones too.
//!
//! The files are in a [`Folder`], in an object store (`Store`, with the feature `store`; `HdfsStore` for
//! HDFS, with the feature `hdfs`), or in any place that is a [`FileSource`] and a [`FileSink`].

#![forbid(unsafe_code)]

mod arrow_out;
#[cfg(test)]
mod arrow_tests;
#[cfg(test)]
mod back_tests;
mod buffer;
mod column;
mod decode;
mod encode;
mod error;
#[cfg(test)]
mod files_tests;
#[cfg(feature = "hdfs")]
mod hdfs;
mod hints;
mod plan;
#[cfg(test)]
mod positions_tests;
mod run;
mod sink;
mod source;
#[cfg(feature = "store")]
mod store;
#[cfg(all(test, feature = "store"))]
mod store_tests;
#[cfg(test)]
mod tests;
mod write;
#[cfg(test)]
mod write_tests;

pub use buffer::{Buffer, Pages};
pub use column::{Column, Output, Table, Values};
pub use error::{Error, Result};
#[cfg(feature = "hdfs")]
pub use hdfs::HdfsStore;
pub use hints::{FileCatalog, FileHints, Request};
pub use plan::{Plan, SMALL};
pub use run::{Options, ParquetRotaryEngine, Stats};
pub use sink::FileSink;
pub use source::{FileSource, Folder};
#[cfg(feature = "store")]
pub use store::{Store, StoreOptions};
pub use write::{NewFile, Picked, Rows, Written, width};

// What stands in the public API of other crates.
pub use arrow_array;
pub use arrow_schema;
pub use bytes::Bytes;
pub use gatling::gatling_map::Pool;
#[cfg(feature = "hdfs")]
pub use hdfs_native;
#[cfg(feature = "store")]
pub use object_store;
pub use parquet;

// The examples of the README are compiled with the tests.
#[cfg(doctest)]
#[doc = include_str!("../README.md")]
struct Readme;
