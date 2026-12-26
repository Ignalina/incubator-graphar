# parquetrotaryengine

Reads and writes Parquet tables on all cores.

- Read: many files to whole decoded columns. A few seats only read, the workers only decompress and
  decode, and each writes its own range of one output buffer a column, allocated before the run.
- Read file by file: each file goes to a closure on the worker that decoded it, and its memory is
  used for the next one. For a sum or a count over tables whose rows are not kept.
- Write: tables to many files, byte for byte those of the `parquet` crate's `ArrowWriter`.
- The size of a file decides how it is worked on. A file of at most 4 MB goes whole to one worker,
  many files side by side. A larger one is cut at its row groups and columns.
- One standing set of threads (crate `rotaryengine`) does all of it, and does other work of the
  program too (`ParquetRotaryEngine::pool`).
- What is known of a file before it is opened (its size, its rows, its deleted rows) comes in as
  `FileHints`. An Iceberg layer gives them from its manifests, and the rows of a position delete
  file or a deletion vector by `FileHints::skip_positions`.
- No `unsafe` in this crate.

Rust 1.98 or later.

## Read

```rust,no_run
use parquetrotaryengine::{FileHints, Folder, Options, ParquetRotaryEngine, Request};

fn main() -> parquetrotaryengine::Result<()> {
    let mut engine = ParquetRotaryEngine::new(Options::default());
    // what is not known of a file is read from its footer
    let files = vec![
        ("people/part0.parquet".to_string(), FileHints::default().rows(10_000)),
        ("people/part1.parquet".to_string(), FileHints::default()),
    ];
    let requests = [Request::new(&files, &["id", "age"])];
    // for each request the Arrow record batches of its files, in their order
    for batches in engine.read_batches(&Folder::new("/data"), &requests)? {
        for batch in batches {
            println!("{} rows: {:?}", batch.num_rows(), batch.column(0));
        }
    }
    Ok(())
}
```

- `Request::all(&files)` reads every column of the files, `.without(&["id"])` all but some.
- The batches of a request are slices of one memory for each column, which lives as long as one of
  them does. Numbers are not copied.
- `read` gives the same as plain columns (`Table`, `Values`), all rows of a request in one buffer a
  column. `Table::into_batches` and `Table::into_batch` make Arrow of it.
- `plan`, `output` and `run` are the three steps of `read`. A program that reads the same plan again
  gives the same output to `run`, which costs no new memory; `run` also returns its counts.
- Between two runs the engine keeps its threads, at most 256 MiB of read buffers, and at most
  256 MiB of the tables that were dropped, for the output of the next read (`Options::keep` sets
  both). A table that is held is never touched.

## Read file by file

```rust,no_run
use std::sync::atomic::{AtomicI64, Ordering::Relaxed};

use parquetrotaryengine::{
    Error, FileHints, Folder, Options, ParquetRotaryEngine, Request,
    arrow_array::{cast::AsArray, types::Int64Type},
};

fn main() -> parquetrotaryengine::Result<()> {
    let mut engine = ParquetRotaryEngine::new(Options::default());
    let files: Vec<_> =
        (0..100).map(|n| (format!("people/part{n}.parquet"), FileHints::default())).collect();
    let sum = AtomicI64::new(0);
    let ages = [Request::new(&files, &["age"])];
    engine.for_each_file(&Folder::new("/data"), &ages, |_, batches| {
        let ages = batches[0].column(0).as_primitive::<Int64Type>();
        sum.fetch_add(ages.values().iter().sum(), Relaxed);
        Ok::<_, Error>(())
    })?;
    println!("{sum:?}");
    Ok(())
}
```

The closure gets the number of a file and one batch for each request: the rows of the file with that
number, for tables whose columns lie in several files. It is called by all workers side by side, in any
order. There is no memory for all rows, so the tables can be larger than the memory. A few large files
would leave workers without work: these are read as whole tables first and given after that.

## When the engine does not take it

Two errors say that nothing was read or written, so that a program can go another way:
`Error::Busy`, when the threads of the engine are at other work, and `Error::Unsupported`, when the
files hold a column in a form that is not read here.

## Write

```rust,no_run
use std::sync::Arc;

use parquetrotaryengine::{
    Folder, NewFile, Options, ParquetRotaryEngine,
    arrow_array::{ArrayRef, Int64Array, RecordBatch},
    parquet::arrow::arrow_writer::ArrowWriterOptions,
};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut engine = ParquetRotaryEngine::new(Options::default());
    let ids: ArrayRef = Arc::new(Int64Array::from_iter_values(0..10_000));
    let rows = RecordBatch::try_from_iter([("id", ids)])?;
    let file = |path: &str| NewFile::new(path, &rows, ArrowWriterOptions::new());
    let written = engine.write(&Folder::new("/data"), &[file("a.parquet"), file("b.parquet")])?;
    println!("{} files", written.files);
    Ok(())
}
```

The rows of a file are a `RecordBatch`, rows picked from one (`Picked`), or anything that makes its
columns when a worker asks for them (the trait `Rows`).

## Features

None is on by default.

| Feature | What it brings |
|---|---|
| `encryption` | files with encryption keys, by the `parquet` crate's feature of the same name |
| `store` | files in a store (`Store`), with many requests at the same time; `object_store` and `tokio` |
| `hdfs` | `store`, and files on HDFS (`HdfsStore`) by the crate `hdfs-native`: Rust, no JVM |

Which stores there are is the choice of the program too: S3, GCS and Azure by the features of the
crate `object_store`, and any other that implements its trait `ObjectStore`. The waiting for a store is
done by the `tokio` runtime of the program.

`HdfsStore` closes a file as soon as the namenode has heard of its last block. `hdfs-native` alone sleeps
half a second there, for nearly every file.

The compression codecs are the choice of the program. This crate takes the `parquet` crate without
any, and a file whose codec is not there is an error. Turn on those you need:

```toml
parquetrotaryengine = "0.1"
parquet = { version = "60.2", default-features = false, features = ["arrow", "snap", "zstd"] }
```

## Memory

What an engine keeps between two runs is set by `Options::keep`, 256 MiB when nothing is said: so many
bytes of read buffers, and beside them so many bytes of dropped tables for the output of the next read.
It is a limit for each engine. A program that reads tables above that size again and again gains by a
larger one. The same reads with 4 GiB: 118.7 -> 95.4 ms, 87.7 -> 76.6, 54.4 -> 36.1 and 30.2 -> 24.5
(four tables, one process each).

The buffers of decompressed pages are not the engine's. The `parquet` crate makes one for each page,
from the allocator of the program. The allocator of glibc gives large blocks back to the kernel when they
are freed, so each page is paid for with page faults again. This crate does not change the allocator of a
program. The program can: with another allocator, or by telling glibc to keep them:

```sh
GLIBC_TUNABLES=glibc.malloc.mmap_threshold=33554432:glibc.malloc.trim_threshold=67108864 ./program
```

The time of reads, to that with glibc as it is (geometric mean of 7 tables, 6 workers; a new process, and
again in the same one):

| | i7-11850H | Ryzen 9 7900 |
|---|---|---|
| glibc with these two | 0.90, 0.90 | 0.87, 0.84 |
| `mimalloc` as the allocator of the program | not measured | 0.86, 0.87 |

glibc can then hold up to 64 MiB of freed memory for each thread.

## Where it is not the right tool

- One small file. There is nothing to do side by side, and the engine starts its threads first: a
  write of one tiny file took 2.2 times as long as with one thread and the `ArrowWriter`.
- Files that do not fit in memory, or rows wanted in their order one batch after the other: the output is
  whole columns, or whole files in any order (`for_each_file`).
- Nested columns, INT96 and fixed-size bytes (UUID, most decimals) are written but not read. Columns
  that are read are numbers, booleans and byte arrays, with or without nulls.
- Byte arrays in files that do not say how many bytes their values have (`SizeStatistics` in the
  footer): files of older writers do not.
- Arrow types beside the plain ones: no view, dictionary, decimal or duration arrays are made.
- No filter on values: a request says files, columns and rows to skip.

## Measured

Against a reader and a writer that take one file a thread (those of `graph-ar`), geometric mean over
all shapes of files, 6 cores of an AMD Ryzen 9 7900, 2026-12-25:

| | Shapes | Time, this engine / one file a thread | Slower by more than 5 % |
|---|---:|---:|---:|
| Read | 55 | 0.69 | 15 |
| Write | 28 | 0.73 | 4 |

The gain is in large files; the shapes where it is slower are small files, most of all one alone.
More than 8 cores are not measured. The design and its measurements are in
[`DESIGN.md`](DESIGN.md).

## Licence

MIT
