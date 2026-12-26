# Changelog

The newest version stands first. "BREAKS:" marks a change for which a program that uses the crate may have
to change.

## 0.10.2 (2026-12-26)

Repairs. No public item is new, renamed or gone, and right data is written with the same bytes as before.

An error now, where the crate gave wrong data, ended in a panic, or said nothing:

- an info file with a version that the crate does not know. One without a version is read as `gar/v1`, as
  before;
- a chunk size of 0 in an info file;
- offsets of an adjacency list that do not start at 0, or that fall;
- a value that a writer would change when it casts the column to the type of the property: a number that is
  rounded, a time that is cut. An example is a column of timestamps in microseconds or nanoseconds. A
  `timestamp` of GraphAr has milliseconds, so a value with digits below them is refused;
- an edge with a negative end, in a walk over the edges of a list (`EdgeReader::edges`);
- a vertex or edge type with two info files, when the graph is saved (`Graph::save`). Such a graph can still
  be opened.

What to do when a writer refuses a column that may be rounded: cast it before the write, or write with
`ValidateLevel::None`, which rounds a number, cuts a time, and leaves out what has no value in the type of the
property.

Repaired:

- a property of the type `time` can be written;
- `write_table_by` writes file by file when the engine of the caller is busy. It gave an error, and the count
  of the older table was gone;
- on a store, with a prefix as `./vertex/person/` in an info file, large tables went to a folder where no
  reader looks;
- the error of the last write of an ORC chunk is returned;
- `ChunkStore::write_chunk` without batches writes no empty object;
- with `ValidateLevel::None` an edge with a negative end is left out of the chunks, the counts and the offsets;
- the validator finds an offset chunk without a row, and a type with two info files;
- the error for a chunk that does not exist says how many there are, and the error for a wrong edge says which
  of its ends is wrong.

Faster: the files of a table with few chunks are read side by side.

## 0.10.1 (2026-12-26)

- New: `Location::durable`, a folder whose files are on the disk when a write returns.
- Faster: a list of 2^20 edges or more is sorted by all threads, and all threads add up the offsets of
  `read_csr`.

## 0.10.0 (2026-12-26)

- New: `for_each_batch` on both readers gives the rows to a closure on the thread that read them, for a sum or
  a count over a table that is not kept.
- BREAKS: feature `hdfs` is the store of `parquetrotaryengine`, on hdfs-native 0.16. A `ChunkStore` is made
  from a client of that version.

## 0.9.0 (2026-12-25)

- Whole tables of Parquet files are read and written on all cores by the crate `parquetrotaryengine`.
- New: `EdgeReader::select_all`, the edges of all vertex chunks with their properties in one call. Feature
  `engine`: the readers and writers take an engine of the caller.
- `EdgeReader::neighbors` keeps the dictionaries of the files (64 MiB at most) and decodes only the values it
  gives.
- BREAKS: Rust 1.98 at least.
- BREAKS: `read_csr` gives buffers of Arrow (`ScalarBuffer<i64>`, read as a slice) in the place of `Vec<i64>`,
  and the reads of tables give one batch for each Parquet file.
- BREAKS: `reader::DEFAULT_MAX_THREADS` (8) is gone. The threads are those of the crate `rotaryengine`: one for
  each core and four for the files, started once and shared by the clones of a `Location`. Little work is done
  by the caller alone.
- BREAKS: a list whose `vertex_count` is not there, or not what the reader has, is an error
  (`EdgeReader::new` says when it may be missing).
- BREAKS, on stores: who writes a whole table takes the `vertex_count` of an older one away first, and who
  writes in parts can (`EdgeWriter::begin`, `VertexWriter::begin`). That takes the right to delete (S3:
  `DeleteObject`); when the store refuses it, the write is an error and nothing is written. A whole table also
  takes away the files of an older one that it does not write over, for which the store is asked for its list
  of files once (S3: `ListBucket`).

## 0.8.0 (2026-12-19)

- The validator reads the count files and every chunk, in a folder or on a store.
- New: `stats`, numbers for a query planner: degrees, how many different values a property has, missing values.
- Far fewer requests to a store, and faster reads and writes.
- BREAKS: `ValidateOptions` has two new fields.

## 0.7.0 (2026-12-19)

- BREAKS: the integer graphs read in place (feature `mapped`) are the crate graphar-mapped, at
  https://git.gunnar.rs/nordisk/graphar-mapped. This crate is the GraphAr spec only.
- BREAKS: `chunk_size` is required in an info file, and labels that the info file does not name are left out
  when a vertex is written.
- New: `Graph` (a graph by its graph file), readers and writers on stores (`Location`), HDFS (feature `hdfs`),
  `WriterOptions`, label filters with and, or and not. [docs/cpp-parity.md](docs/cpp-parity.md) has the whole
  list.
- New: `metadata::to_yaml` is public. It writes an info file as the readers of every GraphAr library take it.

## 0.5.0, 0.5.1 and 0.6.0 (2026-12-03 to 2026-12-12)

- BREAKS, 0.5.0: arrow 60. The types of arrow are in the public API.
- Else only the integer graphs read in place changed, which are the crate graphar-mapped since 0.7.0.

There is no 0.4.0 on crates.io.

## 0.1.0 to 0.3.0 (2026-07-03 to 2026-10-14)

The first versions. Their changes are not listed here.
