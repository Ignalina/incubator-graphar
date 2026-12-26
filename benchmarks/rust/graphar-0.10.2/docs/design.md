# Design

A graph is a directory of chunks: column-oriented files of a fixed row count,
described by YAML info files. This crate reads and writes those chunks as Arrow
`RecordBatch`es.

## Modules

| module | role |
|---|---|
| `metadata` | `GraphInfo`, `VertexInfo`, `EdgeInfo`, `PropertyGroup`, `Property`, `AdjListInfo`; serde models of the info files and the path rules of the layout |
| `types` | `DataType`, `FileType`, `AdjListType`, `Cardinality` |
| `error` | `GraphArError`, `Result` |
| `general_params` | the reserved names: `_graphArVertexIndex`, `_graphArSrcIndex`, `_graphArDstIndex`, `_graphArOffset`, `:LABEL`, `labels`, `vertex_count`, `edge_count<N>` |
| `format` | `PayloadFormat`: the trait a chunk format implements, the spec's four formats, `format_for`, `register_format` |
| `graph` | `Graph`: a graph opened by its graph file, its types by name, their readers, writers and builders |
| `io` | `read_chunk` / `write_chunk` per `FileType`, `resolve_chunk`, `read_count` / `write_count` |
| `writer` | `VerticesBuilder`, `EdgesBuilder` (row builders), `VertexWriter`, `EdgeWriter` (Arrow tables, whole or in parts), `WriterOptions`, `ValidateLevel` |
| `reader` | `VertexReader`, `EdgeReader`, on a folder or a store |
| `filter` | `Expr`, `property`, `label`: which rows a reader keeps |
| `collection` | `VerticesCollection`, `EdgesCollection`: one vertex or edge at a time |
| `stats` | degrees, and how many different values a property has |
| `location` | `Location`: a folder or a `ChunkStore`, what the readers read and the writers write |
| `merge` | row-aligned join of property groups |
| `storage` | `ChunkStore` over `object_store`, with `RetryOptions` and `MultipartOptions` |
| `validate` | structural validation of a graph directory |
| `cores` (private) | the threads of a `Location` |
| `engine` (private) | which tables go to the crate `parquetrotaryengine` |

## Rules the code keeps

| rule | where |
|---|---|
| Every chunk round-trips the same Arrow schema in every format | `io::read_chunk`, `io::write_chunk` |
| The vertex index is the absolute 0-based row number; edges reference endpoints by it | `writer::vertex_writer::with_vertex_index`, `Edge::new(src, dst)` |
| Chunk files are `chunk<N>` without extension; `chunk<N>.<ext>` (written by older versions) is still read | `VertexInfo::chunk_path`, `EdgeInfo::*_path`, `io::resolve_chunk` |
| What an info file leaves out gets what GraphAr C++ gives it: `<type>/` and `<src>_<edge>_<dst>/` for a prefix, `<list>/` for an adjacency list's, `graph` for a graph's name. A chunk size that is missing or 0 is an error | `VertexInfo`, `EdgeInfo`, `GraphInfo` (`Deserialize`), `EdgeInfo::adj_list_dir` |
| An info file with a version this crate does not know is an error, as in C++. One without a version is read as `gar/v1` | `VertexInfo`, `EdgeInfo`, `GraphInfo` (`Deserialize`), `InfoVersion` |
| Nothing is lost in silence. These are errors, unless `ValidateLevel::None` is asked for: an edge whose aligned end is no vertex of the list, an edge with a negative end, a value that the property cannot hold, and a value that the cast of its column to the type of the property would change | `writer::row`, `writer::lost`, `EdgeWriter` |
| A label the vertex type does not declare is left out when written, as in C++ | `writer::vertex_writer` |
| Count files are one little-endian int64 | `io::read_count`, `io::write_count` |
| Ordered adjacency lists are sorted by the aligned endpoint, then the other endpoint; offsets are per vertex chunk and relative to its part, one entry more than the chunk has vertices. The last chunk is written without padding, and read with padding too | `writer::write_edge_table`, `EdgeReader` |
| Parts may be missing (a vertex chunk with no edges has no `part<N>` directory); the chunks of a part are numbered without a gap | `validate` |
| Storage is `object_store`-generic: one API for local, S3, GCS and Azure | `storage::ChunkStore` |

## Chunk formats

`PayloadFormat` turns Arrow batches into a chunk and back: `name` (the
`file_type` value), `extension`, `read_bytes` and `write_bytes`, with
`read_chunk` and `write_chunk` for files defaulting to those two. The spec's
formats are built in. Any other `file_type` value parses as
`FileType::Extension(name)` and resolves through a format registered with
`register_format`; a crate outside this one provides it, and an unregistered
name is an error on read and in `validate`.

```
file_type: <name> ──▶ FileType ──▶ format_for ──▶ built-in, or the registry
                                                     │ Arc<dyn PayloadFormat>
                         every reader and writer ◀───┘ one lookup per chunk
```

A chunk costs one lookup, O(1), plus one virtual call, against decoding the
whole chunk, so the trait adds nothing measurable to a read. Row-window reads
stay Parquet-only pushdown; other formats read the chunk and slice it.

## Write path

`write_vertex_table(info, location, table)` takes one column per property, casts a
column when its type differs from the declared one, slices the table into
`chunk_size` rows, and writes each property group's columns with the vertex
index column, then `vertex_count`. `VerticesBuilder` does the same from rows.

`write_edge_table(info, location, adj_type, edges, vertex_count)` takes
`_graphArSrcIndex`, `_graphArDstIndex` and the property columns. It puts the edges
in the order of the list: by the aligned end, in an ordered list then by the
other end, and edges with the same ends as they stand in the table.

All threads look at the edges first: whether an end is wrong, and whether the
table stands in the order of the list already. Such a table is written in slices,
with no sort. A list of fewer than 1048576 edges is sorted as a permutation of its
rows (a counting sort), and each file picks its rows with Arrow `take`; so is a list with
vertex numbers too large for the other way. A larger one is sorted in two steps on all threads:
the edges are moved to ranges of vertices of about 65536 edges, which fit the cache
of a core, and each range is put in order by one thread. An edge takes its other
end with it, and its property when it has one property of 4 or 8 bytes (a number,
a date or a timestamp) without nulls. With other properties it takes its row, and
only those columns are picked with `take`.

Then come, for each vertex chunk, the adjacency list chunks of `chunk_size` edges, the
property group chunks, the offset chunk (ordered lists) and `edge_count<N>`; then
`vertex_count`. Each file takes its own piece of the list when it is written.
`EdgesBuilder` builds the same table from rows and calls it. Measurements are in
[docs/perf.md](https://git.gunnar.rs/nordisk/graph-ar/tree/docs/perf.md).

## Threads

A `Location` has one set of threads (`Cores`, crate `rotaryengine`), shared by its clones. A reader or
writer has no threads of its own. Each call says how much work it has: only as many threads work as
have enough to do, and little work is done by the caller. To start all of them takes longer than to
read a small graph, so the first small calls start the few they need and end them. The set is started
by a call for the engine, or when such calls have started as many threads as it has.

Whole tables of Parquet files go to the engine, the crate `parquetrotaryengine`, on these threads.
A few of them read and write the files, the others decode and encode; no one of these waits for a
file. A small file is one piece of work, a large one is cut at its row groups and columns. Which
calls the engine gets is said in one file, `src/engine.rs`: tables in Parquet with columns it knows (no
lists), when more than one thread is allowed and the engine is free. In a folder they have more than 4 MiB
and the computer more than one core; on a store they have more than one file, or one of more than 4 MiB.
On a store it asks for all files at the same time, however few cores
there are. All other work goes file by file, with the same rows and the same bytes.

## Read path

`VertexReader::open(info, location)` takes the vertex count from `vertex_count`.
`read_property_group` reads a group's chunks; `read_merged` joins all groups
and keeps one vertex index column.

`EdgeReader::open(info, location, adj_type)` takes the vertex counts from the
adjacency lists' `vertex_count` files. `read_csr(adj_type)` returns global CSR
`offsets` and `indices`: from the offset chunks for ordered lists, by a
counting sort for unordered lists. These arrays go straight into a CSR graph
structure such as a GraphBLAS matrix.

`select(columns, filter)` on both readers (for edges one vertex chunk, with
`select_all` every one) reads the filter's columns first, and
of the others only the rows it keeps. In Parquet the pages with no such row are
skipped, and a chunk is not read at all when the least and greatest values in
its footer rule every row out. A missing value gives no answer, so the row is
not kept, and numbers of different types are compared without rounding.

`VertexReader::vertices` and `EdgeReader::edges` walk over one vertex or edge
at a time and read one chunk at a time. A chunk that cannot be read whole is an
error, and the walk ends there.

Vertex labels are in `labels/chunk<N>`: Parquet with one boolean column per
label the vertex type declares, one row per vertex and no index column, as
GraphAr C++ writes them.

## Gaps

Against GraphAr C++, function by function: [cpp-parity.md](cpp-parity.md).

| gap | state |
|---|---|
| `list<T>` in CSV | CSV has no list form, so writing one is an error. Parquet, JSON and ORC write them (ORC only with the orc-rust of this repository, see Cargo.toml) |
| `cardinality: list` and `set` in CSV | an error, as in GraphAr C++ |
| A value that stands twice in a `set` | an error for a writer with `ValidateLevel::Strong`. The readers and the validator do not check it |
| Filters in CSV, JSON and ORC | a filter reads the whole chunk and then drops rows; only Parquet skips pages |
| Edge `vertex_count` of the non-aligned side | read only when an adjacency list aligned by that side exists |
| `time` values in the row builders | `time` is not a GraphAr C++ type; the row builders return an error. A `time` column of a table is written and read |
| ORC strings | orc-rust 0.9 writes them directly, without dictionary encoding; chunks are ZSTD-compressed |
