# graph-ar: native Rust for Apache GraphAr

A pure-Rust reader and writer for the [Apache GraphAr](https://github.com/apache/incubator-graphar)
`gar/v1` file format. It reads and writes the same files as the GraphAr C++,
Java and Spark libraries, with no C++ toolchain: it is built on the Rust
`arrow`, `parquet`, `orc-rust` and `object_store` crates.

This repository is prepared for contribution to Apache GraphAr. The crate is on
crates.io as [`graphar`](https://crates.io/crates/graphar); its name and its place in
the upstream tree are for the GraphAr maintainers to decide.

## What it does

| area | support |
|---|---|
| Info files | `GraphInfo`, `VertexInfo`, `EdgeInfo`, `PropertyGroup`, `Property`, `AdjListInfo`: load and save `*.graph.yml`, `*.vertex.yml`, `*.edge.yml`, with `labels`, `cardinality` and `extra_info` |
| Value types | `bool`, `int32`, `int64`, `float`, `double`, `string`, `date`, `timestamp`, `list<T>` of each scalar; `time` as a column of a table (the row builders do not take it); types of the user, named in the version line of the info file |
| Chunk formats | Parquet (default), ORC (feature `orc`), CSV, JSON: the spec's `FileType` set. Other formats plug in through the `PayloadFormat` trait |
| Layout | `chunk<N>` files, `_graphArVertexIndex` / `_graphArSrcIndex` / `_graphArDstIndex` / `_graphArOffset` columns, `vertex_count` and `edge_count<N>` files |
| Write | row builders (`VerticesBuilder`, `EdgesBuilder`) and table writers (`write_vertex_table`, `write_edge_table`) for all four adjacency list types, offsets for ordered lists |
| Read | `VertexReader` (per group, merged, by property), `EdgeReader` (adjacency list, offsets, property groups, `read_csr`, `neighbors`, `neighbors_of` many vertices, `degrees`) |
| Labels | written from a `:LABEL` column or `Vertex::add_label`; `vertices_with_labels`, `labels_of` |
| Filters | `select` on both readers, `EdgeReader::select_all` for a whole edge list, `for_each_batch` on both for rows that are not kept: chosen columns, and rows by `property("age").gt(30)` with `and`, `or`, `!` |
| Collections | `VertexReader::vertices` and `EdgeReader::edges`: one vertex or edge at a time, narrowed by label, property or end |
| Storage | local files; `ChunkStore` over `object_store` (S3, GCS, Azure, HTTP) with retry and multipart options, and HDFS (feature `hdfs`, in Rust: no JVM). Readers and writers take a folder or a store (`Location`); `Location::durable`: the files are on the disk when a write returns |
| Statistics | `degree_stats`: the largest and the average degree, from the offset files only; `property_stats`: about how many different values a property has. Saved in the graph file's `extra_info` only when asked for, as a trial |
| Validation | `validate_graph_dir`, for a folder or a URL: the info files, the count files, and every chunk: columns and types, rows, vertex indexes, order and place of the edges, offsets |

Integer graphs read in place from mapped Arrow IPC chunks (a format of ours, outside the
GraphAr spec) are the crate graphar-mapped, at https://git.gunnar.rs/nordisk/graphar-mapped.

Known gaps are listed in [docs/design.md](https://git.gunnar.rs/nordisk/graph-ar/tree/docs/design.md#gaps),
and what each version changed in [CHANGELOG.md](https://git.gunnar.rs/nordisk/graph-ar/tree/CHANGELOG.md).
Benchmarks against GraphAr C++ and interoperability results are in
[bench/BENCH.md](https://git.gunnar.rs/nordisk/graph-ar/tree/bench/BENCH.md).

## Build and test

```shell
git clone https://github.com/apache/incubator-graphar-testing.git testing   # the upstream test data
git -C testing checkout fc3ec9d124566049b0011f0261cdf2ca1dde7640
cargo test --all-features
cargo test --no-default-features --features info     # the info files alone
```

Three dependencies come by ssh from git.gunnar.rs. Without an account there, use the
read-only login `anonymous`:

```shell
git clone ssh://anonymous@git.gunnar.rs:2222/nordisk/graph-ar
git config --global url."ssh://anonymous@git.gunnar.rs:2222/".insteadOf "ssh://git@git.gunnar.rs:2222/"
export CARGO_NET_GIT_FETCH_WITH_CLI=true
```

Feature `orc` builds here with orc-rust 0.9.0 moved to arrow 60 and given a LIST writer, from a
branch of this repository (`[patch.crates-io]` in Cargo.toml). The newest orc-rust on crates.io is on
arrow 59, so `graphar` taken from crates.io cannot build `orc` until orc-rust has a
release on arrow 60. The zstd of `parquet` is in Rust here (a patch too); from crates.io it is
the usual `zstd-sys`, which is C.

The tests read the upstream `testing` data (`ldbc_sample` in Parquet, CSV and
ORC, every `gar/v1` graph for validation, and the conformance cases). Set `GAR_TEST_DATA` to use a
checkout elsewhere. The data is not a submodule: a crate that depends on graph-ar by git
fetches no test data.

`cross/README.md` has the test that writes a graph in one language and reads it in another, for
now with the GraphAr C++ library.

## Example

```rust
use graphar::{AdjListType, EdgeInfo, EdgeReader, Location, VertexInfo, VertexReader};

let graph = Location::folder("testing/ldbc_sample/parquet");
let person: VertexInfo = graph.read_info("person.vertex.yml")?;
let people = VertexReader::open(person, graph.clone())?.read_merged()?;

let knows: EdgeInfo = graph.read_info("person_knows_person.edge.yml")?;
let t = AdjListType::OrderedBySource;
let (offsets, indices) = EdgeReader::open(knows, graph, &t)?.read_csr(&t)?;
```

Make one `Location` for a graph and give each reader and writer a clone: the clones share one set
of threads, one for each core. Large tables of Parquet files are read and written on all of them by
the crate [`parquetrotaryengine`](https://crates.io/crates/parquetrotaryengine), which cuts large
files at their row groups and columns.

More in [docs/guide.md](https://git.gunnar.rs/nordisk/graph-ar/tree/docs/guide.md).

## Licence

Apache License 2.0, see [LICENSE](LICENSE) and [NOTICE](NOTICE).
