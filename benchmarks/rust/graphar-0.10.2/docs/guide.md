# Guide

## Write a graph from Arrow tables

```rust
use graphar::{
    AdjListInfo, AdjListType, EdgeInfo, FileType, GraphInfo, Location, Property, PropertyGroup,
    VertexInfo, DataType, write_edge_table, write_vertex_table,
};

let vi = VertexInfo::new("person", 1 << 18)
    .with_property_group(PropertyGroup::new(
        vec![Property::new("id", DataType::Int64).primary()],
        FileType::Parquet,
    ));
let ei = EdgeInfo::new("person", "knows", "person", 1 << 22, 1 << 18, 1 << 18, true)
    .with_adj_list(AdjListInfo {
        ordered: true,
        aligned_by: "src".into(),
        file_type: FileType::Parquet,
        prefix: None,
    });

let graph = Location::folder("out");
// `people`: a RecordBatch with an `id` column, row i = vertex i.
let n = write_vertex_table(&vi, graph.clone(), &people)?;
// `knows`: a RecordBatch with `_graphArSrcIndex` and `_graphArDstIndex` (int64).
write_edge_table(&ei, graph, &AdjListType::OrderedBySource, &knows, n)?;

vi.save("out/person.vertex.yml")?;
ei.save("out/person_knows_person.edge.yml")?;
GraphInfo::new("social", "")
    .with_vertex("person.vertex.yml")
    .with_edge("person_knows_person.edge.yml")
    .save("out/social.graph.yml")?;
```

The row builders `VerticesBuilder` and `EdgesBuilder` write the same files from
`Vertex` / `Edge` values.

### On the disk when the call returns

A write returns when the kernel has the files; it puts them on the disk within about half a minute, and a
loss of power before that can take them. A `durable` folder has them there when the call returns:

```rust
let graph = Location::folder("out").durable();
let n = write_vertex_table(&vi, graph.clone(), &people)?;
// all files of the table, and the folders they are in, are on the disk
```

Many files go to the disk at the same time, and the first ones while others are still encoded, so this is
faster than an `fsync` of each file after the write. The count of a table goes there last: a reader that
finds it finds the files too. On a store nothing changes: a file is there when the store has answered.

## Read it back

```rust
use graphar::{AdjListType, EdgeReader, Location, VertexReader};

let graph = Location::folder("out");
let vr = VertexReader::open(graph.read_info("person.vertex.yml")?, graph.clone())?;
let ids = vr.read_by_property("id")?;        // Vec<RecordBatch>, one group
let all = vr.read_merged()?;                 // one RecordBatch, all groups

let t = AdjListType::OrderedBySource;
let er = EdgeReader::open(graph.read_info("person_knows_person.edge.yml")?, graph.clone(), &t)?;
let (offsets, indices) = er.read_csr(&t)?;   // CSR in Arrow's buffers: offsets.len() == n + 1
let edges = er.select_all(&t, &["since"], None)?; // both ends and a property, for all edges
let degrees = er.degrees(&t, 0..100)?;       // edges per vertex, from the offset files only

// rows that are not kept: each batch goes to the closure on the thread that read it
let latest = AtomicI64::new(i64::MIN);
er.for_each_batch(&t, &["since"], None, |_, edges| {
    let since = edges.column_by_name("since").unwrap().as_primitive::<Int64Type>();
    latest.fetch_max(arrow::compute::max(since).unwrap_or(i64::MIN), Relaxed);
    Ok(())
})?;

// the neighbours of many vertices in one call, in the layout of a CSR with a row for each
let asked = [7, 3, 42];
let (offsets, ids) = er.neighbors_of(&t, &asked)?;
let of_3 = &ids[offsets[1] as usize..offsets[2] as usize];
```

`for_each_batch` is for a sum, a count or a search over a table: there is no memory for all of its rows,
so the table can be larger than the memory. Many threads call the closure at the same time, with the
batches in any order: a batch is a chunk, or a part of a large one. The first argument says where it
begins: the index of the first vertex, or for edges the vertex chunk and the number of the first edge in
its list.

Make one `Location` for a graph and give each reader and writer a clone: the clones share one set
of threads, one for each core. They are started when there is work for them; little work is done by
the caller. A reader that is opened by a path has threads of its own. `with_threads(n)` sets the
most that work at the same time for one reader or writer.

A whole table of Parquet files comes in one batch for each file. Large tables are read and written
by an engine on these threads that cuts large files at their row groups and columns, and on a store
all files of a table are asked for at the same time; the rows and the bytes are the same. Between
two calls a location keeps the memory of its engine, at most 512 MiB, until the last of its clones is
dropped. A program with a `ParquetRotaryEngine` of its own turns on the feature `engine` and gives
it to `read_csr_by`, `write_table_by` and `Location::read_by`: the threads and the memory of that
engine are then used again.

`neighbors_of` opens only the files that hold an edge of these vertices, each once, so a step
of a traversal costs a store a few requests and not two for each vertex.

## A whole graph by its file

`Graph` opens the graph file, on disk or by URL, and gives the types by name:

```rust
use graphar::{Graph, label};

let graph = Graph::open("out/social.graph.yml")?;
let people = graph.vertices("person")?;                                // a VertexReader
let staff = people.vertices_where_labels(&label("admin").or(label("staff")))?;
let friends = graph.edges("person", "knows", "person", &t)?;           // an EdgeReader
graph.vertex_writer("person")?.write_table(&table)?;                   // and the writers

let new = Graph::new("social", "out")                                  // a new graph
    .with_vertex_type(person)?
    .with_edge_type(knows)?;
new.save()?;                                                           // its info files
```

## Read only some of it

```rust
use graphar::property;

let place = Location::folder("out");
let people = VertexReader::open(vi, place.clone())?;
// names of the vertices with an age over 30, as Arrow batches
let names = people.select(&["name"], Some(&property("age").gt(30)))?;

// one by one
let students = people.vertices().with_label("student")?;
for v in students.filter(&property("age").gt(30))?.iter() {
    let v = v?;
    println!("{} {:?}", v.id(), v.get::<String>("name")?);
}

// the edges that start at vertex 7
for e in EdgeReader::open(ei, place.clone(), &t)?.edges(&t)?.source(7).iter() {
    println!("{}", e?.destination());
}
```

## Numbers for a query planner

```rust
let out = friends.degree_stats(&t)?;                    // of all vertices
println!("{} at most, {} on average", out.max, out.average);
let parts = friends.degree_stats_per_chunk(&t)?;        // and of each vertex chunk
let names = people.property_stats(&["firstName"])?;     // of edges: property_stats(&t, &[..])
println!("about {} different", names[0].distinct_count);
```

`degree_stats` opens the offset files and no adjacency or property file. `property_stats` reads
every value of the properties asked for. Its count of different values is an estimate
(HyperLogLog, 16 KiB for a property, standard error 0.8 %) that does not depend on the chunks; the
number of rows without a value is exact. NaN is one value, 0.0 and -0.0 are one, and a list is one
value. A primary key has as many values as there are vertices.

As a trial, the numbers of all types can be saved in the graph file:

```rust
let stats = graph.compute_stats()?;
graph.with_stats(&stats)?.save()?;
let saved = Graph::open("out/social.graph.yml")?.saved_stats()?;   // None when there are none
```

They are a YAML text in `extra_info` under the key `statistics_trial`, so the graph file is still a
`gar/v1` one:

```yaml
vertices:
  - type: person
    properties:
      - name: id
        null_count: 0
        distinct_count: 903
edges:
  - src_type: person
    edge_type: knows
    dst_type: person
    out_degree:
      max: 104
      average: 7.337763012181616
      vertices_with_edges: 695
```

**They go stale.** No writer changes them: after a change of the data, compute and save them again.

## Chunks on an object store

```rust
use graphar::storage::{ChunkStore, MultipartOptions, RetryOptions};
use graphar::FileType;

let store = ChunkStore::from_url("s3://bucket/graphs/social")?;
store.write_chunk("vertex/person/id/chunk0", &batches, &FileType::Parquet).await?;
let back = store.read_chunk("vertex/person/id/chunk0", &FileType::Parquet).await?;
```

The info and count files come the same way, and with the feature `hdfs` the store can be
on HDFS:

```rust
let store = ChunkStore::from_url("hdfs://namenode:8020/graphs/social")?;
let person: VertexInfo = store.read_info("person.vertex.yml").await?;
let n = store.read_count("vertex/person/vertex_count").await?;
```

The readers take a store as they take a folder. They stay blocking: a `Location` on a store
does its reads on a small runtime of its own, so they can be called from async code too.
Make one `Location` per store and clone it.

```rust
use graphar::{AdjListType, EdgeReader, Location, VertexReader, property};

let graph = Location::from(ChunkStore::from_url("hdfs://namenode:8020/graphs/social")?);
let person: VertexInfo = graph.read_info("person.vertex.yml")?;
let women = VertexReader::open(person, graph.clone())?.vertices_where(&property("gender").eq("female"))?;
let knows: EdgeInfo = graph.read_info("person_knows_person.edge.yml")?;
let t = AdjListType::OrderedBySource;
let friends = EdgeReader::open(knows, graph, &t)?.neighbors(&t, 7)?;
```

Parquet chunks are read in parts on a store too: the footer, then only the pages a filter or
a lookup needs.

The writers write to a store as they write to a folder, the same files:

```rust
use graphar::{ValidateLevel, VertexWriter, WriterOptions, write_edge_table};
use graphar::writer::options::parquet::{Compression, WriterProperties};

let snappy = WriterProperties::builder().set_compression(Compression::SNAPPY).build();
let writer = VertexWriter::new(person, graph.clone())
    .with_options(WriterOptions::default().with_parquet(snappy))
    .with_validate(ValidateLevel::Strong);
writer.write_table_from(&first_part, 0)?;          // whole vertex chunks, a part at a time
writer.write_table_from(&second_part, chunks)?;
writer.write_count(vertices)?;
write_edge_table(&knows, graph, &t, &edges, vertices)?;
```

Without options the settings are ZSTD for Parquet and ORC, and `,` with a header line for CSV.
`ValidateLevel` says what is checked before anything is written: `Weak` (the default) makes an
error of all that would be lost, `Strong` also wants the exact column types, `None` leaves out
what does not fit.

A column of another type than its property is cast. With `Weak` a value that the cast would change is
an error, which names the row and the column. An example: a `timestamp` of GraphAr has milliseconds,
so a time in microseconds with digits below the millisecond is refused. Cast such a column yourself
before the write, or take `None`: it rounds a number, cuts a time, and leaves out what has no value in
the type of the property.

The HDFS client is Rust and builds no C. Only a Kerberos login needs a C library: it loads
the system's `libgssapi_krb5` when it runs. A server that does not answer is tried again for
about three minutes before the error.

`RetryOptions` tunes the `object_store` retry policy (`RetryOptions::none()`
turns it off). Writes above `MultipartOptions::threshold` (16 MiB by default)
use multipart upload.

## Validate

```rust
use graphar::{Severity, validate_graph_dir};

let issues = validate_graph_dir("out/social.graph.yml");
assert!(issues.iter().all(|i| i.severity != Severity::Error));
```

It takes a path or a URL (`s3://`, `hdfs://`), and checks the info files, the count files and
every chunk: its columns and their types, its rows, the vertex indexes, that each edge names
vertices that are there and stands in the right part and in order, and that the offsets fit.
What an older writer did and a reader must still take (offsets as int32 or padded, no vertex
index column) is a warning. This reads the whole graph; without the chunks:

```rust
let quick = ValidateOptions { read_chunks: false, ..Default::default() };
let issues = validate_graph_dir_with("s3://bucket/social/social.graph.yml", &quick);
```

`ValidateOptions::corpus()` is for info files whose data is not there: what is missing is a
warning, no chunk is read, and `chunk<N>.<ext>` names are accepted too.
