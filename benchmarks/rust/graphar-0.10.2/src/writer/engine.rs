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

//! The files of the writers as files of the engine (see [`engine`](crate::engine)).

use std::{ops::Range, sync::Arc};

use arrow_array::{Array, ArrayRef, Int64Array, RecordBatch};
use arrow_schema::{ArrowError, SchemaRef};
use parquet::arrow::arrow_writer::ArrowWriterOptions;
use parquetrotaryengine::{NewFile, ParquetRotaryEngine, Rows, Written, width};

use crate::{
    engine::{Stopped, engine_for, unless_declined},
    error::Result,
    io::parquet::{label_options, writer_properties},
    location::{Location, key},
    types::FileType,
    writer::{
        Content, ParquetOptions, Ready, WriterOptions, file_by_file, order::Listed,
        vertex_writer::with_vertex_index,
    },
};

/// The rows of a vertex chunk, with the number of each vertex before them.
struct Numbered {
    schema: SchemaRef,
    rows: RecordBatch,
    first: i64,
}

impl Rows for Numbered {
    fn schema(&self) -> SchemaRef {
        self.schema.clone()
    }

    fn len(&self) -> usize {
        self.rows.num_rows()
    }

    fn column(
        &self,
        column: usize,
        rows: Range<usize>,
    ) -> std::result::Result<ArrayRef, ArrowError> {
        let Some(column) = column.checked_sub(1) else {
            let (start, end) = (self.first + rows.start as i64, self.first + rows.end as i64);
            return Ok(Arc::new(Int64Array::from_iter_values(start..end)));
        };
        Ok(self.rows.column(column).slice(rows.start, rows.len()))
    }

    fn width(&self, column: usize) -> usize {
        let column = column.checked_sub(1);
        column.map_or(size_of::<i64>(), |c| width(self.rows.column(c)))
    }

    fn has_nulls(&self, column: usize) -> bool {
        let column = column.checked_sub(1);
        column.is_some_and(|c| self.rows.column(c).null_count() > 0)
    }
}

impl Rows for Listed {
    fn schema(&self) -> SchemaRef {
        self.table().schema()
    }

    fn len(&self) -> usize {
        self.len()
    }

    fn column(
        &self,
        column: usize,
        rows: Range<usize>,
    ) -> std::result::Result<ArrayRef, ArrowError> {
        self.column(column, rows)
    }

    fn width(&self, column: usize) -> usize {
        width(self.table().column(column))
    }

    fn has_nulls(&self, column: usize) -> bool {
        self.table().column(column).null_count() > 0
    }
}

/// The files that the engine writes, and the others.
#[derive(Default)]
struct Sorts<'a> {
    parquet: Vec<(String, Box<dyn Rows + 'a>, ArrowWriterOptions)>,
    counts: Vec<(String, u64)>,
    others: Vec<&'a Ready>,
}

impl<'a> Sorts<'a> {
    fn of(files: &'a [Ready], options: &WriterOptions) -> Result<Self> {
        let mut all = Self::default();
        for file in files {
            let labels;
            let (rows, options): (Box<dyn Rows + 'a>, _) = match &file.content {
                Content::Rows(FileType::Parquet, rows) => (Box::new(rows), &options.parquet),
                Content::Labels(rows) => {
                    labels = label_options();
                    (Box::new(rows), &labels)
                }
                Content::Listed(FileType::Parquet, edges) => (Box::new(edges), &options.parquet),
                Content::Vertices(FileType::Parquet, rows, first) => {
                    let rows = Numbered {
                        schema: with_vertex_index(rows.slice(0, 0), *first)?.schema(),
                        rows: rows.clone(),
                        first: *first as i64,
                    };
                    (Box::new(rows), &options.parquet)
                }
                Content::Count(count) | Content::Last(count) => {
                    all.counts.push((key(&file.path), *count));
                    continue;
                }
                _ => {
                    all.others.push(file);
                    continue;
                }
            };
            let options = in_full(options, &rows.schema());
            all.parquet.push((key(&file.path), rows, options));
        }
        Ok(all)
    }

    /// About how many bytes the values of the Parquet files have.
    fn bytes(&self) -> u64 {
        let of_file = |rows: &dyn Rows| -> usize {
            let columns = 0..rows.schema().fields().len();
            columns.map(|c| rows.width(c)).sum::<usize>() * rows.len()
        };
        let files = self.parquet.iter();
        files.map(|(_, rows, _)| of_file(&**rows) as u64).sum()
    }

    /// Write all: those in Parquet by `engine`, the counts when the files are there. A reader that
    /// finds a count takes it that the files are there, and a vertex chunk with neither files nor a
    /// count for one without edges.
    fn write(
        &self,
        engine: &mut ParquetRotaryEngine,
        location: &Location,
        options: &WriterOptions,
        threads: Option<usize>,
    ) -> std::result::Result<Written, Stopped> {
        let files = self.parquet.iter();
        let files = files.map(|(path, rows, options)| NewFile::new(path, &**rows, options.clone()));
        // first, so that nothing is written when it does not take them
        let written = location.put(engine, &files.collect::<Vec<_>>())?;
        file_by_file(location, &self.others, options, threads)?;
        location.write_counts(&self.counts, threads)?;
        Ok(written)
    }
}

/// `options` for a file with this schema.
fn in_full(options: &ParquetOptions, schema: &SchemaRef) -> ArrowWriterOptions {
    let properties = options.properties.clone();
    let properties = properties.unwrap_or_else(|| writer_properties(schema));
    ArrowWriterOptions::new()
        .with_properties(properties)
        .with_skip_arrow_metadata(options.skip_arrow_schema)
}

/// Write `files` by the engine of the location when it is worth a run. `false` when they are to be
/// written file by file.
pub(super) fn by_engine(
    location: &Location,
    files: &[Ready],
    options: &WriterOptions,
    threads: Option<usize>,
) -> Result<bool> {
    let files = Sorts::of(files, options)?;
    let (count, bytes) = (files.parquet.len(), files.bytes());
    let Some(mut engine) = engine_for(location, threads, count, bytes) else {
        return Ok(false);
    };
    let written = files.write(&mut engine, location, options, threads);
    Ok(unless_declined(written)?.is_some())
}

/// Write `files` by an `engine` of the caller, or file by file when it has other work. The run did
/// nothing then: the files of an older table are taken away already, so an error would leave none.
#[cfg(feature = "engine")]
pub(super) fn write_files_by(
    engine: &mut ParquetRotaryEngine,
    location: &Location,
    files: &[Ready],
    options: &WriterOptions,
    threads: Option<usize>,
) -> Result<Written> {
    let written = Sorts::of(files, options)?.write(engine, location, options, threads);
    if let Some(written) = unless_declined(written)? {
        return Ok(written);
    }
    file_by_file(
        location,
        &files.iter().collect::<Vec<_>>(),
        options,
        threads,
    )?;
    Ok(Written::default())
}

#[cfg(all(test, feature = "engine"))]
mod tests {
    use std::{
        collections::BTreeMap,
        path::Path,
        sync::{Arc, Barrier},
        time::Duration,
    };

    use arrow_array::{ArrayRef, Int64Array, RecordBatch, StringArray};
    use object_store::{
        CopyOptions, GetOptions, GetResult, ListResult, MultipartUpload, ObjectMeta, ObjectStore,
        PutMultipartOptions, PutOptions, PutPayload, PutResult, path::Path as At,
    };
    use parquetrotaryengine::{Options, ParquetRotaryEngine, Request, SMALL};

    use crate::{
        AdjListInfo, AdjListType, DST_INDEX_COL, DataType, EdgeInfo, EdgeReader, EdgeWriter,
        FileType, LABEL_COL, Location, Property, PropertyGroup, SRC_INDEX_COL, VertexInfo,
        VertexReader, VertexWriter, storage::ChunkStore,
    };

    /// Every file below `dir`, with its bytes.
    fn files(dir: &Path) -> BTreeMap<String, Vec<u8>> {
        let mut out = BTreeMap::new();
        let mut folders = vec![dir.to_path_buf()];
        while let Some(folder) = folders.pop() {
            for entry in std::fs::read_dir(folder).unwrap() {
                let path = entry.unwrap().path();
                if path.is_dir() {
                    folders.push(path);
                } else {
                    let name = path.strip_prefix(dir).unwrap().display().to_string();
                    out.insert(name, std::fs::read(path).unwrap());
                }
            }
        }
        out
    }

    fn numbers() -> impl FnMut(u64) -> i64 {
        let mut x = 0x9e37_79b9_7f4a_7c15u64;
        move |below| {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            (x % below) as i64
        }
    }

    fn group(names: &[(&str, DataType)], file_type: FileType) -> PropertyGroup {
        let properties = names.iter().map(|(n, t)| Property::new(*n, t.clone()));
        PropertyGroup::new(properties.collect(), file_type)
    }

    fn edges(n: usize, of: u64, sorted: bool) -> RecordBatch {
        let mut next = numbers();
        let mut src: Vec<i64> = (0..n).map(|_| next(of)).collect();
        if sorted {
            src.sort_unstable();
        }
        let dst = Int64Array::from_iter_values((0..n).map(|i| match sorted {
            true => i as i64,
            false => next(of),
        }));
        let weight = Int64Array::from_iter_values((0..n).map(|_| next(1000)));
        let note = StringArray::from_iter((0..n).map(|i| (i % 3 > 0).then(|| format!("n{i}"))));
        RecordBatch::try_from_iter([
            (SRC_INDEX_COL, Arc::new(Int64Array::from(src)) as ArrayRef),
            (DST_INDEX_COL, Arc::new(dst)),
            ("weight", Arc::new(weight)),
            ("note", Arc::new(note)),
        ])
        .unwrap()
    }

    /// Small and large files, one group in CSV, tables without a row, and edges that are in
    /// order already: each file, with the counts, has the bytes it has from `write_table`.
    #[test]
    fn an_edge_list_is_that_of_write_table() {
        let mut engine = ParquetRotaryEngine::new(Options::default());
        for (n, vertices, sorted, vertex_chunk, edge_chunk) in [
            (0, 10, false, 4, 100),
            (0, 0, false, 4, 100),
            (5000, 100, false, 7, 64),
            (300_000, 5000, false, 5000, 400_000),
            (1_060_000, 5000, true, 5000, 1 << 21),
        ] {
            let table = edges(n, vertices.max(1), sorted);
            for t in [AdjListType::OrderedBySource, AdjListType::UnorderedByDest] {
                if sorted && t == AdjListType::UnorderedByDest {
                    continue;
                }
                let list = AdjListInfo {
                    ordered: t.is_ordered(),
                    aligned_by: if t.aligned_by_src() { "src" } else { "dst" }.into(),
                    file_type: FileType::Parquet,
                    prefix: None,
                };
                let info =
                    EdgeInfo::new("a", "e", "a", edge_chunk, vertex_chunk, vertex_chunk, true)
                        .with_adj_list(list)
                        .with_property_group(group(
                            &[("weight", DataType::Int64)],
                            FileType::Parquet,
                        ))
                        .with_property_group(group(&[("note", DataType::String)], FileType::Csv));
                let (old, new) = (tempfile::tempdir().unwrap(), tempfile::tempdir().unwrap());
                // one thread writes file by file
                let count = EdgeWriter::new(info.clone(), old.path(), t.clone())
                    .with_threads(1)
                    .write_table(&table, vertices)
                    .unwrap();
                let writer = EdgeWriter::new(info.clone(), new.path(), t.clone());
                let (written, did) = writer
                    .write_table_by(&mut engine, &table, vertices)
                    .unwrap();
                assert_eq!((count, written), (n as u64, n as u64));
                let own = tempfile::tempdir().unwrap();
                EdgeWriter::new(info.clone(), own.path(), t.clone())
                    .write_table(&table, vertices)
                    .unwrap();
                assert!(files(own.path()) == files(new.path()));
                // the large tables are cut
                assert_eq!(did.parts > did.files, n > 200_000);
                let (old, files) = (files(old.path()), files(new.path()));
                assert_eq!(
                    old.keys().collect::<Vec<_>>(),
                    files.keys().collect::<Vec<_>>()
                );
                assert!(old == files);
                if t.is_ordered() && n > 0 {
                    let reader = EdgeReader::new(info, new.path(), vertices, vertices);
                    let (offsets, indices) = reader.read_csr(&t).unwrap();
                    assert_eq!((offsets.len(), indices.len()), (vertices as usize + 1, n));
                    let by = reader.read_csr_by(&mut engine, &t).unwrap();
                    assert!(by.0[..] == offsets[..] && by.1[..] == indices[..]);
                }
            }
        }
    }

    #[test]
    fn a_vertex_type_is_that_of_write_table() {
        let mut engine = ParquetRotaryEngine::new(Options::default());
        for (n, chunk) in [(0usize, 10), (1001, 100), (600_000, 550_000)] {
            let names = (0..n).map(|i| (i % 5 > 0).then(|| format!("vertex {i}")));
            let labels = (0..n).map(|i| ["", "hot", "cold;hot"][i % 3]);
            let table = RecordBatch::try_from_iter([
                (
                    "id",
                    Arc::new(Int64Array::from_iter_values(0..n as i64)) as ArrayRef,
                ),
                ("name", Arc::new(StringArray::from_iter(names))),
                (LABEL_COL, Arc::new(StringArray::from_iter_values(labels))),
            ])
            .unwrap();
            let mut info = VertexInfo::new("a", chunk)
                .with_property_group(group(&[("id", DataType::Int64)], FileType::Parquet))
                .with_property_group(group(&[("name", DataType::String)], FileType::Parquet));
            info.labels = vec!["hot".into(), "cold".into()];
            let (old, new) = (tempfile::tempdir().unwrap(), tempfile::tempdir().unwrap());
            VertexWriter::new(info.clone(), old.path())
                .with_threads(1)
                .write_table(&table)
                .unwrap();
            let own = tempfile::tempdir().unwrap();
            VertexWriter::new(info.clone(), own.path())
                .write_table(&table)
                .unwrap();
            assert!(files(old.path()) == files(own.path()));
            let writer = VertexWriter::new(info.clone(), new.path());
            let (count, did) = writer.write_table_by(&mut engine, &table).unwrap();
            assert_eq!(count, n as u64);
            assert_eq!(did.parts > did.files, n as u64 * 8 > SMALL);
            assert!(files(old.path()) == files(new.path()));
            if n > 0 {
                let reader = VertexReader::open(info, new.path()).unwrap();
                let back = reader.select(&["id", "name"], None).unwrap();
                assert_eq!(back.iter().map(RecordBatch::num_rows).sum::<usize>(), n);
            }
        }
    }

    /// While the threads of the engine have other work it writes nothing: the files are written one by
    /// one then, over an older table with more of them.
    #[test]
    fn a_table_is_written_while_the_engine_has_other_work() {
        let t = AdjListType::OrderedBySource;
        let list = EdgeInfo::new("a", "e", "a", 16, 10, 10, true)
            .with_adj_list(AdjListInfo::new(&t, FileType::Parquet))
            .with_property_group(group(&[("weight", DataType::Int64)], FileType::Parquet));
        let people = VertexInfo::new("a", 10)
            .with_property_group(group(&[("weight", DataType::Int64)], FileType::Parquet));
        let mut engine = ParquetRotaryEngine::new(Options::default().workers(3).reads(1));
        let (old, new) = (edges(950, 90, false), edges(40, 30, false));
        let (got, want) = (tempfile::tempdir().unwrap(), tempfile::tempdir().unwrap());
        for (dir, table) in [(&got, &old), (&want, &new)] {
            let writer = VertexWriter::new(people.clone(), dir.path());
            writer.write_table(table).unwrap();
            let writer = EdgeWriter::new(list.clone(), dir.path(), t.clone());
            writer.write_table(table, 90).unwrap();
        }
        let pool = engine.pool();
        let (begun, done) = (Barrier::new(2), Barrier::new(2));
        let written = std::thread::scope(|scope| {
            scope.spawn(|| {
                pool.for_some_workers(2, |seat, _| {
                    if seat == 0 {
                        begun.wait();
                        done.wait();
                    }
                });
            });
            begun.wait();
            let writer = VertexWriter::new(people.clone(), got.path());
            let vertices = writer.write_table_by(&mut engine, &new);
            let writer = EdgeWriter::new(list.clone(), got.path(), t.clone());
            let edges = writer.write_table_by(&mut engine, &new, 90);
            done.wait();
            [vertices, edges]
        });
        for written in written {
            let (rows, did) = written.unwrap();
            assert_eq!((rows, did.files), (40, 0));
        }
        assert!(files(got.path()) == files(want.path()));
        // it takes the next one
        let writer = VertexWriter::new(people, got.path());
        let (_, did) = writer.write_table_by(&mut engine, &new).unwrap();
        assert!(did.files > 0 && files(got.path()) == files(want.path()));
    }

    /// Every file of `store`, with its bytes.
    fn stored(store: &Location) -> BTreeMap<String, Vec<u8>> {
        let files = store.files("").unwrap().into_iter();
        files
            .map(|f| (f.clone(), store.read(f).unwrap().to_vec()))
            .collect()
    }

    /// A store that answers when all files of a step are under way: `steps` says how many each
    /// step has.
    #[derive(Debug)]
    struct Together {
        files: object_store::memory::InMemory,
        steps: Vec<(usize, tokio::sync::Barrier)>,
        /// The files sent, by name.
        sent: std::sync::Mutex<Vec<String>>,
    }

    impl std::fmt::Display for Together {
        fn fmt(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
            f.write_str("together")
        }
    }

    type Answer<T> = object_store::Result<T>;
    type Stream<T> = futures_util::stream::BoxStream<'static, Answer<T>>;

    #[async_trait::async_trait]
    impl ObjectStore for Together {
        async fn put_opts(&self, to: &At, bytes: PutPayload, how: PutOptions) -> Answer<PutResult> {
            let step = {
                let mut sent = self.sent.lock().unwrap();
                let (mut step, mut before) = (0, sent.len());
                while before >= self.steps[step].0 {
                    before -= self.steps[step].0;
                    step += 1;
                }
                sent.push(to.to_string());
                &self.steps[step].1
            };
            let all = tokio::time::timeout(Duration::from_secs(120), step.wait());
            all.await.map_err(|_| object_store::Error::Generic {
                store: "together",
                source: "the other files were not sent".into(),
            })?;
            self.files.put_opts(to, bytes, how).await
        }

        async fn put_multipart_opts(
            &self,
            to: &At,
            how: PutMultipartOptions,
        ) -> Answer<Box<dyn MultipartUpload>> {
            self.files.put_multipart_opts(to, how).await
        }

        async fn get_opts(&self, from: &At, how: GetOptions) -> Answer<GetResult> {
            self.files.get_opts(from, how).await
        }

        fn delete_stream(&self, all: Stream<At>) -> Stream<At> {
            self.files.delete_stream(all)
        }

        fn list(&self, below: Option<&At>) -> Stream<ObjectMeta> {
            self.files.list(below)
        }

        async fn list_with_delimiter(&self, below: Option<&At>) -> Answer<ListResult> {
            self.files.list_with_delimiter(below).await
        }

        async fn copy_opts(&self, from: &At, to: &At, how: CopyOptions) -> Answer<()> {
            self.files.copy_opts(from, to, how).await
        }
    }

    /// No file of a write waits for another, and no count for another; the counts wait for all
    /// files.
    #[test]
    fn all_files_of_a_write_are_sent_together_and_then_the_counts() {
        let people = VertexInfo::new("a", 10)
            .with_property_group(group(&[("weight", DataType::Int64)], FileType::Parquet));
        let of = |steps: [usize; 2]| {
            let steps = steps.map(|files| (files, tokio::sync::Barrier::new(files)));
            let store = Arc::new(Together {
                files: Default::default(),
                steps: steps.into(),
                sent: Default::default(),
            });
            (Location::from(ChunkStore::new(store.clone(), "one")), store)
        };
        let counts_last = |store: &Together, counts: usize| {
            let sent = store.sent.lock().unwrap();
            let (files, last) = sent.split_at(sent.len() - counts);
            assert!(last.iter().all(|f| f.contains("_count")), "{sent:?}");
            assert!(files.iter().all(|f| !f.contains("_count")), "{sent:?}");
        };
        let mut engine = ParquetRotaryEngine::new(Options::default());
        let table = edges(40, 40, false);
        let t = AdjListType::OrderedBySource;
        let info = EdgeInfo::new("a", "e", "a", 1000, 10, 10, true)
            .with_adj_list(AdjListInfo::new(&t, FileType::Parquet));
        // by an engine of the caller, and as every table is written
        for of_the_caller in [true, false] {
            // 4 chunks, and the number of vertices
            let (place, store) = of([4, 1]);
            let writer = VertexWriter::new(people.clone(), place);
            let written = match of_the_caller {
                true => writer.write_table_by(&mut engine, &table).map(drop),
                false => writer.write_table(&table).map(drop),
            };
            written.unwrap();
            counts_last(&store, 1);

            // 4 vertex chunks, each with its edges and offsets; their numbers and that of the
            // vertices
            let (place, store) = of([4 * 2, 4 + 1]);
            let writer = EdgeWriter::new(info.clone(), place, t.clone());
            let written = match of_the_caller {
                true => writer.write_table_by(&mut engine, &table, 40).map(drop),
                false => writer.write_table(&table, 40).map(drop),
            };
            written.unwrap();
            counts_last(&store, 5);
        }
    }

    /// A graph with small and large files on a store and in a folder: the same bytes, and the
    /// same rows back from both.
    #[test]
    fn a_graph_on_a_store_is_that_in_a_folder() {
        let mut engine = ParquetRotaryEngine::new(Options::default());
        let t = AdjListType::OrderedBySource;
        for (n, vertices, vertex_chunk, edge_chunk) in [
            (0usize, 10, 4, 100),
            (5000, 100, 7, 64),
            (1_060_000, 5000, 5000, 1 << 21),
        ] {
            let weight = group(&[("weight", DataType::Int64)], FileType::Parquet);
            let info = EdgeInfo::new("a", "e", "a", edge_chunk, vertex_chunk, vertex_chunk, true)
                .with_adj_list(AdjListInfo::new(&t, FileType::Parquet))
                .with_property_group(weight.clone())
                .with_property_group(group(&[("note", DataType::String)], FileType::Csv));
            let people = VertexInfo::new("a", vertex_chunk)
                .with_property_group(group(&[("weight", DataType::Int64)], FileType::Parquet));
            let table = edges(n, vertices, false);
            let dir = tempfile::tempdir().unwrap();
            let memory = Arc::new(object_store::memory::InMemory::new());
            let store = Location::from(ChunkStore::new(memory, "graphs/one"));
            let folder = Location::folder(dir.path());
            for place in [&folder, &store] {
                let writer = EdgeWriter::new(info.clone(), place.clone(), t.clone());
                let written = writer.write_table_by(&mut engine, &table, vertices);
                assert_eq!(written.unwrap().0, n as u64);
                let rows = table.slice(0, n.min(vertices as usize));
                let writer = VertexWriter::new(people.clone(), place.clone());
                writer.write_table_by(&mut engine, &rows).unwrap();
            }
            assert!(files(dir.path()) == stored(&store));
            let mut read = |place: &Location| {
                let reader = EdgeReader::open(info.clone(), place.clone(), &t).unwrap();
                let csr = reader.read_csr_by(&mut engine, &t).unwrap();
                let ahead = reader.ask_ahead(&t, &[&weight]).unwrap();
                let counts: Vec<_> = (0..ahead.vertex_chunk_count(&t))
                    .map(|vc| ahead.edge_count(&t, vc).unwrap())
                    .collect();
                let vertices = VertexReader::open(people.clone(), place.clone()).unwrap();
                let its = vertices
                    .property_catalog(&people.property_groups[0])
                    .unwrap();
                let lists = ahead.adj_list_catalog(&t).unwrap();
                let weights = ahead.property_catalog(&t, &weight).unwrap();
                let requests = [
                    (&lists, &[SRC_INDEX_COL, DST_INDEX_COL][..]),
                    (&weights, &["weight"]),
                    (&its, &["weight"]),
                ];
                let requests: Vec<_> = requests
                    .iter()
                    .filter(|(files, _)| !files.is_empty())
                    .map(|(files, columns)| Request::new(*files, columns))
                    .collect();
                let tables = place.read_by(&mut engine, &requests).unwrap();
                (csr.0.to_vec(), csr.1.to_vec(), counts, tables)
            };
            let (here, there) = (read(&folder), read(&store));
            assert!(here == there);
            assert_eq!(here.2.iter().flatten().sum::<u64>(), n as u64);
            assert_eq!(here.3.first().map_or(0, |t| t.rows), n);
        }
    }
}
