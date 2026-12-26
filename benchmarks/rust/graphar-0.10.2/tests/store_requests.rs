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
//! What a read asks of a store: how many requests and bytes, and several at the same time
//! where the files are known before. A request costs about the same time for one byte and for
//! a megabyte, so a reader that asks page by page is slow on a store and fast on a disk.

#![cfg(feature = "spec")]

use std::{
    fmt::{Debug, Display, Formatter},
    future::Future,
    path::PathBuf,
    pin::Pin,
    sync::{
        Arc, Mutex,
        atomic::{AtomicUsize, Ordering::SeqCst},
    },
    time::Duration,
};

use arrow_array::{ArrayRef, Int32Array, Int64Array, RecordBatch, StringArray};
use futures_util::stream::BoxStream;
use graphar::{
    AdjListInfo, AdjListType, DST_INDEX_COL, DataType, EdgeInfo, EdgeReader, EdgeWriter, FileType,
    Location, Property, PropertyGroup, SRC_INDEX_COL, VertexInfo, VertexReader, VertexWriter,
    WriterOptions, property, storage::ChunkStore,
};
use object_store::{
    CopyOptions, GetOptions, GetResult, ListResult, MultipartUpload, ObjectMeta, ObjectStore,
    ObjectStoreExt, PutMultipartOptions, PutOptions, PutPayload, PutResult, Result, memory,
    path::Path,
};
use parquet::file::properties::{EnabledStatistics, WriterProperties};

/// A store in memory that counts what it is asked for.
#[derive(Default)]
struct Counting {
    inner: memory::InMemory,
    gets: AtomicUsize,
    heads: AtomicUsize,
    lists: AtomicUsize,
    bytes: AtomicUsize,
    gate: Mutex<Option<Arc<Gate>>>,
}

/// Holds the first read of each of the first `files` files of the parts of a list until all of
/// these are under way. Asked for one after the other they get no answer.
struct Gate {
    /// The reads that come before them.
    before: AtomicUsize,
    files: usize,
    seen: Mutex<Vec<Path>>,
    all: tokio::sync::Barrier,
}

/// Long past what any machine needs: the end of a test that would wait for ever.
const FOR_EVER: Duration = Duration::from_secs(120);

impl Gate {
    async fn pass(&self, file: &Path) -> Result<()> {
        if !file.as_ref().contains("/part") {
            return Ok(());
        }
        let one_less = |n: usize| n.checked_sub(1);
        if self.before.fetch_update(SeqCst, SeqCst, one_less).is_ok() {
            return Ok(());
        }
        {
            let mut seen = self.seen.lock().unwrap();
            if seen.len() == self.files || seen.contains(file) {
                return Ok(());
            }
            seen.push(file.clone());
        }
        let all = tokio::time::timeout(FOR_EVER, self.all.wait()).await;
        all.map(drop).map_err(|_| object_store::Error::Generic {
            store: "counting",
            source: "the files are asked for one after the other".into(),
        })
    }
}

impl Counting {
    /// Do `read`, which must have `files` files under way at the same time.
    fn at_the_same_time<T>(&self, files: usize, read: impl FnOnce() -> T) -> T {
        self.after(0, files, read)
    }

    /// Do `read`, which must have `files` files under way at the same time after so many reads.
    fn after<T>(&self, before: usize, files: usize, read: impl FnOnce() -> T) -> T {
        let gate = Arc::new(Gate {
            before: before.into(),
            files,
            seen: Mutex::default(),
            all: tokio::sync::Barrier::new(files),
        });
        *self.gate.lock().unwrap() = Some(gate.clone());
        let got = read();
        *self.gate.lock().unwrap() = None;
        assert_eq!(gate.seen.lock().unwrap().len(), files, "files asked for");
        got
    }

    fn asked(&self) -> Asked {
        Asked {
            gets: self.gets.swap(0, SeqCst),
            heads: self.heads.swap(0, SeqCst),
            lists: self.lists.swap(0, SeqCst),
            bytes: self.bytes.swap(0, SeqCst),
        }
    }
}

#[derive(Debug)]
struct Asked {
    gets: usize,
    heads: usize,
    lists: usize,
    bytes: usize,
}

impl Debug for Counting {
    fn fmt(&self, f: &mut Formatter) -> std::fmt::Result {
        f.write_str("counting")
    }
}

impl Display for Counting {
    fn fmt(&self, f: &mut Formatter) -> std::fmt::Result {
        f.write_str("counting")
    }
}

type Answer<'a, T> = Pin<Box<dyn Future<Output = Result<T>> + Send + 'a>>;

impl ObjectStore for Counting {
    fn put_opts<'a, 'b, 'c>(
        &'a self,
        to: &'b Path,
        payload: PutPayload,
        how: PutOptions,
    ) -> Answer<'c, PutResult>
    where
        'a: 'c,
        'b: 'c,
    {
        self.inner.put_opts(to, payload, how)
    }

    fn put_multipart_opts<'a, 'b, 'c>(
        &'a self,
        to: &'b Path,
        how: PutMultipartOptions,
    ) -> Answer<'c, Box<dyn MultipartUpload>>
    where
        'a: 'c,
        'b: 'c,
    {
        self.inner.put_multipart_opts(to, how)
    }

    fn get_opts<'a, 'b, 'c>(&'a self, from: &'b Path, how: GetOptions) -> Answer<'c, GetResult>
    where
        'a: 'c,
        'b: 'c,
    {
        Box::pin(async move {
            let head = how.head;
            let kind = if head { &self.heads } else { &self.gets };
            kind.fetch_add(1, SeqCst);
            let gate = self.gate.lock().unwrap().clone();
            if let Some(gate) = gate.filter(|_| !head) {
                gate.pass(from).await?;
            }
            let got = self.inner.get_opts(from, how).await?;
            if !head {
                let bytes = got.range.end - got.range.start;
                self.bytes.fetch_add(bytes as usize, SeqCst);
            }
            Ok(got)
        })
    }

    fn delete_stream(
        &self,
        all: BoxStream<'static, Result<Path>>,
    ) -> BoxStream<'static, Result<Path>> {
        self.inner.delete_stream(all)
    }

    fn list(&self, below: Option<&Path>) -> BoxStream<'static, Result<ObjectMeta>> {
        self.lists.fetch_add(1, SeqCst);
        self.inner.list(below)
    }

    fn list_with_delimiter<'a, 'b, 'c>(&'a self, below: Option<&'b Path>) -> Answer<'c, ListResult>
    where
        'a: 'c,
        'b: 'c,
    {
        self.inner.list_with_delimiter(below)
    }

    fn copy_opts<'a, 'b, 'd, 'c>(
        &'a self,
        from: &'b Path,
        to: &'d Path,
        how: CopyOptions,
    ) -> Answer<'c, ()>
    where
        'a: 'c,
        'b: 'c,
        'd: 'c,
    {
        self.inner.copy_opts(from, to, how)
    }
}

const T: AdjListType = AdjListType::OrderedBySource;
/// Three vertex chunks of 100000 edges each, in two edge chunks.
const VERTICES: u64 = 3000;
const EDGES: u64 = 300_000;

fn group(properties: Vec<Property>) -> PropertyGroup {
    PropertyGroup::new(properties, FileType::Parquet)
}

fn person() -> VertexInfo {
    VertexInfo::new("person", 1000).with_property_group(group(vec![
        Property::new("name", DataType::String),
        Property::new("age", DataType::Int32),
    ]))
}

fn knows() -> EdgeInfo {
    EdgeInfo::new("person", "knows", "person", 60_000, 1000, 1000, true)
        .with_adj_list(AdjListInfo {
            ordered: true,
            aligned_by: "src".into(),
            file_type: FileType::Parquet,
            prefix: None,
        })
        .with_property_group(group(vec![Property::new("w", DataType::Int64)]))
}

/// A number that looks like a random one, so that the files do not shrink to nothing.
fn mixed(n: u64) -> u64 {
    let n = (n + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15);
    (n ^ (n >> 32)).wrapping_mul(0xD6E8_FEB8_6659_FD93) >> 20
}

fn write(to: &Location, options: &WriterOptions) {
    let ints = |f: fn(u64) -> u64| -> ArrayRef {
        Arc::new(Int64Array::from_iter_values(
            (0..EDGES).map(|e| f(e) as i64),
        ))
    };
    let edges = RecordBatch::try_from_iter([
        (SRC_INDEX_COL, ints(|e| e / 100)),
        (DST_INDEX_COL, ints(|e| mixed(e) % VERTICES)),
        ("w", ints(mixed)),
    ])
    .unwrap();
    let edge_writer = EdgeWriter::new(knows(), to.clone(), T).with_options(options.clone());
    edge_writer.write_table(&edges, VERTICES).unwrap();
    let names = (0..VERTICES).map(|v| format!("{:x}", mixed(v)));
    let vertices = RecordBatch::try_from_iter([
        (
            "name",
            Arc::new(StringArray::from_iter_values(names)) as ArrayRef,
        ),
        (
            "age",
            Arc::new(Int32Array::from_iter_values(
                (0..VERTICES).map(|v| v as i32),
            )),
        ),
    ])
    .unwrap();
    let vertex_writer = VertexWriter::new(person(), to.clone()).with_options(options.clone());
    vertex_writer.write_table(&vertices).unwrap();
}

/// A folder with the graph, a store with a copy of it, and the store's counts.
fn graph(options: &WriterOptions) -> (tempfile::TempDir, Location, Arc<Counting>) {
    let dir = tempfile::tempdir().unwrap();
    let here = Location::folder(dir.path());
    write(&here, options);
    let (there, store) = copied(&here);
    (dir, there, store)
}

/// A store with a copy of the files `here`.
fn copied(here: &Location) -> (Location, Arc<Counting>) {
    let store = Arc::new(Counting::default());
    let runtime = tokio::runtime::Builder::new_current_thread()
        .build()
        .unwrap();
    for file in here.files("").unwrap() {
        let bytes = here.read(&file).unwrap();
        let to = Path::from(file);
        runtime
            .block_on(store.inner.put(&to, bytes.into()))
            .unwrap();
    }
    let there = Location::from(ChunkStore::new(store.clone(), ""));
    (there, store)
}

/// The settings of this crate, and files without a page index, as other writers make them.
fn settings() -> [(&'static str, WriterOptions); 2] {
    let plain = WriterProperties::builder()
        .set_offset_index_disabled(true)
        .set_statistics_enabled(EnabledStatistics::Chunk)
        .build();
    let options = WriterOptions {
        parquet: plain.into(),
        ..Default::default()
    };
    [
        ("with a page index", WriterOptions::default()),
        ("without", options),
    ]
}

/// So many files that are looked into at the same time, or fewer: no more threads work than there
/// are cores.
fn at_most(files: usize) -> usize {
    std::thread::available_parallelism().map_or(1, |cores| files.min(cores.get()))
}

fn size_of(dir: &tempfile::TempDir, below: &str) -> usize {
    let here = Location::folder(dir.path());
    let files = here.files(below).unwrap();
    files.iter().map(|f| here.read(f).unwrap().len()).sum()
}

/// The readers make no request for the counts a place has asked for.
#[test]
fn a_count_is_asked_for_once() {
    let (_dir, there, store) = graph(&WriterOptions::default());
    store.asked();
    let place = there
        .ask_counts(&[person().vertex_count_path(), knows().vertex_count_path(&T)])
        .unwrap();
    assert_eq!(store.asked().gets, 2);
    let vertices = VertexReader::open(person(), place.clone()).unwrap();
    let edges = EdgeReader::open(knows(), place, &T).unwrap();
    assert_eq!(vertices.vertex_count(), VERTICES);
    assert_eq!(store.asked().gets, 0);
    let edges = edges.ask_edge_counts(&T).unwrap();
    let parts = edges.vertex_chunk_count(&T);
    let counts = (0..parts).map(|p| edges.edge_count(&T, p).unwrap().unwrap());
    assert_eq!(counts.sum::<u64>(), EDGES);
    assert_eq!(store.asked().gets as u64, parts);
}

/// Each count is one request, and all of them are under way at the same time.
#[test]
fn counts_are_asked_for_together() {
    let store = Arc::new(Counting::default());
    let there = Location::from(ChunkStore::new(store.clone(), ""));
    let files: Vec<PathBuf> = (0..9).map(|n| format!("counts/part{n}").into()).collect();
    for (n, file) in files.iter().enumerate() {
        there.write_count(file, n as u64).unwrap();
    }
    store.asked();
    let place = store.at_the_same_time(files.len(), || there.ask_counts(&files));
    let place = place.unwrap();
    assert_eq!(store.asked().gets, files.len());
    for (n, file) in files.iter().enumerate() {
        assert_eq!(place.read_count(file).unwrap(), n as u64);
    }
    assert_eq!(store.asked().gets, 0);
}

#[test]
fn a_column_is_read_from_a_store_in_two_requests_a_file() {
    for (how, options) in settings() {
        let (dir, there, store) = graph(&options);
        let here = EdgeReader::open(knows(), dir.path(), &T).unwrap();
        let far = EdgeReader::open(knows(), there.clone(), &T).unwrap();
        store.asked();

        assert_eq!(far.read_csr(&T).unwrap(), here.read_csr(&T).unwrap());
        let asked = store.asked();
        // a vertex chunk: its edge count, its offsets, and a footer and a column of two files
        assert!(asked.gets <= 3 * (1 + 1 + 2 * 2), "{how}: {asked:?}");
        // the files are found by a list of the folder of the edges and one of that of the offsets
        assert_eq!((asked.heads, asked.lists), (0, 2), "{how}: {asked:?}");
        let all = size_of(&dir, "edge");
        assert!(asked.bytes <= all, "{how}: {asked:?} of {all}");
        // the edges with their property: the ends and the property are two files more each
        let edges = far.select_all(&T, &["w"], None).unwrap();
        assert_eq!(edges, here.select_all(&T, &["w"], None).unwrap());
        assert_eq!(edges.len(), 3 * 2, "{how}");
        let asked = store.asked();
        assert!(asked.gets <= 3 * (1 + 2 * (2 + 2)), "{how}: {asked:?}");
        assert_eq!((asked.heads, asked.lists), (0, 2), "{how}: {asked:?}");
        // the end of the first file of each table is asked for before the rest
        let ends = 2 * (64 << 10);
        assert!(asked.bytes <= all + ends, "{how}: {asked:?} of {all}");

        let here = VertexReader::open(person(), dir.path()).unwrap();
        let far = VertexReader::open(person(), there).unwrap();
        store.asked();
        let ages = far.read_property("age").unwrap();
        assert_eq!(ages, here.read_property("age").unwrap());
        let asked = store.asked();
        assert!(asked.gets <= 3 * 2, "{how}: {asked:?}");
        assert_eq!((asked.heads, asked.lists), (0, 1), "{how}: {asked:?}");

        let all = far.select(&["age"], None).unwrap();
        assert_eq!(all, here.select(&["age"], None).unwrap());
        let asked = store.asked();
        assert!(asked.gets <= 3 * 2, "{how}: {asked:?}");
        assert_eq!((asked.heads, asked.lists), (0, 1), "{how}: {asked:?}");
        let filter = property("age").gt(1500);
        assert_eq!(
            far.select(&["name"], Some(&filter)).unwrap(),
            here.select(&["name"], Some(&filter)).unwrap()
        );
    }
}

/// A lookup after the first in a file reads the page it needs and nothing more.
#[test]
fn a_warm_lookup_on_a_store_reads_one_page() {
    let (dir, there, store) = graph(&WriterOptions::default());
    let here = EdgeReader::open(knows(), dir.path(), &T).unwrap();
    let far = EdgeReader::open(knows(), there, &T).unwrap();
    assert_eq!(
        far.neighbors(&T, 5).unwrap(),
        here.neighbors(&T, 5).unwrap()
    );
    store.asked();
    assert_eq!(
        far.neighbors(&T, 7).unwrap(),
        here.neighbors(&T, 7).unwrap()
    );
    let asked = store.asked();
    assert!(asked.gets == 1 && asked.heads == 1, "{asked:?}");
}

/// The neighbours of many vertices cost a store what a column of the files they are in costs,
/// however many they are, and not a request for each.
#[test]
fn the_neighbours_of_many_vertices_come_in_one_round_a_file() {
    // every third vertex, a few in one file, two ends of one vertex chunk
    let many: Vec<u64> = (0..VERTICES).step_by(3).collect();
    for (how, options) in settings() {
        let (dir, there, store) = graph(&options);
        let here = EdgeReader::open(knows(), dir.path(), &T).unwrap();
        // vertex chunks and files with an edge of these
        for (vertices, chunks, files) in [
            (&many[..], 3, 6),
            (&[5, 400, 77][..], 1, 1),
            (&[3, 998][..], 1, 2),
        ] {
            let far = EdgeReader::open(knows(), there.clone(), &T).unwrap();
            store.asked();
            let got = far.neighbors_of(&T, vertices).unwrap();
            let asked = store.asked();
            assert_eq!(got, here.neighbors_of(&T, vertices).unwrap());
            for (i, v) in vertices.iter().enumerate() {
                let row = got.0[i] as usize..got.0[i + 1] as usize;
                assert_eq!(got.1[row], here.neighbors(&T, *v).unwrap());
            }
            // the offsets of a vertex chunk, and a footer and the pages of a file
            assert!(asked.gets <= chunks + 2 * files, "{how}: {asked:?}");
            assert!(asked.heads <= chunks + files, "{how}: {asked:?}");
            // again: footers and offsets are kept
            assert_eq!(far.neighbors_of(&T, vertices).unwrap(), got);
            let asked = store.asked();
            assert!(asked.gets <= files, "{how}: {asked:?}");
            assert!(asked.heads <= files, "{how}: {asked:?}");
        }
    }
    let (_dir, there, store) = graph(&WriterOptions::default());
    let far = EdgeReader::open(knows(), there, &T).unwrap();
    let far = far.with_threads(4);
    let got = store.at_the_same_time(at_most(2), || far.neighbors_of(&T, &many));
    got.unwrap();
}

#[test]
fn files_known_before_are_read_at_the_same_time() {
    let (_dir, there, store) = graph(&WriterOptions::default());
    let far = EdgeReader::open(knows(), there, &T)
        .unwrap()
        .with_threads(4);
    // The two edge chunks of a group: the footer of the first says what the columns are, and then
    // both are under way, also with one core.
    let group = &knows().property_groups[0];
    let got = store.after(1, 2, || far.read_property_group(&T, group, 0));
    got.unwrap();
    // the two files of each of the three vertex chunks
    let got = store.after(1, 6, || far.read_all_adj_lists(&T));
    got.unwrap();
    let got = store.after(1, 6, || far.read_csr(&T));
    got.unwrap();
}

/// Chunks of a store and of a folder come in the same batches.
#[test]
fn a_chunk_of_a_store_is_one_batch() {
    let (dir, there, _) = graph(&WriterOptions::default());
    let here = EdgeReader::open(knows(), dir.path(), &T).unwrap();
    let far = EdgeReader::open(knows(), there, &T).unwrap();
    let (here, far) = (
        here.read_adj_list(&T, 0).unwrap(),
        far.read_adj_list(&T, 0).unwrap(),
    );
    assert_eq!(here.len(), 2, "one for each of the two files");
    assert_eq!(far, here);
}

/// Rows of a vertex chunk of [`wide`], and how many chunks there are.
const ROWS: u64 = 120_000;
const CHUNKS: u64 = 2;

/// Whether a filter keeps a row of a chunk.
type Keeps = fn(u64) -> bool;

/// The filters: each has a column that is 1 for the rows it keeps.
const FILTERS: [(&str, Keeps); 7] = [
    ("every", |_| true),
    ("half", |r| mixed(r).is_multiple_of(2)),
    ("first_half", |r| r < ROWS / 2),
    // every second row at both ends of a chunk, and nothing for many pages between
    ("ends", |r| {
        r % 2 == 0 && !(5_000..ROWS - 5_000).contains(&r)
    }),
    ("far_apart", |r| r % 50_000 == 7),
    ("one", |r| r == 77_777),
    ("none", |_| false),
];

/// What is asked for besides: pages of a megabyte, a dictionary, nulls and small numbers.
const COLUMNS: [&str; 4] = ["text", "kind", "maybe", "number"];

fn wide() -> VertexInfo {
    let mut all = vec![
        Property::new("text", DataType::String),
        Property::new("kind", DataType::String),
        Property::new("maybe", DataType::Int64),
        Property::new("number", DataType::Int64),
    ];
    let flags = FILTERS.iter();
    all.extend(flags.map(|(name, _)| Property::new(*name, DataType::Int32)));
    VertexInfo::new("thing", ROWS).with_property_group(group(all))
}

/// A folder and a store with the vertices of [`wide`].
fn wide_graph(
    options: &WriterOptions,
) -> (tempfile::TempDir, VertexReader, VertexReader, Arc<Counting>) {
    let dir = tempfile::tempdir().unwrap();
    let rows = || 0..ROWS * CHUNKS;
    let text = |r| {
        (0..12).fold(String::new(), |t, i| {
            t + &format!("{:011x}", mixed(r * 12 + i))
        })
    };
    let mut columns: Vec<(&str, ArrayRef)> = vec![
        (
            "text",
            Arc::new(StringArray::from_iter_values(rows().map(text))),
        ),
        (
            "kind",
            Arc::new(StringArray::from_iter_values(
                rows().map(|r| format!("kind {}", mixed(r) % 9)),
            )),
        ),
        (
            "maybe",
            Arc::new(Int64Array::from_iter(
                rows().map(|r| (r % 3 != 0).then_some(mixed(r) as i64)),
            )),
        ),
        (
            "number",
            Arc::new(Int64Array::from_iter_values(rows().map(|r| r as i64))),
        ),
    ];
    for (name, keeps) in FILTERS {
        let flags = rows().map(|r| keeps(r % ROWS) as i32);
        columns.push((name, Arc::new(Int32Array::from_iter_values(flags))));
    }
    let here = Location::folder(dir.path());
    let table = RecordBatch::try_from_iter(columns).unwrap();
    let writer = VertexWriter::new(wide(), here.clone()).with_options(options.clone());
    writer.write_table(&table).unwrap();
    let (there, store) = copied(&here);
    let here = VertexReader::open(wide(), dir.path()).unwrap();
    let there = VertexReader::open(wide(), there).unwrap();
    (dir, here, there, store)
}

/// The settings of [`settings`], each with one row group in a chunk and with several.
fn wide_settings() -> Vec<(usize, bool, WriterOptions)> {
    let mut all = Vec::new();
    for groups in [1, 4] {
        for index in [true, false] {
            let mut p = WriterProperties::builder()
                .set_max_row_group_row_count(Some(ROWS as usize / groups))
                .set_offset_index_disabled(!index);
            if !index {
                p = p.set_statistics_enabled(EnabledStatistics::Chunk);
            }
            let options = WriterOptions {
                parquet: p.build().into(),
                ..Default::default()
            };
            all.push((groups, index, options));
        }
    }
    all
}

/// The rows a filter keeps come in one round after the filter's columns, and of the others
/// only the pages that hold one of them, where the file says which these are.
#[test]
fn a_filter_costs_a_store_one_round_more_and_no_page_by_itself() {
    let chunks = CHUNKS as usize;
    for (groups, index, options) in wide_settings() {
        let how = format!("{groups} row groups, page index: {index}");
        let (_dir, here, there, store) = wide_graph(&options);
        // with one thread it reads file by file, as it does with a filter
        let there = there.with_threads(1);
        store.asked();
        let by_file = there.select(&COLUMNS, None).unwrap();
        let all = store.asked();
        let there = there.with_threads(usize::MAX);
        assert_eq!(there.select(&COLUMNS, None).unwrap(), by_file, "{how}");
        let together = store.asked();
        assert!(
            together.gets <= (1 + groups * COLUMNS.len()) * chunks && together.bytes <= all.bytes,
            "{how}: {together:?}, file by file {all:?}"
        );
        for (name, _) in FILTERS {
            let filter = property(name).eq(1);
            let there = there.select(&COLUMNS, Some(&filter)).unwrap();
            let asked = store.asked();
            assert_eq!(
                there,
                here.select(&COLUMNS, Some(&filter)).unwrap(),
                "{how}, {name}"
            );
            let what = format!("{how}, {name}: {asked:?}, without a filter {all:?}");
            let gets = match name {
                // the footer, and the filter's column in each row group
                "none" => (1 + groups) * chunks,
                "every" | "half" | "first_half" => all.gets + groups * chunks,
                // and what is more than a megabyte from the next
                _ => all.gets + (groups + 3) * chunks,
            };
            assert!(asked.gets <= gets, "{what}");
            assert!(asked.bytes <= all.bytes + (256 << 10) * chunks, "{what}");
            if index && matches!(name, "one" | "none" | "ends") {
                assert!(asked.bytes < all.bytes / 2, "{what}");
            }
            if name == "none" {
                assert!(asked.bytes < all.bytes / 20, "{what}");
            }
        }
    }
}
