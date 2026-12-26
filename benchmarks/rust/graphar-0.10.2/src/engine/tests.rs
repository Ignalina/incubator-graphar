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

//! //! Which calls the engine gets, and that its rows, files and errors are those of the way file by file.

use std::{
    cell::Cell,
    collections::BTreeMap,
    panic::{AssertUnwindSafe, catch_unwind},
    path::Path,
    sync::{Barrier, atomic::AtomicUsize},
    thread::ThreadId,
};

use arrow::compute::concat_batches;
use arrow_array::{
    ArrayRef, BooleanArray, Date32Array, Float32Array, Float64Array, Int32Array, Int64Array,
    ListArray, StringArray, TimestampMillisecondArray, types::Float32Type,
};
use bytes::Bytes;
use object_store::memory::InMemory;

use super::*;
use crate::{
    AdjListInfo, AdjListType, DST_INDEX_COL, DataType, EdgeInfo, EdgeReader, EdgeWriter, GraphInfo,
    LABEL_COL, Property, PropertyGroup, SRC_INDEX_COL, VertexInfo, VertexReader, VertexWriter,
    cores::tests::much,
    filter::Expr,
    storage::ChunkStore,
    writer::options::{WriterOptions, parquet::WriterProperties},
};

thread_local! {
    /// Whether calls of this thread give the engine every table with a byte or none, in the place
    /// of what is worth a run.
    pub(super) static RUN: Cell<Option<bool>> = const { Cell::new(None) };
    /// The runs that calls of this thread gave to the engine, and those that it declined.
    static RUNS: Cell<[usize; 2]> = const { Cell::new([0, 0]) };
}

/// A run was given to the engine, or declined by it.
pub(super) fn count(given: bool) {
    let [runs, declined] = RUNS.get();
    RUNS.set([runs + usize::from(given), declined + usize::from(!given)]);
}

/// What `f` gives when the engine gets every table (`true`), none, or what is worth a run (`None`).
pub(crate) fn with_runs<T>(run: Option<bool>, f: impl FnOnce() -> T) -> T {
    let before = RUN.replace(run);
    let got = f();
    RUN.set(before);
    got
}

/// The same, with the runs the engine was given and those of them it declined.
fn runs<T>(run: Option<bool>, f: impl FnOnce() -> T) -> (T, [usize; 2]) {
    RUNS.set([0, 0]);
    (with_runs(run, f), RUNS.get())
}

const LISTS: [AdjListType; 4] = [
    AdjListType::OrderedBySource,
    AdjListType::OrderedByDest,
    AdjListType::UnorderedBySource,
    AdjListType::UnorderedByDest,
];

fn numbers() -> impl FnMut(u64) -> u64 {
    let mut x = 0x9e37_79b9_7f4a_7c15u64;
    move |below| {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        x % below
    }
}

fn group(names: &[(&str, DataType)], file_type: FileType) -> PropertyGroup {
    let properties = names.iter().map(|(n, t)| Property::new(*n, t.clone()));
    PropertyGroup::new(properties.collect(), file_type)
}

/// Vertices with a column of every type, some with rows that have no value, one with none at all.
fn people(n: usize, chunk: u64) -> (VertexInfo, RecordBatch) {
    let mut next = numbers();
    let id = Int64Array::from_iter_values((0..n).map(|_| next(1 << 62) as i64));
    let int = Int32Array::from_iter((0..n).map(|i| (i % 5 > 0).then_some(i as i32 - 9)));
    let float = Float32Array::from_iter_values((0..n).map(|i| i as f32 / 3.0));
    let is = BooleanArray::from_iter((0..n).map(|i| (i % 7 > 0).then_some(i % 3 == 0)));
    let double = Float64Array::from_iter((0..n).map(|i| (i % 11 > 0).then_some(i as f64)));
    let names = (0..n).map(|i| (i % 4 > 0).then(|| format!("person {}", i % 1000)));
    let day = Date32Array::from_iter_values((0..n).map(|i| i as i32));
    let at = (0..n).map(|i| (i % 13 > 0).then_some(i as i64 * 1000));
    let none = Int64Array::from_iter((0..n).map(|_| None::<i64>));
    let vectors = (0..n).map(|i| Some((0..i % 4).map(|j| Some(j as f32)).collect::<Vec<_>>()));
    let labels = (0..n).map(|i| ["", "hot", "cold;hot"][i % 3]);
    let table = RecordBatch::try_from_iter([
        ("id", Arc::new(id) as ArrayRef),
        ("int", Arc::new(int)),
        ("float", Arc::new(float)),
        ("is", Arc::new(is)),
        ("double", Arc::new(double)),
        ("name", Arc::new(StringArray::from_iter(names))),
        ("day", Arc::new(day)),
        ("at", Arc::new(TimestampMillisecondArray::from_iter(at))),
        ("none", Arc::new(none)),
        (
            "text",
            Arc::new(StringArray::from_iter_values(
                (0..n).map(|i| format!("t{i}")),
            )),
        ),
        (
            "vector",
            Arc::new(ListArray::from_iter_primitive::<Float32Type, _, _>(vectors)),
        ),
        (LABEL_COL, Arc::new(StringArray::from_iter_values(labels))),
    ]);
    let mut info = VertexInfo::new("person", chunk)
        .with_property_group(group(
            &[
                ("id", DataType::Int64),
                ("int", DataType::Int32),
                ("float", DataType::Float),
            ],
            FileType::Parquet,
        ))
        .with_property_group(group(
            &[
                ("is", DataType::Bool),
                ("double", DataType::Double),
                ("name", DataType::String),
                ("day", DataType::Date),
                ("at", DataType::Timestamp),
                ("none", DataType::Int64),
            ],
            FileType::Parquet,
        ))
        .with_property_group(group(&[("text", DataType::String)], FileType::Csv))
        .with_property_group(group(
            &[("vector", DataType::List(Box::new(DataType::Float)))],
            FileType::Parquet,
        ));
    info.labels = vec!["hot".into(), "cold".into()];
    (info, table.unwrap())
}

/// Edges between `vertices` vertices; the last third of them has none.
fn knows(edges: usize, vertices: u64, chunks: (u64, u64)) -> (EdgeInfo, RecordBatch) {
    let mut next = numbers();
    let mut end = || {
        let ends = (0..edges).map(|_| next((vertices * 2 / 3).max(1)) as i64);
        Arc::new(Int64Array::from_iter_values(ends)) as ArrayRef
    };
    let (src, dst) = (end(), end());
    let weight = Float64Array::from_iter((0..edges).map(|i| (i % 9 > 0).then_some(i as f64)));
    let notes = (0..edges).map(|i| (i % 3 > 0).then(|| format!("note {}", i % 77)));
    let kind = Int32Array::from_iter_values((0..edges).map(|i| i as i32 % 5));
    let table = RecordBatch::try_from_iter([
        (SRC_INDEX_COL, src),
        (DST_INDEX_COL, dst),
        ("weight", Arc::new(weight) as ArrayRef),
        ("note", Arc::new(StringArray::from_iter(notes))),
        ("kind", Arc::new(kind)),
    ]);
    let (vertex_chunk, edge_chunk) = chunks;
    let mut info = EdgeInfo::new(
        "person",
        "knows",
        "person",
        edge_chunk,
        vertex_chunk,
        vertex_chunk,
        true,
    )
    .with_property_group(group(
        &[("weight", DataType::Double), ("note", DataType::String)],
        FileType::Parquet,
    ))
    .with_property_group(group(&[("kind", DataType::Int32)], FileType::Csv));
    for t in &LISTS {
        info = info.with_adj_list(AdjListInfo::new(t, FileType::Parquet));
    }
    (info, table.unwrap())
}

/// Every file of a place, with its bytes.
fn files(place: &Location) -> BTreeMap<String, Bytes> {
    let files = place.files("").unwrap().into_iter();
    let read = files.map(|f| (f.clone(), place.read(f).unwrap()));
    read.collect()
}

/// A folder and a store.
fn places(dir: &Path) -> [Location; 2] {
    let store = ChunkStore::new(Arc::new(InMemory::new()), "graphs/one");
    [Location::folder(dir), Location::from(store)]
}

/// The rows as one batch: the engine makes one a file, the readers of files more.
fn joined(read: Result<Vec<RecordBatch>>) -> Result<Option<RecordBatch>> {
    let batches = read?;
    let first = batches.first();
    let all = first.map(|first| concat_batches(&first.schema(), &batches).unwrap());
    Ok(all)
}

/// Both have the same rows, types and names, or both are an error.
#[track_caller]
fn same<T: PartialEq>(what: &str, got: Result<T>, want: Result<T>) {
    match (got, want) {
        (Ok(got), Ok(want)) => assert!(got == want, "{what}: not what the files have"),
        (Err(_), Err(_)) => {}
        (got, want) => panic!(
            "{what}: by the engine {:?}, by files {:?}",
            got.err(),
            want.err()
        ),
    }
}

/// Every read of whole tables of a vertex type by the engine and by one thread that reads file by
/// file. Returns the runs.
fn read_vertices(info: &VertexInfo, place: &Location) -> [usize; 2] {
    let reader = VertexReader::open(info.clone(), place.clone()).unwrap();
    let by_file = VertexReader::open(info.clone(), place.clone());
    let by_file = by_file.unwrap().with_threads(1);
    let mut all = [0, 0];
    let mut add = |[given, declined]: [usize; 2]| all = [all[0] + given, all[1] + declined];
    for group in &info.property_groups {
        let what = format!("{} {}", info.vertex_type, group.dir_name());
        let (got, did) = runs(Some(true), || reader.read_property_group(group));
        same(
            &what,
            joined(got),
            joined(by_file.read_property_group(group)),
        );
        add(did);
        for Property { name, .. } in &group.properties {
            let (got, did) = runs(Some(true), || reader.read_property(name));
            same(
                &format!("{what} {name}"),
                joined(got),
                joined(by_file.read_property(name)),
            );
            add(did);
        }
    }
    let what = format!("{} merged", info.vertex_type);
    let (got, did) = runs(Some(true), || reader.read_merged());
    same(&what, got, by_file.read_merged());
    add(did);
    let names = some_of_each(&info.property_groups);
    let what = format!("{} selected", info.vertex_type);
    let (got, did) = runs(Some(true), || reader.select(&names, None));
    same(&what, got, by_file.select(&names, None));
    add(did);
    // with a column that the engine does not read, and without
    let parquet = in_parquet(&info.property_groups);
    for names in [&names, &parquet] {
        let what = format!("{what}, given {names:?}");
        let given = |reader: &VertexReader| given_vertices(reader, names, None);
        let (got, did) = runs(Some(true), || given(&reader));
        let want = || Ok(with_rows((0..).zip(by_file.select(names, None)?)));
        same(&what, got, want());
        same(&format!("{what} by files"), given(&by_file), want());
        add(did);
    }
    all
}

/// Where a batch of a walk begins: the number of its list, and that of its first row in it.
type At = (u64, u64);

/// The rows of each chunk of `size` rows that a walk gives to its closure. A batch is a chunk, or
/// begins where the one before it ends.
fn given(
    size: u64,
    walk: impl FnOnce(&(dyn Fn(At, RecordBatch) -> Result<()> + Sync)) -> Result<()>,
) -> Result<Vec<(At, RecordBatch)>> {
    let all = Mutex::new(BTreeMap::new());
    walk(&|at, batch| {
        assert!(batch.num_rows() > 0, "nothing at {at:?}");
        let twice = all.lock().unwrap().insert(at, batch);
        assert!(twice.is_none(), "{at:?} twice");
        Ok(())
    })?;
    let mut chunks: BTreeMap<At, Vec<RecordBatch>> = BTreeMap::new();
    for ((list, first), batch) in all.into_inner().unwrap() {
        let its = chunks.entry((list, first / size)).or_default();
        let rows = its.iter().map(RecordBatch::num_rows);
        assert_eq!(first % size, rows.sum::<usize>() as u64, "{list} {first}");
        its.push(batch);
    }
    let whole = |(chunk, its)| Ok((chunk, joined(Ok(its))?.unwrap()));
    chunks.into_iter().map(whole).collect()
}

/// What [`VertexReader::for_each_batch`] gives of each vertex chunk.
fn given_vertices(
    people: &VertexReader,
    names: &[&str],
    filter: Option<&Expr>,
) -> Result<Vec<(u64, RecordBatch)>> {
    let walk = |f: &(dyn Fn(At, RecordBatch) -> Result<()> + Sync)| {
        people.for_each_batch(names, filter, |first, people| f((0, first), people))
    };
    let chunks = given(people.vertex_info().chunk_size, walk)?;
    let chunks = chunks
        .into_iter()
        .map(|((_, chunk), people)| (chunk, people));
    Ok(chunks.collect())
}

/// What [`EdgeReader::for_each_batch`] gives of each edge chunk, with the number of its vertex chunk.
fn given_edges(
    knows: &EdgeReader,
    t: &AdjListType,
    names: &[&str],
    filter: Option<&Expr>,
) -> Result<Vec<(At, RecordBatch)>> {
    let walk = |f: &(dyn Fn(At, RecordBatch) -> Result<()> + Sync)| {
        knows.for_each_batch(t, names, filter, f)
    };
    given(knows.edge_info().chunk_size, walk)
}

/// Two properties of each group that the engine reads.
fn in_parquet(groups: &[PropertyGroup]) -> Vec<&str> {
    let list = |p: &&Property| matches!(p.data_type, DataType::List(_));
    let groups = groups.iter().filter(|g| g.file_type == FileType::Parquet);
    let names = groups.flat_map(|g| g.properties.iter().filter(|p| !list(p)).take(2));
    names.map(|p| p.name.as_str()).collect()
}

/// The chunks that have rows.
fn with_rows<N>(chunks: impl Iterator<Item = (N, RecordBatch)>) -> Vec<(N, RecordBatch)> {
    chunks.filter(|(_, batch)| batch.num_rows() > 0).collect()
}

/// The last two properties of each group, the last one first and once more at the end.
fn some_of_each(groups: &[PropertyGroup]) -> Vec<&str> {
    let names = groups.iter().rev();
    let names = names.flat_map(|group| group.properties.iter().rev().take(2));
    let mut names: Vec<_> = names.map(|p| p.name.as_str()).collect();
    names.extend(names.first().copied());
    names
}

/// The same for a list of edges.
fn read_edges(info: &EdgeInfo, place: &Location, t: &AdjListType) -> [usize; 2] {
    let reader = EdgeReader::open(info.clone(), place.clone(), t).unwrap();
    let by_file = EdgeReader::open(info.clone(), place.clone(), t);
    let by_file = by_file.unwrap().with_threads(1);
    let what = format!("{} {t:?}", info.edge_type);
    let mut all = [0, 0];
    let mut add = |[given, declined]: [usize; 2]| all = [all[0] + given, all[1] + declined];
    let lists = |read: Result<Vec<(u64, Vec<RecordBatch>)>>| {
        let lists = read?.into_iter();
        let lists = lists.map(|(chunk, batches)| Ok((chunk, joined(Ok(batches))?)));
        lists.collect::<Result<Vec<_>>>()
    };
    let (got, did) = runs(Some(true), || reader.read_all_adj_lists(t));
    same(&what, lists(got), lists(by_file.read_all_adj_lists(t)));
    add(did);
    let (got, did) = runs(Some(true), || reader.read_csr(t));
    same(&format!("{what} csr"), got, by_file.read_csr(t));
    add(did);
    let names = some_of_each(&info.property_groups);
    let one_by_one = || {
        let chunks = 0..reader.vertex_chunk_count(t);
        let chunks = chunks.map(|chunk| by_file.select(t, chunk, &names, None));
        Ok(chunks.collect::<Result<Vec<_>>>()?.concat())
    };
    let (got, did) = runs(Some(true), || reader.select_all(t, &names, None));
    same(&format!("{what} selected"), got, one_by_one());
    let by_file_all = by_file.select_all(t, &names, None);
    same(&format!("{what} by files"), by_file_all, one_by_one());
    add(did);
    for names in [&names, &in_parquet(&info.property_groups)] {
        let what = format!("{what} given {names:?}");
        let given = |reader: &EdgeReader| given_edges(reader, t, names, None);
        let (got, did) = runs(Some(true), || given(&reader));
        let want = || {
            let chunks = 0..reader.vertex_chunk_count(t);
            let chunks = chunks.map(|chunk| {
                let edges = by_file.select(t, chunk, names, None)?;
                let numbered = (0..).zip(edges).map(move |(n, edges)| ((chunk, n), edges));
                Ok(with_rows(numbered))
            });
            Ok(chunks.collect::<Result<Vec<_>>>()?.concat())
        };
        same(&what, got, want());
        same(&format!("{what} by files"), given(&by_file), want());
        add(did);
    }
    for chunk in 0..reader.vertex_chunk_count(t) {
        let what = format!("{what} {chunk}");
        let (got, did) = runs(Some(true), || reader.read_adj_list(t, chunk));
        same(&what, joined(got), joined(by_file.read_adj_list(t, chunk)));
        add(did);
        let (got, did) = runs(Some(true), || reader.select(t, chunk, &names, None));
        let want = by_file.select(t, chunk, &names, None);
        same(&format!("{what} selected"), got, want);
        add(did);
        for group in &info.property_groups {
            let (got, did) = runs(Some(true), || reader.read_property_group(t, group, chunk));
            let want = by_file.read_property_group(t, group, chunk);
            same(
                &format!("{what} {}", group.dir_name()),
                joined(got),
                joined(want),
            );
            add(did);
        }
    }
    all
}

/// Small files and large ones, in a folder and on a store: the engine writes the bytes that one
/// thread writes file by file, and reads the rows that it reads.
#[test]
fn a_graph_by_the_engine_is_that_file_by_file() {
    for (rows, vertex_chunk, edges, edge_chunk) in [
        (0, 10, 0, 10),
        (1, 10, 1, 10),
        (1000, 300, 5000, 64),
        (700_000, 600_000, 1_100_000, 1 << 20),
    ] {
        let dir = tempfile::tempdir().unwrap();
        for (n, place) in places(dir.path()).into_iter().enumerate() {
            let one = tempfile::tempdir().unwrap();
            let one = Location::folder(one.path());
            let (info, table) = people(rows, vertex_chunk);
            let writer = VertexWriter::new(info.clone(), place.clone());
            let (written, did) = runs(Some(true), || writer.write_table(&table));
            assert_eq!(
                (written.unwrap(), did),
                (rows as u64, [usize::from(rows > 0), 0])
            );
            let by_file = VertexWriter::new(info.clone(), one.clone()).with_threads(1);
            by_file.write_table(&table).unwrap();

            let (list, table) = knows(edges, rows as u64, (vertex_chunk, edge_chunk));
            for t in &LISTS {
                let writer = EdgeWriter::new(list.clone(), place.clone(), t.clone());
                let (written, did) = runs(Some(true), || writer.write_table(&table, rows as u64));
                // offsets are files too, also of a vertex chunk without an edge
                let given = usize::from(edges > 0 || rows > 0 && t.is_ordered());
                assert_eq!((written.unwrap(), did), (edges as u64, [given, 0]));
                let by_file = EdgeWriter::new(list.clone(), one.clone(), t.clone());
                let by_file = by_file.with_threads(1);
                by_file.write_table(&table, rows as u64).unwrap();
            }
            assert!(files(&place) == files(&one), "{rows} rows, place {n}");

            let did = read_vertices(&info, &place);
            // Two groups and their columns; the vectors and their column, declined; all together,
            // merged and selected: declined with the vectors, read without them; and given without
            // these and the group in CSV.
            let given = [2 + 9 + 2 + 2 * 2 + 1, 2 + 2];
            let nothing = [0, 0];
            assert_eq!(
                did,
                if rows > 0 { given } else { nothing },
                "{rows} rows, place {n}"
            );
            for t in &LISTS {
                let [given, declined] = read_edges(&list, &place, t);
                assert_eq!((given > 0, declined), (edges > 0, 0), "{rows} rows, {t:?}");
            }
        }
    }
}

/// Every table of the upstream test data.
#[test]
fn the_upstream_data_by_the_engine_is_that_file_by_file() {
    let Some(root) = crate::tests::upstream_testing_dir() else {
        return;
    };
    let (mut folders, mut tables, mut given) = (vec![root], [0, 0], 0);
    while let Some(folder) = folders.pop() {
        for entry in std::fs::read_dir(&folder).unwrap() {
            let path = entry.unwrap().path();
            if path.is_dir() {
                folders.push(path);
                continue;
            }
            let graph = path.to_string_lossy().ends_with(".graph.yml");
            let Some(graph) = graph.then(|| GraphInfo::load(&path).ok()).flatten() else {
                continue;
            };
            let place = Location::folder(&folder);
            for info in graph.all_vertex_infos(&folder).unwrap_or_default() {
                if VertexReader::open(info.clone(), place.clone()).is_ok() {
                    given += read_vertices(&info, &place)[0];
                    tables[0] += 1;
                }
            }
            for info in graph.all_edge_infos(&folder).unwrap_or_default() {
                for list in &info.adj_lists {
                    let Ok(t) = list.adj_list_type() else {
                        continue;
                    };
                    if EdgeReader::open(info.clone(), place.clone(), &t).is_ok() {
                        given += read_edges(&info, &place, &t)[0];
                        tables[1] += 1;
                    }
                }
            }
        }
    }
    assert!(
        tables[0] > 3 && tables[1] > 3 && given > 10,
        "{tables:?} {given}"
    );
}

/// In a folder a small table and a call for one thread are read and written file by file, and no
/// threads are kept for them.
#[test]
fn the_engine_gets_the_large_tables() {
    for (rows, large) in [(1000, false), (700_000, true)] {
        let dir = tempfile::tempdir().unwrap();
        let place = Location::folder(dir.path());
        let (info, table) = people(rows, 200_000);
        for (threads, given) in [(Some(1), false), (None, large), (Some(3), large)] {
            let place = Location::folder(dir.path());
            let mut writer = VertexWriter::new(info.clone(), place.clone());
            let mut reader = VertexReader::new(info.clone(), place.clone(), rows as u64);
            if let Some(threads) = threads {
                writer = writer.with_threads(threads);
                reader = reader.with_threads(threads);
            }
            let (_, did) = runs(None, || writer.write_table(&table).unwrap());
            assert_eq!(
                did,
                [usize::from(given), 0],
                "write {rows} rows, {threads:?}"
            );
            let group = &info.property_groups[0];
            let (_, did) = runs(None, || reader.read_property_group(group).unwrap());
            assert_eq!(
                did,
                [usize::from(given), 0],
                "read {rows} rows, {threads:?}"
            );
            assert_eq!(place.cores().started(), given);
        }
        assert!(!place.cores().started());
    }
}

/// On a store it gets every table of more than one file, as all of these are asked for at the same
/// time then, and not as many as there are threads.
#[test]
fn on_a_store_the_engine_gets_the_tables_of_several_files() {
    for (rows, files) in [(100, 1), (1000, 4)] {
        let (info, table) = people(rows, 300);
        for threads in [None, Some(3), Some(1)] {
            let store = ChunkStore::new(Arc::new(InMemory::new()), "graphs/one");
            let place = Location::from(store);
            let mut writer = VertexWriter::new(info.clone(), place.clone());
            let mut reader = VertexReader::new(info.clone(), place.clone(), rows as u64);
            if let Some(threads) = threads {
                writer = writer.with_threads(threads);
                reader = reader.with_threads(threads);
            }
            // the property groups and the labels are a file or more each
            let several = usize::from(threads != Some(1));
            let (_, did) = runs(None, || writer.write_table(&table).unwrap());
            assert_eq!(did, [several, 0], "write {files} chunks, {threads:?}");
            let group = &info.property_groups[0];
            let (_, did) = runs(None, || reader.read_property_group(group).unwrap());
            let given = if files > 1 { several } else { 0 };
            assert_eq!(did, [given, 0], "read {files} files, {threads:?}");
        }
    }
}

/// While the engine or its threads have other work, and from inside a job on them, a table is read
/// file by file: the same rows, and nobody waits.
#[test]
fn a_call_that_finds_the_engine_at_work_goes_file_by_file() {
    let dir = tempfile::tempdir().unwrap();
    let place = Location::folder(dir.path());
    let (info, table) = people(1000, 100);
    VertexWriter::new(info.clone(), place.clone())
        .write_table(&table)
        .unwrap();
    let group = &info.property_groups[1];
    let reader = VertexReader::open(info.clone(), place.clone()).unwrap();
    let read = || joined(reader.read_property_group(group)).unwrap();
    let (want, did) = runs(Some(true), read);
    assert_eq!(did, [1, 0]);

    // another call has it
    let engine = place.cores().engine();
    let taken = engine.engine.lock().unwrap();
    let (got, did) = runs(Some(true), read);
    assert!(got == want);
    assert_eq!(did, [0, 0]);
    drop(taken);

    // another call has the threads
    let (begun, done) = (Barrier::new(2), Barrier::new(2));
    std::thread::scope(|scope| {
        scope.spawn(|| {
            let job = |i| {
                if i == 0 {
                    begun.wait();
                    done.wait();
                }
                Ok(())
            };
            place.cores().par_map(much(2), None, job).unwrap();
        });
        begun.wait();
        let (got, did) = runs(Some(true), read);
        done.wait();
        assert!(got == want);
        assert_eq!(did, [1, 1]);
    });

    // this call is part of a job on them
    let inside = place
        .cores()
        .par_map(much(20), None, |_| Ok(runs(Some(true), read)));
    for (got, did) in inside.unwrap() {
        assert!(got == want);
        assert_eq!(did, [0, 0]);
    }

    // a panic in a call that had it takes it from nobody
    let panic = catch_unwind(AssertUnwindSafe(|| {
        let _taken = engine.engine.lock().unwrap();
        panic!("in a run");
    }));
    assert!(panic.is_err() && engine.engine.is_poisoned());
    let (got, did) = runs(Some(true), read);
    assert!(got == want);
    assert_eq!(did, [1, 0]);
}

/// Callers on clones of one location at the same time, each with its answer.
#[test]
fn many_callers_have_their_answers() {
    let dir = tempfile::tempdir().unwrap();
    let place = Location::folder(dir.path());
    let (info, table) = people(50_000, 7000);
    VertexWriter::new(info.clone(), place.clone())
        .write_table(&table)
        .unwrap();
    let reader = VertexReader::open(info.clone(), place.clone()).unwrap();
    let want = reader.read_merged().unwrap();
    let given = std::thread::scope(|scope| {
        let callers = (0..6).map(|_| {
            let (info, place, want) = (info.clone(), place.clone(), &want);
            scope.spawn(move || {
                let reader = VertexReader::open(info, place).unwrap();
                let runs = (0..10).map(|_| {
                    let (got, [given, _]) = runs(Some(true), || reader.read_merged().unwrap());
                    assert!(got == *want);
                    given
                });
                runs.sum::<usize>()
            })
        });
        let callers: Vec<_> = callers.collect();
        callers
            .into_iter()
            .map(|c| c.join().unwrap())
            .sum::<usize>()
    });
    assert!(given > 0);
}

/// A file with other rows than it must have, one that is cut off and one that is not there: the
/// error is that of the read file by file.
#[test]
fn a_wrong_file_is_the_same_error() {
    let dir = tempfile::tempdir().unwrap();
    let place = Location::folder(dir.path());
    let (info, table) = people(1000, 300);
    let (list, edges) = knows(5000, 1000, (300, 64));
    let t = AdjListType::OrderedBySource;
    let write = || {
        let people = VertexWriter::new(info.clone(), place.clone());
        people.write_table(&table).unwrap();
        let knows = EdgeWriter::new(list.clone(), place.clone(), t.clone());
        knows.write_table(&edges, 1000).unwrap();
    };
    let group = &info.property_groups[0];
    let vertex = |i| dir.path().join(info.chunk_path(group, i));
    let edge = |i| dir.path().join(list.adj_list_chunk_path(&t, 0, i).unwrap());
    let offset = |i| dir.path().join(list.offset_chunk_path(&t, i).unwrap());
    type Wrong<'a> = (&'a str, Box<dyn Fn() + 'a>);
    let copy = |from, to| std::fs::copy(from, to).map(drop).unwrap();
    let cut = |path: std::path::PathBuf| {
        let bytes = std::fs::read(&path).unwrap();
        std::fs::write(path, &bytes[..bytes.len() / 2]).unwrap();
    };
    let wrong: [Wrong; 7] = [
        (
            "the last vertex chunk in the place of the second",
            Box::new(|| copy(vertex(3), vertex(1))),
        ),
        ("a cut vertex chunk", Box::new(|| cut(vertex(2)))),
        (
            "no vertex chunk",
            Box::new(|| std::fs::remove_file(vertex(2)).unwrap()),
        ),
        (
            "the offsets in the place of edges",
            Box::new(|| copy(offset(1), edge(0))),
        ),
        ("a cut edge chunk", Box::new(|| cut(edge(1)))),
        (
            "no edge chunk",
            Box::new(|| std::fs::remove_file(edge(1)).unwrap()),
        ),
        (
            "the last offsets in the place of the first",
            Box::new(|| copy(offset(3), offset(0))),
        ),
    ];
    for (what, make) in wrong {
        write();
        make();
        let errors = [None, Some(1)].map(|threads| {
            let mut people = VertexReader::open(info.clone(), place.clone()).unwrap();
            let mut knows = EdgeReader::open(list.clone(), place.clone(), &t).unwrap();
            if let Some(threads) = threads {
                people = people.with_threads(threads);
                knows = knows.with_threads(threads);
            }
            let read = || {
                let group = people.read_property_group(group).map(drop);
                [
                    group,
                    people.select(&["int", "id"], None).map(drop),
                    knows.read_csr(&t).map(drop),
                    knows.read_all_adj_lists(&t).map(drop),
                    knows.select_all(&t, &["note"], None).map(drop),
                    people.for_each_batch(&["int", "id"], None, |_, _| Ok(())),
                    knows.for_each_batch(&t, &["note"], None, |_, _| Ok(())),
                ]
            };
            let (read, _) = runs(Some(true), read);
            read.map(|read| read.err().map(|e| e.to_string()))
        });
        let [by_engine, by_file] = errors;
        assert!(by_file.iter().any(Option::is_some), "{what}: no error");
        for (got, want) in by_engine.iter().zip(&by_file) {
            // the engine puts the file before what the Parquet crate says
            let cut = what.starts_with("a cut");
            assert!(
                got == want || cut && got.is_some() == want.is_some(),
                "{what}: {got:?}, {want:?}"
            );
        }
    }
}

/// A graph of small chunks in a folder: its people, and who knows whom by source.
fn small(dir: &Path) -> (VertexReader, EdgeReader) {
    let place = Location::folder(dir);
    let (info, table) = people(1000, 30);
    let writer = VertexWriter::new(info.clone(), place.clone());
    writer.write_table(&table).unwrap();
    let (list, table) = knows(5000, 1000, (30, 16));
    let writer = EdgeWriter::new(list.clone(), place.clone(), BY_SOURCE);
    writer.write_table(&table, 1000).unwrap();
    let people = VertexReader::open(info, place.clone()).unwrap();
    (people, EdgeReader::open(list, place, &BY_SOURCE).unwrap())
}

const BY_SOURCE: AdjListType = AdjListType::OrderedBySource;

/// A large chunk is given by its row groups, those of all its files together: every row once, and the
/// index goes on from one batch to the next.
#[test]
fn a_large_chunk_is_given_in_several_batches() {
    let dir = tempfile::tempdir().unwrap();
    for place in places(dir.path()) {
        let options = || {
            let groups = WriterProperties::builder().set_max_row_group_row_count(Some(50_000));
            WriterOptions::default().with_parquet(groups.build())
        };
        let (info, table) = people(400_000, 300_000);
        let writer = VertexWriter::new(info.clone(), place.clone()).with_options(options());
        writer.write_table(&table).unwrap();
        let (list, table) = knows(900_000, 400_000, (400_000, 600_000));
        let writer = EdgeWriter::new(list.clone(), place.clone(), BY_SOURCE);
        let writer = writer.with_options(options());
        writer.write_table(&table, 400_000).unwrap();
        let people = VertexReader::open(info, place.clone()).unwrap();
        let knows = EdgeReader::open(list, place, &BY_SOURCE).unwrap();
        // the last chunk of each is a small file
        for (run, vertices, edges) in [(true, [6, 1], [12, 1]), (false, [1, 1], [1, 1])] {
            let seen = Mutex::new([[0; 2]; 2]);
            let count = |kind: usize, chunk: u64| {
                seen.lock().unwrap()[kind][chunk as usize] += 1;
                Ok(())
            };
            // of two files of a chunk
            let names = ["double", "id"];
            let walk = || {
                people.for_each_batch(&names, None, |first, _| count(0, first / 300_000))?;
                let of_edges = |(_, first), _| count(1, first / 600_000);
                knows.for_each_batch(&BY_SOURCE, &["note"], None, of_edges)
            };
            let (walked, did) = runs(Some(run), walk);
            walked.unwrap();
            assert_eq!(did, [2 * usize::from(run), 0]);
            assert_eq!(seen.into_inner().unwrap(), [vertices, edges]);
            let got = with_runs(Some(run), || given_vertices(&people, &names, None)).unwrap();
            let all = people.select(&names, None).unwrap();
            assert!(got.into_iter().map(|(_, people)| people).eq(all));
            let got = with_runs(Some(run), || {
                given_edges(&knows, &BY_SOURCE, &["note"], None)
            });
            let all = knows.select_all(&BY_SOURCE, &["note"], None).unwrap();
            assert!(got.unwrap().into_iter().map(|(_, edges)| edges).eq(all));
        }
    }
}

/// With a filter the rows that it keeps are given, and a chunk of which it keeps nothing is not.
#[test]
fn a_filter_keeps_rows_of_the_chunks_that_are_given() {
    let dir = tempfile::tempdir().unwrap();
    let (people, knows) = small(dir.path());
    for filter in [
        crate::property("int").lt(100),
        crate::property("int").lt(-1000),
    ] {
        let got = given_vertices(&people, &["id"], Some(&filter)).unwrap();
        let all = people.select(&["id"], Some(&filter)).unwrap();
        assert!(got == with_rows((0..).zip(all)));
    }
    let filter = crate::property(SRC_INDEX_COL).lt(200);
    let got = given_edges(&knows, &BY_SOURCE, &["note"], Some(&filter)).unwrap();
    let all = knows.select_all(&BY_SOURCE, &["note"], Some(&filter));
    let all = with_rows((0..).zip(all.unwrap()));
    assert!(!all.is_empty());
    let batches = |chunks: Vec<RecordBatch>| concat_batches(&chunks[0].schema(), &chunks).unwrap();
    let got: Vec<_> = got.into_iter().map(|(_, edges)| edges).collect();
    let all: Vec<_> = all.into_iter().map(|(_, edges)| edges).collect();
    assert!(batches(got) == batches(all));
}

/// The error of the closure is the error of the walk and ends it, and a panic goes on in the caller.
#[test]
fn an_error_of_the_closure_ends_the_walk() {
    let dir = tempfile::tempdir().unwrap();
    let (people, knows) = small(dir.path());
    let chunks = given_edges(&knows, &BY_SOURCE, &[], None).unwrap();
    let chunks = chunks.len();
    for run in [true, false] {
        let calls = AtomicUsize::new(0);
        let (walked, did) = runs(Some(run), || {
            knows.for_each_batch(&BY_SOURCE, &[], None, |_, _| {
                match calls.fetch_add(1, Relaxed) {
                    3.. => Err(GraphArError::Other("enough".into())),
                    _ => Ok(()),
                }
            })
        });
        assert_eq!(walked.unwrap_err().to_string(), "enough");
        assert_eq!(did, [usize::from(run), 0]);
        let calls = calls.into_inner();
        assert!(
            (4..=chunks).contains(&calls) && (!run || calls < chunks),
            "{calls} of {chunks}"
        );
        let panic = catch_unwind(AssertUnwindSafe(|| {
            let walk = || people.for_each_batch(&["id"], None, |n, _| panic!("from {n}"));
            with_runs(Some(run), walk)
        }));
        let said = panic.unwrap_err().downcast::<String>().unwrap();
        assert!(said.starts_with("from "), "{said}");
        // the next call has the engine as before
        let (got, did) = runs(Some(run), || given_vertices(&people, &["id"], None));
        assert_eq!((got.unwrap().len(), did), (34, [usize::from(run), 0]));
    }
}

/// The closure can read from the same location: file by file, for the engine is at this work.
#[test]
fn the_closure_can_read_from_the_same_place() {
    let dir = tempfile::tempdir().unwrap();
    let (people, knows) = small(dir.path());
    let want = joined(people.select(&["id"], None)).unwrap();
    for run in [true, false] {
        let found = AtomicUsize::new(0);
        let walk = || {
            knows.for_each_batch(&BY_SOURCE, &["note"], None, |(vertex_chunk, _), edges| {
                let got = with_runs(Some(run), || people.select(&["id"], None));
                assert!(joined(got)? == want);
                let list = knows.read_adj_list(&BY_SOURCE, vertex_chunk)?;
                assert!(list.iter().map(RecordBatch::num_rows).sum::<usize>() >= edges.num_rows());
                found.fetch_add(edges.num_rows(), Relaxed);
                Ok(())
            })
        };
        with_runs(Some(run), walk).unwrap();
        assert_eq!(found.into_inner(), 5000);
    }
}

/// A walk of one thread is done by the caller, in the order of the chunks.
#[test]
fn a_walk_of_one_thread_is_the_callers() {
    let dir = tempfile::tempdir().unwrap();
    let (people, knows) = small(dir.path());
    let seen: Mutex<Vec<(At, ThreadId)>> = Mutex::default();
    let note = |number| {
        let thread = std::thread::current().id();
        seen.lock().unwrap().push((number, thread));
        Ok(())
    };
    let (walked, did) = runs(Some(true), || {
        let people = people.with_threads(1);
        people.for_each_batch(&["id"], None, |first, _| note((0, first)))?;
        knows
            .with_threads(1)
            .for_each_batch(&BY_SOURCE, &[], None, |at, _| note(at))
    });
    walked.unwrap();
    assert_eq!(did, [0, 0]);
    let seen = seen.into_inner().unwrap();
    assert!(
        seen.iter()
            .all(|(_, thread)| *thread == std::thread::current().id())
    );
    let (people, edges) = seen.split_at(34);
    let in_order = |its: &[(At, ThreadId)]| its.is_sorted_by_key(|(at, _)| *at);
    assert!(in_order(people) && in_order(edges) && edges.len() > 100);
}
