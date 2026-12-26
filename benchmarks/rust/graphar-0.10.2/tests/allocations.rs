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
//! What the readers and writers allocate: a bound for each place that once made an allocation
//! per row, or a copy of a whole table, file or chunk. The bounds are far above what is
//! measured and far below what the copy costs, so they do not depend on the machine.

#![cfg(feature = "spec")]

use std::{
    alloc::{GlobalAlloc, Layout, System},
    cell::Cell,
    sync::{
        Arc, Mutex, MutexGuard,
        atomic::{AtomicUsize, Ordering::SeqCst},
    },
};

use arrow_array::{
    ArrayRef, BooleanArray, Int64Array, RecordBatch, StringArray,
    builder::{ListBuilder, StringBuilder},
};
use graphar::{
    AdjListInfo, AdjListType, DST_INDEX_COL, DataType, Edge, EdgeInfo, EdgeReader, EdgeWriter,
    EdgesBuilder, FileType, LABEL_COL, Location, Property, PropertyGroup, PropertyValue,
    SRC_INDEX_COL, VertexInfo, VertexReader, VertexWriter, storage::ChunkStore,
};

struct Counting;

static COUNT: AtomicUsize = AtomicUsize::new(0);
static BYTES: AtomicUsize = AtomicUsize::new(0);
static LIVE: AtomicUsize = AtomicUsize::new(0);
static PEAK: AtomicUsize = AtomicUsize::new(0);

thread_local! {
    /// The bytes this thread has allocated.
    static HERE: Cell<usize> = const { Cell::new(0) };
}

fn taken(bytes: usize) {
    COUNT.fetch_add(1, SeqCst);
    BYTES.fetch_add(bytes, SeqCst);
    HERE.set(HERE.get() + bytes);
    PEAK.fetch_max(LIVE.fetch_add(bytes, SeqCst) + bytes, SeqCst);
}

// SAFETY: every call goes to the system allocator as it came.
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        taken(layout.size());
        unsafe { System.alloc(layout) }
    }
    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        taken(layout.size());
        unsafe { System.alloc_zeroed(layout) }
    }
    unsafe fn dealloc(&self, at: *mut u8, layout: Layout) {
        LIVE.fetch_sub(layout.size(), SeqCst);
        unsafe { System.dealloc(at, layout) }
    }
    unsafe fn realloc(&self, at: *mut u8, layout: Layout, size: usize) -> *mut u8 {
        taken(size);
        LIVE.fetch_sub(layout.size(), SeqCst);
        unsafe { System.realloc(at, layout, size) }
    }
}

#[global_allocator]
static ALL: Counting = Counting;

/// One test at a time: the counts are those of the whole process.
fn alone() -> MutexGuard<'static, ()> {
    static ONE: Mutex<()> = Mutex::new(());
    ONE.lock().unwrap_or_else(|e| e.into_inner())
}

#[derive(Debug)]
struct Cost {
    /// The number of allocations.
    count: usize,
    /// Their bytes, all together.
    bytes: usize,
    /// The most bytes held at the same time.
    peak: usize,
}

fn cost<R>(work: impl FnOnce() -> R) -> (R, Cost) {
    let (count, bytes, live) = (COUNT.load(SeqCst), BYTES.load(SeqCst), LIVE.load(SeqCst));
    PEAK.store(live, SeqCst);
    let done = work();
    let cost = Cost {
        count: COUNT.load(SeqCst) - count,
        bytes: BYTES.load(SeqCst) - bytes,
        peak: PEAK.load(SeqCst).saturating_sub(live),
    };
    (done, cost)
}

const MIB: usize = 1 << 20;
const T: AdjListType = AdjListType::OrderedBySource;

fn knows(edge_chunk: u64, property: Property) -> EdgeInfo {
    EdgeInfo::new("person", "knows", "person", edge_chunk, 4096, 4096, true)
        .with_adj_list(AdjListInfo {
            ordered: true,
            aligned_by: "src".into(),
            file_type: FileType::Parquet,
            prefix: None,
        })
        .with_property_group(PropertyGroup::new(vec![property], FileType::Parquet))
}

fn labelled(size: u64) -> VertexInfo {
    VertexInfo::new("person", size)
        .with_labels(["admin", "guest"])
        .with_property_group(PropertyGroup::new(
            vec![Property::new("id", DataType::Int64)],
            FileType::Parquet,
        ))
}

/// `rows` vertices, every second an admin, every third a guest.
fn people(rows: i64) -> RecordBatch {
    let mut labels = ListBuilder::new(StringBuilder::new());
    for v in 0..rows {
        for (every, label) in [(2, "admin"), (3, "guest")] {
            if v % every == 0 {
                labels.values().append_value(label);
            }
        }
        labels.append(true);
    }
    RecordBatch::try_from_iter([
        (
            "id",
            Arc::new(Int64Array::from_iter_values(0..rows)) as ArrayRef,
        ),
        (LABEL_COL, Arc::new(labels.finish())),
    ])
    .unwrap()
}

#[test]
fn a_property_of_an_edge_takes_the_room_of_one() {
    let _alone = alone();
    // so few bytes that one allocation of another thread would be too many: only those of this one
    let before = HERE.get();
    let edge = Edge::new(1, 2).add_property("w".to_string(), PropertyValue::Int64(3));
    let bytes = HERE.get() - before;
    let room = size_of::<(String, PropertyValue)>();
    assert!(
        (room..=room + 16).contains(&bytes),
        "{bytes} bytes, a property takes {room}"
    );
    let edge = edge.add_property("x", PropertyValue::Int64(4));
    assert_eq!(edge.properties().count(), 2);
}

#[test]
fn the_checks_of_a_builder_allocate_nothing_per_value() {
    let _alone = alone();
    let rows = 50_000;
    let dir = tempfile::tempdir().unwrap();
    let info = knows(rows, Property::new("w", DataType::Int64));
    let mut builder = EdgesBuilder::new(info, dir.path(), T, 4096);
    for e in 0..rows as i64 {
        builder.add_edge(Edge::new(e % 4096, e % 97).add_property("w", PropertyValue::Int64(e)));
    }
    let (done, dump) = cost(|| builder.dump());
    done.unwrap();
    assert!(dump.count < rows as usize / 2, "{dump:?} for {rows} edges");
}

#[test]
fn labels_are_written_and_tested_without_an_allocation_per_vertex() {
    let _alone = alone();
    let rows = 50_000;
    let dir = tempfile::tempdir().unwrap();
    let table = people(rows);
    let writer = VertexWriter::new(labelled(1 << 16), dir.path());
    let (done, write) = cost(|| writer.write_table(&table));
    done.unwrap();
    assert!(write.count < rows as usize / 2, "{write:?}");

    let reader = VertexReader::open(labelled(1 << 16), dir.path()).unwrap();
    let guests = || {
        let all = reader.vertices();
        all.iter()
            .filter(|v| v.as_ref().unwrap().has_label("guest").unwrap())
            .count()
    };
    let (found, walk) = cost(guests);
    assert_eq!(found, rows as usize / 3 + 1);
    assert!(walk.count < rows as usize / 2, "{walk:?}");
}

/// The labels of one vertex do not cost those of its whole chunk.
#[test]
fn the_labels_of_a_vertex_are_one_row() {
    let _alone = alone();
    let rows = 1 << 20;
    let dir = tempfile::tempdir().unwrap();
    let names: Vec<String> = (0..8).map(|l| format!("label{l}")).collect();
    let info = VertexInfo::new("person", rows).with_labels(names.clone());
    let columns = names.iter().enumerate().map(|(l, name)| {
        let has = (0..rows).map(|v| Some((v >> l) & 1 == 1));
        (name, Arc::new(BooleanArray::from_iter(has)) as ArrayRef)
    });
    let chunk = dir.path().join(info.label_chunk_path(0));
    std::fs::create_dir_all(chunk.parent().unwrap()).unwrap();
    let table = RecordBatch::try_from_iter(columns).unwrap();
    graphar::io::write_chunk(&chunk, &[table], &FileType::Parquet).unwrap();
    let reader = VertexReader::new(info, dir.path(), rows);
    let (got, one) = cost(|| reader.labels_of(0b1010_0001));
    assert_eq!(got.unwrap(), ["label0", "label5", "label7"]);
    let (_, whole) = cost(|| reader.read_label_chunk(0).unwrap());
    assert!(one.bytes < whole.bytes / 2, "{one:?}, the chunk {whole:?}");
}

/// The edges of one vertex are read where the offsets say, not looked for in the chunk.
#[test]
fn the_edges_of_a_vertex_do_not_cost_those_of_its_chunk() {
    let _alone = alone();
    let rows = 1 << 20;
    let dir = tempfile::tempdir().unwrap();
    let info = knows(rows as u64, Property::new("w", DataType::Int64));
    let ids = |f: fn(i64) -> i64| -> ArrayRef {
        Arc::new(Int64Array::from_iter_values((0..rows).map(f)))
    };
    let table = RecordBatch::try_from_iter([
        (SRC_INDEX_COL, ids(|e| e / 256)),
        (DST_INDEX_COL, ids(|e| e * 7919 % 4096)),
        ("w", ids(|e| e)),
    ])
    .unwrap();
    let writer = EdgeWriter::new(info.clone(), dir.path(), T);
    writer.write_table(&table, 4096).unwrap();
    let reader = EdgeReader::open(info, dir.path(), &T).unwrap();
    let of = |v: u64| {
        let edges = reader.edges(&T).unwrap().source(v);
        let mut got: Vec<i64> = edges
            .iter()
            .map(|e| e.unwrap().get::<i64>("w").unwrap().unwrap())
            .collect();
        got.sort_unstable();
        got
    };
    assert_eq!(of(17), (17 * 256..18 * 256).collect::<Vec<i64>>());
    let (got, cost) = cost(|| of(2000));
    assert_eq!(got, (2000 * 256..2001 * 256).collect::<Vec<i64>>());
    // the column of the sources alone is 8 MiB
    assert!(cost.bytes < 4 * MIB, "{cost:?}");
}

/// 40000 edges with a text of 512 bytes each: 20 MB.
fn heavy(order: impl Fn(i64) -> i64) -> RecordBatch {
    let text = "x".repeat(512);
    let ids = |f: &dyn Fn(i64) -> i64| -> ArrayRef {
        Arc::new(Int64Array::from_iter_values((0..40_000).map(f)))
    };
    RecordBatch::try_from_iter([
        (SRC_INDEX_COL, ids(&|e| order(e) / 10)),
        (DST_INDEX_COL, ids(&|e| order(e) % 10)),
        (
            "text",
            Arc::new(StringArray::from_iter_values(
                (0..40_000).map(|_| text.as_str()),
            )),
        ),
    ])
    .unwrap()
}

#[test]
fn a_table_is_not_copied_to_be_written() {
    let _alone = alone();
    let text = || Property::new("text", DataType::String);
    // in order it is written as it is, one edge chunk for all of it
    let (table, dir) = (heavy(|e| e), tempfile::tempdir().unwrap());
    let writer = EdgeWriter::new(knows(40_000, text()), dir.path(), T).with_threads(1);
    let (done, in_order) = cost(|| writer.write_table(&table, 4096));
    assert_eq!(done.unwrap(), 40_000);
    assert!(in_order.peak < 10 * MIB, "in order: {in_order:?}");
    // in another order the list is sorted once, and each file takes its rows of the table
    let (table, dir) = (heavy(|e| e * 7919 % 40_000), tempfile::tempdir().unwrap());
    let writer = EdgeWriter::new(knows(4000, text()), dir.path(), T).with_threads(1);
    let (done, sorted) = cost(|| writer.write_table(&table, 4096));
    assert_eq!(done.unwrap(), 40_000);
    assert!(sorted.peak < 10 * MIB, "sorted: {sorted:?}");
}

#[test]
fn a_file_that_is_ready_is_not_copied_on_its_way() {
    let _alone = alone();
    let from = tempfile::tempdir().unwrap();
    std::fs::write(from.path().join("ready"), vec![7; 32 * MIB]).unwrap();
    let from = Location::folder(from.path());
    let info = labelled(4);
    let group = &info.property_groups[0];
    let dir = tempfile::tempdir().unwrap();
    let folder = VertexWriter::new(info.clone(), dir.path());
    let (done, put) = cost(|| folder.put_chunk(&from, "ready", group, 0));
    done.unwrap();
    assert!(put.bytes < 40 * MIB, "to a folder: {put:?}");
    let memory = ChunkStore::new(Arc::new(object_store::memory::InMemory::new()), "");
    let store = VertexWriter::new(info.clone(), memory);
    let (done, put) = cost(|| store.put_chunk(&from, "ready", group, 0));
    done.unwrap();
    // the file, and the copy the store in memory makes of the parts
    assert!(put.bytes < 72 * MIB, "to a store: {put:?}");
}

/// Files of GraphAr C++ have a dictionary of up to 1 MiB in a column of ids. It is read once and
/// kept: a lookup after the first takes the room of the page it reads.
#[test]
fn a_warm_lookup_does_not_take_the_room_of_a_dictionary() {
    const EDGES: i64 = 100_000;
    let _alone = alone();
    let dir = tempfile::tempdir().unwrap();
    let sizes = EDGES as u64;
    let info = EdgeInfo::new("a", "e", "a", sizes, sizes, sizes, true)
        .with_adj_list(AdjListInfo::new(&T, FileType::Parquet));
    let ends = |step: i64| Int64Array::from_iter_values((0..EDGES).map(|i| i * step % EDGES));
    let columns: [(&str, ArrayRef); 2] = [
        (SRC_INDEX_COL, Arc::new(ends(1))),
        (DST_INDEX_COL, Arc::new(ends(7919))),
    ];
    let edges = RecordBatch::try_from_iter(columns).unwrap();
    let writer = EdgeWriter::new(info.clone(), dir.path(), T);
    writer.write_table(&edges, sizes).unwrap();
    // the same rows as the parquet crate writes them when it is told nothing: with a dictionary
    let chunk = dir.path().join(info.adj_list_chunk_path(&T, 0, 0).unwrap());
    let to = std::fs::File::create(chunk).unwrap();
    let mut file = parquet::arrow::ArrowWriter::try_new(to, edges.schema(), None).unwrap();
    file.write(&edges).unwrap();
    file.close().unwrap();

    let reader = EdgeReader::open(info, dir.path(), &T).unwrap();
    let dictionary = 8 * EDGES as usize;
    let (first, cold) = cost(|| reader.neighbors(&T, 11).unwrap());
    let (second, warm) = cost(|| reader.neighbors(&T, 60_000).unwrap());
    assert_eq!(
        (first, second),
        (vec![11 * 7919], vec![60_000 * 7919 % EDGES])
    );
    assert!(cold.bytes > dictionary, "{cold:?}");
    assert!(warm.bytes < dictionary / 4, "{warm:?}");
}
