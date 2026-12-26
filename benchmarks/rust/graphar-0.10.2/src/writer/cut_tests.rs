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

//! A write to a store that was cut off, and what a reader sees afterwards: an error, or all of
//! it. A smaller or another graph without an error would be lost data that nobody hears of.

use std::{
    collections::BTreeMap,
    fmt::{Debug, Display, Formatter},
    ops::Range,
    sync::{
        Arc, LazyLock, Mutex,
        atomic::{AtomicBool, Ordering::SeqCst},
    },
    time::Duration,
};

use arrow_array::{
    ArrayRef, Int64Array, RecordBatch, StringArray, cast::AsArray, types::Int64Type,
};
use futures_util::{StreamExt, TryStreamExt, stream::BoxStream};
use object_store::{
    CopyOptions, GetOptions, GetResult, ListResult, MultipartUpload, ObjectMeta, ObjectStore,
    PutMultipartOptions, PutOptions, PutPayload, PutResult, memory::InMemory, path::Path,
};
use tokio::sync::watch;

use crate::{
    AdjListInfo, AdjListType, DST_INDEX_COL, DataType, EdgeInfo, EdgeReader, EdgeWriter, FileType,
    Graph, LABEL_COL, Location, Property, PropertyGroup, PropertyValue, Result, SRC_INDEX_COL,
    Severity, ValidationIssue, Vertex, VertexInfo, VertexReader, VertexWriter, VerticesBuilder,
    engine::tests::with_runs, storage::ChunkStore,
};

type Answer<T> = object_store::Result<T>;

/// Which files a store takes.
#[derive(Debug, Clone, Default)]
enum Takes {
    #[default]
    All,
    /// The first ones that come.
    First(usize),
    /// All but these. They are refused when `after` other files in Parquet are there.
    AllBut { files: Vec<String>, after: usize },
}

/// A store in memory that refuses files.
#[derive(Debug, Default)]
struct Cut {
    files: InMemory,
    takes: Mutex<Takes>,
    /// The files sent, taken or not, and whether each is in Parquet.
    sent: Mutex<Vec<(String, bool)>>,
    /// Whether it refuses to delete.
    keeps: AtomicBool,
    /// Every request, in the order they came.
    asked: Arc<Mutex<Vec<String>>>,
    /// How many files in Parquet are there.
    there: watch::Sender<usize>,
}

impl Cut {
    fn ask(&self, what: &str, file: impl Display) {
        self.asked.lock().unwrap().push(format!("{what} {file}"));
    }

    fn take(&self, takes: Takes) {
        *self.takes.lock().unwrap() = takes;
        self.sent.lock().unwrap().clear();
        self.there.send_replace(0);
    }
}

impl Display for Cut {
    fn fmt(&self, f: &mut Formatter) -> std::fmt::Result {
        f.write_str("cut")
    }
}

#[async_trait::async_trait]
impl ObjectStore for Cut {
    async fn put_opts(&self, to: &Path, bytes: PutPayload, how: PutOptions) -> Answer<PutResult> {
        self.ask("PUT", to);
        let parquet = bytes.iter().flatten().take(4).eq(b"PAR1");
        let number = {
            let mut sent = self.sent.lock().unwrap();
            sent.push((to.to_string(), parquet));
            sent.len() - 1
        };
        let (taken, after) = match &*self.takes.lock().unwrap() {
            Takes::All => (true, 0),
            Takes::First(n) => (number < *n, 0),
            Takes::AllBut { files, after } => (!files.iter().any(|n| n == to.as_ref()), *after),
        };
        if !taken {
            let mut there = self.there.subscribe();
            let others = there.wait_for(|n| *n >= after);
            let others = tokio::time::timeout(Duration::from_secs(120), others).await;
            others
                .map_err(|_| object_store::Error::Generic {
                    store: "cut",
                    source: ALONE.into(),
                })?
                .unwrap();
            return Err(object_store::Error::Generic {
                store: "cut",
                source: "cut off".into(),
            });
        }
        let put = self.files.put_opts(to, bytes, how).await;
        if parquet {
            self.there.send_modify(|n| *n += 1);
        }
        put
    }

    async fn put_multipart_opts(
        &self,
        to: &Path,
        how: PutMultipartOptions,
    ) -> Answer<Box<dyn MultipartUpload>> {
        self.ask("MULTIPART", to);
        self.files.put_multipart_opts(to, how).await
    }

    async fn get_opts(&self, from: &Path, how: GetOptions) -> Answer<GetResult> {
        self.ask("GET", from);
        self.files.get_opts(from, how).await
    }

    fn delete_stream(
        &self,
        all: BoxStream<'static, Answer<Path>>,
    ) -> BoxStream<'static, Answer<Path>> {
        if self.keeps.load(SeqCst) {
            let refused = |file: Path| object_store::Error::PermissionDenied {
                path: file.to_string(),
                source: "no right to delete".into(),
            };
            return all.map(move |file| Err(refused(file?))).boxed();
        }
        let asked = self.asked.clone();
        let all = all.inspect_ok(move |file| asked.lock().unwrap().push(format!("DELETE {file}")));
        self.files.delete_stream(all.boxed())
    }

    fn list(&self, below: Option<&Path>) -> BoxStream<'static, Answer<ObjectMeta>> {
        self.ask("LIST", below.map_or("", |b| b.as_ref()));
        self.files.list(below)
    }

    async fn list_with_delimiter(&self, below: Option<&Path>) -> Answer<ListResult> {
        self.files.list_with_delimiter(below).await
    }

    async fn copy_opts(&self, from: &Path, to: &Path, how: CopyOptions) -> Answer<()> {
        self.files.copy_opts(from, to, how).await
    }
}

/// The error of a file that waited for others in vain.
const ALONE: &str = "the other files did not come";

const VERTICES: usize = 35;
const EDGES: usize = 30;

/// A graph on `store`. All of them have the same threads: a set for each case takes long to start
/// on a machine with other work.
fn on(store: Arc<dyn ObjectStore>) -> Location {
    static THREADS: LazyLock<Location> = LazyLock::new(|| Location::folder(""));
    let place = Location::from(ChunkStore::new(store, "graphs/one"));
    THREADS.with_place(place.place().clone())
}

fn group(name: &str, data_type: DataType, file_type: FileType) -> PropertyGroup {
    PropertyGroup::new(vec![Property::new(name, data_type)], file_type)
}

/// 4 vertex chunks, the last with 5 vertices; two property groups, and labels.
fn people() -> VertexInfo {
    let mut info = VertexInfo::new("a", 10)
        .with_property_group(group("id", DataType::Int64, FileType::Parquet))
        .with_property_group(group("name", DataType::String, FileType::Csv));
    info.labels = vec!["hot".into(), "cold".into()];
    info
}

/// The vertices, the numbers in them counted from `from`.
fn people_table(from: usize) -> RecordBatch {
    let all = from..from + VERTICES;
    let ids = Int64Array::from_iter_values(all.clone().map(|i| i as i64 * 3));
    let names = StringArray::from_iter_values(all.clone().map(|i| format!("vertex {i}")));
    let labels = all.map(|i| ["", "hot", "cold;hot"][i % 3]);
    let labels = StringArray::from_iter_values(labels);
    let columns: [(&str, ArrayRef); 3] = [
        ("id", Arc::new(ids)),
        ("name", Arc::new(names)),
        (LABEL_COL, Arc::new(labels)),
    ];
    RecordBatch::try_from_iter(columns).unwrap()
}

/// A list by source has all its files in Parquet, one by destination a property group in CSV: that
/// goes to the store after the files of the engine.
fn knows(lists: &[AdjListType]) -> EdgeInfo {
    let note = match lists[0].aligned_by_src() {
        true => FileType::Parquet,
        false => FileType::Csv,
    };
    let info = EdgeInfo::new("a", "e", "a", 4, 10, 10, true)
        .with_property_group(group("weight", DataType::Int64, FileType::Parquet))
        .with_property_group(group("note", DataType::String, note));
    lists.iter().fold(info, |info, t| {
        info.with_adj_list(AdjListInfo::new(t, FileType::Parquet))
    })
}

/// Edges of all vertex chunks but the third: that has none, on either side. The weights start at
/// `from`.
fn knows_table(from: i64) -> RecordBatch {
    let vertex = |v: usize| (if v < 20 { v } else { v + 10 }) as i64;
    let ends = |step| Int64Array::from_iter_values((0..EDGES).map(|i| vertex(i * step % 25)));
    let weights = Int64Array::from_iter_values(from..from + EDGES as i64);
    let notes = StringArray::from_iter_values((0..EDGES).map(|i| format!("note {i}")));
    let columns: [(&str, ArrayRef); 4] = [
        (SRC_INDEX_COL, Arc::new(ends(7))),
        (DST_INDEX_COL, Arc::new(ends(11))),
        ("weight", Arc::new(weights)),
        ("note", Arc::new(notes)),
    ];
    RecordBatch::try_from_iter(columns).unwrap()
}

/// What a way to read gave: its rows as text, or that there was an error.
type Seen = Option<String>;
type Looks = Vec<(String, Seen)>;

fn seen<T: Debug>(read: Result<T>) -> Seen {
    read.ok().map(|rows| format!("{rows:?}"))
}

fn valid(issues: &[ValidationIssue]) -> Seen {
    let wrong = issues.iter().any(|i| i.severity == Severity::Error);
    (!wrong).then(String::new)
}

fn look_at_vertices(place: &Location) -> Looks {
    let read = || -> Result<Looks> {
        let graph = Graph::open_at(place.clone(), "g.graph.yml")?;
        let people = graph.vertices("a")?;
        let mut looks = vertex_looks(&people);
        #[cfg(feature = "engine")]
        looks.push(("the engine".into(), {
            let files = people.property_catalog(&people.vertex_info().property_groups[0]);
            seen(files.and_then(|files| by_engine(place, &files, "id")))
        }));
        looks.push((
            "the validator".into(),
            valid(&people.vertex_info().validate_dir(place.clone())),
        ));
        Ok(looks)
    };
    read().unwrap_or_default()
}

fn vertex_looks(people: &VertexReader) -> Looks {
    let groups = people.vertex_info().property_groups.iter();
    let groups: Result<Vec<_>> = groups.map(|g| people.read_property_group(g)).collect();
    let names: Result<Vec<String>> = people
        .vertices()
        .iter()
        .map(|v| Ok(v?.get("name")?.unwrap_or_default()))
        .collect();
    vec![
        ("the count".into(), seen(Ok(people.vertex_count()))),
        ("the groups".into(), seen(groups)),
        ("all merged".into(), seen(people.read_merged())),
        ("a selection".into(), seen(people.select(&["id"], None))),
        ("the labels".into(), seen(people.read_labels())),
        ("one by one".into(), seen(names)),
    ]
}

#[cfg(feature = "engine")]
fn by_engine(
    place: &Location,
    files: &Vec<(String, parquetrotaryengine::FileHints)>,
    column: &str,
) -> Result<Vec<parquetrotaryengine::Table>> {
    if files.is_empty() {
        return Ok(Vec::new());
    }
    let columns = [column];
    let request = parquetrotaryengine::Request::new(files, &columns);
    with_engine(|engine| place.read_by(engine, &[request]))
}

/// Give `run` the one engine of all cases: after an error it does the next work as a new one would.
#[cfg(feature = "engine")]
fn with_engine<T>(run: impl FnOnce(&mut parquetrotaryengine::ParquetRotaryEngine) -> T) -> T {
    use parquetrotaryengine::{Options, ParquetRotaryEngine};
    static ENGINE: LazyLock<Mutex<ParquetRotaryEngine>> =
        LazyLock::new(|| Mutex::new(ParquetRotaryEngine::new(Options::default().workers(2))));
    let engine = ENGINE.lock();
    run(&mut engine.unwrap_or_else(std::sync::PoisonError::into_inner))
}

fn edge_looks(edges: &EdgeReader, t: &AdjListType) -> Looks {
    let groups = &edges.edge_info().property_groups;
    let parts = 0..edges.vertex_chunk_count(t);
    let properties: Result<Vec<_>> = parts
        .clone()
        .flat_map(|part| groups.iter().map(move |g| (g, part)))
        .map(|(g, part)| edges.read_property_group(t, g, part))
        .collect();
    let one_by_one = || -> Result<Vec<_>> {
        let all = edges.edges(t)?;
        let edges = all.iter().map(|e| {
            let e = e?;
            let (weight, note) = (e.get::<i64>("weight")?, e.get::<String>("note")?);
            Ok((e.source(), e.destination(), weight, note))
        });
        edges.collect()
    };
    // `None` is the word of the reader that it does not know the number
    let counts: Result<Option<Vec<u64>>> = parts.map(|part| edges.edge_count(t, part)).collect();
    let mut looks: Looks = vec![
        ("the list".into(), seen(edges.read_all_adj_lists(t))),
        ("the properties".into(), seen(properties)),
        ("one by one".into(), seen(one_by_one())),
        ("the CSR".into(), seen(edges.read_csr(t))),
        (
            "the size".into(),
            seen(edges.edges(t).and_then(|all| all.size())),
        ),
        (
            "the counts".into(),
            counts.ok().flatten().and_then(|counts| seen(Ok(counts))),
        ),
    ];
    if t.is_ordered() {
        let vertices = 0..edges.aligned_vertices(t).0;
        looks.push(("the degrees".into(), seen(edges.degrees(t, vertices))));
    }
    looks
}

#[cfg(feature = "engine")]
fn edge_looks_by_engine(edges: &EdgeReader, place: &Location, t: &AdjListType) -> Looks {
    let mut looks = Looks::new();
    if t.is_ordered() {
        let csr = with_engine(|engine| edges.read_csr_by(engine, t));
        let csr = csr.map(|(offsets, ends)| (offsets.to_vec(), ends.to_vec()));
        looks.push(("the CSR by the engine".into(), seen(csr)));
    }
    let lists = edges.adj_list_catalog(t);
    let lists = lists.and_then(|files| by_engine(place, &files, SRC_INDEX_COL));
    looks.push(("the list by the engine".into(), seen(lists)));
    let weights = edges.property_catalog(t, &edges.edge_info().property_groups[0]);
    let weights = weights.and_then(|files| by_engine(place, &files, "weight"));
    looks.push(("a property by the engine".into(), seen(weights)));
    looks
}

/// How the reader of a list is made.
#[derive(Debug, Clone, Copy, PartialEq)]
enum Opened {
    /// By the graph: the number of vertices is that of the list.
    ByTheGraph,
    /// By the other list of the type, which is all there.
    ByTheOtherList,
    /// With numbers of vertices the caller has from elsewhere.
    WithNumbers,
}

/// Every way to read the list `t`; none when the reader cannot be made.
fn look_at_edges(place: &Location, t: &AdjListType, opened: Opened) -> Looks {
    let read = || -> Result<Looks> {
        let graph = Graph::open_at(place.clone(), "g.graph.yml")?;
        let info = || graph.edge_info("a", "e", "a").unwrap().clone();
        let edges = match opened {
            Opened::ByTheGraph => graph.edges("a", "e", "a", t)?,
            Opened::ByTheOtherList => EdgeReader::open(info(), place.clone(), &other(t))?,
            Opened::WithNumbers => {
                EdgeReader::new(info(), place.clone(), VERTICES as u64, VERTICES as u64)
            }
        };
        let groups = edges.edge_info().property_groups.iter().collect::<Vec<_>>();
        let ahead = edges.ask_ahead(t, &groups)?;
        let mut looks = Looks::new();
        for (edges, how) in [(&edges, ""), (&ahead, ", asked ahead")] {
            let all = edge_looks(edges, t);
            #[cfg(feature = "engine")]
            let all = [all, edge_looks_by_engine(edges, place, t)].concat();
            looks.extend(all.into_iter().map(|(way, seen)| (way + how, seen)));
        }
        looks.push((
            "the validator".into(),
            valid(&info().validate_dir(place.clone())),
        ));
        Ok(looks)
    };
    read().unwrap_or_default()
}

fn other(t: &AdjListType) -> AdjListType {
    match t.aligned_by_src() {
        true => AdjListType::OrderedByDest,
        false => AdjListType::OrderedBySource,
    }
}

/// How often a way to read gave an error, all of the graph, and something else; with the first
/// cut of the last kind.
#[derive(Debug, Default)]
struct Outcomes {
    errors: usize,
    whole: usize,
    other: usize,
    first: Option<String>,
}

/// Whether `file` is of the vertex chunk `chunk` of a list.
fn of_part(file: &str, chunk: usize) -> bool {
    file.contains(&format!("/part{chunk}/"))
        || file.ends_with(&format!("/offset/chunk{chunk}"))
        || file.ends_with(&format!("/edge_count{chunk}"))
}

/// Do `write`, with the engine or without, on a store with the files of `before`, cut off after
/// each number of files, once without each single file, and once without all files of each vertex
/// chunk of a list (files that are sent at the same time can be lost in any choice); `look` at
/// each. An answer in `also` is no fault either.
fn cut_everywhere(
    before: &dyn Fn(&Location),
    write: &dyn Fn(&Location) -> Result<()>,
    by_engine: bool,
    look: &dyn Fn(&Location) -> Looks,
    also: &Looks,
) -> BTreeMap<String, Outcomes> {
    // without it every file is written and read by itself
    let run = if by_engine { None } else { Some(false) };
    with_runs(run, || cut_and_look(before, write, by_engine, look, also))
}

fn cut_and_look(
    before: &dyn Fn(&Location),
    write: &dyn Fn(&Location) -> Result<()>,
    by_engine: bool,
    look: &dyn Fn(&Location) -> Looks,
    also: &Looks,
) -> BTreeMap<String, Outcomes> {
    let place = |takes: Takes| {
        let store = Arc::new(Cut::default());
        let place = on(store.clone());
        before(&place);
        store.take(takes);
        (store, place)
    };
    let (store, whole) = place(Takes::All);
    write(&whole).unwrap();
    let written = store.sent.lock().unwrap().clone();
    let parquet = written.iter().filter(|(_, parquet)| *parquet);
    let parquet: Vec<_> = parquet.map(|(file, _)| file.clone()).collect();
    let written: Vec<_> = written.into_iter().map(|(file, _)| file).collect();
    let files = written.len();
    let all = look(&whole);
    assert!(
        all.len() > 5 && all.iter().all(|(_, seen)| seen.is_some()),
        "{all:?}"
    );

    let cuts = (0..files).map(Takes::First);
    let one = written.iter().map(|f| Takes::AllBut {
        files: vec![f.clone()],
        after: 0,
    });
    let parts = (0..VERTICES.div_ceil(10)).map(|chunk| {
        let files = written.iter().filter(|f| of_part(f, chunk));
        files.cloned().collect::<Vec<_>>()
    });
    let parts = parts.filter(|files| !files.is_empty()).map(|files| {
        // The engine stops at the first error: so late that the files it sends at the same time are
        // there. `write_table` sends all files whatever happens, and few at a time.
        let after = match by_engine {
            true => parquet.iter().filter(|f| !files.contains(f)).count(),
            false => 0,
        };
        Takes::AllBut { files, after }
    });
    let mut outcomes = BTreeMap::<String, Outcomes>::new();
    for takes in cuts.chain(one).chain(parts).chain([Takes::First(files)]) {
        let (_, place) = place(takes.clone());
        let done = write(&place);
        let looks: BTreeMap<_, _> = look(&place).into_iter().collect();
        let nothing_lost = matches!(takes, Takes::First(n) if n == files);
        assert_eq!(done.is_ok(), nothing_lost, "{takes:?}: {done:?}");
        assert!(!format!("{done:?}").contains(ALONE), "{takes:?}: {done:?}");
        for (way, want) in &all {
            let entry = outcomes.entry(way.clone()).or_default();
            match looks.get(way).unwrap_or(&None) {
                None => entry.errors += 1,
                got if got == want => entry.whole += 1,
                got if also.iter().any(|(w, seen)| w == way && seen == got) => entry.whole += 1,
                Some(got) => {
                    entry.other += 1;
                    let there = place.files("edge").unwrap_or_default();
                    entry.first.get_or_insert_with(|| {
                        let got = got.chars().take(200).collect::<String>();
                        format!("{takes:?}, there: {there:?}, seen: {got}")
                    });
                }
            }
        }
    }
    outcomes
}

/// Print the outcomes of a case; the ways to read that gave another graph without an error.
fn faults(case: &str, outcomes: BTreeMap<String, Outcomes>) -> Vec<String> {
    println!("{case}: way to read, errors, whole, another graph");
    let mut faults = Vec::new();
    for (way, o) in outcomes {
        println!("  {way}: {} {} {}", o.errors, o.whole, o.other);
        if let Some(first) = o.first {
            println!("    {first}");
            faults.push(format!("{case}: {way}: {first}"));
        }
    }
    faults
}

/// The writers: `write_table`, and with the engine.
const WRITERS: &[bool] = if cfg!(feature = "engine") {
    &[false, true]
} else {
    &[false]
};

fn write_people(place: &Location, from: usize, by_engine: bool) -> Result<()> {
    let writer = VertexWriter::new(people(), place.clone());
    #[cfg(feature = "engine")]
    if by_engine {
        let people = people_table(from);
        return with_engine(|engine| writer.write_table_by(engine, &people)).map(drop);
    }
    assert!(!by_engine);
    writer.write_table(&people_table(from)).map(drop)
}

fn write_knows(place: &Location, t: &AdjListType, from: i64, by_engine: bool) -> Result<()> {
    let graph = Graph::open_at(place.clone(), "g.graph.yml")?;
    let (writer, n) = (graph.edge_writer("a", "e", "a", t)?, VERTICES as u64);
    #[cfg(feature = "engine")]
    if by_engine {
        let knows = knows_table(from);
        return with_engine(|engine| writer.write_table_by(engine, &knows, n)).map(drop);
    }
    assert!(!by_engine);
    writer.write_table(&knows_table(from), n).map(drop)
}

/// The info files, and with `lists` the vertices.
fn begin(place: &Location, lists: &[AdjListType]) {
    let graph = Graph::new("g", place.clone()).with_vertex_type(people());
    let graph = match lists {
        [] => graph.unwrap(),
        lists => {
            write_people(place, 0, false).unwrap();
            graph.unwrap().with_edge_type(knows(lists)).unwrap()
        }
    };
    graph.save().unwrap();
}

fn cut_edges(t: &AdjListType, opened: Opened, by_engine: bool) -> Vec<String> {
    let outcomes = cut_everywhere(
        &|place| {
            if opened == Opened::ByTheOtherList {
                begin(place, &[t.clone(), other(t)]);
                write_knows(place, &other(t), 0, false).unwrap();
            } else {
                begin(place, std::slice::from_ref(t));
            }
        },
        &|place| write_knows(place, t, 0, by_engine),
        by_engine,
        &|place| look_at_edges(place, t, opened),
        &Vec::new(),
    );
    faults(
        &format!("{t:?}, {opened:?}, by the engine {by_engine}"),
        outcomes,
    )
}

const LISTS: [AdjListType; 2] = [AdjListType::OrderedBySource, AdjListType::UnorderedByDest];

#[test]
fn vertices_cut_off_are_an_error_or_whole() {
    let mut found = Vec::new();
    for by_engine in WRITERS {
        let outcomes = cut_everywhere(
            &|place| begin(place, &[]),
            &|place| write_people(place, 0, *by_engine),
            *by_engine,
            &look_at_vertices,
            &Vec::new(),
        );
        found.extend(faults(
            &format!("vertices, by the engine {by_engine}"),
            outcomes,
        ));
    }
    assert!(found.is_empty(), "{found:#?}");
}

#[test]
fn edges_cut_off_are_an_error_or_whole() {
    let mut found = Vec::new();
    for by_engine in WRITERS {
        for t in &LISTS {
            for opened in [
                Opened::ByTheGraph,
                Opened::ByTheOtherList,
                Opened::WithNumbers,
            ] {
                found.extend(cut_edges(t, opened, *by_engine));
            }
        }
    }
    assert!(found.is_empty(), "{found:#?}");
}

/// Edges are there already, with other weights; what is there afterwards is the older list, the
/// new one, or an error.
fn edges_written_over(by_engine: bool, write: Written) -> Vec<String> {
    let mut found = Vec::new();
    for t in &LISTS {
        let before = |place: &Location| {
            begin(place, std::slice::from_ref(t));
            write_knows(place, t, 1000, false).unwrap();
        };
        let write = |place: &Location| match write {
            Written::AtOnce => write_knows(place, t, 0, by_engine),
            Written::InParts => write_knows_in_parts(place, t),
        };
        let look = |place: &Location| look_at_edges(place, t, Opened::ByTheGraph);
        let outcomes = written_over(&before, &write, by_engine, &look);
        let case = format!("{t:?}, written over, by the engine {by_engine}");
        found.extend(faults(&case, outcomes));
    }
    found
}

/// The same with vertices.
fn vertices_written_over(by_engine: bool, write: Written) -> Vec<String> {
    let before = |place: &Location| {
        begin(place, &[]);
        write_people(place, 1000, false).unwrap();
    };
    let write = |place: &Location| match write {
        Written::AtOnce => write_people(place, 0, by_engine),
        Written::InParts => {
            let (writer, all) = (VertexWriter::new(people(), place.clone()), people_table(0));
            writer.begin()?;
            writer.write_table_from(&all.slice(0, 20), 0)?;
            writer.write_table_from(&all.slice(20, VERTICES - 20), 2)?;
            writer.write_count(VERTICES as u64)
        }
    };
    let outcomes = written_over(&before, &write, by_engine, &look_at_vertices);
    let case = format!("vertices, written over, by the engine {by_engine}");
    faults(&case, outcomes)
}

#[derive(Clone, Copy)]
enum Written {
    AtOnce,
    /// After `begin`, the count last.
    InParts,
}

fn write_knows_in_parts(place: &Location, t: &AdjListType) -> Result<()> {
    let writer = EdgeWriter::new(knows(std::slice::from_ref(t)), place.clone(), t.clone());
    writer.begin()?;
    for chunk in 0..VERTICES.div_ceil(10) as u64 {
        writer.write_vertex_chunk(&part_of_knows(t, 0, chunk), chunk, VERTICES as u64)?;
    }
    writer.write_vertex_count(VERTICES as u64)
}

/// The edges of a vertex chunk of [`knows_table`].
fn part_of_knows(t: &AdjListType, from: i64, chunk: u64) -> RecordBatch {
    let all = knows_table(from);
    let ends = all.column(usize::from(!t.aligned_by_src()));
    let ends = ends.as_primitive::<Int64Type>().values();
    let here = ends.iter().map(|end| Some(*end as u64 / 10 == chunk));
    arrow::compute::filter_record_batch(&all, &here.collect()).unwrap()
}

/// [`cut_everywhere`], where what `before` wrote is no fault either.
fn written_over(
    before: &dyn Fn(&Location),
    write: &dyn Fn(&Location) -> Result<()>,
    by_engine: bool,
    look: &dyn Fn(&Location) -> Looks,
) -> BTreeMap<String, Outcomes> {
    let place = on(Arc::new(Cut::default()));
    before(&place);
    cut_everywhere(before, write, by_engine, look, &look(&place))
}

#[test]
fn tables_written_over_older_ones_and_cut_off() {
    let at_once = WRITERS.iter().map(|w| (*w, Written::AtOnce));
    for (by_engine, how) in at_once.chain([(false, Written::InParts)]) {
        let mut found = edges_written_over(by_engine, how);
        found.extend(vertices_written_over(by_engine, how));
        assert!(found.is_empty(), "{found:#?}");
    }
}

/// The rows of `all` whose numbers in the columns `names` are below `end`.
fn below(all: &RecordBatch, names: &[&str], end: i64) -> RecordBatch {
    let columns = names.iter().map(|n| all.column_by_name(n).unwrap());
    let columns: Vec<_> = columns.map(|c| c.as_primitive::<Int64Type>()).collect();
    let few = (0..all.num_rows()).map(|i| Some(columns.iter().all(|c| c.value(i) < end)));
    arrow::compute::filter_record_batch(all, &few.collect()).unwrap()
}

fn write_few(place: &Location, t: &AdjListType, by_engine: bool) {
    let edges = below(&knows_table(0), &[SRC_INDEX_COL, DST_INDEX_COL], 15);
    let people_few = people_table(0).slice(0, 15);
    let writer = EdgeWriter::new(knows(std::slice::from_ref(t)), place.clone(), t.clone());
    let people = VertexWriter::new(people(), place.clone());
    #[cfg(feature = "engine")]
    if by_engine {
        with_engine(|engine| {
            writer.write_table_by(engine, &edges, 15).unwrap();
            people.write_table_by(engine, &people_few).unwrap();
        });
        return;
    }
    assert!(!by_engine);
    writer.write_table(&edges, 15).unwrap();
    people.write_table(&people_few).unwrap();
}

/// A small table over a large one leaves the files a small one has alone, and every file that is
/// not of this table.
#[test]
fn a_table_leaves_no_file_of_an_older_larger_one() {
    // names that are like those of the layout, a group no info file has, and another list
    let others = [
        "edge/a_e_a/README",
        "edge/a_e_a/LIST/edge_count+2",
        "edge/a_e_a/LIST/edge_count03",
        "edge/a_e_a/LIST/offset/part2/chunk3",
        "edge/a_e_a/LIST/adj_list/chunk3",
        "edge/a_e_a/LIST/adj_list/part3/chunk0.tmp",
        "edge/a_e_a/LIST/adj_list/part03/chunk0",
        "edge/a_e_a/LIST/adj_list/part3/chunk00",
        "edge/a_e_a/LIST/other/part3/chunk0",
        "edge/a_e_a/LIST/old/adj_list/part3/chunk0",
        "vertex/a/chunk3",
        "vertex/a/other/chunk3",
        "vertex/a/id/chunk3.csv",
        "vertex/a/id/old/chunk3",
    ];
    // as older writers named them
    let older = [
        "edge/a_e_a/LIST/adj_list/part7/chunk0.parquet",
        "vertex/a/id/chunk7.parquet",
        "vertex/a/labels/chunk7.parquet",
    ];
    for (t, by_engine) in LISTS
        .iter()
        .flat_map(|t| WRITERS.iter().map(move |w| (t, *w)))
    {
        let named = |all: &[&str]| -> Vec<String> {
            let list = |f: &&str| f.replace("LIST", t.dir_name());
            all.iter().map(list).collect()
        };
        let new = on(Arc::new(InMemory::new()));
        begin(&new, std::slice::from_ref(t));
        for file in new.files("vertex").unwrap() {
            new.remove(file.as_ref()).unwrap();
        }
        write_few(&new, t, by_engine);
        let mut want = new.files("").unwrap();
        want.extend(named(&others));
        want.sort_unstable();

        let dir = tempfile::tempdir().unwrap();
        let store = ChunkStore::new(Arc::new(InMemory::new()), "graphs/one");
        for place in [Location::folder(dir.path()), Location::from(store)] {
            let case = format!("{t:?}, by the engine {by_engine}, {}", place.name(""));
            begin(&place, &[t.clone(), other(t)]);
            write_knows(&place, t, 0, false).unwrap();
            let large = place.files("").unwrap().len();
            write_knows(&place, &other(t), 0, false).unwrap();
            let other_list = place.files(format!("edge/a_e_a/{}", other(t).dir_name()));
            let other_list = other_list.unwrap();
            for file in [named(&others), named(&older)].concat() {
                place.write(file, "x").unwrap();
            }
            write_few(&place, t, by_engine);
            let mut there = place.files("").unwrap();
            let before = there.len();
            there.retain(|f| !other_list.contains(f));
            assert_eq!(before - there.len(), other_list.len(), "{case}");
            assert_eq!(there, want, "{case}");
            assert!(new.files("").unwrap().len() + 10 < large, "{case}");
            for file in new.files("vertex").unwrap() {
                assert!(
                    place.read(&file).unwrap() == new.read(&file).unwrap(),
                    "{file}"
                );
            }
        }
        let looks = [
            look_at_edges(&new, t, Opened::ByTheGraph),
            look_at_vertices(&new),
        ];
        assert!(looks.concat().iter().all(|(_, s)| s.is_some()), "{looks:?}");
    }
}

type Write<'a> = &'a dyn Fn() -> Result<()>;

/// A write of a whole table costs a store two requests more than its files, the first ones. A
/// piece costs its files, and the finished table around it stays whole: a property group that is
/// added, and a vertex chunk that is written again.
#[test]
fn only_a_whole_table_takes_the_older_count_away() {
    let t = AdjListType::OrderedBySource;
    let (store, vertices) = (Arc::new(Cut::default()), VERTICES as u64);
    let place = on(store.clone());
    begin(&place, std::slice::from_ref(&t));
    let requests = |write: Write| {
        store.asked.lock().unwrap().clear();
        write().unwrap();
        std::mem::take(&mut *store.asked.lock().unwrap())
    };
    let puts = |all: &[String]| all.iter().all(|r| r.starts_with("PUT "));

    let edges = EdgeWriter::new(knows(std::slice::from_ref(&t)), place.clone(), t.clone());
    let people = VertexWriter::new(people(), place.clone());
    let list = [
        "LIST graphs/one/edge/a_e_a/ordered_by_source",
        "DELETE graphs/one/edge/a_e_a/ordered_by_source/vertex_count",
    ];
    let vertex = [
        "LIST graphs/one/vertex/a",
        "DELETE graphs/one/vertex/a/vertex_count",
    ];
    let wholes: [([&str; 2], Write); 2] = [
        (list, &|| {
            edges.write_table(&knows_table(0), vertices).map(drop)
        }),
        (vertex, &|| people.write_table(&people_table(0)).map(drop)),
    ];
    for (first, whole) in wholes {
        for _ in 0..2 {
            let all = requests(whole);
            assert!(all[..2] == first && puts(&all[2..]), "{all:?}");
        }
    }

    // another property group
    let more = group("more", DataType::Int64, FileType::Parquet);
    let info = knows(std::slice::from_ref(&t)).with_property_group(more.clone());
    let sorted = edges.sort(&knows_table(0)).unwrap();
    let weights = sorted.column_by_name("weight").unwrap().clone();
    let ends = sorted.column(0).as_primitive::<Int64Type>().values();
    let writer = EdgeWriter::new(info.clone(), place.clone(), t.clone());
    for chunk in 0..VERTICES.div_ceil(10) {
        let from = ends.partition_point(|v| (*v as usize) < chunk * 10);
        let to = ends.partition_point(|v| (*v as usize) < (chunk + 1) * 10);
        let part = weights.slice(from, to - from);
        let part = RecordBatch::try_from_iter([("more", part)]).unwrap();
        let all = requests(&|| {
            let written = writer.write_group(&more, &part, chunk as u64, 0);
            written.map(drop)
        });
        assert!(puts(&all), "{all:?}");
    }
    let reader = EdgeReader::open(info, place.clone(), &t).unwrap();
    let rows = reader.edges(&t).unwrap();
    let rows: Vec<_> = rows.iter().map(|e| e.unwrap()).collect();
    assert_eq!(rows.len(), EDGES);
    for e in rows {
        assert_eq!(
            e.get::<i64>("more").unwrap(),
            e.get::<i64>("weight").unwrap()
        );
    }

    // a vertex chunk with other weights
    let all = requests(&|| {
        let written = edges.write_vertex_chunk(&part_of_knows(&t, 500, 1), 1, vertices);
        written.map(drop)
    });
    assert!(puts(&all), "{all:?}");
    let looks = look_at_edges(&place, &t, Opened::ByTheGraph);
    assert!(looks.iter().all(|(_, seen)| seen.is_some()), "{looks:?}");
    let all = requests(&|| {
        let part = people_table(500).slice(10, 10);
        people.write_table_from(&part, 1).map(drop)
    });
    assert!(puts(&all), "{all:?}");
    let looks = look_at_vertices(&place);
    assert!(looks.iter().all(|(_, seen)| seen.is_some()), "{looks:?}");
}

/// Write the vertices `rows`, the numbers in them counted from `from`, by a builder.
fn build_people(place: &Location, rows: Range<usize>, from: usize) -> Result<()> {
    let first = rows.start as u64;
    let mut builder = VerticesBuilder::new(people(), place.clone()).starting_at(first);
    for i in rows.map(|i| i + from) {
        let vertex = Vertex::default()
            .add_property("id", PropertyValue::Int64(i as i64 * 3))
            .add_property("name", PropertyValue::String(format!("vertex {i}")));
        builder.add_vertex(vertex.add_label("hot"));
    }
    builder.dump().map(drop)
}

/// Vertices that are added after all that are there: a write that is cut off leaves the older
/// ones readable, without an error.
#[test]
fn vertices_added_and_cut_off_are_the_older_ones_or_all() {
    let before = |place: &Location| {
        begin(place, &[]);
        build_people(place, 0..20, 0).unwrap();
    };
    let write = |place: &Location| build_people(place, 20..VERTICES, 0);
    let outcomes = written_over(&before, &write, false, &look_at_vertices);
    // but the validator: it reports files after the last vertex
    let readers = outcomes.iter().filter(|(way, _)| *way != "the validator");
    let errors: usize = readers.map(|(_, o)| o.errors).sum();
    let found = faults("vertices, added", outcomes);
    assert!(
        errors == 0 && found.is_empty(),
        "{errors} errors, {found:#?}"
    );
}

/// Vertices that are written over the last of those that are there.
#[test]
fn vertices_built_over_the_last_ones_and_cut_off() {
    for older in [VERTICES, 30] {
        let before = |place: &Location| {
            begin(place, &[]);
            build_people(place, 0..older, 1000).unwrap();
        };
        let write = |place: &Location| build_people(place, 20..VERTICES, 0);
        let none = Vec::new();
        let outcomes = cut_everywhere(&before, &write, false, &look_at_vertices, &none);
        let found = faults(&format!("vertices, over the last of {older}"), outcomes);
        assert!(found.is_empty(), "{found:#?}");
    }
}

/// A store that refuses to delete: an error, nothing is written, the older table is whole.
#[test]
fn a_table_that_may_not_be_written_over_is_left_as_it_is() {
    let t = AdjListType::OrderedBySource;
    let store = Arc::new(Cut::default());
    let place = on(store.clone());
    begin(&place, std::slice::from_ref(&t));
    write_knows(&place, &t, 0, false).unwrap();
    let look = || {
        let edges = look_at_edges(&place, &t, Opened::ByTheGraph);
        [edges, look_at_vertices(&place)].concat()
    };
    let older = look();
    assert!(older.iter().all(|(_, seen)| seen.is_some()), "{older:?}");
    store.keeps.store(true, SeqCst);
    store.sent.lock().unwrap().clear();
    for by_engine in WRITERS {
        write_knows(&place, &t, 1000, *by_engine).unwrap_err();
        write_people(&place, 1000, *by_engine).unwrap_err();
    }
    build_people(&place, 0..VERTICES, 1000).unwrap_err();
    let sent = store.sent.lock().unwrap().clone();
    assert!(sent.is_empty(), "{sent:?}");
    assert_eq!(look(), older);
}

/// A table that is refused leaves the older one as it is, in a folder too.
#[test]
fn a_table_that_is_refused_leaves_the_older_one() {
    let dir = tempfile::tempdir().unwrap();
    let place = Location::folder(dir.path());
    let t = AdjListType::OrderedBySource;
    begin(&place, std::slice::from_ref(&t));
    write_knows(&place, &t, 0, false).unwrap();
    let edges = EdgeWriter::new(knows(std::slice::from_ref(&t)), place.clone(), t.clone());
    let people = VertexWriter::new(people(), place.clone());
    // too few vertices for these edges, and a table without its columns
    edges.write_table(&knows_table(0), 5).unwrap_err();
    people.write_table(&knows_table(0)).unwrap_err();
    let graph = Graph::open_at(place.clone(), "g.graph.yml").unwrap();
    assert!(graph.edges("a", "e", "a", &t).unwrap().read_csr(&t).is_ok());
    assert!(graph.vertices("a").unwrap().read_merged().is_ok());
    // and with `begin` both are errors, once and twice
    for _ in 0..2 {
        edges.begin().unwrap();
        people.begin().unwrap();
        graph.edges("a", "e", "a", &t).map(drop).unwrap_err();
        graph.vertices("a").map(drop).unwrap_err();
    }
}
