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

//! Where the files of a graph are: a folder on disk, or a [`ChunkStore`] (S3, GCS, Azure,
//! HDFS, any `object_store`). [`VertexReader`](crate::VertexReader) and
//! [`EdgeReader`](crate::EdgeReader) take either and give the same from both.
//!
//! ```no_run
//! use graphar::{AdjListType, EdgeInfo, EdgeReader, Location, VertexInfo, VertexReader};
//! use graphar::storage::ChunkStore;
//!
//! # fn demo() -> graphar::Result<()> {
//! let graph = Location::from(ChunkStore::from_url("hdfs://namenode:9000/graphs/ldbc")?);
//! let person: VertexInfo = graph.read_info("person.vertex.yml")?;
//! let people = VertexReader::open(person, graph.clone())?;
//! let knows: EdgeInfo = graph.read_info("person_knows_person.edge.yml")?;
//! let t = AdjListType::OrderedBySource;
//! let friends = EdgeReader::open(knows, graph, &t)?.neighbors(&t, 0)?;
//!
//! // a folder is a location too
//! let local = VertexReader::open(people.vertex_info().clone(), "/data/ldbc")?;
//! # Ok(()) }
//! ```
//!
//! The readers and writers can be called from async code too: a location on a store does its
//! work on a small runtime of its own, made at the first use and shared by the clones of the
//! location. So are the threads that read and write several files at the same time, one for each
//! core, in a folder and on a store. Make one location per graph and clone it.

use std::{
    collections::HashMap,
    fs::File,
    future::Future,
    io::{BufReader, Read},
    ops::{Range, RangeInclusive},
    path::{Component, Path, PathBuf},
    sync::{Arc, OnceLock},
};

use arrow_array::RecordBatch;
use arrow_schema::Schema;
use bytes::Bytes;
use futures_util::{StreamExt, TryStreamExt, stream};
use parquet::{
    errors::ParquetError,
    file::reader::{ChunkReader, Length},
};
use parquetrotaryengine::{Durable, FileSink, Folder};
use serde::{Serialize, de::DeserializeOwned};

use crate::{
    cores::{Cores, Load, MAKE, OPEN, ROW},
    engine::Stopped,
    error::{GraphArError, Result},
    format::format_for,
    io,
    metadata::yaml,
    storage::ChunkStore,
    types::FileType,
    writer::options::{CsvOptions, WriterOptions},
};

/// The files of a graph: a folder, or a [`ChunkStore`]. Cheap to clone.
#[derive(Clone)]
pub struct Location {
    place: Place,
    cores: Cores,
    disk: Option<Disk>,
}

/// How the files of a durable folder come on the disk ([`Location::durable`]).
#[derive(Clone)]
enum Disk {
    /// Each write waits for its own.
    Each(Durable),
    /// They are part of a larger write, which waits for all of them ([`Location::together`]).
    With(Arc<Durable>),
}

impl Disk {
    /// The same threads, for a write to `folder` that waits for its own files.
    fn at(&self, folder: Folder) -> Durable {
        match self {
            Self::Each(disk) => disk.with_folder(folder),
            Self::With(disk) => disk.with_folder(folder),
        }
    }
}

#[derive(Clone)]
pub(crate) enum Place {
    Folder(PathBuf),
    Store(Remote),
}

/// What a chunk file does not say of itself.
#[derive(Clone, Copy)]
pub(crate) struct Reading<'a> {
    /// The columns as the info files declare them, for a format without its own types.
    pub declared: &'a Schema,
    /// How its CSV is written.
    pub csv: &'a CsvOptions,
}

/// A chunk file that is there.
#[derive(Debug, Clone)]
pub(crate) struct Found {
    /// Its place in the location.
    pub path: PathBuf,
    pub size: u64,
}

impl Found {
    /// What it takes to read it when it has `rows`, as [`Load`] counts it.
    pub(crate) fn work(&self, rows: &RangeInclusive<u64>) -> u64 {
        OPEN.saturating_add(self.size.max(rows.start().saturating_mul(ROW)))
    }
}

/// A chunk file with the rows it must hold.
#[derive(Debug, Clone)]
pub(crate) struct ChunkFile {
    pub file: Found,
    pub rows: RangeInclusive<u64>,
}

impl ChunkFile {
    pub(crate) fn work(&self) -> u64 {
        self.file.work(&self.rows)
    }
}

/// A store and the runtime its reads run on.
#[derive(Clone)]
pub(crate) struct Remote {
    store: ChunkStore,
    io: Arc<OnceLock<std::result::Result<Io, String>>>,
    known: Option<Arc<Known>>,
}

/// What a store has said before it is asked, see [`Location::ask_ahead`].
#[derive(Default)]
struct Known {
    /// The folders whose files are known: a file that is not in `sizes` is not there.
    folders: Vec<String>,
    sizes: HashMap<String, u64>,
    /// Small files, `None` for one that is not there.
    files: HashMap<String, Option<Bytes>>,
}

impl Known {
    /// The size of the file `key`; `None` when this does not say it.
    fn size(&self, key: &str) -> Option<Option<u64>> {
        let below = |folder: &String| {
            let rest = key.strip_prefix(folder.as_str());
            rest.is_some_and(|rest| rest.starts_with('/'))
        };
        let known = self.folders.iter().any(below);
        known.then(|| self.sizes.get(key).copied())
    }
}

/// A runtime that is shut down without waiting, so dropping it is harmless also inside
/// async code.
struct Io(Option<tokio::runtime::Runtime>);

impl Drop for Io {
    fn drop(&mut self) {
        if let Some(runtime) = self.0.take() {
            runtime.shutdown_background();
        }
    }
}

/// What the readers and writers take for where a graph is: a path, a [`ChunkStore`] or a [`Location`].
pub trait IntoLocation {
    fn into_location(self) -> Location;
}

impl<P: AsRef<Path>> IntoLocation for P {
    fn into_location(self) -> Location {
        Location::folder(self)
    }
}

impl IntoLocation for ChunkStore {
    fn into_location(self) -> Location {
        Location::from(self)
    }
}

impl IntoLocation for Location {
    fn into_location(self) -> Location {
        self
    }
}

impl From<ChunkStore> for Location {
    fn from(store: ChunkStore) -> Self {
        Self::new(Place::Store(Remote {
            store,
            io: Arc::new(OnceLock::new()),
            known: None,
        }))
    }
}

/// `rel` as the key of a store: its parts joined by `/`.
pub(crate) fn key(rel: &Path) -> String {
    let parts = rel.components().filter(|c| *c != Component::CurDir);
    let parts = parts.map(|c| c.as_os_str().to_string_lossy());
    parts.collect::<Vec<_>>().join("/")
}

/// `rel` as the engine takes the path of a file.
pub(crate) fn text(rel: &Path) -> Result<String> {
    let text = rel.to_str().map(String::from);
    text.ok_or_else(|| GraphArError::Other(format!("{} is no text", rel.display())))
}

/// `path`, whose folders are made when they are not there.
fn made(path: PathBuf) -> Result<PathBuf> {
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    Ok(path)
}

/// `rel` with the extension of `file_type`: the name older writers gave a chunk.
pub(crate) fn legacy(rel: &Path, file_type: &FileType) -> PathBuf {
    let mut name = rel.as_os_str().to_owned();
    name.push(".");
    name.push(file_type.extension().as_str());
    PathBuf::from(name)
}

impl Remote {
    /// The runtime of the store.
    fn runtime(&self) -> Result<&tokio::runtime::Runtime> {
        let io = self.io.get_or_init(|| {
            let runtime = tokio::runtime::Builder::new_multi_thread()
                .worker_threads(2)
                .thread_name("graphar-io")
                .enable_all()
                .build();
            runtime
                .map(|r| Io(Some(r)))
                .map_err(|e| format!("no runtime for the reads of a store: {e}"))
        });
        match io {
            Ok(Io(Some(runtime))) => Ok(runtime),
            Ok(Io(None)) => unreachable!("only a drop takes the runtime"),
            Err(e) => Err(GraphArError::Other(e.clone())),
        }
    }

    /// Run `work` on the runtime of the store and wait for it.
    fn run<T: Send + 'static>(
        &self,
        work: impl Future<Output = Result<T>> + Send + 'static,
    ) -> Result<T> {
        let runtime = self.runtime()?;
        let (answer, wait) = std::sync::mpsc::sync_channel(1);
        runtime.spawn(async move {
            let _ = answer.send(work.await);
        });
        wait.recv().map_err(|_| {
            GraphArError::Other("a read of the store ended without an answer".into())
        })?
    }

    fn get(&self, rel: &Path) -> Result<Bytes> {
        let (store, key) = (self.store.clone(), key(rel));
        match self.known.as_ref().and_then(|known| known.files.get(&key)) {
            Some(Some(bytes)) => return Ok(bytes.clone()),
            Some(None) => return Err(std::io::Error::from(std::io::ErrorKind::NotFound).into()),
            None => {}
        }
        self.run(async move { store.get_bytes(&key).await })
    }

    fn size(&self, rel: &Path) -> Result<Option<u64>> {
        let (store, key) = (self.store.clone(), key(rel));
        if let Some(size) = self.known.as_ref().and_then(|known| known.size(&key)) {
            return Ok(size);
        }
        self.run(async move { store.size(&key).await })
    }
}

/// The small files that are asked for at the same time.
const AT_ONCE: usize = 64;

impl Remote {
    /// The store as a place of the engine (see [`engine`](crate::engine)).
    pub(crate) fn files(&self) -> Result<parquetrotaryengine::Store> {
        let io = self.runtime()?.handle().clone();
        Ok(self.store.for_engine(io))
    }
}

impl Location {
    fn new(place: Place) -> Self {
        let (cores, disk) = (Cores::default(), None);
        Self { place, cores, disk }
    }

    /// Another place with the threads of this one, durable when this one is.
    pub(crate) fn with_place(&self, place: Place) -> Self {
        let disk = self.disk.as_ref();
        let disk = disk.map(|disk| Disk::Each(disk.at(Folder::new(""))));
        let cores = self.cores.clone();
        Self { place, cores, disk }
    }

    /// The folder `dir`.
    pub fn folder(dir: impl AsRef<Path>) -> Self {
        Self::new(Place::Folder(dir.as_ref().to_path_buf()))
    }

    /// The same place, whose files are on the disk when the call that wrote them returns. Without
    /// this the kernel still has them in memory for a while then, and a loss of power can take them.
    ///
    /// ```no_run
    /// # fn demo(people: graphar::VertexInfo, table: arrow_array::RecordBatch) -> graphar::Result<()> {
    /// let out = graphar::Location::folder("out").durable();
    /// graphar::VertexWriter::new(people, out).write_table(&table)?;
    /// // the files, and the folders they are in, are on the disk
    /// # Ok(()) }
    /// ```
    ///
    /// It takes longer. Many files go to the disk at the same time, and the first ones while others
    /// are still made. A store has a file when it has answered: nothing changes there.
    pub fn durable(self) -> Self {
        self.durable_by(Folder::new("").durable())
    }

    pub(crate) fn durable_by(mut self, disk: Durable) -> Self {
        self.disk = Some(Disk::Each(disk));
        self
    }

    /// The folder `dir` of this place as the engine writes it, when it is durable.
    pub(crate) fn durable_folder(&self, dir: &Path) -> Option<Durable> {
        Some(self.disk.as_ref()?.at(Folder::new(dir)))
    }

    /// `write` puts files in this place, by the location it gets. In a durable folder they are all
    /// on the disk when this returns.
    pub(crate) fn together<T>(&self, write: impl FnOnce(&Self) -> Result<T>) -> Result<T> {
        let (Place::Folder(dir), Some(Disk::Each(disk))) = (&self.place, &self.disk) else {
            return write(self);
        };
        let disk = Arc::new(disk.with_folder(Folder::new(dir)));
        let written = write(&Self {
            disk: Some(Disk::With(disk.clone())),
            ..self.clone()
        });
        // also after an error nothing is on its way any more
        let there = disk.finish().map_err(Stopped::from);
        let written = written?;
        there?;
        Ok(written)
    }

    /// The threads for work on several files.
    pub(crate) fn cores(&self) -> &Cores {
        &self.cores
    }

    /// `f` of each piece of `load`, which is work on files of this place, on its threads (see
    /// [`Cores::par_map`]). On a store the pieces wait for answers, whatever their size is.
    pub(crate) fn par_map<T: Send>(
        &self,
        load: Load,
        threads: Option<usize>,
        f: impl Fn(usize) -> Result<T> + Sync,
    ) -> Result<Vec<T>> {
        let load = match self.is_store() {
            true => load.waiting(),
            false => load,
        };
        self.cores.par_map(load, threads, f)
    }

    /// Whether each look at a file is a request.
    pub(crate) fn is_store(&self) -> bool {
        matches!(self.place, Place::Store(_))
    }

    /// This place, which on a store has asked already for the count files `files`, all of them at
    /// the same time: a reader opened on it takes its counts from there and makes no request for
    /// them. What is written there later it does not see. A folder is given back as it is.
    ///
    /// ```no_run
    /// # fn demo(place: graphar::Location, people: graphar::VertexInfo, knows: graphar::EdgeInfo)
    /// # -> graphar::Result<()> {
    /// use graphar::{AdjListType, EdgeReader, VertexReader};
    ///
    /// let list = AdjListType::OrderedBySource;
    /// let place = place.ask_counts(&[people.vertex_count_path(), knows.vertex_count_path(&list)])?;
    /// let people = VertexReader::open(people, place.clone())?;
    /// let knows = EdgeReader::open(knows, place, &list)?.ask_edge_counts(&list)?;
    /// # Ok(())
    /// # }
    /// ```
    pub fn ask_counts(&self, files: &[PathBuf]) -> Result<Self> {
        self.ask_ahead(&[], files)
    }

    pub(crate) fn place(&self) -> &Place {
        &self.place
    }

    /// This place, which on a store has asked with one request a folder which files are below
    /// `folders`: a look for one of them is then no request. A store that does not let its files be
    /// listed (a plain web server, credentials without that right) is asked for each one.
    pub(crate) fn listed(&self, folders: &[PathBuf]) -> Self {
        let listed = self.ask_ahead(folders, &[]);
        listed.unwrap_or_else(|_| self.clone())
    }

    /// This place, which on a store has asked already which files are below `folders` and what is
    /// in the small files `files`, all of it at the same time: looks at these are then no
    /// requests. A folder is asked when it is needed.
    pub(crate) fn ask_ahead(&self, folders: &[PathBuf], files: &[PathBuf]) -> Result<Self> {
        let Place::Store(remote) = &self.place else {
            return Ok(self.clone());
        };
        let folders: Vec<_> = folders.iter().map(|f| key(f)).collect();
        let files: Vec<_> = files.iter().map(|f| key(f)).collect();
        let store = remote.store.clone();
        let known = remote.run(async move {
            let lists = futures_util::future::try_join_all(folders.iter().map(|f| store.sizes(f)));
            // each in its own task: to make and to sign a request takes time too, so one task for
            // all of them would send them one after the other
            let files = stream::iter(files).map(|file| {
                let store = store.clone();
                let asked = tokio::spawn(async move {
                    match store.get_bytes(&file).await {
                        Ok(bytes) => Ok((file, Some(bytes))),
                        Err(GraphArError::ObjectStore(object_store::Error::NotFound {
                            ..
                        })) => Ok((file, None)),
                        Err(e) => Err(e),
                    }
                });
                async {
                    asked
                        .await
                        .map_err(|e| GraphArError::Other(e.to_string()))?
                }
            });
            let files = files.buffer_unordered(AT_ONCE).try_collect();
            let (lists, files) = futures_util::try_join!(lists, files)?;
            Ok(Known {
                sizes: lists.into_iter().flatten().collect(),
                folders,
                files,
            })
        })?;
        Ok(self.with_place(Place::Store(Remote {
            known: Some(Arc::new(known)),
            ..remote.clone()
        })))
    }

    /// Read `requests`, files of this place, by `engine`.
    #[cfg(feature = "engine")]
    pub fn read_by(
        &self,
        engine: &mut parquetrotaryengine::ParquetRotaryEngine,
        requests: &[parquetrotaryengine::Request],
    ) -> Result<Vec<parquetrotaryengine::Table>> {
        Ok(self.run(engine, requests)?)
    }

    /// Write the count files `counts`; a store gets all of them at the same time.
    pub(crate) fn write_counts(
        &self,
        counts: &[(String, u64)],
        threads: Option<usize>,
    ) -> Result<()> {
        let Place::Store(remote) = &self.place else {
            let load = Load::even(counts.len(), MAKE);
            return self.together(|place| {
                let write = |i: usize| place.write_count(&counts[i].0, counts[i].1);
                place.par_map(load, threads, write).map(drop)
            });
        };
        let store = remote.files()?;
        let sent = counts.iter().try_for_each(|(path, count)| -> Result<()> {
            let count = Bytes::from_owner(io::count_bytes(*count)?);
            Ok(store.put(path, vec![count]).map_err(Stopped::from)?)
        });
        let there = store.finish().map_err(Stopped::from);
        sent?;
        Ok(there?)
    }

    /// A path on disk, or the URL of a folder of a store (see [`ChunkStore::from_url`]).
    pub fn from_path_or_url(text: &str) -> Result<Self> {
        if !text.contains("://") {
            return Ok(Self::folder(text));
        }
        let url = url::Url::parse(text);
        let url = url.map_err(|e| GraphArError::Other(format!("{text}: {e}")))?;
        match url.to_file_path() {
            Ok(path) if url.scheme() == "file" => Ok(Self::folder(path)),
            _ => Ok(Self::from(ChunkStore::from_url(text)?)),
        }
    }

    /// The folder `prefix` of this place. A prefix that is an absolute path or a URL is the
    /// place it names.
    pub fn join(&self, prefix: &str) -> Result<Self> {
        if prefix.contains("://") || Path::new(prefix).is_absolute() {
            return Ok(self.with_place(Self::from_path_or_url(prefix)?.place));
        }
        Ok(self.with_place(match &self.place {
            Place::Folder(dir) => Place::Folder(dir.join(prefix)),
            Place::Store(remote) => Place::Store(Remote {
                store: remote.store.below(&key(Path::new(prefix))),
                io: remote.io.clone(),
                known: None,
            }),
        }))
    }

    /// The file `rel` as an error names it: its path, or its key in the store.
    pub fn name(&self, rel: impl AsRef<Path>) -> String {
        match &self.place {
            Place::Folder(dir) => dir.join(rel).display().to_string(),
            Place::Store(remote) => remote.store.full_path(&key(rel.as_ref())).to_string(),
        }
    }

    /// The bytes of the file `rel`.
    pub fn read(&self, rel: impl AsRef<Path>) -> Result<Bytes> {
        let rel = rel.as_ref();
        match &self.place {
            Place::Folder(dir) => Ok(Bytes::from(std::fs::read(dir.join(rel))?)),
            Place::Store(remote) => remote.get(rel),
        }
    }

    /// An info file: a `GraphInfo`, a `VertexInfo` or an `EdgeInfo`.
    pub fn read_info<T: DeserializeOwned>(&self, rel: impl AsRef<Path>) -> Result<T> {
        let rel = rel.as_ref();
        let bytes = self.read(rel)?;
        let text = std::str::from_utf8(&bytes)
            .map_err(|e| GraphArError::Other(format!("{}: {e}", self.name(rel))))?;
        yaml::from_str(text)
    }

    /// A `vertex_count` or `edge_count<N>` file.
    pub fn read_count(&self, rel: impl AsRef<Path>) -> Result<u64> {
        let rel = rel.as_ref();
        match &self.place {
            Place::Folder(dir) => io::read_count(dir.join(rel)),
            Place::Store(_) => io::count_from(&self.read(rel)?, self.name(rel)),
        }
    }

    /// A count file, `None` when there is none.
    pub(crate) fn count_if_any(&self, rel: &Path) -> Result<Option<u64>> {
        match self.read_count(rel) {
            Ok(count) => Ok(Some(count)),
            Err(GraphArError::Io(e)) if e.kind() == std::io::ErrorKind::NotFound => Ok(None),
            Err(GraphArError::ObjectStore(object_store::Error::NotFound { .. })) => Ok(None),
            Err(e) => Err(e),
        }
    }

    fn size(&self, rel: &Path) -> Result<Option<u64>> {
        match &self.place {
            Place::Folder(dir) => Ok(dir
                .join(rel)
                .metadata()
                .ok()
                .filter(|m| m.is_file())
                .map(|m| m.len())),
            Place::Store(remote) => remote.size(rel),
        }
    }

    /// The chunk file at `rel`: `chunk<N>` as the `gar/v1` layout names it, or with the
    /// extension of its format, as older writers named it. `None` when there is neither.
    pub(crate) fn find_chunk(&self, rel: &Path, file_type: &FileType) -> Result<Option<Found>> {
        let path = rel.to_path_buf();
        if let Some(size) = self.size(&path)? {
            return Ok(Some(Found { path, size }));
        }
        let path = legacy(rel, file_type);
        Ok(self.size(&path)?.map(|size| Found { path, size }))
    }

    /// Write the file `rel`, with the folders it is in. A file there is written over.
    pub fn write(&self, rel: impl AsRef<Path>, bytes: impl Into<Bytes>) -> Result<()> {
        let (rel, bytes) = (rel.as_ref(), bytes.into());
        match (&self.place, &self.disk) {
            (Place::Folder(dir), None) => Ok(std::fs::write(made(dir.join(rel))?, bytes)?),
            (Place::Folder(_), Some(Disk::With(disk))) => {
                let put = disk.put(&text(rel)?, vec![bytes]);
                Ok(put.map_err(Stopped::from)?)
            }
            (Place::Folder(_), Some(Disk::Each(_))) => {
                self.together(|place| place.write(rel, bytes))
            }
            (Place::Store(remote), _) => {
                let (store, key) = (remote.store.clone(), key(rel));
                remote.run(async move { store.put_bytes(&key, bytes).await })
            }
        }
    }

    /// Remove the file `rel`; it is no error when there is none.
    pub(crate) fn remove(&self, rel: &Path) -> Result<()> {
        match (&self.place, &self.disk) {
            (Place::Folder(_), Some(Disk::Each(_))) => self.together(|place| place.remove(rel)),
            (Place::Folder(dir), disk) => match std::fs::remove_file(dir.join(rel)) {
                Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(()),
                Err(e) => Err(e.into()),
                Ok(()) => {
                    if let Some(Disk::With(disk)) = disk {
                        disk.removed(&text(rel)?);
                    }
                    Ok(())
                }
            },
            (Place::Store(remote), _) => {
                let (store, key) = (remote.store.clone(), key(rel));
                remote.run(async move { store.remove(&key).await })
            }
        }
    }

    /// Write an info file: a `GraphInfo`, a `VertexInfo` or an `EdgeInfo`.
    pub fn write_info<T: Serialize>(&self, rel: impl AsRef<Path>, info: &T) -> Result<()> {
        self.write(rel, yaml::to_string(info)?.into_bytes())
    }

    /// Write a `vertex_count` or `edge_count<N>` file.
    pub fn write_count(&self, rel: impl AsRef<Path>, count: u64) -> Result<()> {
        self.write(rel, io::count_bytes(count)?.to_vec())
    }

    /// Write `batches` as a chunk file of `file_type`. No batches write no file.
    pub fn write_chunk(
        &self,
        rel: impl AsRef<Path>,
        file_type: &FileType,
        batches: &[RecordBatch],
        options: &WriterOptions,
    ) -> Result<()> {
        if batches.is_empty() {
            return Ok(());
        }
        let rel = rel.as_ref();
        let format = format_for(file_type)?;
        match (&self.place, &self.disk) {
            (Place::Folder(dir), None) => {
                format.write_chunk_with(&made(dir.join(rel))?, batches, options)
            }
            _ => self.write(rel, format.write_bytes_with(batches, options)?),
        }
    }

    /// The files below the folder `rel` (all with `""`), by name, as paths from here. No
    /// such folder is no files.
    pub fn files(&self, rel: impl AsRef<Path>) -> Result<Vec<String>> {
        let mut out = match &self.place {
            Place::Folder(dir) => {
                let mut out = Vec::new();
                let mut folders = vec![rel.as_ref().to_path_buf()];
                while let Some(folder) = folders.pop() {
                    let entries = match std::fs::read_dir(dir.join(&folder)) {
                        Err(e) if e.kind() == std::io::ErrorKind::NotFound => continue,
                        entries => entries?,
                    };
                    for entry in entries {
                        let entry = entry?;
                        let name = folder.join(entry.file_name());
                        // a link counts as what it leads to
                        if dir.join(&name).is_dir() {
                            folders.push(name);
                        } else {
                            out.push(key(&name));
                        }
                    }
                }
                out
            }
            Place::Store(remote) => {
                let (store, key) = (remote.store.clone(), key(rel.as_ref()));
                remote.run(async move { store.files(&key).await })?
            }
        };
        out.sort_unstable();
        Ok(out)
    }

    /// Copy the file `from` to `to`.
    pub fn copy(&self, from: impl AsRef<Path>, to: impl AsRef<Path>) -> Result<()> {
        let (from, to) = (from.as_ref(), to.as_ref());
        match (&self.place, &self.disk) {
            (Place::Folder(dir), None) => {
                std::fs::copy(dir.join(from), made(dir.join(to))?)?;
                Ok(())
            }
            (Place::Folder(_), Some(_)) => self.write(to, self.read(from)?),
            (Place::Store(remote), _) => {
                let (store, from, to) = (remote.store.clone(), key(from), key(to));
                remote.run(async move { store.copy(&from, &to).await })
            }
        }
    }

    /// A whole chunk.
    pub(crate) fn read_chunk(
        &self,
        rel: &Path,
        file_type: &FileType,
        how: Reading,
    ) -> Result<Vec<RecordBatch>> {
        if let FileType::Csv = file_type {
            return io::csv::read_bytes(self.read(rel)?, Some(how.declared), how.csv);
        }
        let format = format_for(file_type)?;
        match &self.place {
            Place::Folder(dir) => format.read_chunk(&dir.join(rel), Some(how.declared)),
            Place::Store(remote) => format.read_bytes(remote.get(rel)?, Some(how.declared)),
        }
    }

    /// A whole chunk with only `columns`. Parquet reads and decodes just those.
    pub(crate) fn read_columns(
        &self,
        file: &Found,
        file_type: &FileType,
        columns: &[&str],
        how: Reading,
    ) -> Result<Vec<RecordBatch>> {
        if let FileType::Parquet = file_type {
            return io::parquet::read_columns_from(&self.open(file)?, columns);
        }
        io::project(self.read_chunk(&file.path, file_type, how)?, columns)
    }

    /// Rows `[offset, offset + limit)` of a chunk with only `columns` (all with `None`).
    /// Parquet reads only the pages that hold them, and its footers are kept in `cache`.
    pub(crate) fn read_rows(
        &self,
        file: &Found,
        file_type: &FileType,
        rows: (usize, usize),
        columns: Option<&[&str]>,
        cache: &io::parquet::MetadataCache,
        how: Reading,
    ) -> Result<Vec<RecordBatch>> {
        let (offset, limit) = rows;
        if let FileType::Parquet = file_type {
            let (name, file) = (self.name(&file.path), self.open(file)?);
            return cache.read_rows_from(name, file, offset, limit, columns);
        }
        io::slice_rows(
            self.read_chunk(&file.path, file_type, how)?,
            offset,
            limit,
            columns,
        )
    }

    /// The numbers of `column` in the rows `[offset, offset + limit)` of a chunk. `None` when
    /// they are for [`read_rows`](Self::read_rows) to read.
    pub(crate) fn read_numbers(
        &self,
        file: &Found,
        file_type: &FileType,
        (offset, limit): (usize, usize),
        column: &str,
        cache: &io::parquet::MetadataCache,
    ) -> Result<Option<Vec<i64>>> {
        let FileType::Parquet = file_type else {
            return Ok(None);
        };
        let (name, file) = (self.name(&file.path), self.open(file)?);
        cache.read_numbers_from(&name, &file, offset, limit, column)
    }

    /// The file `file` to read parts of. A store is not asked before the first of them.
    pub(crate) fn open(&self, file: &Found) -> Result<RandomAccess> {
        match &self.place {
            Place::Folder(dir) => RandomAccess::file(&dir.join(&file.path)),
            Place::Store(remote) => Ok(RandomAccess::Store(StoreFile {
                remote: remote.clone(),
                key: key(&file.path),
                len: file.size,
                held: Arc::default(),
            })),
        }
    }
}

/// A file read in parts: a Parquet reader takes its footer and pages from it.
#[derive(Clone)]
pub(crate) enum RandomAccess {
    File(Arc<File>, u64),
    Store(StoreFile),
}

/// A file of a store, and the parts of it that are read already.
#[derive(Clone)]
pub(crate) struct StoreFile {
    remote: Remote,
    key: String,
    len: u64,
    /// Each with the place it starts at.
    held: Arc<Vec<(u64, Bytes)>>,
}

impl StoreFile {
    /// What is held of the file from `at` on, to the end of the part `at` is in.
    fn held(&self, at: u64) -> Option<Bytes> {
        self.held.iter().find_map(|(start, part)| {
            let from = usize::try_from(at.checked_sub(*start)?).ok()?;
            (from < part.len()).then(|| part.slice(from..))
        })
    }

    /// The bytes `ranges`, each of them whole.
    fn get(&self, ranges: &[Range<u64>]) -> Result<Vec<Bytes>> {
        let (store, at, wanted) = (self.remote.store.clone(), self.key.clone(), ranges.to_vec());
        let got = self.remote.run(async move {
            Ok(match &wanted[..] {
                [one] => vec![store.get_range(&at, one.clone()).await?],
                _ => store.get_ranges(&at, &wanted).await?,
            })
        })?;
        for (i, range) in ranges.iter().enumerate() {
            let (length, got) = (range.end - range.start, got.get(i).map_or(0, Bytes::len));
            if got as u64 != length {
                let what = format!("{}: {got} of {length} bytes at {}", self.key, range.start);
                return Err(GraphArError::Other(what));
            }
        }
        Ok(got)
    }
}

#[cfg(unix)]
fn read_at(file: &File, buf: &mut [u8], at: u64) -> std::io::Result<usize> {
    std::os::unix::fs::FileExt::read_at(file, buf, at)
}

#[cfg(windows)]
fn read_at(file: &File, buf: &mut [u8], at: u64) -> std::io::Result<usize> {
    std::os::windows::fs::FileExt::seek_read(file, buf, at)
}

/// The end of a Parquet file that is read first: its footer and page index, when they are not
/// large.
const TAIL: u64 = 64 << 10;

impl RandomAccess {
    /// The file at `path`.
    pub(crate) fn file(path: &Path) -> Result<Self> {
        let file = File::open(path)?;
        let len = file.metadata()?.len();
        Ok(RandomAccess::File(Arc::new(file), len))
    }

    /// Whether each read of a part is a request to a store.
    pub(crate) fn is_remote(&self) -> bool {
        matches!(self, RandomAccess::Store(_))
    }

    /// This file with the bytes `ranges` of it read before they are asked for, at the same
    /// time. A request to a store takes long whatever it brings; the parts of a file in a
    /// folder are read when they are needed.
    pub(crate) fn with_ranges(&self, ranges: impl Iterator<Item = Range<u64>>) -> Result<Self> {
        let RandomAccess::Store(file) = self else {
            return Ok(self.clone());
        };
        let here = |r: &Range<u64>| {
            let held = file.held(r.start);
            held.is_some_and(|held| held.len() as u64 >= r.end - r.start)
        };
        let ranges: Vec<_> = ranges.filter(|r| !r.is_empty() && !here(r)).collect();
        if ranges.is_empty() {
            return Ok(self.clone());
        }
        let got = file.get(&ranges)?;
        let new = ranges.iter().map(|r| r.start).zip(got);
        let held = file.held.iter().cloned().chain(new).collect();
        Ok(RandomAccess::Store(StoreFile {
            held: Arc::new(held),
            ..file.clone()
        }))
    }

    /// This file with its end read, where a Parquet file has its footer. By place and not as
    /// the last so many bytes: Azure does not answer that.
    pub(crate) fn with_tail(&self) -> Result<Self> {
        let len = self.len();
        self.with_ranges(std::iter::once(len.saturating_sub(TAIL)..len))
    }

    /// `length` bytes from `start` on: all of them, or an error.
    fn bytes(&self, start: u64, length: usize) -> Result<Bytes> {
        match self {
            RandomAccess::File(file, _) => {
                let mut buf = vec![0; length];
                let mut done = 0;
                while done < length {
                    match read_at(file, &mut buf[done..], start + done as u64)? {
                        0 => Err(std::io::Error::from(std::io::ErrorKind::UnexpectedEof))?,
                        n => done += n,
                    }
                }
                Ok(Bytes::from(buf))
            }
            RandomAccess::Store(file) => match file.held(start) {
                Some(held) if held.len() >= length => Ok(held.slice(..length)),
                _ => {
                    let range = start..start + length as u64;
                    let mut got = file.get(std::slice::from_ref(&range))?;
                    Ok(got.remove(0))
                }
            },
        }
    }
}

impl Length for RandomAccess {
    fn len(&self) -> u64 {
        match self {
            RandomAccess::File(_, len) | RandomAccess::Store(StoreFile { len, .. }) => *len,
        }
    }
}

impl ChunkReader for RandomAccess {
    type T = BufReader<ReadFrom>;

    fn get_read(&self, start: u64) -> parquet::errors::Result<Self::T> {
        // a store gets few large reads, a file and what is held the buffer std gives
        let size = match self {
            RandomAccess::Store(file) if file.held(start).is_none() => 1 << 20,
            _ => 8 << 10,
        };
        let from = ReadFrom {
            file: self.clone(),
            at: start,
        };
        Ok(BufReader::with_capacity(size, from))
    }

    fn get_bytes(&self, start: u64, length: usize) -> parquet::errors::Result<Bytes> {
        self.bytes(start, length)
            .map_err(|e| ParquetError::External(Box::new(e)))
    }
}

/// A file read on from a place in it.
pub(crate) struct ReadFrom {
    file: RandomAccess,
    at: u64,
}

impl Read for ReadFrom {
    fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
        let left = self.file.len().saturating_sub(self.at);
        let n = (buf.len() as u64).min(left) as usize;
        if n == 0 {
            return Ok(0);
        }
        let n = match &self.file {
            RandomAccess::File(file, _) => read_at(file, &mut buf[..n], self.at)?,
            RandomAccess::Store(file) => {
                let got = match file.held(self.at) {
                    Some(held) => held,
                    None => self.file.bytes(self.at, n).map_err(std::io::Error::other)?,
                };
                let n = n.min(got.len());
                buf[..n].copy_from_slice(&got[..n]);
                n
            }
        };
        self.at += n as u64;
        Ok(n)
    }
}
