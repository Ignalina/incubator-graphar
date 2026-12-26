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

//! Whole tables of Parquet files read and written by the rotary engine (crate
//! `parquetrotaryengine`) on the threads of a location. This file alone says which work the engine
//! gets.
//!
//! It does not get a table of at most [`SMALL`] bytes in a folder, one small file in a store, another
//! format, a column it does not read, a call that may use one thread only, and a call that comes
//! while it works for another one. These are read and written file by file, by
//! [`Cores::par_map`](crate::cores::Cores::par_map).

use std::{
    ops::Range,
    sync::{
        Arc, Mutex, MutexGuard, TryLockError,
        atomic::{AtomicBool, Ordering::Relaxed},
    },
};

use arrow_array::RecordBatch;
use gatling::gatling_map::Pool;
use parquet::errors::ParquetError;
use parquetrotaryengine::{
    Error, FileHints, Folder, NewFile, Options, ParquetRotaryEngine, Piece, Request, SMALL, Table,
    Written,
};

use crate::{
    GraphArError, Location, Result,
    location::{ChunkFile, Place, key},
    types::FileType,
};

#[cfg(test)]
pub(crate) mod tests;

/// The memory that the engine keeps between its runs, so that the next one need not ask for it: so
/// many bytes of its buffers, and as many of the tables it has read and that were dropped.
const KEPT: usize = 256 << 20;

/// The threads that read and write the files for the workers.
const FILES: usize = 4;

/// The engine of a location, and its threads, which do all other work of the location too.
pub(crate) struct Engine {
    pool: Arc<Pool>,
    /// Reads or writes for one call at a time.
    engine: Mutex<ParquetRotaryEngine>,
}

impl Engine {
    /// The threads are started here: a worker for each of `cores`, and those that read and write
    /// the files for them.
    pub(crate) fn new(cores: usize) -> Self {
        let options = Options::default().workers(cores).reads(FILES).keep(KEPT);
        let engine = ParquetRotaryEngine::new(options);
        Self {
            pool: engine.pool(),
            engine: Mutex::new(engine),
        }
    }

    /// How many threads it has with so many cores.
    pub(crate) fn threads(cores: usize) -> usize {
        cores + FILES
    }

    pub(crate) fn pool(&self) -> &Arc<Pool> {
        &self.pool
    }

    /// The engine for a call with at most `threads` workers, or `None` while it has another one. A
    /// call does not wait for it: file by file it has the same threads.
    fn free(&self, threads: Option<usize>) -> Option<MutexGuard<'_, ParquetRotaryEngine>> {
        // from one of its threads: the job this one is part of has the engine or keeps it from a run
        if self.pool.inside() {
            return None;
        }
        let mut engine = match self.engine.try_lock() {
            Ok(engine) => engine,
            // a run comes to its end before its panic is raised here
            Err(TryLockError::Poisoned(engine)) => engine.into_inner(),
            Err(TryLockError::WouldBlock) => return None,
        };
        engine.at_most(threads);
        Some(engine)
    }
}

/// Whether a table of `files` files with `bytes` is worth a run of the engine. In a folder a run has
/// a price of about half a millisecond, and with one core nothing to give. A request to a store takes
/// longer than that, and the engine has many under way at the same time, however many cores there
/// are: file by file each thread waits for its own.
fn worth_a_run(location: &Location, files: usize, bytes: u64) -> bool {
    #[cfg(test)]
    if let Some(run) = tests::RUN.get() {
        return run && bytes > 0;
    }
    match location.is_store() {
        true => files > 1 || bytes > SMALL,
        false => bytes > SMALL && location.cores().count() > 1,
    }
}

/// The engine of `location` for a table of `files` files with `bytes`, when that is worth a run and
/// the engine is free.
pub(crate) fn engine_for(
    location: &Location,
    threads: Option<usize>,
    files: usize,
    bytes: u64,
) -> Option<MutexGuard<'_, ParquetRotaryEngine>> {
    if threads == Some(1) || !worth_a_run(location, files, bytes) {
        return None;
    }
    let engine = location.cores().engine().free(threads)?;
    #[cfg(test)]
    tests::count(true);
    Some(engine)
}

/// Why a run of the engine gave nothing.
pub(crate) enum Stopped {
    /// It did not take the work, or it met a file that does not hold what it must. File by file the
    /// work is done, or the error is that of the file.
    Declined(Error),
    Failed(GraphArError),
}

impl From<Error> for Stopped {
    fn from(e: Error) -> Self {
        match e {
            Error::Busy | Error::Unsupported { .. } | Error::Hint { .. } | Error::File { .. } => {
                Self::Declined(e)
            }
            e => Self::Failed(ours(e)),
        }
    }
}

impl From<GraphArError> for Stopped {
    fn from(e: GraphArError) -> Self {
        Self::Failed(e)
    }
}

impl From<Stopped> for GraphArError {
    fn from(stopped: Stopped) -> Self {
        match stopped {
            Stopped::Declined(e) => Self::Other(e.to_string()),
            Stopped::Failed(e) => e,
        }
    }
}

/// An error of the engine as the error that the same file gives when it is read or written alone.
fn ours(e: Error) -> GraphArError {
    match e {
        Error::Io { file, source } => match source.downcast::<object_store::Error>() {
            Ok(e) => GraphArError::ObjectStore(e),
            Err(e) => GraphArError::Io(std::io::Error::new(e.kind(), format!("{file}: {e}"))),
        },
        Error::Parquet { file, source } => {
            GraphArError::Parquet(ParquetError::General(format!("{file}: {source}")))
        }
        Error::Hint { file, what } => GraphArError::Other(format!("{file}: {what}")),
        e => GraphArError::Other(e.to_string()),
    }
}

/// What a run gave, or `None` when the work is to be done file by file.
pub(crate) fn unless_declined<T>(run: std::result::Result<T, Stopped>) -> Result<Option<T>> {
    match run {
        Ok(done) => Ok(Some(done)),
        Err(Stopped::Declined(_)) => {
            #[cfg(test)]
            tests::count(false);
            Ok(None)
        }
        Err(Stopped::Failed(e)) => Err(e),
    }
}

/// The batches a table is read to.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum Batches {
    /// One for each of its files.
    OfFiles,
    /// One.
    OfTables,
}

/// A table to read: files with the same columns.
pub(crate) struct Wanted<'a> {
    /// Each with the rows it must hold.
    pub files: Vec<&'a ChunkFile>,
    pub file_type: &'a FileType,
    /// `None` is every column.
    pub columns: Option<&'a [&'a str]>,
}

impl Wanted<'_> {
    /// The engine reads Parquet, and it takes the columns of a table from its first file.
    fn fits(&self) -> bool {
        *self.file_type == FileType::Parquet && !self.files.is_empty()
    }

    fn bytes(&self) -> u64 {
        self.files.iter().map(|chunk| chunk.file.size).sum()
    }

    fn has(&self, file: &str) -> bool {
        let mut files = self.files.iter();
        files.any(|chunk| key(&chunk.file.path) == file)
    }

    fn hinted(&self) -> Result<Vec<(String, FileHints)>> {
        self.files.iter().map(|chunk| chunk.hinted()).collect()
    }
}

impl ChunkFile {
    /// The file as the engine takes it: by its [`key`], also in a folder.
    pub(crate) fn hinted(&self) -> Result<(String, FileHints)> {
        let Self { file, rows } = self;
        if file.path.to_str().is_none() {
            let path = file.path.display();
            let what = format!("{path}: a name that is not UTF-8");
            return Err(GraphArError::Other(what));
        }
        let hints = FileHints::default().size(file.size);
        let hints = match rows.start() == rows.end() {
            true => hints.rows(*rows.end()),
            // its footer says how many there are
            false => hints,
        };
        Ok((key(&file.path), hints))
    }
}

/// The files of each table with what is known of them.
type Files = Vec<Vec<(String, FileHints)>>;

fn files_of(tables: &[&Wanted]) -> Result<Files> {
    tables.iter().map(|table| table.hinted()).collect()
}

fn requests_of<'a>(tables: &[&Wanted<'a>], files: &'a Files) -> Vec<Request<'a>> {
    let requests = tables.iter().zip(files).map(|(t, files)| match t.columns {
        Some(columns) => Request::new(files, columns),
        None => Request::all(files),
    });
    requests.collect()
}

/// A table that was read.
pub(crate) struct Whole {
    pub batches: Vec<RecordBatch>,
    /// The rows of each file in the table.
    pub files: Vec<Range<usize>>,
}

/// The tables `read` when each of their files has the rows it must.
fn whole(
    read: Vec<Table>,
    wanted: &[&Wanted],
    batches: Batches,
    pool: &Pool,
) -> std::result::Result<Vec<Whole>, Stopped> {
    let tables = read.into_iter().zip(wanted).map(|(table, wanted)| {
        let files = table.files.clone();
        for (ChunkFile { file, rows }, got) in wanted.files.iter().zip(&files) {
            if !rows.contains(&(got.len() as u64)) {
                let (file, needed) = (file.path.display(), rows.start());
                let what = format!("{file}: {} rows, {needed} needed", got.len());
                return Err(Stopped::Declined(Error::Run(what)));
            }
        }
        let batches = match batches {
            Batches::OfFiles => table.into_batches(pool)?,
            Batches::OfTables => vec![table.into_batch(pool)?],
        };
        Ok(Whole { batches, files })
    });
    tables.collect()
}

/// What the engine gave of tables that are given piece by piece.
pub(crate) enum Given {
    /// It does not read all of them. Nothing was given.
    None,
    All,
    /// Some, and then it met this file, which does not hold what it must.
    But(String, GraphArError),
}

impl Location {
    /// `tables`, the rows of each in the order of its files: those that the engine reads, all in
    /// one run. `None` for one that is to be read file by file.
    pub(crate) fn read_tables(
        &self,
        threads: Option<usize>,
        tables: &[Wanted],
        batches: Batches,
    ) -> Result<Vec<Option<Whole>>> {
        let mut out: Vec<Option<Whole>> = tables.iter().map(|_| None).collect();
        let mut fit: Vec<usize> = (0..tables.len()).filter(|i| tables[*i].fits()).collect();
        loop {
            let these: Vec<&Wanted> = fit.iter().map(|i| &tables[*i]).collect();
            let files = these.iter().map(|table| table.files.len()).sum();
            let bytes = these.iter().map(|table| table.bytes()).sum();
            let Some(mut engine) = engine_for(self, threads, files, bytes) else {
                return Ok(out);
            };
            let read = self.run_tables(&mut engine, &these);
            // the next call can have it while the null bitmaps are made
            drop(engine);
            let not_read_here = match &read {
                Err(Stopped::Declined(Error::Unsupported { file, .. })) => Some(file.clone()),
                _ => None,
            };
            let pool = self.cores().pool();
            let read = read.and_then(|read| whole(read, &these, batches, pool));
            if let Some(read) = unless_declined(read)? {
                for (i, table) in fit.into_iter().zip(read) {
                    out[i] = Some(table);
                }
                return Ok(out);
            }
            // it said so before it read anything: now without the table that has this file
            let Some(file) = not_read_here else {
                return Ok(out);
            };
            let before = fit.len();
            fit.retain(|i| !tables[*i].has(&file));
            if fit.len() == before {
                return Ok(out);
            }
        }
    }

    /// The rows of `tables`, columns of one table in as many files each, given to `f` piece by piece as
    /// soon as they are read, by the thread that read them. A piece has a batch for each of `tables`.
    pub(crate) fn give_pieces(
        &self,
        threads: Option<usize>,
        tables: &[Wanted],
        f: impl Fn(Piece) -> Result<()> + Sync,
    ) -> Result<Given> {
        let these: Vec<&Wanted> = tables.iter().collect();
        let files = these.iter().map(|table| table.files.len()).sum();
        let bytes = these.iter().map(|table| table.bytes()).sum();
        // a piece can be less than a file, and what reads the others gives whole files
        if !these.iter().all(|table| table.fits()) {
            return Ok(Given::None);
        }
        let Some(mut engine) = engine_for(self, threads, files, bytes) else {
            return Ok(Given::None);
        };
        let files = files_of(&these)?;
        let requests = requests_of(&these, &files);
        let called = AtomicBool::new(false);
        let give = |piece: Piece| {
            called.store(true, Relaxed);
            f(piece).map_err(Stopped::Failed)
        };
        let ran = match self.place() {
            Place::Folder(dir) => engine.for_each_piece(&Folder::new(dir), &requests, give),
            Place::Store(remote) => engine.for_each_piece(&remote.files()?, &requests, give),
        };
        drop(engine);
        match ran {
            // file by file the others would be given twice
            Err(Stopped::Declined(e)) if called.into_inner() => match &e {
                Error::Hint { file, .. } | Error::File { file, .. } => {
                    Ok(Given::But(file.clone(), ours(e)))
                }
                _ => Err(ours(e)),
            },
            ran => Ok(match unless_declined(ran.map(drop))? {
                Some(()) => Given::All,
                None => Given::None,
            }),
        }
    }

    /// The same by an engine of the caller.
    #[cfg(feature = "engine")]
    pub(crate) fn read_tables_by(
        &self,
        engine: &mut ParquetRotaryEngine,
        tables: &[Wanted],
        batches: Batches,
    ) -> std::result::Result<Vec<Whole>, Stopped> {
        let tables: Vec<&Wanted> = tables.iter().collect();
        let read = self.run_tables(engine, &tables)?;
        whole(read, &tables, batches, &engine.pool())
    }

    fn run_tables(
        &self,
        engine: &mut ParquetRotaryEngine,
        tables: &[&Wanted],
    ) -> std::result::Result<Vec<Table>, Stopped> {
        let files = files_of(tables)?;
        self.run(engine, &requests_of(tables, &files))
    }

    /// `requests`, files of this place, read by `engine`.
    pub(crate) fn run(
        &self,
        engine: &mut ParquetRotaryEngine,
        requests: &[Request],
    ) -> std::result::Result<Vec<Table>, Stopped> {
        Ok(match self.place() {
            Place::Folder(dir) => engine.read(&Folder::new(dir), requests)?,
            Place::Store(remote) => engine.read(&remote.files()?, requests)?,
        })
    }

    /// `files` written to this place by `engine`.
    pub(crate) fn put(
        &self,
        engine: &mut ParquetRotaryEngine,
        files: &[NewFile],
    ) -> std::result::Result<Written, Stopped> {
        Ok(match self.place() {
            Place::Folder(dir) => match self.durable_folder(dir) {
                Some(dir) => engine.write(&dir, files)?,
                None => engine.write(&Folder::new(dir), files)?,
            },
            Place::Store(remote) => engine.write(&remote.files()?, files)?,
        })
    }
}
