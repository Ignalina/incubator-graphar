//! A store (S3, GCS, Azure, HDFS: any `object_store`) as the place of the files.
//!
//! A request takes long whatever it brings, so many are under way at the same time. Their
//! waiting is done by the tokio runtime the caller gives; no thread of the engine waits for one
//! answer.

use std::{
    future::Future,
    io::{self, Write},
    pin::{Pin, pin},
    sync::{
        Arc, Condvar, Mutex,
        atomic::{
            AtomicBool,
            Ordering::{Acquire, Release},
        },
    },
    task::{Context, Poll, Wake, Waker},
    thread::Thread,
};

use bytes::Bytes;
use futures_util::StreamExt;
use object_store::{
    GetOptions, ObjectStore, ObjectStoreExt, PutPayload, WriteMultipart, path::Path,
};
use tokio::{
    runtime::Handle,
    sync::mpsc::{Receiver, Sender, channel},
};

use super::{Error, FileSink, FileSource, Result, run::lock};

/// The requests under way at the same time.
const REQUESTS: usize = 32;

/// A file of more bytes than this is sent in parts.
const WHOLE: usize = 16 << 20;

/// The bytes of a part. S3 takes none under 5 MiB but the last.
const PART: usize = 8 << 20;

/// The parts of one file that are sent at the same time.
const PARTS: usize = 8;

/// How the files are asked for and sent.
#[derive(Debug, Clone, Copy)]
#[non_exhaustive]
pub struct StoreOptions {
    /// The requests under way at the same time.
    pub requests: usize,
    /// A file of more bytes than this is sent in parts (a multipart upload).
    pub whole: usize,
    /// The bytes of such a part.
    pub part: usize,
}

impl StoreOptions {
    /// The requests under way at the same time.
    pub fn requests(mut self, requests: usize) -> Self {
        self.requests = requests;
        self
    }

    /// A file of more bytes than this is sent in parts.
    pub fn whole(mut self, bytes: usize) -> Self {
        self.whole = bytes;
        self
    }

    /// The bytes of such a part.
    pub fn part(mut self, bytes: usize) -> Self {
        self.part = bytes;
        self
    }
}

impl Default for StoreOptions {
    fn default() -> Self {
        Self {
            requests: REQUESTS,
            whole: WHOLE,
            part: PART,
        }
    }
}

/// The files below a prefix of a store.
///
/// It is made for one run: what went wrong with the files it sends is told once.
#[derive(Clone)]
pub struct Store {
    store: Arc<dyn ObjectStore>,
    prefix: Path,
    io: Handle,
    options: StoreOptions,
    sent: Arc<Sent>,
}

/// The files that are being sent.
#[derive(Default)]
struct Sent {
    now: Mutex<Sending>,
    changed: Condvar,
}

#[derive(Default)]
struct Sending {
    files: usize,
    /// The first that went wrong.
    wrong: Option<Error>,
}

/// One file being sent. Dropped without a word of how it went, it went wrong: the runtime has
/// ended, or a panic.
struct Turn {
    sent: Arc<Sent>,
    path: String,
    ended: Option<io::Result<()>>,
}

impl Turn {
    /// Takes all of the turn, so that a task that uses this owns it until then.
    fn end(mut self, how: io::Result<()>) {
        self.ended = Some(how);
    }
}

impl Drop for Turn {
    fn drop(&mut self) {
        let lost = || Err(io::Error::other("the store gave no answer"));
        let ended = self.ended.take().unwrap_or_else(lost);
        let mut now = lock(&self.sent.now);
        now.files -= 1;
        if let Err(e) = ended {
            now.wrong.get_or_insert(Error::io(&self.path)(e));
        }
        self.sent.changed.notify_all();
    }
}

fn io_error(error: object_store::Error) -> io::Error {
    let kind = match &error {
        object_store::Error::NotFound { .. } => io::ErrorKind::NotFound,
        object_store::Error::PermissionDenied { .. } => io::ErrorKind::PermissionDenied,
        _ => io::ErrorKind::Other,
    };
    io::Error::new(kind, error)
}

/// Wakes the thread that waits in [`wait`]. The flag keeps the call when something else that
/// parks this thread in between has used it up.
struct Unpark {
    thread: Thread,
    woken: AtomicBool,
}

impl Wake for Unpark {
    fn wake(self: Arc<Self>) {
        self.woken.store(true, Release);
        self.thread.unpark();
    }
}

/// Do `work` on this thread, its IO on the runtime of `io`. Unlike the runtime's own `block_on`
/// this can be called from a thread that is in async code.
fn wait<T>(io: &Handle, work: impl Future<Output = T>) -> T {
    let _in = io.enter();
    let unpark = Arc::new(Unpark {
        thread: std::thread::current(),
        woken: AtomicBool::new(false),
    });
    let waker = Waker::from(unpark.clone());
    let mut context = Context::from_waker(&waker);
    let mut work = pin!(work);
    loop {
        if let Poll::Ready(done) = work.as_mut().poll(&mut context) {
            return done;
        }
        while !unpark.woken.swap(false, Acquire) {
            std::thread::park();
        }
    }
}

impl Store {
    /// The files below `prefix` of `store`; the requests are made on the runtime of `io`.
    pub fn new(store: Arc<dyn ObjectStore>, prefix: Path, io: Handle) -> Self {
        Self {
            store,
            prefix,
            io,
            options: StoreOptions::default(),
            sent: Arc::default(),
        }
    }

    pub fn with_options(mut self, options: StoreOptions) -> Self {
        self.options = StoreOptions {
            requests: options.requests.max(1),
            whole: options.whole,
            part: options.part.max(1),
        };
        self
    }

    fn path(&self, path: &str) -> Path {
        match self.prefix.as_ref() {
            "" => Path::from(path),
            prefix => Path::from(format!("{prefix}/{path}")),
        }
    }

    /// The bytes from `at` on, as they come, straight to their place.
    async fn get(&self, path: &Path, into: &mut [u8], at: u64) -> io::Result<()> {
        if into.is_empty() {
            return Ok(());
        }
        let range = at..at + into.len() as u64;
        let how = GetOptions::new().with_range(Some(range.clone()));
        let got = self.store.get_opts(path, how).await.map_err(io_error)?;
        let short = |bytes: u64| {
            let what = format!("{bytes} of {} bytes at {at}", range.end - range.start);
            io::Error::new(io::ErrorKind::UnexpectedEof, what)
        };
        if got.range != range {
            return Err(short(got.range.end.saturating_sub(at)));
        }
        let (mut parts, mut done) = (got.into_stream(), 0);
        while let Some(part) = parts.next().await {
            let part = part.map_err(io_error)?;
            let Some(to) = into.get_mut(done..done + part.len()) else {
                return Err(io::Error::other("more bytes than were asked for"));
            };
            to.copy_from_slice(&part);
            done += part.len();
        }
        match done == into.len() {
            true => Ok(()),
            false => Err(short(done as u64)),
        }
    }

    /// Send a file by `work`. Waits only while as many as are allowed are being sent.
    fn send(
        &self,
        path: &str,
        work: impl Future<Output = object_store::Result<()>> + Send + 'static,
    ) -> Result<()> {
        let mut now = lock(&self.sent.now);
        loop {
            if let Some(wrong) = now.wrong.take() {
                return Err(wrong);
            }
            if now.files < self.options.requests {
                break;
            }
            let woken = self.sent.changed.wait(now);
            now = woken.unwrap_or_else(|p| p.into_inner());
        }
        now.files += 1;
        drop(now);
        let turn = Turn {
            sent: self.sent.clone(),
            path: path.to_string(),
            ended: None,
        };
        self.io.spawn(async move {
            let ended = work.await.map_err(io_error);
            turn.end(ended);
        });
        Ok(())
    }
}

impl FileSource for Store {
    type File = Path;

    /// No request: a file that is not there is told by the first read.
    fn open(&self, path: &str) -> io::Result<Path> {
        Ok(self.path(path))
    }

    fn size(&self, file: &Path) -> io::Result<u64> {
        let meta = wait(&self.io, self.store.head(file));
        Ok(meta.map_err(io_error)?.size)
    }

    fn read(&self, file: &Path, into: &mut [u8], at: u64) -> io::Result<()> {
        wait(&self.io, self.get(file, into, at))
    }

    fn requests(&self) -> usize {
        self.options.requests
    }

    fn ask<'a>(
        &'a self,
        path: &'a str,
        into: &'a mut [u8],
        at: u64,
    ) -> Pin<Box<dyn Future<Output = io::Result<()>> + Send + 'a>> {
        Box::pin(async move { self.get(&self.path(path), into, at).await })
    }

    fn ask_size<'a>(
        &'a self,
        path: &'a str,
    ) -> Pin<Box<dyn Future<Output = io::Result<u64>> + Send + 'a>> {
        Box::pin(async move {
            let meta = self.store.head(&self.path(path)).await;
            Ok(meta.map_err(io_error)?.size)
        })
    }

    fn wait<T>(&self, work: impl Future<Output = T>) -> T {
        wait(&self.io, work)
    }
}

/// A file that is written piece by piece: kept while it is small, sent in parts from then on.
pub struct Upload {
    store: Store,
    path: String,
    kept: Vec<u8>,
    /// To the task that sends the parts: each part, and `None` for the end of the file.
    parts: Option<Sender<Option<Bytes>>>,
}

impl Upload {
    /// Send on what is kept. When the task has ended, it has said why ([`Turn`]).
    fn part(&mut self, bytes: Option<Bytes>) {
        if let Some(parts) = &self.parts {
            let _ = wait(&self.store.io, parts.send(bytes));
        }
    }
}

impl Write for Upload {
    fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
        self.kept.extend_from_slice(bytes);
        let options = self.store.options;
        if self.parts.is_none() && self.kept.len() > options.whole {
            let (to, from) = channel(PARTS);
            let work = in_parts(
                self.store.store.clone(),
                self.store.path(&self.path),
                options.part,
                from,
            );
            let sent = self.store.send(&self.path, work);
            sent.map_err(io::Error::other)?;
            self.parts = Some(to);
        }
        if self.parts.is_some() && self.kept.len() >= options.part {
            let part = std::mem::replace(&mut self.kept, Vec::with_capacity(options.part));
            self.part(Some(part.into()));
        }
        Ok(bytes.len())
    }

    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

/// Send the parts of a file. Without the `None` at the end it is given up, and is not there.
async fn in_parts(
    store: Arc<dyn ObjectStore>,
    path: Path,
    part: usize,
    mut from: Receiver<Option<Bytes>>,
) -> object_store::Result<()> {
    let upload = store.put_multipart(&path).await?;
    let mut upload = WriteMultipart::new_with_chunk_size(upload, part);
    while let Some(bytes) = from.recv().await {
        let Some(bytes) = bytes else {
            return upload.finish().await.map(drop);
        };
        if let Err(e) = upload.wait_for_capacity(PARTS).await {
            let _ = upload.abort().await;
            return Err(e);
        }
        upload.put(bytes);
    }
    upload.abort().await?;
    Err(object_store::Error::Generic {
        store: "parquetrotaryengine",
        source: "the file was given up".into(),
    })
}

impl FileSink for Store {
    type File = Upload;

    fn create(&self, path: &str) -> io::Result<Upload> {
        Ok(Upload {
            store: self.clone(),
            path: path.to_string(),
            kept: Vec::new(),
            parts: None,
        })
    }

    fn close(&self, mut file: Upload) -> io::Result<()> {
        let kept = std::mem::take(&mut file.kept);
        if file.parts.is_none() {
            return self
                .put(&file.path, vec![kept.into()])
                .map_err(io::Error::other);
        }
        if !kept.is_empty() {
            file.part(Some(kept.into()));
        }
        file.part(None);
        Ok(())
    }

    /// The bytes go out from where they are; the call does not wait for the answer.
    fn put(&self, path: &str, bytes: Vec<Bytes>) -> Result<()> {
        let all: usize = bytes.iter().map(Bytes::len).sum();
        if all > self.options.whole {
            let mut file = self.create(path).map_err(Error::io(path))?;
            for bytes in &bytes {
                file.write_all(bytes).map_err(Error::io(path))?;
            }
            return self.close(file).map_err(Error::io(path));
        }
        let (store, to) = (self.store.clone(), self.path(path));
        let payload = PutPayload::from_iter(bytes);
        self.send(path, async move { store.put(&to, payload).await.map(drop) })
    }

    fn finish(&self) -> Result<()> {
        let mut now = lock(&self.sent.now);
        while now.files > 0 {
            let woken = self.sent.changed.wait(now);
            now = woken.unwrap_or_else(|p| p.into_inner());
        }
        now.wrong.take().map_or(Ok(()), Err)
    }

    fn requests(&self) -> usize {
        self.options.requests
    }
}
