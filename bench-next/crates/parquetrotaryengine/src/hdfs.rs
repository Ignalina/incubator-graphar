//! Files on HDFS, written without the client's fixed wait.
//!
//! A file can be closed when the namenode has heard of its last block from a datanode. That word
//! comes a moment after the client has asked, so the first answer is "not yet", and `hdfs-native`
//! then sleeps half a second before it asks again. Here it asks again as soon as the namenode
//! knows the length of the file.

use std::{
    fmt,
    future::Future,
    ops::Range,
    pin::pin,
    time::{Duration, Instant},
};

use async_trait::async_trait;
use futures_util::{
    StreamExt, TryStreamExt,
    future::{Either, select},
    stream::{self, BoxStream, FuturesUnordered},
};
use hdfs_native::{Client, HdfsError, WriteOptions, file::FileWriter};
use hdfs_native_object_store::HdfsObjectStore;
use object_store::{
    CopyOptions, Error, GetOptions, GetResult, ListResult, MultipartUpload, ObjectMeta,
    ObjectStore, PutMode, PutMultipartOptions, PutOptions, PutPayload, PutResult, RenameOptions,
    Result, path::Path,
};
use tokio::{
    runtime::Handle,
    time::{sleep, timeout},
};

/// The first pause between two questions; each next one is twice as long.
const PAUSE: Duration = Duration::from_millis(1);

/// The longest pause.
const LONGEST: Duration = Duration::from_millis(250);

/// As long as `hdfs-native` itself goes on asking.
const GIVE_UP: Duration = Duration::from_secs(15);

/// The folders that are listed at the same time.
const LISTS: usize = 32;

/// Files on HDFS as an [`ObjectStore`]: [`HdfsObjectStore`], but for how a file is closed and
/// how the files below a folder are found.
///
/// A file is written under another name and renamed when it is whole, as there. One sent in parts
/// is left to it.
///
/// ```no_run
/// use std::sync::Arc;
///
/// use parquetrotaryengine::{
///     FileHints, HdfsStore, Options, ParquetRotaryEngine, Request, Store,
///     hdfs_native::ClientBuilder, object_store::path::Path,
/// };
///
/// # fn main() -> Result<(), Box<dyn std::error::Error>> {
/// let runtime = tokio::runtime::Runtime::new()?;
/// let client = ClientBuilder::new()
///     .with_url("hdfs://namenode:8020")
///     .build()?;
/// let store = Arc::new(HdfsStore::from(client));
/// let files = Store::new(store, Path::from("warehouse"), runtime.handle().clone());
///
/// let mut engine = ParquetRotaryEngine::new(Options::default());
/// let parts = vec![("edges/part0.parquet".to_string(), FileHints::default())];
/// let tables = engine.read(&files, &[Request::all(&parts)])?;
/// # Ok(())
/// # }
/// ```
#[derive(Debug, Clone)]
pub struct HdfsStore {
    client: Client,
    rest: HdfsObjectStore,
}

impl From<Client> for HdfsStore {
    fn from(client: Client) -> Self {
        Self {
            rest: client.clone().into(),
            client,
        }
    }
}

impl fmt::Display for HdfsStore {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("HdfsStore")
    }
}

/// The one who writes a file.
trait Writer {
    /// Ask the namenode to close the file, and again after a sleep when it says "not yet".
    fn close(&mut self) -> impl Future<Output = hdfs_native::Result<()>> + Send;
}

/// What the namenode says of that file.
trait Namenode {
    /// Its length: 0 before the first question to close it has come.
    fn length(&self) -> impl Future<Output = hdfs_native::Result<usize>> + Send;
    /// Whether the file is closed.
    fn closed(&self) -> impl Future<Output = hdfs_native::Result<bool>> + Send;
}

impl Writer for FileWriter {
    fn close(&mut self) -> impl Future<Output = hdfs_native::Result<()>> + Send {
        FileWriter::close(self)
    }
}

struct At<'a> {
    client: &'a Client,
    path: &'a str,
}

impl Namenode for At<'_> {
    async fn length(&self) -> hdfs_native::Result<usize> {
        Ok(self.client.get_file_info(self.path).await?.length)
    }

    /// Says yes to a file that is closed. One that is not has lost its writer by now, and the
    /// namenode begins to close it itself.
    async fn closed(&self) -> hdfs_native::Result<bool> {
        self.client.recover_lease(self.path).await
    }
}

/// Close the file of `writer`, all of whose `length` bytes are written.
async fn close(
    writer: &mut (impl Writer + Send),
    namenode: &(impl Namenode + Sync),
    length: usize,
) -> hdfs_native::Result<()> {
    if length == 0 {
        // no block to hear of
        return writer.close().await;
    }
    let start = Instant::now();
    let mut pause = PAUSE;
    // how long the namenode takes to answer
    let mut answer = Duration::ZERO;
    {
        // Only the first question names the last block. It is given up when the namenode has it.
        let mut closing = pin!(writer.close());
        loop {
            match select(closing.as_mut(), pin!(sleep(pause))).await {
                Either::Left((done, _)) => return done,
                Either::Right(_) => {}
            }
            let asked = Instant::now();
            match select(closing.as_mut(), pin!(namenode.length())).await {
                Either::Left((done, _)) => return done,
                Either::Right((known, _)) => {
                    answer = answer.max(asked.elapsed());
                    if known? == length {
                        break;
                    }
                }
            }
            pause = (pause * 2).min(LONGEST);
        }
        // its answer may be on the way
        if let Either::Left((done, _)) = select(closing.as_mut(), pin!(sleep(answer))).await {
            return done;
        }
    }
    pause = PAUSE;
    loop {
        match timeout(pause.max(answer * 4), writer.close()).await {
            Ok(Ok(())) => return Ok(()),
            // it may have been closed by a question whose answer was not waited for
            Ok(Err(e)) => {
                return match namenode.closed().await {
                    Ok(true) => Ok(()),
                    _ => Err(e),
                };
            }
            Err(_) if start.elapsed() > GIVE_UP => {
                let what = "the namenode did not close the file in time";
                return Err(HdfsError::OperationFailed(what.into()));
            }
            Err(_) => pause = (pause * 2).min(LONGEST),
        }
    }
}

fn error(error: HdfsError) -> Error {
    match error {
        HdfsError::FileNotFound(ref path) => Error::NotFound {
            path: path.clone(),
            source: Box::new(error),
        },
        HdfsError::AlreadyExists(ref path) => Error::AlreadyExists {
            path: path.clone(),
            source: Box::new(error),
        },
        _ => Error::Generic {
            store: "HdfsStore",
            source: Box::new(error),
        },
    }
}

/// The files below `from`, of [`LISTS`] folders at the same time. The namenode tells of one
/// folder a call, and the client's own walk asks for one after the other.
fn walk<S: ObjectStore + Clone>(
    store: S,
    from: Option<Path>,
) -> BoxStream<'static, Result<ObjectMeta>> {
    let list = move |folder: Option<Path>| {
        let store = store.clone();
        async move { store.list_with_delimiter(folder.as_ref()).await }
    };
    let asked = FuturesUnordered::from_iter([list(from)]);
    stream::try_unfold((asked, Vec::new()), move |(mut asked, mut folders)| {
        let list = list.clone();
        async move {
            let found: Option<ListResult> = asked.try_next().await?;
            let Some(found) = found else {
                return Ok::<_, Error>(None);
            };
            folders.extend(found.common_prefixes);
            while asked.len() < LISTS
                && let Some(folder) = folders.pop()
            {
                asked.push(list(Some(folder)));
            }
            let files = stream::iter(found.objects.into_iter().map(Ok));
            Ok(Some((files, (asked, folders))))
        }
    })
    .try_flatten()
    .boxed()
}

impl HdfsStore {
    /// A new file beside `folder`/`name` to write it in, by the names [`HdfsObjectStore`] gives.
    async fn beside(&self, folder: &str, name: &str) -> hdfs_native::Result<(FileWriter, String)> {
        let mut n = 1;
        loop {
            let path = format!("{folder}/.{name}.tmp.{n}");
            match self.client.create(&path, WriteOptions::default()).await {
                Ok(file) => return Ok((file, path)),
                Err(HdfsError::AlreadyExists(_)) => n += 1,
                Err(e) => return Err(e),
            }
        }
    }

    async fn write(&self, to: &str, payload: PutPayload, over: bool) -> hdfs_native::Result<()> {
        if !over && self.client.get_file_info(to).await.is_ok() {
            return Err(HdfsError::AlreadyExists(to.to_string()));
        }
        let (folder, name) = to.rsplit_once('/').unwrap_or(("", to));
        let (mut file, path) = self.beside(folder, name).await?;
        let length = payload.content_length();
        for bytes in payload {
            file.write_bytes(bytes).await?;
        }
        let namenode = At {
            client: &self.client,
            path: &path,
        };
        close(&mut file, &namenode, length).await?;
        self.client.rename(&path, to, over).await
    }
}

#[async_trait]
impl ObjectStore for HdfsStore {
    async fn put_opts(&self, to: &Path, payload: PutPayload, how: PutOptions) -> Result<PutResult> {
        let over = match how.mode {
            PutMode::Create => false,
            PutMode::Overwrite => true,
            PutMode::Update(_) => return self.rest.put_opts(to, payload, how).await,
        };
        if Handle::try_current().is_err() {
            // the pauses need a tokio runtime, the client itself does not
            return self.rest.put_opts(to, payload, how).await;
        }
        let written = self.write(&format!("/{to}"), payload, over).await;
        written.map_err(error)?;
        Ok(PutResult {
            e_tag: None,
            version: None,
            extensions: Default::default(),
        })
    }

    async fn put_multipart_opts(
        &self,
        to: &Path,
        how: PutMultipartOptions,
    ) -> Result<Box<dyn MultipartUpload>> {
        self.rest.put_multipart_opts(to, how).await
    }

    async fn get_opts(&self, from: &Path, how: GetOptions) -> Result<GetResult> {
        self.rest.get_opts(from, how).await
    }

    async fn get_ranges(&self, from: &Path, ranges: &[Range<u64>]) -> Result<Vec<bytes::Bytes>> {
        self.rest.get_ranges(from, ranges).await
    }

    fn delete_stream(
        &self,
        all: BoxStream<'static, Result<Path>>,
    ) -> BoxStream<'static, Result<Path>> {
        self.rest.delete_stream(all)
    }

    fn list(&self, below: Option<&Path>) -> BoxStream<'static, Result<ObjectMeta>> {
        walk(self.rest.clone(), below.cloned())
    }

    async fn list_with_delimiter(&self, below: Option<&Path>) -> Result<ListResult> {
        self.rest.list_with_delimiter(below).await
    }

    async fn copy_opts(&self, from: &Path, to: &Path, how: CopyOptions) -> Result<()> {
        self.rest.copy_opts(from, to, how).await
    }

    /// One call to the namenode; without this it would be a copy.
    async fn rename_opts(&self, from: &Path, to: &Path, how: RenameOptions) -> Result<()> {
        self.rest.rename_opts(from, to, how).await
    }
}

#[cfg(test)]
mod tests {
    use std::sync::{Arc, Mutex};

    use object_store::{ObjectStoreExt, memory::InMemory};

    use super::*;

    async fn names(files: BoxStream<'static, Result<ObjectMeta>>) -> Vec<String> {
        let files: Vec<_> = files.try_collect().await.unwrap();
        let mut names: Vec<_> = files.iter().map(|f| f.location.to_string()).collect();
        names.sort();
        names
    }

    #[tokio::test]
    async fn all_files_below_a_folder_are_found_once() {
        let store = Arc::new(InMemory::new());
        for part in 0..2 * LISTS {
            for path in [
                format!("a/p{part}/x"),
                format!("a/p{part}/b/y"),
                format!("c{part}"),
            ] {
                store.put(&Path::from(path), "1".into()).await.unwrap();
            }
        }
        for from in [None, Some("a"), Some("a/p1"), Some("a/p1/x"), Some("none")] {
            let from = from.map(Path::from);
            let found = names(walk(store.clone(), from.clone())).await;
            assert_eq!(found, names(store.list(from.as_ref())).await, "{from:?}");
        }
        assert_eq!(names(walk(store, None)).await.len(), 6 * LISTS);
    }

    /// `HDFS_TEST_FOLDER=hdfs://127.0.0.1:19000/files`: a folder this test may write in.
    #[tokio::test(flavor = "multi_thread")]
    #[ignore = "needs a running HDFS"]
    async fn files_are_put_listed_and_moved_on_hdfs() {
        let url = std::env::var("HDFS_TEST_FOLDER").expect("HDFS_TEST_FOLDER=<URL of a folder>");
        let (host, folder) = url.split_at(url.rfind('/').unwrap());
        let client = hdfs_native::ClientBuilder::new().with_url(host).build();
        let store = HdfsStore::from(client.unwrap());
        let top = Path::from(folder).join("moved");
        let at = |name: &str| Path::from(format!("{top}/{name}"));
        for name in ["a/1", "a/b/2", "empty"] {
            let bytes = if name == "empty" { "" } else { name };
            store
                .put(&at(name), bytes.to_string().into())
                .await
                .unwrap();
        }
        let full = |of: &[&str]| of.iter().map(|n| at(n).to_string()).collect::<Vec<_>>();
        assert_eq!(
            names(store.list(Some(&top))).await,
            full(&["a/1", "a/b/2", "empty"])
        );
        let again = PutMode::Create.into();
        let again = store.put_opts(&at("a/1"), "3".into(), again).await;
        assert!(
            matches!(again, Err(Error::AlreadyExists { .. })),
            "{again:?}"
        );
        store.rename(&at("a/1"), &at("c/3")).await.unwrap();
        assert_eq!(
            names(store.list(Some(&top))).await,
            full(&["a/b/2", "c/3", "empty"])
        );
        let got = store.get(&at("c/3")).await.unwrap().bytes().await.unwrap();
        assert_eq!(&got[..], b"a/1");
        store.client.delete(&format!("/{top}"), true).await.unwrap();
    }

    /// A namenode that says "not yet" to the first questions, and a writer that sleeps for ever
    /// after a "not yet", where `hdfs-native` sleeps half a second.
    #[derive(Clone, Default)]
    struct Fake {
        now: Arc<Mutex<Now>>,
        not_yet: usize,
        /// The answer to the question that closes the file never comes.
        answer_is_lost: bool,
        broken: bool,
    }

    #[derive(Default)]
    struct Now {
        closed: bool,
        questions: usize,
    }

    impl Fake {
        fn questions(&self) -> usize {
            self.now.lock().unwrap().questions
        }
    }

    impl Writer for Fake {
        async fn close(&mut self) -> hdfs_native::Result<()> {
            if self.broken {
                return Err(HdfsError::OperationFailed("no datanode".into()));
            }
            let yes = {
                let mut now = self.now.lock().unwrap();
                now.questions += 1;
                if now.closed {
                    return Err(HdfsError::OperationFailed("no lease".into()));
                }
                now.closed = now.questions > self.not_yet;
                now.closed
            };
            if yes && !self.answer_is_lost {
                return Ok(());
            }
            std::future::pending().await
        }
    }

    impl Namenode for Fake {
        async fn length(&self) -> hdfs_native::Result<usize> {
            Ok(if self.questions() > 0 { 8 } else { 0 })
        }

        async fn closed(&self) -> hdfs_native::Result<bool> {
            Ok(self.now.lock().unwrap().closed)
        }
    }

    async fn closing(fake: &Fake, length: usize) -> hdfs_native::Result<()> {
        // long past what any machine needs: the end of a test that would wait for ever
        let for_ever = Duration::from_secs(120);
        let mut writer = fake.clone();
        let done = timeout(for_ever, close(&mut writer, fake, length)).await;
        done.expect("it waits for the sleep of the client")
    }

    #[tokio::test]
    async fn a_file_is_closed_without_the_clients_sleep() {
        for not_yet in [1, 4] {
            let fake = Fake {
                not_yet,
                ..Default::default()
            };
            closing(&fake, 8).await.unwrap();
            assert!(fake.now.lock().unwrap().closed);
            assert_eq!(fake.questions(), not_yet + 1);
        }
    }

    #[tokio::test]
    async fn a_file_closed_at_once_is_asked_for_once() {
        for length in [0, 8] {
            let fake = Fake::default();
            closing(&fake, length).await.unwrap();
            assert_eq!(fake.questions(), 1);
        }
    }

    #[tokio::test]
    async fn a_lost_answer_is_no_error() {
        let fake = Fake {
            answer_is_lost: true,
            ..Default::default()
        };
        closing(&fake, 8).await.unwrap();
        assert!(fake.now.lock().unwrap().closed);
    }

    #[tokio::test]
    async fn a_file_that_cannot_be_closed_is_an_error() {
        let fake = Fake {
            broken: true,
            ..Default::default()
        };
        let done = closing(&fake, 8).await;
        assert!(done.unwrap_err().to_string().contains("no datanode"));
    }
}
