//! Where the bytes come from.

use std::{
    fs::File,
    future::Future,
    io,
    path::{Path, PathBuf},
    pin::Pin,
};

use super::plan::PAGE;

/// A place with files that are read in parts. A folder is one ([`Folder`]); a store is
/// another (`Store`, a feature).
pub trait FileSource: Sync {
    type File: Send;

    fn open(&self, path: &str) -> io::Result<Self::File>;

    /// The size of an open file.
    fn size(&self, file: &Self::File) -> io::Result<u64>;

    /// Fill `into` with the bytes from `at` on, all of it or an error.
    fn read(&self, file: &Self::File, into: &mut [u8], at: u64) -> io::Result<()>;

    /// How many reads one thread has under way at the same time, by [`ask`](Self::ask), when a
    /// read is mostly a wait for an answer. 0: a thread does one [`read`](Self::read) at a time.
    fn requests(&self) -> usize {
        0
    }

    /// A part is read from the start of the page of this many bytes that holds its first byte.
    /// 4 KiB where the files lie in the pages of the kernel. 1 where a read is a request: the
    /// start of a page has no use there, and neighbours in a file, which one request can bring,
    /// do not overlap.
    fn page(&self) -> u64 {
        match self.requests() {
            0 => PAGE,
            _ => 1,
        }
    }

    /// [`read`](Self::read) of the file at `path`, for [`wait`](Self::wait).
    fn ask<'a>(
        &'a self,
        path: &'a str,
        into: &'a mut [u8],
        at: u64,
    ) -> Pin<Box<dyn Future<Output = io::Result<()>> + Send + 'a>> {
        Box::pin(async move { self.read(&self.open(path)?, into, at) })
    }

    /// [`size`](Self::size) of the file at `path`, for [`wait`](Self::wait).
    fn ask_size<'a>(
        &'a self,
        path: &'a str,
    ) -> Pin<Box<dyn Future<Output = io::Result<u64>> + Send + 'a>> {
        Box::pin(async move { self.size(&self.open(path)?) })
    }

    /// Do `work`, which is made of [`ask`](Self::ask) and [`ask_size`](Self::ask_size), on this
    /// thread.
    fn wait<T>(&self, work: impl Future<Output = T>) -> T {
        // the reads of a place without requests are done when they are polled
        futures_util::FutureExt::now_or_never(work).expect("no read of it waits")
    }
}

/// A folder on a local disk; a path is taken from it.
#[derive(Debug, Clone)]
pub struct Folder(PathBuf);

impl Folder {
    pub fn new(dir: impl AsRef<Path>) -> Self {
        Self(dir.as_ref().to_path_buf())
    }

    pub(super) fn path(&self, path: &str) -> PathBuf {
        self.0.join(path)
    }
}

impl FileSource for Folder {
    type File = File;

    fn open(&self, path: &str) -> io::Result<File> {
        File::open(self.path(path))
    }

    fn size(&self, file: &File) -> io::Result<u64> {
        Ok(file.metadata()?.len())
    }

    #[cfg(unix)]
    fn read(&self, file: &File, into: &mut [u8], at: u64) -> io::Result<()> {
        std::os::unix::fs::FileExt::read_exact_at(file, into, at)
    }

    #[cfg(windows)]
    fn read(&self, file: &File, mut into: &mut [u8], mut at: u64) -> io::Result<()> {
        while !into.is_empty() {
            match std::os::windows::fs::FileExt::seek_read(file, into, at)? {
                0 => return Err(io::ErrorKind::UnexpectedEof.into()),
                n => {
                    into = &mut into[n..];
                    at += n as u64;
                }
            }
        }
        Ok(())
    }
}
