//! Where the files that are written go.

use std::{
    fs::File,
    io::{self, Write},
};

use bytes::Bytes;

use super::{Error, Folder, Result};

/// A place files are written to, each from its first byte to its last. A folder is one
/// ([`Folder`]); a store is another (`Store`, a feature).
pub trait FileSink: Sync {
    type File: Write + Send;

    /// A new file at `path`, with the folders it needs; one that is there is replaced.
    fn create(&self, path: &str) -> io::Result<Self::File>;

    /// All of the file is written.
    fn close(&self, file: Self::File) -> io::Result<()>;

    /// A whole file at `path`: `bytes`, one after the other.
    fn put(&self, path: &str, bytes: Vec<Bytes>) -> Result<()> {
        let written = (|| {
            let mut file = self.create(path)?;
            for bytes in &bytes {
                file.write_all(bytes)?;
            }
            self.close(file)
        })();
        written.map_err(Error::io(path))
    }

    /// Wait until every file that was closed or put is at its place. A place that is not done
    /// with a file when `close` or `put` returns tells here, or at the next file, what went
    /// wrong. A run calls it once, after the last file of its last seat, also after an error.
    fn finish(&self) -> Result<()> {
        Ok(())
    }

    /// How many files can be on their way at the same time after `put` has returned. Each keeps
    /// its slot for that time. 0: the place is done with the bytes when `put` returns.
    fn requests(&self) -> usize {
        0
    }
}

impl FileSink for Folder {
    type File = File;

    fn create(&self, path: &str) -> io::Result<File> {
        let path = self.path(path);
        if let Some(folder) = path.parent() {
            std::fs::create_dir_all(folder)?;
        }
        File::create(path)
    }

    fn close(&self, _: File) -> io::Result<()> {
        Ok(())
    }
}
