//! What can go wrong.

pub type Result<T> = std::result::Result<T, Error>;

#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum Error {
    #[error("{file}: {source}")]
    Io {
        file: String,
        source: std::io::Error,
    },
    #[error("{file}: {source}")]
    Parquet {
        file: String,
        source: parquet::errors::ParquetError,
    },
    /// What a [`FileHints`](crate::FileHints) says is not what the footer says.
    #[error("{file}: the hint disagrees with the file: {what}")]
    Hint { file: String, what: String },
    /// The file does not hold what is asked for, or not as the first file of its request does.
    #[error("{file}: {what}")]
    File { file: String, what: String },
    /// The files hold what is asked for in a form that the engine does not read. A plan says it
    /// before a part is read or an output is made, and of the first file of a request before
    /// another footer is read: a caller with another reader can go to that one.
    #[error("{file}: not supported: {what}")]
    Unsupported { file: String, what: String },
    /// The rows to skip are not in rising order, or not in the file.
    #[error("rows to skip: {0}")]
    Positions(String),
    /// There is no memory for the output or the slots.
    #[error("no memory for {0}")]
    Memory(String),
    /// The threads of the engine are at other work ([`ParquetRotaryEngine::pool`]). Nothing was
    /// read or written.
    ///
    /// [`ParquetRotaryEngine::pool`]: crate::ParquetRotaryEngine::pool
    #[error("the threads of the engine are at other work: nothing was read or written")]
    Busy,
    #[error("{0}")]
    Run(String),
}

impl Error {
    pub(crate) fn file(file: &str, what: impl Into<String>) -> Self {
        let (file, what) = (file.to_string(), what.into());
        Self::File { file, what }
    }

    pub(crate) fn unsupported(file: &str, what: impl Into<String>) -> Self {
        let (file, what) = (file.to_string(), what.into());
        Self::Unsupported { file, what }
    }

    pub(crate) fn hint(file: &str, what: impl Into<String>) -> Self {
        let (file, what) = (file.to_string(), what.into());
        Self::Hint { file, what }
    }

    pub(crate) fn io(file: &str) -> impl FnOnce(std::io::Error) -> Self {
        let file = file.to_string();
        move |source| Self::Io { file, source }
    }

    pub(crate) fn parquet(file: &str) -> impl Fn(parquet::errors::ParquetError) -> Self {
        let file = file.to_string();
        move |source| Self::Parquet {
            file: file.clone(),
            source,
        }
    }
}
