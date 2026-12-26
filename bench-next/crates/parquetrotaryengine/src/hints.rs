//! What a caller says of the files: which they are, what is known of them, what is wanted.

use parquet::arrow::arrow_reader::{RowSelection, RowSelector};

use crate::{Error, Result};

/// What is known of a file before it is opened. All of it is optional: what is missing is read
/// from the footer.
///
/// ```
/// # use parquetrotaryengine::FileHints;
/// let hints = FileHints::default().size(81_920).rows(10_000);
/// // the rows 3, 4 and 9999 are deleted (an Iceberg position delete file or deletion vector)
/// let hints = hints.skip_positions(10_000, [3, 4, 9_999])?;
/// # assert!(hints.skip_rows.is_some());
/// # Ok::<(), parquetrotaryengine::Error>(())
/// ```
#[derive(Debug, Clone, Default)]
#[non_exhaustive]
pub struct FileHints {
    /// The size of the file in bytes.
    pub size: Option<u64>,
    /// Its rows, those of `skip_rows` too.
    pub rows: Option<u64>,
    /// Where each row group starts.
    pub row_group_offsets: Option<Vec<u64>>,
    /// The bytes of a column in the file, all row groups together, by the number of the column.
    pub column_bytes: Option<Vec<(u32, u64)>>,
    /// The numbers of the columns without a null.
    pub never_null: Vec<u32>,
    /// The rows to skip and to read, all rows of the file in order. This is not only for the
    /// plan: the skipped rows are not in the output. A table with a column of byte arrays cannot
    /// be read with it: that is an error.
    pub skip_rows: Option<RowSelection>,
}

impl FileHints {
    /// The size of the file in bytes.
    pub fn size(mut self, bytes: u64) -> Self {
        self.size = Some(bytes);
        self
    }

    /// The rows of the file, those that are skipped too.
    pub fn rows(mut self, rows: u64) -> Self {
        self.rows = Some(rows);
        self
    }

    /// Where each row group starts in the file.
    pub fn row_group_offsets(mut self, offsets: impl IntoIterator<Item = u64>) -> Self {
        self.row_group_offsets = Some(offsets.into_iter().collect());
        self
    }

    /// The bytes of columns in the file, all row groups together: `(number of the column, bytes)`.
    pub fn column_bytes(mut self, bytes: impl IntoIterator<Item = (u32, u64)>) -> Self {
        self.column_bytes = Some(bytes.into_iter().collect());
        self
    }

    /// The numbers of the columns without a null.
    pub fn never_null(mut self, columns: impl IntoIterator<Item = u32>) -> Self {
        self.never_null = columns.into_iter().collect();
        self
    }

    /// The rows to skip and to read, all rows of the file in order.
    pub fn skip_rows(mut self, rows: RowSelection) -> Self {
        self.skip_rows = Some(rows);
        self
    }

    /// The rows to skip, by their numbers in the file in rising order; 0 is its first row. This
    /// is what an Iceberg position delete file and a deletion vector say. `rows_in_file` counts
    /// the skipped rows too, and is also the hint [`rows`](Self::rows) when that is not given.
    ///
    /// # Errors
    /// [`Error::Positions`] for a number that is not above the one before it, or not in the file.
    pub fn skip_positions(
        mut self,
        rows_in_file: u64,
        positions: impl IntoIterator<Item = u64>,
    ) -> Result<Self> {
        if usize::try_from(rows_in_file).is_err() {
            let what = format!("{rows_in_file} rows are more than fit in memory");
            return Err(Error::Positions(what));
        }
        let mut runs: Vec<RowSelector> = Vec::new();
        // the first row that is in no run yet
        let mut at = 0;
        for row in positions {
            if row >= rows_in_file {
                let what = format!("row {row} of a file with {rows_in_file} rows");
                return Err(Error::Positions(what));
            }
            if row < at {
                return Err(Error::Positions(format!("row {row} after row {}", at - 1)));
            }
            if row > at {
                runs.push(RowSelector::select((row - at) as usize));
            }
            match runs.last_mut() {
                Some(run) if run.skip => run.row_count += 1,
                _ => runs.push(RowSelector::skip(1)),
            }
            at = row + 1;
        }
        self.rows.get_or_insert(rows_in_file);
        self.skip_rows = None;
        if at > 0 {
            if at < rows_in_file {
                runs.push(RowSelector::select((rows_in_file - at) as usize));
            }
            self.skip_rows = Some(runs.into());
        }
        Ok(self)
    }
}

/// The files of a table, in the order of their rows in the output, as paths a
/// [`FileSource`](crate::FileSource) opens.
pub trait FileCatalog: Sync {
    fn files(&self) -> Vec<(String, FileHints)>;
}

impl FileCatalog for Vec<(String, FileHints)> {
    fn files(&self) -> Vec<(String, FileHints)> {
        self.clone()
    }
}

/// Files with the same columns, and the columns wanted of them. Several requests are read in
/// one run, their parts mixed.
#[derive(Clone, Copy)]
#[non_exhaustive]
pub struct Request<'a> {
    pub(crate) files: &'a dyn FileCatalog,
    /// `None`: all.
    pub(crate) columns: Option<&'a [&'a str]>,
    pub(crate) without: &'a [&'a str],
}

impl<'a> Request<'a> {
    /// The columns `columns` of `files`. Other columns in the files are not looked at.
    pub fn new(files: &'a dyn FileCatalog, columns: &'a [&'a str]) -> Self {
        Self {
            files,
            columns: Some(columns),
            without: &[],
        }
    }

    /// Every column of `files`, in the order of the first file. A file with more, fewer or other
    /// columns than the first is an error.
    pub fn all(files: &'a dyn FileCatalog) -> Self {
        Self {
            files,
            columns: None,
            without: &[],
        }
    }

    /// The same without the columns `names`: they are not read, and the files need not have them.
    pub fn without(mut self, names: &'a [&'a str]) -> Self {
        self.without = names;
        self
    }
}
