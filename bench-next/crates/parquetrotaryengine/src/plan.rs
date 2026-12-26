//! The plan: which bytes one worker takes, and where in the output its rows go. It is made
//! before the first part is read, from the hints and, where they do not say enough, the footers.

use std::{cmp::Reverse, collections::BinaryHeap, future::Future, ops::Range, sync::Arc};

use arrow_schema::SchemaRef;
use bytes::Bytes;
use futures_util::StreamExt;
use gatling::gatling_map::Pool;
use parquet::{
    basic::{ConvertedType, LogicalType, Type},
    errors::ParquetError,
    file::metadata::{
        ParquetMetaData, ParquetMetaDataOptions, ParquetMetaDataReader, ParquetStatisticsPolicy,
    },
    schema::types::{ColumnDescPtr, ColumnDescriptor},
};

use super::{
    Error, FileHints, Request, Result,
    arrow_out::{self, Origin},
    run::free_memory,
    source::FileSource,
};

/// A file of at most this many bytes goes whole to one worker; only a larger one is cut.
pub const SMALL: u64 = 4 << 20;

/// A column of a row group of a large file that writes fewer bytes than this to the output
/// shares its part with its neighbours in the file, until they write this much together. A part
/// has a price of its own (a read, a place in a slot, a hand-over, a reader of pages), and a
/// tiny column does not earn it. Where the place is asked
/// ([`FileSource::requests`](super::FileSource::requests)) none is shared: a request brings the
/// neighbours that fit in a slot, and small parts fill a slot best.
pub(super) const FLOOR: usize = 256 << 10;

/// A part is read from the start of the page of its file (4 KiB) that holds its first byte. The
/// kernel keeps a file in such pages, and a read copies them into a slot. Where the bytes lie
/// differently in the pages of the two, the copy can take several times as long: a reading seat
/// of an AMD Zen 4 copied 1.4 GB a second from byte 4 of a file and 4.9 GB from byte 0. So the
/// bytes before a part in its page are read with it; no worker looks at them. A place that is
/// not read this way says so ([`FileSource::page`](super::FileSource::page)).
pub(super) const PAGE: u64 = 4 << 10;

/// The end of a file that is read first for its footer.
const TAIL: u64 = 64 << 10;

/// To read and copy so many bytes for nothing costs more than to read the footer of a small file
/// first. 512 KiB and 1 MiB were measured too: they are slower.
const LEFT_OUT: u64 = 256 << 10;

/// What a part is of its file.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Cut {
    /// All rows of a small file. Its bytes are all of the file, with the footer; where the plan
    /// has read the footer, they go from the first to the last byte of the wanted columns
    /// (from the start of the page of the first, [`PAGE`]).
    WholeFile,
    /// One column of one row group; `column` is the place in the request.
    ColumnChunk { row_group: usize, column: usize },
    /// Columns of one row group that lie one after the other in the file, each too small for a
    /// part of its own ([`FLOOR`]): `count` columns of the request, from `first`.
    ColumnChunks {
        row_group: usize,
        first: usize,
        count: usize,
    },
}

/// The work of one worker at a time.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) struct Part {
    /// The number of the request.
    pub table: usize,
    /// The number of the file in the request.
    pub file: usize,
    /// Where it lies in the file.
    pub bytes: Range<u64>,
    pub cut: Cut,
    /// Its rows in the output.
    pub rows: Range<usize>,
    /// The bytes of its values in the output, for each column of the part; empty for a column
    /// that is not byte arrays.
    pub(super) text: Vec<Range<usize>>,
}

impl Part {
    /// The columns of the request this part has, of `all`.
    pub(super) fn columns(&self, all: usize) -> Range<usize> {
        match self.cut {
            Cut::WholeFile => 0..all,
            Cut::ColumnChunk { column, .. } => column..column + 1,
            Cut::ColumnChunks { first, count, .. } => first..first + count,
        }
    }

    pub(super) fn len(&self) -> usize {
        (self.bytes.end - self.bytes.start) as usize
    }
}

/// The type of the values of a column.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Kind {
    Bool,
    Int32,
    Int64,
    Float,
    Double,
    Bytes,
}

/// A wanted column of a table.
pub(super) struct Wanted {
    pub name: String,
    pub kind: Kind,
    /// Its number in the first file.
    pub leaf: usize,
    pub unsigned: bool,
    /// Whether a null can be in it.
    pub nullable: bool,
    /// The bytes of its values, for byte arrays.
    pub text: usize,
}

pub(super) struct FilePlan {
    pub path: String,
    pub hints: FileHints,
    pub size: u64,
    /// Read before the run, where the hints do not say enough.
    pub footer: Option<Arc<ParquetMetaData>>,
    /// The numbers of the wanted columns in it, where they are not those of the first file. This is
    /// known with the footer.
    pub leaves: Option<Vec<usize>>,
    /// Its rows in the output.
    pub rows: Range<usize>,
}

pub(super) struct TablePlan {
    pub files: Vec<FilePlan>,
    pub columns: Vec<Wanted>,
    pub rows: usize,
    /// Whether a file of the table has rows to skip.
    pub skips: bool,
    /// The columns that are not read where a file has them, when all others are wanted.
    all_but: Option<Vec<String>>,
    /// The first file, which the names and the types come from.
    pub origin: Arc<Origin>,
}

/// The parts of a run, in the order they are read: first the files with the heaviest part, and
/// the parts of a large file as they lie in it.
pub struct Plan {
    pub(super) tables: Vec<TablePlan>,
    pub(super) parts: Vec<Part>,
    /// Whether each file is one part with an output of its own ([`Plan::of_files`]).
    pub(super) alone: bool,
}

/// `f(i)` for every `i` below `n`, in the order of `i`, on the threads of `pool`. Without one, and
/// when there is only one to do, the calling thread does it alone and no other is woken.
pub(super) fn each<'p, T: Send>(
    pool: impl Into<Option<&'p Pool>>,
    n: usize,
    f: impl Fn(usize) -> T + Send + Sync,
) -> Result<Vec<T>> {
    let Some(pool) = pool.into().filter(|_| n > 1) else {
        return Ok((0..n).map(f).collect());
    };
    let mut all: Vec<Option<T>> = (0..n).map(|_| None).collect();
    pool.map_indexed(&mut all, |i| Some(f(i)));
    let all: Option<Vec<T>> = all.into_iter().collect();
    all.ok_or_else(|| Error::Run("a job was not done".into()))
}

/// The type of the values of a column, `None` for one that is not read here.
fn kind(column: &ColumnDescriptor) -> Option<Kind> {
    match column.physical_type() {
        _ if column.max_rep_level() > 0 || column.path().parts().len() > 1 => None,
        Type::BOOLEAN => Some(Kind::Bool),
        Type::INT32 => Some(Kind::Int32),
        Type::INT64 => Some(Kind::Int64),
        Type::FLOAT => Some(Kind::Float),
        Type::DOUBLE => Some(Kind::Double),
        Type::BYTE_ARRAY => Some(Kind::Bytes),
        Type::INT96 | Type::FIXED_LEN_BYTE_ARRAY => None,
    }
}

/// The name of the column of a table that a leaf belongs to.
fn root(column: &ColumnDescriptor) -> &str {
    column.path().parts().first().map_or("", String::as_str)
}

/// The number of the column `name` in a file. It is looked for at `guess` first, where the first
/// file has it: with hundreds of columns the search takes longer than the rest of a plan.
fn find(path: &str, footer: &ParquetMetaData, name: &str, guess: usize) -> Result<usize> {
    let columns = footer.file_metadata().schema_descr().columns();
    let is = |c: &ColumnDescPtr| root(c) == name;
    if columns.get(guess).is_some_and(is) {
        return Ok(guess);
    }
    let found = columns.iter().position(is);
    found.ok_or_else(|| Error::file(path, format!("no column `{name}`")))
}

/// Whether the integers of a column are to be taken as unsigned.
fn unsigned(column: &ColumnDescriptor) -> bool {
    use ConvertedType::{UINT_8, UINT_16, UINT_32, UINT_64};
    let old = matches!(
        column.converted_type(),
        UINT_8 | UINT_16 | UINT_32 | UINT_64
    );
    let new = column.logical_type_ref();
    old || matches!(new, Some(LogicalType::Integer(i)) if !i.is_signed)
}

/// A column of the first file, or why it is not read here.
fn wanted(path: &str, footer: &ParquetMetaData, leaf: usize) -> Result<Wanted> {
    let column = footer.file_metadata().schema_descr().column(leaf);
    let name = root(&column);
    let Some(kind) = kind(&column) else {
        let what = match column.path().parts().len() > 1 || column.max_rep_level() > 0 {
            true => "a nested column".to_string(),
            false => column.physical_type().to_string(),
        };
        let what = format!("column `{name}`: {what} is not read here");
        return Err(Error::unsupported(path, what));
    };
    if kind == Kind::Bytes {
        // a decimal of any length, and what else is no text and no plain bytes
        let columns = footer.file_metadata().schema_descr();
        let data = match (column.logical_type_ref(), column.converted_type()) {
            (None, ConvertedType::NONE) | (Some(LogicalType::String), _) => None,
            _ => arrow_out::plain_type(columns, leaf),
        };
        if let Some(data) = data.filter(|data| !arrow_out::short_ends(data)) {
            let what = format!("column `{name}`: {data} of a byte array is not read here");
            return Err(Error::unsupported(path, what));
        }
        for group in 0..footer.num_row_groups() {
            text_bytes(path, footer, group, leaf)?;
        }
    }
    Ok(Wanted {
        name: name.to_string(),
        kind,
        leaf,
        unsigned: unsigned(&column),
        nullable: false,
        text: 0,
    })
}

/// The columns that `request` wants of its first file, in its order.
fn columns_of(path: &str, footer: &ParquetMetaData, request: &Request) -> Result<Vec<Wanted>> {
    let not = |name: &str| request.without.contains(&name);
    if let Some(names) = request.columns {
        let names = names.iter().filter(|name| !not(name));
        let mut all: Vec<Wanted> = Vec::with_capacity(names.size_hint().1.unwrap_or(0));
        for name in names {
            // most are wanted in the order of the file
            let guess = all.last().map_or(0, |last| last.leaf + 1);
            all.push(wanted(path, footer, find(path, footer, name, guess)?)?);
        }
        return Ok(all);
    }
    let columns = footer.file_metadata().schema_descr().columns();
    let leaves = columns.iter().enumerate().filter(|(_, c)| !not(root(c)));
    leaves.map(|(leaf, _)| wanted(path, footer, leaf)).collect()
}

/// Whether the footer says that a column has no null.
fn never_null(footer: &ParquetMetaData, leaf: usize) -> bool {
    let schema = footer.file_metadata().schema_descr();
    schema.column(leaf).max_def_level() == 0
        || footer.row_groups().iter().all(|g| {
            let known = g.column(leaf).statistics();
            known.and_then(|s| s.null_count_opt()) == Some(0)
        })
}

/// The hints against the footer, which is the truth.
pub(super) fn agree(path: &str, hints: &FileHints, footer: &ParquetMetaData) -> Result<()> {
    let rows = footer.file_metadata().num_rows();
    let differ = |what: &str, hint: String, file: String| {
        Err(Error::hint(
            path,
            format!("{what} {hint}, in the footer {file}"),
        ))
    };
    if let Some(hint) = hints.rows
        && i64::try_from(hint) != Ok(rows)
    {
        return differ("rows", hint.to_string(), rows.to_string());
    }
    if let Some(hint) = &hints.row_group_offsets {
        let starts = footer.row_groups().iter();
        let starts: Vec<u64> = starts.map(|g| g.column(0).byte_range().0).collect();
        if *hint != starts {
            return differ("row groups at", format!("{hint:?}"), format!("{starts:?}"));
        }
    }
    let leaves = footer.file_metadata().schema_descr().num_columns();
    for (leaf, hint) in hints.column_bytes.iter().flatten() {
        let leaf = *leaf as usize;
        if leaf >= leaves {
            return differ(
                "a column number",
                leaf.to_string(),
                format!("{leaves} columns"),
            );
        }
        let groups = footer.row_groups().iter();
        let bytes: i64 = groups.map(|g| g.column(leaf).compressed_size()).sum();
        if i64::try_from(*hint) != Ok(bytes) {
            let what = format!("bytes of column {leaf}");
            return differ(&what, hint.to_string(), bytes.to_string());
        }
    }
    for leaf in &hints.never_null {
        let leaf = *leaf as usize;
        if leaf >= leaves {
            return differ(
                "a column number",
                leaf.to_string(),
                format!("{leaves} columns"),
            );
        }
        let groups = footer.row_groups().iter();
        let nulls = groups.filter_map(|g| g.column(leaf).statistics()?.null_count_opt());
        let nulls: u64 = nulls.sum();
        if nulls > 0 {
            let what = format!("nulls in column {leaf}");
            return differ(&what, "0".into(), nulls.to_string());
        }
    }
    if let Some(selection) = &hints.skip_rows
        && i64::try_from(selection.total_row_count()) != Ok(rows)
    {
        let hint = selection.total_row_count().to_string();
        return differ("rows to skip and to read", hint, rows.to_string());
    }
    Ok(())
}

/// The size of a file, by its hint or by a look at it.
async fn size<S: FileSource>(source: &S, path: &str, hints: &FileHints) -> Result<u64> {
    if let Some(size) = hints.size {
        return Ok(size);
    }
    source.ask_size(path).await.map_err(Error::io(path))
}

/// What is parsed of the statistics in the footer of a file whose table has the columns `wanted`:
/// those of these columns, and of the columns that the hints say something of. In a file of 500
/// columns the statistics of the others are most of the work.
fn only(wanted: &[Wanted], hints: &FileHints) -> ParquetMetaDataOptions {
    let hinted = hints.never_null.iter().map(|leaf| *leaf as usize);
    let keep: Vec<usize> = wanted.iter().map(|c| c.leaf).chain(hinted).collect();
    let keep = ParquetStatisticsPolicy::skip_except(&keep);
    ParquetMetaDataOptions::new()
        .with_encoding_stats_policy(ParquetStatisticsPolicy::SkipAll)
        .with_column_stats_policy(keep.clone())
        .with_size_stats_policy(keep)
}

/// A footer, made by `parse`: with the statistics of the columns `wanted` alone, which are looked
/// for where the first file has them. A file that has one of them elsewhere is parsed once more,
/// whole. `None`: nothing is known of the columns yet.
pub(super) fn parsed<T>(
    wanted: Option<&[Wanted]>,
    hints: &FileHints,
    parse: impl Fn(ParquetMetaDataReader) -> parquet::errors::Result<T>,
    footer: impl Fn(&T) -> Option<&ParquetMetaData>,
) -> parquet::errors::Result<T> {
    let whole = ParquetMetaDataReader::new;
    let Some(wanted) = wanted else {
        return parse(whole());
    };
    let some = parse(whole().with_metadata_options(Some(only(wanted, hints))))?;
    let there = footer(&some).is_none_or(|footer| {
        let columns = footer.file_metadata().schema_descr().columns();
        let is = |c: &Wanted| columns.get(c.leaf).is_some_and(|at| root(at) == c.name);
        wanted.iter().all(is)
    });
    if there { Ok(some) } else { parse(whole()) }
}

/// The footer of a file, by its end, and the size of the file. With the columns `wanted` it has the
/// statistics of these alone ([`parsed`]).
async fn footer<S: FileSource>(
    source: &S,
    path: &str,
    hints: &FileHints,
    wanted: Option<&[Wanted]>,
) -> Result<(u64, ParquetMetaData)> {
    let size = size(source, path, hints).await?;
    let mut tail = TAIL.min(size);
    loop {
        let mut end = vec![0; tail as usize];
        let read = source.ask(path, &mut end, size - tail).await;
        read.map_err(Error::io(path))?;
        let end = Bytes::from(end);
        // the footer, or how much of the end of the file it needs
        let parse = |mut reader: ParquetMetaDataReader| match reader.try_parse_sized(&end, size) {
            Err(ParquetError::NeedMoreData(n)) if n as u64 > tail && n as u64 <= size => {
                Ok(Err(n as u64))
            }
            read => read.and_then(|()| reader.finish()).map(Ok),
        };
        let read = parsed(wanted, hints, parse, |read| read.as_ref().ok());
        match read.map_err(Error::parquet(path))? {
            Err(more) => tail = more,
            Ok(footer) => {
                agree(path, hints, &footer)?;
                return Ok((size, footer));
            }
        }
    }
}

/// Whether a small file of `size` bytes is read by its footer and its wanted columns alone,
/// when the wanted columns have `wanted` of the `of` bytes of all columns in the first file of
/// the table. It is when that leaves out more than half of the file, or more than [`LEFT_OUT`]:
/// the footer costs a read and an open of its own, and it is then read before the run and not by
/// a worker. A first file without rows says nothing: not narrow.
pub(super) fn narrow(size: u64, (wanted, of): (u64, u64)) -> bool {
    if of == 0 {
        return false;
    }
    let wanted = u128::from(size) * u128::from(wanted) / u128::from(of);
    let wanted = u64::try_from(wanted).unwrap_or(u64::MAX);
    let left_out = size.saturating_sub(TAIL).saturating_sub(wanted);
    left_out > (size / 2).min(LEFT_OUT)
}

/// The bytes the columns `leaves` have in a file, all row groups together.
fn bytes_of(footer: &ParquetMetaData, leaves: &[usize]) -> u64 {
    let groups = footer.row_groups().iter();
    let chunks = groups.flat_map(|g| {
        leaves
            .iter()
            .map(move |leaf| g.column(*leaf).byte_range().1)
    });
    chunks.sum()
}

/// The size of a file, and its footer when the plan needs it: for a column of byte arrays among
/// those that are `wanted`, and when the wanted columns are a small share of the file
/// ([`narrow`]). A place that is asked is not asked for the second alone: that is one request
/// more, and one more wait before the run.
async fn look<S: FileSource>(
    source: &S,
    path: &str,
    hints: &FileHints,
    wanted: &[Wanted],
    share: (u64, u64),
) -> Result<(u64, Option<ParquetMetaData>)> {
    let size = size(source, path, hints).await?;
    let text = wanted.iter().any(|c| c.kind == Kind::Bytes);
    let footer_needed = text || (source.requests() == 0 && narrow(size, share));
    if !footer_needed && size <= SMALL && hints.rows.is_some() {
        return Ok((size, None));
    }
    let hints = &FileHints {
        size: Some(size),
        ..hints.clone()
    };
    let (size, footer) = footer(source, path, hints, Some(wanted)).await?;
    Ok((size, Some(footer)))
}

/// `f` of each of `0..n`, in order: on the threads of `pool`, or where the place is asked with many
/// requests under way from this one.
fn ask_each<S: FileSource, T: Send, F: Future<Output = T>>(
    source: &S,
    n: usize,
    pool: &Pool,
    f: impl Fn(usize) -> F + Sync,
) -> Result<Vec<T>> {
    match source.requests() {
        0 => each(pool, n, |i| source.wait(f(i))),
        requests => {
            let all = futures_util::stream::iter((0..n).map(f));
            Ok(source.wait(all.buffered(requests).collect()))
        }
    }
}

/// The bytes a value of this type has in the output; for a byte array, its end.
fn fixed(kind: Kind) -> usize {
    match kind {
        Kind::Bool => 1,
        Kind::Int32 | Kind::Float => 4,
        Kind::Int64 | Kind::Double | Kind::Bytes => 8,
    }
}

/// A part of one column, or of the neighbours that joined it, with what it writes.
fn together((mut part, _): (Part, usize)) -> Part {
    if let (Cut::ColumnChunk { row_group, column }, count @ 2..) = (part.cut, part.text.len()) {
        let first = column;
        part.cut = Cut::ColumnChunks {
            row_group,
            first,
            count,
        };
    }
    part
}

/// The bytes the values of a byte array column have in a row group. The output is made from it, so
/// a file that does not say it is not read here; Arrow's writers in C++ and Java did not for long.
fn text_bytes(path: &str, footer: &ParquetMetaData, group: usize, leaf: usize) -> Result<usize> {
    let column = footer.row_group(group).column(leaf);
    let known = column.unencoded_byte_array_data_bytes();
    known.and_then(|n| usize::try_from(n).ok()).ok_or_else(|| {
        let what = "the footer does not say how many bytes the values of column";
        Error::unsupported(path, format!("{what} `{}` have", column.column_path()))
    })
}

fn count(path: &str, n: impl TryInto<usize>) -> Result<usize> {
    let what = "more rows than fit in memory";
    n.try_into().map_err(|_| Error::file(path, what))
}

impl TablePlan {
    /// The table of `files`, whose first has the size and the footer `first`, and the wanted
    /// `columns` in it. The others must have the same types.
    fn new<S: FileSource>(
        source: &S,
        request: &Request,
        files: Vec<(String, FileHints)>,
        first: (u64, ParquetMetaData),
        columns: Vec<Wanted>,
        pool: &Pool,
    ) -> Result<Self> {
        let (size, first) = first;
        // the share of the wanted columns among the bytes of all columns
        let leaves: Vec<usize> = columns.iter().map(|c| c.leaf).collect();
        let every: Vec<usize> = (0..first.file_metadata().schema_descr().num_columns()).collect();
        let share = (bytes_of(&first, &leaves), bytes_of(&first, &every));
        let others = ask_each(source, files.len() - 1, pool, |i| {
            let (path, hints) = &files[i + 1];
            look(source, path, hints, &columns, share)
        })?;
        let first = Arc::new(first);
        let its = columns.iter().map(|c| (c.leaf, c.kind)).collect();
        let origin = Origin::new(files[0].0.clone(), first.clone(), its);
        let mut table = Self {
            files: Vec::with_capacity(files.len()),
            columns,
            rows: 0,
            skips: files.iter().any(|(_, hints)| hints.skip_rows.is_some()),
            all_but: request.columns.is_none().then(|| {
                let names = request.without.iter();
                names.map(|name| (*name).to_string()).collect()
            }),
            origin: Arc::new(origin),
        };
        let others = others.into_iter().map(|seen| {
            let (size, footer) = seen?;
            Ok((size, footer.map(Arc::new)))
        });
        let seen = std::iter::once(Ok((size, Some(first.clone())))).chain(others);
        let mut rows = 0usize;
        for ((path, hints), seen) in files.into_iter().zip(seen) {
            let (size, footer) = seen?;
            let leaves = match &footer {
                Some(footer) => table.leaves(&path, footer)?,
                None => None,
            };
            for (c, column) in table.columns.iter_mut().enumerate() {
                let leaf = leaves.as_ref().map_or(column.leaf, |leaves| leaves[c]);
                let hinted = hints.never_null.iter().any(|n| *n as usize == leaf);
                let without = hinted || footer.as_ref().is_some_and(|f| never_null(f, leaf));
                column.nullable |= !without;
            }
            let here = match (&hints.skip_rows, hints.rows, &footer) {
                (Some(selection), ..) => selection.row_count(),
                (None, Some(rows), _) => count(&path, rows)?,
                (None, None, Some(footer)) => count(&path, footer.file_metadata().num_rows())?,
                (None, None, None) => return Err(Error::file(&path, "no row count")),
            };
            let end = rows.checked_add(here);
            let end = end.ok_or_else(|| Error::file(&path, "more rows than fit in memory"))?;
            table.files.push(FilePlan {
                path,
                hints,
                size,
                footer,
                leaves,
                rows: rows..end,
            });
            rows = end;
        }
        table.rows = rows;
        Ok(table)
    }

    /// The numbers of the wanted columns in another file than the `first`, `None` when they are
    /// those of the first. That the file has these columns with the same types, and no others when
    /// all are wanted, is checked here.
    pub(super) fn leaves(
        &self,
        path: &str,
        footer: &Arc<ParquetMetaData>,
    ) -> Result<Option<Vec<usize>>> {
        let first = &self.origin.footer;
        if Arc::ptr_eq(footer, first) {
            return Ok(None);
        }
        let mut moved: Option<Vec<usize>> = None;
        for (c, wanted) in self.columns.iter().enumerate() {
            let leaf = find(path, footer, &wanted.name, wanted.leaf)?;
            if leaf != wanted.leaf && moved.is_none() {
                moved = Some(self.columns.iter().map(|c| c.leaf).collect());
            }
            if let Some(moved) = &mut moved {
                moved[c] = leaf;
            }
            same_type(path, (footer, leaf), (first, wanted.leaf))?;
        }
        if let Some(without) = &self.all_but {
            // each wanted column is in the file, so with as many it has no other
            let columns = footer.file_metadata().schema_descr().columns().iter();
            let mut its = columns
                .map(|c| root(c))
                .filter(|name| !without.iter().any(|n| n == name));
            if its.clone().count() != self.columns.len() {
                let other = its.find(|name| !self.columns.iter().any(|c| c.name == *name));
                let what = other.map_or("two columns with one name".into(), |name| {
                    format!("column `{name}` is not in the first file")
                });
                return Err(Error::file(path, what));
            }
        }
        Ok(moved)
    }

    /// The bytes a part writes to the output. This is what its worker has to do, and its bytes in
    /// the file say little of it: 10 million numbers in order take 85 KB there and 80 MB here.
    fn weight(&self, part: &Part) -> usize {
        let columns = &self.columns[part.columns(self.columns.len())];
        let width: usize = columns.iter().map(|c| fixed(c.kind)).sum();
        let text: usize = part.text.iter().map(Range::len).sum();
        part.rows.len().saturating_mul(width).saturating_add(text)
    }

    /// The parts of each file. `text` of the columns grows by the bytes of the values.
    ///
    /// With `alone` every file is one part, whatever its size, and has an output of its own: its
    /// rows and its text begin at 0.
    fn parts<S: FileSource>(
        &mut self,
        source: &S,
        table: usize,
        alone: bool,
    ) -> Result<Vec<Vec<Part>>> {
        let page = source.page().max(1);
        let floor = if source.requests() > 0 { 0 } else { FLOOR };
        self.columns.iter_mut().for_each(|c| c.text = 0);
        let mut all = Vec::with_capacity(self.files.len());
        for (number, file) in self.files.iter().enumerate() {
            let mut parts = Vec::new();
            let mut its_rows = file.rows.clone();
            if alone {
                self.columns.iter_mut().for_each(|c| c.text = 0);
                its_rows = 0..its_rows.len();
            }
            let mut whole: Vec<_> = self.columns.iter().map(|c| c.text..c.text).collect();
            let small = alone || file.size <= SMALL;
            // from the first to the last byte of the wanted columns
            let mut span: Option<Range<u64>> = None;
            let mut at = its_rows.start;
            let groups = file.footer.iter().flat_map(|f| f.row_groups().iter());
            let mut skip = file.hints.skip_rows.clone();
            for (row_group, group) in groups.enumerate() {
                let footer = file.footer.as_ref().expect("its groups are walked");
                let mut rows = count(&file.path, group.num_rows())?;
                if let Some(skip) = &mut skip {
                    rows = skip.split_off(rows).row_count();
                }
                let place = at..at + rows;
                at = place.end;
                // the tiny columns that wait for a neighbour, and what they write
                let mut open: Option<(Part, usize)> = None;
                for (column, wanted) in self.columns.iter_mut().enumerate() {
                    let leaf = file.leaves.as_ref().map_or(wanted.leaf, |l| l[column]);
                    let start = wanted.text;
                    // the room of all rows of the group, unless none of them is left
                    if wanted.kind == Kind::Bytes && rows > 0 {
                        wanted.text += text_bytes(&file.path, footer, row_group, leaf)?;
                        whole[column].end = wanted.text;
                    }
                    let (first, length) = group.column(leaf).byte_range();
                    let end = first.saturating_add(length);
                    span = Some(match span {
                        None => first..end,
                        Some(span) => span.start.min(first)..span.end.max(end),
                    });
                    if !small && rows > 0 {
                        let text = start..wanted.text;
                        let writes = rows.saturating_mul(fixed(wanted.kind));
                        let writes = writes.saturating_add(text.len());
                        match &mut open {
                            // a tiny one joins its neighbours in the file ([`FLOOR`])
                            Some((part, sum))
                                if writes < floor && *sum < floor && part.bytes.end == first =>
                            {
                                part.bytes.end = end;
                                part.text.push(text);
                                *sum += writes;
                            }
                            _ => {
                                parts.extend(open.take().map(together));
                                let part = Part {
                                    table,
                                    file: number,
                                    bytes: first..end,
                                    cut: Cut::ColumnChunk { row_group, column },
                                    rows: place.clone(),
                                    text: vec![text],
                                };
                                if writes < floor {
                                    open = Some((part, writes));
                                } else {
                                    parts.push(part);
                                }
                            }
                        }
                    }
                }
                parts.extend(open.take().map(together));
            }
            if small {
                // with the footer in the plan, the worker needs the wanted columns alone
                let span = span.filter(|s| s.start < s.end && s.end <= file.size);
                parts.push(Part {
                    table,
                    file: number,
                    bytes: span.unwrap_or(0..file.size),
                    cut: Cut::WholeFile,
                    rows: its_rows,
                    text: whole,
                });
            } else if at != its_rows.end {
                let what = "its row groups do not have the rows of the file";
                return Err(Error::file(&file.path, what));
            }
            for part in &mut parts {
                part.bytes.start -= part.bytes.start % page;
            }
            all.push(parts);
        }
        Ok(all)
    }
}

/// A column has the type it has in the `first` file: the same physical type, and a note (the
/// logical or the older converted type) that means the same.
pub(super) fn same_type(
    path: &str,
    (footer, leaf): (&ParquetMetaData, usize),
    (origin, at): (&ParquetMetaData, usize),
) -> Result<()> {
    let columns = |footer: &ParquetMetaData| footer.file_metadata().schema_descr_ptr();
    let (columns, origins) = (columns(footer), columns(origin));
    let (column, first) = (&columns.columns()[leaf], &origins.columns()[at]);
    let physical = |c: &ColumnDescriptor| (kind(c), c.physical_type());
    let noted = |c: &ColumnDescriptor| (c.converted_type(), c.type_precision(), c.type_scale());
    let same = physical(column) == physical(first);
    if same
        && noted(column) == noted(first)
        && column.logical_type_ref() == first.logical_type_ref()
    {
        return Ok(());
    }
    let here = arrow_out::plain_type(&columns, leaf);
    let there = arrow_out::plain_type(&origins, at);
    if same && here.is_some() && here == there {
        return Ok(());
    }
    let name = |c: &ColumnDescriptor, arrow: Option<arrow_schema::DataType>| match arrow {
        Some(arrow) if same => format!("{} ({arrow})", c.physical_type()),
        _ => c.physical_type().to_string(),
    };
    let (here, there) = (name(column, here), name(first, there));
    let what = format!(
        "column `{}` is {here}, and {there} in the first file",
        root(column)
    );
    Err(Error::file(path, what))
}

/// The parts of the files of `tables`, those of a file together with the weight of the heaviest of
/// them. The heaviest file is the first, so that no core is left alone with it at the end.
///
/// With `alone` each file is one part ([`TablePlan::parts`]), and the files with one number are
/// together, with the weight of all of them.
fn cut<S: FileSource>(
    source: &S,
    tables: &mut [TablePlan],
    alone: bool,
) -> Result<Vec<(usize, Vec<Part>)>> {
    let mut files: Vec<(usize, Vec<Part>)> = Vec::new();
    for (number, table) in tables.iter_mut().enumerate() {
        let parts = table.parts(source, number, alone)?;
        let parts = parts.into_iter().map(|parts| {
            let heaviest = parts.iter().map(|p| table.weight(p)).max();
            (heaviest.unwrap_or(0), parts)
        });
        if alone && number > 0 {
            for ((sum, before), (weight, parts)) in files.iter_mut().zip(parts) {
                *sum = sum.saturating_add(weight);
                before.extend(parts);
            }
        } else {
            files.extend(parts);
        }
    }
    files.sort_by_key(|(weight, _)| Reverse(*weight));
    Ok(files)
}

/// Whether `files`, each whole for one of `workers`, are done as fast as in the other way: all of
/// them cut into parts, and then given. Not so when
///
/// - workers have nothing left long before the last one ends: with few files, or one that is much
///   larger than the others;
/// - most of what is read of large files lies between the wanted columns, which parts leave out.
///
/// Small files are not cut in the other way either. And that way needs memory for all rows: where it
/// is not there, the files are given alone.
fn alone_pays(tables: &[TablePlan], files: &[(usize, Vec<Part>)], workers: usize) -> bool {
    let its = tables.iter().flat_map(|table| &table.files);
    if its.clone().all(|file| file.size <= SMALL) {
        return true;
    }
    let all: usize = files.iter().map(|(weight, _)| weight).sum();
    if free_memory().is_some_and(|free| all > free / 2) {
        return true;
    }
    // each goes to the worker that is done first
    let mut done: BinaryHeap<Reverse<usize>> = (0..workers).map(|_| Reverse(0)).collect();
    let mut last = 0;
    for (weight, _) in files {
        if let Some(mut first) = done.peek_mut() {
            first.0 += weight;
            last = last.max(first.0);
        }
    }
    let even = last <= all / workers.max(1) / 2 * 3;
    let parts = files.iter().flat_map(|(_, parts)| parts);
    let (mut read, mut wanted) = (0u64, 0u64);
    for part in parts {
        let table = &tables[part.table];
        let file = &table.files[part.file];
        let first: Vec<usize> = table.columns.iter().map(|c| c.leaf).collect();
        let leaves = file.leaves.as_ref().unwrap_or(&first);
        let bytes = part.len() as u64;
        let its = file.footer.as_ref().map(|footer| bytes_of(footer, leaves));
        read += bytes;
        wanted += its.unwrap_or(bytes);
    }
    even && read / 2 <= wanted
}

impl Plan {
    /// The footers that are needed are read here, on the threads of `pool`.
    pub(super) fn new<S: FileSource>(
        source: &S,
        requests: &[Request],
        pool: &Pool,
    ) -> Result<Self> {
        let mut tables = Self::tables(source, requests, pool)?;
        let files = cut(source, &mut tables, false)?;
        Ok(Self::of(tables, files, false))
    }

    /// The plan of a run on `workers` that gives each file, with the files of the other requests that
    /// have its number. They are [`alone`](Self::alone) when that pays ([`alone_pays`]).
    pub(super) fn of_files<S: FileSource>(
        source: &S,
        requests: &[Request],
        pool: &Pool,
        workers: usize,
    ) -> Result<Self> {
        let mut tables = Self::tables(source, requests, pool)?;
        let count = |table: &TablePlan| table.files.len();
        if tables.iter().any(|table| count(table) != count(&tables[0])) {
            let what = "requests with different numbers of files";
            return Err(Error::Run(what.into()));
        }
        let files = cut(source, &mut tables, true)?;
        if alone_pays(&tables, &files, workers) {
            return Ok(Self::of(tables, files, true));
        }
        let files = cut(source, &mut tables, false)?;
        Ok(Self::of(tables, files, false))
    }

    /// The parts of `files` in their order.
    fn of(tables: Vec<TablePlan>, files: Vec<(usize, Vec<Part>)>, alone: bool) -> Self {
        let parts = files.into_iter().flat_map(|(_, parts)| parts).collect();
        Self {
            tables,
            parts,
            alone,
        }
    }

    /// The table of each request, with nothing cut yet.
    fn tables<S: FileSource>(
        source: &S,
        requests: &[Request],
        pool: &Pool,
    ) -> Result<Vec<TablePlan>> {
        let all: Vec<_> = requests.iter().map(|r| r.files.files()).collect();
        if all.iter().any(Vec::is_empty) {
            return Err(Error::Run("a request without files".into()));
        }
        // what is not read here is found in the first footers, before the others are read
        let firsts = ask_each(source, all.len(), pool, |i| {
            let (path, hints) = &all[i][0];
            footer(source, path, hints, None)
        })?;
        let mut firsts = firsts.into_iter().collect::<Result<Vec<_>>>()?;
        let mut columns = Vec::with_capacity(all.len());
        for ((request, files), (_, first)) in requests.iter().zip(&all).zip(&firsts) {
            let its = columns_of(&files[0].0, first, request)?;
            columns.push(its);
        }
        let all = requests.iter().zip(all).zip(firsts.drain(..)).zip(columns);
        let tables = all.map(|(((request, its), first), columns)| {
            TablePlan::new(source, request, its, first, columns, pool)
        });
        tables.collect()
    }

    /// The columns of the request with this number as Arrow has them: the fields that the `parquet`
    /// crate's own Arrow reader gives for its first file, with the Arrow schema in the file where
    /// it has one, in the order of the request.
    ///
    /// # Errors
    /// [`Error::Unsupported`] when a column has an Arrow type that [`Table::into_batches`] does not
    /// make. The table can still be read, as [`Values`](crate::Values).
    ///
    /// [`Table::into_batches`]: crate::Table::into_batches
    pub fn arrow_schema(&self, request: usize) -> Result<SchemaRef> {
        let table = self.tables.get(request);
        let table = table.ok_or_else(|| Error::Run(format!("no request {request}")))?;
        let schema = table.origin.schema()?;
        // the ends of the values of a file are 32 bits in all but the large types
        for (c, (field, column)) in schema.fields().iter().zip(&table.columns).enumerate() {
            if !arrow_out::short_ends(field.data_type()) {
                continue;
            }
            for file in &table.files {
                let Some(footer) = &file.footer else { continue };
                let leaf = file.leaves.as_ref().map_or(column.leaf, |its| its[c]);
                let mut bytes = 0usize;
                for group in 0..footer.num_row_groups() {
                    bytes = bytes.saturating_add(text_bytes(&file.path, footer, group, leaf)?);
                }
                arrow_out::room(&file.path, field, bytes)?;
            }
        }
        Ok(schema)
    }

    /// The footers that were read and parsed to make this plan.
    pub fn footers(&self) -> usize {
        let files = self.tables.iter().flat_map(|t| &t.files);
        files.filter(|f| f.footer.is_some()).count()
    }

    /// The bytes each part of the plan writes to the output, in the order the parts are read. There
    /// are as many as the plan has parts, and a worker takes one part at a time.
    pub fn weights(&self) -> impl ExactSizeIterator<Item = usize> {
        self.parts.iter().map(|part| self.weight(part))
    }

    /// The weight of a part: the bytes it writes to the output. The files are ordered by it.
    pub(super) fn weight(&self, part: &Part) -> usize {
        self.tables[part.table].weight(part)
    }

    /// The bytes of the largest part.
    pub(super) fn largest(&self) -> usize {
        self.parts.iter().map(Part::len).max().unwrap_or(0)
    }
}
