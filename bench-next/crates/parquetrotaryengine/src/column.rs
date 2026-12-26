//! The output: one buffer a column, allocated before the run and cut into the parts' ranges.

use std::{
    ops::Range,
    sync::{
        Arc, Mutex,
        atomic::{AtomicBool, Ordering::Relaxed},
    },
};

use bytemuck::Pod;
use gatling::gatling_map::Pool;

use super::{
    Error, Result,
    arrow_out::Origin,
    buffer::{Buffer, Pages, Spare, Supply},
    plan::{Kind, Part, Plan, Wanted, each},
    run::lock,
};

/// The values of a column, as Parquet stores them. The row of a null holds 0, or no bytes.
#[derive(Debug, PartialEq)]
#[non_exhaustive]
pub enum Values {
    /// 0 or 1.
    Bool(Buffer<u8>),
    Int32(Buffer<i32>),
    Int64(Buffer<i64>),
    Float(Buffer<f32>),
    Double(Buffer<f64>),
    /// The value of row `i` is `data[offsets[i]..offsets[i + 1]]`.
    Bytes {
        offsets: Buffer<i64>,
        data: Buffer<u8>,
    },
}

/// A column of a table, all its rows.
#[derive(Debug)]
#[non_exhaustive]
pub struct Column {
    pub name: String,
    pub values: Values,
    /// Whether its integers are unsigned; the values are the same bits.
    pub unsigned: bool,
    /// A 1 for each row without a value, where the column may miss some. New memory is zero, so
    /// a column in which no value is missing never touches it.
    marks: Option<Buffer<u8>>,
    /// Whether a mark is in it since the last run that ended well, and since the start of this one.
    marked: bool,
    marked_now: AtomicBool,
}

impl Column {
    /// A column in which no row has a mark yet.
    fn new(name: String, values: Values, unsigned: bool, marks: Option<Buffer<u8>>) -> Self {
        Self {
            name,
            values,
            unsigned,
            marks,
            marked: false,
            marked_now: AtomicBool::new(false),
        }
    }

    /// The values and the marks, which are there only when a row has one.
    pub(super) fn into_parts(self) -> (Values, Option<Buffer<u8>>) {
        let marks = self.nulls().is_some();
        (self.values, self.marks.filter(|_| marks))
    }

    /// A column of a test, with a 1 in `nulls` for each row without a value.
    #[cfg(test)]
    pub(super) fn made(name: &str, values: Values, nulls: Vec<u8>) -> Self {
        let marked = nulls.contains(&1);
        let mut column = Self::new(name.into(), values, false, Some(nulls.into()));
        column.marked = marked;
        column
    }

    /// For each row a 1 when it has no value and a 0 when it has one; `None` when every row of the
    /// column has a value.
    pub fn nulls(&self) -> Option<&[u8]> {
        let marked = self.marked || self.marked_now.load(Relaxed);
        self.marks.as_deref().filter(|_| marked)
    }
}

/// Two columns are the same when a reader sees the same: a column that could miss values and
/// misses none is as one that could not.
impl PartialEq for Column {
    fn eq(&self, other: &Self) -> bool {
        (&self.name, self.unsigned, self.nulls()) == (&other.name, other.unsigned, other.nulls())
            && self.values == other.values
    }
}

/// The columns of a request, in its order, with the rows of its files one after the other.
#[derive(Debug)]
#[non_exhaustive]
pub struct Table {
    pub rows: usize,
    /// The rows of each file.
    pub files: Vec<Range<usize>>,
    pub columns: Vec<Column>,
    pub(super) origin: Arc<Origin>,
}

impl PartialEq for Table {
    fn eq(&self, other: &Self) -> bool {
        (self.rows, &self.files, &self.columns) == (other.rows, &other.files, &other.columns)
    }
}

/// The buffers of a run, made by [`ParquetRotaryEngine::output`]. They can be filled again by a
/// run of the same plan.
///
/// [`ParquetRotaryEngine::output`]: crate::ParquetRotaryEngine::output
pub struct Output {
    pub(super) tables: Vec<Table>,
    /// Whether a run has filled it. Before that there can be anything in it.
    filled: bool,
    /// The mappings that were made for it and that no run has told yet.
    pub(super) mapped: u64,
}

/// What a buffer of `n` rows says when no memory holds them: the number comes from outside.
fn of<T>(n: usize, name: &str, made: std::result::Result<Buffer<T>, String>) -> Result<Buffer<T>> {
    made.map_err(|e| Error::Memory(format!("{n} rows of column `{name}`: {e}")))
}

/// Room for the values of `n` rows. The workers write all of them, 0 where a row has none.
fn room<T: Pod>(n: usize, name: &str, supply: &mut Supply) -> Result<Buffer<T>> {
    of(n, name, Buffer::room(n, supply))
}

/// Room for the `n` rows of a column, with `text` bytes of values where they are byte arrays.
fn column(wanted: &Wanted, n: usize, text: usize, supply: &mut Supply) -> Result<Column> {
    let name = &wanted.name;
    let values = match wanted.kind {
        Kind::Bool => Values::Bool(room(n, name, supply)?),
        Kind::Int32 => Values::Int32(room(n, name, supply)?),
        Kind::Int64 => Values::Int64(room(n, name, supply)?),
        Kind::Float => Values::Float(room(n, name, supply)?),
        Kind::Double => Values::Double(room(n, name, supply)?),
        Kind::Bytes => Values::Bytes {
            offsets: room(n + 1, name, supply)?,
            data: room(text, name, supply)?,
        },
    };
    let marks = wanted.nullable;
    let marks = marks.then(|| of(n, name, Buffer::zeros(n, supply)));
    let (name, marks) = (name.clone(), marks.transpose()?);
    Ok(Column::new(name, values, wanted.unsigned, marks))
}

impl Output {
    /// The buffers of `plan`, in the pages `pages` says. What the host has free is looked at
    /// once for all of them, when the first large buffer comes.
    pub(super) fn new(plan: &Plan, pages: Pages, spare: Option<&Arc<Spare>>) -> Result<Self> {
        let supply = &mut Supply::new(pages, spare);
        let mut tables = Vec::with_capacity(plan.tables.len());
        for table in &plan.tables {
            let columns = table.columns.iter();
            let columns = columns.map(|wanted| column(wanted, table.rows, wanted.text, supply));
            tables.push(Table {
                rows: table.rows,
                files: table.files.iter().map(|f| f.rows.clone()).collect(),
                columns: columns.collect::<Result<_>>()?,
                origin: table.origin.clone(),
            });
        }
        Ok(Self::empty(tables, supply))
    }

    /// The buffers of files that are read alone, each for all rows of its table in `parts`: one part
    /// for each table of `plan`, in their order.
    pub(super) fn of_files(
        plan: &Plan,
        parts: &[Part],
        pages: Pages,
        spare: &Arc<Spare>,
    ) -> Result<Self> {
        let supply = &mut Supply::new(pages, Some(spare));
        let mut tables = Vec::with_capacity(parts.len());
        for part in parts {
            let (table, rows) = (&plan.tables[part.table], part.rows.len());
            let columns = table.columns.iter().zip(&part.text);
            let columns = columns.map(|(wanted, text)| column(wanted, rows, text.len(), supply));
            tables.push(Table {
                rows,
                files: std::iter::once(0..rows).collect(),
                columns: columns.collect::<Result<_>>()?,
                origin: table.origin.clone(),
            });
        }
        Ok(Self::empty(tables, supply))
    }

    fn empty(tables: Vec<Table>, supply: &Supply) -> Self {
        Self {
            tables,
            filled: false,
            mapped: supply.mapped,
        }
    }

    /// The places of a table that one part fills, all of its columns.
    pub(super) fn whole(&mut self, table: usize) -> Vec<Place<'_>> {
        self.tables[table]
            .columns
            .iter_mut()
            .map(Place::all)
            .collect()
    }

    /// The bytes of its buffers that asked for 2 MiB pages.
    pub fn asked_huge(&self) -> usize {
        let values = |column: &Column| match &column.values {
            Values::Bool(v) => v.asked_huge(),
            Values::Int32(v) => v.asked_huge(),
            Values::Int64(v) => v.asked_huge(),
            Values::Float(v) => v.asked_huge(),
            Values::Double(v) => v.asked_huge(),
            Values::Bytes { offsets, data } => offsets.asked_huge() + data.asked_huge(),
        };
        let marks = |column: &Column| column.marks.as_ref().map_or(0, Buffer::asked_huge);
        let columns = self.tables.iter().flat_map(|t| &t.columns);
        columns.map(|c| values(c) + marks(c)).sum()
    }

    /// The tables, one for each request. None when no run has filled them, or the last one ended
    /// with an error.
    pub fn into_tables(mut self) -> Vec<Table> {
        if !self.filled {
            return Vec::new();
        }
        for column in self.tables.iter_mut().flat_map(|t| &mut t.columns) {
            if column.nulls().is_none() {
                column.marks = None;
            }
        }
        self.tables
    }

    /// The tables as they are, for an output that is used again. None when no run has filled them,
    /// or the last one ended with an error.
    pub fn tables(&self) -> &[Table] {
        match self.filled {
            true => &self.tables,
            false => &[],
        }
    }

    /// It is filled to its end: every mark that is not of this run is cleared.
    pub(super) fn settle(&mut self) {
        self.filled = true;
        for column in self.tables.iter_mut().flat_map(|t| &mut t.columns) {
            column.marked = std::mem::take(column.marked_now.get_mut());
        }
    }

    /// Close the gaps that deleted rows left between the values of byte arrays, the columns side by
    /// side on `pool`, or all by the calling thread without one. `loose` is what the workers wrote in
    /// the tables with deleted rows: without one there is nothing to do. Returns the bytes that were
    /// moved.
    pub(super) fn close(&mut self, mut loose: Vec<Loose>, pool: Option<&Pool>) -> Result<u64> {
        if loose.is_empty() {
            return Ok(0);
        }
        loose.sort_unstable_by_key(|l| (l.table, l.column, l.rows.start, l.rows.end));
        let of = |table, column| {
            let from = loose.partition_point(|l| (l.table, l.column) < (table, column));
            let to = loose.partition_point(|l| (l.table, l.column) <= (table, column));
            &loose[from..to]
        };
        let columns = self.tables.iter_mut().enumerate().flat_map(|(t, table)| {
            let columns = table.columns.iter_mut().enumerate();
            columns.map(move |(c, column)| (t, c, column))
        });
        let jobs: Vec<_> = columns
            .map(|(t, c, column)| (of(t, c), column))
            .filter(|(all, _)| !all.is_empty())
            .map(|(all, column)| (all, Mutex::new(column)))
            .collect();
        let moved = each(pool, jobs.len(), |i| {
            let (all, column) = &jobs[i];
            together(&mut lock(column), all)
        })?;
        Ok(moved.iter().sum())
    }

    /// For each part of the plan its own range of each of its columns. That every row of the
    /// output is in one part, and in one only, is checked here.
    pub(super) fn cut(&mut self, plan: &Plan) -> Result<Vec<Vec<Place<'_>>>> {
        self.filled = false;
        let mut places: Vec<Vec<Place>> = plan.parts.iter().map(|_| Vec::new()).collect();
        for (number, table) in self.tables.iter_mut().enumerate() {
            let all = table.columns.len();
            for (c, column) in table.columns.iter_mut().enumerate() {
                let parts = plan.parts.iter().enumerate();
                let mut here: Vec<(usize, &Part)> = parts
                    .filter(|(_, p)| p.table == number && p.columns(all).contains(&c))
                    .collect();
                here.sort_by_key(|(_, p)| (p.rows.start, p.rows.end));
                let mut rest = Place::all(column);
                let mut at = 0;
                for (i, part) in here {
                    let text = &part.text[c - part.columns(all).start];
                    if part.rows.start != at || text.start != rest.text_start() {
                        return Err(Error::Run("the parts do not cover the output".into()));
                    }
                    let (place, after) = rest.split(part.rows.len(), text.len())?;
                    places[i].push(place);
                    (rest, at) = (after, part.rows.end);
                }
                if at != table.rows {
                    return Err(Error::Run("the parts do not cover the output".into()));
                }
            }
        }
        Ok(places)
    }
}

/// What a chunk with deleted rows wrote of a column of byte arrays. The footer says the bytes of
/// all its rows, so its room can be larger than what the rows that are left need.
#[derive(Debug, Clone)]
pub(super) struct Loose {
    pub table: usize,
    pub column: usize,
    /// Its rows in the output.
    pub rows: Range<usize>,
    /// Where its values start, and the bytes they have.
    pub start: usize,
    pub used: usize,
}

/// Move the values of a column together: `all` are its chunks in the order of its rows. Returns the
/// bytes that were moved.
fn together(column: &mut Column, all: &[Loose]) -> u64 {
    let Values::Bytes { offsets, data } = &mut column.values else {
        return 0;
    };
    let (mut end, mut moved) = (0, 0);
    for chunk in all {
        let down = chunk.start - end;
        if down > 0 && !chunk.rows.is_empty() {
            let from = chunk.start..chunk.start + chunk.used;
            data.values_mut().copy_within(from, end);
            for end in &mut offsets.values_mut()[chunk.rows.start + 1..=chunk.rows.end] {
                *end -= down as i64;
            }
            moved += chunk.used as u64;
        }
        end += chunk.used;
    }
    data.give(end);
    moved
}

/// The range of a column that one part writes.
pub(super) struct Place<'a> {
    pub values: Room<'a>,
    pub marks: Option<Marks<'a>>,
}

/// The marks of the rows of a part, a 1 for each that has no value.
pub(super) struct Marks<'a> {
    rows: &'a mut [u8],
    /// Whether marks of an earlier run can be in them.
    old: bool,
    marked: &'a AtomicBool,
}

impl<'a> Marks<'a> {
    fn split(self, rows: usize) -> (Self, Self) {
        let (old, marked) = (self.old, self.marked);
        let (a, b) = self.rows.split_at_mut(rows);
        let marks = |rows| Self { rows, old, marked };
        (marks(a), marks(b))
    }

    /// The marks, all 0, for a worker that has a row without a value.
    pub fn rows(&mut self) -> &mut [u8] {
        self.marked.store(true, Relaxed);
        self.rows
    }

    /// Without the marks of an earlier run.
    pub fn cleared(self) -> Self {
        if self.old {
            self.rows.fill(0);
        }
        Self { old: false, ..self }
    }
}

pub(super) enum Room<'a> {
    Bool(&'a mut [u8]),
    Int32(&'a mut [i32]),
    Int64(&'a mut [i64]),
    Float(&'a mut [f32]),
    Double(&'a mut [f64]),
    Bytes {
        /// Where the value of each row ends, in all of the column.
        ends: &'a mut [i64],
        /// Where the first value starts.
        start: usize,
        data: &'a mut [u8],
    },
}

impl<'a> Place<'a> {
    fn all(column: &'a mut Column) -> Self {
        // those of a run that ended with an error lie there too
        column.marked |= std::mem::take(column.marked_now.get_mut());
        let values = match &mut column.values {
            Values::Bool(v) => Room::Bool(v.values_mut()),
            Values::Int32(v) => Room::Int32(v.values_mut()),
            Values::Int64(v) => Room::Int64(v.values_mut()),
            Values::Float(v) => Room::Float(v.values_mut()),
            Values::Double(v) => Room::Double(v.values_mut()),
            Values::Bytes { offsets, data } => {
                // a run before can have needed less of it
                data.give(usize::MAX);
                let offsets = offsets.values_mut();
                offsets[0] = 0;
                Room::Bytes {
                    ends: &mut offsets[1..],
                    start: 0,
                    data: data.values_mut(),
                }
            }
        };
        let (old, marked) = (column.marked, &column.marked_now);
        let marks = column.marks.as_mut().map(Buffer::values_mut);
        let marks = marks.map(|rows| Marks { rows, old, marked });
        Self { values, marks }
    }

    fn text_start(&self) -> usize {
        match &self.values {
            Room::Bytes { start, .. } => *start,
            _ => 0,
        }
    }

    pub(super) fn rows(&self) -> usize {
        match &self.values {
            Room::Bool(v) => v.len(),
            Room::Int32(v) => v.len(),
            Room::Int64(v) => v.len(),
            Room::Float(v) => v.len(),
            Room::Double(v) => v.len(),
            Room::Bytes { ends, .. } => ends.len(),
        }
    }

    /// The first `rows` rows with `text` bytes of values, and the rest.
    pub(super) fn split(self, rows: usize, text: usize) -> Result<(Self, Self)> {
        let room = match &self.values {
            Room::Bytes { data, .. } => data.len(),
            _ => text,
        };
        if rows > self.rows() || text > room {
            return Err(Error::Run(
                "a row group with more rows than its file".into(),
            ));
        }
        let (a, b) = match self.values {
            Room::Bool(v) => {
                let (a, b) = v.split_at_mut(rows);
                (Room::Bool(a), Room::Bool(b))
            }
            Room::Int32(v) => {
                let (a, b) = v.split_at_mut(rows);
                (Room::Int32(a), Room::Int32(b))
            }
            Room::Int64(v) => {
                let (a, b) = v.split_at_mut(rows);
                (Room::Int64(a), Room::Int64(b))
            }
            Room::Float(v) => {
                let (a, b) = v.split_at_mut(rows);
                (Room::Float(a), Room::Float(b))
            }
            Room::Double(v) => {
                let (a, b) = v.split_at_mut(rows);
                (Room::Double(a), Room::Double(b))
            }
            Room::Bytes { ends, start, data } => {
                let (ends, later) = ends.split_at_mut(rows);
                let (data, more) = data.split_at_mut(text);
                let after = start + text;
                let a = Room::Bytes { ends, start, data };
                let (ends, start, data) = (later, after, more);
                (a, Room::Bytes { ends, start, data })
            }
        };
        let (ours, rest) = self.marks.map(|m| m.split(rows)).unzip();
        let place = |values, marks| Place { values, marks };
        Ok((place(a, ours), place(b, rest)))
    }
}
