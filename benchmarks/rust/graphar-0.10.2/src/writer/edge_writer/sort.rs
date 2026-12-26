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

//! The order of an adjacency list, made on the threads of the location or of an engine of the caller.
//!
//! First all edges are looked at: whether their ends are right, whether they stand in order
//! already, and how many each range of vertices has. Then comes a counting sort in two steps. The
//! workers move the edges to the ranges, piece by piece: each piece has its own place in every range
//! and nobody else writes there. Then each range is put in order by one worker, the heaviest range
//! first. A range has about [`RANGE`] edges, which fit in the cache of a core. It has more in a list
//! of more than [`MOST_RANGES`] times as many, and with a vertex of very many edges.
//!
//! An edge takes its other end with it, and its property when it has one, of 4 or 8 bytes and without
//! nulls. With other properties it takes its row in the table. So the rest of the sort and the files
//! with these look nothing up in the table, where each edge would be a miss of the cache.
//!
//! [`sort_edges`] moves the rows alone: a counting sort on one thread, then the edges of each vertex
//! on several. It does the lists of fewer than [`SMALL`] edges, and those where a vertex in its range
//! and the other end do not fit in 63 bits together.

use std::{
    ops::Range,
    sync::{
        Mutex, PoisonError,
        atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering::Relaxed},
    },
};

use arrow::{array::ArrayData, buffer::ScalarBuffer, datatypes::ArrowNativeType};
use arrow_array::{Array, ArrayRef, UInt64Array, make_array};
use arrow_schema::DataType;
use gatling::gatling_map::Pool;

use super::{SORT_EDGE, sort_edges};
use crate::{
    Result,
    cores::{Cores, Load},
    writer::order::{Order, Part, Rest},
};

/// Fewer edges than this are sorted by [`sort_edges`] (see `sort_times`). The tests take a lower
/// limit, so that they go through both sorts.
const SMALL: usize = if cfg!(test) { 100_000 } else { 1 << 20 };
/// About as many edges as a range has.
const RANGE: usize = 64 << 10;
/// The most ranges: a worker writes to all of them at the same time.
const MOST_RANGES: usize = 2 << 10;
/// The edges are looked at and moved in so many pieces for each worker, but not in smaller ones
/// than [`PIECE`] and not in more than [`MOST_PIECES`]: a worker that is done takes the next, and
/// none waits long for the last. With more than 64 workers each has fewer.
const PIECES: usize = 4;
const PIECE: usize = if cfg!(test) { 100 } else { 64 << 10 };
const MOST_PIECES: usize = 256;
/// So many edges are looked at together.
const BLOCK: usize = 1 << 10;
/// A part of the [`Order`] has about this many edges or more. So large a piece of memory comes from
/// the system as pages of zeros, which the workers touch first. A smaller one comes from the heap, and
/// one thread would have to fill it with zeros.
const PART: usize = if cfg!(test) { 700 } else { 8 << 20 };

/// The threads that sort: those of a location, or of an engine of the caller for the large lists.
pub(super) struct Crew<'a> {
    pub cores: &'a Cores,
    /// The most of them.
    pub threads: Option<usize>,
    pub lent: Option<(&'a Pool, usize)>,
}

impl Crew<'_> {
    fn count(&self) -> usize {
        let all = self.lent.map_or(self.cores.count(), |(_, workers)| workers);
        self.threads.map_or(all, |n| n.clamp(1, all))
    }

    /// Hand the jobs out in their order. With each goes the number of its edges, and `edge` is how
    /// much work one of them is, as a [`Load`] counts it.
    fn each<T: Send>(&self, edge: u64, jobs: Vec<(usize, T)>, work: impl Fn(T) + Sync) {
        let load = Load::of(jobs.iter().map(|(edges, _)| *edges as u64 * edge));
        let jobs: Vec<_> = jobs
            .into_iter()
            .map(|(_, job)| Mutex::new(Some(job)))
            .collect();
        let run = |i: usize| {
            let job = jobs[i]
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .take();
            job.into_iter().for_each(&work);
        };
        let Some((pool, _)) = self.lent else {
            // no job of it has an error
            let _ = self.cores.par_map(load, self.threads, |i| {
                run(i);
                Ok(())
            });
            return;
        };
        let next = AtomicUsize::new(0);
        pool.for_some_workers(self.count().min(jobs.len()), |_, _| {
            loop {
                let i = next.fetch_add(1, Relaxed);
                if i >= jobs.len() {
                    break;
                }
                run(i);
            }
        });
    }
}

/// The edges of a list.
pub(super) struct Edges<'a> {
    /// Their aligned ends, and the others.
    pub key: &'a [i64],
    pub other: &'a [i64],
    /// The vertices of the list. The edges of other ones are left out, and those with a negative
    /// end.
    pub vertices: Range<u64>,
    /// Whether the edges of a vertex are sorted by their other ends.
    pub ordered: bool,
}

impl Edges<'_> {
    fn vertex_count(&self) -> u64 {
        self.vertices.end.saturating_sub(self.vertices.start)
    }

    /// Which vertex of the list an aligned end is.
    #[inline]
    pub(super) fn vertex(&self, key: i64) -> Option<u64> {
        let vertex = (key as u64).wrapping_sub(self.vertices.start);
        (vertex < self.vertex_count()).then_some(vertex)
    }

    /// Whether an edge has an aligned end that is not in the list, or an end that is negative.
    #[inline]
    fn is_wrong(&self, key: i64, other: i64) -> bool {
        ((key | other) < 0) | self.vertex(key).is_none()
    }

    /// Whether these rows stand in the order of the list.
    fn stand(&self, rows: Range<usize>) -> bool {
        let keys = self.key[rows.clone()].windows(2);
        let others = self.other[rows].windows(2);
        keys.zip(others).fold(true, |all, (key, other)| {
            let within = (key[0] == key[1]) & (!self.ordered | (other[0] <= other[1]));
            all & ((key[0] < key[1]) | within)
        })
    }
}

/// What is seen of the edges before they are sorted.
pub(super) struct Seen {
    /// The first row that is wrong: with an aligned end that is not in the list, or an end that is
    /// negative.
    pub wrong: Option<usize>,
    /// Whether all are right and stand in the order of the list.
    stand: bool,
    /// The bits that the other ends of the edges in the list have.
    others: u32,
    /// The bits of a vertex that say which of its range it is.
    bits: u32,
    ranges: usize,
    /// So many edges are a piece, and how many each piece has in each range, without the wrong ones.
    piece: usize,
    counts: Vec<usize>,
}

/// The bits of a vertex that say which of its range it is, for at most about `ranges` ranges.
fn range_bits(vertex_count: u64, ranges: usize) -> u32 {
    let vertices = vertex_count.div_ceil(ranges.max(1) as u64).max(1);
    (u64::BITS - (vertices - 1).leading_zeros()).min(u64::BITS - 1)
}

/// Look at all edges.
pub(super) fn look(crew: &Crew, edges: &Edges) -> Seen {
    let ranges = (edges.key.len() / RANGE).min(MOST_RANGES);
    look_by(crew, edges, range_bits(edges.vertex_count(), ranges))
}

fn look_by(crew: &Crew, edges: &Edges, bits: u32) -> Seen {
    let ranges = (edges.vertex_count().div_ceil(1 << bits) as usize).max(1);
    let pieces = (crew.count() * PIECES).min(MOST_PIECES);
    let piece = edges.key.len().div_ceil(pieces).max(PIECE);
    let mut counts = vec![0; edges.key.len().div_ceil(piece) * ranges];
    let (wrong, stand) = (AtomicUsize::new(usize::MAX), AtomicBool::new(true));
    let others = AtomicU64::new(0);
    let look = |(first, counts): (usize, &mut [usize])| {
        let (mut stands, mut all_others) = (true, 0);
        let end = edges.key.len().min(first + piece);
        for from in (first..end).step_by(BLOCK) {
            let rows = from..end.min(from + BLOCK);
            let (keys, others) = (&edges.key[rows.clone()], &edges.other[rows.clone()]);
            // without a way out in the middle a core looks at several edges at the same time
            let both = || keys.iter().zip(others);
            let (any, bits_of_others) = both().fold((false, 0), |(any, bits), (key, other)| {
                (any | edges.is_wrong(*key, *other), bits | *other)
            });
            if any {
                let is_wrong = |(key, other): (&i64, &i64)| edges.is_wrong(*key, *other);
                if let Some(row) = both().position(is_wrong) {
                    wrong.fetch_min(from + row, Relaxed);
                }
                // the right ones alone
                for (key, other) in both().filter(|edge| !is_wrong(*edge)) {
                    all_others |= other;
                    if let Some(vertex) = edges.vertex(*key) {
                        counts[(vertex >> bits) as usize] += 1;
                    }
                }
                continue;
            }
            all_others |= bits_of_others;
            // with the last one before them
            stands = stands && edges.stand(from.saturating_sub(1)..rows.end);
            for vertex in keys.iter().filter_map(|key| edges.vertex(*key)) {
                counts[(vertex >> bits) as usize] += 1;
            }
        }
        others.fetch_or(all_others as u64, Relaxed);
        stand.fetch_and(stands, Relaxed);
    };
    let jobs = counts.chunks_mut(ranges).enumerate();
    let jobs =
        jobs.map(|(i, counts)| (piece.min(edges.key.len() - i * piece), (i * piece, counts)));
    crew.each(1, jobs.collect(), look);
    let wrong = Some(wrong.into_inner()).filter(|row| *row < usize::MAX);
    Seen {
        stand: stand.into_inner() && wrong.is_none(),
        wrong,
        others: u64::BITS - others.into_inner().leading_zeros(),
        bits,
        ranges,
        piece,
        counts,
    }
}

/// The list of `edges`: by their aligned ends, in an ordered list then by the others, those with the
/// same ends as they stand. `properties` are all they have.
pub(super) fn sort(
    crew: &Crew,
    edges: &Edges,
    seen: &Seen,
    properties: &[&ArrayRef],
) -> Result<Order> {
    match edges.key.len() < SMALL && !seen.stand {
        true => by_rows(crew, edges, seen),
        false => by_ranges(crew, edges, seen, properties),
    }
}

/// The list by [`sort_edges`].
fn by_rows(crew: &Crew, edges: &Edges, seen: &Seen) -> Result<Order> {
    let first = edges.vertices.start as i64;
    let from_first: Vec<i64>;
    let mut key = edges.key;
    if first > 0 || seen.wrong.is_some() {
        // a negative one is left out
        let of_edge = |(key, other): (&i64, &i64)| match edges.is_wrong(*key, *other) {
            true => -1,
            false => key - first,
        };
        from_first = key.iter().zip(edges.other).map(of_edge).collect();
        key = &from_first;
    }
    let count = edges.vertex_count();
    let (cores, threads) = (crew.cores, crew.threads);
    let (rows, starts) = sort_edges(cores, key, edges.other, count, edges.ordered, threads)?;
    let part = Part {
        others: None,
        rest: Rest::Rows(rows.into()),
    };
    Ok(Order::new(starts, first, [part]))
}

/// The list by ranges, or as it stands. What an edge takes with it beside its other end depends on
/// `properties`.
fn by_ranges(crew: &Crew, edges: &Edges, seen: &Seen, properties: &[&ArrayRef]) -> Result<Order> {
    let list = |(starts, parts): (Vec<usize>, Vec<Part>)| {
        Ok(Order::new(starts, edges.vertices.start as i64, parts))
    };
    if seen.stand {
        return list((starts(crew, edges, seen), Vec::new()));
    }
    // a vertex in its range and the other end share a number that is not negative
    if seen.bits + seen.others >= u64::BITS {
        return by_rows(crew, edges, seen);
    }
    if properties.is_empty() {
        return list(sort_ranges(crew, edges, seen, |_| (), |_| Rest::Nothing));
    }
    if let [one] = properties
        && one.null_count() == 0
    {
        let ty = one.data_type();
        match ty {
            DataType::Int32 | DataType::UInt32 | DataType::Float32 | DataType::Date32 => {
                let values = values::<u32>(one);
                let all = |values| Rest::Property(array(ty, values));
                return list(sort_ranges(crew, edges, seen, |row| values[row], all));
            }
            DataType::Int64
            | DataType::UInt64
            | DataType::Float64
            | DataType::Date64
            | DataType::Timestamp(..) => {
                let values = values::<u64>(one);
                let all = |values| Rest::Property(array(ty, values));
                return list(sort_ranges(crew, edges, seen, |row| values[row], all));
            }
            _ => {}
        }
    }
    let rows = |rows| Rest::Rows(UInt64Array::from(rows));
    list(sort_ranges(crew, edges, seen, |row| row as u64, rows))
}

/// The values of a column as numbers of their size.
fn values<T: ArrowNativeType>(column: &ArrayRef) -> ScalarBuffer<T> {
    let data = column.to_data();
    ScalarBuffer::new(data.buffers()[0].clone(), data.offset(), data.len())
}

/// The column of this type with these values.
fn array<T: ArrowNativeType>(ty: &DataType, values: Vec<T>) -> ArrayRef {
    let data = ArrayData::builder(ty.clone())
        .len(values.len())
        .add_buffer(ScalarBuffer::from(values).into_inner());
    make_array(data.build().expect("a buffer of values of this size"))
}

/// Edges that a worker moves to the ranges.
struct Piece<'a, T> {
    /// The row of the first.
    first: usize,
    /// Its places in each range.
    places: Vec<(std::slice::IterMut<'a, i64>, std::slice::IterMut<'a, T>)>,
}

/// A range that is put in order.
struct One<'a, T> {
    /// Its edges in the order of the rows: the other end in the low bits, the vertex above them.
    /// When it is in order the other ends.
    others: &'a mut [i64],
    /// What the edges have with them.
    rest: &'a mut [T],
    /// The place of its first edge in the list.
    first: usize,
    /// For each of its vertices where the edges end.
    ends: &'a mut [usize],
}

/// The sort by ranges. An edge takes `rest` of its row with it, and `all` makes the column of a part
/// of them. Returns where the edges of each vertex start and the parts.
fn sort_ranges<T: Copy + Default + Send>(
    crew: &Crew,
    edges: &Edges,
    seen: &Seen,
    rest: impl Fn(usize) -> T + Sync,
    all: impl Fn(Vec<T>) -> Rest,
) -> (Vec<usize>, Vec<Part>) {
    let (bits, bits_of_others) = (seen.bits, seen.others);
    let of_range = |range| seen.counts.iter().skip(range).step_by(seen.ranges);
    let sizes: Vec<usize> = (0..seen.ranges).map(|r| of_range(r).sum()).collect();
    let mut starts = vec![0; edges.vertex_count() as usize + 1];
    crew.cores.dropped();
    let mut parts = parts(&sizes);

    let pieces = (0..edges.key.len()).step_by(seen.piece);
    let mut pieces: Vec<_> = pieces
        .map(|first| Piece {
            first,
            places: Vec::with_capacity(seen.ranges),
        })
        .collect();
    for (ranges, others, rest) in &mut parts {
        let mut left = (&mut others[..], &mut rest[..]);
        for range in ranges.clone() {
            for (count, piece) in of_range(range).zip(&mut pieces) {
                let (others, after) = left.0.split_at_mut(*count);
                let (rest, room) = left.1.split_at_mut(*count);
                piece.places.push((others.iter_mut(), rest.iter_mut()));
                left = (after, room);
            }
        }
    }
    let in_range = (1 << bits) - 1;
    let all_right = seen.wrong.is_none();
    let to_ranges = |mut piece: Piece<T>| {
        let rows = piece.first..edges.key.len().min(piece.first + seen.piece);
        let both = edges.key[rows.clone()]
            .iter()
            .zip(&edges.other[rows.clone()]);
        for (row, (key, other)) in rows.zip(both) {
            let Some(vertex) = edges.vertex(*key) else {
                continue;
            };
            if !all_right && edges.is_wrong(*key, *other) {
                continue;
            }
            let (others, rests) = &mut piece.places[(vertex >> bits) as usize];
            if let (Some(place), Some(with)) = (others.next(), rests.next()) {
                *place = (((vertex & in_range) << bits_of_others) as i64) | other;
                *with = rest(row);
            }
        }
    };
    let size = |piece: &Piece<T>| seen.piece.min(edges.key.len() - piece.first);
    let jobs = pieces.into_iter().map(|piece| (size(&piece), piece));
    crew.each(SORT_EDGE, jobs.collect(), to_ranges);

    let mut jobs = Vec::with_capacity(seen.ranges);
    let (mut ends_of_ranges, mut first) = (starts[1..].chunks_mut(1 << bits), 0);
    for (ranges, others, rest) in &mut parts {
        let mut left = (&mut others[..], &mut rest[..]);
        for (count, ends) in sizes[ranges.clone()].iter().zip(&mut ends_of_ranges) {
            let (others, after) = left.0.split_at_mut(*count);
            let (rest, room) = left.1.split_at_mut(*count);
            let one = One {
                others,
                rest,
                first,
                ends,
            };
            jobs.push((*count, one));
            (left, first) = ((after, room), first + count);
        }
    }
    jobs.sort_by_key(|(count, _)| std::cmp::Reverse(*count));
    // a worker takes a room that is there and leaves it for the next range
    let rooms = Mutex::new(Vec::new());
    crew.each(SORT_EDGE, jobs, |range| {
        let rooms = || rooms.lock().unwrap_or_else(PoisonError::into_inner);
        let mut room = rooms().pop().unwrap_or_default();
        range.sort(bits_of_others, edges.ordered, &mut room);
        rooms().push(room);
    });
    let parts = parts.into_iter().map(|(_, others, rest)| Part {
        others: Some(others.into()),
        rest: all(rest),
    });
    (starts, parts.collect())
}

/// Room for the edges of ranges that have so many, in parts of whole ranges: the ranges of each,
/// the other ends and what goes with them.
fn parts<T: Copy + Default>(sizes: &[usize]) -> Vec<(Range<usize>, Vec<i64>, Vec<T>)> {
    let edges: usize = sizes.iter().sum();
    let most = edges.div_ceil((edges / PART).max(1)).max(1);
    let (mut parts, mut first, mut count) = (Vec::new(), 0, 0);
    for (range, size) in sizes.iter().enumerate() {
        count += size;
        if count >= most || range + 1 == sizes.len() {
            parts.push((first..range + 1, vec![0; count], vec![T::default(); count]));
            (first, count) = (range + 1, 0);
        }
    }
    parts
}

impl<T: Copy + Default> One<'_, T> {
    /// Put the edges in order: by vertex, in an `ordered` list then by the other end, those with
    /// the same ends as they stand. `bits` are those of the other ends, and `room` is for the worker
    /// to use again.
    fn sort(self, bits: u32, ordered: bool, room: &mut Vec<(i64, T)>) {
        let Self {
            others,
            rest,
            first,
            ends,
        } = self;
        let vertex = |edge: i64| (edge >> bits) as usize;
        for edge in &*others {
            ends[vertex(*edge)] += 1;
        }
        add_up(ends, 0);
        if room.len() < others.len() {
            room.resize(others.len(), Default::default());
        }
        let room = &mut room[..others.len()];
        // where a vertex starts moves on with each of its edges, and is where it ends at last
        for edge in others.iter().zip(&*rest) {
            let place = &mut ends[vertex(*edge.0)];
            room[*place] = (*edge.0, *edge.1);
            *place += 1;
        }
        let mut start = 0;
        for end in ends {
            let run = &mut room[start..*end];
            if ordered && run.len() > 1 {
                run.sort_by_key(|edge| edge.0);
            }
            start = *end;
            *end += first;
        }
        // up to 63 bits
        let other = !(-1 << bits);
        for ((to, with), edge) in others.iter_mut().zip(rest).zip(&*room) {
            (*to, *with) = (edge.0 & other, edge.1);
        }
    }
}

/// Make of how many edges each vertex has where they start, the first at `start`.
fn add_up(counts: &mut [usize], mut start: usize) {
    for count in counts {
        start += std::mem::replace(count, start);
    }
}

/// Where the edges of each vertex start when all stand in the order of the list.
fn starts(crew: &Crew, edges: &Edges, seen: &Seen) -> Vec<usize> {
    let mut starts = vec![0; edges.vertex_count() as usize + 1];
    let (mut jobs, mut first) = (Vec::with_capacity(seen.ranges), 0);
    for (range, ends) in starts[1..].chunks_mut(1 << seen.bits).enumerate() {
        let count: usize = seen.counts.iter().skip(range).step_by(seen.ranges).sum();
        jobs.push((count + ends.len(), (range, first..first + count, ends)));
        first += count;
    }
    crew.each(
        1,
        jobs,
        |(range, rows, ends): (usize, Range<usize>, &mut [usize])| {
            let vertices = edges.vertices.start + ((range as u64) << seen.bits);
            let mut end = rows.start;
            for key in &edges.key[rows] {
                ends[(*key as u64 - vertices) as usize] += 1;
            }
            for count in ends {
                end += *count;
                *count = end;
            }
        },
    );
    starts
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use arrow_array::{Float64Array, Int64Array, RecordBatch, cast::AsArray, types::Int64Type};
    use arrow_schema::TimeUnit;

    use super::*;
    use crate::writer::order::Listed;

    fn numbers(mut x: u64) -> impl FnMut() -> u64 {
        move || {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            x
        }
    }

    /// The keys of `n` edges, `flat` or most of them at few vertices, and their other ends.
    fn graph(n: usize, vertices: u64, flat: bool) -> (Vec<i64>, Vec<i64>) {
        let mut next = numbers(0x9E37_79B9_7F4A_7C15 ^ n as u64);
        let mut vertex = |flat| match flat {
            true => (next() % vertices) as i64,
            false => {
                let part = (next() >> 11) as f64 / (1u64 << 53) as f64;
                (part.powi(4) * vertices as f64) as i64
            }
        };
        (
            (0..n).map(|_| vertex(flat)).collect(),
            (0..n).map(|_| vertex(true)).collect(),
        )
    }

    /// Every edge of a list with its row.
    type All = Vec<(i64, i64, i64)>;

    /// The list by a plain sort, and where the edges of each vertex start.
    fn plain(edges: &Edges) -> (All, Vec<usize>) {
        let all = edges.key.iter().zip(edges.other).zip(0..);
        let all = all.map(|((key, other), row)| (*key, *other, row));
        let mut all: All = all.filter(|e| !edges.is_wrong(e.0, e.1)).collect();
        all.sort_by_key(|e| (e.0, if edges.ordered { e.1 } else { 0 }));
        let starts = (0..=edges.vertex_count()).map(|v| (v + edges.vertices.start) as i64);
        let starts = starts.map(|v| all.partition_point(|e| e.0 < v)).collect();
        (all, starts)
    }

    /// The properties that edges can have. Each has the row of the edge as its value.
    fn properties(rows: usize) -> Vec<(&'static str, Vec<ArrayRef>)> {
        let numbers = Int64Array::from_iter_values(0..rows as i64);
        let cast = |ty| arrow::compute::cast(&numbers, &ty).unwrap();
        let time = DataType::Timestamp(TimeUnit::Millisecond, None);
        let numbers_but_one = (0..rows as i64).map(|row| (row != 1).then_some(row));
        vec![
            ("none", vec![]),
            ("int64", vec![Arc::new(numbers.clone())]),
            ("a time", vec![cast(time)]),
            ("double, a slice", {
                let all = Float64Array::from_iter_values((0..rows + 3).map(|r| r as f64 - 2.0));
                vec![Arc::new(all.slice(2, rows))]
            }),
            ("int32", vec![cast(DataType::Int32)]),
            ("text", vec![cast(DataType::Utf8)]),
            (
                "two",
                vec![cast(DataType::Int32), Arc::new(numbers.clone())],
            ),
            (
                "a null",
                vec![Arc::new(Int64Array::from_iter(numbers_but_one))],
            ),
        ]
    }

    /// The edges as the files of `order` have them, and where those of each vertex start.
    fn listed(order: Order, edges: &Edges, properties: &[ArrayRef]) -> (All, Vec<usize>) {
        let (starts, moved) = (order.starts().to_vec(), order.is_moved());
        let all = 0..starts[starts.len() - 1];
        let order = Arc::new(order);
        let column = |values: &[i64]| Arc::new(Int64Array::from(values.to_vec())) as ArrayRef;
        let ends = [("key", column(edges.key)), ("other", column(edges.other))];
        let tables = [ends.to_vec()].into_iter().chain(
            // one property in each group
            properties
                .iter()
                .map(|column| vec![("property", column.clone())]),
        );
        let columns = tables.enumerate().flat_map(|(i, columns)| {
            let table = RecordBatch::try_from_iter(columns).unwrap();
            let rows = match moved {
                true => {
                    let aligned = (i == 0).then_some(0);
                    let file = Listed::new(order.clone(), all.clone(), table, aligned);
                    file.rows().unwrap()
                }
                false => table.slice(0, all.len()),
            };
            rows.columns().to_vec()
        });
        let columns: Vec<_> = columns
            .map(|c| arrow::compute::cast(&c, &DataType::Int64).unwrap())
            .collect();
        let value = |c: usize, row: usize| {
            let column = columns.get(c)?.as_primitive::<Int64Type>();
            // of the null, which only the row 1 has
            Some(if column.is_valid(row) {
                column.value(row)
            } else {
                1
            })
        };
        let edge = |at| {
            let row = value(2, at);
            assert!(columns.len() < 4 || value(3, at) == row, "two properties");
            (
                value(0, at).unwrap(),
                value(1, at).unwrap(),
                row.unwrap_or(-1),
            )
        };
        (all.map(edge).collect(), starts)
    }

    /// The list is that of a plain sort: by [`sort_edges`] and by ranges, for all numbers of workers,
    /// sizes of ranges and properties.
    fn check(what: &str, key: &[i64], other: &[i64], vertices: Range<u64>) {
        let (cores, properties) = (Cores::default(), properties(key.len()));
        let right = |what: &str, edges: &Edges, order: Order, properties: &[ArrayRef]| {
            let (got, (mut all, starts)) = (listed(order, edges, properties), plain(edges));
            if properties.is_empty() {
                // they have no row then
                all.iter_mut().for_each(|e| e.2 = -1);
            }
            assert_eq!(got, (all, starts), "{what}, ordered {}", edges.ordered);
        };
        for ordered in [true, false] {
            let edges = Edges {
                key,
                other,
                vertices: vertices.clone(),
                ordered,
            };
            let own = Crew {
                cores: &cores,
                threads: Some(2),
                lent: None,
            };
            let numbers = &properties[1].1;
            let order = by_rows(&own, &edges, &look(&own, &edges)).unwrap();
            right(&format!("{what}, by rows"), &edges, order, numbers);
            for workers in [1, 2, 3, 8, 13] {
                let pool = Pool::new(workers);
                let crew = Crew {
                    lent: Some((&pool, workers)),
                    threads: None,
                    ..own
                };
                for ranges in [1, 3, 50, 1000] {
                    let bits = range_bits(edges.vertex_count(), ranges);
                    let seen = look_by(&crew, &edges, bits);
                    let wrong = (0..key.len())
                        .find(|i| edges.vertex(key[*i]).is_none() || key[*i] < 0 || other[*i] < 0);
                    assert_eq!(seen.wrong, wrong, "{what}");
                    for (name, properties) in &properties {
                        if *name != "int64" && (workers, ranges) != (3, 50) {
                            continue;
                        }
                        let what = format!("{what}, {workers} workers, {bits} bits, {name}");
                        let columns: Vec<_> = properties.iter().collect();
                        let order = by_ranges(&crew, &edges, &seen, &columns).unwrap();
                        right(&what, &edges, order, properties);
                    }
                }
            }
        }
    }

    #[test]
    fn the_order_is_that_of_the_plain_sort() {
        check("no edges", &[], &[], 0..5);
        check("no vertices", &[0, 1, -1], &[0, 0, 0], 0..0);
        check("one edge", &[3], &[0], 0..5);
        let none = [7, -1, i64::MIN, i64::MAX];
        check("all left out", &none, &[0, 1, 2, 3], 0..7);
        let (_, other) = graph(3000, 40, true);
        check("one vertex", &[0; 3000], &other, 0..1);
        check("all at one vertex", &[17; 3000], &other, 0..1000);
        check("vertices from 10 on", &[17; 3000], &other, 10..1000);
        // a list already, and one but for some edges
        let mut key: Vec<i64> = (0..3000).map(|i| i / 7).collect();
        let mut up: Vec<i64> = (0..3000).map(|i| i % 7).collect();
        check("in order", &key, &up, 0..429);
        check("in order, the last ones left out", &key, &up, 0..400);
        check("in order, the first ones left out", &key, &up, 5..429);
        up[2999] = 0;
        check(
            "the last edge is the first of its vertex",
            &key,
            &up,
            0..429,
        );
        for negative in [-1, i64::MIN, -(1 << 40)] {
            up[2999] = negative;
            check("the last edge left out", &key, &up, 0..429);
            let mut two = up.clone();
            two[1500] = negative;
            check("one in the middle too", &key, &two, 0..429);
            check("the first ones too", &key, &two, 5..429);
        }
        check("all with a negative end", &key, &[-1; 3000], 0..429);
        up[2999] = i64::MAX;
        check("a very large number", &key, &up, 0..429);
        up[7] = i64::MAX;
        check("a very large number, not in order", &key, &up, 0..429);
        up[7] = 1 << 40;
        up[2999] = 6;
        check("a large number", &key, &up, 0..429);
        key[1500] = -1;
        check("in order, one in the middle left out", &key, &up, 0..429);
        let mut next = numbers(77);
        for round in 0..40 {
            let vertices = 1 + next() % 300;
            let n = (next() % 2000) as usize;
            let (mut key, mut other) = graph(n, vertices, round % 2 == 0);
            // edges of vertices that are not there, and more than one edge between two
            for (k, o) in key.iter_mut().zip(&mut other) {
                *o %= 7;
                if next().is_multiple_of(20) {
                    *k = (next() % 1000) as i64 - 500;
                }
                if round % 3 == 0 && next().is_multiple_of(30) {
                    *o = -1 - (next() % 9) as i64;
                }
            }
            let first = if round % 4 < 2 { 0 } else { vertices / 3 };
            check(&format!("round {round}"), &key, &other, first..vertices);
        }
    }

    /// The size decides which sort it is; the list is the same on both sides of the limit.
    #[test]
    fn the_order_is_the_same_on_both_sides_of_the_limit() {
        let cores = Cores::default();
        for n in [SMALL - 1, SMALL, 3 * SMALL] {
            let row: ArrayRef = Arc::new(Int64Array::from_iter_values(0..n as i64));
            for (flat, negative) in [(true, false), (false, false), (false, true)] {
                let (key, mut other) = graph(n, 20_000, flat);
                if negative {
                    other.iter_mut().step_by(1000).for_each(|other| *other = -1);
                }
                for ordered in [true, false] {
                    let edges = Edges {
                        key: &key,
                        other: &other,
                        vertices: 0..20_000,
                        ordered,
                    };
                    let want = plain(&edges);
                    for threads in [None, Some(1), Some(3)] {
                        let crew = Crew {
                            cores: &cores,
                            threads,
                            lent: None,
                        };
                        let seen = look(&crew, &edges);
                        let order = sort(&crew, &edges, &seen, &[&row]).unwrap();
                        let got = listed(order, &edges, std::slice::from_ref(&row));
                        assert!(got == want, "{n} edges, flat {flat}, ordered {ordered}");
                    }
                }
            }
        }
    }

    /// Not a test: the times of both sorts in turns, for a release build. `EDGES`, `THREADS`
    /// and `GRAPHS` (flat, skewed, hub: 30 of 100 edges at one vertex) are lists with commas.
    /// `cargo test --release --lib sort_times -- --ignored --nocapture`
    #[test]
    #[ignore = "prints times"]
    fn sort_times() {
        let list = |name, usual: &str| {
            let list = std::env::var(name).unwrap_or(usual.into());
            list.split(',').map(String::from).collect::<Vec<_>>()
        };
        for n in list("EDGES", "20000,50000,100000,200000,500000,1000000,10000000") {
            let n: usize = n.parse().unwrap();
            let row: ArrayRef = Arc::new(Int64Array::from_iter_values(0..n as i64));
            for shape in list("GRAPHS", "flat,skewed,hub") {
                let vertices = n as u64 / 5;
                let (mut key, other) = graph(n, vertices, shape != "skewed");
                if shape == "hub" {
                    let mut next = numbers(5);
                    let of_hub = key.iter_mut().filter(|_| next() % 100 < 30);
                    of_hub.for_each(|k| *k = vertices as i64 / 2);
                }
                let edges = Edges {
                    key: &key,
                    other: &other,
                    vertices: 0..vertices,
                    ordered: true,
                };
                for threads in list("THREADS", "8,4,1") {
                    let threads = threads.parse().unwrap();
                    let (cores, pool) = (Cores::default(), Pool::new(threads));
                    let crew = Crew {
                        cores: &cores,
                        threads: Some(threads),
                        lent: Some((&pool, threads)),
                    };
                    let runs = (10_000_000 / n).clamp(5, 101);
                    let mut times = [Vec::new(), Vec::new()];
                    for run in 0..2 * runs {
                        let start = std::time::Instant::now();
                        let seen = look(&crew, &edges);
                        let made = match run % 2 {
                            0 => by_rows(&crew, &edges, &seen).unwrap(),
                            _ => by_ranges(&crew, &edges, &seen, &[&row]).unwrap(),
                        };
                        times[run % 2].push(start.elapsed().as_secs_f64() * 1e3);
                        drop(made);
                    }
                    let [rows, ranges] = times.map(|mut t| {
                        t.sort_by(f64::total_cmp);
                        format!("{:.3} ({:.3}..{:.3})", t[runs / 2], t[0], t[runs - 1])
                    });
                    println!("{n} {shape} threads {threads} rows {rows} ranges {ranges}");
                }
            }
        }
    }
}
