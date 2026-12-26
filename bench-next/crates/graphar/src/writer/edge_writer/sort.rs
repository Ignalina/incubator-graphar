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

//! The order of an adjacency list, made on gatling's standing pool.
//!
//! A counting sort in two steps. The vertices are cut into ranges, small enough that the edges
//! of one fit in the cache of a core. First every worker moves its piece of the edges to the
//! ranges: it has counted them before, so its place in every range is known and nobody else
//! writes there. Then each range is put in order by one worker, the heaviest range first.
//! [`sort_edges`] is the same on one thread, with one range.

use std::sync::{
    Mutex,
    atomic::{AtomicUsize, Ordering::Relaxed},
};

use gatling::gatling_map::Pool;

use super::sort_edges;
use crate::{Result, cores::Cores};

/// Fewer edges than this are sorted by [`sort_edges`]. Below it a skewed graph has so many of its
/// edges in one range that [`sort_edges`] is faster (`sort_times`). The tests take a lower limit,
/// so that they go through both sorts.
const SMALL: usize = if cfg!(test) { 100_000 } else { 10_000_000 };
/// About as many edges as a range has.
const RANGE: usize = 64 << 10;
/// The most ranges: a worker writes to all of them at the same time.
const MOST_RANGES: usize = 1 << 10;

/// The rows in order, and where the edges of each vertex start.
type Order = (Vec<u64>, Vec<usize>);

/// What [`sort_edges`] returns, made by up to `threads` threads of `cores`, or by all.
pub(super) fn sort(
    cores: &Cores,
    key: &[i64],
    other: &[i64],
    vertex_count: u64,
    ordered: bool,
    threads: Option<usize>,
) -> Result<Order> {
    let Some(bits) = by_ranges(key.len(), vertex_count).filter(|_| threads != Some(1)) else {
        return sort_edges(cores, key, other, vertex_count, ordered, threads);
    };
    let (pool, workers) = (cores.pool(), cores.count());
    let workers = threads.map_or(workers, |n| n.clamp(1, workers));
    let order = sort_ranges(pool, workers, key, other, vertex_count, ordered, bits);
    Ok(order)
}

/// The same with the threads of an engine for the large lists.
#[cfg(feature = "engine")]
pub(super) fn sort_on(
    (pool, workers): (&Pool, usize),
    cores: &Cores,
    key: &[i64],
    other: &[i64],
    vertex_count: u64,
    ordered: bool,
    threads: Option<usize>,
) -> Result<Order> {
    let Some(bits) = by_ranges(key.len(), vertex_count) else {
        return sort_edges(cores, key, other, vertex_count, ordered, threads);
    };
    let order = sort_ranges(pool, workers, key, other, vertex_count, ordered, bits);
    Ok(order)
}

/// The bits of a vertex in its range when so many edges are sorted by ranges; `None` when
/// [`sort_edges`] does it.
fn by_ranges(edges: usize, vertex_count: u64) -> Option<u32> {
    let bits = range_bits(vertex_count, (edges / RANGE).min(MOST_RANGES));
    // a row and its vertex in the range share 64 bits
    let fits = bits + (usize::BITS - edges.leading_zeros()) <= u64::BITS;
    (edges >= SMALL && fits).then_some(bits)
}

/// The bits of a vertex that say which of its range it is, for at most about `ranges` ranges.
fn range_bits(vertex_count: u64, ranges: usize) -> u32 {
    let vertices = vertex_count.div_ceil(ranges.max(1) as u64).max(1);
    u64::BITS - (vertices - 1).leading_zeros()
}

/// A range that is put in order.
struct Range<'a> {
    /// Its edges in the order of the rows: the vertex in the low bits, the row above them.
    edges: &'a [u64],
    /// Its part of the order, which starts at `first`.
    order: &'a mut [u64],
    first: usize,
    /// For each of its vertices where the edges end.
    ends: &'a mut [usize],
}

fn sort_ranges(
    pool: &Pool,
    workers: usize,
    key: &[i64],
    other: &[i64],
    vertex_count: u64,
    ordered: bool,
    bits: u32,
) -> Order {
    let mut starts = vec![0; vertex_count as usize + 1];
    if vertex_count == 0 || key.is_empty() {
        return (Vec::new(), starts);
    }
    let ranges = ((vertex_count - 1) >> bits) as usize + 1;
    let size = key.len().div_ceil(workers);
    let inside = |k: i64| ((k as u64) < vertex_count).then_some(k as u64);

    // how many edges each piece has in each range
    let mut counts = vec![0; key.len().div_ceil(size) * ranges];
    let jobs = key.chunks(size).zip(counts.chunks_mut(ranges)).collect();
    each(
        pool,
        workers,
        jobs,
        |(keys, counts): (&[i64], &mut [usize])| {
            for k in keys.iter().filter_map(|k| inside(*k)) {
                counts[(k >> bits) as usize] += 1;
            }
        },
    );

    let edges: usize = counts.iter().sum();
    let (mut moved, mut order) = (vec![0u64; edges], vec![0u64; edges]);
    let mut pieces: Vec<_> = key
        .chunks(size)
        .enumerate()
        .map(|(piece, keys)| (piece * size, keys, Vec::with_capacity(ranges)))
        .collect();
    let mut rest = &mut moved[..];
    for range in 0..ranges {
        for (piece, (_, _, places)) in pieces.iter_mut().enumerate() {
            let (place, after) = rest.split_at_mut(counts[piece * ranges + range]);
            places.push(place.iter_mut());
            rest = after;
        }
    }
    each(pool, workers, pieces, |(first, keys, mut places)| {
        for (row, k) in (first as u64..).zip(keys) {
            let Some(k) = inside(*k) else { continue };
            if let Some(place) = places[(k >> bits) as usize].next() {
                *place = (row << bits) | (k & ((1 << bits) - 1));
            }
        }
    });

    let mut jobs = Vec::with_capacity(ranges);
    let (mut from, mut into, mut first) = (&moved[..], &mut order[..], 0);
    for (range, ends) in starts[1..].chunks_mut(1 << bits).enumerate() {
        let count: usize = counts.iter().skip(range).step_by(ranges).sum();
        let (edges, after) = from.split_at(count);
        let (order, room) = into.split_at_mut(count);
        jobs.push(Range {
            edges,
            order,
            first,
            ends,
        });
        (from, into, first) = (after, room, first + count);
    }
    jobs.sort_by_key(|range| std::cmp::Reverse(range.edges.len()));
    each(pool, workers, jobs, |range| {
        range.sort(bits, ordered.then_some(other))
    });
    (order, starts)
}

impl Range<'_> {
    /// Put the edges in order: by vertex, then by the value of `other`, then by row.
    fn sort(self, bits: u32, other: Option<&[i64]>) {
        let Range {
            edges,
            order,
            first,
            ends,
        } = self;
        let vertex = |edge: &u64| (edge & ((1 << bits) - 1)) as usize;
        for edge in edges {
            ends[vertex(edge)] += 1;
        }
        let mut start = 0;
        for end in ends.iter_mut() {
            start += std::mem::replace(end, start);
        }
        // where a vertex starts moves on with each of its edges, and is where it ends at last
        for edge in edges {
            let place = &mut ends[vertex(edge)];
            order[*place] = edge >> bits;
            *place += 1;
        }
        let mut start = 0;
        for end in ends {
            if let Some(other) = other {
                let run = &mut order[start..*end];
                if run.len() > 1 {
                    run.sort_unstable_by_key(|&row| (other[row as usize], row));
                }
            }
            start = *end;
            *end += first;
        }
    }
}

/// Hand `jobs` out to `workers` threads of the pool, in their order.
fn each<T: Send>(pool: &Pool, workers: usize, jobs: Vec<T>, work: impl Fn(T) + Send + Sync) {
    let jobs: Vec<_> = jobs.into_iter().map(|job| Mutex::new(Some(job))).collect();
    let next = AtomicUsize::new(0);
    pool.for_some_workers(workers.min(jobs.len()), |_, _| {
        while let Some(job) = jobs.get(next.fetch_add(1, Relaxed)) {
            let job = job.lock().unwrap_or_else(|e| e.into_inner()).take();
            job.into_iter().for_each(&work);
        }
    });
}

#[cfg(test)]
mod tests {
    use super::*;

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

    fn plain(key: &[i64], other: &[i64], vertices: u64, ordered: bool) -> Order {
        let rows = (0..key.len()).filter(|&i| (key[i] as u64) < vertices);
        let mut all: Vec<_> = rows
            .map(|i| (key[i], if ordered { other[i] } else { 0 }, i as u64))
            .collect();
        all.sort_unstable();
        let starts = (0..=vertices as i64).map(|v| all.partition_point(|e| e.0 < v));
        let starts = starts.collect();
        (all.into_iter().map(|e| e.2).collect(), starts)
    }

    /// The order is that of `sort_edges` and of a plain sort, for all numbers of workers and
    /// sizes of ranges.
    fn check(what: &str, key: &[i64], other: &[i64], vertices: u64) {
        for ordered in [true, false] {
            let want = plain(key, other, vertices, ordered);
            let old =
                sort_edges(&Cores::default(), key, other, vertices, ordered, Some(2)).unwrap();
            assert_eq!(old, want, "{what}, ordered {ordered}: the plain sort");
            for workers in [1, 2, 3, 8, 13] {
                let pool = Pool::new(workers);
                for ranges in [1, 3, 50, 1000] {
                    let bits = range_bits(vertices, ranges);
                    let got = sort_ranges(&pool, workers, key, other, vertices, ordered, bits);
                    assert!(
                        got == want,
                        "{what}, ordered {ordered}, {workers} workers, {bits} bits"
                    );
                }
            }
        }
    }

    #[test]
    fn the_order_is_that_of_the_plain_sort() {
        check("no edges", &[], &[], 5);
        check("no vertices", &[0, 1, -1], &[0, 0, 0], 0);
        check("one edge", &[3], &[0], 5);
        check(
            "all dropped",
            &[7, -1, i64::MIN, i64::MAX],
            &[0, 1, 2, 3],
            7,
        );
        let (_, other) = graph(3000, 40, true);
        check("one vertex", &[0; 3000], &other, 1);
        check("all at one vertex", &[17; 3000], &other, 1000);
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
            }
            check(&format!("round {round}"), &key, &other, vertices);
        }
    }

    /// The size decides which sort it is; the order is the same on both sides of the limit.
    #[test]
    fn the_order_is_the_same_on_both_sides_of_the_limit() {
        let cores = Cores::default();
        for n in [SMALL - 1, SMALL, 3 * SMALL] {
            for flat in [true, false] {
                let (key, other) = graph(n, 20_000, flat);
                for ordered in [true, false] {
                    let want = sort_edges(&cores, &key, &other, 20_000, ordered, None).unwrap();
                    for threads in [None, Some(1), Some(3)] {
                        let got = sort(&cores, &key, &other, 20_000, ordered, threads).unwrap();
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
        let cores = Cores::default();
        let list = |name, usual: &str| {
            let list = std::env::var(name).unwrap_or(usual.into());
            list.split(',').map(String::from).collect::<Vec<_>>()
        };
        for n in list("EDGES", "50000,100000,200000,1000000,50000000") {
            let n: usize = n.parse().unwrap();
            for shape in list("GRAPHS", "flat,skewed,hub") {
                let vertices = n as u64 / 5;
                let (mut key, other) = graph(n, vertices, shape != "skewed");
                if shape == "hub" {
                    let mut next = numbers(5);
                    let of_hub = key.iter_mut().filter(|_| next() % 100 < 30);
                    of_hub.for_each(|k| *k = vertices as i64 / 2);
                }
                for threads in list("THREADS", "8,4,1") {
                    let threads = threads.parse().unwrap();
                    let runs = (10_000_000 / n).clamp(5, 101);
                    let mut times = [Vec::new(), Vec::new()];
                    for run in 0..2 * runs {
                        let start = std::time::Instant::now();
                        let made = if run % 2 == 0 {
                            sort_edges(&cores, &key, &other, vertices, true, Some(threads)).unwrap()
                        } else {
                            let bits = range_bits(vertices, (n / RANGE).min(MOST_RANGES));
                            let pool = Pool::new(threads);
                            sort_ranges(&pool, threads, &key, &other, vertices, true, bits)
                        };
                        times[run % 2].push(start.elapsed().as_secs_f64() * 1e3);
                        drop(made);
                    }
                    let [old, new] = times.map(|mut t| {
                        t.sort_by(f64::total_cmp);
                        format!("{:.3} ({:.3}..{:.3})", t[runs / 2], t[0], t[runs - 1])
                    });
                    println!("{n} {shape} threads {threads} runs {runs} today {old} pool {new}");
                }
            }
        }
    }
}
