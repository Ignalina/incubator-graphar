//! Gatling **parallel sort** — the sort primitive the constellation was missing.
//!
//! Rule zero (`.nornir/design.md`, memory ROOT LAW #0): every parallel hot path
//! in the constellation fans out through the ONE sanctioned engine — the leaf
//! `gatling` crate — never rayon, never a hand-rolled `thread::spawn` /
//! `thread::scope` pool. That left a hole: `gatling` had a parallel *map*
//! ([`gatling_for_each`](crate::gatling_forkjoin::gatling_for_each)), *reduce*
//! ([`gatling_reduce`](crate::gatling_forkjoin::gatling_reduce)) and *raster*
//! ([`gatling_scanlines`](crate::gatling_forkjoin::gatling_scanlines)) but **no
//! parallel sort**. So sort-bound hot paths across the tree (nornir
//! `RagnarLog::build`, …) were stuck on a single core: saturating them would
//! have meant a private pool, which the law forbids. This module closes the hole
//! by adding the primitive *to the law's own library*.
//!
//! # What it is
//! A generic comparison sort whose signatures mirror `slice::sort_by` /
//! `slice::sort_unstable_by`, so a caller swaps `v.sort_unstable_by(cmp)` for
//! [`gatling_sort_unstable_by(v, cmp)`](gatling_sort_unstable_by) with no other
//! change (the comparator must be `Fn + Sync` — it is shared across workers).
//!
//! - [`gatling_sort`] / [`gatling_sort_unstable`] — convenience for `T: Ord`.
//! - [`gatling_sort_by`] — **stable**: output is byte-identical to
//!   `slice::sort_by`, equal elements keep their input order.
//! - [`gatling_sort_unstable_by`] — faster per-run sort, equal-element order
//!   unspecified (like `slice::sort_unstable_by`); output is a correct total
//!   order and an exact permutation of the input.
//!
//! # Algorithm — parallel merge sort, built ON the gatling fork-join
//! All internal parallelism routes through
//! [`gatling_run`](crate::gatling_forkjoin::gatling_run) — the no-barrier,
//! self-dispatching fork-join pool. There is **no** `thread::scope` / `spawn` /
//! rayon in this file; the sort is a *consumer* of the engine, exactly as the
//! law wants (grep this diff: the only pool is `gatling_run`).
//!
//! 1. **Serial floor.** `len < PARALLEL_THRESHOLD` (or a 1-core box) ⇒ plain
//!    `slice::sort[_unstable]_by`; the fork-join teardown would dominate a small
//!    input, so we never make it slower than std below the floor.
//! 2. **Parallel run sort.** Split the slice into a power-of-two run count ≥
//!    cores and sort each **in place** on the pool (`gatling_run` over the runs).
//!    This is the O(n·log(n/runs)) comparison bulk, fully parallel, and — being
//!    in place — leaves the slice valid even if a comparator unwinds here.
//! 3. **Parallel merge.** Merge the sorted runs pairwise up a tree, ping-ponging
//!    between the slice and one scratch buffer. Each pairwise merge is itself
//!    **cut into `~8·cores` segments by a merge-path (co-rank) binary search**,
//!    and every segment across every pair in a round is flattened into ONE
//!    `gatling_run` — so even the final, single-pair round keeps all cores busy
//!    (a naive tree would run the last merge on one core). A power-of-two run
//!    count means `log2(runs)` rounds, EVEN, with no odd leftover-copy — the
//!    result lands back in `v` with no extra copy-back pass. The merge takes the
//!    left run on ties, which is what makes the stable variant stable.
//!
//! Correctness is pinned to `std`: the stable variant equals `slice::sort_by`
//! byte-for-byte; both variants sort every edge shape (empty / 1 / sorted /
//! reverse / all-equal). See the unit tests at the bottom.
//!
//! # Safety note
//! The merge moves elements between the slice and the scratch buffer bitwise
//! (`ptr::copy_nonoverlapping`), so mid-merge the two buffers jointly own each
//! `T` exactly once. This is sound for a well-behaved comparator (a total order
//! that does not panic — the documented contract). Should a comparator panic
//! *during the merge*, leaving the two buffers in a partially-moved state would
//! risk a double-drop, so a bomb guard converts such a panic into an abort. The
//! per-run sort in step 2 is in place and needs no such guard.
#![deny(unsafe_code)]

use std::cmp::Ordering;

/// Below this length the sort runs serially (`slice::sort[_unstable]_by`): the
/// fork-join spin-up/merge scaffolding costs more than it saves on a small
/// input, so the parallel path must never make a small sort slower than std.
pub const PARALLEL_THRESHOLD: usize = 8 * 1024;

/// Minimum records per run — keeps each parallel run big enough that a per-run
/// `sort` amortizes the pool hand-off (and bounds the run count on small input).
const MIN_RUN: usize = 2 * 1024;

/// Parallel **stable** sort by a comparator — the drop-in for `slice::sort_by`.
///
/// Output is byte-identical to `slice::sort_by(cmp)`: total order, and equal
/// elements retain their original relative order. `compare` is shared across
/// workers, so it is `Fn + Sync` (a plain closure or fn pointer).
pub fn gatling_sort_by<T, F>(v: &mut [T], compare: F)
where
    T: Send,
    F: Fn(&T, &T) -> Ordering + Sync,
{
    parallel_sort(v, compare, true);
}

/// Parallel **unstable** sort by a comparator — the drop-in for
/// `slice::sort_unstable_by`.
///
/// Faster per-run sort (no per-run scratch); equal-element order is unspecified,
/// exactly as `slice::sort_unstable_by`. The result is always a correct total
/// order and an exact permutation of the input.
pub fn gatling_sort_unstable_by<T, F>(v: &mut [T], compare: F)
where
    T: Send,
    F: Fn(&T, &T) -> Ordering + Sync,
{
    parallel_sort(v, compare, false);
}

/// Parallel **stable** sort for `T: Ord` — the drop-in for `slice::sort`.
pub fn gatling_sort<T: Ord + Send>(v: &mut [T]) {
    gatling_sort_by(v, |a, b| a.cmp(b));
}

/// Parallel **unstable** sort for `T: Ord` — the drop-in for
/// `slice::sort_unstable`.
pub fn gatling_sort_unstable<T: Ord + Send>(v: &mut [T]) {
    gatling_sort_unstable_by(v, |a, b| a.cmp(b));
}

mod by_pointer;
use by_pointer::parallel_sort;

#[cfg(test)]
mod tests {
    use super::*;

    /// Small enough for Miri: the parallel path (just past the threshold, so the runs and
    /// the merge rounds run) of both sorts, on values that own memory (every value moved
    /// once, none dropped twice), against std.
    #[test]
    fn miri_parallel_sort_small() {
        let n = PARALLEL_THRESHOLD + 37;
        let mut x = 0x9E37_79B9u64;
        let v: Vec<(u16, Box<u32>)> = (0..n)
            .map(|i| {
                x ^= x << 13;
                x ^= x >> 7;
                x ^= x << 17;
                ((x % 61) as u16, Box::new(i as u32))
            })
            .collect();
        let mut want = v.clone();
        want.sort_by_key(|e| e.0);
        let mut got = v.clone();
        gatling_sort_by(&mut got, |a, b| a.0.cmp(&b.0));
        assert_eq!(got, want, "stable");
        let mut got = v;
        gatling_sort_unstable_by(&mut got, |a, b| a.cmp(b));
        assert!(got.windows(2).all(|w| w[0] <= w[1]), "unstable sorted");
        assert_eq!(got.len(), n);
    }

    /// Deterministic xorshift64* — no `rand` dep needed for the input corpus.
    struct Xs(u64);
    impl Xs {
        fn new(seed: u64) -> Self {
            Xs(seed | 1)
        }
        fn next_u64(&mut self) -> u64 {
            let mut x = self.0;
            x ^= x >> 12;
            x ^= x << 25;
            x ^= x >> 27;
            self.0 = x;
            x.wrapping_mul(0x2545F4914F6CDD1D)
        }
    }

    fn shuffled_i64(n: usize, seed: u64) -> Vec<i64> {
        let mut r = Xs::new(seed);
        (0..n).map(|_| r.next_u64() as i64).collect()
    }

    /// Sizes that straddle the parallel threshold and the run layout on any core
    /// count, plus a few edge shapes, so the parallel path is always exercised.
    const SIZES: &[usize] = &[
        0,
        1,
        2,
        7,
        PARALLEL_THRESHOLD - 1,
        PARALLEL_THRESHOLD,
        PARALLEL_THRESHOLD + 1,
        50_000,
        300_000,
    ];

    #[test]
    fn stable_equals_std_sort_by_exactly() {
        for &n in SIZES {
            let v = shuffled_i64(n, 0xABCD ^ n as u64);
            let mut want = v.clone();
            want.sort_by(|a, b| a.cmp(b));
            let mut got = v.clone();
            gatling_sort_by(&mut got, |a, b| a.cmp(b));
            assert_eq!(got, want, "stable sort != std::sort_by at n={n}");
        }
    }

    #[test]
    fn unstable_is_sorted_permutation() {
        for &n in SIZES {
            let v = shuffled_i64(n, 0x1234 ^ n as u64);
            let mut want = v.clone();
            want.sort_unstable();
            let mut got = v.clone();
            gatling_sort_unstable_by(&mut got, |a, b| a.cmp(b));
            // Unstable: order among equals is unspecified, so assert the two real
            // invariants — sorted ascending, and an exact permutation of input.
            assert!(got.windows(2).all(|w| w[0] <= w[1]), "not sorted at n={n}");
            assert_eq!(got, want, "not a sorted permutation at n={n}");
        }
    }

    #[test]
    fn convenience_ord_wrappers_match_std() {
        let v = shuffled_i64(120_000, 0x9E37);
        let mut want_s = v.clone();
        want_s.sort();
        let mut got_s = v.clone();
        gatling_sort(&mut got_s);
        assert_eq!(got_s, want_s, "gatling_sort != slice::sort");

        let mut want_u = v.clone();
        want_u.sort_unstable();
        let mut got_u = v.clone();
        gatling_sort_unstable(&mut got_u);
        assert_eq!(
            got_u, want_u,
            "gatling_sort_unstable not a sorted permutation"
        );
    }

    /// **Stability, RED-when-broken:** keys with many duplicates carry their
    /// original index as a tiebreak the comparator IGNORES. A stable sort must
    /// leave equal-key elements in ascending original-index order — identical to
    /// `slice::sort_by`. A merge that took the RIGHT run on ties (or an unstable
    /// per-run sort leaking through) would reorder equals and trip this.
    #[test]
    fn stable_preserves_equal_element_order() {
        for &n in &[PARALLEL_THRESHOLD + 1, 50_000, 250_000] {
            let mut r = Xs::new(0x5A5A ^ n as u64);
            // Few distinct keys ⇒ long tie runs that MUST stay index-ordered.
            let data: Vec<(u32, u32)> = (0..n)
                .map(|i| ((r.next_u64() % 16) as u32, i as u32))
                .collect();

            let mut want = data.clone();
            want.sort_by(|a, b| a.0.cmp(&b.0));
            let mut got = data.clone();
            gatling_sort_by(&mut got, |a, b| a.0.cmp(&b.0));

            assert_eq!(got, want, "stable order diverged from std at n={n}");
            // Independent check: within each key group, original indices ascend.
            for w in got.windows(2) {
                if w[0].0 == w[1].0 {
                    assert!(
                        w[0].1 < w[1].1,
                        "equal keys reordered at n={n}: {:?} {:?}",
                        w[0],
                        w[1]
                    );
                }
            }
        }
    }

    #[test]
    fn edge_shapes_sorted_and_permuted() {
        let n = 40_000usize;
        let cases: Vec<Vec<i64>> = vec![
            Vec::new(),
            vec![42],
            (0..n as i64).collect(),                // already sorted
            (0..n as i64).rev().collect(),          // reverse
            vec![7; n],                             // all equal
            (0..n as i64).map(|i| i % 5).collect(), // few distinct
        ];
        for case in cases {
            for stable in [true, false] {
                let mut want = case.clone();
                want.sort();
                let mut got = case.clone();
                if stable {
                    gatling_sort_by(&mut got, |a, b| a.cmp(b));
                } else {
                    gatling_sort_unstable_by(&mut got, |a, b| a.cmp(b));
                }
                assert_eq!(
                    got,
                    want,
                    "edge case wrong (stable={stable}, len={})",
                    case.len()
                );
            }
        }
    }

    /// A struct with a non-trivial, multi-field comparator (descending by weight,
    /// then ascending by name) — proves the generic path matches std for a real
    /// composite ordering, not just integers.
    #[test]
    fn struct_with_custom_cmp_matches_std() {
        #[derive(Clone, PartialEq, Eq, Debug)]
        struct Item {
            weight: i32,
            name: String,
        }
        let mut r = Xs::new(0xC0FFEE);
        let v: Vec<Item> = (0..60_000)
            .map(|_| Item {
                weight: (r.next_u64() % 1000) as i32,
                name: format!("n{}", r.next_u64() % 10_000),
            })
            .collect();
        let cmp = |a: &Item, b: &Item| b.weight.cmp(&a.weight).then_with(|| a.name.cmp(&b.name));

        let mut want = v.clone();
        want.sort_by(cmp);
        let mut got = v.clone();
        gatling_sort_by(&mut got, cmp);
        assert_eq!(got, want, "struct custom-cmp stable sort != std");
    }

    /// Direct co-rank oracle: for random run-pairs, the co-rank at every rank `k`
    /// must equal the reference (a full stable merge counting A-origins), so the
    /// merge-path split is exact — the invariant the segmented merge relies on.
    #[test]
    fn co_rank_matches_reference_merge() {
        let mut r = Xs::new(0xDEAD);
        for _ in 0..200 {
            let la = (r.next_u64() % 40) as usize;
            let lb = (r.next_u64() % 40) as usize;
            let mut a: Vec<i32> = (0..la).map(|_| (r.next_u64() % 20) as i32).collect();
            let mut b: Vec<i32> = (0..lb).map(|_| (r.next_u64() % 20) as i32).collect();
            a.sort();
            b.sort();
            // Reference stable merge, recording which side each output came from.
            let mut from_a = Vec::with_capacity(la + lb);
            let (mut i, mut j) = (0usize, 0usize);
            while i < la && j < lb {
                if a[i] <= b[j] {
                    from_a.push(true);
                    i += 1;
                } else {
                    from_a.push(false);
                    j += 1;
                }
            }
            while i < la {
                from_a.push(true);
                i += 1;
            }
            while j < lb {
                from_a.push(false);
                j += 1;
            }
            let cmp = |x: &i32, y: &i32| x.cmp(y);
            for k in 0..=(la + lb) {
                let want_i = from_a[..k].iter().filter(|&&x| x).count();
                #[allow(unsafe_code)]
                // SAFETY: `a`/`b` hold `la`/`lb` values; co_rank reads only inside them.
                let got_i = unsafe { by_pointer::co_rank(k, la, lb, a.as_ptr(), b.as_ptr(), &cmp) };
                assert_eq!(got_i, want_i, "co_rank({k}) wrong for la={la} lb={lb}");
            }
        }
    }
}
