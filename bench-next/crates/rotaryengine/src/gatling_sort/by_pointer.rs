//! The parallel merge sort by **pointer moves** (today's form): the runs are sorted in
//! place, then merged pairwise between the slice and one scratch buffer by bitwise moves.
//! Its safe form (merging indexes, the order applied by swap cycles) was measured 6 to 17
//! times slower (p1, 2026-12-18), so this one stays, with a SAFETY note and a debug check at
//! every `unsafe`.
#![allow(
    unsafe_code,
    reason = "bitwise moves between the slice and scratch: SAFETY per site, checked by debug_assert"
)]

use std::cmp::Ordering;
use std::mem::MaybeUninit;

use super::{MIN_RUN, PARALLEL_THRESHOLD};
use crate::gatling_forkjoin::{default_workers, gatling_run};

/// A `Send + Sync + Copy` raw base pointer so a slice/scratch base can cross the
/// fork-join worker boundary. Soundness is argued at every use site: workers
/// only ever touch **disjoint** index ranges, so the pointer is never used to
/// alias across threads.
struct Bp<T>(*mut T);
impl<T> Clone for Bp<T> {
    fn clone(&self) -> Self {
        *self
    }
}
impl<T> Copy for Bp<T> {}
// SAFETY: workers address disjoint ranges only (per-run sort → disjoint runs;
// merge → disjoint output segments + disjoint input sub-ranges), so the base is
// never used to form aliasing references or writes across threads.
unsafe impl<T: Send> Send for Bp<T> {}
unsafe impl<T: Send> Sync for Bp<T> {}

/// A contiguous sorted run `[start, start+len)` inside the current source buffer.
#[derive(Clone, Copy)]
struct Run {
    start: usize,
    len: usize,
}

/// One unit of merge-round work handed to the fork-join pool. Every task writes
/// a **disjoint** span of the destination buffer, so the round is contention-free.
#[derive(Clone, Copy)]
enum Task {
    /// Merge output ranks `[k_lo, k_hi)` of the pair (run A, run B) — the
    /// co-ranks that bound the two input sub-ranges are found per-task by a
    /// merge-path binary search, so the task struct stays tiny.
    Merge {
        a_start: usize,
        a_len: usize,
        b_start: usize,
        b_len: usize,
        out_start: usize,
        k_lo: usize,
        k_hi: usize,
    },
    /// Copy `[start, start+len)` verbatim from src to dst — the odd, unpaired run
    /// of a round (nothing to merge it with), split for parallelism. Only arises
    /// for a non-power-of-two run count (e.g. a run cap hit near the threshold).
    Copy { start: usize, len: usize },
}

/// Bomb guard: if a comparator panics *inside the bitwise-move merge*, the two
/// buffers are mid-transfer and unwinding could double-drop, so we abort instead.
/// Disarmed (`std::mem::forget`) the instant the sort commits its result to `v`.
struct AbortOnPanic;
impl Drop for AbortOnPanic {
    fn drop(&mut self) {
        // Reached only while unwinding through the merge region (the normal path
        // forgets the guard). A partially-moved buffer pair is unsafe to unwind.
        eprintln!(
            "gatling_sort: comparator panicked during parallel merge — aborting to avoid unsafe partial-move state"
        );
        std::process::abort();
    }
}

pub(super) fn parallel_sort<T, F>(v: &mut [T], compare: F, stable: bool)
where
    T: Send,
    F: Fn(&T, &T) -> Ordering + Sync,
{
    let n = v.len();
    let workers = default_workers();

    // ── Serial floor ────────────────────────────────────────────────────────
    if n < PARALLEL_THRESHOLD || workers <= 1 {
        if stable {
            v.sort_by(|a, b| compare(a, b));
        } else {
            v.sort_unstable_by(|a, b| compare(a, b));
        }
        return;
    }

    // ── Run layout ──────────────────────────────────────────────────────────
    // A power-of-two run count ≥ workers: ≥1 run/worker gives the per-run sort
    // some self-dispatch stealing headroom, and a power of two makes the merge
    // tree exactly `log2(runs)` rounds with NO odd leftover-copy and an EVEN
    // round count (data lands back in `v` — no final copy-back bandwidth pass).
    // Cap = largest power of two ≤ n/MIN_RUN (floor, so every run stays ≥ MIN_RUN).
    let cap = {
        let m = n / MIN_RUN;
        if m < 2 {
            2
        } else {
            1usize << (usize::BITS - 1 - m.leading_zeros())
        }
    };
    let runs_n = workers.next_power_of_two().min(cap).max(2);
    let base = n / runs_n;
    let rem = n % runs_n;
    let mut runs: Vec<Run> = Vec::with_capacity(runs_n);
    {
        let mut start = 0;
        for r in 0..runs_n {
            let len = base + if r < rem { 1 } else { 0 };
            runs.push(Run { start, len });
            start += len;
        }
        debug_assert_eq!(start, n);
    }

    // ── Phase 1: sort each run in place, in parallel ─────────────────────────
    // In-place ⇒ `v` stays fully valid even if `compare` unwinds here (std's
    // per-run sort is itself panic-safe), so this phase needs no bomb guard.
    {
        let vbase = Bp(v.as_mut_ptr());
        let cmp = &compare;
        let runs_ref = &runs;
        // `move` so the whole `Bp` (Send+Sync) is captured; then `let vbase =
        // &vbase;` forces whole-struct capture (edition-2024 disjoint capture
        // would otherwise grab the raw `*mut T` field, which is !Sync).
        gatling_run(runs_ref.len(), workers, move |r| {
            let vbase = &vbase;
            let run = runs_ref[r];
            debug_assert!(run.start + run.len <= n, "run {r} inside the slice");
            // SAFETY: runs are disjoint contiguous ranges of `v` (laid end to end from
            // 0 to n above); run `r` is claimed by exactly one worker, so this &mut
            // slice never aliases, and `start + len <= n` (checked in debug).
            let slice = unsafe { std::slice::from_raw_parts_mut(vbase.0.add(run.start), run.len) };
            if stable {
                slice.sort_by(|a, b| cmp(a, b));
            } else {
                slice.sort_unstable_by(|a, b| cmp(a, b));
            }
        });
    }

    if runs.len() == 1 {
        return; // whole slice was one run (n just over the floor on few cores).
    }

    // ── Phase 2: parallel merge rounds (merge-path segmented, ping-ponged) ────
    // Scratch is `MaybeUninit<T>` so it NEVER auto-drops a `T`: the bitwise
    // moves leave stale bit-duplicates behind, and only `v` (the live buffer at
    // the end) must own — and drop — each `T` exactly once.
    let mut scratch: Vec<MaybeUninit<T>> = Vec::with_capacity(n);
    scratch.resize_with(n, MaybeUninit::uninit);

    // Target ≈ 8 segments/worker in the biggest (final, one-pair) round so the
    // merge saturates every core instead of running one big merge serially.
    let seg_len = (n / (workers * 8)).max(4096);

    let mut src = Bp(v.as_mut_ptr());
    let mut dst = Bp(scratch.as_mut_ptr() as *mut T);

    // From here the merge moves `T`s bitwise between `v` and `scratch`; a
    // comparator panic mid-move is converted to an abort (see `AbortOnPanic`).
    let bomb = AbortOnPanic;

    while runs.len() > 1 {
        let mut next_runs: Vec<Run> = Vec::with_capacity(runs.len().div_ceil(2));
        let mut tasks: Vec<Task> = Vec::new();

        let mut r = 0;
        while r < runs.len() {
            if r + 1 < runs.len() {
                let a = runs[r];
                let b = runs[r + 1];
                debug_assert_eq!(a.start + a.len, b.start, "runs must be contiguous");
                let m = a.len + b.len;
                let out_start = a.start;
                next_runs.push(Run {
                    start: out_start,
                    len: m,
                });
                let nseg = m.div_ceil(seg_len).max(1);
                for s in 0..nseg {
                    let k_lo = s * m / nseg;
                    let k_hi = (s + 1) * m / nseg;
                    if k_lo == k_hi {
                        continue;
                    }
                    tasks.push(Task::Merge {
                        a_start: a.start,
                        a_len: a.len,
                        b_start: b.start,
                        b_len: b.len,
                        out_start,
                        k_lo,
                        k_hi,
                    });
                }
                r += 2;
            } else {
                // Odd run out: copy it through unchanged (same offset in dst).
                let s_run = runs[r];
                next_runs.push(s_run);
                let nseg = s_run.len.div_ceil(seg_len).max(1);
                for s in 0..nseg {
                    let c_lo = s * s_run.len / nseg;
                    let c_hi = (s + 1) * s_run.len / nseg;
                    if c_lo == c_hi {
                        continue;
                    }
                    tasks.push(Task::Copy {
                        start: s_run.start + c_lo,
                        len: c_hi - c_lo,
                    });
                }
                r += 1;
            }
        }

        {
            let cmp = &compare;
            let tasks_ref = &tasks;
            let src = src;
            let dst = dst;
            // `move` + `let (src, dst) = (&src, &dst);` ⇒ whole-`Bp` capture.
            gatling_run(tasks_ref.len(), workers, move |t| {
                let (src, dst) = (&src, &dst);
                // SAFETY: each task writes a disjoint dst span and reads disjoint
                // src sub-ranges (co-rank tiles the two input runs across the
                // round's segments), so no two workers touch the same slot.
                unsafe { run_task(&tasks_ref[t], *src, *dst, n, cmp) };
            });
        }

        // The freshly-written buffer becomes next round's source.
        std::mem::swap(&mut src, &mut dst);
        runs = next_runs;
    }

    // Result lives in `src`. With a power-of-two run count that is `v` (even
    // round count); the copy-back branch only fires for a non-power-of-two run
    // count (run cap near the threshold) that lands an odd round in scratch.
    if src.0 != v.as_mut_ptr() {
        // SAFETY: `src` holds `n` initialized `T`s (the completed merge); `v` is
        // wholly moved-from (uninit). A disjoint parallel copy moves each `T`
        // once into its final home; scratch keeps the stale bit-copies but,
        // being `MaybeUninit`, never drops them.
        let vbase = Bp(v.as_mut_ptr());
        let srcb = src;
        let cparts = workers.max(1);
        let cbase = n / cparts;
        let crem = n % cparts;
        gatling_run(cparts, workers, move |p| {
            let (vbase, srcb) = (&vbase, &srcb);
            let start = p * cbase + p.min(crem);
            let len = cbase + if p < crem { 1 } else { 0 };
            if len == 0 {
                return;
            }
            debug_assert!(start + len <= n, "copy-back part {p} inside the slice");
            // SAFETY: the parts tile 0..n without overlap; `src` (scratch) holds the n
            // merged values, `v` is wholly moved-from; each part is copied by one worker.
            unsafe { std::ptr::copy_nonoverlapping(srcb.0.add(start), vbase.0.add(start), len) };
        });
    }

    // Committed: `v` owns every `T` exactly once. Disarm the abort bomb and drop
    // the scratch allocation (MaybeUninit ⇒ no `T` is dropped from it).
    std::mem::forget(bomb);
    drop(scratch);

    // Introspection marker: a parallel sort completed across `workers`.
    #[cfg(feature = "testmatrix")]
    crate::functional_status(
        "gatling_sort",
        if stable {
            "gatling_sort_by"
        } else {
            "gatling_sort_unstable_by"
        },
        true,
        &format!("n={n} runs={runs_n} workers={workers} completed"),
    );
}

/// Execute one merge/copy task, moving elements bitwise from `src` to `dst`.
///
/// SAFETY: `task`'s dst span and src sub-ranges are disjoint from every sibling
/// task's (guaranteed by the round's segment tiling), all indices are in-bounds
/// and initialized in `src`, and each source element is moved exactly once
/// across the whole round — so `dst` ends fully initialized and `src` fully
/// consumed with no aliasing and no double-move.
unsafe fn run_task<T, F>(task: &Task, src: Bp<T>, dst: Bp<T>, n: usize, cmp: &F)
where
    F: Fn(&T, &T) -> Ordering,
{
    match *task {
        // SAFETY (both arms): the round's tasks tile the destination without overlap and
        // read disjoint source ranges, all inside the `n` values of both buffers (checked
        // in debug below); every source value is moved once per round.
        Task::Copy { start, len } => unsafe {
            debug_assert!(start + len <= n, "a copy task inside both buffers");
            std::ptr::copy_nonoverlapping(src.0.add(start), dst.0.add(start), len);
        },
        Task::Merge {
            a_start,
            a_len,
            b_start,
            b_len,
            out_start,
            k_lo,
            k_hi,
            // SAFETY: as above (the arms' shared note): disjoint, in bounds, moved once.
        } => unsafe {
            debug_assert!(
                a_start + a_len == b_start && b_start + b_len <= n,
                "the pair's runs are contiguous and inside the buffers"
            );
            debug_assert!(
                k_lo <= k_hi && k_hi <= a_len + b_len && out_start + k_hi <= n,
                "the task's output ranks are inside the pair and the buffer"
            );
            let a = src.0.add(a_start) as *const T;
            let b = src.0.add(b_start) as *const T;
            let d = dst.0;

            let i_lo = co_rank(k_lo, a_len, b_len, a, b, cmp);
            let i_hi = co_rank(k_hi, a_len, b_len, a, b, cmp);
            let j_lo = k_lo - i_lo;
            let j_hi = k_hi - i_hi;
            debug_assert!(i_lo <= i_hi && j_lo <= j_hi, "co-rank must be monotone");

            let (mut ia, mut jb) = (i_lo, j_lo);
            let mut o = out_start + k_lo;
            while ia < i_hi && jb < j_hi {
                // `!= Greater` ⇒ take A on ties: A is the left (earlier-origin)
                // run, so equal elements keep input order ⇒ stable.
                if cmp(&*a.add(ia), &*b.add(jb)) != Ordering::Greater {
                    std::ptr::copy_nonoverlapping(a.add(ia), d.add(o), 1);
                    ia += 1;
                } else {
                    std::ptr::copy_nonoverlapping(b.add(jb), d.add(o), 1);
                    jb += 1;
                }
                o += 1;
            }
            if ia < i_hi {
                let c = i_hi - ia;
                std::ptr::copy_nonoverlapping(a.add(ia), d.add(o), c);
                o += c;
            }
            if jb < j_hi {
                let c = j_hi - jb;
                std::ptr::copy_nonoverlapping(b.add(jb), d.add(o), c);
                o += c;
            }
            debug_assert_eq!(o, out_start + k_hi);
        },
    }
}

/// Merge-path **co-rank**: for merged rank `k`, return `i` = how many of the
/// first `k` merged elements come from run A (so `k - i` come from B), under the
/// stable merge rule (A wins ties). Runs A/B are the sorted `*const T` ranges of
/// length `la`/`lb`.
///
/// A valid split takes A[..i] and B[..k-i] as exactly the `k` smallest, ties
/// broken toward A. `i` is the LARGEST value in `[k-lb, min(k,la)]` for which the
/// last A taken is not ordered after the next B (`A[i-1] <= B[k-i]`); that value
/// is the unique stable co-rank. A monotone binary search finds it in O(log).
///
/// SAFETY: `a`/`b` point to `la`/`lb` initialized `T`s; only in-bounds indices
/// are read (`mid-1 < la`, `k-mid < lb`), and only for comparison (no move).
#[inline]
pub(super) unsafe fn co_rank<T, F>(
    k: usize,
    la: usize,
    lb: usize,
    a: *const T,
    b: *const T,
    cmp: &F,
) -> usize
where
    F: Fn(&T, &T) -> Ordering,
{
    let mut lo = k.saturating_sub(lb); // smallest i keeping j = k-i ≤ lb
    let mut hi = k.min(la); // largest i (≤ available A and ≤ k)
    while lo < hi {
        // Upper mid so `lo` can advance to `mid`; `mid ≥ 1` since `hi > lo ≥ 0`.
        let mid = lo + (hi - lo).div_ceil(2);
        let j = k - mid;
        // C1: taking `mid` from A is still ordered — the last A, A[mid-1], is not
        // greater than the next B, B[j] (or all of B is already consumed).
        debug_assert!(
            mid >= 1 && mid <= la && j <= lb,
            "co-rank reads inside the runs"
        );
        // SAFETY: `1 <= mid <= la` and `j < lb` when read (the search keeps
        // `k - lb <= lo < mid <= hi <= min(k, la)`), so both reads are inside the runs;
        // they are only compared, never moved.
        let c1 = j == lb || unsafe { cmp(&*a.add(mid - 1), &*b.add(j)) } != Ordering::Greater;
        if c1 {
            lo = mid;
        } else {
            hi = mid - 1;
        }
    }
    lo
}
