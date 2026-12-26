//! Gatling mask walk: every node of a static graph holds a mask (one `u64`,
//! or `W` words for more than 64 entries), and a seed's mask flows along every
//! edge until nothing grows: the reach of each seed, all seeds at once.
//!
//! The graph is CSR ([`Csr`]): node `u`'s out-neighbours are
//! `targets[offsets[u]..offsets[u + 1]]`. A seed is `(node, mask)`. The result
//! is the least column that holds the masks given, the seeds, and, for every
//! edge `u -> v`, every bit of `u`'s mask in `v`'s.
//!
//! The walk goes by levels, like [`crate::gatling_bfs`]:
//!
//! - The frontier is the nodes whose mask grew at the last level, each with
//!   the bits that grew (its delta). The seeds are the first frontier.
//! - Expansion, in parallel: the frontier's out-edges are cut into chunks of
//!   about the same number of edges (a hub's list is split too), and the
//!   workers of a [`crate::gatling_map::Pool`], made at the walk's first pool
//!   level and parked between levels, claim the chunks one by one and turn
//!   each into `(neighbour, bits)` pairs: the delta's bits the neighbour does
//!   not hold yet.
//! - The merge, in the same pass on a pool level: each worker ORs its bits
//!   into the mask column with one atomic `fetch_or` per word and keeps the
//!   bits that were new, with their node. At the level barrier the calling
//!   thread joins those lists, chunk after chunk, into the next frontier
//!   (a node grown by two workers once, its deltas ORed). It touches only the
//!   nodes that grew, not every pair. A level on the calling thread merges as
//!   it goes, in frontier order.
//! - It ends when nothing grows.
//!
//! A level of fewer than [`MaskWalk::small_level`] frontier nodes (default
//! [`SMALL_LEVEL`]) and fewer than [`SMALL_LEVEL_EDGES`] out-edges per such
//! node is expanded on the calling thread, with no pool call.
//!
//! Given the transpose ([`gatling_mask_walk_pull`],
//! [`gatling_mask_walk_words_pull`]) a wide level pulls instead, as a
//! direction-optimizing BFS does: each node that lacks some of the bits the
//! level carries ORs in the deltas of its in-neighbours on the frontier (a
//! bitset and a delta column by node), and stops as soon as it lacks none.
//! Each node is one chunk's, so the pull needs no atomic read-modify-write.
//! In such a walk every pool level, push or pull, leaves the next frontier in
//! that dense form (the push ORs the new bits into it as it goes, the chunk
//! that sets a node's bit counts the node and its out-edges), so no level
//! walks a wide frontier on the calling thread; a frontier that goes back to
//! pushing on the calling thread is gathered into a list again.
//! The rule is Beamer's, as kleene's BFS has it: pull when the frontier's
//! out-edges exceed the edges not explored yet over [`PULL_ALPHA`], push
//! again when the frontier holds fewer than the nodes over [`PULL_BETA`] or
//! a push would look at fewer edges than the last pull did.
//!
//! The frontier, its deltas, the pair buffers and the chunk cuts are kept and
//! reused from level to level: nothing is allocated per node or per edge once
//! the buffers have grown to the walk's widest level.
//!
//! The result does not depend on the worker count: the masks are the same
//! bytes for any `workers`, and equal to a plain one-thread fixpoint.
//!
//! Bits a node holds before the walk count as already walked: only the seeds'
//! bits that are new at a seed flow. On a column that is the result of an
//! earlier walk this gives the walk of all seeds, old and new.
//!
//! With [`gatling_mask_walk_sets`] each edge passes only the bits of its set
//! ([`EdgeSets`]: a set id per target slot, `W` words per set): along edge
//! `u -> v`, `v` gets `u`'s bits that are in the edge's set. This is the form
//! of a reach whose pairs each carry an entry set (P3's pairs and their
//! `eset_word`).
//!
//! [`Csr::new`], [`EdgeSets::new`] and the walk panic on data that does not
//! hold their shape (an offset that falls, a target, set or seed past its
//! table): a caller hands them columns it has checked, never raw ones.
#![deny(unsafe_code)]

use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};

use crate::gatling_forkjoin::default_workers;
use crate::gatling_map::Pool;

/// Levels of fewer frontier nodes than this are expanded on the calling
/// thread.
pub const SMALL_LEVEL: usize = 1000;

/// A walk with the transpose pulls when the frontier's out-edges exceed the
/// edges not explored yet divided by this (Beamer's alpha).
pub const PULL_ALPHA: u64 = 14;

/// A pulling walk pushes again when the frontier holds fewer than the nodes
/// divided by this (Beamer's beta).
pub const PULL_BETA: u64 = 24;

/// A level under [`MaskWalk::small_level`] nodes stays on the calling thread
/// only when it also has fewer out-edges than this many per small-level
/// node: a few hubs go to the pool.
pub const SMALL_LEVEL_EDGES: u64 = 16;

/// A static graph in CSR form: node `u`'s out-neighbours are
/// `targets[offsets[u]..offsets[u + 1]]`.
#[derive(Debug, Clone, Copy)]
pub struct Csr<'a> {
    offsets: &'a [u64],
    targets: &'a [u32],
}

impl<'a> Csr<'a> {
    /// `offsets` is one longer than the nodes, starts at 0, never falls and
    /// ends at `targets.len()`; every target is a node.
    ///
    /// # Panics
    /// When `offsets` is empty, does not start at 0 or does not end at
    /// `targets.len()`, or there are `u32::MAX` nodes or more. A falling
    /// offset or a target past the nodes panics in the walk.
    pub fn new(offsets: &'a [u64], targets: &'a [u32]) -> Self {
        assert!(
            offsets.first() == Some(&0),
            "offsets start at 0, one more than the nodes"
        );
        assert_eq!(
            *offsets.last().expect("not empty") as usize,
            targets.len(),
            "offsets end at the number of targets"
        );
        assert!(
            offsets.len() - 1 < u32::MAX as usize,
            "fewer than u32::MAX nodes"
        );
        Self { offsets, targets }
    }

    /// The nodes.
    pub fn nodes(&self) -> usize {
        self.offsets.len() - 1
    }

    /// Node `u`'s first edge and its out-degree.
    #[inline]
    fn edges(&self, u: u32) -> (u64, u64) {
        let (a, b) = (self.offsets[u as usize], self.offsets[u as usize + 1]);
        (a, b - a)
    }
}

/// How a walk runs.
#[derive(Debug, Clone, Copy)]
pub struct MaskWalk {
    /// Pool width for the expansion; `0` is one per core.
    pub workers: usize,
    /// A level of fewer frontier nodes, and fewer out-edges than
    /// [`SMALL_LEVEL_EDGES`] times this, is expanded on the calling thread.
    pub small_level: usize,
}

impl Default for MaskWalk {
    fn default() -> Self {
        Self {
            workers: 0,
            small_level: SMALL_LEVEL,
        }
    }
}

/// What a walk did.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct WalkStats {
    /// Frontiers expanded (a frontier with no out-edge ends the walk and is
    /// not counted).
    pub levels: usize,
    /// Of them, given to the pool (a level of one chunk runs on the calling
    /// thread there).
    pub pool_levels: usize,
    /// `(neighbour, bits)` pairs the expansion gave the merge. On a pool
    /// level the merge happens in the expansion: these are the ORs that added
    /// bits, and their count depends on which worker's OR lands first.
    pub pairs: u64,
    /// Merges that added a bit to a node's mask, the seeds' included (on a
    /// pool level timing-dependent like `pairs`).
    pub grown: u64,
    /// Levels that pulled (walks with the transpose only). A pull level is
    /// also counted in `pool_levels` when it ran across the pool.
    pub pull_levels: usize,
}

/// The walk over a `u64` mask per node: `masks[v]` is node `v`'s.
///
/// # Panics
/// When `masks` is not one word per node, or a seed is not a node.
pub fn gatling_mask_walk(
    g: Csr<'_>,
    masks: &mut [u64],
    seeds: &[(u32, u64)],
    opts: MaskWalk,
) -> WalkStats {
    assert_eq!(masks.len(), g.nodes(), "one mask per node");
    let mut w = Walk::<1>::new(g, 1, opts);
    for &(s, m) in seeds {
        w.seed(masks, s, &[m]);
    }
    w.run(masks, &All)
}

/// The walk over `words` words per node: node `v`'s mask is
/// `masks[v * words..(v + 1) * words]`, and each seed gives `words` words.
///
/// # Panics
/// When `words` is 0, `masks` is not `words` words per node, a seed is not a
/// node or does not give `words` words.
pub fn gatling_mask_walk_words(
    g: Csr<'_>,
    words: usize,
    masks: &mut [u64],
    seeds: &[(u32, &[u64])],
    opts: MaskWalk,
) -> WalkStats {
    assert!(words > 0, "at least one word per node");
    assert_eq!(masks.len(), g.nodes() * words, "{words} words per node");
    if words == 1 {
        let mut w = Walk::<1>::new(g, 1, opts);
        for &(s, m) in seeds {
            assert_eq!(m.len(), 1, "seed {s}: one word");
            w.seed(masks, s, m);
        }
        return w.run(masks, &All);
    }
    let mut w = Walk::<0>::new(g, words, opts);
    for &(s, m) in seeds {
        assert_eq!(m.len(), words, "seed {s}: {words} words");
        w.seed(masks, s, m);
    }
    w.run(masks, &All)
}

/// [`gatling_mask_walk`] that may pull: `gt` is `g`'s transpose (an edge
/// `v -> u` for each edge `u -> v` of `g`). A wide level is walked from the
/// other side: each node whose mask can still grow ORs in the deltas of its
/// in-neighbours on the frontier, and stops as soon as it holds every bit
/// the level carries. The walk pulls when the frontier's out-edges outweigh
/// the edges not explored yet ([`PULL_ALPHA`]) and pushes again when the
/// frontier shrinks ([`PULL_BETA`]). The masks are the same bytes as
/// [`gatling_mask_walk`]'s.
///
/// # Panics
/// As [`gatling_mask_walk`], and when `gt` has another node or edge count. A
/// `gt` that is not `g`'s transpose gives wrong masks: the caller builds it.
pub fn gatling_mask_walk_pull(
    g: Csr<'_>,
    gt: Csr<'_>,
    masks: &mut [u64],
    seeds: &[(u32, u64)],
    opts: MaskWalk,
) -> WalkStats {
    assert_eq!(masks.len(), g.nodes(), "one mask per node");
    let mut w = Walk::<1>::new(g, 1, opts).with_transpose(gt);
    for &(s, m) in seeds {
        w.seed(masks, s, &[m]);
    }
    w.run(masks, &All)
}

/// [`gatling_mask_walk_words`] that may pull, as [`gatling_mask_walk_pull`].
///
/// # Panics
/// As [`gatling_mask_walk_words`] and [`gatling_mask_walk_pull`].
pub fn gatling_mask_walk_words_pull(
    g: Csr<'_>,
    gt: Csr<'_>,
    words: usize,
    masks: &mut [u64],
    seeds: &[(u32, &[u64])],
    opts: MaskWalk,
) -> WalkStats {
    assert!(words > 0, "at least one word per node");
    assert_eq!(masks.len(), g.nodes() * words, "{words} words per node");
    if words == 1 {
        let mut w = Walk::<1>::new(g, 1, opts).with_transpose(gt);
        for &(s, m) in seeds {
            assert_eq!(m.len(), 1, "seed {s}: one word");
            w.seed(masks, s, m);
        }
        return w.run(masks, &All);
    }
    let mut w = Walk::<0>::new(g, words, opts).with_transpose(gt);
    for &(s, m) in seeds {
        assert_eq!(m.len(), words, "seed {s}: {words} words");
        w.seed(masks, s, m);
    }
    w.run(masks, &All)
}

/// What each edge lets through, for [`gatling_mask_walk_sets`]: the edge at
/// target slot `j` (its place in the [`Csr`]'s targets) passes the bits of
/// set `edge_set[j]`, `set_words[edge_set[j] * words..][..words]`.
#[derive(Debug, Clone, Copy)]
pub struct EdgeSets<'a> {
    edge_set: &'a [u32],
    set_words: &'a [u64],
    words: usize,
}

impl<'a> EdgeSets<'a> {
    /// One set id per target slot of the graph, and `words` words per set,
    /// set after set.
    ///
    /// # Panics
    /// When `words` is 0 or `set_words` is not whole sets. A set id past the
    /// sets panics in the walk.
    pub fn new(edge_set: &'a [u32], set_words: &'a [u64], words: usize) -> Self {
        assert!(words > 0, "at least one word per set");
        assert_eq!(set_words.len() % words, 0, "{words} words per set");
        Self {
            edge_set,
            set_words,
            words,
        }
    }
}

/// The walk where each edge passes only the bits of its set: along edge `j`
/// (`u -> v`), `v` gets `u`'s bits that are in set `edge_set[j]`. Masks and
/// seeds are `words` words per node, as in [`gatling_mask_walk_words`];
/// `sets` has the same `words`.
///
/// # Panics
/// As [`gatling_mask_walk_words`], and when `sets` does not give one set per
/// target slot or has another `words`.
pub fn gatling_mask_walk_sets(
    g: Csr<'_>,
    sets: EdgeSets<'_>,
    masks: &mut [u64],
    seeds: &[(u32, &[u64])],
    opts: MaskWalk,
) -> WalkStats {
    let words = sets.words;
    assert_eq!(masks.len(), g.nodes() * words, "{words} words per node");
    assert_eq!(
        sets.edge_set.len(),
        g.targets.len(),
        "one set per target slot"
    );
    if words == 1 {
        let mut w = Walk::<1>::new(g, 1, opts);
        for &(s, m) in seeds {
            assert_eq!(m.len(), 1, "seed {s}: one word");
            w.seed(masks, s, m);
        }
        return w.run(masks, &sets);
    }
    let mut w = Walk::<0>::new(g, words, opts);
    for &(s, m) in seeds {
        assert_eq!(m.len(), words, "seed {s}: {words} words");
        w.seed(masks, s, m);
    }
    w.run(masks, &sets)
}

/// The bits first found at each level of a walk: entry `d` counts the
/// (node, bit) pairs a node got at level `d`, level 0 being the seeds' bits that
/// were new at the seeds. For each bit that is the histogram of the distances
/// (fewest edges that pass it) from its seeds, so it is exact and the same for
/// any worker count, push or pull. `per_level` is cleared first; a level that
/// adds no bit ends the walk and is not listed.
fn counted<const K: usize, P: Pass>(
    mut w: Walk<'_, K>,
    masks: &mut [u64],
    pass: &P,
    per_level: &mut Vec<u64>,
) -> WalkStats {
    per_level.clear();
    w.per_level = Some(std::mem::take(per_level));
    let stats = w.run(masks, pass);
    *per_level = w.per_level.take().unwrap_or_default();
    stats
}

/// [`gatling_mask_walk_words`] that also gives the bits first found at each
/// level (see [`gatling_mask_walk_sets_levels`] for what an entry counts).
///
/// # Panics
/// As [`gatling_mask_walk_words`].
pub fn gatling_mask_walk_words_levels(
    g: Csr<'_>,
    words: usize,
    masks: &mut [u64],
    seeds: &[(u32, &[u64])],
    opts: MaskWalk,
    per_level: &mut Vec<u64>,
) -> WalkStats {
    assert!(words > 0, "at least one word per node");
    assert_eq!(masks.len(), g.nodes() * words, "{words} words per node");
    if words == 1 {
        let mut w = Walk::<1>::new(g, 1, opts);
        for &(s, m) in seeds {
            assert_eq!(m.len(), 1, "seed {s}: one word");
            w.seed(masks, s, m);
        }
        return counted(w, masks, &All, per_level);
    }
    let mut w = Walk::<0>::new(g, words, opts);
    for &(s, m) in seeds {
        assert_eq!(m.len(), words, "seed {s}: {words} words");
        w.seed(masks, s, m);
    }
    counted(w, masks, &All, per_level)
}

/// [`gatling_mask_walk_words_pull`] that also gives the bits first found at
/// each level (see [`gatling_mask_walk_sets_levels`]).
///
/// # Panics
/// As [`gatling_mask_walk_words_pull`].
pub fn gatling_mask_walk_words_pull_levels(
    g: Csr<'_>,
    gt: Csr<'_>,
    words: usize,
    masks: &mut [u64],
    seeds: &[(u32, &[u64])],
    opts: MaskWalk,
    per_level: &mut Vec<u64>,
) -> WalkStats {
    assert!(words > 0, "at least one word per node");
    assert_eq!(masks.len(), g.nodes() * words, "{words} words per node");
    if words == 1 {
        let mut w = Walk::<1>::new(g, 1, opts).with_transpose(gt);
        for &(s, m) in seeds {
            assert_eq!(m.len(), 1, "seed {s}: one word");
            w.seed(masks, s, m);
        }
        return counted(w, masks, &All, per_level);
    }
    let mut w = Walk::<0>::new(g, words, opts).with_transpose(gt);
    for &(s, m) in seeds {
        assert_eq!(m.len(), words, "seed {s}: {words} words");
        w.seed(masks, s, m);
    }
    counted(w, masks, &All, per_level)
}

/// [`gatling_mask_walk_sets`] that also gives the bits first found at each
/// level: `per_level[d]` counts the (node, bit) pairs a node got at level `d`
/// (level 0: the seeds' bits new at the seeds), so for each bit the histogram
/// of its distances from its seeds along the edges that pass it. Exact, and the
/// same for any worker count. `per_level` is cleared first.
///
/// # Panics
/// As [`gatling_mask_walk_sets`].
pub fn gatling_mask_walk_sets_levels(
    g: Csr<'_>,
    sets: EdgeSets<'_>,
    masks: &mut [u64],
    seeds: &[(u32, &[u64])],
    opts: MaskWalk,
    per_level: &mut Vec<u64>,
) -> WalkStats {
    let words = sets.words;
    assert_eq!(masks.len(), g.nodes() * words, "{words} words per node");
    assert_eq!(
        sets.edge_set.len(),
        g.targets.len(),
        "one set per target slot"
    );
    if words == 1 {
        let mut w = Walk::<1>::new(g, 1, opts);
        for &(s, m) in seeds {
            assert_eq!(m.len(), 1, "seed {s}: one word");
            w.seed(masks, s, m);
        }
        return counted(w, masks, &sets, per_level);
    }
    let mut w = Walk::<0>::new(g, words, opts);
    for &(s, m) in seeds {
        assert_eq!(m.len(), words, "seed {s}: {words} words");
        w.seed(masks, s, m);
    }
    counted(w, masks, &sets, per_level)
}

/// A graph's strongly connected components, made once ([`Condensed::new`]),
/// for the walk without sets that visits each node once
/// ([`Condensed::walk`]): a component's nodes end with the same mask, so the
/// components are walked one by one, sources first, each passing its mask
/// along its out-edges to the components after it. One thread; no levels.
///
/// It does not hold for [`gatling_mask_walk_sets`]: when an edge passes only
/// some bits, a cycle does not make its nodes' masks equal.
#[derive(Debug, Clone)]
pub struct Condensed<'a> {
    /// The graph it was made of, and walks.
    g: Csr<'a>,
    /// Each node's component. A component's id is below that of every
    /// component with an edge into it.
    comp: Vec<u32>,
    /// Component `c`'s nodes are `members[first[c]..first[c + 1]]`.
    first: Vec<u32>,
    members: Vec<u32>,
}

impl<'a> Condensed<'a> {
    /// The components of `g` (Tarjan's, without recursion: a chain of any
    /// depth takes no stack). It holds `g`, the graph its walks walk.
    pub fn new(g: Csr<'a>) -> Self {
        let n = g.nodes();
        let mut index = vec![NONE; n];
        let mut low = vec![0u32; n];
        let mut comp = vec![NONE; n];
        let mut first = vec![0u32];
        let mut members = Vec::with_capacity(n);
        // the nodes seen and not yet in a component, and the walk's path:
        // each node with its next edge
        let mut stack: Vec<u32> = Vec::new();
        let mut path: Vec<(u32, u64)> = Vec::new();
        let mut next = 0u32;
        for root in 0..n as u32 {
            if index[root as usize] != NONE {
                continue;
            }
            index[root as usize] = next;
            low[root as usize] = next;
            next += 1;
            stack.push(root);
            path.push((root, g.edges(root).0));
            while let Some(&(u, e)) = path.last() {
                if e < g.offsets[u as usize + 1] {
                    path.last_mut().expect("on the path").1 = e + 1;
                    let v = g.targets[e as usize];
                    if index[v as usize] == NONE {
                        index[v as usize] = next;
                        low[v as usize] = next;
                        next += 1;
                        stack.push(v);
                        path.push((v, g.edges(v).0));
                    } else if comp[v as usize] == NONE {
                        // on the stack: in the component being built
                        low[u as usize] = low[u as usize].min(index[v as usize]);
                    }
                    continue;
                }
                path.pop();
                if let Some(&(p, _)) = path.last() {
                    low[p as usize] = low[p as usize].min(low[u as usize]);
                }
                if low[u as usize] == index[u as usize] {
                    let c = first.len() as u32 - 1;
                    loop {
                        let w = stack.pop().expect("u is on the stack");
                        comp[w as usize] = c;
                        members.push(w);
                        if w == u {
                            break;
                        }
                    }
                    first.push(members.len() as u32);
                }
            }
        }
        Self {
            g,
            comp,
            first,
            members,
        }
    }

    /// The components.
    pub fn components(&self) -> usize {
        self.first.len() - 1
    }

    /// Node `v`'s component.
    pub fn component(&self, v: u32) -> u32 {
        self.comp[v as usize]
    }

    /// The walk without sets over the graph it was made of, `words` words
    /// per node, as [`gatling_mask_walk_words`] gives it on a column
    /// that is zero or an earlier walk's result. Every bit of the column
    /// flows, not only the seeds' new ones: on any other column it gives the
    /// least fixpoint over the column and the seeds.
    ///
    /// # Panics
    /// As [`gatling_mask_walk_words`].
    pub fn walk(&self, words: usize, masks: &mut [u64], seeds: &[(u32, &[u64])]) {
        let g = self.g;
        assert!(words > 0, "at least one word per node");
        assert_eq!(masks.len(), g.nodes() * words, "{words} words per node");
        let k = words;
        for &(s, m) in seeds {
            assert!((s as usize) < g.nodes(), "seed {s} is not a node");
            assert_eq!(m.len(), k, "seed {s}: {k} words");
            let at = s as usize * k;
            for (x, &b) in masks[at..at + k].iter_mut().zip(m) {
                *x |= b;
            }
        }
        // each component's mask: its nodes' bits, then its sources' masks
        let mut cm = vec![0u64; self.components() * k];
        for (v, &c) in self.comp.iter().enumerate() {
            let c = c as usize;
            for (x, &b) in cm[c * k..c * k + k]
                .iter_mut()
                .zip(&masks[v * k..v * k + k])
            {
                *x |= b;
            }
        }
        for c in (0..self.components()).rev() {
            // every edge out of c goes to a lower component
            let (lower, at_c) = cm.split_at_mut(c * k);
            let from = &at_c[..k];
            if from.iter().all(|&x| x == 0) {
                continue;
            }
            let (a, b) = (self.first[c] as usize, self.first[c + 1] as usize);
            for &u in &self.members[a..b] {
                let (e, n) = g.edges(u);
                for &v in &g.targets[e as usize..(e + n) as usize] {
                    let d = self.comp[v as usize] as usize;
                    if d != c {
                        for (x, &b) in lower[d * k..d * k + k].iter_mut().zip(from) {
                            *x |= b;
                        }
                    }
                }
            }
        }
        for (v, &c) in self.comp.iter().enumerate() {
            let c = c as usize;
            masks[v * k..v * k + k].copy_from_slice(&cm[c * k..c * k + k]);
        }
    }
}

/// What an edge lets through: the bits of a delta `d` the edge at target slot
/// `j` passes and its target's mask `m` does not hold.
trait Pass: Sync {
    /// Whether there are any.
    fn grows(&self, j: usize, d: &[u64], m: &[u64]) -> bool;
    /// Push them onto `out`, one per word.
    fn push(&self, j: usize, d: &[u64], m: &[u64], out: &mut Vec<u64>);
    /// Them, for one word per node.
    fn one(&self, j: usize, d: u64, m: u64) -> u64;
}

/// Every edge passes every bit.
struct All;

impl Pass for All {
    #[inline]
    fn grows(&self, _: usize, d: &[u64], m: &[u64]) -> bool {
        d.iter().zip(m).any(|(&d, &x)| d & !x != 0)
    }

    #[inline]
    fn push(&self, _: usize, d: &[u64], m: &[u64], out: &mut Vec<u64>) {
        out.extend(d.iter().zip(m).map(|(&d, &x)| d & !x));
    }

    #[inline]
    fn one(&self, _: usize, d: u64, m: u64) -> u64 {
        d & !m
    }
}

impl EdgeSets<'_> {
    /// The set of the edge at target slot `j`.
    #[inline]
    fn set(&self, j: usize) -> &[u64] {
        let at = self.edge_set[j] as usize * self.words;
        &self.set_words[at..at + self.words]
    }
}

impl Pass for EdgeSets<'_> {
    #[inline]
    fn grows(&self, j: usize, d: &[u64], m: &[u64]) -> bool {
        let s = self.set(j);
        d.iter().zip(m).zip(s).any(|((&d, &x), &s)| d & s & !x != 0)
    }

    #[inline]
    fn push(&self, j: usize, d: &[u64], m: &[u64], out: &mut Vec<u64>) {
        let s = self.set(j);
        out.extend(d.iter().zip(m).zip(s).map(|((&d, &x), &s)| d & s & !x));
    }

    #[inline]
    fn one(&self, j: usize, d: u64, m: u64) -> u64 {
        d & self.set_words[self.edge_set[j] as usize] & !m
    }
}

/// "No index yet" in [`Condensed::new`]'s Tarjan.
const NONE: u32 = u32::MAX;

/// Chunks of the frontier's edges per worker: a worker that draws a hub's
/// chunk is not the one the others wait on.
const CHUNKS_PER_WORKER: usize = 4;

/// The work (edges, or nodes and in-edges on a pull) a pool chunk gets at
/// least under the default small-level cutoff, less under a lower one: a
/// narrow level wakes few workers.
const CHUNK_GRAIN: u64 = 4096;

/// A walk starts its pool (spawns its workers) at the first pool level with
/// this much work, under the default small-level cutoff (less under a lower
/// one): a small graph's walk spawns nothing.
const POOL_START_WORK: u64 = 1 << 18;

/// A frontier: its nodes, and each one's delta (the bits that grew at the
/// last level), `k` words per node.
#[derive(Debug, Default)]
struct Level {
    nodes: Vec<u32>,
    delta: Vec<u64>,
}

/// One chunk's pairs: `nodes[i]` and its bits `words[i * k..(i + 1) * k]`.
/// On a pool level they are the bits the chunk's `fetch_or`s added.
#[derive(Debug, Default)]
struct Pairs {
    nodes: Vec<u32>,
    words: Vec<u64>,
    /// A target's mask read word by word, and the bits its edge passes.
    seen: Vec<u64>,
    bits: Vec<u64>,
    /// On a level that fills a dense frontier: the nodes the chunk put on it
    /// first, their out-edges, the in-edges it looked at (on a pull), its ORs
    /// that added bits, and the bits it added.
    count: u64,
    edges: u64,
    examined: u64,
    grown: u64,
    carry: Vec<u64>,
    /// The bits the chunk's ORs added, counted one by one (a dense level).
    new_bits: u64,
}

impl Pairs {
    /// Ready for a level that fills a dense frontier.
    fn start_dense(&mut self, k: usize) {
        (self.count, self.edges, self.examined, self.grown) = (0, 0, 0, 0);
        self.new_bits = 0;
        self.carry.clear();
        self.carry.resize(k, 0);
    }
}

/// A column seen as atomics, so the workers of a level write it together: the column is
/// borrowed mutably for the life of the result, so nothing reaches it other than through
/// these atomics (std's `from_mut_slice`, stable since Rust 1.98).
fn atomics(column: &mut [u64]) -> &[AtomicU64] {
    AtomicU64::from_mut_slice(column)
}

/// A walk's state. `K` is the words per node when known at compile time (1),
/// 0 when given at run time (`k`).
struct Walk<'a, const K: usize> {
    g: Csr<'a>,
    k: usize,
    workers: usize,
    small_level: usize,
    /// The parked workers: made at the walk's first pool level, kept to its
    /// end, so a level wakes threads and spawns none.
    pool: Option<Pool>,
    /// The frontier being expanded, and the one the merge fills, as lists.
    cur: Level,
    next: Level,
    /// Each node's place in `next` plus one, 0 when it is not there (a column
    /// of 0s, which costs nothing until a node is touched).
    at: Vec<u32>,
    /// The frontier's edge stream: `starts[f]` is node `f`'s first edge in it.
    starts: Vec<u64>,
    /// One pair buffer per chunk.
    bufs: Vec<Mutex<Pairs>>,
    /// The pull side, for a walk given the transpose.
    pull: Option<Pull<'a>>,
    stats: WalkStats,
    /// The bits added to the frontier being filled, counted one by one.
    level_bits: u64,
    /// Each frontier's bits, when the caller asked for them.
    per_level: Option<Vec<u64>>,
}

/// A dense frontier: each node's delta (`k` words), read only where its bit
/// is set, and the frontier's nodes as bits. On one word with one bit on the
/// level every delta is that bit (the level's `carried`): the deltas are not
/// written then, and the column is never touched on a walk of one bit.
#[derive(Debug, Default)]
struct Side {
    delta: Vec<u64>,
    bits: Vec<u64>,
    /// Some delta is not 0 (a push level ORs into deltas that are all 0).
    dirty: bool,
}

/// What a walk that may pull keeps. Its pool levels leave the next frontier
/// dense, in one of two sides, so no level walks the frontier on the calling
/// thread; a narrow frontier goes back to lists.
struct Pull<'a> {
    gt: Csr<'a>,
    /// Pulling now.
    on: bool,
    /// The out-edges of the frontiers so far, and the in-edges the last pull
    /// looked at (0 before the first).
    explored: u64,
    last_pull: u64,
    /// The two sides, made at the first level that fills one.
    sides: [Side; 2],
    /// The side that holds the frontier, when it is dense; its nodes and
    /// their out-edges, and the bits it carries (its deltas ORed).
    front: Option<usize>,
    count: u64,
    total: u64,
    carried: Vec<u64>,
    /// Chunk `c` pulls nodes `cuts[c]..cuts[c + 1]`.
    cuts: Vec<u32>,
}

impl Pull<'_> {
    /// The sides, made all 0 at first use.
    fn sides(&mut self, n: usize, k: usize) {
        if self.sides[0].bits.is_empty() {
            for s in &mut self.sides {
                s.delta = vec![0; n * k];
                s.bits = vec![0; n.div_ceil(64)];
            }
        }
    }

    /// The chunks' counts: the dense frontier in side `s` (its deltas
    /// `written`); the ORs that added bits, the in-edges looked at, and the
    /// bits added.
    fn gather_counts<'b>(
        &mut self,
        s: usize,
        written: bool,
        chunks: impl Iterator<Item = &'b Pairs>,
    ) -> (u64, u64, u64) {
        self.front = Some(s);
        self.sides[s].dirty |= written;
        (self.count, self.total) = (0, 0);
        self.carried.fill(0);
        let (mut grown, mut examined, mut bits) = (0, 0, 0);
        for b in chunks {
            self.count += b.count;
            self.total += b.edges;
            examined += b.examined;
            grown += b.grown;
            bits += b.new_bits;
            for (c, &x) in self.carried.iter_mut().zip(&b.carry) {
                *c |= x;
            }
        }
        (grown, examined, bits)
    }
}

/// The first node `v` with `offsets[v] + v` at or past `want`: cuts that give
/// each chunk about the same in-edges and nodes.
fn cut(offsets: &[u64], want: u64) -> usize {
    let (mut lo, mut hi) = (0, offsets.len() - 1);
    while lo < hi {
        let mid = (lo + hi) / 2;
        if offsets[mid] + (mid as u64) < want {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    lo
}

/// Run `job(c)` for every chunk `c < chunks` on the walk's parked pool (made
/// on first use), the calling thread one of the workers: each claims the next
/// chunk until none is left. One chunk runs on the calling thread.
fn spread(pool: &mut Option<Pool>, workers: usize, chunks: usize, job: impl Fn(usize) + Sync) {
    if chunks == 1 {
        job(0);
        return;
    }
    let pool = pool.get_or_insert_with(|| Pool::new(workers));
    let next = AtomicUsize::new(0);
    pool.for_some_workers(workers.min(chunks), |_, _| {
        loop {
            let c = next.fetch_add(1, Ordering::Relaxed);
            if c >= chunks {
                break;
            }
            job(c);
        }
    });
}

impl<'a, const K: usize> Walk<'a, K> {
    fn new(g: Csr<'a>, k: usize, opts: MaskWalk) -> Self {
        let workers = if opts.workers == 0 {
            default_workers()
        } else {
            opts.workers
        };
        let chunks = if workers == 1 {
            1
        } else {
            workers * CHUNKS_PER_WORKER
        };
        Self {
            g,
            k: if K == 0 { k } else { K },
            workers,
            small_level: opts.small_level,
            pool: None,
            cur: Level::default(),
            next: Level::default(),
            at: vec![0; g.nodes()],
            starts: Vec::new(),
            bufs: (0..chunks).map(|_| Mutex::new(Pairs::default())).collect(),
            pull: None,
            stats: WalkStats::default(),
            level_bits: 0,
            per_level: None,
        }
    }

    /// The walk that may pull, over `gt`, `g`'s transpose.
    fn with_transpose(mut self, gt: Csr<'a>) -> Self {
        assert_eq!(
            gt.nodes(),
            self.g.nodes(),
            "the transpose has the graph's nodes"
        );
        assert_eq!(
            gt.targets.len(),
            self.g.targets.len(),
            "the transpose has the graph's edges"
        );
        let k = self.k();
        self.pull = Some(Pull {
            gt,
            on: false,
            explored: 0,
            last_pull: 0,
            sides: Default::default(),
            front: None,
            count: 0,
            total: 0,
            carried: vec![0; k],
            cuts: Vec::new(),
        });
        self
    }

    /// The words per node, a constant when `K` is.
    #[inline]
    fn k(&self) -> usize {
        if K == 0 { self.k } else { K }
    }

    fn seed(&mut self, masks: &mut [u64], s: u32, m: &[u64]) {
        assert!((s as usize) < self.g.nodes(), "seed {s} is not a node");
        let k = self.k();
        Self::merge(
            k,
            masks,
            &mut self.at,
            &mut self.next,
            (&mut self.stats, &mut self.level_bits),
            s,
            m,
        );
    }

    /// OR `bits` into node `v`'s mask; what is new joins `v`'s delta in
    /// `next`, `v` too if it is not there yet.
    #[inline]
    fn merge(
        k: usize,
        masks: &mut [u64],
        at: &mut [u32],
        next: &mut Level,
        (stats, level_bits): (&mut WalkStats, &mut u64),
        v: u32,
        bits: &[u64],
    ) {
        let m = &mut masks[v as usize * k..v as usize * k + k];
        if bits.iter().zip(&*m).all(|(&b, &x)| b & !x == 0) {
            return;
        }
        stats.grown += 1;
        let p = at[v as usize];
        if p == 0 {
            next.nodes.push(v);
            at[v as usize] = next.nodes.len() as u32;
            for (x, &b) in m.iter_mut().zip(bits) {
                let new = b & !*x;
                *x |= new;
                *level_bits += u64::from(new.count_ones());
                next.delta.push(new);
            }
        } else {
            let p = p as usize - 1;
            let d = &mut next.delta[p * k..p * k + k];
            for ((x, &b), d) in m.iter_mut().zip(bits).zip(d) {
                let new = b & !*x;
                *x |= new;
                *level_bits += u64::from(new.count_ones());
                *d |= new;
            }
        }
    }

    /// Whether a level of `f` frontier nodes and `total` out-edges runs across
    /// the pool: not when it is under the small-level cutoff in nodes and in
    /// edges ([`SMALL_LEVEL_EDGES`] per node).
    fn on_pool(&self, f: usize, total: u64) -> bool {
        self.workers > 1
            && (f >= self.small_level
                || total >= (self.small_level as u64).saturating_mul(SMALL_LEVEL_EDGES))
    }

    /// The chunks for `work` on a pool level: one (the calling thread) while
    /// the walk has no pool yet and the work is under [`POOL_START_WORK`].
    fn chunks_for(&self, work: u64) -> usize {
        let small = self.small_level as u64;
        if self.pool.is_none() && work < small.saturating_mul(256).min(POOL_START_WORK) {
            return 1;
        }
        let grain = small.saturating_mul(4).clamp(1, CHUNK_GRAIN);
        (work.div_ceil(grain) as usize).clamp(1, self.bufs.len())
    }

    /// Whether every delta of a frontier that carries `carried` is `carried`:
    /// one word, one bit.
    fn uniform(carried: &[u64]) -> bool {
        K == 1 && carried[0].is_power_of_two()
    }

    /// Whether the level of `f` nodes and `total` out-edges pulls, on a walk
    /// with the transpose. Beamer's rule: pull when the frontier's out-edges
    /// outweigh the ones not explored yet ([`PULL_ALPHA`]) and, once a pull
    /// has been measured, the edges it looked at; keep pulling while the
    /// frontier is wide ([`PULL_BETA`]) and a push would look at as many
    /// edges as the last pull did.
    fn pulls(&mut self, f: usize, total: u64) -> bool {
        let (n, e) = (self.g.nodes() as u64, self.g.targets.len() as u64);
        let Some(p) = &mut self.pull else {
            return false;
        };
        p.on = if p.on {
            f as u64 * PULL_BETA >= n && total >= p.last_pull
        } else {
            total.saturating_mul(PULL_ALPHA) > e.saturating_sub(p.explored)
                && (p.last_pull == 0 || total > p.last_pull)
        };
        p.explored = p.explored.saturating_add(total);
        p.on
    }

    fn run<P: Pass>(&mut self, masks: &mut [u64], pass: &P) -> WalkStats {
        let k = self.k();
        loop {
            // the frontier filled last: its bits are the ones first found at its level
            let bits = std::mem::take(&mut self.level_bits);
            if let Some(l) = self.per_level.as_mut()
                && bits > 0
            {
                l.push(bits);
            }
            let front = self.pull.as_ref().filter(|p| p.front.is_some());
            let front = front.map(|p| (p.count as usize, p.total));
            let dense = front.is_some();
            let (f, total) = if let Some(front) = front {
                front
            } else {
                std::mem::swap(&mut self.cur, &mut self.next);
                self.next.nodes.clear();
                self.next.delta.clear();
                for &v in &self.cur.nodes {
                    self.at[v as usize] = 0;
                }
                (self.cur.nodes.len(), self.edge_stream())
            };
            if total == 0 {
                return self.stats;
            }
            self.stats.levels += 1;
            let pool = self.on_pool(f, total);
            if self.pulls(f, total) {
                if !dense {
                    self.scatter();
                }
                self.pull_level(masks, pool);
                continue;
            }
            if dense {
                self.gather();
                self.edge_stream();
            }
            if !pool {
                let b = self.bufs[0].get_mut().expect("no worker holds it");
                let x = Expand::<P, K> {
                    g: self.g,
                    k,
                    pass,
                    count: self.per_level.is_some(),
                };
                x.chunk(masks, &self.cur, &self.starts, 0..total, b);
                // the level barrier: the pairs in frontier order
                let b = self.bufs[0].get_mut().expect("no worker holds it");
                self.stats.pairs += b.nodes.len() as u64;
                for (i, &v) in b.nodes.iter().enumerate() {
                    let bits = &b.words[i * k..i * k + k];
                    Self::merge(
                        k,
                        masks,
                        &mut self.at,
                        &mut self.next,
                        (&mut self.stats, &mut self.level_bits),
                        v,
                        bits,
                    );
                }
                continue;
            }
            self.stats.pool_levels += 1;
            if self.pull.is_some() {
                self.push_dense(masks, pass, total);
                continue;
            }
            let per = total.div_ceil(self.chunks_for(total) as u64);
            let chunks = total.div_ceil(per) as usize;
            let x = Expand::<P, K> {
                g: self.g,
                k,
                pass,
                count: self.per_level.is_some(),
            };
            let (cur, starts, bufs) = (&self.cur, &self.starts, &self.bufs);
            let m = atomics(masks);
            spread(&mut self.pool, self.workers, chunks, |c| {
                let e0 = c as u64 * per;
                let e1 = (e0 + per).min(total);
                let mut b = bufs[c].lock().expect("no worker panicked");
                x.chunk_or(m, cur, starts, e0..e1, &mut b);
            });
            // the level barrier: the grown nodes, chunk after chunk, join the
            // next frontier (their bits are in the column already)
            for b in self.bufs.iter_mut().take(chunks) {
                let b = b.get_mut().expect("no worker holds it");
                self.stats.pairs += b.nodes.len() as u64;
                self.stats.grown += b.nodes.len() as u64;
                if self.per_level.is_some() {
                    self.level_bits += b
                        .words
                        .iter()
                        .map(|w| u64::from(w.count_ones()))
                        .sum::<u64>();
                }
                for (i, &v) in b.nodes.iter().enumerate() {
                    let grew = &b.words[i * k..i * k + k];
                    let p = self.at[v as usize];
                    if p == 0 {
                        self.next.nodes.push(v);
                        self.at[v as usize] = self.next.nodes.len() as u32;
                        self.next.delta.extend_from_slice(grew);
                    } else {
                        let p = p as usize - 1;
                        let d = &mut self.next.delta[p * k..p * k + k];
                        for (d, &g) in d.iter_mut().zip(grew) {
                            *d |= g;
                        }
                    }
                }
            }
        }
    }

    /// The edge stream of the frontier list `cur` into `starts`; its length.
    fn edge_stream(&mut self) -> u64 {
        self.starts.clear();
        let mut total = 0u64;
        for &u in &self.cur.nodes {
            self.starts.push(total);
            total += self.g.edges(u).1;
        }
        self.starts.push(total);
        total
    }

    /// The frontier list `cur` into a side, for a pull.
    fn scatter(&mut self) {
        let (k, n) = (self.k(), self.g.nodes());
        let p = self.pull.as_mut().expect("a walk with the transpose");
        p.sides(n, k);
        let s = &mut p.sides[0];
        s.bits.fill(0);
        p.carried.fill(0);
        for d in self.cur.delta.chunks_exact(k) {
            for (c, &d) in p.carried.iter_mut().zip(d) {
                *c |= d;
            }
        }
        let write = !Self::uniform(&p.carried);
        s.dirty |= write;
        for (f, &v) in self.cur.nodes.iter().enumerate() {
            let v = v as usize;
            if write {
                s.delta[v * k..v * k + k].copy_from_slice(&self.cur.delta[f * k..f * k + k]);
            }
            s.bits[v / 64] |= 1 << (v % 64);
        }
        p.front = Some(0);
    }

    /// The dense frontier back into the list `cur`, rising, for a push.
    fn gather(&mut self) {
        let k = self.k();
        let p = self.pull.as_mut().expect("a walk with the transpose");
        let s = &p.sides[p.front.take().expect("a dense frontier")];
        let uniform = Self::uniform(&p.carried);
        self.cur.nodes.clear();
        self.cur.delta.clear();
        for (w, &bits) in s.bits.iter().enumerate() {
            let mut b = bits;
            while b != 0 {
                let v = w * 64 + b.trailing_zeros() as usize;
                b &= b - 1;
                self.cur.nodes.push(v as u32);
                if uniform {
                    self.cur.delta.push(p.carried[0]);
                } else {
                    self.cur.delta.extend_from_slice(&s.delta[v * k..v * k + k]);
                }
            }
        }
    }

    /// A push level across the pool from the list `cur` that leaves the next
    /// frontier dense: each worker ORs into the mask column and, for the bits
    /// that were new, into a side that was all 0.
    fn push_dense<P: Pass>(&mut self, masks: &mut [u64], pass: &P, total: u64) {
        let (k, n) = (self.k(), self.g.nodes());
        let per = total.div_ceil(self.chunks_for(total) as u64);
        let p = self.pull.as_mut().expect("a walk with the transpose");
        p.sides(n, k);
        let t = usize::from(p.sides[0].dirty && !p.sides[1].dirty);
        let s = &mut p.sides[t];
        // the bits the level carries: on one bit the next deltas are it
        let uniform = K == 1
            && self
                .cur
                .delta
                .iter()
                .fold(0, |a, &d| a | d)
                .is_power_of_two();
        s.bits.fill(0);
        if s.dirty && !uniform {
            s.delta.fill(0);
            s.dirty = false;
        }
        let chunks = total.div_ceil(per) as usize;
        let x = Expand::<P, K> {
            g: self.g,
            k,
            pass,
            count: self.per_level.is_some(),
        };
        let into = DenseOut {
            delta: atomics(&mut s.delta),
            bits: atomics(&mut s.bits),
            uniform,
        };
        let (cur, starts, bufs) = (&self.cur, &self.starts, &self.bufs);
        let m = atomics(masks);
        spread(&mut self.pool, self.workers, chunks, |c| {
            let e0 = c as u64 * per;
            let e1 = (e0 + per).min(total);
            let mut b = bufs[c].lock().expect("no worker panicked");
            x.chunk_dense(m, cur, starts, e0..e1, &into, &mut b);
        });
        let chunks = self.bufs.iter_mut().take(chunks);
        let (grown, _, bits) = p.gather_counts(
            t,
            !uniform,
            chunks.map(|b| &*b.get_mut().expect("no worker holds it")),
        );
        self.stats.pairs += grown;
        self.stats.grown += grown;
        self.level_bits += bits;
    }

    /// A level walked from the other side: every node that lacks some of the
    /// bits the level carries ORs in its frontier in-neighbours' deltas. Each
    /// node, and each 64 nodes' word of bits, is one chunk's, so its mask has
    /// one writer; the next frontier fills the other side.
    fn pull_level(&mut self, masks: &mut [u64], pool: bool) {
        let (k, n) = (self.k(), self.g.nodes());
        let all = self.g.targets.len() as u64 + n as u64;
        let chunks = if pool { self.chunks_for(all) } else { 1 };
        let count = self.per_level.is_some();
        let p = self.pull.as_mut().expect("a walk with the transpose");
        let from = p.front.expect("a dense frontier");
        p.cuts.clear();
        for c in 0..chunks {
            let v = cut(p.gt.offsets, all * c as u64 / chunks as u64);
            p.cuts.push((v / 64 * 64) as u32);
        }
        p.cuts.push(n as u32);
        let [s0, s1] = &mut p.sides;
        let (a, b) = if from == 0 { (&*s0, s1) } else { (&*s1, s0) };
        let x = Puller::<K> {
            g: self.g,
            gt: p.gt,
            k,
            uniform: Self::uniform(&p.carried),
            carried: &p.carried,
            delta: &a.delta,
            bits: &a.bits,
            count,
        };
        let into = (atomics(&mut b.delta), atomics(&mut b.bits));
        let (cuts, bufs) = (&p.cuts, &self.bufs);
        let m = atomics(masks);
        let job = |c: usize| {
            let mut buf = bufs[c].lock().expect("no worker panicked");
            x.nodes(m, cuts[c]..cuts[c + 1], into, &mut buf);
        };
        if pool {
            self.stats.pool_levels += 1;
            spread(&mut self.pool, self.workers, chunks, job);
        } else {
            job(0);
        }
        self.stats.pull_levels += 1;
        let chunks = self.bufs.iter_mut().take(chunks);
        let written = !x.uniform;
        let (grown, examined, bits) = p.gather_counts(
            1 - from,
            written,
            chunks.map(|b| &*b.get_mut().expect("no worker holds it")),
        );
        p.last_pull = examined;
        self.stats.pairs += grown;
        self.stats.grown += grown;
        self.level_bits += bits;
    }
}

/// Where a push level that leaves the frontier dense puts it: a side, all 0
/// before the level, as atomics.
struct DenseOut<'p> {
    delta: &'p [AtomicU64],
    bits: &'p [AtomicU64],
    /// The level carries one bit: the deltas are not written.
    uniform: bool,
}

/// A level's expansion: the graph, its words per node, what its edges pass.
struct Expand<'a, 'p, P, const K: usize> {
    g: Csr<'a>,
    k: usize,
    pass: &'p P,
    /// Count the bits added (the caller asked for them by level).
    count: bool,
}

impl<P: Pass, const K: usize> Expand<'_, '_, P, K> {
    /// The pairs of the frontier's edges `range` (positions in its edge
    /// stream, `starts`): for each edge `u -> v`, the bits of `u`'s delta the
    /// edge passes and `v` does not hold, when there are any.
    fn chunk(
        &self,
        masks: &[u64],
        cur: &Level,
        starts: &[u64],
        range: std::ops::Range<u64>,
        out: &mut Pairs,
    ) {
        let k = self.k;
        out.nodes.clear();
        out.words.clear();
        // the last frontier node whose edges start at or before the range
        let mut f = starts.partition_point(|&s| s <= range.start) - 1;
        while f < cur.nodes.len() && starts[f] < range.end {
            let u = cur.nodes[f];
            let (first, _) = self.g.edges(u);
            let a = starts[f].max(range.start);
            let b = starts[f + 1].min(range.end);
            let lo = (first + (a - starts[f])) as usize;
            let ts = &self.g.targets[lo..lo + (b - a) as usize];
            if K == 1 {
                let d = cur.delta[f];
                for (j, &v) in ts.iter().enumerate() {
                    let bits = self.pass.one(lo + j, d, masks[v as usize]);
                    if bits != 0 {
                        out.nodes.push(v);
                        out.words.push(bits);
                    }
                }
                f += 1;
                continue;
            }
            let d = &cur.delta[f * k..f * k + k];
            for (j, &v) in ts.iter().enumerate() {
                let m = &masks[v as usize * k..v as usize * k + k];
                if self.pass.grows(lo + j, d, m) {
                    out.nodes.push(v);
                    self.pass.push(lo + j, d, m, &mut out.words);
                }
            }
            f += 1;
        }
    }

    /// The bits edge `j` passes from delta `d` into `v`'s mask `mv` (one
    /// `fetch_or` per word); the bits that were new there go to `out.bits`,
    /// and whether there are any. `seen` and `bits` are scratch.
    #[inline]
    fn or_into(&self, j: usize, d: &[u64], mv: &[AtomicU64], out: &mut Pairs) -> bool {
        out.seen.clear();
        out.seen
            .extend(mv.iter().map(|x| x.load(Ordering::Relaxed)));
        if !self.pass.grows(j, d, &out.seen) {
            return false;
        }
        out.bits.clear();
        self.pass.push(j, d, &out.seen, &mut out.bits);
        let mut any = 0u64;
        for (x, b) in mv.iter().zip(out.bits.iter_mut()) {
            if *b != 0 {
                *b &= !x.fetch_or(*b, Ordering::Relaxed);
            }
            any |= *b;
        }
        any != 0
    }

    /// [`Expand::chunk`] on a pool level, merging as it goes: for each edge
    /// `u -> v` the bits it passes are ORed into `v`'s mask (one `fetch_or` per
    /// word), and the bits that were new there go to `out` with `v`.
    fn chunk_or(
        &self,
        masks: &[AtomicU64],
        cur: &Level,
        starts: &[u64],
        range: std::ops::Range<u64>,
        out: &mut Pairs,
    ) {
        let k = self.k;
        out.nodes.clear();
        out.words.clear();
        let mut f = starts.partition_point(|&s| s <= range.start) - 1;
        while f < cur.nodes.len() && starts[f] < range.end {
            let u = cur.nodes[f];
            let (first, _) = self.g.edges(u);
            let a = starts[f].max(range.start);
            let b = starts[f + 1].min(range.end);
            let lo = (first + (a - starts[f])) as usize;
            let ts = &self.g.targets[lo..lo + (b - a) as usize];
            if K == 1 {
                let d = cur.delta[f];
                for (j, &v) in ts.iter().enumerate() {
                    let x = &masks[v as usize];
                    let bits = self.pass.one(lo + j, d, x.load(Ordering::Relaxed));
                    if bits == 0 {
                        continue;
                    }
                    let new = bits & !x.fetch_or(bits, Ordering::Relaxed);
                    if new != 0 {
                        out.nodes.push(v);
                        out.words.push(new);
                    }
                }
                f += 1;
                continue;
            }
            let d = &cur.delta[f * k..f * k + k];
            for (j, &v) in ts.iter().enumerate() {
                let mv = &masks[v as usize * k..v as usize * k + k];
                if self.or_into(lo + j, d, mv, out) {
                    out.nodes.push(v);
                    out.words.extend_from_slice(&out.bits);
                }
            }
            f += 1;
        }
    }

    /// [`Expand::chunk_or`] that leaves the next frontier dense: the bits that
    /// were new at `v` are ORed into its delta in `into`, and the chunk that
    /// sets `v`'s bit there first counts `v` and its out-edges.
    fn chunk_dense(
        &self,
        masks: &[AtomicU64],
        cur: &Level,
        starts: &[u64],
        range: std::ops::Range<u64>,
        into: &DenseOut<'_>,
        out: &mut Pairs,
    ) {
        let k = self.k;
        out.start_dense(k);
        let mut f = starts.partition_point(|&s| s <= range.start) - 1;
        while f < cur.nodes.len() && starts[f] < range.end {
            let u = cur.nodes[f];
            let (first, _) = self.g.edges(u);
            let a = starts[f].max(range.start);
            let b = starts[f + 1].min(range.end);
            let lo = (first + (a - starts[f])) as usize;
            let ts = &self.g.targets[lo..lo + (b - a) as usize];
            if K == 1 {
                let d = cur.delta[f];
                for (j, &v) in ts.iter().enumerate() {
                    let x = &masks[v as usize];
                    let bits = self.pass.one(lo + j, d, x.load(Ordering::Relaxed));
                    if bits == 0 {
                        continue;
                    }
                    let old = x.fetch_or(bits, Ordering::Relaxed);
                    let new = bits & !old;
                    if new == 0 {
                        continue;
                    }
                    out.grown += 1;
                    if self.count {
                        out.new_bits += u64::from(new.count_ones());
                    }
                    out.carry[0] |= new;
                    if !into.uniform {
                        into.delta[v as usize].fetch_or(new, Ordering::Relaxed);
                    }
                    self.first(v, into, out);
                }
                f += 1;
                continue;
            }
            let d = &cur.delta[f * k..f * k + k];
            for (j, &v) in ts.iter().enumerate() {
                let mv = &masks[v as usize * k..v as usize * k + k];
                if !self.or_into(lo + j, d, mv, out) {
                    continue;
                }
                out.grown += 1;
                if self.count {
                    out.new_bits += out
                        .bits
                        .iter()
                        .map(|b| u64::from(b.count_ones()))
                        .sum::<u64>();
                }
                let dv = &into.delta[v as usize * k..v as usize * k + k];
                for ((c, x), &b) in out.carry.iter_mut().zip(dv).zip(&out.bits) {
                    if b != 0 {
                        *c |= b;
                        x.fetch_or(b, Ordering::Relaxed);
                    }
                }
                self.first(v, into, out);
            }
            f += 1;
        }
    }

    /// `v` on the dense frontier: counted by the chunk that sets its bit.
    #[inline]
    fn first(&self, v: u32, into: &DenseOut<'_>, out: &mut Pairs) {
        let bit = 1u64 << (v % 64);
        if into.bits[v as usize / 64].fetch_or(bit, Ordering::Relaxed) & bit == 0 {
            out.count += 1;
            out.edges += self.g.edges(v).1;
        }
    }
}

/// A pull level's work: the graph and its transpose, the seeds' bits, the
/// bits the level carries, and the side that holds the frontier.
struct Puller<'a, 'p, const K: usize> {
    g: Csr<'a>,
    gt: Csr<'a>,
    k: usize,
    /// One word, one bit on the level: the deltas are neither read nor
    /// written.
    uniform: bool,
    carried: &'p [u64],
    delta: &'p [u64],
    bits: &'p [u64],
    /// Count the bits added (the caller asked for them by level).
    count: bool,
}

impl<const K: usize> Puller<'_, '_, K> {
    #[inline]
    fn on_frontier(&self, u: u32) -> bool {
        self.bits[u as usize / 64] >> (u % 64) & 1 != 0
    }

    /// The nodes `range` (whole words of bits, but for the last) pull: each
    /// ORs in the deltas of its in-neighbours on the frontier, and stops once
    /// it lacks none of the level's bits. A node that grew goes on the next
    /// frontier, `into`'s delta and bits; this chunk writes every word of
    /// bits of its range. Only this call writes these nodes' masks.
    fn nodes(
        &self,
        masks: &[AtomicU64],
        range: std::ops::Range<u32>,
        into: (&[AtomicU64], &[AtomicU64]),
        out: &mut Pairs,
    ) {
        let k = self.k;
        out.start_dense(k);
        let (lo, hi) = (range.start as usize, range.end as usize);
        if lo >= hi {
            return;
        }
        for w in lo / 64..hi.div_ceil(64) {
            let mut word = 0u64;
            for v in w * 64..(w * 64 + 64).min(hi) {
                if self.node(masks, v as u32, into.0, out) {
                    word |= 1 << (v % 64);
                }
            }
            into.1[w].store(word, Ordering::Relaxed);
        }
    }

    /// Node `v`'s pull; whether it grew.
    #[inline]
    fn node(&self, masks: &[AtomicU64], v: u32, delta: &[AtomicU64], out: &mut Pairs) -> bool {
        let k = self.k;
        let (first, deg) = self.gt.edges(v);
        if deg == 0 {
            return false;
        }
        let ins = &self.gt.targets[first as usize..(first + deg) as usize];
        if K == 1 {
            let mv = &masks[v as usize];
            let x = mv.load(Ordering::Relaxed);
            let want = self.carried[0] & !x;
            if want == 0 {
                return false;
            }
            let mut got = 0u64;
            let mut looked = deg;
            if self.uniform {
                // one bit on the level: every frontier node's delta is it
                if let Some(i) = ins.iter().position(|&u| self.on_frontier(u)) {
                    got = want;
                    looked = i as u64 + 1;
                }
            } else {
                for (i, &u) in ins.iter().enumerate() {
                    if self.on_frontier(u) {
                        got |= self.delta[u as usize] & want;
                        if got == want {
                            looked = i as u64 + 1;
                            break;
                        }
                    }
                }
            }
            out.examined += looked;
            if got == 0 {
                return false;
            }
            mv.store(x | got, Ordering::Relaxed);
            if !self.uniform {
                delta[v as usize].store(got, Ordering::Relaxed);
            }
            out.grown += 1;
            if self.count {
                out.new_bits += u64::from(got.count_ones());
            }
            out.count += 1;
            out.edges += self.g.edges(v).1;
            out.carry[0] |= got;
            return true;
        }
        let mv = &masks[v as usize * k..v as usize * k + k];
        // `seen` holds what the node lacks of the level's bits, `bits` what
        // it got of them
        out.seen.clear();
        out.seen.extend(
            mv.iter()
                .zip(self.carried)
                .map(|(x, &c)| c & !x.load(Ordering::Relaxed)),
        );
        if out.seen.iter().all(|&w| w == 0) {
            return false;
        }
        out.bits.clear();
        out.bits.resize(k, 0);
        let mut looked = deg;
        for (i, &u) in ins.iter().enumerate() {
            if self.on_frontier(u) {
                let d = &self.delta[u as usize * k..u as usize * k + k];
                let mut lacking = 0u64;
                for ((g, &d), &w) in out.bits.iter_mut().zip(d).zip(&out.seen) {
                    *g |= d & w;
                    lacking |= w & !*g;
                }
                if lacking == 0 {
                    looked = i as u64 + 1;
                    break;
                }
            }
        }
        out.examined += looked;
        if out.bits.iter().all(|&g| g == 0) {
            return false;
        }
        let dv = &delta[v as usize * k..v as usize * k + k];
        for (((x, &g), d), c) in mv.iter().zip(&out.bits).zip(dv).zip(out.carry.iter_mut()) {
            x.store(x.load(Ordering::Relaxed) | g, Ordering::Relaxed);
            d.store(g, Ordering::Relaxed);
            *c |= g;
        }
        if self.count {
            out.new_bits += out
                .bits
                .iter()
                .map(|b| u64::from(b.count_ones()))
                .sum::<u64>();
        }
        out.grown += 1;
        out.count += 1;
        out.edges += self.g.edges(v).1;
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Small enough for Miri: a walk whose every level goes to the pool (`small_level`
    /// 0), so the column is written through the atomics view by its workers.
    #[test]
    fn miri_pool_walk_small() {
        // 0 -> 1 -> 2 -> 3, 0 -> 4 -> 5
        let offsets = [0u64, 2, 3, 4, 4, 5, 5];
        let targets = [1u32, 4, 2, 3, 5];
        let g = Csr::new(&offsets, &targets);
        let mut masks = vec![0u64; 6];
        gatling_mask_walk(
            g,
            &mut masks,
            &[(0, 1), (2, 2)],
            MaskWalk {
                workers: 2,
                small_level: 0,
            },
        );
        assert_eq!(masks, vec![1, 1, 3, 3, 1, 1]);
    }

    /// SplitMix64: a fixed-seed generator, no dependency.
    struct Mix(u64);

    impl Mix {
        fn next(&mut self) -> u64 {
            self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = self.0;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^ (z >> 31)
        }

        fn below(&mut self, n: usize) -> usize {
            (self.next() % n as u64) as usize
        }
    }

    /// A graph of `n` nodes from its edges, each source's targets in the
    /// order given.
    struct Graph {
        offsets: Vec<u64>,
        targets: Vec<u32>,
    }

    impl Graph {
        fn of(n: usize, edges: &[(u32, u32)]) -> Self {
            let mut out = vec![Vec::new(); n];
            for &(u, v) in edges {
                out[u as usize].push(v);
            }
            let mut offsets = vec![0u64];
            let mut targets = Vec::new();
            for o in out {
                targets.extend(o);
                offsets.push(targets.len() as u64);
            }
            Self { offsets, targets }
        }

        fn csr(&self) -> Csr<'_> {
            Csr::new(&self.offsets, &self.targets)
        }

        fn nodes(&self) -> usize {
            self.offsets.len() - 1
        }

        /// Every edge turned around.
        fn transpose(&self) -> Self {
            let mut e = Vec::new();
            for u in 0..self.nodes() {
                for j in self.offsets[u]..self.offsets[u + 1] {
                    e.push((self.targets[j as usize], u as u32));
                }
            }
            Self::of(self.nodes(), &e)
        }
    }

    /// The ground truth, on one thread: the seeds ORed in, then every edge's
    /// source mask ORed into its target, over all edges, until a pass changes
    /// nothing.
    fn fixpoint(g: &Graph, w: usize, masks: &mut [u64], seeds: &[(u32, Vec<u64>)]) {
        for (s, m) in seeds {
            let at = *s as usize * w;
            for (x, &b) in masks[at..at + w].iter_mut().zip(m) {
                *x |= b;
            }
        }
        loop {
            let mut changed = false;
            for u in 0..g.nodes() {
                for e in g.offsets[u]..g.offsets[u + 1] {
                    let v = g.targets[e as usize] as usize;
                    for i in 0..w {
                        let add = masks[u * w + i] & !masks[v * w + i];
                        if add != 0 {
                            masks[v * w + i] |= add;
                            changed = true;
                        }
                    }
                }
            }
            if !changed {
                return;
            }
        }
    }

    fn ring(n: u32) -> Vec<(u32, u32)> {
        (0..n).map(|u| (u, (u + 1) % n)).collect()
    }

    /// The graphs the walk is held to: cycles, self-loops, hubs (out and in),
    /// deep chains, random graphs with repeated edges, no edges at all.
    fn graphs() -> Vec<(&'static str, Graph)> {
        let mut gs = Vec::new();
        gs.push(("ring", Graph::of(300, &ring(300))));
        let mut e = ring(200);
        e.extend((0..200).step_by(3).map(|u| (u, u)));
        e.push((7, 150));
        gs.push(("ring, self-loops and a chord", Graph::of(200, &e)));
        let e: Vec<_> = (0..200u32).map(|u| (u, u)).collect();
        gs.push(("self-loops only", Graph::of(200, &e)));
        let n = 5000u32;
        let mut e: Vec<_> = (1..n).map(|v| (0, v)).collect();
        e.extend((1..n).map(|u| (u, 0)));
        gs.push(("hub out and in", Graph::of(n as usize, &e)));
        let e: Vec<_> = (0..4999u32).map(|u| (u, u + 1)).collect();
        gs.push(("deep chain", Graph::of(5000, &e)));
        let mut e: Vec<_> = (0..2999u32).map(|u| (u, u + 1)).collect();
        e.push((2999, 0));
        e.extend((0..3000u32).step_by(500).map(|u| (u, 1500)));
        gs.push(("deep cycle with shortcuts", Graph::of(3000, &e)));
        for seed in [1u64, 0xDEAD_BEEF, 0x1234_5678_9ABC_DEF0] {
            let mut r = Mix(seed);
            let n = 4000;
            let mut e = Vec::new();
            for u in 0..n {
                for _ in 0..r.below(6) {
                    e.push((u as u32, r.below(n) as u32));
                }
            }
            // a few hubs, each to a fifth of the graph
            for h in 0..3 {
                for _ in 0..n / 5 {
                    e.push((h, r.below(n) as u32));
                }
            }
            gs.push(("random", Graph::of(n, &e)));
        }
        gs.push(("no edges", Graph::of(100, &[])));
        gs
    }

    fn seeds(r: &mut Mix, n: usize, w: usize, count: usize) -> Vec<(u32, Vec<u64>)> {
        (0..count)
            .map(|k| {
                let mut m = vec![0u64; w];
                // one bit of its own (its entry), sometimes a second one
                m[k % w] |= 1 << (k % 64);
                if r.below(3) == 0 {
                    m[r.below(w)] |= 1 << r.below(64);
                }
                (r.below(n) as u32, m)
            })
            .collect()
    }

    fn walk(
        g: &Graph,
        w: usize,
        masks: &mut [u64],
        s: &[(u32, Vec<u64>)],
        o: MaskWalk,
    ) -> WalkStats {
        if w == 1 {
            let s: Vec<(u32, u64)> = s.iter().map(|(n, m)| (*n, m[0])).collect();
            gatling_mask_walk(g.csr(), masks, &s, o)
        } else {
            let s: Vec<(u32, &[u64])> = s.iter().map(|(n, m)| (*n, &m[..])).collect();
            gatling_mask_walk_words(g.csr(), w, masks, &s, o)
        }
    }

    /// The masks are the plain fixpoint's, byte for byte, on every graph, for
    /// one word and for three, for 1, 2, 16 and 64 workers, with the pool on
    /// every level, on none, and on the levels of 1000 nodes or more.
    #[test]
    fn the_masks_are_the_fixpoint_s_for_any_worker_count() {
        let mut r = Mix(7);
        for (name, g) in graphs() {
            for w in [1usize, 3] {
                for count in [1usize, 5, 64, 200] {
                    let s = seeds(&mut r, g.nodes(), w, count);
                    let mut want = vec![0u64; g.nodes() * w];
                    fixpoint(&g, w, &mut want, &s);
                    for workers in [1usize, 2, 16, 64] {
                        for small_level in [0usize, SMALL_LEVEL, usize::MAX] {
                            let mut got = vec![0u64; g.nodes() * w];
                            let o = MaskWalk {
                                workers,
                                small_level,
                            };
                            walk(&g, w, &mut got, &s, o);
                            assert!(
                                got == want,
                                "{name}: {w} words, {count} seeds, {workers} workers, small level {small_level}"
                            );
                        }
                    }
                }
            }
        }
    }

    /// A walk over a column an earlier walk gave, with new seeds, gives the
    /// walk of all seeds.
    #[test]
    fn a_second_walk_adds_its_seeds_to_the_first_s() {
        let mut r = Mix(11);
        for (name, g) in graphs() {
            for w in [1usize, 2] {
                let a = seeds(&mut r, g.nodes(), w, 20);
                let b = seeds(&mut r, g.nodes(), w, 20);
                let mut want = vec![0u64; g.nodes() * w];
                let both: Vec<_> = a.iter().chain(&b).cloned().collect();
                fixpoint(&g, w, &mut want, &both);
                let mut got = vec![0u64; g.nodes() * w];
                let o = MaskWalk {
                    workers: 4,
                    small_level: 0,
                };
                walk(&g, w, &mut got, &a, o);
                walk(&g, w, &mut got, &b, o);
                assert!(got == want, "{name}: {w} words");
            }
        }
    }

    /// Many workers grow the same nodes in one level: layers of a complete
    /// bipartite graph, every edge of a layer at once on the pool. The masks
    /// are still the fixpoint's, for one word and for three.
    #[test]
    fn workers_growing_the_same_nodes_in_one_level_give_the_fixpoint_s() {
        let (layer, depth) = (120u32, 4u32);
        let mut edges = Vec::new();
        for l in 0..depth - 1 {
            for a in 0..layer {
                for b in 0..layer {
                    edges.push((l * layer + a, (l + 1) * layer + b));
                }
            }
        }
        let g = Graph::of((layer * depth) as usize, &edges);
        let mut r = Mix(11);
        for w in [1usize, 3] {
            let mut s = seeds(&mut r, layer as usize, w, 100);
            s.retain(|(n, _)| *n < layer);
            let mut want = vec![0u64; g.nodes() * w];
            fixpoint(&g, w, &mut want, &s);
            for workers in [2usize, 16, 64] {
                let mut got = vec![0u64; g.nodes() * w];
                let o = MaskWalk {
                    workers,
                    small_level: 0,
                };
                walk(&g, w, &mut got, &s, o);
                assert!(got == want, "{w} words, {workers} workers");
            }
        }
    }

    /// The small-level cutoff decides which levels go to the pool: none under
    /// `usize::MAX`, every one under 0, and with the default only levels of
    /// 1000 nodes or more.
    #[test]
    fn small_levels_stay_on_the_calling_thread() {
        let gs = graphs();
        let (_, chain) = gs.iter().find(|(n, _)| *n == "deep chain").unwrap();
        let (_, hub) = gs.iter().find(|(n, _)| *n == "hub out and in").unwrap();
        let s = [(0u32, 1u64)];
        let run = |g: &Graph, small_level| {
            let mut m = vec![0u64; g.nodes()];
            let o = MaskWalk {
                workers: 4,
                small_level,
            };
            gatling_mask_walk(g.csr(), &mut m, &s, o)
        };
        let st = run(chain, usize::MAX);
        assert_eq!(st.levels, 4999);
        assert_eq!(st.pool_levels, 0);
        let st = run(chain, 0);
        assert_eq!(st.pool_levels, st.levels);
        // the chain's levels are one node: none reaches the default cutoff
        assert_eq!(run(chain, SMALL_LEVEL).pool_levels, 0);
        // the hub: 0, then its 4999 leaves (to the pool), then 0 again, which
        // grows nothing
        let st = run(hub, SMALL_LEVEL);
        assert_eq!((st.levels, st.pool_levels), (2, 1));
        assert_eq!(st.grown, 5000);
    }

    fn walk_pull(
        g: &Graph,
        t: &Graph,
        w: usize,
        masks: &mut [u64],
        s: &[(u32, Vec<u64>)],
        o: MaskWalk,
    ) -> WalkStats {
        if w == 1 {
            let s: Vec<(u32, u64)> = s.iter().map(|(n, m)| (*n, m[0])).collect();
            gatling_mask_walk_pull(g.csr(), t.csr(), masks, &s, o)
        } else {
            let s: Vec<(u32, &[u64])> = s.iter().map(|(n, m)| (*n, &m[..])).collect();
            gatling_mask_walk_words_pull(g.csr(), t.csr(), w, masks, &s, o)
        }
    }

    /// A random graph of `n` nodes and about `deg` out-edges per node: wide
    /// enough that its middle levels pull.
    fn wide(seed: u64, n: usize, deg: usize) -> Graph {
        let mut r = Mix(seed);
        let mut e = Vec::new();
        for u in 0..n {
            for _ in 0..r.below(2 * deg) {
                e.push((u as u32, r.below(n) as u32));
            }
        }
        Graph::of(n, &e)
    }

    /// With the transpose, the walk pulls on wide levels, and the masks are
    /// still the plain fixpoint's, byte for byte, on every graph, for one
    /// word and three, for 1, 2, 16 and 64 workers and every small-level
    /// cutoff.
    #[test]
    fn pulling_gives_the_fixpoint_s_masks_for_any_worker_count() {
        let mut r = Mix(29);
        let mut gs = graphs();
        gs.push(("wide", wide(31, 6000, 8)));
        gs.push(("wide and dense", wide(37, 3000, 40)));
        for (name, g) in gs {
            let t = g.transpose();
            for w in [1usize, 3] {
                for count in [1usize, 5, 64, 200] {
                    let s = seeds(&mut r, g.nodes(), w, count);
                    let mut want = vec![0u64; g.nodes() * w];
                    fixpoint(&g, w, &mut want, &s);
                    for workers in [1usize, 2, 16, 64] {
                        for small_level in [0usize, SMALL_LEVEL, usize::MAX] {
                            let mut got = vec![0u64; g.nodes() * w];
                            let o = MaskWalk {
                                workers,
                                small_level,
                            };
                            walk_pull(&g, &t, w, &mut got, &s, o);
                            assert!(
                                got == want,
                                "{name}: {w} words, {count} seeds, {workers} workers, small level {small_level}"
                            );
                        }
                    }
                }
            }
        }
    }

    /// On a wide graph the middle levels pull and the first and last push;
    /// the levels are the ones of the walk that only pushes (each level grows
    /// the same nodes by the same bits).
    #[test]
    fn wide_levels_pull_and_narrow_ones_push() {
        let g = wide(41, 20_000, 8);
        let t = g.transpose();
        for (w, s) in [
            (1usize, vec![(0u32, vec![1u64])]),
            (2, vec![(0, vec![1, 1 << 63])]),
        ] {
            for workers in [1usize, 4] {
                let o = MaskWalk {
                    workers,
                    small_level: 0,
                };
                let mut pushed = vec![0u64; g.nodes() * w];
                let a = walk(&g, w, &mut pushed, &s, o);
                let mut pulled = vec![0u64; g.nodes() * w];
                let b = walk_pull(&g, &t, w, &mut pulled, &s, o);
                assert!(pulled == pushed, "{w} words, {workers} workers");
                assert_eq!(a.pull_levels, 0);
                assert!(
                    b.pull_levels > 0 && b.pull_levels < b.levels,
                    "{w} words, {workers} workers: {b:?}"
                );
                assert_eq!(a.levels, b.levels, "{w} words, {workers} workers");
            }
        }
    }

    /// A pulling walk over a column an earlier walk gave, with new seeds,
    /// gives the walk of all seeds.
    #[test]
    fn a_second_pulling_walk_adds_its_seeds_to_the_first_s() {
        let mut r = Mix(43);
        let g = wide(47, 6000, 8);
        let t = g.transpose();
        for w in [1usize, 2] {
            let a = seeds(&mut r, g.nodes(), w, 20);
            let b = seeds(&mut r, g.nodes(), w, 20);
            let mut want = vec![0u64; g.nodes() * w];
            let both: Vec<_> = a.iter().chain(&b).cloned().collect();
            fixpoint(&g, w, &mut want, &both);
            let mut got = vec![0u64; g.nodes() * w];
            let o = MaskWalk {
                workers: 4,
                small_level: 0,
            };
            walk_pull(&g, &t, w, &mut got, &a, o);
            walk_pull(&g, &t, w, &mut got, &b, o);
            assert!(got == want, "{w} words");
        }
    }

    /// A transpose with another node or edge count is refused.
    #[test]
    #[should_panic]
    fn a_transpose_of_another_shape_is_refused() {
        let g = Graph::of(3, &[(0, 1), (1, 2)]);
        let t = Graph::of(3, &[(1, 0)]);
        let mut m = vec![0u64; 3];
        gatling_mask_walk_pull(g.csr(), t.csr(), &mut m, &[(0, 1)], MaskWalk::default());
    }

    /// The fixpoint where edge `j` passes only the bits of its set.
    fn fixpoint_sets(
        g: &Graph,
        w: usize,
        (edge_set, set_words): (&[u32], &[u64]),
        masks: &mut [u64],
        seeds: &[(u32, Vec<u64>)],
    ) {
        for (s, m) in seeds {
            let at = *s as usize * w;
            for (x, &b) in masks[at..at + w].iter_mut().zip(m) {
                *x |= b;
            }
        }
        loop {
            let mut changed = false;
            for u in 0..g.nodes() {
                for e in g.offsets[u]..g.offsets[u + 1] {
                    let v = g.targets[e as usize] as usize;
                    let set = edge_set[e as usize] as usize;
                    for i in 0..w {
                        let add = masks[u * w + i] & set_words[set * w + i] & !masks[v * w + i];
                        if add != 0 {
                            masks[v * w + i] |= add;
                            changed = true;
                        }
                    }
                }
            }
            if !changed {
                return;
            }
        }
    }

    /// Sets for a graph's edges: `count` sets of `w` random words, most bits
    /// set so the walk goes far, set 0 every bit; a set per edge.
    fn edge_sets(r: &mut Mix, g: &Graph, w: usize, count: usize) -> (Vec<u32>, Vec<u64>) {
        let mut words = vec![u64::MAX; w];
        for _ in 1..count {
            for _ in 0..w {
                words.push(r.next() | r.next());
            }
        }
        let edge_set = (0..g.targets.len())
            .map(|_| r.below(count) as u32)
            .collect();
        (edge_set, words)
    }

    /// Through edge sets the masks are the plain fixpoint's with each edge's
    /// set ANDed in, byte for byte, on every graph, for one word and three,
    /// for 1, 2, 16 and 64 workers, with the pool on every level, on none,
    /// and on the levels of 1000 nodes or more.
    #[test]
    fn through_edge_sets_the_masks_are_the_fixpoint_s_for_any_worker_count() {
        let mut r = Mix(13);
        for (name, g) in graphs() {
            for w in [1usize, 3] {
                let (edge_set, set_words) = edge_sets(&mut r, &g, w, 9);
                for count in [5usize, 200] {
                    let s = seeds(&mut r, g.nodes(), w, count);
                    let mut want = vec![0u64; g.nodes() * w];
                    fixpoint_sets(&g, w, (&edge_set, &set_words), &mut want, &s);
                    let seeds: Vec<(u32, &[u64])> = s.iter().map(|(n, m)| (*n, &m[..])).collect();
                    for workers in [1usize, 2, 16, 64] {
                        for small_level in [0usize, SMALL_LEVEL, usize::MAX] {
                            let mut got = vec![0u64; g.nodes() * w];
                            let o = MaskWalk {
                                workers,
                                small_level,
                            };
                            let sets = EdgeSets::new(&edge_set, &set_words, w);
                            gatling_mask_walk_sets(g.csr(), sets, &mut got, &seeds, o);
                            assert!(
                                got == want,
                                "{name}: {w} words, {count} seeds, {workers} workers, small level {small_level}"
                            );
                        }
                    }
                }
            }
        }
    }

    /// Sets that pass every bit give the walk without sets, stats and all.
    #[test]
    fn sets_that_pass_every_bit_are_the_walk_without_sets() {
        let mut r = Mix(17);
        for (name, g) in graphs() {
            let w = 2;
            let s = seeds(&mut r, g.nodes(), w, 50);
            let seeds: Vec<(u32, &[u64])> = s.iter().map(|(n, m)| (*n, &m[..])).collect();
            let edge_set = vec![0u32; g.targets.len()];
            let set_words = vec![u64::MAX; w];
            let o = MaskWalk {
                workers: 4,
                small_level: 0,
            };
            let mut plain = vec![0u64; g.nodes() * w];
            let a = gatling_mask_walk_words(g.csr(), w, &mut plain, &seeds, o);
            let mut through = vec![0u64; g.nodes() * w];
            let sets = EdgeSets::new(&edge_set, &set_words, w);
            let b = gatling_mask_walk_sets(g.csr(), sets, &mut through, &seeds, o);
            assert!(through == plain, "{name}");
            // the levels are the same; on a pool level the pair and growth counts
            // depend on which worker's OR lands first
            assert_eq!(
                (a.levels, a.pool_levels),
                (b.levels, b.pool_levels),
                "{name}"
            );
        }
    }

    /// The condensed walk gives the plain fixpoint's masks on every graph,
    /// for one word and three.
    #[test]
    fn the_condensed_walk_gives_the_fixpoint_s_masks() {
        let mut r = Mix(19);
        for (name, g) in graphs() {
            let c = Condensed::new(g.csr());
            for w in [1usize, 3] {
                for count in [1usize, 5, 64, 200] {
                    let s = seeds(&mut r, g.nodes(), w, count);
                    let mut want = vec![0u64; g.nodes() * w];
                    fixpoint(&g, w, &mut want, &s);
                    let seeds: Vec<(u32, &[u64])> = s.iter().map(|(n, m)| (*n, &m[..])).collect();
                    let mut got = vec![0u64; g.nodes() * w];
                    c.walk(w, &mut got, &seeds);
                    assert!(got == want, "{name}: {w} words, {count} seeds");
                }
            }
        }
    }

    /// Every bit of the column flows in the condensed walk: on a column that
    /// is not a fixpoint it gives the fixpoint over the column and the seeds.
    #[test]
    fn the_condensed_walk_moves_every_bit_of_the_column() {
        let mut r = Mix(23);
        for (name, g) in graphs() {
            let w = 2;
            let mut column = vec![0u64; g.nodes() * w];
            for _ in 0..30 {
                let v = r.below(g.nodes());
                column[v * w + r.below(w)] |= 1 << r.below(64);
            }
            let s = seeds(&mut r, g.nodes(), w, 10);
            let mut want = column.clone();
            fixpoint(&g, w, &mut want, &s);
            let seeds: Vec<(u32, &[u64])> = s.iter().map(|(n, m)| (*n, &m[..])).collect();
            Condensed::new(g.csr()).walk(w, &mut column, &seeds);
            assert!(column == want, "{name}");
        }
    }

    /// The components: one per cycle, one per node of a chain, the edges
    /// going from a higher component to a lower one or inside one.
    #[test]
    fn the_components_are_the_cycles_and_rise_against_the_edges() {
        let gs = graphs();
        let of = |name: &str| &gs.iter().find(|(n, _)| *n == name).unwrap().1;
        for (name, want) in [
            ("ring", 1),
            ("ring, self-loops and a chord", 1),
            ("self-loops only", 200),
            ("hub out and in", 1),
            ("deep chain", 5000),
            ("deep cycle with shortcuts", 1),
            ("no edges", 100),
        ] {
            assert_eq!(Condensed::new(of(name).csr()).components(), want, "{name}");
        }
        for (name, g) in &gs {
            let c = Condensed::new(g.csr());
            for u in 0..g.nodes() {
                for e in g.offsets[u]..g.offsets[u + 1] {
                    let v = g.targets[e as usize];
                    assert!(
                        c.component(v) <= c.component(u as u32),
                        "{name}: edge {u} -> {v}"
                    );
                }
            }
        }
        // a chain of 300 000 nodes: no recursion, no stack to run out of
        let n = 300_000u32;
        let e: Vec<_> = (0..n - 1).map(|u| (u, u + 1)).collect();
        let g = Graph::of(n as usize, &e);
        let c = Condensed::new(g.csr());
        assert_eq!(c.components(), n as usize);
        let mut m = vec![0u64; n as usize];
        c.walk(1, &mut m, &[(0, &[1][..])]);
        assert!(m.iter().all(|&x| x == 1));
    }

    /// A seed that is not a node is refused.
    #[test]
    #[should_panic]
    fn a_seed_past_the_nodes_is_refused() {
        let g = Graph::of(3, &[(0, 1)]);
        let mut m = vec![0u64; 3];
        gatling_mask_walk(g.csr(), &mut m, &[(3, 1)], MaskWalk::default());
    }
}
