//! Coalescing mode for [`ChunkRevolver`], with **owned slots**, in safe code. (It replaced
//! the raw-pointer form on 2026-12-18: the same time on the old bench, oden and p1, and
//! 0.25 % more instructions for the whole bench process, one `Arc` per slot and one atomic
//! per slice.)
//!
//! Many variable-width payloads are packed into one slot; the slot goes back to the free
//! list when the LAST slice of it is dropped; [`ChunkRevolver::claim_slot`] blocks while
//! every slot is out, and that block is the pipeline's backpressure.
//!
//! Who owns a slot's bytes, at each step:
//! - FREE: the free list holds the slot's `Box<[u8]>`.
//! - FILLING: the reader's [`Filler`] holds it; [`Filler::writable`] is a plain sub-slice.
//! - PUBLISHED: an `Arc<Slot>` holds it, and every [`PackedSlice`] of it holds a clone of
//!   that `Arc`; [`PackedSlice::as_slice`] is a plain sub-slice of it.
//! - The last slice dropped drops the `Slot`, whose `Drop` puts the buffer back on the free
//!   list and wakes a blocked claim. A slice cannot be released twice or forgotten into a
//!   hang by a skipped call: dropping it is the release.
//!
//! Cost against the pointer form: one `Arc` allocation per published slot, one atomic per
//! slice dropped (the old `release_one` did one `fetch_sub`).

use std::mem;
use std::sync::{Arc, Condvar, Mutex};

use super::revolver::ChunkRevolver;

/// One unit of work: a variable-width slice of a published slot, owning a share of it.
///
/// Carries the packing metadata a caller needs to rebuild its own record for the payload
/// (znippy's `ChunkMeta`). The bytes live as long as any slice of the slot lives; dropping
/// the last one gives the slot back.
pub struct PackedSlice {
    /// Which slot the bytes live in (for counters and logs).
    pub slot_id: u32,
    slot: Arc<Slot>,
    start: usize,
    /// Length of this slice in bytes.
    pub len: usize,
    /// Caller-defined: the sink should pass the bytes through untouched.
    pub skip: bool,
    /// Caller-defined: index of the input this slice came from.
    pub file_index: u64,
    /// Caller-defined: byte offset of this slice within that input.
    pub fdata_offset: u64,
    /// Caller-defined: sequence number of this slice within that input.
    pub chunk_seq: u32,
}

impl PackedSlice {
    /// The slice's bytes, zero copy, straight out of the slot.
    pub fn as_slice(&self) -> &[u8] {
        &self.slot.buf[self.start..self.start + self.len]
    }
}

impl std::fmt::Debug for PackedSlice {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PackedSlice")
            .field("slot_id", &self.slot_id)
            .field("start", &self.start)
            .field("len", &self.len)
            .field("file_index", &self.file_index)
            .field("chunk_seq", &self.chunk_seq)
            .finish()
    }
}

/// A published slot: its bytes, and the free list it goes back to when dropped.
struct Slot {
    id: u32,
    buf: Box<[u8]>,
    home: Arc<FreeList>,
}

impl Drop for Slot {
    fn drop(&mut self) {
        self.home.push(self.id, mem::take(&mut self.buf));
    }
}

/// The free slots, their buffers in hand. A `Mutex<Vec<_>>` + `Condvar`: touched once per
/// slot (never per slice or byte), so the lock is uncontended, and the condvar is the
/// blocking claim.
struct FreeList {
    bufs: Mutex<Vec<(u32, Box<[u8]>)>>,
    ready: Condvar,
}

impl FreeList {
    fn push(&self, id: u32, buf: Box<[u8]>) {
        // A poisoned lock still holds a sound Vec: a slot is never lost to a panic elsewhere.
        let mut g = self.bufs.lock().unwrap_or_else(|p| p.into_inner());
        g.push((id, buf));
        drop(g);
        self.ready.notify_one();
    }

    fn try_pop(&self) -> Option<(u32, Box<[u8]>)> {
        self.bufs.lock().unwrap_or_else(|p| p.into_inner()).pop()
    }

    fn pop_blocking(&self) -> (u32, Box<[u8]>) {
        let mut g = self.bufs.lock().unwrap_or_else(|p| p.into_inner());
        loop {
            if let Some(slot) = g.pop() {
                return slot;
            }
            g = self.ready.wait(g).unwrap_or_else(|p| p.into_inner());
        }
    }
}

/// One committed slice, before its slot is published.
#[derive(Clone, Copy)]
struct Cut {
    start: usize,
    len: usize,
    skip: bool,
    file_index: u64,
    fdata_offset: u64,
    chunk_seq: u32,
}

/// The coalescing state of a [`ChunkRevolver`] built by
/// [`ChunkRevolver::with_coalescing`].
pub(super) struct Coalescing {
    slice_size: usize,
    num_slots: usize,
    free: Arc<FreeList>,
    /// Recycled `Vec<Cut>`s, one per slot in flight: the steady-state fill allocates none.
    scratch: Mutex<Vec<Vec<Cut>>>,
}

impl Coalescing {
    fn new(num_slots: usize, slot_size: usize, slice_size: usize) -> Self {
        let bufs = (0..num_slots as u32)
            .rev()
            .map(|id| (id, vec![0u8; slot_size].into_boxed_slice()))
            .collect();
        let cap = (slot_size / slice_size.max(1)).max(16);
        Self {
            slice_size,
            num_slots,
            free: Arc::new(FreeList {
                bufs: Mutex::new(bufs),
                ready: Condvar::new(),
            }),
            scratch: Mutex::new((0..num_slots).map(|_| Vec::with_capacity(cap)).collect()),
        }
    }

    fn take_scratch(&self) -> Vec<Cut> {
        self.scratch
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .pop()
            .unwrap_or_default()
    }

    fn give_scratch(&self, mut v: Vec<Cut>) {
        if v.capacity() == 0 {
            return;
        }
        v.clear();
        self.scratch
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .push(v);
    }
}

impl ChunkRevolver {
    /// Build a pool in **coalescing mode**: `num_slots` slots of `slot_size` bytes, into
    /// which the reader packs variable-width payloads. `slice_size` is the caller's cut
    /// granularity, only recorded ([`ChunkRevolver::slice_size`]).
    ///
    /// # Panics
    /// If `num_slots`, `slot_size` or `slice_size` is zero, or if `slice_size > slot_size`.
    pub fn with_coalescing(num_slots: usize, slot_size: usize, slice_size: usize) -> Self {
        assert!(
            num_slots > 0 && slot_size > 0 && slice_size > 0,
            "coalescing pool needs num_slots/slot_size/slice_size > 0"
        );
        assert!(
            slice_size <= slot_size,
            "slice_size {slice_size} exceeds slot_size {slot_size}: a slice must fit \
             contiguously in one slot"
        );
        assert!(
            u32::try_from(num_slots).is_ok(),
            "num_slots {num_slots} does not fit a u32 slot id"
        );
        Self::coalescing_pool(slot_size, Coalescing::new(num_slots, slot_size, slice_size))
    }

    /// The cut granularity this pool was planned with.
    ///
    /// # Panics
    /// If the pool is not in coalescing mode.
    pub fn slice_size(&self) -> usize {
        self.coalescing().slice_size
    }

    /// Number of coalescing slots.
    ///
    /// # Panics
    /// If the pool is not in coalescing mode.
    pub fn num_slots(&self) -> usize {
        self.coalescing().num_slots
    }

    /// Reader: claim a free slot to fill. **Blocks** until one is free: the pipeline's
    /// backpressure. A slot comes back when the last slice of it is dropped; a caller that
    /// keeps every slice forever blocks here forever.
    ///
    /// # Panics
    /// If the pool is not in coalescing mode.
    pub fn claim_slot(&self) -> Option<Filler<'_>> {
        let (slot_id, buf) = self.coalescing().free.pop_blocking();
        Some(self.filler_for(slot_id, buf))
    }

    /// Non-blocking claim: `None` when every slot is in flight.
    ///
    /// # Panics
    /// If the pool is not in coalescing mode.
    pub fn try_claim_slot(&self) -> Option<Filler<'_>> {
        let (slot_id, buf) = self.coalescing().free.try_pop()?;
        Some(self.filler_for(slot_id, buf))
    }

    fn filler_for(&self, slot_id: u32, buf: Box<[u8]>) -> Filler<'_> {
        Filler {
            pool: self,
            slot_id,
            buf,
            cursor: 0,
            cuts: self.coalescing().take_scratch(),
            published: false,
        }
    }
}

/// Reader-side handle for filling one claimed slot: it owns the slot's bytes until
/// [`publish_into`](Filler::publish_into) / [`publish`](Filler::publish) hands them to the
/// slices. Dropped without publishing, it gives the slot back.
pub struct Filler<'a> {
    pool: &'a ChunkRevolver,
    slot_id: u32,
    buf: Box<[u8]>,
    cursor: usize,
    cuts: Vec<Cut>,
    published: bool,
}

impl Filler<'_> {
    /// The slot being filled.
    pub fn slot_id(&self) -> u32 {
        self.slot_id
    }

    /// Bytes of free space left in the slot.
    pub fn remaining(&self) -> usize {
        self.buf.len() - self.cursor
    }

    /// Number of slices committed so far.
    pub fn committed(&self) -> usize {
        self.cuts.len()
    }

    /// Writable view at the cursor, up to `max` bytes (clamped to
    /// [`remaining`](Filler::remaining)). The reader reads payload bytes straight into it.
    pub fn writable(&mut self, max: usize) -> &mut [u8] {
        let n = max.min(self.remaining());
        &mut self.buf[self.cursor..self.cursor + n]
    }

    /// Commit the `len` bytes just written at the cursor as one slice and advance the
    /// cursor. The metadata goes onto the resulting [`PackedSlice`] as given.
    ///
    /// # Panics
    /// If `len` is more than [`remaining`](Filler::remaining).
    pub fn commit_slice(
        &mut self,
        len: usize,
        skip: bool,
        file_index: u64,
        fdata_offset: u64,
        chunk_seq: u32,
    ) {
        assert!(
            len <= self.remaining(),
            "commit_slice({len}) exceeds the {} bytes left in slot {}",
            self.remaining(),
            self.slot_id
        );
        self.cuts.push(Cut {
            start: self.cursor,
            len,
            skip,
            file_index,
            fdata_offset,
            chunk_seq,
        });
        self.cursor += len;
    }

    /// Publish the slot into a caller-owned buffer: the committed slices are appended to
    /// `out`, each owning a share of the slot; returns how many. An empty slot goes back to
    /// the free list at once and appends nothing. The `Filler`'s own buffer is recycled.
    pub fn publish_into(mut self, out: &mut Vec<PackedSlice>) -> usize {
        let cuts = mem::take(&mut self.cuts);
        let n = cuts.len();
        if n > 0 {
            let slot = Arc::new(Slot {
                id: self.slot_id,
                buf: mem::take(&mut self.buf),
                home: Arc::clone(&self.pool.coalescing().free),
            });
            out.extend(cuts.iter().map(|c| PackedSlice {
                slot_id: self.slot_id,
                slot: Arc::clone(&slot),
                start: c.start,
                len: c.len,
                skip: c.skip,
                file_index: c.file_index,
                fdata_offset: c.fdata_offset,
                chunk_seq: c.chunk_seq,
            }));
            self.published = true;
        }
        self.pool.coalescing().give_scratch(cuts);
        n
    }

    /// Publish the slot and return the slices as a fresh `Vec` (prefer
    /// [`publish_into`](Filler::publish_into) on a hot path).
    #[must_use = "the published slices are the work; dropping them gives the slot back unread"]
    pub fn publish(self) -> Vec<PackedSlice> {
        let mut out = Vec::new();
        self.publish_into(&mut out);
        out
    }
}

impl Drop for Filler<'_> {
    fn drop(&mut self) {
        let c = self.pool.coalescing();
        if !self.published {
            // Nothing was handed to a worker: the slot is free the moment the reader lets
            // go of it (a panic or an early `?` in the reader loses no slot).
            c.free.push(self.slot_id, mem::take(&mut self.buf));
        }
        c.give_scratch(mem::take(&mut self.cuts));
    }
}
