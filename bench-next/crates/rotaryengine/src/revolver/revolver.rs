use super::coalesce::Coalescing;
use super::ring::{ChunkQueue, RingBuffer};
use std::ops::{Deref, DerefMut};

/// A slot leased from the revolver.
/// Carries `ring_nr` + `index` so it can be returned to the correct ring.
pub struct Chunk<'a> {
    pub ring_nr: u8,
    pub index: u64,
    pub data: &'a mut [u8],
}

impl<'a> Deref for Chunk<'a> {
    type Target = [u8];
    fn deref(&self) -> &[u8] {
        self.data
    }
}
impl<'a> DerefMut for Chunk<'a> {
    fn deref_mut(&mut self) -> &mut [u8] {
        self.data
    }
}

/// Zero-allocation slot pool for a 1-reader / N-worker pipeline.
///
/// Memory layout: one contiguous `Box<[u8]>` per worker ring.
/// Each ring owns `chunks_per_ring` fixed-size slots and a free-list ring buffer.
///
/// # Usage
///
/// ```text
/// let mut rev = ChunkRevolver::new(chunk_size, total_chunks, num_workers);
///
/// loop {
///     let mut chunk = loop {
///         if let Some(c) = rev.try_get_chunk() { break c; }
///         let (rn, idx) = rx_return.recv().unwrap();
///         rev.return_chunk(rn, idx);
///     };
///     read_into(&mut *chunk);
///     let (ring_nr, index) = (chunk.ring_nr, chunk.index);
///     process(&chunk);
///     rev.return_chunk(ring_nr, index);
/// }
/// ```
///
/// A slot is borrowed from the pool (`Chunk<'_>`), so it is read where it was
/// filled; a pool whose slots go to other threads is the coalescing mode.
pub struct ChunkRevolver {
    chunk_size: usize,
    rings: Vec<RingBuffer>,
    memory_blocks: Vec<Box<[u8]>>,
    next_ring: usize,
    /// `Some` only for a pool built by [`ChunkRevolver::with_coalescing`] — the
    /// ref-counted shared-slot mode (see [`super::coalesce`]). `None` leaves
    /// every method below behaving exactly as it did before the mode existed.
    coalesce: Option<Coalescing>,
}

impl ChunkRevolver {
    /// Create a new revolver.
    ///
    /// - `chunk_size`:    bytes per slot (fixed, padded if needed)
    /// - `total_chunks`:  total number of pre-allocated slots across all rings
    /// - `num_workers`:   number of worker threads (= number of rings)
    pub fn new(chunk_size: usize, total_chunks: usize, num_workers: usize) -> Self {
        let safe_workers = num_workers.min(total_chunks);
        let chunks_per_ring = total_chunks / safe_workers;

        let mut rings = Vec::with_capacity(safe_workers);
        let mut memory_blocks = Vec::with_capacity(safe_workers);

        for _ in 0..safe_workers {
            let mut ring = RingBuffer::new(chunks_per_ring);
            for i in 0..chunks_per_ring {
                ring.push(i as u64).expect("init ring overflow");
            }
            rings.push(ring);
            memory_blocks.push(vec![0u8; chunks_per_ring * chunk_size].into_boxed_slice());
        }

        Self {
            chunk_size,
            rings,
            memory_blocks,
            next_ring: 0,
            coalesce: None,
        }
    }

    /// A pool with no fixed slots, in coalescing mode: the coalescing state owns the
    /// slots' memory itself (the owned-slot form), so [`ChunkRevolver::try_get_chunk`]
    /// on it is always `None`.
    pub(super) fn coalescing_pool(chunk_size: usize, coalesce: Coalescing) -> Self {
        Self {
            chunk_size,
            rings: Vec::new(),
            memory_blocks: Vec::new(),
            next_ring: 0,
            coalesce: Some(coalesce),
        }
    }

    /// The coalescing state, or a clear panic if this pool is not in that mode.
    pub(super) fn coalescing(&self) -> &Coalescing {
        self.coalesce.as_ref().expect(
            "this ChunkRevolver is in fixed-slot mode — build it with \
             ChunkRevolver::with_coalescing(..) to use the coalescing API",
        )
    }

    /// Whether this pool is in coalescing mode.
    pub fn is_coalescing(&self) -> bool {
        self.coalesce.is_some()
    }

    pub fn chunk_size(&self) -> usize {
        self.chunk_size
    }

    pub fn num_rings(&self) -> usize {
        self.rings.len()
    }

    /// Try to lease a free slot, rotating through rings round-robin.
    /// Returns `None` if every slot is currently in-flight.
    pub fn try_get_chunk(&mut self) -> Option<Chunk<'_>> {
        let n = self.rings.len();
        for i in 0..n {
            let rn = (self.next_ring + i) % n;
            if let Some(index) = self.rings[rn].pop() {
                let offset = index as usize * self.chunk_size;
                let data = &mut self.memory_blocks[rn][offset..offset + self.chunk_size];
                self.next_ring = (rn + 1) % n;
                return Some(Chunk {
                    ring_nr: rn as u8,
                    index,
                    data,
                });
            }
        }
        None
    }

    /// Return a finished slot to its ring so the reader can reuse it.
    pub fn return_chunk(&mut self, ring_nr: u8, index: u64) {
        debug_assert!(
            self.coalesce.is_none(),
            "return_chunk on a coalescing pool — its slots are released by their \
             slices, and the rings own nothing to return to"
        );
        self.rings[ring_nr as usize]
            .push(index)
            .expect("ring overflow on return — double return?");
    }
}
