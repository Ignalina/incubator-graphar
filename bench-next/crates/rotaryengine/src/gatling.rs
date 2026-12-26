//! Gatling — generic no-barrier worker-pool streaming engine.
//!
//! Extracted from katana-osm's `xml_to_pbf_bz2` (the pipeline behind its planet /
//! Sweden benchmarks). The engine carries **no** codec / format knowledge — the
//! caller plugs in a codec (how to split and transform) and a sink (how to consume
//! the output in order).
//!
//! # Two modes
//!
//! ## Byte mode ([`run`])
//! Use when workers produce raw bytes that need reassembly (e.g. bz2 decode → XML).
//! - [`Codec`] splits input into segments and decodes each → `Vec<u8>`.
//! - [`Sink`] receives assembled, boundary-aligned byte slices.
//! - Collector concatenates decoded segments, finds a safe boundary via
//!   [`Sink::safe_end`], then calls [`Sink::process`].
//!
//! ```text
//! Reader → Main(split) → N Workers(decode→bytes) → Collector(assemble+safe_end) → Sink
//! ```
//!
//! ## Typed mode ([`run_typed`])
//! Use when workers produce fully-processed output that needs no reassembly
//! (e.g. VTD-parse raw XML → parsed records, or any transform where `split` already
//! guarantees logical boundaries between segments).
//! - [`TypedCodec`] splits input and transforms each segment → `Self::Output`.
//! - [`TypedSink`] receives each segment's output individually, in stream order.
//! - Collector is trivial: just delivers outputs in order, no assembly, no carry.
//!
//! ```text
//! Reader → Main(split) → N Workers(transform→T) → Collector(forward in order) → TypedSink
//! ```
//!
//! # One run, both modes
//! The two modes are one [`Rotary`]: the splitter (on the calling thread), the reader and the
//! collector sit beside the N workers, each on a thread for itself. A panic in any of them stops
//! the run and goes on in the caller. An error of the sink stops it too, and is returned.
//!
//! # Properties (both modes)
//! - **Zero-copy input:** bytes stay in the slot; workers read it there.
//! - **No barrier:** slot N+1 is split and dispatched while slot N is still processing.
//! - **Carry in headroom:** unconsumed tail from `split` is prepended to next chunk.

// No `unsafe` in this file nor in its child modules (`io`, `ordered`, the slot pool
// `revolver`, which has owned slots since 2026-12-18).
#![forbid(unsafe_code)]

use std::io::Read;
use std::sync::mpsc::{self, Receiver, SyncSender, TryRecvError};
use std::sync::{Arc, Mutex, MutexGuard};

use anyhow::{Error, Result, anyhow};

use crate::rotary::{self, Notes, Rotary, Turn};

/// Async-I/O sibling of this engine — a no-barrier, bounded, ordered async task
/// pool for **I/O-bound** work (S3 PUT/GET fan-out, etc.), as opposed to the
/// **CPU-bound** thread pool [`run`]/[`run_typed`] of this module. See
/// [`io`](mod@io) for the substrate-difference rationale.
#[path = "gatling_io.rs"]
pub mod io;

/// Item-oriented sibling of this engine — an **ordered streaming-sink** gatling
/// for a labelled-discrete-entry pipeline (e.g. znippy-compress). The caller stays
/// the producer (yields `(Label, Input)` items, pulled lazily under backpressure);
/// N workers run a `map`; outputs stream to a [`ordered::OrderedSink`] in producer
/// order through a **bounded** reorder buffer. See [`ordered`](mod@ordered).
#[path = "gatling_ordered.rs"]
pub mod ordered;

/// Zero-allocation **slot pool** variant — the buffer substrate the streaming
/// [`run`]/[`run_typed`] engine fans over: one reader fills pre-allocated
/// slots, N workers read slices of them zero copy (the coalescing mode). Folded in from the former top-level
/// `chunk_revolver` module (still re-exported crate-root as `chunk_revolver` for
/// API compatibility). See [`revolver`](mod@revolver).
#[path = "revolver/mod.rs"]
pub mod revolver;

/// Result of splitting a compressed buffer into independent decode units.
pub struct Split<S> {
    /// One descriptor per decode unit, in stream order.
    pub segments: Vec<S>,
    /// Number of bytes consumed from the input slice; the remainder becomes carry.
    pub consumed: usize,
}

/// Decompressor plug-in. `Seg` is an opaque, `Copy` per-unit descriptor (e.g. a
/// bz2 bit range) computed by `split` and handed back to `decode`.
pub trait Codec: Sync {
    /// Per-decode-unit descriptor. Must be cheap to copy and `Send`.
    type Seg: Send + Copy + 'static;

    /// Find independent decode units in `data`. Return `None` when no complete
    /// unit is available yet (the caller grows the carry and retries next chunk).
    /// `is_last` is true for the final chunk of the stream.
    fn split(&self, data: &[u8], n_workers: usize, is_last: bool) -> Option<Split<Self::Seg>>;

    /// Decode one unit of `data` into its uncompressed bytes.
    fn decode(&self, data: &[u8], seg: &Self::Seg) -> Vec<u8>;
}

/// Consumer plug-in. Methods run on the engine's single collector thread, so a
/// `Sink` may safely own mutable state and fan work out to its own writer thread.
pub trait Sink: Send {
    /// Largest prefix length of `assembled` (decoded bytes) that ends on a safe
    /// boundary (e.g. the end of an XML element). Return `0` if none yet; return
    /// `assembled.len()` when `is_last` to flush everything.
    fn safe_end(&self, assembled: &[u8], is_last: bool) -> usize;

    /// Process one contiguous decoded run, already cut at a safe boundary.
    fn process(&mut self, bytes: &[u8]) -> Result<()>;
}

// ── Typed mode traits ───────────────────────────────────────────────────────

/// Transform plug-in for typed mode. Workers call [`TypedCodec::transform`] to
/// produce an arbitrary output type per segment. `split` must ensure each segment
/// is logically self-contained (e.g. cut at XML element boundaries) — the collector
/// will NOT reassemble segments; each output is forwarded individually.
pub trait TypedCodec: Sync {
    /// Per-segment descriptor (e.g. a `(usize, usize)` byte range within the chunk).
    type Seg: Send + Copy + 'static;

    /// Fully-processed output produced by one worker for one segment.
    type Output: Send + 'static;

    /// Find segment boundaries in `data`. Each segment must be logically complete
    /// (no partial elements spanning segments). `consumed` = bytes up to the last
    /// safe boundary; remainder becomes carry for next chunk.
    fn split(&self, data: &[u8], n_workers: usize, is_last: bool) -> Option<Split<Self::Seg>>;

    /// Transform one segment of `data` into typed output. Called on N worker
    /// threads in parallel. `data` is the full slot slice (carry + read);
    /// use `seg` to index into it.
    fn transform(&self, data: &[u8], seg: &Self::Seg) -> Self::Output;

    /// Called once on each worker thread after it has processed all of its
    /// segments, just before the thread exits. Lets a codec flush per-worker
    /// accumulated state (e.g. a partial row group carried across segments via
    /// thread-local storage) into the stream. The returned output, if any, is
    /// forwarded to the sink after all in-order segment outputs. Default: none.
    fn finish_worker(&self) -> Option<Self::Output> {
        None
    }
}

/// Consumer plug-in for typed mode. Receives each segment's output individually,
/// in strict stream order. The collector thread calls this — fan out to a writer
/// thread or batch internally as needed.
pub trait TypedSink<T>: Send {
    /// Process one segment's output. `is_last` is true for the final segment
    /// of the entire stream (not just the chunk).
    fn process(&mut self, output: T, is_last: bool) -> Result<()>;

    /// Called once after all segments have been processed. Default is no-op.
    fn finish(&mut self) -> Result<()> {
        Ok(())
    }
}

/// How a slot's backing memory is grown/faulted when the reader fills it.
///
/// Both modes lazily allocate slots (a small input still only ever touches one
/// slot); they differ only in how much of an *allocated* slot gets faulted.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum SlotFill {
    /// Grow the slot in blocks to exactly the bytes read, never faulting the
    /// unused tail. A 24 MB read into a 232 MB slot touches ~24 MB, not 232 MB.
    /// Best for small / single-chunk / partial-tail inputs. This is the default.
    #[default]
    Incremental,
    /// Size each slot to the full `carry_headroom + chunk_size` once, on first
    /// use, then reuse it across reads with no re-zeroing and no reallocation.
    /// The up-front fault is paid once and amortizes to ~zero over the many
    /// full chunks of a large (planet-scale) input. Best when nearly every
    /// chunk is full so the slot tail is never wasted.
    Big,
}

/// Engine tuning. `slot size = carry_headroom + chunk_size`.
pub struct Config {
    /// Compressed bytes read per slot.
    pub chunk_size: usize,
    /// Bytes reserved at the head of each slot for prepended carry.
    pub carry_headroom: usize,
    /// Slot-pool depth (slots in flight).
    pub ring_slots: usize,
    /// Bytes to prepend to the first chunk (e.g. a stream header already read).
    pub initial_carry: Vec<u8>,
    /// Slot memory-growth strategy. See [`SlotFill`].
    pub slot_fill: SlotFill,
}

// ── What the two modes differ in ────────────────────────────────────────────

/// How a stream is cut into segments, and what a worker makes of one.
trait Mode: Sync {
    type Seg: Send + Copy;
    type Output: Send;

    fn split(&self, data: &[u8], n_workers: usize, is_last: bool) -> Option<Split<Self::Seg>>;

    fn make(&self, data: &[u8], seg: &Self::Seg) -> Self::Output;

    /// What a worker still has when no segment is left for it.
    fn rest(&self) -> Option<Self::Output> {
        None
    }
}

/// What becomes of the outputs, on the collecting seat.
trait Collect<T>: Send {
    /// The outputs of one chunk in the order of its segments; the chunks come in stream order.
    fn chunk(&mut self, outputs: Vec<Option<T>>, is_last: bool) -> Result<()>;

    /// All chunks have come. `rests` are the last outputs of the workers.
    fn end(&mut self, rests: Vec<T>) -> Result<()>;
}

/// Byte mode.
struct Decode<C>(C);

impl<C: Codec> Mode for Decode<C> {
    type Seg = C::Seg;
    type Output = Vec<u8>;

    fn split(&self, data: &[u8], n_workers: usize, is_last: bool) -> Option<Split<C::Seg>> {
        self.0.split(data, n_workers, is_last)
    }

    fn make(&self, data: &[u8], seg: &C::Seg) -> Vec<u8> {
        self.0.decode(data, seg)
    }
}

/// The outputs of byte mode become one run of bytes, cut at the sink's safe boundaries.
struct Assemble<'a, S> {
    sink: &'a mut S,
    carry: Vec<u8>,
}

impl<S: Sink> Collect<Vec<u8>> for Assemble<'_, S> {
    fn chunk(&mut self, outputs: Vec<Option<Vec<u8>>>, is_last: bool) -> Result<()> {
        let mut buf = std::mem::take(&mut self.carry);
        for bytes in outputs.into_iter().flatten() {
            buf.extend_from_slice(&bytes);
        }
        let safe = self.sink.safe_end(&buf, is_last);
        if safe == 0 {
            self.carry = buf;
            return Ok(());
        }
        self.carry = buf[safe..].to_vec();
        buf.truncate(safe);
        self.sink.process(&buf)
    }

    fn end(&mut self, _rests: Vec<Vec<u8>>) -> Result<()> {
        if self.carry.is_empty() {
            return Ok(());
        }
        self.sink.process(&self.carry)
    }
}

/// Typed mode.
struct Transform<C>(C);

impl<C: TypedCodec> Mode for Transform<C> {
    type Seg = C::Seg;
    type Output = C::Output;

    fn split(&self, data: &[u8], n_workers: usize, is_last: bool) -> Option<Split<C::Seg>> {
        self.0.split(data, n_workers, is_last)
    }

    fn make(&self, data: &[u8], seg: &C::Seg) -> C::Output {
        self.0.transform(data, seg)
    }

    fn rest(&self) -> Option<C::Output> {
        self.0.finish_worker()
    }
}

/// The outputs of typed mode go to the sink one by one, in order.
struct Forward<'a, S>(&'a mut S);

impl<T, S: TypedSink<T>> Collect<T> for Forward<'_, S> {
    fn chunk(&mut self, outputs: Vec<Option<T>>, is_last: bool) -> Result<()> {
        let n = outputs.len();
        for (i, output) in outputs.into_iter().enumerate() {
            if let Some(val) = output {
                self.0.process(val, is_last && i == n - 1)?;
            }
        }
        Ok(())
    }

    fn end(&mut self, rests: Vec<T>) -> Result<()> {
        for rest in rests {
            self.0.process(rest, false)?;
        }
        self.0.finish()
    }
}

// ── Internal message types ──────────────────────────────────────────────────

/// A slot the reader has filled, the bytes read into it, and whether the stream ends there.
type Filled = (Vec<u8>, usize, bool);

/// One segment of a chunk for a worker: the chunk's slot itself, shared (`Arc`, no byte
/// copied), and where in it the data lies. The worker drops its share before it sends its
/// result, so the collector holds the last one when a chunk's last result comes and takes
/// the slot back whole for the pool ([`take_back`]).
struct WorkItem<S> {
    chunk_id: u64,
    seg_id: usize,
    slot: Arc<Vec<u8>>,
    data: std::ops::Range<usize>,
    seg: S,
}

struct InFlight<T> {
    chunk_id: u64,
    slot: Arc<Vec<u8>>,
    n_segments: usize,
    results: Vec<Option<T>>,
    done: usize,
    is_last: bool,
}

enum Msg<T> {
    New(InFlight<T>),
    /// The output of segment `.1` of chunk `.0`.
    Result(u64, usize, T),
    /// What a worker still had at its end, for the sink after all ordered outputs.
    Rest(T),
}

// ── Engine ──────────────────────────────────────────────────────────────────

/// Hand a buffer back to the reader's slot pool. NEVER blocks.
///
/// The pool channel holds `ring_slots` buffers, but more than `ring_slots` can be in
/// circulation: when the carry outgrows `carry_headroom`, the main thread copies
/// `carry ++ read` into a dedicated `combined` buffer and returns the slot at once, and
/// the collector later returns `combined` too, so every such chunk adds one buffer.
/// With a blocking `send` the pool then fills, and the collector (returning a finished
/// slot), the main thread (returning a slot) and the reader (waiting on the full
/// `filled` channel, so never taking from the pool) wait on each other for ever. A bz2
/// split with few workers hits it on every chunk: the carried last segment is about
/// `chunk / n_workers` (200 MB / 3 workers = 67 MB, over the 32 MB headroom), and a
/// 4-core Sweden cut of the planet stopped at 4.6 GB read, every thread in a futex wait.
///
/// A full pool already holds `ring_slots` buffers, so the reader cannot starve:
/// dropping the surplus buffer here is safe and frees its memory.
fn recycle(pool: &mpsc::SyncSender<Vec<u8>>, buf: Vec<u8>) {
    let _ = pool.try_send(buf);
}

/// **A chunk's slot, whole again**, once all its segments are decoded. Every worker drops its
/// share of the slot before it sends its result, and the channel orders that drop before the
/// collector's receive, so the collector's share is the last; the loop is only for that order
/// as the atomics see it (it never turns in practice).
fn take_back(mut slot: Arc<Vec<u8>>) -> Vec<u8> {
    loop {
        match Arc::try_unwrap(slot) {
            Ok(bytes) => return bytes,
            Err(shared) => {
                slot = shared;
                std::thread::yield_now();
            }
        }
    }
}

/// Fill `slot` with up to `chunk_size` bytes read from `src`, placed at offset
/// `carry_headroom` (leaving the front free for a prepended carry). Returns the
/// number of bytes read.
///
/// The [`SlotFill`] mode controls how much slot memory gets faulted:
/// - [`SlotFill::Incremental`] grows the slot in blocks to exactly the bytes
///   read, never touching the unused tail — the win on small / partial inputs.
/// - [`SlotFill::Big`] sizes the slot to its full extent once and reuses it with
///   no re-zeroing or reallocation — the up-front fault amortizes over the many
///   full chunks of a planet-scale input.
///
/// For a full chunk (`got == chunk_size`) both modes touch the same region, so
/// large reads never regress regardless of mode.
///
/// Returns `(bytes_read, is_last)`. End-of-stream is detected precisely: a short
/// read means EOF was hit mid-chunk, and after a *full* chunk we peek one byte
/// past it — an empty peek means the stream ends exactly here (this is the last
/// chunk), while a peeked byte is stashed in `pending` as the next chunk's first
/// data byte. This flags `is_last` correctly even when the input length is an
/// exact multiple of `chunk_size` (where `got == chunk_size` on every read and no
/// trailing short read ever occurs). The one-byte peek costs nothing meaningful
/// and needs no extra slot, so it never deadlocks the pool.
fn fill_slot<R: Read>(
    src: &mut R,
    slot: &mut Vec<u8>,
    carry_headroom: usize,
    chunk_size: usize,
    fill: SlotFill,
    pending: &mut Option<u8>,
) -> (usize, bool) {
    // A byte peeked past the previous full chunk belongs at the front of this
    // chunk's data region.
    let prefill = pending.take();
    let got = match fill {
        SlotFill::Big => {
            let slot_size = carry_headroom + chunk_size;
            // Pay the fault once: a fresh slot is sized here; a recycled slot is
            // already full-length, so this is a no-op (no realloc, no re-zero).
            if slot.len() != slot_size {
                slot.resize(slot_size, 0);
            }
            let mut got = 0usize;
            if let Some(b) = prefill {
                slot[carry_headroom] = b;
                got = 1;
            }
            while got < chunk_size {
                match src.read(&mut slot[carry_headroom + got..slot_size]) {
                    Ok(0) => break,
                    Ok(k) => got += k,
                    Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
                    Err(_) => break,
                }
            }
            // Leave the slot full-length so the next reuse skips the resize.
            got
        }
        SlotFill::Incremental => {
            const READ_BLOCK: usize = 8 * 1024 * 1024;
            slot.clear();
            // Carry prefix: bytes [data_start..carry_headroom] are overwritten by
            // the prepended carry before use; [0..data_start] is never read.
            slot.resize(carry_headroom, 0);
            let mut got = 0usize;
            if let Some(b) = prefill {
                slot.push(b);
                got = 1;
            }
            while got < chunk_size {
                let want = READ_BLOCK.min(chunk_size - got);
                let base = slot.len();
                slot.resize(base + want, 0);
                match src.read(&mut slot[base..base + want]) {
                    Ok(0) => {
                        slot.truncate(base);
                        break;
                    }
                    Ok(k) => {
                        slot.truncate(base + k);
                        got += k;
                    }
                    Err(e) if e.kind() == std::io::ErrorKind::Interrupted => {
                        slot.truncate(base);
                        continue;
                    }
                    Err(_) => {
                        slot.truncate(base);
                        break;
                    }
                }
            }
            got
        }
    };

    // Determine end-of-stream. A short read already means EOF; after a full
    // chunk, probe one byte forward without losing it.
    let is_last = if got < chunk_size {
        true
    } else {
        let mut probe = [0u8; 1];
        loop {
            match src.read(&mut probe) {
                Ok(0) => break true,
                Ok(_) => {
                    *pending = Some(probe[0]);
                    break false;
                }
                Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
                Err(_) => break true,
            }
        }
    };

    (got, is_last)
}

/// Run the engine to completion over `reader`, driving `sink`.
///
/// `sink` is borrowed mutably for the duration; counts / outputs the consumer
/// accumulates are read from it after `run` returns (e.g. via a `finish` method
/// of your own). `codec` is shared across the decode workers.
pub fn run<C: Codec, S: Sink>(
    reader: impl Read + Send,
    codec: C,
    sink: &mut S,
    n_workers: usize,
    cfg: Config,
) -> Result<()> {
    let carry = Vec::new();
    let collect = Assemble { sink, carry };
    stream(reader, &Decode(codec), collect, n_workers, cfg)
}

/// Run the typed engine to completion. Workers call [`TypedCodec::transform`] to
/// produce arbitrary output per segment; the collector forwards each output to
/// `sink` in strict stream order (no byte assembly, no boundary logic).
///
/// Use this when `split` already guarantees logically-complete segments (e.g. cut
/// at XML element boundaries) and workers produce fully-processed typed output
/// (parsed records, encoded row groups, etc.).
pub fn run_typed<C: TypedCodec, S: TypedSink<C::Output>>(
    reader: impl Read + Send,
    codec: C,
    sink: &mut S,
    n_workers: usize,
    cfg: Config,
) -> Result<()> {
    stream(reader, &Transform(codec), Forward(sink), n_workers, cfg)
}

/// The seats beside the workers. The first one is on the calling thread.
const SPLITTER: usize = 0;
const READER: usize = 1;
const COLLECTOR: usize = 2;
const BESIDE: usize = 3;

fn stream<R: Read + Send, M: Mode, C: Collect<M::Output>>(
    reader: R,
    mode: &M,
    collect: C,
    n_workers: usize,
    cfg: Config,
) -> Result<()> {
    let n_workers = n_workers.max(1);
    assert!(
        cfg.initial_carry.len() <= cfg.carry_headroom,
        "initial_carry {} exceeds carry_headroom {}",
        cfg.initial_carry.len(),
        cfg.carry_headroom
    );
    let (slot_return_tx, slot_return_rx) = mpsc::sync_channel(cfg.ring_slots);
    let (filled_tx, filled_rx) = mpsc::sync_channel(cfg.ring_slots);
    let (work_tx, work_rx) = mpsc::sync_channel(n_workers * 2);
    let (collector_tx, collector_rx) = mpsc::sync_channel(n_workers * 4);
    let seat = |end: &ToCollector<M::Output>| Mutex::new(Some(end.clone()));
    let stream = Stream {
        turn: Turn::new(),
        mode,
        n_workers,
        chunk_size: cfg.chunk_size,
        carry_headroom: cfg.carry_headroom,
        ring_slots: cfg.ring_slots,
        slot_fill: cfg.slot_fill,
        splitter: Mutex::new(Some(Splitter {
            carry: cfg.initial_carry,
            filled: filled_rx,
            work: work_tx,
            in_flight: collector_tx.clone(),
            slots: slot_return_tx.clone(),
        })),
        reader: Mutex::new(Some((reader, slot_return_rx, filled_tx))),
        collector: Mutex::new(Some((collect, collector_rx, slot_return_tx.clone()))),
        work: Mutex::new(work_rx),
        results: (0..n_workers).map(|_| seat(&collector_tx)).collect(),
        wake_reader: Mutex::new(Some(slot_return_tx)),
        unsplit: Mutex::new(None),
    };
    drop(collector_tx);
    rotary::run_scoped(&stream, BESIDE, n_workers, &mut Notes::default())
}

/// One run over a stream. Each seat takes its ends of the channels when it begins and drops them
/// when it ends: by that the others see that nothing comes any more.
struct Stream<'a, R, M: Mode, C> {
    turn: Turn<Error>,
    mode: &'a M,
    n_workers: usize,
    chunk_size: usize,
    carry_headroom: usize,
    ring_slots: usize,
    slot_fill: SlotFill,
    splitter: Mutex<Option<Splitter<M>>>,
    reader: Mutex<Option<Reader<R>>>,
    collector: Mutex<Option<Collector<C, M::Output>>>,
    work: Mutex<Receiver<WorkItem<M::Seg>>>,
    /// The way of each worker to the collector.
    results: Vec<Mutex<Option<ToCollector<M::Output>>>>,
    /// A slot sent here wakes the reader when it waits for one. Dropped at the end of the
    /// splitter: a reader that waits after that sees that none comes any more.
    wake_reader: Mutex<Option<SyncSender<Vec<u8>>>>,
    /// The error of a stream that could not be cut any more. It is told at the end of the run: the
    /// chunks before that place still go to the sink.
    unsplit: Mutex<Option<Error>>,
}

/// The stream, the slots that come back, and the way of the filled ones to the splitter.
type Reader<R> = (R, Receiver<Vec<u8>>, SyncSender<Filled>);

type ToCollector<T> = SyncSender<Msg<T>>;

/// The collecting plug-in, the results that come to it, and the way of the slots to the reader.
type Collector<C, T> = (C, Receiver<Msg<T>>, SyncSender<Vec<u8>>);

struct Splitter<M: Mode> {
    carry: Vec<u8>,
    filled: Receiver<Filled>,
    work: SyncSender<WorkItem<M::Seg>>,
    in_flight: ToCollector<M::Output>,
    slots: SyncSender<Vec<u8>>,
}

fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(|p| p.into_inner())
}

impl<R: Read, M: Mode, C: Collect<M::Output>> Stream<'_, R, M, C> {
    /// Slots are allocated on demand, capped at `ring_slots`. A small input only
    /// ever touches one slot, so it never pays the full `ring_slots × slot_size`
    /// up front (a 5 MB file used to zero 6 × 232 MB = 1.4 GB before reading a byte).
    fn read(&self, mut src: R, slots: Receiver<Vec<u8>>, filled: SyncSender<Filled>) {
        let mut allocated = 0usize;
        let mut pending: Option<u8> = None;
        loop {
            // Reuse a recycled slot if one is waiting; else allocate a fresh
            // slot while under budget; else block for a slot to come back.
            let mut slot = match slots.try_recv() {
                Ok(slot) => slot,
                Err(TryRecvError::Empty) if allocated < self.ring_slots => {
                    allocated += 1;
                    Vec::with_capacity(self.carry_headroom + self.chunk_size)
                }
                Err(TryRecvError::Empty) => match slots.recv() {
                    Ok(slot) => slot,
                    Err(_) => return,
                },
                Err(TryRecvError::Disconnected) => return,
            };
            if self.turn.stopped() {
                return;
            }
            let (got, is_last) = fill_slot(
                &mut src,
                &mut slot,
                self.carry_headroom,
                self.chunk_size,
                self.slot_fill,
                &mut pending,
            );
            if filled.send((slot, got, is_last)).is_err() || is_last {
                return;
            }
        }
    }

    /// Prepend the carry, cut each chunk into segments, and hand them to the workers.
    fn split(&self, ends: Splitter<M>) {
        let Splitter {
            mut carry,
            filled,
            work,
            in_flight,
            slots,
        } = ends;
        // A zero-read chunk whose carry has not grown past the seed length means
        // the stream is finished (the carry holds only the prepended header).
        let carry_floor = carry.len();
        let mut chunk_id: u64 = 0;
        // Truncation/corruption guard. A well-formed stream never accumulates an
        // un-splittable carry larger than a few chunks (a single OSM element / bz2
        // block is < the headroom). If `split` keeps returning None while carry
        // grows without bound — the exact symptom of a truncated or zero-padded
        // input (e.g. an incomplete torrent download, whose un-fetched tail is a
        // sparse hole of zeros with no block magic) — bail loudly here instead of
        // growing the carry buffer to many GiB and hanging forever.
        let max_carry = self.chunk_size.saturating_mul(16).max(1 << 30);

        for (mut slot, read_len, is_last) in filled.iter() {
            if self.turn.stopped() {
                return;
            }
            if carry.len() > max_carry {
                *lock(&self.unsplit) = Some(anyhow!(
                    "gatling: no split boundary found across {} MiB of accumulated carry — \
                     the input stream is truncated or corrupt (e.g. an incomplete / zero-padded download)",
                    carry.len() >> 20
                ));
                return;
            }
            if read_len == 0 && carry.len() <= carry_floor {
                recycle(&slots, slot);
                return;
            }

            // Prepend the carry so the worker sees a single contiguous
            // `carry ++ read` slice. The common case fits in the slot's reserved
            // front headroom (zero-copy). When a single element/record spans
            // enough chunks that the carry outgrows the headroom (planet-scale
            // OSM: a run with no internal split boundary larger than the 32 MiB
            // headroom), fall back to a dedicated buffer sized to the actual
            // carry. The headroom is a fast-path optimization, not a hard cap on
            // element size.
            let headroom = self.carry_headroom;
            let (buf, data) = if carry.len() <= headroom {
                let start = headroom - carry.len();
                slot[start..headroom].copy_from_slice(&carry);
                (slot, start..headroom + read_len)
            } else {
                let mut combined = Vec::with_capacity(carry.len() + read_len);
                combined.extend_from_slice(&carry);
                combined.extend_from_slice(&slot[headroom..headroom + read_len]);
                // The read bytes are copied out; recycle the slot immediately.
                recycle(&slots, slot);
                let end = combined.len();
                (combined, 0..end)
            };

            let bytes = &buf[data.clone()];
            let split = self.mode.split(bytes, self.n_workers, is_last);
            carry.clear();
            carry.extend_from_slice(&bytes[split.as_ref().map_or(0, |s| s.consumed)..]);
            let Some(split) = split else {
                recycle(&slots, buf);
                if is_last {
                    return;
                }
                continue;
            };

            let n_segments = split.segments.len();
            let slot = Arc::new(buf);
            let new = Msg::New(InFlight {
                chunk_id,
                slot: Arc::clone(&slot),
                n_segments,
                results: (0..n_segments).map(|_| None).collect(),
                done: 0,
                is_last,
            });
            // the collector and the workers are gone only when the run has stopped
            if in_flight.send(new).is_err() {
                return;
            }
            for (seg_id, seg) in split.segments.into_iter().enumerate() {
                let item = WorkItem {
                    chunk_id,
                    seg_id,
                    slot: Arc::clone(&slot),
                    data: data.clone(),
                    seg,
                };
                if work.send(item).is_err() {
                    return;
                }
            }

            chunk_id += 1;
            if is_last {
                return;
            }
        }
    }

    /// Give the outputs of each chunk to the sink, strictly in stream order.
    fn collect(&self, ends: Collector<C, M::Output>) -> Result<()> {
        let (mut collect, from, slots) = ends;
        let mut in_flight: Vec<InFlight<M::Output>> = Vec::new();
        let mut next_id: u64 = 0;
        let mut rests = Vec::new();

        while let Ok(msg) = from.recv() {
            match msg {
                Msg::New(chunk) => in_flight.push(chunk),
                Msg::Result(chunk_id, seg_id, output) => {
                    if let Some(chunk) = in_flight.iter_mut().find(|c| c.chunk_id == chunk_id) {
                        chunk.results[seg_id] = Some(output);
                        chunk.done += 1;
                    }
                }
                Msg::Rest(output) => rests.push(output),
            }
            let next = |c: &InFlight<_>, id| c.chunk_id == id && c.done == c.n_segments;
            while let Some(at) = in_flight.iter().position(|c| next(c, next_id)) {
                let done = in_flight.remove(at);
                collect.chunk(done.results, done.is_last)?;
                recycle(&slots, take_back(done.slot));
                next_id += 1;
            }
        }
        // after a panic elsewhere the chunks are not all here
        if self.turn.stopped() {
            return Ok(());
        }
        collect.end(rests)
    }
}

/// The three seats beside the workers cut the stream, read it, and collect; a worker decodes one
/// segment after the other. The segments lie ready for them; each goes to the worker that asks
/// first.
impl<R: Read + Send, M: Mode, C: Collect<M::Output>> Rotary for Stream<'_, R, M, C> {
    type Unit = WorkItem<M::Seg>;
    type Worker = Option<ToCollector<M::Output>>;
    type Error = Error;

    fn turn(&self) -> &Turn<Error> {
        &self.turn
    }

    fn beside(&self, seat: usize) {
        match seat {
            SPLITTER => {
                if let Some(ends) = lock(&self.splitter).take() {
                    self.split(ends);
                }
                lock(&self.wake_reader).take();
            }
            READER => {
                if let Some((src, slots, filled)) = lock(&self.reader).take() {
                    self.read(src, slots, filled);
                }
            }
            COLLECTOR => {
                let ends = lock(&self.collector).take();
                if let Some(Err(e)) = ends.map(|ends| self.collect(ends)) {
                    self.fail(e);
                }
            }
            _ => unreachable!("three seats beside the workers"),
        }
    }

    fn sit(&self, worker: usize) -> Self::Worker {
        lock(&self.results[worker]).take()
    }

    fn next(&self, _: &mut Self::Worker) -> Option<WorkItem<M::Seg>> {
        lock(&self.work).recv().ok()
    }

    fn work(&self, to: &mut Self::Worker, item: WorkItem<M::Seg>) -> Result<u64> {
        let output = self.mode.make(&item.slot[item.data.clone()], &item.seg);
        let (chunk_id, seg_id) = (item.chunk_id, item.seg_id);
        // This share of the slot goes before the result does (see `take_back`).
        drop(item);
        if let Some(to) = to {
            // nobody takes it only when the run has stopped
            let _ = to.send(Msg::Result(chunk_id, seg_id, output));
        }
        Ok(0)
    }

    /// No segment is left for this worker: what it still has (e.g. a partial row group
    /// accumulated across segments) goes to the sink too.
    fn rise(&self, to: Self::Worker) {
        if self.turn.stopped() {
            return;
        }
        if let Some((to, rest)) = to.zip(self.mode.rest()) {
            let _ = to.send(Msg::Rest(rest));
        }
    }

    /// The reader can wait for a slot that is in a chunk which never gets whole now.
    fn wake(&self) {
        if let Some(slots) = lock(&self.wake_reader).take() {
            recycle(&slots, Vec::new());
        }
    }

    fn dismiss(&self) {
        lock(&self.splitter).take();
        lock(&self.reader).take();
        lock(&self.collector).take();
        self.results.iter().for_each(|to| drop(lock(to).take()));
    }

    fn close(&self) -> Result<()> {
        lock(&self.unsplit).take().map_or(Ok(()), Err)
    }
}
