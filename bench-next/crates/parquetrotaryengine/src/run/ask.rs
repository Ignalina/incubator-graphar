//! The reader core of a place where a read is a wait for an answer: a store.

use std::{ops::Range, sync::atomic::Ordering::Relaxed, time::Instant};

use futures_util::{StreamExt, stream::FuturesUnordered};
use gatling::chunk_revolver::{Filler, PackedSlice};

use super::{Error, FileSource, lock, reading::Reading, since};

/// Bytes between two parts of a file that nobody wants are asked for with them when they are no
/// more than this: they cost less than another request.
const GAP: u64 = 256 << 10;

impl<'a, S: FileSource, E, U> Reading<'a, S, E, U> {
    /// The next parts that one request brings: neighbours in a file that fit in a slot.
    fn next_request(&self) -> Range<usize> {
        let mut waiting = lock(&self.waiting);
        let mut taken = waiting.start..waiting.start;
        if self.turn.stopped() {
            return taken;
        }
        while let Some(number) = waiting.clone().next() {
            if let Some(last) = taken.clone().last() {
                let [first, last, next] = [taken.start, last, number].map(|n| &self.plan.parts[n]);
                let near = (first.table, first.file) == (next.table, next.file)
                    && next.bytes.start >= last.bytes.end
                    && next.bytes.start - last.bytes.end <= GAP
                    && next.bytes.end - first.bytes.start <= self.slot_size as u64;
                if !near {
                    break;
                }
            }
            waiting.next();
            taken.end = waiting.start;
        }
        taken
    }

    /// Ask for the bytes of `parts`, neighbours in a file, into `slot`. What the slot gives
    /// back as slices is told by the list: a part, or bytes between two that nobody wants.
    async fn ask(
        &self,
        parts: Range<usize>,
        mut slot: Filler<'a>,
        fail: &impl Fn(Error),
    ) -> Option<(Vec<Option<usize>>, Filler<'a>)> {
        let start = Instant::now();
        let its = &self.plan.parts[parts.clone()];
        let (first, last) = (its.first()?, its.last()?);
        let bytes = first.bytes.start..last.bytes.end;
        let path = &self.plan.tables[first.table].files[first.file].path;
        let to = slot.writable((bytes.end - bytes.start) as usize);
        let asked = self.source.ask(path, to, bytes.start).await;
        self.clocks.reads.fetch_add(1, Relaxed);
        self.clocks.reading.fetch_add(since(start), Relaxed);
        self.clocks.read_done.fetch_max(self.turn.since(), Relaxed);
        if let Err(e) = asked {
            fail(Error::io(path)(e));
            return None;
        }
        let read = bytes.end - bytes.start;
        self.clocks.read_bytes.fetch_add(read, Relaxed);
        let (mut at, mut slices) = (bytes.start, Vec::with_capacity(parts.len()));
        for (number, part) in parts.zip(its) {
            if part.bytes.start > at {
                slot.commit_slice((part.bytes.start - at) as usize, true, 0, at, 0);
                slices.push(None);
            }
            slot.commit_slice(part.len(), false, part.file as u64, part.bytes.start, 0);
            at = part.bytes.end;
            slices.push(Some(number));
        }
        Some((slices, slot))
    }

    /// The reader core of a place that is asked: many requests under way, each for its own
    /// slot, and each answer to `out` as soon as it is whole.
    pub(super) async fn ask_all(
        &self,
        mut out: impl FnMut(&mut dyn Iterator<Item = (usize, PackedSlice)>),
        fail: impl Fn(Error),
    ) {
        let (mut open, mut slices) = (FuturesUnordered::new(), Vec::new());
        let mut next = self.next_request();
        loop {
            while !next.is_empty() && open.len() < self.source.requests() {
                let start = Instant::now();
                let free = self.slots.try_claim_slot();
                let none = u64::from(free.is_none());
                self.clocks.no_slot_times.fetch_add(none, Relaxed);
                let slot = match free {
                    // with nothing under way only a worker can give one back
                    None if open.is_empty() => self.slots.claim_slot(),
                    slot => slot,
                };
                self.clocks.no_slot.fetch_add(since(start), Relaxed);
                let Some(slot) = slot else { break };
                let parts = std::mem::replace(&mut next, self.next_request());
                open.push(self.ask(parts, slot, &fail));
            }
            // the first `None` is the end of the run; an answer that is an error is the second
            let Some(answer) = open.next().await else {
                return;
            };
            let Some((parts, slot)) = answer else {
                continue;
            };
            slot.publish_into(&mut slices);
            self.handed(parts.iter().flatten().count());
            let read = parts.into_iter().zip(slices.drain(..));
            out(&mut read.filter_map(|(part, slice)| Some((part?, slice))));
        }
    }
}
