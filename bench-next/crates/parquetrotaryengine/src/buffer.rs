//! The memory of a column.

use std::{
    collections::BTreeMap,
    ops::Deref,
    sync::{Arc, Mutex, Weak},
};

use bytemuck::Pod;
use bytes::Bytes;
use memmap2::MmapMut;

use super::run::lock;

/// From this size on the memory is mapped. The kernel gives it as zeros when it is first touched,
/// by the worker that writes there. From the heap one thread would clear all of it first.
const MAPPED: usize = 64 << 10;

/// From this size on the memory can be asked for in 2 MiB pages.
const LARGE: usize = 4 << 20;

/// The size of such a page.
pub(super) const BLOCK: usize = 2 << 20;

/// Whether a large buffer asks the kernel for 2 MiB pages.
///
/// New memory is given in pages, each filled with zeros when it is first written, and with
/// 4 KiB pages that is a large share of the CPU time of a first run. With 2 MiB pages there
/// are 512 times fewer. But where the free memory of the host lies in smaller pieces, the
/// kernel moves memory at the first write to a page until it has a block of 2 MiB, and the
/// thread that writes waits for it: such a run takes several times the CPU of one with small
/// pages.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[non_exhaustive]
pub enum Pages {
    /// Never asked for: no write to a buffer waits while the kernel moves memory.
    Small,
    /// Asked for while the host has free blocks of 2 MiB for twice the bytes that ask, so that
    /// the kernel has nothing to move. A buffer that finds no such room has small pages. Linux
    /// on x86-64; on other machines as `Small`.
    #[default]
    WhenFree,
    /// Always asked for (Linux, where `/sys/kernel/mm/transparent_hugepage/enabled` is
    /// `madvise` or `always`). For a host whose memory is known to be free in large blocks.
    Huge,
}

/// The bytes that may still ask for 2 MiB pages.
#[derive(Debug, PartialEq, Eq)]
pub(super) enum Blocks {
    /// All that come.
    All,
    /// As the host is when the first large buffer comes: it is not looked at before, so an
    /// output with no large buffer reads nothing.
    AsFree,
    /// This many.
    Left(usize),
}

impl Pages {
    /// What the buffers of one output may ask for.
    pub(super) fn blocks(self) -> Blocks {
        match self {
            Pages::Small => Blocks::Left(0),
            Pages::WhenFree => Blocks::AsFree,
            Pages::Huge => Blocks::All,
        }
    }
}

impl Blocks {
    /// Whether a buffer of `bytes` asks; its pages are then taken from what is left.
    pub(super) fn take(&mut self, bytes: usize) -> bool {
        if *self == Blocks::AsFree {
            *self = Blocks::Left(free_in_blocks() / 2);
        }
        let Blocks::Left(left) = self else {
            return true;
        };
        let pages = bytes.div_ceil(BLOCK).saturating_mul(BLOCK);
        let room = *left >= pages;
        if room {
            *left -= pages;
        }
        room
    }
}

/// The bytes of the host's free memory that lie in free blocks of 2 MiB or more
/// (`/proc/buddyinfo`); 0 where that is not known.
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
fn free_in_blocks() -> usize {
    let text = std::fs::read_to_string("/proc/buddyinfo").unwrap_or_default();
    free_blocks(&text).saturating_mul(BLOCK)
}

#[cfg(not(all(target_os = "linux", target_arch = "x86_64")))]
fn free_in_blocks() -> usize {
    0
}

/// The free blocks of 2 MiB that a text of `/proc/buddyinfo` counts. A line is a zone of a
/// memory node, `Node 0, zone Normal 5 3 ..`: its free blocks of 4 KiB, of 8 KiB and so on
/// (x86-64), so the tenth number counts blocks of 2 MiB and the eleventh blocks of two of them.
/// A thread gets its pages from the node it runs on, so with several nodes it is the node with
/// the fewest, times the nodes. The zone `DMA` (the first 16 MiB) is not counted: the kernel
/// keeps it for devices.
#[cfg(any(test, all(target_os = "linux", target_arch = "x86_64")))]
pub(super) fn free_blocks(text: &str) -> usize {
    let mut nodes: Vec<(&str, usize)> = Vec::new();
    for line in text.lines() {
        let mut words = line.split_whitespace();
        let start = (words.next(), words.next(), words.next(), words.next());
        let (Some("Node"), Some(node), Some("zone"), Some(zone)) = start else {
            continue;
        };
        if zone == "DMA" {
            continue;
        }
        let counts = words.enumerate().skip(9);
        let blocks = counts.map(|(order, n)| n.parse::<usize>().unwrap_or(0) << (order - 9));
        let blocks: usize = blocks.sum();
        match nodes.iter_mut().find(|(name, _)| *name == node) {
            Some((_, sum)) => *sum += blocks,
            None => nodes.push((node, blocks)),
        }
    }
    let fewest = nodes.iter().map(|(_, blocks)| *blocks).min().unwrap_or(0);
    fewest.saturating_mul(nodes.len())
}

/// A page of the kernel. The mappings are of whole ones, so that near sizes take the place of
/// each other.
const PAGE: usize = 4 << 10;

/// The mappings of tables that are gone, for the next output of the same engine. Their pages are
/// there already: they cost no page fault, and no thread clears them. What was in them is still
/// there, so they are only for memory that is written before it is read.
#[derive(Debug, Default)]
pub(super) struct Spare {
    /// The most bytes that lie here.
    most: usize,
    lie: Mutex<Lie>,
}

#[derive(Debug, Default)]
struct Lie {
    /// By size and then by age.
    maps: BTreeMap<(usize, u64), (MmapMut, bool)>,
    /// The sizes by age, the oldest first.
    ages: BTreeMap<u64, usize>,
    bytes: usize,
    next: u64,
}

impl Spare {
    pub fn new(most: usize) -> Self {
        let lie = Mutex::default();
        Self { most, lie }
    }

    /// The smallest that has room for `bytes`, when it is at most twice as large.
    fn take(&self, bytes: usize) -> Option<(MmapMut, bool)> {
        let mut lie = lock(&self.lie);
        let fits = (bytes, 0)..=(bytes.saturating_mul(2), u64::MAX);
        let (size, age) = *lie.maps.range(fits).next()?.0;
        lie.ages.remove(&age);
        lie.bytes -= size;
        lie.maps.remove(&(size, age))
    }

    /// Keep `map` for the next output; the oldest go when they are too many.
    fn put(&self, map: MmapMut, huge: bool) {
        let size = map.len();
        if size > self.most {
            return;
        }
        let mut gone = Vec::new();
        let mut lie = lock(&self.lie);
        while lie.bytes + size > self.most {
            let Some((age, old)) = lie.ages.pop_first() else {
                break;
            };
            lie.bytes -= old;
            gone.extend(lie.maps.remove(&(old, age)));
        }
        let age = lie.next;
        lie.next += 1;
        lie.bytes += size;
        lie.ages.insert(age, size);
        lie.maps.insert((size, age), (map, huge));
        // they are unmapped after the lock is free
        drop(lie);
        drop(gone);
    }

    /// The mappings that lie here, and their bytes.
    #[cfg(test)]
    pub fn count(&self) -> (usize, usize) {
        let lie = lock(&self.lie);
        assert_eq!(lie.maps.len(), lie.ages.len());
        assert_eq!(
            lie.maps.keys().map(|(size, _)| size).sum::<usize>(),
            lie.bytes
        );
        (lie.maps.len(), lie.bytes)
    }
}

/// Where the memory of an output comes from.
pub(super) struct Supply<'a> {
    /// The 2 MiB pages that may still be asked for.
    pub blocks: Blocks,
    /// The mappings of earlier tables.
    spare: Option<&'a Arc<Spare>>,
    /// The mappings that were made anew where an earlier one could have served.
    pub mapped: u64,
}

impl<'a> Supply<'a> {
    pub fn new(pages: Pages, spare: Option<&'a Arc<Spare>>) -> Self {
        Self {
            blocks: pages.blocks(),
            spare,
            mapped: 0,
        }
    }
}

/// A mapping that goes back to its engine when its last owner is gone.
struct Mapping {
    /// `None` only while it is dropped.
    map: Option<MmapMut>,
    /// Whether it asked for 2 MiB pages.
    huge: bool,
    home: Weak<Spare>,
}

impl Drop for Mapping {
    fn drop(&mut self) {
        if let (Some(map), Some(home)) = (self.map.take(), self.home.upgrade()) {
            home.put(map, self.huge);
        }
    }
}

/// The values of a column in one allocation, read as a slice.
///
/// It can be made of a `Vec`, and given on as [`Bytes`] without a copy.
pub struct Buffer<T> {
    memory: Memory<T>,
    /// How many values there is room for.
    room: usize,
    /// How many of them are given: all, or fewer when a run needed less than was planned.
    length: usize,
}

enum Memory<T> {
    Heap(Vec<T>),
    /// At least the bytes of the room.
    Mapped(Mapping),
}

impl<T: Pod> Buffer<T> {
    /// `n` zeros, in new memory. More than any memory holds is an error.
    pub(super) fn zeros(n: usize, supply: &mut Supply) -> std::result::Result<Self, String> {
        let bytes = bytes::<T>(n)?;
        match bytes < MAPPED {
            true => Ok(vec![T::zeroed(); n].into()),
            false => Self::mapped(n, new(bytes, supply)?, Weak::new()),
        }
    }

    /// Room for `n` values which are all written before one is read: there can be anything in it.
    /// It is that of an earlier table when one lies there that fits.
    pub(super) fn room(n: usize, supply: &mut Supply) -> std::result::Result<Self, String> {
        let bytes = bytes::<T>(n)?;
        if bytes < MAPPED {
            return Ok(vec![T::zeroed(); n].into());
        }
        let home = supply.spare.map(Arc::downgrade).unwrap_or_default();
        if let Some(map) = supply.spare.and_then(|spare| spare.take(bytes)) {
            return Self::mapped(n, map, home);
        }
        supply.mapped += 1;
        Self::mapped(n, new(bytes, supply)?, home)
    }

    fn mapped(
        n: usize,
        (map, huge): (MmapMut, bool),
        home: Weak<Spare>,
    ) -> std::result::Result<Self, String> {
        let map = Some(map);
        let memory = Memory::Mapped(Mapping { map, huge, home });
        let (room, length) = (n, n);
        Ok(Self {
            memory,
            room,
            length,
        })
    }

    /// The bytes of it that asked for 2 MiB pages: all of it, or none.
    pub(super) fn asked_huge(&self) -> usize {
        match &self.memory {
            Memory::Mapped(mapping) if mapping.huge => self.room * size_of::<T>(),
            _ => 0,
        }
    }

    /// Give the first `length` values alone, or all that there is room for.
    pub(super) fn give(&mut self, length: usize) {
        self.length = length.min(self.room);
    }

    /// Its values, to be written by the engine. The public type can only be read.
    pub(super) fn values_mut(&mut self) -> &mut [T] {
        let all = match &mut self.memory {
            Memory::Heap(values) => values,
            Memory::Mapped(mapping) => {
                let bytes = mapping.map.as_deref_mut().unwrap_or_default();
                bytemuck::cast_slice_mut(&mut bytes[..self.room * size_of::<T>()])
            }
        };
        &mut all[..self.length]
    }
}

/// The bytes of `n` values.
fn bytes<T>(n: usize) -> std::result::Result<usize, String> {
    let bytes = n.checked_mul(size_of::<T>());
    bytes.ok_or_else(|| format!("{n} values are more than any memory"))
}

/// New memory for `bytes` bytes, all 0, and whether it asked for 2 MiB pages.
fn new(bytes: usize, supply: &mut Supply) -> std::result::Result<(MmapMut, bool), String> {
    let size = bytes.checked_next_multiple_of(PAGE).unwrap_or(bytes);
    let map = MmapMut::map_anon(size).map_err(|e| e.to_string())?;
    let huge = cfg!(target_os = "linux") && bytes >= LARGE && supply.blocks.take(bytes);
    if huge {
        // a kernel without them gives small ones
        #[cfg(target_os = "linux")]
        let _ = map.advise(memmap2::Advice::HugePage);
    }
    Ok((map, huge))
}

impl<T: Pod> Deref for Buffer<T> {
    type Target = [T];

    fn deref(&self) -> &[T] {
        let all = match &self.memory {
            Memory::Heap(values) => values,
            Memory::Mapped(mapping) => {
                let bytes = mapping.map.as_deref().unwrap_or_default();
                bytemuck::cast_slice(&bytes[..self.room * size_of::<T>()])
            }
        };
        &all[..self.length]
    }
}

impl<T> From<Vec<T>> for Buffer<T> {
    fn from(values: Vec<T>) -> Self {
        let (room, length) = (values.len(), values.len());
        let memory = Memory::Heap(values);
        Self {
            memory,
            room,
            length,
        }
    }
}

/// The bytes of its values, as the owner of a [`Bytes`].
impl<T: Pod> AsRef<[u8]> for Buffer<T> {
    fn as_ref(&self) -> &[u8] {
        bytemuck::cast_slice(self)
    }
}

/// The bytes of its values, without a copy.
impl<T: Pod + Send> From<Buffer<T>> for Bytes {
    fn from(buffer: Buffer<T>) -> Self {
        Bytes::from_owner(buffer)
    }
}

impl<T: Pod + PartialEq> PartialEq for Buffer<T> {
    fn eq(&self, other: &Self) -> bool {
        **self == **other
    }
}

impl<T> std::fmt::Debug for Buffer<T> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let kind = match &self.memory {
            Memory::Heap(_) => "heap",
            Memory::Mapped(_) => "mapped",
        };
        write!(f, "Buffer({kind}, {} values)", self.length)
    }
}
