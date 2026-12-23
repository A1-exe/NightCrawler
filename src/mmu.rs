use nightcrawler::Prim;
use std::arch::x86_64::*;
use std::ops::Range;
use std::sync::atomic::{AtomicBool, Ordering::Relaxed};
use std::sync::Arc;

use crate::hash::FastMap;
use crate::host::Pages;

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
#[repr(transparent)]
pub struct Perm(pub u8);

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
#[repr(u8)]
pub enum PermBit {
    Unknown         = 0,
    Execute         = 1 << 0,
    Write           = 1 << 1,
    Read            = 1 << 2,
    ReadAfterWrite  = 1 << 3,
    // Padding between the end of an allocation and the next 8-byte boundary. An
    // aligned load may touch it together with the last bytes of the allocation.
    Tail            = 1 << 4,
    // Part of a freed allocation
    Freed           = 1 << 5,
    // Uninitialized byte whose exact state stands in `Mmu::shadows`
    Shadowed        = 1 << 6,
    // Writable byte in a block that no write has touched since the last reset.
    // The first write to such a block has to note it for the next reset.
    Clean           = 1 << 7,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[repr(transparent)]
pub struct VirtAddr(pub usize);


// How strictly to treat reads of uninitialized (ReadAfterWrite) memory.
//
// Compilers emit loads that touch bytes the program never stored, such as the
// padding inside a struct that one wide load copies. Those reads are harmless
// until the program acts on the value, but a permission check at the load
// cannot tell the difference. Two modes therefore let undefined bits travel
// through registers (see taint.rs) and report them only where they matter.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum UninitMode {
    // Never report. Uninitialized memory is readable right away.
    Off,
    // A guest store makes every 8-byte word that it touches readable, which
    // tolerates code that inspects whole words. Undefined bits from words
    // without any store travel through registers.
    Word,
    // Undefined bits travel through registers, and a store initializes nothing
    // but its own bytes
    Precise,
    // Fault when the guest loads a byte that no write has touched
    Strict,
}

impl UninitMode {
    // Whether undefined bits travel through registers
    pub fn tracks_copies(self) -> bool {
        matches!(self, UninitMode::Word | UninitMode::Precise)
    }
}

// Marks a load of a whole word that uses only a part of it. The front end checks
// that part on its own.
pub const PARTIAL: u64 = 1 << 32;

// Bits of memory that hold no defined value, and the address they came from
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Undefined {
    pub bits: u128,
    pub origin: usize,
}

// State of one aligned word that received undefined bits from a register
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Shadow {
    bits: [u8; UNINIT_WORD],
    origin: usize,
}

// Limit for the shadow table. Beyond it, stores forget which bits they defined.
const MAX_SHADOWS: usize = 1 << 20;

// Guest memory interleaves the lanes of a group word by word. Word n of lane 0
// comes first, then word n of lane 1, and so on:
//
//   guest address      0..8     0..8     0..8     0..8     8..16
//   lane                0        1        2        3        0      ...
//
// One 256-bit load then fetches the same word of four lanes. A group with a
// single lane stores its memory without gaps. Permissions use the same layout.
pub const WORD: usize = 8;

// Granularity of `UninitMode::Word`
const UNINIT_WORD: usize = WORD;

// A reset restores whole blocks of this size. Larger blocks suit long
// contiguous writes, smaller ones suit sporadic writes.
pub const DIRTY_BLOCK_SIZE: usize = 0x80;
const _: () = assert!(DIRTY_BLOCK_SIZE % WORD == 0);

// One bit for each byte of a block that holds learned code, and how often the guest
// wrote to one of them
#[derive(Clone, Copy, Default)]
struct Learned {
    bytes: u128,
    writes: u8,
}

const _: () = assert!(DIRTY_BLOCK_SIZE == u128::BITS as usize);

// How many writes to learned code of a block pass before the block counts as data
const MAX_REWRITES: u8 = 8;

// Resets in a row without a change before a reset stops to restore a block. The
// next write to such a block takes a detour through Rust, which costs as much as
// about ten restored blocks. A group restores a block in all of its lanes, so this
// pays off for it after a single reset.
const fn review(lanes: usize) -> u32 { if lanes == 1 { 3 } else { 1 } }

// Least alignment of an allocation
const ALIGN: usize = 16;

// Smallest allocation whose pages get their permissions one at a time
const LARGE: usize = 8 * PAGE_SIZE;

// Marks a page whose permissions stand in `Storage::pending`. Such a page never has this
// permission.
const WAITS: u8 = PermBit::Clean as u8;

// Lanes of a group that a reset restores together
const GROUP: usize = 4;

// Distance from the bit of a writable byte to its Clean bit
const CLEAN_SHIFT: u32 = (PermBit::Clean as u8 / PermBit::Write as u8).trailing_zeros();

pub const PAGE_SIZE: usize = 0x1000;

// Far memory sits behind the flat window for 64-bit guests, mapped in 1 MiB
// pieces. 32-bit guests reserve a full 4 GiB flat window instead.
pub const FAR_SIZE: usize = 256 << 20;
pub const FAR_PIECE: usize = 1 << 20;
// End of the addresses that a Linux program may map
pub const MAX_FAR_ADDR: usize = 1 << 47;
// Most memory of an address space with a lookup table. Generated code compares
// offsets with it, and an instruction holds 31 bits.
pub const MAX_SCATTERED: usize = 1 << 31;
pub const WINDOW_32: usize = 1usize << 32;
const _: () = assert!(FAR_SIZE % FAR_PIECE == 0);
const _: () = assert!(FAR_PIECE % DIRTY_BLOCK_SIZE == 0 && FAR_PIECE % PAGE_SIZE == 0);

pub const fn page_align(addr: usize) -> usize {
    (addr + PAGE_SIZE - 1) & !(PAGE_SIZE - 1)
}

#[derive(Debug)]
pub enum MmuError {
    // Return error that permissions are invalid
    // Fields: expected permissions, faulting address, access size, actual permissions
    InvalidPerms(Perm, VirtAddr, usize, Perm),
    // Return error that address overflowed
    AddressOverflow(VirtAddr, usize),
    // Return error that MMU is out of memory
    OutOfMemory(String),
}

// Host memory behind a group of lanes: the contents, then the permissions. Both
// interleave the lanes word by word and carry `size + far` bytes per lane.
//
// An address space with memory at scattered addresses also has a lookup table in
// front of its contents, one for each lane, interleaved in the same way. The entry
// of a piece (see `Table`) holds the distance from a guest address to its place in
// the storage. No tag is necessary: an entry that belongs to other addresses, or to
// none, leads behind the end of the storage, so the usual check of the bounds
// rejects it (see `Mmu::vacant`).
struct Storage {
    pages: Pages,
    size: usize,
    far: usize,
    lanes: usize,
    table: Table,
    // Start of the contents, and the distance from there to the permissions
    contents: *mut u8,
    distance: usize,
    // A byte for each page of the window and each lane. While the bytes of the page have no
    // permissions yet, it holds `WAITS` and what they should be, or else 0 (see
    // `Mmu::settle`).
    pending: Pages,
    // Whether some page may be pending
    lazy: AtomicBool,
}

// SAFETY: the pointer leads into `pages`, which may move between threads itself
unsafe impl Send for Storage {}
unsafe impl Sync for Storage {}

// Shape of the lookup table of a lane.
//
// The low bits of a piece's number choose its entry. Kernels start their regions at
// round addresses, so all of them would compete for the first entries. `fold` then
// mixes higher bits into the choice.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Table {
    // A power of two, or 0 without a table
    pub entries: usize,
    // How far to shift the bits that the choice also takes, or 0
    pub fold: u32,
}

impl Table {
    #[inline(always)]
    fn index(self, piece: usize) -> usize {
        let mixed = if self.fold == 0 { piece } else { piece ^ piece >> self.fold };
        mixed & (self.entries - 1)
    }

    // The table for these pieces of guest memory, next to a flat window of `window`
    // pieces, with `span` pieces of storage. A piece without an entry of its own is
    // slow, so take the smallest table with the fewest of them, and leave out the bits
    // that it does not need.
    fn choose(window: usize, span: usize, pieces: &[usize]) -> Self {
        let least = (span + 1).next_power_of_two().max(4096);
        let slow = |table: Table| {
            let mut used: Vec<usize> = pieces.iter().copied().chain(0..window).map(|piece| table.index(piece)).collect();
            used.sort_unstable();
            used.windows(2).filter(|pair| pair[0] == pair[1]).count() + pieces.iter().filter(|&&piece| !table.is_safe(piece, span)).count()
        };
        (0..3).flat_map(|i| {
            let entries = least << i;
            std::iter::once(0).chain(entries.ilog2() + 1..=32).map(move |fold| Table { entries, fold })
        }).min_by_key(|&table| (slow(table), table.fold != 0, table.entries)).unwrap()
    }

    // Whether the entry of this piece leads all others that share it behind the end of
    // a storage of `span` pieces. Without a fold, they lie a whole table apart. With
    // one, this holds inside of each block of `1 << fold` pieces only, so look at the
    // nearest one in both neighbours of the block.
    fn is_safe(self, piece: usize, span: usize) -> bool {
        if self.fold == 0 { return true; }
        let (block, mask, own) = (piece >> self.fold, self.entries - 1, self.index(piece));
        let below = (block << self.fold).wrapping_sub(self.entries) + (own ^ block.wrapping_sub(1) & mask);
        let above = (block + 1 << self.fold) + (own ^ (block + 1) & mask);
        piece.wrapping_sub(below) > span + 1 && above - piece > span + 1
    }
}

// Each access touches a word and its permissions. If both addresses agree in
// their low 28 bits, Zen processors confuse the two lines in the L1 cache, and
// Lua on MIPS takes 40% longer. The distance between the arrays is therefore
// one page more than a multiple of this value.
const SPREAD: usize = 1 << 28;

impl Storage {
    fn total(&self) -> usize { self.size + self.far }

    fn try_new(size: usize, far: usize, table: Table, lanes: usize) -> Option<Self> {
        assert!(lanes.is_power_of_two());
        let (total, entries) = (size + far, table.entries);
        // The table fills whole pages, and covers more than the storage holds
        assert!(entries == 0 || entries.is_power_of_two() && entries * WORD >= PAGE_SIZE && total <= MAX_SCATTERED
            && size % FAR_PIECE == 0 && total + FAR_PIECE <= entries * FAR_PIECE);
        // Contents come before permissions, followed by a zeroed spare page. On
        // a 32-bit 4 GiB window, an access at 0xFFFFFFFF reads permissions
        // first and hits zeros in the spare page, so its check always fails.
        let distance = total * lanes + (PAGE_SIZE.wrapping_sub(total * lanes) & (SPREAD - 1));
        let pages = Pages::try_new(entries * WORD * lanes + distance + total * lanes + PAGE_SIZE)?;
        let pending = Pages::try_new((size.div_ceil(PAGE_SIZE) * lanes).max(1))?;
        let contents = unsafe { pages.base.add(entries * WORD * lanes) };
        Some(Self { pages, size, far, lanes, table, contents, distance, pending, lazy: AtomicBool::new(false) })
    }

    fn new(size: usize, far: usize, table: Table, lanes: usize) -> Self {
        Self::try_new(size, far, table, lanes).unwrap_or_else(|| {
            panic!("Cannot map guest memory: {}", std::io::Error::last_os_error())
        })
    }
}

// Where the host keeps a lane. Generated code needs these addresses.
#[derive(Clone, Copy, Debug)]
pub struct Layout {
    pub contents: *mut u8,
    pub permissions: *mut u8,
    pub size: usize,
    pub lanes: usize,
}

// Splits a guest range into the pieces that lie next to each other in the host
struct Pieces {
    at: usize,
    end: usize,
    whole: bool,
}

impl Iterator for Pieces {
    type Item = Range<usize>;

    #[inline(always)]
    fn next(&mut self) -> Option<Range<usize>> {
        if self.at >= self.end { return None; }
        let start = self.at;
        self.at = if self.whole { self.end } else { self.end.min((start & !(WORD - 1)) + WORD) };
        Some(start..self.at)
    }
}

// Splits a guest range into the words that it touches. The mask selects those
// bytes of a word that belong to the range.
struct Words {
    at: usize,
    end: usize,
}

impl Iterator for Words {
    type Item = (usize, u64);

    #[inline(always)]
    fn next(&mut self) -> Option<(usize, u64)> {
        if self.at >= self.end { return None; }
        let word = self.at & !(WORD - 1);
        let mut mask = !0u64 << (self.at % WORD * 8);
        if self.end - word < WORD { mask &= !(!0 << (self.end % WORD * 8)); }
        self.at = word + WORD;
        Some((word, mask))
    }

    // `for_each` and `fold` on an adapter end here as well. The constant mask of the
    // inner words lets the compiler drop the masking from the loop over a long range.
    #[inline(always)]
    fn fold<B, F: FnMut(B, (usize, u64)) -> B>(mut self, init: B, mut f: F) -> B {
        let Some(first) = self.next() else { return init };
        let mut acc = f(init, first);
        while self.at + WORD <= self.end {
            acc = f(acc, (self.at, !0));
            self.at += WORD;
        }
        match self.next() {
            Some(last) => f(acc, last),
            None => acc,
        }
    }
}

// A word whose bytes all hold `bits`
pub const fn every(bits: u8) -> u64 { u64::from_ne_bytes([bits; WORD]) }

// The permissions of a word that go into a copy. In a clean block, the writable
// bytes note the next write.
#[inline(always)]
const fn restored(perms: u64, clean: bool) -> u64 {
    let perms = perms & every(!(PermBit::Clean as u8));
    if clean { perms | (perms & every(PermBit::Write as u8)) << CLEAN_SHIFT } else { perms }
}

// The address space of one lane
pub struct Mmu {
    store: Arc<Storage>,
    pub lane: usize,

    // Blocks that a reset restores, the resets in a row that found each of them
    // unchanged, and one bit for each block that tells whether the list holds it
    dirty: Vec<u32>,
    idle: Vec<u8>,
    dirty_map: Vec<u64>,
    // Resets since the fork
    resets: u32,
    // Blocks that were already in use at the fork
    inherited: Arc<Vec<u32>>,

    // Base address of the next allocation
    pub alloc_base: VirtAddr,
    // End of the addresses that `reserve` may hand out
    pub alloc_end: usize,

    // Active allocations outside of the arena
    allocations: FastMap<VirtAddr, usize>,
    // The same for those that start in the arena: one more than the size of the
    // allocation at each multiple of ALIGN, or 0 without one
    sizes: Vec<u32>,
    // Address that the first entry of `sizes` stands for
    sizes_start: usize,

    // Address and size of regions that the guest unmapped
    unmapped: Vec<(usize, usize)>,

    // Changes since the fork to the allocations below `floor` and outside of the
    // arena: base and previous size
    allocation_log: Vec<(VirtAddr, Option<usize>)>,

    // Region that the heap allocates from first
    arena: Range<usize>,
    // Start of the arena at the fork. The heap handed out all memory from here to
    // `arena.start` since then, and a reset turns it into zeros as a whole. No
    // list notes those blocks. A memory without a fork keeps `usize::MAX` here.
    floor: usize,
    // The same for the memory that `reserve` hands out: `alloc_base` at the fork, up to
    // the end of its block. This is `usize::MAX` as well if something lay behind it.
    reserve_floor: usize,
    // End of the memory from there on that got any permissions since the fork
    reserve_used: usize,
    // Least number of unused bytes between two allocations
    heap_gap: usize,

    // Freed allocations with their capacity, oldest first. The heap reuses them
    // only after it runs out of fresh memory, which keeps stale pointers
    // invalid for as long as possible.
    quarantine: Vec<(usize, usize)>,
    // Whether the heap took anything out of the quarantine since the fork
    reused: bool,

    // State of partly defined words, by address / UNINIT_WORD. An entry counts
    // only for bytes that carry PermBit::Shadowed.
    shadows: FastMap<usize, Shadow>,
    shadows_changed: bool,

    // Policy for uninitialized memory
    uninit: UninitMode,

    // Ranges that are or were executable, and a number that identifies their
    // contents. Two lanes with equal numbers run the same code.
    code: Vec<Range<usize>>,
    pub code_version: u64,
    // Code that turned up in memory where data lies as well (see `learn_code`), by
    // block
    learned: FastMap<u32, Learned>,
    // Changes whenever `learned` loses a block
    forgotten: u64,

    // Page table for guest addresses beyond the flat window: piece number to
    // storage offset behind the window, and the reverse table for errors.
    far: FastMap<usize, usize>,
    far_pieces: Vec<usize>,
    far_changed: bool,
}

// Stands in `far_pieces` for storage that belongs to no guest address. With a
// lookup table, such a gap follows each piece whose neighbour in the guest does
// not come next, so that no access runs from one piece into a stranger.
const GAP: usize = usize::MAX;

// SAFETY (for every raw access below): the pointers lead into `store`, and each
// lane touches only its own words.

// Combine a number with the numbers before it
pub fn mix(state: u64, val: u64) -> u64 {
    (state.rotate_left(5) ^ val).wrapping_mul(0x517C_C1B7_2722_0A95)
}

fn hash_bytes(data: &[u8]) -> u64 {
    data.chunks(8).fold(data.len() as u64, |acc, chunk| {
        let mut word = [0; 8];
        word[..chunk.len()].copy_from_slice(chunk);
        mix(acc, u64::from_le_bytes(word))
    })
}

impl Mmu {
    // Create new address space with `size` bytes of memory (64-bit layout)
    pub fn new(size: usize, uninit: UninitMode) -> Self {
        Self::new_for(size, 64, uninit)
    }

    // Create new address space for a guest with `register_bits`-wide registers.
    // 32-bit guests reserve a 4 GiB flat window (falling back to `size` if the
    // host refuses) and keep `alloc_end` at the requested limit.
    pub fn new_for(size: usize, register_bits: u8, uninit: UninitMode) -> Self {
        // `reset` copies whole blocks, so the last block must be complete
        let alloc_end = size.next_multiple_of(DIRTY_BLOCK_SIZE);
        let (store, alloc_end) = if register_bits == 32 {
            match Storage::try_new(WINDOW_32, 0, Table::default(), 1) {
                Some(store) => (store, alloc_end.min(WINDOW_32)),
                None => (Storage::new(alloc_end, 0, Table::default(), 1), alloc_end),
            }
        } else {
            (Storage::new(alloc_end, FAR_SIZE, Table::default(), 1), alloc_end)
        };
        Self::over(store, alloc_end, uninit)
    }

    // Create the address space of a 64-bit guest whose memory lies at these
    // pieces, which are numbers of FAR_PIECE bytes in ascending order. A window
    // of `size` bytes from address 0 on comes on top. Generated code finds every
    // piece through a lookup table, so none of them is slow.
    pub fn scattered(size: usize, pieces: &[usize], uninit: UninitMode) -> Result<Self, MmuError> {
        // Room for later mappings at fixed addresses
        const SPARE: usize = 16;
        let size = size.next_multiple_of(FAR_PIECE);
        let window = size / FAR_PIECE;
        let pieces: Vec<usize> = pieces.iter().copied().filter(|&piece| piece >= window).collect();
        let runs = pieces.windows(2).filter(|pair| pair[0] + 1 != pair[1]).count() + 1;
        let far = (pieces.len() + runs + 2 * SPARE) * FAR_PIECE;
        if size + far > MAX_SCATTERED {
            return Err(MmuError::OutOfMemory(format!("{} MiB of memory exceed the limit of {} MiB", (size + far) >> 20, MAX_SCATTERED >> 20)));
        }
        let table = Table::choose(window, (size + far) / FAR_PIECE, &pieces);
        let mut mmu = Self::over(Storage::new(size, far, table, 1), size, uninit);
        // The window lies below the first bits that `fold` brings in
        for index in 0..table.entries { mmu.set_entry(index, if index < window { 0 } else { mmu.vacant(index) }); }
        for piece in pieces { mmu.reach(VirtAddr(piece * FAR_PIECE), 1)?; }
        mmu.far_changed = false;
        Ok(mmu)
    }

    // An empty address space on top of new storage
    fn over(store: Storage, alloc_end: usize, uninit: UninitMode) -> Self {
        let total = store.total();
        Self {
            uninit,
            store:       Arc::new(store),
            lane:        0,
            dirty:       Vec::new(),
            idle:        Vec::new(),
            dirty_map:   vec![0; Self::map_len(total)],
            resets:      0,
            inherited:   Arc::new(Vec::new()),
            alloc_base:  VirtAddr(0x10000),
            alloc_end,
            allocations: FastMap::default(),
            sizes:       Vec::new(),
            sizes_start: 0,
            unmapped:    Vec::new(),
            allocation_log: Vec::new(),
            arena:       0..0,
            floor:       usize::MAX,
            reserve_floor: usize::MAX,
            reserve_used: 0,
            heap_gap:    0x10,
            quarantine:  Vec::new(),
            reused:      false,
            shadows:     FastMap::default(),
            shadows_changed: false,
            code:        Vec::new(),
            code_version: 0,
            learned: FastMap::default(),
            forgotten:   0,
            far:         FastMap::default(),
            far_pieces:  Vec::new(),
            far_changed: false,
        }
    }

    fn map_len(size: usize) -> usize {
        (size / DIRTY_BLOCK_SIZE).div_ceil(64)
    }

    // Fork from the existing MMU
    pub fn fork(&self) -> Self {
        self.fork_lanes(1).pop().unwrap()
    }

    // Create a group of `count` lanes that all start as copies of this MMU
    pub fn fork_lanes(&self, count: usize) -> Vec<Self> {
        self.settle(&(0..usize::MAX));
        let mut blocks: Vec<u32> = self.inherited.iter().copied().chain(self.changed()).collect();
        blocks.sort_unstable();
        blocks.dedup();
        let store = match Storage::try_new(self.store.size, self.store.far, self.store.table, count) {
            Some(store) => store,
            None if self.store.size == WINDOW_32 && self.alloc_end < WINDOW_32
                && blocks.iter().all(|&b| (b as usize + 1) * DIRTY_BLOCK_SIZE <= self.alloc_end) =>
            {
                Storage::new(self.alloc_end, 0, Table::default(), count)
            }
            None => Storage::new(self.store.size, self.store.far, self.store.table, count),
        };
        let total = store.total();
        let store = Arc::new(store);
        let blocks = Arc::new(blocks);
        let behind = self.alloc_base.0.next_multiple_of(DIRTY_BLOCK_SIZE);
        let taken = blocks.iter().any(|&block| (behind..self.alloc_end).contains(&(block as usize * DIRTY_BLOCK_SIZE)));
        let reserve_floor = if taken || behind > self.len() { usize::MAX } else { behind };
        // Only the entries of memory that the heap handed out are in use
        let used = (self.arena.start.saturating_sub(self.sizes_start) / ALIGN).min(self.sizes.len());
        (0..count).map(|lane| {
            let mut sizes = vec![0; self.sizes.len()];
            sizes[..used].copy_from_slice(&self.sizes[..used]);
            let mut fork = Mmu {
                store: store.clone(),
                lane,
                dirty: Vec::new(),
                idle: Vec::new(),
                dirty_map: vec![0; Self::map_len(total)],
                resets: 0,
                inherited: blocks.clone(),
                alloc_base: self.alloc_base,
                alloc_end: self.alloc_end,
                allocations: self.allocations.clone(),
                sizes,
                sizes_start: self.sizes_start,
                unmapped: self.unmapped.clone(),
                allocation_log: Vec::new(),
                arena: self.arena.clone(),
                floor: self.arena.start,
                reserve_floor,
                reserve_used: 0,
                heap_gap: self.heap_gap,
                quarantine: self.quarantine.clone(),
                reused: false,
                shadows: self.shadows.clone(),
                shadows_changed: false,
                uninit: self.uninit,
                code: self.code.clone(),
                code_version: self.code_version,
                learned: self.learned.clone(),
                forgotten: self.forgotten,
                far: self.far.clone(),
                far_pieces: self.far_pieces.clone(),
                far_changed: false,
            };
            for index in 0..self.store.table.entries { fork.set_entry(index, self.entry(index)); }
            // Untouched blocks hold zeros on both sides
            for &block in blocks.iter() { fork.copy_block(self, block as usize, true); }
            fork
        }).collect()
    }

    // Blocks that may differ from the fork: the listed ones, and the memory that
    // no list notes
    fn changed(&self) -> impl Iterator<Item = u32> + '_ {
        let new = self.new_memory().into_iter().flat_map(|part| if part.is_empty() { 0..0 } else { part.start / DIRTY_BLOCK_SIZE..part.end.div_ceil(DIRTY_BLOCK_SIZE) });
        self.dirty.iter().copied().chain(new.map(|block| block as u32))
    }

    // Memory that the heap and `reserve` handed out since the fork. It held zeros and
    // had no permissions, so a reset makes it so again. A part may be empty.
    fn new_memory(&self) -> [Range<usize>; 2] { [self.floor..self.arena.start, self.reserve_floor..self.alloc_base.0] }

    // Copy the contents and permissions of one block from another address space.
    // A clean block notes the next write to it.
    fn copy_block(&mut self, other: &Mmu, block: usize, clean: bool) {
        let start = block * DIRTY_BLOCK_SIZE;
        let (into, from) = (self.layout(), other.layout());
        let word = |base: *mut u8, lanes: usize, i: usize| unsafe { (base.add(start * lanes) as *mut u64).add(i * lanes) };
        for i in 0..DIRTY_BLOCK_SIZE / WORD {
            unsafe {
                *word(into.contents, into.lanes, i) = *word(from.contents, from.lanes, i);
                *word(into.permissions, into.lanes, i) = restored(*word(from.permissions, from.lanes, i), clean);
            }
        }
    }

    // Restore one block in all `LANES` lanes that share `into`, from a memory with
    // a single lane, and tell whether it differed in any of them. The compiler
    // turns the loop into vector moves.
    #[target_feature(enable = "avx2")]
    unsafe fn restore_block<const LANES: usize>(into: Layout, from: Layout, block: usize) -> bool {
        let start = block * DIRTY_BLOCK_SIZE;
        let mut changes = 0;
        for i in 0..DIRTY_BLOCK_SIZE / WORD {
            // SAFETY: the caller passes a block inside both address spaces
            unsafe {
                let val = *(from.contents.add(start) as *const u64).add(i);
                let perms = restored(*(from.permissions.add(start) as *const u64).add(i), false);
                let row = &mut *(into.contents.add(start * LANES) as *mut [u64; LANES]).add(i);
                for word in row { changes |= std::mem::replace(word, val) ^ val; }
                let row = &mut *(into.permissions.add(start * LANES) as *mut [u64; LANES]).add(i);
                for word in row { changes |= std::mem::replace(word, perms) ^ perms; }
            }
        }
        changes != 0
    }

    // Restore the listed blocks in all `LANES` lanes of a group, and count for each
    // how long no case changed it. Every `review` resets, this drops the blocks
    // that stayed idle for so long, and returns whether it did. They become clean,
    // so that the next write to one lists it again.
    fn restore_listed<const LANES: usize>(&mut self, other: &Mmu) -> bool {
        assert!(self.store.lanes == LANES && other.store.lanes == 1);
        let (into, from) = (self.layout(), other.layout());
        for (&block, idle) in self.dirty.iter().zip(&mut self.idle) {
            // SAFETY: `main` checks the processor for AVX2, and lists hold blocks of the address space
            let changed = unsafe { Self::restore_block::<LANES>(into, from, block as usize) };
            *idle = if changed { 0 } else { idle.saturating_add(1) };
        }
        self.resets = self.resets.wrapping_add(1);
        if self.resets % review(LANES) != 0 { return false; }
        let before = self.dirty.len();
        let mut at = 0;
        while at < self.dirty.len() {
            if (self.idle[at] as u32) < review(LANES) {
                at += 1;
                continue;
            }
            self.idle.swap_remove(at);
            let block = self.dirty.swap_remove(at) as usize;
            self.dirty_map[block / 64] &= !(1 << (block % 64));
            for i in 0..DIRTY_BLOCK_SIZE / WORD * LANES {
                // SAFETY: the same
                unsafe {
                    let perms = (into.permissions.add(block * DIRTY_BLOCK_SIZE * LANES) as *mut u64).add(i);
                    *perms = restored(*perms, true);
                }
            }
        }
        self.dirty.len() != before
    }

    // Turn new memory back into zeros without any permissions
    fn wipe(&mut self, new: Range<usize>) {
        if new.is_empty() { return; }
        let lanes = self.store.lanes;
        assert!(new.start % WORD == 0 && new.end <= self.store.total());
        self.each_touched(new, None, |part| for base in [self.contents(), self.permissions()] {
            // SAFETY: the assertion keeps this lane's words inside of memory
            unsafe {
                if lanes == 1 {
                    base.add(part.start).write_bytes(0, part.len());
                } else {
                    for at in part.clone().step_by(WORD) { *(base.add(at * lanes) as *mut u64) = 0; }
                }
            }
        });
    }

    // Reset the address space to the state of another address space, which this
    // one is a fork of.
    //
    // Most cases write the same blocks: stack frames and the globals of the
    // parser. A reset therefore keeps the blocks in the list and dirty, so that the
    // next case writes them without a detour through Rust.
    pub fn reset(&mut self, other: &Mmu) {
        if self.store.lanes == 1 && other.store.lanes == 1 {
            self.restore_listed::<1>(other);
        } else {
            for at in 0..self.dirty.len() { self.copy_block(other, self.dirty[at] as usize, false); }
        }
        let new = self.new_memory();
        for part in new.clone() { self.wipe(part); }
        Self::forget_worn(&mut [&mut *self]);
        self.reset_tables(other);
        self.drop_pending(new);
    }

    // The same for a whole group. A block that one lane changed then counts as
    // changed by all lanes, so that one store restores a word of all of them.
    pub fn reset_group(mut lanes: [&mut Mmu; GROUP], other: &Mmu) {
        assert!(lanes.iter().enumerate().all(|(i, lane)| lane.store.lanes == GROUP && lane.lane == i));
        let [first, rest @ ..] = &mut lanes;
        for lane in rest.iter() {
            for &block in &lane.dirty { first.list_block(block); }
        }
        let dropped = first.restore_listed::<GROUP>(other);
        for lane in rest.iter_mut() {
            // Every list is a part of the first one, so equal lengths mean equal lists
            if !dropped && lane.dirty.len() == first.dirty.len() { continue; }
            for &block in &lane.dirty { lane.dirty_map[block as usize / 64] = 0; }
            lane.dirty.clone_from(&first.dirty);
            lane.idle.clone_from(&first.idle);
            for &block in &lane.dirty { lane.dirty_map[block as usize / 64] |= 1 << (block % 64); }
        }
        let mut new = first.new_memory();
        let mut ends = [[0; GROUP]; 2];
        for (at, part) in new.iter_mut().enumerate() {
            ends[at] = std::array::from_fn(|lane| if lane == 0 { part.end } else { rest[lane - 1].new_memory()[at].end });
            part.end = ends[at].into_iter().max().unwrap();
        }
        for (part, ends) in new.clone().into_iter().zip(&ends).filter(|(part, _)| !part.is_empty()) {
            assert!(part.start % WORD == 0 && part.end <= first.store.total());
            first.each_touched(part, Some(ends), |part| for base in [first.contents(), first.permissions()] {
                // SAFETY: the assertion keeps the rows of all lanes inside of memory
                unsafe { base.add(part.start * GROUP).write_bytes(0, part.len().next_multiple_of(WORD) * GROUP); }
            });
        }
        Self::forget_worn(&mut lanes);
        for lane in lanes.iter_mut() { lane.reset_tables(other); }
        for lane in lanes.iter_mut() { lane.drop_pending(new.clone()); }
        lanes[0].store.lazy.store(false, Relaxed);
    }

    // Undo the changes to everything beside the contents and permissions
    fn reset_tables(&mut self, other: &Mmu) {
        debug_assert!(self.floor == other.arena.start, "a reset leads back to the fork");
        self.restore_learned(other);
        // Restore allocation base
        self.alloc_base = other.alloc_base;
        self.reserve_used = 0;

        // Undo the changes to the allocations, latest first
        while let Some((base, previous)) = self.allocation_log.pop() { self.set_size(base, previous); }
        let (first, count) = (self.sizes_start, self.sizes.len());
        let size_at = |at: usize| ((at - first) / ALIGN).min(count);
        // No allocation starts in a page that nobody touched
        let mut sizes = std::mem::take(&mut self.sizes);
        self.each_touched(self.floor..self.arena.start, None, |part| sizes[size_at(part.start)..size_at(part.end)].fill(0));
        self.sizes = sizes;
        self.unmapped.clone_from(&other.unmapped);
        self.arena = other.arena.clone();
        if self.reused {
            self.quarantine.clone_from(&other.quarantine);
            self.reused = false;
        } else {
            self.quarantine.truncate(other.quarantine.len());
        }
        if self.shadows_changed {
            self.shadows.clone_from(&other.shadows);
            self.shadows_changed = false;
        }
        let version = if self.forgotten == other.forgotten { other.code_version } else { mix(other.code_version, self.forgotten) };
        if self.code_version != version {
            self.code.clone_from(&other.code);
            self.code_version = version;
        }
        if self.far_changed {
            for at in other.far_pieces.len()..self.far_pieces.len() { self.withdraw(self.far_pieces[at]); }
            self.far.clone_from(&other.far);
            self.far_pieces.clone_from(&other.far_pieces);
            self.far_changed = false;
        }
    }

    // First address where the contents or permissions of two address spaces
    // differ, among the blocks that either one changed
    pub fn first_difference(&self, other: &Mmu) -> Option<usize> {
        for mmu in [self, other] { mmu.settle(&(0..usize::MAX)); }
        let word = |base: *mut u8, lanes: usize, at: usize| unsafe { *(base.add(at * lanes) as *const u64) };
        let (one, two) = (self.layout(), other.layout());
        // Two memories may have learned about different code
        let plain = self.learned.is_empty() && other.learned.is_empty();
        let learned = if plain { 0 } else { PermBit::Execute as u8 };
        let keep = u64::from_ne_bytes([!(PermBit::Clean as u8 | learned); 8]);
        self.changed().chain(other.changed()).find_map(|block| {
            let start = block as usize * DIRTY_BLOCK_SIZE;
            (start..start + DIRTY_BLOCK_SIZE).step_by(WORD).find(|&at| {
                word(one.contents, one.lanes, at) != word(two.contents, two.lanes, at)
                    || (word(one.permissions, one.lanes, at) ^ word(two.permissions, two.lanes, at)) & keep != 0
            })
        }).map(|at| self.try_guest_addr(at).or_else(|| other.try_guest_addr(at)).map_or(at, |a| a.0))
    }

    // Whether a range holds the same in two address spaces, whatever their lists of
    // changed blocks say
    #[cfg(test)]
    pub fn matches(&self, other: &Mmu, at: VirtAddr, size: usize) -> bool {
        let places = |mmu: &Mmu| mmu.range(at, size, Perm(0)).unwrap();
        places(self).zip(places(other)).all(|(a, b)| self.bytes(a..a + 1) == other.bytes(b..b + 1) && self.perm(a) == other.perm(b))
    }

    pub fn layout(&self) -> Layout {
        let (size, lanes) = (self.store.size, self.store.lanes);
        Layout { contents: self.contents(), permissions: self.permissions(), size, lanes }
    }

    fn contents(&self) -> *mut u8 {
        unsafe { self.store.contents.add(self.lane * WORD) }
    }

    pub fn table(&self) -> Table { self.store.table }

    // Bytes of storage for each lane. With a lookup table, this limits offsets
    // the way that `len` limits addresses otherwise.
    pub fn span(&self) -> usize { self.store.total() }

    #[inline(always)]
    fn entry_at(&self, index: usize) -> *mut u64 {
        debug_assert!(index < self.store.table.entries);
        // SAFETY: the table lies in front of the contents
        unsafe { (self.store.pages.base as *mut u64).add(index * self.store.lanes + self.lane) }
    }

    #[inline(always)]
    fn entry(&self, index: usize) -> u64 { unsafe { *self.entry_at(index) } }

    fn set_entry(&mut self, index: usize, distance: u64) { unsafe { *self.entry_at(index) = distance; } }

    // The entry for no piece at all. It leads one piece of its index to the end of the
    // storage, namely the second one from address 0 on. The others then lead further, or
    // back by at least the table's reach, which gives huge numbers.
    fn vacant(&self, index: usize) -> u64 {
        let piece = self.store.table.entries + index;
        (self.store.total().next_multiple_of(FAR_PIECE) as u64).wrapping_sub((piece * FAR_PIECE) as u64)
    }

    // Enter a piece at an offset of the storage into the table, unless another
    // piece has its entry.
    //
    // The lanes of a group enter nothing, so their tables stay equal, and vector code
    // looks up one entry for all of them. It also marks an address that the lanes
    // disagree about with a base near 2^63, which must not lead anywhere.
    fn publish(&mut self, piece: usize, offset: usize) {
        const MARK: usize = 1 << 63;
        let marks = piece * FAR_PIECE >= MARK - (1 << 32) && piece * FAR_PIECE < MARK + (1 << 32);
        let table = self.store.table;
        if table.entries == 0 || self.store.lanes > 1 || marks { return; }
        let index = table.index(piece);
        if self.entry(index) == self.vacant(index) && table.is_safe(piece, self.store.total().div_ceil(FAR_PIECE)) {
            self.set_entry(index, (offset as u64).wrapping_sub((piece * FAR_PIECE) as u64));
        }
    }

    fn withdraw(&mut self, piece: usize) {
        let Some(&offset) = self.far.get(&piece) else { return };
        if self.store.table.entries == 0 { return; }
        let index = self.store.table.index(piece);
        if self.entry(index) == (offset as u64).wrapping_sub((piece * FAR_PIECE) as u64) { self.set_entry(index, self.vacant(index)); }
    }

    // Where `size` bytes lie in the storage, if the lookup table knows it and they
    // stay in one piece
    #[inline(always)]
    fn translate(&self, addr: usize, size: usize) -> Option<usize> {
        if self.store.table.entries == 0 { return None; }
        let at = addr.wrapping_add(self.entry(self.store.table.index(addr / FAR_PIECE)) as usize);
        (at < self.store.total() && at % FAR_PIECE + size <= FAR_PIECE).then_some(at)
    }

    // The same for a few words from this address on, also without a table
    #[inline(always)]
    fn translate_words(&self, addr: usize, words: usize) -> Option<usize> {
        if addr < self.store.size - words * WORD { Some(addr) } else { self.translate(addr, words * WORD) }
    }

    fn permissions(&self) -> *mut u8 {
        unsafe { self.contents().add(self.store.distance) }
    }

    // Distance of a guest byte from the start of its lane
    #[inline(always)]
    fn offset(&self, addr: usize) -> usize {
        match self.store.lanes {
            1 => addr,
            lanes => (addr & !(WORD - 1)) * lanes + addr % WORD,
        }
    }

    #[inline(always)]
    fn pieces(&self, range: Range<usize>) -> Pieces {
        debug_assert!(range.end <= self.store.total());
        Pieces { at: range.start, end: range.end, whole: self.store.lanes == 1 }
    }

    // Views of one piece. Callers pass ranges that they checked against the size
    // of memory, and that `pieces` split.
    #[inline(always)]
    fn bytes(&self, piece: Range<usize>) -> &[u8] {
        unsafe { core::slice::from_raw_parts(self.contents().add(self.offset(piece.start)), piece.len()) }
    }

    #[inline(always)]
    fn bytes_mut(&mut self, piece: Range<usize>) -> &mut [u8] {
        unsafe { core::slice::from_raw_parts_mut(self.contents().add(self.offset(piece.start)), piece.len()) }
    }

    #[inline(always)]
    fn perms(&self, piece: Range<usize>) -> &[Perm] {
        unsafe { core::slice::from_raw_parts(self.permissions().add(self.offset(piece.start)) as *const Perm, piece.len()) }
    }

    #[inline(always)]
    fn perms_mut(&mut self, piece: Range<usize>) -> &mut [Perm] {
        unsafe { core::slice::from_raw_parts_mut(self.permissions().add(self.offset(piece.start)) as *mut Perm, piece.len()) }
    }

    #[inline(always)]
    fn perm(&self, at: usize) -> Perm {
        Perm(self.perms(at..at + 1)[0].0 & !(PermBit::Clean as u8))
    }

    // Copy from guest memory, whatever its permissions
    #[inline(always)]
    fn copy_out(&self, range: Range<usize>, buf: &mut [u8]) {
        for piece in self.pieces(range.clone()) {
            let into = &mut buf[piece.start - range.start..piece.end - range.start];
            // A copy of known length takes one move, and any other one a call
            match <&mut [u8; WORD]>::try_from(&mut *into) {
                Ok(word) => word.copy_from_slice(self.bytes(piece)),
                Err(_) => into.copy_from_slice(self.bytes(piece)),
            }
        }
    }

    #[inline(always)]
    fn copy_in(&mut self, range: Range<usize>, buf: &[u8]) {
        for piece in self.pieces(range.clone()) {
            let part = &buf[piece.start - range.start..piece.end - range.start];
            match <&[u8; WORD]>::try_from(part) {
                Ok(word) => self.bytes_mut(piece).copy_from_slice(word),
                Err(_) => self.bytes_mut(piece).copy_from_slice(part),
            }
        }
    }

    // The permissions of an aligned word
    #[inline(always)]
    fn perms_word(&mut self, at: usize) -> &mut u64 {
        debug_assert!(at % WORD == 0 && at + WORD <= self.store.total());
        unsafe { &mut *(self.permissions().add(at * self.store.lanes) as *mut u64) }
    }

    // The permissions of the words in a range, without those of other bytes
    #[inline(always)]
    fn perm_words(&self, range: &Range<usize>) -> impl Iterator<Item = (u64, u64)> + '_ {
        debug_assert!(range.end <= self.store.total());
        let (base, lanes) = (self.permissions(), self.store.lanes);
        Words { at: range.start, end: range.end }.map(move |(at, mask)| unsafe { (*(base.add(at * lanes) as *const u64) & mask, mask) })
    }

    // Every permission that at least one byte of a range has
    #[inline(always)]
    fn union(&self, range: &Range<usize>) -> u8 {
        let all = self.perm_words(range).fold(0, |acc, (perms, _)| acc | perms);
        all.to_ne_bytes().into_iter().fold(0, |acc, perms| acc | perms)
    }

    // Large blocks of the heap
    //
    // An image parser asks for megabytes, fills a few rows of them, and gives them back.
    // So the heap only notes the permissions of the whole pages inside of a large block,
    // and their bytes keep none. Generated code then leaves the first access to Rust,
    // which gives the page its permissions. A reset skips the pages that nobody touched.
    //
    // Whoever reads or changes permissions here must settle the range first, unless
    // missing permissions only make it leave the work to others. `range` does that for
    // its callers. Only a fork has such pages, and only its own thread uses it.
    #[inline(always)]
    fn settle(&self, range: &Range<usize>) {
        if self.store.lazy.load(Relaxed) { self.settle_pages(range); }
    }

    #[cold]
    fn settle_pages(&self, range: &Range<usize>) {
        for new in self.new_memory() {
            let (start, end) = (range.start.max(new.start), range.end.min(new.end));
            if start >= end { continue; }
            for page in start / PAGE_SIZE..end.div_ceil(PAGE_SIZE) {
                // SAFETY: new memory lies in the window
                if unsafe { *self.pending(page) } != 0 { self.open_page(page); }
            }
        }
    }

    // The entry of this lane for a page of the window
    #[inline(always)]
    fn pending(&self, page: usize) -> *mut u8 {
        debug_assert!(page < self.store.size.div_ceil(PAGE_SIZE));
        unsafe { self.store.pending.base.add(page * self.store.lanes + self.lane) }
    }

    // Give the bytes of a pending page their permissions. The other lanes of a group
    // mostly need the page next, and a row costs no more than one of its words.
    fn open_page(&self, page: usize) {
        let (lanes, start) = (self.store.lanes, page * PAGE_SIZE);
        // SAFETY: the page lies in the window, and the lanes of a group share a thread
        unsafe {
            let entry = *self.pending(page);
            let (perm, row) = (entry & !WAITS, self.pending(page).sub(self.lane));
            if (0..lanes).all(|lane| *row.add(lane) == entry) {
                self.permissions().sub(self.lane * WORD).add(start * lanes).write_bytes(perm, PAGE_SIZE * lanes);
                row.write_bytes(0, lanes);
            } else {
                for at in (start..start + PAGE_SIZE).step_by(WORD) { *(self.permissions().add(at * lanes) as *mut u64) = every(perm); }
                *self.pending(page) = 0;
            }
        }
    }

    // The pages of a block of new memory that may stay pending: those inside of a large
    // one, if nothing changed them since the fork. The page where the block starts is not among
    // them, so `reset_tables` finds the entry of `sizes`.
    #[cold]
    fn idle_pages(&self, block: &Range<usize>) -> Option<Range<usize>> {
        if block.len() < LARGE { return None; }
        let (start, end) = ((block.start / PAGE_SIZE + 1) * PAGE_SIZE, block.end / PAGE_SIZE * PAGE_SIZE);
        let floor = if self.arena.contains(&block.start) { self.floor } else { self.reserve_floor.max(self.reserve_used) };
        if start < floor { return None; }
        let clean = |at: usize| self.dirty_map[at / DIRTY_BLOCK_SIZE / 64] >> (at / DIRTY_BLOCK_SIZE % 64) as u32 == 0;
        let before = self.inherited.partition_point(|&block| (block as usize) < start / DIRTY_BLOCK_SIZE);
        let inherited = self.inherited.get(before).is_some_and(|&block| (block as usize) < end / DIRTY_BLOCK_SIZE);
        (!inherited && (start..end).step_by(PAGE_SIZE).all(clean)).then_some(start..end)
    }

    // Call `visit` for the parts of new memory that this lane may have touched, or any
    // lane of a group, whose new memory ends at `ends`. This leaves out the pages that
    // are still pending. Behind its end, a lane writes only to blocks of its list.
    fn each_touched(&self, new: Range<usize>, ends: Option<&[usize; GROUP]>, mut visit: impl FnMut(Range<usize>)) {
        let (mut start, end) = (new.start, new.end);
        if start < end && self.store.lazy.load(Relaxed) {
            for page in start / PAGE_SIZE..end.div_ceil(PAGE_SIZE) {
                // SAFETY: new memory lies in the window
                let waits = |lane: usize| unsafe { *self.pending(page).sub(self.lane).add(lane) != 0 };
                let idle = match ends {
                    Some(ends) => (0..GROUP).all(|lane| ends[lane] <= page * PAGE_SIZE || waits(lane)),
                    None => waits(self.lane),
                };
                if !idle { continue; }
                if start < page * PAGE_SIZE { visit(start..page * PAGE_SIZE); }
                start = (page + 1) * PAGE_SIZE;
            }
        }
        if start < end { visit(start..end); }
    }

    // Forget the pending pages of this lane. Their bytes hold zeros.
    fn drop_pending(&mut self, new: [Range<usize>; 2]) {
        if !self.store.lazy.load(Relaxed) { return; }
        for part in new.into_iter().filter(|part| !part.is_empty()) {
            // SAFETY: new memory lies in the window
            for page in part.start / PAGE_SIZE..part.end.div_ceil(PAGE_SIZE) { unsafe { *self.pending(page) = 0; } }
        }
        if self.store.lanes == 1 { self.store.lazy.store(false, Relaxed); }
    }

    // Remember how far the memory behind `reserve_floor` is in use
    #[inline(always)]
    fn note_use(&mut self, range: &Range<usize>) {
        if range.end > self.reserve_floor && range.start < self.alloc_end { self.reserve_used = self.reserve_used.max(range.end); }
    }

    // Let the pages of a range that `idle_pages` found wait for their first access
    fn postpone(&mut self, pages: Range<usize>, perm: u8) {
        if pages.is_empty() { return; }
        self.note_use(&pages);
        // SAFETY: new memory lies in the window
        for page in pages.start / PAGE_SIZE..pages.end / PAGE_SIZE { unsafe { *self.pending(page) = WAITS | perm; } }
        self.store.lazy.store(true, Relaxed);
    }

    // Give every byte of a range the same permissions. Pending pages stay pending.
    #[inline(always)]
    fn fill_perms(&mut self, range: Range<usize>, perm: Perm) {
        if self.store.lazy.load(Relaxed) { self.fill_pages(range, perm) } else { self.write_perms(range, perm) }
    }

    #[cold]
    fn fill_pages(&mut self, range: Range<usize>, perm: Perm) {
        for part in by_page(range) {
            let page = part.start / PAGE_SIZE;
            // SAFETY: the test keeps the page in the window
            if part.start < self.store.size && unsafe { *self.pending(page) } != 0 {
                if part.len() == PAGE_SIZE {
                    unsafe { *self.pending(page) = WAITS | perm.0; }
                    continue;
                }
                self.open_page(page);
            }
            self.write_perms(part, perm);
        }
    }

    fn write_perms(&mut self, range: Range<usize>, perm: Perm) {
        self.note_use(&range);
        if self.store.lanes == 1 {
            self.perms_mut(range).fill(perm);
            return;
        }
        Words { at: range.start, end: range.end }.for_each(|(at, mask)| {
            let word = self.perms_word(at);
            *word = *word & !mask | every(perm.0) & mask;
        });
    }

    // Change every permission in a range
    fn update_perms(&mut self, range: Range<usize>, mut change: impl FnMut(&mut Perm)) {
        for piece in self.pieces(range) { self.perms_mut(piece).iter_mut().for_each(&mut change); }
    }

    // Remember that a range changed, so that a reset restores it
    #[inline(always)]
    pub fn mark(&mut self, range: Range<usize>) {
        if range.is_empty() || range.start >= self.floor && range.end <= self.arena.start { return; }
        let new = range.end > self.reserve_floor && range.end <= self.alloc_base.0;
        let range = if new { range.start..self.reserve_floor } else { range };
        if range.is_empty() { return; }
        for block in range.start / DIRTY_BLOCK_SIZE..=(range.end - 1) / DIRTY_BLOCK_SIZE {
            if self.dirty_map[block / 64] >> (block % 64) & 1 == 0 { self.mark_block(block); }
        }
    }

    // Add a block to the list, unless the list holds it
    #[inline(always)]
    fn list_block(&mut self, block: u32) {
        let (word, bit) = (&mut self.dirty_map[block as usize / 64], 1 << (block % 64));
        if *word & bit == 0 {
            *word |= bit;
            self.dirty.push(block);
            self.idle.push(0);
        }
    }

    fn mark_block(&mut self, block: usize) {
        self.list_block(block as u32);
        let keep = every(!(PermBit::Clean as u8));
        let lanes = self.store.lanes;
        unsafe {
            let perms = self.permissions().add(block * DIRTY_BLOCK_SIZE * lanes) as *mut u64;
            for i in 0..DIRTY_BLOCK_SIZE / WORD { *perms.add(i * lanes) &= keep; }
        }
    }

    // Let the guest run bytes that it may also write, because it turned out that they
    // hold code. The caller has made sure that they are what every case starts with.
    // Returns whether that is new. A stack or a heap next to them costs nothing.
    //
    // This outlives a reset. A write takes the right to run the bytes away until then.
    // It also changes the version of the code, and so does this function if it gives
    // the right back. All memories with equal versions therefore run the same code,
    // as long as they agree on what they learned.
    pub fn learn_code(&mut self, addr: VirtAddr, size: usize) -> bool {
        const EXECUTE: u8 = PermBit::Execute as u8;
        let (mut new, mut regained) = (false, false);
        for at in addr.0..addr.0.saturating_add(size) {
            let Ok(range) = self.range(VirtAddr(at), 1, Perm(0)) else { continue };
            let known = self.note_learned(range.start);
            self.update_perms(range, |perm| {
                new |= perm.0 & EXECUTE == 0;
                regained |= perm.0 & EXECUTE == 0 && known;
                perm.0 |= EXECUTE;
            });
        }
        if regained { self.code_version = mix(self.code_version, addr.0 as u64); }
        new
    }

    // The same bytes hold code in another lane of the group, but this one changed them
    pub fn refuse_code(&mut self, addr: VirtAddr, size: usize) {
        let mut new = false;
        for at in addr.0..addr.0.saturating_add(size) {
            if let Ok(range) = self.range(VirtAddr(at), 1, Perm(0)) { new |= !self.note_learned(range.start); }
        }
        if new { self.code_version = mix(self.code_version, !addr.0 as u64); }
    }

    // Add a byte to the learned code. Returns whether it was there before.
    fn note_learned(&mut self, at: usize) -> bool {
        let bytes = &mut self.learned.entry((at / DIRTY_BLOCK_SIZE) as u32).or_default().bytes;
        let bit = 1 << (at % DIRTY_BLOCK_SIZE);
        let known = *bytes & bit != 0;
        *bytes |= bit;
        known
    }

    // The guest wrote to a range, so it may no longer run what the range held.
    // Returns whether that was learned code.
    fn overwrite_learned(&mut self, range: &Range<usize>) -> bool {
        let mut any = false;
        for block in range.start / DIRTY_BLOCK_SIZE..range.end.div_ceil(DIRTY_BLOCK_SIZE) {
            let Some(learned) = self.learned.get_mut(&(block as u32)) else { continue };
            let start = block * DIRTY_BLOCK_SIZE;
            let part = range.start.max(start)..range.end.min(start + DIRTY_BLOCK_SIZE);
            let bytes = !0u128 >> (DIRTY_BLOCK_SIZE - part.len()) << (part.start - start);
            if learned.bytes & bytes == 0 { continue; }
            any = true;
            learned.writes = learned.writes.saturating_add(1);
            self.update_perms(part, |perm| perm.0 &= !(PermBit::Execute as u8));
        }
        any
    }

    // A corrupt pointer can lead into a buffer, whose bytes then count as code
    // although every case writes them. After some writes, all lanes forget the code of
    // such a block. Translations that cover it end with a new version of all code.
    fn forget_worn(lanes: &mut [&mut Mmu]) {
        let mut worn: Vec<u32> = Vec::new();
        for lane in lanes.iter().filter(|lane| !lane.learned.is_empty()) {
            worn.extend(lane.learned.iter().filter(|(_, learned)| learned.writes >= MAX_REWRITES).map(|(&block, _)| block));
        }
        worn.sort_unstable();
        worn.dedup();
        for lane in lanes {
            for &block in &worn {
                lane.learned.remove(&block);
                lane.forgotten = mix(lane.forgotten, block as u64);
                let start = block as usize * DIRTY_BLOCK_SIZE;
                lane.update_perms(start..start + DIRTY_BLOCK_SIZE, |perm| perm.0 &= !(PermBit::Execute as u8));
            }
        }
    }

    // A reset copied the permissions of the changed blocks from a memory that may have
    // learned about other code
    fn restore_learned(&mut self, other: &Mmu) {
        if self.learned.is_empty() && other.learned.is_empty() { return; }
        for i in 0..self.dirty.len() {
            let block = self.dirty[i];
            let bytes = match self.learned.get(&block) {
                Some(learned) => learned.bytes,
                None if other.learned.contains_key(&block) => 0,
                None => continue,
            };
            let start = block as usize * DIRTY_BLOCK_SIZE;
            let mut at = 0;
            self.update_perms(start..start + DIRTY_BLOCK_SIZE, |perm| {
                perm.0 &= !(PermBit::Execute as u8);
                if bytes >> at & 1 != 0 { perm.0 |= PermBit::Execute as u8; }
                at += 1;
            });
        }
    }

    // Give the code a new version if the range overlaps it. `state` stands for
    // the new contents.
    fn note_code(&mut self, range: &Range<usize>, state: u64) {
        let learned = !self.learned.is_empty() && self.overwrite_learned(range);
        if learned || self.code.iter().any(|code| code.start < range.end && range.start < code.end) {
            self.code_version = [range.start as u64, range.len() as u64, state].into_iter().fold(self.code_version, mix);
        }
    }

    // Whether new permissions for this range may give the code a new version
    fn holds_code(&self, range: &Range<usize>) -> bool {
        let learned = || (range.start / DIRTY_BLOCK_SIZE..range.end.div_ceil(DIRTY_BLOCK_SIZE)).any(|block| self.learned.contains_key(&(block as u32)));
        self.code.iter().any(|code| code.start < range.end && range.start < code.end) || !self.learned.is_empty() && learned()
    }

    fn note_perms(&mut self, range: &Range<usize>, perm: Perm) {
        if perm.0 & PermBit::Execute as u8 != 0 && !range.is_empty() && !self.code.contains(range) {
            self.code.push(range.clone());
        }
        self.note_code(range, perm.0 as u64);
    }

    // Size of the address space
    pub fn len(&self) -> usize {
        self.store.size
    }

    pub fn uninit(&self) -> UninitMode {
        self.uninit
    }

    // Get the size of an allocation
    pub fn get_alloc_size(&self, base: VirtAddr) -> Option<usize> {
        match self.size_index(base) {
            Some(at) => (self.sizes[at] as usize).checked_sub(1),
            None if self.allocations.is_empty() => None,
            None => self.allocations.get(&base).copied(),
        }
    }

    // Entry of `sizes` for an address, if it has one
    fn size_index(&self, base: VirtAddr) -> Option<usize> {
        let at = base.0.wrapping_sub(self.sizes_start);
        (at % ALIGN == 0 && at / ALIGN < self.sizes.len()).then_some(at / ALIGN)
    }

    // Note the size of the allocation at `base`, or that none is there. Returns
    // the size before.
    fn set_size(&mut self, base: VirtAddr, size: Option<usize>) -> Option<usize> {
        match (self.size_index(base), size) {
            (Some(at), _) => (std::mem::replace(&mut self.sizes[at], size.map_or(0, |size| size as u32 + 1)) as usize).checked_sub(1),
            (None, Some(size)) => self.allocations.insert(base, size),
            (None, None) => self.allocations.remove(&base),
        }
    }

    // Take `size` bytes of address space from the bump allocator. This never
    // reuses an address, so the memory still holds zeros.
    pub fn reserve(&mut self, size: usize, align: usize) -> Result<VirtAddr, MmuError> {
        let base = self.alloc_base.0.next_multiple_of(align);
        let end = base.checked_add(size).ok_or(MmuError::AddressOverflow(VirtAddr(base), size))?;
        if end > self.alloc_end {
            return Err(MmuError::OutOfMemory(format!("No room for {size:#x} bytes at {base:#x}")));
        }
        self.alloc_base = VirtAddr(end);
        Ok(VirtAddr(base))
    }

    // Take whole pages. Once the bump allocator runs out, this reuses pages that
    // the guest unmapped. Delaying the reuse catches accesses to stale mappings.
    pub fn reserve_pages(&mut self, size: usize) -> Result<VirtAddr, MmuError> {
        self.reserve(size, PAGE_SIZE).or_else(|e| {
            let at = self.unmapped.iter().position(|&(_, len)| len >= size).ok_or(e)?;
            let (base, len) = self.unmapped[at];
            if len == size {
                self.unmapped.remove(at);
            } else {
                self.unmapped[at] = (base + size, len - size);
            }
            Ok(VirtAddr(base))
        })
    }

    // Remove whole pages from the address space. Pages beyond `alloc_end`
    // (far memory on 64-bit guests, or high fixed mappings on 32-bit guests)
    // do not return to `reserve_pages`.
    pub fn unmap(&mut self, addr: VirtAddr, size: usize) -> Result<(), MmuError> {
        self.set_perms(addr, size, Perm(PermBit::Unknown as u8))?;
        if addr.0 >= self.alloc_end { return Ok(()); }
        let (mut start, mut end) = (addr.0, addr.0.saturating_add(size).min(self.alloc_end));
        if start >= end { return Ok(()); }
        // Merge with neighbours, so that larger mappings fit again
        self.unmapped.retain(|&(base, len)| {
            let touches = base <= end && start <= base + len;
            if touches {
                start = start.min(base);
                end = end.max(base + len);
            }
            !touches
        });
        self.unmapped.push((start, end - start));
        Ok(())
    }

    // Give the heap a region of its own
    pub fn set_arena(&mut self, arena: Range<usize>, gap: usize) {
        assert!(self.floor == usize::MAX && self.arena.is_empty(), "only a new address space may choose its arena");
        // Every size in the arena must fit into an entry of `sizes`
        let arena = arena.start.next_multiple_of(ALIGN)..arena.end.min(arena.start.saturating_add(u32::MAX as usize - 1));
        self.sizes = vec![0; arena.len().div_ceil(ALIGN)];
        self.sizes_start = arena.start;
        self.arena = arena;
        self.heap_gap = gap;
    }

    // Allocate a region of memory as uninitialized permissions
    pub fn alloc(&mut self, size: usize) -> Result<VirtAddr, MmuError> {
        self.alloc_aligned(size, 0x10)
    }

    // Allocate `size` bytes at a multiple of `align`, which must be a power of
    // two and at least 16
    pub fn alloc_aligned(&mut self, size: usize, align: usize) -> Result<VirtAddr, MmuError> {
        // Leave a gap, so that an overflow never lands in the next allocation
        // right away
        let capacity = size.checked_add(self.heap_gap + 0xF).ok_or(MmuError::AddressOverflow(VirtAddr(0), size))? & !0xF;
        let base = self.take_memory(capacity, align)?;

        // Mark the memory as un-initialized and writable
        // Notice the use of size instead of the rounded size
        // The alignment padding stays inaccessible, so small overflows fault
        let mut perm = PermBit::ReadAfterWrite as u8 | PermBit::Write as u8;
        if self.uninit == UninitMode::Off {
            perm |= PermBit::Read as u8;
        }
        self.set_perms(base, size, Perm(perm))?;
        // No allocation starts in a pending page (see `idle_pages`)
        self.settle(&(base.0..base.0 + 1));
        // Aligned word loads may read past the end of the allocation
        let tail = size.next_multiple_of(UNINIT_WORD) - size;
        if tail > 0 { self.set_perms(VirtAddr(base.0 + size), tail, Perm(PermBit::Tail as u8))?; }

        // Track the allocation
        self.log_allocation(base, Some(size));

        Ok(base)
    }

    // Fresh memory for the next allocation, where `take_memory` finds it as well. None if
    // it has to reuse freed memory, or if the guest ran code there before, because a
    // change of permissions then changes the version of the code as well.
    fn fresh_place(&self, size: usize) -> Option<Range<usize>> {
        let capacity = size.checked_add(self.heap_gap + ALIGN - 1)? & !(ALIGN - 1);
        let after = |start: usize| start.next_multiple_of(ALIGN)..start.next_multiple_of(ALIGN).saturating_add(capacity);
        let mut place = after(self.arena.start);
        if place.end > self.arena.end {
            place = after(self.alloc_base.0);
            if place.end > self.alloc_end || self.reserve_floor == usize::MAX || self.quarantine.iter().any(|&(_, len)| len >= capacity) { return None; }
        }
        (place.end <= self.len() && !self.holds_code(&place)).then_some(place)
    }

    // Take the memory that `fresh_place` found
    fn take_place(&mut self, place: &Range<usize>) {
        if place.end <= self.arena.end && place.start >= self.arena.start { self.arena.start = place.end; } else { self.alloc_base = VirtAddr(place.end); }
    }

    // The permissions of a new allocation. `zeroed` stands for calloc, whose bytes
    // all hold a value.
    fn fresh_perms(&self, zeroed: bool) -> u8 {
        let readable = PermBit::Read as u8 | PermBit::Write as u8;
        match self.uninit {
            _ if zeroed => readable,
            UninitMode::Off => readable | PermBit::ReadAfterWrite as u8,
            _ => PermBit::ReadAfterWrite as u8 | PermBit::Write as u8,
        }
    }

    // `alloc` for the usual case: fresh memory from the arena. Returns None, and
    // changes nothing, if the arena has no room, or if `zeroed` asks for zeros and
    // the memory holds something else.
    pub fn alloc_fresh(&mut self, size: usize, zeroed: bool) -> Option<VirtAddr> {
        let place = self.fresh_place(size)?;
        let (base, filled) = (place.start, place.start + size);
        if size >= LARGE {
            if let Some(idle) = self.idle_pages(&(base..filled)) { return self.alloc_large(place, size, idle, zeroed); }
        }
        if zeroed && !self.holds_zeros(base..filled) { return None; }
        self.take_place(&place);
        for (range, perm) in [
            (base..filled, self.fresh_perms(zeroed)),
            (filled..filled.next_multiple_of(UNINIT_WORD), PermBit::Tail as u8),
        ] {
            if range.is_empty() { continue; }
            self.write_perms(range.clone(), Perm(perm));
            self.mark(range);
        }
        self.log_allocation(VirtAddr(base), Some(size));
        Some(VirtAddr(base))
    }

    // `alloc_fresh` for a block with pages that wait for their first access
    #[cold]
    fn alloc_large(&mut self, place: Range<usize>, size: usize, idle: Range<usize>, zeroed: bool) -> Option<VirtAddr> {
        let (base, filled) = (place.start, place.start + size);
        let outside = [base..idle.start, idle.end..filled];
        if zeroed && !outside.iter().all(|part| self.holds_zeros(part.clone())) { return None; }
        self.take_place(&place);
        let perm = self.fresh_perms(zeroed);
        for part in outside { self.write_perms(part, Perm(perm)); }
        self.write_perms(filled..filled.next_multiple_of(UNINIT_WORD), Perm(PermBit::Tail as u8));
        self.mark(base..filled.next_multiple_of(UNINIT_WORD));
        self.postpone(idle, perm);
        self.log_allocation(VirtAddr(base), Some(size));
        Some(VirtAddr(base))
    }

    fn holds_zeros(&self, range: Range<usize>) -> bool {
        let (contents, lanes) = (self.contents(), self.store.lanes);
        // SAFETY: the callers pass ranges of the window
        let word = |at: usize| unsafe { *(contents.add(at * lanes) as *const u64) };
        range.step_by(WORD).fold(0, |any, at| any | word(at)) == 0
    }

    // realloc for the usual case: move an allocation to fresh memory. Returns None,
    // and changes nothing, if that is not possible.
    pub fn move_fresh(&mut self, from: VirtAddr, size: usize) -> Option<VirtAddr> {
        let old = self.get_alloc_size(from)?;
        if from.0.checked_add(old)? > self.len() || self.holds_code(&(from.0..from.0 + old)) { return None; }
        let to = self.alloc_fresh(size, false)?;
        self.copy_allocation(from, to, old.min(size)).expect("both allocations lie in the window");
        self.free(from);
        Some(to)
    }

    fn log_allocation(&mut self, base: VirtAddr, size: Option<usize>) {
        let previous = self.set_size(base, size);
        if !(self.floor..self.arena.start).contains(&base.0) { self.allocation_log.push((base, previous)); }
    }

    // Find room for an allocation: fresh memory from the arena, then freed
    // memory, then anything that is left
    fn take_memory(&mut self, capacity: usize, align: usize) -> Result<VirtAddr, MmuError> {
        let base = self.arena.start.next_multiple_of(align);
        if base.checked_add(capacity).is_some_and(|end| end <= self.arena.end) {
            self.arena.start = base + capacity;
            return Ok(VirtAddr(base));
        }
        let fits = |&(base, len): &(usize, usize)| len >= capacity && base % align == 0;
        if let Some(at) = self.quarantine.iter().position(fits) {
            let (base, len) = self.quarantine.remove(at);
            self.reused = true;
            if len > capacity { self.quarantine.push((base + capacity, len - capacity)); }
            return Ok(VirtAddr(base));
        }
        self.reserve(capacity, align)
    }

    // Free an allocation. Returns false if none starts at this address.
    pub fn free(&mut self, base: VirtAddr) -> bool {
        let Some(size) = self.get_alloc_size(base) else { return false };
        let _ = self.set_perms(base, size, Perm(PermBit::Freed as u8));
        self.log_allocation(base, None);
        self.quarantine.push((base.0, (size + self.heap_gap + 0xF) & !0xF));
        true
    }

    // `free` for memory where the guest never ran code. Otherwise this changes
    // nothing and returns false, as `free` does without an allocation.
    pub fn quick_free(&mut self, base: VirtAddr) -> bool {
        self.get_alloc_size(base).is_some_and(|size| !self.holds_code(&(base.0..base.0.saturating_add(size)))) && self.free(base)
    }

    // Size of the allocation that starts at this address in every lane, if the
    // permissions of its bytes concern nobody else
    fn group_size(lanes: &[&mut Mmu; GROUP], base: VirtAddr) -> Option<usize> {
        let size = lanes[0].get_alloc_size(base)?;
        let end = base.0.checked_add(size)?;
        // Equal versions of the code mean equal places of it
        (end <= lanes[0].len() && lanes[1..].iter().all(|lane| lane.get_alloc_size(base) == Some(size))
            && !lanes[0].holds_code(&(base.0..end))).then_some(size)
    }

    // `alloc_fresh` for all lanes of a group at once. Returns None, and changes
    // nothing, unless every lane has fresh memory at the same place.
    pub fn alloc_group(lanes: &mut [&mut Mmu; GROUP], size: usize, zeroed: bool) -> Option<VirtAddr> {
        let first = &*lanes[0];
        let place = first.fresh_place(size)?;
        let agree = if first.arena.contains(&place.start) {
            lanes.iter().all(|lane| lane.arena == first.arena && lane.floor <= place.start)
        } else {
            lanes.iter().all(|lane| lane.arena.end == first.arena.end && lane.fresh_place(size).as_ref() == Some(&place))
        };
        if !agree { return None; }
        let (base, filled, last) = (place.start, place.start + size, size % WORD);
        let perms = every(first.fresh_perms(zeroed));
        let idle = |lane: &Mmu| if size < LARGE { None } else { lane.idle_pages(&(base..filled)) };
        let idle = idle(first).filter(|_| lanes[1..].iter().all(|lane| idle(lane).is_some())).unwrap_or(filled..filled);
        // SAFETY: the arena lies in the storage, whose rows hold a word of each lane
        unsafe {
            let row = |base: *mut u8, at: usize| base.add(at * GROUP) as *mut [u64; GROUP];
            for part in [base..idle.start, idle.end..filled] {
                if zeroed && !Self::all_zero(row(first.contents(), part.start), part.len().div_ceil(WORD)) { return None; }
            }
            for part in [base..idle.start, idle.end..filled] {
                row(first.permissions(), part.start).write_bytes(perms as u8, part.len() / WORD);
            }
            if !idle.is_empty() {
                first.pending(idle.start / PAGE_SIZE).write_bytes(WAITS | perms as u8, idle.len() / PAGE_SIZE * GROUP);
                first.store.lazy.store(true, Relaxed);
            }
            if last > 0 {
                // The rest of the last word is out of bounds
                let word = perms & mask_below(last) | every(PermBit::Tail as u8) & !mask_below(last);
                *row(first.permissions(), filled - last) = [word; GROUP];
            }
        }
        // A reset wipes all new memory, so mostly no list has to note it
        for lane in lanes {
            lane.take_place(&place);
            lane.note_use(&place);
            lane.mark(base..filled.next_multiple_of(WORD));
            lane.log_allocation(VirtAddr(base), Some(size));
        }
        Some(VirtAddr(base))
    }

    #[target_feature(enable = "avx2")]
    unsafe fn all_zero(rows: *const [u64; GROUP], count: usize) -> bool {
        let mut any = _mm256_setzero_si256();
        for i in 0..count { any = _mm256_or_si256(any, unsafe { _mm256_load_si256(rows.add(i) as *const __m256i) }); }
        _mm256_testz_si256(any, any) != 0
    }

    // `free` for all lanes of a group at once. Returns false, and changes nothing,
    // unless every lane has an allocation of the same size there.
    pub fn free_group(lanes: &mut [&mut Mmu; GROUP], base: VirtAddr) -> bool {
        let Some(size) = Self::group_size(lanes, base) else { return false };
        let freed = PermBit::Freed as u8;
        let lazy = lanes[0].store.lazy.load(Relaxed);
        let (whole, pages) = if lazy { (0, size) } else { (size, 0) };
        // SAFETY: `group_size` checked the range
        let fill = |lanes: &[&mut Mmu; GROUP], at: usize, len: usize| unsafe { Self::fill_rows(lanes[0].permissions(), at, [every(freed); GROUP], len) };
        fill(lanes, base.0, whole);
        for part in by_page(base.0..base.0 + pages) {
            // SAFETY: the block lies in the window
            if lanes.iter().all(|lane| unsafe { *lane.pending(part.start / PAGE_SIZE) } == 0) {
                fill(lanes, part.start, part.len());
            } else {
                for lane in lanes.iter_mut() { lane.fill_perms(part.clone(), Perm(freed)); }
            }
        }
        for lane in lanes {
            lane.mark(base.0..base.0 + size);
            lane.log_allocation(base, None);
            lane.quarantine.push((base.0, (size + lane.heap_gap + 0xF) & !0xF));
        }
        true
    }

    // `move_fresh` for all lanes of a group at once
    pub fn move_group(lanes: &mut [&mut Mmu; GROUP], from: VirtAddr, size: usize) -> Option<VirtAddr> {
        let kept = Self::group_size(lanes, from)?.min(size);
        // SAFETY: `group_size` checked the old place, and `alloc_group` the new one
        unsafe {
            // Each lane keeps a table of its own for undefined bits from registers
            if Self::survey_group(lanes, from.0, kept).0 & PermBit::Shadowed as u8 != 0 { return None; }
            let to = Self::alloc_group(lanes, size, false)?;
            for lane in lanes.iter() { lane.settle(&(to.0..to.0 + kept)); }
            Self::copy_rows(lanes[0].contents(), to.0, from.0, kept, !0);
            Self::copy_rows(lanes[0].permissions(), to.0, from.0, kept, every(!(PermBit::Clean as u8)));
            Self::free_group(lanes, from);
            Some(to)
        }
    }

    // Whether the guest never wrote the byte at this address
    pub fn is_undefined(&self, addr: VirtAddr) -> bool {
        self.range(addr, 1, Perm(0)).is_ok_and(|r| self.perm(r.start).0 & PermBit::ReadAfterWrite as u8 != 0)
    }

    // Whether this address lies in a freed allocation
    pub fn is_freed(&self, addr: VirtAddr) -> bool {
        self.range(addr, 1, Perm(0)).is_ok_and(|r| self.perm(r.start).0 & PermBit::Freed as u8 != 0)
    }

    // Copy the contents of one allocation to another, together with the state of
    // every byte
    pub fn copy_allocation(&mut self, from: VirtAddr, to: VirtAddr, size: usize) -> Result<(), MmuError> {
        if size == 0 { return Ok(()); }
        let (sources, targets) = (self.split_or_single(from, size, Perm(0))?, self.split_or_single(to, size, Perm(0))?);
        let (mut si, mut ti, mut soff, mut toff, mut copied) = (0, 0, 0, 0, 0);
        while copied < size {
            let (s, t) = (&sources[si], &targets[ti]);
            let chunk = (s.len() - soff).min(t.len() - toff);
            let sr = s.start + soff..s.start + soff + chunk;
            let tr = t.start + toff..t.start + toff + chunk;
            // Both addresses are multiples of 16, so whole words correspond
            let (contents, permissions, lanes) = (self.contents(), self.permissions(), self.store.lanes);
            const KEPT: u64 = every(!(PermBit::Clean as u8));
            for (at, mask) in (Words { at: tr.start, end: tr.end }) {
                for (base, kept) in [(contents, !0), (permissions, KEPT)] {
                    // SAFETY: both ranges lie in the storage
                    unsafe {
                        let from = *(base.add((at - tr.start + sr.start) * lanes) as *const u64) & kept;
                        let into = base.add(at * lanes) as *mut u64;
                        *into = *into & !mask | from & mask;
                    }
                }
            }
            self.mark(tr.clone());
            if !self.shadows.is_empty() {
                for word in 0..chunk.div_ceil(UNINIT_WORD) {
                    if let Some(&shadow) = self.shadows.get(&(sr.start / UNINIT_WORD + word)) {
                        self.shadows.insert(tr.start / UNINIT_WORD + word, shadow);
                        self.shadows_changed = true;
                    }
                }
            }
            copied += chunk;
            soff += chunk;
            toff += chunk;
            if soff == s.len() { si += 1; soff = 0; }
            if toff == t.len() { ti += 1; toff = 0; }
        }
        Ok(())
    }

    // Translate a storage offset back to its guest address
    fn try_guest_addr(&self, offset: usize) -> Option<VirtAddr> {
        if offset < self.store.size { return Some(VirtAddr(offset)); }
        let rel = offset - self.store.size;
        let piece = *self.far_pieces.get(rel / FAR_PIECE).filter(|&&piece| piece != GAP)?;
        Some(VirtAddr(piece * FAR_PIECE + rel % FAR_PIECE))
    }

    fn guest_addr(&self, offset: usize) -> VirtAddr {
        self.try_guest_addr(offset).unwrap_or(VirtAddr(offset))
    }

    // Make far pieces behind the flat window available for a mapping. Missing
    // pieces receive consecutive offsets so one mapping stays contiguous.
    pub fn reach(&mut self, addr: VirtAddr, size: usize) -> Result<(), MmuError> {
        if size == 0 { return Ok(()); }
        let end = addr.0.checked_add(size).ok_or(MmuError::AddressOverflow(addr, size))?;
        if end <= self.len() { return Ok(()); }
        let start = addr.0.max(self.len());
        let (first, last) = (start / FAR_PIECE, (end - 1) / FAR_PIECE);
        let missing = |piece: &usize| !self.far.contains_key(piece);
        let mut needed = (first..=last).filter(missing).count();
        if self.store.table.entries > 0 { needed += (first..=last).filter(|p| missing(p) && (*p == first || !missing(&(p - 1)))).count(); }
        if (self.far_pieces.len() + needed) * FAR_PIECE > self.store.far {
            return Err(MmuError::OutOfMemory(format!("Far memory exhausted for {size:#x} bytes at {:#x}", addr.0)));
        }
        for piece in first..=last {
            if self.far.contains_key(&piece) { continue; }
            let before = self.far_pieces.last().copied().unwrap_or((self.store.size / FAR_PIECE).wrapping_sub(1));
            if self.store.table.entries > 0 && before.wrapping_add(1) != piece { self.far_pieces.push(GAP); }
            let offset = self.store.size + self.far_pieces.len() * FAR_PIECE;
            self.far.insert(piece, offset);
            self.far_pieces.push(piece);
            self.far_changed = true;
            self.publish(piece, offset);
        }
        Ok(())
    }

    // Storage offset range of a contiguous access, or an error if the access
    // leaves mapped memory or crosses a seam between non-consecutive pieces.
    // Single-range callers (such as `read_undefined`, `write_undefined` and
    // `try_store`) reject seams; bulk range methods split across them.
    #[inline(always)]
    fn range(&self, addr: VirtAddr, size: usize, expected: Perm) -> Result<Range<usize>, MmuError> {
        let range = self.place(addr, size, expected)?;
        self.settle(&range);
        Ok(range)
    }

    // The same without a look at pending pages
    #[inline(always)]
    fn place(&self, addr: VirtAddr, size: usize, expected: Perm) -> Result<Range<usize>, MmuError> {
        let end = addr.0.checked_add(size).ok_or(MmuError::AddressOverflow(addr, size))?;
        if end <= self.len() { return Ok(addr.0..end); }
        if let Some(at) = self.translate(addr.0, size) { return Ok(at..at + size); }
        self.far_range(addr, size, end, expected)
    }

    #[cold]
    fn far_range(&self, addr: VirtAddr, size: usize, end: usize, expected: Perm) -> Result<Range<usize>, MmuError> {
        let missing = |at| Err(MmuError::InvalidPerms(expected, VirtAddr(at), size, Perm(PermBit::Unknown as u8)));
        if size == 0 {
            if let Some(&base) = self.far.get(&(addr.0 / FAR_PIECE)) {
                let off = base + addr.0 % FAR_PIECE;
                return Ok(off..off);
            }
            if addr.0 % FAR_PIECE == 0 && addr.0 > 0 {
                if let Some(&prev) = self.far.get(&(addr.0 / FAR_PIECE - 1)) {
                    let off = prev + FAR_PIECE;
                    return Ok(off..off);
                }
            }
            return missing(addr.0);
        }
        // An access crossing the end of the flat window is not contiguous in storage
        if addr.0 < self.len() { return missing(self.len()); }
        let (first, last) = (addr.0 / FAR_PIECE, (end - 1) / FAR_PIECE);
        let Some(&base) = self.far.get(&first) else { return missing(addr.0); };
        for piece in first + 1..=last {
            if self.far.get(&piece) != Some(&(base + (piece - first) * FAR_PIECE)) {
                return missing(piece * FAR_PIECE);
            }
        }
        Ok(base + addr.0 % FAR_PIECE..base + (end - first * FAR_PIECE))
    }

    // Split a guest range at the window end and at seams between non-consecutive
    // far pieces, merging adjacent pieces whose storage offsets follow each other.
    #[cold]
    fn split_range(&self, addr: VirtAddr, size: usize, expected: Perm) -> Result<Vec<Range<usize>>, MmuError> {
        if size == 0 { return self.range(addr, 0, expected).map(|r| vec![r]); }
        let end = addr.0.checked_add(size).ok_or(MmuError::AddressOverflow(addr, size))?;
        let mut out: Vec<Range<usize>> = Vec::new();
        let mut at = addr.0;
        if at < self.len() {
            let stop = end.min(self.len());
            self.settle(&(at..stop));
            out.push(at..stop);
            at = stop;
        }
        while at < end {
            let piece = at / FAR_PIECE;
            let next = end.min((piece + 1) * FAR_PIECE);
            let Some(&base) = self.far.get(&piece) else {
                return Err(MmuError::InvalidPerms(expected, VirtAddr(at), size, Perm(PermBit::Unknown as u8)));
            };
            let seg = base + at % FAR_PIECE..base + (next - piece * FAR_PIECE);
            if out.last().is_some_and(|prev| prev.end == seg.start) {
                out.last_mut().unwrap().end = seg.end;
            } else {
                out.push(seg);
            }
            at = next;
        }
        Ok(out)
    }

    fn split_or_single(&self, addr: VirtAddr, size: usize, expected: Perm) -> Result<Vec<Range<usize>>, MmuError> {
        match self.range(addr, size, expected) {
            Ok(range) => Ok(vec![range]),
            Err(_) => self.split_range(addr, size, expected),
        }
    }

    // Verify that every byte in a storage range carries all `expected` bits
    #[inline(always)]
    fn check_storage(&self, range: &Range<usize>, size: usize, expected: Perm) -> Result<(), MmuError> {
        let lacking = self.perm_words(range).fold(0, |acc, (perms, mask)| acc | !perms & mask);
        if lacking & every(expected.0) != 0 {
            // The common case needs no position, so find the byte only now
            let at = range.clone().find(|&at| self.perm(at).0 & expected.0 != expected.0).unwrap();
            return Err(MmuError::InvalidPerms(expected, self.guest_addr(at), size, self.perm(at)));
        }
        Ok(())
    }

    // Set permissions for a region of memory
    pub fn set_perms(&mut self, addr: VirtAddr, size: usize, perm: Perm) -> Result<(), MmuError> {
        if let Ok(range) = self.place(addr, size, perm) {
            self.fill_perms(range.clone(), perm);
            self.note_perms(&range, perm);
            // A reset must restore the permissions as well as the contents
            self.mark(range);
            return Ok(());
        }
        for range in self.split_range(addr, size, perm)? {
            self.fill_perms(range.clone(), perm);
            self.note_perms(&range, perm);
            self.mark(range);
        }
        Ok(())
    }

    // Make memory uninitialized again across one storage range, from `range.end`
    // down to `range.start` or to the first non-writable byte. Returns true if a
    // non-writable byte stopped the scan early.
    fn forget_storage(&mut self, range: Range<usize>) -> bool {
        const WRITE: u8 = PermBit::Write as u8;
        const FRESH: u8 = PermBit::ReadAfterWrite as u8;
        const GONE: u8 = PermBit::Read as u8 | PermBit::Shadowed as u8;
        self.settle(&range);
        let (start, end) = (range.start, range.end);
        let mut at = end;
        let mut stopped = false;
        while at > start {
            if at % WORD == 0 && at - start >= WORD {
                let perms = self.perms_word(at - WORD);
                if *perms & every(WRITE) == every(WRITE) {
                    *perms = (*perms | every(FRESH)) & !every(GONE);
                    at -= WORD;
                    continue;
                }
            }
            let perm = &mut self.perms_mut(at - 1..at)[0];
            if perm.0 & WRITE == 0 {
                stopped = true;
                break;
            }
            perm.0 = (perm.0 | FRESH) & !GONE;
            at -= 1;
        }
        self.mark(at..end);
        stopped
    }

    // Make memory uninitialized again, from `end` down to `start` or to the
    // first byte that the guest cannot write
    pub fn forget(&mut self, start: usize, end: usize) {
        if self.uninit == UninitMode::Off || start >= end {
            return;
        }
        if end <= self.len() {
            self.forget_storage(start..end);
            return;
        }
        let Ok(ranges) = self.split_or_single(VirtAddr(start), end - start, Perm(0)) else { return };
        for range in ranges.into_iter().rev() {
            if self.forget_storage(range) { break; }
        }
    }

    // The same for bytes that generated code found in the storage
    pub fn forget_places(&mut self, range: Range<usize>) { self.forget_storage(range); }

    // Change permissions the way mprotect does. Bytes that no write has touched
    // stay uninitialized instead of becoming readable.
    pub fn protect(&mut self, addr: VirtAddr, size: usize, perm: Perm) -> Result<(), MmuError> {
        let raw = PermBit::ReadAfterWrite as u8;
        let read = PermBit::Read as u8;
        let apply = |mmu: &mut Self, range: Range<usize>| {
            mmu.update_perms(range.clone(), |p| {
                *p = match p.0 & (raw | read) == raw && perm.0 & read != 0 {
                    true => Perm((perm.0 & !read) | raw),
                    false => perm,
                }
            });
            mmu.note_perms(&range, perm);
            mmu.mark(range);
        };
        if let Ok(range) = self.range(addr, size, perm) {
            apply(self, range);
            return Ok(());
        }
        for range in self.split_range(addr, size, perm)? {
            apply(self, range);
        }
        Ok(())
    }

    // Replace a region with `data` followed by zeros, ignoring the current
    // permissions. The loader and mmap use this.
    pub fn map(&mut self, addr: VirtAddr, size: usize, data: &[u8], perm: Perm) -> Result<(), MmuError> {
        let data = &data[..data.len().min(size)];
        if let Ok(range) = self.place(addr, size, perm) {
            let filled = range.start + data.len();
            let code = perm.0 & PermBit::Execute as u8 != 0;
            // Pages behind the data hold zeros already if nobody used them before
            let fresh = !code && range.start >= self.reserve_used && range.end <= self.alloc_base.0;
            let idle = if fresh { self.idle_pages(&(filled..range.end)) } else { None }.unwrap_or(range.end..range.end);
            self.settle(&range);
            self.copy_in(range.start..filled, data);
            for part in [filled..idle.start, idle.end..range.end] {
                for piece in self.pieces(part) { self.bytes_mut(piece).fill(0); }
            }
            if code { self.code_version = mix(self.code_version, hash_bytes(data)); }
            self.write_perms(range.start..idle.start, perm);
            self.write_perms(idle.end..range.end, perm);
            self.postpone(idle, perm.0);
            self.note_perms(&range, perm);
            self.mark(range);
            return Ok(());
        }
        let ranges = self.split_range(addr, size, perm)?;
        let mut pos = 0;
        for range in ranges {
            let len = range.len();
            let take = data.len().saturating_sub(pos).min(len);
            if take > 0 { self.copy_in(range.start..range.start + take, &data[pos..pos + take]); }
            for piece in self.pieces(range.start + take..range.end) { self.bytes_mut(piece).fill(0); }
            self.fill_perms(range.clone(), perm);
            self.note_perms(&range, perm);
            self.mark(range);
            pos += len;
        }
        if perm.0 & PermBit::Execute as u8 != 0 { self.code_version = mix(self.code_version, hash_bytes(data)); }
        Ok(())
    }

    // Overwrite bytes whatever their permissions, which stay the same
    pub fn patch(&mut self, addr: VirtAddr, data: &[u8]) -> Result<(), MmuError> {
        if let Ok(range) = self.range(addr, data.len(), Perm(PermBit::Write as u8)) {
            self.copy_in(range.clone(), data);
            self.note_code(&range, hash_bytes(data));
            self.mark(range);
            return Ok(());
        }
        let ranges = self.split_range(addr, data.len(), Perm(PermBit::Write as u8))?;
        let mut pos = 0;
        for range in ranges {
            let part = &data[pos..pos + range.len()];
            self.copy_in(range.clone(), part);
            self.note_code(&range, hash_bytes(part));
            self.mark(range);
            pos += part.len();
        }
        Ok(())
    }

    // Check that every byte has the expected permissions
    pub fn check(&self, addr: VirtAddr, size: usize, expected: Perm) -> Result<(), MmuError> {
        if let Ok(range) = self.range(addr, size, expected) {
            return self.check_storage(&range, size, expected);
        }
        for range in self.split_range(addr, size, expected)? {
            self.check_storage(&range, size, expected)?;
        }
        Ok(())
    }

    // Copy memory after checking that every byte has the expected permissions
    pub fn read_vec(&self, addr: VirtAddr, size: usize, expected: Perm) -> Result<Vec<u8>, MmuError> {
        // The guest chooses the size, so check it before the host allocates
        if size > self.store.total() {
            return Err(MmuError::InvalidPerms(expected, addr, size, Perm(PermBit::Unknown as u8)));
        }
        let mut out = vec![0; size];
        self.read_with_perms(addr, &mut out, expected)?;
        Ok(out)
    }

    // Write from `buf` to `addr`, initializing exactly those bytes
    pub fn write_from(&mut self, addr: VirtAddr, buf: &[u8]) -> Result<(), MmuError> {
        self.write_bytes(addr, buf, 1)
    }

    // Write from `buf` to `addr` on behalf of a guest store instruction. The
    // uninit policy decides how many bytes become readable.
    #[inline(always)]
    pub fn store_from(&mut self, addr: VirtAddr, buf: &[u8]) -> Result<(), MmuError> {
        let granule = if self.uninit == UninitMode::Word { UNINIT_WORD } else { 1 };
        self.write_bytes(addr, buf, granule)
    }

    // Write `buf`. If some of its bytes were uninitialized, make them readable,
    // together with every other uninitialized byte in the aligned blocks of
    // `granule` bytes around them.
    #[inline(always)]
    fn write_bytes(&mut self, addr: VirtAddr, buf: &[u8], granule: usize) -> Result<(), MmuError> {
        if buf.is_empty() {
            return Ok(());
        }
        if let Ok(range) = self.range(addr, buf.len(), Perm(PermBit::Write as u8)) {
            self.check_storage(&range, buf.len(), Perm(PermBit::Write as u8))?;
            self.write_storage(range, buf, granule);
            return Ok(());
        }
        self.write_bytes_split(addr, buf, granule)
    }

    #[inline(always)]
    fn write_storage(&mut self, range: Range<usize>, buf: &[u8], granule: usize) {
        self.copy_in(range.clone(), buf);
        self.mark(range.clone());

        let union = self.union(&range);
        if union & PermBit::Execute as u8 != 0 { self.note_code(&range, hash_bytes(buf)); }
        if union & PermBit::ReadAfterWrite as u8 != 0 {
            let around = range.start & !(granule - 1)..range.end.next_multiple_of(granule);
            self.initialize(range, around);
        }
    }

    #[cold]
    fn write_bytes_split(&mut self, addr: VirtAddr, buf: &[u8], granule: usize) -> Result<(), MmuError> {
        let ranges = self.split_range(addr, buf.len(), Perm(PermBit::Write as u8))?;
        for range in &ranges {
            self.check_storage(range, buf.len(), Perm(PermBit::Write as u8))?;
        }
        let mut pos = 0;
        for range in ranges {
            let part = &buf[pos..pos + range.len()];
            self.write_storage(range, part, granule);
            pos += part.len();
        }
        Ok(())
    }

    // Copy bytes that the guest may read, whether they hold defined values or
    // not, up to the first byte that it may not read. Returns the number of bytes
    // copied, and the address of the first byte with undefined bits among them.
    pub fn peek(&self, addr: VirtAddr, buf: &mut [u8]) -> (usize, Option<usize>) {
        // Most buffers are defined up to the end of their block, so one pass over
        // the permissions finds where the slow part starts
        let read = PermBit::Read as u8;
        let mut done = 0;
        if let Ok(range) = self.range(addr, buf.len(), Perm(read)) {
            let lacking = self.perm_words(&range).fold(0, |acc, (perms, mask)| acc | !perms & mask) & every(read);
            done = match lacking {
                0 => buf.len(),
                _ => range.clone().position(|at| self.perm(at).0 & read == 0).unwrap_or(buf.len()),
            };
            self.copy_out(range.start..range.start + done, &mut buf[..done]);
            if done == buf.len() { return (done, None); }
        }
        let (got, undefined) = self.peek_bytes(VirtAddr(addr.0 + done), &mut buf[done..]);
        (done + got, undefined)
    }

    // The same, one byte at a time
    fn peek_bytes(&self, addr: VirtAddr, buf: &mut [u8]) -> (usize, Option<usize>) {
        let mut undefined = None;
        for (i, byte) in buf.iter_mut().enumerate() {
            let Some(guest) = addr.0.checked_add(i) else { return (i, undefined) };
            let Ok(range) = self.range(VirtAddr(guest), 1, Perm(0)) else { return (i, undefined) };
            let perm = self.perm(range.start).0;
            if perm & PermBit::Read as u8 == 0 {
                if perm & PermBit::ReadAfterWrite as u8 == 0 { return (i, undefined); }
                let bits = match self.shadows.get(&(range.start / UNINIT_WORD)) {
                    Some(shadow) if perm & PermBit::Shadowed as u8 != 0 => shadow.bits[range.start % UNINIT_WORD],
                    _ => 0xFF,
                };
                if bits != 0 { undefined.get_or_insert(guest); }
            }
            let mut one = [0];
            self.copy_out(range, &mut one);
            *byte = one[0];
        }
        (buf.len(), undefined)
    }

    // Make the uninitialized bytes of the word at `addr` readable without
    // writing them. This lets the guest continue after an uninitialized read.
    pub fn accept_uninit(&mut self, addr: VirtAddr) {
        let start = VirtAddr(addr.0 & !(UNINIT_WORD - 1));
        if let Ok(word) = self.range(start, UNINIT_WORD, Perm(0)) {
            self.initialize(word.clone(), word.clone());
            self.mark(word);
        }
    }

    // Make the bytes of `written` readable, and those bytes of `around` that no
    // store has touched. Only bytes that carry ReadAfterWrite change, so this
    // cannot grant access beyond the end of an allocation. The size of memory is
    // a multiple of the word size, so a rounded range stays inside it.
    #[inline(always)]
    fn initialize(&mut self, written: Range<usize>, around: Range<usize>) {
        let (raw, shadowed) = (PermBit::ReadAfterWrite as u8, PermBit::Shadowed as u8);
        let union = self.union(&around);
        if union & shadowed != 0 {
            self.initialize_shadowed(written, around);
        } else if union & raw != 0 {
            const DOWN: u32 = (PermBit::ReadAfterWrite as u8 / PermBit::Read as u8).trailing_zeros();
            Words { at: around.start, end: around.end }.for_each(|(at, mask)| {
                let word = self.perms_word(at);
                let untouched = *word & every(raw) & mask;
                *word = (*word | untouched >> DOWN) & !untouched;
            });
        }
    }

    // The same for memory that received undefined bits from a register. A store
    // beside an undefined variable must not define the variable. A word without
    // a single defined bit is a copy of untouched memory, and opens as such.
    #[cold]
    fn initialize_shadowed(&mut self, written: Range<usize>, around: Range<usize>) {
        let (read, raw, shadowed) = (PermBit::Read as u8, PermBit::ReadAfterWrite as u8, PermBit::Shadowed as u8);
        for word in around.start / UNINIT_WORD..around.end.div_ceil(UNINIT_WORD) {
            let bytes = word * UNINIT_WORD..(word + 1) * UNINIT_WORD;
            let untouched = self.perms(bytes.clone()).iter().all(|p| p.0 & shadowed != 0)
                && self.shadows.get(&word).is_some_and(|s| s.bits == [0xFF; UNINIT_WORD]);
            for at in bytes.start.max(around.start)..bytes.end.min(around.end) {
                let p = &mut self.perms_mut(at..at + 1)[0];
                if p.0 & raw != 0 && (p.0 & shadowed == 0 || untouched || written.contains(&at)) {
                    p.0 = (p.0 | read) & !(raw | shadowed);
                }
            }
        }
    }

    // Read up to 16 bytes that failed the ordinary permission check because some
    // of them are undefined or lie just past an allocation. `cause` is the error
    // of that check, which comes back if the access is invalid after all.
    //
    // Vector code reads strings in pieces of 16 or 32 bytes, and may run past the
    // end of an allocation on the way. `wide` marks such a load: it counts the
    // bytes between the start of the piece and `addr`, plus one. Bytes outside
    // the allocation then count as undefined, as long as the piece starts inside.
    // Aligned pieces may also start up to 48 bytes behind the end, or lie in the
    // same 64-byte block as the start of an allocation, because SSE code fetches
    // whole blocks of 64 bytes before it looks at the first piece.
    // `PARTIAL` accepts any such bytes.
    #[cold]
    pub fn read_undefined(&self, addr: VirtAddr, size: usize, wide: usize, cause: MmuError) -> Result<(u128, Undefined), MmuError> {
        let Ok(range) = self.range(addr, size, Perm(PermBit::Read as u8)) else { return Err(cause) };
        let mut data = [0u8; 16];
        self.copy_out(range.clone(), &mut data[..size]);
        // Mostly nobody ever wrote to any of the bytes
        let state = PermBit::Read as u8 | PermBit::ReadAfterWrite as u8 | PermBit::Shadowed as u8;
        if self.uninit.tracks_copies() && range.start % UNINIT_WORD + size <= UNINIT_WORD
            && self.perms(range.clone()).iter().all(|perm| perm.0 & state == PermBit::ReadAfterWrite as u8)
        {
            return Ok((u128::from_le_bytes(data), Undefined { bits: (1 << (size * 8)) - 1, origin: addr.0 }));
        }
        let mut bits = [0u8; 16];
        let mut origin = None;
        let readable = PermBit::Read as u8 | PermBit::ReadAfterWrite as u8;
        let start = (addr.0 + 1).saturating_sub(wide);
        let inside = |guest: usize| self.range(VirtAddr(guest), 1, Perm(0)).is_ok_and(|r| self.perm(r.start).0 & readable != 0);
        let tolerant = wide == PARTIAL as usize || wide > 0 && (inside(start) || start % 16 == 0 && (start.saturating_sub(48)..(start | 63) + 1).any(inside));
        let base_word = range.start / UNINIT_WORD;
        for (i, at) in range.enumerate() {
            let guest = addr.0 + i;
            let perm = self.perm(at);
            let has = |bit: PermBit| perm.0 & bit as u8 != 0;
            let (state, from) = if has(PermBit::Read) {
                (0, guest)
            } else if has(PermBit::ReadAfterWrite) && self.uninit.tracks_copies() {
                match self.shadows.get(&(at / UNINIT_WORD)) {
                    Some(shadow) if has(PermBit::Shadowed) => (shadow.bits[at % UNINIT_WORD], shadow.origin),
                    _ => (0xFF, guest),
                }
            } else if has(PermBit::Tail) && i > 0 && at / UNINIT_WORD == base_word {
                // The access began inside the allocation and stays in its last
                // word. A store into that word defines all of it in word mode.
                let written = self.uninit == UninitMode::Word && self.perm(at & !(UNINIT_WORD - 1)).0 & PermBit::Read as u8 != 0;
                (if self.uninit.tracks_copies() && !written { 0xFF } else { 0 }, guest)
            } else if wide == PARTIAL as usize
                || tolerant && !has(PermBit::Freed) && !has(PermBit::ReadAfterWrite) && !has(PermBit::Write)
            {
                (if self.uninit.tracks_copies() { 0xFF } else { 0 }, guest)
            } else {
                return Err(MmuError::InvalidPerms(Perm(PermBit::Read as u8), VirtAddr(guest), size, perm));
            };
            bits[i] = state;
            if state != 0 { origin.get_or_insert(from); }
        }
        Ok((u128::from_le_bytes(data), Undefined { bits: u128::from_le_bytes(bits), origin: origin.unwrap_or(0) }))
    }

    // Store up to 16 bytes, some of whose bits are undefined
    #[cold]
    pub fn write_undefined(&mut self, addr: VirtAddr, buf: &[u8], undefined: Undefined) -> Result<(), MmuError> {
        let range = self.range(addr, buf.len(), Perm(PermBit::Write as u8))?;
        self.write_bytes(addr, buf, 1)?;
        if !self.uninit.tracks_copies() { return Ok(()); }
        let (read, raw, shadowed) = (PermBit::Read as u8, PermBit::ReadAfterWrite as u8, PermBit::Shadowed as u8);
        for (i, state) in undefined.bits.to_le_bytes().into_iter().take(buf.len()).enumerate() {
            if state == 0 { continue; }
            let at = range.start + i;
            let key = at / UNINIT_WORD;
            let room = self.shadows.len() < MAX_SHADOWS || self.shadows.contains_key(&key);
            let perm = &mut self.perms_mut(at..at + 1)[0];
            // Keep write-only memory unreadable
            if perm.0 & read == 0 { continue; }
            perm.0 = (perm.0 & !read) | raw;
            if room {
                perm.0 |= shadowed;
                let entry = self.shadows.entry(key).or_insert(Shadow { bits: [0; UNINIT_WORD], origin: 0 });
                entry.bits[at % UNINIT_WORD] = state;
                entry.origin = undefined.origin;
                self.shadows_changed = true;
            }
        }
        Ok(())
    }

    // Whether `try_store` will succeed for this access without changing memory
    pub fn can_store(&self, addr: u64, size: usize) -> bool {
        let write = Perm(PermBit::Write as u8);
        let Ok(range) = self.range(VirtAddr(addr as usize), size, write) else { return false };
        self.check_storage(&range, size, write).is_ok()
            && self.union(&range) & PermBit::Execute as u8 == 0
    }

    // Store on behalf of generated code. Returns false if the interpreter should
    // do it instead, because the store faults or changes code.
    pub fn try_store(&mut self, addr: u64, val: u64, size: usize) -> bool {
        let Ok(range) = self.range(VirtAddr(addr as usize), size, Perm(0)) else { return false };
        let code = self.union(&range) & PermBit::Execute as u8 != 0;
        !code && self.store_from(VirtAddr(addr as usize), &val.to_le_bytes()[..size]).is_ok()
    }

    // Store sizeof T bytes from `val` to `addr` as a guest instruction would
    #[inline(always)]
    pub fn write<T: Prim>(&mut self, addr: VirtAddr, val: T) -> Result<(), MmuError> {
        let tmp = unsafe { 
            core::slice::from_raw_parts(&val as *const T as *const u8, core::mem::size_of::<T>())
        };

        self.store_from(addr, tmp)
    }

    // Read from `addr` into `buf` with expected permissions
    #[inline(always)]
    pub fn read_with_perms(&self, addr: VirtAddr, buf: &mut [u8], expected_perm: Perm) -> Result<(), MmuError> {
        if let Ok(range) = self.range(addr, buf.len(), expected_perm) {
            self.check_storage(&range, buf.len(), expected_perm)?;
            self.copy_out(range, buf);
            return Ok(());
        }
        self.read_with_perms_split(addr, buf, expected_perm)
    }

    #[cold]
    fn read_with_perms_split(&self, addr: VirtAddr, buf: &mut [u8], expected_perm: Perm) -> Result<(), MmuError> {
        let ranges = self.split_range(addr, buf.len(), expected_perm)?;
        for range in &ranges {
            self.check_storage(range, buf.len(), expected_perm)?;
        }
        let mut pos = 0;
        for range in ranges {
            let len = range.len();
            self.copy_out(range, &mut buf[pos..pos + len]);
            pos += len;
        }
        Ok(())
    }

    // Read from `addr` into `buf`
    pub fn read_into(&self, addr: VirtAddr, buf: &mut [u8]) -> Result<(), MmuError> {
        self.read_with_perms(addr, buf, Perm(PermBit::Read as u8))
    }

    // Read of sizeof T bytes from `addr` with expected permissions
    #[inline(always)]
    pub fn read_perms<T: Prim>(&self, addr: VirtAddr, expected_perms: Perm) -> Result<T, MmuError> {
        let mut tmp = [0u8; 16]; // Largest supported primitive is u128
        self.read_with_perms(addr, &mut tmp[..std::mem::size_of::<T>()], expected_perms)?;
        Ok(unsafe { core::ptr::read_unaligned(tmp.as_ptr() as *const T) })
    }

    // Read a little-endian integer of 1, 2, 4 or 8 bytes
    #[inline(always)]
    pub fn read_sized(&self, addr: VirtAddr, size: usize) -> Result<u64, MmuError> {
        Ok(match size {
            1 => self.read::<u8>(addr)? as u64,
            2 => self.read::<u16>(addr)? as u64,
            4 => self.read::<u32>(addr)? as u64,
            _ => self.read::<u64>(addr)?,
        })
    }

    // Read of sizeof T bytes from `addr`
    #[inline(always)]
    pub fn read<T: Prim>(&self, addr: VirtAddr) -> Result<T, MmuError> {
        self.read_perms(addr, Perm(PermBit::Read as u8))
    }
}

// Bytes of a word, as bits 7 of each byte, that are zero. The lowest one is exact,
// and those above it may be wrong.
#[inline(always)]
pub const fn zeros(word: u64) -> u64 { word.wrapping_sub(every(1)) & !word & every(0x80) }

// Bytes of a word that are not zero, in the same form. All of them are exact.
#[inline(always)]
pub const fn filled(word: u64) -> u64 { ((word & every(0x7F)) + every(0x7F) | word) & every(0x80) }

// Bytes that the guest may read and that hold defined values, by the permissions
// of a word, in the same form
#[inline(always)]
pub const fn lacking(perms: u64) -> u64 {
    const UP: u32 = 0x80u8.trailing_zeros() - (PermBit::Read as u8).trailing_zeros();
    (!perms & every(PermBit::Read as u8)) << UP
}

// Memory that functions of the C library work on. `quick` functions do what most
// calls need, or change nothing and return false.
impl Mmu {
    // Eight bytes from any address on, with their permissions. Bytes without
    // memory have no permissions.
    #[inline(always)]
    pub fn eight(&self, addr: usize) -> (u64, u64) {
        match self.translate_words(addr, 2) {
            Some(at) => {
                self.settle(&(at..at + 2 * WORD));
                // SAFETY: both words lie in the storage
                unsafe { self.eight_at(at) }
            }
            None => self.eight_split(addr),
        }
    }

    // SAFETY: the storage holds both words that the bytes touch
    #[inline(always)]
    unsafe fn eight_at(&self, at: usize) -> (u64, u64) {
        let (contents, permissions, lanes) = (self.contents(), self.permissions(), self.store.lanes);
        let read = |base: *mut u8| unsafe {
            if lanes == 1 { return (base.add(at) as *const u64).read_unaligned(); }
            let (row, shift) = ((at & !(WORD - 1)) * lanes, at % WORD * 8);
            let low = *(base.add(row) as *const u64);
            if shift == 0 { return low; }
            low >> shift | *(base.add(row + WORD * lanes) as *const u64) << (64 - shift)
        };
        (read(contents), read(permissions))
    }

    #[inline(never)]
    fn eight_split(&self, addr: usize) -> (u64, u64) {
        if let Ok(range) = self.range(VirtAddr(addr), 2 * WORD, Perm(0)) { return unsafe { self.eight_at(range.start) }; }
        let (mut value, mut perms) = ([0; WORD], [0; WORD]);
        for i in 0..WORD {
            let Ok(range) = self.range(VirtAddr(addr.wrapping_add(i)), 1, Perm(0)) else { continue };
            perms[i] = self.perm(range.start).0;
            self.copy_out(range, &mut value[i..i + 1]);
        }
        (u64::from_ne_bytes(value), u64::from_ne_bytes(perms))
    }

    // The permissions that some byte of a range has, and those that all of them
    // have. This stops at the first page without a common permission, because a
    // guest may ask for gigabytes, most of which do not exist.
    #[inline(always)]
    fn survey(&self, range: &Range<usize>) -> (u8, u8) {
        let (mut any, mut all) = (0, 0xFF);
        let mut at = range.start;
        while at < range.end && all != 0 {
            let next = range.end.min((at & !(PAGE_SIZE - 1)) + PAGE_SIZE);
            let (some, every) = if self.store.lanes == 1 {
                // SAFETY: the engine needs AVX2 anyway, and the range lies in the storage
                unsafe { common(self.permissions().add(at), next - at) }
            } else {
                let (some, all) = self.perm_words(&(at..next))
                    .fold((0, !0), |(some, all), (perms, mask)| (some | perms, all & (perms | !mask)));
                (fold_bytes(some, |a, b| a | b), fold_bytes(all, |a, b| a & b))
            };
            (any, all) = (any | some, all & every);
            at = next;
        }
        (any, all)
    }

    // Where `size` writable bytes lie in the storage, if an ordinary store could
    // change all of them. The second value tells whether some are uninitialized.
    #[inline(always)]
    fn quick_target(&mut self, to: usize, size: usize) -> Option<(Range<usize>, bool)> {
        const WRITE: u8 = PermBit::Write as u8;
        const PLAIN: u8 = WRITE | PermBit::Read as u8 | PermBit::ReadAfterWrite as u8 | PermBit::Clean as u8;
        let range = self.range(VirtAddr(to), size, Perm(0)).ok()?;
        let (any, all) = self.survey(&range);
        if all & WRITE == 0 || any & !PLAIN != 0 { return None; }
        if any & PermBit::Clean as u8 != 0 { self.mark(range.clone()); }
        Some((range, any & PermBit::ReadAfterWrite as u8 != 0))
    }

    // Make written bytes readable, and what else a store would open around them
    #[inline(always)]
    fn open_target(&mut self, range: Range<usize>, fresh: bool) {
        if !fresh { return; }
        let granule = if self.uninit == UninitMode::Word { UNINIT_WORD } else { 1 };
        self.initialize(range.clone(), range.start & !(granule - 1)..range.end.next_multiple_of(granule));
    }

    // Copy memory as memmove does
    #[inline(always)]
    pub fn quick_copy(&mut self, to: usize, from: usize, size: usize) -> bool {
        if size == 0 { return true; }
        if size <= 2 * WORD {
            if let (Some(from), Some(to)) = (self.translate_words(from, 3), self.translate_words(to, 3)) {
                // Two words that may overlap cover all of it
                let (last, mask) = (size.saturating_sub(WORD), mask_below(size));
                // SAFETY: three words from both places on lie in the storage
                unsafe {
                    let ((low, a), (high, b)) = (self.eight_at(from), self.eight_at(from + last));
                    if lacking(a & b) & mask == 0 && self.put_small(to, last, mask, [low, high]) { return true; }
                }
            }
        } else if size <= MEDIUM && self.store.lanes == 1 {
            const WORDS: usize = MEDIUM / WORD;
            if let (Some(from), Some(to)) = (self.translate_words(from, WORDS), self.translate_words(to, WORDS)) {
                // SAFETY: the storage holds `MEDIUM` bytes from both places on
                unsafe {
                    let (contents, permissions) = (self.contents().add(from), self.permissions().add(from));
                    let places = quarters(size);
                    let perms = places.map(|at| _mm_loadu_si128(permissions.add(at) as *const __m128i));
                    let all = _mm_and_si128(_mm_and_si128(perms[0], perms[1]), _mm_and_si128(perms[2], perms[3]));
                    let read = _mm_set1_epi8(PermBit::Read as i8);
                    let readable = _mm_movemask_epi8(_mm_cmpeq_epi8(_mm_and_si128(all, read), read)) == 0xFFFF;
                    let values = places.map(|at| _mm_loadu_si128(contents.add(at) as *const __m128i));
                    if readable && self.put_medium(to, places, values) { return true; }
                }
            }
        }
        self.quick_copy_long(to, from, size)
    }

    // `put_small` for the pieces that `quarters` names. The caller has read all of
    // them, so they may overlap their source.
    #[inline(always)]
    unsafe fn put_medium(&mut self, to: usize, places: [usize; 4], values: [__m128i; 4]) -> bool {
        unsafe {
            let (contents, permissions) = (self.contents().add(to), self.permissions().add(to));
            let open = _mm_set1_epi8((PermBit::Read as u8 | PermBit::Write as u8) as i8);
            let same = places.map(|at| _mm_cmpeq_epi8(_mm_loadu_si128(permissions.add(at) as *const __m128i), open));
            let same = _mm_and_si128(_mm_and_si128(same[0], same[1]), _mm_and_si128(same[2], same[3]));
            if _mm_movemask_epi8(same) != 0xFFFF { return false; }
            for (at, value) in places.into_iter().zip(values) { _mm_storeu_si128(contents.add(at) as *mut __m128i, value); }
        }
        true
    }

    // Store the words of `values` at `to` and `last` bytes behind it, as far as
    // `mask` goes, into memory that a store has opened before
    #[inline(always)]
    unsafe fn put_small(&mut self, to: usize, last: usize, mask: u64, values: [u64; 2]) -> bool {
        if self.store.lanes != 1 { return false; }
        const OPEN: u64 = every(PermBit::Read as u8 | PermBit::Write as u8);
        unsafe {
            let ((low, a), (high, b)) = (self.eight_at(to), self.eight_at(to + last));
            if ((a ^ OPEN) | (b ^ OPEN)) & mask != 0 { return false; }
            let base = self.contents().add(to);
            (base as *mut u64).write_unaligned(low & !mask | values[0] & mask);
            if last > 0 { (base.add(last) as *mut u64).write_unaligned(high & !mask | values[1] & mask); }
        }
        true
    }

    fn quick_copy_long(&mut self, to: usize, from: usize, size: usize) -> bool {
        let Ok(source) = self.range(VirtAddr(from), size, Perm(0)) else { return false };
        if self.survey(&source).1 & PermBit::Read as u8 == 0 { return false; }
        let one = self.store.lanes == 1;
        // The last bytes of a copy between lanes may read up to two words more
        if !one && source.end + 2 * WORD > self.store.total() { return false; }
        let Some((target, fresh)) = self.quick_target(to, size) else { return false };
        if one {
            unsafe {
                let (from, to) = (self.contents().add(source.start), self.contents().add(target.start));
                std::ptr::copy(from, to, size);
            }
        } else {
            copy_words(&target, source.start, |at, mask, skip, from| {
                // SAFETY: `quick_target` and the test above checked both places
                unsafe {
                    let bytes = self.eight_at(from).0 << (skip * 8);
                    let word = self.contents().add(at * self.store.lanes) as *mut u64;
                    *word = *word & !mask | bytes & mask;
                }
            });
        }
        self.open_target(target, fresh);
        true
    }

    // Fill memory as memset does
    #[inline(always)]
    pub fn quick_fill(&mut self, to: usize, byte: u8, size: usize) -> bool {
        if size == 0 { return true; }
        if size <= 2 * WORD {
            if let Some(to) = self.translate_words(to, 3) {
                // SAFETY: three words from there on lie in the storage
                if unsafe { self.put_small(to, size.saturating_sub(WORD), mask_below(size), [every(byte); 2]) } { return true; }
            }
        } else if size <= MEDIUM && self.store.lanes == 1 {
            if let Some(to) = self.translate_words(to, MEDIUM / WORD) {
                // SAFETY: the storage holds `MEDIUM` bytes from there on
                if unsafe { self.put_medium(to, quarters(size), [_mm_set1_epi8(byte as i8); 4]) } { return true; }
            }
        }
        self.quick_fill_long(to, byte, size)
    }

    fn quick_fill_long(&mut self, to: usize, byte: u8, size: usize) -> bool {
        let Some((target, fresh)) = self.quick_target(to, size) else { return false };
        if self.store.lanes == 1 {
            self.bytes_mut(target.clone()).fill(byte);
        } else {
            let (contents, lanes) = (self.contents(), self.store.lanes);
            Words { at: target.start, end: target.end }.for_each(|(at, mask)| unsafe {
                let word = contents.add(at * lanes) as *mut u64;
                *word = *word & !mask | every(byte) & mask;
            });
        }
        self.open_target(target, fresh);
        true
    }

    // Whether an operation on `size` bytes may read their rows, the one in front of them
    // and up to two behind them, in the window of a group
    #[inline(always)]
    fn rows_fit(&self, at: usize, size: usize) -> bool {
        at >= WORD && at.checked_add(size).and_then(|end| end.checked_add(2 * WORD)).is_some_and(|end| end <= self.store.size)
    }

    // The usual case of `copy_group`: a small copy between whole words that every lane
    // may read, and whole words that stores have opened before. This never has to change
    // a permission or to note a block, so it needs a single lane to find the memory.
    #[target_feature(enable = "avx2")]
    #[inline]
    pub unsafe fn copy_small_group(&self, to: usize, from: usize, size: usize) -> bool {
        // As `rows_fit`, for the greatest size
        let fits = |at: usize| at.wrapping_sub(WORD) < self.store.size.saturating_sub(MEDIUM + 3 * WORD);
        if size.wrapping_sub(1) >= MEDIUM || !fits(to) || !fits(from) { return false; }
        // SAFETY: the test above keeps the rows inside of the window
        unsafe {
            if !Self::words_open(self.permissions(), to, from, size) { return false; }
            Self::copy_rows(self.contents(), to, from, size, !0);
        }
        true
    }

    // A value that lies in one word of the storage, if the guest may read it
    #[inline(always)]
    pub fn quick_read(&self, addr: usize, size: usize) -> Option<u64> {
        let at = self.translate_words(addr, 2)?;
        if at % WORD + size > WORD { return None; }
        // SAFETY: the storage holds two words from there on
        let (value, perms) = unsafe { self.eight_at(at) };
        let mask = mask_below(size);
        (!perms & mask & every(PermBit::Read as u8) == 0).then_some(value & mask)
    }

    // `quick_copy` for all lanes of a group at once
    pub fn copy_group(lanes: &mut [&mut Mmu; GROUP], to: usize, from: usize, size: usize) -> bool {
        if size == 0 { return true; }
        if !lanes[0].rows_fit(to, size) || !lanes[0].rows_fit(from, size) { return false; }
        // SAFETY: the tests above keep the rows inside of the window, and the engine
        // needs AVX2 anyway
        unsafe {
            if Self::survey_group(lanes, from, size).1 & PermBit::Read as u8 == 0 { return false; }
            let Some(fresh) = Self::group_target(lanes, to, size) else { return false };
            Self::copy_rows(lanes[0].contents(), to, from, size, !0);
            if fresh { Self::open_rows(lanes, to, size); }
        }
        true
    }

    // `quick_fill` for all lanes of a group at once, with a byte for each
    pub fn fill_group_bytes(lanes: &mut [&mut Mmu; GROUP], to: usize, bytes: [u8; GROUP], size: usize) -> bool {
        if size == 0 { return true; }
        if !lanes[0].rows_fit(to, size) { return false; }
        // SAFETY: as in `copy_group`
        unsafe {
            let Some(fresh) = Self::group_target(lanes, to, size) else { return false };
            Self::fill_rows(lanes[0].contents(), to, bytes.map(every), size);
            if fresh { Self::open_rows(lanes, to, size); }
        }
        true
    }

    // `open_target` for a group
    #[target_feature(enable = "avx2")]
    unsafe fn open_rows(lanes: &mut [&mut Mmu; GROUP], to: usize, size: usize) {
        const DOWN: i32 = (PermBit::ReadAfterWrite as u8 / PermBit::Read as u8).trailing_zeros() as i32;
        let granule = if lanes[0].uninit == UninitMode::Word { UNINIT_WORD } else { 1 };
        let (start, end) = (to & !(granule - 1), (to + size).next_multiple_of(granule));
        let base = lanes[0].permissions();
        // SAFETY: the caller has checked the range, and rounding keeps its words
        let row = |at: usize| unsafe { base.add((at & !(WORD - 1)) * GROUP) as *mut __m256i };
        // Bytes beside the written ones may hold undefined bits from a register. Those
        // stand in a table of each lane.
        let ends = unsafe { _mm256_or_si256(_mm256_load_si256(row(start)), _mm256_load_si256(row(end - 1))) };
        if _mm256_testz_si256(ends, _mm256_set1_epi8(PermBit::Shadowed as i8)) == 0 {
            for lane in lanes { lane.open_target(to..to + size, true); }
            return;
        }
        for (at, mask) in (Words { at: start, end }) {
            let raw = _mm256_set1_epi64x((mask & every(PermBit::ReadAfterWrite as u8)) as i64);
            unsafe {
                let perms = _mm256_load_si256(row(at));
                let untouched = _mm256_and_si256(perms, raw);
                let opened = _mm256_or_si256(_mm256_andnot_si256(untouched, perms), _mm256_srli_epi64(untouched, DOWN));
                _mm256_store_si256(row(at), opened);
            }
        }
    }

    // Eight bytes of every lane from any address on. The rows of both words that
    // they touch must exist.
    #[target_feature(enable = "avx2")]
    unsafe fn eight_group(base: *const u8, at: usize) -> __m256i {
        let row = |at: usize| unsafe { _mm256_load_si256(base.add(at * GROUP) as *const __m256i) };
        let (word, shift) = (at & !(WORD - 1), (at % WORD * 8) as i64);
        if shift == 0 { return row(word); }
        let (low, high) = (_mm_cvtsi64_si128(shift), _mm_cvtsi64_si128(64 - shift));
        _mm256_or_si256(_mm256_srl_epi64(row(word), low), _mm256_sll_epi64(row(word + WORD), high))
    }

    // An aligned value of up to eight bytes from the memory of every lane, if all of
    // them may read it
    #[inline]
    #[target_feature(enable = "avx2")]
    pub fn read_group(&self, at: usize, size: usize) -> Option<__m256i> {
        debug_assert!(size <= WORD && self.store.lanes == GROUP);
        if at & (size - 1) != 0 || !self.rows_fit(at, size) { return None; }
        let (word, shift) = (at & !(WORD - 1), _mm_cvtsi64_si128((at % WORD * 8) as i64));
        // SAFETY: the storage holds this row
        let row = |base: *mut u8| unsafe { _mm256_srl_epi64(_mm256_load_si256(base.add(word * GROUP) as *const __m256i), shift) };
        let mask = _mm256_set1_epi64x(mask_below(size) as i64);
        let read = _mm256_and_si256(mask, _mm256_set1_epi8(PermBit::Read as i8));
        (_mm256_testc_si256(row(self.permissions()), read) != 0).then(|| _mm256_and_si256(row(self.contents()), mask))
    }

    // The same for any address, so the value may lie in two words
    #[inline]
    #[target_feature(enable = "avx2")]
    pub fn read_across(&self, at: usize, size: usize) -> Option<__m256i> {
        debug_assert!(size <= WORD && self.store.lanes == GROUP);
        if !self.rows_fit(at, size) { return None; }
        let mask = _mm256_set1_epi64x(mask_below(size) as i64);
        let read = _mm256_and_si256(mask, _mm256_set1_epi8(PermBit::Read as i8));
        // SAFETY: the storage holds the rows of both words
        let (perms, value) = unsafe { (Self::eight_group(self.permissions(), at), Self::eight_group(self.contents(), at)) };
        (_mm256_testc_si256(perms, read) != 0).then(|| _mm256_and_si256(value, mask))
    }

    // Distance from `start` to the first byte in each lane that equals its byte of
    // `bytes`, or also to the first zero, among the first `limit` bytes. Returns None
    // if some lane may not read the bytes up to there.
    #[target_feature(enable = "avx2")]
    pub unsafe fn seek_group(&self, start: usize, limit: u64, bytes: [u8; GROUP], or_zero: bool) -> Option<[Option<u64>; GROUP]> {
        let (contents, permissions) = (self.contents(), self.permissions());
        let (zero, read) = (_mm256_setzero_si256(), _mm256_set1_epi8(PermBit::Read as i8));
        // SAFETY: both have 32 bytes
        let wanted = unsafe { std::mem::transmute::<[u64; GROUP], __m256i>(bytes.map(every)) };
        let mut found = [None; GROUP];
        // One bit for each byte of a row that still matters
        let mut open = 0x0101_0101u32 * (0xFF << (start % WORD) & 0xFF);
        let mut searching = !0u32;
        let mut at = start & !(WORD - 1);
        while ((at.max(start) - start) as u64) < limit {
            if !self.rows_fit(at, WORD) { return None; }
            // SAFETY: the test above
            let row = |base: *mut u8| unsafe { _mm256_load_si256(base.add(at * GROUP) as *const __m256i) };
            let value = row(contents);
            let mut hit = _mm256_cmpeq_epi8(value, wanted);
            if or_zero { hit = _mm256_or_si256(hit, _mm256_cmpeq_epi8(value, zero)); }
            let missing = _mm256_cmpeq_epi8(_mm256_and_si256(row(permissions), read), zero);
            let missing = _mm256_movemask_epi8(missing) as u32;
            let stop = (_mm256_movemask_epi8(hit) as u32 | missing) & open & searching;
            if stop != 0 {
                for (lane, found) in found.iter_mut().enumerate() {
                    let own = 0xFFu32 << (lane * WORD);
                    if stop & own == 0 { continue; }
                    let bit = (stop & own).trailing_zeros();
                    searching &= !own;
                    let distance = (at + bit as usize % WORD - start) as u64;
                    if distance >= limit { continue; }
                    if missing >> bit & 1 != 0 { return None; }
                    *found = Some(distance);
                }
                if searching == 0 { break; }
            }
            open = !0;
            at += WORD;
        }
        Some(found)
    }

    // `compare` of routines.rs for the same two places in every lane. Returns None if
    // some lane may not read the bytes that decide.
    #[target_feature(enable = "avx2")]
    pub unsafe fn compare_group(&self, a: usize, b: usize, limit: u64, string: bool, fold: bool) -> Option<[i64; GROUP]> {
        let (contents, permissions) = (self.contents(), self.permissions());
        let (zero, read) = (_mm256_setzero_si256(), _mm256_set1_epi8(PermBit::Read as i8));
        let lower = |x: __m256i| {
            let capital = _mm256_and_si256(_mm256_cmpgt_epi8(x, _mm256_set1_epi8(b'A' as i8 - 1)), _mm256_cmpgt_epi8(_mm256_set1_epi8(b'Z' as i8 + 1), x));
            _mm256_or_si256(x, _mm256_and_si256(capital, _mm256_set1_epi8(0x20)))
        };
        let mut result = [0; GROUP];
        let mut searching = !0u32;
        let mut done = 0;
        while (done as u64) < limit {
            if !self.rows_fit(a.checked_add(done)?, WORD) || !self.rows_fit(b.checked_add(done)?, WORD) { return None; }
            // SAFETY: the test above
            let (mut x, mut y, perms) = unsafe {
                (Self::eight_group(contents, a + done), Self::eight_group(contents, b + done),
                    _mm256_and_si256(Self::eight_group(permissions, a + done), Self::eight_group(permissions, b + done)))
            };
            if fold { (x, y) = (lower(x), lower(y)); }
            let missing = _mm256_movemask_epi8(_mm256_cmpeq_epi8(_mm256_and_si256(perms, read), zero)) as u32;
            let mut stop = !(_mm256_movemask_epi8(_mm256_cmpeq_epi8(x, y)) as u32) | missing;
            if string { stop |= _mm256_movemask_epi8(_mm256_cmpeq_epi8(x, zero)) as u32; }
            stop &= searching;
            if stop != 0 {
                // SAFETY: both have 32 bytes
                let [x, y] = unsafe { std::mem::transmute::<[__m256i; 2], [[u8; 32]; 2]>([x, y]) };
                for (lane, result) in result.iter_mut().enumerate() {
                    let own = 0xFFu32 << (lane * WORD);
                    if stop & own == 0 { continue; }
                    let bit = (stop & own).trailing_zeros();
                    searching &= !own;
                    if (done + bit as usize % WORD) as u64 >= limit { continue; }
                    if missing >> bit & 1 != 0 { return None; }
                    *result = x[bit as usize] as i64 - y[bit as usize] as i64;
                }
                if searching == 0 { break; }
            }
            done += WORD;
        }
        Some(result)
    }

    // `quick_target` for a group
    unsafe fn group_target(lanes: &mut [&mut Mmu; GROUP], to: usize, size: usize) -> Option<bool> {
        const WRITE: u8 = PermBit::Write as u8;
        const PLAIN: u8 = WRITE | PermBit::Read as u8 | PermBit::ReadAfterWrite as u8 | PermBit::Clean as u8;
        let (any, all) = unsafe { Self::survey_group(lanes, to, size) };
        if all & WRITE == 0 || any & !PLAIN != 0 { return None; }
        if any & PermBit::Clean as u8 != 0 { for lane in lanes { lane.mark(to..to + size); } }
        Some(any & PermBit::ReadAfterWrite as u8 != 0)
    }

    // Whether a copy finds whole words that it may read, and whole words that a store
    // has opened before. Most small copies do, and then no other test is necessary.
    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn words_open(permissions: *const u8, to: usize, from: usize, size: usize) -> bool {
        let row = |at: usize| unsafe { _mm256_load_si256(permissions.add(at * GROUP) as *const __m256i) };
        let read = _mm256_set1_epi8(PermBit::Read as i8);
        let open = _mm256_set1_epi8((PermBit::Read as u8 | PermBit::Write as u8) as i8);
        let mut all = open;
        let mut at = from & !(WORD - 1);
        while at < from + size {
            all = _mm256_and_si256(all, row(at));
            at += WORD;
        }
        let mut wrong = _mm256_andnot_si256(all, read);
        at = to & !(WORD - 1);
        while at < to + size {
            wrong = _mm256_or_si256(wrong, _mm256_xor_si256(row(at), open));
            at += WORD;
        }
        _mm256_testz_si256(wrong, wrong) != 0
    }

    // The first and the last word of a range, and which of their bytes belong to it
    #[inline]
    #[target_feature(enable = "avx2")]
    fn edges(start: usize, size: usize) -> [(usize, __m256i); 2] {
        let (first, end) = (start & !(WORD - 1), start + size);
        let last = end - 1 & !(WORD - 1);
        let ones = _mm256_set1_epi8(-1);
        let head = _mm256_sll_epi64(ones, _mm_cvtsi64_si128((start - first) as i64 * 8));
        let tail = _mm256_srl_epi64(ones, _mm_cvtsi64_si128((last + WORD - end) as i64 * 8));
        if first == last { [(first, _mm256_and_si256(head, tail)); 2] } else { [(first, head), (last, tail)] }
    }

    // `survey` for a group, with the bits of all lanes together
    #[target_feature(enable = "avx2")]
    unsafe fn survey_group(lanes: &[&mut Mmu; GROUP], start: usize, size: usize) -> (u8, u8) {
        if size == 0 { return (0, 0xFF); }
        for lane in lanes { lane.settle(&(start..start + size)); }
        let base = lanes[0].permissions();
        let row = |at: usize| unsafe { _mm256_load_si256(base.add(at * GROUP) as *const __m256i) };
        let [(first, head), (last, tail)] = Self::edges(start, size);
        let ones = _mm256_set1_epi8(-1);
        let mut any = _mm256_and_si256(row(first), head);
        let mut all = _mm256_or_si256(row(first), _mm256_andnot_si256(head, ones));
        for at in (first + WORD..last).step_by(WORD) {
            // The next page may not exist
            if at % PAGE_SIZE == 0 && _mm256_testz_si256(all, all) != 0 { break; }
            any = _mm256_or_si256(any, row(at));
            all = _mm256_and_si256(all, row(at));
        }
        if _mm256_testz_si256(all, all) == 0 {
            any = _mm256_or_si256(any, _mm256_and_si256(row(last), tail));
            all = _mm256_and_si256(all, _mm256_or_si256(row(last), _mm256_andnot_si256(tail, ones)));
        }
        // Fold the row down to a byte
        let any = _mm_or_si128(_mm256_castsi256_si128(any), _mm256_extracti128_si256(any, 1));
        let all = _mm_and_si128(_mm256_castsi256_si128(all), _mm256_extracti128_si256(all, 1));
        let any = _mm_cvtsi128_si64(_mm_or_si128(any, _mm_unpackhi_epi64(any, any))) as u64;
        let all = _mm_cvtsi128_si64(_mm_and_si128(all, _mm_unpackhi_epi64(all, all))) as u64;
        let (any, all) = (any | any >> 32, all & all >> 32);
        let (any, all) = (any | any >> 16, all & all >> 16);
        ((any | any >> 8) as u8, (all & all >> 8) as u8)
    }

    // Copy the bytes of all lanes as memmove does, as far as they have the bits of
    // `kept`. The row in front of the source and the two behind it must exist.
    //
    // Every word of the target takes its bytes from the same two neighbours at a fixed
    // distance, so the shifts stay the same, and only the ends need a mask.
    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn copy_rows(base: *mut u8, to: usize, from: usize, size: usize, kept: u64) {
        if size == 0 { return; }
        let kept = _mm256_set1_epi64x(kept as i64);
        let distance = from.wrapping_sub(to);
        let (near, shift) = (distance & !(WORD - 1), (distance % WORD * 8) as i64);
        let (down, up) = (_mm256_set1_epi64x(shift), _mm256_set1_epi64x(64 - shift));
        let row = |at: usize| unsafe { base.add(at * GROUP) as *mut __m256i };
        let bytes = |at: usize| unsafe {
            let at = at.wrapping_add(near);
            let (low, high) = (_mm256_load_si256(row(at)), _mm256_load_si256(row(at + WORD)));
            _mm256_and_si256(_mm256_or_si256(_mm256_srlv_epi64(low, down), _mm256_sllv_epi64(high, up)), kept)
        };
        let blend = |(at, mask): (usize, __m256i)| unsafe {
            _mm256_store_si256(row(at), _mm256_blendv_epi8(_mm256_load_si256(row(at)), bytes(at), mask));
        };
        let [head, tail] = Self::edges(to, size);
        let (first, last) = (head.0, tail.0);
        if to > from && to - from < size {
            // An overlap, so begin at the end
            if last > first { blend(tail); }
            let mut at = last;
            while at > first + WORD {
                at -= WORD;
                unsafe { _mm256_store_si256(row(at), bytes(at)); }
            }
            blend(head);
        } else {
            blend(head);
            let mut at = first + WORD;
            while at < last {
                unsafe { _mm256_store_si256(row(at), bytes(at)); }
                at += WORD;
            }
            if last > first { blend(tail); }
        }
    }

    #[target_feature(enable = "avx2")]
    unsafe fn fill_rows(base: *mut u8, to: usize, words: [u64; GROUP], size: usize) {
        if size == 0 { return; }
        // SAFETY: both have 32 bytes
        let bytes = unsafe { std::mem::transmute::<[u64; GROUP], __m256i>(words) };
        let row = |at: usize| unsafe { base.add(at * GROUP) as *mut __m256i };
        let [(first, head), (last, tail)] = Self::edges(to, size);
        unsafe {
            _mm256_store_si256(row(first), _mm256_blendv_epi8(_mm256_load_si256(row(first)), bytes, head));
            for at in (first + WORD..last).step_by(WORD) { _mm256_store_si256(row(at), bytes); }
            if last > first { _mm256_store_si256(row(last), _mm256_blendv_epi8(_mm256_load_si256(row(last)), bytes, tail)); }
        }
    }

    // Copy memory of any state. Undefined bits move along where the policy lets
    // them, and a byte that the guest may not touch fails before anything changes.
    pub fn copy(&mut self, to: usize, from: usize, size: usize) -> Result<(), MmuError> {
        let (read, write) = (Perm(PermBit::Read as u8), Perm(PermBit::Write as u8));
        for at in (0..size).step_by(WORD) {
            let mask = mask_below(size - at);
            let perms = self.eight(from.wrapping_add(at)).1;
            let undefined = if self.uninit.tracks_copies() { (perms & every(PermBit::ReadAfterWrite as u8)) >> 1 } else { 0 };
            if lacking(perms | undefined) & mask != 0 {
                let i = (lacking(perms | undefined) & mask).trailing_zeros() as usize / 8;
                self.check(VirtAddr(from.wrapping_add(at + i)), 1, read)?;
            }
            let perms = self.eight(to.wrapping_add(at)).1;
            let missing = !perms & every(write.0) & mask;
            if missing != 0 { self.check(VirtAddr(to.wrapping_add(at + missing.trailing_zeros() as usize / 8)), 1, write)?; }
        }
        // Pieces end where words of the target do. An overlap decides which end
        // comes first.
        let first = (WORD - to % WORD).min(size);
        let pieces = std::iter::once((0, first)).chain((first..size).step_by(WORD).map(|at| (at, WORD.min(size - at))));
        if to > from && to - from < size {
            for (at, count) in pieces.collect::<Vec<_>>().into_iter().rev() { self.copy_piece(to + at, from + at, count)?; }
        } else {
            for (at, count) in pieces { self.copy_piece(to + at, from + at, count)?; }
        }
        Ok(())
    }

    // Copy up to eight bytes like a load and a store
    fn copy_piece(&mut self, to: usize, from: usize, size: usize) -> Result<(), MmuError> {
        let (value, perms) = self.eight(from);
        if lacking(perms) & mask_below(size) == 0 { return self.store_from(VirtAddr(to), &value.to_ne_bytes()[..size]); }
        let mut undefined = Undefined::default();
        for i in 0..size {
            let Ok(range) = self.range(VirtAddr(from + i), 1, Perm(0)) else { continue };
            let perm = self.perm(range.start).0;
            if perm & PermBit::Read as u8 != 0 { continue; }
            let (bits, origin) = match self.shadows.get(&(range.start / UNINIT_WORD)) {
                Some(shadow) if perm & PermBit::Shadowed as u8 != 0 => (shadow.bits[range.start % UNINIT_WORD], shadow.origin),
                _ => (0xFF, from + i),
            };
            if undefined.bits == 0 { undefined.origin = origin; }
            undefined.bits |= (bits as u128) << (8 * i);
        }
        self.write_undefined(VirtAddr(to), &value.to_ne_bytes()[..size], undefined)
    }

    // Fill memory of any state
    pub fn fill(&mut self, to: usize, byte: u8, size: usize) -> Result<(), MmuError> {
        let write = Perm(PermBit::Write as u8);
        for at in (0..size).step_by(WORD) {
            let missing = !self.eight(to.wrapping_add(at)).1 & every(write.0) & mask_below(size - at);
            if missing != 0 { self.check(VirtAddr(to.wrapping_add(at + missing.trailing_zeros() as usize / 8)), 1, write)?; }
        }
        for at in (0..size).step_by(PAGE_SIZE) {
            self.store_from(VirtAddr(to + at), &[byte; PAGE_SIZE][..PAGE_SIZE.min(size - at)])?;
        }
        Ok(())
    }
}

// Largest copy that a few overlapping moves of 16 bytes cover
const MEDIUM: usize = 64;

// Where 16 bytes start that together cover a range of 17 to `MEDIUM` bytes
#[inline(always)]
fn quarters(size: usize) -> [usize; 4] {
    let last = size - 16;
    [0, last.min(16), last.saturating_sub(16), last]
}

// Call `copy` for each word of a target, in the order that memmove needs. It gets the
// word, the mask of the bytes that belong to the target, how many bytes of the word
// lie in front of it, and where the first byte that belongs comes from.
//
// The first word may start in front of the source, but not in front of the storage,
// unless the source starts there. So count from the target.
#[inline(always)]
fn copy_words(target: &Range<usize>, from: usize, mut copy: impl FnMut(usize, u64, usize, usize)) {
    let first = target.start & !(WORD - 1);
    let count = (target.end - first).div_ceil(WORD);
    let mut word = |i: usize| {
        let at = first + i * WORD;
        let skip = target.start.saturating_sub(at);
        copy(at, !0 << (skip * 8) & mask_below(target.end - at), skip, from + (at + skip - target.start));
    };
    if target.start > from && target.start - from < target.len() {
        for i in (0..count).rev() { word(i); }
    } else {
        for i in 0..count { word(i); }
    }
}

// Split a range where pages end
fn by_page(range: Range<usize>) -> impl Iterator<Item = Range<usize>> {
    let end = range.end;
    let next = move |at: usize| (at < end).then(|| at..end.min((at / PAGE_SIZE + 1) * PAGE_SIZE));
    std::iter::successors(next(range.start), move |part| next(part.end))
}

fn fold_bytes(word: u64, combine: impl Fn(u8, u8) -> u8) -> u8 {
    word.to_ne_bytes().into_iter().reduce(combine).unwrap()
}

// The bits that some of `len` bytes have, and those that all of them have
#[target_feature(enable = "avx2")]
unsafe fn common(bytes: *const u8, len: usize) -> (u8, u8) {
    // SAFETY: the caller passes readable bytes, and no load leaves them
    unsafe {
        if len < 32 {
            if len < 8 { return (0..len).map(|i| *bytes.add(i)).fold((0, 0xFF), |(any, all), b| (any | b, all & b)); }
            let word = |at: usize| (bytes.add(at) as *const u64).read_unaligned();
            let words = [word(0), word(8.min(len - 8)), word(len.saturating_sub(16)), word(len - 8)];
            let any = words.iter().fold(0, |acc, word| acc | word);
            let all = words.iter().fold(!0, |acc, word| acc & word);
            return (fold_bytes(any, |a, b| a | b), fold_bytes(all, |a, b| a & b));
        }
        let load = |at: usize| _mm256_loadu_si256(bytes.add(at) as *const __m256i);
        let (mut any, mut all) = (load(len - 32), load(len - 32));
        for at in (0..len - 32).step_by(32) {
            any = _mm256_or_si256(any, load(at));
            all = _mm256_and_si256(all, load(at));
        }
        let words = |v: __m256i| std::mem::transmute::<__m256i, [u64; 4]>(v);
        let any = words(any).into_iter().fold(0, |acc, word| acc | word);
        let all = words(all).into_iter().fold(!0, |acc, word| acc & word);
        (fold_bytes(any, |a, b| a | b), fold_bytes(all, |a, b| a & b))
    }
}

// The first `count` bytes of a word
#[inline(always)]
pub const fn mask_below(count: usize) -> u64 { if count >= WORD { !0 } else { (1 << (8 * count)) - 1 } }

#[cfg(test)]
mod tests {
    use super::*;

    const SIZE: usize = 1024 * 1024;

    fn read_error(mmu: &Mmu, addr: usize) -> Option<usize> {
        match mmu.read::<u8>(VirtAddr(addr)) {
            Ok(_) => None,
            Err(MmuError::InvalidPerms(_, at, _, _)) => Some(at.0),
            Err(e) => panic!("unexpected error: {e:?}"),
        }
    }

    // Offsets within a 16-byte allocation that stay unreadable after a 1-byte
    // store at `offset`
    fn unreadable_after_store(mode: UninitMode, offset: usize) -> Vec<usize> {
        let mut mmu = Mmu::new(SIZE, mode);
        let base = mmu.alloc(16).unwrap().0;
        mmu.write(VirtAddr(base + offset), 1u8).unwrap();
        (0..16).filter(|i| read_error(&mmu, base + i).is_some()).collect()
    }

    // `for_each` meets the same words with the same masks as a loop
    #[test]
    fn words_agree_with_their_fold() {
        for (at, len) in (0..2 * WORD).flat_map(|at| (0..5 * WORD).map(move |len| (at, len))) {
            let words = || Words { at, end: at + len };
            let (mut looped, mut folded) = (Vec::new(), Vec::new());
            for word in words() { looped.push(word); }
            words().for_each(|word| folded.push(word));
            assert_eq!(looped, folded, "{len} bytes at {at}");
            assert_eq!(looped.iter().map(|(_, mask)| mask.count_ones() as usize / 8).sum::<usize>(), len);
        }
    }

    // The lookup table leads each address to its own piece or to none, also when the
    // regions of a kernel all start at round addresses
    #[test]
    fn the_lookup_table_knows_its_pieces() {
        // Regions of Linux on x86-64, AArch64 and RISC-V
        let x86 = [0xFFFF_8880_0000_0000usize, 0xFFFF_C900_0000_0000, 0xFFFF_EA00_0000_0000, 0xFFFF_FFFF_8100_0000, 0xFFFF_FFFF_FFF0_0000];
        let arm = [0xFFFF_0000_0000_0000, 0xFFFF_8000_0000_0000, 0xFFFF_8000_8000_0000, 0xFFFF_FDFF_C000_0000];
        let riscv = [0xFF1C_0000_0000_0000, 0xFF20_0000_0000_0000, 0xFF60_0000_0000_0000, 0xFFFF_FFFF_8000_0000];
        let program = [0x5555_5555_0000, 0x7F12_3450_0000, 0x7FFF_F000_0000];
        for (starts, folds) in [(&x86[..], true), (&arm[..], true), (&riscv[..], true), (&program[..], false)] {
            let mut pieces: Vec<usize> = starts.iter().flat_map(|start| (0..40).map(move |i| start / FAR_PIECE + i)).filter(|&p| p <= usize::MAX / FAR_PIECE).collect();
            pieces.sort_unstable();
            let mmu = Mmu::scattered(64 * FAR_PIECE, &pieces, UninitMode::Word).unwrap();
            let table = mmu.table();
            assert_eq!(table.fold != 0, folds);
            // All of them have an entry. The last piece of all shares one with address 0.
            let last = usize::MAX / FAR_PIECE;
            for &piece in pieces.iter().filter(|&&piece| piece != last) { assert_eq!(mmu.translate(piece * FAR_PIECE, 8), Some(mmu.far[&piece]), "{piece:#x}"); }
            let check = |piece: usize| {
                let addr = (piece & last) * FAR_PIECE + 0x123;
                let expected = if addr < mmu.len() { Some(addr) } else { mmu.far.get(&(addr / FAR_PIECE)).map(|at| at + 0x123) };
                let found = mmu.translate(addr, 1);
                assert!(found == expected || found.is_none() && piece & last == last, "{addr:#x} {found:?} {expected:?} {table:?}");
            };
            for &piece in pieces.iter().chain([&0, &63, &(1 << 43)]) {
                for n in 0..6000 { [piece.wrapping_add(n), piece.wrapping_sub(n)].into_iter().for_each(check); }
                for n in 1..200 { [piece.wrapping_add(n * table.entries), piece.wrapping_sub(n * table.entries)].into_iter().for_each(check); }
                for one in 0..44 { for two in 0..44 { check(piece ^ 1 << one ^ 1 << two); } }
            }
        }
    }

    #[test]
    fn uninit_modes_open_the_right_bytes() {
        assert_eq!(unreadable_after_store(UninitMode::Off, 2), []);
        // The whole word around the store opens, and nothing beyond it
        assert_eq!(unreadable_after_store(UninitMode::Word, 2), [8, 9, 10, 11, 12, 13, 14, 15]);
        assert_eq!(unreadable_after_store(UninitMode::Word, 7), [8, 9, 10, 11, 12, 13, 14, 15]);
        assert_eq!(unreadable_after_store(UninitMode::Word, 8), [0, 1, 2, 3, 4, 5, 6, 7]);
        assert_eq!(unreadable_after_store(UninitMode::Strict, 2).len(), 15);
    }

    // Syscalls write through `write_from`, and a short read must stay visible
    #[test]
    fn word_mode_keeps_syscall_writes_exact() {
        let mut mmu = Mmu::new(SIZE, UninitMode::Word);
        let base = mmu.alloc(16).unwrap();
        mmu.write_from(base, &[1, 2, 3]).unwrap();
        assert!(mmu.read_into(base, &mut [0; 3]).is_ok());
        assert_eq!(read_error(&mmu, base.0 + 3), Some(base.0 + 3));
    }

    // No uninit mode may weaken bounds detection
    #[test]
    fn out_of_bounds_access_still_faults() {
        for mode in [UninitMode::Off, UninitMode::Word, UninitMode::Strict] {
            for size in [13, 16] {
                let mut mmu = Mmu::new(SIZE, mode);
                let base = mmu.alloc(size).unwrap().0;
                let next = mmu.alloc(size).unwrap().0;
                let (last, past_end) = (VirtAddr(base + size - 1), VirtAddr(base + size));

                mmu.write(last, 1u8).unwrap();
                assert!(mmu.read::<u8>(last).is_ok());
                assert!(mmu.read::<u8>(past_end).is_err());
                assert!(mmu.write(past_end, 0u8).is_err());
                assert!(mmu.read::<u16>(last).is_err());
                assert!(mmu.write(last, 0u16).is_err());
                assert!(next > base + size, "allocations need a gap");
            }
        }
    }

    // An aligned load may run past the end of an allocation within its last word.
    // Anything beyond that remains an error.
    #[test]
    fn loads_tolerate_the_tail_of_an_allocation() {
        for mode in [UninitMode::Off, UninitMode::Word, UninitMode::Precise, UninitMode::Strict] {
            let mut mmu = Mmu::new(SIZE, mode);
            let base = mmu.alloc(13).unwrap().0;
            mmu.write_from(VirtAddr(base), &[7; 13]).unwrap();
            let load = |offset: usize, size: usize| {
                let addr = VirtAddr(base + offset);
                let cause = mmu.read_into(addr, &mut vec![0; size]).unwrap_err();
                mmu.read_undefined(addr, size, 0, cause).map(|(_, undefined)| undefined.bits)
            };
            let expected = if mode == UninitMode::Precise { 0xffffff << 40 } else { 0 };
            assert_eq!(load(8, 8).unwrap(), expected, "{mode:?}");
            assert!(load(13, 1).is_err()); // Entirely outside
            assert!(load(12, 8).is_err()); // Crosses into the next word
            assert!(mmu.write(VirtAddr(base + 8), 0u64).is_err());
        }
    }

    // SSE code reads whole blocks of 64 bytes around the ends of a string. Each
    // aligned piece of such a block passes, and its bytes count as undefined.
    #[test]
    fn vector_loads_tolerate_the_block_around_an_allocation() {
        let mut mmu = Mmu::new(SIZE, UninitMode::Precise);
        let area = mmu.reserve(256, 64).unwrap().0;
        let rw = Perm(PermBit::Read as u8 | PermBit::Write as u8);
        mmu.set_perms(VirtAddr(area + 96), 20, rw).unwrap();
        let load = |offset: usize, wide: usize| {
            let addr = VirtAddr(area + offset);
            let cause = mmu.read_into(addr, &mut [0; 8]).unwrap_err();
            mmu.read_undefined(addr, 8, wide, cause).map(|(_, undefined)| undefined.bits)
        };
        // The block starts 32 bytes in front of the allocation
        for offset in [64, 80] { assert_eq!(load(offset, 1).unwrap(), !0u64 as u128); }
        assert_eq!(load(120, 9).unwrap(), !0u64 as u128);
        assert_eq!(load(128, 1).unwrap(), !0u64 as u128);
        assert!(load(48, 1).is_err()); // The block before it
        assert!(load(72, 1).is_err()); // Not aligned
        assert!(load(80, 0).is_err()); // Not a piece of a vector
    }

    // A copy through registers must carry the state of each bit
    #[test]
    fn undefined_bits_survive_a_copy() {
        let mut mmu = Mmu::new(SIZE, UninitMode::Precise);
        let base = mmu.alloc(32).unwrap();
        let undefined = Undefined { bits: 0xF0_00FF, origin: 0x1234 };
        mmu.write_undefined(base, &[1, 2, 3, 4], undefined).unwrap();
        assert_eq!(read_error(&mmu, base.0), Some(base.0));
        assert_eq!(read_error(&mmu, base.0 + 1), None);
        let cause = mmu.read_into(base, &mut [0; 4]).unwrap_err();
        assert_eq!(mmu.read_undefined(base, 4, 0, cause).unwrap(), (0x04030201, undefined));
        // A defined store replaces the old state
        mmu.write(base, 5u32).unwrap();
        assert_eq!(read_error(&mmu, base.0), None);
    }

    #[test]
    fn freed_memory_stays_invalid_until_the_heap_runs_out() {
        let mut base = Mmu::new(SIZE, UninitMode::Word);
        base.set_arena(0x20000..0x20100, 0x10);
        base.alloc_base = VirtAddr(SIZE);
        let kept = base.alloc(16).unwrap();

        let mut mmu = base.fork();
        let first = mmu.alloc(48).unwrap();
        let second = mmu.alloc(64).unwrap();
        assert!(mmu.free(first) && !mmu.free(first));
        assert!(mmu.is_freed(first) && mmu.read::<u8>(first).is_err() && mmu.write(first, 0u8).is_err());
        assert!(!mmu.free(VirtAddr(second.0 + 16)));
        assert!(mmu.alloc(64).unwrap().0 > second.0); // Fresh memory comes first
        assert_eq!(mmu.alloc(40).unwrap(), first);
        assert!(mmu.alloc(64).is_err());

        mmu.reset(&base);
        assert_eq!(mmu.get_alloc_size(kept), Some(16));
        assert_eq!((mmu.get_alloc_size(first), mmu.quarantine.len()), (None, 0));
        assert_eq!(mmu.alloc(48).unwrap(), first);
    }

    #[test]
    fn explicit_permissions_still_apply() {
        let mut mmu = Mmu::new(SIZE, UninitMode::Word);
        let base = mmu.alloc(16).unwrap();

        mmu.set_perms(base, 16, Perm(PermBit::Read as u8)).unwrap();
        assert!(mmu.write(base, 0u8).is_err());

        mmu.set_perms(base, 16, Perm(PermBit::Write as u8)).unwrap();
        assert!(mmu.read::<u8>(base).is_err());
    }

    #[test]
    fn protect_preserves_uninitialized_bytes() {
        let mut mmu = Mmu::new(SIZE, UninitMode::Strict);
        let base = mmu.alloc(16).unwrap();
        mmu.write(base, 1u8).unwrap();
        mmu.protect(base, 16, Perm(PermBit::Read as u8)).unwrap();
        assert!(mmu.read::<u8>(base).is_ok());
        assert!(mmu.read::<u8>(VirtAddr(base.0 + 1)).is_err());
        assert!(mmu.write(base, 1u8).is_err());
    }

    // Whole words and single bytes must leave the same permissions, whether one
    // lane or four share the storage
    #[test]
    fn four_lanes_change_permissions_like_one() {
        let mut base = Mmu::new(SIZE, UninitMode::Word);
        let at = base.alloc(256).unwrap();
        base.write_from(at, &[7; 256]).unwrap();
        for (start, len) in [(0, 256), (3, 2), (5, 6), (8, 16), (1, 30), (7, 1), (13, 200)] {
            let mut lanes = [base.fork(), base.fork_lanes(4).pop().unwrap()];
            let seen = lanes.each_mut().map(|mmu| {
                mmu.set_perms(VirtAddr(at.0 + 40), 1, Perm(PermBit::Read as u8)).unwrap();
                mmu.set_perms(VirtAddr(at.0 + start), len, Perm(PermBit::Read as u8 | PermBit::Write as u8)).unwrap();
                mmu.set_perms(VirtAddr(at.0 + 99), 1, Perm(PermBit::Read as u8)).unwrap();
                mmu.forget(at.0 + start, at.0 + start + len);
                (0..256).map(|i| mmu.perm(at.0 + i).0).collect::<Vec<_>>()
            });
            assert_eq!(seen[0], seen[1], "{len} bytes from {start}");
            let fresh = PermBit::Write as u8 | PermBit::ReadAfterWrite as u8;
            let first = if (start..start + len).contains(&99) { 100 } else { start };
            assert!((0..256).all(|i| (seen[0][i] == fresh) == (first..start + len).contains(&i)), "{len} bytes from {start}");
        }
    }

    // Allocations for a whole group must match those of each lane alone
    #[test]
    fn a_group_allocates_like_single_lanes() {
        fn group(lanes: &mut [Mmu]) -> [&mut Mmu; GROUP] {
            lanes.iter_mut().collect::<Vec<_>>().try_into().ok().unwrap()
        }
        for uninit in [UninitMode::Off, UninitMode::Word] {
            let mut base = Mmu::new(1 << 20, uninit);
            let start = base.reserve(1 << 16, PAGE_SIZE).unwrap().0;
            base.set_arena(start..start + 2000, 0x10);
            let mut single = base.fork();
            let mut lanes = base.fork_lanes(GROUP);
            let mut places = Vec::new();
            for size in [0, 1, 7, 8, 13, 24, 100, 5, 31, 640] {
                let place = single.alloc(size).unwrap();
                assert_eq!(Mmu::alloc_group(&mut group(&mut lanes), size, false), Some(place), "{size}");
                places.push(place);
            }
            for place in [places[3], places[6], places[0]] {
                assert!(single.free(place) && Mmu::free_group(&mut group(&mut lanes), place));
                assert!(!Mmu::free_group(&mut group(&mut lanes), place));
            }
            // A block that does not fit into the arena goes behind it
            assert_eq!(Mmu::alloc_group(&mut group(&mut lanes), 1 << 12, false), Some(single.alloc(1 << 12).unwrap()));
            for lane in &lanes {
                assert_eq!(lane.first_difference(&single), None);
                assert_eq!((&lane.arena, &lane.quarantine, lane.alloc_base), (&single.arena, &single.quarantine, single.alloc_base));
            }
            // Neither call may change anything if it cannot serve all lanes
            assert_eq!(Mmu::alloc_group(&mut group(&mut lanes), 1 << 20, false), None);
            lanes[2].alloc(8).unwrap();
            assert_eq!(Mmu::alloc_group(&mut group(&mut lanes), 8, false), None);
            lanes[1].free(places[4]);
            assert!(!Mmu::free_group(&mut group(&mut lanes), places[4]));
            assert_eq!(lanes[0].first_difference(&single), None);
            // A reset undoes all of it
            Mmu::reset_group(group(&mut lanes), &base);
            for lane in &lanes { assert_eq!(lane.first_difference(&base), None); }
        }
    }

    // Differential reset must undo contents, permissions and allocations,
    // including at the very end of memory
    #[test]
    fn reset_restores_everything() {
        let rw = Perm(PermBit::Read as u8 | PermBit::Write as u8);
        let mut base = Mmu::new(SIZE, UninitMode::Word);
        let kept = base.alloc(64).unwrap();
        base.write(kept, 0x1122u16).unwrap();

        // The middle lane of a group must neither miss nor leak anything
        let mut group = base.fork_lanes(4);
        let mut fork = group.swap_remove(1);
        let end = VirtAddr(SIZE - 8);
        fork.write(kept, 0xFFFF_FFFFu32).unwrap();
        fork.map(end, 8, &[7; 8], rw).unwrap();
        let scratch = fork.alloc(0x2000).unwrap();
        fork.write(scratch, 1u64).unwrap();
        fork.write(VirtAddr(scratch.0 + 13), 0x1122_3344_5566_7788u64).unwrap();
        assert_eq!(fork.read::<u64>(VirtAddr(scratch.0 + 13)).unwrap(), 0x1122_3344_5566_7788);
        assert!(group.iter().all(|lane| lane.read::<u16>(kept).unwrap() == 0x1122));

        fork.reset(&base);
        let state = |mmu: &Mmu| -> (Vec<u8>, Vec<Perm>) {
            (0..SIZE).map(|at| (mmu.bytes(at..at + 1)[0], mmu.perm(at))).unzip()
        };
        assert!(state(&fork) == state(&base));
        assert_eq!(fork.alloc_base, base.alloc_base);
        assert!(fork.allocations == base.allocations && fork.sizes == base.sizes);
        // The blocks stay listed for the next case
        let listed = fork.dirty.len();
        assert!(listed > 0);

        // A write to a listed block adds nothing, and the reset still undoes it
        fork.write(kept, 7u8).unwrap();
        assert_eq!(fork.dirty.len(), listed);
        fork.reset(&base);
        assert!(state(&fork) == state(&base));

    }

    // Blocks that cases no longer write leave the list, and the first write after
    // that counts again. One that every case writes stays.
    #[test]
    fn idle_blocks_leave_the_list() {
        for lanes in [1, GROUP] {
            let mut base = Mmu::new(SIZE, UninitMode::Word);
            let kept = base.alloc(0x1000).unwrap();
            base.write_from(kept, &[1; 0x1000]).unwrap();
            let mut group = base.fork_lanes(lanes);
            let reset = |group: &mut Vec<Mmu>| match &mut group[..] {
                [lane] => lane.reset(&base),
                [a, b, c, d] => Mmu::reset_group([a, b, c, d], &base),
                _ => unreachable!(),
            };
            for at in (0..0x1000).step_by(DIRTY_BLOCK_SIZE) { group[lanes / 2].write(VirtAddr(kept.0 + at), 7u8).unwrap(); }
            reset(&mut group);
            assert!(group.iter().all(|lane| lane.dirty.len() == 0x1000 / DIRTY_BLOCK_SIZE));
            for _ in 0..2 * review(lanes) {
                group[0].write(VirtAddr(kept.0 + 0x500), 9u8).unwrap();
                reset(&mut group);
            }
            let block = ((kept.0 + 0x500) / DIRTY_BLOCK_SIZE) as u32;
            for lane in &group {
                assert_eq!((&lane.dirty, lane.idle.len()), (&vec![block], 1));
                assert_eq!(lane.dirty_map.iter().map(|word| word.count_ones()).sum::<u32>(), 1);
            }
            let last = group.last_mut().unwrap();
            last.write(kept, 7u8).unwrap();
            assert_eq!(last.dirty.len(), 2);
            reset(&mut group);
            for lane in &group { assert_eq!((lane.first_difference(&base), lane.read::<u8>(kept).unwrap()), (None, 1)); }
        }
    }

    // A reset turns fresh heap memory back into zeros without a list of its blocks
    #[test]
    fn fresh_heap_memory_goes_back_to_zeros() {
        for lanes in [1, GROUP] {
            let mut base = Mmu::new(1 << 20, UninitMode::Word);
            let start = base.reserve(1 << 16, PAGE_SIZE).unwrap().0;
            base.set_arena(start..start + (1 << 16), 0x10);
            let (old, gone) = (base.alloc(24).unwrap(), base.alloc(40).unwrap());
            base.write_from(old, &[5; 24]).unwrap();
            assert!(base.free(gone));
            let mut group = base.fork_lanes(lanes);
            for round in 0..20 {
                for (i, lane) in group.iter_mut().enumerate() {
                    let new = lane.alloc(100 * i + round).unwrap();
                    assert_eq!(new.0, base.arena.start);
                    lane.write_from(new, &vec![0xEE; 100 * i + round]).unwrap();
                    // Such a store and such an allocation need no entry in a list
                    assert!(lane.dirty.is_empty() && lane.allocation_log.is_empty() || round > 0);
                    assert_eq!(lane.get_alloc_size(new), Some(100 * i + round));
                    if round % 3 == 0 { assert!(lane.free(new) && lane.get_alloc_size(new).is_none()); }
                    // Older allocations share the first block with the new ones
                    lane.write(old, 9u8).unwrap();
                    assert!(lane.free(old));
                    assert_ne!(lane.first_difference(&base), None);
                }
                match &mut group[..] {
                    [lane] => lane.reset(&base),
                    [a, b, c, d] => Mmu::reset_group([a, b, c, d], &base),
                    _ => unreachable!(),
                }
                for lane in &group {
                    assert!((start..start + (1 << 16)).all(|at| (lane.bytes(at..at + 1), lane.perm(at)) == (base.bytes(at..at + 1), base.perm(at))));
                    assert!(lane.sizes == base.sizes && lane.arena == base.arena && lane.quarantine == base.quarantine);
                    assert_eq!(lane.first_difference(&base), None);
                }
            }
            // A fork of a fork takes the heap along
            let new = group[0].alloc(64).unwrap();
            group[0].write_from(new, &[3; 64]).unwrap();
            let child = group[0].fork();
            assert_eq!((child.read::<u64>(new).unwrap(), child.get_alloc_size(new)), (0x0303_0303_0303_0303, Some(64)));
            assert_eq!(child.first_difference(&group[0]), None);
        }
    }

    // Pages of large blocks that wait for their first access behave as if the heap had
    // prepared them at once. The memory on the other side opens them after every step.
    #[test]
    fn pending_pages_look_like_open_ones() {
        const ARENA: usize = 1 << 20;
        let mut rng = nightcrawler::Rng::new_with_seed(5);
        let (mut waited, mut together) = (0, 0);
        for (round, uninit) in [UninitMode::Off, UninitMode::Word, UninitMode::Strict, UninitMode::Precise].into_iter().cycle().take(24).enumerate() {
            let lanes = if round / 4 % 3 == 0 { 1 } else { GROUP };
            let mut base = Mmu::new(2 << 20, uninit);
            let start = base.reserve(ARENA, PAGE_SIZE).unwrap().0 + round % 3 * 0x7F0;
            // Behind a small arena, the heap goes on with what `reserve` has left
            let arena = if round % 2 == 0 { ARENA - 0x1000 } else { 100_000 };
            base.set_arena(start..start + arena, 0x10);
            let kept = base.alloc(40_000).unwrap();
            base.write_from(VirtAddr(kept.0 + 9_000), &[7; 5_000]).unwrap();
            let mut group = base.fork_lanes(lanes);
            let mut singles: Vec<Mmu> = (0..lanes).map(|_| base.fork()).collect();
            for case in 0..6 {
                let mut blocks = vec![vec![(kept.0, 40_000)]; lanes];
                for step in 0..60 {
                    let r = [(); 6].map(|_| rng.rng() as usize);
                    // A place in or around some block, and a length that suits it
                    let pick = |blocks: &[(usize, usize)], r: usize, s: usize| {
                        let (at, size) = blocks[r % blocks.len()];
                        let len = match s % 4 { 0 => 1 << (s / 4 % 4), 1 => s / 4 % 80, 2 => s / 4 % 9_000, _ => s / 4 % (size + 40) };
                        (at + (r >> 16) % (size + 30), len)
                    };
                    let size = match r[1] % 4 { 0 => r[2] % 200, 1 => LARGE - 20 + r[2] % 40, _ => r[2] % 150_000 };
                    let what = r[0] % 16;
                    // All lanes of a group do the same at once, or one lane does something
                    let one = r[3] % lanes;
                    let who = if lanes == 1 || r[3] >> 8 & 3 == 0 { one..one + 1 } else { 0..lanes };
                    let (to, len) = pick(&blocks[one], r[4], r[5]);
                    let (from, _) = pick(&blocks[one], r[5], r[4]);
                    let context = format!("round {round} case {case} step {step}: {what} of {size:#x}, {len:#x} bytes from {from:#x} to {to:#x} in lanes {who:?}");
                    let alike = who.len() == GROUP;
                    let place = VirtAddr(blocks[one][r[4] % blocks[one].len()].0);
                    let mut done = None;
                    if alike {
                        let mut all: [&mut Mmu; GROUP] = group.iter_mut().collect::<Vec<_>>().try_into().ok().unwrap();
                        done = match what {
                            0..=2 => Mmu::alloc_group(&mut all, size, what == 1).map(|at| at.0),
                            3 => Mmu::free_group(&mut all, place).then_some(1),
                            4 => Mmu::move_group(&mut all, place, size).map(|at| at.0),
                            5 => Mmu::copy_group(&mut all, to, from, len).then_some(1),
                            6 => Mmu::fill_group_bytes(&mut all, to, [r[2] as u8; GROUP], len).then_some(1),
                            _ => None,
                        };
                        together += done.is_some() as usize;
                    }
                    for lane in who {
                        let act = |mmu: &mut Mmu| -> String {
                            let mut buf = vec![0; len];
                            match what {
                                0..=2 => format!("{:?}", mmu.alloc_fresh(size, what == 1).map(|at| at.0)),
                                3 => format!("{:?}", mmu.quick_free(place).then_some(1)),
                                4 => format!("{:?}", mmu.move_fresh(place, size).map(|at| at.0)),
                                5 => match mmu.quick_copy(to, from, len) {
                                    true => "Some(1)".into(),
                                    false => format!("{:?}", mmu.copy(to, from, len)),
                                },
                                6 => match mmu.quick_fill(to, r[2] as u8, len) {
                                    true => "Some(1)".into(),
                                    false => format!("{:?}", mmu.fill(to, r[2] as u8, len)),
                                },
                                7 => format!("{:?}", mmu.store_from(VirtAddr(to), &vec![r[2] as u8; len])),
                                8 => format!("{:?} {buf:?}", mmu.read_into(VirtAddr(to), &mut buf)),
                                9 => format!("{:?} {buf:?}", mmu.peek(VirtAddr(to), &mut buf)),
                                10 => format!("{:?} {:?} {:?} {:?} {}", mmu.eight(to).0, mmu.eight(to).1 & every(!(PermBit::Clean as u8)), mmu.is_undefined(VirtAddr(to)), mmu.is_freed(VirtAddr(to)), mmu.can_store(to as u64, 8)),
                                11 => { mmu.forget(to, to + len); String::new() }
                                12 => {
                                    let cause = MmuError::OutOfMemory(String::new());
                                    let read = mmu.read_undefined(VirtAddr(to), 8, r[2] % 20, cause).map(|(val, u)| (val, u.bits, u.origin));
                                    format!("{read:?} {:?}", read.as_ref().map(|&(_, bits, origin)| mmu.write_undefined(VirtAddr(from), &[1; 8], Undefined { bits, origin })))
                                }
                                14 => format!("{:?}", mmu.reserve_pages(page_align(size.max(1))).map(|at| {
                                    mmu.map(at, page_align(size.max(1)), &[9; 5000][..r[3] % 5000 * (r[4] % 2)], Perm(r[5] as u8 & 0b110)).unwrap();
                                    at.0
                                }).ok()),
                                15 if mmu.get_alloc_size(place).is_none() && place.0 % PAGE_SIZE == 0 => format!("{:?}", mmu.unmap(place, len / PAGE_SIZE * PAGE_SIZE)),
                                _ => format!("{:?}", mmu.protect(VirtAddr(to), len, Perm(PermBit::Read as u8 | r[2] as u8 & PermBit::Write as u8))),
                            }
                        };
                        let expected = act(&mut singles[lane]);
                        singles[lane].settle(&(0..usize::MAX));
                        let got = match done { Some(at) => format!("{:?}", Some(at)), None => act(&mut group[lane]) };
                        assert_eq!(got.replace("Ok(())", "Some(1)"), expected.replace("Ok(())", "Some(1)"), "{context}");
                        let size_of = |at: usize| singles[lane].get_alloc_size(VirtAddr(at));
                        if let Some(at) = got.strip_prefix("Some(").and_then(|at| at.strip_suffix(')')).and_then(|at| at.parse().ok()).filter(|_| what < 3 || what == 4 || what == 14) {
                            blocks[lane].push((at, size));
                            if what == 14 { continue; }
                            assert_eq!((group[lane].get_alloc_size(VirtAddr(at)), size_of(at)), (Some(size), Some(size)), "{context}");
                        }
                    }
                    if group[0].store.lazy.load(Relaxed) {
                        waited += (0..group[0].len() / PAGE_SIZE).filter(|&page| unsafe { *group[one].pending(page) } != 0).count();
                    }
                    if step % 20 != 19 { continue; }
                    // This opens every page, so do it before some of the resets only
                    if case % 2 == 0 { continue; }
                    for (lane, single) in group.iter().zip(&singles) { assert_eq!(lane.first_difference(single), None, "{context}"); }
                }
                match &mut group[..] {
                    [a, b, c, d] if case % 3 < 2 => Mmu::reset_group([a, b, c, d], &base),
                    lanes => lanes.iter_mut().for_each(|lane| lane.reset(&base)),
                }
                for single in &mut singles { single.reset(&base); }
                for (lane, mmu) in group.iter().enumerate() {
                    assert!((0..mmu.len() / PAGE_SIZE).all(|page| unsafe { *mmu.pending(page) } == 0));
                    let word = |mmu: &Mmu, at: usize| unsafe { mmu.eight_at(at) };
                    let keep = every(!(PermBit::Clean as u8));
                    let differs = (0..2 << 20).step_by(WORD).take((2 << 20) / WORD - 1).find(|&at| {
                        let (a, b) = (word(mmu, at), word(&base, at));
                        a.0 != b.0 || (a.1 ^ b.1) & keep != 0
                    });
                    assert_eq!(differs, None, "round {round} case {case} lane {lane}");
                    assert!(mmu.sizes == base.sizes && mmu.arena == base.arena && mmu.quarantine == base.quarantine);
                    assert!(mmu.allocations == base.allocations && mmu.alloc_base == base.alloc_base);
                }
            }
        }
        assert!(waited > 10_000 && together > 300, "{waited} pages waited, and {together} steps ran in all lanes at once");
    }

    // Lanes that wrote different blocks, or nothing at all, start the next case
    // from the same state, and each of them still notes its own first write
    #[test]
    fn a_group_resets_together() {
        const SMALL: usize = 0x20000;
        let mut base = Mmu::new(SMALL, UninitMode::Word);
        let blocks: Vec<VirtAddr> = (0..4).map(|_| base.alloc(0x400).unwrap()).collect();
        for &block in &blocks { base.write_from(block, &[0x55; 0x400]).unwrap(); }
        let state = |mmu: &Mmu| -> Vec<(u8, Perm)> { (0..SMALL).map(|at| (mmu.bytes(at..at + 1)[0], mmu.perm(at))).collect() };
        let expected = state(&base);

        let mut group = base.fork_lanes(GROUP);
        for round in 0..130 {
            for (i, lane) in group.iter_mut().enumerate() {
                // The last lane writes nothing in most rounds
                if i == 3 && round % 5 != 0 { continue; }
                lane.write(VirtAddr(blocks[i].0 + round % 64 * 8 + i), 0xABCD_EF01u32).unwrap();
                lane.set_perms(VirtAddr(blocks[(i + round) % 4].0 + 0x200), 16, Perm(PermBit::Read as u8)).unwrap();
                lane.alloc(0x80).unwrap();
            }
            let [a, b, c, d] = &mut group[..] else { unreachable!() };
            Mmu::reset_group([a, b, c, d], &base);
            for (i, lane) in group.iter().enumerate() {
                assert!(state(lane) == expected, "round {round} lane {i}");
                assert!(lane.allocations == base.allocations && lane.sizes == base.sizes);
                // The order of a list means nothing
                let sorted = |mmu: &Mmu| { let mut list = mmu.dirty.clone(); list.sort(); list };
                assert_eq!(sorted(lane), sorted(&group[0]));
            }
        }
    }

    #[test]
    fn far_memory_map_read_write_protect_unmap_and_errors() {
        let rw = Perm(PermBit::Read as u8 | PermBit::Write as u8);
        let ro = Perm(PermBit::Read as u8);
        let rx = Perm(PermBit::Read as u8 | PermBit::Execute as u8);
        let mut mmu = Mmu::new(SIZE, UninitMode::Strict);
        let far_a = VirtAddr(0x1_2000_0000);
        let far_b = VirtAddr(0x7f00_0000_0000);

        // Unreached far memory faults with the guest address
        match mmu.read::<u8>(far_a) {
            Err(MmuError::InvalidPerms(_, at, _, _)) => assert_eq!(at, far_a),
            other => panic!("unexpected result: {other:?}"),
        }
        // A length from the guest fails before the host allocates that much
        assert!(mmu.read_vec(VirtAddr(0x1000), usize::MAX / 2, ro).is_err());
        // The last address of all has no end
        assert!(matches!(mmu.reach(VirtAddr(usize::MAX - 7), 16), Err(MmuError::AddressOverflow(..))));

        mmu.reach(far_a, 2 * PAGE_SIZE).unwrap();
        mmu.map(far_a, 2 * PAGE_SIZE, &[1, 2, 3, 4], rw).unwrap();
        assert_eq!(mmu.read::<u32>(far_a).unwrap(), 0x0403_0201);
        assert_eq!(mmu.read::<u64>(VirtAddr(far_a.0 + 8)).unwrap(), 0);
        mmu.write(VirtAddr(far_a.0 + 16), 0x1122_3344_5566_7788u64).unwrap();
        assert_eq!(mmu.read::<u64>(VirtAddr(far_a.0 + 16)).unwrap(), 0x1122_3344_5566_7788);

        // Protect to read-only and verify write fault reports the exact guest address
        mmu.protect(far_a, PAGE_SIZE, ro).unwrap();
        match mmu.write(VirtAddr(far_a.0 + 20), 9u8) {
            Err(MmuError::InvalidPerms(_, at, _, _)) => assert_eq!(at, VirtAddr(far_a.0 + 20)),
            other => panic!("unexpected result: {other:?}"),
        }

        // Code version changes when mapping, patching and modifying executable far memory
        mmu.reach(far_b, PAGE_SIZE).unwrap();
        let v0 = mmu.code_version;
        mmu.map(far_b, PAGE_SIZE, &[0x13, 0x00, 0x00, 0x00], rx).unwrap();
        let v1 = mmu.code_version;
        assert_ne!(v1, v0);
        mmu.patch(far_b, &[0x67, 0x80, 0x00, 0x00]).unwrap();
        let v2 = mmu.code_version;
        assert_ne!(v2, v1);

        // Unmapping far memory must not hand it to reserve_pages
        mmu.alloc_base = VirtAddr(mmu.alloc_end);
        mmu.unmap(far_a, 2 * PAGE_SIZE).unwrap();
        assert!(mmu.read::<u8>(far_a).is_err());
        assert!(mmu.reserve_pages(PAGE_SIZE).is_err());
    }

    #[test]
    fn far_memory_fork_reset_and_four_lanes() {
        let rw = Perm(PermBit::Read as u8 | PermBit::Write as u8);
        let mut base = Mmu::new(SIZE, UninitMode::Word);
        let shared = VirtAddr(0x1_2000_0000);
        base.reach(shared, PAGE_SIZE).unwrap();
        base.map(shared, PAGE_SIZE, &[0xAA, 0xBB, 0xCC, 0xDD], rw).unwrap();

        let mut group = base.fork_lanes(4);
        let added = VirtAddr(0x2_0000_0000);
        let another = VirtAddr(0x3_0000_0000);
        for (i, lane) in group.iter_mut().enumerate() {
            assert_eq!(lane.read::<u32>(shared).unwrap(), 0xDDCC_BBAA);
            lane.write(shared, 0x1000u32 + i as u32).unwrap();
            lane.reach(added, PAGE_SIZE).unwrap();
            lane.map(added, PAGE_SIZE, &[i as u8 + 1; 16], rw).unwrap();
        }
        // Lanes remain isolated from one another
        for (i, lane) in group.iter().enumerate() {
            assert_eq!(lane.read::<u32>(shared).unwrap(), 0x1000 + i as u32);
            assert_eq!(lane.read::<u8>(added).unwrap(), i as u8 + 1);
        }
        assert_eq!(group[0].first_difference(&group[1]), Some(shared.0));

        // Reset restores pre-existing far memory and drops case-added far pieces
        for lane in &mut group {
            lane.reset(&base);
            assert_eq!(lane.read::<u32>(shared).unwrap(), 0xDDCC_BBAA);
            assert!(lane.read::<u8>(added).is_err());
            // Mapping the same or a new far address sees fresh zeroed memory
            lane.reach(another, PAGE_SIZE).unwrap();
            lane.set_perms(another, PAGE_SIZE, rw).unwrap();
            assert_eq!(lane.read::<u64>(another).unwrap(), 0);
            lane.write(another, 0x5555_6666_7777_8888u64).unwrap();
            lane.reset(&base);
            lane.reach(added, PAGE_SIZE).unwrap();
            lane.set_perms(added, PAGE_SIZE, rw).unwrap();
            assert_eq!(lane.read::<u64>(added).unwrap(), 0);
        }
    }

    #[test]
    fn far_memory_seams_between_non_consecutive_pieces() {
        let rw = Perm(PermBit::Read as u8 | PermBit::Write as u8);
        let ro = Perm(PermBit::Read as u8);
        let mut mmu = Mmu::new(SIZE, UninitMode::Word);
        let piece1 = VirtAddr(0x1_2010_0000);
        let piece0 = VirtAddr(0x1_2000_0000);
        // Reach piece 1 before piece 0 so their storage offsets are reversed
        mmu.reach(piece1, FAR_PIECE).unwrap();
        mmu.reach(piece0, FAR_PIECE).unwrap();

        let seam = VirtAddr(piece1.0 - 16);
        // Contiguous `range` rejects a seam, while bulk methods split across it
        assert!(mmu.range(seam, 32, rw).is_err());
        let data: Vec<u8> = (0..32u8).collect();
        mmu.map(seam, 32, &data, rw).unwrap();
        assert_eq!(mmu.read_vec(seam, 32, ro).unwrap(), data);

        // Write and copy across the seam
        let updated: Vec<u8> = (100..132u8).collect();
        mmu.write_from(seam, &updated).unwrap();
        assert_eq!(mmu.read_vec(seam, 32, ro).unwrap(), updated);

        let dest = mmu.alloc(32).unwrap();
        mmu.copy_allocation(seam, dest, 32).unwrap();
        assert_eq!(mmu.read_vec(dest, 32, ro).unwrap(), updated);

        // Protect across the seam and verify error address on the second piece
        mmu.protect(seam, 32, ro).unwrap();
        match mmu.write_from(seam, &data) {
            Err(MmuError::InvalidPerms(_, at, _, _)) => assert_eq!(at, seam),
            other => panic!("unexpected result: {other:?}"),
        }
        mmu.set_perms(seam, 16, rw).unwrap();
        match mmu.write_from(seam, &data) {
            Err(MmuError::InvalidPerms(_, at, _, _)) => assert_eq!(at, piece1),
            other => panic!("unexpected result: {other:?}"),
        }
    }
}
