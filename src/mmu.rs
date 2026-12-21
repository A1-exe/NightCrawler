use nightcrawler::Prim;
use std::ops::Range;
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

// Lanes of a group that a reset restores together
const GROUP: usize = 4;

// Distance from the bit of a writable byte to its Clean bit
const CLEAN_SHIFT: u32 = (PermBit::Clean as u8 / PermBit::Write as u8).trailing_zeros();

pub const PAGE_SIZE: usize = 0x1000;

// Far memory sits behind the flat window for 64-bit guests, mapped in 1 MiB
// pieces. 32-bit guests reserve a full 4 GiB flat window instead.
pub const FAR_SIZE: usize = 256 << 20;
pub const FAR_PIECE: usize = 1 << 20;
pub const MAX_FAR_ADDR: usize = 1 << 47;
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
struct Storage {
    pages: Pages,
    size: usize,
    far: usize,
    lanes: usize,
    // Distance from the contents to the permissions
    distance: usize,
}

// Each access touches a word and its permissions. If both addresses agree in
// their low 28 bits, Zen processors confuse the two lines in the L1 cache, and
// Lua on MIPS takes 40% longer. The distance between the arrays is therefore
// one page more than a multiple of this value.
const SPREAD: usize = 1 << 28;

impl Storage {
    fn total(&self) -> usize { self.size + self.far }

    fn try_new(size: usize, far: usize, lanes: usize) -> Option<Self> {
        assert!(lanes.is_power_of_two());
        let total = size + far;
        // Contents come before permissions, followed by a zeroed spare page. On
        // a 32-bit 4 GiB window, an access at 0xFFFFFFFF reads permissions
        // first and hits zeros in the spare page, so its check always fails.
        let distance = total * lanes + (PAGE_SIZE.wrapping_sub(total * lanes) & (SPREAD - 1));
        Pages::try_new(distance + total * lanes + PAGE_SIZE).map(|pages| Self { pages, size, far, lanes, distance })
    }

    fn new(size: usize, far: usize, lanes: usize) -> Self {
        Self::try_new(size, far, lanes).unwrap_or_else(|| {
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
}

// A word whose bytes all hold `bits`
const fn every(bits: u8) -> u64 { u64::from_ne_bytes([bits; WORD]) }

// The address space of one lane
pub struct Mmu {
    store: Arc<Storage>,
    pub lane: usize,

    // Blocks that this lane changed since the fork or the last cleaning reset,
    // and one bit for each block that tells whether the list holds it
    dirty: Vec<u32>,
    dirty_map: Vec<u64>,
    // Resets since the fork
    resets: u32,
    // Blocks that were already in use at the fork
    inherited: Arc<Vec<u32>>,

    // Base address of the next allocation
    pub alloc_base: VirtAddr,
    // End of the addresses that `reserve` may hand out
    pub alloc_end: usize,

    // Active allocations
    allocations: FastMap<VirtAddr, usize>,

    // Address and size of regions that the guest unmapped
    unmapped: Vec<(usize, usize)>,

    // Changes to `allocations` since the fork: base and previous size
    allocation_log: Vec<(VirtAddr, Option<usize>)>,

    // Region that the heap allocates from first
    arena: Range<usize>,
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

    // Page table for guest addresses beyond the flat window: piece number to
    // storage offset behind the window, and the reverse table for errors.
    far: FastMap<usize, usize>,
    far_pieces: Vec<usize>,
    far_changed: bool,
}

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
            match Storage::try_new(WINDOW_32, 0, 1) {
                Some(store) => (store, alloc_end.min(WINDOW_32)),
                None => (Storage::new(alloc_end, 0, 1), alloc_end),
            }
        } else {
            (Storage::new(alloc_end, FAR_SIZE, 1), alloc_end)
        };
        let total = store.total();
        Self {
            uninit,
            store:       Arc::new(store),
            lane:        0,
            dirty:       Vec::new(),
            dirty_map:   vec![0; Self::map_len(total)],
            resets:      0,
            inherited:   Arc::new(Vec::new()),
            alloc_base:  VirtAddr(0x10000),
            alloc_end,
            allocations: FastMap::default(),
            unmapped:    Vec::new(),
            allocation_log: Vec::new(),
            arena:       0..0,
            heap_gap:    0x10,
            quarantine:  Vec::new(),
            reused:      false,
            shadows:     FastMap::default(),
            shadows_changed: false,
            code:        Vec::new(),
            code_version: 0,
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
        let mut blocks: Vec<u32> = self.inherited.iter().chain(&self.dirty).copied().collect();
        blocks.sort_unstable();
        blocks.dedup();
        let store = match Storage::try_new(self.store.size, self.store.far, count) {
            Some(store) => store,
            None if self.store.size == WINDOW_32 && self.alloc_end < WINDOW_32
                && blocks.iter().all(|&b| (b as usize + 1) * DIRTY_BLOCK_SIZE <= self.alloc_end) =>
            {
                Storage::new(self.alloc_end, 0, count)
            }
            None => Storage::new(self.store.size, self.store.far, count),
        };
        let total = store.total();
        let store = Arc::new(store);
        let blocks = Arc::new(blocks);
        (0..count).map(|lane| {
            let mut fork = Mmu {
                store: store.clone(),
                lane,
                dirty: Vec::new(),
                dirty_map: vec![0; Self::map_len(total)],
                resets: 0,
                inherited: blocks.clone(),
                alloc_base: self.alloc_base,
                alloc_end: self.alloc_end,
                allocations: self.allocations.clone(),
                unmapped: self.unmapped.clone(),
                allocation_log: Vec::new(),
                arena: self.arena.clone(),
                heap_gap: self.heap_gap,
                quarantine: self.quarantine.clone(),
                reused: false,
                shadows: self.shadows.clone(),
                shadows_changed: false,
                uninit: self.uninit,
                code: self.code.clone(),
                code_version: self.code_version,
                far: self.far.clone(),
                far_pieces: self.far_pieces.clone(),
                far_changed: false,
            };
            // Untouched blocks hold zeros on both sides
            for &block in blocks.iter() { fork.copy_block(self, block as usize, true); }
            fork
        }).collect()
    }

    // Copy one block of a single lane into all lanes of a group, which the
    // compiler turns into one load and one store for each row of words
    #[target_feature(enable = "avx2")]
    unsafe fn spread_block(into: Layout, from: Layout, block: usize, clean: bool) {
        let start = block * DIRTY_BLOCK_SIZE;
        let (writable, keep) = (every(PermBit::Write as u8), every(!(PermBit::Clean as u8)));
        type Row = [u64; GROUP];
        for i in 0..DIRTY_BLOCK_SIZE / WORD {
            // SAFETY: the caller passes a block inside both address spaces
            unsafe {
                *(into.contents.add(start * GROUP) as *mut Row).add(i) = [*(from.contents.add(start) as *const u64).add(i); GROUP];
                let perms = *(from.permissions.add(start) as *const u64).add(i) & keep;
                let perms = if clean { perms | (perms & writable) << CLEAN_SHIFT } else { perms };
                *(into.permissions.add(start * GROUP) as *mut Row).add(i) = [perms; GROUP];
            }
        }
    }

    // Copy the contents and permissions of one block from another address space.
    // A clean block notes the next write to it.
    #[inline(always)]
    fn copy_block(&mut self, other: &Mmu, block: usize, clean: bool) {
        let start = block * DIRTY_BLOCK_SIZE;
        let (into, from) = (self.layout(), other.layout());
        let word = |base: *mut u8, lanes: usize, i: usize| unsafe { (base.add(start * lanes) as *mut u64).add(i * lanes) };
        let (writable, keep) = (every(PermBit::Write as u8), every(!(PermBit::Clean as u8)));
        if into.lanes == 1 && from.lanes == 1 {
            // Whole blocks, which the compiler turns into vector moves
            type Block = [u64; DIRTY_BLOCK_SIZE / WORD];
            unsafe {
                *(into.contents.add(start) as *mut Block) = *(from.contents.add(start) as *const Block);
                let perms = &*(from.permissions.add(start) as *const Block);
                let out = &mut *(into.permissions.add(start) as *mut Block);
                for (out, &perms) in out.iter_mut().zip(perms) {
                    let perms = perms & keep;
                    *out = if clean { perms | (perms & writable) << CLEAN_SHIFT } else { perms };
                }
            }
            return;
        }
        for i in 0..DIRTY_BLOCK_SIZE / WORD {
            unsafe {
                *word(into.contents, into.lanes, i) = *word(from.contents, from.lanes, i);
                let perms = *word(from.permissions, from.lanes, i) & keep;
                *word(into.permissions, into.lanes, i) = if clean { perms | (perms & writable) << CLEAN_SHIFT } else { perms };
            }
        }
    }

    // Reset the address space to the state of another address space.
    //
    // Most cases write the same blocks: stack frames, the heap's first
    // allocations, the globals of the parser. A reset therefore keeps the blocks
    // in the list and dirty, so that the next case writes them without a detour
    // through Rust. Every RELEARN resets, all blocks become clean again, which
    // drops the ones that cases no longer write.
    pub fn reset(&mut self, other: &Mmu) {
        let clean = self.relearns();
        let dirty = std::mem::take(&mut self.dirty);
        for &block in &dirty { self.copy_block(other, block as usize, clean); }
        self.dirty = dirty;
        if clean { self.forget_dirty(); }
        self.reset_tables(other);
    }

    // The same for a whole group. A block that one lane changed then counts as
    // changed by all lanes, so that one store restores a word of all of them.
    pub fn reset_group(mut lanes: [&mut Mmu; GROUP], other: &Mmu) {
        assert!(other.store.lanes == 1);
        assert!(lanes.iter().enumerate().all(|(i, lane)| lane.store.lanes == GROUP && lane.lane == i));
        let [first, rest @ ..] = &mut lanes;
        let clean = first.relearns();
        for lane in rest.iter() {
            for &block in &lane.dirty { first.list_block(block); }
        }
        let (into, from) = (first.layout(), other.layout());
        for &block in &first.dirty {
            // SAFETY: `main` checks the processor for AVX2, and lists hold blocks of the address space
            unsafe { Self::spread_block(into, from, block as usize, clean); }
        }
        for lane in rest {
            // Every list is a part of the first one, so equal lengths mean equal lists
            if !clean && lane.dirty.len() != first.dirty.len() {
                for &block in &first.dirty { lane.list_block(block); }
            }
        }
        for lane in lanes {
            if clean { lane.forget_dirty(); }
            lane.reset_tables(other);
        }
    }

    // Whether this reset must make all blocks clean
    fn relearns(&mut self) -> bool {
        const RELEARN: u32 = 64;
        self.resets = self.resets.wrapping_add(1);
        self.resets % RELEARN == 0
    }

    fn forget_dirty(&mut self) {
        for &block in &self.dirty { self.dirty_map[block as usize / 64] = 0; }
        self.dirty.clear();
    }

    // Undo the changes to everything beside the contents and permissions
    fn reset_tables(&mut self, other: &Mmu) {
        // Restore allocation base
        self.alloc_base = other.alloc_base;

        // Undo the changes to the allocations, latest first
        for (base, previous) in self.allocation_log.drain(..).rev() {
            match previous {
                Some(size) => self.allocations.insert(base, size),
                None => self.allocations.remove(&base),
            };
        }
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
        if self.code_version != other.code_version {
            self.code.clone_from(&other.code);
            self.code_version = other.code_version;
        }
        if self.far_changed {
            self.far.clone_from(&other.far);
            self.far_pieces.clone_from(&other.far_pieces);
            self.far_changed = false;
        }
    }

    // First address where the contents or permissions of two address spaces
    // differ, among the blocks that either one changed
    pub fn first_difference(&self, other: &Mmu) -> Option<usize> {
        let word = |base: *mut u8, lanes: usize, at: usize| unsafe { *(base.add(at * lanes) as *const u64) };
        let (one, two) = (self.layout(), other.layout());
        let keep = u64::from_ne_bytes([!(PermBit::Clean as u8); 8]);
        self.dirty.iter().chain(&other.dirty).find_map(|&block| {
            let start = block as usize * DIRTY_BLOCK_SIZE;
            (start..start + DIRTY_BLOCK_SIZE).step_by(WORD).find(|&at| {
                word(one.contents, one.lanes, at) != word(two.contents, two.lanes, at)
                    || (word(one.permissions, one.lanes, at) ^ word(two.permissions, two.lanes, at)) & keep != 0
            })
        }).map(|at| self.try_guest_addr(at).or_else(|| other.try_guest_addr(at)).map_or(at, |a| a.0))
    }

    pub fn layout(&self) -> Layout {
        let (size, lanes) = (self.store.size, self.store.lanes);
        Layout { contents: self.contents(), permissions: self.permissions(), size, lanes }
    }

    fn contents(&self) -> *mut u8 {
        unsafe { self.store.pages.base.add(self.lane * WORD) }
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

    // Give every byte of a range the same permissions
    fn fill_perms(&mut self, range: Range<usize>, perm: Perm) {
        if self.store.lanes == 1 {
            self.perms_mut(range).fill(perm);
            return;
        }
        for (at, mask) in (Words { at: range.start, end: range.end }) {
            let word = self.perms_word(at);
            *word = *word & !mask | every(perm.0) & mask;
        }
    }

    // Change every permission in a range
    fn update_perms(&mut self, range: Range<usize>, mut change: impl FnMut(&mut Perm)) {
        for piece in self.pieces(range) { self.perms_mut(piece).iter_mut().for_each(&mut change); }
    }

    // Remember that a range changed, so that a reset restores it
    #[inline(always)]
    pub fn mark(&mut self, range: Range<usize>) {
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

    // Give the code a new version if the range overlaps it. `state` stands for
    // the new contents.
    fn note_code(&mut self, range: &Range<usize>, state: u64) {
        if self.code.iter().any(|code| code.start < range.end && range.start < code.end) {
            self.code_version = [range.start as u64, range.len() as u64, state].into_iter().fold(self.code_version, mix);
        }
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
        self.allocations.get(&base).copied()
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
        // Aligned word loads may read past the end of the allocation
        let tail = size.next_multiple_of(UNINIT_WORD) - size;
        self.set_perms(VirtAddr(base.0 + size), tail, Perm(PermBit::Tail as u8))?;

        // Track the allocation
        self.log_allocation(base, Some(size));

        Ok(base)
    }

    fn log_allocation(&mut self, base: VirtAddr, size: Option<usize>) {
        let previous = match size {
            Some(size) => self.allocations.insert(base, size),
            None => self.allocations.remove(&base),
        };
        self.allocation_log.push((base, previous));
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

    // Give a range the same permissions in all lanes of a group
    fn fill_group(lanes: &mut [&mut Mmu; GROUP], range: &Range<usize>, perm: Perm) {
        assert!(range.end <= lanes[0].store.total());
        let base = lanes[0].permissions();
        // Whole words of all lanes follow each other
        let (first, last) = (range.start.next_multiple_of(WORD), range.end & !(WORD - 1));
        // SAFETY: the storage of a group holds `GROUP` words for each word of the range
        unsafe {
            if first < last { base.add(first * GROUP).write_bytes(perm.0, (last - first) * GROUP); }
            for at in (range.start..first.min(range.end)).chain(last.max(first)..range.end) {
                for lane in 0..GROUP { *base.add(lanes[0].offset(at) + lane * WORD) = perm.0; }
            }
        }
        for lane in lanes {
            lane.note_perms(range, perm);
            lane.mark(range.clone());
        }
    }

    // `alloc` for all lanes of a group at once. Returns None, and changes nothing,
    // unless every lane has fresh memory at the same place.
    pub fn alloc_group(mut lanes: [&mut Mmu; GROUP], size: usize) -> Option<VirtAddr> {
        let first = &*lanes[0];
        let capacity = size.checked_add(first.heap_gap + 0xF)? & !0xF;
        let base = first.arena.start.next_multiple_of(0x10);
        let end = base.checked_add(capacity)?;
        if lanes.iter().any(|lane| lane.arena != first.arena) || end > first.arena.end || end > first.len() { return None; }
        let open = if first.uninit == UninitMode::Off { PermBit::Read as u8 } else { 0 };
        let perm = Perm(PermBit::ReadAfterWrite as u8 | PermBit::Write as u8 | open);
        Self::fill_group(&mut lanes, &(base..base + size), perm);
        Self::fill_group(&mut lanes, &(base + size..base + size.next_multiple_of(UNINIT_WORD)), Perm(PermBit::Tail as u8));
        for lane in lanes {
            lane.arena.start = end;
            lane.log_allocation(VirtAddr(base), Some(size));
        }
        Some(VirtAddr(base))
    }

    // `free` for all lanes of a group at once. Returns false, and changes nothing,
    // unless every lane has an allocation of the same size there.
    pub fn free_group(mut lanes: [&mut Mmu; GROUP], base: VirtAddr) -> bool {
        let Some(size) = lanes[0].get_alloc_size(base) else { return false };
        let end = base.0 + size;
        if end > lanes[0].len() || lanes[1..].iter().any(|lane| lane.get_alloc_size(base) != Some(size)) { return false; }
        Self::fill_group(&mut lanes, &(base.0..end), Perm(PermBit::Freed as u8));
        for lane in lanes {
            lane.log_allocation(base, None);
            lane.quarantine.push((base.0, (size + lane.heap_gap + 0xF) & !0xF));
        }
        true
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
            for piece in self.pieces(sr.clone()) {
                let into = piece.start - sr.start + tr.start..piece.end - sr.start + tr.start;
                let bytes = self.bytes(piece.clone()).to_vec();
                let perms: Vec<Perm> = piece.map(|at| self.perm(at)).collect();
                self.bytes_mut(into.clone()).copy_from_slice(&bytes);
                self.perms_mut(into).copy_from_slice(&perms);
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
        let piece = *self.far_pieces.get(rel / FAR_PIECE)?;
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
        if end > MAX_FAR_ADDR {
            return Err(MmuError::OutOfMemory(format!("Address {:#x} exceeds far memory limit", addr.0)));
        }
        let start = addr.0.max(self.len());
        let (first, last) = (start / FAR_PIECE, (end - 1) / FAR_PIECE);
        let missing = (first..=last).filter(|p| !self.far.contains_key(p)).count();
        if (self.far_pieces.len() + missing) * FAR_PIECE > self.store.far {
            return Err(MmuError::OutOfMemory(format!("Far memory exhausted for {size:#x} bytes at {:#x}", addr.0)));
        }
        for piece in first..=last {
            if !self.far.contains_key(&piece) {
                let offset = self.store.size + self.far_pieces.len() * FAR_PIECE;
                self.far.insert(piece, offset);
                self.far_pieces.push(piece);
                self.far_changed = true;
            }
        }
        Ok(())
    }

    // Storage offset range of a contiguous access, or an error if the access
    // leaves mapped memory or crosses a seam between non-consecutive pieces.
    // Single-range callers (such as `read_undefined`, `write_undefined` and
    // `try_store`) reject seams; bulk range methods split across them.
    #[inline(always)]
    fn range(&self, addr: VirtAddr, size: usize, expected: Perm) -> Result<Range<usize>, MmuError> {
        let end = addr.0.checked_add(size).ok_or(MmuError::AddressOverflow(addr, size))?;
        if end <= self.len() { return Ok(addr.0..end); }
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
        if let Ok(range) = self.range(addr, size, perm) {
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
        if let Ok(range) = self.range(addr, size, perm) {
            let filled = range.start + data.len();
            self.copy_in(range.start..filled, data);
            for piece in self.pieces(filled..range.end) { self.bytes_mut(piece).fill(0); }
            if perm.0 & PermBit::Execute as u8 != 0 { self.code_version = mix(self.code_version, hash_bytes(data)); }
            self.fill_perms(range.clone(), perm);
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
            for (at, mask) in (Words { at: around.start, end: around.end }) {
                let word = self.perms_word(at);
                let untouched = *word & every(raw) & mask;
                *word = (*word | untouched >> DOWN) & !untouched;
            }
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
                assert_eq!(Mmu::alloc_group(group(&mut lanes), size), Some(place), "{size}");
                places.push(place);
            }
            for place in [places[3], places[6], places[0]] {
                assert!(single.free(place) && Mmu::free_group(group(&mut lanes), place));
                assert!(!Mmu::free_group(group(&mut lanes), place));
            }
            for lane in &lanes {
                assert_eq!(lane.first_difference(&single), None);
                assert_eq!((&lane.arena, &lane.quarantine), (&single.arena, &single.quarantine));
            }
            // Neither call may change anything if it cannot serve all lanes
            assert_eq!(Mmu::alloc_group(group(&mut lanes), 1 << 12), None);
            lanes[2].alloc(8).unwrap();
            assert_eq!(Mmu::alloc_group(group(&mut lanes), 8), None);
            lanes[1].free(places[4]);
            assert!(!Mmu::free_group(group(&mut lanes), places[4]));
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
        assert_eq!(fork.allocations, base.allocations);
        // The blocks stay listed for the next case
        let listed = fork.dirty.len();
        assert!(listed > 0);

        // A write to a listed block adds nothing, and the reset still undoes it
        fork.write(kept, 7u8).unwrap();
        assert_eq!(fork.dirty.len(), listed);
        fork.reset(&base);
        assert!(state(&fork) == state(&base));

        // A cleaning reset empties the list, and the first write counts again
        while fork.resets % 64 != 63 { fork.reset(&base); }
        fork.reset(&base);
        assert!(fork.dirty.is_empty());
        assert!(fork.dirty_map.iter().all(|&word| word == 0));
        fork.write(kept, 7u8).unwrap();
        assert_eq!(fork.dirty.len(), 1);
        fork.reset(&base);
        assert!(state(&fork) == state(&base));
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
                assert_eq!(lane.allocations, base.allocations);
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
        // Addresses at or above 2^47 fail reach
        assert!(matches!(mmu.reach(VirtAddr(MAX_FAR_ADDR), PAGE_SIZE), Err(MmuError::OutOfMemory(_))));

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
