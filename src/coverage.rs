// Coverage feedback.
//
// Every conditional branch and every indirect jump reports the pair of its own
// address and its destination. Direct jumps add nothing, because the code
// behind them reports its own branches.
//
// The two edges of a branch are known before the code runs, so each gets the
// next free counter in the upper half of the map. The counters of a run then
// share a few cache lines, and a short scan finds them afterwards. A hash of
// the pair selects the counter of an indirect jump in the lower half, and the
// code lists such an edge on its first visit.
//
// While tracing, the emulator also records the operands of comparisons, and the
// buffers that functions such as memcmp compare. They show the fuzzer which
// values the program looks for. It also notes the comparisons that held, which
// tells whether a change to the input satisfied the comparison it aimed at.
// A trace records a comparison every few instructions, so it only appends them
// to a log. Rust counts the values that held when the fuzzer asks for them, and
// sorts the others into a list only when the fuzzer asks for that, which a probe
// of the solver never does. Each site keeps a counter of the comparisons that it
// added, and the tables use a fast hash.

use std::arch::x86_64::*;
use std::collections::{HashMap, HashSet};
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, RwLock};

use crate::hash::{FastMap, FastSet};
use crate::jit::{LOG_HEADROOM, LOG_KEEP};
use crate::profile::{self, Activity};
use crate::state::{Bank, Touched};

pub const MAP_SIZE: usize = 1 << 16;
// Counters below this index belong to hashed edges
pub const HASHED: usize = MAP_SIZE / 2;

// Comparisons that one site, and one run, may record
const MAX_PER_SITE: u32 = 16;
const MAX_COMPARISONS: usize = 8192;
// Pairs of buffers that one run may record, and the bytes kept of each
const MAX_STRINGS: usize = 256;
pub const MAX_STRING: usize = 256;
// Values of comparisons that held, which one run may note
const MAX_HELD: usize = 1 << 16;
// Comparisons that the log holds
pub const LOG_SIZE: usize = 1 << 16;
// Past this many, the interpreter sorts the log before it adds to it. Translated
// code may then add LOG_HEADROOM more without a check (see TRACE_STRETCH).
const LOG_LIMIT: usize = LOG_SIZE - LOG_HEADROOM;

// Comparisons of a trace that wait to be sorted into the list, in the order of
// their operations: each entry holds the site and the two operands. The
// interpreter and translated code both append to it, where a slot points.
pub type TraceLog = [[u64; 3]; LOG_SIZE];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mode {
    Off,
    Edges,
    // Edges and the operands of comparisons
    Trace,
}

pub struct Coverage {
    pub mode: Mode,
    // One byte per edge. Each visit subtracts one, so that the byte holds the
    // negated number of visits and zero means none. A borrow marks the first
    // visit. Past 255 the count drops back to 128, which stays in the same
    // bucket and costs the hot edge of a loop one detour per 128 rounds instead
    // of one per round. The bytes of a group's lanes interleave.
    pub counts: *mut u8,
    // Hashed edges with a count. A group keeps one list for all of its lanes.
    touched: *mut Touched,
    bank: Arc<Bank>,
    // Operands that differed, in the order of their first occurrence. Read them
    // through `comparisons`, which first sorts in those of the log.
    comparisons: Vec<(u64, u64)>,
    known: FastSet<(u64, u64)>,
    // Comparisons that each site added, by the address of its instruction
    sites: FastMap<u64, u32>,
    // Buffers that differed, as functions such as memcmp received them
    pub strings: Vec<(Vec<u8>, Vec<u8>)>,
    // How often each value took part in a comparison that held. For a buffer
    // the key is its hash, and the count is the bytes it had in common with the
    // other one. Read it through `held`, which first counts those of the log.
    held: FastMap<u64, u64>,
    // The earlier way of recording, which `--engine verify-trace` runs beside
    // this one
    pub reference: Option<Box<Reference>>,
    // Comparisons that wait, and the slot that points behind the last one.
    // Values that held count up to the address in `scanned`.
    log: Option<Box<TraceLog>>,
    log_at: *mut u64,
    scanned: u64,
    // The slot until translated code traces and brings its own
    _own_slot: Box<u64>,
}

// SAFETY: `counts` leads into `bank`. A lane touches only its own counters.
unsafe impl Send for Coverage {}
unsafe impl Sync for Coverage {}

// Factor that spreads nearby addresses over the lower half of the map
pub const EDGE_FACTOR: u64 = 0x9E37_79B9_7F4A_7C15;
const MIX_FACTOR: u64 = 0xBF58_476D_1CE4_E5B9;
pub const EDGE_SHIFT: u8 = 64 - HASHED.trailing_zeros() as u8;

// Hashed position of the edge between two addresses
#[inline(always)]
pub fn edge_index(from: u64, to: u64) -> usize {
    ((from.rotate_left(32) ^ to).wrapping_mul(EDGE_FACTOR) >> EDGE_SHIFT) as usize
}

// Site of the equality test at `pc`, whose operands count as hashed edges (see
// `Code::Cover`). It flips the top bit of the key in `edge_index`, which an
// indirect jump from `pc` to any real address leaves alone.
pub fn value_site(pc: u64) -> u64 { pc ^ 1 << 31 }

// Numbers of the edges of branches, shared by all threads, so that every lane
// counts an edge in the same place
static NUMBERED: RwLock<Option<FastMap<(u64, u64), u16>>> = RwLock::new(None);
static NUMBERS: AtomicUsize = AtomicUsize::new(0);

// Position of the edge of a branch. Once the upper half is full, new edges
// fall back to their hash.
pub fn branch_index(from: u64, to: u64) -> usize {
    let known = NUMBERED.read().unwrap().as_ref().and_then(|numbered| numbered.get(&(from, to)).copied());
    if let Some(number) = known { return HASHED + number as usize; }
    let mut numbered = NUMBERED.write().unwrap();
    let numbered = numbered.get_or_insert_default();
    let count = numbered.len();
    if count >= MAP_SIZE - HASHED && !numbered.contains_key(&(from, to)) { return edge_index(from, to); }
    let number = *numbered.entry((from, to)).or_insert(count as u16) as usize;
    NUMBERS.store(numbered.len(), Ordering::Release);
    HASHED + number
}

// Counter of an edge whose count went past 255: 128 visits, the lowest count
// of the top bucket. Negation leaves 128 as it is.
pub const SATURATED: u8 = 128;

// Group counts, so that a loop with 40 rounds looks like one with 41
const fn bucket(count: u8) -> u8 {
    match count {
        0 => 0,
        1 => 1,
        2 => 2,
        3 => 4,
        4..=7 => 8,
        8..=15 => 16,
        16..=31 => 32,
        32..=127 => 64,
        128..=255 => 128,
    }
}

// The bucket of every count
static BUCKETS: [u8; 256] = {
    let mut table = [0; 256];
    let mut count = 0;
    while count < 256 {
        table[count] = bucket(count as u8);
        count += 1;
    }
    table
};

impl Coverage {
    pub fn new(bank: &Arc<Bank>, lane: usize) -> Self {
        let mut own_slot = Box::new(0);
        Self {
            mode: Mode::Off,
            counts: bank.counts(lane),
            touched: bank.touched(),
            bank: bank.clone(),
            comparisons: Vec::new(),
            known: FastSet::default(),
            sites: FastMap::default(),
            strings: Vec::new(),
            held: FastMap::default(),
            reference: None,
            log: None,
            log_at: &mut *own_slot,
            scanned: 0,
            _own_slot: own_slot,
        }
    }

    // Forget the last run. The lanes of a group clear their counters together,
    // so this must happen once for all of them.
    pub fn clear(lanes: &mut [&mut Coverage]) {
        let bank = lanes[0].bank.clone();
        assert_eq!(lanes.len(), bank.lanes);
        let touched = unsafe { &mut *lanes[0].touched };
        for &index in &touched.list[..touched.len] {
            // SAFETY: the list holds positions in the map
            unsafe {
                let row = bank.counts(0).add(index as usize * bank.lanes);
                match bank.lanes {
                    4 => *(row as *mut [u8; 4]) = [0; 4],
                    lanes => row.write_bytes(0, lanes),
                }
            }
        }
        touched.len = 0;
        // SAFETY: the map holds MAP_SIZE counters for each lane
        unsafe { bank.counts(0).add(HASHED * bank.lanes).write_bytes(0, numbered() * bank.lanes); }
        for lane in lanes {
            if !lane.comparisons.is_empty() {
                lane.comparisons.clear();
                lane.known.clear();
                lane.sites.clear();
            }
            lane.strings.clear();
            lane.held.clear();
            if let Some(reference) = &mut lane.reference { reference.clear(); }
            lane.empty_log();
        }
    }

    #[inline(always)]
    fn counter(&mut self, index: usize) -> &mut u8 {
        assert!(index < MAP_SIZE);
        unsafe { &mut *self.counts.add(index * self.bank.lanes) }
    }

    fn count(&self, index: usize) -> u8 {
        assert!(index < MAP_SIZE);
        unsafe { *self.counts.add(index * self.bank.lanes) }.wrapping_neg()
    }

    // An indirect jump
    #[inline(always)]
    pub fn edge(&mut self, from: u64, to: u64) {
        if self.mode == Mode::Off { return; }
        self.hit(edge_index(from, to));
    }

    // A branch
    #[inline(always)]
    pub fn branch(&mut self, from: u64, to: u64) {
        if self.mode == Mode::Off { return; }
        self.hit(branch_index(from, to));
    }

    // The same steps as the generated code
    #[inline(always)]
    pub fn hit(&mut self, index: usize) {
        let lanes = self.bank.lanes;
        if lanes == 1 {
            let counter = self.counter(index);
            let (count, first) = counter.overflowing_sub(1);
            *counter = if count == 0 { SATURATED } else { count };
            if first && index < HASHED { self.list(index); }
            return;
        }
        assert_eq!(lanes, 4);
        assert!(index < MAP_SIZE);
        let row_zero = index < HASHED && unsafe { *(self.bank.counts(0).add(index * lanes) as *const u32) == 0 };
        let counter = self.counter(index);
        *counter = (*counter as i8).saturating_sub(1) as u8;
        if row_zero { self.list(index); }
    }

    fn list(&mut self, index: usize) {
        let touched = unsafe { &mut *self.touched };
        touched.list[touched.len] = index as u16;
        touched.len += 1;
    }

    // Record the operands of the comparison at `pc`
    #[inline]
    pub fn compare(&mut self, pc: u64, a: u64, b: u64) {
        if self.mode != Mode::Trace { return; }
        let start = match &self.log {
            Some(log) => log.as_ptr() as u64,
            None => self.create_log(),
        };
        // A helper may record while translated code runs, so the log must keep
        // the headroom of that code
        if self.at() >= start + (LOG_LIMIT * 24) as u64 { self.settle(); }
        let at = self.at();
        self.log.as_mut().unwrap()[((at - start) / 24) as usize] = [pc, a, b];
        // SAFETY: `log_at` points to `_own_slot` or to the slot that `trace_log` received
        unsafe { *self.log_at = at + 24; }
    }

    // Address of the next entry of the log, or zero without a log
    #[inline(always)]
    fn at(&self) -> u64 {
        // SAFETY: as in `compare`
        unsafe { *self.log_at }
    }

    fn log_start(&self) -> u64 { self.log.as_ref().map_or(0, |log| log.as_ptr() as u64) }

    #[cold]
    fn create_log(&mut self) -> u64 {
        // SAFETY: zeros are valid entries
        let log: Box<TraceLog> = unsafe { Box::new_zeroed().assume_init() };
        self.log = Some(log);
        self.empty_log();
        self.log_start()
    }

    // Forget what the log holds
    fn empty_log(&mut self) {
        let start = self.log_start();
        if start == 0 { return; }
        // SAFETY: as in `compare`
        unsafe { *self.log_at = start; }
        self.scanned = start;
    }

    // Give translated code that traces the log, with `at` as the slot that points
    // into it from now on. Returns the range of the log, which stays where it is.
    pub fn trace_log(&mut self, at: *mut u64) -> std::ops::Range<u64> {
        if self.log.is_none() { self.create_log(); }
        let start = self.log_start();
        // SAFETY: the slot belongs to the bank of this lane, which outlives it
        unsafe { *at = self.at(); }
        self.log_at = at;
        start..start + size_of::<TraceLog>() as u64
    }

    // Make room in the log before translated code runs. A block that checks for
    // room then finds it for LOG_LIMIT - LOG_KEEP entries, and the blocks that
    // do not check find LOG_HEADROOM.
    #[inline]
    pub fn make_room(&mut self) {
        if self.at() > self.log_start() + (LOG_KEEP * 24) as u64 { self.settle(); }
    }

    // Count the values that held in the entries that came since the last count,
    // and show those entries to the reference
    fn scan(&mut self) {
        let at = self.at();
        if at == self.scanned { return; }
        let _scope = profile::scope(Activity::Record);
        let start = self.log_start();
        let (from, to) = (((self.scanned - start) / 24) as usize, ((at - start) / 24) as usize);
        self.show_reference(from, to);
        self.scanned = at;
        for &[_, a, b] in &self.log.as_ref().unwrap()[from..to] {
            // Zero and one mostly stand for the result of an earlier comparison
            if a == b && a > 1 {
                // The table only grows, so all later ones would stop here too
                if self.held.len() >= MAX_HELD { return; }
                *self.held.entry(a).or_default() += 1;
            }
        }
    }

    fn show_reference(&mut self, from: usize, to: usize) {
        if let Some(reference) = &mut self.reference {
            for &[pc, a, b] in &self.log.as_ref().unwrap()[from..to] { reference.record(pc, a, b); }
        }
    }

    // Sort the log into the list, in the order of its entries, and empty it.
    // This also counts the values that held in the entries that `scan` has not
    // seen, which spares a trace that the fuzzer solves a second pass.
    #[cold]
    fn settle(&mut self) {
        let (start, at) = (self.log_start(), self.at());
        if at == start { return; }
        let _scope = profile::scope(Activity::Settle);
        let (scanned, to) = (((self.scanned - start) / 24) as usize, ((at - start) / 24) as usize);
        self.show_reference(scanned, to);
        let log = self.log.as_ref().unwrap();
        for (i, &[pc, a, b]) in log[..to].iter().enumerate() {
            if a == b {
                if a > 1 && i >= scanned && self.held.len() < MAX_HELD { *self.held.entry(a).or_default() += 1; }
                continue;
            }
            if (a | b) <= 1 || self.comparisons.len() >= MAX_COMPARISONS { continue; }
            let seen = self.sites.entry(pc).or_insert(0);
            if *seen < MAX_PER_SITE && self.known.insert((a, b)) {
                *seen += 1;
                self.comparisons.push((a, b));
            }
        }
        self.empty_log();
    }

    // Operands that differed, in the order of their first occurrence
    pub fn comparisons(&mut self) -> &mut Vec<(u64, u64)> {
        self.settle();
        &mut self.comparisons
    }

    // The list, after `comparisons` or `differs_from_reference` sorted the log
    pub fn settled(&self) -> &[(u64, u64)] {
        assert_eq!(self.at(), self.log_start(), "comparisons wait in the log");
        &self.comparisons
    }

    // How often each value held, as the field describes it
    pub fn held(&mut self) -> &mut FastMap<u64, u64> {
        self.scan();
        &mut self.held
    }

    // The first difference from what the earlier way of recording noted, if any
    pub fn differs_from_reference(&mut self) -> Option<String> {
        self.settle();
        self.reference.as_ref().and_then(|reference| reference.differs(self))
    }

    // Record two buffers that a function such as memcmp compares, each up to the
    // first byte that differs or as far as `MAX_STRING` bytes
    pub fn compare_bytes(&mut self, a: &[u8], b: &[u8]) {
        if self.mode != Mode::Trace { return; }
        // Values that held count in order, because the table has a limit
        self.scan();
        if let Some(reference) = &mut self.reference { reference.compare_bytes(a, b); }
        let common = a.iter().zip(b).take_while(|(x, y)| x == y).count() as u64;
        for side in [a, b] {
            if self.held.len() >= MAX_HELD { break; }
            let most = self.held.entry(buffer_key(side)).or_default();
            *most = (*most).max(common);
        }
        if a == b || self.strings.len() >= MAX_STRINGS { return; }
        let pair = (a[..a.len().min(MAX_STRING)].to_vec(), b[..b.len().min(MAX_STRING)].to_vec());
        if !self.strings.contains(&pair) { self.strings.push(pair); }
    }

    // Hashed edges that this lane, or another lane of its group, visited
    fn hashed(&self) -> impl Iterator<Item = usize> + '_ {
        let touched = unsafe { &*self.touched };
        touched.list[..touched.len].iter().map(|&index| index as usize)
    }

    // Edges of this run with their buckets
    pub fn edges(&self) -> impl Iterator<Item = (usize, u8)> + '_ {
        self.hashed().chain(self.numbered()).map(|index| (index, BUCKETS[self.count(index) as usize])).filter(|&(_, bucket)| bucket != 0)
    }

    // Visited edges in the upper half. Most counters are zero, so this looks at 16
    // of them at once. The counters of the lanes of a group alternate.
    fn numbered(&self) -> impl Iterator<Item = usize> + '_ {
        let lanes = self.bank.lanes;
        // SAFETY: both point into the same map
        let lane = unsafe { self.counts.offset_from(self.bank.counts(0)) };
        let own = if lanes == 1 { 0xFFFF } else { 0x1111 << lane };
        (HASHED..HASHED + numbered()).step_by(16 / lanes).flat_map(move |index| {
            // SAFETY: the map holds MAP_SIZE counters for each lane
            let zero = unsafe {
                let counters = _mm_loadu_si128(self.bank.counts(0).add(index * lanes) as *const __m128i);
                _mm_movemask_epi8(_mm_cmpeq_epi8(counters, _mm_setzero_si128()))
            };
            let used = !zero & own;
            std::iter::successors((used != 0).then_some(used), |used| (used & (used - 1) != 0).then_some(used & (used - 1)))
                .map(move |used| index + used.trailing_zeros() as usize / lanes)
        })
    }

    // Number that identifies the edges and buckets of this lane
    pub fn signature(&self) -> u64 {
        // SAFETY: both point into the same map
        self.signatures()[unsafe { self.counts.offset_from(self.bank.counts(0)) } as usize]
    }

    // The same for every lane of the group. A single lane has the first one.
    pub fn signatures(&self) -> [u64; 4] {
        // SAFETY: `main` checks the processor for AVX2
        let mut sums = unsafe { self.mix_numbered() };
        let lanes = self.bank.lanes;
        if lanes == 1 { sums = [sums.into_iter().fold(0, u64::wrapping_add), 0, 0, 0]; }
        for index in self.hashed() {
            for (lane, sum) in sums[..lanes].iter_mut().enumerate() {
                // SAFETY: the list holds positions in the map
                let bucket = BUCKETS[unsafe { *self.bank.counts(lane).add(index * lanes) }.wrapping_neg() as usize];
                if bucket == 0 { continue; }
                let mixed = ((index as u64) << 8 | bucket as u64).wrapping_mul(EDGE_FACTOR);
                *sum = sum.wrapping_add((mixed ^ mixed >> 29).wrapping_mul(MIX_FACTOR));
            }
        }
        sums
    }

    // Mix the buckets of eight edges at a time with their place, and add the results
    // up. A group gets a sum for each lane, and a single lane one for each quarter of
    // a vector.
    #[target_feature(enable = "avx2")]
    unsafe fn mix_numbered(&self) -> [u64; 4] {
        const PLACE_FACTOR: u64 = 0xD6E8_FEB8_6659_FD93;
        let lanes = self.bank.lanes;
        // The counters of a lane lie together only if it has no neighbours
        let bytes = _mm256_broadcastsi128_si256(_mm_setr_epi8(0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15));
        let halves = _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7);
        let product = |a: __m256i, factor: u64| {
            let (low, high) = (_mm256_set1_epi64x(factor as i64), _mm256_set1_epi64x((factor >> 32) as i64));
            let cross = _mm256_add_epi64(_mm256_mul_epu32(_mm256_srli_epi64::<32>(a), low), _mm256_mul_epu32(a, high));
            _mm256_add_epi64(_mm256_mul_epu32(a, low), _mm256_slli_epi64::<32>(cross))
        };
        let mut sums = _mm256_setzero_si256();
        for index in (HASHED..HASHED + numbered()).step_by(32 / lanes) {
            // SAFETY: the map holds MAP_SIZE counters for each lane
            let mut words = buckets(unsafe { _mm256_loadu_si256(self.bank.counts(0).add(index * lanes) as *const __m256i) });
            let place = |part: usize| (((index / 8 + part) as u64).wrapping_mul(PLACE_FACTOR)) as i64;
            let places = if lanes == 1 {
                _mm256_setr_epi64x(place(0), place(1), place(2), place(3))
            } else {
                words = _mm256_permutevar8x32_epi32(_mm256_shuffle_epi8(words, bytes), halves);
                _mm256_set1_epi64x(place(0))
            };
            let mixed = product(_mm256_xor_si256(words, places), EDGE_FACTOR);
            let mixed = product(_mm256_xor_si256(mixed, _mm256_srli_epi64::<29>(mixed)), MIX_FACTOR);
            // Edges that nobody visited count for nothing, because their number grows
            sums = _mm256_add_epi64(sums, _mm256_andnot_si256(_mm256_cmpeq_epi64(words, _mm256_setzero_si256()), mixed));
        }
        // SAFETY: both types hold 32 bytes
        unsafe { std::mem::transmute(sums) }
    }
}

// How the emulator recorded comparisons before it had per-site counters and a
// fast hash. The fuzzer must receive exactly what this one records.
#[derive(Default)]
pub struct Reference {
    comparisons: Vec<(u64, u64)>,
    known: HashSet<(u64, u64)>,
    per_instruction: HashMap<u64, u32>,
    strings: Vec<(Vec<u8>, Vec<u8>)>,
    held: HashMap<u64, u64>,
}

impl Reference {
    fn record(&mut self, pc: u64, a: u64, b: u64) {
        if a == b && a > 1 && self.held.len() < MAX_HELD { *self.held.entry(a).or_default() += 1; }
        if a == b || (a <= 1 && b <= 1) || self.comparisons.len() >= MAX_COMPARISONS { return; }
        let seen = self.per_instruction.entry(pc).or_insert(0);
        if *seen < MAX_PER_SITE && self.known.insert((a, b)) {
            *seen += 1;
            self.comparisons.push((a, b));
        }
    }

    fn compare_bytes(&mut self, a: &[u8], b: &[u8]) {
        let common = a.iter().zip(b).take_while(|(x, y)| x == y).count() as u64;
        for side in [a, b] {
            if self.held.len() >= MAX_HELD { break; }
            let most = self.held.entry(buffer_key(side)).or_default();
            *most = (*most).max(common);
        }
        if a == b || self.strings.len() >= MAX_STRINGS { return; }
        let pair = (a[..a.len().min(MAX_STRING)].to_vec(), b[..b.len().min(MAX_STRING)].to_vec());
        if !self.strings.contains(&pair) { self.strings.push(pair); }
    }

    fn clear(&mut self) {
        self.comparisons.clear();
        self.known.clear();
        self.per_instruction.clear();
        self.strings.clear();
        self.held.clear();
    }

    // The first difference from what `coverage` recorded, which must have
    // sorted its log, if any
    fn differs(&self, coverage: &Coverage) -> Option<String> {
        let comparisons = coverage.settled();
        if let Some(at) = (0..self.comparisons.len().max(comparisons.len()))
            .find(|&i| self.comparisons.get(i) != comparisons.get(i)) {
            return Some(format!("comparison {at} is {:x?} instead of {:x?}", comparisons.get(at), self.comparisons.get(at)));
        }
        if self.strings != coverage.strings { return Some(format!("strings {:x?} instead of {:x?}", coverage.strings, self.strings)); }
        if self.held.len() != coverage.held.len() {
            return Some(format!("{} values held instead of {}", coverage.held.len(), self.held.len()));
        }
        self.held.iter().find(|(value, count)| coverage.held.get(value) != Some(count))
            .map(|(value, count)| format!("{value:#x} held {:?} times instead of {count}", coverage.held.get(value)))
    }
}

// Key of a buffer among the values of comparisons that held
pub fn buffer_key(bytes: &[u8]) -> u64 {
    let bytes = &bytes[..bytes.len().min(MAX_STRING)];
    bytes.iter().fold(0xcbf2_9ce4_8422_2325u64, |acc, &b| (acc ^ b as u64).wrapping_mul(0x0100_0000_01b3)) | 1 << 63
}

// Number of counters in use in the upper half, rounded up to whole vectors
fn numbered() -> usize {
    NUMBERS.load(Ordering::Acquire).next_multiple_of(32)
}

// The buckets of 32 counters, by the rules of `bucket`
#[target_feature(enable = "avx2")]
fn buckets(counters: __m256i) -> __m256i {
    let zero = _mm256_setzero_si256();
    let digit = _mm256_set1_epi8(15);
    // Counters hold negated numbers of visits
    let counts = _mm256_sub_epi8(zero, counters);
    let (low, high) = (_mm256_and_si256(counts, digit), _mm256_and_si256(_mm256_srli_epi16::<4>(counts), digit));
    let small = _mm256_broadcastsi128_si256(_mm_setr_epi8(0, 1, 2, 4, 8, 8, 8, 8, 16, 16, 16, 16, 16, 16, 16, 16));
    let large = _mm256_broadcastsi128_si256(_mm_setr_epi8(0, 32, 64, 64, 64, 64, 64, 64, -128, -128, -128, -128, -128, -128, -128, -128));
    let small = _mm256_and_si256(_mm256_shuffle_epi8(small, low), _mm256_cmpeq_epi8(high, zero));
    _mm256_or_si256(small, _mm256_shuffle_epi8(large, high))
}

// Buckets of each edge that any run of a fuzzing session has covered, one byte
// per edge
pub struct Seen(Vec<AtomicU64>);

impl Seen {
    pub fn new() -> Self {
        Self((0..MAP_SIZE / 8).map(|_| AtomicU64::new(0)).collect())
    }

    fn word(&self, index: usize) -> u64 { self.0[index / 8].load(Ordering::Relaxed) }

    // Whether a run of a single lane did anything new
    pub fn lacks(&self, run: &Coverage) -> bool {
        assert_eq!(run.bank.lanes, 1);
        // SAFETY: `main` checks the processor for AVX2
        run.hashed().any(|index| self.is_new(run, index)) || unsafe { self.lacks_numbered(run) }
    }

    // The same for each lane of a group. Any of its lanes serves as `run`.
    pub fn lacks_group(&self, lanes: &[&Coverage; 4]) -> [bool; 4] {
        assert_eq!(lanes[0].bank.lanes, 4);
        let mut new = unsafe { self.group_lacks_numbered(lanes[0]) };
        let mut hashed = [0u8; 4];
        for index in lanes[0].hashed() {
            // SAFETY: the list holds positions in the map
            let row = unsafe { *(lanes[0].bank.counts(0).add(index * 4) as *const [u8; 4]) };
            let unseen = !((self.word(index) >> (index % 8 * 8)) as u8);
            for (new, count) in hashed.iter_mut().zip(row) { *new |= BUCKETS[count.wrapping_neg() as usize] & unseen; }
        }
        for (new, hashed) in new.iter_mut().zip(hashed) { *new |= hashed != 0; }
        new
    }

    fn is_new(&self, run: &Coverage, index: usize) -> bool {
        BUCKETS[run.count(index) as usize] & !((self.word(index) >> (index % 8 * 8)) as u8) != 0
    }

    #[target_feature(enable = "avx2")]
    unsafe fn lacks_numbered(&self, run: &Coverage) -> bool {
        let mut new = _mm256_setzero_si256();
        for index in (HASHED..HASHED + numbered()).step_by(32) {
            // SAFETY: the map holds MAP_SIZE counters
            let counters = unsafe { _mm256_loadu_si256(run.counts.add(index) as *const __m256i) };
            let [a, b, c, d] = std::array::from_fn(|k| self.word(index + k * 8) as i64);
            new = _mm256_or_si256(new, _mm256_andnot_si256(_mm256_setr_epi64x(a, b, c, d), buckets(counters)));
        }
        _mm256_testz_si256(new, new) == 0
    }

    #[target_feature(enable = "avx2")]
    unsafe fn group_lacks_numbered(&self, run: &Coverage) -> [bool; 4] {
        // Four counters, one per lane, face the same byte of `self`
        let spread = _mm256_broadcastsi128_si256(_mm_setr_epi8(0, 0, 0, 0, 4, 4, 4, 4, 8, 8, 8, 8, 12, 12, 12, 12));
        let mut new = _mm256_setzero_si256();
        for index in (HASHED..HASHED + numbered()).step_by(8) {
            // SAFETY: the map holds MAP_SIZE counters for each of the four lanes
            let counters = unsafe { _mm256_loadu_si256(run.bank.counts(0).add(index * 4) as *const __m256i) };
            let seen = _mm256_cvtepu8_epi32(_mm_cvtsi64_si128(self.word(index) as i64));
            new = _mm256_or_si256(new, _mm256_andnot_si256(_mm256_shuffle_epi8(seen, spread), buckets(counters)));
        }
        let half = _mm_or_si128(_mm256_castsi256_si128(new), _mm256_extracti128_si256::<1>(new));
        let words = _mm_cvtsi128_si64(_mm_or_si128(half, _mm_unpackhi_epi64(half, half)));
        let lanes = words as u32 | (words >> 32) as u32;
        std::array::from_fn(|lane| lanes >> (lane * 8) & 0xFF != 0)
    }

    // Add the edges of a run, and report whether it was the first to do something.
    // Only one of several threads that find the same thing gets a positive answer.
    pub fn add(&self, edges: &[(usize, u8)]) -> bool {
        edges.iter().fold(false, |new, &(index, bucket)| {
            let bit = (bucket as u64) << (index % 8 * 8);
            new | (self.0[index / 8].fetch_or(bit, Ordering::Relaxed) & bit == 0)
        })
    }

    pub fn count(&self) -> usize {
        self.0.iter().map(|word| word.load(Ordering::Relaxed).to_le_bytes().iter().filter(|&&b| b != 0).count()).sum()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn counts_saturate_and_clear() {
        let bank = Bank::new(1);
        let mut coverage = Coverage::new(&bank, 0);
        coverage.edge(0x1000, 0x1004);
        assert_eq!(coverage.edges().count(), 0);
        Coverage::clear(&mut [&mut coverage]);
        coverage.mode = Mode::Edges;
        for _ in 0..1000 { coverage.edge(0x1000, 0x1004); }
        coverage.edge(0x1000, 0x1010);
        let mut edges: Vec<_> = coverage.edges().collect();
        edges.sort();
        let mut expected = [(edge_index(0x1000, 0x1004), 128), (edge_index(0x1000, 0x1010), 1)];
        expected.sort();
        assert_eq!(edges, expected);
        Coverage::clear(&mut [&mut coverage]);
        assert!((0..MAP_SIZE).all(|index| coverage.count(index) == 0));
        assert_eq!(unsafe { (*bank.touched()).len }, 0);

        // Group of four lanes sharing one bank
        let bank = Bank::new(4);
        let mut lanes: Vec<_> = (0..4).map(|i| Coverage::new(&bank, i)).collect();
        lanes[2].edge(0x1000, 0x1004);
        assert_eq!(lanes[2].edges().count(), 0);
        {
            let mut refs: Vec<_> = lanes.iter_mut().collect();
            Coverage::clear(&mut refs);
        }
        for lane in &mut lanes { lane.mode = Mode::Edges; }
        lanes[3].edge(0x1000, 0x1004);
        for _ in 0..1000 { lanes[2].edge(0x1000, 0x1004); }
        lanes[2].edge(0x1000, 0x1010);
        let mut edges: Vec<_> = lanes[2].edges().collect();
        edges.sort();
        assert_eq!(edges, expected);
        assert_eq!(lanes[3].edges().collect::<Vec<_>>(), [(edge_index(0x1000, 0x1004), 1)]);
        assert_eq!(lanes[0].edges().count(), 0);
        assert_eq!(lanes[1].edges().count(), 0);
        {
            let mut refs: Vec<_> = lanes.iter_mut().collect();
            Coverage::clear(&mut refs);
        }
        assert!(lanes.iter().all(|l| (0..MAP_SIZE).all(|index| l.count(index) == 0)));
        assert_eq!(unsafe { (*bank.touched()).len }, 0);
    }

    #[test]
    fn branches_and_jumps_find_their_edges() {
        let (taken, passed) = (branch_index(0x2000, 0x2008), branch_index(0x2000, 0x2004));
        assert!(taken >= HASHED && passed >= HASHED && taken != passed);
        let mut expected = [(taken, 128), (passed, 1), (edge_index(0x3000, 0x2000), 2)];
        expected.sort();

        let bank = Bank::new(1);
        let mut coverage = Coverage::new(&bank, 0);
        coverage.mode = Mode::Edges;
        for _ in 0..300 { coverage.branch(0x2000, 0x2008); }
        coverage.branch(0x2000, 0x2004);
        coverage.edge(0x3000, 0x2000);
        coverage.edge(0x3000, 0x2000);
        let mut edges: Vec<_> = coverage.edges().collect();
        edges.sort();
        assert_eq!(edges, expected);
        Coverage::clear(&mut [&mut coverage]);
        assert_eq!(coverage.edges().count(), 0);
        assert!((0..MAP_SIZE).all(|index| coverage.count(index) == 0));

        let bank = Bank::new(4);
        let mut lanes: Vec<_> = (0..4).map(|i| Coverage::new(&bank, i)).collect();
        for lane in &mut lanes { lane.mode = Mode::Edges; }
        for _ in 0..300 { lanes[3].branch(0x2000, 0x2008); }
        lanes[3].branch(0x2000, 0x2004);
        lanes[3].edge(0x3000, 0x2000);
        lanes[3].edge(0x3000, 0x2000);
        lanes[0].branch(0x2000, 0x2004);
        let mut edges: Vec<_> = lanes[3].edges().collect();
        edges.sort();
        assert_eq!(edges, expected);
        assert_eq!(lanes[0].edges().collect::<Vec<_>>(), [(passed, 1)]);
        assert_eq!(lanes[1].edges().count(), 0);
        {
            let mut refs: Vec<_> = lanes.iter_mut().collect();
            Coverage::clear(&mut refs);
        }
        assert!(lanes.iter().all(|l| l.edges().count() == 0));
        assert!(lanes.iter().all(|l| (0..MAP_SIZE).all(|index| l.count(index) == 0)));
    }

    // The vector code must agree with `bucket` and with a look at single edges
    #[test]
    fn vectors_find_what_single_edges_show() {
        for count in 0..=255u8 {
            let all = unsafe { buckets(_mm256_set1_epi8(count.wrapping_neg() as i8)) };
            assert_eq!(unsafe { _mm256_extract_epi8::<17>(all) } as u8, bucket(count), "{count}");
        }
        let edges: Vec<u64> = (0..100).map(|i| 0x9000 + i * 4).collect();
        for &to in &edges { branch_index(0x9000, to); }
        let mut rng = nightcrawler::Rng::new();
        let mut known: HashMap<u64, Vec<(usize, u8)>> = HashMap::new();
        for round in 0..200u64 {
            // More edges must not change the signatures of earlier runs
            if round % 50 == 49 { for to in 0..64 { branch_index(0xA000 + round, to); } }
            let seen = Seen::new();
            let bank = Bank::new(4);
            let mut lanes: Vec<_> = (0..4).map(|i| Coverage::new(&bank, i)).collect();
            let mut single = Coverage::new(&Bank::new(1), 0);
            for round in 0..3 {
                for lane in &mut lanes {
                    lane.mode = Mode::Edges;
                    Coverage::clear(&mut [&mut single]);
                    single.mode = Mode::Edges;
                    for _ in 0..rng.rng() % 4 {
                        let to = edges[rng.rng() % edges.len()];
                        for _ in 0..1 + rng.rng() % 40 {
                            if to % 32 == 0 { lane.edge(0x9000, to); single.edge(0x9000, to); }
                            else { lane.branch(0x9000, to); single.branch(0x9000, to); }
                        }
                    }
                    let expected = single.edges().any(|(index, bucket)| seen.word(index) >> (index % 8 * 8) & bucket as u64 == 0);
                    assert_eq!(seen.lacks(&single), expected);
                    let signature = single.signature();
                    assert_eq!(signature, lane.signature());
                    let visited: Vec<_> = single.edges().collect();
                    assert_eq!(*known.entry(signature).or_insert_with(|| visited.clone()), visited, "different edges share a signature");
                    if round < 2 { seen.add(&single.edges().collect::<Vec<_>>()); }
                }
                let [a, b, c, d] = &lanes[..] else { unreachable!() };
                assert_eq!(a.signatures(), [a, b, c, d].map(Coverage::signature));
                let expected = [a, b, c, d].map(|lane| {
                    lane.edges().any(|(index, bucket)| seen.word(index) >> (index % 8 * 8) & bucket as u64 == 0)
                });
                assert_eq!(seen.lacks_group(&[a, b, c, d]), expected);
                let mut refs: Vec<_> = lanes.iter_mut().collect();
                Coverage::clear(&mut refs);
            }
        }
    }

    // Per-site counters and the fast tables must give the fuzzer exactly what
    // the earlier way of recording gave it, in the same order, also where the
    // limits on sites, comparisons, buffers and values that held cut it short.
    // The interpreter and translated code take turns in the log, and the fuzzer
    // may count the values that held before a run ends. A model that sees each
    // event as it happens checks what the log made of them.
    #[test]
    fn recording_agrees_with_the_reference() {
        let mut rng = nightcrawler::Rng::new();
        for translated in [false, true] {
            let mut coverage = Coverage::new(&Bank::new(1), 0);
            coverage.reference = Some(Box::default());
            let mut model = Reference::default();
            // The slot of translated code
            let mut slot = Box::new(0u64);
            let range = if translated { coverage.trace_log(&mut *slot) } else { 0..0 };
            // Events per run, distinct values, and distinct sites
            let shapes = [(200, 8, 4), (3000, 64, 40), (20_000, 1 << 40, 2000), (300_000, 1 << 40, 30), (5000, 3, 2)];
            let mut limits = [false; 3];
            for round in 0..40 {
                Coverage::clear(&mut [&mut coverage]);
                model.clear();
                coverage.mode = Mode::Trace;
                let (events, values, sites) = shapes[round % shapes.len()];
                // Comparisons that translated code may still log without a check
                let mut stretch = 0;
                for _ in 0..events {
                    let pc = 0x1000 + (rng.rng() as u64 % sites) * 4;
                    let value = |rng: &mut nightcrawler::Rng| match rng.rng() % 8 {
                        0 => rng.rng() as u64 % 2,
                        1 => !0,
                        _ => rng.rng() as u64 % values,
                    };
                    let a = value(&mut rng);
                    let b = match rng.rng() % 4 { 0 => a, 1 => a ^ 1, _ => value(&mut rng) };
                    match rng.rng() % 100 {
                        0 | 1 => {
                            let length = rng.rng() % 300;
                            let x: Vec<u8> = (0..length).map(|_| b'a' + (rng.rng() % 3) as u8).collect();
                            let mut y = x.clone();
                            if !y.is_empty() && rng.rng() % 2 == 0 { let at = rng.rng() % y.len(); y[at] ^= 1; }
                            y.truncate(rng.rng() % (length + 1));
                            coverage.compare_bytes(&x, &y);
                            model.compare_bytes(&x, &y);
                        }
                        2 => { coverage.held(); }
                        3..=80 if translated => {
                            if stretch == 0 {
                                coverage.make_room();
                                stretch = 1 + rng.rng() % LOG_HEADROOM;
                            }
                            stretch -= 1;
                            log_as_translated_code(&mut slot, &range, [pc, a, b]);
                            model.record(pc, a, b);
                        }
                        _ => {
                            coverage.compare(pc, a, b);
                            model.record(pc, a, b);
                        }
                    }
                }
                assert!(coverage.reference.is_some());
                assert_eq!(coverage.differs_from_reference(), None, "translated {translated}, round {round}");
                assert_eq!(model.differs(&coverage), None, "translated {translated}, round {round}");
                assert!(!coverage.comparisons().is_empty());
                for (reached, full) in limits.iter_mut().zip([
                    coverage.comparisons().len() == MAX_COMPARISONS, coverage.strings.len() == MAX_STRINGS, coverage.held().len() == MAX_HELD,
                ]) { *reached |= full; }
            }
            assert_eq!(limits, [true; 3]);
        }
    }

    // Append an entry to the log as translated code does, where it must find room
    fn log_as_translated_code(slot: &mut u64, log: &std::ops::Range<u64>, entry: [u64; 3]) {
        assert!(log.contains(&*slot) && *slot + 24 <= log.end, "no room in the log");
        // SAFETY: the entry lies in the log
        unsafe { *(*slot as *mut [u64; 3]) = entry; }
        *slot += 24;
    }

    // Before translated code runs, the log must keep room for a block that checks
    // for it and for a stretch of blocks that do not, also when helpers record
    // comparisons in between
    #[test]
    fn the_log_keeps_room_for_translated_code() {
        let mut coverage = Coverage::new(&Bank::new(1), 0);
        coverage.mode = Mode::Trace;
        let mut slot = Box::new(0u64);
        let log = coverage.trace_log(&mut *slot);
        let mut model = Reference::default();
        let mut pc = 0;
        let entry = |pc: &mut u64| { *pc += 4; [*pc, *pc, *pc + 2] };
        for (before, helper) in [(LOG_KEEP + 1000, 40_000), (10, LOG_LIMIT), (LOG_KEEP, 1), (0, LOG_SIZE)] {
            coverage.make_room();
            assert!(*slot <= log.start + (LOG_KEEP * 24) as u64);
            for _ in 0..before {
                let [site, a, b] = entry(&mut pc);
                log_as_translated_code(&mut slot, &log, [site, a, b]);
                model.record(site, a, b);
            }
            for _ in 0..helper {
                let [site, a, b] = entry(&mut pc);
                coverage.compare(site, a, b);
                model.record(site, a, b);
            }
            for _ in before..LOG_HEADROOM {
                let [site, a, b] = entry(&mut pc);
                log_as_translated_code(&mut slot, &log, [site, a, b]);
                model.record(site, a, b);
            }
        }
        coverage.comparisons();
        assert_eq!(model.differs(&coverage), None);
    }

    #[test]
    fn each_discovery_counts_once() {
        let (seen, mut coverage) = (Seen::new(), Coverage::new(&Bank::new(1), 0));
        coverage.mode = Mode::Edges;
        coverage.edge(0x1000, 0x1004);
        assert!(seen.lacks(&coverage) && seen.add(&coverage.edges().collect::<Vec<_>>()));
        assert!(!seen.lacks(&coverage) && !seen.add(&coverage.edges().collect::<Vec<_>>()));
        // Another bucket of the same edge is news
        Coverage::clear(&mut [&mut coverage]);
        coverage.edge(0x1000, 0x1004);
        coverage.edge(0x1000, 0x1004);
        assert!(seen.add(&coverage.edges().collect::<Vec<_>>()));
        assert_eq!(seen.count(), 1);
    }
}
