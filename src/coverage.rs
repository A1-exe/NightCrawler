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
// Each site keeps a counter of the comparisons that it added, and the tables use
// a fast hash, because a trace records a comparison every few instructions.

use std::arch::x86_64::*;
use std::collections::{HashMap, HashSet};
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, RwLock};

use crate::hash::{FastMap, FastSet};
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
// Comparisons that translated code may log before Rust records them
pub const LOG_SIZE: usize = 1 << 16;
// Comparisons that may wait before `settle` sorts them into the list
const MAX_PENDING: usize = 1 << 16;

// Comparisons that translated code logged while tracing, in the order of their
// operations: each entry holds the site and the two operands. Translated code
// writes them where a slot of the registers points, and moves that on. Rust
// empties the log whenever translated code returns, and before anything else
// records a comparison.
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
    // through `comparisons`, which first sorts in those that still wait.
    comparisons: Vec<(u64, u64)>,
    // Operands that differed and the address of their instruction, which wait
    // for `settle`. A probe of the solver needs only the values that held, so
    // most runs never pay for the list.
    pending: Vec<[u64; 3]>,
    known: FastSet<(u64, u64)>,
    // Comparisons that each site added, by the address of its instruction
    sites: FastMap<u64, u32>,
    // Buffers that differed, as functions such as memcmp received them
    pub strings: Vec<(Vec<u8>, Vec<u8>)>,
    // How often each value took part in a comparison that held. For a buffer
    // the key is its hash, and the count is the bytes it had in common with the
    // other one.
    pub held: FastMap<u64, u64>,
    // The earlier way of recording, which `--engine verify-trace` runs beside
    // this one
    pub reference: Option<Box<Reference>>,
    // Comparisons from translated code that wait for `record`, and the slot that
    // points behind the last one
    log: Option<Box<TraceLog>>,
    log_at: *mut u64,
}

// SAFETY: `counts` leads into `bank`. A lane touches only its own counters.
unsafe impl Send for Coverage {}
unsafe impl Sync for Coverage {}

// Factor that spreads nearby addresses over the lower half of the map
pub const EDGE_FACTOR: u64 = 0x9E37_79B9_7F4A_7C15;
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
        Self {
            mode: Mode::Off,
            counts: bank.counts(lane),
            touched: bank.touched(),
            bank: bank.clone(),
            comparisons: Vec::new(),
            pending: Vec::new(),
            known: FastSet::default(),
            sites: FastMap::default(),
            strings: Vec::new(),
            held: FastMap::default(),
            reference: None,
            log: None,
            log_at: std::ptr::null_mut(),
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
            lane.pending.clear();
            lane.strings.clear();
            lane.held.clear();
            if let Some(reference) = &mut lane.reference { reference.clear(); }
            if let Some(log) = &lane.log { unsafe { *lane.log_at = log.as_ptr() as u64; } }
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
    #[inline(always)]
    pub fn compare(&mut self, pc: u64, a: u64, b: u64) {
        if self.mode == Mode::Trace {
            self.drain();
            self.record(pc, a, b);
        }
    }

    // Give translated code that traces a log, with `at` as the slot that points
    // into it. Returns the range of the log, which stays where it is.
    pub fn trace_log(&mut self, at: *mut u64) -> std::ops::Range<u64> {
        // SAFETY: zeros are valid entries
        let log = self.log.get_or_insert_with(|| unsafe { Box::new_zeroed().assume_init() });
        let start = log.as_ptr() as u64;
        self.log_at = at;
        // SAFETY: the slot belongs to the bank of this lane, which outlives it
        unsafe { *at = start; }
        start..start + size_of::<TraceLog>() as u64
    }

    // Record what translated code logged, before anything else that records
    #[inline]
    pub fn drain(&mut self) {
        let Some(log) = &self.log else { return };
        let start = log.as_ptr() as u64;
        // SAFETY: `trace_log` set the slot together with the log
        let at = unsafe { *self.log_at };
        if at == start { return; }
        let _scope = crate::profile::scope(crate::profile::Activity::Record);
        let log = self.log.take().unwrap();
        let entries = &log[..(at - start) as usize / 24];
        // The reference keeps its own tables, so it may see the entries first
        if let Some(reference) = &mut self.reference {
            for &[pc, a, b] in entries { reference.record(pc, a, b); }
        }
        // This does what `record` does for each entry, but chooses the entries
        // that wait without a branch
        self.pending.reserve(entries.len());
        let spare = self.pending.spare_capacity_mut();
        let mut kept = 0;
        for &[pc, a, b] in entries {
            spare[kept].write([pc, a, b]);
            kept += ((a != b) & ((a | b) > 1)) as usize;
            if a == b && a > 1 && self.held.len() < MAX_HELD { *self.held.entry(a).or_default() += 1; }
        }
        // SAFETY: the loop wrote the first `kept` entries of the spare room
        unsafe { self.pending.set_len(self.pending.len() + kept); }
        if self.pending.len() >= MAX_PENDING { self.settle(); }
        unsafe { *self.log_at = start; }
        self.log = Some(log);
    }

    #[inline]
    pub fn record(&mut self, pc: u64, a: u64, b: u64) {
        if let Some(reference) = &mut self.reference { reference.record(pc, a, b); }
        // Zero and one mostly stand for the result of an earlier comparison
        if a == b {
            if a > 1 && self.held.len() < MAX_HELD { *self.held.entry(a).or_default() += 1; }
            return;
        }
        if a <= 1 && b <= 1 { return; }
        self.pending.push([pc, a, b]);
        if self.pending.len() >= MAX_PENDING { self.settle(); }
    }

    // Sort the comparisons that wait into the list, in the order that they came
    #[cold]
    fn settle(&mut self) {
        let _scope = crate::profile::scope(crate::profile::Activity::Settle);
        let mut pending = std::mem::take(&mut self.pending);
        for &[pc, a, b] in &pending {
            // The list only grows, so all later ones would stop here too
            if self.comparisons.len() >= MAX_COMPARISONS { break; }
            let seen = self.sites.entry(pc).or_insert(0);
            if *seen < MAX_PER_SITE && self.known.insert((a, b)) {
                *seen += 1;
                self.comparisons.push((a, b));
            }
        }
        pending.clear();
        self.pending = pending;
    }

    // Operands that differed, in the order of their first occurrence
    pub fn comparisons(&mut self) -> &mut Vec<(u64, u64)> {
        self.drain();
        if !self.pending.is_empty() { self.settle(); }
        &mut self.comparisons
    }

    // The list, after `comparisons` or `differs_from_reference` settled it
    pub fn settled(&self) -> &[(u64, u64)] {
        assert!(self.pending.is_empty(), "comparisons wait to be settled");
        &self.comparisons
    }

    // The first difference from what the earlier way of recording noted, if any
    pub fn differs_from_reference(&mut self) -> Option<String> {
        self.comparisons();
        self.reference.as_ref().and_then(|reference| reference.differs(self))
    }

    // Record two buffers that a function such as memcmp compares, each up to the
    // first byte that differs or as far as `MAX_STRING` bytes
    pub fn compare_bytes(&mut self, a: &[u8], b: &[u8]) {
        if self.mode != Mode::Trace { return; }
        self.drain();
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

    // Visited edges in the upper half. Most counters are zero, so this looks at
    // eight of them at once.
    fn numbered(&self) -> impl Iterator<Item = usize> + '_ {
        let lanes = self.bank.lanes;
        // The bytes of a word that belong to this lane
        let own = u64::from_le_bytes(std::array::from_fn(|i| if i % lanes == 0 { 0xFF } else { 0 }));
        (HASHED..HASHED + numbered()).step_by(8 / lanes).flat_map(move |index| {
            // SAFETY: the map holds MAP_SIZE counters
            let word = unsafe { (self.counts.add(index * lanes) as *const u64).read_unaligned() } & own;
            let next = |word: &u64| {
                let rest = word & !(0xFFu64.checked_shl(word.trailing_zeros() & !7).unwrap_or(0));
                (rest != 0).then_some(rest)
            };
            std::iter::successors((word != 0).then_some(word), next)
                .map(move |word| index + word.trailing_zeros() as usize / 8 / lanes)
        })
    }

    // Number that identifies the edges and buckets, whatever their order
    pub fn signature(&self) -> u64 {
        self.edges().fold(0, |acc, (index, bucket)| {
            let mixed = ((index as u64) << 8 | bucket as u64).wrapping_mul(EDGE_FACTOR);
            acc.wrapping_add((mixed ^ mixed >> 29).wrapping_mul(0xBF58_476D_1CE4_E5B9))
        })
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
    // settled its comparisons, if any
    fn differs(&self, coverage: &Coverage) -> Option<String> {
        debug_assert!(coverage.pending.is_empty());
        if let Some(at) = (0..self.comparisons.len().max(coverage.comparisons.len()))
            .find(|&i| self.comparisons.get(i) != coverage.comparisons.get(i)) {
            return Some(format!("comparison {at} is {:x?} instead of {:x?}", coverage.comparisons.get(at), self.comparisons.get(at)));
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
        for _ in 0..200 {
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
                    assert_eq!(single.signature(), lane.signature());
                    if round < 2 { seen.add(&single.edges().collect::<Vec<_>>()); }
                }
                let [a, b, c, d] = &lanes[..] else { unreachable!() };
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
    // limits on sites, comparisons, buffers and values that held cut it short
    #[test]
    fn recording_agrees_with_the_reference() {
        let mut rng = nightcrawler::Rng::new();
        let mut coverage = Coverage::new(&Bank::new(1), 0);
        coverage.reference = Some(Box::default());
        // Events per run, distinct values, and distinct sites
        let shapes = [(200, 8, 4), (3000, 64, 40), (20_000, 1 << 40, 2000), (300_000, 1 << 40, 30), (5000, 3, 2)];
        let mut limits = [false; 3];
        for round in 0..40 {
            Coverage::clear(&mut [&mut coverage]);
            coverage.mode = Mode::Trace;
            let (events, values, sites) = shapes[round % shapes.len()];
            for _ in 0..events {
                let pc = 0x1000 + (rng.rng() as u64 % sites) * 4;
                let value = |rng: &mut nightcrawler::Rng| match rng.rng() % 8 {
                    0 => rng.rng() as u64 % 2,
                    1 => !0,
                    _ => rng.rng() as u64 % values,
                };
                let a = value(&mut rng);
                let b = match rng.rng() % 4 { 0 => a, 1 => a ^ 1, _ => value(&mut rng) };
                match rng.rng() % 50 {
                    0 => {
                        let length = rng.rng() % 300;
                        let x: Vec<u8> = (0..length).map(|_| b'a' + (rng.rng() % 3) as u8).collect();
                        let mut y = x.clone();
                        if !y.is_empty() && rng.rng() % 2 == 0 { let at = rng.rng() % y.len(); y[at] ^= 1; }
                        y.truncate(rng.rng() % (length + 1));
                        coverage.compare_bytes(&x, &y);
                    }
                    _ => coverage.compare(pc, a, b),
                }
            }
            assert!(coverage.reference.is_some());
            assert_eq!(coverage.differs_from_reference(), None, "round {round}");
            assert!(!coverage.comparisons().is_empty());
            for (reached, full) in limits.iter_mut().zip([
                coverage.comparisons().len() == MAX_COMPARISONS, coverage.strings.len() == MAX_STRINGS, coverage.held.len() == MAX_HELD,
            ]) { *reached |= full; }
        }
        assert_eq!(limits, [true; 3]);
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
