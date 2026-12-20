// Coverage feedback.
//
// Every conditional branch and every indirect jump reports the pair of its own
// address and its destination. A hash of the pair selects a counter. Direct
// jumps add nothing, because the code behind them reports its own branches.
//
// While tracing, the emulator also records the operands of comparisons. They
// show the fuzzer which values the program looks for.

use std::collections::{HashMap, HashSet};
use std::sync::atomic::{AtomicU8, Ordering};
use std::sync::Arc;

use crate::state::{Bank, Touched};

pub const MAP_SIZE: usize = 1 << 16;

// Comparisons that one instruction, and one run, may record
const MAX_PER_INSTRUCTION: u32 = 16;
const MAX_COMPARISONS: usize = 8192;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mode {
    Off,
    Edges,
    // Edges and the operands of comparisons
    Trace,
}

pub struct Coverage {
    pub mode: Mode,
    // One byte per edge: the number of times that it ran. Past 255 the count
    // drops back to 128, which stays in the same bucket and costs the hot edge of
    // a loop one call per 128 rounds instead of one per round. Generated code
    // adds one and checks the carry. The bytes of a group's lanes interleave.
    pub counts: *mut u8,
    // Edges with a count, which `collect` finds after a run
    touched: *mut Touched,
    collected: bool,
    bank: Arc<Bank>,
    // Operands that differed, in the order of their first occurrence
    pub comparisons: Vec<(u64, u64)>,
    known: HashSet<(u64, u64)>,
    per_instruction: HashMap<u64, u32>,
}

// SAFETY: `counts` leads into `bank`. A lane touches only its own counters.
unsafe impl Send for Coverage {}
unsafe impl Sync for Coverage {}

// Factor that spreads nearby addresses over the whole map
pub const EDGE_FACTOR: u64 = 0x9E37_79B9_7F4A_7C15;

// Position of the edge between two addresses
#[inline(always)]
pub fn edge_index(from: u64, to: u64) -> usize {
    ((from.rotate_left(32) ^ to).wrapping_mul(EDGE_FACTOR) >> 48) as usize
}

// Counter of an edge whose count went past 255: 128 times, the lowest count of
// the top bucket
pub const SATURATED: u8 = 128;

// Group counts, so that a loop with 40 rounds looks like one with 41
fn bucket(count: u8) -> u8 {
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

impl Coverage {
    pub fn new(bank: &Arc<Bank>, lane: usize) -> Self {
        Self {
            mode: Mode::Off,
            counts: bank.counts(lane),
            touched: bank.touched(lane),
            collected: false,
            bank: bank.clone(),
            comparisons: Vec::new(),
            known: HashSet::new(),
            per_instruction: HashMap::new(),
        }
    }

    // Find the edges of the run. One pass over the map after a run costs less
    // than a call on the first visit of each edge during it.
    pub fn collect(&mut self) {
        if self.collected { return; }
        self.collected = true;
        let touched = unsafe { &mut *self.touched };
        touched.len = 0;
        let lanes = self.bank.lanes;
        if lanes > 1 {
            for index in 0..MAP_SIZE {
                if self.count(index) != 0 {
                    touched.list[touched.len] = index as u16;
                    touched.len += 1;
                }
            }
            return;
        }
        // SAFETY: the map holds MAP_SIZE counters, and the bank aligns it
        let words = unsafe { std::slice::from_raw_parts(self.counts as *const u64, MAP_SIZE / 8) };
        for (at, chunk) in words.chunks_exact(4).enumerate() {
            if chunk.iter().fold(0, |acc, &word| acc | word) == 0 { continue; }
            for (k, &word) in chunk.iter().enumerate() {
                let mut word = word;
                while word != 0 {
                    let byte = word.trailing_zeros() / 8;
                    touched.list[touched.len] = ((at * 4 + k) * 8 + byte as usize) as u16;
                    touched.len += 1;
                    word &= !(0xFF << (byte * 8));
                }
            }
        }
    }

    pub fn clear(&mut self) {
        self.collect();
        let touched = unsafe { &mut *self.touched };
        for i in 0..touched.len {
            let index = touched.list[i];
            *self.counter(index as usize) = 0;
        }
        touched.len = 0;
        self.collected = false;
        if !self.comparisons.is_empty() {
            self.comparisons.clear();
            self.known.clear();
            self.per_instruction.clear();
        }
    }

    #[inline(always)]
    fn counter(&mut self, index: usize) -> &mut u8 {
        assert!(index < MAP_SIZE);
        unsafe { &mut *self.counts.add(index * self.bank.lanes) }
    }

    fn count(&self, index: usize) -> u8 {
        assert!(index < MAP_SIZE);
        unsafe { *self.counts.add(index * self.bank.lanes) }
    }

    #[inline(always)]
    pub fn edge(&mut self, from: u64, to: u64) {
        if self.mode == Mode::Off { return; }
        let index = edge_index(from, to);
        self.hit(index);
    }

    #[inline(always)]
    pub fn hit(&mut self, index: usize) {
        let counter = self.counter(index);
        *counter = match counter.wrapping_add(1) {
            0 => SATURATED,
            count => count,
        };
    }

    // Record the operands of the comparison at `pc`
    #[inline(always)]
    pub fn compare(&mut self, pc: u64, a: u64, b: u64) {
        if self.mode == Mode::Trace { self.record(pc, a, b); }
    }

    #[cold]
    fn record(&mut self, pc: u64, a: u64, b: u64) {
        // Zero and one mostly stand for the result of an earlier comparison
        if a == b || (a <= 1 && b <= 1) || self.comparisons.len() >= MAX_COMPARISONS { return; }
        let seen = self.per_instruction.entry(pc).or_insert(0);
        if *seen < MAX_PER_INSTRUCTION && self.known.insert((a, b)) {
            *seen += 1;
            self.comparisons.push((a, b));
        }
    }

    // Edges of this run with their buckets. `collect` must have found them.
    pub fn edges(&self) -> impl Iterator<Item = (usize, u8)> + '_ {
        debug_assert!(self.collected, "edges of a run that nobody collected");
        let touched = unsafe { &*self.touched };
        let counts = touched.list[..touched.len].iter().map(|&i| (i as usize, bucket(self.count(i as usize))));
        counts.filter(|&(_, bucket)| bucket != 0)
    }

    // Number that identifies the edges and buckets, whatever their order
    pub fn signature(&self) -> u64 {
        self.edges().fold(0, |acc, (index, bucket)| {
            let mixed = ((index as u64) << 8 | bucket as u64).wrapping_mul(EDGE_FACTOR);
            acc.wrapping_add((mixed ^ mixed >> 29).wrapping_mul(0xBF58_476D_1CE4_E5B9))
        })
    }
}

// Edges that any run of a fuzzing session has covered
pub struct Seen(Vec<AtomicU8>);

impl Seen {
    pub fn new() -> Self {
        Self((0..MAP_SIZE).map(|_| AtomicU8::new(0)).collect())
    }

    // Whether the run did anything new
    #[inline]
    pub fn lacks(&self, run: &Coverage) -> bool {
        run.edges().any(|(index, bucket)| self.0[index].load(Ordering::Relaxed) & bucket == 0)
    }

    // Add the run, and report whether it was the first to do something. Only one
    // of several threads that find the same thing gets a positive answer.
    pub fn add(&self, run: &Coverage) -> bool {
        run.edges().fold(false, |new, (index, bucket)| {
            new | (self.0[index].fetch_or(bucket, Ordering::Relaxed) & bucket == 0)
        })
    }

    pub fn count(&self) -> usize {
        self.0.iter().filter(|b| b.load(Ordering::Relaxed) != 0).count()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn counts_saturate_and_clear() {
        for lanes in [1, 4] {
            let bank = Bank::new(lanes);
            let lane = lanes / 2;
            let mut coverage = Coverage::new(&bank, lane);
            coverage.edge(0x1000, 0x1004);
            coverage.collect();
            assert_eq!(coverage.edges().count(), 0);
            coverage.clear();
            coverage.mode = Mode::Edges;
            let mut other = Coverage::new(&bank, (lane + 1) % lanes);
            other.mode = Mode::Edges;
            other.edge(0x1000, 0x1004);
            for _ in 0..1000 { coverage.edge(0x1000, 0x1004); }
            coverage.edge(0x1000, 0x1010);
            coverage.collect();
            let mut edges: Vec<_> = coverage.edges().collect();
            edges.sort();
            let mut expected = [(edge_index(0x1000, 0x1004), 128), (edge_index(0x1000, 0x1010), 1)];
            expected.sort();
            assert_eq!(edges, expected);
            coverage.clear();
            assert!((0..MAP_SIZE).all(|index| coverage.count(index) == 0));
            if lanes > 1 {
                other.collect();
                assert_eq!(other.edges().collect::<Vec<_>>(), [(edge_index(0x1000, 0x1004), 1)]);
            }
            other.clear();
            assert_eq!(unsafe { (*bank.touched(lane)).len }, 0);
        }
    }

    #[test]
    fn each_discovery_counts_once() {
        let (seen, mut coverage) = (Seen::new(), Coverage::new(&Bank::new(1), 0));
        coverage.mode = Mode::Edges;
        coverage.edge(0x1000, 0x1004);
        coverage.collect();
        assert!(seen.lacks(&coverage) && seen.add(&coverage));
        assert!(!seen.lacks(&coverage) && !seen.add(&coverage));
        // Another bucket of the same edge is news
        coverage.clear();
        coverage.edge(0x1000, 0x1004);
        coverage.edge(0x1000, 0x1004);
        coverage.collect();
        assert!(seen.add(&coverage));
        assert_eq!(seen.count(), 1);
    }
}
