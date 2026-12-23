// Chains of blocks for the hot loops of the vector engine.
//
// Blocks end after a few instructions, and each one checks the budget and the
// undefined bits, loads its registers and writes them back. So the engine looks
// for the loops where it spends its time, watches which way the guest takes
// through them, and translates the blocks along that way once more as a single one.
//
// To find them it interrupts the code every few thousand instructions, and less
// often as time goes on, so the code itself needs no counters. After a number of
// hits, the block runs with a budget for itself alone, and so do the ones behind
// it. The way ends where it reaches its start for the last time, another chain, or
// something that vector code leaves to the scheduler. A short loop goes around
// several times first.
//
// A chain that the guest leaves early costs more than it saves, since its top
// loads registers for all of it. The engine therefore watches several runs, and
// the chain holds only the rounds that all of them took the same way. Blocks that
// form no loop stay alone: chains of them took time to translate, and no parser
// got faster.
//
// A chain is a `Block` whose instructions do not follow each other in memory. A
// branch that the way takes comes in with its condition turned around, and an
// indirect jump becomes a `Follow`. The builder then keeps registers in values
// from one block to the next, and writes that a later block replaces wait for an
// exit, as they do inside of a block. So do the counters of the edges.

use std::collections::hash_map::Entry;
use std::sync::Arc;

use crate::hash::FastMap;
use crate::il::{is_integer, Block, Builder, Code, NO_OPERAND};
use crate::state::MODE;

// Instructions between two interruptions. Hot code shows early, so the distance
// doubles after every `PATIENCE` interruptions, up to `LONGEST`.
const PERIOD: u64 = 2048;
const PATIENCE: u32 = 512;
const LONGEST: u64 = 1 << 16;
// Interruptions that have to hit a block
const HITS: u32 = 8;
// Runs that have to agree on the way
const RUNS: u32 = 4;
// Limits for the length of a chain
const MAX_BLOCKS: usize = 24;
const MAX_INSNS: u32 = 160;
// Blocks in front of the last one that a single budget may cover
const MAX_DETOUR: usize = 6;

pub type Key = (u64, u64);

// How a block hands over to the next one
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Way {
    // Through its last operation
    End,
    // Through the branch at this position
    Taken(usize),
}

// A block, how it handed over, and where the guest went on
pub type Step = (Arc<Block>, Way, u64);

// Blocks that ran one after another
pub struct Path {
    pub version: (u64, u64),
    pub head: Key,
    pub steps: Vec<Step>,
    insns: u32,
}

pub struct Chains {
    // Instructions until the next interruption
    pub countdown: u64,
    period: u64,
    shortest: u64,
    // Interruptions with this distance
    count: u32,
    needed: u32,
    runs: u32,
    hits: FastMap<((u64, u64), Key), u32>,
    // The way that the engine watches right now
    pub path: Option<Path>,
    // What the watched runs from a block have in common, and how many are missing
    common: FastMap<((u64, u64), Key), (Path, u32)>,
    // Blocks that the code of the chains refers to
    pub kept: Vec<Arc<Block>>,
}

impl Chains {
    pub fn new() -> Self {
        Self {
            countdown: PERIOD,
            period: PERIOD,
            shortest: PERIOD,
            count: 0,
            needed: HITS,
            runs: RUNS,
            hits: FastMap::default(),
            path: None,
            common: FastMap::default(),
            kept: Vec::new(),
        }
    }

    // Look for chains all the time, so that tests see many of them
    #[cfg(test)]
    pub fn hurry(&mut self) { (self.countdown, self.period, self.shortest, self.needed, self.runs) = (40, 40, 40, 1, 2); }

    pub fn clear(&mut self) {
        (self.period, self.count) = (self.shortest, 0);
        self.hits.clear();
        self.path = None;
        self.common.clear();
        self.kept.clear();
    }

    // The code stopped in front of this block. The engine watches its way if that
    // happens often enough.
    pub fn hit(&mut self, version: (u64, u64), head: Key) {
        self.count += 1;
        if self.count == PATIENCE { (self.count, self.period) = (0, (self.period * 2).min(LONGEST)); }
        self.countdown = self.period;
        let hits = self.hits.entry((version, head)).or_default();
        *hits = hits.saturating_add(1);
        if *hits >= self.needed && self.common.get(&(version, head)).is_none_or(|(_, missing)| *missing > 0) {
            self.path = Some(Path { version, head, steps: Vec::new(), insns: 0 });
        }
    }

    // The watched run ended. Returns the way of the chain after the last one.
    pub fn agree(&mut self) -> Option<&Path> {
        let path = self.path.take()?;
        let key = (path.version, path.head);
        let (common, missing) = match self.common.entry(key) {
            Entry::Vacant(entry) => entry.insert((path, self.runs)),
            Entry::Occupied(entry) => {
                let both = entry.into_mut();
                both.0.trim(&path);
                both
            }
        };
        // Whole rounds only. A single block gains nothing.
        let closed = common.steps.iter().rposition(|step| step.2 == common.head.0).map_or(0, |last| last + 1);
        common.steps.truncate(closed);
        *missing = if closed < 2 { 0 } else { *missing - 1 };
        (*missing == 0 && closed >= 2).then_some(common)
    }
}

impl Path {
    // The guest ran `done` more instructions and went on at `next`. Returns whether to
    // watch the next block too.
    pub fn add(&mut self, steps: Vec<Step>, done: u32, next: Key) -> bool {
        self.steps.extend(steps);
        self.insns += done;
        if self.steps.len() >= MAX_BLOCKS || self.insns >= MAX_INSNS { return false; }
        // Go around a loop once more only if all of it fits
        next != self.head || self.insns + self.insns / self.rounds() <= MAX_INSNS
    }

    fn rounds(&self) -> u32 { self.steps.iter().filter(|(block, ..)| block.pc == self.head.0).count() as u32 }

    // Keep the part that another run took as well
    fn trim(&mut self, other: &Path) {
        let same = self.steps.iter().zip(&other.steps)
            .take_while(|(a, b)| a.0.pc == b.0.pc && (a.1, a.2) == (b.1, b.2)).count();
        self.steps.truncate(same);
    }

    // The chain as one block
    pub fn join(&self, b: &mut Builder, word: u8) -> Block {
        b.reset(word);
        for (block, way, next) in &self.steps { append(b, block, *way, *next); }
        b.jump(self.steps.last().unwrap().2, self.head.1);
        b.pack(self.head.0, self.head.1)
    }
}

// How a block that ended after `done` instructions got to `next`, if a chain can do
// the same. A chain stays in one decoder mode.
fn way_out(block: &Block, done: u32, (next, mode): Key) -> Option<Way> {
    let last = block.ops.len() - 1;
    let ends = done == block.insns && match block.ops[last] {
        op if op.code == Code::Jump => op.imm == next,
        op => op.code == Code::JumpTo,
    };
    let mut started = 0;
    let way = if ends {
        Way::End
    } else {
        Way::Taken(block.ops.iter().position(|op| {
            started += (op.code == Code::Insn) as u32;
            started == done && op.code == Code::Branch && op.imm == next
        })?)
    };
    let ran = if let Way::Taken(at) = way { at } else { last };
    let writes_mode = block.ops[..ran].iter().any(|op| match op.code {
        Code::Set => op.imm == MODE as u64,
        Code::Helper => block.helpers[op.imm as usize].writes >> MODE & 1 != 0,
        _ => false,
    });
    (mode == block.mode && !writes_mode).then_some(way)
}

// Find out how the guest got from the start of a block to `next` with `done`
// instructions. The budget allows for one block, but if the guest leaves it early,
// the rest may be enough for others.
pub fn retrace(known: &impl Fn(Key) -> Option<Arc<Block>>, block: &Arc<Block>, done: u32, next: Key, steps: &mut Vec<Step>) -> bool {
    if let Some(way) = way_out(block, done, next) {
        steps.push((block.clone(), way, next.0));
        return true;
    }
    if steps.len() == MAX_DETOUR { return false; }
    let mut started = 0;
    for op in &block.ops {
        started += (op.code == Code::Insn) as u32;
        if started >= done { break; }
        if !matches!(op.code, Code::Branch | Code::Jump) { continue; }
        let target = (op.imm, block.mode);
        let (Some(way), Some(other)) = (way_out(block, started, target), known(target)) else { continue };
        steps.push((block.clone(), way, target.0));
        if retrace(known, &other, done - started, next, steps) { return true; }
        steps.pop();
    }
    false
}

// Repeat the operations of a block up to the point where it goes on at `next`
fn append(b: &mut Builder, block: &Block, way: Way, next: u64) {
    let mut values = Vec::with_capacity(block.ops.len());
    for (at, op) in block.ops.iter().enumerate() {
        let [x, y, z] = op.operands().map(|val| if val == NO_OPERAND { None } else { Some(values[val as usize]) });
        let (a, second, third) = (x.unwrap_or(op.a), y.unwrap_or(op.b), z.unwrap_or(op.c));
        let val = match op.code {
            Code::Insn => {
                b.begin(op.imm);
                0
            }
            Code::Const => b.c(op.imm),
            Code::Get => b.get(op.imm as usize),
            Code::Set => {
                b.set(op.imm as usize, a);
                b.flush();
                0
            }
            Code::Helper => {
                b.helper(block.helpers[op.imm as usize].clone());
                0
            }
            Code::Require => {
                b.require(values[op.a as usize]);
                0
            }
            Code::Branch if way == Way::Taken(at) => {
                // Its other way leaves the chain
                let stays = b.flip(a);
                b.branch(stays, b.pc.wrapping_add(op.c as i32 as u64), next);
                return;
            }
            Code::Jump => return,
            Code::JumpTo => {
                b.follow(a, next);
                0
            }
            code if is_integer(code) => {
                let second = y.unwrap_or(a);
                b.op(code, op.w, a, second, z.unwrap_or(second), op.imm)
            }
            code => b.push(code, op.w, a, second, third, op.imm),
        };
        values.push(val);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::arch::Arch;
    use crate::emu::Emulator;
    use crate::mmu::UninitMode;

    // Instructions from `pc` on. The one at `leaves` branches to `target` if slot 1
    // is not zero, the one at `switches` writes the mode, and the last one jumps.
    fn block(pc: u64, count: u64, leaves: u64, target: u64, switches: Option<u64>) -> Arc<Block> {
        let mut b = Builder::new(64);
        for n in 0..count {
            let at = pc + 4 * n;
            b.begin(at);
            if switches == Some(n) { b.set_c(MODE, 0); }
            if n == leaves {
                let cond = b.get(1);
                b.branch(cond, target, at + 4);
            } else {
                let sum = b.get(2);
                let sum = b.add_c(64, sum, 1);
                b.set(2, sum);
            }
        }
        b.jump(0x9000, 0);
        Arc::new(b.finish(pc, 0))
    }

    #[test]
    fn runs_over_several_blocks_are_found() {
        // The first block leaves after one instruction, and has budget left for the
        // second one, which leads back
        let blocks = [block(0x1000, 12, 0, 0x2000, None), block(0x2000, 9, 5, 0x1000, None)];
        let known = |key: Key| blocks.iter().find(|block| (block.pc, block.mode) == key).cloned();
        let find = |done, next| {
            let mut steps = Vec::new();
            retrace(&known, &blocks[0], done, (next, 0), &mut steps).then(|| steps.iter().map(|step| (step.0.pc, step.2)).collect::<Vec<_>>())
        };
        assert_eq!(find(1, 0x2000), Some(vec![(0x1000, 0x2000)]));
        assert_eq!(find(7, 0x1000), Some(vec![(0x1000, 0x2000), (0x2000, 0x1000)]));
        assert_eq!(find(12, 0x9000), Some(vec![(0x1000, 0x9000)]));
        assert_eq!(find(14, 0x1000), Some(vec![(0x1000, 0x2000), (0x2000, 0x1000), (0x1000, 0x2000), (0x2000, 0x1000)]));
        assert_eq!(find(6, 0x1000), None);
        assert_eq!(find(1, 0x3000), None);
    }

    #[test]
    fn chains_keep_the_mode() {
        for (switches, fits) in [(None, true), (Some(2), false), (Some(8), true)] {
            let block = block(0x1000, 12, 5, 0x2000, switches);
            assert_eq!(way_out(&block, 6, (0x2000, 0)).is_some(), fits, "{switches:?}");
            assert_eq!(way_out(&block, 12, (0x9000, 0)).is_some(), switches.is_none(), "{switches:?}");
            assert!(way_out(&block, 6, (0x2000, 1)).is_none());
        }
    }

    // The joined block does the same as its parts, and hands back at each exit
    #[test]
    fn joined_blocks_match_their_parts() {
        let parts = [block(0x1000, 12, 0, 0x2000, None), block(0x2000, 9, 5, 0x1000, None)];
        let mut path = Path { version: (0, 0), head: (0x1000, 0), steps: Vec::new(), insns: 0 };
        for round in 0..3 {
            let more = path.add(vec![(parts[0].clone(), way_out(&parts[0], 1, (0x2000, 0)).unwrap(), 0x2000)], 1, (0x2000, 0))
                && path.add(vec![(parts[1].clone(), way_out(&parts[1], 6, (0x1000, 0)).unwrap(), 0x1000)], 6, (0x1000, 0));
            assert!(more, "round {round}");
        }
        let joined = path.join(&mut Builder::new(64), 64);
        assert_eq!((joined.pc, joined.insns), (0x1000, 21));
        let run = |blocks: &[&Block], taken: u64| {
            let mut emu = Emulator::new(Arch::Riscv64, 1 << 16, UninitMode::Word);
            emu.regs.set(1, taken);
            for block in blocks { emu.interpret(block, 100).unwrap(); }
            (emu.pc(), emu.instret, emu.regs.get(2))
        };
        let apart: Vec<&Block> = (0..6).map(|n| &*parts[n % 2]).collect();
        assert_eq!(run(&[&joined], 1), run(&apart, 1));
        assert_eq!(run(&[&joined], 1), (0x1000, 21, 15));
        assert_eq!(run(&[&joined], 0), (0x1004, 1, 0));
    }
}
