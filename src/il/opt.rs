// What the code generators need to know about a block before they start.
//
// The builder already folds constants and forwards register values. This pass
// finds the rest: results that nobody uses, writes to guest registers that only
// a fault could ever see, comparisons that merge with their branch, and the
// distance to the next use of every value, which guides register allocation.

use crate::il::{Code, Op, Val, NO_OPERAND};
use crate::state::{FP, SLOTS};

pub const NEVER: u32 = u32::MAX;

// What to generate for an operation
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Plan {
    Emit,
    // Nothing needs the result
    Skip,
    // The only user computes this itself
    Fused,
    // The result equals that of the operand, a load that extends on its own
    Alias,
}

pub struct Analysis {
    pub plan: Vec<Plan>,
    // Values that each operation reads, with the position of their next use
    uses: Vec<(Val, u32)>,
    ranges: Vec<u32>,
    // First use of each result
    pub first_use: Vec<u32>,
    // Width to which a load should extend the sign of its result, or 0
    pub extend: Vec<u8>,
    // Writes that wait: a later write replaces them, and only an exit before
    // that one needs them
    pub waits: Vec<bool>,
    // Slots whose waiting value nobody needs after an operation
    expiries: Vec<(u32, u8)>,
    // Whether the floating-point or packed unit wants a result
    pub for_vectors: Vec<bool>,
}

impl Analysis {
    pub fn new(ops: &[Op]) -> Self {
        let count = ops.len();
        let mut plan = vec![Plan::Emit; count];
        let mut waits = vec![false; count];
        let mut expiries = Vec::new();

        // Last operation before each position that may leave the block
        let mut exits = Vec::with_capacity(count);
        let mut last = NEVER;
        for (i, op) in ops.iter().enumerate() {
            exits.push(last);
            if op.code.may_exit() { last = i as u32; }
        }

        // Values that an exit still needs, by position
        let mut held: Vec<(u32, Val)> = Vec::new();
        let mut users = vec![0u32; count];
        let mut user = vec![NEVER; count];
        let mut later = [NEVER; SLOTS];
        for i in (0..count).rev() {
            let op = &ops[i];
            match op.code {
                Code::Helper => later = [NEVER; SLOTS],
                Code::Set => {
                    let slot = op.imm as usize;
                    let next = std::mem::replace(&mut later[slot], i as u32);
                    if next != NEVER {
                        let exit = exits[next as usize];
                        if exit == NEVER || exit < i as u32 {
                            plan[i] = Plan::Skip;
                            continue;
                        }
                        waits[i] = true;
                        held.push((exit, op.a));
                        expiries.push((exit, slot as u8));
                    }
                }
                _ if !op.is_needed() && users[i] == 0 => {
                    plan[i] = Plan::Skip;
                    continue;
                }
                _ => {}
            }
            for val in op.operands().into_iter().filter(|&v| v != NO_OPERAND) {
                users[val as usize] += 1;
                user[val as usize] = i as u32;
            }
        }
        // A held value must survive in its own right
        for &(_, val) in &held { users[val as usize] += 1; }

        let mut extend = vec![0; count];
        for i in 0..count {
            if users[i] != 1 || plan[i] != Plan::Emit { continue; }
            let (op, at) = (&ops[i], user[i]);
            let by = &ops[at as usize];
            let val = i as Val;
            match op.code {
                code if code.is_comparison() => {
                    let fits = match by.code {
                        Code::Branch | Code::Leave => true,
                        Code::Trap => by.b != val,
                        Code::Select => by.a == val && by.b != val && by.c != val,
                        _ => false,
                    };
                    if fits { plan[i] = Plan::Fused; }
                }
                Code::Add if op.w >= 32 && matches!(by.code, Code::Load | Code::Store) && by.a == val => plan[i] = Plan::Fused,
                Code::Load if by.code == Code::Sext && by.w == op.w => {
                    extend[i] = by.imm as u8;
                    plan[at as usize] = Plan::Alias;
                }
                _ => {}
            }
        }

        held.sort_unstable();
        let mut next = vec![NEVER; count];
        let mut uses = Vec::with_capacity(count * 2);
        let mut ranges = vec![0; count + 1];
        let mut for_vectors = vec![false; count];
        let mut for_numbers = vec![false; count];
        for i in (0..count).rev() {
            let start = uses.len();
            let mut add = |val: Val| {
                if !uses[start..].iter().any(|&(other, _)| other == val) { uses.push((val, next[val as usize])); }
            };
            while held.last().is_some_and(|&(at, _)| at == i as u32) { add(held.pop().unwrap().1); }
            let op = &ops[i];
            if matches!(plan[i], Plan::Emit | Plan::Alias) {
                let vector = op.code.is_vector() || op.code == Code::Set && op.imm as usize >= FP;
                for val in op.operands().into_iter().filter(|&v| v != NO_OPERAND) {
                    if plan[val as usize] == Plan::Fused {
                        for inner in ops[val as usize].operands().into_iter().filter(|&v| v != NO_OPERAND) {
                            add(inner);
                            if ops[val as usize].code.is_vector() { for_vectors[inner as usize] = true } else { for_numbers[inner as usize] = true }
                        }
                    } else {
                        add(val);
                        if vector { for_vectors[val as usize] = true } else { for_numbers[val as usize] = true }
                    }
                }
            }
            for &(val, _) in &uses[start..] { next[val as usize] = i as u32; }
            ranges[i] = uses.len() as u32;
        }
        // `uses` came out back to front: operation i owns ranges[i + 1]..ranges[i]
        for (vector, number) in for_vectors.iter_mut().zip(&for_numbers) { *vector &= !number; }
        expiries.sort_unstable();
        Self { plan, uses, ranges, first_use: next, extend, waits, expiries, for_vectors }
    }

    // Values that operation `i` reads, and where each one finds its next reader
    pub fn uses(&self, i: usize) -> &[(Val, u32)] {
        &self.uses[self.ranges[i + 1] as usize..self.ranges[i] as usize]
    }

    // Slots whose waiting values expire with operation `i`
    pub fn expiries(&self, i: usize) -> impl Iterator<Item = u8> + '_ {
        let start = self.expiries.partition_point(|&(at, _)| at < i as u32);
        self.expiries[start..].iter().take_while(move |&&(at, _)| at == i as u32).map(|&(_, slot)| slot)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::il::{Builder, Stop};

    #[test]
    fn replaced_writes_wait_for_an_exit() {
        let mut b = Builder::new(64);
        b.begin(0);
        let (x, y) = (b.get(1), b.get(2));
        let sum = b.add(64, x, y);
        b.set(3, sum);
        b.begin(4);
        let loaded = b.load(64, x);
        b.set(3, loaded);
        b.begin(8);
        b.set(3, y);
        b.begin(12);
        b.stop(Stop::Syscall, 0);
        let block = b.finish(0, 0);
        let info = Analysis::new(&block.ops);
        let sets: Vec<usize> = (0..block.ops.len()).filter(|&i| block.ops[i].code == Code::Set).collect();
        // The load may fault and show the sum. Nothing can see the loaded value.
        assert_eq!(sets.iter().map(|&i| (info.plan[i], info.waits[i])).collect::<Vec<_>>(),
            [(Plan::Emit, true), (Plan::Skip, false), (Plan::Emit, false)]);
        assert_eq!(info.expiries(loaded as usize).collect::<Vec<_>>(), [3]);
        assert!(info.uses(loaded as usize).contains(&(sum, NEVER)));
        assert_eq!(info.first_use[loaded as usize], NEVER);
    }

    #[test]
    fn a_repeated_instruction_reads_values_that_still_wait() {
        let mut b = Builder::new(64);
        b.begin(0);
        let x = b.get(1);
        let sum = b.add(64, x, x);
        b.set(2, sum);
        b.begin(4);
        b.load(64, x);
        b.cancel();
        assert_eq!((b.get(1), b.get(2)), (x, sum));
    }

    // A frame of 48 bytes whose top three words receive saved registers, and
    // whose lowest word a store fills after a load
    #[test]
    fn a_new_frame_keeps_the_words_that_the_block_overwrites_first() {
        let mut b = Builder::new(64);
        b.begin(0);
        let old = b.get(2);
        let new = b.add_c(64, old, (-48i64) as u64);
        b.push(Code::Forget, 64, new, old, 0, 0);
        b.set(2, new);
        for (at, offset) in [(4, 40), (8, 32), (12, 24)] {
            b.begin(at);
            let sp = b.get(2);
            let addr = b.add_c(64, sp, offset);
            let val = b.get(8 + offset as usize / 8);
            b.store(64, addr, val);
        }
        b.begin(16);
        let sp = b.get(2);
        let loaded = b.load(64, sp);
        b.set(10, loaded);
        b.begin(20);
        let val = b.get(1);
        b.store(64, sp, val);
        b.jump(24, 0);
        let block = b.finish(0, 0);
        let forget = block.ops.iter().find(|op| op.code == Code::Forget).unwrap();
        assert_eq!((forget.imm & 0xFFFF_FFFF, forget.imm >> 32), (0, 24));
    }

    #[test]
    fn comparisons_merge_with_their_branch() {
        let mut b = Builder::new(64);
        b.begin(0);
        let (x, y) = (b.get(1), b.get(2));
        let less = b.alu(Code::LtS, 64, x, y);
        b.branch(less, 0x100, 4);
        b.begin(4);
        let again = b.alu(Code::LtU, 64, x, y);
        b.set(4, again);
        b.jump(8, 0);
        let block = b.finish(0, 0);
        let info = Analysis::new(&block.ops);
        assert_eq!((info.plan[less as usize], info.plan[again as usize]), (Plan::Fused, Plan::Emit));
        let branch = block.ops.iter().position(|op| op.code == Code::Branch).unwrap();
        assert_eq!(info.uses(branch), [(x, again), (y, again)]);
    }
}
