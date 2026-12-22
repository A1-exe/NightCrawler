// What the code generators need to know about a block before they start.
//
// The builder already folds constants and forwards register values. This pass
// finds the rest: results that nobody uses, writes to guest registers that only
// a fault could ever see, comparisons that merge with their branch, and the
// distance to the next use of every value, which guides register allocation.

use crate::il::taint::compares;
use crate::il::{Code, Op, Val, NO_OPERAND};
use crate::state::{FP, SLOTS};

pub const NEVER: u32 = u32::MAX;

// Flags marking accesses that prove a later unchecked access in the same block
pub const PROVES_READ: u8 = 1;
pub const PROVES_WRITE: u8 = 2;

#[derive(Clone, Copy)]
struct Proof {
    base: Val,
    offset: u64,
    size: u8,
    bits: u8,
    read: bool,
    write: bool,
    op: u32,
}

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
    // Nothing needs the result, but a trace logs the operands of the comparison
    Logged,
}

#[derive(Default)]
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
    // Upper bound on the number of low bits that may be set in each value
    pub widths: Vec<u8>,
    // Whether each Load or Store needs a bounds and permission check
    pub checked: Vec<bool>,
    // Flags (PROVES_READ / PROVES_WRITE) for accesses that dominate unchecked ones
    pub proves: Vec<u8>,
    // Scratch buffers reused across blocks
    exits: Vec<u32>,
    held: Vec<(u32, Val)>,
    users: Vec<u32>,
    user: Vec<u32>,
    for_numbers: Vec<bool>,
    proofs: Vec<Proof>,
}

// Decompose an address into `(base, constant offset, sum width)` by looking
// through constant `Add`/`Sub` operations that cannot wrap differently from
// the guest's pointer arithmetic.
pub fn address_key(ops: &[Op], widths: &[u8], mut val: Val, word: u8) -> (Val, u64, u8) {
    let mut offset = 0u64;
    if word == 64 {
        loop {
            let op = &ops[val as usize];
            match op.code {
                Code::Const => return (NO_OPERAND, offset.wrapping_add(op.imm), 64),
                Code::Add if op.w == 64 && ops[op.b as usize].code == Code::Const => {
                    offset = offset.wrapping_add(ops[op.b as usize].imm);
                    val = op.a;
                }
                Code::Sub if op.w == 64 && ops[op.b as usize].code == Code::Const => {
                    offset = offset.wrapping_sub(ops[op.b as usize].imm);
                    val = op.a;
                }
                _ => return (val, offset, 64),
            }
        }
    }
    loop {
        let op = &ops[val as usize];
        match op.code {
            Code::Const => return (NO_OPERAND, (offset as u32).wrapping_add(op.imm as u32) as u64, 32),
            // Unwrap 32-bit sums only when the base already fits in 32 bits, so
            // `base` and `Add(32, base, c)` agree modulo 2^32.
            Code::Add if op.w == 32 && ops[op.b as usize].code == Code::Const && widths[op.a as usize] <= 32 => {
                offset = (offset as u32).wrapping_add(ops[op.b as usize].imm as u32) as u64;
                val = op.a;
            }
            Code::Sub if op.w == 32 && ops[op.b as usize].code == Code::Const && widths[op.a as usize] <= 32 => {
                offset = (offset as u32).wrapping_sub(ops[op.b as usize].imm as u32) as u64;
                val = op.a;
            }
            _ => return (val, offset, if widths[val as usize] <= 32 { 32 } else { 64 }),
        }
    }
}

impl Analysis {
    pub fn new(ops: &[Op]) -> Self {
        let mut info = Self::default();
        info.analyze(ops, 64, true, false);
        info
    }

    // `word` is the width of the guest's registers. With `share`, a check may
    // serve later accesses; vector code checks each one, so it passes false.
    // With `trace`, every comparison that `compares` accepts keeps its operands
    // for the log, even when nothing uses its result. A trace may also hand the
    // rest of the block to the interpreter at the start of any instruction (see
    // `Gen::resume` in jit/scalar.rs). So that the interpreter finds every value
    // that it reads there, nothing merges across instructions, and each place
    // where the interpreter may stop counts as an exit.
    pub fn analyze(&mut self, ops: &[Op], word: u8, share: bool, trace: bool) {
        let count = ops.len();
        self.plan.clear();
        self.plan.resize(count, Plan::Emit);
        self.waits.clear();
        self.waits.resize(count, false);
        self.expiries.clear();

        // Compute value bit-widths in one forward pass
        self.widths.clear();
        self.widths.reserve(count);
        for op in ops {
            let w = match op.code {
                Code::Const => 64 - op.imm.leading_zeros() as u8,
                Code::Get => if op.imm < 32 { word } else { 64 },
                Code::Sext => op.imm as u8,
                Code::Eq | Code::Ne | Code::LtU | Code::LeU | Code::LtS | Code::LeS => 1,
                Code::FEq | Code::FLt | Code::FLe | Code::FUnordered => 1,
                Code::And => self.widths[op.a as usize].min(self.widths[op.b as usize]),
                Code::Or | Code::Xor => self.widths[op.a as usize].max(self.widths[op.b as usize]),
                Code::Select => self.widths[op.b as usize].max(self.widths[op.c as usize]),
                Code::Clz | Code::Ctz | Code::Popcnt => 7,
                Code::PMask => 64 / op.w,
                Code::FConvert => 96 - op.w,
                Code::FFromInt | Code::FToInt => op.imm as u8,
                Code::Call => 64,
                code if code.is_packed() => 64,
                _ => op.w,
            };
            self.widths.push(w);
        }

        // Track accesses whose bounds and permissions an earlier access in the
        // same block already proved. Because a passing flat-window access at
        // `v1` of `s1` bytes guarantees `v1 + s1 <= window <= 2^bits`, any
        // `delta + s2 <= s1` cannot wrap modulo 2^bits.
        self.checked.clear();
        self.checked.resize(count, true);
        self.proves.clear();
        self.proves.resize(count, 0);
        self.proofs.clear();
        for (i, op) in ops.iter().enumerate() {
            match op.code {
                Code::Load | Code::Store if share => {
                    let size = op.w / 8;
                    let (base, offset, bits) = address_key(ops, &self.widths, op.a, word);
                    let covers = |p: &Proof| {
                        if p.base != base || p.bits != bits || size > p.size { return false; }
                        let delta = if bits == 32 {
                            (offset as u32).wrapping_sub(p.offset as u32) as u64
                        } else {
                            offset.wrapping_sub(p.offset)
                        };
                        delta <= p.size as u64 && delta + size as u64 <= p.size as u64
                    };
                    if op.code == Code::Load {
                        if let Some(p) = self.proofs.iter().find(|p| p.read && covers(p)) {
                            self.checked[i] = false;
                            self.proves[p.op as usize] |= PROVES_READ;
                        } else if op.imm == 0 {
                            self.proofs.push(Proof { base, offset, size, bits, read: true, write: false, op: i as u32 });
                        }
                    } else {
                        if let Some(p) = self.proofs.iter().find(|p| p.write && covers(p)) {
                            self.checked[i] = false;
                            self.proves[p.op as usize] |= PROVES_WRITE;
                        } else {
                            // A store proves writable and noted-for-reset for later
                            // stores, but proves nothing about reads because
                            // `slow_store` may return on write-only memory without
                            // setting `PermBit::Read`.
                            self.proofs.push(Proof { base, offset, size, bits, read: false, write: true, op: i as u32 });
                        }
                    }
                }
                Code::Helper | Code::Forget | Code::Call => self.proofs.clear(),
                _ => {}
            }
        }

        // Last operation before each position that may leave the block
        self.exits.clear();
        self.exits.reserve(count);
        let mut last = NEVER;
        for (i, op) in ops.iter().enumerate() {
            self.exits.push(last);
            let may_exit = match op.code {
                Code::Load | Code::Store => self.checked[i] || trace,
                Code::Insn | Code::Require | Code::JumpTo | Code::Exit => trace,
                code => code.may_exit(),
            };
            if may_exit { last = i as u32; }
        }

        // Values that an exit still needs, by position
        self.held.clear();
        self.users.clear();
        self.users.resize(count, 0);
        self.user.clear();
        self.user.resize(count, NEVER);
        let mut later = [NEVER; SLOTS];
        for i in (0..count).rev() {
            let op = &ops[i];
            match op.code {
                Code::Helper => later = [NEVER; SLOTS],
                Code::Set => {
                    let slot = op.imm as usize;
                    let next = std::mem::replace(&mut later[slot], i as u32);
                    if next != NEVER {
                        let exit = self.exits[next as usize];
                        if exit == NEVER || exit < i as u32 {
                            self.plan[i] = Plan::Skip;
                            continue;
                        }
                        self.waits[i] = true;
                        self.held.push((exit, op.a));
                        self.expiries.push((exit, slot as u8));
                    }
                }
                code if trace && compares(code) && self.users[i] == 0 && !op.is_needed() => self.plan[i] = Plan::Logged,
                _ if !op.is_needed() && self.users[i] == 0 => {
                    self.plan[i] = Plan::Skip;
                    continue;
                }
                _ => {}
            }
            for val in op.operands().into_iter().filter(|&v| v != NO_OPERAND) {
                self.users[val as usize] += 1;
                self.user[val as usize] = i as u32;
            }
        }
        // A held value must survive in its own right
        for &(_, val) in &self.held { self.users[val as usize] += 1; }

        self.extend.clear();
        self.extend.resize(count, 0);
        for i in 0..count {
            if self.users[i] != 1 || self.plan[i] != Plan::Emit { continue; }
            let (op, at) = (&ops[i], self.user[i]);
            if trace && ops[i + 1..at as usize].iter().any(|op| op.code == Code::Insn) { continue; }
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
                    if fits { self.plan[i] = Plan::Fused; }
                }
                Code::Add if op.w >= 32 && matches!(by.code, Code::Load | Code::Store) && by.a == val => self.plan[i] = Plan::Fused,
                Code::Load if by.code == Code::Sext && by.w == op.w => {
                    self.extend[i] = by.imm as u8;
                    self.plan[at as usize] = Plan::Alias;
                }
                _ => {}
            }
        }

        self.held.sort_unstable();
        self.first_use.clear();
        self.first_use.resize(count, NEVER);
        self.uses.clear();
        self.ranges.clear();
        self.ranges.resize(count + 1, 0);
        self.for_vectors.clear();
        self.for_vectors.resize(count, false);
        self.for_numbers.clear();
        self.for_numbers.resize(count, false);
        for i in (0..count).rev() {
            let start = self.uses.len();
            let uses = &mut self.uses;
            let first_use = &mut self.first_use;
            let mut add = |val: Val| {
                if !uses[start..].iter().any(|&(other, _)| other == val) { uses.push((val, first_use[val as usize])); }
            };
            while self.held.last().is_some_and(|&(at, _)| at == i as u32) { add(self.held.pop().unwrap().1); }
            let op = &ops[i];
            if matches!(self.plan[i], Plan::Emit | Plan::Alias | Plan::Logged) {
                let vector = op.code.is_vector() || op.code == Code::Set && op.imm as usize >= FP;
                for val in op.operands().into_iter().filter(|&v| v != NO_OPERAND) {
                    if self.plan[val as usize] == Plan::Fused {
                        for inner in ops[val as usize].operands().into_iter().filter(|&v| v != NO_OPERAND) {
                            add(inner);
                            if ops[val as usize].code.is_vector() { self.for_vectors[inner as usize] = true } else { self.for_numbers[inner as usize] = true }
                        }
                    } else {
                        add(val);
                        if vector { self.for_vectors[val as usize] = true } else { self.for_numbers[val as usize] = true }
                    }
                }
            }
            for &(val, _) in &self.uses[start..] { self.first_use[val as usize] = i as u32; }
            self.ranges[i] = self.uses.len() as u32;
        }
        // `uses` came out back to front: operation i owns ranges[i + 1]..ranges[i]
        for (vector, number) in self.for_vectors.iter_mut().zip(&self.for_numbers) { *vector &= !number; }
        self.expiries.sort_unstable();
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

    #[test]
    fn narrow_ops_strip_redundant_extensions_and_masks() {
        let mut b = Builder::new(64);
        b.begin(0);
        let (x, y) = (b.get(1), b.get(2));
        // Chained Zext, Sext and And that preserve the low 16 bits
        let zx = b.zext(32, x);
        let sx = b.sext(32, 64, zx);
        let masked = b.and_c(sx, 0x1_0000_FFFF);
        let sy = b.sext(16, 64, y);
        let sum = b.add(16, masked, sy);
        assert_eq!((b.ops[sum as usize].a, b.ops[sum as usize].b), (x, y));

        let diff = b.sub(16, masked, sy);
        assert_eq!((b.ops[diff as usize].a, b.ops[diff as usize].b), (x, y));

        let prod = b.alu(Code::Mul, 16, masked, sy);
        assert_eq!((b.ops[prod as usize].a, b.ops[prod as usize].b), (x, y));

        // Shl strips `a` only, never `b`
        let shl = b.alu(Code::Shl, 16, masked, sy);
        assert_eq!((b.ops[shl as usize].a, b.ops[shl as usize].b), (x, sy));

        // Zext and Sext strip chains too
        let z16 = b.zext(16, masked);
        assert_eq!((b.ops[z16 as usize].code, b.ops[z16 as usize].a), (Code::Zext, x));
        let s16 = b.sext(16, 64, masked);
        assert_eq!((b.ops[s16 as usize].code, b.ops[s16 as usize].a), (Code::Sext, x));

        // Narrower extensions and partial masks stay intact
        let narrow = b.zext(8, x);
        let partial = b.and_c(y, 0xFFFE);
        let kept = b.add(16, narrow, partial);
        assert_eq!((b.ops[kept as usize].a, b.ops[kept as usize].b), (narrow, partial));

        // Shifting by zero still clears upper bits after stripping
        let shl0 = b.shl(16, sx, 0);
        assert_eq!((b.ops[shl0 as usize].code, b.ops[shl0 as usize].w, b.ops[shl0 as usize].a), (Code::Zext, 16, x));
    }
}
