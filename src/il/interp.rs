// The interpreter for the intermediate language. It defines what each operation
// means, and serves the rare cases that generated code leaves alone: undefined
// bits in registers, records of comparisons, and single steps up to an event.

use crate::coverage::Mode;
use crate::emu::{EmuExit, Emulator};
use crate::il::taint::{compares, undefined, Bits};
use crate::il::{eval, fp, is_integer, mask, trimmed, Block, Code, Helper, Stop, KEEP_MODE};
use crate::mmu::{Undefined, VirtAddr};
use crate::profile::{self, Activity};
use crate::state::{FP, MODE, MXCSR, PC, SLOTS};

// Values of the block that runs, kept between blocks to save allocations
#[derive(Default)]
pub struct Scratch {
    values: Vec<u64>,
    undef: Vec<u64>,
    origins: Vec<usize>,
}

impl Scratch {
    // Make room for the values of `count` operations
    fn fit(&mut self, count: usize) {
        if self.values.len() < count {
            self.values.resize(count, 0);
            self.undef.resize(count, 0);
            self.origins.resize(count, 0);
        }
    }
}

impl Emulator {
    // Run up to `limit` instructions of a block. The program counter then points
    // at the next instruction, or at the one that stopped the guest.
    // Run a block and charge the time to `reason`
    pub fn interpret_as(&mut self, reason: Activity, block: &Block, limit: u64) -> Result<(), EmuExit> {
        let _scope = profile::scope_at(reason, block.pc);
        let start = self.instret;
        let result = self.interpret(block, limit);
        profile::instructions(reason, self.instret - start);
        result
    }

    pub fn interpret(&mut self, block: &Block, limit: u64) -> Result<(), EmuExit> {
        let mut scratch = std::mem::take(&mut self.scratch);
        let result = self.interpret_with(block, 0, limit, &mut scratch);
        self.scratch = scratch;
        result
    }

    // Go on with a block at operation `at`, which starts an instruction, after
    // generated code ran the instructions before it. `values` holds what the
    // operations before `at` computed, wherever a later one reads it. Those
    // values are defined.
    pub fn resume_as(&mut self, reason: Activity, block: &Block, at: usize, values: &[u64], limit: u64) -> Result<(), EmuExit> {
        debug_assert_eq!(block.ops[at].code, Code::Insn);
        let _scope = profile::scope_at(reason, block.pc);
        let start = self.instret;
        let mut scratch = std::mem::take(&mut self.scratch);
        scratch.fit(block.ops.len());
        scratch.values[..at].copy_from_slice(&values[..at]);
        scratch.undef[..at].fill(0);
        let result = self.interpret_with(block, at, limit, &mut scratch);
        self.scratch = scratch;
        profile::instructions(reason, self.instret - start);
        result
    }

    // Run a helper and track undefined bits on its behalf
    pub fn run_helper(&mut self, helper: &Helper) -> Result<(), EmuExit> {
        if helper.exact || !self.taint.any() { return (helper.run)(self, helper.args); }
        let mut origin = None;
        for slot in 0..SLOTS {
            if helper.addresses >> slot & 1 != 0 { self.require(slot)?; }
            if helper.reads >> slot & 1 != 0 && self.taint.get(slot) != 0 { origin.get_or_insert(self.taint.origin(slot)); }
        }
        (helper.run)(self, helper.args)?;
        for slot in (0..SLOTS).filter(|slot| helper.writes >> slot & 1 != 0) {
            // Only data may stay undefined
            let data = slot < 32 || slot >= FP;
            self.taint.set(slot, if data && origin.is_some() { !0 } else { 0 }, origin.unwrap_or(0));
        }
        Ok(())
    }

    // Run a block from operation `first` on
    fn interpret_with(&mut self, block: &Block, first: usize, limit: u64, scratch: &mut Scratch) -> Result<(), EmuExit> {
        let count = block.ops.len();
        scratch.fit(count);
        let Scratch { values, undef, origins } = scratch;
        let (values, undef, origins) = (&mut values[..count], &mut undef[..count], &mut origins[..count]);

        let tracing = self.coverage.mode == Mode::Trace;
        let mut tainted = self.taint.any();
        let mut pc = block.pc;
        let mut done = 0;
        // Give up at the current instruction
        macro_rules! fail {
            ($exit:expr) => {{
                let exit = $exit;
                self.regs.set(PC, pc);
                return Err(exit);
            }};
        }
        macro_rules! require {
            ($val:expr) => {
                if tainted && undef[$val as usize] != 0 {
                    fail!(EmuExit::UninitUse(VirtAddr(origins[$val as usize])));
                }
            };
        }
        // From now on some values carry undefined bits
        macro_rules! start_taint {
            ($at:expr) => {
                if !tainted {
                    undef[..$at].fill(0);
                    tainted = true;
                }
            };
        }

        for (i, op) in block.ops.iter().enumerate().skip(first) {
            let value = |at: u32| values.get(at as usize).copied().unwrap_or(0);
            let (a, b, c) = (value(op.a), value(op.b), value(op.c));
            if is_integer(op.code) {
                values[i] = eval(op, a, b, c);
                if tracing && compares(op.code) { self.coverage.compare(pc, a, b); }
            } else {
                match op.code {
                    Code::Insn => {
                        // Everything before this point took effect
                        if i > first { self.instret += 1; }
                        if done == limit {
                            self.regs.set(PC, op.imm);
                            return Ok(());
                        }
                        done += 1;
                        pc = op.imm;
                        continue;
                    }
                    Code::Get => {
                        values[i] = self.regs.get(op.imm as usize);
                        if tainted {
                            undef[i] = self.taint.get(op.imm as usize);
                            origins[i] = self.taint.origin(op.imm as usize);
                        }
                        continue;
                    }
                    Code::Set => {
                        self.regs.set(op.imm as usize, a);
                        if tainted { self.taint.set(op.imm as usize, undef[op.a as usize], origins[op.a as usize]); }
                        continue;
                    }
                    Code::Load => {
                        require!(op.a);
                        let (addr, size) = (VirtAddr(a as usize), op.w as usize / 8);
                        match self.memory.read_sized(addr, size) {
                            Ok(val) => {
                                values[i] = val;
                                undef[i] = 0;
                            }
                            Err(cause) => match self.memory.read_undefined(addr, size, op.imm as usize, cause) {
                                Ok((val, state)) => {
                                    start_taint!(i);
                                    values[i] = val as u64;
                                    undef[i] = state.bits as u64;
                                    origins[i] = state.origin;
                                }
                                Err(cause) => match self.read_device(a, size) {
                                    Some(Ok(val)) => {
                                        values[i] = val;
                                        undef[i] = 0;
                                    }
                                    Some(Err(exit)) => fail!(exit),
                                    None => fail!(cause.into()),
                                },
                            },
                        }
                        continue;
                    }
                    Code::Store => {
                        require!(op.a);
                        let (addr, size) = (VirtAddr(a as usize), op.w as usize / 8);
                        let bytes = b.to_le_bytes();
                        let state = if tainted { undef[op.b as usize] & mask(op.w) } else { 0 };
                        let result = if state == 0 {
                            self.memory.store_from(addr, &bytes[..size])
                        } else {
                            let undefined = Undefined { bits: state as u128, origin: origins[op.b as usize] };
                            self.memory.write_undefined(addr, &bytes[..size], undefined)
                        };
                        if let Err(cause) = result {
                            if !self.writes_device(a) { fail!(cause.into()); }
                        }
                        continue;
                    }
                    Code::Require => {
                        require!(op.a);
                        continue;
                    }
                    Code::Cover => {
                        if b != 0 { self.coverage.edge(op.imm, a); }
                        continue;
                    }
                    Code::Forget => {
                        let (head, tail) = trimmed(op.imm);
                        let (start, end) = (a.wrapping_add_signed(head), b.wrapping_add_signed(-tail));
                        if a < b && start < end { self.memory.forget(start as usize, end as usize); }
                        continue;
                    }
                    Code::Helper => {
                        let helper = &block.helpers[op.imm as usize];
                        self.regs.set(PC, pc);
                        self.run_helper(helper)?;
                        if self.taint.any() { start_taint!(i); }
                        continue;
                    }
                    Code::Branch | Code::Leave => {
                        require!(op.a);
                        let next = pc.wrapping_add(op.c as i32 as u64);
                        let target = if a != 0 { op.imm } else { next };
                        if op.code == Code::Branch { self.coverage.branch(pc, target); }
                        if a != 0 {
                            if op.code == Code::Leave && op.c as u64 != KEEP_MODE { self.regs.set(MODE, op.c as u64); }
                            self.regs.set(PC, op.imm);
                            self.instret += 1;
                            return Ok(());
                        }
                        continue;
                    }
                    Code::Trap => {
                        require!(op.a);
                        if a != 0 { fail!(self.stopped(Stop::from(op.imm), pc, b)); }
                        continue;
                    }
                    Code::Jump => {
                        self.regs.set(PC, op.imm);
                        if op.c as u64 != KEEP_MODE { self.regs.set(MODE, op.c as u64); }
                        self.instret += 1;
                        return Ok(());
                    }
                    Code::Follow => {
                        require!(op.a);
                        self.jump_source = pc;
                        self.coverage.edge(pc, a);
                        if a == op.imm { continue; }
                        self.regs.set(PC, a);
                        self.instret += 1;
                        return Ok(());
                    }
                    Code::JumpTo => {
                        require!(op.a);
                        self.jump_source = pc;
                        self.coverage.edge(pc, a);
                        self.regs.set(PC, a);
                        self.instret += 1;
                        return Ok(());
                    }
                    Code::Exit => fail!(self.stopped(Stop::from(op.imm), pc, b)),
                    _ => {
                        let mut mxcsr = self.regs.get(MXCSR);
                        values[i] = fp::with_env(&mut mxcsr, || fp::eval(op, a, b, c));
                        self.regs.set(MXCSR, mxcsr);
                    }
                }
            }
            if tainted {
                // The undefined bits of an unused operand do not matter
                let bits = |at: u32| match undef.get(at as usize) {
                    Some(&undef) => Bits { val: values[at as usize], undef },
                    None => Bits { val: 0, undef: 0 },
                };
                let [a, b, c] = [op.a, op.b, op.c].map(bits);
                let state = if op.code == Code::Const || a.undef | b.undef | c.undef == 0 { 0 } else { undefined(op, a, b, c) };
                undef[i] = state;
                if state != 0 {
                    let source = [op.a, op.b, op.c].into_iter().find(|&at| undef[at as usize] != 0).unwrap();
                    origins[i] = origins[source as usize];
                }
            }
        }
        unreachable!("A block ends with a jump")
    }
}

#[cfg(test)]
mod tests {
    use crate::arch::Arch;
    use crate::coverage::{edge_index, value_site, Mode, HASHED};
    use crate::emu::Emulator;
    use crate::il::{Block, Builder, Code, Equality, Val};
    use crate::lift::{cpsr, eflags, nzcv};
    use crate::mmu::UninitMode;
    use crate::state::{CC_A, CC_B, CC_C, CC_OP};

    // A block that branches on what `test` makes of the registers
    fn block(profile: bool, test: impl Fn(&mut Builder) -> (Val, Option<Equality>)) -> Block {
        let mut b = Builder::new(64);
        b.value_profile = profile;
        b.begin(0x1000);
        let (cond, equality) = test(&mut b);
        b.branch_on(cond, 0x2000, 0x1004, equality);
        b.begin(0x1004);
        b.jump(0x1008, 0);
        b.finish(0x1000, 0)
    }

    fn run(block: &Block, slots: &[(usize, u64)], uninit: UninitMode) -> Emulator {
        let mut emu = Emulator::new(Arch::Riscv64, 1 << 16, uninit);
        emu.coverage.mode = Mode::Edges;
        for &(slot, val) in slots { emu.regs.set(slot, val); }
        if uninit != UninitMode::Off { emu.taint.set(10, 0xFF00, 0x1234); }
        emu.interpret(block, u64::MAX).unwrap();
        emu
    }

    // The hashed edges of a run, which only the value profile adds here
    fn hashed(emu: &Emulator) -> Vec<usize> {
        emu.coverage.edges().map(|(index, _)| index).filter(|&index| index < HASHED).collect()
    }

    fn covers(block: &Block) -> usize { block.ops.iter().filter(|op| op.code == Code::Cover).count() }

    // Registers 10 and 11 are equal in their low 32 bits
    fn equal(b: &mut Builder) -> (Val, Option<Equality>) {
        let (x, y) = (b.get(10), b.get(11));
        (b.alu(Code::Eq, 32, x, y), Some(Equality { w: 32, x, y, gate: None }))
    }

    #[test]
    fn branches_on_equality_count_the_bytes_in_common() {
        let site = value_site(0x1000);
        let magic = 0x1122_3344u64;
        let (on, off) = (block(true, equal), block(false, equal));
        assert_eq!((covers(&on), covers(&off)), (1, 0));
        // Without the profile, the block is the one of a plain branch
        let plain = block(false, |b| (equal(b).0, None));
        assert_eq!(off.ops, plain.ops);
        let mut found = Vec::new();
        for same in 0..=4 {
            // Bytes from the lowest up agree, and the high half plays no part
            let x = magic ^ ((0xFFFF_FFFFu64 << (8 * same)) & 0xFFFF_FFFF) ^ 0x5555 << 40;
            let slots = [(10, x), (11, magic)];
            assert_eq!(hashed(&run(&on, &slots, UninitMode::Off)), [edge_index(site, same)], "{same} bytes");
            assert!(hashed(&run(&off, &slots, UninitMode::Off)).is_empty());
            found.push(edge_index(site, same));
        }
        found.dedup();
        assert_eq!(found.len(), 5);
        // Other bytes count as well, and undefined bits need no report
        let slots = [(10, magic ^ 0xFF00_00FF), (11, magic)];
        assert_eq!(hashed(&run(&on, &slots, UninitMode::Word)), [edge_index(site, 2)]);
    }

    #[test]
    fn a_closed_gate_counts_nothing() {
        let site = value_site(0x1000);
        let gated = block(true, |b| {
            let (cond, test) = equal(b);
            (cond, test.map(|test| Equality { gate: Some(b.get(12)), ..test }))
        });
        for (gate, expected) in [(0, vec![]), (1, vec![edge_index(site, 4)]), (1 << 63, vec![edge_index(site, 4)])] {
            assert_eq!(hashed(&run(&gated, &[(12, gate)], UninitMode::Off)), expected, "gate {gate:#x}");
        }
        let closed = block(true, |b| {
            let (cond, test) = equal(b);
            (cond, test.map(|test| Equality { gate: Some(b.c(0)), ..test }))
        });
        assert_eq!(covers(&closed), 0);
    }

    // Flags that one block notes and the next one finds in the slots compare the
    // same values. `note` sets them if `known` and then branches on Z.
    fn from_slots(note: impl Fn(&mut Builder, bool) -> (Val, Option<Equality>)) -> Vec<usize> {
        let known = run(&block(true, |b| note(b, true)), &[], UninitMode::Off);
        let slots = [CC_OP, CC_A, CC_B, CC_C].map(|slot| (slot, known.regs.get(slot)));
        let later = run(&block(true, |b| note(b, false)), &slots, UninitMode::Off);
        assert_eq!(hashed(&known), hashed(&later));
        hashed(&known)
    }

    #[test]
    fn flags_compare_the_same_values_in_every_block() {
        let site = value_site(0x1000);
        // Operands of `w` bits whose low two bytes agree, and the count of a test
        // on them. Bytes above `w` count as equal.
        let (x, y) = (0x8899_AABB_CCDD_3344u64, 0x0102_0304_0506_3344u64);
        let count = |w: u64| edge_index(site, 2 + 8 - w / 8);
        for w in [8u8, 16, 32, 64] {
            let m = crate::il::mask(w);
            let open = |w: u8, index| if w > 8 { vec![index] } else { vec![] };
            let x86 = |kind: u8| move |b: &mut Builder, known: bool| {
                let mut flags = eflags::Flags::new();
                if known {
                    let (p, q) = (b.c(x & m), b.c(y & m));
                    match kind {
                        0 => flags.sub(b, w, p, q),
                        1 => flags.add(b, w, p, q),
                        _ => {
                            let diff = b.alu(Code::Xor, w, p, q);
                            flags.logic(b, w, diff);
                        }
                    }
                }
                let test = flags.equality(b);
                (flags.holds(b, 4), Some(test))
            };
            assert_eq!(from_slots(x86(0)), open(w, count(w as u64)), "x86 sub {w}");
            assert_eq!(from_slots(x86(2)), open(w, count(w as u64)), "x86 xor {w}");
            // x + y is zero where y is minus x
            let sum = from_slots(x86(1));
            assert_eq!(sum.len(), open(w, 0).len(), "x86 add {w}");
            if w < 32 { continue; }
            let arm = |kind: u8| move |b: &mut Builder, known: bool| {
                let mut flags = nzcv::Flags::new();
                if known {
                    let (p, q) = (b.c(x & m), b.c(y & m));
                    match kind {
                        0 => flags.sub(b, w, p, q),
                        _ => {
                            let diff = b.alu(Code::Xor, w, p, q);
                            flags.logic(b, w, diff);
                        }
                    }
                }
                let test = flags.equality(b);
                (flags.holds(b, 0), Some(test))
            };
            assert_eq!(from_slots(arm(0)), [count(w as u64)], "arm sub {w}");
            assert_eq!(from_slots(arm(1)), [count(w as u64)], "arm logic {w}");
        }
        // 32-bit ARM: a later result replaces Z
        for own in [false, true] {
            let found = from_slots(|b, known| {
                let mut flags = cpsr::Flags::new();
                if known {
                    let (p, q) = (b.c(x & 0xFFFF_FFFF), b.c(y & 0xFFFF_FFFF));
                    flags.sub(b, p, q);
                    if own {
                        let low = b.c(0x0000_FF00);
                        flags.logic(b, low, None);
                    }
                }
                let test = flags.equality(b);
                (flags.holds(b, 0), Some(test))
            });
            assert_eq!(found, [if own { edge_index(site, 7) } else { count(32) }], "own result {own}");
        }
        // Flags set from an image have no operands
        let raw = from_slots(|b, known| {
            let mut flags = nzcv::Flags::new();
            if known {
                let raw = b.c(0x4000_0000);
                flags.set_raw(b, raw);
            }
            let test = flags.equality(b);
            (flags.holds(b, 0), Some(test))
        });
        assert!(raw.is_empty());
    }
}
