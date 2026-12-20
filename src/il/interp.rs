// The interpreter for the intermediate language. It defines what each operation
// means, and serves the rare cases that generated code leaves alone: undefined
// bits in registers, records of comparisons, and single steps up to an event.

use crate::coverage::Mode;
use crate::emu::{EmuExit, Emulator};
use crate::il::taint::{compares, undefined, Bits};
use crate::il::{eval, fp, is_integer, mask, Block, Code, Helper, Stop, KEEP_MODE};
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
        let result = self.interpret_with(block, limit, &mut scratch);
        self.scratch = scratch;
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

    fn interpret_with(&mut self, block: &Block, limit: u64, scratch: &mut Scratch) -> Result<(), EmuExit> {
        let count = block.ops.len();
        if scratch.values.len() < count {
            scratch.values.resize(count, 0);
            scratch.undef.resize(count, 0);
            scratch.origins.resize(count, 0);
        }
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

        for (i, op) in block.ops.iter().enumerate() {
            let value = |at: u32| values.get(at as usize).copied().unwrap_or(0);
            let (a, b, c) = (value(op.a), value(op.b), value(op.c));
            if is_integer(op.code) {
                values[i] = eval(op, a, b, c);
                if tracing && compares(op.code) { self.coverage.compare(pc, a, b); }
            } else {
                match op.code {
                    Code::Insn => {
                        // Everything before this point took effect
                        if i > 0 { self.instret += 1; }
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
                                Err(cause) => fail!(cause.into()),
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
                        if let Err(cause) = result { fail!(cause.into()); }
                        continue;
                    }
                    Code::Require => {
                        require!(op.a);
                        continue;
                    }
                    Code::Forget => {
                        let (start, end) = (a.wrapping_add(op.imm & 0xFFFF_FFFF), b.wrapping_sub(op.imm >> 32));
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
                        if a != 0 { fail!(Emulator::stopped(Stop::from(op.imm), pc, b)); }
                        continue;
                    }
                    Code::Jump => {
                        self.regs.set(PC, op.imm);
                        if op.c as u64 != KEEP_MODE { self.regs.set(MODE, op.c as u64); }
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
                    Code::Exit => fail!(Emulator::stopped(Stop::from(op.imm), pc, b)),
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
