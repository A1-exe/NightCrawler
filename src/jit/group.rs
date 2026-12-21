// Runs four lanes from one snapshot and steers them back together.
//
// Each lane's scheduling key is (stack pointer, program counter) compared as
// unsigned integers. The lane with the lowest key runs in shared scalar code
// until it reaches or passes the highest key of the other unfinished lanes,
// then the scheduler picks again.

use std::collections::HashSet;

use crate::coverage::{Coverage, Mode};
use crate::emu::{Blocks, EmuExit, EngineKind, Emulator};
use crate::jit::runtime::{WAIT_PC, WAIT_SP};
use crate::jit::vector::{Turn, VectorEngine};
use crate::jit::Engine;
use crate::profile::{self, Activity};
use crate::state::MODE;

pub const LANES: usize = 4;

pub struct Group {
    pub lanes: Vec<Emulator>,
    engine: Option<Box<Engine>>,
    vector: Box<VectorEngine>,
    blocks: Blocks,
    joins: Option<HashSet<u64>>,
}

impl Group {
    pub fn new(base: &Emulator) -> Self {
        let mut lanes = base.fork_lanes(LANES);
        for lane in &mut lanes {
            lane.engine = EngineKind::Vector;
            lane.joins = None;
        }
        let engine = Some(Box::new(Engine::new(&lanes[0])));
        let vector = Box::new(VectorEngine::new(&lanes[0]));
        Self { lanes, engine, vector, blocks: Blocks::default(), joins: Some(HashSet::new()) }
    }

    #[cfg(test)]
    pub fn set_stress(&mut self, stress: bool) {
        self.vector.opts.stress = stress;
    }

    pub fn collect_coverage(&mut self) {
        let [a, b, c, d] = &mut self.lanes[..] else { unreachable!() };
        Coverage::collect_group(&mut [&mut a.coverage, &mut b.coverage, &mut c.coverage, &mut d.coverage]);
    }

    pub fn reset(&mut self, base: &Emulator) {
        for lane in &mut self.lanes { lane.reset(base); }
        let _scope = profile::scope(Activity::Reset);
        let [a, b, c, d] = &mut self.lanes[..] else { unreachable!() };
        Coverage::clear_group(&mut [&mut a.coverage, &mut b.coverage, &mut c.coverage, &mut d.coverage]);
    }

    // Run all lanes until each one is finished. `settle` handles an exit of a
    // lane, such as a system call, and returns None if the lane can go on.
    pub fn run(&mut self, mut settle: impl FnMut(usize, &mut Emulator, EmuExit) -> Option<EmuExit>) -> [EmuExit; LANES] {
        let mut exits: [Option<EmuExit>; LANES] = std::array::from_fn(|_| None);
        let mut live = LANES;
        let mut last = LANES - 1;
        let mut try_vector = true;
        while live > 0 {
            let mut keys = [(0u64, 0u64); LANES];
            for i in 0..LANES {
                if exits[i].is_none() {
                    keys[i] = (self.lanes[i].sp(), self.lanes[i].pc());
                }
            }

            if live == LANES && try_vector {
                let (key0, mode0, version0) = (keys[0], self.lanes[0].regs.get(MODE), self.lanes[0].memory.code_version);
                let aligned = (1..LANES).all(|i| {
                    keys[i] == key0
                        && self.lanes[i].regs.get(MODE) == mode0
                        && self.lanes[i].memory.code_version == version0
                });
                if aligned {
                    let want_edges = self.lanes[0].coverage.mode == Mode::Edges;
                    if self.vector.opts.edges != want_edges {
                        #[cfg(test)]
                        let stress = self.vector.opts.stress;
                        self.vector = Box::new(VectorEngine::new(&self.lanes[0]));
                        #[cfg(test)]
                        { self.vector.opts.stress = stress; }
                    }
                    match self.vector.run(&mut self.lanes) {
                        Turn::Stuck => { try_vector = false; }
                        Turn::Split => continue,
                        Turn::Exits(batch) => {
                            for i in 0..LANES {
                                if let Some(exit) = batch[i].clone() {
                                    if let Some(done) = settle(i, &mut self.lanes[i], exit) {
                                        exits[i] = Some(done);
                                        live -= 1;
                                    }
                                }
                            }
                            continue;
                        }
                    }
                }
            }

            let mut chosen = None;
            for step in 1..=LANES {
                let i = (last + step) % LANES;
                if exits[i].is_some() { continue; }
                if chosen.is_none_or(|c| keys[i] < keys[c]) { chosen = Some(i); }
            }
            let lane = chosen.unwrap();
            last = lane;

            let wait = if live == 1 {
                (u64::MAX, u64::MAX)
            } else {
                let mut high = (0u64, 0u64);
                for i in 0..LANES {
                    if i != lane && exits[i].is_none() && keys[i] > high { high = keys[i]; }
                }
                high
            };

            let emu = &mut self.lanes[lane];
            let before_instret = emu.instret;
            let before_key = keys[lane];
            emu.regs.set(WAIT_SP, wait.0);
            emu.regs.set(WAIT_PC, wait.1);
            emu.jit = self.engine.take();
            std::mem::swap(&mut emu.blocks, &mut self.blocks);
            emu.joins = self.joins.take();
            let exit = emu.run();
            self.joins = emu.joins.take();
            std::mem::swap(&mut emu.blocks, &mut self.blocks);
            self.engine = emu.jit.take();

            if exit == EmuExit::Meeting {
                if emu.instret != before_instret || (emu.sp(), emu.pc()) != before_key { try_vector = true; }
                continue;
            }
            if let Some(done) = settle(lane, emu, exit) {
                exits[lane] = Some(done);
                live -= 1;
            } else if emu.instret != before_instret || (emu.sp(), emu.pc()) != before_key {
                try_vector = true;
            }
        }
        exits.map(Option::unwrap)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::arch::Arch;
    use crate::coverage::Mode;
    use crate::mmu::{Perm, PermBit, UninitMode};
    use crate::riscv::Register;
    use crate::state::SLOTS;

    const ECALL: u32 = 0x0000_0073;

    fn addi(rd: u32, rs1: u32, imm: i32) -> u32 {
        (((imm as u32) & 0xfff) << 20) | (rs1 << 15) | (rd << 7) | 0x13
    }

    fn andi(rd: u32, rs1: u32, imm: i32) -> u32 {
        (((imm as u32) & 0xfff) << 20) | (rs1 << 15) | (7 << 12) | (rd << 7) | 0x13
    }

    fn add(rd: u32, rs1: u32, rs2: u32) -> u32 {
        (rs2 << 20) | (rs1 << 15) | (rd << 7) | 0x33
    }

    fn sd(rs2: u32, rs1: u32, imm: i32) -> u32 {
        let u = imm as u32;
        (((u >> 5) & 0x7f) << 25) | (rs2 << 20) | (rs1 << 15) | (3 << 12) | ((u & 0x1f) << 7) | 0x23
    }

    fn ld(rd: u32, rs1: u32, imm: i32) -> u32 {
        (((imm as u32) & 0xfff) << 20) | (rs1 << 15) | (3 << 12) | (rd << 7) | 0x03
    }

    fn branch(funct3: u32, rs1: u32, rs2: u32, off: i32) -> u32 {
        let u = off as u32;
        (((u >> 12) & 1) << 31)
            | (((u >> 5) & 0x3f) << 25)
            | (rs2 << 20)
            | (rs1 << 15)
            | (funct3 << 12)
            | (((u >> 1) & 0xf) << 8)
            | (((u >> 11) & 1) << 7)
            | 0x63
    }

    fn jal(rd: u32, off: i32) -> u32 {
        let u = off as u32;
        (((u >> 20) & 1) << 31)
            | (((u >> 1) & 0x3ff) << 21)
            | (((u >> 11) & 1) << 20)
            | (((u >> 12) & 0xff) << 12)
            | (rd << 7)
            | 0x6f
    }

    // Place a RISC-V program in executable memory, followed by an ECALL
    fn emulator(program: &[u32], uninit: UninitMode) -> Emulator {
        let mut emu = Emulator::new(Arch::Riscv64, 1024 * 1024, uninit);
        let code: Vec<u8> = program.iter().chain(&[ECALL]).flat_map(|i| i.to_le_bytes()).collect();
        let base = emu.memory.reserve(code.len(), 16).unwrap();
        let rx = Perm(PermBit::Read as u8 | PermBit::Execute as u8);
        emu.memory.map(base, code.len(), &code, rx).unwrap();
        emu.set_pc(base.0 as u64);
        emu
    }

    #[test]
    fn diverging_lanes_match_single_runs() {
        let (zero, sp, t0, t1) = (0, 2, 5, 6);
        let (a0, a1, a2, a3) = (10, 11, 12, 13);
        let program = [
            andi(t0, a1, 1),          // 0x00: test low bit of a1
            branch(0, t0, zero, 28),  // 0x04: beq t0, zero, +28 (0x20)
            addi(sp, sp, -16),        // 0x08: odd path opens a stack frame
            addi(t1, a1, 100),        // 0x0c
            sd(t1, sp, 0),            // 0x10
            ld(a3, sp, 0),            // 0x14
            addi(sp, sp, 16),         // 0x18
            jal(zero, 8),             // 0x1c: jump to join (0x24)
            addi(a3, a1, 7),          // 0x20: even path
            addi(t0, zero, 0),        // 0x24: join point; acc = 0
            branch(0, a0, zero, 16),  // 0x28: if a0 == 0, skip loop (0x38)
            add(t0, t0, a3),          // 0x2c: acc += a3
            addi(a0, a0, -1),         // 0x30: a0 -= 1
            branch(1, a0, zero, -8),  // 0x34: bne a0, zero, -8 (0x2c)
            sd(t0, a2, 0),            // 0x38: store acc
            sd(a3, a2, 8),            // 0x3c: store a3
        ];

        let mut base = emulator(&program, UninitMode::Word);
        let stack = base.memory.alloc(256).unwrap().0 as u64 + 256;
        let out = base.memory.alloc(32).unwrap().0 as u64;
        base.set_reg(Register::Sp, stack);
        base.set_reg(Register::A2, out);
        base.engine = EngineKind::Jit;

        let mut group = Group::new(&base);
        let mut single = base.fork();
        for round in [
            [(0u64, 2u64), (5, 3), (12, 4), (1, 9)],
            [(9, 11), (0, 0), (3, 7), (20, 8)],
        ] {
            group.reset(&base);
            for (lane, &(count, val)) in group.lanes.iter_mut().zip(&round) {
                lane.coverage.mode = Mode::Edges;
                lane.set_reg(Register::A0, count);
                lane.set_reg(Register::A1, val);
            }
            let exits = group.run(|_, _, exit| Some(exit));
            group.collect_coverage();

            for (i, &(count, val)) in round.iter().enumerate() {
                single.reset(&base);
                single.coverage.mode = Mode::Edges;
                single.set_reg(Register::A0, count);
                single.set_reg(Register::A1, val);
                let expected_exit = single.run();
                single.coverage.collect();

                let lane = &group.lanes[i];
                assert_eq!(exits[i], expected_exit, "lane {i}");
                assert_eq!(lane.instret, single.instret, "lane {i} instret");
                assert_eq!(lane.regs.save(), single.regs.save(), "lane {i} regs");
                assert_eq!(lane.memory.first_difference(&single.memory), None, "lane {i} memory");
                for slot in 0..SLOTS {
                    assert_eq!(lane.taint.get(slot), single.taint.get(slot), "lane {i} taint slot {slot}");
                }
                assert_eq!(lane.coverage.signature(), single.coverage.signature(), "lane {i} coverage");
            }
        }
    }
}
