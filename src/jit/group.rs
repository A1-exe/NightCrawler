// Runs four lanes from one snapshot and steers them back together.
//
// Each lane's scheduling key is (stack pointer, program counter) compared as
// unsigned integers. While all four agree, they run in vector code. Otherwise the
// lane with the lowest key runs in shared scalar code until it reaches or passes
// the highest key of the other unfinished lanes, then the scheduler picks again.
//
// If the lanes agree on a block that vector code cannot run, each lane runs that
// block alone, and all of them try vector code again. Each time that brings no
// real progress, the lanes stay alone for longer, so a loop that vector code
// cannot run costs little more than in a single run.

use crate::coverage::{Coverage, Mode};
use crate::differ::{Differ, Event, Site};
use crate::emu::{EmuExit, EngineKind, Emulator};
use crate::jit::runtime::{WAIT_PC, WAIT_SP};
use crate::jit::vector::{general, Turn, VectorEngine};
use crate::jit::Engine;
use crate::il::fp::ALL_FLAGS;
use crate::state::{MODE, MXCSR, PC};

pub const LANES: usize = 4;

// Instructions of one call that make vector code worth another try
const PROGRESS: u64 = 100;
// Instructions that a lane runs alone after the second fruitless try, and how
// often this number doubles
const PAUSE: u64 = 64;
const DOUBLINGS: u32 = 8;

pub struct Group {
    pub lanes: Vec<Emulator>,
    engine: Box<Engine>,
    pub(super) vector: Box<VectorEngine>,
    // Whether the code may lie in memory that the guest writes as well
    finds_code: bool,
    // Register coverage, if the user asked for it
    pub differ: Option<Box<Differ>>,
    // How often `run` picked a lane or vector code
    #[cfg(test)]
    turns: usize,
}

impl Group {
    pub fn new(base: &Emulator) -> Self {
        let mut lanes = base.fork_lanes(LANES);
        for lane in &mut lanes {
            lane.engine = EngineKind::Vector;
            lane.joins = None;
        }
        let engine = Box::new(Engine::for_group(&lanes[0]));
        let vector = Box::new(VectorEngine::new(&lanes[0]));
        let finds_code = base.machine.as_ref().is_some_and(|machine| !machine.open.is_empty());
        let differ = base.register_coverage.map(|limit| Box::new(Differ::new(limit)));
        Self { lanes, engine, vector, finds_code, differ, #[cfg(test)] turns: 0 }
    }

    // The register events of the last run, for each lane whose case counts
    pub fn events(&mut self, counts: [bool; LANES]) -> [Vec<Event>; LANES] {
        self.differ.as_mut().map_or_else(Default::default, |differ| differ.take(counts))
    }

    #[cfg(test)]
    pub fn set_stress(&mut self, stress: bool) {
        self.vector.opts.stress = stress;
    }

    // Count edges, and join blocks to chains as soon as possible
    #[cfg(test)]
    pub fn hurry_chains(&mut self) {
        for lane in &mut self.lanes { lane.coverage.mode = Mode::Edges; }
        // This may replace the engine
        self.prepare();
        self.vector.chains.hurry();
    }

    pub fn coverage(&self) -> [&Coverage; LANES] {
        std::array::from_fn(|lane| &self.lanes[lane].coverage)
    }

    pub fn reset(&mut self, base: &Emulator) {
        Emulator::reset_group(&mut self.lanes, base);
    }

    // Whether all lanes can run the same code
    fn agree(&self, keys: &[(u64, u64); LANES]) -> bool {
        let state = |lane: &Emulator| (lane.regs.get(MODE), lane.memory.code_version, lane.regs.get(MXCSR) & !(ALL_FLAGS as u64));
        let first = state(&self.lanes[0]);
        (1..LANES).all(|i| keys[i] == keys[0] && state(&self.lanes[i]) == first)
    }

    // Get both engines and all lanes ready for a run
    fn prepare(&mut self) {
        for lane in &mut self.lanes { lane.plan_next_event(); }
        if self.lanes[0].coverage.mode == Mode::Trace { return; }
        let edges = self.lanes[0].coverage.mode == Mode::Edges;
        if self.engine.opts.edges != edges { self.engine = Box::new(Engine::for_group(&self.lanes[0])); }
        if self.vector.opts.edges != edges {
            #[cfg(test)]
            let stress = self.vector.opts.stress;
            self.vector = Box::new(VectorEngine::new(&self.lanes[0]));
            #[cfg(test)]
            { self.vector.opts.stress = stress; }
        }
    }

    // Run all lanes until each one is finished. `settle` handles an exit of a
    // lane, such as a system call, and returns None if the lane can go on.
    pub fn run(&mut self, mut settle: impl FnMut(usize, &mut Emulator, EmuExit) -> Option<EmuExit>) -> [EmuExit; LANES] {
        let mut exits: [Option<EmuExit>; LANES] = std::array::from_fn(|_| None);
        let mut live = LANES;
        let mut last = LANES - 1;
        self.prepare();
        let sp = self.lanes[0].arch.abi().stack_pointer;
        let key = |lane: &Emulator| (lane.regs.get(sp), lane.regs.get(PC));
        let mut keys: [_; LANES] = std::array::from_fn(|i| key(&self.lanes[i]));
        // Lanes that still have to run the block that stopped the vector code
        let mut alone = 0..0;
        // Tries in a row without progress
        let mut fruitless = 0;
        // Whether a lane ran alone since the last vector code
        let mut apart = false;
        while live > 0 {
            #[cfg(test)]
            { self.turns += 1; }
            // The lanes share their translations, so what one of them found out about
            // the code must reach the others before they go on
            if self.finds_code { self.lanes.iter_mut().for_each(Emulator::share_code); }
            let mut pause_at = u64::MAX;
            let (lane, wait) = if let Some(lane) = alone.next() {
                if fruitless < 2 {
                    // Any key passes this one, so the lane stops after one block
                    (lane, (0, 0))
                } else {
                    pause_at = self.lanes[lane].instret + (PAUSE << (fruitless - 2).min(DOUBLINGS));
                    (lane, (u64::MAX, u64::MAX))
                }
            } else {
                if live == LANES && self.agree(&keys) {
                    if let (true, Some(differ)) = (apart, &mut self.differ) {
                        // SAFETY: the pointer leads to the registers of these lanes
                        unsafe { differ.look_at(self.lanes[0].regs.base, keys[0].1, Site::Meet, general(&self.vector.opts)); }
                    }
                    apart = false;
                    let before = self.lanes[0].instret;
                    let turn = self.vector.run(&mut self.lanes, self.differ.as_deref_mut());
                    if self.lanes[0].instret - before >= PROGRESS { fruitless = 0; }
                    match turn {
                        Turn::Stuck => {
                            alone = 0..LANES;
                            fruitless += 1;
                        }
                        Turn::Split => {}
                        Turn::Exits(batch) => {
                            for (i, exit) in batch.into_iter().enumerate() {
                                let Some(exit) = exit else { continue };
                                let emu = &mut self.lanes[i];
                                exits[i] = emu.refine(exit).and_then(|exit| settle(i, emu, exit));
                                emu.plan_next_event();
                                live -= exits[i].is_some() as usize;
                            }
                        }
                    }
                    keys = std::array::from_fn(|i| key(&self.lanes[i]));
                    continue;
                }
                // Lanes with equal keys take turns
                let mut order = (1..=LANES).map(|step| (last + step) % LANES).filter(|&i| exits[i].is_none());
                let mut lane = order.next().unwrap();
                let mut wait = None;
                for i in order {
                    let other = if keys[i] < keys[lane] { std::mem::replace(&mut lane, i) } else { i };
                    wait = wait.max(Some(keys[other]));
                }
                (lane, wait.unwrap_or((u64::MAX, u64::MAX)))
            };
            last = lane;
            apart = true;

            let emu = &mut self.lanes[lane];
            emu.regs.set(WAIT_SP, wait.0);
            emu.regs.set(WAIT_PC, wait.1);
            emu.pause_at = pause_at;
            // Traces come from the interpreter, which never meets anyone
            let exit = if emu.coverage.mode == Mode::Trace { emu.run() } else { emu.run_lane(&mut self.engine) };
            if exit != EmuExit::Meeting {
                exits[lane] = settle(lane, emu, exit);
                emu.plan_next_event();
                live -= exits[lane].is_some() as usize;
            }
            keys[lane] = key(emu);
        }
        exits.map(Option::unwrap)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::arch::Arch;
    use crate::coverage::Mode;
    use crate::mmu::{Perm, PermBit, UninitMode, VirtAddr};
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

    fn jalr(rd: u32, rs1: u32, imm: i32) -> u32 {
        (((imm as u32) & 0xfff) << 20) | (rs1 << 15) | (rd << 7) | 0x67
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

    // The lookup table for jumps must not take an entry without code for the block at
    // the first or the last address
    #[test]
    fn jumps_reach_the_ends_of_the_address_space() {
        for target in [0u64, 1, !0, !1, !3] {
            let mut base = Emulator::new(Arch::X86_64, 1024 * 1024, UninitMode::Off);
            let code = [0xFF, 0xE0]; // jmp rax
            let at = base.memory.reserve(code.len(), 16).unwrap();
            base.memory.map(at, code.len(), &code, Perm(PermBit::Read as u8 | PermBit::Execute as u8)).unwrap();
            base.set_pc(at.0 as u64);
            base.regs.set(0, target);
            base.engine = EngineKind::Jit;
            let expected = EmuExit::ExecFault(VirtAddr(target as usize));
            let mut group = Group::new(&base);
            assert_eq!(group.run(|_, _, exit| Some(exit)), std::array::from_fn(|_| expected.clone()), "{target:#x}");
            assert_eq!(base.run(), expected, "{target:#x}");
        }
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

            for (i, &(count, val)) in round.iter().enumerate() {
                single.reset(&base);
                single.coverage.mode = Mode::Edges;
                single.set_reg(Register::A0, count);
                single.set_reg(Register::A1, val);
                let expected_exit = single.run();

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

    // Straight-line blocks whose registers start equal in some lanes. The events must
    // name each value that the interpreter finds at the end of a block, up to the
    // limit, and new extremes after that.
    #[test]
    fn register_coverage_reports_the_values_of_the_interpreter() {
        use crate::differ::Kind;
        use std::collections::BTreeMap;
        let mut rng = nightcrawler::Rng::new_with_seed(0xD1FF);
        let mut draw = |n: usize| (rng.rng() as u64 >> 8) as usize % n;
        // Holds the address of the program
        const BASE: u32 = 29;
        for round in 0..60 {
            let mut program = Vec::new();
            let mut ends = Vec::new();
            for _ in 0..1 + draw(4) {
                let mut written = 0u32;
                for _ in 0..1 + draw(12) {
                    let (rd, a, b) = (5 + draw(12) as u32, 5 + draw(12) as u32, 5 + draw(12) as u32);
                    program.push(match draw(3) {
                        0 => addi(rd, a, 1 + draw(100) as i32),
                        1 => andi(rd, a, 7 + draw(1000) as i32),
                        _ => add(rd, a, b),
                    });
                    written |= 1 << rd;
                }
                // Go on with a new block: at the target of a jump, or of a taken branch
                let next = 4 * (program.len() as i32 + 1);
                program.push(if draw(2) == 0 { jalr(0, BASE, next) } else { branch(1, BASE, 0, 4) });
                ends.push((program.len(), written));
            }
            let limit = if round % 2 == 0 { 256 } else { 4 };
            let mut base = emulator(&program, UninitMode::Off);
            base.engine = EngineKind::Jit;
            base.register_coverage = Some(limit);
            let mut group = Group::new(&base);
            let mut known: BTreeMap<(usize, u32), Vec<u64>> = BTreeMap::new();
            for _ in 0..12 {
                // Each register differs in none, one or all of the lanes
                let inputs: [[u64; 32]; LANES] = {
                    let mut rows = [[0; 32]; LANES];
                    for reg in 5..17 {
                        let (kind, value) = (draw(4), draw(1 << 40) as u64);
                        for (lane, row) in rows.iter_mut().enumerate() {
                            row[reg] = if kind == 0 || kind == 1 && lane == 2 { draw(1 << 40) as u64 } else { value };
                        }
                    }
                    rows
                };
                let start = |emu: &mut Emulator, lane: usize| {
                    for reg in 5..17 { emu.regs.set(reg, inputs[lane][reg]); }
                    emu.regs.set(BASE as usize, emu.pc());
                };
                group.reset(&base);
                for lane in 0..LANES { start(&mut group.lanes[lane], lane); }
                assert_eq!(group.run(|_, _, exit| Some(exit)), std::array::from_fn(|_| EmuExit::Syscall));
                let events = group.events([true; LANES]);

                let mut expected = Vec::new();
                for (block, &(end, written)) in ends.iter().enumerate() {
                    let states: [Vec<u64>; LANES] = std::array::from_fn(|lane| {
                        let mut emu = emulator(&program[..end], UninitMode::Off);
                        emu.engine = EngineKind::Interpreter;
                        start(&mut emu, lane);
                        assert_eq!(emu.run(), EmuExit::Syscall);
                        (0..32).map(|reg| emu.regs.get(reg)).collect()
                    });
                    for reg in (0..32).filter(|reg| written >> reg & 1 != 0) {
                        let row: [u64; LANES] = std::array::from_fn(|lane| states[lane][reg as usize]);
                        if row.iter().all(|&value| value == row[0]) { continue; }
                        let known = known.entry((block, reg)).or_default();
                        if known.len() < limit {
                            for (lane, value) in row.into_iter().enumerate() {
                                if known.len() == limit || known.contains(&value) { continue; }
                                known.push(value);
                                expected.push((lane, reg, Kind::Value, value));
                            }
                            continue;
                        }
                        let (low, high) = (*row.iter().min().unwrap(), *row.iter().max().unwrap());
                        let first = |value| row.iter().position(|&other| other == value).unwrap();
                        if high > *known.iter().max().unwrap() { expected.push((first(high), reg, Kind::High, high)); }
                        if low < *known.iter().min().unwrap() { expected.push((first(low), reg, Kind::Low, low)); }
                        known.extend([low, high]);
                    }
                    if end == program.len() {
                        for (lane, state) in states.iter().enumerate() {
                            for reg in 5..17 { assert_eq!(group.lanes[lane].regs.get(reg), state[reg], "lane {lane} x{reg}"); }
                        }
                    }
                }
                let mut found: Vec<_> = events.iter().enumerate()
                    .flat_map(|(lane, events)| events.iter().map(move |event| (lane, event.slot as u32, event.kind, event.value)))
                    .collect();
                found.sort();
                expected.sort();
                assert_eq!(found, expected, "round {round}");
            }
        }
    }

    // Two calls of one function return the same values. They count for each caller,
    // although `ret` has already taken the return address off the stack.
    #[test]
    fn register_coverage_tells_callers_apart() {
        const RAX: usize = 0;
        const RSP: usize = 4;
        const RDI: usize = 7;
        let code = [
            0xE8, 7, 0, 0, 0, // call f
            0xE8, 2, 0, 0, 0, // call f
            0x0F, 0x05,       // syscall
            0x8D, 0x47, 0x01, // f: lea eax, [rdi + 1]
            0xC3,             // ret
        ];
        let mut base = Emulator::new(Arch::X86_64, 1024 * 1024, UninitMode::Off);
        let at = base.memory.reserve(code.len(), 16).unwrap();
        base.memory.map(at, code.len(), &code, Perm(PermBit::Read as u8 | PermBit::Execute as u8)).unwrap();
        let stack = base.memory.alloc(256).unwrap().0 as u64 + 128;
        base.regs.set(RSP, stack);
        base.set_pc(at.0 as u64);
        base.engine = EngineKind::Jit;
        base.register_coverage = Some(16);
        let mut group = Group::new(&base);
        for round in 0..2 {
            group.reset(&base);
            for (lane, emu) in group.lanes.iter_mut().enumerate() { emu.regs.set(RDI, 10 + lane as u64); }
            assert_eq!(group.run(|_, _, exit| Some(exit)), std::array::from_fn(|_| EmuExit::Syscall));
            for (lane, events) in group.events([true; LANES]).into_iter().enumerate() {
                assert!(events.iter().all(|event| (event.slot as usize, event.value) == (RAX, 11 + lane as u64)));
                assert_eq!(events.len(), if round == 0 { 2 } else { 0 });
            }
        }
    }

    // With the value profile, each lane counts the bytes that the operands of a
    // branch share, mostly in a row of its own. Groups, single lanes and the
    // interpreter must count alike.
    #[test]
    fn value_profile_counts_alike_in_every_engine() {
        use crate::coverage::{edge_index, value_site, HASHED};
        let (zero, t0, t1) = (0, 5, 6);
        let (a0, a1, a2, a3, a4) = (10, 11, 12, 13, 14);
        let program = [
            branch(0, a0, a1, 8),     // 0x00: beq a0, a1, +8 (0x08)
            addi(t0, zero, 1),        // 0x04
            branch(1, a2, a3, 8),     // 0x08: bne a2, a3, +8 (0x10)
            addi(t1, zero, 2),        // 0x0c
            addi(a4, a4, -1),         // 0x10: loop
            branch(1, a4, zero, -4),  // 0x14: bne a4, zero, -4 (0x10)
        ];
        let magic = 0x1122_3344_5566_7788u64;
        // Differences that leave 0, 1, 2 and 3 bytes alike
        let masks = [!0u64, !0xFF, !0xFFFF, 0xFF00_FF00_FFFF_FF00];
        let rounds = [
            [(masks[0], 0, 1000), (masks[1], 5, 3), (masks[2], 0, 256), (masks[3], 1 << 40, 1)],
            [(masks[2], 7, 300); 4],
            [(masks[3], 0xFF, 2), (masks[0], 0, 2), (masks[1], 1, 70_000), (masks[2], 0, 9)],
        ];
        let set = |emu: &mut Emulator, (mask, diff, count): (u64, u64, u64)| {
            emu.coverage.mode = Mode::Edges;
            emu.set_reg(Register::A0, magic ^ mask);
            emu.set_reg(Register::A1, magic);
            emu.set_reg(Register::A2, magic ^ diff);
            emu.set_reg(Register::A3, magic);
            emu.set_reg(Register::A4, count);
        };
        for profile in [true, false] {
            let mut base = emulator(&program, UninitMode::Word);
            base.value_profile = profile;
            base.engine = EngineKind::Jit;
            let start = base.pc();
            let mut group = Group::new(&base);
            let mut single = base.fork();
            let mut alone = base.fork();
            alone.engine = EngineKind::Interpreter;
            for round in rounds {
                group.reset(&base);
                for (lane, &values) in group.lanes.iter_mut().zip(&round) { set(lane, values); }
                let exits = group.run(|_, _, exit| Some(exit));
                for (i, &values) in round.iter().enumerate() {
                    let lane = &group.lanes[i];
                    for emu in [&mut single, &mut alone] {
                        emu.reset(&base);
                        set(emu, values);
                        let exit = emu.run();
                        let context = format!("profile {profile}, lane {i}, {:?}", emu.engine);
                        assert_eq!(exits[i], exit, "{context}");
                        assert_eq!(lane.regs.save(), emu.regs.save(), "{context}");
                        assert_eq!(lane.coverage.signature(), emu.coverage.signature(), "{context}");
                    }
                    // The first branch counts where the number of equal bytes says
                    let same = masks.iter().position(|&mask| mask == values.0).unwrap() as u64;
                    let hashed: Vec<usize> = lane.coverage.edges().map(|(index, _)| index).filter(|&index| index < HASHED).collect();
                    assert_eq!(hashed.contains(&edge_index(value_site(start), same)), profile, "lane {i}");
                    if !profile { assert!(hashed.is_empty(), "lane {i}"); }
                }
            }
        }
    }

    // A trace in translated code must record what the interpreter records: the
    // same comparisons in the same order, the same values that held and the same
    // edges. The loop runs longer than one stretch of a trace and logs more than
    // the log holds, the first comparison of each round has no user, and the end
    // reads memory that is there, missing or undefined. When the load leaves
    // for the interpreter, the subtraction behind it must still count as the
    // interpreter counts it in the whole block, where the builder knows the
    // constant in t1 and adds instead. Last comes an atomic maximum, which
    // compares before it stores: when the store fails, the interpreter repeats
    // the instruction, and its comparison must count once.
    #[test]
    fn traces_record_alike_in_translated_code_and_the_interpreter() {
        let (zero, t0, t2, t3, t4, t5, t6) = (0, 5, 7, 28, 29, 30, 31);
        let (t1, a0, a1, a2, a3, a4, a5, a6, a7, s2, s3) = (6, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19);
        let r = |funct7: u32, funct3: u32, rd: u32, rs1: u32, rs2: u32| {
            (funct7 << 25) | (rs2 << 20) | (rs1 << 15) | (funct3 << 12) | (rd << 7) | 0x33
        };
        let program = [
            addi(t2, zero, 0),        // 0x00: i = 0
            r(0, 4, t3, a0, t2),      // 0x04: xor, whose result nothing reads
            r(0x20, 0, t3, a1, t2),   // 0x08: sub
            r(0, 2, t4, t2, a2),      // 0x0c: slt
            r(0, 3, t5, a3, t2),      // 0x10: sltu
            branch(0, t2, a4, 8),     // 0x14: beq t2, a4, +8 (0x1c)
            add(t6, t6, t4),          // 0x18
            addi(t2, t2, 1),          // 0x1c
            branch(1, t2, a5, -28),   // 0x20: bne t2, a5, -28 (0x04)
            r(0x20, 0, t3, a0, a1),   // 0x24: sub
            addi(t1, zero, 1000),     // 0x28
            ld(t0, a6, 0),            // 0x2c
            r(0x20, 0, t3, a0, t1),   // 0x30: sub, a sum in this block
            branch(0, t0, a7, 4),     // 0x34: beq t0, a7, +4
            0b11100 << 27 | s3 << 20 | s2 << 15 | 3 << 12 | t1 << 7 | 0x2f, // 0x38: amomaxu.d t1, s3, (s2)
        ];
        let code = program[0] as u64 | (program[1] as u64) << 32;
        for uninit in [UninitMode::Word, UninitMode::Strict] {
            for profile in [true, false] {
                let mut base = emulator(&program, uninit);
                base.value_profile = profile;
                base.engine = EngineKind::Jit;
                let memory = base.memory.alloc(16).unwrap();
                base.memory.write_from(memory, &[0xdead_beef_u64.to_le_bytes(), 0x5555_u64.to_le_bytes()].concat()).unwrap();
                let memory = memory.0 as u64;
                let start = base.pc();
                let undefined = base.memory.alloc(16).unwrap().0 as u64;
                let mut emu = base.fork();
                emu.coverage.reference = Some(Box::default());
                // a0 to a7, s2 and s3
                let rounds = [
                    [0x1234_5678_9abc, 77, 500, 3, 10, 20_000, memory, 0xdead_beef, memory + 8, 0x5555],
                    [5, 5, 2, 9, 7, 5, 0x10, 0, memory + 8, 3],
                    [!0, 1 << 40, 1500, 2999, 2998, 3000, undefined, 0, undefined + 8, 0],
                    [2, 3, 0, 0, 0, 1, memory, 1, memory + 8, 1 << 50],
                    [2, 3, 0, 0, 0, 1, memory, 1, start, code],
                ];
                for (round, values) in rounds.iter().enumerate() {
                    let context = format!("{uninit:?}, profile {profile}, round {round}");
                    let mut seen = Vec::new();
                    for interpreted in [false, true] {
                        emu.reset(&base);
                        for (register, &value) in (a0..=a7).chain([s2, s3]).zip(values) { emu.set_reg(Register::from(register), value); }
                        emu.coverage.mode = Mode::Trace;
                        emu.trace_interpreted = interpreted;
                        let exit = emu.run();
                        assert!(emu.coverage.reference.is_some());
                        assert_eq!(emu.coverage.differs_from_reference(), None, "{context}, {interpreted}");
                        let mut held: Vec<(u64, u64)> = emu.coverage.held().iter().map(|(&value, &count)| (value, count)).collect();
                        let coverage = &emu.coverage;
                        held.sort_unstable();
                        let mut edges: Vec<(usize, u8)> = coverage.edges().collect();
                        edges.sort_unstable();
                        seen.push((exit, emu.instret, emu.regs.save(), coverage.settled().to_vec(), held, edges));
                    }
                    let (code, interpreter) = (&seen[0], &seen[1]);
                    assert_eq!(code.0, interpreter.0, "{context}: exit");
                    assert_eq!(code.1, interpreter.1, "{context}: instret");
                    assert_eq!(code.2, interpreter.2, "{context}: registers");
                    assert_eq!(code.3, interpreter.3, "{context}: comparisons");
                    assert_eq!(code.4, interpreter.4, "{context}: values that held");
                    assert_eq!(code.5, interpreter.5, "{context}: edges");
                    if round == 0 {
                        assert!(code.3.len() > 40 && code.4.len() > 2, "{context}: {:x?} {:x?}", code.3, code.4);
                    }
                }
                let core = &emu.trace_jit.as_ref().expect("an engine for traces").core;
                assert!(core.near.used > core.near.start, "the trace ran in translated code");
            }
        }
    }

    // Undefined bits keep the innermost function out of vector code. The lanes
    // must meet again right behind that block, and not only after the return from
    // all functions.
    #[test]
    fn lanes_meet_right_after_a_block_that_vector_code_cannot_run() {
        let (zero, ra, sp, s0, a0, a5, a6) = (0, 1, 2, 8, 10, 15, 16);
        let ret = 0x0000_8067;
        let mut program = vec![
            addi(sp, sp, -16),        // 0x00: outer function
            sd(ra, sp, 0),            // 0x04
            jal(ra, 16),              // 0x08: call the inner function at 0x18
            ld(ra, sp, 0),            // 0x0c
            addi(sp, sp, 16),         // 0x10
            jal(zero, 92),            // 0x14: go to the end at 0x70
            addi(sp, sp, -16),        // 0x18: inner function
            sd(ra, sp, 0),            // 0x1c
            jal(ra, 72),              // 0x20: call the leaf at 0x68
            addi(s0, zero, 200),      // 0x24: a long loop follows the call
        ];
        program.extend([addi(a0, a0, 3); 11]); // 0x28
        program.extend([
            addi(s0, s0, -1),         // 0x54
            branch(1, s0, zero, -48), // 0x58: back to 0x28
            ld(ra, sp, 0),            // 0x5c
            addi(sp, sp, 16),         // 0x60
            ret,                      // 0x64
            addi(a6, a5, 1),          // 0x68: leaf, which reads an undefined register
            ret,                      // 0x6c
            addi(a6, zero, 0),        // 0x70
        ]);

        let mut base = emulator(&program, UninitMode::Word);
        base.taint.set(a5 as usize, !0, 1);
        let stack = base.memory.alloc(256).unwrap().0 as u64 + 256;
        base.set_reg(Register::Sp, stack);
        base.engine = EngineKind::Jit;
        let mut group = Group::new(&base);
        group.reset(&base);
        for (value, lane) in group.lanes.iter_mut().enumerate() {
            lane.coverage.mode = Mode::Edges;
            lane.set_reg(Register::A0, value as u64);
        }
        let exits = group.run(|_, _, exit| Some(exit));
        assert_eq!(exits, [const { EmuExit::Syscall }; LANES]);
        let total: u64 = group.lanes.iter().map(|lane| lane.instret - base.instret).sum();
        assert!(total > 4 * 200 * 13, "{total}");
        assert!(group.vector.executed * 10 > total * 9, "{} of {total} instructions in vector code", group.vector.executed);
    }

    // A loop that reads an undefined register never runs in vector code. The
    // lanes must not go back to the scheduler for each of its blocks.
    #[test]
    fn lanes_stay_alone_in_a_loop_that_vector_code_cannot_run() {
        let (zero, a0, a5, a6, s0) = (0, 10, 15, 16, 8);
        let program = [
            addi(a6, a5, 1),          // 0x00: an undefined value
            addi(a0, a0, 3),          // 0x04
            addi(s0, s0, -1),         // 0x08
            branch(1, s0, zero, -12), // 0x0c: back to 0x00
            addi(a6, zero, 0),        // 0x10
        ];
        let mut base = emulator(&program, UninitMode::Word);
        base.taint.set(a5 as usize, !0, 1);
        base.set_reg(Register::S0, 5000);
        base.engine = EngineKind::Jit;
        let mut group = Group::new(&base);
        let mut single = base.fork();
        for budget in [u64::MAX, 7_777] {
            base.instret_limit = budget;
            group.reset(&base);
            single.reset(&base);
            for (value, lane) in group.lanes.iter_mut().enumerate() {
                lane.instret_limit = budget;
                lane.set_reg(Register::A0, value as u64);
            }
            single.instret_limit = budget;
            group.turns = 0;
            let exits = group.run(|_, _, exit| Some(exit));
            let expected = single.run();
            for (value, (lane, exit)) in group.lanes.iter().zip(exits).enumerate() {
                assert_eq!(exit, expected, "lane {value}");
                assert_eq!(lane.instret, single.instret, "lane {value}");
                assert_eq!(lane.reg(Register::A0), single.reg(Register::A0) + value as u64, "lane {value}");
            }
            assert!(group.turns < 200, "{} turns", group.turns);
        }
    }
}
