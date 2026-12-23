// Compares generated code with the interpreter.
//
// `--engine verify` runs every stretch of the guest twice, once per engine, and
// stops at the first difference in registers or memory. This is how new code
// generators and front ends get their tests on whole programs.

use crate::emu::{EmuExit, EngineKind, Emulator};
use crate::jit::Engine;
use crate::state::{MODE, MXCSR, PC, SLOTS};

// Most stretches stay short, so that a difference points at its cause
const STRETCHES: [u64; 5] = [1000, 1, 1000, 50, 5000];

impl Emulator {
    fn describe_last(&self) -> String {
        let Some(block) = self.jit.as_ref().and_then(|engine| engine.last.as_ref()) else { return String::new() };
        format!("block {:#x}:\n{}", block.pc, block.ops.iter().enumerate().map(|(i, op)| format!("{i:4} {op:x?}\n")).collect::<String>())
    }

    pub fn run_verified(&mut self) -> Result<(), EmuExit> {
        let mut twin = self.fork();
        twin.engine = EngineKind::Interpreter;
        let end = self.next_event;
        for round in 0.. {
            let (start, base) = (self.pc(), self.instret);
            if base >= end { break; }
            self.next_event = end.min(base + STRETCHES[round % STRETCHES.len()]);
            if self.jit.is_none() { self.jit = Some(Box::new(Engine::new(self))); }
            self.jit.as_mut().unwrap().single = round % 2 == 0;
            let result = self.run_generated();
            self.next_event = end;
            let step = |twin: &mut Self, limit: u64| {
                let done = twin.translation().and_then(|block| twin.interpret(&block, limit));
                // Generated code serves functions without an exit, or leaves them to the
                // caller of this function
                if done != Err(EmuExit::Call) || result == done && twin.instret == self.instret { return done; }
                let call = twin.served_at(twin.pc()).unwrap();
                twin.serve_call(call).map(|()| twin.instret += 1)
            };
            let mut other = Ok(());
            while other.is_ok() && twin.instret < self.instret {
                let limit = self.instret - twin.instret;
                other = step(&mut twin, limit);
            }
            // An exit leaves the instruction unfinished, so it needs one more step
            if result.is_err() && other.is_ok() { other = step(&mut twin, 1); }

            let context = format!("after {} instructions from {start:#x}", self.instret - base);
            if result != other { panic!("{context}: {result:?} at {:#x} instead of {other:?} at {:#x} {}", self.pc(), twin.pc(), self.describe_last()); }
            for slot in (0..SLOTS).chain([MXCSR]).filter(|slot| !matches!(*slot, MODE)) {
                let (got, expected) = (self.regs.get(slot), twin.regs.get(slot));
                assert!(got == expected, "{context}: slot {slot} holds {got:#x} instead of {expected:#x}, pc {:#x} {:#x}, {}", self.regs.get(PC), twin.pc(), self.describe_last());
                assert!(slot == MXCSR || self.taint.get(slot) == twin.taint.get(slot), "{context}: slot {slot} has undefined bits {:#x} instead of {:#x}",
                    self.taint.get(slot), twin.taint.get(slot));
            }
            assert!(self.control.taken == twin.control.taken, "{context}: devices took {} bytes instead of {}", self.control.taken, twin.control.taken);
            if let Some(at) = self.memory.first_difference(&twin.memory) { panic!("{context}: memory differs at {at:#x}, {}", self.describe_last()); }
            result?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::arch::Arch;
    use crate::il::opt::Analysis;
    use crate::jit::group::{Group, LANES};
    use crate::il::{Builder, Code, Helper, Stop};
    use crate::mmu::{Mmu, Perm, PermBit, UninitMode, VirtAddr, FAR_PIECE, PAGE_SIZE, WINDOW_32};

    const CODE_PC: u64 = 0x10000;
    const DONE_PC: u64 = 0x10040;

    // Run a hand-built IL block in both the interpreter and the scalar JIT and
    // verify that exit status, registers and memory match. `retries` holds the
    // suffix blocks for mid-block instructions that the JIT may hand to the
    // interpreter on a fault.
    fn compare_block(
        arch: Arch,
        uninit: UninitMode,
        block: crate::il::Block,
        retries: Vec<crate::il::Block>,
        setup: impl Fn(&mut Emulator),
    ) -> Result<(), EmuExit> {
        compare_block_on(Emulator::new(arch, 1024 * 1024, uninit), block, retries, setup)
    }

    // The same in the memory of `base`
    fn compare_block_on(
        mut base: Emulator,
        block: crate::il::Block,
        retries: Vec<crate::il::Block>,
        setup: impl Fn(&mut Emulator),
    ) -> Result<(), EmuExit> {
        let arch = base.arch;
        let rx = Perm(PermBit::Read as u8 | PermBit::Execute as u8);
        base.memory.map(VirtAddr(CODE_PC as usize), PAGE_SIZE, &[], rx).unwrap();
        setup(&mut base);
        base.set_pc(CODE_PC);

        let block = std::sync::Arc::new(block);
        let mut interp = base.fork();
        let mut jit = base.fork();

        let interp_res = interp.interpret(&block, 64);

        // Put a stop block at DONE_PC so the JIT returns cleanly after `block`
        let mut done = Builder::new(arch.register_bits());
        done.begin(DONE_PC);
        done.stop(Stop::Syscall, 0);
        let done = std::sync::Arc::new(done.finish(DONE_PC, 0));
        let version = jit.memory.code_version;
        jit.blocks.insert_block_for_test(version, (CODE_PC, 0), block.clone());
        jit.blocks.insert_block_for_test(version, (DONE_PC, 0), done);
        for extra in retries {
            let pc = extra.pc;
            jit.blocks.insert_block_for_test(version, (pc, 0), std::sync::Arc::new(extra));
        }
        jit.next_event = 64;
        let mut engine = Engine::new(&jit);
        engine.single = true;
        let jit_res = engine.run(&mut jit);

        assert_eq!(jit_res, interp_res, "exit mismatch");
        for slot in 0..32 {
            assert_eq!(jit.regs.get(slot), interp.regs.get(slot), "slot {slot} mismatch");
        }
        assert_eq!(jit.memory.first_difference(&interp.memory), None, "memory mismatch");
        interp_res
    }

    // Part B: loads and stores of 1, 2, 4 and 8 bytes at 0xFFFFFFF8..=0xFFFFFFFF
    // on a 32-bit guest must behave identically in the interpreter and JIT.
    #[test]
    fn thirty_two_bit_end_of_space_accesses_match() {
        let rw = Perm(PermBit::Read as u8 | PermBit::Write as u8);
        let high_page = VirtAddr(0xFFFF_F000);
        for mapped in [true, false] {
            for is_store in [false, true] {
                for width in [8u8, 16, 32, 64] {
                    let size = width as usize / 8;
                    for addr in 0xFFFF_FFF8u64..=0xFFFF_FFFFu64 {
                        let mut b = Builder::new(32);
                        b.begin(CODE_PC);
                        let a = b.get(1);
                        if is_store {
                            let val = b.get(2);
                            b.store(width, a, val);
                        } else {
                            let val = b.load(width, a);
                            b.set(3, val);
                        }
                        b.jump(DONE_PC, 0);
                        let block = b.finish(CODE_PC, 0);
                        let res = compare_block(Arch::Riscv32, UninitMode::Word, block, Vec::new(), |emu| {
                            assert_eq!(emu.memory.len(), WINDOW_32);
                            if mapped {
                                emu.memory.map(high_page, PAGE_SIZE, &[], rw).unwrap();
                                for off in 0..8usize {
                                    emu.memory.write(VirtAddr(0xFFFF_FFF8 + off), (0x10 + off) as u8).unwrap();
                                }
                            }
                            emu.set_gpr(1, addr);
                            emu.set_gpr(2, 0x0102_0304_0506_0708);
                        });
                        let fits = mapped && addr as usize + size <= WINDOW_32;
                        if fits {
                            assert_eq!(res, Ok(()), "mapped={mapped} store={is_store} w={width} addr={addr:#x}");
                        } else {
                            assert!(res.is_err(), "mapped={mapped} store={is_store} w={width} addr={addr:#x}");
                        }
                    }
                }
            }
        }
    }

    // Accesses to scattered memory around the ends of its pieces, at addresses where
    // kernels live, and at addresses that share an entry of the lookup table with
    // memory but hold none
    #[test]
    fn scattered_accesses_match() {
        const PIECE: usize = FAR_PIECE;
        let rw = Perm(PermBit::Read as u8 | PermBit::Write as u8);
        // Two pieces in a row, single ones, and the last one of all. Two of them compete
        // for an entry of the lookup table.
        let runs = [(0x7F12_3450_0000usize, 1), (0xFFFF_8880_0410_0000, 2), (0xFFFF_C900_0410_0000, 1), (0xFFFF_FFFF_8100_0000, 1),
            (0xFFFF_FFFF_FFF0_0000, 1)];
        let pieces: Vec<usize> = runs.iter().flat_map(|&(start, count)| (0..count).map(move |i| start / PIECE + i)).collect();
        // The last page of the address space stays empty
        let mapped = |start: usize, count: usize| (count * PIECE).min((usize::MAX - PAGE_SIZE + 1).wrapping_sub(start));
        let mut found = [0; 2];
        let mut base = Emulator::over(Arch::Riscv64, Mmu::scattered(PIECE, &pieces, UninitMode::Word).unwrap());
        for (start, count) in runs { base.memory.map(VirtAddr(start), mapped(start, count), &[0x5A; 64], rw).unwrap(); }
        let entries = base.memory.table().entries;
        let places = runs.iter().flat_map(|&(start, count)| {
            let ends = (0..=count).map(move |i| start.wrapping_add(i * PIECE));
            ends.chain([start + 0x100, start.wrapping_add(entries * PIECE), start.wrapping_sub(entries * PIECE)])
        }).chain([PIECE, 1 << 63, usize::MAX - 0xFFF]);
        for place in places {
            for (width, delta) in [(8u8, 1), (16, 1), (32, 2), (64, 0), (64, 8), (64, 3)] {
                let addr = place.wrapping_sub(delta);
                for kind in 0..3 {
                    let mut b = Builder::new(64);
                    b.begin(CODE_PC);
                    let a = b.get(1);
                    match kind {
                        0 => {
                            let val = b.load(width, a);
                            b.set(3, val);
                        }
                        1 => {
                            let val = b.get(2);
                            b.store(width, a, val);
                        }
                        _ => {
                            // One word, and more of them
                            let size = [8, 48, 128, 200][width.trailing_zeros() as usize - 3];
                            let end = b.add_c(64, a, size);
                            b.push(Code::Forget, 64, a, end, 0, 0);
                        }
                    }
                    b.jump(DONE_PC, 0);
                    let result = compare_block_on(base.fork(), b.finish(CODE_PC, 0), Vec::new(), |emu| {
                        emu.set_gpr(1, addr as u64);
                        emu.set_gpr(2, 0x0102_0304_0506_0708);
                    });
                    let size = width as usize / 8;
                    let inside = runs.iter().any(|&(start, count)| addr.wrapping_sub(start) < mapped(start, count)
                        && addr.wrapping_sub(start) + size <= mapped(start, count));
                    assert_eq!(result.is_ok(), inside || kind == 2, "kind {kind} w={width} {addr:#x}: {result:?}");
                    found[inside as usize] += 1;
                }
            }
        }
        assert!(found.iter().all(|&count| count > 100), "{found:?}");
    }

    // The code for new stack frames tests several words at once. Whatever a frame covers,
    // and wherever it begins and ends, it must leave the same behind as the interpreter,
    // for lanes that run together and for those that run alone.
    #[test]
    fn new_stack_frames_of_a_group_match_interpreter() {
        const SIZE: usize = 512;
        const PIECE: usize = FAR_PIECE;
        let [read, write, raw, execute] = [PermBit::Read, PermBit::Write, PermBit::ReadAfterWrite, PermBit::Execute].map(|bit| bit as u8);
        for scattered in [false, true] {
            let mut emu = if !scattered { Emulator::new(Arch::Riscv64, 1 << 20, UninitMode::Word) } else {
                Emulator::over(Arch::Riscv64, Mmu::scattered(1 << 20, &[5, 6], UninitMode::Word).unwrap())
            };
            let at = if scattered { 6 * PIECE } else { 0x20000 };
            for block in [at - PAGE_SIZE, at] { emu.memory.map(VirtAddr(block), PAGE_SIZE, &[1; PAGE_SIZE], Perm(read | write)).unwrap(); }
            // sub sp, sp, a1; ecall, once for each lane
            let code: Vec<u8> = [0x40B1_0133u32, 0x73].repeat(LANES).into_iter().flat_map(u32::to_le_bytes).collect();
            emu.memory.map(VirtAddr(CODE_PC as usize), PAGE_SIZE, &code, Perm(read | execute)).unwrap();
            emu.engine = EngineKind::Jit;
            let mut group = Group::new(&emu);
            // Generated code without a group has a thunk of its own
            let mut plain = emu.fork();
            let mut single = emu.fork();
            single.engine = EngineKind::Interpreter;
            let mut rng = nightcrawler::Rng::new_with_seed(11);
            let mut pick = |n: usize| (rng.rng() >> 8) % n;
            for round in 0..3000 {
                group.reset(&emu);
                // Most memory is open or fresh, as below a stack pointer
                let odd = pick(3) == 0;
                let mut states = Vec::new();
                for _ in 0..pick(40) {
                    let grain = [1, 4, 8, 8, 32, 64][pick(6)];
                    let (start, size) = (pick(SIZE / grain) * grain, (pick(4) + 1) * grain);
                    let state = [read | write, write | raw, write, read, 0, execute | read | write][pick(if odd { 6 } else { 2 })];
                    states.push((at - SIZE / 2 + start, size, Perm(state), [LANES, LANES, pick(LANES)][pick(3)]));
                }
                let grain = [1, 4, 4, 8, 8][pick(5)];
                let (end, size) = (at - SIZE / 2 + pick(SIZE / grain) * grain, [0, 1, 2, 3, 4, 5, 8, 16, 31, 40][pick(10)] * grain);
                let alone = round % 2;
                let init = |emu: &mut Emulator, lane: usize| {
                    // Writes make the blocks known to a reset. Some rounds leave them out.
                    if round % 5 != 0 { emu.memory.write_from(VirtAddr(at - SIZE / 2), &[lane as u8; SIZE]).unwrap(); }
                    for &(start, size, perm, only) in &states {
                        if only == LANES || only == lane { emu.memory.set_perms(VirtAddr(start), size, perm).unwrap(); }
                    }
                    emu.set_gpr(2, end as u64);
                    emu.set_gpr(11, size as u64);
                    emu.set_pc(CODE_PC + (alone * lane * 8) as u64);
                };
                for (i, lane) in group.lanes.iter_mut().enumerate() { init(lane, i); }
                assert_eq!(group.run(|_, _, exit| Some(exit)), std::array::from_fn(|_| EmuExit::Syscall));
                for (i, lane) in group.lanes.iter().enumerate() {
                    single.reset(&emu);
                    init(&mut single, i);
                    assert_eq!(single.run(), EmuExit::Syscall);
                    let what = format!("scattered {scattered}, alone {alone}, lane {i}: {size} bytes below {end:#x}, {states:x?}");
                    assert_eq!(lane.memory.first_difference(&single.memory), None, "{what}");
                    assert_eq!(lane.regs.save(), single.regs.save(), "{what}");
                    plain.reset(&emu);
                    init(&mut plain, i);
                    assert_eq!(plain.run(), EmuExit::Syscall);
                    assert_eq!(plain.memory.first_difference(&single.memory), None, "without a group, {what}");
                }
            }
        }
    }

    // Part C: dominating permission checks across load/load, load/store,
    // store/store, store/load, Forget, and a helper that unmaps memory.
    #[test]
    fn dominating_permission_checks_match_interpreter() {
        let rw = Perm(PermBit::Read as u8 | PermBit::Write as u8);
        let ro = Perm(PermBit::Read as u8);
        let wo = Perm(PermBit::Write as u8);
        let near = 0x20000usize;
        let far = 0x1_2000_0000usize;

        // 1. load, load (same address and sub-range), near and far
        {
            let mut b = Builder::new(64);
            b.begin(CODE_PC);
            let p = b.get(1);
            let v1 = b.load(64, p);
            let p4 = b.add_c(64, p, 4);
            let v2 = b.load(32, p4);
            let sum = b.add(64, v1, v2);
            b.set(2, sum);
            b.jump(DONE_PC, 0);
            let block = b.finish(CODE_PC, 0);
            let info = Analysis::new(&block.ops);
            assert!(info.checked[v1 as usize] && !info.checked[v2 as usize]);
            for addr in [near, far] {
                let res = compare_block(Arch::Riscv64, UninitMode::Word,
                    block.clone(),
                    Vec::new(),
                    |emu| {
                        emu.memory.reach(VirtAddr(addr), PAGE_SIZE).unwrap();
                        emu.memory.map(VirtAddr(addr), PAGE_SIZE, &1u64.to_le_bytes(), rw).unwrap();
                        emu.memory.write(VirtAddr(addr), 0x0000_0002_0000_0001u64).unwrap();
                        emu.set_gpr(1, addr as u64);
                    });
                assert_eq!(res, Ok(()));
            }
        }

        // 2. load, store (load must not eliminate store's check; read-only faults)
        {
            let mut b = Builder::new(64);
            b.begin(CODE_PC);
            let p = b.get(1);
            let v = b.load(64, p);
            b.set(2, v);
            b.begin(CODE_PC + 4);
            let w = b.get(3);
            b.store(64, p, w);
            b.jump(DONE_PC, 0);
            let block = b.finish(CODE_PC, 0);
            let info = Analysis::new(&block.ops);
            let store_idx = block.ops.iter().position(|op| op.code == Code::Store).unwrap();
            assert!(info.checked[store_idx]);
            let mut retry = Builder::new(64);
            retry.begin(CODE_PC + 4);
            let (rp, rw_val) = (retry.get(1), retry.get(3));
            retry.store(64, rp, rw_val);
            retry.jump(DONE_PC, 0);
            let res = compare_block(Arch::Riscv64, UninitMode::Word, block, vec![retry.finish(CODE_PC + 4, 0)], |emu| {
                emu.memory.map(VirtAddr(near), PAGE_SIZE, &[7; 8], ro).unwrap();
                emu.set_gpr(1, near as u64);
                emu.set_gpr(3, 42);
            });
            assert_eq!(res, Err(EmuExit::WriteFault(VirtAddr(near))));
        }

        // 3. store, store (RW, write-only, and far memory)
        for (addr, perm) in [(near, rw), (near, wo), (far, rw)] {
            let mut b = Builder::new(64);
            b.begin(CODE_PC);
            let p = b.get(1);
            let v1 = b.get(2);
            b.store(64, p, v1);
            b.begin(CODE_PC + 4);
            let v2 = b.get(3);
            let p4 = b.add_c(64, p, 4);
            b.store(32, p4, v2);
            b.jump(DONE_PC, 0);
            let block = b.finish(CODE_PC, 0);
            let info = Analysis::new(&block.ops);
            let stores: Vec<usize> = block.ops.iter().enumerate().filter(|(_, op)| op.code == Code::Store).map(|(i, _)| i).collect();
            assert!(info.checked[stores[0]] && !info.checked[stores[1]]);
            let res = compare_block(Arch::Riscv64, UninitMode::Word, block, Vec::new(), |emu| {
                emu.memory.reach(VirtAddr(addr), PAGE_SIZE).unwrap();
                emu.memory.map(VirtAddr(addr), PAGE_SIZE, &[], perm).unwrap();
                emu.set_gpr(1, addr as u64);
                emu.set_gpr(2, 0x1111_2222_3333_4444);
                emu.set_gpr(3, 0xAAAA_BBBB);
            });
            assert_eq!(res, Ok(()));
        }

        // 4. store, load (store keeps load's check; RW succeeds, write-only faults)
        for (perm, expected) in [(rw, Ok(())), (wo, Err(EmuExit::ReadFault(VirtAddr(near))))] {
            let mut b = Builder::new(64);
            b.begin(CODE_PC);
            let p = b.get(1);
            let v = b.get(2);
            b.store(64, p, v);
            b.begin(CODE_PC + 4);
            let loaded = b.load(64, p);
            b.set(3, loaded);
            b.jump(DONE_PC, 0);
            let block = b.finish(CODE_PC, 0);
            let info = Analysis::new(&block.ops);
            assert!(info.checked[loaded as usize]);
            let mut retry = Builder::new(64);
            retry.begin(CODE_PC + 4);
            let rp = retry.get(1);
            let rv = retry.load(64, rp);
            retry.set(3, rv);
            retry.jump(DONE_PC, 0);
            let res = compare_block(Arch::Riscv64, UninitMode::Word, block, vec![retry.finish(CODE_PC + 4, 0)], |emu| {
                emu.memory.map(VirtAddr(near), PAGE_SIZE, &[], perm).unwrap();
                emu.set_gpr(1, near as u64);
                emu.set_gpr(2, 0x1234_5678);
            });
            assert_eq!(res, expected);
        }

        // 5. load, Forget, load (Forget clears proof; Strict faults on second load)
        {
            let mut b = Builder::new(64);
            b.begin(CODE_PC);
            let p = b.get(1);
            let v1 = b.load(64, p);
            b.set(2, v1);
            b.begin(CODE_PC + 4);
            let end = b.add_c(64, p, 16);
            b.push(Code::Forget, 64, p, end, 0, 0);
            b.begin(CODE_PC + 8);
            let v2 = b.load(64, p);
            b.set(3, v2);
            b.jump(DONE_PC, 0);
            let block = b.finish(CODE_PC, 0);
            let info = Analysis::new(&block.ops);
            assert!(info.checked[v1 as usize] && info.checked[v2 as usize]);
            let mut retry = Builder::new(64);
            retry.begin(CODE_PC + 8);
            let rp = retry.get(1);
            let rv = retry.load(64, rp);
            retry.set(3, rv);
            retry.jump(DONE_PC, 0);
            let res = compare_block(Arch::Riscv64, UninitMode::Strict, block, vec![retry.finish(CODE_PC + 8, 0)], |emu| {
                emu.memory.map(VirtAddr(near), PAGE_SIZE, &[5; 16], rw).unwrap();
                emu.set_gpr(1, near as u64);
            });
            assert_eq!(res, Err(EmuExit::UninitFault(VirtAddr(near))));
        }

        // 6. load, helper that unmaps, load (helper clears proof; second load faults)
        {
            fn unmap_helper(emu: &mut Emulator, args: [u64; 3]) -> Result<(), EmuExit> {
                emu.memory.unmap(VirtAddr(args[0] as usize), PAGE_SIZE)?;
                Ok(())
            }
            let mut b = Builder::new(64);
            b.begin(CODE_PC);
            let p = b.get(1);
            let v1 = b.load(64, p);
            b.set(2, v1);
            b.begin(CODE_PC + 4);
            b.helper(Helper { run: unmap_helper, args: [near as u64, 0, 0], reads: 0, writes: 0, addresses: 0, exact: true });
            b.begin(CODE_PC + 8);
            let v2 = b.load(64, p);
            b.set(3, v2);
            b.jump(DONE_PC, 0);
            let block = b.finish(CODE_PC, 0);
            let info = Analysis::new(&block.ops);
            assert!(info.checked[v1 as usize] && info.checked[v2 as usize]);
            let mut retry = Builder::new(64);
            retry.begin(CODE_PC + 8);
            let rp = retry.get(1);
            let rv = retry.load(64, rp);
            retry.set(3, rv);
            retry.jump(DONE_PC, 0);
            let res = compare_block(Arch::Riscv64, UninitMode::Word, block, vec![retry.finish(CODE_PC + 8, 0)], |emu| {
                emu.memory.map(VirtAddr(near), PAGE_SIZE, &[9; 8], rw).unwrap();
                emu.set_gpr(1, near as u64);
            });
            assert_eq!(res, Err(EmuExit::ReadFault(VirtAddr(near))));
        }
    }
}
