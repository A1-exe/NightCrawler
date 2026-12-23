// Translation of guest instructions into the intermediate language.
//
// Each front end translates one instruction at a time. The driver below strings
// them together: it follows direct jumps, goes on past conditional branches, and
// stops at indirect jumps, system calls, or a size limit.

pub mod aarch64;
pub mod arm;
pub mod cpsr;
pub mod eflags;
pub mod mips;
pub mod nzcv;
pub mod riscv;
pub mod sse;
pub mod x86;

use std::collections::HashSet;

use crate::arch::Arch;
use crate::emu::{EmuExit, Emulator};
use crate::il::{Block, Builder, Code, Stop, MAX_INSNS, MAX_OPS};
use crate::mmu::{MmuError, Perm, PermBit, VirtAddr};

pub trait FrontEnd {
    // Translate the instruction at `pc` and return the address to continue at.
    // A front end calls `begin` once it has read the whole instruction.
    fn lift(&mut self, emu: &Emulator, b: &mut Builder, pc: u64) -> Result<u64, EmuExit>;

    // Bytes of code that the last instruction took
    fn size(&self) -> usize;

    // Decoder mode after the last instruction
    fn mode(&self) -> u64 { 0 }

    // Finish what depends on the end of the block, such as condition flags that
    // exist only inside it
    fn finish(&mut self, _b: &mut Builder) {}
}

fn lift_with<F: FrontEnd>(
    emu: &Emulator,
    front: &mut F,
    b: &mut Builder,
    seen: &mut Vec<(u64, u64)>,
    mut joins: Option<&mut HashSet<u64>>,
    pc: u64,
    mode: u64,
) -> Result<Block, EmuExit> {
    // Zeros are harmless instructions on ARM and MIPS. A corrupt jump into empty memory
    // of a machine therefore runs through all of it. Blocks that end at round addresses
    // serve every such run, wherever it starts.
    let has_slides = emu.machine.is_some() && matches!(emu.arch, Arch::Arm | Arch::Mips { .. });
    let mut at = pc;
    while !b.done {
        let slides = has_slides && b.insns >= MAX_INSNS / 2 && at % 64 == 0;
        // Stop at a loop or a join point so lanes can meet at block boundaries
        let join = b.insns > 0 && joins.as_deref().is_some_and(|joins| joins.contains(&at));
        if b.insns >= MAX_INSNS || b.ops.len() >= MAX_OPS || seen.contains(&(at, front.mode())) || join || slides {
            front.finish(b);
            b.jump(at, front.mode());
            break;
        }
        seen.push((at, front.mode()));
        if !emu.bare && emu.marks.iter().any(|&(mark, _)| mark == at) {
            front.finish(b);
            b.begin(at);
            b.stop(Stop::Mark, 0);
            break;
        }
        if let Some(call) = emu.served_at(at) {
            // The function must find its arguments in the registers
            front.finish(b);
            b.begin(at);
            b.stop(Stop::Call, call);
            break;
        }
        if let Some(&routine) = emu.routine_calls.get(&(at as usize)) {
            // Look at the arguments, then run the function itself
            b.begin(at);
            b.helper(crate::routines::helper(emu, routine));
        }
        let before = b.ops.len();
        let mut insn_pc = b.pc;
        match front.lift(emu, b, at) {
            Ok(next) => {
                b.sizes.push(front.size() as u8);
                if let Some(joins) = joins.as_deref_mut() {
                    for op in &b.ops[before..] {
                        match op.code {
                            Code::Insn => insn_pc = op.imm,
                            Code::Branch => {
                                let fall = insn_pc.wrapping_add(op.c as i32 as u64);
                                joins.insert(op.imm.max(fall));
                            }
                            _ => {}
                        }
                    }
                }
                at = next;
            }
            Err(exit) if b.insns == 0 => return Err(exit),
            // Only an instruction that runs may fault
            Err(_) => {
                front.finish(b);
                b.jump(at, front.mode());
            }
        }
    }
    Ok(b.build(pc, mode))
}

pub fn lift(
    emu: &Emulator,
    pc: u64,
    mode: u64,
    b: &mut Builder,
    seen: &mut Vec<(u64, u64)>,
    joins: Option<&mut HashSet<u64>>,
) -> Result<Block, EmuExit> {
    b.reset(emu.arch.register_bits());
    b.divide_faults = emu.divide_faults;
    b.value_profile = emu.value_profile;
    seen.clear();
    match emu.arch {
        Arch::Riscv64 | Arch::Riscv32 => lift_with(emu, &mut riscv::Riscv::new(emu.arch, mode), b, seen, joins, pc, mode),
        Arch::Aarch64 => lift_with(emu, &mut aarch64::Aarch64::new(emu, mode), b, seen, joins, pc, mode),
        Arch::X86_64 | Arch::I386 => lift_with(emu, &mut x86::X86::new(emu), b, seen, joins, pc, mode),
        Arch::Mips { .. } => lift_with(emu, &mut mips::Mips::new(emu, mode), b, seen, joins, pc, mode),
        Arch::Arm => lift_with(emu, &mut arm::Arm::new(emu, mode), b, seen, joins, pc, mode),
    }
}

// Stop at an integer division by zero. RISC-V, AArch64, ARM and MIPS processors
// answer one with a value instead of a trap, but in C it is a bug, and the value
// hides it.
pub fn check_divisor(b: &mut Builder, w: u8, divisor: crate::il::Val) {
    if !b.divide_faults { return; }
    let zero = b.alu_c(Code::Eq, w, divisor, 0);
    b.trap(zero, Stop::Divide, divisor);
}

// Read bytes that the guest may run
pub fn read_code(emu: &Emulator, pc: u64, bytes: &mut [u8]) -> Result<(), MmuError> {
    let read = |bytes: &mut [u8], perm: PermBit| emu.memory.read_with_perms(VirtAddr(pc as usize), bytes, Perm(perm as u8));
    match read(bytes, PermBit::Execute) {
        Err(_) if emu.finding_code && emu.machine.as_ref().is_some_and(|machine| machine.is_open(pc + bytes.len() as u64 - 1)) => {
            read(bytes, PermBit::Write)
        }
        result => result,
    }
}

// Read `size` bytes of code as a little-endian integer
pub fn fetch(emu: &Emulator, pc: u64, size: usize) -> Result<u64, EmuExit> {
    // RISC-V may place long instructions between two words
    if pc % size as u64 != 0 && !emu.arch.is_riscv() { return Err(EmuExit::Misaligned(VirtAddr(pc as usize))); }
    let mut bytes = [0; 8];
    match read_code(emu, pc, &mut bytes[..size]) {
        Ok(()) => Ok(u64::from_le_bytes(bytes)),
        Err(MmuError::AddressOverflow(..)) => Err(EmuExit::ExecFault(VirtAddr(pc as usize))),
        Err(e) => Err(e.into()),
    }
}
