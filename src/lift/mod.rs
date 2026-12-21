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

use crate::arch::Arch;
use crate::emu::{EmuExit, Emulator};
use crate::il::{Block, Builder, Stop, MAX_INSNS, MAX_OPS};
use crate::mmu::{MmuError, Perm, PermBit, VirtAddr};

pub trait FrontEnd {
    // Translate the instruction at `pc` and return the address to continue at.
    // A front end calls `begin` once it has read the whole instruction.
    fn lift(&mut self, emu: &Emulator, b: &mut Builder, pc: u64) -> Result<u64, EmuExit>;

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
    pc: u64,
    mode: u64,
) -> Result<Block, EmuExit> {
    let mut at = pc;
    while !b.done {
        // Stop at a loop, so that its body becomes a block of its own
        if b.insns >= MAX_INSNS || b.ops.len() >= MAX_OPS || seen.contains(&(at, front.mode())) {
            front.finish(b);
            b.jump(at, front.mode());
            break;
        }
        seen.push((at, front.mode()));
        if emu.heap_calls.contains_key(&(at as usize)) {
            // The function must find its arguments in the registers
            front.finish(b);
            b.begin(at);
            b.stop(Stop::HeapCall, emu.heap_calls[&(at as usize)] as u64);
            break;
        }
        match front.lift(emu, b, at) {
            Ok(next) => at = next,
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
) -> Result<Block, EmuExit> {
    b.reset(emu.arch.register_bits());
    seen.clear();
    match emu.arch {
        Arch::Riscv64 | Arch::Riscv32 => lift_with(emu, &mut riscv::Riscv::new(emu.arch, mode), b, seen, pc, mode),
        Arch::Aarch64 => lift_with(emu, &mut aarch64::Aarch64::new(mode), b, seen, pc, mode),
        Arch::X86_64 | Arch::I386 => lift_with(emu, &mut x86::X86::new(emu.arch), b, seen, pc, mode),
        Arch::Mips { .. } => lift_with(emu, &mut mips::Mips::new(emu.arch, mode), b, seen, pc, mode),
        Arch::Arm => lift_with(emu, &mut arm::Arm::new(mode), b, seen, pc, mode),
    }
}

// Read `size` bytes of code as a little-endian integer
pub fn fetch(emu: &Emulator, pc: u64, size: usize) -> Result<u64, EmuExit> {
    let mut bytes = [0; 8];
    let exec = Perm(PermBit::Execute as u8);
    match emu.memory.read_with_perms(VirtAddr(pc as usize), &mut bytes[..size], exec) {
        Ok(()) => Ok(u64::from_le_bytes(bytes)),
        Err(MmuError::AddressOverflow(..)) => Err(EmuExit::ExecFault(VirtAddr(pc as usize))),
        Err(e) => Err(e.into()),
    }
}
