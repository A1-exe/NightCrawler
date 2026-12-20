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

fn front_end(arch: Arch, mode: u64) -> Box<dyn FrontEnd> {
    match arch {
        Arch::Riscv64 | Arch::Riscv32 => Box::new(riscv::Riscv::new(arch, mode)),
        Arch::Aarch64 => Box::new(aarch64::Aarch64::new(mode)),
        Arch::X86_64 | Arch::I386 => Box::new(x86::X86::new(arch)),
        Arch::Mips { .. } => Box::new(mips::Mips::new(arch, mode)),
        Arch::Arm => Box::new(arm::Arm::new(mode)),
    }
}

pub fn lift(emu: &Emulator, pc: u64, mode: u64) -> Result<Block, EmuExit> {
    let mut front = front_end(emu.arch, mode);
    let mut b = Builder::new(emu.arch.register_bits());
    let mut seen = Vec::new();
    let mut at = pc;
    while !b.done {
        // Stop at a loop, so that its body becomes a block of its own
        if b.insns >= MAX_INSNS || b.ops.len() >= MAX_OPS || seen.contains(&(at, front.mode())) {
            front.finish(&mut b);
            b.jump(at, front.mode());
            break;
        }
        seen.push((at, front.mode()));
        if emu.heap_calls.contains_key(&(at as usize)) {
            // The function must find its arguments in the registers
            front.finish(&mut b);
            b.begin(at);
            b.stop(Stop::HeapCall, emu.heap_calls[&(at as usize)] as u64);
            break;
        }
        match front.lift(emu, &mut b, at) {
            Ok(next) => at = next,
            Err(exit) if b.insns == 0 => return Err(exit),
            // Only an instruction that runs may fault
            Err(_) => {
                front.finish(&mut b);
                b.jump(at, front.mode());
            }
        }
    }
    Ok(b.finish(pc, mode))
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
