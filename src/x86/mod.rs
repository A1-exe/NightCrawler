// Parts of x86 that front ends leave to functions: the x87 unit, control
// registers, and vector instructions that the host itself performs

pub mod x87;

use std::collections::HashMap;
use std::sync::{LazyLock, Mutex};

use crate::emu::{EmuExit, Emulator};
use crate::host::CodePages;
use crate::il::Function;
use crate::lift::eflags;
use crate::mmu::VirtAddr;
use crate::state::{CC_A, CC_B, CC_OP, FP, FPCR, MXCSR, SCRATCH};

// Slots for operands on their way to a helper
pub const T0: usize = FP + 32;
pub const T1: usize = FP + 33;
// Eight slots for the MMX registers. Real processors keep them in the fractions
// of the x87 registers, which only matters to programs that mix both kinds.
pub const MMX: usize = FP + 40;

// Features in EDX of CPUID leaf 1: FPU, TSC, CX8, CMOV, CLFSH, MMX, FXSR, SSE and SSE2
pub const FEATURES_EDX: u32 = 1 | 1 << 4 | 1 << 8 | 1 << 15 | 1 << 19 | 1 << 23 | 1 << 24 | 1 << 25 | 1 << 26;

// The same in ECX: SSE3, SSSE3, CX16, SSE4.1, SSE4.2 and POPCNT, which make up
// the second level of x86-64
const FEATURES_ECX: u32 = 1 | 1 << 9 | 1 << 13 | 1 << 19 | 1 << 20 | 1 << 23;

// CPUID describes a processor without AVX, so that libraries choose code that
// stays within the instructions we translate
pub fn cpuid(emu: &mut Emulator, _: [u64; 3]) -> Result<(), EmuExit> {
    let leaf = emu.regs.get(0) as u32;
    let word = |text: &[u8; 12], at: usize| u32::from_le_bytes(text[at..at + 4].try_into().unwrap());
    // The C library ignores the features of processors that it does not know
    let vendor = b"AuthenticAMD";
    let [a, b, c, d] = match leaf {
        0 => [1, word(vendor, 0), word(vendor, 8), word(vendor, 4)],
        // Family 16, and cache lines of 64 bytes
        1 => [0x10_0F00, 1 << 16 | 8 << 8, FEATURES_ECX, FEATURES_EDX],
        0x8000_0000 => [0x8000_0001, 0, 0, 0],
        // LAHF in 64-bit mode, SYSCALL, NX and 64-bit mode
        0x8000_0001 if emu.arch.word() == 8 => [0, 0, 1, 1 << 11 | 1 << 20 | 1 << 29],
        _ => [0; 4],
    };
    for (slot, val) in [(0, a), (3, b), (1, c), (2, d)] { emu.regs.set(slot, val as u64); }
    Ok(())
}

// The time stamp counter advances by one for each instruction
pub fn rdtsc(emu: &mut Emulator, [with_id, ..]: [u64; 3]) -> Result<(), EmuExit> {
    let time = emu.instret;
    emu.regs.set(0, time & 0xFFFF_FFFF);
    emu.regs.set(2, time >> 32);
    // The number of the processor is zero, unless a snapshot says otherwise
    if with_id != 0 { emu.regs.set(1, emu.control.get(crate::machine::TIME_STAMP_AUX).unwrap_or(0)); }
    Ok(())
}

// Divide the 128 bits in RDX and RAX by T0
pub fn divide(emu: &mut Emulator, [signed, ..]: [u64; 3]) -> Result<(), EmuExit> {
    let (low, high, divisor) = (emu.regs.get(0), emu.regs.get(2), emu.regs.get(T0));
    let wide = (high as u128) << 64 | low as u128;
    let result = if signed != 0 {
        let (a, b) = (wide as i128, divisor as i64 as i128);
        let quotient = a.checked_div(b).and_then(|q| i64::try_from(q).ok());
        quotient.map(|q| (q as u64, (a % b) as u64))
    } else {
        let quotient = wide.checked_div(divisor as u128).and_then(|q| u64::try_from(q).ok());
        quotient.map(|q| (q, (wide % divisor as u128) as u64))
    };
    let Some((quotient, rest)) = result else { return Err(EmuExit::DivideError(VirtAddr(emu.pc() as usize))) };
    emu.regs.set(0, quotient);
    emu.regs.set(2, rest);
    Ok(())
}

// ---- Control register of SSE ----
//
// The host register always masks every exception. FPCR remembers which masks the
// guest took away.

const MASKS: u64 = 0x1F80;

fn mxcsr(emu: &Emulator) -> u64 { emu.regs.get(MXCSR) & !emu.regs.get(FPCR) & 0xFFFF }

pub fn set_mxcsr(emu: &mut Emulator, val: u64) {
    emu.regs.set(MXCSR, val & 0xFFFF | MASKS);
    emu.regs.set(FPCR, !val & MASKS);
}

pub fn ldmxcsr(emu: &mut Emulator, _: [u64; 3]) -> Result<(), EmuExit> {
    let val = emu.regs.get(T0);
    if val >> 16 != 0 { return Err(EmuExit::ReadFault(VirtAddr(emu.regs.get(SCRATCH) as usize))); }
    set_mxcsr(emu, val);
    Ok(())
}

pub fn stmxcsr(emu: &mut Emulator, _: [u64; 3]) -> Result<(), EmuExit> {
    let val = mxcsr(emu) as u32;
    Ok(emu.memory.store_from(VirtAddr(emu.regs.get(SCRATCH) as usize), &val.to_le_bytes())?)
}

pub fn fxsave(emu: &mut Emulator, [registers, ..]: [u64; 3]) -> Result<(), EmuExit> {
    let addr = emu.regs.get(SCRATCH) as usize;
    if addr & 15 != 0 { return Err(EmuExit::WriteFault(VirtAddr(addr))); }
    let registers = registers as usize;
    let mut image = vec![0; 160 + 16 * registers];
    image[..160].copy_from_slice(&emu.x87.image());
    image[24..28].copy_from_slice(&(mxcsr(emu) as u32).to_le_bytes());
    image[28..32].copy_from_slice(&0xFFFFu32.to_le_bytes());
    for reg in 0..registers {
        image[160 + 16 * reg..176 + 16 * reg].copy_from_slice(&emu.vector_register(reg).to_le_bytes());
    }
    Ok(emu.memory.store_from(VirtAddr(addr), &image)?)
}

pub fn fxrstor(emu: &mut Emulator, [registers, ..]: [u64; 3]) -> Result<(), EmuExit> {
    let addr = emu.regs.get(SCRATCH) as usize;
    if addr & 15 != 0 { return Err(EmuExit::ReadFault(VirtAddr(addr))); }
    let registers = registers as usize;
    let mut image = vec![0; 160 + 16 * registers];
    emu.memory.read_into(VirtAddr(addr), &mut image)?;
    emu.x87.set_image(&image[..160]);
    set_mxcsr(emu, u32::from_le_bytes(image[24..28].try_into().unwrap()) as u64);
    for reg in 0..registers {
        emu.set_vector_register(reg, u128::from_le_bytes(image[160 + 16 * reg..176 + 16 * reg].try_into().unwrap()));
    }
    Ok(())
}

// ---- Decimal arithmetic of 32-bit programs ----

pub fn decimal(emu: &mut Emulator, [opcode, base, _]: [u64; 3]) -> Result<(), EmuExit> {
    use eflags::{image, AF, CF, OF, PF, SF, ZF};
    let flags = image(emu.regs.get(CC_OP), emu.regs.get(CC_A), emu.regs.get(CC_B));
    let eax = emu.regs.get(0);
    let (al, ah) = (eax as u8, (eax >> 8) as u8);
    let (carry, half) = (flags & CF != 0, flags & AF != 0);
    let of_result = |val: u8| {
        (val.count_ones() as u64 & 1 ^ 1) * PF | (val == 0) as u64 * ZF | (val >> 7) as u64 * SF
    };
    let (ax, flags) = match opcode {
        // DAA and DAS
        0x27 | 0x2F => {
            let minus = opcode == 0x2F;
            let adjust = |val: u8, by: u8| if minus { val.wrapping_sub(by) } else { val.wrapping_add(by) };
            let low = al & 15 > 9 || half;
            let high = al > 0x99 || carry;
            let mut out = al;
            let mut carry = high;
            if low {
                if minus { carry |= al < 6; }
                out = adjust(out, 6);
            }
            if high { out = adjust(out, 0x60); }
            ((ah as u16) << 8 | out as u16, of_result(out) | carry as u64 * CF | low as u64 * AF)
        }
        // AAA and AAS
        0x37 | 0x3F => {
            let adjusts = al & 15 > 9 || half;
            let ax = eax as u16;
            let ax = match (adjusts, opcode) {
                (false, _) => ax,
                (_, 0x37) => ax.wrapping_add(0x106),
                _ => ax.wrapping_sub(6).wrapping_sub(0x100),
            };
            (ax & 0xFF0F, flags & (OF | PF | ZF | SF) | if adjusts { CF | AF } else { 0 })
        }
        // AAM
        0xD4 => {
            if base == 0 { return Err(EmuExit::DivideError(VirtAddr(emu.pc() as usize))); }
            let (high, low) = (al / base as u8, al % base as u8);
            ((high as u16) << 8 | low as u16, of_result(low))
        }
        // AAD
        _ => {
            let out = al.wrapping_add(ah.wrapping_mul(base as u8));
            (out as u16, of_result(out))
        }
    };
    emu.regs.set(0, eax & !0xFFFF | ax as u64);
    emu.regs.set(CC_OP, 0);
    emu.regs.set(CC_A, flags);
    Ok(())
}

// Rotation through the carry flag. `info` holds the count, then the width, then
// 1 for a rotation to the left, then the carry flag, then 1 to return the new
// carry flag instead of the result.
pub extern "C" fn rotate_carry(val: u64, info: u64, carry: u64) -> u64 {
    let (count, w) = (info & 0xFF, info >> 8 & 0xFF);
    let (left, wants_carry) = (info >> 16 & 1 != 0, info >> 17 & 1 != 0);
    let (mut val, mut carry) = (val, carry);
    for _ in 0..count {
        if left {
            let out = val >> (w - 1) & 1;
            val = (val << 1 | carry) & crate::il::mask(w as u8);
            carry = out;
        } else {
            let out = val & 1;
            val = val >> 1 | carry << (w - 1);
            carry = out;
        }
    }
    if wants_carry { carry } else { val }
}

pub extern "C" fn crc32c(crc: u64, val: u64, bytes: u64) -> u64 {
    let mut crc = crc as u32;
    for i in 0..8 * bytes {
        let bit = (crc ^ (val >> i) as u32) & 1;
        crc = crc >> 1 ^ if bit != 0 { 0x82F6_3B78 } else { 0 };
    }
    crc as u64
}

// ---- Vector instructions on the host ----
//
// Most SSE instructions work on each 64-bit half of a register on its own, or
// combine two halves into one. A short piece of host code then computes a half
// with the very instruction that the guest uses.

// How the arguments form the operands
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum Shape {
    // The first argument is a half of the destination, the second one of the
    // source
    Half,
    // The two arguments are the halves of both operands
    Join,
    // They are the halves of the destination, and the third argument is the
    // lower half of the source
    Index,
    // The same, for the upper half of the result
    IndexHigh,
    // The third argument is a half of XMM0, which the instruction reads
    Blend,
    // The stub takes a pointer to `Whole` instead
    Whole,
}

// Operands and results of the few instructions that need whole registers
#[derive(Clone, Copy)]
#[repr(C, align(16))]
struct Whole {
    first: u128,
    second: u128,
    rax: u64,
    rdx: u64,
    rcx: u64,
    flags: u64,
}

// Run such an instruction. `info` holds the numbers of both registers and what
// becomes of the result: 0 for the first register, 1 for RCX with the flags, and
// 2 for XMM0 with the flags. `wide` tells whether string lengths have 64 bits.
pub fn run_whole(emu: &mut Emulator, [function, info, wide]: [u64; 3]) -> Result<(), EmuExit> {
    let (first, second, result) = (info as usize & 0xFF, info as usize >> 8 & 0xFF, info >> 16);
    // SAFETY: the front end passes a stub of the shape `Whole`
    let function: extern "C" fn(&mut Whole) = unsafe { std::mem::transmute(function as usize) };
    // The stub reads the lengths from EAX and EDX, and lengths beyond 16 act like
    // 16
    let length = |val: u64| if wide != 0 { (val as i64).clamp(-16, 16) as u64 } else { val };
    let mut whole = Whole {
        first: emu.vector_register(first), second: emu.vector_register(second),
        rax: length(emu.regs.get(0)), rdx: length(emu.regs.get(2)),
        rcx: 0, flags: 0,
    };
    let inputs = whole;
    let mut mxcsr = emu.regs.get(MXCSR);
    crate::il::fp::with_env(&mut mxcsr, || function(&mut whole));
    emu.regs.set(MXCSR, mxcsr);
    if result == 0 {
        emu.set_vector_register(first, whole.first);
        return Ok(());
    }

    // A string comparison ignores what lies behind the end of either string.
    // Other values in the place of the undefined bits show whether they matter.
    let undef = |slot: usize| emu.taint.get(slot);
    let pair = |reg: usize| (undef(FP + 2 * reg + 1) as u128) << 64 | undef(FP + 2 * reg) as u128;
    let masks = (pair(first), pair(second), undef(0), undef(2));
    let mut open = (0, 0, 0);
    let mut origin = 0;
    if emu.taint.any() && masks != (0, 0, 0, 0) {
        let slots = [FP + 2 * first, FP + 2 * first + 1, FP + 2 * second, FP + 2 * second + 1, 0, 2];
        origin = slots.into_iter().find(|&slot| undef(slot) != 0).map_or(0, |slot| emu.taint.origin(slot));
        for fill in [0, !0u128] {
            let mut other = Whole {
                first: inputs.first & !masks.0 | fill & masks.0, second: inputs.second & !masks.1 | fill & masks.1,
                rax: inputs.rax & !masks.2 | fill as u64 & masks.2, rdx: inputs.rdx & !masks.3 | fill as u64 & masks.3,
                ..inputs
            };
            function(&mut other);
            open.0 |= other.first ^ whole.first;
            open.1 |= other.rcx ^ whole.rcx;
            open.2 |= (other.flags ^ whole.flags) & eflags::ALL;
        }
    }
    let mut finish = |slot: usize, val: u64, undef: u64| {
        emu.regs.set(slot, val);
        emu.taint.set(slot, undef, origin);
    };
    if result == 1 {
        finish(1, whole.rcx, open.1);
    } else {
        finish(FP, whole.first as u64, open.0 as u64);
        finish(FP + 1, (whole.first >> 64) as u64, (open.0 >> 64) as u64);
    }
    finish(CC_OP, 0, 0);
    finish(CC_A, whole.flags & eflags::ALL, open.2);
    Ok(())
}

// An opcode with its mandatory prefix (0, 0x66, 0xF2 or 0xF3), its map (0x0F,
// 0x38 or 0x3A) and its immediate operand
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct Key {
    pub shape: Shape,
    pub prefix: u8,
    pub map: u8,
    pub opcode: u8,
    pub imm: Option<u8>,
}

struct Stubs {
    pages: CodePages,
    used: usize,
    known: HashMap<Key, usize>,
}

static STUBS: LazyLock<Mutex<Stubs>> = LazyLock::new(|| {
    Mutex::new(Stubs { pages: CodePages::new(1 << 20), used: 0, known: HashMap::new() })
});

pub fn stub(key: Key) -> Function {
    let mut stubs = STUBS.lock().unwrap();
    let stubs = &mut *stubs;
    let at = *stubs.known.entry(key).or_insert_with(|| {
        // movq from RDI, RSI and RDX to a register, and its lower half to the upper
        let load = |to: u8, from: u8| vec![0x66, 0x48, 0x0F, 0x6E, 0xC0 | to << 3 | from];
        let join = |to: u8, with: u8| vec![0x66, 0x0F, 0x6C, 0xC0 | to << 3 | with];
        let (first, second, third) = (7, 6, 2);
        let (mut code, modrm) = match key.shape {
            Shape::Half => ([load(0, first), load(1, second), join(0, 0), join(1, 1)].concat(), 0xC1),
            Shape::Join => ([load(0, first), load(1, second), join(0, 1)].concat(), 0xC0),
            Shape::Index | Shape::IndexHigh => {
                ([load(0, first), load(1, second), join(0, 1), load(1, third)].concat(), 0xC1)
            }
            Shape::Blend => ([load(0, third), load(1, first), load(2, second)].concat(), 0xCA),
            // movdqu xmm0, [rdi]; movdqu xmm1, [rdi + 16]; mov rax, [rdi + 32];
            // mov rdx, [rdi + 40]
            Shape::Whole => (vec![
                0xF3, 0x0F, 0x6F, 0x07, 0xF3, 0x0F, 0x6F, 0x4F, 0x10, 0x48, 0x8B, 0x47, 0x20, 0x48, 0x8B, 0x57, 0x28,
            ], 0xC1),
        };
        if key.prefix != 0 { code.push(key.prefix); }
        code.push(0x0F);
        if key.map != 0x0F { code.push(key.map); }
        code.extend([key.opcode, modrm]);
        code.extend(key.imm);
        // psrldq xmm0, 8
        if key.shape == Shape::IndexHigh { code.extend([0x66, 0x0F, 0x73, 0xD8, 8]); }
        if key.shape == Shape::Whole {
            // movdqu [rdi], xmm0; mov [rdi + 48], rcx; pushfq; pop [rdi + 56]
            code.extend([0xF3, 0x0F, 0x7F, 0x07, 0x48, 0x89, 0x4F, 0x30, 0x9C, 0x8F, 0x47, 0x38]);
        } else {
            // movq rax, xmm0 or xmm1
            code.extend([0x66, 0x48, 0x0F, 0x7E, if key.shape == Shape::Blend { 0xC8 } else { 0xC0 }]);
        }
        code.push(0xC3);
        let at = stubs.used;
        assert!(at + code.len() <= stubs.pages.len, "too many kinds of vector instructions");
        // SAFETY: the bytes lie inside the pages, and no one uses them yet
        unsafe { std::ptr::copy_nonoverlapping(code.as_ptr(), stubs.pages.write.add(at), code.len()); }
        stubs.used = (at + code.len()).next_multiple_of(16);
        at
    });
    // SAFETY: the code follows the calling convention of `Function`, and the
    // pages live as long as the process
    unsafe { std::mem::transmute(stubs.pages.exec.add(at)) }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stubs_compute_halves() {
        let key = |shape, opcode| Key { shape, prefix: 0x66, map: 0x0F, opcode, imm: None };
        // pmaddwd, packuswb
        assert_eq!(stub(key(Shape::Half, 0xF5))(0x0001_0002_0003_0004, 0x0005_0006_0007_0008, 0), 0x0000_0011_0000_0035);
        assert_eq!(stub(key(Shape::Join, 0x67))(0x0001_0002_0100_FFFF, 0x0003_0004_0005_0006, 0), 0x0304_0506_0102_FF00);
    }

    #[test]
    fn rotations_pass_through_the_carry() {
        assert_eq!(rotate_carry(0x80, 1 | 8 << 8 | 1 << 16, 0), 0);
        assert_eq!(rotate_carry(0x80, 1 | 8 << 8 | 1 << 16 | 1 << 17, 0), 1);
        assert_eq!(rotate_carry(0x01, 9 | 8 << 8, 1), 0x01);
    }
}
