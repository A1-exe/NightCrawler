// AArch64 front end: the base instruction set of ARMv8, atomics of ARMv8.1,
// floating point and vectors.

use crate::arm::{fp, neon};
use crate::emu::{EmuExit, Emulator};
use crate::il::fp::INT_ARM;
use crate::il::{mask, sext, slots, Builder, Code, Equality, Helper, Stop, Val, KEEP_MODE};
use crate::lift::nzcv::Flags;
use crate::lift::{fetch, FrontEnd};
use crate::machine::{self, NOWHERE};
use crate::mmu::VirtAddr;
use crate::state::{FP, FPCR, FPSR, MODE, NEXT_PC, RESERVED, RESERVED_SIZE, TLS};

const SP: usize = 31;

pub struct Aarch64 {
    flags: Flags,
    mode: u64,
    // Whether the code runs with the rights of a kernel
    kernel: bool,
    // Rule for results that are no number
    nan: u64,
    nan_kind: u64,
}

fn field(instr: u32, low: u32, count: u32) -> u32 { instr >> low & ((1 << count) - 1) }
fn signed(instr: u32, low: u32, count: u32) -> u64 { sext(field(instr, low, count) as u64, count as u8) }

// Constant of the bitwise instructions
fn bitmask(n: u32, immr: u32, imms: u32, w: u8) -> Option<u64> {
    let len = (n << 6 | !imms & 0x3F).checked_ilog2()?;
    if len < 1 { return None; }
    let size = 1u32 << len;
    if size > w as u32 { return None; }
    let (s, r) = (imms & (size - 1), immr & (size - 1));
    if s == size - 1 { return None; }
    let ones = mask(s as u8 + 1);
    let element = if r == 0 { ones } else { (ones >> r | ones << (size - r)) & mask(size as u8) };
    Some((0..w as u32).step_by(size as usize).fold(0, |acc, at| acc | element << at))
}

// Helpers: registers that the IL has no slot for, and everything rare

fn read_system(emu: &mut Emulator, [register, rt, _]: [u64; 3]) -> Result<(), EmuExit> {
    let val = match register {
        // An external snapshot has its own clock and its own numbers, except for the
        // sizes of cache lines
        _ if emu.machine.is_some() && !matches!(register, 0x5A20 | 0x5A21 | 0x5801 | machine::ZERO_SIZE) => emu.control(register)?,
        // CNTVCT_EL0 and CNTFRQ_EL0: a clock of 1 GHz
        0x5F02 => emu.instret,
        0x5F00 => 1_000_000_000,
        // FPCR and FPSR
        0x5A20 => emu.regs.get(FPCR),
        0x5A21 => fp::status(emu),
        // CTR_EL0: cache lines of 64 bytes. DCZID_EL0: no DC ZVA.
        0x5801 => 0x8444_C004,
        0x5807 => 0x10,
        // TPIDRRO_EL0
        0x5E83 => 0,
        _ => return Err(emu.illegal(0xD538_0000 | (register as u32) << 5 | rt as u32)),
    };
    if rt != 31 { emu.set_gpr(rt as usize, val); }
    Ok(())
}

fn write_system(emu: &mut Emulator, [register, rt, _]: [u64; 3]) -> Result<(), EmuExit> {
    let val = if rt == 31 { 0 } else { emu.regs.get(rt as usize) };
    match register {
        0x5A20 => fp::set_control(emu, val),
        0x5A21 => fp::set_status(emu, val),
        _ if emu.machine.is_some() => emu.set_control(register, val)?,
        _ => return Err(emu.illegal(0xD518_0000 | (register as u32) << 5 | rt as u32)),
    }
    Ok(())
}

// DC ZVA. Programs that ask DCZID_EL0 never use it, but a program from a snapshot
// may have asked another processor.
fn zero_block(emu: &mut Emulator, [rt, ..]: [u64; 3]) -> Result<(), EmuExit> {
    let size = emu.control.get(machine::ZERO_SIZE).map_or(64, |words| 4 << (words & 15));
    let start = if rt == 31 { 0 } else { emu.regs.get(rt as usize) } & !(size - 1);
    for at in (start..start + size).step_by(8) { emu.memory.write(VirtAddr(at as usize), 0u64)?; }
    Ok(())
}

fn run_neon(emu: &mut Emulator, [instr, ..]: [u64; 3]) -> Result<(), EmuExit> { emu.run_neon(instr as u32) }

fn run_neon_memory(emu: &mut Emulator, [instr, ..]: [u64; 3]) -> Result<(), EmuExit> {
    let instr = instr as u32;
    let rn = field(instr, 5, 5) as usize;
    emu.run_neon_memory(instr, emu.regs.get(rn))
}

// Exclusive and compare-and-swap operations on pairs of registers
fn run_pair(emu: &mut Emulator, [instr, ..]: [u64; 3]) -> Result<(), EmuExit> {
    let instr = instr as u32;
    let reg = |low| field(instr, low, 5) as usize;
    let (rs, rt2, rn, rt) = (reg(16), reg(10), reg(5), reg(0));
    let half = if instr >> 30 & 1 != 0 { 8 } else { 4 };
    let addr = emu.regs.get(rn);
    if addr % (2 * half as u64) != 0 { return Err(EmuExit::Misaligned(VirtAddr(addr as usize))); }
    let get = |emu: &Emulator, reg: usize| if reg == 31 { 0 } else { emu.regs.get(reg) & mask(half as u8 * 8) };
    let at = |i: usize| VirtAddr(addr as usize + i * half);
    let load = |emu: &Emulator| -> Result<(u64, u64), EmuExit> {
        Ok((emu.memory.read_sized(at(0), half)?, emu.memory.read_sized(at(1), half)?))
    };
    let store = |emu: &mut Emulator, low: u64, high: u64| -> Result<(), EmuExit> {
        emu.memory.store_from(at(0), &low.to_le_bytes()[..half])?;
        Ok(emu.memory.store_from(at(1), &high.to_le_bytes()[..half])?)
    };
    let put = |emu: &mut Emulator, reg: usize, val: u64| if reg != 31 { emu.set_gpr(reg, val) };
    if instr >> 22 & 1 != 0 {
        let (low, high) = load(emu)?;
        put(emu, rt, low);
        put(emu, rt2, high);
        emu.regs.set(RESERVED, addr);
        emu.regs.set(RESERVED_SIZE, 2 * half as u64);
    } else {
        let held = emu.regs.get(RESERVED) == addr && emu.regs.get(RESERVED_SIZE) == 2 * half as u64;
        if held {
            let (low, high) = (get(emu, rt), get(emu, rt2));
            store(emu, low, high)?;
        }
        emu.regs.set(RESERVED, !0);
        put(emu, rs, !held as u64);
    }
    Ok(())
}

fn run_casp(emu: &mut Emulator, [instr, ..]: [u64; 3]) -> Result<(), EmuExit> {
    let instr = instr as u32;
    let reg = |low| field(instr, low, 5) as usize;
    let (rs, rn, rt) = (reg(16), reg(5), reg(0));
    let half = if instr >> 30 & 1 != 0 { 8usize } else { 4 };
    let addr = emu.regs.get(rn);
    if addr % (2 * half as u64) != 0 { return Err(EmuExit::Misaligned(VirtAddr(addr as usize))); }
    let m = mask(half as u8 * 8);
    let get = |emu: &Emulator, reg: usize| if reg == 31 { 0 } else { emu.regs.get(reg) & m };
    let at = |i: usize| VirtAddr(addr as usize + i * half);
    let old = [emu.memory.read_sized(at(0), half)?, emu.memory.read_sized(at(1), half)?];
    if old == [get(emu, rs), get(emu, rs + 1)] {
        for i in 0..2 { emu.memory.store_from(at(i), &get(emu, rt + i).to_le_bytes()[..half])?; }
    }
    for i in 0..2 { if rs + i != 31 { emu.set_gpr(rs + i, old[i]); } }
    Ok(())
}

extern "C" fn crc32(a: u64, b: u64, kind: u64) -> u64 {
    let (size, castagnoli) = (8 << (kind & 3), kind & 4 != 0);
    let polynomial = if castagnoli { 0x82F6_3B78u32 } else { 0xEDB8_8320 };
    let mut crc = a as u32;
    for i in 0..size {
        let bit = (crc ^ (b >> i) as u32) & 1;
        crc = crc >> 1 ^ if bit != 0 { polynomial } else { 0 };
    }
    crc as u64
}

// ARM divides by zero without a fault
pub fn divide(b: &mut Builder, code: Code, w: u8, x: Val, y: Val) -> Val {
    super::check_divisor(b, w, y);
    let result = b.alu(code, w, x, y);
    let (zero, none) = (b.alu_c(Code::Eq, w, y, 0), b.c(0));
    b.select(zero, none, result)
}

// Reverse the order of the bits
pub fn reverse_bits(b: &mut Builder, w: u8, x: Val) -> Val {
    let mut x = b.un(Code::Bswap, w, x);
    for (n, m) in [(4, 0x0F0F_0F0F_0F0F_0F0Fu64), (2, 0x3333_3333_3333_3333), (1, 0x5555_5555_5555_5555)] {
        let m = m & mask(w);
        let (high, low) = (b.shr(w, x, n), b.and_c(x, m));
        let (high, low) = (b.and_c(high, m), b.shl(w, low, n));
        x = b.or(high, low);
    }
    x
}

impl Aarch64 {
    pub fn new(emu: &Emulator, mode: u64) -> Self {
        let (nan, nan_kind) = fp::nan_rules(mode);
        Self { flags: Flags::new(), mode, kernel: emu.privileged(), nan, nan_kind }
    }

    // General register, where 31 reads as zero
    fn x(&self, b: &mut Builder, reg: u32) -> Val {
        if reg == 31 { b.c(0) } else { b.get(reg as usize) }
    }

    fn xw(&self, b: &mut Builder, w: u8, reg: u32) -> Val {
        let val = self.x(b, reg);
        b.zext(w, val)
    }

    // The same, where 31 is the stack pointer
    fn x_sp(&self, b: &mut Builder, reg: u32) -> Val { b.get(reg as usize) }

    fn set_x(&self, b: &mut Builder, reg: u32, val: Val) {
        if reg != 31 { b.set(reg as usize, val); }
    }

    fn set_sp(&self, b: &mut Builder, val: Val) {
        let old = b.get(SP);
        // A lower stack pointer opens a new frame
        b.push(Code::Forget, 64, val, old, 0, 0);
        b.set(SP, val);
    }

    fn set_x_sp(&self, b: &mut Builder, reg: u32, val: Val) {
        if reg == 31 { self.set_sp(b, val); } else { b.set(reg as usize, val); }
    }

    fn shifted(&self, b: &mut Builder, w: u8, reg: u32, kind: u32, amount: u32) -> Val {
        let val = self.xw(b, w, reg);
        let code = [Code::Shl, Code::Shr, Code::Sar, Code::Ror][kind as usize];
        b.alu_c(code, w, val, amount as u64)
    }

    fn extended(&self, b: &mut Builder, reg: u32, option: u32, amount: u32) -> Val {
        let val = self.x(b, reg);
        let from = 8 << (option & 3);
        let val = if option & 4 != 0 { b.sext(from, 64, val) } else { b.zext(from, val) };
        b.shl(64, val, amount as u64)
    }

    // ---- Integer instructions ----

    fn immediate(&mut self, b: &mut Builder, instr: u32, pc: u64) -> bool {
        let w = if instr >> 31 != 0 { 64 } else { 32 };
        let (rd, rn, opc) = (field(instr, 0, 5), field(instr, 5, 5), field(instr, 29, 2));
        match field(instr, 23, 3) {
            0 | 1 => {
                // ADR, ADRP
                let offset = sext((field(instr, 5, 19) << 2 | field(instr, 29, 2)) as u64, 21);
                let target = if instr >> 31 == 0 { pc.wrapping_add(offset) } else { (pc & !0xFFF).wrapping_add(offset << 12) };
                let val = b.c(target);
                self.set_x(b, rd, val);
            }
            2 => {
                // ADD, SUB
                let imm = (field(instr, 10, 12) as u64) << (12 * field(instr, 22, 1));
                let base = self.x_sp(b, rn);
                let base = b.zext(w, base);
                let y = b.c(imm);
                let result = if opc & 2 == 0 { b.add(w, base, y) } else { b.sub(w, base, y) };
                if opc & 1 != 0 {
                    if opc & 2 == 0 { self.flags.add(b, w, base, y) } else { self.flags.sub(b, w, base, y) }
                    self.set_x(b, rd, result);
                } else if rd == 31 && rn == 31 && opc == 0 {
                    b.set(SP, result);
                } else {
                    self.set_x_sp(b, rd, result);
                }
            }
            4 => {
                let n = field(instr, 22, 1);
                if w == 32 && n != 0 { return false; }
                let Some(imm) = bitmask(n, field(instr, 16, 6), field(instr, 10, 6), w) else { return false };
                let (x, y) = (self.xw(b, w, rn), b.c(imm));
                let result = match opc {
                    0 | 3 => b.and(x, y),
                    1 => b.or(x, y),
                    _ => b.xor(x, y),
                };
                if opc == 3 {
                    self.flags.logic(b, w, result);
                    self.set_x(b, rd, result);
                } else {
                    self.set_x_sp(b, rd, result);
                }
            }
            5 => {
                // MOVN, MOVZ, MOVK
                let shift = field(instr, 21, 2) * 16;
                if w == 32 && shift > 16 || opc == 1 { return false; }
                let imm = (field(instr, 5, 16) as u64) << shift;
                let val = match opc {
                    0 => b.c(!imm & mask(w)),
                    2 => b.c(imm),
                    _ => {
                        let old = self.xw(b, w, rd);
                        let kept = b.and_c(old, !(0xFFFF << shift));
                        let imm = b.c(imm);
                        b.or(kept, imm)
                    }
                };
                self.set_x(b, rd, val);
            }
            6 => return self.bitfield(b, instr, w),
            7 => {
                // EXTR
                let (n, amount) = (field(instr, 22, 1), field(instr, 10, 6));
                if opc != 0 || field(instr, 21, 1) != 0 || n != (w == 64) as u32 || w == 32 && amount > 31 { return false; }
                let (high, low) = (self.xw(b, w, rn), self.xw(b, w, field(instr, 16, 5)));
                let result = if amount == 0 { low } else if field(instr, 16, 5) == rn { b.alu_c(Code::Ror, w, low, amount as u64) } else {
                    let (low, high) = (b.shr(w, low, amount as u64), b.shl(w, high, (w as u32 - amount) as u64));
                    b.or(low, high)
                };
                self.set_x(b, rd, result);
            }
            _ => return false,
        }
        true
    }

    // SBFM, BFM, UBFM
    fn bitfield(&mut self, b: &mut Builder, instr: u32, w: u8) -> bool {
        let (rd, rn, opc) = (field(instr, 0, 5), field(instr, 5, 5), field(instr, 29, 2));
        let (r, s) = (field(instr, 16, 6), field(instr, 10, 6));
        if opc == 3 || field(instr, 22, 1) != (w == 64) as u32 || w == 32 && (r > 31 || s > 31) { return false; }
        let x = self.xw(b, w, rn);
        let bits = w as u32;
        let (from, to, count) = if s >= r { (r, 0, s - r + 1) } else { (0, bits - r, s + 1) };
        let (r_mask, count) = (mask(count as u8), count as u8);
        let result = match opc {
            0 => {
                // Shift the field to the top and back, so that its sign spreads
                let up = b.shl(w, x, (bits - from - count as u32) as u64);
                b.alu_c(Code::Sar, w, up, (bits - to - count as u32) as u64)
            }
            2 => {
                let low = b.shr(w, x, from as u64);
                let part = b.and_c(low, r_mask);
                b.shl(w, part, to as u64)
            }
            _ => {
                let low = b.shr(w, x, from as u64);
                let part = b.and_c(low, r_mask);
                let part = b.shl(w, part, to as u64);
                let old = self.xw(b, w, rd);
                let kept = b.and_c(old, !(r_mask << to) & mask(w));
                b.or(kept, part)
            }
        };
        self.set_x(b, rd, result);
        true
    }

    fn register(&mut self, b: &mut Builder, instr: u32) -> bool {
        let w = if instr >> 31 != 0 { 64 } else { 32 };
        let (rd, rn, rm) = (field(instr, 0, 5), field(instr, 5, 5), field(instr, 16, 5));
        let opc = field(instr, 29, 2);
        let amount = field(instr, 10, 6);
        match (field(instr, 24, 5), field(instr, 21, 3)) {
            (0b01010, _) => {
                // Bitwise operations
                if w == 32 && amount > 31 { return false; }
                let x = self.xw(b, w, rn);
                let mut y = self.shifted(b, w, rm, field(instr, 22, 2), amount);
                if field(instr, 21, 1) != 0 { y = b.not(w, y); }
                let result = match opc {
                    0 | 3 => b.and(x, y),
                    1 => b.or(x, y),
                    _ => b.xor(x, y),
                };
                if opc == 3 { self.flags.logic(b, w, result); }
                self.set_x(b, rd, result);
            }
            (0b01011, kind) => {
                let (x, y) = if kind & 1 == 0 {
                    let shift = field(instr, 22, 2);
                    if shift == 3 || w == 32 && amount > 31 { return false; }
                    (self.xw(b, w, rn), self.shifted(b, w, rm, shift, amount))
                } else {
                    let amount = amount & 7;
                    if kind != 1 || amount > 4 { return false; }
                    let x = self.x_sp(b, rn);
                    let y = self.extended(b, rm, field(instr, 13, 3), amount);
                    (b.zext(w, x), b.zext(w, y))
                };
                let result = if opc & 2 == 0 { b.add(w, x, y) } else { b.sub(w, x, y) };
                if opc & 1 != 0 {
                    if opc & 2 == 0 { self.flags.add(b, w, x, y) } else { self.flags.sub(b, w, x, y) }
                    self.set_x(b, rd, result);
                } else if kind & 1 != 0 {
                    self.set_x_sp(b, rd, result);
                } else {
                    self.set_x(b, rd, result);
                }
            }
            (0b11010, 0) if amount == 0 => {
                // ADC, SBC
                let x = self.xw(b, w, rn);
                let mut y = self.xw(b, w, rm);
                if opc & 2 != 0 { y = b.not(w, y); }
                let carry = self.flags.carry(b);
                let result = if opc & 1 != 0 { self.flags.add_carry(b, w, x, y, carry) } else {
                    let sum = b.add(w, x, y);
                    b.add(w, sum, carry)
                };
                self.set_x(b, rd, result);
            }
            (0b11010, 2) if opc & 1 != 0 && field(instr, 10, 1) == 0 && field(instr, 4, 1) == 0 => {
                // CCMN, CCMP
                let x = self.xw(b, w, rn);
                let y = if field(instr, 11, 1) != 0 { b.c(rm as u64) } else { self.xw(b, w, rm) };
                let holds = self.flags.holds(b, field(instr, 12, 4));
                self.flags.conditional(b, holds, opc & 2 != 0, w, x, y, instr & 15);
            }
            (0b11010, 4) if opc & 1 == 0 && field(instr, 11, 1) == 0 => {
                // CSEL, CSINC, CSINV, CSNEG
                let (x, mut y) = (self.xw(b, w, rn), self.xw(b, w, rm));
                if opc & 2 != 0 { y = b.not(w, y); }
                if field(instr, 10, 1) != 0 { y = b.add_c(w, y, 1); }
                let holds = self.flags.holds(b, field(instr, 12, 4));
                let result = b.select(holds, x, y);
                self.set_x(b, rd, result);
            }
            (0b11010, 6) => {
                let opcode = amount;
                if opc == 2 && rm == 0 { return self.one_source(b, instr, w, opcode); }
                if opc != 0 { return false; }
                let (x, y) = (self.xw(b, w, rn), self.xw(b, w, rm));
                let result = match opcode {
                    2 => divide(b, Code::DivU, w, x, y),
                    3 => divide(b, Code::DivS, w, x, y),
                    8 => b.alu(Code::Shl, w, x, y),
                    9 => b.alu(Code::Shr, w, x, y),
                    10 => b.alu(Code::Sar, w, x, y),
                    11 => b.alu(Code::Ror, w, x, y),
                    16..=23 if (opcode & 3 == 3) == (w == 64) => {
                        let y = self.x(b, rm);
                        let kind = b.c(opcode as u64 & 7);
                        b.call(crc32, x, y, kind)
                    }
                    _ => return false,
                };
                self.set_x(b, rd, result);
            }
            (0b11011, kind) if opc == 0 => {
                // Multiplications with an addend
                let (subtract, ra) = (field(instr, 15, 1) != 0, field(instr, 10, 5));
                let product = match kind {
                    0 => {
                        let (x, y) = (self.x(b, rn), self.x(b, rm));
                        b.alu(Code::Mul, w, x, y)
                    }
                    1 | 5 if w == 64 => {
                        let (x, y) = (self.x(b, rn), self.x(b, rm));
                        let (x, y) = if kind == 1 { (b.sext(32, 64, x), b.sext(32, 64, y)) } else { (b.zext(32, x), b.zext(32, y)) };
                        b.alu(Code::Mul, 64, x, y)
                    }
                    2 | 6 if w == 64 && !subtract => {
                        let (x, y) = (self.x(b, rn), self.x(b, rm));
                        let high = b.alu(if kind == 2 { Code::MulHS } else { Code::MulHU }, 64, x, y);
                        self.set_x(b, rd, high);
                        return true;
                    }
                    _ => return false,
                };
                let addend = self.xw(b, w, ra);
                let result = if subtract { b.sub(w, addend, product) } else if ra == 31 { product } else { b.add(w, addend, product) };
                self.set_x(b, rd, result);
            }
            _ => return false,
        }
        true
    }

    fn one_source(&mut self, b: &mut Builder, instr: u32, w: u8, opcode: u32) -> bool {
        let x = self.xw(b, w, field(instr, 5, 5));
        let result = match opcode {
            0 => reverse_bits(b, w, x),
            1 => {
                // REV16
                let m = 0x00FF_00FF_00FF_00FF & mask(w);
                let (high, low) = (b.shr(w, x, 8), b.and_c(x, m));
                let (high, low) = (b.and_c(high, m), b.shl(w, low, 8));
                b.or(high, low)
            }
            2 if w == 64 => {
                // REV32
                let swapped = b.un(Code::Bswap, 64, x);
                b.alu_c(Code::Ror, 64, swapped, 32)
            }
            2 | 3 if (opcode == 3) == (w == 64) => b.un(Code::Bswap, w, x),
            4 => b.un(Code::Clz, w, x),
            5 => {
                // CLS counts the bits behind the top one that equal it
                let sign = b.alu_c(Code::Sar, w, x, w as u64 - 1);
                let same = b.xor(x, sign);
                let count = b.un(Code::Clz, w, same);
                b.add_c(w, count, !0)
            }
            _ => return false,
        };
        self.set_x(b, field(instr, 0, 5), result);
        true
    }

    // ---- Branches and system instructions ----

    fn branch(&mut self, b: &mut Builder, instr: u32, pc: u64) -> Option<u64> {
        let next = pc.wrapping_add(4);
        let rt = field(instr, 0, 5);
        match field(instr, 25, 6) {
            0b001010 | 0b001011 => {
                // B, BL
                if instr >> 31 != 0 { b.set_c(30, next); }
                return Some(pc.wrapping_add(signed(instr, 0, 26) << 2));
            }
            0b011010 => {
                // CBZ, CBNZ
                let w = if instr >> 31 != 0 { 64 } else { 32 };
                let x = self.xw(b, w, rt);
                let taken = b.alu_c(if field(instr, 24, 1) == 0 { Code::Eq } else { Code::Ne }, w, x, 0);
                let test = b.value_profile.then(|| Equality { w, x, y: b.c(0), gate: None });
                b.branch_on(taken, pc.wrapping_add(signed(instr, 5, 19) << 2), next, test);
            }
            0b011011 => {
                // TBZ, TBNZ
                let x = self.x(b, rt);
                let bit = b.and_c(x, 1 << (field(instr, 31, 1) << 5 | field(instr, 19, 5)));
                let taken = b.alu_c(if field(instr, 24, 1) == 0 { Code::Eq } else { Code::Ne }, 64, bit, 0);
                b.branch(taken, pc.wrapping_add(signed(instr, 5, 14) << 2), next);
            }
            0b101010 if instr >> 31 == 0 && field(instr, 24, 1) == 0 && field(instr, 4, 1) == 0 => {
                let target = pc.wrapping_add(signed(instr, 5, 19) << 2);
                if instr & 15 >= 14 { return Some(target); }
                let holds = self.flags.holds(b, instr & 15);
                // B.EQ and B.NE
                let test = (instr & 14 == 0 && b.value_profile).then(|| self.flags.equality(b));
                b.branch_on(holds, target, next, test);
            }
            0b101011 if instr >> 31 != 0 && instr & 0x1F_FC1F == 0x1F_0000 => {
                let kind = field(instr, 21, 4);
                if kind == 4 && self.kernel {
                    // ERET
                    b.stop(Stop::Leave, 0);
                    return Some(next);
                }
                if kind > 2 { return None; }
                let target = self.x(b, field(instr, 5, 5));
                if kind == 1 { b.set_c(30, next); }
                b.jump_to(target);
            }
            _ => return self.system(b, instr, next).then_some(next),
        }
        Some(next)
    }

    // Instructions that only a kernel may run. Returns whether this is one of them.
    fn kernel_system(&mut self, b: &mut Builder, instr: u32) -> bool {
        // HVC and SMC
        if instr >> 24 == 0xD4 && matches!(instr & 0xE0_001F, 2 | 3) {
            b.stop(Stop::Leave, 0);
            return true;
        }
        if instr >> 22 != 0xD500_0000 >> 22 { return false; }
        let (op0, op1, op2) = (field(instr, 19, 2), field(instr, 16, 3), field(instr, 5, 3));
        let (crn, crm) = (field(instr, 12, 4), field(instr, 8, 4) as u64);
        let mut change = |id: u64, bits: u64, set: bool| {
            machine::call(b, machine::change_control, [id, NOWHERE, bits | (set as u64) << 63], 0, 0);
        };
        match (field(instr, 21, 1), op0, crn) {
            // MSR with a constant, which addresses a few bits of the state
            (0, 0, 4) => match (op1, op2) {
                (0, 0..=2) => return false,
                (3, 6 | 7) => change(machine::DAIF, crm << 6, op2 == 6),
                (0, 4) => change(machine::PAN, 1 << 22, crm & 1 != 0),
                (0, 5) => b.stop(Stop::Leave, 0),
                _ => {}
            },
            // WFI waits for an interrupt
            (0, 0, 2) if instr == 0xD503_207F => b.stop(Stop::Leave, 0),
            // AT asks for the page tables. The other instructions of this group
            // concern caches.
            (0, 1, 7) if crm >> 1 == 4 => b.stop(Stop::Leave, 0),
            (0, 1, 7) if field(instr, 5, 14) == 0x1BA1 => return false,
            (0, 1, 7 | 8 | 9) => {}
            (_, 1, _) => b.stop(Stop::Leave, 0),
            _ => return false,
        }
        true
    }

    fn system(&mut self, b: &mut Builder, instr: u32, next: u64) -> bool {
        if self.kernel && self.kernel_system(b, instr) { return true; }
        match instr >> 24 {
            0xD4 => match instr & 0xE0_001F {
                0x00_0001 => {
                    b.set_c(NEXT_PC, next);
                    b.stop(Stop::Syscall, 0);
                }
                0x20_0000 => b.stop(Stop::Breakpoint, 0),
                _ => return false,
            },
            0xD5 => {
                let rt = field(instr, 0, 5);
                let register = field(instr, 5, 16);
                match field(instr, 20, 4) {
                    0 if instr & 0xFFFF_F01F == 0xD503_201F => {}
                    0 if instr & 0xFFFF_F01F == 0xD503_301F => {
                        // Barriers, and CLREX among them
                        if field(instr, 5, 3) == 2 { b.set_c(RESERVED, !0); }
                    }
                    // Maintenance of caches: the emulator notices changes to
                    // the code on its own
                    0 if matches!(register, 0x5BA9 | 0x5BD1 | 0x5BD9 | 0x5BE1 | 0x5BF1) => {}
                    0 if register == 0x5BA1 => b.helper(Helper {
                        run: zero_block, args: [rt as u64, 0, 0], reads: 0, writes: 0,
                        addresses: if rt == 31 { 0 } else { 1 << rt }, exact: false,
                    }),
                    // MRS and MSR of the thread pointer and the flags
                    3 if register == 0xDE82 => {
                        let val = b.get(TLS);
                        self.set_x(b, rt, val);
                    }
                    1 if register == 0xDE82 => {
                        let val = self.x(b, rt);
                        b.set(TLS, val);
                    }
                    3 if register == 0xDA10 => {
                        let val = self.flags.raw(b);
                        self.set_x(b, rt, val);
                    }
                    1 if register == 0xDA10 => {
                        let val = self.x(b, rt);
                        self.flags.set_raw(b, val);
                    }
                    3 => b.helper(Helper {
                        run: read_system, args: [register as u64 & 0x7FFF, rt as u64, 0], reads: 0,
                        writes: if rt == 31 { 0 } else { 1 << rt }, addresses: 0, exact: false,
                    }),
                    1 => {
                        b.helper(Helper {
                            run: write_system, args: [register as u64 & 0x7FFF, rt as u64, 0],
                            reads: if rt == 31 { 0 } else { 1 << rt }, writes: slots(&[FPCR, FPSR, MODE]), addresses: 0, exact: false,
                        });
                        // The code behind it may follow another rule for NaN
                        b.jump(b.pc.wrapping_add(4), KEEP_MODE);
                    }
                    _ => return false,
                }
            }
            _ => return false,
        }
        true
    }

    // ---- Memory ----

    fn exclusive(&mut self, b: &mut Builder, instr: u32) -> bool {
        let (rt, rn, rt2, rs) = (field(instr, 0, 5), field(instr, 5, 5), field(instr, 10, 5), field(instr, 16, 5));
        let w = 8u8 << (instr >> 30);
        let size = w as u64 / 8;
        let (ordered, load, pair) = (field(instr, 23, 1) != 0, field(instr, 22, 1) != 0, field(instr, 21, 1) != 0);
        let addr = self.x_sp(b, rn);
        if pair && !ordered && instr >> 31 != 0 {
            // LDXP, STXP
            let registers = |list: &[u32]| slots(&list.iter().filter(|&&r| r != 31).map(|&r| r as usize).collect::<Vec<_>>());
            b.helper(Helper {
                run: run_pair, args: [instr as u64, 0, 0], reads: if load { 0 } else { registers(&[rt, rt2]) },
                writes: if load { registers(&[rt, rt2]) } else { registers(&[rs]) } | slots(&[RESERVED, RESERVED_SIZE]),
                addresses: 1 << rn, exact: false,
            });
            return true;
        }
        let offset = b.and_c(addr, size - 1);
        if pair && !ordered {
            // CASP
            if rs & 1 != 0 || rt & 1 != 0 { return false; }
            let registers = |r: u32| slots(&[r as usize, if r == 30 { 30 } else { r as usize + 1 }]);
            b.helper(Helper {
                run: run_casp, args: [instr as u64, 0, 0], reads: registers(rs) | registers(rt), writes: registers(rs),
                addresses: 1 << rn, exact: false,
            });
            return true;
        }
        b.trap(offset, Stop::Misaligned, addr);
        if pair {
            // CAS
            let old = b.load(w, addr);
            let (expected, new) = (self.xw(b, w, rs), self.x(b, rt));
            let new = b.zext(w, new);
            let equal = b.alu(Code::Eq, w, old, expected);
            let val = b.select(equal, new, old);
            b.store(w, addr, val);
            self.set_x(b, rs, old);
            return true;
        }
        match (ordered, load) {
            (_, true) => {
                // LDXR, LDAR
                let val = b.load(w, addr);
                if !ordered {
                    b.set(RESERVED, addr);
                    b.set_c(RESERVED_SIZE, size);
                }
                self.set_x(b, rt, val);
            }
            (true, false) => {
                let val = self.x(b, rt);
                b.store(w, addr, val);
            }
            (false, false) => {
                // STXR writes the old value back if it lost the reservation
                let (held, held_size) = (b.get(RESERVED), b.get(RESERVED_SIZE));
                let (same, fits) = (b.alu(Code::Eq, 64, held, addr), b.alu_c(Code::Eq, 64, held_size, size));
                let holds = b.and(same, fits);
                let old = b.load(w, addr);
                let new = self.xw(b, w, rt);
                let val = b.select(holds, new, old);
                b.store(w, addr, val);
                b.set_c(RESERVED, !0);
                let status = b.flip(holds);
                self.set_x(b, rs, status);
            }
        }
        true
    }

    // Load 64 bits at `offset` inside a larger piece that one instruction reads.
    // String functions let such pieces reach past the end of their buffer.
    fn load_part(&self, b: &mut Builder, w: u8, addr: Val, offset: u32) -> Val {
        b.push(Code::Load, w, addr, 0, 0, offset as u64 + 1)
    }

    // Load `w` bits into a vector register, or store them. The piece that the
    // instruction loads begins `offset` bytes before the address.
    fn vector_transfer(&self, b: &mut Builder, w: u32, reg: u32, addr: Val, load: bool, offset: u32) {
        let slot = FP + 2 * reg as usize;
        if load {
            let low = if w == 128 { self.load_part(b, 64, addr, offset) } else { b.load(w as u8, addr) };
            let high = if w == 128 {
                let next = b.add_c(64, addr, 8);
                self.load_part(b, 64, next, offset + 8)
            } else {
                b.c(0)
            };
            b.set(slot, low);
            b.set(slot + 1, high);
        } else {
            let low = b.get(slot);
            b.store(w.min(64) as u8, addr, low);
            if w == 128 {
                let next = b.add_c(64, addr, 8);
                let high = b.get(slot + 1);
                b.store(64, next, high);
            }
        }
    }

    fn pair(&mut self, b: &mut Builder, instr: u32) -> bool {
        let (rt, rn, rt2) = (field(instr, 0, 5), field(instr, 5, 5), field(instr, 10, 5));
        let (opc, vector, mode, load) = (instr >> 30, field(instr, 26, 1) != 0, field(instr, 23, 2), field(instr, 22, 1) != 0);
        if opc == 3 || !vector && opc == 1 && (!load || mode == 0) { return false; }
        let w = if vector { 32 << opc } else if opc == 2 { 64 } else { 32 };
        let offset = signed(instr, 15, 7).wrapping_mul(w as u64 / 8);
        let base = self.x_sp(b, rn);
        let moved = b.add_c(64, base, offset);
        // Mode 1 moves the base afterwards, mode 3 before
        let addr = if mode == 1 { base } else { moved };
        let writes_back = mode & 1 != 0;
        if writes_back && rn == 31 && !load { b.push(Code::Forget, 64, moved, base, 0, 0); }
        let second = b.add_c(64, addr, w as u64 / 8);
        if vector {
            self.vector_transfer(b, w, rt, addr, load, 0);
            self.vector_transfer(b, w, rt2, second, load, w / 8);
        } else if load {
            let (mut x, mut y) = (self.load_part(b, w as u8, addr, 0), self.load_part(b, w as u8, second, w / 8));
            if opc == 1 { (x, y) = (b.sext(32, 64, x), b.sext(32, 64, y)); }
            self.set_x(b, rt, x);
            self.set_x(b, rt2, y);
        } else {
            let (x, y) = (self.x(b, rt), self.x(b, rt2));
            b.store(w as u8, addr, x);
            b.store(w as u8, second, y);
        }
        if writes_back { b.set(rn as usize, moved); }
        true
    }

    fn single(&mut self, b: &mut Builder, instr: u32) -> bool {
        let (rt, rn) = (field(instr, 0, 5), field(instr, 5, 5));
        let (size, vector, opc) = (instr >> 30, field(instr, 26, 1) != 0, field(instr, 22, 2));
        let scale = if vector && opc & 2 != 0 { if size != 0 { return false; } 4 } else { size };
        let w = 8u32 << scale;
        let base = self.x_sp(b, rn);
        let mut back = None;
        let addr = if field(instr, 24, 1) != 0 {
            b.add_c(64, base, (field(instr, 10, 12) as u64) << scale)
        } else if field(instr, 21, 1) == 0 {
            let moved = b.add_c(64, base, signed(instr, 12, 9));
            match field(instr, 10, 2) {
                1 => {
                    back = Some(moved);
                    base
                }
                3 => {
                    back = Some(moved);
                    moved
                }
                2 if vector => return false,
                _ => moved,
            }
        } else {
            match field(instr, 10, 2) {
                2 => {
                    let option = field(instr, 13, 3);
                    if option & 2 == 0 { return false; }
                    let index = self.extended(b, field(instr, 16, 5), option, if field(instr, 12, 1) != 0 { scale } else { 0 });
                    b.add(64, base, index)
                }
                0 if !vector => return self.atomic(b, instr, w as u8, base),
                _ => return false,
            }
        };
        if vector {
            if back.is_some() && rn == 31 && opc & 1 == 0 { b.push(Code::Forget, 64, back.unwrap(), base, 0, 0); }
            self.vector_transfer(b, w, rt, addr, opc & 1 != 0, 0);
        } else {
            // PRFM
            if size == 3 && opc == 2 { return true; }
            if size == 3 && opc == 3 || size == 2 && opc == 3 { return false; }
            if opc == 0 {
                if let (Some(back), 31) = (back, rn) { b.push(Code::Forget, 64, back, base, 0, 0); }
                let val = self.x(b, rt);
                b.store(w as u8, addr, val);
            } else {
                let val = b.load(w as u8, addr);
                let val = match opc {
                    2 => b.sext(w as u8, 64, val),
                    3 => b.sext(w as u8, 32, val),
                    _ => val,
                };
                self.set_x(b, rt, val);
            }
        }
        if let Some(back) = back { b.set(rn as usize, back); }
        true
    }

    // LDADD and its relatives, SWP and LDAPR
    fn atomic(&mut self, b: &mut Builder, instr: u32, w: u8, addr: Val) -> bool {
        let (rt, rs) = (field(instr, 0, 5), field(instr, 16, 5));
        let (swap, opc) = (field(instr, 15, 1) != 0, field(instr, 12, 3));
        let offset = b.and_c(addr, w as u64 / 8 - 1);
        if swap && opc == 4 && rs == 31 {
            b.trap(offset, Stop::Misaligned, addr);
            let val = b.load(w, addr);
            self.set_x(b, rt, val);
            return true;
        }
        if swap && opc != 0 { return false; }
        b.trap(offset, Stop::Misaligned, addr);
        let old = b.load(w, addr);
        let operand = self.xw(b, w, rs);
        let new = match (swap, opc) {
            (true, _) => operand,
            (_, 0) => b.add(w, old, operand),
            (_, 1) => {
                let keep = b.not(w, operand);
                b.and(old, keep)
            }
            (_, 2) => b.xor(old, operand),
            (_, 3) => b.or(old, operand),
            _ => {
                let less = b.alu(if opc < 6 { Code::LtS } else { Code::LtU }, w, old, operand);
                if opc & 1 == 0 { b.select(less, operand, old) } else { b.select(less, old, operand) }
            }
        };
        b.store(w, addr, new);
        self.set_x(b, rt, old);
        true
    }

    fn memory(&mut self, b: &mut Builder, instr: u32, pc: u64) -> bool {
        match field(instr, 27, 3) {
            0b001 if field(instr, 26, 1) == 0 && field(instr, 24, 1) == 0 => self.exclusive(b, instr),
            0b001 if field(instr, 26, 1) != 0 => self.structures(b, instr),
            0b011 if field(instr, 24, 1) == 0 => {
                // Load from an address near the instruction
                let (opc, vector, rt) = (instr >> 30, field(instr, 26, 1) != 0, field(instr, 0, 5));
                let addr = b.c(pc.wrapping_add(signed(instr, 5, 19) << 2));
                if vector {
                    if opc == 3 { return false; }
                    self.vector_transfer(b, 32 << opc, rt, addr, true, 0);
                } else if opc != 3 {
                    let val = b.load(if opc == 1 { 64 } else { 32 }, addr);
                    let val = if opc == 2 { b.sext(32, 64, val) } else { val };
                    self.set_x(b, rt, val);
                }
                true
            }
            0b101 => self.pair(b, instr),
            0b111 => self.single(b, instr),
            _ => false,
        }
    }

    // LD1 to ST4
    fn structures(&mut self, b: &mut Builder, instr: u32) -> bool {
        let (rt, rn, rm) = (field(instr, 0, 5), field(instr, 5, 5), field(instr, 16, 5));
        let (load, single, back) = (field(instr, 22, 1) != 0, field(instr, 24, 1) != 0, field(instr, 23, 1) != 0);
        if instr >> 31 != 0 || !back && rm != 0 || !single && field(instr, 21, 1) != 0 { return false; }
        let q = field(instr, 30, 1) != 0;
        let opcode = field(instr, 12, 4);
        let whole = match opcode { 0b0010 => 4, 0b0110 => 3, 0b0111 => 1, 0b1010 => 2, _ => 0 };
        let (count, bytes) = if single {
            let replicate = opcode >> 2 == 3;
            let scale = if replicate { field(instr, 10, 2) } else if opcode >> 2 == 2 && field(instr, 10, 2) == 1 { 3 } else { opcode >> 2 };
            let count = ((opcode & 2) | field(instr, 21, 1)) + 1;
            (count, count << scale)
        } else {
            let count = match opcode { 0 | 2 => 4, 4 | 6 => 3, 7 => 1, 8 | 10 => 2, _ => return false };
            (count, count * if q { 16 } else { 8 })
        };
        if single || whole == 0 {
            let registers = neon::vector_slots(rt as usize, count as usize);
            b.helper(Helper {
                run: if back { run_neon_memory_back } else { run_neon_memory }, args: [instr as u64, bytes as u64, 0],
                reads: if load && !single { 0 } else { registers },
                writes: if load { registers } else { 0 } | if back { 1 << rn } else { 0 },
                addresses: 1 << rn | if back && rm != 31 { 1 << rm } else { 0 }, exact: false,
            });
            return true;
        }
        // Plain copies of whole registers
        let base = self.x_sp(b, rn);
        let w = if q { 128 } else { 64 };
        for i in 0..whole {
            let addr = b.add_c(64, base, (i * w / 8) as u64);
            self.vector_transfer(b, w, (rt + i) % 32, addr, load, i * w / 8);
        }
        if back {
            let moved = if rm == 31 { b.add_c(64, base, bytes as u64) } else {
                let index = b.get(rm as usize);
                b.add(64, base, index)
            };
            b.set(rn as usize, moved);
        }
        true
    }

    // ---- Floating point ----

    fn f(&self, b: &mut Builder, w: u8, reg: u32) -> Val {
        let val = b.get(FP + 2 * reg as usize);
        b.zext(w, val)
    }

    fn set_f(&self, b: &mut Builder, reg: u32, val: Val) {
        b.set(FP + 2 * reg as usize, val);
        b.set_c(FP + 2 * reg as usize + 1, 0);
    }

    fn float(&mut self, b: &mut Builder, instr: u32) -> bool {
        let kind = field(instr, 22, 2);
        let (rd, rn, rm) = (field(instr, 0, 5), field(instr, 5, 5), field(instr, 16, 5));
        let w: u8 = match kind { 0 => 32, 1 => 64, 3 => 16, _ => 0 };
        if instr >> 24 & 0x1F == 0x1F {
            // Fused multiplication
            if instr >> 29 != 0 || !matches!(w, 32 | 64) { return false; }
            let (negate, subtract) = (field(instr, 21, 1) != 0, field(instr, 15, 1) != 0);
            let sign = 1u64 << (w - 1);
            let (mut x, y, mut z) = (self.f(b, w, rn), self.f(b, w, rm), self.f(b, w, field(instr, 10, 5)));
            if negate { z = b.alu_c(Code::Xor, 64, z, sign); }
            if negate != subtract { x = b.alu_c(Code::Xor, 64, x, sign); }
            let result = b.fp(Code::FMa, w, x, y, z, self.nan);
            self.set_f(b, rd, result);
            return true;
        }
        if field(instr, 21, 1) == 0 {
            // Conversions with a fixed point
            if field(instr, 29, 1) != 0 || !matches!(w, 32 | 64) { return false; }
            let to: u64 = if instr >> 31 != 0 { 64 } else { 32 };
            let fraction = 64 - field(instr, 10, 6) as u64;
            if to == 32 && fraction > 32 { return false; }
            let (mode, opcode) = (field(instr, 19, 2), field(instr, 16, 3));
            let sign = (opcode & 1 ^ 1) as u64;
            let fields = w as u64 | to << 8 | sign << 19 | fraction << 24;
            match (mode, opcode) {
                (3, 0 | 1) => {
                    let (x, kind) = (self.f(b, w, rn), b.c(fields | 3 << 16));
                    let result = b.call_fp(fp::call_to_int, x, kind, kind);
                    self.set_x(b, rd, result);
                }
                (0, 2 | 3) => {
                    let (x, kind) = (self.xw(b, to as u8, rn), b.c(fields | 5 << 16));
                    let result = b.call_fp(fp::call_from_int, x, kind, kind);
                    self.set_f(b, rd, result);
                }
                _ => return false,
            }
            return true;
        }
        if instr >> 31 != 0 || field(instr, 10, 6) == 0 { return field(instr, 10, 6) == 0 && self.float_integer(b, instr, w); }
        if field(instr, 29, 1) != 0 { return false; }
        match field(instr, 10, 2) {
            0 if field(instr, 12, 1) != 0 => {
                // FMOV with a constant
                if field(instr, 5, 5) != 0 || w == 0 { return false; }
                let val = b.c(neon::float_imm(field(instr, 13, 8) as u64, w));
                self.set_f(b, rd, val);
            }
            0 if field(instr, 13, 1) != 0 => {
                // FCMP, FCMPE
                if !matches!(w, 32 | 64) || field(instr, 14, 2) != 0 || instr & 7 != 0 { return false; }
                let x = self.f(b, w, rn);
                let y = if instr & 8 != 0 { b.c(0) } else { self.f(b, w, rm) };
                self.flags.float(b, w, x, y, instr & 16 != 0);
            }
            0 if field(instr, 14, 1) != 0 => return self.float_unary(b, instr, w),
            1 => {
                // FCCMP, FCCMPE
                if !matches!(w, 32 | 64) { return false; }
                let holds = self.flags.holds(b, field(instr, 12, 4));
                // The comparison must not raise flags unless it happens
                let (x, y, zero) = (self.f(b, w, rn), self.f(b, w, rm), b.c(0));
                let (x, y) = (b.select(holds, x, zero), b.select(holds, y, zero));
                self.flags.float(b, w, x, y, instr & 16 != 0);
                let raw = self.flags.raw(b);
                let given = b.c((instr as u64 & 15) << 28);
                let raw = b.select(holds, raw, given);
                self.flags.set_raw(b, raw);
            }
            2 => {
                if !matches!(w, 32 | 64) { return false; }
                let (x, y) = (self.f(b, w, rn), self.f(b, w, rm));
                let result = match field(instr, 12, 4) {
                    0 => b.fp(Code::FMul, w, x, y, y, self.nan),
                    1 => b.fp(Code::FDiv, w, x, y, y, self.nan),
                    2 => b.fp(Code::FAdd, w, x, y, y, self.nan),
                    3 => b.fp(Code::FSub, w, x, y, y, self.nan),
                    opcode @ 4..=7 => {
                        let kind = b.c(w as u64 | (opcode as u64 & 1 ^ 1) << 8 | (opcode as u64 >> 1 & 1) << 9 | self.nan_kind);
                        b.call_fp(fp::call_min_max, x, y, kind)
                    }
                    8 => {
                        let product = b.fp(Code::FMul, w, x, y, y, self.nan);
                        b.alu_c(Code::Xor, 64, product, 1 << (w - 1))
                    }
                    _ => return false,
                };
                self.set_f(b, rd, result);
            }
            3 => {
                // FCSEL
                if !matches!(w, 32 | 64) { return false; }
                let (x, y) = (self.f(b, w, rn), self.f(b, w, rm));
                let holds = self.flags.holds(b, field(instr, 12, 4));
                let result = b.select(holds, x, y);
                self.set_f(b, rd, result);
            }
            _ => return false,
        }
        true
    }

    fn float_unary(&mut self, b: &mut Builder, instr: u32, w: u8) -> bool {
        let opcode = field(instr, 15, 6);
        let (rd, rn) = (field(instr, 0, 5), field(instr, 5, 5));
        if let 4..=7 = opcode {
            // FCVT
            let to = match opcode & 3 { 0 => 32, 1 => 64, 3 => 16, _ => return false };
            if w == 0 || to == w { return false; }
            let x = self.f(b, w, rn);
            let result = if w >= 32 && to >= 32 { b.fp(Code::FConvert, w, x, x, x, self.nan) } else {
                let kind = b.c(w as u64 | (to as u64) << 8 | self.nan_kind);
                b.call_fp(fp::call_convert, x, kind, kind)
            };
            self.set_f(b, rd, result);
            return true;
        }
        if !matches!(w, 32 | 64) { return false; }
        let x = self.f(b, w, rn);
        let sign = 1u64 << (w - 1);
        let result = match opcode {
            0 => x,
            1 => b.and_c(x, sign - 1),
            2 => b.alu_c(Code::Xor, 64, x, sign),
            3 => b.fp(Code::FSqrt, w, x, x, x, self.nan),
            // FRINTN, P, M, Z, A, X, I
            8..=12 | 14 | 15 => {
                let (mode, exact) = match opcode { 14 => (5, 1), 15 => (5, 0), _ => (opcode as u64 - 8, 0) };
                let kind = b.c(w as u64 | mode << 8 | exact << 11 | self.nan_kind);
                b.call_fp(fp::call_round, x, kind, kind)
            }
            _ => return false,
        };
        self.set_f(b, rd, result);
        true
    }

    // Conversions and moves between numbers and integers
    fn float_integer(&mut self, b: &mut Builder, instr: u32, w: u8) -> bool {
        let (rd, rn) = (field(instr, 0, 5), field(instr, 5, 5));
        let to: u8 = if instr >> 31 != 0 { 64 } else { 32 };
        if field(instr, 29, 1) != 0 { return false; }
        let (mode, opcode) = (field(instr, 19, 2), field(instr, 16, 3));
        match (mode, opcode) {
            (_, 0 | 1) | (0, 4 | 5) => {
                if !matches!(w, 32 | 64) { return false; }
                let x = self.f(b, w, rn);
                let result = if mode == 3 && opcode == 0 {
                    b.fp(Code::FToInt, w, x, x, x, to as u64 | INT_ARM)
                } else {
                    let rounding = if opcode >= 4 { 4 } else { mode as u64 };
                    let sign = (opcode as u64 & 1) ^ 1;
                    let kind = b.c(w as u64 | (to as u64) << 8 | rounding << 16 | sign << 19);
                    b.call_fp(fp::call_to_int, x, kind, kind)
                };
                self.set_x(b, rd, result);
            }
            (0, 2 | 3) => {
                if !matches!(w, 32 | 64) { return false; }
                let x = self.xw(b, to, rn);
                let result = if opcode == 2 { b.fp(Code::FFromInt, to, x, x, x, w as u64) } else if to == 32 {
                    // An unsigned 32-bit integer fits a signed wider one
                    b.fp(Code::FFromInt, 64, x, x, x, w as u64)
                } else {
                    let kind = b.c(w as u64 | 64 << 8 | 5 << 16);
                    b.call_fp(fp::call_from_int, x, kind, kind)
                };
                self.set_f(b, rd, result);
            }
            (0, 6) if w == to => {
                let x = self.f(b, w, rn);
                self.set_x(b, rd, x);
            }
            (0, 7) if w == to => {
                let x = self.xw(b, w, rn);
                self.set_f(b, rd, x);
            }
            (1, 6) if to == 64 && w == 0 => {
                let x = b.get(FP + 2 * rn as usize + 1);
                self.set_x(b, rd, x);
            }
            (1, 7) if to == 64 && w == 0 => {
                let x = self.x(b, rn);
                b.set(FP + 2 * rd as usize + 1, x);
            }
            _ => return false,
        }
        true
    }

    // ---- Vectors ----

    fn set_vector(&self, b: &mut Builder, q: bool, reg: u32, low: Val, high: Val) {
        b.set(FP + 2 * reg as usize, low);
        let high = if q { high } else { b.c(0) };
        b.set(FP + 2 * reg as usize + 1, high);
    }

    fn halves(&self, b: &mut Builder, reg: u32) -> [Val; 2] {
        [b.get(FP + 2 * reg as usize), b.get(FP + 2 * reg as usize + 1)]
    }

    fn vector(&mut self, b: &mut Builder, instr: u32) -> bool {
        if instr >> 31 != 0 { return false; }
        if self.common_vector(b, instr) { return true; }
        let (rd, rn, rm) = (field(instr, 0, 5) as usize, field(instr, 5, 5) as usize, field(instr, 16, 5) as usize);
        let table = instr & 0xBFE0_8C00 == 0x0E00_0000;
        let (reads, valid) = if table {
            let count = field(instr, 13, 2) as usize + 1;
            let old = if field(instr, 12, 1) != 0 { neon::vector_slots(rd, 1) } else { 0 };
            (neon::vector_slots(rn, count) | neon::vector_slots(rm, 1) | old, true)
        } else {
            let Some(uses) = neon::operands(instr) else { return false };
            let m = if field(instr, 24, 1) != 0 && field(instr, 22, 2) == 1 { rm & 15 } else { rm };
            let mut reads = neon::vector_slots(rn, 1);
            if uses.m { reads |= neon::vector_slots(m, 1); }
            if uses.d { reads |= neon::vector_slots(rd, 1); }
            // Encodings without a meaning fail before anything runs
            let mut env = fp::FpEnv {
                env: crate::softfloat::Env { rm: crate::softfloat::Round::NearestEven, flags: 0 },
                default_nan: false, flush: false, saturated: false,
            };
            (reads, neon::evaluate(instr, 0, 0, 0, &mut env).is_some())
        };
        if !valid { return false; }
        b.helper(Helper {
            run: run_neon, args: [instr as u64, 0, 0], reads, writes: neon::vector_slots(rd, 1), addresses: 0, exact: false,
        });
        true
    }

    // The instructions that compilers and the C library use all the time
    fn common_vector(&mut self, b: &mut Builder, instr: u32) -> bool {
        let (rd, rn, rm) = (field(instr, 0, 5), field(instr, 5, 5), field(instr, 16, 5));
        let (q, u, size) = (field(instr, 30, 1) != 0, field(instr, 29, 1) != 0, field(instr, 22, 2));
        if field(instr, 28, 1) != 0 && field(instr, 30, 1) == 0 { return false; }
        let scalar = field(instr, 28, 1) != 0;
        let w = 8u8 << size;
        match instr >> 24 & 0xF {
            0xE if field(instr, 21, 1) != 0 && field(instr, 10, 1) != 0 => {
                // Three registers of the same shape
                let opcode = field(instr, 11, 5);
                if w == 64 && !q && opcode != 3 { return false; }
                let (n, m) = (self.halves(b, rn), self.halves(b, rm));
                let d = if opcode == 3 && u && size != 0 { self.halves(b, rd) } else { n };
                if opcode >= 0x18 {
                    // Arithmetic on numbers
                    let w = if size & 1 != 0 { 64 } else { 32 };
                    if w == 64 && !q || scalar { return false; }
                    let code = match (u, size >> 1, opcode) {
                        (false, 0, 0x1A) => [Code::PFAdd, Code::FAdd],
                        (false, 1, 0x1A) => [Code::PFSub, Code::FSub],
                        (true, 0, 0x1B) => [Code::PFMul, Code::FMul],
                        (true, 0, 0x1F) => [Code::PFDiv, Code::FDiv],
                        (false, _, 0x19) if w == 64 => {
                            let old = self.halves(b, rd);
                            let sign = if size & 2 != 0 { 1u64 << 63 } else { 0 };
                            let out: [Val; 2] = std::array::from_fn(|i| {
                                let x = b.alu_c(Code::Xor, 64, n[i], sign);
                                b.fp(Code::FMa, 64, x, m[i], old[i], self.nan)
                            });
                            self.set_vector(b, true, rd, out[0], out[1]);
                            return true;
                        }
                        _ => return false,
                    };
                    let out: [Val; 2] = std::array::from_fn(|i| {
                        if i == 1 && !q { return n[1]; }
                        if w == 64 { b.fp(code[1], 64, n[i], m[i], m[i], self.nan) } else { b.fp(code[0], 32, n[i], m[i], m[i], self.nan) }
                    });
                    self.set_vector(b, q, rd, out[0], out[1]);
                    return true;
                }
                if scalar {
                    // ADD and SUB of one element
                    if opcode != 0x10 || size != 3 { return false; }
                    let val = if u { b.sub(64, n[0], m[0]) } else { b.add(64, n[0], m[0]) };
                    self.set_f(b, rd, val);
                    return true;
                }
                if opcode == 0x17 && size == 3 && q && !u {
                    let (low, high) = (b.add(64, n[0], n[1]), b.add(64, m[0], m[1]));
                    self.set_vector(b, q, rd, low, high);
                    return true;
                }
                if matches!(opcode, 0x14 | 0x15) && u && size == 0 || opcode == 0x17 && size < 3 && !u {
                    // Pairwise operations: separate even and odd elements first
                    let code = match opcode { 0x14 => Code::PMaxU, 0x15 => Code::PMinU, _ => Code::PAdd };
                    let sources = if q { [n, m] } else { [[n[0], m[0]], [n[0], m[0]]] };
                    let out: [Val; 2] = std::array::from_fn(|i| {
                        if i == 1 && !q { return n[1]; }
                        let [low, high] = sources[i];
                        let (even, odd) = self.unzip(b, w, low, high);
                        b.packed(code, w, even, odd, 0)
                    });
                    self.set_vector(b, q, rd, out[0], out[1]);
                    return true;
                }
                let out: [Option<Val>; 2] = std::array::from_fn(|i| {
                    let (x, y) = (n[i], m[i]);
                    if i == 1 && !q { return Some(x); }
                    Some(match (opcode, u) {
                        (0x03, false) => match size {
                            0 => b.and(x, y),
                            1 => {
                                let y = b.not(64, y);
                                b.and(x, y)
                            }
                            2 => b.or(x, y),
                            _ => {
                                let y = b.not(64, y);
                                b.or(x, y)
                            }
                        },
                        (0x03, true) if size == 0 => b.xor(x, y),
                        (0x03, true) => {
                            // BSL, BIT, BIF: one operand chooses between two
                            let (yes, no, by) = match size { 1 => (x, y, d[i]), 2 => (x, d[i], y), _ => (d[i], x, y) };
                            let differ = b.xor(yes, no);
                            let part = b.and(differ, by);
                            b.xor(part, no)
                        }
                        (0x10, false) => b.packed(Code::PAdd, w, x, y, 0),
                        (0x10, true) => b.packed(Code::PSub, w, x, y, 0),
                        (0x11, true) => b.packed(Code::PEq, w, x, y, 0),
                        (0x11, false) => {
                            let (both, zero) = (b.and(x, y), b.c(0));
                            let none = b.packed(Code::PEq, w, both, zero, 0);
                            b.not(64, none)
                        }
                        (0x06, false) => b.packed(Code::PGtS, w, x, y, 0),
                        (0x07, false) => {
                            let less = b.packed(Code::PGtS, w, y, x, 0);
                            b.not(64, less)
                        }
                        (0x06, true) if w < 64 => {
                            let smaller = b.packed(Code::PMinU, w, x, y, 0);
                            let not_more = b.packed(Code::PEq, w, smaller, x, 0);
                            b.not(64, not_more)
                        }
                        (0x07, true) if w < 64 => {
                            let larger = b.packed(Code::PMaxU, w, x, y, 0);
                            b.packed(Code::PEq, w, larger, x, 0)
                        }
                        (0x0C, _) if w < 64 => b.packed(if u { Code::PMaxU } else { Code::PMaxS }, w, x, y, 0),
                        (0x0D, _) if w < 64 => b.packed(if u { Code::PMinU } else { Code::PMinS }, w, x, y, 0),
                        (0x13, false) if matches!(w, 16 | 32) => b.packed(Code::PMul, w, x, y, 0),
                        (0x12, _) if matches!(w, 16 | 32) => {
                            let old = b.get(FP + 2 * rd as usize + i);
                            let product = b.packed(Code::PMul, w, x, y, 0);
                            b.packed(if u { Code::PSub } else { Code::PAdd }, w, old, product, 0)
                        }
                        _ => return None,
                    })
                });
                let [Some(low), Some(high)] = out else { return false };
                self.set_vector(b, q, rd, low, high);
            }
            0xE if field(instr, 21, 1) == 0 && field(instr, 15, 1) == 0 && field(instr, 10, 1) != 0 && field(instr, 22, 2) == 0 => {
                return self.copy(b, instr, scalar);
            }
            0xE if !scalar && field(instr, 21, 1) == 0 && u && size == 0 && field(instr, 15, 1) == 0 && field(instr, 10, 1) == 0 => {
                // EXT
                let at = field(instr, 11, 4);
                if !q && at >= 8 { return false; }
                let (n, m) = (self.halves(b, rn), self.halves(b, rm));
                let parts = if q { [n[0], n[1], m[0], m[1]] } else { [n[0], m[0], n[0], n[0]] };
                let out: [Val; 2] = std::array::from_fn(|i| {
                    if i == 1 && !q { return n[1]; }
                    let from = at as usize / 8 + i;
                    let bits = at as u64 % 8 * 8;
                    if bits == 0 { return parts[from]; }
                    let (low, high) = (b.shr(64, parts[from], bits), b.shl(64, parts[from + 1], 64 - bits));
                    b.or(low, high)
                });
                self.set_vector(b, q, rd, out[0], out[1]);
            }
            0xE if !scalar && field(instr, 21, 1) == 0 && !u && field(instr, 15, 1) == 0 && field(instr, 10, 2) == 2 => {
                // ZIP1, ZIP2, UZP1, UZP2
                if w == 64 && !q { return false; }
                let (n, m) = (self.halves(b, rn), self.halves(b, rm));
                let second = field(instr, 14, 1) as usize;
                let (low, high) = match field(instr, 12, 2) {
                    _ if w == 64 => (n[second], m[second]),
                    3 if q => (b.packed(Code::PZipLow, w, n[second], m[second], 0), b.packed(Code::PZipHigh, w, n[second], m[second], 0)),
                    3 => {
                        let code = if second == 0 { Code::PZipLow } else { Code::PZipHigh };
                        (b.packed(code, w, n[0], m[0], 0), n[0])
                    }
                    1 => {
                        let (first, rest) = if q { (self.unzip(b, w, n[0], n[1]), self.unzip(b, w, m[0], m[1])) } else {
                            let pair = self.unzip(b, w, n[0], m[0]);
                            (pair, pair)
                        };
                        if second == 0 { (first.0, rest.0) } else { (first.1, rest.1) }
                    }
                    _ => return false,
                };
                self.set_vector(b, q, rd, low, high);
            }
            0xE if !scalar && !u && size < 3 && field(instr, 21, 1) != 0 && matches!(field(instr, 10, 6), 0b0100_00 | 0b0110_00) => {
                // ADDHN and SUBHN keep the upper halves of sums and differences.
                // strlen turns a comparison into a mask with ADDHN.
                let code = if field(instr, 13, 1) == 0 { Code::PAdd } else { Code::PSub };
                let (n, m) = (self.halves(b, rn), self.halves(b, rm));
                let parts: [Val; 2] = std::array::from_fn(|i| match (code, w) {
                    (Code::PAdd, 32) => b.add(64, n[i], m[i]),
                    (_, 32) => b.sub(64, n[i], m[i]),
                    _ => b.packed(code, 2 * w, n[i], m[i], 0),
                });
                let (_, odd) = self.unzip(b, w, parts[0], parts[1]);
                if q { b.set(FP + 2 * rd as usize + 1, odd); } else { self.set_f(b, rd, odd); }
            }
            0xE if !scalar && field(instr, 17, 5) == 0x10 && field(instr, 10, 2) == 2 => {
                let n = self.halves(b, rn);
                let opcode = field(instr, 12, 5);
                if !u && opcode == 0x12 && size < 3 {
                    // XTN keeps the even elements
                    let (even, _) = self.unzip(b, w, n[0], n[1]);
                    if q { b.set(FP + 2 * rd as usize + 1, even); } else { self.set_f(b, rd, even); }
                    return true;
                }
                if w == 64 && !q { return false; }
                let out: [Option<Val>; 2] = std::array::from_fn(|i| {
                    if i == 1 && !q { return Some(n[1]); }
                    let (x, zero) = (n[i], b.c(0));
                    Some(match (u, opcode) {
                        // Comparisons with zero
                        (false, 0x08) => b.packed(Code::PGtS, w, x, zero, 0),
                        (false, 0x09) => b.packed(Code::PEq, w, x, zero, 0),
                        (false, 0x0A) => b.packed(Code::PGtS, w, zero, x, 0),
                        (true, 0x08) => {
                            let less = b.packed(Code::PGtS, w, zero, x, 0);
                            b.not(64, less)
                        }
                        (true, 0x09) => {
                            let more = b.packed(Code::PGtS, w, x, zero, 0);
                            b.not(64, more)
                        }
                        (true, 0x0B) => b.packed(Code::PSub, w, zero, x, 0),
                        (true, 0x05) if size == 0 => b.not(64, x),
                        (true, 0x0F) if size & 2 != 0 => b.alu_c(Code::Xor, 64, x, if size == 3 { 1 << 63 } else { 0x8000_0000_8000_0000 }),
                        (false, 0x0F) if size & 2 != 0 => b.and_c(x, if size == 3 { !(1 << 63) } else { 0x7FFF_FFFF_7FFF_FFFF }),
                        (false, 0x00) if size == 0 => b.un(Code::Bswap, 64, x),
                        _ => return None,
                    })
                });
                let [Some(low), Some(high)] = out else { return false };
                self.set_vector(b, q, rd, low, high);
            }
            0xF if field(instr, 10, 1) != 0 && field(instr, 23, 1) == 0 => {
                if !scalar && field(instr, 19, 4) == 0 {
                    // MOVI, MVNI, ORR, BIC, FMOV
                    let (cmode, imm) = (field(instr, 12, 4), (field(instr, 16, 3) << 5 | field(instr, 5, 5)) as u64);
                    if field(instr, 11, 1) != 0 || cmode == 15 && u && !q { return false; }
                    let val = neon::expand_imm(u as u32, cmode, imm);
                    let logic = cmode < 12 && cmode & 1 != 0;
                    if !logic {
                        let val = b.c(if u && cmode < 14 { !val } else { val });
                        self.set_vector(b, q, rd, val, val);
                        return true;
                    }
                    let old = self.halves(b, rd);
                    let out: [Val; 2] = std::array::from_fn(|i| {
                        if u { b.and_c(old[i], !val) } else { b.alu_c(Code::Or, 64, old[i], val) }
                    });
                    self.set_vector(b, q, rd, out[0], out[1]);
                    return true;
                }
                return self.vector_shift(b, instr, scalar);
            }
            _ => return false,
        }
        true
    }

    // Separate the even and the odd elements of two halves
    fn unzip(&self, b: &mut Builder, w: u8, low: Val, high: Val) -> (Val, Val) {
        if w == 64 { return (low, high); }
        let (mut low, mut high) = (low, high);
        // Each round brings elements of the same parity closer together
        let mut size = w;
        while size < 64 {
            let (first, second) = (b.packed(Code::PZipLow, w, low, high, 0), b.packed(Code::PZipHigh, w, low, high, 0));
            (low, high) = (first, second);
            size *= 2;
        }
        (low, high)
    }

    fn vector_shift(&mut self, b: &mut Builder, instr: u32, scalar: bool) -> bool {
        let (rd, rn) = (field(instr, 0, 5), field(instr, 5, 5));
        let (q, u) = (field(instr, 30, 1) != 0 && !scalar, field(instr, 29, 1) != 0);
        let (immh, imm, opcode) = (field(instr, 19, 4), field(instr, 16, 7), field(instr, 11, 5));
        if immh == 0 { return false; }
        let w = 8u32 << immh.ilog2();
        if w == 64 && !q && !scalar || scalar && w != 64 { return false; }
        let (right, left) = ((2 * w - imm) as u64, (imm - w) as u64);
        let n = self.halves(b, rn);
        match (opcode, u) {
            (0x00 | 0x02, _) => {
                let code = if u { Code::PShr } else { Code::PSar };
                // Every bit leaves the element, or only its sign remains
                let count = if right == w as u64 { if u { return false; } w as u64 - 1 } else { right };
                let old = if opcode == 2 { self.halves(b, rd) } else { n };
                let out: [Val; 2] = std::array::from_fn(|i| {
                    if i == 1 && !q { return n[1]; }
                    let val = b.packed(code, w as u8, n[i], n[i], count);
                    if opcode == 2 { b.packed(Code::PAdd, w as u8, old[i], val, 0) } else { val }
                });
                self.set_vector(b, q, rd, out[0], out[1]);
            }
            (0x0A, false) => {
                let out = n.map(|x| b.packed(Code::PShl, w as u8, x, x, left));
                self.set_vector(b, q, rd, out[0], out[1]);
            }
            (0x10, false) if w < 64 && !scalar => {
                // SHRN
                let parts = n.map(|x| b.packed(Code::PShr, 2 * w as u8, x, x, right));
                let (even, _) = self.unzip(b, w as u8, parts[0], parts[1]);
                if q { b.set(FP + 2 * rd as usize + 1, even); } else { self.set_f(b, rd, even); }
            }
            (0x14, _) if w < 64 && !scalar => {
                // SSHLL, USHLL
                let x = n[q as usize];
                let filler = if u { b.c(0) } else {
                    let zero = b.c(0);
                    b.packed(Code::PGtS, w as u8, zero, x, 0)
                };
                let (low, high) = (b.packed(Code::PZipLow, w as u8, x, filler, 0), b.packed(Code::PZipHigh, w as u8, x, filler, 0));
                let out = [low, high].map(|x| b.packed(Code::PShl, 2 * w as u8, x, x, left));
                self.set_vector(b, true, rd, out[0], out[1]);
            }
            _ => return false,
        }
        true
    }

    // DUP, INS, SMOV, UMOV
    fn copy(&mut self, b: &mut Builder, instr: u32, scalar: bool) -> bool {
        let (rd, rn) = (field(instr, 0, 5), field(instr, 5, 5));
        let (q, op, imm5, imm4) = (field(instr, 30, 1) != 0, field(instr, 29, 1) != 0, field(instr, 16, 5), field(instr, 11, 4));
        if imm5 & 15 == 0 { return false; }
        let size = imm5.trailing_zeros();
        let w = 8u8 << size;
        let index = imm5 >> (size + 1);
        let element = |b: &mut Builder, reg: u32, index: u32| {
            let at = index * w as u32;
            let half = b.get(FP + 2 * reg as usize + at as usize / 64);
            b.bits(half, at as u64 % 64, w)
        };
        let spread = |b: &mut Builder, val: Val| match w {
            64 => val,
            _ => {
                let factor = b.c((0..64).step_by(w as usize).fold(0, |acc, at| acc | 1 << at));
                b.alu(Code::Mul, 64, val, factor)
            }
        };
        if scalar {
            if op || imm4 != 0 { return false; }
            let val = element(b, rn, index);
            self.set_f(b, rd, val);
            return true;
        }
        let insert = |b: &mut Builder, val: Val, index: u32| {
            let at = index * w as u32;
            let slot = FP + 2 * rd as usize + at as usize / 64;
            if w == 64 { return b.set(slot, val); }
            let old = b.get(slot);
            let kept = b.and_c(old, !(mask(w) << (at % 64)));
            let moved = b.shl(64, val, at as u64 % 64);
            let new = b.or(kept, moved);
            b.set(slot, new);
        };
        match (op, imm4) {
            (false, 0 | 1) => {
                if w == 64 && !q { return false; }
                let val = if imm4 == 0 { element(b, rn, index) } else { self.xw(b, w, rn) };
                let val = spread(b, val);
                self.set_vector(b, q, rd, val, val);
            }
            (false, 3) if q => {
                let val = self.xw(b, w, rn);
                insert(b, val, index);
            }
            (false, 5) if w < if q { 64 } else { 32 } => {
                let val = element(b, rn, index);
                let val = b.sext(w, if q { 64 } else { 32 }, val);
                self.set_x(b, rd, val);
            }
            (false, 7) if q == (w == 64) => {
                let val = element(b, rn, index);
                self.set_x(b, rd, val);
            }
            (true, _) if q => {
                let val = element(b, rn, imm4 >> size);
                insert(b, val, index);
            }
            _ => return false,
        }
        true
    }
}

// The same as `run_neon_memory`, with an update of the base register
fn run_neon_memory_back(emu: &mut Emulator, [instr, bytes, _]: [u64; 3]) -> Result<(), EmuExit> {
    let (rn, rm) = (field(instr as u32, 5, 5) as usize, field(instr as u32, 16, 5) as usize);
    let offset = if rm == 31 { bytes } else { emu.regs.get(rm) };
    run_neon_memory(emu, [instr, 0, 0])?;
    emu.regs.set(rn, emu.regs.get(rn).wrapping_add(offset));
    Ok(())
}

impl FrontEnd for Aarch64 {
    fn size(&self) -> usize { 4 }

    fn lift(&mut self, emu: &Emulator, b: &mut Builder, pc: u64) -> Result<u64, EmuExit> {
        let instr = fetch(emu, pc, 4)? as u32;
        b.begin(pc);
        let next = pc.wrapping_add(4);
        let known = match field(instr, 25, 4) {
            0b1000 | 0b1001 => self.immediate(b, instr, pc),
            0b1010 | 0b1011 => {
                let target = self.branch(b, instr, pc);
                if let Some(target) = target { return Ok(target); }
                false
            }
            0b0100 | 0b0110 | 0b1100 | 0b1110 => self.memory(b, instr, pc),
            0b0101 | 0b1101 => self.register(b, instr),
            0b0111 | 0b1111 => {
                if instr >> 28 & 1 != 0 && instr >> 30 & 1 == 0 { self.float(b, instr) } else { self.vector(b, instr) }
            }
            _ => false,
        };
        if !known { b.stop(Stop::Illegal, instr as u64); }
        Ok(next)
    }

    fn mode(&self) -> u64 { self.mode }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bitwise_constants() {
        assert_eq!(bitmask(1, 0, 0, 64), Some(1));
        assert_eq!(bitmask(0, 0, 0b111100, 64), Some(0x5555_5555_5555_5555));
        assert_eq!(bitmask(0, 8, 0b000111, 32), Some(0xFF00_0000));
        assert_eq!(bitmask(1, 1, 62, 64), Some(0xBFFF_FFFF_FFFF_FFFF));
        assert_eq!(bitmask(1, 0, 63, 64), None);
    }
}
