// x86 front end for 64-bit and 32-bit programs: the integer instructions here,
// SSE and MMX in sse.rs, and x87 through x86/x87.rs.

use crate::arch::Arch;
use crate::emu::{EmuExit, Emulator};
use crate::il::{mask, sext, slots, Builder, Code, Equality, Helper, HelperFn, Stop, Val};
use crate::lift::eflags::{Flags, AF, CF, DF, OF, PF, SF, ZF};
use crate::lift::{read_code, FrontEnd};
use crate::machine::{self, set_interrupts, NOWHERE};
use crate::mmu::VirtAddr;
use crate::state::{CC_A, CC_B, CC_OP, EFLAGS, NEXT_PC, SCRATCH, TLS, TLS2};
use crate::x86::{self, T0, T1};

pub const RAX: usize = 0;
pub const RCX: usize = 1;
pub const RDX: usize = 2;
pub const RBX: usize = 3;
pub const RSP: usize = 4;
pub const RBP: usize = 5;
pub const RSI: usize = 6;
pub const RDI: usize = 7;

// Bits of the flags register that EFLAGS keeps: DF, AC and ID
const SYSTEM_FLAGS: u64 = DF | 1 << 18 | 1 << 21;
// Bits that a program always finds set: the interrupt flag and bit 1. A kernel
// changes the interrupt flag, so there it lives in EFLAGS.
const FIXED_FLAGS: u64 = 2;

const LONGEST: usize = 15;

pub struct X86 {
    pub long: bool,
    pub flags: Flags,
    // Whether the code comes from an external snapshot, and whether it runs with
    // the rights of a kernel
    outside: bool,
    kernel: bool,
    // The segment registers of a snapshot. Code that loads one ends the case or
    // changes nothing, so they stay the same.
    selectors: [Option<u64>; 6],

    // The current instruction: its bytes, the position of the decoder, and the
    // number of bytes that the program may execute
    bytes: [u8; LONGEST],
    at: usize,
    limit: usize,
    start: u64,
    // Prefixes. `mandatory` is the one that selects among vector instructions.
    pub rex: u32,
    pub mandatory: u8,
    repeat: u8,
    operand16: bool,
    narrow_address: bool,
    segment: Option<usize>,
}

// Where an operand lives
#[derive(Clone, Copy)]
pub enum Place { Reg(u32), Mem(Val) }

pub struct ModRm {
    pub reg: u32,
    pub rm: Place,
    pub raw: u32,
}

// The amount of a shift
#[derive(Clone, Copy)]
enum Count { Known(u32), In(Val) }

impl X86 {
    pub fn new(emu: &Emulator) -> Self {
        Self {
            long: emu.arch == Arch::X86_64, outside: emu.machine.is_some(), kernel: emu.privileged(),
            selectors: if emu.machine.is_some() { std::array::from_fn(|i| emu.control.get(machine::ES + i as u64)) } else { [None; 6] },
            flags: Flags::new(), bytes: [0; LONGEST], at: 0, limit: 0, start: 0,
            rex: 0, mandatory: 0, repeat: 0, operand16: false, narrow_address: false, segment: None,
        }
    }

    // ---- Decoding ----

    // Bytes beyond the limit read as zero. `lift` checks for them at the end.
    fn byte(&mut self) -> u32 {
        let byte = if self.at < self.limit { self.bytes[self.at] } else { 0 };
        self.at += 1;
        byte as u32
    }

    pub fn imm(&mut self, bytes: usize) -> u64 {
        (0..bytes).fold(0, |acc, i| acc | (self.byte() as u64) << (8 * i))
    }

    pub fn signed_imm(&mut self, bytes: usize) -> u64 {
        let val = self.imm(bytes);
        sext(val, 8 * bytes as u8)
    }

    // Immediate operand of an instruction on `w` bits, at most 32 bits long
    fn wide_imm(&mut self, w: u8) -> u64 { self.signed_imm(if w == 16 { 2 } else { 4 }) & mask(w) }

    fn next(&self) -> u64 { self.wrap(self.start.wrapping_add(self.at as u64)) }

    // Limit an address to the size of a pointer
    fn wrap(&self, addr: u64) -> u64 { if self.long { addr } else { addr & 0xFFFF_FFFF } }

    // Width of the stack pointer and of code addresses
    pub fn word(&self) -> u8 { if self.long { 64 } else { 32 } }
    pub fn address_width(&self) -> u8 { if self.long && !self.narrow_address { 64 } else { 32 } }
    pub fn rex_w(&self) -> bool { self.rex & 8 != 0 }

    // Width of the operands, if the instruction has no 8-bit form
    fn operand_width(&self) -> u8 { if self.rex_w() { 64 } else if self.operand16 { 16 } else { 32 } }

    // Decode the operands behind an opcode. `trailing` counts the bytes of an
    // immediate operand that follows, which addresses relative to the next
    // instruction depend on.
    pub fn modrm(&mut self, b: &mut Builder, trailing: usize) -> ModRm {
        let raw = self.byte();
        let reg = raw >> 3 & 7 | (self.rex & 4) << 1;
        let (mode, rm) = (raw >> 6, raw & 7);
        if mode == 3 { return ModRm { reg, rm: Place::Reg(rm | (self.rex & 1) << 3), raw }; }
        let aw = self.address_width();
        let mut sum = None;
        let mut disp_size = [0, 1, 4][mode as usize];
        let mut relative = false;
        if rm == 4 {
            let sib = self.byte();
            let (index, base) = (sib >> 3 & 7 | (self.rex & 2) << 2, sib & 7 | (self.rex & 1) << 3);
            if sib & 7 == 5 && mode == 0 { disp_size = 4; } else { sum = Some(b.get(base as usize)); }
            if index != 4 {
                let index = b.get(index as usize);
                let scaled = b.shl(aw, index, (sib >> 6) as u64);
                sum = Some(match sum {
                    Some(base) => b.add(aw, base, scaled),
                    None => scaled,
                });
            }
        } else if rm == 5 && mode == 0 {
            disp_size = 4;
            relative = self.long;
        } else {
            sum = Some(b.get((rm | (self.rex & 1) << 3) as usize));
        }
        let mut disp = if disp_size == 0 { 0 } else { self.signed_imm(disp_size) };
        if relative { disp = disp.wrapping_add(self.start).wrapping_add((self.at + trailing) as u64); }
        let disp = disp & mask(aw);
        let mut addr = match sum {
            Some(sum) => {
                let sum = if disp == 0 { sum } else { b.add_c(aw, sum, disp) };
                if aw < 64 { b.zext(aw, sum) } else { sum }
            }
            None => b.c(disp),
        };
        if let Some(slot) = self.segment {
            let base = b.get(slot);
            addr = b.add(self.word(), addr, base);
        }
        ModRm { reg, rm: Place::Mem(addr), raw }
    }

    // ---- Operands ----

    // Without a REX prefix, numbers 4 to 7 name the second byte of a register
    fn is_high(&self, reg: u32) -> bool { self.rex == 0 && (4..8).contains(&reg) }

    pub fn reg(&self, b: &mut Builder, w: u8, reg: u32) -> Val {
        if w == 8 && self.is_high(reg) {
            let val = b.get(reg as usize - 4);
            return b.bits(val, 8, 8);
        }
        let val = b.get(reg as usize);
        b.zext(w, val)
    }

    // Write a register. Writes of 32 bits clear the upper half, and narrower
    // ones keep the rest.
    pub fn set_reg(&mut self, b: &mut Builder, w: u8, reg: u32, val: Val) {
        let slot = reg as usize;
        if w >= 32 { return b.set(slot, val); }
        let (slot, at) = if w == 8 && self.is_high(reg) { (slot - 4, 8) } else { (slot, 0) };
        let old = b.get(slot);
        let kept = b.and_c(old, !(mask(w) << at));
        let val = b.zext(w, val);
        let moved = b.shl(64, val, at);
        let new = b.or(kept, moved);
        b.set(slot, new);
    }

    pub fn read(&self, b: &mut Builder, w: u8, place: Place) -> Val {
        match place {
            Place::Reg(reg) => self.reg(b, w, reg),
            Place::Mem(addr) => b.load(w, addr),
        }
    }

    pub fn write(&mut self, b: &mut Builder, w: u8, place: Place, val: Val) {
        match place {
            Place::Reg(reg) => self.set_reg(b, w, reg, val),
            Place::Mem(addr) => b.store(w, addr, val),
        }
    }

    // ---- Stack ----

    // Functions may use 128 bytes below the stack pointer of 64-bit programs. In a
    // kernel, an interrupt would overwrite them.
    fn red_zone(&self) -> u64 { if self.long && !self.kernel { 128 } else { 0 } }

    // Memory that comes to lie below the stack pointer and its red zone holds
    // nothing anymore. Every instruction reports its own bytes, so the result does
    // not depend on where blocks begin.
    fn forget(&self, b: &mut Builder, new: Val, old: Val) {
        let red = self.red_zone().wrapping_neg();
        let (new, old) = (b.add_c(self.word(), new, red), b.add_c(self.word(), old, red));
        b.push(Code::Forget, 64, new, old, 0, 0);
    }

    // Set the stack pointer
    fn set_sp(&mut self, b: &mut Builder, w: u8, val: Val) {
        let old = b.get(RSP);
        self.forget(b, val, old);
        self.set_reg(b, w, RSP as u32, val);
    }

    fn push(&mut self, b: &mut Builder, w: u8, val: Val) {
        let (sp, new) = self.store_below(b, w, val);
        // Without a red zone, the push has just defined all it uncovers
        if self.red_zone() > 0 { self.forget(b, new, sp); }
    }

    // Store a value below the stack pointer and move the pointer there. Returns the
    // old and the new one.
    fn store_below(&mut self, b: &mut Builder, w: u8, val: Val) -> (Val, Val) {
        let sp = b.get(RSP);
        let new = b.add_c(self.word(), sp, (w as u64 / 8).wrapping_neg());
        b.store(w, new, val);
        b.set(RSP, new);
        (sp, new)
    }

    // Push the return address of a call. The red zone of the caller ends with
    // the call: the function it starts finds nothing there, and its own frame
    // starts uninitialized even when it lies within those 128 bytes.
    fn push_return(&mut self, b: &mut Builder, back: u64) {
        let back = b.c(back);
        let (_, sp) = self.store_below(b, self.word(), back);
        if self.red_zone() > 0 {
            let low = b.add_c(self.word(), sp, self.red_zone().wrapping_neg());
            b.push(Code::Forget, 64, low, sp, 0, 0);
        }
    }

    fn pop(&mut self, b: &mut Builder, w: u8) -> Val {
        let sp = b.get(RSP);
        let val = b.load(w, sp);
        let new = b.add_c(self.word(), sp, w as u64 / 8);
        b.set(RSP, new);
        val
    }

    // Width of a push or pop
    fn stack_width(&self) -> u8 { if self.operand16 { 16 } else { self.word() } }

    // ---- Arithmetic ----

    // ADD, OR, ADC, SBB, AND, SUB, XOR and CMP by their number
    fn alu(&mut self, b: &mut Builder, kind: u32, w: u8, x: Val, y: Val) -> Val {
        match kind {
            0 => {
                self.flags.add(b, w, x, y);
                b.add(w, x, y)
            }
            2 | 3 => {
                let carry_in = self.flags.carry(b);
                let (code, differs) = if kind == 2 { (Code::Add, false) } else { (Code::Sub, true) };
                let partial = b.alu(code, w, x, y);
                let result = b.alu(code, w, partial, carry_in);
                let (first, second) = if differs {
                    (b.alu(Code::LtU, w, x, y), b.alu(Code::LtU, w, partial, carry_in))
                } else {
                    (b.alu(Code::LtU, w, partial, x), b.alu(Code::LtU, w, result, partial))
                };
                let carry = b.or(first, second);
                let (mut differ, change) = (b.xor(x, y), b.xor(x, result));
                let half = b.xor(differ, result);
                let half = b.bits(half, 4, 1);
                if !differs { differ = b.not(w, differ); }
                let both = b.and(differ, change);
                let overflow = b.shr(w, both, w as u64 - 1);
                self.flags.result(b, w, result, carry, overflow, half);
                result
            }
            5 | 7 => {
                self.flags.sub(b, w, x, y);
                b.sub(w, x, y)
            }
            _ => {
                let result = match kind {
                    1 => b.or(x, y),
                    4 => b.and(x, y),
                    _ => b.xor(x, y),
                };
                self.flags.logic(b, w, result);
                result
            }
        }
    }

    // An operation whose result replaces its first operand
    fn alu_to(&mut self, b: &mut Builder, kind: u32, w: u8, place: Place, y: Val) {
        let x = self.read(b, w, place);
        let result = self.alu(b, kind, w, x, y);
        if kind == 7 { return; }
        match place {
            // Only SUB, AND and the like move the stack pointer down
            Place::Reg(4) if w >= 32 && kind != 0 => self.set_sp(b, w, result),
            _ => self.write(b, w, place, result),
        }
    }

    // INC and DEC leave the carry flag alone
    fn step(&mut self, b: &mut Builder, w: u8, place: Place, down: bool) {
        let x = self.read(b, w, place);
        let carry = self.flags.carry(b);
        let result = b.add_c(w, x, if down { !0 } else { 1 });
        let top = 1 << (w - 1);
        let overflow = b.alu_c(Code::Eq, w, result, if down { top - 1 } else { top });
        let low = b.and_c(result, 15);
        let half = b.alu_c(Code::Eq, 64, low, if down { 15 } else { 0 });
        self.flags.result(b, w, result, carry, overflow, half);
        self.write(b, w, place, result);
    }

    // ROL, ROR, RCL, RCR, SHL, SHR, SHL and SAR by their number
    fn shift(&mut self, b: &mut Builder, kind: u32, w: u8, place: Place, count: Count) {
        let x = self.read(b, w, place);
        let limit = if w == 64 { 63 } else { 31 };
        let n = match count {
            Count::Known(n) => b.c((n & limit) as u64),
            Count::In(val) => b.and_c(val, limit as u64),
        };
        if b.constant(n) == Some(0) {
            // The flags stay, and the upper half of a register still clears
            if let Place::Reg(_) = place { self.write(b, w, place, x); }
            return;
        }
        let saved = matches!(count, Count::In(_)).then(|| self.flags.save(b));
        let zero = b.c(0);
        let top = w as u64 - 1;
        let result = match kind {
            0 | 1 => {
                let amount = if kind == 0 {
                    let negative = b.sub(64, zero, n);
                    b.and_c(negative, top)
                } else {
                    b.and_c(n, top)
                };
                let result = b.alu(Code::Ror, w, x, amount);
                let (high, low) = (b.bits(result, top, 1), b.and_c(result, 1));
                let (carry, other) = if kind == 0 { (low, high) } else { (high, b.bits(result, top - 1, 1)) };
                let overflow = if kind == 0 { b.xor(high, low) } else { b.xor(high, other) };
                let moved = b.shl(64, overflow, 11);
                let image = b.or(moved, carry);
                self.flags.replace(b, CF | OF, image);
                result
            }
            2 | 3 => {
                let left = kind == 2;
                let amount = if w < 32 { b.alu_c(Code::RemU, 32, n, w as u64 + 1) } else { n };
                let carry_in = self.flags.carry(b);
                let info = b.alu_c(Code::Or, 64, amount, (w as u64) << 8 | (left as u64) << 16);
                let result = b.call(x86::rotate_carry, x, info, carry_in);
                let info = b.alu_c(Code::Or, 64, info, 1 << 17);
                let carry = b.call(x86::rotate_carry, x, info, carry_in);
                let high = b.bits(result, top, 1);
                let other = if left { carry } else { b.bits(result, top - 1, 1) };
                let overflow = b.xor(high, other);
                let moved = b.shl(64, overflow, 11);
                let image = b.or(moved, carry);
                self.flags.replace(b, CF | OF, image);
                result
            }
            4 | 6 => {
                let wide = b.alu(Code::Shl, 64, x, n);
                let result = b.zext(w, wide);
                let carry = if w == 64 {
                    let back = b.sub(64, zero, n);
                    let back = b.and_c(back, 63);
                    let out = b.alu(Code::Shr, 64, x, back);
                    b.and_c(out, 1)
                } else {
                    b.bits(wide, w as u64, 1)
                };
                let high = b.bits(result, top, 1);
                let overflow = b.xor(high, carry);
                self.flags.result(b, w, result, carry, overflow, zero);
                result
            }
            _ => {
                let (code, x) = if kind == 7 { (Code::Sar, b.sext(w, 64, x)) } else { (Code::Shr, x) };
                let before = b.add_c(64, n, !0);
                let before = b.and_c(before, 63);
                let last = b.alu(code, 64, x, before);
                let carry = b.and_c(last, 1);
                let shifted = b.alu(code, 64, x, n);
                let result = b.zext(w, shifted);
                let overflow = if kind == 7 { zero } else { b.bits(last, top, 1) };
                self.flags.result(b, w, result, carry, overflow, zero);
                result
            }
        };
        self.restore_unless(b, n, saved);
        self.write(b, w, place, result);
    }

    // A variable shift by zero keeps the flags
    fn restore_unless(&mut self, b: &mut Builder, n: Val, saved: Option<[Val; 3]>) {
        if let Some(saved) = saved {
            let moves = b.alu_c(Code::Ne, 64, n, 0);
            self.flags.only_if(b, moves, saved);
        }
    }

    // SHLD and SHRD
    fn double_shift(&mut self, b: &mut Builder, w: u8, place: Place, y: Val, count: Count, left: bool) {
        let x = self.read(b, w, place);
        let limit = if w == 64 { 63 } else { 31 };
        let n = match count {
            Count::Known(n) => b.c((n & limit) as u64),
            Count::In(val) => b.and_c(val, limit as u64),
        };
        if b.constant(n) == Some(0) {
            if let Place::Reg(_) = place { self.write(b, w, place, x); }
            return;
        }
        let saved = matches!(count, Count::In(_)).then(|| self.flags.save(b));
        let bits = b.c(w as u64);
        let back = b.sub(64, bits, n);
        let back = b.and_c(back, 63);
        let none = b.alu_c(Code::Eq, 64, n, 0);
        let (ours, theirs) = if left { (Code::Shl, Code::Shr) } else { (Code::Shr, Code::Shl) };
        let (first, second) = (b.alu(ours, 64, x, n), b.alu(theirs, 64, y, back));
        let both = b.or(first, second);
        let both = b.zext(w, both);
        let result = b.select(none, x, both);
        let last = if left { b.alu(Code::Shr, 64, x, back) } else {
            let before = b.add_c(64, n, !0);
            let before = b.and_c(before, 63);
            b.alu(Code::Shr, 64, x, before)
        };
        let (carry, zero) = (b.and_c(last, 1), b.c(0));
        let change = b.xor(x, result);
        let overflow = b.bits(change, w as u64 - 1, 1);
        self.flags.result(b, w, result, carry, overflow, zero);
        self.restore_unless(b, n, saved);
        self.write(b, w, place, result);
    }

    // MUL and IMUL with a result of twice the width
    fn multiply(&mut self, b: &mut Builder, w: u8, y: Val, signed: bool) {
        let x = self.reg(b, w, RAX as u32);
        let (low, high) = if w == 64 {
            (b.alu(Code::Mul, 64, x, y), b.alu(if signed { Code::MulHS } else { Code::MulHU }, 64, x, y))
        } else {
            let (x, y) = if signed { (b.sext(w, 64, x), b.sext(w, 64, y)) } else { (x, y) };
            let product = b.alu(Code::Mul, 64, x, y);
            (b.zext(w, product), b.bits(product, w as u64, w))
        };
        let expected = if signed { b.alu_c(Code::Sar, w, low, w as u64 - 1) } else { b.c(0) };
        let carry = b.alu(Code::Ne, w, high, expected);
        let zero = b.c(0);
        self.flags.result(b, w, low, carry, carry, zero);
        if w == 8 {
            let moved = b.shl(64, high, 8);
            let both = b.or(moved, low);
            self.set_reg(b, 16, RAX as u32, both);
        } else {
            self.set_reg(b, w, RAX as u32, low);
            self.set_reg(b, w, RDX as u32, high);
        }
    }

    // IMUL with a result of the same width
    fn multiply_to(&mut self, b: &mut Builder, w: u8, reg: u32, x: Val, y: Val) {
        let (result, carry) = if w == 64 {
            let (low, high) = (b.alu(Code::Mul, 64, x, y), b.alu(Code::MulHS, 64, x, y));
            let sign = b.alu_c(Code::Sar, 64, low, 63);
            (low, b.alu(Code::Ne, 64, high, sign))
        } else {
            let (x, y) = (b.sext(w, 64, x), b.sext(w, 64, y));
            let product = b.alu(Code::Mul, 64, x, y);
            let low = b.zext(w, product);
            let extended = b.sext(w, 64, low);
            (low, b.alu(Code::Ne, 64, extended, product))
        };
        let zero = b.c(0);
        self.flags.result(b, w, result, carry, carry, zero);
        self.set_reg(b, w, reg, result);
    }

    // DIV and IDIV
    fn divide(&mut self, b: &mut Builder, w: u8, divisor: Val, signed: bool) {
        let zero = b.alu_c(Code::Eq, w, divisor, 0);
        b.trap(zero, Stop::Divide, divisor);
        let (low, high) = if w == 8 {
            let ax = self.reg(b, 16, RAX as u32);
            (b.and_c(ax, 0xFF), b.bits(ax, 8, 8))
        } else {
            (self.reg(b, w, RAX as u32), self.reg(b, w, RDX as u32))
        };
        // Compilers extend the dividend right before the division
        let sign = b.ops[high as usize];
        let extends = signed && sign.code == Code::Sar && sign.w == w && sign.a == low && b.constant(sign.b) == Some(w as u64 - 1);
        let (divide, rest) = if signed { (Code::DivS, Code::RemS) } else { (Code::DivU, Code::RemU) };
        let (quotient, remainder) = if extends || !signed && b.constant(high) == Some(0) {
            if signed {
                let (minus, lowest) = (b.alu_c(Code::Eq, w, divisor, mask(w)), b.alu_c(Code::Eq, w, low, 1 << (w - 1)));
                let both = b.and(minus, lowest);
                b.trap(both, Stop::Divide, divisor);
            }
            (b.alu(divide, w, low, divisor), b.alu(rest, w, low, divisor))
        } else if w == 64 {
            b.set(T0, divisor);
            let used = slots(&[RAX, RDX]);
            b.helper(Helper {
                run: x86::divide, args: [signed as u64, 0, 0], reads: used | 1 << T0, writes: used, addresses: 0, exact: false,
            });
            return;
        } else {
            let upper = b.shl(64, high, w as u64);
            let mut dividend = b.or(upper, low);
            let mut divisor = divisor;
            if signed { (dividend, divisor) = (b.sext(2 * w, 64, dividend), b.sext(w, 64, divisor)); }
            let quotient = b.alu(divide, 64, dividend, divisor);
            let narrow = b.zext(w, quotient);
            let back = if signed { b.sext(w, 64, narrow) } else { narrow };
            let lost = b.alu(Code::Ne, 64, quotient, back);
            b.trap(lost, Stop::Divide, divisor);
            let remainder = b.alu(rest, 64, dividend, divisor);
            (narrow, b.zext(w, remainder))
        };
        if w == 8 {
            let moved = b.shl(64, remainder, 8);
            let both = b.or(moved, quotient);
            self.set_reg(b, 16, RAX as u32, both);
        } else {
            self.set_reg(b, w, RAX as u32, quotient);
            self.set_reg(b, w, RDX as u32, remainder);
        }
    }

    // BT, BTS, BTR and BTC by their number
    fn bit_test(&mut self, b: &mut Builder, kind: u32, w: u8, place: Place, index: Val) {
        let place = match place {
            // An index in a register reaches past the operand
            Place::Mem(addr) if b.constant(index).is_none() => {
                let wide = b.sext(w, 64, index);
                let units = b.alu_c(Code::Sar, 64, wide, w.trailing_zeros() as u64);
                let bytes = b.shl(64, units, w.trailing_zeros() as u64 - 3);
                Place::Mem(b.add(self.word(), addr, bytes))
            }
            place => place,
        };
        let x = self.read(b, w, place);
        let n = b.and_c(index, w as u64 - 1);
        let moved = b.alu(Code::Shr, 64, x, n);
        let bit = b.and_c(moved, 1);
        self.flags.replace(b, CF, bit);
        if kind == 0 { return; }
        let one = b.c(1);
        let flag = b.alu(Code::Shl, 64, one, n);
        let result = match kind {
            1 => b.or(x, flag),
            2 => {
                let keep = b.not(64, flag);
                b.and(x, keep)
            }
            _ => b.xor(x, flag),
        };
        self.write(b, w, place, result);
    }

    fn compare_exchange(&mut self, b: &mut Builder, w: u8, place: Place, new: Val) {
        let (old, expected) = (self.read(b, w, place), self.reg(b, w, RAX as u32));
        self.flags.sub(b, w, expected, old);
        let equal = b.alu(Code::Eq, w, old, expected);
        let val = b.select(equal, new, old);
        let rax = b.get(RAX);
        self.set_reg(b, w, RAX as u32, old);
        let replaced = b.get(RAX);
        let kept = b.select(equal, rax, replaced);
        b.set(RAX, kept);
        match place {
            Place::Mem(addr) => b.store(w, addr, val),
            Place::Reg(reg) => {
                // Without a match the register keeps its upper half too
                let slot = if w == 8 && self.is_high(reg) { reg as usize - 4 } else { reg as usize };
                let before = b.get(slot);
                self.set_reg(b, w, reg, new);
                let after = b.get(slot);
                let val = b.select(equal, after, before);
                b.set(slot, val);
            }
        }
    }

    // CMPXCHG8B and CMPXCHG16B
    fn compare_exchange_pair(&mut self, b: &mut Builder, addr: Val) {
        let w = if self.rex_w() { 64 } else { 32 };
        if w == 64 {
            let offset = b.and_c(addr, 15);
            b.trap(offset, Stop::Misaligned, addr);
        }
        let second = b.add_c(self.word(), addr, w as u64 / 8);
        let (low, high) = (b.load(w, addr), b.load(w, second));
        let (expected_low, expected_high) = (self.reg(b, w, RAX as u32), self.reg(b, w, RDX as u32));
        let (first, other) = (b.alu(Code::Eq, w, low, expected_low), b.alu(Code::Eq, w, high, expected_high));
        let equal = b.and(first, other);
        let (new_low, new_high) = (self.reg(b, w, RBX as u32), self.reg(b, w, RCX as u32));
        let (val_low, val_high) = (b.select(equal, new_low, low), b.select(equal, new_high, high));
        b.store(w, addr, val_low);
        b.store(w, second, val_high);
        for (reg, val) in [(RAX, low), (RDX, high)] {
            let old = b.get(reg);
            let val = b.select(equal, old, val);
            b.set(reg, val);
        }
        let zero = b.shl(64, equal, 6);
        self.flags.replace(b, ZF, zero);
    }

    // ---- String instructions ----
    //
    // A repeated instruction performs one step and then jumps back to itself,
    // so that a fault finds the registers as the processor leaves them.

    fn string(&mut self, b: &mut Builder, opcode: u32) -> u64 {
        let w = if opcode & 1 == 0 { 8 } else { self.operand_width() };
        let aw = self.address_width();
        let next = self.next();
        let repeats = self.repeat != 0;
        if repeats {
            let count = b.get(RCX);
            let count = b.zext(aw, count);
            let none = b.alu_c(Code::Eq, aw, count, 0);
            b.leave(none, next);
            let rest = b.add_c(aw, count, !0);
            b.set(RCX, rest);
        }
        let flags = b.get(EFLAGS);
        let down = b.and_c(flags, DF);
        let (minus, plus) = (b.c((w as u64 / 8).wrapping_neg() & mask(aw)), b.c(w as u64 / 8));
        let step = b.select(down, minus, plus);
        let pointer = |b: &mut Builder, reg: usize| {
            let val = b.get(reg);
            b.zext(aw, val)
        };
        let source = |b: &mut Builder| {
            let addr = pointer(b, RSI);
            let Some(slot) = self.segment else { return addr };
            let base = b.get(slot);
            b.add(self.word(), addr, base)
        };
        let advance = |b: &mut Builder, reg: usize| {
            let val = pointer(b, reg);
            let new = b.add(aw, val, step);
            b.set(reg, new);
        };
        match opcode & !1 {
            /* MOVS */ 0xA4 => {
                let (from, to) = (source(b), pointer(b, RDI));
                let val = b.load(w, from);
                b.store(w, to, val);
                advance(b, RSI);
                advance(b, RDI);
            }
            /* CMPS */ 0xA6 => {
                let (first, second) = (source(b), pointer(b, RDI));
                let (x, y) = (b.load(w, first), b.load(w, second));
                advance(b, RSI);
                advance(b, RDI);
                self.flags.sub(b, w, x, y);
            }
            /* STOS */ 0xAA => {
                let to = pointer(b, RDI);
                let val = self.reg(b, w, RAX as u32);
                b.store(w, to, val);
                advance(b, RDI);
            }
            /* LODS */ 0xAC => {
                let from = source(b);
                let val = b.load(w, from);
                advance(b, RSI);
                self.set_reg(b, w, RAX as u32, val);
            }
            /* SCAS */ _ => {
                let from = pointer(b, RDI);
                let (x, y) = (self.reg(b, w, RAX as u32), b.load(w, from));
                advance(b, RDI);
                self.flags.sub(b, w, x, y);
            }
        }
        if !repeats { return next; }
        if matches!(opcode & !1, 0xA6 | 0xAE) {
            // REPE goes on while the operands are equal, REPNE while they differ
            let stop = self.flags.holds(b, if self.repeat == 0xF3 { 5 } else { 4 });
            b.leave(stop, next);
        }
        self.start
    }

    // ---- Instructions ----

    fn helper(&mut self, b: &mut Builder, run: HelperFn, args: [u64; 3], reads: u128, writes: u128) {
        b.helper(Helper { run, args, reads, writes, addresses: reads & 1 << SCRATCH, exact: false });
    }

    fn branch_to(&mut self, b: &mut Builder, cond: Val, offset: u64, test: Option<Equality>) -> u64 {
        let next = self.next();
        b.branch_on(cond, self.wrap(next.wrapping_add(offset)), next, test);
        next
    }

    // A conditional jump. JE and JNE also count the bytes that the values behind
    // ZF have in common.
    fn jcc(&mut self, b: &mut Builder, cond: u32, offset: u64) -> u64 {
        let holds = self.flags.holds(b, cond);
        let test = (cond & 14 == 4 && b.value_profile).then(|| self.flags.equality(b));
        self.branch_to(b, holds, offset, test)
    }

    fn flags_image(&mut self, b: &mut Builder) -> Val {
        let (raw, system) = (self.flags.raw(b), b.get(EFLAGS));
        let both = b.or(raw, system);
        b.alu_c(Code::Or, 64, both, FIXED_FLAGS | if self.kernel { 0 } else { machine::IF })
    }

    fn set_flags_image(&mut self, b: &mut Builder, val: Val) {
        self.flags.set_raw(b, val);
        let system = b.and_c(val, SYSTEM_FLAGS | if self.kernel { machine::IF } else { 0 });
        b.set(EFLAGS, system);
    }

    // The content of a segment register: what the snapshot says, or the selectors
    // that Linux gives to programs
    fn selector(&self, b: &mut Builder, reg: u32) -> Option<Val> {
        if self.outside {
            let selector = *self.selectors.get(reg as usize)?;
            if selector.is_none() { b.stop(Stop::Lacks, machine::ES + reg as u64); }
            return selector.map(|selector| b.c(selector));
        }
        Some(b.c(match (self.long, reg) {
            (true, 1) => 0x33,
            (true, 2) => 0x2B,
            (true, _) | (_, 4) => 0,
            (_, 1) => 0x23,
            (_, 5) => 0x63,
            _ => 0x2B,
        }))
    }

    // Instructions with one opcode byte that only a kernel may run. Returns whether
    // this is one of them.
    fn kernel_byte(&mut self, b: &mut Builder, opcode: u32) -> bool {
        match opcode {
            // Ports: INS, OUTS, IN and OUT
            0x6C..=0x6F | 0xEC..=0xEF => b.stop(Stop::Leave, 0),
            0xE4..=0xE7 => {
                self.imm(1);
                b.stop(Stop::Leave, 0);
            }
            0xF4 => b.stop(Stop::Leave, 0),
            0xFA | 0xFB => set_interrupts(b, machine::IF, opcode == 0xFB),
            _ => return false,
        }
        true
    }

    // The same for instructions behind the byte 0F
    fn kernel_two_byte(&mut self, b: &mut Builder, opcode: u32) -> bool {
        match opcode {
            // LLDT, LTR and the like. VERW only clears buffers of the processor.
            0x00 => {
                let m = self.modrm(b, 0);
                if m.raw >> 3 & 7 == 5 {
                    let set = b.c(ZF);
                    self.flags.replace(b, ZF, set);
                } else {
                    b.stop(Stop::Leave, 0);
                }
            }
            // CLTS clears the task flag. INVD and WBINVD only concern the caches.
            0x06 => self.helper(b, machine::change_control, [machine::CR0, NOWHERE, 8], 0, 0),
            0x08 | 0x09 => {}
            // SYSRET, SYSENTER and SYSEXIT
            0x07 | 0x34 | 0x35 => b.stop(Stop::Leave, 0),
            // Control and debug registers, whose operand is always a register
            0x20..=0x23 => {
                let raw = self.byte();
                let (reg, slot) = (raw >> 3 & 7 | (self.rex & 4) << 1, raw & 7 | (self.rex & 1) << 3);
                let args = [if opcode & 1 == 0 { machine::CR0 } else { machine::DR0 } + reg as u64, slot as u64, 0];
                if opcode & 2 == 0 { self.helper(b, machine::read_control, args, 0, 1 << slot); } else {
                    self.helper(b, machine::write_control, args, 1 << slot, 0);
                }
            }
            0x30 => self.helper(b, machine::write_msr, [0; 3], slots(&[RAX, RCX, RDX]), slots(&[TLS, TLS2])),
            0x32 => self.helper(b, machine::read_msr, [0; 3], slots(&[RCX, TLS, TLS2]), slots(&[RAX, RDX])),
            _ => return false,
        }
        true
    }

    // Instructions behind 0F 01. Programs run a few of them as well.
    fn system_group(&mut self, b: &mut Builder) -> Option<u64> {
        let raw = self.peek();
        if raw >> 6 != 3 {
            let m = self.modrm(b, 0);
            // INVLPG only concerns the cache of the page tables
            if m.raw >> 3 & 7 != 7 { b.stop(Stop::Leave, 0); }
            return self.kernel.then(|| self.next());
        }
        self.byte();
        match raw {
            0xD0 => self.helper(b, machine::read_extended_control, [0; 3], 1 << RCX, slots(&[RAX, RDX])),
            0xF9 => self.helper(b, x86::rdtsc, [1, 0, 0], 0, slots(&[RAX, RDX, RCX])),
            _ if !self.kernel => return None,
            // CLAC, STAC and SWAPGS
            0xCA | 0xCB => set_interrupts(b, machine::AC, raw == 0xCB),
            0xF8 => self.helper(b, machine::swap_gs, [0; 3], 1 << TLS2, 1 << TLS2),
            _ => b.stop(Stop::Leave, 0),
        }
        Some(self.next())
    }

    // Instructions with one opcode byte. Returns the address to continue at, or
    // None for an unknown instruction.
    fn one_byte(&mut self, b: &mut Builder, opcode: u32) -> Option<u64> {
        // Most opcodes come in pairs, the first of which works on bytes
        let w = if opcode & 1 == 0 { 8 } else { self.operand_width() };
        let wide = self.operand_width();
        let returns = opcode == 0xCF && self.long && w == 64;
        if self.kernel && !returns && self.kernel_byte(b, opcode) { return Some(self.next()); }
        match opcode {
            0x00..=0x3F if opcode & 7 < 6 => {
                let kind = opcode >> 3;
                match opcode & 7 {
                    0 | 1 => {
                        let m = self.modrm(b, 0);
                        let y = self.reg(b, w, m.reg);
                        self.alu_to(b, kind, w, m.rm, y);
                    }
                    2 | 3 => {
                        let m = self.modrm(b, 0);
                        let y = self.read(b, w, m.rm);
                        self.alu_to(b, kind, w, Place::Reg(m.reg), y);
                    }
                    _ => {
                        let imm = if w == 8 { self.imm(1) } else { self.wide_imm(w) };
                        let y = b.c(imm);
                        self.alu_to(b, kind, w, Place::Reg(0), y);
                    }
                }
            }
            0x27 | 0x2F | 0x37 | 0x3F if !self.long => self.decimal(b, opcode, 0),
            0x40..=0x4F if !self.long => self.step(b, wide, Place::Reg(opcode & 7), opcode & 8 != 0),
            0x50..=0x57 => {
                let (w, reg) = (self.stack_width(), opcode & 7 | (self.rex & 1) << 3);
                let val = self.reg(b, w, reg);
                self.push(b, w, val);
            }
            0x58..=0x5F => {
                let (w, reg) = (self.stack_width(), opcode & 7 | (self.rex & 1) << 3);
                let val = self.pop(b, w);
                self.set_reg(b, w, reg, val);
            }
            0x60 if !self.long => {
                let registers: [Val; 8] = std::array::from_fn(|i| self.reg(b, wide, i as u32));
                for val in registers { self.push(b, wide, val); }
            }
            0x61 if !self.long => {
                for reg in (0..8).rev() {
                    let val = self.pop(b, wide);
                    if reg != 4 { self.set_reg(b, wide, reg, val); }
                }
            }
            0x63 if self.long => {
                let m = self.modrm(b, 0);
                let val = self.read(b, 32, m.rm);
                let val = b.sext(32, wide.max(32), val);
                self.set_reg(b, wide, m.reg, val);
            }
            0x68 | 0x6A => {
                let w = self.stack_width();
                let imm = if opcode == 0x6A { self.signed_imm(1) } else { self.wide_imm(w.min(32)) };
                let val = b.c(if opcode == 0x68 && w == 64 { sext(imm, 32) } else { imm } & mask(w));
                self.push(b, w, val);
            }
            0x69 | 0x6B => {
                let size = if opcode == 0x6B { 1 } else if wide == 16 { 2 } else { 4 };
                let m = self.modrm(b, size);
                let x = self.read(b, wide, m.rm);
                let imm = self.signed_imm(size) & mask(wide);
                let y = b.c(imm);
                self.multiply_to(b, wide, m.reg, x, y);
            }
            0x70..=0x7F => {
                let offset = self.signed_imm(1);
                return Some(self.jcc(b, opcode & 15, offset));
            }
            0x80..=0x83 => {
                if opcode == 0x82 && self.long { return None; }
                let size = if opcode == 0x81 { if w == 16 { 2 } else { 4 } } else { 1 };
                let m = self.modrm(b, size);
                let imm = self.signed_imm(size) & mask(w);
                let y = b.c(imm);
                self.alu_to(b, m.raw >> 3 & 7, w, m.rm, y);
            }
            0x84 | 0x85 => {
                let m = self.modrm(b, 0);
                let (x, y) = (self.read(b, w, m.rm), self.reg(b, w, m.reg));
                let result = b.and(x, y);
                self.flags.logic(b, w, result);
            }
            0x86 | 0x87 => {
                let m = self.modrm(b, 0);
                let (x, y) = (self.read(b, w, m.rm), self.reg(b, w, m.reg));
                self.write(b, w, m.rm, y);
                self.set_reg(b, w, m.reg, x);
            }
            0x88 | 0x89 => {
                let m = self.modrm(b, 0);
                let val = self.reg(b, w, m.reg);
                match m.rm {
                    Place::Reg(4) if w >= 32 => self.set_sp(b, w, val),
                    place => self.write(b, w, place, val),
                }
            }
            0x8A | 0x8B => {
                let m = self.modrm(b, 0);
                let val = self.read(b, w, m.rm);
                if m.reg == 4 && w >= 32 { self.set_sp(b, w, val); } else { self.set_reg(b, w, m.reg, val); }
            }
            0x8C => {
                let m = self.modrm(b, 0);
                let Some(val) = self.selector(b, m.raw >> 3 & 7) else { return b.done.then(|| self.next()) };
                let w = if matches!(m.rm, Place::Mem(_)) { 16 } else { wide };
                self.write(b, w, m.rm, val);
            }
            0x8D => {
                self.segment = None;
                let m = self.modrm(b, 0);
                let Place::Mem(addr) = m.rm else { return None };
                let val = b.zext(wide, addr);
                if m.reg == 4 && wide >= 32 { self.set_sp(b, wide, val); } else { self.set_reg(b, wide, m.reg, val); }
            }
            0x8E => {
                // The thread area itself supplies the base address, so the
                // selector has no effect. In a kernel, FS and GS take their base
                // from a table.
                let m = self.modrm(b, 0);
                self.read(b, 16, m.rm);
                if self.kernel && matches!(m.raw >> 3 & 7, 4 | 5) { b.stop(Stop::Leave, 0); }
            }
            0x8F => {
                let w = self.stack_width();
                let val = self.pop(b, w);
                // The address counts from the new stack pointer
                let m = self.modrm(b, 0);
                self.write(b, w, m.rm, val);
            }
            0x90 if self.rex & 1 == 0 => {}
            0x90..=0x97 => {
                let reg = opcode & 7 | (self.rex & 1) << 3;
                let (x, y) = (self.reg(b, wide, 0), self.reg(b, wide, reg));
                self.set_reg(b, wide, 0, y);
                self.set_reg(b, wide, reg, x);
            }
            0x98 => {
                let val = self.reg(b, wide / 2, 0);
                let val = b.sext(wide / 2, wide, val);
                self.set_reg(b, wide, 0, val);
            }
            0x99 => {
                let val = self.reg(b, wide, 0);
                let val = b.alu_c(Code::Sar, wide, val, wide as u64 - 1);
                self.set_reg(b, wide, 2, val);
            }
            0x9B => {}
            0x9C => {
                let w = self.stack_width();
                let image = self.flags_image(b);
                let image = b.zext(w, image);
                self.push(b, w, image);
            }
            0x9D => {
                let w = self.stack_width();
                let val = self.pop(b, w);
                self.set_flags_image(b, val);
            }
            0x9E => {
                let rax = b.get(RAX);
                let image = b.shr(64, rax, 8);
                let image = b.and_c(image, SF | ZF | AF | PF | CF);
                self.flags.replace(b, SF | ZF | AF | PF | CF, image);
            }
            0x9F => {
                let image = self.flags.raw(b);
                let image = b.and_c(image, SF | ZF | AF | PF | CF);
                let image = b.alu_c(Code::Or, 64, image, 2);
                let rax = b.get(RAX);
                let kept = b.and_c(rax, !0xFF00);
                let moved = b.shl(64, image, 8);
                let new = b.or(kept, moved);
                b.set(RAX, new);
            }
            0xA0..=0xA3 => {
                let offset = self.imm(self.address_width() as usize / 8);
                let mut addr = b.c(offset);
                if let Some(slot) = self.segment {
                    let base = b.get(slot);
                    addr = b.add(self.word(), addr, base);
                }
                if opcode < 0xA2 {
                    let val = b.load(w, addr);
                    self.set_reg(b, w, 0, val);
                } else {
                    let val = self.reg(b, w, 0);
                    b.store(w, addr, val);
                }
            }
            0xA4..=0xA7 | 0xAA..=0xAF => return Some(self.string(b, opcode)),
            0xA8 | 0xA9 => {
                let imm = if w == 8 { self.imm(1) } else { self.wide_imm(w) };
                let x = self.reg(b, w, 0);
                let result = b.and_c(x, imm);
                self.flags.logic(b, w, result);
            }
            0xB0..=0xB7 => {
                let imm = self.imm(1);
                let val = b.c(imm);
                self.set_reg(b, 8, opcode & 7 | (self.rex & 1) << 3, val);
            }
            0xB8..=0xBF => {
                let imm = self.imm(wide as usize / 8);
                let val = b.c(imm);
                self.set_reg(b, wide, opcode & 7 | (self.rex & 1) << 3, val);
            }
            0xC0 | 0xC1 => {
                let m = self.modrm(b, 1);
                let count = self.imm(1) as u32;
                self.shift(b, m.raw >> 3 & 7, w, m.rm, Count::Known(count));
            }
            0xC2 | 0xC3 => {
                let extra = if opcode == 0xC2 { self.imm(2) } else { 0 };
                let target = self.pop(b, self.word());
                if extra != 0 {
                    let sp = b.get(RSP);
                    let new = b.add_c(self.word(), sp, extra);
                    b.set(RSP, new);
                }
                b.jump_to(target);
            }
            0xC6 | 0xC7 => {
                let size = (w as usize / 8).min(4);
                let m = self.modrm(b, size);
                if m.raw >> 3 & 7 != 0 { return None; }
                let imm = self.signed_imm(size) & mask(w);
                let val = b.c(imm);
                self.write(b, w, m.rm, val);
            }
            0xC8 => {
                let (size, level) = (self.imm(2), self.imm(1));
                if level & 31 != 0 { return None; }
                let w = self.stack_width();
                let frame = self.reg(b, w, RBP as u32);
                self.push(b, w, frame);
                let sp = b.get(RSP);
                b.set(RBP, sp);
                let new = b.add_c(self.word(), sp, size.wrapping_neg());
                self.set_sp(b, self.word(), new);
            }
            0xC9 => {
                let frame = b.get(RBP);
                b.set(RSP, frame);
                let w = self.stack_width();
                let val = self.pop(b, w);
                self.set_reg(b, w, RBP as u32, val);
            }
            0xCC => b.stop(Stop::Breakpoint, 0),
            0xCD => {
                match self.imm(1) {
                    0x80 if !self.long => {}
                    0x2E if self.outside => {}
                    // With this one, Windows ends a program that found itself broken
                    0x29 if self.outside => {
                        b.stop(Stop::Abort, 0);
                        return Some(self.next());
                    }
                    _ => return None,
                }
                b.set_c(NEXT_PC, self.next());
                b.stop(Stop::Syscall, 0);
            }
            // IRETQ to code of the same privilege. Windows continues a program this way
            // after an exception.
            0xCF if returns => {
                let sp = b.get(RSP);
                let [target, segment, flags, stack] = std::array::from_fn(|i| {
                    let at = b.add_c(64, sp, 8 * i as u64);
                    b.load(64, at)
                });
                let Some(current) = self.selector(b, 1) else { return b.done.then(|| self.next()) };
                let segment = b.and_c(segment, 0xFFFF);
                let differs = b.xor(segment, current);
                b.trap(differs, Stop::Leave, target);
                self.set_flags_image(b, flags);
                b.set(RSP, stack);
                b.jump_to(target);
            }
            0xD0..=0xD3 => {
                let m = self.modrm(b, 0);
                let count = if opcode & 2 == 0 { Count::Known(1) } else { Count::In(self.reg(b, 8, RCX as u32)) };
                self.shift(b, m.raw >> 3 & 7, w, m.rm, count);
            }
            0xD4 | 0xD5 if !self.long => {
                let base = self.imm(1);
                self.decimal(b, opcode, base);
            }
            0xD7 => {
                let (table, index) = (b.get(RBX), self.reg(b, 8, 0));
                let mut addr = b.add(self.address_width(), table, index);
                if let Some(slot) = self.segment {
                    let base = b.get(slot);
                    addr = b.add(self.word(), addr, base);
                }
                let val = b.load(8, addr);
                self.set_reg(b, 8, 0, val);
            }
            0xD8..=0xDF => return self.x87(b, opcode & 7),
            0xE0..=0xE3 => {
                let offset = self.signed_imm(1);
                let aw = self.address_width();
                let count = b.get(RCX);
                let mut count = b.zext(aw, count);
                if opcode != 0xE3 {
                    count = b.add_c(aw, count, !0);
                    b.set(RCX, count);
                }
                let mut cond = b.alu_c(if opcode == 0xE3 { Code::Eq } else { Code::Ne }, aw, count, 0);
                if opcode < 0xE2 {
                    let zero = self.flags.holds(b, if opcode == 0xE1 { 4 } else { 5 });
                    cond = b.and(cond, zero);
                }
                return Some(self.branch_to(b, cond, offset, None));
            }
            0xE8 | 0xE9 | 0xEB => {
                let offset = self.signed_imm(if opcode == 0xEB { 1 } else { 4 });
                let next = self.next();
                if opcode == 0xE8 { self.push_return(b, next); }
                return Some(self.wrap(next.wrapping_add(offset)));
            }
            0xF1 => b.stop(Stop::Breakpoint, 0),
            0xF5 => {
                let carry = self.flags.carry(b);
                let carry = b.flip(carry);
                self.flags.replace(b, CF, carry);
            }
            0xF6 | 0xF7 => return self.group3(b, w),
            0xF8 | 0xF9 => {
                let carry = b.c(opcode as u64 & 1);
                self.flags.replace(b, CF, carry);
            }
            0xFC | 0xFD => {
                let old = b.get(EFLAGS);
                let kept = b.and_c(old, !DF);
                let new = b.alu_c(Code::Or, 64, kept, if opcode & 1 != 0 { DF } else { 0 });
                b.set(EFLAGS, new);
            }
            0xFE | 0xFF => {
                let m = self.modrm(b, 0);
                let kind = m.raw >> 3 & 7;
                if opcode == 0xFE && kind > 1 { return None; }
                match kind {
                    0 | 1 => self.step(b, w, m.rm, kind == 1),
                    2 | 4 => {
                        let target = self.read(b, self.word(), m.rm);
                        if kind == 2 { self.push_return(b, self.next()); }
                        b.jump_to(target);
                    }
                    6 => {
                        let w = self.stack_width();
                        let val = self.read(b, w, m.rm);
                        self.push(b, w, val);
                    }
                    3 | 5 if self.outside && matches!(m.rm, Place::Mem(_)) => b.stop(Stop::Leave, 0),
                    _ => return None,
                }
            }
            // Far calls, jumps and returns. A 32-bit program enters 64-bit Windows
            // through one of them.
            0x9A | 0xEA if self.outside && !self.long => {
                self.imm(wide as usize / 8);
                self.imm(2);
                b.stop(Stop::Leave, 0);
            }
            0xCA | 0xCB | 0xCF if self.outside => b.stop(Stop::Leave, 0),
            _ => return None,
        }
        Some(self.next())
    }

    fn decimal(&mut self, b: &mut Builder, opcode: u32, base: u64) {
        let used = slots(&[RAX, CC_OP, CC_A, CC_B]);
        self.helper(b, x86::decimal, [opcode as u64, base, 0], used, slots(&[RAX, CC_OP, CC_A]));
        self.flags = Flags::new();
    }

    // TEST, NOT, NEG, MUL, IMUL, DIV and IDIV
    fn group3(&mut self, b: &mut Builder, w: u8) -> Option<u64> {
        let kind = self.peek() >> 3 & 7;
        let size = if kind < 2 { (w as usize / 8).min(4) } else { 0 };
        let m = self.modrm(b, size);
        let x = self.read(b, w, m.rm);
        match kind {
            0 | 1 => {
                let imm = self.signed_imm(size) & mask(w);
                let result = b.and_c(x, imm);
                self.flags.logic(b, w, result);
            }
            2 => {
                let result = b.not(w, x);
                self.write(b, w, m.rm, result);
            }
            3 => {
                let zero = b.c(0);
                self.flags.sub(b, w, zero, x);
                let result = b.sub(w, zero, x);
                self.write(b, w, m.rm, result);
            }
            4 | 5 => self.multiply(b, w, x, kind == 5),
            _ => self.divide(b, w, x, kind == 7),
        }
        Some(self.next())
    }

    // The byte that the decoder reads next
    pub fn peek(&self) -> u32 { if self.at < self.limit { self.bytes[self.at] as u32 } else { 0 } }

    // Instructions behind the byte 0F
    fn two_byte(&mut self, b: &mut Builder) -> Option<u64> {
        let opcode = self.byte();
        let wide = self.operand_width();
        let w = if opcode & 1 == 0 { 8 } else { wide };
        if self.kernel && self.kernel_two_byte(b, opcode) { return Some(self.next()); }
        match opcode {
            0x01 if self.outside => return self.system_group(b),
            0x05 if self.long => {
                let next = self.next();
                let image = self.flags_image(b);
                b.set(11, image);
                b.set_c(RCX, next);
                b.set_c(NEXT_PC, next);
                b.stop(Stop::Syscall, 0);
            }
            0x0D | 0x18..=0x1F => {
                // Hints, some of which name memory that nobody touches
                self.modrm(b, 0);
            }
            0x31 => self.helper(b, x86::rdtsc, [0; 3], 0, slots(&[RAX, RDX])),
            0x40..=0x4F => {
                let m = self.modrm(b, 0);
                let (x, old) = (self.read(b, wide, m.rm), self.reg(b, wide, m.reg));
                let cond = self.flags.holds(b, opcode & 15);
                let val = b.select(cond, x, old);
                self.set_reg(b, wide, m.reg, val);
            }
            0x80..=0x8F => {
                let offset = self.signed_imm(4);
                return Some(self.jcc(b, opcode & 15, offset));
            }
            0x90..=0x9F => {
                let m = self.modrm(b, 0);
                let cond = self.flags.holds(b, opcode & 15);
                self.write(b, 8, m.rm, cond);
            }
            0xA0 | 0xA8 => {
                let w = self.stack_width();
                let Some(val) = self.selector(b, opcode >> 3 & 7) else { return b.done.then(|| self.next()) };
                self.push(b, w, val);
            }
            0xA1 | 0xA9 => {
                let w = self.stack_width();
                self.pop(b, w);
            }
            0xA2 => self.helper(b, x86::cpuid, [0; 3], slots(&[RAX, RCX]), slots(&[RAX, RCX, RDX, RBX])),
            0xA3 | 0xAB | 0xB3 | 0xBB => {
                let m = self.modrm(b, 0);
                let index = self.reg(b, wide, m.reg);
                self.bit_test(b, opcode >> 3 & 3, wide, m.rm, index);
            }
            0xBA => {
                let m = self.modrm(b, 1);
                let kind = m.raw >> 3 & 7;
                if kind < 4 { return None; }
                let index = self.imm(1) & (wide as u64 - 1);
                let index = b.c(index);
                self.bit_test(b, kind & 3, wide, m.rm, index);
            }
            0xA4 | 0xAC => {
                let m = self.modrm(b, 1);
                let y = self.reg(b, wide, m.reg);
                let count = self.imm(1) as u32;
                self.double_shift(b, wide, m.rm, y, Count::Known(count), opcode == 0xA4);
            }
            0xA5 | 0xAD => {
                let m = self.modrm(b, 0);
                let (y, count) = (self.reg(b, wide, m.reg), self.reg(b, 8, RCX as u32));
                self.double_shift(b, wide, m.rm, y, Count::In(count), opcode == 0xA5);
            }
            0xAE => return self.group15(b),
            0xAF => {
                let m = self.modrm(b, 0);
                let (x, y) = (self.reg(b, wide, m.reg), self.read(b, wide, m.rm));
                self.multiply_to(b, wide, m.reg, x, y);
            }
            0xB0 | 0xB1 => {
                let m = self.modrm(b, 0);
                let new = self.reg(b, w, m.reg);
                self.compare_exchange(b, w, m.rm, new);
            }
            0xB6 | 0xB7 | 0xBE | 0xBF => {
                let m = self.modrm(b, 0);
                let from = if opcode & 1 == 0 { 8 } else { 16 };
                let val = self.read(b, from, m.rm);
                let val = if opcode >= 0xBE { b.sext(from, wide, val) } else { val };
                self.set_reg(b, wide, m.reg, val);
            }
            0xB8 if self.repeat == 0xF3 => {
                let m = self.modrm(b, 0);
                let x = self.read(b, wide, m.rm);
                let count = b.un(Code::Popcnt, wide, x);
                let zero = b.alu_c(Code::Eq, wide, x, 0);
                let image = b.shl(64, zero, 6);
                self.flags.set_raw(b, image);
                self.set_reg(b, wide, m.reg, count);
            }
            0xBC | 0xBD => {
                let m = self.modrm(b, 0);
                let x = self.read(b, wide, m.rm);
                let up = opcode == 0xBC;
                let count = b.un(if up { Code::Ctz } else { Code::Clz }, wide, x);
                if self.repeat == 0xF3 {
                    // TZCNT and LZCNT
                    let (none, zero) = (b.alu_c(Code::Eq, wide, x, 0), b.alu_c(Code::Eq, 64, count, 0));
                    let moved = b.shl(64, zero, 6);
                    let image = b.or(moved, none);
                    self.flags.set_raw(b, image);
                    self.set_reg(b, wide, m.reg, count);
                } else {
                    self.flags.logic(b, wide, x);
                    // BSR names the position of the bit. Zero keeps the register.
                    let found = if up { count } else { b.alu_c(Code::Xor, 64, count, wide as u64 - 1) };
                    let old = b.get(m.reg as usize);
                    self.set_reg(b, wide, m.reg, found);
                    let new = b.get(m.reg as usize);
                    let any = b.alu_c(Code::Ne, wide, x, 0);
                    let val = b.select(any, new, old);
                    b.set(m.reg as usize, val);
                }
            }
            0xC0 | 0xC1 => {
                let m = self.modrm(b, 0);
                let (x, y) = (self.read(b, w, m.rm), self.reg(b, w, m.reg));
                self.flags.add(b, w, x, y);
                let sum = b.add(w, x, y);
                // The sum wins if both operands are the same register
                if let Place::Mem(addr) = m.rm { b.store(w, addr, sum); }
                self.set_reg(b, w, m.reg, x);
                if let Place::Reg(reg) = m.rm { self.set_reg(b, w, reg, sum); }
            }
            0xC3 if self.mandatory == 0 => {
                let m = self.modrm(b, 0);
                let Place::Mem(addr) = m.rm else { return None };
                let val = self.reg(b, wide, m.reg);
                b.store(wide, addr, val);
            }
            0xC7 => {
                let m = self.modrm(b, 0);
                let (1, Place::Mem(addr)) = (m.raw >> 3 & 7, m.rm) else { return None };
                self.compare_exchange_pair(b, addr);
            }
            0xC8..=0xCF => {
                let reg = opcode & 7 | (self.rex & 1) << 3;
                let val = self.reg(b, wide, reg);
                // Processors clear a register of 16 bits
                let val = if wide == 16 { b.c(0) } else { b.un(Code::Bswap, wide, val) };
                self.set_reg(b, wide, reg, val);
            }
            _ => return self.vector(b, opcode).then(|| self.next()),
        }
        Some(self.next())
    }

    // FXSAVE, FXRSTOR, LDMXCSR, STMXCSR and the fences
    fn group15(&mut self, b: &mut Builder) -> Option<u64> {
        let m = self.modrm(b, 0);
        let Place::Mem(addr) = m.rm else {
            let Place::Reg(reg) = m.rm else { unreachable!() };
            if self.repeat == 0xF3 && self.outside && self.long && m.raw >> 3 & 7 < 4 {
                // RDFSBASE, RDGSBASE, WRFSBASE and WRGSBASE
                let (w, slot) = (self.operand_width(), [TLS, TLS2][(m.raw >> 3 & 1) as usize]);
                if m.raw & 0x10 == 0 {
                    let base = b.get(slot);
                    self.set_reg(b, w, reg, base);
                } else {
                    let base = self.reg(b, w, reg);
                    b.set(slot, base);
                }
                return Some(self.next());
            }
            // LFENCE, MFENCE and SFENCE
            return (m.raw >= 0xE8).then(|| self.next());
        };
        let count = if self.long { 16 } else { 8 };
        let registers = (0..2 * count).fold(0, |acc, i| acc | 1u128 << (crate::state::FP + i));
        match m.raw >> 3 & 7 {
            kind @ (0 | 1) => {
                b.set(SCRATCH, addr);
                let args = [count as u64, 0, 0];
                if kind == 0 { self.helper(b, x86::fxsave, args, registers | 1 << SCRATCH, 0); } else {
                    self.helper(b, x86::fxrstor, args, 1 << SCRATCH, registers);
                }
            }
            2 => {
                let val = b.load(32, addr);
                b.set(T0, val);
                b.set(SCRATCH, addr);
                self.helper(b, x86::ldmxcsr, [0; 3], 1 << T0 | 1 << SCRATCH, 0);
            }
            3 => {
                b.set(SCRATCH, addr);
                self.helper(b, x86::stmxcsr, [0; 3], 1 << SCRATCH, 0);
            }
            // CLFLUSH
            7 => {}
            _ => return None,
        }
        Some(self.next())
    }

    fn x87(&mut self, b: &mut Builder, escape: u32) -> Option<u64> {
        let m = self.modrm(b, 0);
        let reg = m.raw >> 3 & 7;
        if !x86::x87::is_valid(escape, m.raw) { return None; }
        let (mut reads, mut writes) = (0, 0);
        if let Place::Mem(addr) = m.rm {
            match x86::x87::loads(escape, reg) {
                Some(size) => {
                    let low = b.load((8 * size.min(8)) as u8, addr);
                    b.set(T0, low);
                    if size > 8 {
                        let next = b.add_c(self.word(), addr, 8);
                        let high = b.load(16, next);
                        b.set(T1, high);
                        reads |= 1 << T1;
                    }
                    reads |= 1 << T0;
                }
                None => {
                    b.set(SCRATCH, addr);
                    reads |= 1 << SCRATCH;
                }
            }
        } else {
            match (escape, reg) {
                (2 | 3, 0..=3) => {
                    // FCMOV: below, equal, below or equal, and unordered
                    let cond = [2, 4, 6, 10][reg as usize] + (escape & 1);
                    let cond = self.flags.holds(b, cond);
                    b.set(T0, cond);
                    reads |= 1 << T0;
                }
                (3 | 7, 5 | 6) => writes |= slots(&[CC_OP, CC_A]),
                (7, 4) => (reads, writes) = (1 << RAX, 1 << RAX),
                _ => {}
            }
        }
        self.helper(b, x86::x87::run, [escape as u64, m.raw as u64, 0], reads, writes);
        if writes & 1 << CC_OP != 0 { self.flags = Flags::new(); }
        Some(self.next())
    }
}

impl FrontEnd for X86 {
    fn size(&self) -> usize { self.at.min(self.limit) }

    fn lift(&mut self, emu: &Emulator, b: &mut Builder, pc: u64) -> Result<u64, EmuExit> {
        // An instruction may end right before memory that the program cannot run
        self.limit = LONGEST;
        while read_code(emu, pc, &mut self.bytes[..self.limit]).is_err() {
            self.limit -= 1;
            if self.limit == 0 { return Err(EmuExit::ExecFault(VirtAddr(pc as usize))); }
        }
        (self.at, self.start) = (0, pc);
        (self.rex, self.mandatory, self.repeat) = (0, 0, 0);
        (self.operand16, self.narrow_address, self.segment) = (false, false, None);
        b.begin(pc);
        let flags = self.flags;
        let opcode = loop {
            let byte = self.byte();
            match byte {
                0x66 => self.operand16 = true,
                0x67 => self.narrow_address = true,
                0xF2 | 0xF3 => self.repeat = byte as u8,
                0xF0 | 0x2E | 0x36 | 0x3E | 0x26 => {}
                0x64 => self.segment = Some(TLS),
                0x65 => self.segment = Some(TLS2),
                0x40..=0x4F if self.long => {
                    // This prefix counts only right before the opcode
                    self.rex = byte;
                    if self.peek() & 0xF0 == 0x40 || matches!(self.peek(), 0x66 | 0x67 | 0xF2 | 0xF3 | 0xF0 | 0x2E | 0x36 | 0x3E | 0x26 | 0x64 | 0x65) {
                        self.rex = 0;
                    }
                }
                _ => break byte,
            }
            if self.at >= LONGEST { break 0xFF06; }
        };
        self.mandatory = if self.repeat != 0 { self.repeat } else if self.operand16 { 0x66 } else { 0 };
        // Addresses of 16 bits belong to a past that Linux programs never saw
        let known = !self.narrow_address || self.long;
        let next = match opcode {
            _ if !known => None,
            0x0F => self.two_byte(b),
            _ => self.one_byte(b, opcode),
        };
        if self.at > self.limit {
            let end = pc + self.limit as u64;
            // The rest may turn out to be code
            if emu.machine.as_ref().is_some_and(|machine| machine.is_open(end)) {
                b.withdraw();
                self.flags = flags;
                return Err(EmuExit::ExecFault(VirtAddr(pc as usize)));
            }
            b.cancel();
            if self.limit == LONGEST { b.stop(Stop::Illegal, opcode as u64); } else { b.stop(Stop::Fetch, end); }
            return Ok(end);
        }
        match next {
            Some(next) => Ok(next),
            None => {
                b.cancel();
                let word = u32::from_be_bytes(self.bytes[..4].try_into().unwrap());
                b.stop(Stop::Illegal, word as u64);
                Ok(self.next())
            }
        }
    }
}
