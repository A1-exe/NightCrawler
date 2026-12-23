// Vector instructions of x86: MMX, SSE and SSE2, and the parts of SSE3 to SSE4.2
// that compilers use.
//
// The intermediate language works on halves of 64 bits, and so does most of
// SSE. Where it has no operation of its own, a stub of host code computes one
// half (see x86/mod.rs).

use crate::il::fp::{INT_HOST, INT_ROUND, NAN_HOST};
use crate::il::{mask, slots, Builder, Code, Helper, Stop, Val};
use crate::lift::eflags::Flags;
use crate::lift::x86::{Place, RAX, RCX, RDI, RDX, X86};
use crate::state::{CC_A, CC_OP, FP};
use crate::x86::{self, stub, Key, Shape, MMX, T0};

// The operations that the intermediate language knows, by opcode: element width
// and code
fn packed_code(opcode: u32) -> Option<(Code, u8)> {
    Some(match opcode {
        0xFC => (Code::PAdd, 8),
        0xFD => (Code::PAdd, 16),
        0xFE => (Code::PAdd, 32),
        0xD4 => (Code::PAdd, 64),
        0xF8 => (Code::PSub, 8),
        0xF9 => (Code::PSub, 16),
        0xFA => (Code::PSub, 32),
        0xFB => (Code::PSub, 64),
        0x74 => (Code::PEq, 8),
        0x75 => (Code::PEq, 16),
        0x76 => (Code::PEq, 32),
        0x64 => (Code::PGtS, 8),
        0x65 => (Code::PGtS, 16),
        0x66 => (Code::PGtS, 32),
        0xDA => (Code::PMinU, 8),
        0xDE => (Code::PMaxU, 8),
        0xEA => (Code::PMinS, 16),
        0xEE => (Code::PMaxS, 16),
        0xD5 => (Code::PMul, 16),
        _ => return None,
    })
}

// What a stub computes for an opcode behind 0F, for integers
fn integer_shape(opcode: u32) -> Option<Shape> {
    match opcode {
        0x63 | 0x67 | 0x6B => Some(Shape::Join),
        0xD8 | 0xD9 | 0xDC | 0xDD | 0xE0 | 0xE3 | 0xE4 | 0xE5 | 0xE8 | 0xE9 | 0xEC | 0xED | 0xF5 | 0xF6 => Some(Shape::Half),
        _ => None,
    }
}

impl X86 {
    // ---- Registers ----

    fn halves(&self, b: &mut Builder, reg: u32) -> [Val; 2] {
        let slot = FP + 2 * reg as usize;
        [b.get(slot), b.get(slot + 1)]
    }

    fn set_halves(&self, b: &mut Builder, reg: u32, val: [Val; 2]) {
        let slot = FP + 2 * reg as usize;
        b.set(slot, val[0]);
        b.set(slot + 1, val[1]);
    }

    // Replace the low `w` bits of a register
    fn set_low(&self, b: &mut Builder, reg: u32, w: u8, val: Val) {
        let slot = FP + 2 * reg as usize;
        let val = if w == 64 { val } else {
            let old = b.get(slot);
            let kept = b.and_c(old, !mask(w));
            b.or(kept, val)
        };
        b.set(slot, val);
    }

    // All 128 bits of an operand. Most instructions insist on alignment.
    fn whole(&self, b: &mut Builder, place: Place, aligned: bool) -> [Val; 2] {
        match place {
            Place::Reg(reg) => self.halves(b, reg),
            Place::Mem(addr) => {
                if aligned { self.check_alignment(b, addr); }
                let next = b.add_c(self.word(), addr, 8);
                [b.push(Code::Load, 64, addr, 0, 0, 1), b.push(Code::Load, 64, next, 0, 0, 9)]
            }
        }
    }

    fn check_alignment(&self, b: &mut Builder, addr: Val) {
        let offset = b.and_c(addr, 15);
        b.trap(offset, Stop::Misaligned, addr);
    }

    fn store_whole(&self, b: &mut Builder, place: Place, val: [Val; 2], aligned: bool) {
        match place {
            Place::Reg(reg) => self.set_halves(b, reg, val),
            Place::Mem(addr) => {
                if aligned { self.check_alignment(b, addr); }
                let next = b.add_c(self.word(), addr, 8);
                b.store(64, addr, val[0]);
                b.store(64, next, val[1]);
            }
        }
    }

    // The low `w` bits of an operand
    fn low(&self, b: &mut Builder, w: u8, place: Place) -> Val {
        match place {
            Place::Reg(reg) => {
                let val = b.get(FP + 2 * reg as usize);
                b.zext(w, val)
            }
            Place::Mem(addr) => b.load(w, addr),
        }
    }

    fn mmx(&self, b: &mut Builder, w: u8, place: Place) -> Val {
        match place {
            Place::Reg(reg) => {
                let val = b.get(MMX + (reg & 7) as usize);
                b.zext(w, val)
            }
            Place::Mem(addr) => b.load(w, addr),
        }
    }

    // Element `at` of 32 bits out of two halves
    fn word_of(&self, b: &mut Builder, val: [Val; 2], at: u32) -> Val { b.bits(val[at as usize / 2], (at as u64 & 1) * 32, 32) }

    fn pair_of(&self, b: &mut Builder, low: ([Val; 2], u32), high: ([Val; 2], u32)) -> Val {
        if low.0 == high.0 && low.1 & 1 == 0 && high.1 == low.1 + 1 { return low.0[low.1 as usize / 2]; }
        let (low, high) = (self.word_of(b, low.0, low.1), self.word_of(b, high.0, high.1));
        let high = b.shl(64, high, 32);
        b.or(low, high)
    }

    // PMULUDQ: the product of the low elements of 32 bits, with all of its bits
    fn wide_product(&self, b: &mut Builder, x: Val, y: Val) -> Val {
        let (x, y) = (b.zext(32, x), b.zext(32, y));
        b.alu(Code::Mul, 64, x, y)
    }

    // ---- Stubs ----

    fn key(&self, shape: Shape, opcode: u32, imm: Option<u8>) -> Key {
        Key { shape, prefix: self.mandatory, map: 0x0F, opcode: opcode as u8, imm }
    }

    // Both halves of a result from the halves of the operands
    fn by_halves(&self, b: &mut Builder, key: Key, d: [Val; 2], s: [Val; 2], float: bool) -> [Val; 2] {
        let function = stub(key);
        let zero = b.c(0);
        let call = |b: &mut Builder, x, y| if float { b.call_fp(function, x, y, zero) } else { b.call(function, x, y, zero) };
        if key.shape == Shape::Join { [call(b, d[0], d[1]), call(b, s[0], s[1])] } else { [call(b, d[0], s[0]), call(b, d[1], s[1])] }
    }

    // ---- Instructions ----

    // Decode and translate an instruction behind 0F. Returns false for one that
    // does not exist.
    pub fn vector(&mut self, b: &mut Builder, opcode: u32) -> bool {
        match opcode {
            0x10..=0x17 | 0x28 | 0x29 | 0x2B | 0x6F | 0x7F | 0xE7 | 0xF0 | 0x6E | 0x7E | 0xD6 => self.vector_move(b, opcode),
            0x2A | 0x2C | 0x2D | 0x2E | 0x2F | 0x50..=0x5F | 0xC2 | 0xE6 | 0x7C | 0x7D | 0xD0 => self.vector_float(b, opcode),
            0x38 => self.map38(b),
            0x3A => self.map3a(b),
            _ => self.vector_integer(b, opcode),
        }
    }

    fn vector_move(&mut self, b: &mut Builder, opcode: u32) -> bool {
        let prefix = self.mandatory;
        let m = self.modrm(b, 0);
        let (reg, rm) = (m.reg, m.rm);
        let in_memory = matches!(rm, Place::Mem(_));
        match (opcode, prefix) {
            (0x10, 0 | 0x66) | (0x6F, 0xF3) | (0xF0, 0xF2) => {
                let val = self.whole(b, rm, false);
                self.set_halves(b, reg, val);
            }
            (0x11, 0 | 0x66) | (0x7F, 0xF3) => {
                let val = self.halves(b, reg);
                self.store_whole(b, rm, val, false);
            }
            (0x28, 0 | 0x66) | (0x6F, 0x66) => {
                let val = self.whole(b, rm, true);
                self.set_halves(b, reg, val);
            }
            (0x29 | 0x2B, 0 | 0x66) | (0x7F | 0xE7, 0x66) => {
                let val = self.halves(b, reg);
                self.store_whole(b, rm, val, true);
            }
            // MOVSS and MOVSD clear the rest of the register for an operand in
            // memory
            (0x10, _) => {
                let w = if prefix == 0xF3 { 32 } else { 64 };
                let val = self.low(b, w, rm);
                if in_memory {
                    let zero = b.c(0);
                    self.set_halves(b, reg, [val, zero]);
                } else {
                    self.set_low(b, reg, w, val);
                }
            }
            (0x11, _) => {
                let w = if prefix == 0xF3 { 32 } else { 64 };
                let val = self.low(b, w, Place::Reg(reg));
                match rm {
                    Place::Reg(to) => self.set_low(b, to, w, val),
                    Place::Mem(addr) => b.store(w, addr, val),
                }
            }
            (0x12 | 0x16, 0 | 0x66) => {
                let slot = FP + 2 * reg as usize + (opcode == 0x16) as usize;
                let val = match rm {
                    // MOVHLPS and MOVLHPS
                    Place::Reg(from) => self.halves(b, from)[(opcode == 0x12) as usize],
                    Place::Mem(addr) => b.load(64, addr),
                };
                b.set(slot, val);
            }
            (0x12, 0xF2) => {
                let val = self.low(b, 64, rm);
                self.set_halves(b, reg, [val, val]);
            }
            (0x12 | 0x16, _) => {
                // MOVSLDUP and MOVSHDUP
                let s = self.whole(b, rm, true);
                let at = (opcode == 0x16) as u32;
                let out = [0, 2].map(|i| self.pair_of(b, (s, i + at), (s, i + at)));
                self.set_halves(b, reg, out);
            }
            (0x13 | 0x17, 0 | 0x66) => {
                let Place::Mem(addr) = rm else { return false };
                let val = self.halves(b, reg)[(opcode == 0x17) as usize];
                b.store(64, addr, val);
            }
            (0x14 | 0x15, 0 | 0x66) => {
                let (d, s) = (self.halves(b, reg), self.whole(b, rm, true));
                let from = (opcode & 1) as usize;
                let out = if prefix == 0x66 { [d[from], s[from]] } else {
                    let code = |i| if i == 0 { Code::PZipLow } else { Code::PZipHigh };
                    [0, 1].map(|i| b.packed(code(i), 32, d[from], s[from], 0))
                };
                self.set_halves(b, reg, out);
            }
            (0x6F, 0) => {
                let val = self.mmx(b, 64, rm);
                b.set(MMX + (reg & 7) as usize, val);
            }
            (0x7F | 0xE7, 0) => {
                let val = self.mmx(b, 64, Place::Reg(reg));
                match rm {
                    Place::Reg(to) => b.set(MMX + (to & 7) as usize, val),
                    Place::Mem(addr) => b.store(64, addr, val),
                }
            }
            (0x6E, 0 | 0x66) => {
                let val = self.read(b, if self.rex_w() { 64 } else { 32 }, rm);
                if prefix == 0 { b.set(MMX + (reg & 7) as usize, val); } else {
                    let zero = b.c(0);
                    self.set_halves(b, reg, [val, zero]);
                }
            }
            (0x7E, 0 | 0x66) => {
                let w = if self.rex_w() { 64 } else { 32 };
                let val = if prefix == 0 { self.mmx(b, w, Place::Reg(reg)) } else { self.low(b, w, Place::Reg(reg)) };
                self.write(b, w, rm, val);
            }
            (0x7E, 0xF3) => {
                let (val, zero) = (self.low(b, 64, rm), b.c(0));
                self.set_halves(b, reg, [val, zero]);
            }
            (0xD6, 0x66) => {
                let (val, zero) = (self.low(b, 64, Place::Reg(reg)), b.c(0));
                match rm {
                    Place::Reg(to) => self.set_halves(b, to, [val, zero]),
                    Place::Mem(addr) => b.store(64, addr, val),
                }
            }
            // MOVQ2DQ and MOVDQ2Q
            (0xD6, 0xF3) if !in_memory => {
                let (val, zero) = (self.mmx(b, 64, rm), b.c(0));
                self.set_halves(b, reg, [val, zero]);
            }
            (0xD6, 0xF2) if !in_memory => {
                let val = self.low(b, 64, rm);
                b.set(MMX + (reg & 7) as usize, val);
            }
            _ => return false,
        }
        true
    }

    fn vector_float(&mut self, b: &mut Builder, opcode: u32) -> bool {
        let prefix = self.mandatory;
        let m = self.modrm(b, (opcode == 0xC2) as usize);
        let (reg, rm) = (m.reg, m.rm);
        // Width of the numbers, and whether the instruction works on just one
        let w: u8 = if matches!(prefix, 0 | 0xF3) { 32 } else { 64 };
        let scalar = matches!(prefix, 0xF2 | 0xF3);
        let int = if self.rex_w() { 64 } else { 32 };
        match opcode {
            0x2A if scalar => {
                let x = self.read(b, int, rm);
                let val = b.fp(Code::FFromInt, int, x, x, x, w as u64);
                self.set_low(b, reg, w, val);
            }
            0x2C | 0x2D if scalar => {
                let x = self.low(b, w, rm);
                let round = if opcode == 0x2D { INT_ROUND } else { 0 };
                let val = b.fp(Code::FToInt, w, x, x, x, int as u64 | INT_HOST | round);
                self.set_reg(b, int, reg, val);
            }
            // Conversions between MMX and SSE registers
            0x2A => {
                let (s, zero) = (self.mmx(b, 64, rm), b.c(0));
                let (prefix, opcode) = if prefix == 0 { (0, 0x5B) } else { (0xF3, 0xE6) };
                let function = stub(Key { shape: Shape::Half, prefix, map: 0x0F, opcode, imm: None });
                let low = b.call_fp(function, zero, s, zero);
                if prefix == 0 { self.set_low(b, reg, 64, low); } else {
                    let upper = b.shr(64, s, 32);
                    let high = b.call_fp(function, zero, upper, zero);
                    self.set_halves(b, reg, [low, high]);
                }
            }
            0x2C | 0x2D => {
                let zero = b.c(0);
                let round = opcode == 0x2D;
                let val = if prefix == 0 {
                    let s = self.low(b, 64, rm);
                    let key = Key { shape: Shape::Half, prefix: if round { 0x66 } else { 0xF3 }, map: 0x0F, opcode: 0x5B, imm: None };
                    b.call_fp(stub(key), zero, s, zero)
                } else {
                    let s = self.whole(b, rm, true);
                    let key = Key { shape: Shape::Join, prefix: if round { 0xF2 } else { 0x66 }, map: 0x0F, opcode: 0xE6, imm: None };
                    b.call_fp(stub(key), s[0], s[1], zero)
                };
                b.set(MMX + (reg & 7) as usize, val);
            }
            0x2E | 0x2F if !scalar => {
                let (x, y) = (self.low(b, w, Place::Reg(reg)), self.low(b, w, rm));
                self.flags.float(b, w, x, y, opcode == 0x2F);
            }
            0x50 if !scalar => {
                let Place::Reg(from) = rm else { return false };
                let parts = self.halves(b, from).map(|x| b.packed(Code::PMask, w, x, x, 0));
                let high = b.shl(64, parts[1], 64 / w as u64);
                let val = b.or(parts[0], high);
                b.set(reg as usize, val);
            }
            0x54..=0x57 if !scalar => {
                let (d, s) = (self.halves(b, reg), self.whole(b, rm, true));
                let out = [0, 1].map(|i| self.bitwise(b, opcode - 0x54, d[i], s[i]));
                self.set_halves(b, reg, out);
            }
            0x5A => match prefix {
                0 => {
                    let s = self.low(b, 64, rm);
                    let out = [0, 32].map(|at| {
                        let x = b.bits(s, at, 32);
                        b.fp(Code::FConvert, 32, x, x, x, NAN_HOST)
                    });
                    self.set_halves(b, reg, out);
                }
                0x66 => {
                    let (s, zero) = (self.whole(b, rm, true), b.c(0));
                    let low = b.call_fp(stub(self.key(Shape::Join, opcode, None)), s[0], s[1], zero);
                    self.set_halves(b, reg, [low, zero]);
                }
                _ => {
                    let x = self.low(b, w, rm);
                    let val = b.fp(Code::FConvert, w, x, x, x, NAN_HOST);
                    self.set_low(b, reg, 96 - w, val);
                }
            },
            0x5B if prefix != 0xF2 => {
                let s = self.whole(b, rm, true);
                let out = self.by_halves(b, self.key(Shape::Half, opcode, None), s, s, true);
                self.set_halves(b, reg, out);
            }
            0xE6 if prefix == 0xF3 => {
                let (s, zero) = (self.low(b, 64, rm), b.c(0));
                let function = stub(self.key(Shape::Half, opcode, None));
                let upper = b.shr(64, s, 32);
                let out = [s, upper].map(|x| b.call_fp(function, zero, x, zero));
                self.set_halves(b, reg, out);
            }
            0xE6 if prefix != 0 => {
                let (s, zero) = (self.whole(b, rm, true), b.c(0));
                let low = b.call_fp(stub(self.key(Shape::Join, opcode, None)), s[0], s[1], zero);
                self.set_halves(b, reg, [low, zero]);
            }
            0x51 | 0x58 | 0x59 | 0x5C | 0x5D | 0x5E | 0x5F if scalar => {
                let (x, y) = (self.low(b, w, Place::Reg(reg)), self.low(b, w, rm));
                let val = self.arithmetic(b, opcode, w, x, y);
                self.set_low(b, reg, w, val);
            }
            0x51 | 0x58 | 0x59 | 0x5C | 0x5D | 0x5E | 0x5F if w == 64 => {
                let (d, s) = (self.halves(b, reg), self.whole(b, rm, true));
                let out = [0, 1].map(|i| self.arithmetic(b, opcode, 64, d[i], s[i]));
                self.set_halves(b, reg, out);
            }
            0x58 | 0x59 | 0x5C | 0x5E => {
                let (d, s) = (self.halves(b, reg), self.whole(b, rm, true));
                let code = match opcode { 0x58 => Code::PFAdd, 0x59 => Code::PFMul, 0x5C => Code::PFSub, _ => Code::PFDiv };
                let out = [0, 1].map(|i| b.fp(code, 32, d[i], s[i], s[i], NAN_HOST));
                self.set_halves(b, reg, out);
            }
            0x51 | 0x52 | 0x53 | 0x5D | 0x5F | 0xC2 => {
                let imm = (opcode == 0xC2).then(|| self.imm(1) as u8 & 7);
                if matches!(opcode, 0x52 | 0x53) && w == 64 { return false; }
                let key = self.key(Shape::Half, opcode, imm);
                let d = self.halves(b, reg);
                if scalar {
                    let (s, zero) = (self.low(b, w, rm), b.c(0));
                    let val = b.call_fp(stub(key), d[0], s, zero);
                    b.set(FP + 2 * reg as usize, val);
                } else {
                    let s = self.whole(b, rm, true);
                    let out = self.by_halves(b, key, d, s, true);
                    self.set_halves(b, reg, out);
                }
            }
            // HADD and HSUB, and ADDSUB
            0x7C | 0x7D | 0xD0 if matches!(prefix, 0x66 | 0xF2) => {
                let (d, s) = (self.halves(b, reg), self.whole(b, rm, true));
                let out = if opcode != 0xD0 {
                    self.by_halves(b, self.key(Shape::Join, opcode, None), d, s, true)
                } else if prefix == 0x66 {
                    [b.fp(Code::FSub, 64, d[0], s[0], s[0], NAN_HOST), b.fp(Code::FAdd, 64, d[1], s[1], s[1], NAN_HOST)]
                } else {
                    self.by_halves(b, self.key(Shape::Half, opcode, None), d, s, true)
                };
                self.set_halves(b, reg, out);
            }
            _ => return false,
        }
        true
    }

    // AND, ANDN, OR and XOR by their number
    fn bitwise(&self, b: &mut Builder, kind: u32, x: Val, y: Val) -> Val {
        match kind {
            0 => b.and(x, y),
            1 => {
                let x = b.not(64, x);
                b.and(x, y)
            }
            2 => b.or(x, y),
            _ => b.xor(x, y),
        }
    }

    fn arithmetic(&self, b: &mut Builder, opcode: u32, w: u8, x: Val, y: Val) -> Val {
        let code = match opcode {
            0x51 => return b.fp(Code::FSqrt, w, y, y, y, NAN_HOST),
            0x58 => Code::FAdd,
            0x59 => Code::FMul,
            0x5C => Code::FSub,
            0x5E => Code::FDiv,
            _ => {
                // MIN and MAX return the second operand if neither is less
                let (low, high) = if opcode == 0x5D { (x, y) } else { (y, x) };
                let less = b.fp(Code::FLt, w, low, high, high, 1);
                return b.select(less, x, y);
            }
        };
        b.fp(code, w, x, y, y, NAN_HOST)
    }

    fn vector_integer(&mut self, b: &mut Builder, opcode: u32) -> bool {
        let prefix = self.mandatory;
        match opcode {
            0x70 => return self.shuffle(b),
            0x71..=0x73 => return self.shift_by_constant(b, opcode),
            0x77 if prefix == 0 => return true,
            0xC6 if matches!(prefix, 0 | 0x66) => {
                let m = self.modrm(b, 1);
                let imm = self.imm(1) as u32;
                let (d, s) = (self.halves(b, m.reg), self.whole(b, m.rm, true));
                let out = if prefix == 0x66 { [d[imm as usize & 1], s[imm as usize >> 1 & 1]] } else {
                    [self.pair_of(b, (d, imm & 3), (d, imm >> 2 & 3)), self.pair_of(b, (s, imm >> 4 & 3), (s, imm >> 6 & 3))]
                };
                self.set_halves(b, m.reg, out);
                return true;
            }
            0xC4 | 0xC5 if matches!(prefix, 0 | 0x66) => return self.word_transfer(b, opcode),
            _ => {}
        }
        if !matches!(prefix, 0 | 0x66) { return false; }
        let m = self.modrm(b, 0);
        if prefix == 0 { return self.mmx_integer(b, opcode, m.reg, m.rm); }
        if opcode == 0xD7 {
            let Place::Reg(from) = m.rm else { return false };
            let parts = self.halves(b, from).map(|x| b.packed(Code::PMask, 8, x, x, 0));
            let high = b.shl(64, parts[1], 8);
            let val = b.or(parts[0], high);
            b.set(m.reg as usize, val);
            return true;
        }
        if opcode == 0xF7 {
            // MASKMOVDQU writes the bytes that the mask selects
            let Place::Reg(by) = m.rm else { return false };
            let (val, by) = (self.halves(b, m.reg), self.halves(b, by));
            let addr = b.get(RDI);
            let addr = b.zext(self.address_width(), addr);
            for i in 0..2 {
                let addr = b.add_c(self.word(), addr, 8 * i as u64);
                self.masked_store(b, addr, val[i], by[i]);
            }
            return true;
        }
        let (d, s) = (self.halves(b, m.reg), self.whole(b, m.rm, true));
        let out = match opcode {
            0x60..=0x62 | 0x68..=0x6A => {
                let from = (opcode >> 3 & 1) as usize;
                let w = 8 << (opcode & 3);
                let (x, y) = (d[from], s[from]);
                [b.packed(Code::PZipLow, w, x, y, 0), b.packed(Code::PZipHigh, w, x, y, 0)]
            }
            0x6C | 0x6D => [d[opcode as usize & 1], s[opcode as usize & 1]],
            0xD1..=0xD3 | 0xE1 | 0xE2 | 0xF1..=0xF3 => {
                // The low half of the second operand holds the count
                self.by_halves(b, self.key(Shape::Half, opcode, None), d, [s[0]; 2], false)
            }
            0xDB | 0xDF | 0xEB | 0xEF => {
                let kind = match opcode { 0xDB => 0, 0xDF => 1, 0xEB => 2, _ => 3 };
                [0, 1].map(|i| self.bitwise(b, kind, d[i], s[i]))
            }
            0xF4 => [0, 1].map(|i| self.wide_product(b, d[i], s[i])),
            _ => match (packed_code(opcode), integer_shape(opcode)) {
                (Some((code, w)), _) => [0, 1].map(|i| b.packed(code, w, d[i], s[i], 0)),
                (_, Some(shape)) => self.by_halves(b, self.key(shape, opcode, None), d, s, false),
                _ => return false,
            },
        };
        self.set_halves(b, m.reg, out);
        true
    }

    fn masked_store(&self, b: &mut Builder, addr: Val, val: Val, by: Val) {
        let (zero, old) = (b.c(0), b.load(64, addr));
        let chosen = b.packed(Code::PGtS, 8, zero, by, 0);
        let differ = b.xor(old, val);
        let part = b.and(differ, chosen);
        let new = b.xor(old, part);
        b.store(64, addr, new);
    }

    // The same instructions on MMX registers. Their SSE2 forms compute the same
    // in the lower half.
    fn mmx_integer(&mut self, b: &mut Builder, opcode: u32, reg: u32, rm: Place) -> bool {
        let slot = MMX + (reg & 7) as usize;
        if opcode == 0xD7 {
            let x = self.mmx(b, 64, rm);
            let val = b.packed(Code::PMask, 8, x, x, 0);
            b.set(reg as usize, val);
            return true;
        }
        if opcode == 0xF7 {
            let (val, by) = (b.get(slot), self.mmx(b, 64, rm));
            let addr = b.get(RDI);
            let addr = b.zext(self.address_width(), addr);
            self.masked_store(b, addr, val, by);
            return true;
        }
        let narrow = matches!(opcode, 0x60..=0x62);
        let (d, s) = (b.get(slot), self.mmx(b, if narrow { 32 } else { 64 }, rm));
        let zero = b.c(0);
        let key = |shape| Key { shape, prefix: 0x66, map: 0x0F, opcode: opcode as u8, imm: None };
        let val = match opcode {
            0x60..=0x62 => b.packed(Code::PZipLow, 8 << (opcode & 3), d, s, 0),
            0x68..=0x6A => b.packed(Code::PZipHigh, 8 << (opcode & 3), d, s, 0),
            0xD1..=0xD3 | 0xE1 | 0xE2 | 0xF1..=0xF3 => b.call(stub(key(Shape::Half)), d, s, zero),
            0xDB => self.bitwise(b, 0, d, s),
            0xDF => self.bitwise(b, 1, d, s),
            0xEB => self.bitwise(b, 2, d, s),
            0xEF => self.bitwise(b, 3, d, s),
            0xF4 => self.wide_product(b, d, s),
            _ => match (packed_code(opcode), integer_shape(opcode)) {
                (Some((code, w)), _) => b.packed(code, w, d, s, 0),
                (_, Some(shape)) => b.call(stub(key(shape)), d, s, zero),
                _ => return false,
            },
        };
        b.set(slot, val);
        true
    }

    // PSHUFD, PSHUFLW, PSHUFHW and PSHUFW
    fn shuffle(&mut self, b: &mut Builder) -> bool {
        let prefix = self.mandatory;
        let m = self.modrm(b, 1);
        let imm = self.imm(1) as u32;
        if prefix == 0x66 {
            let s = self.whole(b, m.rm, true);
            let out = [0, 4].map(|at| self.pair_of(b, (s, imm >> at & 3), (s, imm >> (at + 2) & 3)));
            self.set_halves(b, m.reg, out);
            return true;
        }
        let function = stub(Key { shape: Shape::Half, prefix: 0xF2, map: 0x0F, opcode: 0x70, imm: Some(imm as u8) });
        let zero = b.c(0);
        if prefix == 0 {
            let s = self.mmx(b, 64, m.rm);
            let val = b.call(function, zero, s, zero);
            b.set(MMX + (m.reg & 7) as usize, val);
            return true;
        }
        let mut s = self.whole(b, m.rm, true);
        let at = (prefix == 0xF3) as usize;
        s[at] = b.call(function, zero, s[at], zero);
        self.set_halves(b, m.reg, s);
        true
    }

    fn shift_by_constant(&mut self, b: &mut Builder, opcode: u32) -> bool {
        let prefix = self.mandatory;
        let m = self.modrm(b, 1);
        let count = self.imm(1);
        let Place::Reg(reg) = m.rm else { return false };
        let kind = m.raw >> 3 & 7;
        let w = 8u8 << (opcode & 3);
        if !matches!(prefix, 0 | 0x66) { return false; }
        if opcode == 0x73 && kind & 1 != 0 {
            // PSRLDQ and PSLLDQ move whole bytes across the halves
            if prefix == 0 || kind < 3 || kind == 5 { return false; }
            let (s, zero) = (self.halves(b, reg), b.c(0));
            let out = self.move_bytes(b, if kind == 3 { [s[0], s[1], zero, zero] } else { [zero, zero, s[0], s[1]] },
                if kind == 3 { count.min(16) } else { 16 - count.min(16) });
            self.set_halves(b, reg, out);
            return true;
        }
        let code = match kind {
            2 => Code::PShr,
            4 if opcode != 0x73 => Code::PSar,
            6 => Code::PShl,
            _ => return false,
        };
        let gone = count >= w as u64;
        let count = if gone { w as u64 - 1 } else { count };
        let shift = |b: &mut Builder, x: Val| if gone && code != Code::PSar { b.c(0) } else { b.packed(code, w, x, x, count) };
        if prefix == 0 {
            let slot = MMX + (reg & 7) as usize;
            let x = b.get(slot);
            let val = shift(b, x);
            b.set(slot, val);
        } else {
            let out = self.halves(b, reg).map(|x| shift(b, x));
            self.set_halves(b, reg, out);
        }
        true
    }

    // Take 16 bytes out of 32, starting at byte `from`
    fn move_bytes(&self, b: &mut Builder, parts: [Val; 4], from: u64) -> [Val; 2] {
        [0, 1].map(|i| {
            let (at, bits) = (from as usize / 8 + i, from % 8 * 8);
            let zero = b.c(0);
            let part = |at: usize| parts.get(at).copied().unwrap_or(zero);
            if bits == 0 { return part(at); }
            let (low, high) = (b.shr(64, part(at), bits), b.shl(64, part(at + 1), 64 - bits));
            b.or(low, high)
        })
    }

    // PINSRW and PEXTRW
    fn word_transfer(&mut self, b: &mut Builder, opcode: u32) -> bool {
        let in_mmx = self.mandatory == 0;
        let m = self.modrm(b, 1);
        let at = self.imm(1) as u32 & if in_mmx { 3 } else { 7 };
        if opcode == 0xC5 {
            let Place::Reg(from) = m.rm else { return false };
            let half = if in_mmx { self.mmx(b, 64, m.rm) } else { self.halves(b, from)[at as usize / 4] };
            let val = b.bits(half, (at as u64 & 3) * 16, 16);
            b.set(m.reg as usize, val);
            return true;
        }
        let val = self.read(b, 16, m.rm);
        let slot = if in_mmx { MMX + (m.reg & 7) as usize } else { FP + 2 * m.reg as usize + at as usize / 4 };
        self.insert(b, slot, (at as u64 & 3) * 16, 16, val);
        true
    }

    fn insert(&self, b: &mut Builder, slot: usize, at: u64, w: u8, val: Val) {
        let old = b.get(slot);
        let kept = b.and_c(old, !(mask(w) << at));
        let moved = b.shl(64, val, at);
        let new = b.or(kept, moved);
        b.set(slot, new);
    }

    // Instructions behind 0F 38
    fn map38(&mut self, b: &mut Builder) -> bool {
        let opcode = self.imm(1) as u32;
        let prefix = self.mandatory;
        let m = self.modrm(b, 0);
        if matches!(opcode, 0xF0 | 0xF1) {
            let w = if opcode == 0xF0 && prefix == 0xF2 { 8 } else if self.rex_w() { 64 } else if prefix == 0x66 { 16 } else { 32 };
            if prefix == 0xF2 {
                // CRC32
                let (crc, val) = (self.reg(b, 32, m.reg), self.read(b, w, m.rm));
                let bytes = b.c(w as u64 / 8);
                let val = b.call(x86::crc32c, crc, val, bytes);
                b.set(m.reg as usize, val);
                return true;
            }
            // MOVBE
            let Place::Mem(addr) = m.rm else { return false };
            let val = if opcode == 0xF0 { b.load(w, addr) } else { self.reg(b, w, m.reg) };
            let val = b.un(Code::Bswap, w, val);
            if opcode == 0xF0 { self.set_reg(b, w, m.reg, val); } else { b.store(w, addr, val); }
            return true;
        }
        if prefix != 0x66 { return false; }
        let key = |shape| Key { shape, prefix: 0x66, map: 0x38, opcode: opcode as u8, imm: None };
        // Extensions read only as much memory as they need
        if matches!(opcode, 0x20..=0x25 | 0x30..=0x35) {
            let part = [32, 16, 8, 32, 16, 32][opcode as usize & 7];
            let (s, zero) = (self.low(b, 2 * part, m.rm), b.c(0));
            let upper = b.shr(64, s, part as u64);
            let function = stub(key(Shape::Half));
            let out = [s, upper].map(|x| b.call(function, zero, x, zero));
            self.set_halves(b, m.reg, out);
            return true;
        }
        let (d, s) = (self.halves(b, m.reg), self.whole(b, m.rm, true));
        let packed = match opcode {
            0x29 => Some((Code::PEq, 64)),
            0x37 => Some((Code::PGtS, 64)),
            0x38 => Some((Code::PMinS, 8)),
            0x39 => Some((Code::PMinS, 32)),
            0x3A => Some((Code::PMinU, 16)),
            0x3B => Some((Code::PMinU, 32)),
            0x3C => Some((Code::PMaxS, 8)),
            0x3D => Some((Code::PMaxS, 32)),
            0x3E => Some((Code::PMaxU, 16)),
            0x3F => Some((Code::PMaxU, 32)),
            0x40 => Some((Code::PMul, 32)),
            _ => None,
        };
        if let Some((code, w)) = packed {
            let out = [0, 1].map(|i| b.packed(code, w, d[i], s[i], 0));
            self.set_halves(b, m.reg, out);
            return true;
        }
        let out = match opcode {
            0x00 => {
                let function = stub(key(Shape::Index));
                [0, 1].map(|i| b.call(function, d[0], d[1], s[i]))
            }
            0x01..=0x03 | 0x05..=0x07 | 0x2B => self.by_halves(b, key(Shape::Join), d, s, false),
            0x04 | 0x08..=0x0B | 0x1C..=0x1E | 0x28 => self.by_halves(b, key(Shape::Half), d, s, false),
            0x10 | 0x14 | 0x15 => {
                let (function, by) = (stub(key(Shape::Blend)), self.halves(b, 0));
                [0, 1].map(|i| b.call(function, d[i], s[i], by[i]))
            }
            0x17 => {
                // PTEST
                let both = [0, 1].map(|i| self.bitwise(b, 0, d[i], s[i]));
                let rest = [0, 1].map(|i| self.bitwise(b, 1, d[i], s[i]));
                let (both, rest) = (b.or(both[0], both[1]), b.or(rest[0], rest[1]));
                let (zero, carry) = (b.alu_c(Code::Eq, 64, both, 0), b.alu_c(Code::Eq, 64, rest, 0));
                let moved = b.shl(64, zero, 6);
                let image = b.or(moved, carry);
                self.flags.set_raw(b, image);
                return true;
            }
            0x2A => s,
            0x41 => {
                let zero = b.c(0);
                [b.call(stub(key(Shape::Join)), s[0], s[1], zero), zero]
            }
            _ => return false,
        };
        self.set_halves(b, m.reg, out);
        true
    }

    // Run an instruction that needs both operands whole (see x86::run_whole)
    fn run_whole(&mut self, b: &mut Builder, key: Key, reg: u32, rm: Place, result: u32) {
        let second = match rm {
            Place::Reg(reg) => reg,
            Place::Mem(_) => {
                let s = self.whole(b, rm, result == 0);
                b.set(T0, s[0]);
                b.set(T0 + 1, s[1]);
                (T0 - FP) as u32 / 2
            }
        };
        let register = |reg: u32| 3u128 << (FP + 2 * reg as usize);
        let lengths = if matches!(key.opcode, 0x60 | 0x61) { slots(&[RAX, RDX]) } else { 0 };
        let flags = slots(&[CC_OP, CC_A]);
        b.helper(Helper {
            run: x86::run_whole, args: [stub(key) as usize as u64, (reg | second << 8 | result << 16) as u64, self.rex_w() as u64],
            reads: register(reg) | register(second) | lengths,
            writes: match result { 0 => register(reg), 1 => 1 << RCX | flags, _ => register(0) | flags }, addresses: 0, exact: result != 0,
        });
        if result != 0 { self.flags = Flags::new(); }
    }

    // Instructions behind 0F 3A, which end with an immediate operand
    fn map3a(&mut self, b: &mut Builder) -> bool {
        let opcode = self.imm(1) as u32;
        if self.mandatory != 0x66 { return false; }
        let m = self.modrm(b, 1);
        let imm = self.imm(1) as u32;
        let key = |shape, imm| Key { shape, prefix: 0x66, map: 0x3A, opcode: opcode as u8, imm: Some(imm as u8) };
        let out = match opcode {
            /* ROUNDPS, ROUNDPD */ 0x08 | 0x09 => {
                let s = self.whole(b, m.rm, true);
                self.by_halves(b, key(Shape::Half, imm), s, s, true)
            }
            /* ROUNDSS, ROUNDSD */ 0x0A | 0x0B => {
                let (d, s) = (self.halves(b, m.reg), self.low(b, if opcode == 0x0A { 32 } else { 64 }, m.rm));
                let zero = b.c(0);
                [b.call_fp(stub(key(Shape::Half, imm)), d[0], s, zero), d[1]]
            }
            /* BLENDPS, BLENDPD, PBLENDW */ 0x0C..=0x0E => {
                let (d, s) = (self.halves(b, m.reg), self.whole(b, m.rm, true));
                let w = [32, 64, 16][opcode as usize - 0x0C];
                let per_half = 64 / w;
                [0, 1].map(|i| {
                    let by = (0..per_half).fold(0, |acc, j| {
                        acc | if imm >> (i as u32 * per_half + j) & 1 != 0 { mask(w as u8) << (j * w) } else { 0 }
                    });
                    let (kept, new) = (b.and_c(d[i], !by), b.and_c(s[i], by));
                    b.or(kept, new)
                })
            }
            /* PALIGNR */ 0x0F => {
                let (d, s) = (self.halves(b, m.reg), self.whole(b, m.rm, true));
                self.move_bytes(b, [s[0], s[1], d[0], d[1]], imm.min(32) as u64)
            }
            /* PEXTRB, PEXTRW, PEXTRD, EXTRACTPS */ 0x14..=0x17 => {
                let w = match opcode { 0x14 => 8, 0x15 => 16, 0x16 if self.rex_w() => 64, _ => 32 };
                let at = imm & (128 / w - 1);
                let half = self.halves(b, m.reg)[(at * w / 64) as usize];
                let val = b.bits(half, (at * w % 64) as u64, w as u8);
                match m.rm {
                    Place::Reg(to) => b.set(to as usize, val),
                    Place::Mem(addr) => b.store(w as u8, addr, val),
                }
                return true;
            }
            /* PINSRB, PINSRD */ 0x20 | 0x22 => {
                let w = match opcode { 0x20 => 8, _ if self.rex_w() => 64, _ => 32 };
                let at = imm & (128 / w - 1);
                let val = match m.rm {
                    Place::Reg(from) => {
                        let val = b.get(from as usize);
                        b.zext(w as u8, val)
                    }
                    Place::Mem(addr) => b.load(w as u8, addr),
                };
                self.insert(b, FP + 2 * m.reg as usize + (at * w / 64) as usize, (at * w % 64) as u64, w as u8, val);
                return true;
            }
            /* INSERTPS */ 0x21 => {
                let val = match m.rm {
                    Place::Reg(from) => {
                        let s = self.halves(b, from);
                        self.word_of(b, s, imm >> 6)
                    }
                    Place::Mem(addr) => b.load(32, addr),
                };
                let to = imm >> 4 & 3;
                self.insert(b, FP + 2 * m.reg as usize + to as usize / 2, (to as u64 & 1) * 32, 32, val);
                let d = self.halves(b, m.reg);
                [0, 1].map(|i| {
                    let keep = (0..2).fold(0, |acc, j| acc | if imm >> (2 * i + j) & 1 == 0 { 0xFFFF_FFFF << (32 * j) } else { 0 });
                    b.and_c(d[i], keep)
                })
            }
            /* MPSADBW */ 0x42 => {
                let (d, s) = (self.halves(b, m.reg), self.whole(b, m.rm, true));
                let from = s[imm as usize >> 1 & 1];
                let imm = imm & 5;
                [Shape::Index, Shape::IndexHigh].map(|shape| b.call(stub(key(shape, imm)), d[0], d[1], from))
            }
            /* DPPS, DPPD */ 0x40 | 0x41 => {
                self.run_whole(b, key(Shape::Whole, imm), m.reg, m.rm, 0);
                return true;
            }
            /* PCMPESTRM, PCMPESTRI, PCMPISTRM, PCMPISTRI */ 0x60..=0x63 => {
                self.run_whole(b, key(Shape::Whole, imm), m.reg, m.rm, if opcode & 1 != 0 { 1 } else { 2 });
                return true;
            }
            _ => return false,
        };
        self.set_halves(b, m.reg, out);
        true
    }
}
