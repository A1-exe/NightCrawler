// Condition flags of ARM processors.
//
// Most flags that a program sets never matter, so the front ends only note the
// operation and its operands. A condition that follows in the same block then
// turns into a plain comparison of these operands. The slots CC_OP, CC_A and
// CC_B carry the note to the next block, where `packed` works out all flags.

use crate::il::{mask, Builder, Code, Equality, Val};
use crate::state::{CC_A, CC_B, CC_OP};

// Values of CC_OP. For `RAW`, CC_A holds N, Z, C and V in bits 31 to 28.
const RAW: u64 = 0;
const SUB: u64 = 1;
const ADD: u64 = 2;
const LOGIC: u64 = 3;
// Like LOGIC, with C and V in the low bits of CC_B
const MIXED: u64 = 4;
// Set for operations on 64 bits
const WIDE: u64 = 8;

#[derive(Clone, Copy, PartialEq)]
pub enum Note {
    // The slots hold them, from an earlier block
    Slots,
    Raw(Val),
    Sub(u8, Val, Val),
    Add(u8, Val, Val),
    // Result, C and V
    Logic(u8, Val, Val, Val),
    // Less, equal and unordered, from a comparison of two numbers
    Float(Val, Val, Val),
    // The first value decides between the flags of a comparison, which is a
    // subtraction or an addition, and constant ones
    Either(Val, bool, u8, Val, Val, u32),
}

#[derive(Clone, Copy, PartialEq)]
pub struct Flags(pub(super) Note);

// Work out N, Z, C and V from the slots
pub extern "C" fn packed(op: u64, a: u64, b: u64) -> u64 {
    let w = if op & WIDE != 0 { 64 } else { 32 };
    let (result, carry, overflow) = match op & 7 {
        SUB => {
            let result = a.wrapping_sub(b) & mask(w);
            (result, a >= b, ((a ^ b) & (a ^ result)) >> (w - 1) & 1 != 0)
        }
        ADD => {
            let result = a.wrapping_add(b) & mask(w);
            (result, result < a, (!(a ^ b) & (a ^ result)) >> (w - 1) & 1 != 0)
        }
        LOGIC => (a, false, false),
        MIXED => (a, b & 2 != 0, b & 1 != 0),
        _ => return a,
    };
    let negative = result >> (w - 1) & 1;
    (negative << 3 | ((result == 0) as u64) << 2 | (carry as u64) << 1 | overflow as u64) << 28
}

// Whether a condition holds for known flags
pub fn holds_now(cond: u32, nzcv: u32) -> bool {
    let (n, z, c, v) = (nzcv & 8 != 0, nzcv & 4 != 0, nzcv & 2 != 0, nzcv & 1 != 0);
    let val = match cond >> 1 & 7 {
        0 => z,
        1 => c,
        2 => n,
        3 => v,
        4 => c && !z,
        5 => n == v,
        6 => n == v && !z,
        _ => return true,
    };
    val != (cond & 1 != 0)
}

impl Flags {
    pub fn new() -> Self { Self(Note::Slots) }

    // A helper changed the flags in their slots
    pub fn reload(&mut self) { self.0 = Note::Slots; }

    fn note(&mut self, b: &mut Builder, op: u64, w: u8, x: Val, y: Val, note: Note) {
        b.set_c(CC_OP, op | if w == 64 { WIDE } else { 0 });
        b.set(CC_A, x);
        b.set(CC_B, y);
        self.0 = note;
    }

    // Flags of x - y. Both operands have zeros above their `w` bits.
    pub fn sub(&mut self, b: &mut Builder, w: u8, x: Val, y: Val) { self.note(b, SUB, w, x, y, Note::Sub(w, x, y)); }
    pub fn add(&mut self, b: &mut Builder, w: u8, x: Val, y: Val) { self.note(b, ADD, w, x, y, Note::Add(w, x, y)); }

    pub fn logic(&mut self, b: &mut Builder, w: u8, result: Val) {
        let zero = b.c(0);
        self.note(b, LOGIC, w, result, zero, Note::Logic(w, result, zero, zero));
    }

    // A result whose C and V come from somewhere else
    pub fn mixed(&mut self, b: &mut Builder, result: Val, carry: Val, overflow: Val) {
        let shifted = b.shl(64, carry, 1);
        let both = b.or(shifted, overflow);
        self.note(b, MIXED, 32, result, both, Note::Logic(32, result, carry, overflow));
    }

    // Set all flags from bits 31 to 28 of a value
    pub fn set_raw(&mut self, b: &mut Builder, raw: Val) {
        let raw = b.and_c(raw, 0xF000_0000);
        b.set_c(CC_OP, RAW);
        b.set(CC_A, raw);
        self.0 = Note::Raw(raw);
    }

    // Flags of a comparison of two numbers: 0110 for equal, 1000 for less,
    // 0010 for greater and 0011 for unordered
    pub fn float(&mut self, b: &mut Builder, w: u8, x: Val, y: Val, signaling: bool) {
        let (raw, note) = Self::compare(b, w, x, y, signaling);
        b.set_c(CC_OP, RAW);
        b.set(CC_A, raw);
        self.0 = note;
    }

    pub fn compare(b: &mut Builder, w: u8, x: Val, y: Val, signaling: bool) -> (Val, Note) {
        let less = b.fp(Code::FLt, w, x, y, y, signaling as u64);
        let equal = b.fp(Code::FEq, w, x, y, y, 2);
        let unordered = b.fp(Code::FUnordered, w, x, y, y, 2);
        let carry = b.flip(less);
        let mut raw = b.shl(64, less, 31);
        for (val, at) in [(equal, 30), (carry, 29), (unordered, 28)] {
            let bit = b.shl(64, val, at);
            raw = b.or(raw, bit);
        }
        (raw, Note::Float(less, equal, unordered))
    }

    // Flags of x - y or x + y if `cond` holds, otherwise the given ones
    pub fn conditional(&mut self, b: &mut Builder, cond: Val, subtract: bool, w: u8, x: Val, y: Val, nzcv: u32) {
        let op = b.c(if subtract { SUB } else { ADD } | if w == 64 { WIDE } else { 0 });
        let (other, given) = (b.c(RAW), b.c((nzcv as u64) << 28));
        let op = b.select(cond, op, other);
        let first = b.select(cond, x, given);
        b.set(CC_OP, op);
        b.set(CC_A, first);
        b.set(CC_B, y);
        self.0 = Note::Either(cond, subtract, w, x, y, nzcv);
    }

    // Flags of x + y + carry
    pub fn add_carry(&mut self, b: &mut Builder, w: u8, x: Val, y: Val, carry: Val) -> Val {
        let partial = b.add(w, x, y);
        let result = b.add(w, partial, carry);
        let (first, second) = (b.alu(Code::LtU, w, partial, x), b.alu(Code::LtU, w, result, partial));
        let carry = b.or(first, second);
        let (same, change) = (b.xor(x, y), b.xor(x, result));
        let same = b.not(w, same);
        let both = b.and(same, change);
        let overflow = b.shr(w, both, w as u64 - 1);
        self.combine(b, w, result, carry, overflow);
        result
    }

    fn combine(&mut self, b: &mut Builder, w: u8, result: Val, carry: Val, overflow: Val) {
        if w == 32 { return self.mixed(b, result, carry, overflow); }
        let shifted = b.shl(64, carry, 1);
        let both = b.or(shifted, overflow);
        self.note(b, MIXED, 64, result, both, Note::Logic(64, result, carry, overflow));
    }

    // All four flags in bits 31 to 28
    pub fn raw(&mut self, b: &mut Builder) -> Val {
        match self.0 {
            Note::Raw(raw) => return raw,
            Note::Float(..) => return b.get(CC_A),
            _ => {}
        }
        let (op, x, y) = (b.get(CC_OP), b.get(CC_A), b.get(CC_B));
        let raw = b.call(packed, op, x, y);
        self.0 = Note::Raw(raw);
        raw
    }

    pub fn negative(&mut self, b: &mut Builder) -> Val {
        match self.0 {
            Note::Sub(w, x, y) => {
                let result = b.sub(w, x, y);
                b.shr(w, result, w as u64 - 1)
            }
            Note::Add(w, x, y) => {
                let result = b.add(w, x, y);
                b.shr(w, result, w as u64 - 1)
            }
            Note::Logic(w, result, ..) => b.shr(w, result, w as u64 - 1),
            Note::Float(less, ..) => less,
            _ => self.bit(b, 31),
        }
    }

    pub fn carry(&mut self, b: &mut Builder) -> Val {
        match self.0 {
            Note::Sub(w, x, y) => b.alu(Code::LeU, w, y, x),
            Note::Add(w, x, y) => {
                let result = b.add(w, x, y);
                b.alu(Code::LtU, w, result, x)
            }
            Note::Logic(_, _, carry, _) => carry,
            Note::Float(less, ..) => b.flip(less),
            _ => self.bit(b, 29),
        }
    }

    pub fn overflow(&mut self, b: &mut Builder) -> Val {
        match self.0 {
            Note::Sub(w, x, y) => {
                let result = b.sub(w, x, y);
                let (differ, change) = (b.xor(x, y), b.xor(x, result));
                let both = b.and(differ, change);
                b.shr(w, both, w as u64 - 1)
            }
            Note::Add(w, x, y) => {
                let result = b.add(w, x, y);
                let (differ, change) = (b.xor(x, y), b.xor(x, result));
                let same = b.not(w, differ);
                let both = b.and(same, change);
                b.shr(w, both, w as u64 - 1)
            }
            Note::Logic(_, _, _, overflow) => overflow,
            Note::Float(_, _, unordered) => unordered,
            _ => self.bit(b, 28),
        }
    }

    fn bit(&mut self, b: &mut Builder, at: u64) -> Val {
        let raw = self.raw(b);
        b.bits(raw, at, 1)
    }

    pub fn zero(&mut self, b: &mut Builder) -> Val {
        match self.0 {
            Note::Sub(w, x, y) => b.alu(Code::Eq, w, x, y),
            Note::Add(w, x, y) => {
                let result = b.add(w, x, y);
                b.alu_c(Code::Eq, w, result, 0)
            }
            Note::Logic(w, result, ..) => b.alu_c(Code::Eq, w, result, 0),
            Note::Float(_, equal, _) => equal,
            _ => self.bit(b, 30),
        }
    }

    // The values that Z compares, for the value profile. They come from the
    // slots, so that a block that does not know the note finds the same ones.
    pub fn equality(&self, b: &mut Builder) -> Equality {
        let (op, x, y) = (b.get(CC_OP), b.get(CC_A), b.get(CC_B));
        let (kind, wide) = (b.and_c(op, 7), b.and_c(op, WIDE));
        let (all, half) = (b.c(!0), b.c(mask(32)));
        let low = b.select(wide, all, half);
        // Z tests the sum of an addition, or a result, against zero
        let (is_add, is_sub) = (b.alu_c(Code::Eq, 64, kind, ADD), b.alu_c(Code::Eq, 64, kind, SUB));
        let sum = b.add(64, x, y);
        let first = b.select(is_add, sum, x);
        let zero = b.c(0);
        let second = b.select(is_sub, y, zero);
        let (x, y) = (b.and(first, low), b.and(second, low));
        // RAW holds the flags themselves
        let gate = b.alu_c(Code::Ne, 64, kind, RAW);
        Equality { w: 64, x, y, gate: Some(gate) }
    }

    // Whether a condition holds, as 0 or 1
    pub fn holds(&mut self, b: &mut Builder, cond: u32) -> Val {
        if let Note::Either(by, subtract, w, x, y, nzcv) = self.0 {
            let outer = self.0;
            self.0 = if subtract { Note::Sub(w, x, y) } else { Note::Add(w, x, y) };
            let first = self.holds(b, cond);
            self.0 = outer;
            let second = b.c(holds_now(cond, nzcv) as u64);
            return b.select(by, first, second);
        }
        let invert = cond & 1 != 0 && cond != 15;
        let kind = cond >> 1 & 7;
        if kind == 7 { return b.c(1); }
        let val = match (kind, self.0) {
            (0, _) => self.zero(b),
            (1, _) => self.carry(b),
            (2, _) => self.negative(b),
            (3, _) => self.overflow(b),
            (4, Note::Sub(w, x, y)) => b.alu(Code::LtU, w, y, x),
            (5, Note::Sub(w, x, y)) => b.alu(Code::LeS, w, y, x),
            (6, Note::Sub(w, x, y)) => b.alu(Code::LtS, w, y, x),
            (4, _) => {
                let (carry, zero) = (self.carry(b), self.zero(b));
                let other = b.flip(zero);
                b.and(carry, other)
            }
            (5, _) => {
                let (negative, overflow) = (self.negative(b), self.overflow(b));
                b.alu(Code::Eq, 64, negative, overflow)
            }
            _ => {
                let (negative, overflow, zero) = (self.negative(b), self.overflow(b), self.zero(b));
                let (same, other) = (b.alu(Code::Eq, 64, negative, overflow), b.flip(zero));
                b.and(same, other)
            }
        };
        if invert { b.flip(val) } else { val }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // Compare the conditions with their definition over all interesting operands
    #[test]
    fn conditions_agree_with_the_packed_flags() {
        let values = [0u64, 1, 2, 0x7FFF_FFFF, 0x8000_0000, 0xFFFF_FFFE, 0xFFFF_FFFF];
        for at in 0..3 * values.len() * values.len() {
            let (kind, x, y) = (at % 3, values[at / 3 % values.len()], values[at / 3 / values.len()]);
            let mut b = Builder::new(32);
            b.begin(0);
            let (p, q) = (b.c(x), b.c(y));
            let mut flags = Flags::new();
            let raw = match kind {
                0 => {
                    flags.sub(&mut b, 32, p, q);
                    packed(SUB, x, y)
                }
                1 => {
                    flags.add(&mut b, 32, p, q);
                    packed(ADD, x, y)
                }
                _ => {
                    flags.logic(&mut b, 32, p);
                    packed(LOGIC, x, 0)
                }
            };
            for cond in 0..16 {
                let val = flags.holds(&mut b, cond);
                assert_eq!(b.constant(val), Some(holds_now(cond, raw as u32 >> 28) as u64), "condition {cond} of {kind} {x:#x} {y:#x}");
            }
        }
    }
}
