// Arithmetic flags of x86.
//
// As on ARM (see nzcv.rs), an instruction only notes its operation and operands.
// A condition in the same block turns into a plain comparison. The slots CC_OP,
// CC_A and CC_B carry the note to the next block, where `image` works out every
// flag.

use crate::il::{mask, Builder, Code, Equality, Val};
use crate::state::{CC_A, CC_B, CC_OP};

// Bits of the flags register
pub const CF: u64 = 1;
pub const PF: u64 = 4;
pub const AF: u64 = 0x10;
pub const ZF: u64 = 0x40;
pub const SF: u64 = 0x80;
pub const DF: u64 = 0x400;
pub const OF: u64 = 0x800;
pub const ALL: u64 = CF | PF | AF | ZF | SF | OF;

// Values of CC_OP, with the width of the operands from bit 8 on. For `RAW`,
// CC_A holds the flags themselves. For `RESULT`, CC_A holds a result and CC_B
// holds CF, AF and OF.
const RAW: u64 = 0;
const ADD: u64 = 1;
const SUB: u64 = 2;
const RESULT: u64 = 3;

#[derive(Clone, Copy)]
enum Note {
    // The slots hold them, from an earlier block
    Slots,
    Raw(Val),
    Add(u8, Val, Val),
    Sub(u8, Val, Val),
    // Result, CF and OF
    Result(u8, Val, Val, Val),
    // Operands of a comparison of two numbers
    Float(u8, Val, Val),
}

pub struct Flags(Note);

// Work out all flags from the slots
pub extern "C" fn image(op: u64, a: u64, b: u64) -> u64 {
    let w = (op >> 8) as u8;
    let (result, rest) = match op & 0xFF {
        ADD => {
            let result = a.wrapping_add(b) & mask(w);
            (result, (result < a) as u64 | (a ^ b ^ result) & AF | ((!(a ^ b) & (a ^ result)) >> (w - 1) & 1) * OF)
        }
        SUB => {
            let result = a.wrapping_sub(b) & mask(w);
            (result, (a < b) as u64 | (a ^ b ^ result) & AF | (((a ^ b) & (a ^ result)) >> (w - 1) & 1) * OF)
        }
        RESULT => (a, b),
        _ => return a,
    };
    let parity = (result as u8).count_ones() as u64 & 1 ^ 1;
    rest | parity * PF | (result == 0) as u64 * ZF | (result >> (w - 1) & 1) * SF
}

impl Flags {
    pub fn new() -> Self { Self(Note::Slots) }

    fn note(&mut self, b: &mut Builder, op: u64, w: u8, x: Val, y: Val, note: Note) {
        b.set_c(CC_OP, op | (w as u64) << 8);
        b.set(CC_A, x);
        b.set(CC_B, y);
        self.0 = note;
    }

    // Flags of x + y and x - y. The operands have zeros above their `w` bits.
    pub fn add(&mut self, b: &mut Builder, w: u8, x: Val, y: Val) { self.note(b, ADD, w, x, y, Note::Add(w, x, y)); }
    pub fn sub(&mut self, b: &mut Builder, w: u8, x: Val, y: Val) { self.note(b, SUB, w, x, y, Note::Sub(w, x, y)); }

    // Flags of a result, with CF and OF cleared
    pub fn logic(&mut self, b: &mut Builder, w: u8, result: Val) {
        let zero = b.c(0);
        self.note(b, RESULT, w, result, zero, Note::Result(w, result, zero, zero));
    }

    // Flags of a result, with CF, OF and AF given as 0 or 1
    pub fn result(&mut self, b: &mut Builder, w: u8, result: Val, carry: Val, overflow: Val, half: Val) {
        let (high, middle) = (b.shl(64, overflow, 11), b.shl(64, half, 4));
        let rest = b.or(high, middle);
        let rest = b.or(rest, carry);
        self.note(b, RESULT, w, result, rest, Note::Result(w, result, carry, overflow));
    }

    // Set all flags from an image of the register
    pub fn set_raw(&mut self, b: &mut Builder, raw: Val) {
        let raw = b.and_c(raw, ALL);
        b.set_c(CC_OP, RAW);
        b.set(CC_A, raw);
        self.0 = Note::Raw(raw);
    }

    // Flags of UCOMISD and the like: ZF, PF and CF for unordered operands, ZF
    // for equal ones, and CF if the first is less
    pub fn float(&mut self, b: &mut Builder, w: u8, x: Val, y: Val, signaling: bool) {
        // This comparison raises the flags that the others leave out
        let less = b.fp(Code::FLt, w, x, y, y, signaling as u64);
        let equal = b.fp(Code::FEq, w, x, y, y, 2);
        let unordered = b.fp(Code::FUnordered, w, x, y, y, 2);
        let mut raw = b.alu_c(Code::Mul, 64, unordered, CF | PF | ZF);
        let zero = b.shl(64, equal, 6);
        for part in [less, zero] { raw = b.or(raw, part); }
        b.set_c(CC_OP, RAW);
        b.set(CC_A, raw);
        self.0 = Note::Float(w, x, y);
    }

    // Keep the old flags unless `cond` holds
    pub fn only_if(&mut self, b: &mut Builder, cond: Val, old: [Val; 3]) {
        for (slot, old) in [CC_OP, CC_A, CC_B].into_iter().zip(old) {
            let new = b.get(slot);
            let val = b.select(cond, new, old);
            b.set(slot, val);
        }
        self.0 = Note::Slots;
    }

    // The slots as they stand, for `only_if`
    pub fn save(&self, b: &mut Builder) -> [Val; 3] { [CC_OP, CC_A, CC_B].map(|slot| b.get(slot)) }

    // Image of all flags
    pub fn raw(&mut self, b: &mut Builder) -> Val {
        match self.0 {
            Note::Raw(raw) => raw,
            Note::Float(..) => b.get(CC_A),
            _ => {
                let (op, x, y) = (b.get(CC_OP), b.get(CC_A), b.get(CC_B));
                let raw = b.call(image, op, x, y);
                self.0 = Note::Raw(raw);
                raw
            }
        }
    }

    // Replace some flags and keep the others. `new` is an image.
    pub fn replace(&mut self, b: &mut Builder, which: u64, new: Val) {
        let raw = self.raw(b);
        let kept = b.and_c(raw, ALL & !which);
        let raw = b.or(kept, new);
        self.set_raw(b, raw);
    }

    fn bit(&mut self, b: &mut Builder, at: u64) -> Val {
        let raw = self.raw(b);
        b.bits(raw, at.trailing_zeros() as u64, 1)
    }

    pub fn carry(&mut self, b: &mut Builder) -> Val {
        match self.0 {
            Note::Sub(w, x, y) => b.alu(Code::LtU, w, x, y),
            Note::Add(w, x, y) => {
                let result = b.add(w, x, y);
                b.alu(Code::LtU, w, result, x)
            }
            Note::Result(_, _, carry, _) => carry,
            Note::Float(w, x, y) => {
                let not_less = b.fp(Code::FLe, w, y, x, x, 2);
                b.flip(not_less)
            }
            _ => self.bit(b, CF),
        }
    }

    fn value(&mut self, b: &mut Builder) -> Option<(u8, Val)> {
        Some(match self.0 {
            Note::Sub(w, x, y) => (w, b.sub(w, x, y)),
            Note::Add(w, x, y) => (w, b.add(w, x, y)),
            Note::Result(w, result, ..) => (w, result),
            _ => return None,
        })
    }

    fn zero(&mut self, b: &mut Builder) -> Val {
        if let Note::Sub(w, x, y) = self.0 { return b.alu(Code::Eq, w, x, y); }
        match self.value(b) {
            Some((w, result)) => b.alu_c(Code::Eq, w, result, 0),
            None => self.bit(b, ZF),
        }
    }

    fn sign(&mut self, b: &mut Builder) -> Val {
        match self.value(b) {
            Some((w, result)) => b.shr(w, result, w as u64 - 1),
            None => self.bit(b, SF),
        }
    }

    fn parity(&mut self, b: &mut Builder) -> Val {
        match self.value(b) {
            Some((_, result)) => {
                let low = b.and_c(result, 0xFF);
                let count = b.un(Code::Popcnt, 64, low);
                let odd = b.and_c(count, 1);
                b.flip(odd)
            }
            None => self.bit(b, PF),
        }
    }

    fn overflow(&mut self, b: &mut Builder) -> Val {
        let (w, x, y, differs) = match self.0 {
            Note::Sub(w, x, y) => (w, x, y, true),
            Note::Add(w, x, y) => (w, x, y, false),
            Note::Result(_, _, _, overflow) => return overflow,
            _ => return self.bit(b, OF),
        };
        let result = if differs { b.sub(w, x, y) } else { b.add(w, x, y) };
        let (mut differ, change) = (b.xor(x, y), b.xor(x, result));
        if !differs { differ = b.not(w, differ); }
        let both = b.and(differ, change);
        b.shr(w, both, w as u64 - 1)
    }

    // The values that ZF compares, for the value profile. They come from the
    // slots, so that a block that does not know the note finds the same ones.
    pub fn equality(&self, b: &mut Builder) -> Equality {
        let (op, x, y) = (b.get(CC_OP), b.get(CC_A), b.get(CC_B));
        let (kind, w) = (b.and_c(op, 0xFF), b.shr(64, op, 8));
        let (all, wide) = (b.c(!0), b.c(64));
        let unused = b.sub(64, wide, w);
        let low = b.alu(Code::Shr, 64, all, unused);
        // ZF tests the sum of an addition, or a result, against zero
        let (is_add, is_sub) = (b.alu_c(Code::Eq, 64, kind, ADD), b.alu_c(Code::Eq, 64, kind, SUB));
        let sum = b.add(64, x, y);
        let first = b.select(is_add, sum, x);
        let zero = b.c(0);
        let second = b.select(is_sub, y, zero);
        let (x, y) = (b.and(first, low), b.and(second, low));
        // RAW has no width, and a test of one byte tells no more than ZF
        let narrow = b.c(8);
        let gate = b.alu(Code::LtU, 64, narrow, w);
        Equality { w: 64, x, y, gate: Some(gate) }
    }

    // Whether a condition holds, as 0 or 1. `cond` is its number in the
    // instruction.
    pub fn holds(&mut self, b: &mut Builder, cond: u32) -> Val {
        let val = match (cond >> 1 & 7, self.0) {
            (0, _) => self.overflow(b),
            (1, _) => self.carry(b),
            (2, _) => self.zero(b),
            (3, Note::Sub(w, x, y)) => b.alu(Code::LeU, w, x, y),
            (3, Note::Float(w, x, y)) => {
                let above = b.fp(Code::FLt, w, y, x, x, 2);
                b.flip(above)
            }
            (3, _) => {
                let (carry, zero) = (self.carry(b), self.zero(b));
                b.or(carry, zero)
            }
            (4, _) => self.sign(b),
            (5, _) => self.parity(b),
            (6, Note::Sub(w, x, y)) => b.alu(Code::LtS, w, x, y),
            (7, Note::Sub(w, x, y)) => b.alu(Code::LeS, w, x, y),
            (kind, Note::Result(w, result, _, overflow)) if b.constant(overflow) == Some(0) => {
                b.alu_c(if kind == 6 { Code::LtS } else { Code::LeS }, w, result, 0)
            }
            (kind, _) => {
                let (sign, overflow) = (self.sign(b), self.overflow(b));
                let less = b.alu(Code::Ne, 64, sign, overflow);
                if kind == 6 { less } else {
                    let zero = self.zero(b);
                    b.or(less, zero)
                }
            }
        };
        if cond & 1 != 0 { b.flip(val) } else { val }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn conditions_agree_with_the_image() {
        let values = [0u64, 1, 2, 0x7F, 0x80, 0x81, 0xFE, 0xFF];
        for at in 0..3 * values.len() * values.len() {
            let (kind, x, y) = (at % 3, values[at / 3 % values.len()], values[at / 3 / values.len()]);
            let mut b = Builder::new(64);
            b.begin(0);
            let (p, q) = (b.c(x), b.c(y));
            let mut flags = Flags::new();
            let raw = match kind {
                0 => {
                    flags.sub(&mut b, 8, p, q);
                    image(SUB | 8 << 8, x, y)
                }
                1 => {
                    flags.add(&mut b, 8, p, q);
                    image(ADD | 8 << 8, x, y)
                }
                _ => {
                    flags.logic(&mut b, 8, p);
                    image(RESULT | 8 << 8, x, 0)
                }
            };
            let bit = |flag: u64| raw & flag != 0;
            let less = bit(SF) != bit(OF);
            let expected = [bit(OF), bit(CF), bit(ZF), bit(CF) || bit(ZF), bit(SF), bit(PF), less, less || bit(ZF)];
            for cond in 0..16 {
                let val = flags.holds(&mut b, cond);
                let expected = expected[cond as usize / 2] != (cond & 1 != 0);
                assert_eq!(b.constant(val), Some(expected as u64), "condition {cond} of {kind} {x:#x} {y:#x}");
            }
        }
    }
}
