// Condition flags of 32-bit ARM code.
//
// Moves, shifts and bitwise instructions change N and Z, sometimes C, and never
// V. Compilers use them everywhere, so working out the old V each time would cost
// more than the instruction. The flags therefore have up to three sources: an
// arithmetic operation (see nzcv.rs), a later result that replaced N and Z, and
// a later carry. Two bits of CC_OP tell whether the replacements exist.

use crate::il::{mask, Builder, Code, Equality, Val};
use crate::lift::nzcv::{self, packed};
use crate::state::{CC_A, CC_B, CC_C, CC_OP, HI};

// N and Z belong to the result in CC_C
const OWN_RESULT: u64 = 1 << 4;
// C lies in the slot below
const OWN_CARRY: u64 = 1 << 5;
const CARRY: usize = HI;

#[derive(Clone, Copy, PartialEq)]
pub struct Flags {
    base: nzcv::Flags,
    result: Option<Val>,
    carry: Option<Val>,
}

impl Flags {
    pub fn new() -> Self { Self { base: nzcv::Flags::new(), result: None, carry: None } }

    fn replace(&mut self, base: nzcv::Flags) { *self = Self { base, result: None, carry: None }; }

    pub fn sub(&mut self, b: &mut Builder, x: Val, y: Val) {
        let mut base = nzcv::Flags::new();
        base.sub(b, 32, x, y);
        self.replace(base);
    }

    pub fn add(&mut self, b: &mut Builder, x: Val, y: Val) {
        let mut base = nzcv::Flags::new();
        base.add(b, 32, x, y);
        self.replace(base);
    }

    // Compute x + y + carry and set the flags
    pub fn add_carry(&mut self, b: &mut Builder, x: Val, y: Val, carry: Val) -> Val {
        let mut base = nzcv::Flags::new();
        let result = base.add_carry(b, 32, x, y, carry);
        self.replace(base);
        result
    }

    pub fn set_raw(&mut self, b: &mut Builder, raw: Val) {
        let mut base = nzcv::Flags::new();
        base.set_raw(b, raw);
        self.replace(base);
    }

    // Take over the flags of a floating-point comparison
    pub fn adopt(&mut self, b: &mut Builder, raw: Val, note: nzcv::Note) {
        let mut base = nzcv::Flags::new();
        base.set_raw(b, raw);
        base.0 = note;
        self.replace(base);
    }

    // Set N and Z from a result, and C unless it stays
    pub fn logic(&mut self, b: &mut Builder, result: Val, carry: Option<Val>) {
        let old = b.get(CC_OP);
        let marks = b.c(OWN_RESULT | if carry.is_some() { OWN_CARRY } else { 0 });
        let op = b.or(old, marks);
        b.set(CC_OP, op);
        b.set(CC_C, result);
        self.result = Some(result);
        if let Some(carry) = carry {
            b.set(CARRY, carry);
            self.carry = Some(carry);
        }
    }

    // All four flags in bits 31 to 28
    pub fn raw(&mut self, b: &mut Builder) -> Val {
        if let (nzcv::Note::Raw(raw), None, None) = (self.base.0, self.result, self.carry) { return raw; }
        let (op, x, y) = (b.get(CC_OP), b.get(CC_A), b.get(CC_B));
        let kind = b.and_c(op, 0xF);
        let base = b.call(packed, kind, x, y);

        let result = b.get(CC_C);
        let negative = b.and_c(result, 1 << 31);
        let zero = b.alu_c(Code::Eq, 32, result, 0);
        let zero = b.shl(64, zero, 30);
        let own = b.or(negative, zero);
        let rest = b.and_c(base, 3 << 28);
        let own = b.or(own, rest);
        let has_result = b.and_c(op, OWN_RESULT);
        let mixed = b.select(has_result, own, base);

        let carry = b.get(CARRY);
        let carry = b.shl(64, carry, 29);
        let rest = b.and_c(mixed, !(1 << 29));
        let own = b.or(rest, carry);
        let has_carry = b.and_c(op, OWN_CARRY);
        let raw = b.select(has_carry, own, mixed);
        self.base.0 = nzcv::Note::Raw(raw);
        self.result = None;
        self.carry = None;
        raw
    }

    // Work out everything if this block does not know where the flags come from
    fn resolve(&mut self, b: &mut Builder) {
        if let nzcv::Note::Slots = self.base.0 { self.raw(b); }
    }

    fn zero(&mut self, b: &mut Builder) -> Val {
        if self.result.is_none() { self.resolve(b); }
        match self.result {
            Some(result) => b.alu_c(Code::Eq, 32, result, 0),
            None => self.base.zero(b),
        }
    }

    fn negative(&mut self, b: &mut Builder) -> Val {
        if self.result.is_none() { self.resolve(b); }
        match self.result {
            Some(result) => b.shr(32, result, 31),
            None => self.base.negative(b),
        }
    }

    pub fn carry(&mut self, b: &mut Builder) -> Val {
        if self.carry.is_none() { self.resolve(b); }
        match self.carry {
            Some(carry) => carry,
            None => self.base.carry(b),
        }
    }

    fn overflow(&mut self, b: &mut Builder) -> Val {
        self.resolve(b);
        self.base.overflow(b)
    }

    // The values that Z compares, for the value profile. A later result that
    // replaced Z compares with zero.
    pub fn equality(&self, b: &mut Builder) -> Equality {
        let base = self.base.equality(b);
        let (op, result) = (b.get(CC_OP), b.get(CC_C));
        let own = b.and_c(op, OWN_RESULT);
        let result = b.and_c(result, mask(32));
        let x = b.select(own, result, base.x);
        let zero = b.c(0);
        let y = b.select(own, zero, base.y);
        let gate = base.gate.map(|gate| b.or(own, gate));
        Equality { x, y, gate, ..base }
    }

    // Whether a condition holds, as 0 or 1
    pub fn holds(&mut self, b: &mut Builder, cond: u32) -> Val {
        let kind = cond >> 1 & 7;
        if kind == 7 { return b.c(1); }
        if self.result.is_none() && self.carry.is_none() {
            self.resolve(b);
            return self.base.holds(b, cond);
        }
        let val = match kind {
            0 => self.zero(b),
            1 => self.carry(b),
            2 => self.negative(b),
            3 => self.overflow(b),
            4 => {
                let (carry, zero) = (self.carry(b), self.zero(b));
                let other = b.flip(zero);
                b.and(carry, other)
            }
            _ => {
                let overflow = self.overflow(b);
                let negative = self.negative(b);
                let same = b.alu(Code::Eq, 64, negative, overflow);
                if kind == 5 { same } else {
                    let zero = self.zero(b);
                    let other = b.flip(zero);
                    b.and(same, other)
                }
            }
        };
        if cond & 1 != 0 { b.flip(val) } else { val }
    }
}
