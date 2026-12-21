// Undefined bits of the values in a block.
//
// Copying uninitialized memory is harmless, and compilers do it all the time:
// struct padding, unions and bit-fields travel through registers with the rest
// of a word. The interpreter therefore follows each undefined bit instead of
// faulting at the load. The guest gets a report once the bit decides something:
// a branch, an address, an allocation size or an argument of a system call.
//
// The rules resemble those of Valgrind's Memcheck. They stay exact for copies
// and bit manipulation, and turn pessimistic for multiplications and the like.

use crate::emu::{EmuExit, Emulator};
use crate::il::{is_integer, mask, Code, Op};
use crate::mmu::VirtAddr;

// A value together with its undefined bits
#[derive(Clone, Copy)]
pub struct Bits {
    pub val: u64,
    pub undef: u64,
}

impl Bits {
    // Smallest and largest value that the undefined bits allow
    fn min(self) -> u64 { self.val & !self.undef }
    fn max(self) -> u64 { self.val | self.undef }

    fn inverted(self) -> Self { Self { val: !self.val, ..self } }
    // Move the sign bit, so that unsigned comparisons order signed values
    fn biased(self, w: u8) -> Self { Self { val: self.val ^ 1 << (w - 1), ..self } }
    fn element(self, at: u32, w: u8) -> Self { Self { val: self.val >> at & mask(w), undef: self.undef >> at & mask(w) } }
}

fn add(a: Bits, b: Bits) -> u64 {
    a.undef | b.undef | (a.min().wrapping_add(b.min()) ^ a.max().wrapping_add(b.max()))
}

fn sub(a: Bits, b: Bits) -> u64 {
    a.undef | b.undef | (a.min().wrapping_sub(b.max()) ^ a.max().wrapping_sub(b.min()))
}

// A defined zero decides an AND, and a defined one decides an OR
fn and(a: Bits, b: Bits) -> u64 { (a.undef | b.undef) & a.max() & b.max() }
fn or(a: Bits, b: Bits) -> u64 { and(a.inverted(), b.inverted()) }

// Whether the undefined bits leave the result of `a < b` open
fn less_open(a: Bits, b: Bits) -> bool { a.max() >= b.min() && a.min() < b.max() }
// The same for `a <= b`
fn not_more_open(a: Bits, b: Bits) -> bool { less_open(b, a) }

// The same for `a == b`, which one defined difference decides
fn equal_open(a: Bits, b: Bits) -> bool {
    let undef = a.undef | b.undef;
    undef != 0 && (a.val ^ b.val) & !undef == 0
}

// An undefined bit affects every higher bit of a product
fn smear_up(undef: u64) -> u64 {
    if undef == 0 { 0 } else { !0 << undef.trailing_zeros() }
}

// A result between these limits has their common leading bits
fn between(low: u64, high: u64) -> u64 {
    u64::MAX.checked_shr((low ^ high).leading_zeros()).unwrap_or(0)
}

fn smaller(a: Bits, b: Bits) -> u64 { between(a.min().min(b.min()), a.max().min(b.max())) }
fn larger(a: Bits, b: Bits) -> u64 { between(a.min().max(b.min()), a.max().max(b.max())) }

// Counts lie between 0 and 64
fn count(low: u64, high: u64) -> u64 {
    if low == high { 0 } else { 0x7F }
}

// Compute the undefined bits of a result. `a`, `b` and `c` are the operands.
pub fn undefined(op: &Op, a: Bits, b: Bits, c: Bits) -> u64 {
    let w = op.w;
    let m = mask(w);
    let any = a.undef | b.undef;
    let evaluate = |v: u64| crate::il::eval(op, v, b.val, 0);
    // Apply a rule to each element, and spread `true` over the whole element
    let each = |rule: &dyn Fn(Bits, Bits) -> u64| {
        (0..64).step_by(w as usize).fold(0, |acc, at| acc | (rule(a.element(at, w), b.element(at, w)) & m) << at)
    };
    let all_if = |open: bool| if open { m } else { 0 };
    match op.code {
        Code::Const => 0,
        // A value combined with itself may be defined anyway
        Code::Sub | Code::Ne | Code::Eq | Code::LtU | Code::LtS | Code::LeU | Code::LeS if op.a == op.b => 0,
        // Twice the same value is a shift by one
        Code::Add if op.a == op.b => a.undef << 1 & m,
        Code::PAdd if op.a == op.b => each(&|a, _| a.undef << 1),
        Code::Add => add(a, b) & m,
        Code::Sub => sub(a, b) & m,
        Code::Mul => smear_up(any & m) & m,
        Code::And => and(a, b),
        Code::Or => or(a, b),
        Code::Xor => any,
        Code::Shl | Code::Shr | Code::Sar | Code::Ror => {
            if b.undef & (w as u64 - 1) != 0 { m } else { evaluate(a.undef) }
        }
        Code::Clz | Code::Ctz => count(evaluate(a.min()), evaluate(a.max())),
        Code::Popcnt => count(a.min().count_ones() as u64, a.max().count_ones() as u64),
        Code::Bswap | Code::Zext | Code::Sext | Code::PShl | Code::PShr | Code::PSar | Code::PMask => evaluate(a.undef),
        Code::Eq | Code::Ne => equal_open(a, b) as u64,
        Code::LtU => less_open(a, b) as u64,
        Code::LeU => not_more_open(a, b) as u64,
        Code::LtS => less_open(a.biased(w), b.biased(w)) as u64,
        Code::LeS => not_more_open(a.biased(w), b.biased(w)) as u64,
        Code::Select => {
            if equal_open(a, Bits { val: 0, undef: 0 }) {
                b.undef | c.undef | (b.val ^ c.val)
            } else if a.val != 0 {
                b.undef
            } else {
                c.undef
            }
        }
        Code::PAdd => each(&|a, b| add(a, b)),
        Code::PSub => each(&|a, b| sub(a, b)),
        Code::PEq => each(&|a, b| all_if(equal_open(a, b))),
        Code::PGtS => each(&|a, b| all_if(less_open(b.biased(w), a.biased(w)))),
        Code::PMinU => each(&smaller),
        Code::PMaxU => each(&larger),
        Code::PMinS => each(&|a, b| smaller(a.biased(w), b.biased(w))),
        Code::PMaxS => each(&|a, b| larger(a.biased(w), b.biased(w))),
        Code::PMul => each(&|a, b| all_if(a.undef | b.undef != 0)),
        Code::PFAdd | Code::PFSub | Code::PFMul | Code::PFDiv => {
            [0, 32].into_iter().fold(0, |acc, at| acc | if any >> at as u32 != 0 { 0xFFFF_FFFF << at } else { 0 })
        }
        Code::PZipLow | Code::PZipHigh => crate::il::eval(op, a.undef, b.undef, 0),
        _ if any | c.undef == 0 => 0,
        Code::FEq | Code::FLt | Code::FLe | Code::FUnordered => 1,
        Code::FConvert => mask(96 - w),
        Code::FFromInt | Code::FToInt => mask(op.imm as u8),
        Code::Call => !0,
        _ => m,
    }
}

// Operands of comparisons that tell the fuzzer what the program looks for
pub fn compares(code: Code) -> bool {
    matches!(code, Code::Eq | Code::Ne | Code::LtU | Code::LeU | Code::LtS | Code::LeS | Code::Sub | Code::Xor | Code::PEq)
        && is_integer(code)
}

impl Emulator {
    // Report a register whose undefined bits decide something
    pub fn require(&self, slot: usize) -> Result<(), EmuExit> {
        if self.taint.get(slot) == 0 { Ok(()) } else { Err(EmuExit::UninitUse(VirtAddr(self.taint.origin(slot)))) }
    }

    // Accept the undefined value behind a report, so that the guest can
    // continue. Registers that got it from the same place count as defined too.
    pub fn accept_uninit(&mut self, exit: &EmuExit) {
        match *exit {
            EmuExit::UninitFault(addr) => self.memory.accept_uninit(addr),
            EmuExit::UninitUse(VirtAddr(origin)) => {
                self.taint.forget_origin(origin);
                for i in 0..32 {
                    if self.taint.v(i) && self.taint.origin_v(i) == origin { self.define_vector(i); }
                }
            }
            _ => {}
        }
    }

    // Declare every register defined, as a signal handler finds them
    pub fn clear_taint(&mut self) {
        if self.taint.any() {
            self.taint = crate::state::Taint::new();
            self.vector.undefined.fill(0);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // Compare the rules with every value that the undefined bits could take
    #[test]
    fn rules_cover_every_possible_value() {
        let codes = [
            Code::Add, Code::Sub, Code::Mul, Code::And, Code::Or, Code::Xor, Code::Shl, Code::Shr, Code::Sar,
            Code::Ror, Code::Clz, Code::Ctz, Code::Popcnt, Code::Zext, Code::Sext, Code::Eq, Code::Ne, Code::LtU,
            Code::LeU, Code::LtS, Code::LeS, Code::Select, Code::DivU, Code::RemS, Code::MulHS,
            Code::PAdd, Code::PSub, Code::PMul, Code::PEq, Code::PGtS, Code::PMinU, Code::PMaxU, Code::PMinS, Code::PMaxS,
        ];
        let mut rng = nightcrawler::Rng::new();
        for _ in 0..20_000 {
            let code = codes[rng.rng() % codes.len()];
            // Some operations know more if both operands are one value
            let same = rng.rng() % 4 == 0;
            let op = Op { code, w: 8, a: 0, b: !same as u32, c: 2, imm: if code == Code::Sext { 16 } else { 0 } };
            let [a, mut b, c] = std::array::from_fn(|_| {
                let random = rng.rng() as u64;
                // Few undefined bits keep the number of combinations small
                Bits { val: random & 0xFF, undef: random >> 8 & random >> 16 & random >> 24 & 0xFF }
            });
            if same { b = a; }
            let undef = undefined(&op, a, b, c);
            let expected = crate::il::eval(&op, a.val, b.val, c.val);
            for _ in 0..32 {
                let [x, mut y, z] = [a, b, c].map(|v| v.val ^ rng.rng() as u64 & v.undef);
                if same { y = x; }
                let other = crate::il::eval(&op, x, y, z);
                assert_eq!((other ^ expected) & !undef, 0, "{code:?} {:x} {:x}", a.val, b.val);
            }
        }
    }

    #[test]
    fn extension_spreads_the_sign() {
        let op = Op { code: Code::Sext, w: 8, a: 0, b: 0, c: 0, imm: 32 };
        let a = Bits { val: 0, undef: 0x80 };
        assert_eq!(undefined(&op, a, a, a), 0xFFFF_FF80);
        assert_eq!(crate::il::sext(0x80, 8), !0x7F);
    }

    #[test]
    fn narrow_ops_ignore_undefined_upper_bits() {
        let high = Bits { val: 0xDEAD_BEEF_0000_0000, undef: 0xFFFF_FFFF_0000_0000 };
        let clean = Bits { val: 5, undef: 0 };
        for code in [Code::Add, Code::Sub, Code::Mul, Code::Zext, Code::Sext] {
            let op = Op { code, w: 32, a: 0, b: 1, c: 2, imm: if code == Code::Sext { 64 } else { 0 } };
            assert_eq!(undefined(&op, high, high, clean), 0, "{code:?}");
            assert_eq!(undefined(&op, high, clean, clean), 0, "{code:?}");
            assert_eq!(undefined(&op, clean, high, clean), 0, "{code:?}");
        }
        let shl = Op { code: Code::Shl, w: 32, a: 0, b: 1, c: 2, imm: 0 };
        assert_eq!(undefined(&shl, high, clean, clean), 0);
    }
}
