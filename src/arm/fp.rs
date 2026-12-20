// Floating-point operations with the rules of ARM: which operand a NaN result
// repeats, how conversions round and saturate, and the estimate instructions.

use crate::emu::Emulator;
use crate::il::fp::{fix_nan, NAN_ARM, NAN_CANONICAL, ROUND_SHIFT};
use crate::il::mask;
use crate::softfloat::{self as soft, Env, Format, Round, D, DZ, H, NV, NX, OF, S, UF};
use crate::state::{FPCR, FPSR, MODE, MXCSR};

// Bits of the control register
const DEFAULT_NAN: u64 = 1 << 25;
// Bit of the decoder mode that says the same, because the rule for NaN is a part of
// the translated code
pub const NAN_MODE: u64 = 2;

// Rule for results that are no number in a decoder mode, and the same for the
// functions below
pub fn nan_rules(mode: u64) -> (u64, u64) {
    if mode & NAN_MODE != 0 { (NAN_CANONICAL, ALWAYS_DEFAULT) } else { (NAN_ARM, 0) }
}
const FLUSH: u64 = 1 << 24;
// Saturation flag of the status register
pub const QC: u64 = 1 << 27;

pub struct FpEnv {
    pub env: Env,
    pub default_nan: bool,
    pub flush: bool,
    // Whether an operation saturated
    pub saturated: bool,
}

pub fn format(w: u8) -> Format {
    match w { 16 => H, 32 => S, _ => D }
}

// Flags of the host register, by bit of the soft flags
fn host_flags(flags: u8) -> u64 {
    [(NX, 32), (UF, 16), (OF, 8), (DZ, 4), (NV, 1)].iter().filter(|(flag, _)| flags & flag != 0).map(|(_, bit)| bit).sum()
}

// Set the host register from the control register of an ARM processor
pub fn set_control(emu: &mut Emulator, val: u64) {
    emu.regs.set(FPCR, val & 0x07F7_9F00);
    let rounding = [0, 2, 1, 3][(val >> 22 & 3) as usize];
    let flush = if val & FLUSH != 0 { 1 << 15 | 1 << 6 } else { 0 };
    let mode = if val & DEFAULT_NAN != 0 { NAN_MODE } else { 0 };
    emu.regs.set(MODE, emu.regs.get(MODE) & !NAN_MODE | mode);
    emu.regs.set(MXCSR, emu.regs.get(MXCSR) & 0x3F | 0x1F80 | rounding << ROUND_SHIFT | flush);
}

pub fn status(emu: &Emulator) -> u64 {
    let host = emu.regs.get(MXCSR);
    let flags = [(1, 1), (4, 2), (8, 4), (16, 8), (32, 16)];
    emu.regs.get(FPSR) & (QC | 0xF000_0000) | flags.iter().filter(|(bit, _)| host & bit != 0).map(|(_, flag)| flag).sum::<u64>()
}

pub fn set_status(emu: &mut Emulator, val: u64) {
    let flags = [(1, 1), (4, 2), (8, 4), (16, 8), (32, 16)];
    let host = flags.iter().filter(|(_, flag)| val & flag != 0).map(|(bit, _)| bit).sum::<u64>();
    emu.regs.set(FPSR, val & (QC | 0xF000_0000));
    emu.regs.set(MXCSR, emu.regs.get(MXCSR) & !0x3F | host);
}

impl FpEnv {
    pub fn of(emu: &Emulator) -> Self {
        let rm = [Round::NearestEven, Round::Down, Round::Up, Round::ToZero][(emu.regs.get(MXCSR) >> ROUND_SHIFT & 3) as usize];
        let control = emu.regs.get(FPCR);
        Self {
            env: Env { rm, flags: 0 }, default_nan: control & DEFAULT_NAN != 0, flush: control & FLUSH != 0, saturated: false,
        }
    }

    // Add the new flags to those of the guest
    pub fn finish(&self, emu: &mut Emulator) {
        if self.env.flags != 0 { emu.regs.set(MXCSR, emu.regs.get(MXCSR) | host_flags(self.env.flags)); }
        if self.saturated { emu.regs.set(FPSR, emu.regs.get(FPSR) | QC); }
    }

    // Zero in place of a number too small for the normal range
    fn flushed(&self, w: u8, a: u64) -> u64 {
        let smallest = if w == 32 { 1 << 23 } else { 1 << 52 };
        if self.flush && w >= 32 && a & mask(w - 1) < smallest { a & 1 << (w - 1) } else { a }
    }

    // Pick the NaN that a result repeats. Other results stay as they are.
    fn nan(&self, w: u8, operands: &[u64], result: u64) -> u64 {
        let f = format(w);
        if !f.is_nan(result) { return self.flushed(w, result); }
        if self.default_nan { return f.nan(); }
        let at = |i: usize| operands.get(i).copied().unwrap_or(0);
        if w == 16 {
            let quiet = 1 << 9;
            let order = if operands.len() == 3 { vec![at(2), at(0), at(1)] } else { operands.to_vec() };
            let found = order.iter().find(|&&v| f.is_snan(v)).or_else(|| order.iter().find(|&&v| f.is_nan(v)));
            return found.map_or(f.nan(), |v| v | quiet);
        }
        let rule = NAN_ARM | (w as u64) << 8 | (operands.len() as u64) << 16 | (w as u64) << 24;
        fix_nan(rule, at(0), at(1), at(2), 0)
    }

    fn binary(&mut self, w: u8, a: u64, b: u64, f: impl Fn(Format, u64, u64, &mut Env) -> u64) -> u64 {
        let (a, b) = (self.flushed(w, a), self.flushed(w, b));
        let result = f(format(w), a, b, &mut self.env);
        self.nan(w, &[a, b], result)
    }

    pub fn add(&mut self, w: u8, a: u64, b: u64) -> u64 { self.binary(w, a, b, soft::add) }
    pub fn sub(&mut self, w: u8, a: u64, b: u64) -> u64 { self.binary(w, a, b, soft::sub) }
    pub fn mul(&mut self, w: u8, a: u64, b: u64) -> u64 { self.binary(w, a, b, soft::mul) }
    pub fn div(&mut self, w: u8, a: u64, b: u64) -> u64 { self.binary(w, a, b, soft::div) }

    // a * b + c
    pub fn fused(&mut self, w: u8, a: u64, b: u64, c: u64) -> u64 {
        let [a, b, c] = [a, b, c].map(|v| self.flushed(w, v));
        let f = format(w);
        let result = soft::fma(f, a, b, c, &mut self.env);
        // Infinity times zero counts as invalid even beside a quiet NaN, whose
        // place the default one takes
        let undefined = f.is_inf(a) && f.is_zero(b) || f.is_zero(a) && f.is_inf(b);
        if undefined && f.is_nan(c) && !f.is_snan(c) { return f.nan(); }
        self.nan(w, &[a, b, c], result)
    }

    pub fn sqrt(&mut self, w: u8, a: u64) -> u64 {
        let a = self.flushed(w, a);
        let result = soft::sqrt(format(w), a, &mut self.env);
        self.nan(w, &[a], result)
    }

    // Larger or smaller operand. Any NaN wins, unless `number` asks for the
    // operand that is a number.
    pub fn min_max(&mut self, w: u8, a: u64, b: u64, max: bool, number: bool) -> u64 {
        let f = format(w);
        let (a, b) = (self.flushed(w, a), self.flushed(w, b));
        let quiet = |v: u64| f.is_nan(v) && !f.is_snan(v);
        if number && quiet(a) && !f.is_nan(b) { return b; }
        if number && quiet(b) && !f.is_nan(a) { return a; }
        let result = soft::min_max(f, a, b, max, true, &mut self.env);
        self.nan(w, &[a, b], result)
    }

    // Product, where infinity times zero gives two
    pub fn mulx(&mut self, w: u8, a: u64, b: u64) -> u64 {
        let f = format(w);
        let (x, y) = (self.flushed(w, a), self.flushed(w, b));
        if f.is_inf(x) && f.is_zero(y) || f.is_zero(x) && f.is_inf(y) { return two(w) | (a ^ b) & 1 << (w - 1); }
        self.mul(w, a, b)
    }

    // Comparisons: 0 for ==, 1 for >=, 2 for >
    pub fn compare(&mut self, w: u8, a: u64, b: u64, kind: u32) -> bool {
        let f = format(w);
        let (a, b) = (self.flushed(w, a), self.flushed(w, b));
        match kind {
            0 => soft::eq(f, a, b, &mut self.env),
            1 => soft::le(f, b, a, true, &mut self.env),
            _ => soft::lt(f, b, a, true, &mut self.env),
        }
    }

    pub fn round(&mut self, w: u8, a: u64, rm: Round, exact: bool) -> u64 {
        let a = self.flushed(w, a);
        let mut env = Env { rm, flags: 0 };
        let result = soft::round_to_integral(format(w), a, exact, &mut env);
        self.env.flags |= env.flags;
        self.nan(w, &[a], result)
    }

    // Convert to an integer of `to` bits with `fraction` bits behind the point
    pub fn to_int(&mut self, w: u8, to: u8, a: u64, signed: bool, rm: Round, fraction: u32) -> u64 {
        let f = format(w);
        let a = self.flushed(w, a);
        if f.is_nan(a) {
            self.env.flags |= NV;
            return 0;
        }
        let mut env = Env { rm, flags: 0 };
        // The wide format scales without rounding
        let wide: u128 = soft::convert(f, soft::Q, a, &mut env);
        let scaled = soft::scale(soft::Q, wide, fraction as i32);
        let result = soft::to_int(soft::Q, scaled, to as u32, signed, &mut env);
        self.env.flags |= env.flags;
        result & mask(to)
    }

    // Convert an integer of `from` bits with `fraction` bits behind the point
    pub fn from_int(&mut self, from: u8, w: u8, a: u64, signed: bool, fraction: u32) -> u64 {
        let val = if signed { crate::il::sext(a, from) as i64 as i128 } else { (a & mask(from)) as i128 };
        if val == 0 { return 0; }
        let mut env = Env { rm: self.env.rm, flags: 0 };
        let exact: u128 = soft::from_int(soft::Q, val < 0, val.unsigned_abs() as u64, &mut env);
        let scaled = soft::scale(soft::Q, exact, -(fraction as i32));
        soft::convert(soft::Q, format(w), scaled, &mut self.env)
    }

    // Convert between formats
    pub fn convert(&mut self, from: u8, to: u8, a: u64) -> u64 {
        let (f, t) = (format(from), format(to));
        let a = self.flushed(from, a);
        let result: u64 = soft::convert(f, t, a, &mut self.env);
        if !f.is_nan(a) { return self.flushed(to, result); }
        if self.default_nan { return t.nan(); }
        // Keep the sign and the top of the payload
        let fraction = |w: u8| match w { 16 => 10, 32 => 23, _ => 52 };
        let (x, y) = (fraction(from), fraction(to));
        let payload = a & mask(x) | 1 << (x - 1);
        let moved = if y > x { payload << (y - x) } else { payload >> (x - y) };
        let infinity: u64 = t.inf(a >> (from - 1) & 1 != 0);
        infinity | moved
    }

    // Estimates with eight bits of precision, as the architecture defines them
    pub fn recip_estimate(&mut self, w: u8, a: u64) -> u64 {
        let f = format(w);
        let a = self.flushed(w, a);
        let sign = a >> (w - 1) & 1 != 0;
        if f.is_nan(a) {
            if f.is_snan(a) { self.env.flags |= NV; }
            return self.nan(w, &[a], a);
        }
        if f.is_inf(a) { return f.zero(sign); }
        if f.is_zero(a) {
            self.env.flags |= DZ;
            return f.inf(sign);
        }
        let (bits, bias) = if w == 32 { (23, 127i64) } else { (52, 1023) };
        let mut exp = (a >> bits & mask(w - 1 - bits)) as i64;
        let mut fraction = (a & mask(bits)) << (52 - bits);
        if exp == 0 && fraction >> 50 == 0 {
            // The result exceeds the largest number
            self.env.flags |= OF | NX;
            let to_infinity = match self.env.rm {
                Round::Up => !sign,
                Round::Down => sign,
                Round::ToZero => false,
                _ => true,
            };
            return if to_infinity { f.inf(sign) } else { f.max_finite(sign) };
        }
        if exp == 0 {
            if fraction >> 51 == 0 {
                exp = -1;
                fraction <<= 2;
            } else {
                fraction <<= 1;
            }
            fraction &= mask(52);
        }
        let scaled = 256 | fraction >> 44;
        let estimate = ((1 << 19) / (scaled * 2 + 1) + 1) / 2;
        let mut out = 2 * bias - 1 - exp;
        let mut fraction = (estimate & 0xFF) << 44;
        if out <= 0 {
            if self.flush {
                self.env.flags |= UF;
                return f.zero(sign);
            }
            fraction = if out == 0 { 1 << 51 | fraction >> 1 } else { 1 << 50 | fraction >> 2 };
            out = 0;
        }
        (sign as u64) << (w - 1) | (out as u64) << bits | fraction >> (52 - bits)
    }

    pub fn sqrt_estimate(&mut self, w: u8, a: u64) -> u64 {
        let f = format(w);
        let a = self.flushed(w, a);
        let sign = a >> (w - 1) & 1 != 0;
        if f.is_nan(a) {
            if f.is_snan(a) { self.env.flags |= NV; }
            return self.nan(w, &[a], a);
        }
        if f.is_zero(a) {
            self.env.flags |= DZ;
            return f.inf(sign);
        }
        if sign {
            self.env.flags |= NV;
            return f.nan();
        }
        if f.is_inf(a) { return f.zero(false); }
        let (bits, bias) = if w == 32 { (23, 127i64) } else { (52, 1023) };
        let mut exp = (a >> bits & mask(w - 1 - bits)) as i64;
        let mut fraction = (a & mask(bits)) << (52 - bits);
        if exp == 0 {
            while fraction >> 51 == 0 {
                fraction <<= 1;
                exp -= 1;
            }
            fraction = fraction << 1 & mask(52);
        }
        let scaled = if exp & 1 == 0 { 256 | fraction >> 44 } else { 128 | fraction >> 45 };
        let estimate = sqrt_table(scaled);
        let out = (3 * bias - 1 - exp).div_euclid(2);
        (out as u64) << bits | ((estimate & 0xFF) << 44) >> (52 - bits)
    }

    // Steps of the Newton iterations: 2 - a * b and (3 - a * b) / 2
    pub fn recip_step(&mut self, w: u8, a: u64, b: u64, sqrt: bool) -> u64 {
        let f = format(w);
        let (a, b) = (self.flushed(w, a), self.flushed(w, b));
        let negated = a ^ 1 << (w - 1);
        if f.is_nan(a) || f.is_nan(b) {
            if f.is_snan(a) || f.is_snan(b) { self.env.flags |= NV; }
            return self.nan(w, &[negated, b], f.nan());
        }
        let one_and_half = if w == 32 { 0x3FC0_0000 } else { 0x3FF8_0000_0000_0000 };
        if f.is_inf(a) && f.is_zero(b) || f.is_zero(a) && f.is_inf(b) { return if sqrt { one_and_half } else { two(w) }; }
        if !sqrt { return self.fused(w, negated, b, two(w)); }
        // Halve before the only rounding
        if f.is_inf(a) || f.is_inf(b) { return f.inf((negated ^ b) >> (w - 1) & 1 != 0); }
        let mut env = Env { rm: Round::NearestEven, flags: 0 };
        let wide = |v: u64, env: &mut Env| -> u128 { soft::convert(f, soft::Q, v, env) };
        let (x, y, three) = (wide(negated, &mut env), wide(b, &mut env), wide(f_three(w), &mut env));
        let product = soft::mul(soft::Q, x, y, &mut env);
        // A product of two significands fits the wide format, so only the sum
        // rounds. The odd rule keeps that from disturbing the second rounding.
        let mut odd = Env { rm: Round::ToOdd, flags: 0 };
        let sum = soft::add(soft::Q, three, product, &mut odd);
        if soft::Q.is_zero(sum) { return f.zero(self.env.rm == Round::Down); }
        let half = soft::scale(soft::Q, sum, -1);
        let result: u64 = soft::convert(soft::Q, f, half, &mut self.env);
        self.env.flags |= odd.flags & NX;
        self.flushed(w, result)
    }
}

fn two(w: u8) -> u64 { if w == 32 { 0x4000_0000 } else { 0x4000_0000_0000_0000 } }
fn f_three(w: u8) -> u64 { if w == 32 { 0x4040_0000 } else { 0x4008_0000_0000_0000 } }

// Estimate of 1 / sqrt for a fraction of nine bits
pub fn sqrt_table(scaled: u64) -> u64 {
    let a = if scaled < 256 { scaled * 2 + 1 } else { ((scaled >> 1 << 1) + 1) * 2 };
    let mut b = 512;
    while a * (b + 1) * (b + 1) < 1 << 28 { b += 1; }
    (b + 1) / 2
}

pub fn recip_table(scaled: u64) -> u64 { ((1 << 19) / (scaled * 2 + 1) + 1) / 2 }

// ---- Functions for `Code::Call` ----
//
// They run with the guest's settings in the host register, so the environment
// comes from there and the flags go back there. `kind` describes the operation.

// Bit of `kind` that asks for the default NaN in place of an operand
pub const ALWAYS_DEFAULT: u64 = 1 << 40;

pub fn with_host<T>(kind: u64, f: impl FnOnce(&mut FpEnv) -> T) -> T {
    let mut host = 0u32;
    unsafe { std::arch::asm!("stmxcsr [{}]", in(reg) &mut host, options(nostack)); }
    let rm = [Round::NearestEven, Round::Down, Round::Up, Round::ToZero][(host >> ROUND_SHIFT & 3) as usize];
    let mut env = FpEnv { env: Env { rm, flags: 0 }, default_nan: kind & ALWAYS_DEFAULT != 0, flush: host >> 15 & 1 != 0, saturated: false };
    let result = f(&mut env);
    if env.env.flags != 0 {
        host |= host_flags(env.env.flags) as u32;
        unsafe { std::arch::asm!("ldmxcsr [{}]", in(reg) &host, options(nostack)); }
    }
    result
}

// Rounding modes by their number in instructions; 4 breaks ties away from zero
// and 5 stands for the current mode
fn rounding(mode: u64, env: &FpEnv) -> Round {
    [Round::NearestEven, Round::Up, Round::Down, Round::ToZero, Round::NearestMaxMag, env.env.rm][mode as usize]
}

// `kind` holds the width, then 1 for the maximum, then 1 for the variant that
// prefers numbers
pub extern "C" fn call_min_max(a: u64, b: u64, kind: u64) -> u64 {
    with_host(kind, |env| env.min_max(kind as u8, a, b, kind >> 8 & 1 != 0, kind >> 9 & 1 != 0))
}

// `kind` holds the width, the rounding mode, and 1 to report inexact results
pub extern "C" fn call_round(a: u64, kind: u64, _: u64) -> u64 {
    with_host(kind, |env| {
        let rm = rounding(kind >> 8 & 7, env);
        env.round(kind as u8, a, rm, kind >> 11 & 1 != 0)
    })
}

// `kind` holds the width of the number, the width of the integer, the rounding
// mode, 1 for signed integers, and the number of fraction bits
pub extern "C" fn call_to_int(a: u64, kind: u64, _: u64) -> u64 {
    with_host(kind, |env| {
        let rm = rounding(kind >> 16 & 7, env);
        env.to_int(kind as u8, (kind >> 8) as u8, a, kind >> 19 & 1 != 0, rm, (kind >> 24) as u32)
    })
}

// The same order for the other direction
pub extern "C" fn call_from_int(a: u64, kind: u64, _: u64) -> u64 {
    with_host(kind, |env| {
        env.env.rm = rounding(kind >> 16 & 7, env);
        env.from_int((kind >> 8) as u8, kind as u8, a, kind >> 19 & 1 != 0, (kind >> 24) as u32)
    })
}

// `kind` holds both widths
pub extern "C" fn call_convert(a: u64, kind: u64, _: u64) -> u64 {
    with_host(kind, |env| env.convert(kind as u8, (kind >> 8) as u8, a))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn env() -> FpEnv {
        FpEnv { env: Env { rm: Round::NearestEven, flags: 0 }, default_nan: false, flush: false, saturated: false }
    }

    #[test]
    fn estimates_match_the_manual() {
        assert_eq!(env().recip_estimate(32, 1f32.to_bits() as u64), 0x3F7F_8000);
        assert_eq!(env().sqrt_estimate(32, 1f32.to_bits() as u64), 0x3F7F_8000);
        assert_eq!(env().recip_estimate(64, 3f64.to_bits()), 0x3FD5_5000_0000_0000);
    }

    #[test]
    fn conversions_scale_before_they_round() {
        let mut env = env();
        assert_eq!(env.to_int(64, 32, 2.5f64.to_bits(), true, Round::ToZero, 4), 40);
        assert_eq!(env.to_int(64, 32, (-2.5f64).to_bits(), true, Round::NearestEven, 0), 0xFFFF_FFFE);
        assert_eq!(env.env.flags, NX);
        assert_eq!(env.from_int(32, 64, 40, true, 4), 2.5f64.to_bits());
        assert_eq!(env.to_int(32, 32, (-1f32).to_bits() as u64, false, Round::ToZero, 0), 0);
        assert_eq!(env.to_int(64, 64, 1e30f64.to_bits(), false, Round::ToZero, 0), !0);
        assert_eq!(crate::il::fp::default_nan(32, NAN_ARM), S.nan());
    }
}
