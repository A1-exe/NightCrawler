// Vector instructions of AArch64 on 64-bit and 128-bit registers.
//
// `evaluate` covers every data processing instruction of the base architecture.
// The front end handles the common ones itself and sends the rest here.

use crate::arm::fp::FpEnv;
use crate::emu::{EmuExit, Emulator};
use crate::il::{mask, sext};
use crate::mmu::VirtAddr;
use crate::softfloat::Round;
use crate::state::FP;

// Registers that an instruction reads besides Vn
pub struct Operands {
    pub m: bool,
    pub d: bool,
}

// Element `i` of `w` bits
fn get(v: u128, w: u32, i: u32) -> u64 {
    (v >> (w * i)) as u64 & mask(w as u8)
}

fn put(v: &mut u128, w: u32, i: u32, val: u64) {
    let m = mask(w as u8) as u128;
    *v = *v & !(m << (w * i)) | (val as u128 & m) << (w * i);
}

fn build(w: u32, count: u32, mut f: impl FnMut(u32) -> u64) -> u128 {
    let mut out = 0;
    for i in 0..count { put(&mut out, w, i, f(i)); }
    out
}

// Element with the sign that the instruction gives it
fn wide(v: u64, w: u32, unsigned: bool) -> i128 {
    if unsigned { (v & mask(w as u8)) as i128 } else { sext(v, w as u8) as i64 as i128 }
}

// Limit a value to the range of an element
fn saturate(val: i128, w: u32, unsigned: bool, env: &mut FpEnv) -> u64 {
    let (low, high) = if unsigned { (0, mask(w as u8) as i128) } else { (-(1i128 << (w - 1)), (1i128 << (w - 1)) - 1) };
    let limited = val.clamp(low, high);
    env.saturated |= limited != val;
    limited as u64
}

// Shift left, or right if the amount is negative
fn shift(val: i128, amount: i32, round: bool) -> i128 {
    if amount >= 0 { return if amount >= 127 { 0 } else { val << amount }; }
    let right = -amount;
    if right > 120 { return if round || val >= 0 { 0 } else { -1 }; }
    (val + if round { 1 << (right - 1) } else { 0 }) >> right
}

// Shift left with saturation, which must notice every lost bit
fn shift_saturating(val: i128, amount: i32, round: bool, w: u32, unsigned: bool, env: &mut FpEnv) -> u64 {
    if amount > 64 && val != 0 || amount >= w as i32 && val != 0 {
        return saturate(if val < 0 { i128::MIN } else { i128::MAX }, w, unsigned, env);
    }
    saturate(shift(val, amount.min(64), round), w, unsigned, env)
}

fn polynomial(a: u64, b: u64, w: u32) -> u128 {
    (0..w).filter(|i| b >> i & 1 != 0).fold(0, |acc, i| acc ^ (a as u128) << i)
}

// Expand the constant of MOVI and its relatives
pub fn expand_imm(op: u32, cmode: u32, imm: u64) -> u64 {
    let word = |v: u64| v | v << 32;
    let half = |v: u64| word(v | v << 16);
    match cmode >> 1 {
        0..=3 => word(imm << (8 * (cmode >> 1))),
        4 | 5 => half(imm << (8 * (cmode >> 1 & 1))),
        6 => word(if cmode & 1 == 0 { imm << 8 | 0xFF } else { imm << 16 | 0xFFFF }),
        _ if cmode & 1 == 0 && op == 0 => half(imm | imm << 8),
        _ if cmode & 1 == 0 => (0..8).fold(0, |acc, i| acc | if imm >> i & 1 != 0 { 0xFF << (8 * i) } else { 0 }),
        _ if op == 0 => word(float_imm(imm, 32)),
        _ => float_imm(imm, 64),
    }
}

// The number that eight bits stand for in FMOV
pub fn float_imm(imm: u64, w: u8) -> u64 {
    let (sign, top, rest) = (imm >> 7, imm >> 6 & 1, imm & 0x3F);
    match w {
        16 => sign << 15 | (top ^ 1) << 14 | (if top != 0 { 3 } else { 0 }) << 12 | rest << 6,
        32 => sign << 31 | (top ^ 1) << 30 | (if top != 0 { 0x1F } else { 0 }) << 25 | rest << 19,
        _ => sign << 63 | (top ^ 1) << 62 | (if top != 0 { 0xFF } else { 0 }) << 54 | rest << 48,
    }
}

struct Fields {
    q: bool,
    u: bool,
    scalar: bool,
    size: u32,
    opcode: u32,
}

impl Fields {
    // Number of elements of `w` bits that the instruction works on
    fn count(&self, w: u32) -> u32 {
        if self.scalar { 1 } else if self.q { 128 / w } else { 64 / w }
    }
}

fn three_same(f: &Fields, n: u128, m: u128, d: u128, env: &mut FpEnv) -> Option<u128> {
    let (u, size, opcode) = (f.u, f.size, f.opcode);
    if opcode >= 0x18 { return three_same_fp(f, n, m, d, env); }
    if opcode == 3 {
        let out = match (u, size) {
            (false, 0) => n & m,
            (false, 1) => n & !m,
            (false, 2) => n | m,
            (false, _) => n | !m,
            (true, 0) => n ^ m,
            (true, 1) => n & d | m & !d,
            (true, 2) => n & m | d & !m,
            (true, _) => n & !m | d & m,
        };
        return Some(if f.q { out } else { out as u64 as u128 });
    }
    let w = 8 << size;
    let count = f.count(w);
    if w == 64 && !f.q && !f.scalar { return None; }
    let flag = |v: bool| if v { !0u64 } else { 0 };
    // Pairwise operations take adjacent elements of both operands
    if matches!(opcode, 0x14 | 0x15 | 0x17) {
        if f.scalar { return None; }
        return Some(build(w, count, |i| {
            let from = if i < count / 2 { n } else { m };
            let at = i * 2 % count;
            let (x, y) = (get(from, w, at), get(from, w, at + 1));
            match opcode {
                0x17 => x.wrapping_add(y),
                _ => if (wide(x, w, u) > wide(y, w, u)) == (opcode == 0x14) { x } else { y },
            }
        }));
    }
    let mut valid = true;
    let out = build(w, count, |i| {
        let (x, y, old) = (get(n, w, i), get(m, w, i), get(d, w, i));
        let (a, b) = (wide(x, w, u), wide(y, w, u));
        // The low byte of the second operand is a signed shift amount
        let amount = y as i8 as i32;
        match opcode {
            0x00 => ((a + b) >> 1) as u64,
            0x01 => saturate(a + b, w, u, env),
            0x02 => ((a + b + 1) >> 1) as u64,
            0x04 => ((a - b) >> 1) as u64,
            0x05 => saturate(a - b, w, u, env),
            0x06 => flag(a > b),
            0x07 => flag(a >= b),
            0x08 => shift(a, amount, false) as u64,
            0x09 => shift_saturating(a, amount, false, w, u, env),
            0x0A => shift(a, amount, true) as u64,
            0x0B => shift_saturating(a, amount, true, w, u, env),
            0x0C => a.max(b) as u64,
            0x0D => a.min(b) as u64,
            0x0E => (a - b).unsigned_abs() as u64,
            0x0F => old.wrapping_add((a - b).unsigned_abs() as u64),
            0x10 => if u { x.wrapping_sub(y) } else { x.wrapping_add(y) },
            0x11 => flag(if u { x == y } else { x & y != 0 }),
            0x12 => if u { old.wrapping_sub(x.wrapping_mul(y)) } else { old.wrapping_add(x.wrapping_mul(y)) },
            0x13 if u => polynomial(x, y, 8) as u64,
            0x13 => x.wrapping_mul(y),
            0x16 => doubling_high(sext(x, w as u8) as i64, sext(y, w as u8) as i64, w, u, env),
            _ => {
                valid = false;
                0
            }
        }
    });
    let odd = match opcode {
        0x13 if u => size != 0,
        0x00 | 0x02 | 0x04 | 0x0C..=0x0F | 0x12 | 0x13 => size == 3 || f.scalar,
        0x16 => size == 0 || size == 3,
        _ => false,
    };
    (valid && !odd).then_some(out)
}

// SQDMULH and SQRDMULH
fn doubling_high(x: i64, y: i64, w: u32, round: bool, env: &mut FpEnv) -> u64 {
    let product = 2 * x as i128 * y as i128 + if round { 1 << (w - 1) } else { 0 };
    saturate(product >> w, w, false, env)
}

fn three_same_fp(f: &Fields, n: u128, m: u128, d: u128, env: &mut FpEnv) -> Option<u128> {
    let w = if f.size & 1 != 0 { 64 } else { 32 };
    if w == 64 && !f.q && !f.scalar { return None; }
    let count = f.count(w);
    let alt = f.size & 2 != 0;
    let width = w as u8;
    let sign = 1u64 << (w - 1);
    let flag = |v: bool| if v { !0u64 } else { 0 };
    let pairwise = f.u && matches!((f.opcode, alt), (0x18 | 0x1E, _) | (0x1A, false));
    let mut valid = true;
    let out = build(w, count, |i| {
        let (x, y) = if pairwise {
            let from = if i < count / 2 { n } else { m };
            let at = i * 2 % count;
            (get(from, w, at), get(from, w, at + 1))
        } else {
            (get(n, w, i), get(m, w, i))
        };
        let old = get(d, w, i);
        match (f.u, alt, f.opcode) {
            (_, _, 0x18) => env.min_max(width, x, y, !alt, true),
            (_, _, 0x1E) => env.min_max(width, x, y, !alt, false),
            (false, _, 0x19) => env.fused(width, if alt { x ^ sign } else { x }, y, old),
            (false, false, 0x1A) | (true, false, 0x1A) => env.add(width, x, y),
            (false, true, 0x1A) => env.sub(width, x, y),
            (false, false, 0x1B) => env.mulx(width, x, y),
            (false, false, 0x1C) => flag(env.compare(width, x, y, 0)),
            (false, _, 0x1F) => env.recip_step(width, x, y, alt),
            (true, true, 0x1A) => env.sub(width, x, y) & !sign,
            (true, false, 0x1B) => env.mul(width, x, y),
            (true, _, 0x1C) => flag(env.compare(width, x, y, if alt { 2 } else { 1 })),
            (true, _, 0x1D) => flag(env.compare(width, x & !sign, y & !sign, if alt { 2 } else { 1 })),
            (true, false, 0x1F) => env.div(width, x, y),
            _ => {
                valid = false;
                0
            }
        }
    });
    let scalar = match (f.u, alt, f.opcode) {
        (false, false, 0x1B | 0x1C) | (false, _, 0x1F) | (true, true, 0x1A) | (true, _, 0x1C | 0x1D) => true,
        _ => false,
    };
    (valid && (scalar || !f.scalar)).then_some(out)
}

fn three_different(f: &Fields, n: u128, m: u128, d: u128, env: &mut FpEnv) -> Option<u128> {
    let (u, opcode) = (f.u, f.opcode);
    let w = 8 << f.size;
    if f.size == 3 && opcode != 0xE { return None; }
    if f.scalar && !matches!(opcode, 9 | 11 | 13) { return None; }
    let count = if f.scalar { 1 } else { 64 / w };
    let from = if f.q && !f.scalar { count } else { 0 };
    // Narrowing: the upper halves of sums and differences
    if matches!(opcode, 4 | 6) {
        let round = if u { 1u64 << (w - 1) } else { 0 };
        let out = build(w, count, |i| {
            let (x, y) = (get(n, 2 * w, i), get(m, 2 * w, i));
            let val = if opcode == 4 { x.wrapping_add(y) } else { x.wrapping_sub(y) };
            val.wrapping_add(round) >> w
        });
        return Some(if f.q { out << 64 | d & mask(64) as u128 } else { out });
    }
    if opcode == 0xE {
        if u { return None; }
        return match f.size {
            0 => Some(build(16, 8, |i| polynomial(get(n, 8, from + i), get(m, 8, from + i), 8) as u64)),
            3 => Some(polynomial(get(n, 64, f.q as u32), get(m, 64, f.q as u32), 64)),
            _ => None,
        };
    }
    let mut valid = true;
    let out = build(2 * w, count, |i| {
        let y = wide(get(m, w, from + i), w, u);
        let long = matches!(opcode, 1 | 3);
        let x = if long { wide(get(n, 2 * w, i), 2 * w, u) } else { wide(get(n, w, from + i), w, u) };
        let old = wide(get(d, 2 * w, i), 2 * w, u);
        match opcode {
            0 | 1 => (x + y) as u64,
            2 | 3 => (x - y) as u64,
            5 => (old + (x - y).abs()) as u64,
            7 => (x - y).unsigned_abs() as u64,
            8 => (old + x * y) as u64,
            10 => (old - x * y) as u64,
            12 => (x * y) as u64,
            9 | 11 | 13 if !u && f.size != 0 => doubling_long(x, y, old, w, opcode, env),
            _ => {
                valid = false;
                0
            }
        }
    });
    valid.then_some(out)
}

// SQDMULL, SQDMLAL and SQDMLSL
fn doubling_long(x: i128, y: i128, old: i128, w: u32, opcode: u32, env: &mut FpEnv) -> u64 {
    let product = saturate(2 * x * y, 2 * w, false, env);
    let product = wide(product, 2 * w, false);
    match opcode & 0xF {
        9 | 3 => saturate(old + product, 2 * w, false, env),
        11 | 7 => saturate(old - product, 2 * w, false, env),
        _ => product as u64,
    }
}

fn two_misc(f: &Fields, n: u128, d: u128, env: &mut FpEnv) -> Option<u128> {
    let (u, size, opcode) = (f.u, f.size, f.opcode);
    if opcode >= 0x0C && !matches!(opcode, 0x12..=0x14) { return two_misc_fp(f, n, d, env); }
    let w = 8 << size;
    let count = f.count(w);
    let flag = |v: bool| if v { !0u64 } else { 0 };
    // Narrowing and widening
    if matches!(opcode, 0x12 | 0x14) {
        if size == 3 || f.scalar && opcode == 0x12 && !u { return None; }
        let count = if f.scalar { 1 } else { 64 / w };
        let out = build(w, count, |i| {
            let x = get(n, 2 * w, i);
            match (u, opcode) {
                (false, 0x12) => x,
                (true, 0x12) => saturate(wide(x, 2 * w, false), w, true, env),
                _ => saturate(wide(x, 2 * w, u), w, u, env),
            }
        });
        return Some(if f.q && !f.scalar { out << 64 | d & mask(64) as u128 } else { out });
    }
    if opcode == 0x13 {
        if !u || size == 3 || f.scalar { return None; }
        let from = if f.q { 64 / w } else { 0 };
        return Some(build(2 * w, 64 / w, |i| get(n, w, from + i) << w));
    }
    // Sums of neighbours
    if matches!(opcode, 2 | 6) {
        if size == 3 || f.scalar { return None; }
        return Some(build(2 * w, count / 2, |i| {
            let sum = wide(get(n, w, 2 * i), w, u) + wide(get(n, w, 2 * i + 1), w, u);
            (sum + if opcode == 6 { get(d, 2 * w, i) as i128 } else { 0 }) as u64
        }));
    }
    // Reversals inside larger containers
    if matches!(opcode, 0 | 1) {
        let container = match (u, opcode) { (false, 0) => 64, (false, _) => 16, (true, 0) => 32, _ => return None };
        if w >= container || f.scalar { return None; }
        let group = container / w;
        return Some(build(w, count, |i| get(n, w, i ^ (group - 1))));
    }
    if size == 3 && !f.q && !f.scalar { return None; }
    let mut valid = true;
    let out = build(w, count, |i| {
        let x = get(n, w, i);
        let a = wide(x, w, false);
        match (u, opcode) {
            (false, 3) => saturate(wide(get(d, w, i), w, false) + wide(x, w, true), w, false, env),
            (true, 3) => saturate(wide(get(d, w, i), w, true) + a, w, true, env),
            (false, 4) if size < 3 => ((a ^ a >> 127) as u64 & mask(w as u8)).leading_zeros() as u64 - (64 - w as u64) - 1,
            (true, 4) if size < 3 => x.leading_zeros() as u64 - (64 - w as u64),
            (false, 5) if size == 0 => x.count_ones() as u64,
            (true, 5) if size == 0 => !x,
            (true, 5) if size == 1 => 0,
            (false, 7) => saturate(a.abs(), w, false, env),
            (true, 7) => saturate(-a, w, false, env),
            (false, 8) => flag(a > 0),
            (false, 9) => flag(a == 0),
            (false, 10) => flag(a < 0),
            (true, 8) => flag(a >= 0),
            (true, 9) => flag(a <= 0),
            (false, 11) => a.unsigned_abs() as u64,
            (true, 11) => (-a) as u64,
            _ => {
                valid = false;
                0
            }
        }
    });
    if (u, opcode, size) == (true, 5, 1) {
        return (!f.scalar).then(|| build(8, f.count(8), |i| (get(n, 8, i) as u8).reverse_bits() as u64));
    }
    (valid && !(f.scalar && matches!(opcode, 4 | 5))).then_some(out)
}

fn two_misc_fp(f: &Fields, n: u128, d: u128, env: &mut FpEnv) -> Option<u128> {
    let (u, opcode, alt) = (f.u, f.opcode, f.size & 2 != 0);
    // Conversions between formats
    if matches!(opcode, 0x16 | 0x17) {
        if alt || u && (opcode == 0x17 || f.size == 0) || f.scalar && !u { return None; }
        let w = 16 << (f.size & 1);
        if opcode == 0x17 {
            let from = if f.q { 64 / w } else { 0 };
            return Some(build(2 * w, 64 / w, |i| env.convert(w as u8, 2 * w as u8, get(n, w, from + i))));
        }
        let rm = env.env.rm;
        if u { env.env.rm = Round::ToOdd; }
        let out = build(w, if f.scalar { 1 } else { 64 / w }, |i| env.convert(2 * w as u8, w as u8, get(n, 2 * w, i)));
        env.env.rm = rm;
        return Some(if f.q && !f.scalar { out << 64 | d & mask(64) as u128 } else { out });
    }
    let w = if f.size & 1 != 0 { 64 } else { 32 };
    if w == 64 && !f.q && !f.scalar { return None; }
    let width = w as u8;
    let flag = |v: bool| if v { !0u64 } else { 0 };
    let sign = 1u64 << (w - 1);
    let current = env.env.rm;
    let mut valid = true;
    let out = build(w, f.count(w), |i| {
        let x = get(n, w, i);
        match (u, alt, opcode) {
            (false, true, 0x0C) => flag(env.compare(width, x, 0, 2)),
            (false, true, 0x0D) => flag(env.compare(width, x, 0, 0)),
            (false, true, 0x0E) => flag(env.compare(width, 0, x, 2)),
            (true, true, 0x0C) => flag(env.compare(width, x, 0, 1)),
            (true, true, 0x0D) => flag(env.compare(width, 0, x, 1)),
            (false, true, 0x0F) => x & !sign,
            (true, true, 0x0F) => x ^ sign,
            (false, false, 0x18) if !f.scalar => env.round(width, x, Round::NearestEven, false),
            (false, false, 0x19) if !f.scalar => env.round(width, x, Round::Down, false),
            (false, true, 0x18) if !f.scalar => env.round(width, x, Round::Up, false),
            (false, true, 0x19) if !f.scalar => env.round(width, x, Round::ToZero, false),
            (true, false, 0x18) if !f.scalar => env.round(width, x, Round::NearestMaxMag, false),
            (true, false, 0x19) if !f.scalar => env.round(width, x, current, true),
            (true, true, 0x19) if !f.scalar => env.round(width, x, current, false),
            (_, false, 0x1A) => env.to_int(width, width, x, !u, Round::NearestEven, 0),
            (_, false, 0x1B) => env.to_int(width, width, x, !u, Round::Down, 0),
            (_, true, 0x1A) => env.to_int(width, width, x, !u, Round::Up, 0),
            (_, true, 0x1B) => env.to_int(width, width, x, !u, Round::ToZero, 0),
            (_, false, 0x1C) => env.to_int(width, width, x, !u, Round::NearestMaxMag, 0),
            (_, false, 0x1D) => env.from_int(width, width, x, !u, 0),
            (false, true, 0x1C) if w == 32 && !f.scalar => {
                if x >> 31 == 0 { 0xFFFF_FFFF } else { super::fp::recip_table(x >> 23 & 0x1FF) << 23 }
            }
            (true, true, 0x1C) if w == 32 && !f.scalar => {
                if x >> 30 == 0 { 0xFFFF_FFFF } else { super::fp::sqrt_table(x >> 23 & 0x1FF) << 23 }
            }
            (false, true, 0x1D) => env.recip_estimate(width, x),
            (true, true, 0x1D) => env.sqrt_estimate(width, x),
            (false, true, 0x1F) if f.scalar => recip_exponent(width, x, env),
            (true, true, 0x1F) if !f.scalar => env.sqrt(width, x),
            _ => {
                valid = false;
                0
            }
        }
    });
    valid.then_some(out)
}

// FRECPX: a power of two that undoes most of the exponent
fn recip_exponent(w: u8, x: u64, env: &mut FpEnv) -> u64 {
    let f = super::fp::format(w);
    if f.is_nan(x) { return env.add(w, x, x); }
    let bits = if w == 32 { 23 } else { 52 };
    let exp = x >> bits & mask(w - 1 - bits);
    let out = if exp == 0 { mask(w - 1 - bits) - 1 } else { !exp & mask(w - 1 - bits) };
    x & 1 << (w - 1) | out << bits
}

fn across(f: &Fields, n: u128, env: &mut FpEnv) -> Option<u128> {
    let (u, opcode) = (f.u, f.opcode);
    if matches!(opcode, 0x0C | 0x0F) {
        if !u || f.size & 1 != 0 || !f.q { return None; }
        let (max, number) = (f.size & 2 == 0, opcode == 0x0C);
        let pair = |env: &mut FpEnv, i: u32| env.min_max(32, get(n, 32, i), get(n, 32, i + 1), max, number);
        let (low, high) = (pair(env, 0), pair(env, 2));
        return Some(env.min_max(32, low, high, max, number) as u128);
    }
    if f.size == 3 || f.size == 2 && !f.q { return None; }
    let w = 8 << f.size;
    let vals = (0..f.count(w)).map(|i| wide(get(n, w, i), w, u));
    let (val, width) = match (u, opcode) {
        (_, 0x03) => (vals.sum::<i128>(), 2 * w),
        (_, 0x0A) => (vals.max().unwrap(), w),
        (_, 0x1A) => (vals.min().unwrap(), w),
        (false, 0x1B) => (vals.sum::<i128>(), w),
        _ => return None,
    };
    Some(val as u128 & mask(width as u8) as u128)
}

fn scalar_pairwise(f: &Fields, n: u128, env: &mut FpEnv) -> Option<u128> {
    if !f.u { return (f.opcode == 0x1B && f.size == 3).then(|| (n as u64).wrapping_add((n >> 64) as u64) as u128); }
    let w = if f.size & 1 != 0 { 64 } else { 32 };
    let (x, y, max) = (get(n, w, 0), get(n, w, 1), f.size & 2 == 0);
    Some(match f.opcode {
        0x0C => env.min_max(w as u8, x, y, max, true),
        0x0D if max => env.add(w as u8, x, y),
        0x0F => env.min_max(w as u8, x, y, max, false),
        _ => return None,
    } as u128)
}

fn shift_imm(f: &Fields, immh: u32, imm: u32, n: u128, d: u128, env: &mut FpEnv) -> Option<u128> {
    let (u, opcode) = (f.u, f.opcode);
    let w = 8 << immh.ilog2();
    let (right, left) = (2 * w - imm, imm - w);
    if w == 64 && !f.q && !f.scalar { return None; }
    match opcode {
        // Narrowing
        0x10..=0x13 => {
            if w == 64 { return None; }
            let (round, saturating) = (opcode & 1 != 0, opcode >= 0x12 || u);
            if f.scalar && !saturating { return None; }
            let count = if f.scalar { 1 } else { 64 / w };
            let out = build(w, count, |i| {
                let x = wide(get(n, 2 * w, i), 2 * w, u && opcode >= 0x12);
                let val = shift(x, -(right as i32), round);
                if saturating { saturate(val, w, u, env) } else { val as u64 }
            });
            return Some(if f.q && !f.scalar { out << 64 | d & mask(64) as u128 } else { out });
        }
        // Widening
        0x14 => {
            if w == 64 || f.scalar { return None; }
            let from = if f.q { 64 / w } else { 0 };
            return Some(build(2 * w, 64 / w, |i| (wide(get(n, w, from + i), w, u) << left) as u64));
        }
        0x1C | 0x1F => {
            if w < 32 { return None; }
            let width = w as u8;
            return Some(build(w, f.count(w), |i| {
                let x = get(n, w, i);
                if opcode == 0x1C { env.from_int(width, width, x, !u, right) } else { env.to_int(width, width, x, !u, Round::ToZero, right) }
            }));
        }
        _ => {}
    }
    let mut valid = !(f.scalar && w != 64 && !matches!(opcode, 0x0C | 0x0E));
    let out = build(w, f.count(w), |i| {
        let (x, old) = (get(n, w, i), get(d, w, i));
        let a = wide(x, w, u);
        match (u, opcode) {
            (_, 0x00) => shift(a, -(right as i32), false) as u64,
            (_, 0x02) => old.wrapping_add(shift(a, -(right as i32), false) as u64),
            (_, 0x04) => shift(a, -(right as i32), true) as u64,
            (_, 0x06) => old.wrapping_add(shift(a, -(right as i32), true) as u64),
            (true, 0x08) => {
                let keep = if right == 64 { !0 } else { !(mask(w as u8) >> right) };
                old & keep | x.checked_shr(right).unwrap_or(0)
            }
            (false, 0x0A) => x << left,
            (true, 0x0A) => old & ((1u64 << left) - 1) | x << left,
            (true, 0x0C) => shift_saturating(wide(x, w, false), left as i32, false, w, true, env),
            (_, 0x0E) => shift_saturating(a, left as i32, false, w, u, env),
            _ => {
                valid = false;
                0
            }
        }
    });
    valid.then_some(out)
}

fn by_element(f: &Fields, instr: u32, n: u128, m: u128, d: u128, env: &mut FpEnv) -> Option<u128> {
    let (u, size, opcode) = (f.u, f.size, f.opcode);
    let (h, l, top) = (instr >> 11 & 1, instr >> 21 & 1, instr >> 20 & 1);
    if matches!(opcode, 1 | 5 | 9) {
        // Floating point
        if size < 2 || size == 3 && l != 0 { return None; }
        let w = if size == 3 { 64 } else { 32 };
        if w == 64 && !f.q && !f.scalar || u && opcode != 9 { return None; }
        let y = get(m, w, if size == 3 { h } else { h << 1 | l });
        let sign = 1u64 << (w - 1);
        return Some(build(w, f.count(w), |i| {
            let (x, old) = (get(n, w, i), get(d, w, i));
            match (opcode, u) {
                (1, _) => env.fused(w as u8, x, y, old),
                (5, _) => env.fused(w as u8, x ^ sign, y, old),
                (_, false) => env.mul(w as u8, x, y),
                _ => env.mulx(w as u8, x, y),
            }
        }));
    }
    let w = match size { 1 => 16, 2 => 32, _ => return None };
    let y = get(m, w, if size == 1 { h << 2 | l << 1 | top } else { h << 1 | l });
    if matches!(opcode, 2 | 3 | 6 | 7 | 10 | 11) {
        let doubling = opcode & 1 != 0;
        if f.scalar && !doubling || doubling && u { return None; }
        let (count, from) = if f.scalar { (1, 0) } else { (64 / w, if f.q { 64 / w } else { 0 }) };
        let b = wide(y, w, u);
        return Some(build(2 * w, count, |i| {
            let a = wide(get(n, w, from + i), w, u);
            let old = wide(get(d, 2 * w, i), 2 * w, u);
            match opcode {
                2 => (old + a * b) as u64,
                6 => (old - a * b) as u64,
                10 => (a * b) as u64,
                3 => doubling_long(a, b, old, w, 9, env),
                7 => doubling_long(a, b, old, w, 11, env),
                _ => doubling_long(a, b, old, w, 13, env),
            }
        }));
    }
    let mut valid = !f.scalar || matches!(opcode, 12 | 13);
    let out = build(w, f.count(w), |i| {
        let (x, old) = (get(n, w, i), get(d, w, i));
        match (u, opcode) {
            (true, 0) => old.wrapping_add(x.wrapping_mul(y)),
            (true, 4) => old.wrapping_sub(x.wrapping_mul(y)),
            (false, 8) => x.wrapping_mul(y),
            (false, 12 | 13) => doubling_high(sext(x, w as u8) as i64, sext(y, w as u8) as i64, w, opcode == 13, env),
            _ => {
                valid = false;
                0
            }
        }
    });
    valid.then_some(out)
}

// What a data processing instruction reads, or None if this is none
pub fn operands(instr: u32) -> Option<Operands> {
    if instr >> 31 != 0 || instr >> 25 & 7 != 7 { return None; }
    let has = |m, d| Some(Operands { m, d });
    let long = instr >> 30 & 1 != 0 && instr >> 28 & 1 == 0;
    if instr >> 24 & 1 == 0 {
        // EXT, ZIP and the like
        if instr >> 21 & 1 == 0 { return has(true, false); }
        return match instr >> 10 & 3 {
            1 | 3 => has(true, matches!(instr >> 11 & 0x1F, 0x03 | 0x0F | 0x12 | 0x19)),
            0 => {
                let opcode = instr >> 12 & 0xF;
                has(true, matches!(opcode, 5 | 8 | 9 | 10 | 11) || long && matches!(opcode, 4 | 6))
            }
            _ => {
                let opcode = instr >> 12 & 0x1F;
                let misc = instr >> 17 & 0x1F == 0x10;
                has(false, misc && (matches!(opcode, 0x03 | 0x06) || long && matches!(opcode, 0x12 | 0x14 | 0x16)))
            }
        };
    }
    if instr >> 10 & 1 != 0 {
        // Shift by a constant
        let opcode = instr >> 11 & 0x1F;
        let insert = opcode == 0x0A && instr >> 29 & 1 != 0;
        return has(false, matches!(opcode, 2 | 6 | 8) || insert || long && matches!(opcode, 0x10..=0x13));
    }
    has(true, instr >> 12 & 0xF < 8)
}

// Compute the result of a data processing instruction
pub fn evaluate(instr: u32, n: u128, m: u128, d: u128, env: &mut FpEnv) -> Option<u128> {
    let field = |low: u32, count: u32| instr >> low & ((1 << count) - 1);
    let scalar = field(28, 1) != 0;
    let mut f = Fields { q: field(30, 1) != 0, u: field(29, 1) != 0, scalar, size: field(22, 2), opcode: 0 };
    if scalar && !f.q { return None; }
    if field(24, 1) != 0 {
        if field(10, 1) == 0 {
            f.opcode = field(12, 4);
            return by_element(&f, instr, n, m, d, env);
        }
        let immh = field(19, 4);
        f.opcode = field(11, 5);
        if field(23, 1) != 0 || immh == 0 { return None; }
        return shift_imm(&f, immh, field(16, 7), n, d, env);
    }
    if field(21, 1) != 0 {
        return match field(10, 2) {
            1 | 3 => {
                f.opcode = field(11, 5);
                three_same(&f, n, m, d, env)
            }
            0 => {
                f.opcode = field(12, 4);
                three_different(&f, n, m, d, env)
            }
            _ => {
                f.opcode = field(12, 5);
                match (field(17, 5), scalar) {
                    (0x10, _) => two_misc(&f, n, d, env),
                    (0x18, false) => across(&f, n, env),
                    (0x18, true) => scalar_pairwise(&f, n, env),
                    _ => None,
                }
            }
        };
    }
    if scalar { return None; }
    if f.u && field(15, 1) == 0 && field(10, 1) == 0 && f.size == 0 {
        // EXT
        let at = field(11, 4);
        if !f.q {
            if at >= 8 { return None; }
            let both = (m as u64 as u128) << 64 | n as u64 as u128;
            return Some((both >> (8 * at)) as u64 as u128);
        }
        return Some(if at == 0 { n } else { n >> (8 * at) | m << (128 - 8 * at) });
    }
    if !f.u && field(15, 1) == 0 && field(10, 2) == 2 {
        // UZP, TRN, ZIP
        let w = 8 << f.size;
        if w == 64 && !f.q { return None; }
        let count = f.count(w);
        let second = field(14, 1);
        return match field(12, 2) {
            1 => Some(build(w, count, |i| {
                let at = 2 * i + second;
                if at < count { get(n, w, at) } else { get(m, w, at - count) }
            })),
            2 => Some(build(w, count, |i| get(if i & 1 == 0 { n } else { m }, w, i & !1 | second))),
            3 => Some(build(w, count, |i| get(if i & 1 == 0 { n } else { m }, w, i / 2 + second * count / 2))),
            _ => None,
        };
    }
    None
}

impl Emulator {
    // TBL and TBX, which read up to four registers
    fn neon_table(&mut self, instr: u32) -> u128 {
        let (d, n, m) = (instr as usize & 31, instr as usize >> 5 & 31, instr as usize >> 16 & 31);
        let (len, extend, q) = (instr as usize >> 13 & 3, instr >> 12 & 1 != 0, instr >> 30 & 1 != 0);
        let (index, old) = (self.vector_register(m), self.vector_register(d));
        build(8, if q { 16 } else { 8 }, |i| {
            let at = get(index, 8, i) as usize;
            match at / 16 {
                reg if reg <= len => get(self.vector_register((n + reg) % 32), 8, at as u32 % 16),
                _ => if extend { get(old, 8, i) } else { 0 },
            }
        })
    }

    pub fn run_neon(&mut self, instr: u32) -> Result<(), EmuExit> {
        let (d, n, m) = (instr as usize & 31, instr as usize >> 5 & 31, instr as usize >> 16 & 31);
        if instr & 0xBFE0_8C00 == 0x0E00_0000 {
            let out = self.neon_table(instr);
            self.set_vector_register(d, out);
            return Ok(());
        }
        // The index of a half-word element leaves four bits for the register
        let m = if instr >> 24 & 1 != 0 && instr >> 22 & 3 == 1 { m & 15 } else { m };
        let mut env = FpEnv::of(self);
        let (x, y, old) = (self.vector_register(n), self.vector_register(m), self.vector_register(d));
        match evaluate(instr, x, y, old, &mut env) {
            Some(out) => {
                env.finish(self);
                self.set_vector_register(d, out);
                Ok(())
            }
            None => Err(self.illegal(instr)),
        }
    }

    // LD1 to LD4, ST1 to ST4, single elements and replication
    pub fn run_neon_memory(&mut self, instr: u32, base: u64) -> Result<(), EmuExit> {
        let field = |low: u32, count: u32| instr >> low & ((1 << count) - 1);
        let (q, load, size, reg) = (field(30, 1) != 0, field(22, 1) != 0, field(10, 2), field(0, 5) as usize);
        let opcode = field(12, 4);
        let mut regs: [u128; 4] = std::array::from_fn(|i| self.vector_register((reg + i) % 32));
        let total = if q { 16 } else { 8 };
        // Element size in bits, then (register, element) in the order of memory
        let mut places: Vec<(usize, u32)> = Vec::new();
        let (w, used, replicate);
        if field(24, 1) == 0 {
            let (repeat, spread) = match opcode {
                0b0000 => (1, 4), 0b0010 => (4, 1), 0b0100 => (1, 3), 0b0110 => (3, 1), 0b0111 => (1, 1), 0b1000 => (1, 2),
                0b1010 => (2, 1),
                _ => return Err(self.illegal(instr)),
            };
            w = 8 << size;
            if w == 64 && !q && spread > 1 { return Err(self.illegal(instr)); }
            for r in 0..repeat {
                for i in 0..total * 8 / w { places.extend((0..spread).map(|s| (r + s, i))); }
            }
            used = repeat.max(spread);
            replicate = false;
        } else {
            let (s, scale) = (field(12, 1), opcode >> 2);
            let count = ((opcode & 2) | field(21, 1)) as usize + 1;
            let index = (q as u32) << 3 | s << 2 | size;
            let (width, at) = match scale {
                0 => (8, index),
                1 if size & 1 == 0 => (16, index >> 1),
                2 if size == 0 => (32, index >> 2),
                2 if size == 1 && s == 0 => (64, index >> 3),
                3 if load && s == 0 => (8 << size, 0),
                _ => return Err(self.illegal(instr)),
            };
            // With scale 3 the opcode repeats one element over the register
            replicate = scale == 3;
            let count = if replicate { ((opcode >> 1 & 1) << 1 | field(21, 1)) as usize + 1 } else { count };
            w = width;
            places.extend((0..count).map(|r| (r, at)));
            used = count;
        }
        let bytes = w as usize / 8;
        let mut addr = base;
        if load {
            let single = field(24, 1) != 0;
            if !single || replicate { regs[..used].fill(0); }
            for &(r, i) in &places {
                let val = self.memory.read_sized(VirtAddr(addr as usize), bytes)?;
                if replicate { regs[r] = build(w, total * 8 / w, |_| val); } else { put(&mut regs[r], w, i, val); }
                addr = addr.wrapping_add(bytes as u64);
            }
            for (i, &val) in regs[..used].iter().enumerate() { self.set_vector_register((reg + i) % 32, val); }
        } else {
            for &(r, i) in &places {
                let val = get(regs[r], w, i).to_le_bytes();
                self.memory.store_from(VirtAddr(addr as usize), &val[..bytes])?;
                addr = addr.wrapping_add(bytes as u64);
            }
        }
        Ok(())
    }
}

// Slots of `count` consecutive vector registers
pub fn vector_slots(reg: usize, count: usize) -> u128 {
    (0..count).fold(0, |acc, i| acc | 3 << (FP + 2 * ((reg + i) % 32)))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn run(instr: u32, n: u128, m: u128, d: u128) -> u128 {
        let mut emu = Emulator::new(crate::arch::Arch::Aarch64, 1 << 16, crate::mmu::UninitMode::Off);
        let mut env = FpEnv::of(&mut emu);
        evaluate(instr, n, m, d, &mut env).expect("a valid instruction")
    }

    #[test]
    fn elements_stay_apart() {
        let (n, m) = (0xFF01_0203_0405_0607_0809_0A0B_0C0D_0E0F, 0x0101_0101_0101_0101_0101_0101_0101_01FF);
        assert_eq!(run(0x4E20_8400, n, m, 0), 0x0002_0304_0506_0708_090A_0B0C_0D0E_0F0E); // add v0.16b
        assert_eq!(run(0x4E31_B800, n, 0, 0), 0x77); // addv b0, v0.16b
        assert_eq!(run(0x6E00_4000, n, m, 0), 0x0101_0101_0101_01FF_FF01_0203_0405_0607); // ext #8
        assert_eq!(run(0x0E21_2800, n, 0, 0), 0x0103_0507_090B_0D0F); // xtn v0.8b, v0.8h
        assert_eq!(run(0x4E21_2800, n, 0, 7), 0x0103_0507_090B_0D0F_0000_0000_0000_0007); // xtn2
    }

    #[test]
    fn constants_expand() {
        assert_eq!(expand_imm(0, 0b1110, 0x41), 0x4141_4141_4141_4141);
        assert_eq!(expand_imm(1, 0b1110, 0x81), 0xFF00_0000_0000_00FF);
        assert_eq!(float_imm(0x70, 64), 1f64.to_bits());
        assert_eq!(float_imm(0x70, 32), 1f32.to_bits() as u64);
    }
}
