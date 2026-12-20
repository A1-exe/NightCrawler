// Scalar floating point on the host's SSE unit.
//
// The host computes the same results as every guest, except where a result is
// no number or does not fit an integer. The low byte of `imm` then selects the
// rule of the guest. Rounding and the exception flags follow the host's MXCSR
// register, which holds the guest's settings while these functions run.

use std::arch::asm;

use crate::il::{mask, Code, Op};

// How a result without a numeric value looks
pub const NAN_HOST: u64 = 0;
// Always the positive quiet NaN, as RISC-V does
pub const NAN_CANONICAL: u64 = 1;
// The first signaling operand, or the first quiet one, as ARM does
pub const NAN_ARM: u64 = 2;
// The same for older MIPS processors, whose quiet NaNs have a clear top bit
pub const NAN_MIPS: u64 = 3;

// Sticky flags of MXCSR
pub const INVALID: u32 = 1;
pub const DENORMAL: u32 = 2;
pub const DIVIDE: u32 = 4;
pub const OVERFLOW: u32 = 8;
pub const UNDERFLOW: u32 = 16;
pub const INEXACT: u32 = 32;
pub const ALL_FLAGS: u32 = 0x3F;
// Position of the rounding mode: nearest, down, up, toward zero
pub const ROUND_SHIFT: u32 = 13;

// Run `f` with the guest's floating-point environment
pub fn with_env<T>(mxcsr: &mut u64, f: impl FnOnce() -> T) -> T {
    let (guest, host) = (*mxcsr as u32, crate::state::MXCSR_DEFAULT as u32);
    let mut after = 0u32;
    unsafe {
        asm!("ldmxcsr [{}]", in(reg) &guest, options(nostack));
        let result = f();
        asm!("stmxcsr [{}]", "ldmxcsr [{}]", in(reg) &mut after, in(reg) &host, options(nostack));
        *mxcsr = after as u64;
        result
    }
}

macro_rules! binary {
    ($name:ident, $single:literal, $double:literal) => {
        pub fn $name(w: u8, a: u64, b: u64) -> u64 {
            let (x, y) = (a, b);
            let out: u64;
            unsafe {
                if w == 32 {
                    asm!("movq {x}, {a}", "movq {y}, {b}", concat!($single, " {x}, {y}"), "movq {out}, {x}",
                        a = in(reg) x, b = in(reg) y, x = out(xmm_reg) _, y = out(xmm_reg) _, out = lateout(reg) out,
                        options(nostack, nomem));
                } else {
                    asm!("movq {x}, {a}", "movq {y}, {b}", concat!($double, " {x}, {y}"), "movq {out}, {x}",
                        a = in(reg) x, b = in(reg) y, x = out(xmm_reg) _, y = out(xmm_reg) _, out = lateout(reg) out,
                        options(nostack, nomem));
                }
            }
            out & mask(w)
        }
    };
}

binary!(add, "addss", "addsd");
binary!(sub, "subss", "subsd");
binary!(mul, "mulss", "mulsd");
binary!(div, "divss", "divsd");
binary!(min_host, "minss", "minsd");
binary!(max_host, "maxss", "maxsd");
binary!(cmp_eq, "cmpeqss", "cmpeqsd");
binary!(cmp_lt, "cmpltss", "cmpltsd");
binary!(cmp_le, "cmpless", "cmplesd");
binary!(cmp_unordered, "cmpunordss", "cmpunordsd");
binary!(sqrt2, "sqrtss {x}, {y} #", "sqrtsd {x}, {y} #");
binary!(packed_add, "addps", "addps");
binary!(packed_sub, "subps", "subps");
binary!(packed_mul, "mulps", "mulps");

pub fn sqrt(w: u8, a: u64) -> u64 { sqrt2(w, 0, a) }

// Two 32-bit divisions. The upper half of the register must not divide by zero.
pub fn packed_div(a: u64, b: u64) -> u64 {
    let out: u64;
    unsafe {
        asm!("movq {x}, {a}", "movq {y}, {b}", "movlhps {x}, {x}", "movlhps {y}, {y}", "divps {x}, {y}",
            "movq {out}, {x}", a = in(reg) a, b = in(reg) b, x = out(xmm_reg) _, y = out(xmm_reg) _,
            out = lateout(reg) out, options(nostack, nomem));
    }
    out
}

// Compute a * b + c with one rounding
pub fn fused(w: u8, a: u64, b: u64, c: u64) -> u64 {
    let out: u64;
    unsafe {
        if w == 32 {
            asm!("vmovq {x}, {a}", "vmovq {y}, {b}", "vmovq {z}, {c}", "vfmadd213ss {x}, {y}, {z}", "vmovq {out}, {x}",
                a = in(reg) a, b = in(reg) b, c = in(reg) c, x = out(xmm_reg) _, y = out(xmm_reg) _,
                z = out(xmm_reg) _, out = lateout(reg) out, options(nostack, nomem));
        } else {
            asm!("vmovq {x}, {a}", "vmovq {y}, {b}", "vmovq {z}, {c}", "vfmadd213sd {x}, {y}, {z}", "vmovq {out}, {x}",
                a = in(reg) a, b = in(reg) b, c = in(reg) c, x = out(xmm_reg) _, y = out(xmm_reg) _,
                z = out(xmm_reg) _, out = lateout(reg) out, options(nostack, nomem));
        }
    }
    out & mask(w)
}

// Raise the invalid flag
pub fn raise_invalid() {
    cmp_lt(64, f64::NAN.to_bits(), 0);
}

pub fn is_nan(w: u8, a: u64) -> bool {
    let infinity = if w == 32 { 0x7F80_0000 } else { 0x7FF0_0000_0000_0000 };
    a & mask(w - 1) > infinity
}

// Top bit of the fraction, which marks a quiet NaN on most processors
pub fn quiet_bit(w: u8) -> u64 {
    if w == 32 { 1 << 22 } else { 1 << 51 }
}

pub fn default_nan(w: u8, rule: u64) -> u64 {
    match (rule, w) {
        (NAN_HOST, 32) => 0xFFC0_0000,
        (NAN_HOST, _) => 0xFFF8_0000_0000_0000,
        (NAN_MIPS, 32) => 0x7FBF_FFFF,
        (NAN_MIPS, _) => 0x7FF7_FFFF_FFFF_FFFF,
        (_, 32) => 0x7FC0_0000,
        _ => 0x7FF8_0000_0000_0000,
    }
}

// Replace the NaN that the host computed. `imm` holds the rule in its low byte,
// then the width of the operands, the number of operands and the width of the
// result.
pub extern "C" fn fix_nan(imm: u64, a: u64, b: u64, c: u64, host: u64) -> u64 {
    let (rule, w, count, to) = (imm & 0xFF, (imm >> 8) as u8, (imm >> 16 & 0xFF) as usize, (imm >> 24) as u8);
    if rule == NAN_HOST { return host; }
    let default = default_nan(to, rule);
    let quiet = quiet_bit(w);
    // The product of infinity and zero is invalid even if the addend is no
    // number, which the host does not report
    let (infinity, rest) = (if w == 32 { 0x7F80_0000 } else { 0x7FF0_0000_0000_0000 }, mask(w - 1));
    let (x, y) = (a & rest, b & rest);
    if count == 3 && (x == infinity && y == 0 || x == 0 && y == infinity) {
        raise_invalid();
        if is_nan(w, c) && c & quiet != 0 && rule == NAN_ARM { return default; }
    }
    if rule == NAN_CANONICAL { return default; }
    // ARM looks at the addend of a fused multiplication first
    let operands = if count == 3 { [c, a, b] } else { [a, b, c] };
    let operands = &operands[..count];
    let signaling = |v: u64| is_nan(w, v) && (v & quiet == 0) != (rule == NAN_MIPS);
    let found = operands.iter().find(|&&v| signaling(v)).or_else(|| operands.iter().find(|&&v| is_nan(w, v)));
    match found {
        Some(&v) if rule == NAN_MIPS => if signaling(v) || w != to { default } else { v },
        Some(&v) if w == to => v | quiet,
        // A conversion keeps the sign and the top of the payload
        Some(&v) if to == 64 => (v >> 31) << 63 | 0x7FF0 << 48 | ((v | quiet) & mask(23)) << 29,
        Some(&v) => (v >> 63) << 31 | 0x7F80 << 16 | ((v | quiet) & mask(52)) >> 29,
        None => default,
    }
}

// The word that `fix_nan` expects for an operation
pub fn nan_rule(op: &Op) -> u64 {
    let count = match op.code {
        Code::FSqrt | Code::FConvert => 1,
        Code::FMa => 3,
        _ => 2,
    };
    let to = if op.code == Code::FConvert { 96 - op.w } else { op.w };
    op.imm & 0xFF | (op.w as u64) << 8 | count << 16 | (to as u64) << 24
}

// Conversion to an integer. `imm` holds the width of the integer in its low
// byte, then the rule for values out of range, then 1 to round by the current
// mode instead of toward zero.
pub const INT_HOST: u64 = 0;
// The nearest integer, and the largest one for NaN
pub const INT_RISCV: u64 = 1 << 8;
// The nearest integer, and zero for NaN
pub const INT_ARM: u64 = 2 << 8;
// Always the largest integer
pub const INT_MIPS: u64 = 3 << 8;
pub const INT_ROUND: u64 = 1 << 16;

// Replace the result of a conversion that came out as the smallest integer,
// which the host uses for everything out of range. `imm` is that of the
// operation, with the width of the number in bits 24 and up.
pub extern "C" fn fix_int(imm: u64, a: u64) -> u64 {
    let (to, from) = (imm as u8, (imm >> 24) as u8);
    let (lowest, highest) = (1 << (to - 1), mask(to - 1));
    let negative = a >> (from - 1) & 1 != 0;
    // The smallest integer itself is a valid result
    let bound = match (from, to) {
        (32, 32) => 0xCF00_0000,
        (32, _) => 0xDF00_0000,
        (_, 32) => 0xC1E0_0000_0000_0000,
        _ => 0xC3E0_0000_0000_0000u64,
    };
    match imm & 0xFF00 {
        INT_HOST => lowest,
        _ if a == bound => lowest,
        // The fraction below the smallest 32-bit integer rounds away
        _ if (from, to) == (64, 32) && negative && a > bound && a < 0xC1E0_0000_0020_0000 => lowest,
        INT_MIPS => highest,
        rule if is_nan(from, a) => if rule == INT_RISCV { highest } else { 0 },
        _ => if negative { lowest } else { highest },
    }
}

pub fn to_int(imm: u64, w: u8, a: u64) -> u64 {
    let out: u64;
    macro_rules! convert {
        ($ins:literal) => {
            asm!("movq {x}, {a}", $ins, a = in(reg) a, x = out(xmm_reg) _, out = lateout(reg) out, options(nostack, nomem))
        };
    }
    let to = imm as u8;
    unsafe {
        match (w, to, imm & INT_ROUND != 0) {
            (32, 32, false) => convert!("cvttss2si {out:e}, {x}"),
            (32, _, false) => convert!("cvttss2si {out}, {x}"),
            (_, 32, false) => convert!("cvttsd2si {out:e}, {x}"),
            (_, _, false) => convert!("cvttsd2si {out}, {x}"),
            (32, 32, _) => convert!("cvtss2si {out:e}, {x}"),
            (32, _, _) => convert!("cvtss2si {out}, {x}"),
            (_, 32, _) => convert!("cvtsd2si {out:e}, {x}"),
            (_, _, _) => convert!("cvtsd2si {out}, {x}"),
        }
    }
    if out == 1 << (to - 1) { fix_int(imm | (w as u64) << 24, a) } else { out }
}

pub fn from_int(w: u8, to: u8, a: u64) -> u64 {
    let out: u64;
    macro_rules! convert {
        ($ins:literal) => {
            asm!("pxor {x}, {x}", $ins, "movq {out}, {x}", a = in(reg) a, x = out(xmm_reg) _, out = lateout(reg) out,
                options(nostack, nomem))
        };
    }
    unsafe {
        match (w, to) {
            (32, 32) => convert!("cvtsi2ss {x}, {a:e}"),
            (32, _) => convert!("cvtsi2sd {x}, {a:e}"),
            (_, 32) => convert!("cvtsi2ss {x}, {a}"),
            (_, _) => convert!("cvtsi2sd {x}, {a}"),
        }
    }
    out
}

fn convert(w: u8, a: u64) -> u64 {
    let out: u64;
    unsafe {
        if w == 32 {
            asm!("movq {x}, {a}", "cvtss2sd {x}, {x}", "movq {out}, {x}", a = in(reg) a, x = out(xmm_reg) _,
                out = lateout(reg) out, options(nostack, nomem));
        } else {
            asm!("movq {x}, {a}", "cvtsd2ss {x}, {x}", "movd {out:e}, {x}", a = in(reg) a, x = out(xmm_reg) _,
                out = lateout(reg) out, options(nostack, nomem));
        }
    }
    out
}

// Apply the rule for NaN to both numbers of a packed result
fn pair(op: &Op, a: u64, b: u64, val: u64) -> u64 {
    if op.imm & 0xFF == NAN_HOST { return val; }
    [0, 32].into_iter().fold(0, |acc, at| {
        let part = |v: u64| v >> at & mask(32);
        let val = part(val);
        acc | (if is_nan(32, val) { fix_nan(nan_rule(op), part(a), part(b), 0, val) } else { val }) << at
    })
}

// Compute any floating-point operation. The caller has set up MXCSR.
pub fn eval(op: &Op, a: u64, b: u64, c: u64) -> u64 {
    let w = op.w;
    let fixed = |val: u64, to: u8| if is_nan(to, val) { fix_nan(nan_rule(op), a, b, c, val) } else { val };
    match op.code {
        Code::FAdd => fixed(add(w, a, b), w),
        Code::FSub => fixed(sub(w, a, b), w),
        Code::FMul => fixed(mul(w, a, b), w),
        Code::FDiv => fixed(div(w, a, b), w),
        Code::FSqrt => fixed(sqrt(w, a), w),
        Code::FMa => fixed(fused(w, a, b, c), w),
        Code::FConvert => fixed(convert(w, a), 96 - w),
        Code::FEq => {
            if op.imm & 1 != 0 { cmp_lt(w, a, b); }
            (cmp_eq(w, a, b) != 0) as u64
        }
        Code::FLt | Code::FLe => {
            if op.imm & 1 == 0 && (is_nan(w, a) || is_nan(w, b)) {
                cmp_eq(w, a, b);
                return 0;
            }
            (if op.code == Code::FLt { cmp_lt(w, a, b) } else { cmp_le(w, a, b) } != 0) as u64
        }
        Code::FUnordered => {
            if op.imm & 1 != 0 { cmp_lt(w, a, b); }
            (cmp_unordered(w, a, b) != 0) as u64
        }
        Code::FFromInt => from_int(w, op.imm as u8, a),
        Code::FToInt => to_int(op.imm, w, a),
        Code::PFAdd => pair(op, a, b, packed_add(64, a, b)),
        Code::PFSub => pair(op, a, b, packed_sub(64, a, b)),
        Code::PFMul => pair(op, a, b, packed_mul(64, a, b)),
        Code::PFDiv => pair(op, a, b, packed_div(a, b)),
        Code::Call => {
            // SAFETY: front ends only ever store a `Function` here
            let function: crate::il::Function = unsafe { std::mem::transmute(op.imm as usize) };
            function(a, b, c)
        }
        _ => unreachable!("{:?} is no floating-point operation", op.code),
    }
}
