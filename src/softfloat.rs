// IEEE 754 arithmetic for half, bfloat16, single, double and quad precision.
//
// The host FPU cannot stand in for the guest FPU: Rust offers no access to the
// rounding mode or the exception flags, and RISC-V guests can read both. This
// module computes each result with integers instead. Every operation produces an
// exact (or sticky) intermediate value, and `round_pack` rounds it once.
//
// Values travel as raw bits in a u64, or in a u128 for quad precision. The
// `Bits` trait ties each of them to a `Wide` integer that can hold a product of
// two significands.

// Exception flags, in fflags bit order
pub const NX: u8 = 1 << 0; // Inexact
pub const UF: u8 = 1 << 1; // Underflow
pub const OF: u8 = 1 << 2; // Overflow
pub const DZ: u8 = 1 << 3; // Divide by zero
pub const NV: u8 = 1 << 4; // Invalid operation

// Double-width integer for intermediate results
pub trait Wide: Copy + PartialOrd {
    const BITS: u32;
    fn new(val: u128) -> Self;
    // Product of two significands
    fn product(a: u128, b: u128) -> Self;
    // The low 128 bits
    fn low(self) -> u128;
    fn leading_zeros(self) -> u32;
    fn shl(self, shift: u32) -> Self;
    fn shr(self, shift: u32) -> Self;
    fn add(self, other: Self) -> Self;
    fn sub(self, other: Self) -> Self;
    // Quotient, and whether the division left a remainder
    fn div(self, divisor: u128) -> (Self, bool);
    // Integer square root, and whether it is inexact
    fn sqrt(self) -> (Self, bool);

    fn is_zero(self) -> bool { self.leading_zeros() == Self::BITS }
    fn bit(self, i: u32) -> bool { i < Self::BITS && self.shr(i).low() & 1 != 0 }
    // Whether any of the low `count` bits is set
    fn any_below(self, count: u32) -> bool {
        count > 0 && !self.shl(Self::BITS - count.min(Self::BITS)).is_zero()
    }
}

impl Wide for u128 {
    const BITS: u32 = 128;
    #[inline(always)]
    fn new(val: u128) -> Self { val }
    #[inline(always)]
    fn product(a: u128, b: u128) -> Self { a * b }
    #[inline(always)]
    fn low(self) -> u128 { self }
    #[inline(always)]
    fn leading_zeros(self) -> u32 { self.leading_zeros() }
    #[inline(always)]
    fn shl(self, shift: u32) -> Self { self << shift }
    #[inline(always)]
    fn shr(self, shift: u32) -> Self { self >> shift }
    #[inline(always)]
    fn add(self, other: Self) -> Self { self + other }
    #[inline(always)]
    fn sub(self, other: Self) -> Self { self - other }
    fn div(self, divisor: u128) -> (Self, bool) { (self / divisor, self % divisor != 0) }
    fn sqrt(self) -> (Self, bool) {
        let root = self.isqrt();
        (root, root * root != self)
    }
}

// Field order makes the derived comparison numeric
#[derive(Clone, Copy, Debug, PartialEq, PartialOrd)]
pub struct U256 {
    hi: u128,
    lo: u128,
}

impl Wide for U256 {
    const BITS: u32 = 256;
    fn new(val: u128) -> Self { Self { hi: 0, lo: val } }
    fn product(a: u128, b: u128) -> Self {
        let mask = u64::MAX as u128;
        let (a1, a0, b1, b0) = (a >> 64, a & mask, b >> 64, b & mask);
        let cross = a1 * b0 + (a0 * b0 >> 64); // Cannot overflow
        let middle = a0 * b1 + (cross & mask);
        Self { hi: a1 * b1 + (cross >> 64) + (middle >> 64), lo: middle << 64 | (a0 * b0 & mask) }
    }
    fn low(self) -> u128 { self.lo }
    fn leading_zeros(self) -> u32 {
        if self.hi != 0 { self.hi.leading_zeros() } else { 128 + self.lo.leading_zeros() }
    }
    fn shl(self, shift: u32) -> Self {
        match shift {
            0 => self,
            1..128 => Self { hi: self.hi << shift | self.lo >> (128 - shift), lo: self.lo << shift },
            _ => Self { hi: self.lo << (shift - 128), lo: 0 },
        }
    }
    fn shr(self, shift: u32) -> Self {
        match shift {
            0 => self,
            1..128 => Self { hi: self.hi >> shift, lo: self.lo >> shift | self.hi << (128 - shift) },
            _ => Self { hi: 0, lo: self.hi >> (shift - 128) },
        }
    }
    fn add(self, other: Self) -> Self {
        let (lo, carry) = self.lo.overflowing_add(other.lo);
        Self { hi: self.hi + other.hi + carry as u128, lo }
    }
    fn sub(self, other: Self) -> Self {
        let (lo, borrow) = self.lo.overflowing_sub(other.lo);
        Self { hi: self.hi - other.hi - borrow as u128, lo }
    }
    fn div(self, divisor: u128) -> (Self, bool) {
        // Long division. The divisor has at most 113 bits, so the remainder
        // never overflows.
        let (mut quotient, mut rem) = (Self::new(0), 0u128);
        for i in (0..Self::BITS - self.leading_zeros()).rev() {
            rem = rem << 1 | self.bit(i) as u128;
            quotient = quotient.shl(1);
            if rem >= divisor {
                rem -= divisor;
                quotient.lo |= 1;
            }
        }
        (quotient, rem != 0)
    }
    fn sqrt(self) -> (Self, bool) {
        // The root has at most 128 bits. Try each bit from the top.
        let mut root = 0u128;
        for i in (0..128).rev() {
            let next = root | 1 << i;
            if Self::product(next, next) <= self { root = next; }
        }
        (Self::new(root), Self::product(root, root) != self)
    }
}

// Raw bits of a floating-point value
pub trait Bits: Copy {
    type Wide: Wide;
    fn wide(self) -> u128;
    fn narrow(val: u128) -> Self;
}

impl Bits for u64 {
    type Wide = u128;
    #[inline(always)]
    fn wide(self) -> u128 { self as u128 }
    #[inline(always)]
    fn narrow(val: u128) -> Self { val as u64 }
}

impl Bits for u128 {
    type Wide = U256;
    fn wide(self) -> u128 { self }
    fn narrow(val: u128) -> Self { val }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Round {
    NearestEven,
    ToZero,
    Down,
    Up,
    NearestMaxMag,
    // Only vfncvt.rod.f.f.w uses this mode
    ToOdd,
}

impl Round {
    // Decode an frm value. 5, 6 and 7 are reserved.
    pub fn from_frm(frm: u8) -> Option<Self> {
        Some(match frm {
            0 => Round::NearestEven,
            1 => Round::ToZero,
            2 => Round::Down,
            3 => Round::Up,
            4 => Round::NearestMaxMag,
            _ => return None,
        })
    }
}

// Rounding mode plus the flags that operations accumulate
#[derive(Clone, Copy, Debug)]
pub struct Env {
    pub rm: Round,
    pub flags: u8,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Format {
    exp_bits: u32,
    man_bits: u32,
}

pub const H: Format = Format { exp_bits: 5,  man_bits: 10 };
pub const B: Format = Format { exp_bits: 8,  man_bits: 7 }; // bfloat16
pub const S: Format = Format { exp_bits: 8,  man_bits: 23 };
pub const D: Format = Format { exp_bits: 11, man_bits: 52 };
pub const Q: Format = Format { exp_bits: 15, man_bits: 112 };

impl Format {
    pub const fn width(self) -> u32 { 1 + self.exp_bits + self.man_bits }
    const fn bias(self) -> i32 { (1 << (self.exp_bits - 1)) - 1 }
    const fn max_biased(self) -> u128 { (1 << self.exp_bits) - 1 }
    const fn man_mask(self) -> u128 { (1 << self.man_bits) - 1 }
    const fn sign_mask(self) -> u128 { 1 << (self.width() - 1) }

    const fn zero_bits(self, sign: bool) -> u128 { if sign { self.sign_mask() } else { 0 } }
    const fn inf_bits(self, sign: bool) -> u128 { self.zero_bits(sign) | (self.max_biased() << self.man_bits) }
    const fn nan_bits(self) -> u128 { self.inf_bits(false) | (1 << (self.man_bits - 1)) }

    pub fn sign_bit<T: Bits>(self) -> T { T::narrow(self.sign_mask()) }
    pub fn zero<T: Bits>(self, sign: bool) -> T { T::narrow(self.zero_bits(sign)) }
    pub fn inf<T: Bits>(self, sign: bool) -> T { T::narrow(self.inf_bits(sign)) }
    pub fn max_finite<T: Bits>(self, sign: bool) -> T { T::narrow(self.inf_bits(sign) - 1) }
    pub fn nan<T: Bits>(self) -> T { T::narrow(self.nan_bits()) }

    pub fn sign<T: Bits>(self, a: T) -> bool { a.wide() & self.sign_mask() != 0 }
    fn magnitude<T: Bits>(self, a: T) -> u128 { a.wide() & (self.sign_mask() - 1) }
    fn negate<T: Bits>(self, a: T) -> T { T::narrow(a.wide() ^ self.sign_mask()) }
    pub fn is_inf<T: Bits>(self, a: T) -> bool { self.magnitude(a) == self.inf_bits(false) }
    pub fn is_nan<T: Bits>(self, a: T) -> bool { self.magnitude(a) > self.inf_bits(false) }
    pub fn is_zero<T: Bits>(self, a: T) -> bool { self.magnitude(a) == 0 }
    pub fn is_snan<T: Bits>(self, a: T) -> bool {
        self.is_nan(a) && a.wide() & (1 << (self.man_bits - 1)) == 0
    }
}

// A finite nonzero value equal to sig * 2^exp. The top bit of `sig` always sits
// at position `man_bits`, even for subnormals.
#[derive(Clone, Copy)]
struct Num {
    sign: bool,
    exp: i32,
    sig: u128,
}

fn unpack<T: Bits>(f: Format, a: T) -> Num {
    let a = a.wide();
    let biased = (a >> f.man_bits) & f.max_biased();
    let man = a & f.man_mask();
    let sign = f.sign(a);
    if biased == 0 {
        let shift = man.leading_zeros() - (127 - f.man_bits);
        Num { sign, sig: man << shift, exp: 1 - f.bias() - f.man_bits as i32 - shift as i32 }
    } else {
        Num { sign, sig: man | (1 << f.man_bits), exp: biased as i32 - f.bias() - f.man_bits as i32 }
    }
}

// Shift right by `shift` and round. Returns the result and whether it is inexact.
fn shift_round<W: Wide>(sig: W, shift: u32, sign: bool, rm: Round) -> (W, bool) {
    if shift == 0 || sig.is_zero() {
        return (sig, false);
    }
    let kept = if shift >= W::BITS { W::new(0) } else { sig.shr(shift) };
    let (guard, sticky) = if shift > W::BITS {
        (false, true)
    } else {
        (sig.bit(shift - 1), sig.any_below(shift - 1))
    };
    let odd = kept.low() & 1 != 0;
    let inexact = guard || sticky;
    let up = match rm {
        Round::NearestEven => guard && (sticky || odd),
        Round::NearestMaxMag => guard,
        Round::ToZero => false,
        Round::Down => sign && inexact,
        Round::Up => !sign && inexact,
        Round::ToOdd => inexact && !odd,
    };
    (if up { kept.add(W::new(1)) } else { kept }, inexact)
}

// Round sig * 2^exp to the format. `sig` must either be exact, or hold a sticky
// low bit at least two places below the format's precision.
fn round_pack<T: Bits>(f: Format, sign: bool, exp: i32, sig: T::Wide, env: &mut Env) -> T {
    if sig.is_zero() {
        return f.zero(sign);
    }
    let man = f.man_bits as i32;
    let emin = 1 - f.bias();
    let lead = exp + T::Wide::BITS as i32 - 1 - sig.leading_zeros() as i32; // Exponent of the top bit

    let round_at = |quantum: i32| {
        let shift = quantum - exp;
        if shift <= 0 {
            (sig.shl(shift.unsigned_abs()), false)
        } else {
            shift_round(sig, shift as u32, sign, env.rm)
        }
    };
    let (m, inexact) = round_at(lead.max(emin) - man);
    let m = m.low();

    // Saturate the exponent, because quad results scale far beyond narrow formats
    let biased = ((lead.max(emin) + f.bias()) as u128).min(f.max_biased());
    // The addition carries into the exponent when rounding overflows the
    // mantissa, and turns the largest subnormal into the smallest normal
    let hidden = 1u128 << f.man_bits;
    let bits = if m < hidden { m } else { (biased << f.man_bits) + (m - hidden) };

    if bits >= f.inf_bits(false) {
        env.flags |= OF | NX;
        let to_inf = match env.rm {
            Round::NearestEven | Round::NearestMaxMag => true,
            Round::ToZero | Round::ToOdd => false,
            Round::Down => sign,
            Round::Up => !sign,
        };
        return if to_inf { f.inf(sign) } else { f.max_finite(sign) };
    }
    if inexact {
        env.flags |= NX;
        // RISC-V detects tininess after rounding, with an unbounded exponent
        if lead < emin && !(lead == emin - 1 && round_at(lead - man).0.low() == 1 << (man + 1)) {
            env.flags |= UF;
        }
    }
    T::narrow(f.zero_bits(sign) | bits)
}

// Handle NaN operands. Returns the canonical NaN if any operand is a NaN.
fn check_nan<T: Bits>(f: Format, ops: &[T], env: &mut Env) -> Option<T> {
    if ops.iter().any(|&a| f.is_snan(a)) {
        env.flags |= NV;
    }
    ops.iter().any(|&a| f.is_nan(a)).then(|| f.nan())
}

fn invalid<T: Bits>(f: Format, env: &mut Env) -> T {
    env.flags |= NV;
    f.nan()
}

// Add two values given as (sign, exp, sig) with nonzero sig
fn add_wide<T: Bits>(f: Format, a: (bool, i32, T::Wide), b: (bool, i32, T::Wide), env: &mut Env) -> T {
    // Put the top bit of both values two places below the top, leaving room for
    // a carry
    let norm = |(s, e, m): (bool, i32, T::Wide)| {
        let shift = m.leading_zeros() - 2;
        (s, e - shift as i32, m.shl(shift))
    };
    let (a, b) = (norm(a), norm(b));
    let (big, small) = if (a.1, a.2) >= (b.1, b.2) { (a, b) } else { (b, a) };
    let diff = (big.1 - small.1) as u32;
    // The operands leave at least 20 spare low bits. A shift of one therefore
    // loses nothing, and a longer shift leaves the sticky bit far below the
    // rounding position even after cancellation.
    let low = if diff >= T::Wide::BITS {
        T::Wide::new(1)
    } else {
        let shifted = small.2.shr(diff);
        // The low bit is clear unless the shift moved something into it
        if small.2.any_below(diff) && shifted.low() & 1 == 0 { shifted.add(T::Wide::new(1)) } else { shifted }
    };
    if big.0 == small.0 {
        round_pack(f, big.0, big.1, big.2.add(low), env)
    } else if big.2 == low {
        f.zero(env.rm == Round::Down)
    } else {
        round_pack(f, big.0, big.1, big.2.sub(low), env)
    }
}

pub fn add<T: Bits>(f: Format, a: T, b: T, env: &mut Env) -> T {
    if let Some(nan) = check_nan(f, &[a, b], env) { return nan; }
    let (sa, sb) = (f.sign(a), f.sign(b));
    if f.is_inf(a) {
        return if f.is_inf(b) && sa != sb { invalid(f, env) } else { a };
    }
    if f.is_inf(b) { return b; }
    match (f.is_zero(a), f.is_zero(b)) {
        (true, true) => return f.zero(if sa == sb { sa } else { env.rm == Round::Down }),
        (true, false) => return b,
        (false, true) => return a,
        _ => {}
    }
    let (a, b) = (unpack(f, a), unpack(f, b));
    add_wide(f, (a.sign, a.exp, Wide::new(a.sig)), (b.sign, b.exp, Wide::new(b.sig)), env)
}

pub fn sub<T: Bits>(f: Format, a: T, b: T, env: &mut Env) -> T {
    // Flipping the sign leaves a NaN's payload, and so its flags, unchanged
    add(f, a, f.negate(b), env)
}

pub fn mul<T: Bits>(f: Format, a: T, b: T, env: &mut Env) -> T {
    if let Some(nan) = check_nan(f, &[a, b], env) { return nan; }
    let sign = f.sign(a) != f.sign(b);
    if f.is_inf(a) || f.is_inf(b) {
        return if f.is_zero(a) || f.is_zero(b) { invalid(f, env) } else { f.inf(sign) };
    }
    if f.is_zero(a) || f.is_zero(b) { return f.zero(sign); }
    let (a, b) = (unpack(f, a), unpack(f, b));
    round_pack(f, sign, a.exp + b.exp, Wide::product(a.sig, b.sig), env)
}

// Fused a * b + c
pub fn fma<T: Bits>(f: Format, a: T, b: T, c: T, env: &mut Env) -> T {
    // inf * 0 raises NV even when c is a quiet NaN
    if (f.is_inf(a) && f.is_zero(b)) || (f.is_zero(a) && f.is_inf(b)) {
        return invalid(f, env);
    }
    if let Some(nan) = check_nan(f, &[a, b, c], env) { return nan; }
    let sign = f.sign(a) != f.sign(b);
    if f.is_inf(a) || f.is_inf(b) {
        return if f.is_inf(c) && f.sign(c) != sign { invalid(f, env) } else { f.inf(sign) };
    }
    if f.is_inf(c) { return c; }
    if f.is_zero(a) || f.is_zero(b) {
        return if f.is_zero(c) {
            f.zero(if f.sign(c) == sign { sign } else { env.rm == Round::Down })
        } else {
            c
        };
    }
    let (a, b) = (unpack(f, a), unpack(f, b));
    let (exp, sig) = (a.exp + b.exp, T::Wide::product(a.sig, b.sig));
    if f.is_zero(c) { return round_pack(f, sign, exp, sig, env); }
    let c = unpack(f, c);
    add_wide(f, (sign, exp, sig), (c.sign, c.exp, Wide::new(c.sig)), env)
}

pub fn div<T: Bits>(f: Format, a: T, b: T, env: &mut Env) -> T {
    if let Some(nan) = check_nan(f, &[a, b], env) { return nan; }
    let sign = f.sign(a) != f.sign(b);
    match (f.is_inf(a), f.is_inf(b)) {
        (true, true) => return invalid(f, env),
        (true, false) => return f.inf(sign),
        (false, true) => return f.zero(sign),
        _ => {}
    }
    match (f.is_zero(a), f.is_zero(b)) {
        (true, true) => return invalid(f, env),
        (true, false) => return f.zero(sign),
        (false, true) => {
            env.flags |= DZ;
            return f.inf(sign);
        }
        _ => {}
    }
    let (a, b) = (unpack(f, a), unpack(f, b));
    // Leave at least 16 quotient bits below the format's precision
    let shift = f.man_bits + 18;
    let (quotient, inexact) = T::Wide::new(a.sig).shl(shift).div(b.sig);
    let sig = quotient.shl(1).add(Wide::new(inexact as u128));
    round_pack(f, sign, a.exp - b.exp - shift as i32 - 1, sig, env)
}

pub fn sqrt<T: Bits>(f: Format, a: T, env: &mut Env) -> T {
    if let Some(nan) = check_nan(f, &[a], env) { return nan; }
    if f.is_zero(a) { return a; }
    if f.sign(a) { return invalid(f, env); }
    if f.is_inf(a) { return a; }
    let a = unpack(f, a);
    // Scale by a shift that makes the exponent even
    let spare = (T::Wide::BITS - f.man_bits - 3) as i32 & !1;
    let shift = spare + (a.exp & 1);
    let (root, inexact) = T::Wide::new(a.sig).shl(shift as u32).sqrt();
    let sig = root.shl(1).add(Wide::new(inexact as u128));
    round_pack(f, false, (a.exp - shift) / 2 - 1, sig, env)
}

// Comparisons. `signaling` selects whether a quiet NaN raises NV.
fn unordered<T: Bits>(f: Format, a: T, b: T, signaling: bool, env: &mut Env) -> bool {
    let nan = f.is_nan(a) || f.is_nan(b);
    if nan && (signaling || f.is_snan(a) || f.is_snan(b)) {
        env.flags |= NV;
    }
    nan
}

// Map a non-NaN value to an integer that sorts in the same order
fn order_key<T: Bits>(f: Format, a: T) -> i128 {
    let mag = f.magnitude(a) as i128;
    if f.sign(a) { -mag } else { mag }
}

pub fn eq<T: Bits>(f: Format, a: T, b: T, env: &mut Env) -> bool {
    !unordered(f, a, b, false, env) && order_key(f, a) == order_key(f, b)
}

pub fn lt<T: Bits>(f: Format, a: T, b: T, signaling: bool, env: &mut Env) -> bool {
    !unordered(f, a, b, signaling, env) && order_key(f, a) < order_key(f, b)
}

pub fn le<T: Bits>(f: Format, a: T, b: T, signaling: bool, env: &mut Env) -> bool {
    !unordered(f, a, b, signaling, env) && order_key(f, a) <= order_key(f, b)
}

// fmin/fmax return the other operand when one is a NaN. fminm/fmaxm
// (`propagate`) return the canonical NaN instead. -0.0 sorts below +0.0.
pub fn min_max<T: Bits>(f: Format, a: T, b: T, max: bool, propagate: bool, env: &mut Env) -> T {
    if unordered(f, a, b, false, env) {
        return match (f.is_nan(a), f.is_nan(b)) {
            _ if propagate => f.nan(),
            (true, true) => f.nan(),
            (true, false) => b,
            _ => a,
        };
    }
    let a_less = (order_key(f, a), !f.sign(a)) < (order_key(f, b), !f.sign(b));
    if a_less != max { a } else { b }
}

pub fn classify<T: Bits>(f: Format, a: T) -> u64 {
    let sign = f.sign(a);
    let subnormal = f.magnitude(a) <= f.man_mask();
    1 << if f.is_nan(a) {
        if f.is_snan(a) { 8 } else { 9 }
    } else if f.is_inf(a) {
        if sign { 0 } else { 7 }
    } else if f.is_zero(a) {
        if sign { 3 } else { 4 }
    } else if subnormal {
        if sign { 2 } else { 5 }
    } else if sign { 1 } else { 6 }
}

// Convert between formats
pub fn convert<T: Bits, U: Bits>(from: Format, to: Format, a: T, env: &mut Env) -> U {
    if check_nan(from, &[a], env).is_some() { return to.nan(); }
    if from.is_inf(a) { return to.inf(from.sign(a)); }
    if from.is_zero(a) { return to.zero(from.sign(a)); }
    let a = unpack(from, a);
    round_pack(to, a.sign, a.exp, Wide::new(a.sig), env)
}

// Convert an integer, given as sign and magnitude
pub fn from_int<T: Bits>(f: Format, sign: bool, mag: u64, env: &mut Env) -> T {
    round_pack(f, sign, 0, Wide::new(mag as u128), env)
}

// Round to an integer magnitude. Values beyond 2^64 saturate.
fn to_integral(a: Num, rm: Round) -> (u128, bool) {
    if a.exp >= 64 {
        (u128::MAX, false)
    } else if a.exp >= 0 {
        // Quad significands may lose their top bits here, but any of those
        // exceeds 64 bits as well
        (if a.sig.leading_zeros() > a.exp as u32 { a.sig << a.exp } else { u128::MAX }, false)
    } else {
        shift_round(a.sig, a.exp.unsigned_abs(), a.sign, rm)
    }
}

// Convert to an integer of `width` bits. Out-of-range values saturate and raise
// NV. The result carries the sign into bit 63 for signed conversions.
pub fn to_int<T: Bits>(f: Format, a: T, width: u32, signed: bool, env: &mut Env) -> u64 {
    let max = if signed { (1u64 << (width - 1)) - 1 } else { u64::MAX >> (64 - width) };
    let min = if signed { !max } else { 0 };
    let saturate = |neg: bool, env: &mut Env| {
        env.flags |= NV;
        if neg { min } else { max }
    };
    if f.is_nan(a) { return saturate(false, env); }
    if f.is_inf(a) { return saturate(f.sign(a), env); }
    if f.is_zero(a) { return 0; }
    let a = unpack(f, a);
    let (mag, inexact) = to_integral(a, env.rm);
    let limit = match (signed, a.sign) {
        (true, true) => max as u128 + 1,
        (false, true) => 0,
        _ => max as u128,
    };
    if mag > limit { return saturate(a.sign, env); }
    if inexact { env.flags |= NX; }
    let mag = mag as u64;
    if a.sign { mag.wrapping_neg() } else { mag }
}

// fcvtmod.w.d: truncate modulo 2^32 instead of saturating
pub fn to_int32_modular(a: u64, env: &mut Env) -> u64 {
    if D.is_nan(a) || D.is_inf(a) {
        env.flags |= NV;
        return 0;
    }
    if D.is_zero(a) { return 0; }
    let n = unpack(D, a);
    let (mag, inexact) = if n.exp >= 0 {
        // Shifts of 32 or more leave only zeros in the low word
        (if n.exp < 32 { n.sig << n.exp } else { 1 << 64 }, false)
    } else {
        shift_round(n.sig, n.exp.unsigned_abs(), n.sign, Round::ToZero)
    };
    if mag > i32::MAX as u128 + n.sign as u128 {
        env.flags |= NV;
    } else if inexact {
        env.flags |= NX;
    }
    let low = mag as u32;
    (if n.sign { low.wrapping_neg() } else { low }) as i32 as u64
}

// Multiply by a power of two. Callers stay inside the normal range.
pub fn scale<T: Bits>(f: Format, a: T, by: i32) -> T {
    if f.is_zero(a) || f.is_inf(a) || f.is_nan(a) { return a; }
    let n = unpack(f, a);
    round_pack(f, n.sign, n.exp + by, Wide::new(n.sig), &mut Env { rm: Round::ToOdd, flags: 0 })
}

// Round to an integral value in the same format. `exact` reports NX.
pub fn round_to_integral<T: Bits>(f: Format, a: T, exact: bool, env: &mut Env) -> T {
    if let Some(nan) = check_nan(f, &[a], env) { return nan; }
    if f.is_inf(a) || f.is_zero(a) { return a; }
    let n = unpack(f, a);
    if n.exp >= 0 { return a; }
    let (mag, inexact) = to_integral(n, env.rm);
    if inexact && exact { env.flags |= NX; }
    round_pack(f, n.sign, 0, Wide::new(mag), env)
}

// Seven-bit reciprocal estimate (vfrec7.v)
pub fn recip7(f: Format, a: u64, env: &mut Env) -> u64 {
    if let Some(nan) = check_nan(f, &[a], env) { return nan; }
    let sign = f.sign(a);
    if f.is_inf(a) { return f.zero(sign); }
    if f.is_zero(a) {
        env.flags |= DZ;
        return f.inf(sign);
    }
    let n = unpack(f, a);
    let exp = n.exp + f.man_bits as i32 + f.bias(); // Biased, below 1 for subnormals
    if exp < -1 {
        env.flags |= NX | OF;
        let to_max = match env.rm {
            Round::ToZero => true,
            Round::Down => !sign,
            Round::Up => sign,
            _ => false,
        };
        return if to_max { f.max_finite(sign) } else { f.inf(sign) };
    }
    let index = ((n.sig & f.man_mask()) >> (f.man_bits - 7)) as u64;
    // Reciprocal of the midpoint of the input interval, to seven bits
    let est = ((1u64 << 17) / (2 * index + 257) + 1) / 2 - 128;
    let man = est << (f.man_bits - 7);
    let out = 2 * f.bias() - 1 - exp;
    f.zero::<u64>(sign) | match out {
        // A subnormal result needs its hidden bit made explicit
        0 => (man | (1 << f.man_bits)) >> 1,
        -1 => (man | (1 << f.man_bits)) >> 2,
        _ => ((out as u64) << f.man_bits) | man,
    }
}

// Seven-bit reciprocal square root estimate (vfrsqrt7.v)
pub fn rsqrt7(f: Format, a: u64, env: &mut Env) -> u64 {
    if let Some(nan) = check_nan(f, &[a], env) { return nan; }
    let sign = f.sign(a);
    if f.is_zero(a) {
        env.flags |= DZ;
        return f.inf(sign);
    }
    if sign { return invalid(f, env); }
    if f.is_inf(a) { return 0; }
    let n = unpack(f, a);
    let exp = n.exp + f.man_bits as i32 + f.bias();
    // The index holds the low exponent bit and the top six mantissa bits
    let odd = exp & 1;
    let top = (n.sig & f.man_mask()) >> (f.man_bits - 6);
    // Midpoint of the input interval: in [1, 2) when `odd`, else in [2, 4)
    let mid = (2 * top + 129) << (1 - odd);
    // est = 2^8 / sqrt(mid / 2^7), computed with 12 extra bits and rounded
    let est = ((((1u128 << 47) / mid).isqrt() + (1 << 11)) >> 12).min(255) as u64 - 128;
    let out = (3 * f.bias() - 1 - exp).div_euclid(2) as u64;
    (out << f.man_bits) | (est << (f.man_bits - 7))
}

// Constant table for fli.h/s/d (Zfa)
pub fn load_immediate<T: Bits>(f: Format, index: usize) -> T {
    const VALUES: [f64; 30] = [
        -1.0, 0.0, 1.0 / 65536.0, 1.0 / 32768.0, 1.0 / 256.0, 1.0 / 128.0, 0.0625, 0.125,
        0.25, 0.3125, 0.375, 0.4375, 0.5, 0.625, 0.75, 0.875,
        1.0, 1.25, 1.5, 1.75, 2.0, 2.5, 3.0, 4.0,
        8.0, 16.0, 128.0, 256.0, 32768.0, 65536.0,
    ];
    match index {
        1 => T::narrow(1 << f.man_bits), // Smallest normal value
        30 => f.inf(false),
        31 => f.nan(),
        _ => convert(D, f, VALUES[index].to_bits(), &mut Env { rm: Round::NearestEven, flags: 0 }),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use nightcrawler::Rng;

    // Build values that favour the interesting exponents
    fn sample(rng: &mut Rng) -> u64 {
        let r = rng.rng() as u64;
        match r % 8 {
            0 => r & D.sign_bit::<u64>(),                           // Zero
            1 => D.inf(r >> 63 != 0),
            2 => (r & D.sign_bit::<u64>()) | (r >> 12),           // Subnormal
            3 => (r & !(0x7ff << 52)) | (0x7fe << 52),         // Huge
            4 => ((r >> 32) as i32 as f64).to_bits(),          // Integer
            _ => (r & !(0x7ff << 52)) | ((1000 + (r >> 4) % 48) << 52),
        }
    }

    // The host rounds to nearest even, so it checks that mode's results
    #[test]
    fn double_matches_host() {
        let mut rng = Rng::new();
        let mut env = Env { rm: Round::NearestEven, flags: 0 };
        for _ in 0..200_000 {
            let (a, b, c) = (sample(&mut rng), sample(&mut rng), sample(&mut rng));
            let (x, y, z) = (f64::from_bits(a), f64::from_bits(b), f64::from_bits(c));
            // Inspect the bits, because the optimizer treats all NaNs as equal
            let canon = |v: f64| {
                let bits = std::hint::black_box(v.to_bits());
                if D.is_nan(bits) { D.nan() } else { bits }
            };
            assert_eq!(add(D, a, b, &mut env), canon(x + y), "{x:e} + {y:e}");
            assert_eq!(sub(D, a, b, &mut env), canon(x - y), "{x:e} - {y:e}");
            assert_eq!(mul(D, a, b, &mut env), canon(x * y), "{x:e} * {y:e}");
            assert_eq!(div(D, a, b, &mut env), canon(x / y), "{x:e} / {y:e}");
            assert_eq!(sqrt(D, a, &mut env), canon(x.sqrt()), "sqrt {x:e}");
            assert_eq!(fma(D, a, b, c, &mut env), canon(x.mul_add(y, z)), "{x:e} * {y:e} + {z:e}");
            assert_eq!(lt(D, a, b, true, &mut env), x < y);
            let single = (x as f32).to_bits() as u64;
            assert_eq!(convert::<_, u64>(D, S, a, &mut env), single, "{x:e} as f32");
        }
    }

    #[test]
    fn flags_and_rounding_modes() {
        let third = |rm| {
            let mut env = Env { rm, flags: 0 };
            (div(D, 1f64.to_bits(), 3f64.to_bits(), &mut env), env.flags)
        };
        let down = (1.0f64 / 3.0).to_bits();
        assert_eq!(third(Round::Down), (down, NX));
        assert_eq!(third(Round::Up), (down + 1, NX));

        let mut env = Env { rm: Round::ToZero, flags: 0 };
        assert_eq!(to_int(D, (-1.5f64).to_bits(), 32, true, &mut env), -1i64 as u64);
        assert_eq!(env.flags, NX);
        env.flags = 0;
        assert_eq!(to_int(D, 1e10f64.to_bits(), 32, true, &mut env), i32::MAX as u64);
        assert_eq!(env.flags, NV);
    }
}
