// The packed and saturating integer instructions of 32-bit ARM. The functions
// return the result in the low half. The upper half holds the Q flag, or for
// packed additions a mask of the bytes whose GE flag is set.

use crate::il::sext;

fn half(val: u64, at: u32) -> i64 { sext(val >> (16 * at) & 0xFFFF, 16) as i64 }

// Clamp to a signed or unsigned integer of `bits` bits
fn clamp(val: i64, bits: u32, unsigned: bool) -> (i64, bool) {
    let (low, high) = if unsigned { (0, (1i64 << bits) - 1) } else { (-(1i64 << (bits - 1)), (1i64 << (bits - 1)) - 1) };
    let clamped = val.clamp(low, high);
    (clamped, clamped != val)
}

fn finish(val: i64, saturated: bool) -> u64 { val as u32 as u64 | (saturated as u64) << 32 }

// Additions and subtractions of packed elements. The low three bits of `kind`
// select ADD16, ASX, SAX, SUB16, ADD8 and SUB8 (7), as in the A32 encoding. The
// next three select signed (1), saturating (2) and halving (3) variants, and 5 to
// 7 the unsigned ones.
pub extern "C" fn parallel(a: u64, b: u64, kind: u64) -> u64 {
    let (operation, variant) = (kind & 7, kind >> 3 & 7);
    let unsigned = variant & 4 != 0;
    let bits = if operation >= 4 { 8 } else { 16 };
    let (mut result, mut mask) = (0u64, 0u64);
    for i in 0..32 / bits {
        let element = |val: u64, at: u32| {
            let field = val >> (bits * at) & ((1 << bits) - 1);
            if unsigned { field as i64 } else { sext(field, bits as u8) as i64 }
        };
        // ASX and SAX exchange the halves of the second operand
        let exchange = matches!(operation, 1 | 2);
        let subtract = match operation { 3 | 7 => true, 1 => i == 0, 2 => i == 1, _ => false };
        let (x, y) = (element(a, i), element(b, if exchange { 1 - i } else { i }));
        let exact = if subtract { x - y } else { x + y };
        let val = match variant & 3 {
            2 => clamp(exact, bits, unsigned).0,
            3 => exact >> 1,
            _ => exact,
        };
        let ones = (1u64 << bits) - 1;
        result |= (val as u64 & ones) << (bits * i);
        let flag = if unsigned && !subtract { exact > ones as i64 } else { exact >= 0 };
        if flag { mask |= ones << (bits * i); }
    }
    if variant & 3 != 1 { mask = 0; }
    result | mask << 32
}

// Saturate `a` to the width in the low byte of `kind`. Bit 8 selects unsigned
// results, and bit 9 two halves instead of one word.
pub extern "C" fn saturate(a: u64, kind: u64, _: u64) -> u64 {
    let (bits, unsigned) = (kind as u8 as u32, kind >> 8 & 1 != 0);
    if kind >> 9 & 1 == 0 {
        let (val, saturated) = clamp(sext(a, 32) as i64, bits, unsigned);
        return finish(val, saturated);
    }
    let [low, high] = [0, 1].map(|i| clamp(half(a, i), bits, unsigned));
    finish((low.0 & 0xFFFF) | high.0 << 16, low.1 || high.1)
}

// QADD, QDADD, QSUB and QDSUB by the number in `kind`: `a` plus or minus `b`,
// which the second and fourth double first
pub extern "C" fn saturating_add(a: u64, b: u64, kind: u64) -> u64 {
    let (x, y) = (sext(a, 32) as i64, sext(b, 32) as i64);
    let (y, first) = if kind & 1 != 0 { clamp(2 * y, 32, false) } else { (y, false) };
    let (val, second) = clamp(if kind & 2 != 0 { x - y } else { x + y }, 32, false);
    finish(val, first || second)
}

// Operations of `multiply`
pub const HALVES: u64 = 0;
pub const WORD_HALF: u64 = 1;
pub const DUAL_ADD: u64 = 2;
pub const DUAL_SUBTRACT: u64 = 3;
pub const TOP: u64 = 4;
pub const TOP_SUBTRACT: u64 = 5;
pub const DIFFERENCES: u64 = 6;

fn dual(a: u64, b: u64, exchange: bool, subtract: bool) -> i64 {
    let (first, second) = (half(a, 0) * half(b, exchange as u32), half(a, 1) * half(b, !exchange as u32));
    if subtract { first - second } else { first + second }
}

// Multiplications of halves with an addend in the upper half of `kind`. Its low
// four bits name the operation, and bits 4 and 5 choose halves, exchange them or
// round the result.
pub extern "C" fn multiply(a: u64, b: u64, kind: u64) -> u64 {
    let (first, second) = (kind >> 4 & 1, kind >> 5 & 1);
    let addend = sext(kind >> 32, 32) as i64;
    let (x, y) = (sext(a, 32) as i64, sext(b, 32) as i64);
    let round = if first != 0 { 1i64 << 31 } else { 0 };
    let exact = match kind & 0xF {
        HALVES => addend + half(a, first as u32) * half(b, second as u32),
        WORD_HALF => addend + (x * half(b, second as u32) >> 16),
        DUAL_ADD => addend + dual(a, b, first != 0, false),
        DUAL_SUBTRACT => addend + dual(a, b, first != 0, true),
        TOP => return ((addend << 32).wrapping_add(x * y).wrapping_add(round) >> 32) as u32 as u64,
        TOP_SUBTRACT => return ((addend << 32).wrapping_sub(x * y).wrapping_add(round) >> 32) as u32 as u64,
        _ => {
            let sum: i64 = (0..4).map(|i| ((a >> (8 * i) & 0xFF) as i64 - (b >> (8 * i) & 0xFF) as i64).abs()).sum();
            return addend.wrapping_add(sum) as u32 as u64;
        }
    };
    finish(exact, exact != exact as i32 as i64)
}

// The same with an addend of 64 bits. `b` holds the operation in its upper half:
// 0 for halves, 1 and 2 for dual products that it adds or subtracts.
pub extern "C" fn multiply_long(a: u64, b: u64, addend: u64) -> u64 {
    let kind = b >> 32;
    let (first, second) = (kind >> 4 & 1, kind >> 5 & 1);
    let product = match kind & 0xF {
        0 => half(a, first as u32) * half(b, second as u32),
        1 => dual(a, b, first != 0, false),
        _ => dual(a, b, first != 0, true),
    };
    addend.wrapping_add(product as u64)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn packed_additions_report_their_flags() {
        // UADD8 and USUB8 report a carry, SADD16 a sign
        assert_eq!(parallel(0x01FF_8000, 0x0101_8000, 4 | 5 << 3), 0x00FF_FF00_0200_0000);
        assert_eq!(parallel(0x0100_0005, 0x0001_0004, 7 | 5 << 3), 0xFF00_FFFF_01FF_0001);
        assert_eq!(parallel(0x7FFF_FFFF, 0x0001_0000, 1 << 3), 0xFFFF_0000_8000_FFFF);
        // UQSUB16 stops at zero, SHADD8 halves
        assert_eq!(parallel(0x0001_0005, 0x0002_0003, 3 | 6 << 3), 2);
        assert_eq!(parallel(0x7F, 0x7F, 4 | 3 << 3), 0x7F);
    }

    #[test]
    fn saturation_sets_the_flag() {
        assert_eq!(saturating_add(0x7FFF_FFFF, 1, 0), 1 << 32 | 0x7FFF_FFFF);
        assert_eq!(saturating_add(0, 0x8000_0000, 3), 1 << 32 | 0x7FFF_FFFF);
        assert_eq!(saturate(0xFFFF_FFFF, 8 | 1 << 8, 0), 1 << 32);
        assert_eq!(multiply(0x8000, 0x8000, HALVES | 0x7FFF_FFFF << 32), 1 << 32 | 0xBFFF_FFFF);
    }
}
