// 32-bit ARM front end: the A32 and Thumb-2 instruction sets of ARMv7 with the
// VFPv4 floating-point unit of 16 double registers.
//
// Both instruction sets share their operations and differ in the encoding, so
// each decoder picks its fields apart and calls the same functions. Most
// instructions can depend on a condition. Where such an instruction only computes
// registers, the block goes on and selects between the old and the new values.
// Otherwise it skips the instruction with an exit of its own.

use crate::arm::{fp, media};
use crate::emu::{EmuExit, Emulator};
use crate::il::fp::{INT_ARM, INT_ROUND};
use crate::il::{mask, sext, Builder, Code, Equality, Helper, Stop, Val, KEEP_MODE};
use crate::lift::cpsr::Flags;
use crate::lift::{fetch, nzcv, FrontEnd};
use crate::machine::{self, arm_id, CPSR, NOWHERE, SPSR};
use crate::state::{CC_D, EFLAGS, FP, FPCR, FPSR, GE, MODE, NEXT_PC, RESERVED, RESERVED_SIZE, SCRATCH, TLS, TLS2};

const SP: u32 = 13;
const LR: u32 = 14;
const PC: u32 = 15;

// Bit of the decoder mode that selects Thumb. The state of an IT block takes bits
// 8 and up.
pub const THUMB: u64 = 1;

// Position of the Q flag in its slot and in the status register
pub const Q: u64 = 27;

// Data processing operations by their number in A32, and one that only T32 has
const AND: u32 = 0;
const EOR: u32 = 1;
const SUB: u32 = 2;
const RSB: u32 = 3;
const ADD: u32 = 4;
const ADC: u32 = 5;
const SBC: u32 = 6;
const RSC: u32 = 7;
const TST: u32 = 8;
const TEQ: u32 = 9;
const CMP: u32 = 10;
const CMN: u32 = 11;
const ORR: u32 = 12;
const MOV: u32 = 13;
const BIC: u32 = 14;
const MVN: u32 = 15;
const ORN: u32 = 16;

#[derive(Clone, Copy, PartialEq)]
struct State {
    flags: Flags,
    // Flags of the last floating-point comparison in this block
    compared: Option<(Val, nzcv::Note)>,
}

pub struct Arm {
    thumb: bool,
    // Condition and remaining length of an IT block, as the processor keeps them
    it: u8,
    state: State,
    // Address and bytes of the current instruction
    pc: u64,
    size: usize,
    // Whether the code runs with the rights of a kernel, and whether the processor
    // belongs to the M profile
    kernel: bool,
    m_profile: bool,
    // Rule for results that are no number
    nan: u64,
    nan_kind: u64,
}

// What an instruction leads to: the next one, an address that the translation
// follows, or nothing that the processor knows
#[derive(Clone, Copy, PartialEq)]
enum Outcome { Next, Follow(u64), Unknown }

use Outcome::{Follow, Next, Unknown};

fn field(instr: u32, low: u32, count: u32) -> u32 { instr >> low & ((1 << count) - 1) }
fn bit(instr: u32, at: u32) -> bool { instr >> at & 1 != 0 }

// How a single transfer finds its address
#[derive(Clone, Copy)]
struct Address { base: u32, before: bool, up: bool, back: bool }

// The floating-point status register combines the flags of comparisons, settings,
// and the flags of the host

fn read_status(emu: &mut Emulator, [rt, ..]: [u64; 3]) -> Result<(), EmuExit> {
    let val = fp::status(emu) & 0x0FFF_FFFF | emu.regs.get(FPCR) | emu.regs.get(CC_D) & 0xF000_0000;
    emu.set_gpr(rt as usize, val);
    Ok(())
}

fn write_status(emu: &mut Emulator, [rt, ..]: [u64; 3]) -> Result<(), EmuExit> {
    let val = emu.regs.get(rt as usize);
    set_status(emu, val);
    Ok(())
}

pub fn set_status(emu: &mut Emulator, val: u64) {
    fp::set_control(emu, val);
    fp::set_status(emu, val);
    emu.regs.set(FPSR, val & fp::QC);
    emu.regs.set(CC_D, val & 0xF000_0000);
}

impl Arm {
    pub fn new(emu: &Emulator, mode: u64) -> Self {
        let (nan, nan_kind) = fp::nan_rules(mode);
        Self {
            thumb: mode & THUMB != 0, it: (mode >> 8) as u8, state: State { flags: Flags::new(), compared: None }, pc: 0, size: 0,
            kernel: emu.privileged(), m_profile: emu.machine.as_ref().is_some_and(|machine| machine.m_profile),
            nan, nan_kind,
        }
    }

    fn mode_with(&self, it: u8) -> u64 {
        self.thumb as u64 | if self.nan_kind == 0 { 0 } else { fp::NAN_MODE } | (it as u64) << 8
    }

    // ---- Registers ----

    // An instruction that reads the program counter finds an address ahead of it
    fn ahead(&self) -> u64 { self.pc.wrapping_add(if self.thumb { 4 } else { 8 }) & mask(32) }

    fn r(&self, b: &mut Builder, reg: u32) -> Val {
        if reg == PC { b.c(self.ahead()) } else { b.get(reg as usize) }
    }

    // Base of an address, which counts from a whole word for the program counter
    fn base(&self, b: &mut Builder, reg: u32) -> Val {
        if reg == PC { b.c(self.ahead() & !3) } else { b.get(reg as usize) }
    }

    fn set(&self, b: &mut Builder, reg: u32, val: Val) {
        debug_assert!(reg < PC);
        b.set(reg as usize, val);
    }

    // Continue at an address from a register. Its lowest bit selects the
    // instruction set, except for a few Thumb instructions.
    fn go(&self, b: &mut Builder, val: Val, exchange: bool) {
        if exchange {
            let thumb = b.and_c(val, THUMB);
            let rest = b.c(self.mode_with(0) & !THUMB);
            let mode = b.or(thumb, rest);
            b.set(MODE, mode);
        }
        let target = b.and_c(val, !1);
        b.jump_to(target);
    }

    fn set_or_go(&self, b: &mut Builder, reg: u32, val: Val) {
        if reg == PC { self.go(b, val, !self.thumb) } else { self.set(b, reg, val) }
    }

    // A lower stack pointer opens a new frame, whose bytes hold leftovers
    fn move_sp(&self, b: &mut Builder, reg: u32, new: Val) {
        if reg != SP { return; }
        let old = b.get(SP as usize);
        b.push(Code::Forget, 64, new, old, 0, 0);
    }

    fn link(&self, b: &mut Builder, next: u64) {
        let link = b.c(next | self.thumb as u64);
        self.set(b, LR, link);
    }

    // ---- Operands ----

    // Shift by a constant, as the encoding gives it. Returns the last bit that the
    // shift moved out, unless the carry stays.
    fn shift(&mut self, b: &mut Builder, x: Val, kind: u32, by: u32) -> (Val, Option<Val>) {
        let by = by as u64;
        match (kind, by) {
            (0, 0) => (x, None),
            (0, _) => (b.shl(32, x, by), Some(b.bits(x, 32 - by, 1))),
            (1, 0) => (b.c(0), Some(b.bits(x, 31, 1))),
            (1, _) => (b.shr(32, x, by), Some(b.bits(x, by - 1, 1))),
            (2, 0) => (b.alu_c(Code::Sar, 32, x, 31), Some(b.bits(x, 31, 1))),
            (2, _) => (b.alu_c(Code::Sar, 32, x, by), Some(b.bits(x, by - 1, 1))),
            (_, 0) => {
                // RRX moves the carry in at the top
                let carry = self.state.flags.carry(b);
                let (top, rest) = (b.shl(32, carry, 31), b.shr(32, x, 1));
                (b.or(top, rest), Some(b.bits(x, 0, 1)))
            }
            (_, _) => (b.alu_c(Code::Ror, 32, x, by), Some(b.bits(x, by - 1, 1))),
        }
    }

    // Shift by the lowest byte of a register. The wider operation keeps the last
    // bit that moved out next to the result.
    fn shift_by(&mut self, b: &mut Builder, x: Val, kind: u32, by: Val, wants_carry: bool) -> (Val, Option<Val>) {
        let by = b.and_c(by, 0xFF);
        let limit = |b: &mut Builder, most: u64| {
            let fits = b.alu_c(Code::LeU, 32, by, most);
            let most = b.c(most);
            b.select(fits, by, most)
        };
        let (result, out) = match kind {
            0 => {
                let by = limit(b, 33);
                let wide = b.alu(Code::Shl, 64, x, by);
                (b.zext(32, wide), b.bits(wide, 32, 1))
            }
            1 => {
                let by = limit(b, 33);
                let wide = b.shl(64, x, 1);
                let wide = b.alu(Code::Shr, 64, wide, by);
                (b.shr(64, wide, 1), b.bits(wide, 0, 1))
            }
            2 => {
                let by = limit(b, 32);
                let wide = b.sext(32, 64, x);
                let wide = b.shl(64, wide, 1);
                let wide = b.alu(Code::Sar, 64, wide, by);
                (b.bits(wide, 1, 32), b.bits(wide, 0, 1))
            }
            _ => {
                let by = b.and_c(by, 31);
                let result = b.alu(Code::Ror, 32, x, by);
                (result, b.shr(32, result, 31))
            }
        };
        if !wants_carry { return (result, None); }
        // A shift by zero leaves the carry alone
        let old = self.state.flags.carry(b);
        (result, Some(b.select(by, out, old)))
    }

    // Constants of A32: eight bits that rotate to an even position
    fn rotated(&self, b: &mut Builder, instr: u32) -> (Val, Option<Val>) {
        let by = field(instr, 8, 4) * 2;
        let val = (instr & 0xFF).rotate_right(by) as u64;
        let carry = (by != 0).then(|| b.c(val >> 31));
        (b.c(val), carry)
    }

    // Constants of T32: a byte that repeats, or that moves to any position
    fn expanded(&self, b: &mut Builder, instr: u32) -> (Val, Option<Val>) {
        let code = field(instr, 26, 1) << 11 | field(instr, 12, 3) << 8 | instr & 0xFF;
        let byte = code & 0xFF;
        let val = match code >> 8 {
            0 => byte,
            1 => byte << 16 | byte,
            2 => byte << 24 | byte << 8,
            3 => byte * 0x0101_0101,
            _ => {
                let val = (code & 0x7F | 0x80).rotate_right(code >> 7);
                let carry = b.c(val as u64 >> 31);
                return (b.c(val as u64), Some(carry));
            }
        };
        (b.c(val as u64), None)
    }

    // ---- Operations that both instruction sets share ----

    fn data(&mut self, b: &mut Builder, op: u32, flags: bool, rd: u32, rn: u32, y: Val, carry: Option<Val>) -> Outcome {
        let compares = matches!(op, TST | TEQ | CMP | CMN);
        // SUBS PC, LR returns from an exception
        if rd == PC && flags && !compares { return Unknown; }
        let x = if matches!(op, MOV | MVN) { y } else { self.r(b, rn) };
        let logic = match op {
            AND | TST => Some(b.and(x, y)),
            EOR | TEQ => Some(b.xor(x, y)),
            ORR => Some(b.or(x, y)),
            MOV => Some(y),
            BIC => {
                let other = b.not(32, y);
                Some(b.and(x, other))
            }
            MVN => Some(b.not(32, y)),
            ORN => {
                let other = b.not(32, y);
                Some(b.or(x, other))
            }
            _ => None,
        };
        let result = match (logic, op) {
            (Some(result), _) => {
                if flags { self.state.flags.logic(b, result, carry); }
                result
            }
            (_, SUB | CMP | RSB) => {
                let (x, y) = if op == RSB { (y, x) } else { (x, y) };
                if flags { self.state.flags.sub(b, x, y); }
                b.sub(32, x, y)
            }
            (_, ADD | CMN) => {
                if flags { self.state.flags.add(b, x, y); }
                b.add(32, x, y)
            }
            _ => {
                let (x, y) = match op {
                    SBC => (x, b.not(32, y)),
                    RSC => (y, b.not(32, x)),
                    _ => (x, y),
                };
                let carry = self.state.flags.carry(b);
                if flags { self.state.flags.add_carry(b, x, y, carry) } else {
                    let sum = b.add(32, x, y);
                    b.add(32, sum, carry)
                }
            }
        };
        if compares { return Next; }
        if rd == SP && rn == SP && matches!(op, ADD | SUB) { self.move_sp(b, SP, result); }
        self.set_or_go(b, rd, result);
        Next
    }

    // N and Z of a product of one or two words
    fn product_flags(&mut self, b: &mut Builder, low: Val, high: Option<Val>) {
        let result = match high {
            None => low,
            Some(high) => {
                let rest = b.alu_c(Code::Ne, 32, low, 0);
                b.or(high, rest)
            }
        };
        self.state.flags.logic(b, result, None);
    }

    // MUL, MLA and MLS
    fn multiply(&mut self, b: &mut Builder, flags: bool, rd: u32, rn: u32, rm: u32, ra: Option<u32>, subtract: bool) -> Outcome {
        if [rd, rn, rm].contains(&PC) || ra == Some(PC) { return Unknown; }
        let (x, y) = (self.r(b, rn), self.r(b, rm));
        let mut result = b.alu(Code::Mul, 32, x, y);
        if let Some(ra) = ra {
            let addend = self.r(b, ra);
            result = if subtract { b.sub(32, addend, result) } else { b.add(32, result, addend) };
        }
        if flags { self.product_flags(b, result, None); }
        self.set(b, rd, result);
        Next
    }

    // Two registers as one value of 64 bits
    fn pair(&self, b: &mut Builder, low: u32, high: u32) -> Val {
        let (low, high) = (self.r(b, low), self.r(b, high));
        let high = b.shl(64, high, 32);
        b.or(low, high)
    }

    fn set_pair(&self, b: &mut Builder, low: u32, high: u32, val: Val) {
        let (first, second) = (b.zext(32, val), b.shr(64, val, 32));
        self.set(b, low, first);
        self.set(b, high, second);
    }

    // UMAAL adds both words of the destination on their own
    #[allow(clippy::too_many_arguments)]
    fn multiply_long(
        &mut self, b: &mut Builder, flags: bool, signed: bool, adds: bool, separate: bool, low: u32, high: u32, rn: u32, rm: u32,
    ) -> Outcome {
        if [low, high, rn, rm].contains(&PC) || low == high { return Unknown; }
        let [x, y] = [rn, rm].map(|reg| {
            let val = self.r(b, reg);
            if signed { b.sext(32, 64, val) } else { val }
        });
        let mut product = b.alu(Code::Mul, 64, x, y);
        if separate {
            for reg in [low, high] {
                let val = self.r(b, reg);
                product = b.add(64, product, val);
            }
        } else if adds {
            let old = self.pair(b, low, high);
            product = b.add(64, product, old);
        }
        if flags {
            let (first, second) = (b.zext(32, product), b.shr(64, product, 32));
            self.product_flags(b, first, Some(second));
        }
        self.set_pair(b, low, high, product);
        Next
    }

    fn divide(&self, b: &mut Builder, signed: bool, rd: u32, rn: u32, rm: u32) -> Outcome {
        if [rd, rn, rm].contains(&PC) { return Unknown; }
        let (x, y) = (self.r(b, rn), self.r(b, rm));
        super::check_divisor(b, 32, y);
        let quotient = b.alu(if signed { Code::DivS } else { Code::DivU }, 32, x, y);
        // ARM defines the quotient of a division by zero as zero
        let result = b.select(y, quotient, y);
        self.set(b, rd, result);
        Next
    }

    // Set Q if the upper half of a result says so, and return the lower one
    fn note_saturation(&self, b: &mut Builder, out: Val) -> Val {
        let saturated = b.shr(64, out, 32);
        let (moved, old) = (b.shl(64, saturated, Q), b.get(EFLAGS));
        let all = b.or(old, moved);
        b.set(EFLAGS, all);
        b.zext(32, out)
    }

    // The multiplications of halves (see media::multiply)
    fn dsp(&self, b: &mut Builder, kind: u64, first: bool, second: bool, rd: u32, rn: u32, rm: u32, ra: Option<u32>) -> Outcome {
        if [rd, rn, rm].contains(&PC) { return Unknown; }
        let (x, y) = (self.r(b, rn), self.r(b, rm));
        let kind = b.c(kind | (first as u64) << 4 | (second as u64) << 5);
        let kind = match ra {
            Some(ra) => {
                let addend = self.r(b, ra);
                let addend = b.shl(64, addend, 32);
                b.or(addend, kind)
            }
            None => kind,
        };
        let out = b.call(media::multiply, x, y, kind);
        let result = self.note_saturation(b, out);
        self.set(b, rd, result);
        Next
    }

    fn dsp_long(&self, b: &mut Builder, kind: u64, first: bool, second: bool, low: u32, high: u32, rn: u32, rm: u32) -> Outcome {
        if [low, high, rn, rm].contains(&PC) || low == high { return Unknown; }
        let (x, y, old) = (self.r(b, rn), self.r(b, rm), self.pair(b, low, high));
        let kind = b.c((kind | (first as u64) << 4 | (second as u64) << 5) << 32);
        let y = b.or(y, kind);
        let result = b.call(media::multiply_long, x, y, old);
        self.set_pair(b, low, high, result);
        Next
    }

    // Additions of packed elements (see media::parallel), which set the GE flags
    fn parallel(&self, b: &mut Builder, operation: u32, variant: u32, rd: u32, rn: u32, rm: u32) -> Outcome {
        if [rd, rn, rm].contains(&PC) || matches!(operation, 5 | 6) || variant & 3 == 0 { return Unknown; }
        let (x, y) = (self.r(b, rn), self.r(b, rm));
        // String functions lean on UADD8 and USUB8
        if variant == 5 && matches!(operation, 4 | 7) {
            let sum = b.packed(if operation == 4 { Code::PAdd } else { Code::PSub }, 8, x, y, 0);
            let sum = b.zext(32, sum);
            let flags = if operation == 4 {
                // A byte that wrapped around lies below its operand
                let larger = b.packed(Code::PMaxU, 8, sum, x, 0);
                let fits = b.packed(Code::PEq, 8, larger, sum, 0);
                b.not(32, fits)
            } else {
                let larger = b.packed(Code::PMaxU, 8, x, y, 0);
                b.packed(Code::PEq, 8, larger, x, 0)
            };
            let flags = b.zext(32, flags);
            b.set(GE, flags);
            self.set(b, rd, sum);
            return Next;
        }
        let kind = b.c((operation | variant << 3) as u64);
        let out = b.call(media::parallel, x, y, kind);
        if variant & 3 == 1 {
            let flags = b.shr(64, out, 32);
            b.set(GE, flags);
        }
        let result = b.zext(32, out);
        self.set(b, rd, result);
        Next
    }

    fn select_bytes(&self, b: &mut Builder, rd: u32, rn: u32, rm: u32) -> Outcome {
        if [rd, rn, rm].contains(&PC) { return Unknown; }
        let (x, y, by) = (self.r(b, rn), self.r(b, rm), b.get(GE));
        // Where both bytes agree, the result does not depend on the flags. String
        // functions rely on that behind the end of a string.
        let differ = b.xor(x, y);
        let chosen = b.and(differ, by);
        let result = b.xor(chosen, y);
        self.set(b, rd, result);
        Next
    }

    // Saturate to `bits` bits, or both halves if `halves` is set
    fn saturate(&self, b: &mut Builder, x: Val, bits: u32, unsigned: bool, halves: bool, rd: u32) -> Outcome {
        if rd == PC { return Unknown; }
        let kind = b.c((bits | (unsigned as u32) << 8 | (halves as u32) << 9) as u64);
        let out = b.call(media::saturate, x, kind, kind);
        let result = self.note_saturation(b, out);
        self.set(b, rd, result);
        Next
    }

    // QADD, QDADD, QSUB and QDSUB
    fn saturating_add(&self, b: &mut Builder, kind: u32, rd: u32, rm: u32, rn: u32) -> Outcome {
        if [rd, rn, rm].contains(&PC) { return Unknown; }
        let (x, y, kind) = (self.r(b, rm), self.r(b, rn), b.c(kind as u64));
        let out = b.call(media::saturating_add, x, y, kind);
        let result = self.note_saturation(b, out);
        self.set(b, rd, result);
        Next
    }

    // SXTB and its relatives, which may add another register. `kind` is 0 for two
    // bytes, 2 for a byte and 3 for a halfword.
    fn extend(&self, b: &mut Builder, kind: u32, unsigned: bool, turn: u32, rd: u32, rn: u32, rm: u32) -> Outcome {
        if rd == PC || rm == PC { return Unknown; }
        let x = self.r(b, rm);
        let x = b.alu_c(Code::Ror, 32, x, 8 * turn as u64);
        let val = match (kind, unsigned) {
            (0, true) => b.and_c(x, 0x00FF_00FF),
            (0, false) => {
                let (low, high) = (b.sext(8, 16, x), b.shr(32, x, 16));
                let high = b.sext(8, 16, high);
                let high = b.shl(32, high, 16);
                b.or(low, high)
            }
            (_, true) => b.zext(if kind == 2 { 8 } else { 16 }, x),
            (_, false) => b.sext(if kind == 2 { 8 } else { 16 }, 32, x),
        };
        let result = if rn == PC { val } else {
            let y = self.r(b, rn);
            if kind == 0 {
                let sum = b.packed(Code::PAdd, 16, val, y, 0);
                b.zext(32, sum)
            } else {
                b.add(32, val, y)
            }
        };
        self.set(b, rd, result);
        Next
    }

    // PKHBT and PKHTB
    fn pack(&self, b: &mut Builder, top_first: bool, rd: u32, rn: u32, y: Val) -> Outcome {
        if rd == PC || rn == PC { return Unknown; }
        let x = self.r(b, rn);
        let (top, bottom) = if top_first { (x, y) } else { (y, x) };
        let (top, bottom) = (b.and_c(top, 0xFFFF_0000), b.and_c(bottom, 0xFFFF));
        let result = b.or(top, bottom);
        self.set(b, rd, result);
        Next
    }

    // REV, REV16, RBIT and REVSH by their number in T32
    fn reverse(&self, b: &mut Builder, kind: u32, rd: u32, rm: u32) -> Outcome {
        if rd == PC || rm == PC { return Unknown; }
        let x = self.r(b, rm);
        let swap = |b: &mut Builder, x: Val, w: u64, ones: u64| {
            let (high, low) = (b.shr(32, x, w), b.and_c(x, ones));
            let (high, low) = (b.and_c(high, ones), b.shl(32, low, w));
            b.or(high, low)
        };
        let result = match kind {
            0 => b.un(Code::Bswap, 32, x),
            1 => swap(b, x, 8, 0x00FF_00FF),
            2 => {
                let mut x = b.un(Code::Bswap, 32, x);
                for (w, ones) in [(4, 0x0F0F_0F0F), (2, 0x3333_3333), (1, 0x5555_5555)] { x = swap(b, x, w, ones); }
                x
            }
            _ => {
                let x = b.zext(16, x);
                let x = b.un(Code::Bswap, 16, x);
                b.sext(16, 32, x)
            }
        };
        self.set(b, rd, result);
        Next
    }

    fn leading_zeros(&self, b: &mut Builder, rd: u32, rm: u32) -> Outcome {
        if rd == PC || rm == PC { return Unknown; }
        let x = self.r(b, rm);
        let result = b.un(Code::Clz, 32, x);
        self.set(b, rd, result);
        Next
    }

    // SBFX and UBFX
    fn extract(&self, b: &mut Builder, signed: bool, rd: u32, rn: u32, low: u32, count: u32) -> Outcome {
        if rd == PC || rn == PC || low + count > 32 { return Unknown; }
        let x = self.r(b, rn);
        let moved = b.shr(32, x, low as u64);
        let result = if signed { b.sext(count as u8, 32, moved) } else { b.zext(count as u8, moved) };
        self.set(b, rd, result);
        Next
    }

    // BFI and BFC
    fn insert(&self, b: &mut Builder, rd: u32, rn: u32, low: u32, high: u32) -> Outcome {
        if rd == PC || high < low { return Unknown; }
        let ones = mask((high - low + 1) as u8) << low;
        let old = self.r(b, rd);
        let kept = b.and_c(old, !ones & mask(32));
        let result = if rn == PC { kept } else {
            let x = self.r(b, rn);
            let moved = b.shl(32, x, low as u64);
            let new = b.and_c(moved, ones);
            b.or(kept, new)
        };
        self.set(b, rd, result);
        Next
    }

    fn move_half(&self, b: &mut Builder, top: bool, rd: u32, val: u32) -> Outcome {
        if rd == PC { return Unknown; }
        let result = if top {
            let old = self.r(b, rd);
            let kept = b.and_c(old, 0xFFFF);
            let new = b.c((val as u64) << 16);
            b.or(kept, new)
        } else {
            b.c(val as u64)
        };
        self.set(b, rd, result);
        Next
    }

    // ---- Status registers and system instructions ----

    fn read_flags(&mut self, b: &mut Builder, rd: u32) -> Outcome {
        if rd == PC { return Unknown; }
        let (raw, saturated, bytes) = (self.state.flags.raw(b), b.get(EFLAGS), b.get(GE));
        let bits = b.packed(Code::PMask, 8, bytes, bytes, 0);
        let bits = b.shl(64, bits, 16);
        let all = b.or(raw, saturated);
        let all = b.or(all, bits);
        // The mode of user programs
        let mode = b.c(if self.kernel { 0 } else { 0x10 });
        let all = b.or(all, mode);
        self.set(b, rd, all);
        if self.kernel && !self.m_profile { machine::call(b, machine::join_control, [CPSR, rd as u64, 0], 1 << rd, 1 << rd); }
        Next
    }

    // Write the fields of CPSR that the four bits of `fields` select
    fn write_state(&mut self, b: &mut Builder, val: Val, fields: u32) -> Outcome {
        self.write_flags(b, val, fields >> 2);
        if self.kernel && fields & 3 != 0 {
            b.set(SCRATCH, val);
            machine::call(b, machine::write_status, [fields as u64 & 3, 0, 0], 1 << SCRATCH, 0);
        }
        Next
    }

    // CPSIE and CPSID: enable or disable the interrupts of `kinds`, which holds A, I
    // and F from bit 2 down
    fn change_interrupts(&self, b: &mut Builder, disable: bool, kinds: u32) -> Outcome {
        if self.m_profile {
            machine::call(b, machine::change_masks, [kinds as u64, disable as u64, 0], 0, 0);
        } else {
            machine::call(b, machine::change_control, [CPSR, NOWHERE, (kinds as u64) << 6 | (disable as u64) << 63], 0, 0);
        }
        Next
    }

    fn leave(&self, b: &mut Builder) -> Outcome {
        b.stop(Stop::Leave, 0);
        Next
    }

    // MRS and MSR of the M profile, whose registers have numbers
    fn special_register(&mut self, b: &mut Builder, number: u32, read: Option<u32>, write: Option<u32>) -> Outcome {
        if [read, write].contains(&Some(PC)) { return Unknown; }
        match (read, write) {
            (Some(rd), _) if number < 8 => {
                if number & 4 == 0 { self.read_flags(b, rd); } else {
                    let zero = b.c(0);
                    self.set(b, rd, zero);
                }
                // The number of the current interrupt
                if number & 1 != 0 { machine::call(b, machine::join_control, [CPSR, rd as u64, 0], 1 << rd, 1 << rd); }
            }
            (Some(rd), _) => {
                machine::call(b, machine::read_special, [if number == 18 { 17 } else { number } as u64, rd as u64, 0], 1 << SP, 1 << rd);
            }
            (None, Some(rn)) => machine::call(b, machine::write_special, [number as u64, rn as u64, 0], 1 << rn, 1 << SP),
            _ => return Unknown,
        }
        Next
    }

    fn write_flags(&mut self, b: &mut Builder, val: Val, parts: u32) -> Outcome {
        if parts & 2 != 0 {
            self.state.flags.set_raw(b, val);
            let saturated = b.and_c(val, 1 << Q);
            b.set(EFLAGS, saturated);
        }
        if parts & 1 != 0 {
            let bits = b.bits(val, 16, 4);
            let spread = b.c(0x0020_4081);
            let spread = b.alu(Code::Mul, 32, bits, spread);
            let ones = b.and_c(spread, 0x0101_0101);
            let factor = b.c(0xFF);
            let bytes = b.alu(Code::Mul, 32, ones, factor);
            b.set(GE, bytes);
        }
        Next
    }

    fn system_call(&self, b: &mut Builder, next: u64) -> Outcome {
        b.set_c(NEXT_PC, next);
        b.stop(Stop::Syscall, 0);
        Next
    }

    // MRC and MCR: the thread registers, and barriers of older processors
    fn coprocessor(&self, b: &mut Builder, instr: u32) -> Outcome {
        if instr & 0x0F00_0010 != 0x0E00_0010 || field(instr, 8, 4) != 15 { return Unknown; }
        let rt = field(instr, 12, 4);
        let place = (field(instr, 21, 3), field(instr, 16, 4), instr & 0xF, field(instr, 5, 3));
        match (bit(instr, 20), place) {
            (true, (0, 13, 0, 3)) if rt != PC => {
                let val = b.get(TLS);
                self.set(b, rt, val);
            }
            (true, (0, 13, 0, 2)) if rt != PC => {
                let val = b.get(TLS2);
                self.set(b, rt, val);
            }
            (false, (0, 13, 0, 2)) if rt != PC => {
                let val = self.r(b, rt);
                b.set(TLS2, val);
            }
            (false, (0, 7, 5, 4) | (0, 7, 10, 4) | (0, 7, 10, 5)) => {}
            _ if !self.kernel || rt == PC => return Unknown,
            (false, (0, 13, 0, 3)) => {
                let val = self.r(b, rt);
                b.set(TLS, val);
            }
            // Translation of an address, and an older form of WFI
            (false, (_, 7, 8, _) | (_, 7, 0, 4)) => return self.leave(b),
            // Caches of memory and of page tables
            (false, (_, 7 | 8, _, _)) => {}
            (read, (op1, crn, crm, op2)) => {
                let args = [arm_id(op1 as u64, crn as u64, crm as u64, op2 as u64), rt as u64, 0];
                if read { machine::call(b, machine::read_control, args, 0, 1 << rt); } else {
                    machine::call(b, machine::write_control, args, 1 << rt, 0);
                }
            }
        }
        Next
    }

    // ---- Memory ----

    fn load(&self, b: &mut Builder, w: u8, signed: bool, addr: Val) -> Val {
        let val = b.load(w, addr);
        if signed { b.sext(w, 32, val) } else { val }
    }

    // Work out the address of a transfer and move its base. Returns the address.
    fn locate(&self, b: &mut Builder, at: Address, offset: Val, load: bool) -> Val {
        let base = self.base(b, at.base);
        let moved = if at.up { b.add(32, base, offset) } else { b.sub(32, base, offset) };
        if at.back {
            if !load { self.move_sp(b, at.base, moved); }
            self.set(b, at.base, moved);
        }
        if at.before { moved } else { base }
    }

    #[allow(clippy::too_many_arguments)]
    fn transfer(&self, b: &mut Builder, load: bool, w: u8, signed: bool, rt: u32, at: Address, offset: Val) -> Outcome {
        if at.back && at.base == PC || rt == PC && w != 32 { return Unknown; }
        // Read the register first, because it may be the base as well
        let val = if load { 0 } else { self.r(b, rt) };
        let addr = self.locate(b, at, offset, load);
        if !load {
            b.store(w, addr, val);
            return Next;
        }
        let val = self.load(b, w, signed, addr);
        if rt == PC { self.go(b, val, true) } else { self.set(b, rt, val) }
        Next
    }

    // LDRD and STRD
    fn transfer_pair(&self, b: &mut Builder, load: bool, rt: u32, second: u32, at: Address, offset: Val) -> Outcome {
        if rt == PC || second == PC || at.back && at.base == PC { return Unknown; }
        let val = if load { 0 } else { self.pair(b, rt, second) };
        let addr = self.locate(b, at, offset, load);
        if !load {
            b.store(64, addr, val);
            return Next;
        }
        // String functions read whole pairs, and may go past the end of a buffer
        let val = b.push(Code::Load, 64, addr, 0, 0, 1);
        self.set_pair(b, rt, second, val);
        Next
    }

    // LDM and STM
    fn transfer_many(&self, b: &mut Builder, load: bool, base: u32, list: u32, up: bool, before: bool, back: bool) -> Outcome {
        if base == PC || list == 0 { return Unknown; }
        let (start, count) = (self.r(b, base), list.count_ones() as u64);
        let moved = b.add_c(32, start, if up { 4 * count } else { (4 * count).wrapping_neg() });
        let first = match (up, before) {
            (true, false) => 0,
            (true, true) => 4,
            (false, false) => 4u64.wrapping_sub(4 * count),
            (false, true) => (4 * count).wrapping_neg(),
        };
        if back && !load { self.move_sp(b, base, moved); }
        let registers = (0..16).filter(|&reg| bit(list, reg));
        let mut loaded = Vec::new();
        for (i, reg) in registers.enumerate() {
            let addr = b.add_c(32, start, first.wrapping_add(4 * i as u64));
            if load {
                loaded.push((reg, b.load(32, addr)));
            } else {
                let val = self.r(b, reg);
                b.store(32, addr, val);
            }
        }
        if back { self.set(b, base, moved); }
        let mut target = None;
        for (reg, val) in loaded {
            if reg == PC { target = Some(val); } else { self.set(b, reg, val); }
        }
        if let Some(target) = target { self.go(b, target, true); }
        Next
    }

    // LDREX and STREX of any size. `status` receives 0 if the store took place.
    fn exclusive(&self, b: &mut Builder, w: u8, status: Option<u32>, rt: u32, second: u32, addr: Val) -> Outcome {
        if rt == PC || w == 64 && second == PC || status == Some(PC) { return Unknown; }
        let size = w as u64 / 8;
        let offset = b.and_c(addr, size - 1);
        b.trap(offset, Stop::Misaligned, addr);
        let old = b.load(w, addr);
        let Some(status) = status else {
            b.set(RESERVED, addr);
            b.set_c(RESERVED_SIZE, size);
            if w == 64 { self.set_pair(b, rt, second, old) } else { self.set(b, rt, old) }
            return Next;
        };
        let (held, held_size) = (b.get(RESERVED), b.get(RESERVED_SIZE));
        let (same, fits) = (b.alu(Code::Eq, 64, held, addr), b.alu_c(Code::Eq, 64, held_size, size));
        let holds = b.and(same, fits);
        let new = if w == 64 { self.pair(b, rt, second) } else { self.r(b, rt) };
        let new = b.zext(w, new);
        let val = b.select(holds, new, old);
        b.store(w, addr, val);
        b.set_c(RESERVED, !0);
        let failed = b.flip(holds);
        self.set(b, status, failed);
        Next
    }

    // ---- Floating point ----

    // Two single registers share each double register
    fn f(&self, b: &mut Builder, w: u8, reg: u32) -> Val {
        if w == 64 { return b.get(FP + reg as usize); }
        let both = b.get(FP + reg as usize / 2);
        if reg & 1 != 0 { b.shr(64, both, 32) } else { b.zext(32, both) }
    }

    fn set_f(&self, b: &mut Builder, w: u8, reg: u32, val: Val) {
        if w == 64 { return b.set(FP + reg as usize, val); }
        let slot = FP + reg as usize / 2;
        let old = b.get(slot);
        let both = if reg & 1 != 0 {
            let (low, high) = (b.zext(32, old), b.shl(64, val, 32));
            b.or(low, high)
        } else {
            let (low, high) = (b.zext(32, val), b.and_c(old, 0xFFFF_FFFF_0000_0000));
            b.or(high, low)
        };
        b.set(slot, both);
    }

    fn float_transfer(&self, b: &mut Builder, instr: u32) -> Outcome {
        let (before, up, back, load) = (bit(instr, 24), bit(instr, 23), bit(instr, 21), bit(instr, 20));
        let (rn, vd, top, count) = (field(instr, 16, 4), field(instr, 12, 4), field(instr, 22, 1), field(instr, 0, 8));
        let w = if bit(instr, 8) { 64 } else { 32 };
        if !before && !up && !back {
            // VMOV between two general registers and one double or two singles
            let (rt, second) = (vd, rn);
            let vm = if w == 64 { field(instr, 5, 1) << 4 | instr & 0xF } else { (instr & 0xF) << 1 | field(instr, 5, 1) };
            if top == 0 || field(instr, 6, 2) != 0 || !bit(instr, 4) || rt == PC || second == PC || vm > 30 || w == 64 && vm > 15 {
                return Unknown;
            }
            match (load, w) {
                (true, 64) => {
                    let val = self.f(b, 64, vm);
                    self.set_pair(b, rt, second, val);
                }
                (true, _) => {
                    let (first, other) = (self.f(b, 32, vm), self.f(b, 32, vm + 1));
                    self.set(b, rt, first);
                    self.set(b, second, other);
                }
                (false, 64) => {
                    let val = self.pair(b, rt, second);
                    self.set_f(b, 64, vm, val);
                }
                (false, _) => {
                    let (first, other) = (self.r(b, rt), self.r(b, second));
                    self.set_f(b, 32, vm, first);
                    self.set_f(b, 32, vm + 1, other);
                }
            }
            return Next;
        }
        let reg = if w == 64 { top << 4 | vd } else { vd << 1 | top };
        let single = before && !back;
        let count = if single { 1 } else if w == 64 { count / 2 } else { count };
        if count == 0 || reg + count > if w == 64 { 16 } else { 32 } || back && (rn == PC || before == up) { return Unknown; }
        let base = self.base(b, rn);
        let distance = field(instr, 0, 8) as u64 * 4;
        let moved = b.add_c(32, base, if up { distance } else { distance.wrapping_neg() });
        let start = if single || !up { moved } else { base };
        if back {
            if !load { self.move_sp(b, rn, moved); }
            self.set(b, rn, moved);
        }
        let vals: Vec<Val> = (0..count).map(|i| {
            let addr = b.add_c(32, start, i as u64 * w as u64 / 8);
            if load { return b.load(w, addr); }
            let val = self.f(b, w, reg + i);
            b.store(w, addr, val);
            val
        }).collect();
        if load { for (i, val) in vals.into_iter().enumerate() { self.set_f(b, w, reg + i as u32, val); } }
        Next
    }

    fn float(&mut self, b: &mut Builder, instr: u32) -> Outcome {
        let w = if bit(instr, 8) { 64 } else { 32 };
        if bit(instr, 4) { return self.float_move(b, instr); }
        let number = |low: u32, extra: u32, w: u8| {
            let (four, one) = (field(instr, low, 4), field(instr, extra, 1));
            if w == 64 { one << 4 | four } else { four << 1 | one }
        };
        let (vd, vn, vm) = (number(12, 22, w), number(16, 7, w), number(0, 5, w));
        let kind = field(instr, 20, 2) | field(instr, 23, 1) << 2;
        let other = bit(instr, 6);
        if kind == 7 { return self.float_unary(b, instr, w, other); }
        if w == 64 && (vd | vn | vm) > 15 { return Unknown; }
        let sign = 1u64 << (w - 1);
        let negate = |b: &mut Builder, val: Val| b.alu_c(Code::Xor, 64, val, sign);
        let (x, y) = (self.f(b, w, vn), self.f(b, w, vm));
        let result = match (kind, other) {
            // VMLA, VMLS, VNMLS and VNMLA round the product first
            (0 | 1, _) => {
                let product = b.fp(Code::FMul, w, x, y, y, self.nan);
                let product = if other { negate(b, product) } else { product };
                let old = self.f(b, w, vd);
                let old = if kind == 1 { negate(b, old) } else { old };
                b.fp(Code::FAdd, w, old, product, product, self.nan)
            }
            (2, _) => {
                let product = b.fp(Code::FMul, w, x, y, y, self.nan);
                if other { negate(b, product) } else { product }
            }
            (3, false) => b.fp(Code::FAdd, w, x, y, y, self.nan),
            (3, true) => b.fp(Code::FSub, w, x, y, y, self.nan),
            (4, false) => b.fp(Code::FDiv, w, x, y, y, self.nan),
            // VFNMS, VFNMA, VFMA and VFMS
            (5 | 6, _) => {
                let x = if other { negate(b, x) } else { x };
                let old = self.f(b, w, vd);
                let old = if kind == 5 { negate(b, old) } else { old };
                b.fp(Code::FMa, w, x, y, old, self.nan)
            }
            _ => return Unknown,
        };
        self.set_f(b, w, vd, result);
        Next
    }

    // VMOV of constants and registers, and everything with one operand
    fn float_unary(&mut self, b: &mut Builder, instr: u32, w: u8, other: bool) -> Outcome {
        let number = |low: u32, extra: u32, w: u8| {
            let (four, one) = (field(instr, low, 4), field(instr, extra, 1));
            if w == 64 { one << 4 | four } else { four << 1 | one }
        };
        let (kind, top) = (field(instr, 16, 4), bit(instr, 7));
        let limit = |w: u8, reg: u32| w == 32 || reg < 16;
        if !other {
            let vd = number(12, 22, w);
            if !limit(w, vd) || field(instr, 4, 4) & 0xA != 0 { return Unknown; }
            let code = (kind << 4 | instr & 0xF) as u64;
            let (sign, high, low) = (code >> 7, code >> 6 & 1, code & 0x3F);
            let val = if w == 64 {
                sign << 63 | (high ^ 1) << 62 | (if high != 0 { 0xFF } else { 0 }) << 54 | low << 48
            } else {
                sign << 31 | (high ^ 1) << 30 | (if high != 0 { 0x1F } else { 0 }) << 25 | low << 19
            };
            let val = b.c(val);
            self.set_f(b, w, vd, val);
            return Next;
        }
        let sign = 1u64 << (w - 1);
        // Widths of the operand and the result
        let (from, to) = match kind {
            2 => (32, w),
            3 => (w, 32),
            7 => (w, 96 - w),
            8 => (32, w),
            12 | 13 => (w, 32),
            _ => (w, w),
        };
        let (vd, vm) = (number(12, 22, to), number(0, 5, from));
        // Other bits take the place of the second register in some forms
        if !limit(to, vd) || !matches!(kind, 5 | 10 | 11 | 14 | 15) && !limit(from, vm) { return Unknown; }
        let result = match kind {
            0 | 1 => {
                let x = self.f(b, w, vm);
                match (kind, top) {
                    (0, false) => x,
                    (0, true) => b.and_c(x, sign - 1),
                    (1, false) => b.alu_c(Code::Xor, 64, x, sign),
                    _ => b.fp(Code::FSqrt, w, x, x, x, self.nan),
                }
            }
            2 | 3 => {
                // VCVTB and VCVTT from and to half precision
                let x = self.f(b, from, vm);
                if kind == 2 {
                    let half = if top { b.shr(64, x, 16) } else { b.zext(16, x) };
                    let kind = b.c(16 | (w as u64) << 8 | self.nan_kind);
                    b.call_fp(fp::call_convert, half, kind, kind)
                } else {
                    let kind = b.c(w as u64 | 16 << 8 | self.nan_kind);
                    let half = b.call_fp(fp::call_convert, x, kind, kind);
                    let old = self.f(b, 32, vd);
                    let (kept, moved) = if top { (b.zext(16, old), b.shl(64, half, 16)) } else { (b.and_c(old, 0xFFFF_0000), half) };
                    b.or(kept, moved)
                }
            }
            4 | 5 => {
                let x = self.f(b, w, vd);
                let y = if kind == 5 { b.c(0) } else { self.f(b, w, vm) };
                let (raw, note) = nzcv::Flags::compare(b, w, x, y, top);
                b.set(CC_D, raw);
                self.state.compared = Some((raw, note));
                return Next;
            }
            7 if top => {
                let x = self.f(b, w, vm);
                b.fp(Code::FConvert, w, x, x, x, self.nan)
            }
            8 => {
                let x = self.f(b, 32, vm);
                if top { b.fp(Code::FFromInt, 32, x, x, x, w as u64) } else { b.fp(Code::FFromInt, 64, x, x, x, w as u64) }
            }
            10 | 11 | 14 | 15 => {
                // Fixed-point numbers, in place
                let size = if top { 32 } else { 16 };
                let Some(fraction) = u32::checked_sub(size, (instr & 0xF) << 1 | field(instr, 5, 1)) else { return Unknown };
                let signed = !bit(instr, 16);
                let x = self.f(b, w, vd);
                let shape = |rounding: u64| {
                    w as u64 | (size as u64) << 8 | rounding << 16 | (signed as u64) << 19 | (fraction as u64) << 24
                };
                if kind >= 14 {
                    let kind = b.c(shape(3));
                    let val = b.call_fp(fp::call_to_int, x, kind, kind);
                    if signed { b.sext(size as u8, w, val) } else { val }
                } else {
                    let (x, kind) = (b.zext(size as u8, x), b.c(shape(0)));
                    b.call_fp(fp::call_from_int, x, kind, kind)
                }
            }
            12 | 13 => {
                let x = self.f(b, w, vm);
                if kind == 13 {
                    b.fp(Code::FToInt, w, x, x, x, 32 | INT_ARM | if top { 0 } else { INT_ROUND })
                } else {
                    let kind = b.c(w as u64 | 32 << 8 | if top { 3 } else { 5 } << 16);
                    b.call_fp(fp::call_to_int, x, kind, kind)
                }
            }
            _ => return Unknown,
        };
        // Fixed-point conversions read their destination
        self.set_f(b, to, vd, result);
        Next
    }

    // Moves between general and floating-point registers
    fn float_move(&mut self, b: &mut Builder, instr: u32) -> Outcome {
        let (load, kind, rt) = (bit(instr, 20), field(instr, 21, 3), field(instr, 12, 4));
        let vn = field(instr, 16, 4);
        if bit(instr, 8) {
            // One half of a double register
            let half = (kind & 1) as u64;
            if kind > 1 || field(instr, 5, 2) != 0 || bit(instr, 7) || rt == PC { return Unknown; }
            let reg = vn << 1 | half as u32;
            if load {
                let val = self.f(b, 32, reg);
                self.set(b, rt, val);
            } else {
                let val = self.r(b, rt);
                self.set_f(b, 32, reg, val);
            }
            return Next;
        }
        match (kind, load) {
            (0, _) if rt != PC => {
                let reg = vn << 1 | field(instr, 7, 1);
                if load {
                    let val = self.f(b, 32, reg);
                    self.set(b, rt, val);
                } else {
                    let val = self.r(b, rt);
                    self.set_f(b, 32, reg, val);
                }
            }
            // VMRS and VMSR
            (7, true) if vn == 1 && rt == PC => {
                match self.state.compared {
                    Some((raw, note)) => self.state.flags.adopt(b, raw, note),
                    None => {
                        let raw = b.get(CC_D);
                        self.state.flags.set_raw(b, raw);
                    }
                }
            }
            (7, true) if vn == 1 => b.helper(Helper {
                run: read_status, args: [rt as u64, 0, 0], reads: 1 << CC_D, writes: 1 << rt, addresses: 0, exact: false,
            }),
            (7, false) if vn == 1 && rt != PC => {
                self.state.compared = None;
                b.helper(Helper {
                    run: write_status, args: [rt as u64, 0, 0], reads: 1 << rt,
                    writes: 1 << CC_D | 1 << FPCR | 1 << FPSR | 1 << MODE, addresses: 0, exact: false,
                });
                // The code behind it may follow another rule for NaN
                b.jump(self.pc.wrapping_add(4) & mask(32), KEEP_MODE);
            }
            _ => return Unknown,
        }
        Next
    }

    // Everything behind the coprocessor opcodes, which both instruction sets share
    fn extension(&mut self, b: &mut Builder, instr: u32) -> Outcome {
        match (field(instr, 9, 3), field(instr, 25, 3), bit(instr, 24)) {
            (5, 6, _) => self.float_transfer(b, instr),
            (5, 7, false) => self.float(b, instr),
            _ => self.coprocessor(b, instr),
        }
    }

    // ---- A32 ----

    fn unconditional(&mut self, b: &mut Builder, instr: u32, next: u64) -> Outcome {
        match instr >> 25 & 7 {
            5 => {
                // BLX to Thumb code
                let offset = sext((instr as u64 & 0xFF_FFFF) << 2 | (field(instr, 24, 1) as u64) << 1, 26);
                self.link(b, next);
                self.thumb = true;
                b.set_c(MODE, self.mode_with(0));
                Follow(self.pc.wrapping_add(8).wrapping_add(offset) & mask(32))
            }
            // Barriers, and CLREX among them
            2 if instr & 0xFFFF_FF00 == 0xF57F_F000 => {
                match field(instr, 4, 4) {
                    1 => b.set_c(RESERVED, !0),
                    4..=6 => {}
                    _ => return Unknown,
                }
                Next
            }
            // PLD and PLI
            2 | 3 if bit(instr, 20) && field(instr, 12, 4) == 15 => Next,
            // CPS without a change of the mode, then SRS and RFE
            0 if self.kernel && instr & 0xFFF1_FE20 == 0xF100_0000 && bit(instr, 19) && !bit(instr, 17) => {
                self.change_interrupts(b, bit(instr, 18), field(instr, 6, 3))
            }
            4 if self.kernel => self.leave(b),
            _ => Unknown,
        }
    }

    fn a32(&mut self, b: &mut Builder, instr: u32, next: u64) -> Outcome {
        let reg = |low: u32| field(instr, low, 4);
        let (rn, rd, rs, rm) = (reg(16), reg(12), reg(8), reg(0));
        match instr >> 25 & 7 {
            0 if bit(instr, 4) && bit(instr, 7) => self.a32_extra(b, instr),
            0 | 1 if field(instr, 23, 2) == 2 && !bit(instr, 20) => self.a32_misc(b, instr),
            class @ (0 | 1) => {
                let (op, flags) = (field(instr, 21, 4), bit(instr, 20));
                let (y, carry) = if class == 1 { self.rotated(b, instr) } else if bit(instr, 4) {
                    if [rn, rd, rs, rm].contains(&PC) { return Unknown; }
                    let (x, by) = (self.r(b, rm), self.r(b, rs));
                    let logic = matches!(op, AND | EOR | TST | TEQ | ORR | MOV | BIC | MVN);
                    self.shift_by(b, x, field(instr, 5, 2), by, flags && logic)
                } else {
                    let x = self.r(b, rm);
                    self.shift(b, x, field(instr, 5, 2), field(instr, 7, 5))
                };
                self.data(b, op, flags, rd, rn, y, carry)
            }
            3 if bit(instr, 4) => self.a32_media(b, instr),
            class @ (2 | 3) => {
                let offset = if class == 2 { b.c(instr as u64 & 0xFFF) } else {
                    if rm == PC { return Unknown; }
                    let x = self.r(b, rm);
                    self.shift(b, x, field(instr, 5, 2), field(instr, 7, 5)).0
                };
                let before = bit(instr, 24);
                let at = Address { base: rn, before, up: bit(instr, 23), back: !before || bit(instr, 21) };
                self.transfer(b, bit(instr, 20), if bit(instr, 22) { 8 } else { 32 }, false, rd, at, offset)
            }
            4 if !bit(instr, 22) => {
                self.transfer_many(b, bit(instr, 20), rn, instr & 0xFFFF, bit(instr, 23), bit(instr, 24), bit(instr, 21))
            }
            5 => {
                let target = self.pc.wrapping_add(8).wrapping_add(sext((instr as u64 & 0xFF_FFFF) << 2, 26)) & mask(32);
                if bit(instr, 24) { self.link(b, next); }
                Follow(target)
            }
            7 if bit(instr, 24) => self.system_call(b, next),
            6 | 7 => self.extension(b, instr),
            _ => Unknown,
        }
    }

    // Multiplications, exclusive accesses, and transfers of halves and pairs
    fn a32_extra(&mut self, b: &mut Builder, instr: u32) -> Outcome {
        let reg = |low: u32| field(instr, low, 4);
        let (rn, rd, rs, rm) = (reg(16), reg(12), reg(8), reg(0));
        let kind = field(instr, 5, 2);
        if kind != 0 {
            let offset = if bit(instr, 22) { b.c((rs << 4 | rm) as u64) } else {
                if rm == PC { return Unknown; }
                self.r(b, rm)
            };
            let before = bit(instr, 24);
            let at = Address { base: rn, before, up: bit(instr, 23), back: !before || bit(instr, 21) };
            return match (bit(instr, 20), kind) {
                (load, 1) => self.transfer(b, load, 16, false, rd, at, offset),
                (true, _) => self.transfer(b, true, if kind == 2 { 8 } else { 16 }, true, rd, at, offset),
                (false, _) if rd & 1 == 0 => self.transfer_pair(b, kind == 2, rd, rd + 1, at, offset),
                _ => Unknown,
            };
        }
        if !bit(instr, 24) {
            let flags = bit(instr, 20);
            return match field(instr, 21, 3) {
                0 => self.multiply(b, flags, rn, rm, rs, None, false),
                1 => self.multiply(b, flags, rn, rm, rs, Some(rd), false),
                3 if !flags => self.multiply(b, false, rn, rm, rs, Some(rd), true),
                2 if !flags => self.multiply_long(b, false, false, true, true, rd, rn, rm, rs),
                op @ 4..=7 => self.multiply_long(b, flags, op >= 6, op & 1 != 0, false, rd, rn, rm, rs),
                _ => Unknown,
            };
        }
        if rn == PC { return Unknown; }
        let addr = self.r(b, rn);
        match field(instr, 20, 4) {
            op @ (0 | 4) => {
                // SWP and SWPB
                if rd == PC || rm == PC || rs != 0 { return Unknown; }
                let w = if op == 4 { 8 } else { 32 };
                let (old, new) = (b.load(w, addr), self.r(b, rm));
                b.store(w, addr, new);
                self.set(b, rd, old);
                Next
            }
            op @ 8..=15 if rs == 15 => {
                let w = [32, 64, 8, 16][(op as usize - 8) / 2];
                if op & 1 != 0 {
                    if w == 64 && rd & 1 != 0 { return Unknown; }
                    self.exclusive(b, w, None, rd, (rd + 1) & 15, addr)
                } else {
                    if w == 64 && rm & 1 != 0 { return Unknown; }
                    self.exclusive(b, w, Some(rd), rm, (rm + 1) & 15, addr)
                }
            }
            _ => Unknown,
        }
    }

    // Comparisons without the flag bit stand for these
    fn a32_misc(&mut self, b: &mut Builder, instr: u32) -> Outcome {
        let reg = |low: u32| field(instr, low, 4);
        let (rn, rd, rs, rm) = (reg(16), reg(12), reg(8), reg(0));
        let op = field(instr, 21, 2);
        if bit(instr, 25) {
            return match op {
                0 | 2 => self.move_half(b, op == 2, rd, rn << 12 | instr & 0xFFF),
                // Hints, among them WFI
                1 if rn == 0 && self.kernel && instr & 0xFF == 3 => self.leave(b),
                1 if rn == 0 => Next,
                1 => {
                    let (val, _) = self.rotated(b, instr);
                    self.write_state(b, val, rn)
                }
                _ => Unknown,
            };
        }
        if bit(instr, 7) {
            let (first, second) = (bit(instr, 5), bit(instr, 6));
            return match op {
                0 => self.dsp(b, media::HALVES, first, second, rn, rm, rs, Some(rd)),
                1 => self.dsp(b, media::WORD_HALF, false, second, rn, rm, rs, (!first).then_some(rd)),
                2 => self.dsp_long(b, 0, first, second, rd, rn, rm, rs),
                _ => self.dsp(b, media::HALVES, first, second, rn, rm, rs, None),
            };
        }
        match (field(instr, 4, 3), op) {
            (0, 0) => self.read_flags(b, rd),
            (0, 1) if rm != PC => {
                let val = self.r(b, rm);
                self.write_state(b, val, rn)
            }
            (0, 2) if self.kernel && rd != PC => {
                machine::call(b, machine::read_control, [SPSR, rd as u64, 0], 0, 1 << rd);
                Next
            }
            // ERET, HVC and SMC
            (6, 3) | (7, 2 | 3) if self.kernel => self.leave(b),
            // BX and BXJ
            (1 | 2, 1) => {
                let target = self.r(b, rm);
                self.go(b, target, true);
                Next
            }
            (1, 3) => self.leading_zeros(b, rd, rm),
            (3, 1) if rm != PC => {
                let target = self.r(b, rm);
                self.link(b, self.pc.wrapping_add(4));
                self.go(b, target, true);
                Next
            }
            (5, _) => self.saturating_add(b, [0, 2, 1, 3][op as usize], rd, rm, rn),
            (7, 1) => {
                b.stop(Stop::Breakpoint, 0);
                Next
            }
            _ => Unknown,
        }
    }

    fn a32_media(&mut self, b: &mut Builder, instr: u32) -> Outcome {
        let reg = |low: u32| field(instr, low, 4);
        let (rn, rd, rs, rm) = (reg(16), reg(12), reg(8), reg(0));
        let (op, kind) = (field(instr, 20, 5), field(instr, 5, 3));
        let turn = field(instr, 10, 2);
        let unsigned = op & 4 != 0;
        match (op, kind) {
            (0..=7, _) if rs == 15 => self.parallel(b, kind, op & 7, rd, rn, rm),
            (8, 0 | 2 | 4 | 6) => {
                if rm == PC { return Unknown; }
                let x = self.r(b, rm);
                let (y, _) = self.shift(b, x, if bit(instr, 6) { 2 } else { 0 }, field(instr, 7, 5));
                self.pack(b, bit(instr, 6), rd, rn, y)
            }
            (8, 5) if rs == 15 => self.select_bytes(b, rd, rn, rm),
            (8 | 10 | 11 | 12 | 14 | 15, 3) => self.extend(b, op & 3, unsigned, turn, rd, rn, rm),
            (10 | 11 | 14 | 15, 0 | 2 | 4 | 6) => {
                if rm == PC { return Unknown; }
                let x = self.r(b, rm);
                let (x, _) = self.shift(b, x, if bit(instr, 6) { 2 } else { 0 }, field(instr, 7, 5));
                let bits = field(instr, 16, 5) + !unsigned as u32;
                self.saturate(b, x, bits, unsigned, false, rd)
            }
            (10 | 14, 1) if rs == 15 && rm != PC => {
                let x = self.r(b, rm);
                self.saturate(b, x, rn + !unsigned as u32, unsigned, true, rd)
            }
            (11, 1) => self.reverse(b, 0, rd, rm),
            (11, 5) => self.reverse(b, 1, rd, rm),
            (15, 1) => self.reverse(b, 2, rd, rm),
            (15, 5) => self.reverse(b, 3, rd, rm),
            // The long multiplications name their registers in the other order
            (16, 0..=3) => {
                let kind = if kind & 2 != 0 { media::DUAL_SUBTRACT } else { media::DUAL_ADD };
                self.dsp(b, kind, bit(instr, 5), false, rn, rm, rs, (rd != PC).then_some(rd))
            }
            (17 | 19, 0) if rd == PC => self.divide(b, op == 17, rn, rm, rs),
            (20, 0..=3) => self.dsp_long(b, if kind & 2 != 0 { 2 } else { 1 }, bit(instr, 5), false, rd, rn, rm, rs),
            (21, 0 | 1) => self.dsp(b, media::TOP, bit(instr, 5), false, rn, rm, rs, (rd != PC).then_some(rd)),
            (21, 6 | 7) if rd != PC => self.dsp(b, media::TOP_SUBTRACT, bit(instr, 5), false, rn, rm, rs, Some(rd)),
            (24, 0) => self.dsp(b, media::DIFFERENCES, false, false, rn, rm, rs, (rd != PC).then_some(rd)),
            (26 | 27 | 30 | 31, 2 | 6) => {
                self.extract(b, op < 28, rd, rm, field(instr, 7, 5), field(instr, 16, 5) + 1)
            }
            (28 | 29, 0 | 4) => self.insert(b, rd, rm, field(instr, 7, 5), field(instr, 16, 5)),
            _ => Unknown,
        }
    }

    // ---- Thumb ----

    // Instructions of 16 bits. Most arithmetic sets the flags, except in IT blocks.
    fn t16(&mut self, b: &mut Builder, instr: u32, next: u64) -> Outcome {
        let flags = self.it == 0;
        let low = |at: u32| field(instr, at, 3);
        let immediate = instr & 0xFF;
        let plain = |base: u32| Address { base, before: true, up: true, back: false };
        match instr >> 11 {
            kind @ 0..=2 => {
                let x = self.r(b, low(3));
                let (y, carry) = self.shift(b, x, kind, field(instr, 6, 5));
                self.data(b, MOV, flags, low(0), 0, y, carry)
            }
            3 => {
                let y = if bit(instr, 10) { b.c(low(6) as u64) } else { self.r(b, low(6)) };
                self.data(b, if bit(instr, 9) { SUB } else { ADD }, flags, low(0), low(3), y, None)
            }
            kind @ 4..=7 => {
                let (reg, y) = (low(8), b.c(immediate as u64));
                let op = [MOV, CMP, ADD, SUB][kind as usize - 4];
                self.data(b, op, flags || op == CMP, reg, reg, y, None)
            }
            8 if !bit(instr, 10) => {
                let (rd, rm) = (low(0), low(3));
                let kind = field(instr, 6, 4);
                let y = self.r(b, rm);
                match kind {
                    2 | 3 | 4 | 7 => {
                        let x = self.r(b, rd);
                        let (val, carry) = self.shift_by(b, x, if kind == 7 { 3 } else { kind - 2 }, y, flags);
                        self.data(b, MOV, flags, rd, 0, val, carry)
                    }
                    9 => {
                        let zero = b.c(0);
                        self.data(b, RSB, flags, rd, rm, zero, None)
                    }
                    13 => self.multiply(b, flags, rd, rd, rm, None, false),
                    8 | 10 | 11 => self.data(b, kind, true, rd, rd, y, None),
                    _ => self.data(b, [AND, EOR, 0, 0, 0, ADC, SBC, 0, 0, 0, 0, 0, ORR, 0, BIC, MVN][kind as usize], flags, rd, rd, y, None),
                }
            }
            8 => {
                // Operations on all sixteen registers
                let (rd, rm) = (field(instr, 7, 1) << 3 | low(0), field(instr, 3, 4));
                let y = self.r(b, rm);
                match field(instr, 8, 2) {
                    0 => self.data(b, ADD, false, rd, rd, y, None),
                    1 => self.data(b, CMP, true, 0, rd, y, None),
                    2 => self.data(b, MOV, false, rd, 0, y, None),
                    _ => {
                        if bit(instr, 7) { self.link(b, next); }
                        self.go(b, y, true);
                        Next
                    }
                }
            }
            9 => {
                let offset = b.c(immediate as u64 * 4);
                self.transfer(b, true, 32, false, low(8), plain(PC), offset)
            }
            10 | 11 => {
                let offset = self.r(b, low(6));
                let (load, w, signed) = [
                    (false, 32, false), (false, 16, false), (false, 8, false), (true, 8, true),
                    (true, 32, false), (true, 16, false), (true, 8, false), (true, 16, true),
                ][field(instr, 9, 3) as usize];
                self.transfer(b, load, w, signed, low(0), plain(low(3)), offset)
            }
            kind @ 12..=17 => {
                let w = [32, 8, 16][(kind as usize - 12) / 2];
                let offset = b.c(field(instr, 6, 5) as u64 * w as u64 / 8);
                self.transfer(b, kind & 1 != 0, w, false, low(0), plain(low(3)), offset)
            }
            kind @ (18 | 19) => {
                let offset = b.c(immediate as u64 * 4);
                self.transfer(b, kind == 19, 32, false, low(8), plain(SP), offset)
            }
            kind @ (20 | 21) => {
                let base = self.base(b, if kind == 20 { PC } else { SP });
                let val = b.add_c(32, base, immediate as u64 * 4);
                self.set(b, low(8), val);
                Next
            }
            22 | 23 => self.t16_misc(b, instr),
            kind @ (24 | 25) => {
                // LDM moves its base unless it loads it
                let (load, base) = (kind == 25, low(8));
                self.transfer_many(b, load, base, immediate, true, false, !(load && bit(immediate, base)))
            }
            26 | 27 if field(instr, 8, 4) == 15 => self.system_call(b, next),
            28 => Follow(self.pc.wrapping_add(4).wrapping_add(sext((instr as u64 & 0x7FF) << 1, 12)) & mask(32)),
            _ => Unknown,
        }
    }

    fn t16_misc(&mut self, b: &mut Builder, instr: u32) -> Outcome {
        let low = |at: u32| field(instr, at, 3);
        match field(instr, 8, 4) {
            0 => {
                let y = b.c(field(instr, 0, 7) as u64 * 4);
                self.data(b, if bit(instr, 7) { SUB } else { ADD }, false, SP, SP, y, None)
            }
            // SXTH, SXTB, UXTH and UXTB
            2 => {
                let kind = field(instr, 6, 2);
                self.extend(b, if kind & 1 != 0 { 2 } else { 3 }, kind & 2 != 0, 0, low(0), PC, low(3))
            }
            4 | 5 => self.transfer_many(b, false, SP, instr & 0xFF | field(instr, 8, 1) << LR, false, true, true),
            12 | 13 => self.transfer_many(b, true, SP, instr & 0xFF | field(instr, 8, 1) << PC, true, false, true),
            10 if field(instr, 6, 2) != 2 => self.reverse(b, field(instr, 6, 2), low(0), low(3)),
            14 => {
                b.stop(Stop::Breakpoint, 0);
                Next
            }
            // Hints, among them WFI
            15 if self.kernel && instr == 0xBF30 => self.leave(b),
            15 if instr & 0xF == 0 => Next,
            // CPSIE and CPSID
            6 if self.kernel && instr & 0xE8 == 0x60 => self.change_interrupts(b, bit(instr, 4), instr & 7),
            _ => Unknown,
        }
    }

    fn t32(&mut self, b: &mut Builder, instr: u32, next: u64) -> Outcome {
        let reg = |low: u32| field(instr, low, 4);
        let (rn, rt, rd, rm) = (reg(16), reg(12), reg(8), reg(0));
        let kind = field(instr, 20, 7);
        match field(instr, 27, 2) {
            1 if kind & 0x64 == 0 => {
                let (load, back, list) = (bit(instr, 20), bit(instr, 21), instr & 0xFFFF);
                match field(instr, 23, 2) {
                    1 => self.transfer_many(b, load, rn, list, true, false, back),
                    2 => self.transfer_many(b, load, rn, list, false, true, back),
                    _ => Unknown,
                }
            }
            1 if kind & 0x64 == 4 => self.t32_pairs(b, instr),
            1 if kind & 0x60 == 0x20 => {
                let x = self.r(b, rm);
                let (shape, by) = (field(instr, 4, 2), field(instr, 12, 3) << 2 | field(instr, 6, 2));
                let op = field(instr, 21, 4);
                if op == 6 {
                    if bit(instr, 4) || bit(instr, 20) || rm == PC { return Unknown; }
                    let (y, _) = self.shift(b, x, shape, by);
                    return self.pack(b, shape == 2, rd, rn, y);
                }
                let (y, carry) = self.shift(b, x, shape, by);
                self.t32_data(b, op, bit(instr, 20), rd, rn, y, carry)
            }
            2 if !bit(instr, 15) && !bit(instr, 25) => {
                let (y, carry) = self.expanded(b, instr);
                self.t32_data(b, field(instr, 21, 4), bit(instr, 20), rd, rn, y, carry)
            }
            2 if !bit(instr, 15) => self.t32_plain(b, instr),
            2 => self.t32_branch(b, instr, next),
            3 if kind & 0x60 == 0 && kind & 0x71 != 0x10 => self.t32_transfer(b, instr),
            3 if kind & 0x70 == 0x20 => self.t32_registers(b, instr),
            3 if kind & 0x78 == 0x30 => {
                let (first, second) = (bit(instr, 5), bit(instr, 4));
                let addend = (rt != PC).then_some(rt);
                if field(instr, 6, 2) != 0 { return Unknown; }
                match (field(instr, 20, 3), field(instr, 4, 2)) {
                    (0, 0) => self.multiply(b, false, rd, rn, rm, addend, false),
                    (0, 1) => self.multiply(b, false, rd, rn, rm, Some(rt), true),
                    (1, _) => self.dsp(b, media::HALVES, first, second, rd, rn, rm, addend),
                    (2, 0 | 1) => self.dsp(b, media::DUAL_ADD, second, false, rd, rn, rm, addend),
                    (3, 0 | 1) => self.dsp(b, media::WORD_HALF, false, second, rd, rn, rm, addend),
                    (4, 0 | 1) => self.dsp(b, media::DUAL_SUBTRACT, second, false, rd, rn, rm, addend),
                    (5, 0 | 1) => self.dsp(b, media::TOP, second, false, rd, rn, rm, addend),
                    (6, 0 | 1) if rt != PC => self.dsp(b, media::TOP_SUBTRACT, second, false, rd, rn, rm, Some(rt)),
                    (7, 0) => self.dsp(b, media::DIFFERENCES, false, false, rd, rn, rm, addend),
                    _ => Unknown,
                }
            }
            3 if kind & 0x78 == 0x38 => {
                let (low, high) = (rt, rd);
                match (field(instr, 20, 3), field(instr, 4, 4)) {
                    (op @ (0 | 2 | 4 | 6), 0) => self.multiply_long(b, false, op & 2 == 0, op & 4 != 0, false, low, high, rn, rm),
                    (op @ (1 | 3), 15) if rt == PC => self.divide(b, op == 1, rd, rn, rm),
                    (4, 8..=11) => self.dsp_long(b, 0, bit(instr, 5), bit(instr, 4), low, high, rn, rm),
                    (op @ (4 | 5), 12 | 13) => self.dsp_long(b, op as u64 - 3, bit(instr, 4), false, low, high, rn, rm),
                    (6, 6) => self.multiply_long(b, false, false, true, true, low, high, rn, rm),
                    _ => Unknown,
                }
            }
            1 | 3 if kind & 0x40 != 0 && !bit(instr, 28) => self.extension(b, instr),
            _ => Unknown,
        }
    }

    // The operations of T32 have other numbers, and the program counter in place
    // of a register turns some of them into others
    fn t32_data(&mut self, b: &mut Builder, op: u32, flags: bool, rd: u32, rn: u32, y: Val, carry: Option<Val>) -> Outcome {
        let compares = rd == PC && flags;
        let op = match (op, rn == PC) {
            (0, _) if compares => TST,
            (4, _) if compares => TEQ,
            (8, _) if compares => CMN,
            (13, _) if compares => CMP,
            (0, _) => AND,
            (1, _) => BIC,
            (2, true) => MOV,
            (2, false) => ORR,
            (3, true) => MVN,
            (3, false) => ORN,
            (4, _) => EOR,
            (8, _) => ADD,
            (10, _) => ADC,
            (11, _) => SBC,
            (13, _) => SUB,
            (14, _) => RSB,
            _ => return Unknown,
        };
        if rd == PC && !compares || rn == PC && !matches!(op, MOV | MVN) { return Unknown; }
        self.data(b, op, flags, rd, rn, y, carry)
    }

    // Operations with a plain constant
    fn t32_plain(&mut self, b: &mut Builder, instr: u32) -> Outcome {
        let (rn, rd) = (field(instr, 16, 4), field(instr, 8, 4));
        let twelve = field(instr, 26, 1) << 11 | field(instr, 12, 3) << 8 | instr & 0xFF;
        let (by, last) = (field(instr, 12, 3) << 2 | field(instr, 6, 2), field(instr, 0, 5));
        match field(instr, 20, 5) {
            op @ (0 | 10) => {
                if rd == PC { return Unknown; }
                let base = self.base(b, rn);
                let val = if op == 0 { b.add_c(32, base, twelve as u64) } else { b.add_c(32, base, (twelve as u64).wrapping_neg()) };
                if rd == SP && rn == SP { self.move_sp(b, SP, val); }
                self.set(b, rd, val);
                Next
            }
            op @ (4 | 12) => self.move_half(b, op == 12, rd, rn << 12 | twelve),
            op @ (16 | 18 | 24 | 26) => {
                if rn == PC || bit(instr, 5) { return Unknown; }
                let unsigned = op >= 24;
                let x = self.r(b, rn);
                if op & 2 != 0 && by == 0 { return self.saturate(b, x, (instr & 0xF) + !unsigned as u32, unsigned, true, rd); }
                let (x, _) = self.shift(b, x, if op & 2 != 0 { 2 } else { 0 }, by);
                self.saturate(b, x, last + !unsigned as u32, unsigned, false, rd)
            }
            op @ (20 | 28) => self.extract(b, op == 20, rd, rn, by, last + 1),
            22 => self.insert(b, rd, rn, by, last),
            _ => Unknown,
        }
    }

    fn t32_branch(&mut self, b: &mut Builder, instr: u32, next: u64) -> Outcome {
        let (sign, first, second) = (field(instr, 26, 1), field(instr, 13, 1), field(instr, 11, 1));
        if !bit(instr, 14) && !bit(instr, 12) {
            let op = field(instr, 20, 7);
            if self.m_profile && matches!(op, 0x38 | 0x3E) {
                let (number, write) = (instr & 0xFF, op == 0x38);
                // The flags and the number of the interrupt share a register
                if write && number < 4 {
                    let val = self.r(b, field(instr, 16, 4));
                    return self.write_flags(b, val, field(instr, 10, 2));
                }
                let (read, write) = ((!write).then(|| field(instr, 8, 4)), write.then(|| field(instr, 16, 4)));
                return self.special_register(b, number, read, write);
            }
            return match op {
                // MSR and MRS
                0x38 if field(instr, 16, 4) != PC => {
                    let val = self.r(b, field(instr, 16, 4));
                    self.write_state(b, val, field(instr, 8, 4))
                }
                0x3E => self.read_flags(b, field(instr, 8, 4)),
                0x3F if self.kernel && field(instr, 8, 4) != PC => {
                    let rd = field(instr, 8, 4);
                    machine::call(b, machine::read_control, [SPSR, rd as u64, 0], 0, 1 << rd);
                    Next
                }
                // Returns from exceptions, HVC and SMC
                0x3D | 0x7E | 0x7F if self.kernel => self.leave(b),
                // CPS without a change of the mode, and WFI
                0x3A if self.kernel && bit(instr, 10) && !bit(instr, 8) => {
                    self.change_interrupts(b, bit(instr, 9), field(instr, 5, 3))
                }
                0x3A if self.kernel && instr & 0x7FF == 3 => self.leave(b),
                // Hints and barriers
                0x3A if field(instr, 8, 3) == 0 => Next,
                0x3B => {
                    match field(instr, 4, 4) {
                        2 => b.set_c(RESERVED, !0),
                        4..=6 => {}
                        _ => return Unknown,
                    }
                    Next
                }
                _ => Unknown,
            };
        }
        // Two bits of the distance hide behind the sign
        let top = (sign << 2 | (first ^ sign ^ 1) << 1 | (second ^ sign ^ 1)) as u64;
        let offset = sext(top << 22 | (field(instr, 16, 10) as u64) << 12 | (instr as u64 & 0x7FF) << 1, 25);
        if !bit(instr, 14) { return Follow(self.pc.wrapping_add(4).wrapping_add(offset) & mask(32)); }
        self.link(b, next);
        if bit(instr, 12) { return Follow(self.pc.wrapping_add(4).wrapping_add(offset) & mask(32)); }
        // BLX to A32 code
        self.thumb = false;
        b.set_c(MODE, self.mode_with(0));
        Follow((self.pc.wrapping_add(4) & !3).wrapping_add(offset & !3) & mask(32))
    }

    // LDRD, STRD, exclusive accesses and jump tables
    fn t32_pairs(&mut self, b: &mut Builder, instr: u32) -> Outcome {
        let reg = |low: u32| field(instr, low, 4);
        let (rn, rt, second, rm) = (reg(16), reg(12), reg(8), reg(0));
        let load = bit(instr, 20);
        let offset = b.c((instr as u64 & 0xFF) * 4);
        if bit(instr, 24) || bit(instr, 21) {
            let at = Address { base: rn, before: bit(instr, 24), up: bit(instr, 23), back: bit(instr, 21) };
            return self.transfer_pair(b, load, rt, second, at, offset);
        }
        if !bit(instr, 23) {
            if rn == PC { return Unknown; }
            let base = self.r(b, rn);
            let addr = b.add(32, base, offset);
            return self.exclusive(b, 32, (!load).then_some(second), rt, PC, addr);
        }
        match field(instr, 4, 4) {
            half @ (0 | 1) if load => {
                // TBB and TBH jump ahead by an entry of a table
                if rm == PC { return Unknown; }
                let base = self.r(b, rn);
                let index = self.r(b, rm);
                let index = b.shl(32, index, half as u64);
                let addr = b.add(32, base, index);
                let entry = b.load(if half == 1 { 16 } else { 8 }, addr);
                let distance = b.shl(32, entry, 1);
                let target = b.add_c(32, distance, self.ahead());
                b.jump_to(target);
                Next
            }
            size @ (4 | 5 | 7) if rn != PC => {
                let addr = self.r(b, rn);
                self.exclusive(b, 8 << (size - 4), (!load).then_some(rm), rt, second, addr)
            }
            _ => Unknown,
        }
    }

    fn t32_transfer(&mut self, b: &mut Builder, instr: u32) -> Outcome {
        let (rn, rt, rm) = (field(instr, 16, 4), field(instr, 12, 4), field(instr, 0, 4));
        let (load, signed, size) = (bit(instr, 20), bit(instr, 24), field(instr, 21, 2));
        if size == 3 || signed && (!load || size == 2) { return Unknown; }
        let (at, offset) = if rn == PC {
            if !load { return Unknown; }
            (Address { base: PC, before: true, up: bit(instr, 23), back: false }, b.c(instr as u64 & 0xFFF))
        } else if bit(instr, 23) {
            (Address { base: rn, before: true, up: true, back: false }, b.c(instr as u64 & 0xFFF))
        } else if field(instr, 6, 6) == 0 {
            if rm == PC { return Unknown; }
            let x = self.r(b, rm);
            (Address { base: rn, before: true, up: true, back: false }, b.shl(32, x, field(instr, 4, 2) as u64))
        } else if bit(instr, 11) && (bit(instr, 10) || bit(instr, 8)) {
            let at = Address { base: rn, before: bit(instr, 10), up: bit(instr, 9), back: bit(instr, 8) };
            (at, b.c(instr as u64 & 0xFF))
        } else {
            return Unknown;
        };
        // PLD and PLI
        if rt == PC && size != 2 { return if load && !at.back { Next } else { Unknown }; }
        self.transfer(b, load, 8 << size, signed, rt, at, offset)
    }

    // Shifts by registers, extensions, and packed arithmetic
    fn t32_registers(&mut self, b: &mut Builder, instr: u32) -> Outcome {
        let (rn, rd, rm) = (field(instr, 16, 4), field(instr, 8, 4), field(instr, 0, 4));
        let (op, kind) = (field(instr, 20, 4), field(instr, 4, 4));
        if field(instr, 12, 4) != 15 { return Unknown; }
        match (op, kind) {
            (0..=7, 0) => {
                if [rn, rd, rm].contains(&PC) { return Unknown; }
                let (x, by, flags) = (self.r(b, rn), self.r(b, rm), op & 1 != 0);
                let (val, carry) = self.shift_by(b, x, op >> 1, by, flags);
                self.data(b, MOV, flags, rd, 0, val, carry)
            }
            (0..=5, 8..=15) => self.extend(b, [3, 0, 2][op as usize / 2], op & 1 != 0, kind & 3, rd, rn, rm),
            (8..=15, 0..=7) => {
                let operation = match op & 7 { 0 => 4, 1 => 0, 2 => 1, 4 => 7, 5 => 3, 6 => 2, _ => return Unknown };
                let variant = match kind { 0..=2 => kind + 1, 4..=6 => kind + 1, _ => return Unknown };
                self.parallel(b, operation, variant, rd, rn, rm)
            }
            (8, 8..=11) => self.saturating_add(b, kind & 3, rd, rm, rn),
            (9, 8..=11) if rn == rm => self.reverse(b, kind & 3, rd, rm),
            (10, 8) => self.select_bytes(b, rd, rn, rm),
            (11, 8) if rn == rm => self.leading_zeros(b, rd, rm),
            _ => Unknown,
        }
    }

    // ---- Everything around an instruction ----

    // Linux maps a page with a few functions at the top of the address space, for
    // programs that must run on every ARM processor
    fn kernel_helper(&mut self, b: &mut Builder, pc: u64) -> bool {
        if !matches!(pc, 0xFFFF_0FA0 | 0xFFFF_0FC0 | 0xFFFF_0FE0) { return false; }
        b.begin(pc);
        match pc {
            0xFFFF_0FC0 => {
                // Compare the word at r2 with r0, and replace it with r1
                let (expected, new, addr) = (self.r(b, 0), self.r(b, 1), self.r(b, 2));
                let old = b.load(32, addr);
                let same = b.alu(Code::Eq, 32, old, expected);
                let val = b.select(same, new, old);
                b.store(32, addr, val);
                let result = b.flip(same);
                self.state.flags.logic(b, result, Some(same));
                self.set(b, 0, result);
            }
            0xFFFF_0FE0 => {
                let val = b.get(TLS);
                self.set(b, 0, val);
            }
            _ => {}
        }
        let back = self.r(b, LR);
        self.go(b, back, true);
        true
    }

    fn run(&mut self, b: &mut Builder, instr: u32, size: u64, next: u64) -> Outcome {
        match (self.thumb, size) {
            (false, _) if instr >> 28 == 15 => self.unconditional(b, instr, next),
            (false, _) => self.a32(b, instr, next),
            (true, 2) => self.t16(b, instr, next),
            _ => self.t32(b, instr, next),
        }
    }

    // Condition of a branch that reports both ways to the coverage map, and its
    // target
    fn branch(&mut self, instr: u32, size: u64, outer: u32) -> Option<(u32, u64)> {
        let ahead = self.ahead();
        match (self.thumb, size) {
            (false, _) if instr >> 24 & 15 == 10 && instr >> 28 < 14 => {
                Some((instr >> 28, ahead.wrapping_add(sext((instr as u64 & 0xFF_FFFF) << 2, 26)) & mask(32)))
            }
            (true, 2) if instr >> 12 == 13 && field(instr, 8, 4) < 14 => {
                Some((field(instr, 8, 4), ahead.wrapping_add(sext((instr as u64 & 0xFF) << 1, 9)) & mask(32)))
            }
            (true, 2) if instr >> 11 == 28 && outer < 14 => {
                Some((outer, ahead.wrapping_add(sext((instr as u64 & 0x7FF) << 1, 12)) & mask(32)))
            }
            (true, 4) if instr & 0xF800_D000 == 0xF000_8000 && field(instr, 23, 3) != 7 => {
                let top = field(instr, 26, 1) << 2 | field(instr, 11, 1) << 1 | field(instr, 13, 1);
                let offset = (top << 18 | field(instr, 16, 6) << 12 | (instr & 0x7FF) << 1) as u64;
                Some((field(instr, 22, 4), ahead.wrapping_add(sext(offset, 21)) & mask(32)))
            }
            _ => None,
        }
    }
}

impl FrontEnd for Arm {
    fn size(&self) -> usize { self.size }

    fn lift(&mut self, emu: &Emulator, b: &mut Builder, pc: u64) -> Result<u64, EmuExit> {
        self.pc = pc;
        if !self.kernel && self.kernel_helper(b, pc) { return Ok(pc); }
        // Processors of the M profile only run Thumb code
        if self.m_profile && !self.thumb { return Err(EmuExit::ExecFault(crate::mmu::VirtAddr(pc as usize))); }
        let (instr, size) = if self.thumb {
            let first = fetch(emu, pc, 2)? as u32;
            if first >> 11 >= 0x1D { (first << 16 | fetch(emu, pc.wrapping_add(2), 2)? as u32, 4) } else { (first, 2) }
        } else {
            (fetch(emu, pc, 4)? as u32, 4)
        };
        b.begin(pc);
        self.size = size as usize;
        let next = pc.wrapping_add(size) & mask(32);

        // IT makes the next one to four instructions conditional
        if self.thumb && size == 2 && instr >> 8 == 0xBF && instr & 0xF != 0 {
            self.it = instr as u8;
            b.set_c(MODE, self.mode_with(self.it));
            return Ok(next);
        }
        // CBZ and CBNZ
        if self.thumb && size == 2 && instr & 0xF500 == 0xB100 {
            let x = self.r(b, instr & 7);
            let cond = b.alu_c(if bit(instr, 11) { Code::Ne } else { Code::Eq }, 32, x, 0);
            let distance = (field(instr, 9, 1) << 6 | field(instr, 3, 5) << 1) as u64;
            let test = b.value_profile.then(|| Equality { w: 32, x, y: b.c(0), gate: None });
            b.branch_on(cond, pc.wrapping_add(4 + distance) & mask(32), next, test);
            return Ok(next);
        }

        let inside = self.it != 0;
        let after = if self.it & 7 == 0 { 0 } else { self.it & 0xE0 | self.it << 1 & 0x1F };
        let cond = if !self.thumb { instr >> 28 } else if inside { (self.it >> 4) as u32 } else { 14 };
        if let Some((cond, target)) = self.branch(instr, size, cond) {
            let holds = self.state.flags.holds(b, cond);
            // BEQ and BNE
            let test = (cond >> 1 == 0 && b.value_profile).then(|| self.state.flags.equality(b));
            if inside { b.set_c(MODE, self.mode_with(after)); }
            b.branch_on(holds, target, next, test);
            self.it = after;
            return Ok(next);
        }

        let mut merged = None;
        if cond < 14 {
            let state = self.state;
            let holds = self.state.flags.holds(b, cond);
            let before = self.state;
            let mark = b.mark();
            let outcome = self.run(b, instr, size, next);
            if outcome == Next && b.is_pure(&mark) && self.state == before {
                b.merge(holds, &mark);
                merged = Some(outcome);
            } else {
                // Start over, and skip the instruction if the condition fails
                b.cancel();
                self.state = state;
                let holds = self.state.flags.holds(b, cond);
                let fails = b.flip(holds);
                b.skip(fails, next, self.mode_with(after));
            }
        }
        if inside { b.set_c(MODE, self.mode_with(after)); }
        let outcome = match merged {
            Some(outcome) => outcome,
            None => self.run(b, instr, size, next),
        };
        self.it = after;
        match outcome {
            Next => Ok(next),
            Follow(target) => Ok(target),
            Unknown => {
                b.cancel();
                b.stop(Stop::Illegal, instr as u64);
                Ok(next)
            }
        }
    }

    fn mode(&self) -> u64 { self.mode_with(self.it) }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn constants_expand() {
        let front = Arm::new(&Emulator::new(crate::arch::Arch::Arm, 0x10_0000, crate::mmu::UninitMode::Off), 0);
        let mut b = Builder::new(32);
        b.begin(0);
        let (val, carry) = front.rotated(&mut b, 0x4FF);
        assert_eq!((b.constant(val), carry.and_then(|c| b.constant(c))), (Some(0xFF00_0000), Some(1)));
        for (code, expected) in [(0x00AB, 0xAB), (0x10AB, 0x00AB_00AB), (0x20AB, 0xAB00_AB00), (0x30AB, 0xABAB_ABAB), (0x4000, 0x8000_0000)] {
            let (val, _) = front.expanded(&mut b, code);
            assert_eq!(b.constant(val), Some(expected));
        }
    }
}
