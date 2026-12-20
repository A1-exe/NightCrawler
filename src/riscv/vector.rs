// Vector instructions: V 1.0, Zvbb, Zvbc, Zvfh, Zvfbfmin and Zvfbfwma, with
// VLEN = 128. The vector cryptography instructions live in crypto.rs.
//
// Each instruction runs as a loop over its active elements. Inactive and tail
// elements keep their old values, which the specification allows for both the
// "agnostic" and "undisturbed" policies.

use crate::coverage::Mode;
use crate::riscv::crypto::brev8;
use crate::emu::{EmuExit, Emulator};
use crate::riscv::{clmul, Register};
use crate::riscv::float::{arith, fused, sign_inject, Arith};
use crate::mmu::{Undefined, VirtAddr};
use crate::softfloat::{self as sf, Env, Format, Round};
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

// Vector register size in bytes
pub const VLENB: usize = 16;

const VILL: u64 = 1 << 63;

#[derive(Clone)]
pub struct VectorState {
    pub regs: [u8; 32 * VLENB],
    pub vl: u64,
    pub vtype: u64,
    pub vstart: u64,
    // Fixed-point rounding mode and saturation flag
    pub vxrm: u8,
    pub vxsat: bool,

    // Undefined bits of each register (see taint.rs)
    pub undefined: [u8; 32 * VLENB],
    // Whether the current instruction must keep track of undefined bits
    tracking: Option<Tracking>,
    // Undefined bits that the instruction read since it last wrote an element
    pending: Pending,
}

// How undefined bits travel from the elements that an instruction reads to the
// next one that it writes
#[derive(Clone, Copy)]
struct Tracking {
    // Bits keep their position. Otherwise one undefined bit spoils an element.
    exact: bool,
    // Every element depends on all earlier ones
    cumulative: bool,
    // The instruction compares integers for equality
    equality: bool,
    // Undefined bits of the scalar operand
    scalar: u64,
}

// An atomic, because reads happen through shared references. Only one thread
// ever uses it.
struct Pending(AtomicU64);

impl Clone for Pending {
    fn clone(&self) -> Self { Self(AtomicU64::new(self.0.load(Relaxed))) }
}

impl VectorState {
    pub fn new() -> Self {
        Self {
            regs: [0; 32 * VLENB], vl: 0, vtype: VILL, vstart: 0, vxrm: 0, vxsat: false,
            undefined: [0; 32 * VLENB], tracking: None, pending: Pending(AtomicU64::new(0)),
        }
    }

    fn pending(&self) -> u64 { self.pending.0.load(Relaxed) }
    fn set_pending(&self, bits: u64) { self.pending.0.store(bits, Relaxed) }
    #[cold]
    fn note(&self, bits: u64) { self.set_pending(self.pending() | bits) }

    // Forget what earlier elements read
    fn next_element(&self) {
        if self.tracking.is_some_and(|t| !t.cumulative) { self.set_pending(0); }
    }

    fn undefined_element(&self, reg: usize, i: usize, size: usize) -> u64 {
        let at = reg * VLENB + i * size;
        let mut bytes = [0; 8];
        bytes[..size].copy_from_slice(&self.undefined[at..at + size]);
        u64::from_le_bytes(bytes)
    }

    fn set_undefined(&mut self, reg: usize, i: usize, size: usize, bits: u64) {
        let at = reg * VLENB + i * size;
        self.undefined[at..at + size].copy_from_slice(&bits.to_le_bytes()[..size]);
    }

    fn undefined_mask_bit(&self, reg: usize, i: usize) -> bool {
        self.undefined[reg * VLENB + i / 8] >> (i % 8) & 1 != 0
    }

    // Record the state of an element that the instruction just wrote
    #[cold]
    fn finish_element(&mut self, tracking: Tracking, reg: usize, i: usize, size: usize) {
        let bits = self.pending();
        self.set_undefined(reg, i, size, if tracking.exact || bits == 0 { bits } else { !0 });
        self.next_element();
    }

    #[cold]
    fn finish_mask_bit(&mut self, reg: usize, i: usize) {
        let undefined = (self.pending() != 0) as u8;
        let byte = &mut self.undefined[reg * VLENB + i / 8];
        *byte = *byte & !(1 << (i % 8)) | undefined << (i % 8);
        self.next_element();
    }

    // Set vtype, and vl to the requested length or the largest one that fits.
    // Reserved values make the configuration invalid.
    pub fn set_type(&mut self, vtype: u64, vl: u64) {
        self.vtype = vtype;
        let (sew, lmul) = (self.sew(), self.lmul());
        // A fractional group must still hold a whole element
        if vtype >> 8 != 0 || sew > 3 || lmul == -4 || sew > 3 + lmul.min(0) {
            self.vtype = VILL;
            self.vl = 0;
        } else {
            self.vl = vl.min(vlmax(sew, lmul) as u64);
        }
    }

    // log2 of the element width in bytes
    fn sew(&self) -> i32 {
        (self.vtype >> 3 & 0b111) as i32
    }

    // The same, or None while vtype is invalid
    pub fn element_size_log2(&self) -> Option<i32> {
        (self.vtype & VILL == 0).then(|| self.sew())
    }

    // log2 of the register group size
    pub fn lmul(&self) -> i32 {
        (self.vtype as i32 & 0b111) << 29 >> 29
    }

    // Read element `i`, `size` bytes wide, of the group that starts at `reg`
    #[inline(always)]
    pub fn get(&self, reg: usize, i: usize, size: usize) -> u64 {
        if self.tracking.is_some() { self.note(self.undefined_element(reg, i, size)); }
        let at = reg * VLENB + i * size;
        let bytes = &self.regs[at..at + size];
        match size {
            1 => bytes[0] as u64,
            2 => u16::from_le_bytes(bytes.try_into().unwrap()) as u64,
            4 => u32::from_le_bytes(bytes.try_into().unwrap()) as u64,
            _ => u64::from_le_bytes(bytes.try_into().unwrap()),
        }
    }

    #[inline(always)]
    pub fn set(&mut self, reg: usize, i: usize, size: usize, val: u64) {
        let at = reg * VLENB + i * size;
        self.regs[at..at + size].copy_from_slice(&val.to_le_bytes()[..size]);
        if let Some(tracking) = self.tracking { self.finish_element(tracking, reg, i, size); }
    }

    fn mask_bit(&self, reg: usize, i: usize) -> bool {
        if self.tracking.is_some() && self.undefined_mask_bit(reg, i) { self.note(!0); }
        self.regs[reg * VLENB + i / 8] >> (i % 8) & 1 != 0
    }

    fn set_mask_bit(&mut self, reg: usize, i: usize, val: bool) {
        let byte = &mut self.regs[reg * VLENB + i / 8];
        *byte = *byte & !(1 << (i % 8)) | (val as u8) << (i % 8);
        if self.tracking.is_some() { self.finish_mask_bit(reg, i); }
    }
}

// Sign-extend an element of `size` bytes
#[inline(always)]
fn sext(val: u64, size: usize) -> i64 {
    let shift = 64 - 8 * size as u32;
    (val << shift) as i64 >> shift
}

// Keep the low `size` bytes
#[inline(always)]
fn trunc(val: u64, size: usize) -> u64 {
    val & (!0 >> (64 - 8 * size as u32))
}

fn float_format(size: usize) -> Option<Format> {
    Some(match size {
        2 => sf::H,
        4 => sf::S,
        8 => sf::D,
        _ => return None,
    })
}

// Shift right by `shift` and round according to vxrm
fn round_off(val: i128, shift: u32, vxrm: u8) -> i128 {
    if shift == 0 {
        return val;
    }
    let half = val >> (shift - 1) & 1;
    let below = val & ((1 << (shift - 1)) - 1);
    let kept = val >> shift;
    kept + match vxrm {
        /* Round to nearest, ties up */ 0 => half,
        /* Round to nearest, ties to even */ 1 => half & ((below != 0) as i128 | kept & 1),
        /* Round down */ 2 => 0,
        /* Round to odd */ _ => !kept & 1 & (half != 0 || below != 0) as i128,
    }
}

// One decoded OP-V instruction together with the configuration it runs under
#[derive(Clone, Copy)]
struct Op {
    funct6: u32,
    unmasked: bool,
    vd: usize,
    vs1: usize,
    vs2: usize,
    // Operand forms: vector-vector, vector-scalar or vector-immediate
    form: Form,
    // Scalar operand or sign-extended immediate
    scalar: u64,
    size: usize, // Element size in bytes
    lmul: i32,   // log2 of the group size
    vl: usize,
    vstart: usize,
    vlmax: usize,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Form { Vector, Scalar, Immediate }

impl Op {
    fn bits(&self) -> u32 { 8 * self.size as u32 }

    // Check that `reg` may start a group of 2^lmul registers
    fn group(&self, reg: usize, lmul: i32) -> Option<()> {
        (lmul <= 3 && (lmul <= 0 || reg % (1 << lmul) == 0)).then_some(())
    }

    // Check the groups of an instruction whose operands all have the same width.
    // A masked instruction must not overwrite its own mask.
    fn check(&self, vd: bool, vs1: bool, vs2: bool) -> Option<()> {
        if vd {
            self.group(self.vd, self.lmul)?;
            self.check_mask_overlap()?;
        }
        if vs1 && self.form == Form::Vector { self.source(self.vs1, self.lmul)?; }
        if vs2 { self.source(self.vs2, self.lmul)?; }
        Some(())
    }

    // Check a source group. A masked instruction already reads v0 as a mask, so
    // it cannot read it as data too.
    fn source(&self, reg: usize, lmul: i32) -> Option<()> {
        self.group(reg, lmul)?;
        (self.unmasked || reg != 0).then_some(())
    }

    // Check a source group whose elements are narrower or wider than those of
    // the destination. `vd_lmul` is None for a mask destination.
    fn resized_source(&self, reg: usize, lmul: i32, vd_lmul: Option<i32>) -> Option<()> {
        self.source(reg, lmul)?;
        overlap_allowed(self.vd, vd_lmul, reg, lmul).then_some(())
    }

    // Widening multiply-adds also read vd. No register may supply elements of two
    // widths, so vd must stay clear of both sources.
    fn check_wide_accumulate(&self) -> Option<()> {
        let clear = |reg| disjoint(self.vd, self.lmul + 1, reg, self.lmul);
        (clear(self.vs2) && (self.form != Form::Vector || clear(self.vs1))).then_some(())
    }

    // Check an instruction that compares vs2 with vs1 and writes a mask. Like
    // QEMU, this accepts a masked comparison that reads v0 as data. The
    // specification reserves it, but its meaning is clear.
    fn check_compare(&self) -> Option<()> {
        let source = |reg| {
            self.group(reg, self.lmul)?;
            overlap_allowed(self.vd, None, reg, self.lmul).then_some(())
        };
        source(self.vs2)?;
        if self.form == Form::Vector { source(self.vs1)?; }
        Some(())
    }

    fn check_mask_overlap(&self) -> Option<()> {
        (self.unmasked || self.vd != 0).then_some(())
    }

    // Check that elements of twice the width exist
    fn check_wide(&self) -> Option<()> {
        (self.size < 8 && self.lmul < 3).then_some(())
    }
}

impl Emulator {
    #[inline(always)]
    fn active(&self, op: &Op, i: usize) -> bool {
        op.unmasked || self.vector.mask_bit(0, i)
    }

    // First source operand of element `i`
    #[inline(always)]
    fn src1(&self, op: &Op, i: usize) -> u64 {
        match op.form {
            Form::Vector => self.vector.get(op.vs1, i, op.size),
            _ => self.scalar(op),
        }
    }

    // The scalar or immediate operand, cut to the element size
    #[inline(always)]
    fn scalar(&self, op: &Op) -> u64 {
        if let Some(tracking) = self.vector.tracking { self.vector.note(trunc(tracking.scalar, op.size)); }
        trunc(op.scalar, op.size)
    }

    // Write f(i) to each active element, `size` bytes wide
    #[inline(always)]
    fn each(&mut self, op: &Op, size: usize, mut f: impl FnMut(&mut Self, usize) -> u64) {
        for i in op.vstart..op.vl {
            self.vector.next_element();
            if self.active(op, i) {
                let val = f(self, i);
                self.vector.set(op.vd, i, size, val);
            } else if self.vector.tracking.is_some() && self.vector.pending() != 0 {
                // An undefined mask bit leaves open whether the element changes
                self.vector.set_undefined(op.vd, i, size, !0);
            }
        }
    }

    // Apply f(vs2[i], vs1[i]) to each active element, zero-extended
    #[inline(always)]
    fn map2(&mut self, op: &Op, mut f: impl FnMut(&mut Self, u64, u64) -> u64) -> Option<()> {
        op.check(true, true, true)?;
        self.each(op, op.size, |emu, i| {
            let (a, b) = (emu.vector.get(op.vs2, i, op.size), emu.src1(op, i));
            f(emu, a, b)
        });
        Some(())
    }

    // Like `map2`, with sign-extended operands
    #[inline(always)]
    fn map2_signed(&mut self, op: &Op, mut f: impl FnMut(&mut Self, i64, i64) -> i64) -> Option<()> {
        self.map2(op, |emu, a, b| f(emu, sext(a, op.size), sext(b, op.size)) as u64)
    }

    // Record the operands of a comparison in pieces of 8 bytes. Compilers turn
    // memcmp with a constant length into vector comparisons.
    fn trace_compare(&mut self, op: &Op) {
        let pc = self.reg(Register::Pc);
        let per_piece = 8 / op.size;
        for start in (op.vstart..op.vl).step_by(per_piece) {
            let (mut a, mut b) = (0, 0);
            for i in start..op.vl.min(start + per_piece) {
                let shift = 8 * op.size * (i - start);
                a |= self.vector.get(op.vs2, i, op.size) << shift;
                b |= self.src1(op, i) << shift;
            }
            self.coverage.compare(pc, a, b);
        }
        // These reads belong to no element of the result
        self.vector.set_pending(0);
    }

    // Write the mask f(vs2[i], vs1[i]) for each active element
    #[inline(always)]
    fn compare(&mut self, op: &Op, mut f: impl FnMut(&mut Self, u64, u64) -> bool) -> Option<()> {
        op.check_compare()?;
        if self.coverage.mode == Mode::Trace { self.trace_compare(op); }
        for i in op.vstart..op.vl {
            if self.active(op, i) {
                let (a, b) = (self.vector.get(op.vs2, i, op.size), self.src1(op, i));
                let val = f(self, a, b);
                if self.vector.tracking.is_some_and(|t| t.equality) && (a ^ b) & !self.vector.pending() != 0 {
                    self.vector.set_pending(0); // One defined difference decides
                }
                self.vector.set_mask_bit(op.vd, i, val);
            }
        }
        Some(())
    }

    // Apply f to operands extended to twice the width. `wide_vs2` marks the .W
    // forms, whose second operand already has that width.
    #[inline(always)]
    fn widen(&mut self, op: &Op, signed2: bool, signed1: bool, wide_vs2: bool,
             mut f: impl FnMut(&mut Self, usize, u64, u64) -> u64) -> Option<()> {
        op.check_wide()?;
        op.group(op.vd, op.lmul + 1)?;
        op.check_mask_overlap()?;
        if wide_vs2 {
            op.source(op.vs2, op.lmul + 1)?;
            if op.form == Form::Vector && !disjoint(op.vs2, op.lmul + 1, op.vs1, op.lmul) { return None; }
        } else {
            op.resized_source(op.vs2, op.lmul, Some(op.lmul + 1))?;
        }
        if op.form == Form::Vector { op.resized_source(op.vs1, op.lmul, Some(op.lmul + 1))?; }
        let extend = |val: u64, signed: bool| if signed { sext(val, op.size) as u64 } else { val };
        self.each(op, 2 * op.size, |emu, i| {
            let a = match wide_vs2 {
                true => emu.vector.get(op.vs2, i, 2 * op.size),
                false => extend(emu.vector.get(op.vs2, i, op.size), signed2),
            };
            let b = extend(emu.src1(op, i), signed1);
            f(emu, i, a, b)
        });
        Some(())
    }

    // Narrowing shift of a double-width vs2. f receives the wide value, its sign
    // extension and the shift amount.
    #[inline(always)]
    fn narrow(&mut self, op: &Op, mut f: impl FnMut(&mut Self, u64, i64, u32) -> u64) -> Option<()> {
        op.check_wide()?;
        op.resized_source(op.vs2, op.lmul + 1, Some(op.lmul))?;
        op.check(true, true, false)?;
        if op.form == Form::Vector && !disjoint(op.vs2, op.lmul + 1, op.vs1, op.lmul) { return None; }
        self.each(op, op.size, |emu, i| {
            let wide = emu.vector.get(op.vs2, i, 2 * op.size);
            let shift = emu.src1(op, i) as u32 & (2 * op.bits() - 1);
            f(emu, wide, sext(wide, 2 * op.size), shift)
        });
        Some(())
    }

    // Clamp to the range of a signed or unsigned element, recording saturation
    fn saturate(&mut self, val: i128, bits: u32, signed: bool) -> u64 {
        let (min, max) = match signed {
            true => (-(1i128 << (bits - 1)), (1i128 << (bits - 1)) - 1),
            false => (0, (1i128 << bits) - 1),
        };
        let clamped = val.clamp(min, max);
        self.vector.vxsat |= clamped != val;
        clamped as u64
    }

    // Fold the active elements of vs2 into element 0 of vs1. `wide` selects an
    // accumulator of twice the element width.
    fn reduce(&mut self, op: &Op, wide: bool, mut f: impl FnMut(&mut Self, u64, u64) -> u64) -> Option<()> {
        op.group(op.vs2, op.lmul)?;
        if op.vstart != 0 || (wide && op.size == 8) { return None; }
        if op.vl == 0 { return Some(()); }
        let size = op.size << wide as usize;
        let mut acc = self.vector.get(op.vs1, 0, size);
        for i in 0..op.vl {
            if self.active(op, i) {
                let val = self.vector.get(op.vs2, i, op.size);
                acc = f(self, acc, val);
            }
        }
        self.vector.set(op.vd, 0, size, acc);
        Some(())
    }

    pub fn exec_vector(&mut self, instr: u32) -> Result<(), EmuExit> {
        self.try_vector(instr).ok_or_else(|| self.illegal(instr))
    }

    fn try_vector(&mut self, instr: u32) -> Option<()> {
        let reg = |lo: u32| (instr >> lo & 0b11111) as usize;
        let category = instr >> 12 & 0b111;
        if category == 0b111 {
            return self.set_vl(instr);
        }
        let v = &self.vector;
        let funct6 = instr >> 26;
        let vs1 = reg(15);
        let whole_move = category == 0b011 && funct6 == 0b100111;
        if v.vtype & VILL != 0 && !whole_move {
            return None;
        }
        let (form, scalar) = match category {
            /* OPIVV, OPFVV, OPMVV */ 0b000..=0b010 => (Form::Vector, 0),
            /* OPIVI */ 0b011 => (Form::Immediate, ((vs1 as i64) << 59 >> 59) as u64),
            /* OPIVX, OPMVX */ 0b100 | 0b110 => (Form::Scalar, self.reg(Register::from(vs1 as u32))),
            /* OPFVF */ _ => (Form::Scalar, 0), // `float_vector` reads the register
        };
        let op = Op {
            funct6,
            unmasked: instr >> 25 & 1 != 0,
            vd: reg(7),
            vs1,
            vs2: reg(20),
            form,
            scalar,
            size: 1 << v.sew(),
            lmul: v.lmul(),
            vl: v.vl as usize,
            vstart: v.vstart as usize,
            vlmax: vlmax(v.sew(), v.lmul()),
        };
        match category {
            0b000 | 0b011 | 0b100 => self.integer_vector(&op)?,
            0b010 | 0b110 => self.multiply_vector(&op)?,
            _ => self.float_vector(&op)?,
        }
        self.vector.vstart = 0;
        Some(())
    }

    // VSETVLI, VSETIVLI and VSETVL
    fn set_vl(&mut self, instr: u32) -> Option<()> {
        let rd = Register::from(instr >> 7 & 0b11111);
        let rs1 = Register::from(instr >> 15 & 0b11111);
        let immediate_avl = instr >> 30 == 0b11;
        let vtype = if instr >> 31 == 0 {
            (instr >> 20 & 0x7ff) as u64
        } else if immediate_avl {
            (instr >> 20 & 0x3ff) as u64
        } else if instr >> 25 == 0b1000000 {
            self.reg(Register::from(instr >> 20 & 0b11111))
        } else {
            return None;
        };

        let length = if immediate_avl {
            rs1 as u64
        } else if rs1 != Register::Zero {
            self.reg(rs1)
        } else if rd != Register::Zero {
            u64::MAX
        } else {
            self.vector.vl
        };
        self.vector.set_type(vtype, length);
        self.vector.vstart = 0;
        self.set_reg(rd, self.vector.vl);
        Some(())
    }

    // OPIVV, OPIVX and OPIVI
    fn integer_vector(&mut self, op: &Op) -> Option<()> {
        use Form::*;
        let (size, bits) = (op.size, op.bits());
        let shift_mask = bits as u64 - 1;
        let vxrm = self.vector.vxrm;

        match (op.funct6, op.form) {
            /* VADD */ (0b000000, _) => self.map2(op, |_, a, b| a.wrapping_add(b)),
            /* VSUB */ (0b000010, Vector | Scalar) => self.map2(op, |_, a, b| a.wrapping_sub(b)),
            /* VRSUB */ (0b000011, Scalar | Immediate) => self.map2(op, |_, a, b| b.wrapping_sub(a)),
            /* VANDN */ (0b000001, Vector | Scalar) => self.map2(op, |_, a, b| a & !b),
            /* VMINU */ (0b000100, Vector | Scalar) => self.map2(op, |_, a, b| a.min(b)),
            /* VMIN */ (0b000101, Vector | Scalar) => self.map2_signed(op, |_, a, b| a.min(b)),
            /* VMAXU */ (0b000110, Vector | Scalar) => self.map2(op, |_, a, b| a.max(b)),
            /* VMAX */ (0b000111, Vector | Scalar) => self.map2_signed(op, |_, a, b| a.max(b)),
            /* VAND */ (0b001001, _) => self.map2(op, |_, a, b| a & b),
            /* VOR */ (0b001010, _) => self.map2(op, |_, a, b| a | b),
            /* VXOR */ (0b001011, _) => self.map2(op, |_, a, b| a ^ b),

            (0b001100, _) => {
                // VRGATHER
                op.check(true, true, true)?;
                self.check_no_overlap(op, op.lmul, op.lmul)?;
                let index = unsigned_imm(op).scalar;
                self.each(op, size, |emu, i| {
                    let from = if op.form == Vector { emu.vector.get(op.vs1, i, size) } else { index };
                    if from < op.vlmax as u64 { emu.vector.get(op.vs2, from as usize, size) } else { 0 }
                });
                Some(())
            }
            (0b001110, Vector) => {
                // VRGATHEREI16
                op.check(true, false, true)?;
                let index_lmul = op.lmul + 1 - self.vector.sew();
                if index_lmul < -3 { return None; }
                op.source(op.vs1, index_lmul)?;
                self.check_no_overlap(op, op.lmul, index_lmul)?;
                if size != 2 && !disjoint(op.vs1, index_lmul, op.vs2, op.lmul) { return None; }
                self.each(op, size, |emu, i| {
                    let from = emu.vector.get(op.vs1, i, 2) as usize;
                    if from < op.vlmax { emu.vector.get(op.vs2, from, size) } else { 0 }
                });
                Some(())
            }
            (0b001110, _) => {
                // VSLIDEUP
                op.check(true, false, true)?;
                self.check_no_overlap(op, op.lmul, 0)?;
                let offset = unsigned_imm(op).scalar.min(op.vl as u64) as usize;
                let op = Op { vstart: op.vstart.max(offset), ..*op };
                self.each(&op, size, |emu, i| emu.vector.get(op.vs2, i - offset, size));
                Some(())
            }
            (0b001111, Scalar | Immediate) => {
                // VSLIDEDOWN
                op.check(true, false, true)?;
                let offset = unsigned_imm(op).scalar;
                self.each(op, size, |emu, i| match offset.checked_add(i as u64) {
                    Some(from) if from < op.vlmax as u64 => emu.vector.get(op.vs2, from as usize, size),
                    _ => 0,
                });
                Some(())
            }

            // Carry operations read v0 as a carry input, not as a mask
            (0b010000 | 0b010010, _) if !op.unmasked => {
                // VADC, VSBC
                if op.funct6 == 0b010010 && op.form == Immediate { return None; }
                op.check_mask_overlap()?;
                let subtract = op.funct6 == 0b010010;
                let all = Op { unmasked: true, ..*op };
                all.check(true, true, true)?;
                self.each(&all, size, |emu, i| {
                    let (a, b) = (emu.vector.get(op.vs2, i, size), emu.src1(op, i));
                    let carry = emu.vector.mask_bit(0, i) as u64;
                    if subtract { a.wrapping_sub(b).wrapping_sub(carry) } else { a.wrapping_add(b).wrapping_add(carry) }
                });
                Some(())
            }
            (0b010001 | 0b010011, _) => {
                // VMADC, VMSBC
                if op.funct6 == 0b010011 && op.form == Immediate { return None; }
                op.check_compare()?;
                for i in op.vstart..op.vl {
                    let (a, b) = (self.vector.get(op.vs2, i, size) as u128, self.src1(op, i) as u128);
                    let carry = (!op.unmasked && self.vector.mask_bit(0, i)) as u128;
                    let out = if op.funct6 == 0b010011 { a < b + carry } else { (a + b + carry) >> bits != 0 };
                    self.vector.set_mask_bit(op.vd, i, out);
                }
                Some(())
            }

            (0b010111, _) => {
                // VMERGE, or VMV.V when unmasked
                op.check(true, true, !op.unmasked)?;
                if op.unmasked && op.vs2 != 0 { return None; }
                let all = Op { unmasked: true, ..*op };
                self.each(&all, size, |emu, i| {
                    if op.unmasked || emu.vector.mask_bit(0, i) { emu.src1(op, i) } else { emu.vector.get(op.vs2, i, size) }
                });
                Some(())
            }

            /* VMSEQ */ (0b011000, _) => self.compare(op, |_, a, b| a == b),
            /* VMSNE */ (0b011001, _) => self.compare(op, |_, a, b| a != b),
            /* VMSLTU */ (0b011010, Vector | Scalar) => self.compare(op, |_, a, b| a < b),
            /* VMSLT */ (0b011011, Vector | Scalar) => self.compare(op, |_, a, b| sext(a, size) < sext(b, size)),
            /* VMSLEU */ (0b011100, _) => self.compare(op, |_, a, b| a <= b),
            /* VMSLE */ (0b011101, _) => self.compare(op, |_, a, b| sext(a, size) <= sext(b, size)),
            /* VMSGTU */ (0b011110, Scalar | Immediate) => self.compare(op, |_, a, b| a > b),
            /* VMSGT */ (0b011111, Scalar | Immediate) => self.compare(op, |_, a, b| sext(a, size) > sext(b, size)),

            /* VSADDU */ (0b100000, _) => self.map2(op, |emu, a, b| emu.saturate(a as i128 + b as i128, bits, false)),
            /* VSADD */ (0b100001, _) => {
                self.map2(op, |emu, a, b| emu.saturate(sext(a, size) as i128 + sext(b, size) as i128, bits, true))
            }
            /* VSSUBU */ (0b100010, Vector | Scalar) => {
                self.map2(op, |emu, a, b| emu.saturate(a as i128 - b as i128, bits, false))
            }
            /* VSSUB */ (0b100011, Vector | Scalar) => {
                self.map2(op, |emu, a, b| emu.saturate(sext(a, size) as i128 - sext(b, size) as i128, bits, true))
            }

            /* VROR */ (0b010100, _) => self.rotate_right(op, 0),
            // The immediate form stores bit 5 of the rotate amount in funct6
            /* VROR.VI */ (0b010101, Immediate) => self.rotate_right(op, 32),
            /* VROL */ (0b010101, _) => self.map2(op, |_, a, b| {
                let shift = (b & shift_mask) as u32;
                if shift == 0 { a } else { a << shift | a >> (bits - shift) }
            }),

            /* VSLL */ (0b100101, _) => self.map2(&unsigned_imm(op), |_, a, b| a << (b & shift_mask)),
            /* VSRL */ (0b101000, _) => self.map2(&unsigned_imm(op), |_, a, b| a >> (b & shift_mask)),
            /* VSRA */ (0b101001, _) => {
                self.map2(&unsigned_imm(op), |_, a, b| (sext(a, size) >> (b & shift_mask)) as u64)
            }
            /* VSSRL */ (0b101010, _) => self.map2(&unsigned_imm(op), |_, a, b| {
                round_off(a as i128, (b & shift_mask) as u32, vxrm) as u64
            }),
            /* VSSRA */ (0b101011, _) => self.map2(&unsigned_imm(op), |_, a, b| {
                round_off(sext(a, size) as i128, (b & shift_mask) as u32, vxrm) as u64
            }),

            (0b100111, Immediate) => {
                // VMV<nr>R.V copies whole registers, whatever vl says
                let count = (op.scalar & 0b11111) as usize + 1;
                if !op.unmasked || !count.is_power_of_two() || count > 8 { return None; }
                if op.vd % count != 0 || op.vs2 % count != 0 { return None; }
                let skip = op.vstart * op.size;
                let (from, to) = (op.vs2 * VLENB, op.vd * VLENB);
                if skip < count * VLENB {
                    self.vector.regs.copy_within(from + skip..from + count * VLENB, to + skip);
                    self.vector.undefined.copy_within(from + skip..from + count * VLENB, to + skip);
                }
                Some(())
            }
            /* VSMUL */ (0b100111, _) => self.map2_signed(op, |emu, a, b| {
                emu.saturate(round_off(a as i128 * b as i128, bits - 1, vxrm), bits, true) as i64
            }),

            /* VNSRL */ (0b101100, _) => self.narrow(&unsigned_imm(op), |_, a, _, shift| a >> shift),
            /* VNSRA */ (0b101101, _) => self.narrow(&unsigned_imm(op), |_, _, a, shift| (a >> shift) as u64),
            /* VNCLIPU */ (0b101110, _) => self.narrow(&unsigned_imm(op), |emu, a, _, shift| {
                emu.saturate(round_off(a as i128, shift, vxrm), bits, false)
            }),
            /* VNCLIP */ (0b101111, _) => self.narrow(&unsigned_imm(op), |emu, _, a, shift| {
                emu.saturate(round_off(a as i128, shift, vxrm), bits, true)
            }),

            (0b110000 | 0b110001, Vector) => {
                // VWREDSUMU, VWREDSUM
                let signed = op.funct6 & 1 != 0;
                self.reduce(op, true, |_, acc, val| {
                    acc.wrapping_add(if signed { sext(val, size) as u64 } else { val })
                })
            }
            /* VWSLL */ (0b110101, _) => {
                let mask = 2 * bits as u64 - 1;
                self.widen(&unsigned_imm(op), false, false, false, |_, _, a, b| a << (b & mask))
            }
            _ => None,
        }
    }

    fn rotate_right(&mut self, op: &Op, extra: u64) -> Option<()> {
        let bits = op.bits();
        let op = if op.form == Form::Immediate {
            Op { scalar: op.scalar & 0b11111 | extra, ..*op }
        } else {
            *op
        };
        self.map2(&op, |_, a, b| {
            let shift = b as u32 & (bits - 1);
            if shift == 0 { a } else { a >> shift | a << (bits - shift) }
        })
    }

    // Permutations read vs2 out of order, so vd must not overlap a source group
    fn check_no_overlap(&self, op: &Op, vs2_lmul: i32, vs1_lmul: i32) -> Option<()> {
        let clear = |reg, lmul| disjoint(op.vd, op.lmul, reg, lmul);
        (clear(op.vs2, vs2_lmul) && (op.form != Form::Vector || clear(op.vs1, vs1_lmul))).then_some(())
    }

    // OPMVV and OPMVX
    fn multiply_vector(&mut self, op: &Op) -> Option<()> {
        use Form::*;
        let (size, bits) = (op.size, op.bits());
        let vxrm = self.vector.vxrm;
        // Multiply-add with the operands (vs2, vs1, vd), truncated by `set`
        macro_rules! accumulate {
            ($f:expr) => {{
                op.check(true, true, true)?;
                self.each(op, size, |emu, i| {
                    let (a, b) = (emu.vector.get(op.vs2, i, size), emu.src1(op, i));
                    let d = emu.vector.get(op.vd, i, size);
                    $f(a, b, d)
                });
                Some(())
            }};
        }
        macro_rules! widen_accumulate {
            ($signed2:expr, $signed1:expr) => {{
                op.check_wide_accumulate()?;
                self.widen(op, $signed2, $signed1, false, |emu, i, a, b| {
                    a.wrapping_mul(b).wrapping_add(emu.vector.get(op.vd, i, 2 * size))
                })
            }};
        }

        match (op.funct6, op.form) {
            /* VREDSUM */ (0b000000, Vector) => self.reduce(op, false, |_, a, b| a.wrapping_add(b)),
            /* VREDAND */ (0b000001, Vector) => self.reduce(op, false, |_, a, b| a & b),
            /* VREDOR */ (0b000010, Vector) => self.reduce(op, false, |_, a, b| a | b),
            /* VREDXOR */ (0b000011, Vector) => self.reduce(op, false, |_, a, b| a ^ b),
            /* VREDMINU */ (0b000100, Vector) => self.reduce(op, false, |_, a, b| a.min(b)),
            /* VREDMIN */ (0b000101, Vector) => self.reduce(op, false, |_, a, b| sext(a, size).min(sext(b, size)) as u64),
            /* VREDMAXU */ (0b000110, Vector) => self.reduce(op, false, |_, a, b| a.max(b)),
            /* VREDMAX */ (0b000111, Vector) => self.reduce(op, false, |_, a, b| sext(a, size).max(sext(b, size)) as u64),

            /* VAADDU */ (0b001000, _) => self.map2(op, |_, a, b| round_off(a as i128 + b as i128, 1, vxrm) as u64),
            /* VAADD */ (0b001001, _) => self.map2_signed(op, |_, a, b| round_off(a as i128 + b as i128, 1, vxrm) as i64),
            /* VASUBU */ (0b001010, _) => self.map2(op, |_, a, b| round_off(a as i128 - b as i128, 1, vxrm) as u64),
            /* VASUB */ (0b001011, _) => self.map2_signed(op, |_, a, b| round_off(a as i128 - b as i128, 1, vxrm) as i64),

            /* VCLMUL */ (0b001100, _) if size == 8 => self.map2(op, |_, a, b| clmul(a, b) as u64),
            /* VCLMULH */ (0b001101, _) if size == 8 => self.map2(op, |_, a, b| (clmul(a, b) >> 64) as u64),

            /* VSLIDE1UP, VSLIDE1DOWN */ (0b001110 | 0b001111, Scalar) => self.slide1(op),

            (0b010000, Vector) => self.mask_to_scalar(op),
            (0b010000, _) => {
                // VMV.S.X
                if op.vs2 != 0 || !op.unmasked { return None; }
                if op.vstart < op.vl {
                    let val = self.scalar(op);
                    self.vector.set(op.vd, 0, size, val);
                }
                Some(())
            }
            (0b010010, Vector) => self.unary_vector(op),
            (0b010100, Vector) => self.mask_unary(op),

            (0b010111, Vector) => {
                // VCOMPRESS
                if !op.unmasked || op.vstart != 0 { return None; }
                op.check(true, false, true)?;
                self.check_no_overlap(op, op.lmul, 0)?;
                let mut to = 0;
                for i in 0..op.vl {
                    if self.vector.mask_bit(op.vs1, i) {
                        let val = self.vector.get(op.vs2, i, size);
                        self.vector.set(op.vd, to, size, val);
                        to += 1;
                    }
                }
                Some(())
            }

            (0b011000..=0b011111, Vector) => {
                // Mask logic
                if !op.unmasked { return None; }
                let logic = |a: bool, b: bool| match op.funct6 & 0b111 {
                    /* VMANDN */ 0b000 => a & !b,
                    /* VMAND */ 0b001 => a & b,
                    /* VMOR */ 0b010 => a | b,
                    /* VMXOR */ 0b011 => a ^ b,
                    /* VMORN */ 0b100 => a | !b,
                    /* VMNAND */ 0b101 => !(a & b),
                    /* VMNOR */ 0b110 => !(a | b),
                    /* VMXNOR */ _ => a == b,
                };
                for i in op.vstart..op.vl {
                    let (a, b) = (self.vector.mask_bit(op.vs2, i), self.vector.mask_bit(op.vs1, i));
                    let out = logic(a, b);
                    if self.vector.tracking.is_some() && self.vector.pending() != 0 {
                        // The result stays defined if no undefined input changes it
                        let flip_a = self.vector.undefined_mask_bit(op.vs2, i);
                        let flip_b = self.vector.undefined_mask_bit(op.vs1, i);
                        let same = logic(a ^ flip_a, b) == out && logic(a, b ^ flip_b) == out
                            && logic(a ^ flip_a, b ^ flip_b) == out;
                        if same { self.vector.set_pending(0); }
                    }
                    self.vector.set_mask_bit(op.vd, i, out);
                }
                Some(())
            }

            /* VDIVU */ (0b100000, _) => self.map2(op, |_, a, b| a.checked_div(b).unwrap_or(!0)),
            /* VDIV */ (0b100001, _) => self.map2_signed(op, |_, a, b| if b == 0 { -1 } else { a.wrapping_div(b) }),
            /* VREMU */ (0b100010, _) => self.map2(op, |_, a, b| a.checked_rem(b).unwrap_or(a)),
            /* VREM */ (0b100011, _) => self.map2_signed(op, |_, a, b| if b == 0 { a } else { a.wrapping_rem(b) }),
            /* VMULHU */ (0b100100, _) => self.map2(op, |_, a, b| (a as u128 * b as u128 >> bits) as u64),
            /* VMUL */ (0b100101, _) => self.map2(op, |_, a, b| a.wrapping_mul(b)),
            /* VMULHSU */ (0b100110, _) => self.map2(op, |_, a, b| (sext(a, size) as i128 * b as i128 >> bits) as u64),
            /* VMULH */ (0b100111, _) => self.map2_signed(op, |_, a, b| (a as i128 * b as i128 >> bits) as i64),

            /* VMADD */ (0b101001, _) => accumulate!(|a: u64, b: u64, d: u64| d.wrapping_mul(b).wrapping_add(a)),
            /* VNMSUB */ (0b101011, _) => accumulate!(|a: u64, b: u64, d: u64| a.wrapping_sub(d.wrapping_mul(b))),
            /* VMACC */ (0b101101, _) => accumulate!(|a: u64, b: u64, d: u64| d.wrapping_add(a.wrapping_mul(b))),
            /* VNMSAC */ (0b101111, _) => accumulate!(|a: u64, b: u64, d: u64| d.wrapping_sub(a.wrapping_mul(b))),

            // Bit 2 selects the .W forms, bit 1 subtraction, bit 0 signedness
            (0b110000..=0b110111, _) => {
                let signed = op.funct6 & 1 != 0;
                let subtract = op.funct6 & 2 != 0;
                self.widen(op, signed, signed, op.funct6 & 4 != 0, |_, _, a, b| {
                    if subtract { a.wrapping_sub(b) } else { a.wrapping_add(b) }
                })
            }
            /* VWMULU */ (0b111000, _) => self.widen(op, false, false, false, |_, _, a, b| a.wrapping_mul(b)),
            /* VWMULSU */ (0b111010, _) => self.widen(op, true, false, false, |_, _, a, b| a.wrapping_mul(b)),
            /* VWMUL */ (0b111011, _) => self.widen(op, true, true, false, |_, _, a, b| a.wrapping_mul(b)),
            /* VWMACCU */ (0b111100, _) => widen_accumulate!(false, false),
            /* VWMACC */ (0b111101, _) => widen_accumulate!(true, true),
            /* VWMACCUS */ (0b111110, Scalar) => widen_accumulate!(true, false),
            /* VWMACCSU */ (0b111111, _) => widen_accumulate!(false, true),
            _ => None,
        }
    }

    // VSLIDE1UP and VSLIDE1DOWN, for integer and floating-point scalars
    fn slide1(&mut self, op: &Op) -> Option<()> {
        op.check(true, false, true)?;
        let up = op.funct6 & 1 == 0;
        if up { self.check_no_overlap(op, op.lmul, 0)?; }
        self.each(op, op.size, |emu, i| match (up, i) {
            (true, 0) => emu.scalar(op),
            (true, _) => emu.vector.get(op.vs2, i - 1, op.size),
            (false, _) if i == op.vl - 1 => emu.scalar(op),
            (false, _) => emu.vector.get(op.vs2, i + 1, op.size),
        });
        Some(())
    }

    // VMV.X.S, VCPOP.M and VFIRST.M
    fn mask_to_scalar(&mut self, op: &Op) -> Option<()> {
        let rd = Register::from(op.vd as u32);
        let result = match op.vs1 {
            0b00000 if op.unmasked => sext(self.vector.get(op.vs2, 0, op.size), op.size) as u64,
            0b10000 | 0b10001 => {
                if op.vstart != 0 { return None; }
                let mut set = (0..op.vl).filter(|&i| self.active(op, i) && self.vector.mask_bit(op.vs2, i));
                if op.vs1 == 0b10000 { set.count() as u64 } else { set.next().map_or(!0, |i| i as u64) }
            }
            _ => return None,
        };
        self.set_reg(rd, result);
        Some(())
    }

    // VZEXT, VSEXT and the unary operations of Zvbb
    fn unary_vector(&mut self, op: &Op) -> Option<()> {
        let (size, bits) = (op.size, op.bits());
        if let 0b00010..=0b00111 = op.vs1 {
            let shrink = 4 - (op.vs1 as i32 >> 1); // log2 of the width ratio
            let from = op.size >> shrink;
            if from == 0 || op.lmul - shrink < -3 { return None; }
            op.check(true, false, false)?;
            op.resized_source(op.vs2, op.lmul - shrink, Some(op.lmul))?;
            self.each(op, size, |emu, i| {
                let val = emu.vector.get(op.vs2, i, from);
                if op.vs1 & 1 != 0 { sext(val, from) as u64 } else { val }
            });
            return Some(());
        }
        let f: fn(u64, u32) -> u64 = match op.vs1 {
            /* VBREV8 */ 0b01000 => |a, _| brev8(a),
            /* VREV8 */ 0b01001 => |a, bits| a.swap_bytes() >> (64 - bits),
            /* VBREV */ 0b01010 => |a, bits| a.reverse_bits() >> (64 - bits),
            /* VCLZ */ 0b01100 => |a, bits| (a.leading_zeros() - (64 - bits)) as u64,
            /* VCTZ */ 0b01101 => |a, bits| a.trailing_zeros().min(bits) as u64,
            /* VCPOP.V */ 0b01110 => |a, _| a.count_ones() as u64,
            _ => return None,
        };
        op.check(true, false, true)?;
        self.each(op, size, |emu, i| f(emu.vector.get(op.vs2, i, size), bits));
        Some(())
    }

    // VMSBF, VMSOF, VMSIF, VIOTA and VID
    fn mask_unary(&mut self, op: &Op) -> Option<()> {
        match op.vs1 {
            0b00001..=0b00011 => {
                op.check_mask_overlap()?;
                if op.vstart != 0 || op.vd == op.vs2 { return None; }
                let mut found = false;
                for i in 0..op.vl {
                    if !self.active(op, i) { continue; }
                    let first = !found && self.vector.mask_bit(op.vs2, i);
                    found |= first;
                    let out = match op.vs1 {
                        /* VMSBF */ 0b00001 => !found,
                        /* VMSOF */ 0b00010 => first,
                        /* VMSIF */ _ => !found || first,
                    };
                    self.vector.set_mask_bit(op.vd, i, out);
                }
                Some(())
            }
            0b10000 => {
                // VIOTA
                op.check(true, false, false)?;
                if op.vstart != 0 { return None; }
                let mut count = 0;
                self.each(op, op.size, |emu, i| {
                    let val = count;
                    count += emu.vector.mask_bit(op.vs2, i) as u64;
                    val
                });
                Some(())
            }
            0b10001 if op.vs2 == 0 => {
                // VID
                op.check(true, false, false)?;
                self.each(op, op.size, |_, i| i as u64);
                Some(())
            }
            _ => None,
        }
    }

    // OPFVV and OPFVF
    fn float_vector(&mut self, op: &Op) -> Option<()> {
        use Form::*;
        // Conversions between bytes and half precision accept 8-bit elements
        if op.funct6 == 0b010010 && op.form == Vector {
            return self.convert_vector(op);
        }
        let f = float_format(op.size)?;
        let size = op.size;
        let op = &Op {
            scalar: if op.form == Scalar { self.freg(f, op.vs1) } else { 0 },
            ..*op
        };
        // An invalid dynamic rounding mode makes every instruction illegal
        let mut env = self.float_env(0b111)?;

        macro_rules! map {
            ($g:expr) => { self.map2(op, |_, a, b| $g(a, b, &mut env)) };
        }
        macro_rules! compare {
            ($g:expr) => { self.compare(op, |_, a, b| $g(a, b, &mut env)) };
        }
        // Fused operations on (vs2, vs1, vd) compute ±(x * y) ± z
        macro_rules! fused {
            ($order:expr, $neg_product:expr, $neg_addend:expr) => {{
                op.check(true, true, true)?;
                self.each(op, size, |emu, i| {
                    let (a, b) = (emu.vector.get(op.vs2, i, size), emu.src1(op, i));
                    let d = emu.vector.get(op.vd, i, size);
                    let (x, y, z) = $order(a, b, d);
                    fused(f, x, y, z, $neg_product, $neg_addend, &mut env)
                });
                Some(())
            }};
        }
        let multiply_vd = |a: u64, b: u64, d: u64| (d, b, a);
        let accumulate_vd = |a: u64, b: u64, d: u64| (a, b, d);

        let result = match (op.funct6, op.form) {
            /* VFADD */ (0b000000, _) => map!(|a, b, e: &mut Env| arith(f, Arith::Add, a, b, e)),
            /* VFSUB */ (0b000010, _) => map!(|a, b, e: &mut Env| arith(f, Arith::Sub, a, b, e)),
            /* VFRSUB */ (0b100111, Scalar) => map!(|a, b, e: &mut Env| arith(f, Arith::Sub, b, a, e)),
            /* VFMUL */ (0b100100, _) => map!(|a, b, e: &mut Env| arith(f, Arith::Mul, a, b, e)),
            /* VFDIV */ (0b100000, _) => map!(|a, b, e: &mut Env| arith(f, Arith::Div, a, b, e)),
            /* VFRDIV */ (0b100001, Scalar) => map!(|a, b, e: &mut Env| arith(f, Arith::Div, b, a, e)),
            /* VFMIN */ (0b000100, _) => map!(|a, b, e: &mut Env| sf::min_max(f, a, b, false, false, e)),
            /* VFMAX */ (0b000110, _) => map!(|a, b, e: &mut Env| sf::min_max(f, a, b, true, false, e)),
            /* VFSGNJ, VFSGNJN, VFSGNJX */ (0b001000..=0b001010, _) => {
                let kind = op.funct6 & 0b11;
                map!(|a, b, _: &mut Env| sign_inject(f, kind, a, b))
            }

            /* VFREDUSUM, VFREDOSUM */ (0b000001 | 0b000011, Vector) => {
                self.reduce(op, false, |_, acc, val| arith(f, Arith::Add, acc, val, &mut env))
            }
            /* VFREDMIN, VFREDMAX */ (0b000101 | 0b000111, Vector) => {
                let max = op.funct6 & 2 != 0;
                self.reduce(op, false, |_, acc, val| sf::min_max(f, acc, val, max, false, &mut env))
            }
            /* VFWREDUSUM, VFWREDOSUM */ (0b110001 | 0b110011, Vector) => {
                let wide = float_format(2 * size)?;
                self.reduce(op, true, |_, acc, val| {
                    let val = sf::convert(f, wide, val, &mut env);
                    arith(wide, Arith::Add, acc, val, &mut env)
                })
            }

            /* VFSLIDE1UP, VFSLIDE1DOWN */ (0b001110 | 0b001111, Scalar) => self.slide1(op),

            (0b010000, Vector) => {
                // VFMV.F.S
                if op.vs1 != 0 || !op.unmasked { return None; }
                let val = self.vector.get(op.vs2, 0, size);
                self.set_freg(f, op.vd, val);
                Some(())
            }
            (0b010000, _) => {
                // VFMV.S.F
                if op.vs2 != 0 || !op.unmasked { return None; }
                if op.vstart < op.vl {
                    let val = self.scalar(op);
                    self.vector.set(op.vd, 0, size, val);
                }
                Some(())
            }
            (0b010011, Vector) => {
                let g: fn(Format, u64, &mut Env) -> u64 = match op.vs1 {
                    /* VFSQRT */ 0b00000 => sf::sqrt,
                    /* VFRSQRT7 */ 0b00100 => sf::rsqrt7,
                    /* VFREC7 */ 0b00101 => sf::recip7,
                    /* VFCLASS */ 0b10000 => |f, a, _| sf::classify(f, a),
                    _ => return None,
                };
                op.check(true, false, true)?;
                self.each(op, size, |emu, i| g(f, emu.vector.get(op.vs2, i, size), &mut env));
                Some(())
            }
            (0b010111, Scalar) => {
                // VFMERGE.VFM, or VFMV.V.F when unmasked
                op.check(true, false, !op.unmasked)?;
                if op.unmasked && op.vs2 != 0 { return None; }
                let all = Op { unmasked: true, ..*op };
                self.each(&all, size, |emu, i| {
                    if op.unmasked || emu.vector.mask_bit(0, i) { emu.scalar(op) } else { emu.vector.get(op.vs2, i, size) }
                });
                Some(())
            }

            /* VMFEQ */ (0b011000, _) => compare!(|a, b, e: &mut Env| sf::eq(f, a, b, e)),
            /* VMFLE */ (0b011001, _) => compare!(|a, b, e: &mut Env| sf::le(f, a, b, true, e)),
            /* VMFLT */ (0b011011, _) => compare!(|a, b, e: &mut Env| sf::lt(f, a, b, true, e)),
            /* VMFNE */ (0b011100, _) => compare!(|a, b, e: &mut Env| !sf::eq(f, a, b, e)),
            /* VMFGT */ (0b011101, Scalar) => compare!(|a, b, e: &mut Env| sf::lt(f, b, a, true, e)),
            /* VMFGE */ (0b011111, Scalar) => compare!(|a, b, e: &mut Env| sf::le(f, b, a, true, e)),

            /* VFMADD */ (0b101000, _) => fused!(multiply_vd, false, false),
            /* VFNMADD */ (0b101001, _) => fused!(multiply_vd, true, true),
            /* VFMSUB */ (0b101010, _) => fused!(multiply_vd, false, true),
            /* VFNMSUB */ (0b101011, _) => fused!(multiply_vd, true, false),
            /* VFMACC */ (0b101100, _) => fused!(accumulate_vd, false, false),
            /* VFNMACC */ (0b101101, _) => fused!(accumulate_vd, true, true),
            /* VFMSAC */ (0b101110, _) => fused!(accumulate_vd, false, true),
            /* VFNMSAC */ (0b101111, _) => fused!(accumulate_vd, true, false),

            (0b110000 | 0b110010 | 0b110100 | 0b110110 | 0b111000 | 0b111100..=0b111111, _) => {
                // Widening operations compute in the wide format
                let wide = float_format(2 * size)?;
                let wide_vs2 = matches!(op.funct6, 0b110100 | 0b110110);
                if op.funct6 >= 0b111100 { op.check_wide_accumulate()?; }
                self.widen(op, false, false, wide_vs2, |emu, i, a, b| {
                    let a = if wide_vs2 { a } else { sf::convert(f, wide, a, &mut env) };
                    let b = sf::convert(f, wide, b, &mut env);
                    let d = emu.vector.get(op.vd, i, 2 * size);
                    match op.funct6 {
                        /* VFWADD */ 0b110000 | 0b110100 => arith(wide, Arith::Add, a, b, &mut env),
                        /* VFWSUB */ 0b110010 | 0b110110 => arith(wide, Arith::Sub, a, b, &mut env),
                        /* VFWMUL */ 0b111000 => arith(wide, Arith::Mul, a, b, &mut env),
                        /* VFWMACC */ 0b111100 => fused(wide, a, b, d, false, false, &mut env),
                        /* VFWNMACC */ 0b111101 => fused(wide, a, b, d, true, true, &mut env),
                        /* VFWMSAC */ 0b111110 => fused(wide, a, b, d, false, true, &mut env),
                        /* VFWNMSAC */ _ => fused(wide, a, b, d, true, false, &mut env),
                    }
                })
            }
            (0b111011, _) => {
                // VFWMACCBF16 multiplies bfloat16 values and adds to a single
                if size != 2 { return None; }
                op.check_wide_accumulate()?;
                let op = &Op { scalar: if op.form == Scalar { self.freg(sf::B, op.vs1) } else { 0 }, ..*op };
                self.widen(op, false, false, false, |emu, i, a, b| {
                    let a = sf::convert(sf::B, sf::S, a, &mut env);
                    let b = sf::convert(sf::B, sf::S, b, &mut env);
                    sf::fma(sf::S, a, b, emu.vector.get(op.vd, i, 4), &mut env)
                })
            }
            _ => None,
        };
        result?;
        self.fflags = env.flags;
        Some(())
    }

    // VFCVT, VFWCVT and VFNCVT
    fn convert_vector(&mut self, op: &Op) -> Option<()> {
        let mut env = self.float_env(0b111)?;
        let (from, to) = match op.vs1 >> 3 {
            /* Same width */ 0b00 => (op.size, op.size),
            /* Widening */ 0b01 => (op.size, 2 * op.size),
            /* Narrowing */ 0b10 => (2 * op.size, op.size),
            /* VFNCVTBF16 */ _ if op.vs1 == 0b11101 => (4, 2),
            _ => return None,
        };
        if from != to { op.check_wide()?; }
        let (vd_lmul, vs2_lmul) = (op.lmul + (to > op.size) as i32, op.lmul + (from > op.size) as i32);
        op.group(op.vd, vd_lmul)?;
        op.check_mask_overlap()?;
        if from == to {
            op.source(op.vs2, vs2_lmul)?;
        } else {
            op.resized_source(op.vs2, vs2_lmul, Some(vd_lmul))?;
        }

        // VFWCVTBF16 and VFNCVTBF16
        let bfloat = matches!(op.vs1, 0b01101 | 0b11101);
        if bfloat && op.size != 2 { return None; }

        let kind = op.vs1 & 0b111;
        match kind {
            /* Float to integer, rounding toward zero */ 0b110 | 0b111 => env.rm = Round::ToZero,
            0b101 if bfloat => {}
            /* VFNCVT.ROD.F.F.W */ 0b101 if from > to => env.rm = Round::ToOdd,
            /* Float to float */ 0b100 if from != to => {}
            0b000..=0b011 => {}
            _ => return None,
        }
        let signed = kind & 1 != 0;
        let format = |size| if bfloat && size == 2 { Some(sf::B) } else { float_format(size) };
        let (from_format, to_format) = (format(from), format(to));
        match kind {
            0b010 | 0b011 => {
                // Integer to float
                let f = to_format?;
                self.each(op, to, |emu, i| {
                    let val = emu.vector.get(op.vs2, i, from);
                    let wide = sext(val, from);
                    if signed { sf::from_int(f, wide < 0, wide.unsigned_abs(), &mut env) } else { sf::from_int(f, false, val, &mut env) }
                });
            }
            0b100 | 0b101 => {
                let (f, g) = (from_format?, to_format?);
                self.each(op, to, |emu, i| sf::convert(f, g, emu.vector.get(op.vs2, i, from), &mut env));
            }
            _ => {
                // Float to integer
                let f = from_format?;
                self.each(op, to, |emu, i| {
                    sf::to_int(f, emu.vector.get(op.vs2, i, from), 8 * to as u32, signed, &mut env)
                });
            }
        }
        self.fflags = env.flags;
        Some(())
    }

    // Vector loads and stores
    pub fn exec_vector_memory(&mut self, instr: u32) -> Result<(), EmuExit> {
        let access = self.decode_vector_memory(instr).ok_or_else(|| self.illegal(instr))?;
        let VectorAccess { store, unmasked, vd, base, stride, index, size, group, fields, count, fault_first } = access;
        let start = self.vector.vstart as usize;

        // A contiguous, unmasked access moves in one piece. If any byte lacks
        // permission, the loop below finds the exact element that faults.
        let whole = index.is_none() && unmasked && fields == 1 && stride == size as u64 && start < count;
        if whole && !self.taint.any_vector() {
            let addr = VirtAddr(base.wrapping_add((start * size) as u64) as usize);
            let range = vd * VLENB + start * size..vd * VLENB + count * size;
            let done = if store {
                self.memory.store_from(addr, &self.vector.regs[range]).is_ok()
            } else {
                self.memory.read_into(addr, &mut self.vector.regs[range]).is_ok()
            };
            if done {
                self.vector.vstart = 0;
                return Ok(());
            }
        }

        for i in start..count {
            self.vector.next_element();
            let active = unmasked || self.vector.mask_bit(0, i);
            let offset = match index {
                Some((reg, index_size)) if active => self.vector.get(reg, i, index_size),
                _ => stride.wrapping_mul(i as u64),
            };
            if self.vector.tracking.is_some() && self.vector.pending() != 0 {
                // An undefined mask or index decides which memory this touches
                self.vector.vstart = i as u64;
                let reg = index.filter(|_| active).map_or(0, |(reg, size)| reg + i * size / VLENB);
                return Err(EmuExit::UninitUse(VirtAddr(self.taint.origin_v(reg))));
            }
            if !active { continue; }
            for field in 0..fields {
                let addr = base.wrapping_add(offset).wrapping_add((field * size) as u64);
                let addr = VirtAddr(addr as usize);
                let reg = vd + field * group;
                let holder = reg + i * size / VLENB; // Register that holds the element
                let mut bytes = [0u8; 8];
                let mut undefined = Undefined::default();
                let result = if store {
                    bytes = self.vector.get(reg, i, size).to_le_bytes();
                    let bits = self.vector.undefined_element(reg, i, size) as u128;
                    if bits == 0 {
                        self.memory.store_from(addr, &bytes[..size])
                    } else {
                        let origin = self.taint.origin_v(holder);
                        self.memory.write_undefined(addr, &bytes[..size], Undefined { bits, origin })
                    }
                } else {
                    self.memory.read_into(addr, &mut bytes[..size]).or_else(|cause| {
                        let (data, state) = self.memory.read_undefined(addr, size, 0, cause)?;
                        bytes = (data as u64).to_le_bytes();
                        undefined = state;
                        Ok(())
                    })
                };
                if let Err(e) = result {
                    if fault_first && i > 0 {
                        // Shorten vl instead of reporting the fault
                        self.vector.vl = i as u64;
                        self.vector.vstart = 0;
                        return Ok(());
                    }
                    self.vector.vstart = i as u64;
                    return Err(e.into());
                }
                if !store {
                    self.vector.set_pending(0);
                    self.vector.set(reg, i, size, u64::from_le_bytes(bytes));
                    if undefined.bits != 0 {
                        self.vector.set_undefined(reg, i, size, undefined.bits as u64);
                        self.taint.set_v(holder, true, undefined.origin);
                    }
                }
            }
        }
        self.vector.vstart = 0;
        Ok(())
    }

    fn decode_vector_memory(&self, instr: u32) -> Option<VectorAccess> {
        let reg = |lo: u32| (instr >> lo & 0b11111) as usize;
        let store = instr & 0b0100000 != 0;
        let unmasked = instr >> 25 & 1 != 0;
        let (vd, third) = (reg(7), reg(20));
        let base = self.reg(Register::from(reg(15) as u32));
        let fields = (instr >> 29) as usize + 1;
        let width = match instr >> 12 & 0b111 {
            0b000 => 0,
            0b101 => 1,
            0b110 => 2,
            0b111 => 3,
            _ => return None,
        };
        if instr >> 28 & 1 != 0 { return None; } // Elements above 64 bits
        let mode = instr >> 26 & 0b11;
        let bytes = 1usize << width;

        // Whole-register and mask accesses ignore the element configuration
        let mut access = VectorAccess {
            store, unmasked, vd, base, stride: bytes as u64, index: None, size: bytes,
            group: 1, fields: 1, count: 0, fault_first: false,
        };
        if mode == 0b00 && third == 0b01000 {
            // VL<nf>RE<eew>.V, VS<nf>R.V
            if !unmasked || !fields.is_power_of_two() || vd % fields != 0 { return None; }
            if store && width != 0 { return None; }
            access.count = fields * VLENB / bytes;
            return Some(access);
        }
        if self.vector.vtype & VILL != 0 { return None; }
        if mode == 0b00 && third == 0b01011 {
            // VLM.V, VSM.V
            if !unmasked || fields != 1 || width != 0 { return None; }
            access.count = (self.vector.vl as usize).div_ceil(8);
            return Some(access);
        }

        let (sew, lmul) = (self.vector.sew(), self.vector.lmul());
        let aligned = |reg: usize, lmul: i32| lmul <= 3 && lmul >= -3 && (lmul <= 0 || reg % (1 << lmul) == 0);
        let scaled = lmul + width - sew; // Group size at the instruction's width
        let data_lmul = match mode {
            0b01 | 0b11 => {
                // Indexed: the width describes the indices, SEW the data
                if !aligned(third, scaled) { return None; }
                access.index = Some((third, bytes));
                access.size = 1 << sew;
                lmul
            }
            0b10 => {
                access.stride = self.reg(Register::from(third as u32));
                scaled
            }
            _ => {
                access.fault_first = third == 0b10000 && !store;
                if third != 0 && !access.fault_first { return None; }
                access.stride = (fields * bytes) as u64;
                scaled
            }
        };
        let group = 1 << data_lmul.max(0);
        if !aligned(vd, data_lmul) || fields * group > 8 || vd + fields * group > 32 { return None; }
        if !unmasked && vd == 0 && (!store || access.index.is_some()) { return None; }
        if access.index.is_some() {
            if !unmasked && third == 0 { return None; }
            let clear = group_end(third, scaled) <= vd || vd + fields * group <= third;
            let allowed = clear || width == sew && (store || fields == 1) || match store {
                // One register must not supply both data and indices of another
                // width. Like QEMU, this checks the first field only.
                true => disjoint(vd, lmul, third, scaled),
                // A load must not destroy indices before it has used them all
                false => fields == 1 && overlap_allowed(vd, Some(lmul), third, scaled),
            };
            if !allowed { return None; }
        }
        access.group = group;
        access.fields = fields;
        access.count = self.vector.vl as usize;
        Some(access)
    }
}

impl Emulator {
    // Declare one vector register defined
    pub fn define_vector(&mut self, reg: usize) {
        self.vector.undefined[reg * VLENB..][..VLENB].fill(0);
        self.taint.set_v(reg, false, 0);
    }

    // Execute a vector instruction while some register holds undefined bits
    pub fn step_tainted_vector(&mut self, instr: u32) -> Result<(), EmuExit> {
        let field = |lo: u32| (instr >> lo & 0b11111) as usize;
        let (rd, rs1, rs2) = (field(7), field(15), field(20));
        let (category, funct6) = (instr >> 12 & 0b111, instr >> 26);
        let arithmetic = instr & 0b1111111 == 0b1010111;
        let memory = matches!(instr & 0b1111111, 0b0000111 | 0b0100111);

        if memory || (arithmetic && category == 0b111) {
            // Addresses, strides and vector lengths must be defined
            let immediate = !memory && instr >> 30 == 0b11;
            let second = if memory { instr >> 26 & 0b11 == 0b10 } else { instr >> 25 == 0b1000000 };
            if !immediate { self.require(rs1)?; }
            if second { self.require(rs2)?; }
        }
        if arithmetic && category == 0b111 {
            self.execute(instr)?;
            self.taint.set_x(rd, 0, 0);
            return Ok(());
        }

        // OPIVX and OPMVX read an integer register, OPFVF a floating-point one
        let (scalar, scalar_origin) = match category {
            0b100 | 0b110 if arithmetic => (self.taint.x(rs1), self.taint.origin_x(rs1)),
            0b101 if arithmetic => (self.taint.f(rs1) as u64, self.taint.origin_f(rs1)),
            _ => (0, 0),
        };
        let integer = matches!(category, 0b000 | 0b011 | 0b100);
        let multiply = matches!(category, 0b010 | 0b110);
        let exact = match funct6 {
            /* VANDN, VAND, VOR, VXOR */ 0b000001 | 0b001001..=0b001011 => integer,
            /* VMERGE, VMV.V, VFMERGE, VFMV.V */ 0b010111 => !multiply,
            // Moves between element 0 and a scalar, and slides by one
            0b010000 | 0b001110 | 0b001111 if !integer => true,
            /* VSLIDEUP, VSLIDEDOWN, VRGATHER with a scalar */ 0b001100 | 0b001110 | 0b001111 => {
                scalar == 0 && category != 0b000
            }
            _ => false,
        };
        self.vector.tracking = Some(Tracking {
            exact: exact && arithmetic,
            // VMSBF and its relatives, VIOTA, VCOMPRESS and cryptography
            cumulative: !arithmetic && !memory || multiply && matches!(funct6, 0b010100 | 0b010111),
            equality: integer && matches!(funct6, 0b011000 | 0b011001),
            scalar,
        });
        self.vector.set_pending(0);
        // Blame the first undefined register near the operands
        let near = [rs2, rs1, rd].into_iter().flat_map(|r| r..(r + 8).min(32)).find(|&r| self.taint.v(r));
        let origin = match near {
            _ if scalar != 0 => scalar_origin,
            Some(reg) => self.taint.origin_v(reg),
            None => (0..32).find(|&r| self.taint.v(r)).map_or(0, |r| self.taint.origin_v(r)),
        };
        let before = self.vector.undefined;

        let result = self.execute(instr);
        self.vector.tracking = None;
        for reg in 0..32 {
            let range = reg * VLENB..(reg + 1) * VLENB;
            let now = &self.vector.undefined[range.clone()];
            if *now != before[range] {
                let undefined = now.iter().any(|&b| b != 0);
                // A load has already recorded where its data came from
                if !undefined || !memory { self.taint.set_v(reg, undefined, origin); }
            }
        }
        result?;

        // VMV.X.S, VCPOP, VFIRST and VFMV.F.S leave the vector unit
        if arithmetic && funct6 == 0b010000 {
            let pending = self.vector.pending();
            if category == 0b010 {
                let bits = match (rs1, self.vector.element_size_log2()) {
                    (0, Some(sew)) => sext(pending, 1 << sew) as u64,
                    _ if pending != 0 => !0,
                    _ => 0,
                };
                self.taint.set_x(rd, bits, origin);
            } else if category == 0b001 {
                self.taint.set_f(rd, pending as u128, origin);
            }
        }
        Ok(())
    }
}

struct VectorAccess {
    store: bool,
    unmasked: bool,
    vd: usize,
    base: u64,
    stride: u64,
    // Register and element size of the byte offsets, for indexed accesses
    index: Option<(usize, usize)>,
    size: usize,
    // Registers per field, fields per segment, and number of segments
    group: usize,
    fields: usize,
    count: usize,
    fault_first: bool,
}

// Whether a source group may overlap a destination group whose elements have
// another width: in the last registers of a wider destination, or in the first
// registers of a narrower one. A mask destination, marked None, is narrower.
fn overlap_allowed(vd: usize, vd_lmul: Option<i32>, reg: usize, lmul: i32) -> bool {
    disjoint(vd, vd_lmul.unwrap_or(0), reg, lmul) || match vd_lmul {
        Some(vd_lmul) if vd_lmul > lmul => lmul >= 0 && group_end(reg, lmul) == group_end(vd, vd_lmul),
        _ => vd == reg,
    }
}

fn group_end(reg: usize, lmul: i32) -> usize {
    reg + (1 << lmul.max(0))
}

fn disjoint(a: usize, a_lmul: i32, b: usize, b_lmul: i32) -> bool {
    group_end(a, a_lmul) <= b || group_end(b, b_lmul) <= a
}

fn vlmax(sew: i32, lmul: i32) -> usize {
    let bytes = VLENB >> sew;
    if lmul >= 0 { bytes << lmul } else { bytes >> -lmul }
}

// Shifts, slides and gathers read their immediate as unsigned
fn unsigned_imm(op: &Op) -> Op {
    match op.form {
        Form::Immediate => Op { scalar: op.scalar & 0b11111, ..*op },
        _ => *op,
    }
}
