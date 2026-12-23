// MIPS front end: releases 1 to 5 of MIPS32 and MIPS64 with their floating-point
// unit, for both byte orders.
//
// A branch takes effect after the instruction behind it, the delay slot. The
// front end translates both as one instruction: it computes the condition and the
// target first, then runs the delay slot, then leaves. A fault in the slot thus
// leaves the program counter at the branch, as on a real processor.

use crate::arch::{Arch, MipsAbi};
use crate::emu::{EmuExit, Emulator};
use crate::il::fp::{INT_ARM, INT_MIPS, INT_ROUND, NAN_ARM, NAN_MIPS};
use crate::il::{mask, sext, slots, Builder, Code, Equality, Helper, Stop, Val};
use crate::lift::{fetch, FrontEnd};
use crate::machine::{self, mips_id, NOWHERE, STATUS};
use crate::mips::{self, call_to_int};
use crate::mmu::PARTIAL;
use crate::state::{CC_A, FP, FPCR, FPSR, HI, LO, NEXT_PC, RESERVED, RESERVED_SIZE, TLS};

// Decoder mode: the floating-point unit has 32 registers of 64 bits, and quiet
// NaNs follow IEEE 754-2008
pub const WIDE_FPU: u64 = 1;
pub const NAN_2008: u64 = 2;

pub struct Mips {
    // General registers have 64 bits
    wide: bool,
    // Addresses have 64 bits
    wide_addresses: bool,
    big: bool,
    mode: u64,
    // Whether the code runs with the rights of a kernel
    kernel: bool,
    // Bytes of the current instruction, together with its delay slot
    size: usize,
}

fn field(instr: u32, low: u32, count: u32) -> u32 { instr >> low & ((1 << count) - 1) }

// Where a branch leads, and what happens on the way
struct Branch {
    // Always taken if absent
    cond: Option<Val>,
    target: Target,
    // The delay slot runs only if the branch is taken
    likely: bool,
    // Operands of BEQ and BNE, from before the delay slot
    test: Option<Equality>,
}

#[derive(Clone, Copy)]
enum Target { Fixed(u64), Register(Val) }

impl Mips {
    pub fn new(emu: &Emulator, mode: u64) -> Self {
        let Arch::Mips { abi, big } = emu.arch else { unreachable!("{:?} is not MIPS", emu.arch) };
        Self { kernel: emu.privileged(), wide: abi != MipsAbi::O32, wide_addresses: abi == MipsAbi::N64, big, mode, size: 0 }
    }

    fn bits(&self) -> u8 { if self.wide { 64 } else { 32 } }

    // General registers

    fn r(&self, b: &mut Builder, reg: u32) -> Val {
        if reg == 0 { b.c(0) } else { b.get(reg as usize) }
    }

    fn set_r(&self, b: &mut Builder, reg: u32, val: Val) {
        if reg != 0 { b.set(reg as usize, val); }
    }

    // The low 32 bits of a register, without the rest
    fn r32(&self, b: &mut Builder, reg: u32) -> Val {
        let val = self.r(b, reg);
        b.zext(32, val)
    }

    // Wide registers hold 32-bit results with their sign extended
    fn set_r32(&self, b: &mut Builder, reg: u32, val: Val) {
        let val = self.extend(b, val);
        self.set_r(b, reg, val);
    }

    // Store a sum or a difference. A lower stack pointer opens a new frame, whose
    // bytes hold leftovers of earlier calls.
    fn set_sum(&self, b: &mut Builder, w: u8, rd: u32, rs: u32, val: Val) {
        const SP: u32 = 29;
        let val = if w == 64 { val } else { self.extend(b, val) };
        if rd == SP && rs == SP {
            let old = self.r(b, SP);
            b.push(Code::Forget, 64, val, old, 0, 0);
        }
        self.set_r(b, rd, val);
    }

    fn extend(&self, b: &mut Builder, val: Val) -> Val {
        if self.wide { b.sext(32, 64, val) } else { b.zext(32, val) }
    }

    // Either width, for instructions that come in pairs
    fn rw(&self, b: &mut Builder, w: u8, reg: u32) -> Val {
        if w == 64 { self.r(b, reg) } else { self.r32(b, reg) }
    }

    fn set_rw(&self, b: &mut Builder, w: u8, reg: u32, val: Val) {
        if w == 64 { self.set_r(b, reg, val) } else { self.set_r32(b, reg, val) }
    }

    // Floating-point registers. Without the wide mode, two consecutive registers
    // of 32 bits share a slot, and the even one holds the lower half.

    fn wide_fpu(&self) -> bool { self.mode & WIDE_FPU != 0 }

    fn f32(&self, b: &mut Builder, reg: u32) -> Val {
        if self.wide_fpu() || reg & 1 == 0 {
            let val = b.get(FP + 2 * reg as usize);
            return b.zext(32, val);
        }
        let val = b.get(FP + 2 * (reg as usize - 1));
        b.shr(64, val, 32)
    }

    fn set_f32(&self, b: &mut Builder, reg: u32, val: Val) {
        let val = b.zext(32, val);
        if self.wide_fpu() { return b.set(FP + 2 * reg as usize, val); }
        let slot = FP + 2 * (reg as usize & !1);
        let old = b.get(slot);
        let (kept, new) = if reg & 1 == 0 {
            (b.and_c(old, 0xFFFF_FFFF_0000_0000), val)
        } else {
            (b.zext(32, old), b.shl(64, val, 32))
        };
        let both = b.or(kept, new);
        b.set(slot, both);
    }

    fn f64(&self, b: &mut Builder, reg: u32) -> Val { b.get(FP + 2 * reg as usize) }
    fn set_f64(&self, b: &mut Builder, reg: u32, val: Val) { b.set(FP + 2 * reg as usize, val); }

    fn fw(&self, b: &mut Builder, w: u8, reg: u32) -> Val { if w == 64 { self.f64(b, reg) } else { self.f32(b, reg) } }
    fn set_fw(&self, b: &mut Builder, w: u8, reg: u32, val: Val) {
        if w == 64 { self.set_f64(b, reg, val) } else { self.set_f32(b, reg, val) }
    }

    // Whether these registers can hold numbers of `w` bits
    fn can_hold(&self, w: u8, regs: &[u32]) -> bool {
        w == 32 || self.wide_fpu() || regs.iter().all(|reg| reg & 1 == 0)
    }

    // Condition codes of the floating-point unit. The first one has a slot of its
    // own, and the others share the status register.

    fn condition(&self, b: &mut Builder, code: u32) -> Val {
        if code == 0 { return b.get(CC_A); }
        let all = b.get(FPSR);
        b.bits(all, code as u64, 1)
    }

    fn set_condition(&self, b: &mut Builder, code: u32, val: Val) {
        if code == 0 { return b.set(CC_A, val); }
        let all = b.get(FPSR);
        let kept = b.and_c(all, !(1 << code));
        let moved = b.shl(64, val, code as u64);
        let both = b.or(kept, moved);
        b.set(FPSR, both);
    }

    // Memory

    fn address(&self, b: &mut Builder, base: u32, offset: u64) -> Val {
        let base = self.r(b, base);
        b.add_c(if self.wide_addresses { 64 } else { 32 }, base, offset)
    }

    fn load(&self, b: &mut Builder, w: u8, addr: Val) -> Val {
        let val = b.load(w, addr);
        self.ordered(b, w, val)
    }

    fn store(&self, b: &mut Builder, w: u8, addr: Val, val: Val) {
        let val = self.ordered(b, w, val);
        b.store(w, addr, val);
    }

    // Turn a value from the order of memory to that of the registers, or back
    fn ordered(&self, b: &mut Builder, w: u8, val: Val) -> Val {
        if !self.big || w == 8 { return val; }
        let val = b.zext(w, val);
        b.un(Code::Bswap, w, val)
    }

    // LWL, LWR and their relatives transfer the part of a word that lies between
    // the address and one end of the aligned word around it. `left` names the part
    // with the most significant byte.

    fn load_part(&self, b: &mut Builder, w: u8, rt: u32, addr: Val, left: bool) {
        // The byte at the address decides whether the access is valid. The rest of
        // the word may lie outside the object, so it only counts if it is used.
        b.load(8, addr);
        let size = w as u64 / 8;
        let start = b.and_c(addr, !(size - 1));
        let word = b.push(Code::Load, w, start, 0, 0, PARTIAL);
        let word = self.ordered(b, w, word);
        let at = b.and_c(addr, size - 1);
        let at = if left != self.big { b.alu_c(Code::Xor, 64, at, size - 1) } else { at };
        let shift = b.shl(64, at, 3);
        let old = self.rw(b, w, rt);
        let (code, ones) = (if left { Code::Shl } else { Code::Shr }, b.c(mask(w)));
        let moved = b.alu(code, w, word, shift);
        let covered = b.alu(code, w, ones, shift);
        let rest = b.not(w, covered);
        let kept = b.and(old, rest);
        let both = b.or(kept, moved);
        self.set_rw(b, w, rt, both);
    }

    fn store_part(&self, b: &mut Builder, w: u8, rt: u32, addr: Val, left: bool) {
        let size = w as u64 / 8;
        let (val, upward) = (self.rw(b, w, rt), left == self.big);
        let at = b.and_c(addr, size - 1);
        // Number of bytes behind the first one
        let more = if upward { b.alu_c(Code::Xor, 64, at, size - 1) } else { at };
        let byte = |b: &mut Builder, i: u64| {
            let moved = b.shr(64, val, 8 * if left { size - 1 - i } else { i });
            b.zext(8, moved)
        };
        let first = byte(b, 0);
        b.store(8, addr, first);
        for i in 1..size {
            // Bytes outside the part repeat the first one
            let index = b.c(i);
            let inside = b.alu(Code::LeU, 64, index, more);
            let place = b.add_c(64, addr, if upward { i } else { i.wrapping_neg() });
            let place = b.select(inside, place, addr);
            let val = byte(b, i);
            let val = b.select(inside, val, first);
            b.store(8, place, val);
        }
    }

    // Compilers emit the two halves of an unaligned transfer next to each other.
    // Return the offset of the word that a pair transfers as a whole.
    fn pair(&self, first: u32, second: u32) -> Option<u64> {
        // LDL, LDR, LWL, LWR, SWL, SDL, SDR and SWR
        let part = |instr: u32| match instr >> 26 {
            0o32 => Some((true, 8)),
            0o33 => Some((false, 8)),
            0o42 | 0o52 => Some((true, 4)),
            0o46 | 0o56 => Some((false, 4)),
            0o54 => Some((true, 8)),
            0o55 => Some((false, 8)),
            _ => None,
        };
        let ((left, size), (other, other_size)) = (part(first)?, part(second)?);
        let is_load = |instr: u32| instr >> 29 != 5;
        let same = field(first, 16, 10) == field(second, 16, 10) && is_load(first) == is_load(second);
        if left == other || size != other_size || !same { return None; }
        // A load into its own base would change the second address
        if is_load(first) && field(first, 16, 5) == field(first, 21, 5) { return None; }
        let offset = |instr: u32| sext(instr as u64, 16);
        let (left, right) = if left { (offset(first), offset(second)) } else { (offset(second), offset(first)) };
        let (low, high) = if self.big { (left, right) } else { (right, left) };
        (high == low.wrapping_add(size - 1)).then_some(low)
    }

    // Branches. `None` stands for any other instruction.
    fn branch(&self, b: &mut Builder, instr: u32, pc: u64) -> Option<Branch> {
        let (rs, rt, rd) = (field(instr, 21, 5), field(instr, 16, 5), field(instr, 11, 5));
        let limit = if self.wide_addresses { !0 } else { mask(32) };
        let near = pc.wrapping_add(4).wrapping_add(sext(instr as u64, 16) << 2) & limit;
        let link = |b: &mut Builder, reg: u32| {
            let next = b.c(pc.wrapping_add(8) & limit);
            self.set_r(b, reg, next);
        };
        let w = self.bits();
        let always = |target| Some(Branch { cond: None, target, likely: false, test: None });
        match instr >> 26 {
            0 if matches!(instr & 0x3F, 8 | 9) => {
                // JR and JALR
                let target = self.r(b, rs);
                if instr & 1 != 0 { link(b, rd); }
                always(Target::Register(target))
            }
            1 if matches!(rt & 0xF, 0..=3) && rt < 20 => {
                // BLTZ, BGEZ, and the variants that link or skip the slot
                let val = self.r(b, rs);
                let negative = if rs == 0 { b.c(0) } else { let zero = b.c(0); b.alu(Code::LtS, w, val, zero) };
                let cond = if rt & 1 != 0 { b.flip(negative) } else { negative };
                if rt & 0x10 != 0 { link(b, 31); }
                let cond = if rs == 0 && rt & 1 != 0 { None } else { Some(cond) };
                Some(Branch { cond, target: Target::Fixed(near), likely: rt & 2 != 0, test: None })
            }
            2 | 3 => {
                let target = pc.wrapping_add(4) & !0xFFF_FFFF | ((instr & 0x3FF_FFFF) << 2) as u64;
                if instr >> 26 == 3 { link(b, 31); }
                always(Target::Fixed(target))
            }
            op @ (4..=7 | 20..=23) => {
                let x = self.r(b, rs);
                // BLEZ and BGTZ have no second operand
                let y = if op & 2 != 0 && rt != 0 { return None } else { self.r(b, rt) };
                let cond = match op & 3 {
                    0 if rs == rt => b.c(1),
                    0 => b.alu(Code::Eq, w, x, y),
                    1 => b.alu(Code::Ne, w, x, y),
                    2 => b.alu(Code::LeS, w, x, y),
                    _ => b.alu(Code::LtS, w, y, x),
                };
                let cond = if op & 3 == 0 && rs == rt || op & 3 == 2 && rs == 0 { None } else { Some(cond) };
                let test = (op & 2 == 0 && rs != rt).then_some(Equality { w, x, y, gate: None });
                Some(Branch { cond, target: Target::Fixed(near), likely: op & 0x10 != 0, test })
            }
            17 if rs == 8 => {
                // BC1F and BC1T
                let code = self.condition(b, field(instr, 18, 3));
                let cond = if instr >> 16 & 1 != 0 { b.alu_c(Code::Ne, 64, code, 0) } else { b.alu_c(Code::Eq, 64, code, 0) };
                Some(Branch { cond: Some(cond), target: Target::Fixed(near), likely: instr >> 17 & 1 != 0, test: None })
            }
            _ => None,
        }
    }

    fn is_branch(instr: u32) -> bool {
        match instr >> 26 {
            0 => matches!(instr & 0x3F, 8 | 9),
            1 => matches!(field(instr, 16, 5), 0..=3 | 16..=19),
            2..=7 | 20..=23 => true,
            17 => field(instr, 21, 5) == 8,
            _ => false,
        }
    }

    // Finish a branch whose condition and target are known. Returns the address
    // where the translation continues.
    fn take(&self, b: &mut Builder, branch: Branch, slot: u32, pc: u64) -> u64 {
        let next = pc.wrapping_add(8);
        // A likely branch counts no test: lanes of a group that disagree there
        // run the whole instruction again, and would count it twice
        if let (true, Some(cond), Target::Fixed(target)) = (branch.likely, branch.cond, branch.target) {
            let skip = b.flip(cond);
            b.branch(skip, next, target);
            self.simple(b, slot);
            return target;
        }
        let helpers = b.helpers.len();
        // The slot may change registers before the branch looks at its operands
        if slot != 0 {
            if let Some(cond) = branch.cond { b.require(cond); }
            if let Target::Register(target) = branch.target { b.require(target); }
        }
        self.simple(b, slot);
        if b.done { return next; }
        match (branch.cond, branch.target) {
            (None, Target::Fixed(target)) => return target,
            (None, Target::Register(target)) => b.jump_to(target),
            // Nothing but a jump may follow a helper
            (Some(cond), Target::Fixed(target)) if b.helpers.len() != helpers => {
                let (target, next) = (b.c(target), b.c(next));
                let chosen = b.select(cond, target, next);
                b.jump_to(chosen);
            }
            (Some(cond), Target::Fixed(target)) => b.branch_on(cond, target, next, branch.test),
            (Some(_), Target::Register(_)) => unreachable!("such a branch does not exist"),
        }
        next
    }

    // Everything but branches. The block ends here if the processor does not know
    // the instruction.
    fn simple(&self, b: &mut Builder, instr: u32) {
        let known = match instr >> 26 {
            0 => self.special(b, instr),
            1 => self.trap_immediate(b, instr),
            16 if self.kernel => self.system(b, instr),
            8..=15 | 24 | 25 => self.immediate(b, instr),
            17 => self.float(b, instr),
            19 => self.float_indexed(b, instr),
            28 => self.special2(b, instr),
            31 => self.special3(b, instr),
            26 | 27 | 32..=63 => self.memory(b, instr),
            _ => false,
        };
        if !known && !b.done { b.stop(Stop::Illegal, instr as u64); }
    }

    // Coprocessor 0, which belongs to the kernel
    fn system(&self, b: &mut Builder, instr: u32) -> bool {
        let (kind, rt, rd) = (field(instr, 21, 5), field(instr, 16, 5) as u64, field(instr, 11, 5));
        let slot = if rt == 0 { 0 } else { 1u128 << rt };
        let args = [mips_id(rd as u64, instr as u64 & 7), rt, (kind & 1) as u64];
        match kind {
            // MFC0, DMFC0, MTC0 and DMTC0
            0 | 1 => machine::call(b, mips::read_system, args, 0, slot),
            4 | 5 => machine::call(b, mips::write_system, args, slot, 0),
            // DI and EI return the old state
            11 if rd == 12 => {
                let args = [STATUS, if rt == 0 { NOWHERE } else { rt }, 1 | (field(instr, 5, 1) as u64) << 63];
                machine::call(b, machine::change_control, args, 0, slot);
            }
            // ERET, WAIT, and changes of the translation of addresses
            _ => b.stop(Stop::Leave, 0),
        }
        true
    }

    fn immediate(&self, b: &mut Builder, instr: u32) -> bool {
        let (rs, rt) = (field(instr, 21, 5), field(instr, 16, 5));
        let (signed, unsigned) = (sext(instr as u64, 16), instr as u64 & 0xFFFF);
        let w = self.bits();
        match instr >> 26 {
            op @ (8 | 24) => {
                let w = if op == 24 { 64 } else { 32 };
                if w == 64 && !self.wide { return false; }
                let (x, y) = (self.rw(b, w, rs), b.c(signed & mask(w)));
                let sum = self.checked(b, w, x, y, false);
                self.set_rw(b, w, rt, sum);
            }
            9 => {
                let x = self.r(b, rs);
                let sum = b.add_c(32, x, signed);
                self.set_sum(b, 32, rt, rs, sum);
            }
            25 if self.wide => {
                let x = self.r(b, rs);
                let sum = b.add_c(64, x, signed);
                self.set_sum(b, 64, rt, rs, sum);
            }
            op @ (10 | 11) => {
                let (x, y) = (self.r(b, rs), b.c(signed & mask(w)));
                let less = b.alu(if op == 10 { Code::LtS } else { Code::LtU }, w, x, y);
                self.set_r(b, rt, less);
            }
            op @ 12..=14 => {
                let x = self.r(b, rs);
                let val = b.alu_c([Code::And, Code::Or, Code::Xor][op as usize - 12], 64, x, unsigned);
                self.set_r(b, rt, val);
            }
            15 if rs == 0 => {
                let val = b.c(unsigned << 16);
                self.set_r32(b, rt, val);
            }
            _ => return false,
        }
        true
    }

    // Add or subtract, and stop if the result does not fit
    fn checked(&self, b: &mut Builder, w: u8, x: Val, y: Val, subtract: bool) -> Val {
        let result = if subtract { b.sub(w, x, y) } else { b.add(w, x, y) };
        let (first, second) = (b.xor(x, result), if subtract { b.xor(x, y) } else { b.xor(y, result) });
        let overflow = b.and(first, second);
        let overflow = b.bits(overflow, w as u64 - 1, 1);
        let zero = b.c(0);
        b.trap(overflow, Stop::Divide, zero);
        result
    }

    // Condition of the trap instructions by their lowest three bits
    fn trap_if(&self, b: &mut Builder, kind: u32, x: Val, y: Val, code: u32) -> bool {
        let w = self.bits();
        let cond = match kind {
            0 => b.alu(Code::LeS, w, y, x),
            1 => b.alu(Code::LeU, w, y, x),
            2 => b.alu(Code::LtS, w, x, y),
            3 => b.alu(Code::LtU, w, x, y),
            4 => b.alu(Code::Eq, w, x, y),
            6 => b.alu(Code::Ne, w, x, y),
            _ => return false,
        };
        let zero = b.c(0);
        b.trap(cond, Self::reason(code), zero);
        true
    }

    // Compilers check divisors and report a zero with code 7. Code 6 stands for an
    // overflow.
    fn reason(code: u32) -> Stop { if matches!(code, 6 | 7) { Stop::Divide } else { Stop::Breakpoint } }

    fn trap_immediate(&self, b: &mut Builder, instr: u32) -> bool {
        let (rs, rt) = (field(instr, 21, 5), field(instr, 16, 5));
        match rt {
            8..=15 => {
                let (x, y) = (self.r(b, rs), b.c(sext(instr as u64, 16) & mask(self.bits())));
                self.trap_if(b, rt & 7, x, y, 0)
            }
            // SYNCI: the emulator notices changes to the code on its own
            31 => true,
            _ => false,
        }
    }

    fn special(&self, b: &mut Builder, instr: u32) -> bool {
        let (rs, rt, rd, sa) = (field(instr, 21, 5), field(instr, 16, 5), field(instr, 11, 5), field(instr, 6, 5));
        let function = instr & 0x3F;
        // The second half of the table repeats the first one for 64 bits
        let is_wide = matches!(function, 20 | 22 | 23 | 28..=31 | 44..=47 | 56..=63);
        if is_wide && !self.wide { return false; }
        let w = if is_wide { 64 } else { 32 };
        match function {
            // SLL, SRL, ROTR, SRA and their wide variants
            0 | 2 | 3 | 56 | 58 | 59 | 60 | 62 | 63 => {
                let code = match (function & 3, rs) {
                    (0, 0) => Code::Shl,
                    (2, 0) => Code::Shr,
                    (2, 1) => Code::Ror,
                    (3, 0) => Code::Sar,
                    _ => return false,
                };
                let x = self.rw(b, w, rt);
                let val = b.alu_c(code, w, x, sa as u64 + if function >= 60 { 32 } else { 0 });
                self.set_rw(b, w, rd, val);
            }
            4 | 6 | 7 | 20 | 22 | 23 => {
                let code = match (function & 3, sa) {
                    (0, 0) => Code::Shl,
                    (2, 0) => Code::Shr,
                    (2, 1) => Code::Ror,
                    (3, 0) => Code::Sar,
                    _ => return false,
                };
                let (x, by) = (self.rw(b, w, rt), self.r(b, rs));
                let by = b.and_c(by, w as u64 - 1);
                let val = b.alu(code, w, x, by);
                self.set_rw(b, w, rd, val);
            }
            /* MOVF and MOVT */ 1 if rt & 2 == 0 => {
                let code = self.condition(b, rt >> 2);
                let (new, old) = (self.r(b, rs), self.r(b, rd));
                let val = if rt & 1 != 0 { b.select(code, new, old) } else { b.select(code, old, new) };
                self.set_r(b, rd, val);
            }
            /* MOVZ and MOVN */ 10 | 11 => {
                let (by, new, old) = (self.r(b, rt), self.r(b, rs), self.r(b, rd));
                let val = if function == 10 { b.select(by, old, new) } else { b.select(by, new, old) };
                self.set_r(b, rd, val);
            }
            12 => {
                let next = b.c(b.pc.wrapping_add(4));
                b.set(NEXT_PC, next);
                b.stop(Stop::Syscall, 0);
            }
            13 => b.stop(Self::reason(field(instr, 16, 10)), 0),
            15 => {}
            16 | 18 => {
                let val = b.get(if function == 16 { HI } else { LO });
                self.set_r(b, rd, val);
            }
            17 | 19 => {
                let val = self.r(b, rs);
                b.set(if function == 17 { HI } else { LO }, val);
            }
            24 | 25 | 28 | 29 => {
                let (x, y) = (self.rw(b, w, rs), self.rw(b, w, rt));
                let signed = function & 1 == 0;
                let (low, high) = (b.alu(Code::Mul, w, x, y), b.alu(if signed { Code::MulHS } else { Code::MulHU }, w, x, y));
                self.set_product(b, w, high, low);
            }
            26 | 27 | 30 | 31 => {
                let (x, y) = (self.rw(b, w, rs), self.rw(b, w, rt));
                super::check_divisor(b, w, y);
                let codes = if function & 1 == 0 { [Code::DivS, Code::RemS] } else { [Code::DivU, Code::RemU] };
                let [quotient, rest] = codes.map(|code| b.alu(code, w, x, y));
                self.set_product(b, w, rest, quotient);
            }
            32 | 34 | 44 | 46 => {
                let (x, y) = (self.rw(b, w, rs), self.rw(b, w, rt));
                let val = self.checked(b, w, x, y, function & 2 != 0);
                self.set_rw(b, w, rd, val);
            }
            33 | 35 | 45 | 47 => {
                let (x, y) = (self.r(b, rs), self.r(b, rt));
                let val = if function & 2 != 0 { b.sub(w, x, y) } else { b.add(w, x, y) };
                self.set_sum(b, w, rd, rs, val);
            }
            36..=39 => {
                let (x, y) = (self.r(b, rs), self.r(b, rt));
                let val = match function {
                    36 => b.and(x, y),
                    37 => b.or(x, y),
                    38 => b.xor(x, y),
                    _ => {
                        let val = b.or(x, y);
                        b.not(self.bits(), val)
                    }
                };
                self.set_r(b, rd, val);
            }
            42 | 43 => {
                let (x, y) = (self.r(b, rs), self.r(b, rt));
                let less = b.alu(if function == 42 { Code::LtS } else { Code::LtU }, self.bits(), x, y);
                self.set_r(b, rd, less);
            }
            48..=52 | 54 => {
                let (x, y) = (self.r(b, rs), self.r(b, rt));
                return self.trap_if(b, function & 7, x, y, field(instr, 6, 10));
            }
            _ => return false,
        }
        true
    }

    fn set_product(&self, b: &mut Builder, w: u8, high: Val, low: Val) {
        for (slot, val) in [(HI, high), (LO, low)] {
            let val = if w == 32 { self.extend(b, val) } else { val };
            b.set(slot, val);
        }
    }

    fn special2(&self, b: &mut Builder, instr: u32) -> bool {
        let (rs, rt, rd) = (field(instr, 21, 5), field(instr, 16, 5), field(instr, 11, 5));
        match instr & 0x3F {
            function @ (0 | 1 | 4 | 5) => {
                // MADD, MADDU, MSUB and MSUBU
                let signed = function & 1 == 0;
                let [x, y] = [rs, rt].map(|reg| {
                    let val = self.r32(b, reg);
                    if signed { b.sext(32, 64, val) } else { val }
                });
                let product = b.alu(Code::Mul, 64, x, y);
                let (high, low) = (b.get(HI), b.get(LO));
                let (high, low) = (b.shl(64, high, 32), b.zext(32, low));
                let old = b.or(high, low);
                let new = if function & 4 != 0 { b.sub(64, old, product) } else { b.add(64, old, product) };
                let (high, low) = (b.shr(64, new, 32), b.zext(32, new));
                self.set_product(b, 32, high, low);
            }
            2 => {
                let (x, y) = (self.r32(b, rs), self.r32(b, rt));
                let val = b.alu(Code::Mul, 32, x, y);
                self.set_r32(b, rd, val);
            }
            function @ (32 | 33 | 36 | 37) => {
                // CLZ, CLO, DCLZ and DCLO
                let w = if function & 4 != 0 { 64 } else { 32 };
                if w == 64 && !self.wide { return false; }
                let x = self.rw(b, w, rs);
                let x = if function & 1 != 0 { b.not(w, x) } else { x };
                let val = b.un(Code::Clz, w, x);
                self.set_r(b, rd, val);
            }
            /* SDBBP */ 63 => b.stop(Stop::Breakpoint, 0),
            _ => return false,
        }
        true
    }

    fn special3(&self, b: &mut Builder, instr: u32) -> bool {
        let (rs, rt, rd, sa) = (field(instr, 21, 5), field(instr, 16, 5), field(instr, 11, 5), field(instr, 6, 5));
        match instr & 0x3F {
            function @ 0..=3 => {
                // EXT, DEXTM, DEXTU and DEXT
                if function != 0 && !self.wide { return false; }
                let low = sa + if function == 2 { 32 } else { 0 };
                let count = rd + 1 + if function == 1 { 32 } else { 0 };
                if low + count > if function == 0 { 32 } else { 64 } { return false; }
                let x = self.r(b, rs);
                let val = b.bits(x, low as u64, count as u8);
                if function == 0 { self.set_r32(b, rt, val) } else { self.set_r(b, rt, val) }
            }
            function @ 4..=7 => {
                // INS, DINSM, DINSU and DINS
                if function != 4 && !self.wide { return false; }
                let low = sa + if function == 6 { 32 } else { 0 };
                let high = rd + if matches!(function, 5 | 6) { 32 } else { 0 };
                if high < low { return false; }
                let ones = mask((high - low + 1) as u8) << low;
                let (x, old) = (self.r(b, rs), self.r(b, rt));
                let moved = b.shl(64, x, low as u64);
                let (new, kept) = (b.and_c(moved, ones), b.and_c(old, !ones));
                let val = b.or(new, kept);
                if function == 4 { self.set_r32(b, rt, val) } else { self.set_r(b, rt, val) }
            }
            32 if rs == 0 => {
                let x = self.r(b, rt);
                match sa {
                    /* WSBH */ 2 => {
                        let val = self.swap_bytes(b, x);
                        self.set_r32(b, rd, val);
                    }
                    /* SEB and SEH */ 16 | 24 => {
                        let val = b.sext(if sa == 16 { 8 } else { 16 }, self.bits(), x);
                        self.set_r(b, rd, val);
                    }
                    _ => return false,
                }
            }
            36 if rs == 0 && self.wide => {
                let x = self.r(b, rt);
                let val = match sa {
                    /* DSBH */ 2 => self.swap_bytes(b, x),
                    /* DSHD reverses the halfwords */ 5 => {
                        let turned = b.un(Code::Bswap, 64, x);
                        self.swap_bytes(b, turned)
                    }
                    _ => return false,
                };
                self.set_r(b, rd, val);
            }
            /* RDHWR */ 59 if rs == 0 => {
                let val = match rd {
                    // Processor number, stride of SYNCI, and cycles per count
                    0 => b.c(0),
                    1 => b.c(32),
                    3 => b.c(1),
                    29 => b.get(TLS),
                    2 => {
                        b.helper(Helper {
                            run: mips::read_counter, args: [rt as u64, 0, 0], reads: 0,
                            writes: if rt == 0 { 0 } else { 1 << rt }, addresses: 0, exact: false,
                        });
                        return true;
                    }
                    _ => return false,
                };
                self.set_r(b, rt, val);
            }
            _ => return false,
        }
        true
    }

    // Swap the bytes in each halfword
    fn swap_bytes(&self, b: &mut Builder, x: Val) -> Val {
        let odd = b.shr(64, x, 8);
        let odd = b.and_c(odd, 0x00FF_00FF_00FF_00FF);
        let even = b.and_c(x, 0x00FF_00FF_00FF_00FF);
        let even = b.shl(64, even, 8);
        b.or(odd, even)
    }

    fn memory(&self, b: &mut Builder, instr: u32) -> bool {
        let (base, rt) = (field(instr, 21, 5), field(instr, 16, 5));
        let op = instr >> 26;
        // Transfers of 64 bits between memory and general registers
        if matches!(op, 0o32 | 0o33 | 0o47 | 0o54 | 0o55 | 0o64 | 0o67 | 0o74 | 0o77) && !self.wide { return false; }
        let addr = self.address(b, base, sext(instr as u64, 16));
        match op {
            // LB, LH, LW, LBU, LHU, LWU and LD
            0o40 | 0o41 | 0o43 | 0o44 | 0o45 | 0o47 | 0o67 => {
                let w = [8, 16, 0, 32, 8, 16, 0, 32][op as usize & 7];
                let w = if op == 0o67 { 64 } else { w };
                let val = self.load(b, w, addr);
                let val = if op < 0o44 { b.sext(w, self.bits(), val) } else { val };
                self.set_r(b, rt, val);
            }
            // SB, SH, SW and SD
            0o50 | 0o51 | 0o53 | 0o77 => {
                let val = self.r(b, rt);
                self.store(b, match op { 0o50 => 8, 0o51 => 16, 0o53 => 32, _ => 64 }, addr, val);
            }
            // LWL, LWR, LDL and LDR
            0o42 | 0o46 => self.load_part(b, 32, rt, addr, op == 0o42),
            0o32 | 0o33 => self.load_part(b, 64, rt, addr, op == 0o32),
            // SWL, SWR, SDL and SDR
            0o52 | 0o56 => self.store_part(b, 32, rt, addr, op == 0o52),
            0o54 | 0o55 => self.store_part(b, 64, rt, addr, op == 0o54),
            // LL and LLD
            0o60 | 0o64 => {
                let w = if op == 0o64 { 64 } else { 32 };
                let offset = b.and_c(addr, w as u64 / 8 - 1);
                b.trap(offset, Stop::Misaligned, addr);
                let val = self.load(b, w, addr);
                self.set_rw(b, w, rt, val);
                b.set(RESERVED, addr);
                b.set_c(RESERVED_SIZE, w as u64 / 8);
            }
            // SC and SCD write the old value back without the reservation
            0o70 | 0o74 => {
                let w = if op == 0o74 { 64 } else { 32 };
                let offset = b.and_c(addr, w as u64 / 8 - 1);
                b.trap(offset, Stop::Misaligned, addr);
                let (held, size) = (b.get(RESERVED), b.get(RESERVED_SIZE));
                let (same, fits) = (b.alu(Code::Eq, 64, held, addr), b.alu_c(Code::Eq, 64, size, w as u64 / 8));
                let holds = b.and(same, fits);
                let (old, new) = (self.load(b, w, addr), self.rw(b, w, rt));
                let val = b.select(holds, new, old);
                self.store(b, w, addr, val);
                b.set_c(RESERVED, !0);
                self.set_r(b, rt, holds);
            }
            // LWC1, LDC1, SWC1 and SDC1
            0o61 | 0o65 | 0o71 | 0o75 => {
                let w = if op & 4 != 0 { 64 } else { 32 };
                if !self.can_hold(w, &[rt]) { return false; }
                self.transfer(b, w, rt, addr, op < 0o70);
            }
            // CACHE and PREF
            0o57 | 0o63 => {}
            _ => return false,
        }
        true
    }

    // Move a number between memory and a floating-point register
    fn transfer(&self, b: &mut Builder, w: u8, reg: u32, addr: Val, load: bool) {
        if load {
            let val = self.load(b, w, addr);
            self.set_fw(b, w, reg, val);
        } else {
            let val = self.fw(b, w, reg);
            self.store(b, w, addr, val);
        }
    }

    fn nan_rule(&self) -> u64 { if self.mode & NAN_2008 != 0 { NAN_ARM } else { NAN_MIPS } }
    fn int_rule(&self) -> u64 { if self.mode & NAN_2008 != 0 { INT_ARM } else { INT_MIPS } }

    // The instructions behind COP1X, with an index register or three operands
    fn float_indexed(&self, b: &mut Builder, instr: u32) -> bool {
        let (fr, ft, fs, fd) = (field(instr, 21, 5), field(instr, 16, 5), field(instr, 11, 5), field(instr, 6, 5));
        let function = instr & 0x3F;
        match function {
            // LWXC1, LDXC1, LUXC1, SWXC1, SDXC1 and SUXC1
            0 | 1 | 5 | 8 | 9 | 13 => {
                let (load, w) = (function < 8, if function & 1 != 0 { 64 } else { 32 });
                let reg = if load { fd } else { fs };
                if !self.can_hold(w, &[reg]) { return false; }
                let (base, index) = (self.r(b, fr), self.r(b, ft));
                let addr = b.add(if self.wide_addresses { 64 } else { 32 }, base, index);
                let addr = if function & 4 != 0 { b.and_c(addr, !7) } else { addr };
                self.transfer(b, w, reg, addr, load);
            }
            /* PREFX */ 15 => {}
            // MADD, MSUB, NMADD and NMSUB round the product before they add
            32 | 33 | 40 | 41 | 48 | 49 | 56 | 57 => {
                let w = if function & 1 != 0 { 64 } else { 32 };
                if !self.can_hold(w, &[fr, ft, fs, fd]) { return false; }
                let (x, y, z) = (self.fw(b, w, fs), self.fw(b, w, ft), self.fw(b, w, fr));
                let rule = self.nan_rule();
                let product = b.fp(Code::FMul, w, x, y, y, rule);
                let code = if function & 8 != 0 { Code::FSub } else { Code::FAdd };
                let sum = b.fp(code, w, product, z, z, rule);
                let sum = if function & 16 != 0 { b.alu_c(Code::Xor, 64, sum, 1 << (w - 1)) } else { sum };
                self.set_fw(b, w, fd, sum);
            }
            _ => return false,
        }
        true
    }

    fn float(&self, b: &mut Builder, instr: u32) -> bool {
        let (format, ft, fs, fd) = (field(instr, 21, 5), field(instr, 16, 5), field(instr, 11, 5), field(instr, 6, 5));
        match format {
            /* MFC1 */ 0 => {
                let val = self.f32(b, fs);
                self.set_r32(b, ft, val);
            }
            /* DMFC1 */ 1 if self.wide => {
                let val = self.f64(b, fs);
                self.set_r(b, ft, val);
            }
            /* CFC1 */ 2 => b.helper(Helper {
                run: mips::read_control, args: [fs as u64, ft as u64, 0], reads: slots(&[CC_A, FPSR]),
                writes: if ft == 0 { 0 } else { 1 << ft }, addresses: 0, exact: false,
            }),
            /* MFHC1 */ 3 => {
                let val = if self.wide_fpu() { self.f64(b, fs) } else { self.f64(b, fs & !1) };
                let val = b.shr(64, val, 32);
                self.set_r32(b, ft, val);
            }
            /* MTC1 */ 4 => {
                let val = self.r(b, ft);
                self.set_f32(b, fs, val);
            }
            /* DMTC1 */ 5 if self.wide => {
                let val = self.r(b, ft);
                self.set_f64(b, fs, val);
            }
            /* CTC1 */ 6 => b.helper(Helper {
                run: mips::write_control, args: [fs as u64, ft as u64, 0], reads: if ft == 0 { 0 } else { 1 << ft },
                writes: slots(&[CC_A, FPSR, FPCR]), addresses: 0, exact: false,
            }),
            /* MTHC1 */ 7 => {
                let reg = if self.wide_fpu() { fs } else { fs & !1 };
                let (val, old) = (self.r(b, ft), self.f64(b, reg));
                let (high, low) = (b.shl(64, val, 32), b.zext(32, old));
                let both = b.or(high, low);
                self.set_f64(b, reg, both);
            }
            16 | 17 => return self.arithmetic(b, instr, if format == 17 { 64 } else { 32 }),
            20 | 21 => {
                // CVT from an integer
                let (from, to) = (if format == 21 { 64 } else { 32 }, if instr & 0x3F == 33 { 64 } else { 32 });
                if !matches!(instr & 0x3F, 32 | 33) || ft != 0 || from == 64 && !self.wide_fpu() { return false; }
                if !self.can_hold(to, &[fd]) { return false; }
                let x = self.fw(b, from, fs);
                let val = b.fp(Code::FFromInt, from, x, x, x, to as u64);
                self.set_fw(b, to, fd, val);
            }
            _ => return false,
        }
        true
    }

    fn arithmetic(&self, b: &mut Builder, instr: u32, w: u8) -> bool {
        let (ft, fs, fd) = (field(instr, 16, 5), field(instr, 11, 5), field(instr, 6, 5));
        let function = instr & 0x3F;
        let rule = self.nan_rule();
        let sign = 1u64 << (w - 1);
        let unary = matches!(function, 4..=15 | 21 | 22 | 32..=37);
        if unary && ft != 0 || !self.can_hold(w, &[fs]) { return false; }
        // All but the conversions and comparisons keep the format
        if function < 32 && !matches!(function, 8..=15) && !self.can_hold(w, &[fd]) { return false; }
        if matches!(function, 0..=3 | 48..=63) && !self.can_hold(w, &[ft]) { return false; }
        let x = self.fw(b, w, fs);
        let val = match function {
            0..=3 => {
                let y = self.fw(b, w, ft);
                b.fp([Code::FAdd, Code::FSub, Code::FMul, Code::FDiv][function as usize], w, x, y, y, rule)
            }
            4 => b.fp(Code::FSqrt, w, x, x, x, rule),
            5 => b.and_c(x, sign - 1),
            6 => x,
            7 => b.alu_c(Code::Xor, 64, x, sign),
            8..=15 | 36 | 37 => {
                // ROUND, TRUNC, CEIL, FLOOR and CVT to an integer
                let to = if matches!(function, 8..=11 | 37) { 64 } else { 32 };
                if to == 64 && !self.wide_fpu() { return false; }
                let val = match function {
                    36 | 37 => b.fp(Code::FToInt, w, x, x, x, to as u64 | self.int_rule() | INT_ROUND),
                    9 | 13 => b.fp(Code::FToInt, w, x, x, x, to as u64 | self.int_rule()),
                    _ => {
                        // To the nearest, up or down
                        let rounding = [0, 3, 1, 2][function as usize & 3];
                        let kind = w as u64 | (to as u64) << 8 | rounding << 16 | ((self.int_rule() == INT_ARM) as u64) << 24;
                        let kind = b.c(kind);
                        b.call_fp(call_to_int, x, kind, kind)
                    }
                };
                self.set_fw(b, to, fd, val);
                return true;
            }
            /* MOVF and MOVT */ 17 if ft & 2 == 0 => {
                let (code, old) = (self.condition(b, ft >> 2), self.fw(b, w, fd));
                if ft & 1 != 0 { b.select(code, x, old) } else { b.select(code, old, x) }
            }
            /* MOVZ and MOVN */ 18 | 19 => {
                let (by, old) = (self.r(b, ft), self.fw(b, w, fd));
                if function == 18 { b.select(by, old, x) } else { b.select(by, x, old) }
            }
            /* RECIP and RSQRT */ 21 | 22 => {
                let x = if function == 22 { b.fp(Code::FSqrt, w, x, x, x, rule) } else { x };
                let one = b.c(if w == 64 { 1f64.to_bits() } else { 1f32.to_bits() as u64 });
                b.fp(Code::FDiv, w, one, x, x, rule)
            }
            32 | 33 => {
                let to = if function == 33 { 64 } else { 32 };
                if to == w || !self.can_hold(to, &[fd]) { return false; }
                let val = b.fp(Code::FConvert, w, x, x, x, rule);
                self.set_fw(b, to, fd, val);
                return true;
            }
            48..=63 if field(instr, 6, 2) == 0 => {
                // C.cond: any of the relations that the lowest three bits select
                let (y, signal) = (self.fw(b, w, ft), (function >> 3 & 1) as u64);
                let relations = [(2, Code::FEq), (4, Code::FLt), (1, Code::FUnordered)];
                let mut result = None;
                for (_, code) in relations.into_iter().filter(|&(bit, _)| function & bit != 0) {
                    // The first comparison raises the flags for all
                    let flags = signal | if result.is_some() { 2 } else { 0 };
                    let found = b.fp(code, w, x, y, y, flags);
                    result = Some(match result { Some(old) => b.or(old, found), None => found });
                }
                let val = result.unwrap_or_else(|| {
                    b.fp(Code::FUnordered, w, x, y, y, signal);
                    b.c(0)
                });
                self.set_condition(b, field(instr, 8, 3), val);
                return true;
            }
            _ => return false,
        };
        self.set_fw(b, w, fd, val);
        true
    }
}

impl FrontEnd for Mips {
    fn size(&self) -> usize { self.size }

    fn lift(&mut self, emu: &Emulator, b: &mut Builder, pc: u64) -> Result<u64, EmuExit> {
        let read = |at: u64| fetch(emu, at, 4).map(|instr| {
            if self.big { (instr as u32).swap_bytes() } else { instr as u32 }
        });
        let instr = read(pc)?;
        let next = pc.wrapping_add(4);
        self.size = 4;
        if Self::is_branch(instr) {
            let slot = read(next)?;
            self.size = 8;
            b.begin(pc);
            // Processors leave a branch in a delay slot undefined
            if Self::is_branch(slot) {
                b.stop(Stop::Illegal, slot as u64);
                return Ok(next);
            }
            let Some(branch) = self.branch(b, instr, pc) else {
                b.stop(Stop::Illegal, instr as u64);
                return Ok(next);
            };
            return Ok(self.take(b, branch, slot, pc));
        }
        b.begin(pc);
        let opcode = instr >> 26;
        if matches!(opcode, 0o32 | 0o33 | 0o54 | 0o55) && self.wide || matches!(opcode, 0o42 | 0o46 | 0o52 | 0o56) {
            let offset = read(next).ok().and_then(|second| self.pair(instr, second));
            if let Some(offset) = offset {
                let (base, rt) = (field(instr, 21, 5), field(instr, 16, 5));
                let w = if matches!(opcode, 0o42 | 0o46 | 0o52 | 0o56) { 32 } else { 64 };
                let addr = self.address(b, base, offset);
                if opcode >> 3 == 5 {
                    let val = self.r(b, rt);
                    self.store(b, w, addr, val);
                } else {
                    let val = self.load(b, w, addr);
                    self.set_rw(b, w, rt, val);
                }
                // The second half finds its work done
                b.begin(next);
                self.size = 8;
                return Ok(next.wrapping_add(4));
            }
        }
        self.simple(b, instr);
        Ok(next)
    }

    fn mode(&self) -> u64 { self.mode }
}
