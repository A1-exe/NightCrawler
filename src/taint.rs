// Undefined bits in registers.
//
// Copying uninitialized memory is harmless, and compilers do it all the time:
// struct padding, unions and bit-fields travel through registers with the rest
// of a word. This module follows each undefined bit instead of faulting at the
// load. The guest gets a report once the bit decides something: a branch, an
// address, an allocation size or an argument of a system call.
//
// The rules resemble those of Valgrind's Memcheck. They stay exact for copies
// and bit manipulation, and turn pessimistic for multiplications and the like.
//
// Programs rarely hold undefined bits, so the interpreter tests a single word
// and calls this module only while some register has any.

use crate::crypto::{brev8, xperm};
use crate::emu::{EmuExit, Emulator, Register};
use crate::mmu::{Undefined, VirtAddr};

#[derive(Clone)]
pub struct Taint {
    // Registers with undefined bits: x0-x31, then f0-f31, then v0-v31. All
    // other registers have zeros in the arrays below.
    live: u128,
    x: [u64; 32],
    f: [u128; 32],
    // Address of the memory that each undefined value came from
    origins: [usize; 96],
}

const F: usize = 32;
const V: usize = 64;

impl Taint {
    pub fn new() -> Self {
        Self { live: 0, x: [0; 32], f: [0; 32], origins: [0; 96] }
    }

    #[inline(always)]
    pub fn any(&self) -> bool {
        self.live != 0
    }

    pub fn reset(&mut self, other: &Self) {
        if self.any() || other.any() { self.clone_from(other); }
    }

    fn mark(&mut self, index: usize, undefined: bool, origin: usize) {
        if undefined {
            self.live |= 1 << index;
            self.origins[index] = origin;
        } else {
            self.live &= !(1 << index);
        }
    }

    pub fn x(&self, reg: usize) -> u64 { self.x[reg] }

    pub fn set_x(&mut self, reg: usize, bits: u64, origin: usize) {
        if reg != 0 {
            self.x[reg] = bits;
            self.mark(reg, bits != 0, origin);
        }
    }

    pub fn f(&self, reg: usize) -> u128 { self.f[reg] }

    pub fn set_f(&mut self, reg: usize, bits: u128, origin: usize) {
        self.f[reg] = bits;
        self.mark(F + reg, bits != 0, origin);
    }

    // The vector unit keeps the bits itself. This table knows which registers
    // have any.
    pub fn any_vector(&self) -> bool { self.live >> V != 0 }
    pub fn set_v(&mut self, reg: usize, undefined: bool, origin: usize) { self.mark(V + reg, undefined, origin); }
    pub fn v(&self, reg: usize) -> bool { self.live >> (V + reg) & 1 != 0 }

    pub fn origin_x(&self, reg: usize) -> usize { self.origins[reg] }
    pub fn origin_f(&self, reg: usize) -> usize { self.origins[F + reg] }
    pub fn origin_v(&self, reg: usize) -> usize { self.origins[V + reg] }
}

// A value together with its undefined bits
#[derive(Clone, Copy)]
struct Val {
    val: u64,
    undef: u64,
}

const ALL: u64 = !0;

impl Val {
    fn defined(val: u64) -> Self { Self { val, undef: 0 } }

    // Smallest and largest value that the undefined bits allow
    fn min(self) -> u64 { self.val & !self.undef }
    fn max(self) -> u64 { self.val | self.undef }

    fn map(self, f: impl Fn(u64) -> u64) -> Self { Self { val: f(self.val), undef: f(self.undef) } }
    fn low_word(self) -> Self { self.map(|v| v as u32 as u64) }
    fn inverted(self) -> Self { Self { val: !self.val, ..self } }
    // Move the sign bit, so that unsigned comparisons order signed values
    fn biased(self) -> Self { Self { val: self.val ^ 1 << 63, ..self } }
}

fn add(a: Val, b: Val) -> u64 {
    a.undef | b.undef | (a.min().wrapping_add(b.min()) ^ a.max().wrapping_add(b.max()))
}

fn sub(a: Val, b: Val) -> u64 {
    a.undef | b.undef | (a.min().wrapping_sub(b.max()) ^ a.max().wrapping_sub(b.min()))
}

// A defined zero decides an AND, and a defined one decides an OR
fn and(a: Val, b: Val) -> u64 { (a.undef | b.undef) & a.max() & b.max() }
fn or(a: Val, b: Val) -> u64 { and(a.inverted(), b.inverted()) }

// Whether the undefined bits leave the result of `a < b` open
fn less_open(a: Val, b: Val) -> bool {
    a.max() >= b.min() && a.min() < b.max()
}

// The same for `a == b`, which one defined difference decides
fn equal_open(a: Val, b: Val) -> bool {
    let undef = a.undef | b.undef;
    undef != 0 && (a.val ^ b.val) & !undef == 0
}

// An undefined bit affects every higher bit of a product
fn smear_up(undef: u64) -> u64 {
    if undef == 0 { 0 } else { ALL << undef.trailing_zeros() }
}

fn any(a: Val, b: Val) -> u64 {
    if a.undef | b.undef != 0 { ALL } else { 0 }
}

// Counts lie between 0 and 64
fn count(low: u32, high: u32) -> u64 {
    if low == high { 0 } else { 0x7F }
}

fn sext_w(val: u64) -> u64 {
    val as i32 as u64
}

// Undefined bits of the result of OP and OP-IMM instructions
fn alu(funct7: u32, funct3: u32, a: Val, b: Val) -> u64 {
    let n = b.val as u32 & 63;
    let amount_defined = b.undef & 63 == 0;
    let shift = |f: &dyn Fn(u64) -> u64| if amount_defined { f(a.undef) } else { ALL };
    match (funct7, funct3) {
        /* ADD */ (0b0000000, 0b000) => add(a, b),
        /* SUB */ (0b0100000, 0b000) => sub(a, b),
        /* SLL */ (0b0000000, 0b001) => shift(&|u| u << n),
        /* SRL */ (0b0000000, 0b101) => shift(&|u| u >> n),
        /* SRA */ (0b0100000, 0b101) => shift(&|u| (u as i64 >> n) as u64),
        /* SLT */ (0b0000000, 0b010) => less_open(a.biased(), b.biased()) as u64,
        /* SLTU */ (0b0000000, 0b011) => less_open(a, b) as u64,
        /* XOR, XNOR */ (0b0000000 | 0b0100000, 0b100) => a.undef | b.undef,
        /* OR */ (0b0000000, 0b110) => or(a, b),
        /* AND */ (0b0000000, 0b111) => and(a, b),
        /* ANDN */ (0b0100000, 0b111) => and(a, b.inverted()),
        /* ORN */ (0b0100000, 0b110) => or(a, b.inverted()),
        /* MUL, CLMUL */ (0b0000001, 0b000) | (0b0000101, 0b001) => smear_up(a.undef | b.undef),
        /* SH1ADD, SH2ADD, SH3ADD */ (0b0010000, 0b010 | 0b100 | 0b110) => add(a.map(|v| v << (funct3 / 2)), b),
        /* MIN, MINU, MAX, MAXU */ (0b0000101, 0b100..=0b111) => {
            let (x, y) = if funct3 & 1 == 0 { (a.biased(), b.biased()) } else { (a, b) };
            if less_open(x, y) {
                a.undef | b.undef | (a.val ^ b.val)
            } else if (x.val < y.val) == (funct3 & 2 == 0) {
                a.undef
            } else {
                b.undef
            }
        }
        /* ROL */ (0b0110000, 0b001) => shift(&|u| u.rotate_left(n)),
        /* ROR */ (0b0110000, 0b101) => shift(&|u| u.rotate_right(n)),
        /* BSET, BCLR */ (0b0010100 | 0b0100100, 0b001) => shift(&|u| u & !(1 << n)),
        /* BINV */ (0b0110100, 0b001) => shift(&|u| u),
        /* BEXT */ (0b0100100, 0b101) => shift(&|u| u >> n & 1) & 1,
        /* CZERO.EQZ, CZERO.NEZ */ (0b0000111, 0b101 | 0b111) => {
            let zero = Val::defined(0);
            if equal_open(b, zero) {
                a.max()
            } else if (b.val == 0) == (funct3 == 0b101) {
                0
            } else {
                a.undef
            }
        }
        /* PACK */ (0b0000100, 0b100) => a.undef & 0xffff_ffff | b.undef << 32,
        /* PACKH */ (0b0000100, 0b111) => a.undef & 0xff | (b.undef & 0xff) << 8,
        /* XPERM4, XPERM8 */ (0b0010100, 0b010 | 0b100) if b.undef == 0 => xperm(a.undef, b.val, 2 * funct3),
        _ => any(a, b),
    }
}

// The same for OP-32. Every result except those marked sign-extends.
fn alu_32(funct7: u32, funct3: u32, a: Val, b: Val) -> u64 {
    let n = b.val as u32 & 31;
    let (wa, wb) = (a.low_word(), b.low_word());
    let shift = |f: &dyn Fn(u32) -> u32| if b.undef & 31 == 0 { f(a.undef as u32) as u64 } else { ALL };
    sext_w(match (funct7, funct3) {
        /* ADDW */ (0b0000000, 0b000) => add(wa, wb),
        /* SUBW */ (0b0100000, 0b000) => sub(wa, wb),
        /* SLLW */ (0b0000000, 0b001) => shift(&|u| u << n),
        /* SRLW */ (0b0000000, 0b101) => shift(&|u| u >> n),
        /* SRAW */ (0b0100000, 0b101) => shift(&|u| (u as i32 >> n) as u32),
        /* ROLW */ (0b0110000, 0b001) => shift(&|u| u.rotate_left(n)),
        /* RORW */ (0b0110000, 0b101) => shift(&|u| u.rotate_right(n)),
        /* MULW */ (0b0000001, 0b000) => smear_up(wa.undef | wb.undef),
        /* PACKW */ (0b0000100, 0b100) => a.undef & 0xffff | (b.undef & 0xffff) << 16,
        // Full 64-bit results: ADD.UW and SH1ADD.UW up to SH3ADD.UW
        (0b0000100, 0b000) => return add(wa, b),
        (0b0010000, 0b010 | 0b100 | 0b110) => return add(wa.map(|v| v << (funct3 / 2)), b),
        _ => any(wa, wb),
    })
}

fn alu_imm(funct3: u32, a: Val, imm: i32) -> u64 {
    let b = Val::defined(imm as i64 as u64);
    let (mode, amount) = (imm as u32 >> 6 & 0b111111, Val::defined(imm as u64 & 63));
    if !matches!(funct3, 0b001 | 0b101) {
        return alu(0, funct3, a, b);
    }
    match (funct3, mode, amount.val) {
        /* CLZ */ (0b001, 0b011000, 0) => count(a.max().leading_zeros(), a.min().leading_zeros()),
        /* CTZ */ (0b001, 0b011000, 1) => count(a.max().trailing_zeros(), a.min().trailing_zeros()),
        /* CPOP */ (0b001, 0b011000, 2) => count(a.min().count_ones(), a.max().count_ones()),
        /* SEXT.B */ (0b001, 0b011000, 4) => a.undef as i8 as u64,
        /* SEXT.H */ (0b001, 0b011000, 5) => a.undef as i16 as u64,
        /* SHA, SM3, AES */ (0b001, 0b000100 | 0b001100, _) => any(a, a),
        /* ORC.B */ (0b101, 0b001010, 7) => {
            let (min, max) = (a.min().to_le_bytes(), a.max().to_le_bytes());
            // One defined bit decides a byte
            u64::from_le_bytes(std::array::from_fn(|i| if min[i] == 0 && max[i] != 0 { 0xFF } else { 0 }))
        }
        /* REV8 */ (0b101, 0b011010, 56) => a.undef.swap_bytes(),
        /* BREV8 */ (0b101, 0b011010, 7) => brev8(a.undef),
        // The remaining immediates match the register forms
        _ => alu(mode << 1, funct3, a, amount),
    }
}

fn alu_imm_32(funct3: u32, a: Val, imm: i32) -> u64 {
    let b = Val::defined(imm as i64 as u64);
    let (mode, amount) = (imm as u32 >> 5 & 0b1111111, Val::defined(imm as u64 & 31));
    let word = a.low_word();
    match (funct3, mode, amount.val) {
        /* ADDIW */ (0b000, _, _) => alu_32(0, 0, a, b),
        /* SLLI.UW */ (0b001, 0b0000100 | 0b0000101, _) => word.undef << (imm as u32 & 63),
        /* CLZW */ (0b001, 0b0110000, 0) => {
            count((word.max() as u32).leading_zeros(), (word.min() as u32).leading_zeros())
        }
        /* CTZW */ (0b001, 0b0110000, 1) => {
            count((word.max() as u32).trailing_zeros(), (word.min() as u32).trailing_zeros())
        }
        /* CPOPW */ (0b001, 0b0110000, 2) => count(word.min().count_ones(), word.max().count_ones()),
        _ => alu_32(mode, funct3, a, amount),
    }
}

impl Emulator {
    fn tainted(&self, reg: usize) -> Val {
        Val { val: self.reg(Register::from(reg as u32)), undef: self.taint.x(reg) }
    }

    // Report a register whose undefined bits decide something
    pub fn require_x(&self, reg: usize) -> Result<(), EmuExit> {
        if self.taint.x(reg) == 0 { Ok(()) } else { Err(EmuExit::UninitUse(VirtAddr(self.taint.origin_x(reg)))) }
    }

    // Report the first undefined argument of a system or library call
    pub fn require_arguments(&self, count: usize) -> Result<(), EmuExit> {
        if !self.taint.any() { return Ok(()); }
        (0..count).try_for_each(|i| self.require_x(Register::A0 as usize + i))
    }

    pub fn require_syscall_number(&self) -> Result<(), EmuExit> {
        self.require_x(Register::A7 as usize)
    }

    // Accept the undefined value behind a report, so that the guest can
    // continue. Registers that got it from the same place count as defined too.
    pub fn accept_uninit(&mut self, exit: &EmuExit) {
        match *exit {
            EmuExit::UninitFault(addr) => self.memory.accept_uninit(addr),
            EmuExit::UninitUse(VirtAddr(origin)) => {
                for i in 0..32 {
                    if self.taint.origin_x(i) == origin { self.taint.set_x(i, 0, 0); }
                    if self.taint.origin_f(i) == origin { self.taint.set_f(i, 0, 0); }
                    if self.taint.v(i) && self.taint.origin_v(i) == origin { self.define_vector(i); }
                }
            }
            _ => {}
        }
    }

    // Declare every register defined, as a signal handler finds them
    pub fn clear_taint(&mut self) {
        if self.taint.any() {
            self.taint = Taint::new();
            self.vector.undefined.fill(0);
        }
    }

    // Load into an integer register after the ordinary check failed
    #[cold]
    pub fn load_undefined(&mut self, rd: Register, addr: VirtAddr, size: usize, signed: bool, cause: EmuFault) -> Result<(), EmuExit> {
        let (data, undefined) = self.memory.read_undefined(addr, size, cause)?;
        let shift = 64 - 8 * size as u32;
        let extend = |v: u64| if signed { ((v << shift) as i64 >> shift) as u64 } else { v };
        self.set_reg(rd, extend(data as u64));
        self.taint.set_x(rd as usize, extend(undefined.bits as u64), undefined.origin);
        Ok(())
    }

    // Load `size` raw bytes for a floating-point register, and record the state
    // of the register
    #[cold]
    pub fn load_undefined_float(&mut self, rd: usize, addr: VirtAddr, size: usize, cause: EmuFault) -> Result<u128, EmuExit> {
        let (data, undefined) = self.memory.read_undefined(addr, size, cause)?;
        self.taint.set_f(rd, undefined.bits, undefined.origin);
        Ok(data)
    }

    // Execute one instruction while some register holds undefined bits
    #[cold]
    pub fn step_tainted(&mut self, instr: u32, length: u64) -> Result<(), EmuExit> {
        let field = |lo: u32| (instr >> lo & 0b11111) as usize;
        let (rd, rs1, rs2) = (field(7), field(15), field(20));
        let (funct3, funct7, imm) = (instr >> 12 & 0b111, instr >> 25, instr as i32 >> 20);
        let (a, b) = (self.tainted(rs1), self.tainted(rs2));
        let origin = |taint: &Taint| if a.undef != 0 { taint.origin_x(rs1) } else { taint.origin_x(rs2) };
        let same = rs1 == rs2;

        // Undefined bits of the integer result, if the instruction has one
        let result = match instr & 0b1111111 {
            /* LUI, AUIPC, JAL */ 0b0110111 | 0b0010111 | 0b1101111 => 0,
            /* JALR */ 0b1100111 => {
                self.require_x(rs1)?;
                0
            }
            /* Branches */ 0b1100011 => {
                let open = !same && match funct3 {
                    0b000 | 0b001 => equal_open(a, b),
                    0b100 | 0b101 => less_open(a.biased(), b.biased()),
                    _ => less_open(a, b),
                };
                if open { return Err(EmuExit::UninitUse(VirtAddr(origin(&self.taint)))); }
                return self.execute(instr, length);
            }
            /* Loads */ 0b0000011 => {
                self.require_x(rs1)?;
                // The load sets the state again if the memory is undefined
                self.taint.set_x(rd, 0, 0);
                return self.execute(instr, length);
            }
            /* Stores */ 0b0100011 => {
                self.require_x(rs1)?;
                if b.undef == 0 || funct3 > 0b011 { return self.execute(instr, length); }
                let offset = (instr as i32 >> 25 << 5) | rd as i32;
                let addr = VirtAddr(a.val.wrapping_add(offset as u64) as usize);
                let undefined = Undefined { bits: b.undef as u128, origin: self.taint.origin_x(rs2) };
                self.memory.write_undefined(addr, &b.val.to_le_bytes()[..1 << funct3], undefined)?;
                self.set_reg(Register::Pc, self.reg(Register::Pc).wrapping_add(length));
                return Ok(());
            }
            /* OP-IMM */ 0b0010011 if a.undef != 0 => alu_imm(funct3, a, imm),
            /* OP-IMM-32 */ 0b0011011 if a.undef != 0 => alu_imm_32(funct3, a, imm),
            // Combining a register with itself often clears it
            /* OP: SUB, XOR, ANDN, XNOR, ORN */ 0b0110011 if same
                && matches!((funct7, funct3), (0b0100000, 0b000 | 0b100 | 0b110 | 0b111) | (0, 0b100)) => 0,
            /* OP */ 0b0110011 if a.undef | b.undef != 0 => alu(funct7, funct3, a, b),
            /* OP-32 */ 0b0111011 if a.undef | b.undef != 0 => alu_32(funct7, funct3, a, b),
            /* Defined operands */ 0b0010011 | 0b0011011 | 0b0110011 | 0b0111011 => 0,
            /* CBO.ZERO */ 0b0001111 => {
                self.require_x(rs1)?;
                return self.execute(instr, length);
            }
            /* Atomics */ 0b0101111 => {
                self.require_x(rs1)?;
                self.require_x(rs2)?;
                if funct7 >> 2 == 0b00101 { self.require_x(rd)?; }
                self.taint.set_x(rd, 0, 0);
                return self.execute(instr, length);
            }
            0b1110011 => {
                if funct3 & 0b100 == 0 && funct3 != 0 { self.require_x(rs1)?; }
                if funct3 == 0 { return self.execute(instr, length); }
                0
            }
            _ => return self.step_tainted_unit(instr, length),
        };
        let origin = origin(&self.taint);
        self.execute(instr, length)?;
        self.taint.set_x(rd, result, origin);
        Ok(())
    }

    // Floating-point and vector instructions
    fn step_tainted_unit(&mut self, instr: u32, length: u64) -> Result<(), EmuExit> {
        let field = |lo: u32| (instr >> lo & 0b11111) as usize;
        let (rd, rs1, rs2, rs3) = (field(7), field(15), field(20), (instr >> 27) as usize);
        let funct3 = instr >> 12 & 0b111;
        let width = match instr >> 25 & 0b11 { 0 => 32, 1 => 64, 2 => 16, _ => 128 };
        let mask: u128 = !0 >> (128 - width);
        match instr & 0b1111111 {
            opcode @ (0b0000111 | 0b0100111) if matches!(funct3, 0b001..=0b100) => {
                self.require_x(rs1)?;
                if opcode == 0b0000111 {
                    self.taint.set_f(rd, 0, 0);
                    return self.execute(instr, length);
                }
                let size = 1 << funct3;
                let bits = self.taint.f(rs2) & (!0 >> (128 - 8 * size));
                if bits == 0 { return self.execute(instr, length); }
                let offset = (instr as i32 >> 25 << 5) | rd as i32;
                let addr = VirtAddr(self.reg(Register::from(rs1 as u32)).wrapping_add(offset as u64) as usize);
                let data = self.fregs[rs2].to_le_bytes();
                let undefined = Undefined { bits, origin: self.taint.origin_f(rs2) };
                self.memory.write_undefined(addr, &data[..size], undefined)?;
                self.set_reg(Register::Pc, self.reg(Register::Pc).wrapping_add(length));
                Ok(())
            }
            0b1000011 | 0b1000111 | 0b1001011 | 0b1001111 => {
                let source = [rs1, rs2, rs3].into_iter().find(|&r| self.taint.f(r) != 0);
                let origin = source.map_or(0, |r| self.taint.origin_f(r));
                self.execute(instr, length)?;
                self.taint.set_f(rd, if source.is_some() { mask } else { 0 }, origin);
                Ok(())
            }
            0b1010011 => {
                let funct5 = instr >> 27;
                // FCVT from integers, FMV to floating point, FMVP and FLI
                let from_int = matches!(funct5, 0b11010 | 0b11110 | 0b10110);
                let one = matches!(funct5, 0b01011 | 0b01000 | 0b11000 | 0b11100);
                let (a, b) = if from_int { (self.taint.x(rs1) as u128, 0) }
                    else { (self.taint.f(rs1), if one { 0 } else { self.taint.f(rs2) }) };
                let origin = match () {
                    _ if from_int => self.taint.origin_x(rs1),
                    _ if a != 0 => self.taint.origin_f(rs1),
                    _ => self.taint.origin_f(rs2),
                };
                let some = a | b != 0;
                let result = match funct5 {
                    /* FSGNJ, FSGNJN, FSGNJX */ 0b00100 => {
                        let sign = 1u128 << (width - 1);
                        let magnitude = a & mask & !sign;
                        magnitude | (b | if funct3 == 0b010 { a } else { 0 }) & sign
                    }
                    /* FMV.X */ 0b11100 if funct3 == 0 && width < 128 => {
                        let shift = 64 - width;
                        (((a as u64) << shift) as i64 >> shift) as u64 as u128
                    }
                    /* FMV to floating point */ 0b11110 if rs2 == 0 => a & mask,
                    /* Comparisons */ 0b10100 if some => 1,
                    _ if some => mask,
                    _ => 0,
                };
                self.execute(instr, length)?;
                if matches!(funct5, 0b10100 | 0b11000 | 0b11100) {
                    self.taint.set_x(rd, result as u64, origin);
                } else {
                    self.taint.set_f(rd, result, origin);
                }
                Ok(())
            }
            _ => self.step_tainted_vector(instr, length),
        }
    }
}

pub type EmuFault = crate::mmu::MmuError;
