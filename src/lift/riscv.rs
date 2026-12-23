// RISC-V front end for RV32 and RV64.
//
// Integer instructions, plain loads and stores, common atomics, and arithmetic
// on single and double numbers become operations of the intermediate language.
// The helper `execute` performs everything else.

use crate::arch::Arch;
use crate::emu::{EmuExit, Emulator};
use crate::il::fp::{INT_RISCV, NAN_CANONICAL};
use crate::il::{slots, Builder, Code, Equality, Helper, Stop, Val, KEEP_MODE};
use crate::lift::{fetch, FrontEnd};
use crate::riscv::rvc;
use crate::state::{FP, RESERVED, RESERVED_SIZE};

pub struct Riscv {
    // Width of the integer registers
    xlen: u8,
    expand: &'static [u32; 1 << 16],
    // Only `execute` knows the current rounding mode
    soft_rounding: bool,
    // Single-precision values that this block put into a register, and which
    // therefore carry a valid NaN box
    boxed: [Option<Val>; 32],
    // Bytes of the current instruction
    size: usize,
}

fn run_execute(emu: &mut Emulator, [instr, ..]: [u64; 3]) -> Result<(), EmuExit> {
    if emu.taint.any() { emu.step_tainted(instr as u32) } else { emu.execute(instr as u32) }
}

impl Riscv {
    pub fn new(arch: Arch, mode: u64) -> Self {
        let wide = arch == Arch::Riscv64;
        Self {
            xlen: if wide { 64 } else { 32 }, expand: rvc::table(wide), soft_rounding: mode != 0, boxed: [None; 32], size: 0,
        }
    }

    // Leave the instruction to `execute`
    fn fall_back(&mut self, b: &mut Builder, instr: u32) {
        let rd = (instr >> 7 & 31) as usize;
        self.boxed = [None; 32];
        let writes = slots(&[rd, (rd + 1) % 32, FP + 2 * rd, FP + 2 * rd + 1, RESERVED, RESERVED_SIZE]) & !1;
        b.helper(Helper {
            run: run_execute,
            args: [instr as u64, 0, 0], reads: !0, writes, addresses: 0, exact: true,
        });
    }

    fn x(&self, b: &mut Builder, reg: usize) -> Val {
        if reg == 0 { b.c(0) } else { b.get(reg) }
    }

    fn set_x(&self, b: &mut Builder, reg: usize, val: Val) {
        if reg != 0 { b.set(reg, val); }
    }

    fn read_single(&self, b: &mut Builder, reg: usize) -> Val {
        if let Some(val) = self.boxed[reg] { return val; }
        let raw = b.get(FP + 2 * reg);
        let upper = b.shr(64, raw, 32);
        let valid = b.alu_c(Code::Eq, 64, upper, 0xFFFF_FFFF);
        let (low, nan) = (b.zext(32, raw), b.c(0x7FC0_0000));
        b.select(valid, low, nan)
    }

    fn read_float(&self, b: &mut Builder, w: u8, reg: usize) -> Val {
        if w == 32 { self.read_single(b, reg) } else { b.get(FP + 2 * reg) }
    }

    fn set_float(&mut self, b: &mut Builder, w: u8, reg: usize, val: Val) {
        self.boxed[reg] = (w == 32).then_some(val);
        let val = if w == 32 { b.alu_c(Code::Or, 64, val, 0xFFFF_FFFF << 32) } else { val };
        b.set(FP + 2 * reg, val);
        b.set_c(FP + 2 * reg + 1, !0);
    }

    // Instructions with a register or an immediate as their second operand.
    // Returns None for the ones that `execute` handles.
    fn alu(&self, b: &mut Builder, funct7: u32, funct3: u32, x: Val, y: Val) -> Option<Val> {
        let w = self.xlen;
        let wide = w == 64;
        // DIV, DIVU, REM and REMU
        if funct7 == 0x01 && funct3 >= 4 { super::check_divisor(b, w, y); }
        Some(match (funct7, funct3) {
            /* ADD */ (0x00, 0) => b.add(w, x, y),
            /* SUB */ (0x20, 0) => b.sub(w, x, y),
            /* SLL */ (0x00, 1) => b.alu(Code::Shl, w, x, y),
            /* SLT */ (0x00, 2) => b.alu(Code::LtS, w, x, y),
            /* SLTU */ (0x00, 3) => b.alu(Code::LtU, w, x, y),
            /* XOR */ (0x00, 4) => b.xor(x, y),
            /* SRL */ (0x00, 5) => b.alu(Code::Shr, w, x, y),
            /* SRA */ (0x20, 5) => b.alu(Code::Sar, w, x, y),
            /* OR */ (0x00, 6) => b.or(x, y),
            /* AND */ (0x00, 7) => b.and(x, y),
            /* MUL */ (0x01, 0) => b.alu(Code::Mul, w, x, y),
            /* MULH */ (0x01, 1) => b.alu(Code::MulHS, w, x, y),
            /* MULHSU */ (0x01, 2) => {
                // A negative x makes the unsigned product too large by y << w
                let high = b.alu(Code::MulHU, w, x, y);
                let sign = b.alu_c(Code::Sar, w, x, w as u64 - 1);
                let excess = b.and(sign, y);
                b.sub(w, high, excess)
            }
            /* MULHU */ (0x01, 3) => b.alu(Code::MulHU, w, x, y),
            /* DIV */ (0x01, 4) => b.alu(Code::DivS, w, x, y),
            /* DIVU */ (0x01, 5) => b.alu(Code::DivU, w, x, y),
            /* REM */ (0x01, 6) => b.alu(Code::RemS, w, x, y),
            /* REMU */ (0x01, 7) => b.alu(Code::RemU, w, x, y),
            /* SH1ADD, SH2ADD, SH3ADD */ (0x10, 2 | 4 | 6) => {
                let shifted = b.shl(w, x, funct3 as u64 / 2);
                b.add(w, shifted, y)
            }
            /* XNOR, ORN, ANDN */ (0x20, 4 | 6 | 7) => {
                let inverted = b.not(w, y);
                match funct3 {
                    4 => b.xor(x, inverted),
                    6 => b.or(x, inverted),
                    _ => b.and(x, inverted),
                }
            }
            /* MIN, MINU, MAX, MAXU */ (0x05, 4..=7) => {
                let less = b.alu(if funct3 & 1 == 0 { Code::LtS } else { Code::LtU }, w, x, y);
                if funct3 & 2 == 0 { b.select(less, x, y) } else { b.select(less, y, x) }
            }
            /* ROL */ (0x30, 1) => {
                let zero = b.c(0);
                let right = b.sub(w, zero, y);
                b.alu(Code::Ror, w, x, right)
            }
            /* ROR */ (0x30, 5) => b.alu(Code::Ror, w, x, y),
            /* BSET, BCLR, BINV */ (0x14 | 0x24 | 0x34, 1) => {
                let one = b.c(1);
                let bit = b.alu(Code::Shl, w, one, y);
                match funct7 {
                    0x14 => b.or(x, bit),
                    0x34 => b.xor(x, bit),
                    _ => {
                        let keep = b.not(w, bit);
                        b.and(x, keep)
                    }
                }
            }
            /* BEXT */ (0x24, 5) => {
                let shifted = b.alu(Code::Shr, w, x, y);
                b.and_c(shifted, 1)
            }
            /* CZERO.EQZ, CZERO.NEZ */ (0x07, 5 | 7) => {
                let zero = b.c(0);
                if funct3 == 5 { b.select(y, x, zero) } else { b.select(y, zero, x) }
            }
            /* ZEXT.H of RV32 */ (0x04, 4) if !wide => {
                let (low, high) = (b.zext(16, x), b.shl(32, y, 16));
                b.or(low, high)
            }
            _ => return None,
        })
    }

    fn alu_imm(&self, b: &mut Builder, instr: u32, x: Val) -> Option<Val> {
        let w = self.xlen;
        let funct3 = instr >> 12 & 7;
        let imm = (instr as i32 >> 20) as u64 & crate::il::mask(w);
        if !matches!(funct3, 1 | 5) {
            let y = b.c(imm);
            return self.alu(b, 0, funct3, x, y);
        }
        let (amount, kind) = if w == 64 { (imm & 63, (instr >> 26) << 1) } else { (imm & 31, instr >> 25) };
        match (kind, funct3, imm & 0xFFF) {
            /* CLZ, CTZ, CPOP */ (0x30, 1, 0x600..=0x602) => {
                let code = [Code::Clz, Code::Ctz, Code::Popcnt][imm as usize & 3];
                return Some(b.un(code, w, x));
            }
            /* SEXT.B, SEXT.H */ (0x30, 1, 0x604) => return Some(b.sext(8, w, x)),
            (0x30, 1, 0x605) => return Some(b.sext(16, w, x)),
            /* Others of the same group */ (0x30, 1, _) => return None,
            /* ORC.B: bytes that are not zero become all ones */ (_, 5, 0x287) => {
                let zero = b.c(0);
                let equal = b.alu(Code::PEq, 8, x, zero);
                return Some(b.alu_c(Code::Xor, 64, equal, !0));
            }
            /* REV8 */ (_, 5, 0x6B8) if w == 64 => return Some(b.un(Code::Bswap, 64, x)),
            (_, 5, 0x698) if w == 32 => return Some(b.un(Code::Bswap, 32, x)),
            _ => {}
        }
        let y = b.c(amount);
        // The immediate forms of these share their codes with the register forms
        matches!(kind, 0x00 | 0x20 | 0x30 | 0x14 | 0x24 | 0x34).then(|| self.alu(b, kind, funct3, x, y))?
    }

    // Instructions of RV64 that work on 32 bits
    fn alu_32(&self, b: &mut Builder, funct7: u32, funct3: u32, x: Val, y: Val) -> Option<Val> {
        let (low, other) = (b.zext(32, x), b.zext(32, y));
        if funct7 == 0x01 && funct3 >= 4 { super::check_divisor(b, 32, other); }
        let val = match (funct7, funct3) {
            /* ADDW */ (0x00, 0) => b.add(32, x, y),
            /* SUBW */ (0x20, 0) => b.sub(32, x, y),
            /* SLLW */ (0x00, 1) => b.alu(Code::Shl, 32, low, other),
            /* SRLW */ (0x00, 5) => b.alu(Code::Shr, 32, low, other),
            /* SRAW */ (0x20, 5) => b.alu(Code::Sar, 32, low, other),
            /* MULW */ (0x01, 0) => b.alu(Code::Mul, 32, x, y),
            /* DIVW */ (0x01, 4) => b.alu(Code::DivS, 32, low, other),
            /* DIVUW */ (0x01, 5) => b.alu(Code::DivU, 32, low, other),
            /* REMW */ (0x01, 6) => b.alu(Code::RemS, 32, low, other),
            /* REMUW */ (0x01, 7) => b.alu(Code::RemU, 32, low, other),
            /* ROLW */ (0x30, 1) => {
                let zero = b.c(0);
                let right = b.sub(32, zero, y);
                b.alu(Code::Ror, 32, low, right)
            }
            /* RORW */ (0x30, 5) => b.alu(Code::Ror, 32, low, other),
            /* ADD.UW, SH1ADD.UW, SH2ADD.UW, SH3ADD.UW */ (0x04, 0) | (0x10, 2 | 4 | 6) => {
                let shifted = b.shl(64, low, funct3 as u64 / 2);
                return Some(b.add(64, shifted, y));
            }
            /* PACKW and ZEXT.H */ (0x04, 4) => {
                let (low, high) = (b.zext(16, x), b.shl(32, y, 16));
                b.or(low, high)
            }
            _ => return None,
        };
        Some(b.sext(32, 64, val))
    }

    fn alu_imm_32(&self, b: &mut Builder, instr: u32, x: Val) -> Option<Val> {
        let (funct3, funct7, imm) = (instr >> 12 & 7, instr >> 25, (instr as i32 >> 20) as u64);
        let y = b.c(if funct3 == 0 { imm } else { imm & 31 });
        match (funct7, funct3, imm & 31) {
            /* ADDIW */ (_, 0, _) => self.alu_32(b, 0, 0, x, y),
            /* SLLI.UW */ (0x04 | 0x05, 1, _) => {
                let low = b.zext(32, x);
                Some(b.shl(64, low, imm & 63))
            }
            /* CLZW, CTZW, CPOPW */ (0x30, 1, kind @ 0..=2) => {
                let low = b.zext(32, x);
                Some(b.un([Code::Clz, Code::Ctz, Code::Popcnt][kind as usize], 32, low))
            }
            /* SLLIW, SRLIW, SRAIW, RORIW */ (0x00, ..) | (0x20 | 0x30, 5, _) => self.alu_32(b, funct7, funct3, x, y),
            _ => None,
        }
    }

    // Returns false for the operations that `execute` handles
    fn atomic(&self, b: &mut Builder, instr: u32, addr: Val) -> bool {
        let (rd, rs2) = ((instr >> 7 & 31) as usize, (instr >> 20 & 31) as usize);
        let (funct3, funct5) = (instr >> 12 & 7, instr >> 27);
        if !matches!(funct3, 2 | 3) || funct3 == 3 && self.xlen == 32 { return false; }
        let w = 8u8 << funct3;
        let size = w as u64 / 8;
        let code = match funct5 {
            /* LR */ 0b00010 if rs2 == 0 => None,
            /* AMOSWAP */ 0b00001 => None,
            /* AMOADD */ 0b00000 => Some(Code::Add),
            /* AMOXOR */ 0b00100 => Some(Code::Xor),
            /* AMOAND */ 0b01100 => Some(Code::And),
            /* AMOOR */ 0b01000 => Some(Code::Or),
            /* AMOMIN, AMOMAX */ 0b10000 | 0b10100 => Some(Code::LtS),
            /* AMOMINU, AMOMAXU */ 0b11000 | 0b11100 => Some(Code::LtU),
            _ => return false,
        };
        let offset = b.and_c(addr, size - 1);
        b.trap(offset, Stop::Misaligned, addr);
        let old = b.load(w, addr);
        if funct5 == 0b00010 {
            b.set(RESERVED, addr);
            b.set_c(RESERVED_SIZE, size);
        } else {
            let operand = self.x(b, rs2);
            let operand = b.zext(w, operand);
            let new = match code {
                None => operand,
                Some(code @ (Code::LtS | Code::LtU)) => {
                    let less = b.alu(code, w, old, operand);
                    if funct5 & 0b100 == 0 { b.select(less, old, operand) } else { b.select(less, operand, old) }
                }
                Some(code) => b.alu(code, w, old, operand),
            };
            b.store(w, addr, new);
        }
        let old = b.sext(w, self.xlen, old);
        self.set_x(b, rd, old);
        true
    }

    // Arithmetic on single and double numbers. Returns false for instructions
    // that `execute` handles.
    fn float(&mut self, b: &mut Builder, instr: u32) -> bool {
        let field = |lo: u32| (instr >> lo & 31) as usize;
        let (rd, rs1, rs2, rm) = (field(7), field(15), field(20), instr >> 12 & 7);
        let w = match instr >> 25 & 3 {
            0 => 32,
            1 => 64,
            _ => return false,
        };
        let rounds = !self.soft_rounding && rm == 7;
        let funct5 = instr >> 27;
        if instr & 0x7F != 0x53 {
            // FMADD, FMSUB, FNMSUB, FNMADD
            if !rounds { return false; }
            let sign = 1u64 << (w - 1);
            let (x, y) = (self.read_float(b, w, rs1), self.read_float(b, w, rs2));
            let z = self.read_float(b, w, funct5 as usize);
            let kind = instr >> 2 & 3;
            let x = if kind & 2 != 0 { b.alu_c(Code::Xor, 64, x, sign) } else { x };
            let z = if matches!(kind, 1 | 3) { b.alu_c(Code::Xor, 64, z, sign) } else { z };
            let result = b.fp(Code::FMa, w, x, y, z, NAN_CANONICAL);
            self.set_float(b, w, rd, result);
            return true;
        }
        match funct5 {
            0b00000..=0b00011 if rounds => {
                let code = [Code::FAdd, Code::FSub, Code::FMul, Code::FDiv][funct5 as usize];
                let (x, y) = (self.read_float(b, w, rs1), self.read_float(b, w, rs2));
                let result = b.fp(code, w, x, y, y, NAN_CANONICAL);
                self.set_float(b, w, rd, result);
            }
            0b01011 if rounds && rs2 == 0 => {
                let x = self.read_float(b, w, rs1);
                let result = b.fp(Code::FSqrt, w, x, x, x, NAN_CANONICAL);
                self.set_float(b, w, rd, result);
            }
            0b00100 if rm <= 2 => {
                // FSGNJ, FSGNJN, FSGNJX
                let sign = 1u64 << (w - 1);
                let (x, y) = (self.read_float(b, w, rs1), self.read_float(b, w, rs2));
                let y = if rm == 1 { b.alu_c(Code::Xor, 64, y, sign) } else { y };
                let y = b.and_c(y, sign);
                let result = if rm == 2 { b.xor(x, y) } else {
                    let magnitude = b.and_c(x, sign - 1);
                    b.or(magnitude, y)
                };
                self.set_float(b, w, rd, if rs1 == rs2 && rm == 0 { x } else { result });
            }
            0b01000 if (w, rs2) == (64, 0) || rounds && (w, rs2) == (32, 1) => {
                // FCVT.D.S and FCVT.S.D
                let from = 96 - w;
                let x = self.read_float(b, from, rs1);
                let result = b.fp(Code::FConvert, from, x, x, x, NAN_CANONICAL);
                self.set_float(b, w, rd, result);
            }
            0b10100 if rm <= 2 => {
                // FLE, FLT, FEQ
                let (code, signaling) = [(Code::FLe, 1), (Code::FLt, 1), (Code::FEq, 0)][rm as usize];
                let (x, y) = (self.read_float(b, w, rs1), self.read_float(b, w, rs2));
                let result = b.fp(code, w, x, y, y, signaling);
                self.set_x(b, rd, result);
            }
            0b11000 if (rm == 1 || rounds) && (rs2 == 0 || rs2 == 2 && self.xlen == 64) => {
                // FCVT.W and FCVT.L
                let to = if rs2 == 0 { 32 } else { 64 };
                let x = self.read_float(b, w, rs1);
                let round = if rm == 1 { 0 } else { crate::il::fp::INT_ROUND };
                let result = b.fp(Code::FToInt, w, x, x, x, to | INT_RISCV | round);
                let result = b.sext(to as u8, self.xlen, result);
                self.set_x(b, rd, result);
            }
            0b11010 if (rounds || (w, rs2) == (64, 0)) && (rs2 == 0 || rs2 == 2 && self.xlen == 64) => {
                // FCVT from W and L
                let x = self.x(b, rs1);
                let result = b.fp(Code::FFromInt, if rs2 == 0 { 32 } else { 64 }, x, x, x, w as u64);
                self.set_float(b, w, rd, result);
            }
            0b11100 if rs2 == 0 && rm == 0 && w <= self.xlen => {
                // FMV.X copies the raw bits
                let x = b.get(FP + 2 * rs1);
                let x = b.sext(w, self.xlen, x);
                self.set_x(b, rd, x);
            }
            0b11110 if rs2 == 0 && rm == 0 && w <= self.xlen => {
                let x = self.x(b, rs1);
                let x = b.zext(w, x);
                self.set_float(b, w, rd, x);
            }
            _ => return false,
        }
        true
    }
}

impl FrontEnd for Riscv {
    fn size(&self) -> usize { self.size }

    fn lift(&mut self, emu: &Emulator, b: &mut Builder, pc: u64) -> Result<u64, EmuExit> {
        let half = fetch(emu, pc, 2)? as u16;
        let (instr, length) = if half & 3 != 3 {
            (self.expand[half as usize], 2)
        } else {
            (fetch(emu, pc, 4)? as u32, 4)
        };
        b.begin(pc);
        self.size = length as usize;
        let w = self.xlen;
        let next = pc.wrapping_add(length) & crate::il::mask(w);
        // Zero marks an illegal compressed instruction
        if instr == 0 {
            b.stop(Stop::Illegal, half as u64);
            return Ok(next);
        }
        let field = |lo: u32| (instr >> lo & 31) as usize;
        let (rd, rs1, rs2, funct3, funct7) = (field(7), field(15), field(20), instr >> 12 & 7, instr >> 25);
        let imm = (instr as i32 >> 20) as u64;
        let store_imm = ((instr as i32 >> 25) << 5 | rd as i32) as u64;
        let relative = |offset: i32| pc.wrapping_add(offset as u64) & crate::il::mask(w);
        let illegal = |b: &mut Builder| {
            b.stop(Stop::Illegal, instr as u64);
            Ok(next)
        };
        match instr & 0x7F {
            /* LUI */ 0x37 => {
                let val = b.c((instr & !0xFFF) as i32 as u64 & crate::il::mask(w));
                self.set_x(b, rd, val);
            }
            /* AUIPC */ 0x17 => {
                let val = b.c(relative((instr & !0xFFF) as i32));
                self.set_x(b, rd, val);
            }
            /* JAL */ 0x6F => {
                let offset = (instr >> 31) << 20 | (instr >> 12 & 0xFF) << 12 | (instr >> 20 & 1) << 11 | (instr >> 21 & 0x3FF) << 1;
                let link = b.c(next);
                self.set_x(b, rd, link);
                return Ok(relative((offset as i32) << 11 >> 11));
            }
            /* JALR */ 0x67 if funct3 == 0 => {
                let base = self.x(b, rs1);
                let target = b.add_c(w, base, imm);
                let target = b.and_c(target, !1);
                let link = b.c(next);
                self.set_x(b, rd, link);
                b.jump_to(target);
            }
            /* Branches */ 0x63 if !matches!(funct3, 2 | 3) => {
                let offset = (instr >> 31) << 12 | (instr >> 7 & 1) << 11 | (instr >> 25 & 0x3F) << 5 | (instr >> 8 & 0xF) << 1;
                let code = [Code::Eq, Code::Ne, Code::Eq, Code::Eq, Code::LtS, Code::LeS, Code::LtU, Code::LeU][funct3 as usize];
                let (x, y) = (self.x(b, rs1), self.x(b, rs2));
                // BGE and BGEU compare the other way around
                let taken = if funct3 & 5 == 5 { b.alu(code, w, y, x) } else { b.alu(code, w, x, y) };
                // BEQ and BNE
                let test = (funct3 < 2 && rs1 != rs2).then_some(Equality { w, x, y, gate: None });
                b.branch_on(taken, relative((offset as i32) << 19 >> 19), next, test);
            }
            /* Loads */ 0x03 if funct3 < 7 && (w == 64 || !matches!(funct3, 3 | 6)) => {
                let base = self.x(b, rs1);
                let addr = b.add_c(w, base, imm);
                let size = 8 << (funct3 & 3);
                let val = b.load(size, addr);
                let val = if funct3 & 4 == 0 { b.sext(size, w, val) } else { val };
                self.set_x(b, rd, val);
            }
            /* Stores */ 0x23 if funct3 < 3 || funct3 == 3 && w == 64 => {
                let (base, val) = (self.x(b, rs1), self.x(b, rs2));
                let addr = b.add_c(w, base, store_imm);
                b.store(8 << funct3, addr, val);
            }
            opcode @ (0x13 | 0x1B | 0x33 | 0x3B) => {
                let x = self.x(b, rs1);
                let val = match opcode {
                    0x13 => self.alu_imm(b, instr, x),
                    0x1B if w == 64 => self.alu_imm_32(b, instr, x),
                    0x1B | 0x3B if w == 32 => None,
                    _ => {
                        let y = self.x(b, rs2);
                        if opcode == 0x33 { self.alu(b, funct7, funct3, x, y) } else { self.alu_32(b, funct7, funct3, x, y) }
                    }
                };
                match val {
                    Some(val) => {
                        // Lowering the stack pointer opens a new frame, whose bytes
                        // hold leftovers of earlier calls
                        const SP: usize = 2;
                        if rd == SP && rs1 == SP { b.push(Code::Forget, 64, val, x, 0, 0); }
                        self.set_x(b, rd, val);
                    }
                    None if w == 64 => self.fall_back(b, instr),
                    None => return illegal(b),
                }
            }
            0x0F => match (funct3, imm) {
                // FENCE, FENCE.TSO, PAUSE and FENCE.I order memory accesses
                // between harts or fetches. Guest threads share one hart.
                (0 | 1, _) => {}
                /* CBO.INVAL, CBO.CLEAN, CBO.FLUSH */ (2, 0..=2) if rd == 0 => {}
                /* CBO.ZERO */ (2, 4) if rd == 0 => self.fall_back(b, instr),
                _ => return illegal(b),
            },
            0x2F => {
                let addr = self.x(b, rs1);
                if !self.atomic(b, instr, addr) { self.fall_back(b, instr); }
            }
            0x73 => match instr {
                /* ECALL */ 0x0000_0073 => {
                    b.set_c(crate::state::NEXT_PC, next);
                    b.stop(Stop::Syscall, 0);
                }
                /* EBREAK */ 0x0010_0073 => b.stop(Stop::Breakpoint, 0),
                /* WRS.NTO, WRS.STO */ 0x00D0_0073 | 0x01D0_0073 => {}
                _ => {
                    self.fall_back(b, instr);
                    // Writing the rounding mode may select other translations
                    if matches!(instr >> 20, 2 | 3) && matches!(funct3, 1..=3 | 5..=7) {
                        b.jump(next, KEEP_MODE);
                    }
                }
            },
            opcode @ (0x07 | 0x27) if matches!(funct3, 2 | 3) => {
                // FLW, FLD, FSW, FSD
                let size = 8 << funct3;
                let base = self.x(b, rs1);
                if opcode == 0x07 {
                    let addr = b.add_c(w, base, imm);
                    let val = b.load(size, addr);
                    self.set_float(b, size, rd, val);
                } else {
                    let addr = b.add_c(w, base, store_imm);
                    let val = b.get(FP + 2 * rs2);
                    b.store(size, addr, val);
                }
            }
            0x43 | 0x47 | 0x4B | 0x4F | 0x53 => if !self.float(b, instr) { self.fall_back(b, instr); },
            0x07 | 0x27 if matches!(funct3, 1 | 4) => self.fall_back(b, instr),
            0x07 | 0x27 | 0x57 | 0x77 if w == 64 => self.fall_back(b, instr),
            _ => return illegal(b),
        }
        Ok(next)
    }
}
