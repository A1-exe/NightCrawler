// The parts of RISC-V that the intermediate language does not express: rare bit
// manipulation, cryptography, control registers, most atomics, the less common
// floating-point formats, and vectors. Blocks call `execute` for them.

pub mod crypto;
pub mod float;
pub mod rvc;
pub mod taint;
pub mod vector;

use crate::arch::Arch;
use crate::emu::{EmuExit, Emulator};
use crate::il::fp;
use crate::machine;
use crate::mmu::VirtAddr;
use crate::state::{FP, MXCSR, RESERVED, RESERVED_SIZE};

// Extensions for AT_HWCAP: IMAFDC, plus B and V where the architecture attribute
// of the libraries names them. Without an attribute, RV64 reports IMAFDCBV and
// RV32 reports IMAFDC.
pub fn hwcap(arch: Arch, isa: Option<&str>) -> u64 {
    let bit = |c: u8| 1u64 << (c - b'A');
    let mut bits = b"IMAFDC".iter().fold(0, |acc, &c| acc | bit(c));
    match isa {
        None => {
            if matches!(arch, Arch::Riscv64) {
                bits |= bit(b'B') | bit(b'V');
            }
        }
        Some(isa) => {
            let (mut b, mut zba, mut zbb, mut zbs, mut v) = (false, false, false, false, false);
            for ext in isa.split('_').skip(1) {
                match ext.trim_end_matches(|c: char| c.is_ascii_digit() || c == 'p') {
                    "b" => b = true,
                    "zba" => zba = true,
                    "zbb" => zbb = true,
                    "zbs" => zbs = true,
                    "v" => v = true,
                    _ => {}
                }
            }
            if b || (zba && zbb && zbs) {
                bits |= bit(b'B');
            }
            if v {
                bits |= bit(b'V');
            }
        }
    }
    bits
}

// An R-type instruction
#[derive(Debug)]
struct Rtype {
    funct7: u32,
    rs2:    Register,
    rs1:    Register,
    funct3: u32,
    rd:     Register,
}

impl From<u32> for Rtype {
    fn from(inst: u32) -> Self {
        Rtype {
            funct7: (inst >> 25) & 0b1111111,
            rs2:    Register::from((inst >> 20) & 0b11111),
            rs1:    Register::from((inst >> 15) & 0b11111),
            funct3: (inst >> 12) & 0b111,
            rd:     Register::from((inst >>  7) & 0b11111),
        }
    }
}

// An I-type instruction
#[derive(Debug)]
struct Itype {
    imm:    i32,
    rs1:    Register,
    funct3: u32,
    rd:     Register,
}

impl From<u32> for Itype {
    fn from(inst: u32) -> Self {
        Itype {
            imm:    (inst as i32) >> 20,
            rs1:    Register::from((inst >> 15) & 0b11111),
            funct3: (inst >> 12) & 0b111,
            rd:     Register::from((inst >>  7) & 0b11111),
        }
    }
}

// x0-x31, pc registers
#[allow(dead_code)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(usize)]
pub enum Register {
    Zero,
    Ra,
    Sp,
    Gp,
    Tp,
    T0,
    T1,
    T2,
    S0,
    S1,
    A0,
    A1,
    A2,
    A3,
    A4,
    A5,
    A6,
    A7,
    S2,
    S3,
    S4,
    S5,
    S6,
    S7,
    S8,
    S9,
    S10,
    S11,
    T3,
    T4,
    T5,
    T6,
    Pc
}

impl From<u32> for Register {
    fn from(val: u32) -> Self {
        assert!(val < 32); // Don't allow access to pc register
        unsafe {
            core::ptr::read_unaligned(&(val as usize) as *const usize as *const Register)
        }
    }
}

// Sign-extend the low 32 bits
pub fn sext_w(val: u64) -> u64 {
    val as i32 as i64 as u64
}

impl Emulator {
    pub fn reg(&self, reg: Register) -> u64 {
        self.regs.get(reg as usize)
    }

    pub fn set_reg(&mut self, reg: Register, val: u64) {
        if reg != Register::Zero {
            self.regs.set(reg as usize, val & self.word_mask());
        }
    }

    // All 128 bits of a floating-point register. Narrow values are NaN-boxed.
    pub fn raw_freg(&self, reg: usize) -> u128 {
        (self.regs.get(FP + 2 * reg + 1) as u128) << 64 | self.regs.get(FP + 2 * reg) as u128
    }

    pub fn set_raw_freg(&mut self, reg: usize, val: u128) {
        self.regs.set(FP + 2 * reg, val as u64);
        self.regs.set(FP + 2 * reg + 1, (val >> 64) as u64);
    }

    // Accrued exceptions: those of `execute`, and those of the host's unit
    pub fn accrued(&self) -> u8 {
        let host = self.regs.get(MXCSR) as u32;
        let flags = [(fp::INEXACT, 1), (fp::UNDERFLOW, 2), (fp::OVERFLOW, 4), (fp::DIVIDE, 8), (fp::INVALID, 16)];
        flags.iter().fold(self.fflags, |acc, &(from, to)| acc | if host & from != 0 { to } else { 0 })
    }

    fn set_accrued(&mut self, flags: u8) {
        self.fflags = flags & 0b11111;
        self.regs.set(MXCSR, self.regs.get(MXCSR) & !(fp::ALL_FLAGS as u64));
    }

    // Set the dynamic rounding mode. The decoder mode tells the front end when
    // the host knows no such mode: RMM, and the reserved ones.
    pub fn set_frm(&mut self, frm: u8) {
        self.frm = frm;
        let host = match frm { 1 => 3, 2 => 1, 3 => 2, _ => 0 };
        let mxcsr = self.regs.get(MXCSR) & !(3 << fp::ROUND_SHIFT);
        self.regs.set(MXCSR, mxcsr | host << fp::ROUND_SHIFT);
        self.regs.set(crate::state::MODE, (frm > 3) as u64);
    }

    // Execute one of the instructions that have no translation
    pub fn execute(&mut self, instr: u32) -> Result<(), EmuExit> {
        match instr & 0b1111111 {
            0b0010011 => {
                let itype: Itype = instr.into();
                let val = op_imm(itype.funct3, self.reg(itype.rs1), itype.imm).ok_or_else(|| self.illegal(instr))?;
                self.set_reg(itype.rd, val);
            }
            0b0011011 => {
                let itype: Itype = instr.into();
                let val = op_imm_32(itype.funct3, self.reg(itype.rs1), itype.imm)
                    .ok_or_else(|| self.illegal(instr))?;
                self.set_reg(itype.rd, val);
            }
            0b0110011 => {
                let rtype: Rtype = instr.into();
                let (rs1_val, rs2_val) = (self.reg(rtype.rs1), self.reg(rtype.rs2));
                let val = op(rtype.funct7, rtype.funct3, rs1_val, rs2_val).ok_or_else(|| self.illegal(instr))?;
                self.set_reg(rtype.rd, val);
            }
            0b0111011 => {
                let rtype: Rtype = instr.into();
                let (rs1_val, rs2_val) = (self.reg(rtype.rs1), self.reg(rtype.rs2));
                let val = op_32(rtype.funct7, rtype.funct3, rs1_val, rs2_val).ok_or_else(|| self.illegal(instr))?;
                self.set_reg(rtype.rd, val);
            }
            0b0001111 => {
                // CBO.ZERO clears one 64-byte block
                let itype: Itype = instr.into();
                let addr = self.reg(itype.rs1) & !63;
                self.memory.store_from(VirtAddr(addr as usize), &[0; 64])?;
            }
            0b0101111 => self.exec_atomic(instr)?,
            0b1110011 => self.exec_system(instr)?,

            // Floating-point and vector loads and stores share two opcodes
            0b0000111 | 0b0100111 => match (instr >> 12) & 0b111 {
                0b001..=0b100 => self.exec_fp_memory(instr)?,
                _ => self.exec_vector_memory(instr)?,
            },
            0b1000011 | 0b1000111 | 0b1001011 | 0b1001111 => self.exec_fp_fused(instr)?,
            0b1010011 => self.exec_fp(instr)?,
            0b1010111 => self.exec_vector(instr)?,
            0b1110111 => self.exec_vector_crypto(instr)?,
            _ => return Err(self.illegal(instr)),
        }
        Ok(())
    }

    // CSR accesses and the may-be-operations of Zimop
    fn exec_system(&mut self, instr: u32) -> Result<(), EmuExit> {
        let itype: Itype = instr.into();
        match itype.funct3 {
            0b000 if self.privileged() => match instr >> 25 {
                // SFENCE.VMA and its parts only concern the caches of the page tables
                0x09 | 0x0B | 0x0C | 0x11 | 0x31 => Ok(()),
                // WFI, SRET and MRET need the rest of the machine
                _ => machine::unsupported(self),
            },
            0b000 => Err(self.illegal(instr)),
            0b100 => {
                // MOP.R.n and MOP.RR.n write zero until an extension claims them
                if instr & 0xb200_0000 == 0x8200_0000 || instr & 0xb3c0_0000 == 0x81c0_0000 {
                    self.set_reg(itype.rd, 0);
                    Ok(())
                } else {
                    Err(self.illegal(instr))
                }
            }
            funct3 => {
                // Zicsr. The register field holds an immediate if bit 2 is set.
                let csr = instr >> 20;
                let field = (instr >> 15) & 0b11111;
                let operand = if funct3 & 0b100 != 0 { field as u64 } else { self.reg(itype.rs1) };

                let old = match self.read_csr(csr) {
                    Some(old) => old,
                    // Every other register came with the snapshot
                    None if self.privileged() => self.control(csr as u64)?,
                    None => return Err(self.illegal(instr)),
                };
                let new = match funct3 & 0b11 {
                    /* CSRRW */ 0b01 => Some(operand),
                    /* CSRRS, CSRRC without side effects */ _ if field == 0 => None,
                    /* CSRRS */ 0b10 => Some(old | operand),
                    /* CSRRC */ _ => Some(old & !operand),
                };
                if let Some(new) = new {
                    match self.write_csr(csr, new) {
                        Some(()) => {}
                        None if self.privileged() => self.set_control(csr as u64, new)?,
                        None => return Err(self.illegal(instr)),
                    }
                }
                self.set_reg(itype.rd, old);
                Ok(())
            }
        }
    }

    pub fn read_csr(&self, csr: u32) -> Option<u64> {
        Some(match csr {
            /* fflags */ 0x001 => self.accrued() as u64,
            /* frm */ 0x002 => self.frm as u64,
            /* fcsr */ 0x003 => (self.frm as u64) << 5 | self.accrued() as u64,
            /* vstart */ 0x008 => self.vector.vstart,
            /* vxsat */ 0x009 => self.vector.vxsat as u64,
            /* vxrm */ 0x00a => self.vector.vxrm as u64,
            /* vcsr */ 0x00f => (self.vector.vxrm as u64) << 1 | self.vector.vxsat as u64,
            // The instruction count drives every clock, so runs repeat exactly
            /* cycle, instret */ 0xc00 | 0xc02 => self.instret,
            /* time */ 0xc01 => self.now(),
            /* hpmcounter3..31 */ 0xc03..=0xc1f => 0,
            /* cycleh, timeh, instreth, hpmcounter3h..31h */ 0xc80..=0xc9f if self.arch == Arch::Riscv32 => {
                self.read_csr(csr - 0x80)? >> 32
            }
            /* vl */ 0xc20 => self.vector.vl,
            /* vtype */ 0xc21 => self.vector.vtype,
            /* vlenb */ 0xc22 => vector::VLENB as u64,
            _ => return None,
        })
    }

    pub fn write_csr(&mut self, csr: u32, val: u64) -> Option<()> {
        match csr {
            0x001 => self.set_accrued(val as u8),
            0x002 => self.set_frm(val as u8 & 0b111),
            0x003 => {
                self.set_accrued(val as u8);
                self.set_frm((val >> 5) as u8 & 0b111);
            }
            0x008 => self.vector.vstart = val % (vector::VLENB as u64 * 8),
            0x009 => self.vector.vxsat = val & 1 != 0,
            0x00a => self.vector.vxrm = val as u8 & 0b11,
            0x00f => {
                self.vector.vxsat = val & 1 != 0;
                self.vector.vxrm = (val >> 1) as u8 & 0b11;
            }
            // The counters and vl, vtype and vlenb are read-only
            _ => return None,
        }
        Some(())
    }

    // Read `size` bytes as a sign-extended integer
    fn read_signed(&self, addr: VirtAddr, size: usize) -> Result<u64, EmuExit> {
        Ok(match size {
            1 => self.memory.read::<i8>(addr)? as u64,
            2 => self.memory.read::<i16>(addr)? as u64,
            4 => self.memory.read::<i32>(addr)? as u64,
            _ => self.memory.read::<u64>(addr)?,
        })
    }

    fn write_sized(&mut self, addr: VirtAddr, size: usize, val: u64) -> Result<(), EmuExit> {
        Ok(match size {
            1 => self.memory.write(addr, val as u8)?,
            2 => self.memory.write(addr, val as u16)?,
            4 => self.memory.write(addr, val as u32)?,
            _ => self.memory.write(addr, val)?,
        })
    }

    // A extension, plus Zabha (byte and halfword), Zacas (compare-and-swap) and
    // Zalasr (load-acquire and store-release)
    fn exec_atomic(&mut self, instr: u32) -> Result<(), EmuExit> {
        let rtype: Rtype = instr.into();
        // The low two bits of funct7 (aq and rl) order the access. Guest threads
        // take turns on one hart, so they see every access in order anyway.
        let funct5 = rtype.funct7 >> 2;
        let addr = self.reg(rtype.rs1);
        let size = 1usize << rtype.funct3;
        let wide_cas = funct5 == 0b00101 && rtype.funct3 == 0b100;
        let word = matches!(rtype.funct3, 0b010 | 0b011);
        // Reject undefined operations before they touch memory
        let defined = match funct5 {
            /* LR, SC */ 0b00010 | 0b00011 => word,
            /* AMOCAS */ 0b00101 => rtype.funct3 <= 0b011 || wide_cas,
            /* Load-acquire */ 0b00110 => rtype.funct3 <= 0b011 && rtype.funct7 & 2 != 0 && rtype.rs2 == Register::Zero,
            /* Store-release */ 0b00111 => rtype.funct3 <= 0b011 && rtype.funct7 & 1 != 0 && rtype.rd == Register::Zero,
            /* AMOSWAP, and the rest with the low two bits clear */
            _ => rtype.funct3 <= 0b011 && (funct5 == 0b00001 || funct5 & 0b11 == 0),
        };
        if !defined {
            return Err(self.illegal(instr));
        }
        if addr % size as u64 != 0 {
            return Err(EmuExit::Misaligned(VirtAddr(addr as usize)));
        }

        let vaddr = VirtAddr(addr as usize);
        let rs2_val = self.reg(rtype.rs2);
        match funct5 {
            0b00010 => {
                // LR
                if rtype.rs2 != Register::Zero {
                    return Err(self.illegal(instr));
                }
                let val = self.read_signed(vaddr, size)?;
                self.regs.set(RESERVED, addr);
                self.regs.set(RESERVED_SIZE, size as u64);
                self.set_reg(rtype.rd, val);
            }
            0b00011 => {
                // SC
                let success = self.take_reservation(addr, size);
                if success {
                    self.write_sized(vaddr, size, rs2_val)?;
                }
                self.set_reg(rtype.rd, !success as u64);
            }
            0b00110 => self.set_reg(rtype.rd, self.read_signed(vaddr, size)?),
            0b00111 => self.write_sized(vaddr, size, rs2_val)?,
            0b00101 if wide_cas => {
                // AMOCAS.Q works on even-numbered register pairs
                let (rd, rs2) = (rtype.rd as u32, rtype.rs2 as u32);
                if (rd | rs2) & 1 != 0 {
                    return Err(self.illegal(instr));
                }
                let pair = |emu: &Self, reg: u32| match reg {
                    0 => 0,
                    _ => (emu.reg((reg + 1).into()) as u128) << 64 | emu.reg(reg.into()) as u128,
                };
                let old = self.memory.read::<u128>(vaddr)?;
                // The access needs write permission even if the comparison fails
                let new = if old == pair(self, rd) { pair(self, rs2) } else { old };
                self.memory.write(vaddr, new)?;
                if rd != 0 {
                    self.set_reg(rd.into(), old as u64);
                    self.set_reg((rd + 1).into(), (old >> 64) as u64);
                }
            }
            _ => {
                let old = self.read_signed(vaddr, size)?;
                // Compare at the width of the access
                let shift = 64 - 8 * size as u32;
                let operand = ((rs2_val << shift) as i64 >> shift) as u64;
                let new = match funct5 {
                    /* AMOSWAP */ 0b00001 => operand,
                    /* AMOADD */ 0b00000 => old.wrapping_add(operand),
                    /* AMOXOR */ 0b00100 => old ^ operand,
                    /* AMOAND */ 0b01100 => old & operand,
                    /* AMOOR */ 0b01000 => old | operand,
                    /* AMOMIN */ 0b10000 => (old as i64).min(operand as i64) as u64,
                    /* AMOMAX */ 0b10100 => (old as i64).max(operand as i64) as u64,
                    // Sign extension preserves the unsigned order
                    /* AMOMINU */ 0b11000 => old.min(operand),
                    /* AMOMAXU */ 0b11100 => old.max(operand),
                    /* AMOCAS */ 0b00101 => {
                        let expected = ((self.reg(rtype.rd) << shift) as i64 >> shift) as u64;
                        if old == expected { operand } else { old }
                    }
                    _ => return Err(self.illegal(instr)),
                };
                self.write_sized(vaddr, size, new)?;
                self.set_reg(rtype.rd, old);
            }
        }
        Ok(())
    }
}

// The functions below return None for encodings that no extension defines

#[inline(always)]
fn op_imm(funct3: u32, a: u64, imm: i32) -> Option<u64> {
    let imm_val = imm as i64 as u64;
    let shamt = imm as u32 & 0b111111;
    let mode = (imm as u32 >> 6) & 0b111111;

    Some(match funct3 {
        /* ADDI */ 0b000 => a.wrapping_add(imm_val),
        /* SLTI */ 0b010 => ((a as i64) < (imm_val as i64)) as u64,
        /* SLTIU */ 0b011 => (a < imm_val) as u64,
        /* XORI */ 0b100 => a ^ imm_val,
        /* ORI */ 0b110 => a | imm_val,
        /* ANDI */ 0b111 => a & imm_val,
        0b001 => match mode {
            /* SLLI */ 0b000000 => a << shamt,
            /* BSETI */ 0b001010 => a | 1 << shamt,
            /* BCLRI */ 0b010010 => a & !(1 << shamt),
            /* BINVI */ 0b011010 => a ^ 1 << shamt,
            /* SHA256*, SHA512*, SM3P* */ 0b000100 => return crypto::hash_sigma(shamt, a),
            0b001100 => match shamt {
                /* AES64IM */ 0 => crypto::aes64im(a),
                /* AES64KS1I */ 16..=26 => return crypto::aes64ks1i(a, shamt - 16),
                _ => return None,
            },
            0b011000 => match shamt {
                /* CLZ */ 0 => a.leading_zeros() as u64,
                /* CTZ */ 1 => a.trailing_zeros() as u64,
                /* CPOP */ 2 => a.count_ones() as u64,
                /* SEXT.B */ 4 => a as i8 as u64,
                /* SEXT.H */ 5 => a as i16 as u64,
                _ => return None,
            },
            _ => return None,
        },
        _ => match mode {
            /* SRLI */ 0b000000 => a >> shamt,
            /* SRAI */ 0b010000 => ((a as i64) >> shamt) as u64,
            /* RORI */ 0b011000 => a.rotate_right(shamt),
            /* BEXTI */ 0b010010 => a >> shamt & 1,
            /* ORC.B */ 0b001010 if shamt == 7 => {
                u64::from_le_bytes(a.to_le_bytes().map(|b| if b != 0 { 0xff } else { 0 }))
            }
            /* REV8 */ 0b011010 if shamt == 56 => a.swap_bytes(),
            /* BREV8 */ 0b011010 if shamt == 7 => crypto::brev8(a),
            _ => return None,
        },
    })
}

#[inline(always)]
fn op_imm_32(funct3: u32, a: u64, imm: i32) -> Option<u64> {
    let shamt = imm as u32 & 0b11111;
    let mode = (imm as u32 >> 5) & 0b1111111;
    let word = a as u32;

    Some(match (funct3, mode) {
        /* ADDIW */ (0b000, _) => sext_w(a.wrapping_add(imm as i64 as u64)),
        /* SLLIW */ (0b001, 0b0000000) => sext_w((word << shamt) as u64),
        /* SLLI.UW */ (0b001, 0b0000100 | 0b0000101) => (word as u64) << (imm as u32 & 0b111111),
        (0b001, 0b0110000) => match shamt {
            /* CLZW */ 0 => word.leading_zeros() as u64,
            /* CTZW */ 1 => word.trailing_zeros() as u64,
            /* CPOPW */ 2 => word.count_ones() as u64,
            _ => return None,
        },
        /* SRLIW */ (0b101, 0b0000000) => sext_w((word >> shamt) as u64),
        /* SRAIW */ (0b101, 0b0100000) => ((word as i32) >> shamt) as u64,
        /* RORIW */ (0b101, 0b0110000) => sext_w(word.rotate_right(shamt) as u64),
        _ => return None,
    })
}

// Carry-less multiplication
pub fn clmul(a: u64, b: u64) -> u128 {
    (0..64).filter(|i| b >> i & 1 != 0).fold(0, |acc, i| acc ^ (a as u128) << i)
}

#[inline(always)]
fn op(funct7: u32, funct3: u32, a: u64, b: u64) -> Option<u64> {
    let shamt = b as u32 & 0b111111;
    Some(match (funct7, funct3) {
        /* ADD */ (0b0000000, 0b000) => a.wrapping_add(b),
        /* SLL */ (0b0000000, 0b001) => a << shamt,
        /* SLT */ (0b0000000, 0b010) => ((a as i64) < (b as i64)) as u64,
        /* SLTU */ (0b0000000, 0b011) => (a < b) as u64,
        /* XOR */ (0b0000000, 0b100) => a ^ b,
        /* SRL */ (0b0000000, 0b101) => a >> shamt,
        /* OR */ (0b0000000, 0b110) => a | b,
        /* AND */ (0b0000000, 0b111) => a & b,
        /* SUB */ (0b0100000, 0b000) => a.wrapping_sub(b),
        /* SRA */ (0b0100000, 0b101) => ((a as i64) >> shamt) as u64,

        // M
        /* MUL */ (0b0000001, 0b000) => a.wrapping_mul(b),
        /* MULH */ (0b0000001, 0b001) => ((a as i64 as i128 * b as i64 as i128) >> 64) as u64,
        /* MULHSU */ (0b0000001, 0b010) => ((a as i64 as i128 * b as i128) >> 64) as u64,
        /* MULHU */ (0b0000001, 0b011) => ((a as u128 * b as u128) >> 64) as u64,
        // Division never traps. A zero divisor gives all ones, or the dividend.
        /* DIV */ (0b0000001, 0b100) => if b == 0 { !0 } else { (a as i64).wrapping_div(b as i64) as u64 },
        /* DIVU */ (0b0000001, 0b101) => a.checked_div(b).unwrap_or(!0),
        /* REM */ (0b0000001, 0b110) => if b == 0 { a } else { (a as i64).wrapping_rem(b as i64) as u64 },
        /* REMU */ (0b0000001, 0b111) => a.checked_rem(b).unwrap_or(a),

        // Zba
        /* SH1ADD */ (0b0010000, 0b010) => (a << 1).wrapping_add(b),
        /* SH2ADD */ (0b0010000, 0b100) => (a << 2).wrapping_add(b),
        /* SH3ADD */ (0b0010000, 0b110) => (a << 3).wrapping_add(b),

        // Zbb
        /* ANDN */ (0b0100000, 0b111) => a & !b,
        /* ORN */ (0b0100000, 0b110) => a | !b,
        /* XNOR */ (0b0100000, 0b100) => !(a ^ b),
        /* MIN */ (0b0000101, 0b100) => (a as i64).min(b as i64) as u64,
        /* MINU */ (0b0000101, 0b101) => a.min(b),
        /* MAX */ (0b0000101, 0b110) => (a as i64).max(b as i64) as u64,
        /* MAXU */ (0b0000101, 0b111) => a.max(b),
        /* ROL */ (0b0110000, 0b001) => a.rotate_left(shamt),
        /* ROR */ (0b0110000, 0b101) => a.rotate_right(shamt),

        // Zbc
        /* CLMUL */ (0b0000101, 0b001) => clmul(a, b) as u64,
        /* CLMULR */ (0b0000101, 0b010) => (clmul(a, b) >> 63) as u64,
        /* CLMULH */ (0b0000101, 0b011) => (clmul(a, b) >> 64) as u64,

        // Zbs
        /* BSET */ (0b0010100, 0b001) => a | 1 << shamt,
        /* BCLR */ (0b0100100, 0b001) => a & !(1 << shamt),
        /* BINV */ (0b0110100, 0b001) => a ^ 1 << shamt,
        /* BEXT */ (0b0100100, 0b101) => a >> shamt & 1,

        // Zicond
        /* CZERO.EQZ */ (0b0000111, 0b101) => if b == 0 { 0 } else { a },
        /* CZERO.NEZ */ (0b0000111, 0b111) => if b != 0 { 0 } else { a },

        // Zbkb and Zbkx
        /* PACK */ (0b0000100, 0b100) => a & 0xffff_ffff | b << 32,
        /* PACKH */ (0b0000100, 0b111) => a & 0xff | (b & 0xff) << 8,
        /* XPERM4 */ (0b0010100, 0b010) => crypto::xperm(a, b, 4),
        /* XPERM8 */ (0b0010100, 0b100) => crypto::xperm(a, b, 8),

        // Zknd, Zkne and Zksed
        /* AES64ES */ (0b0011001, 0b000) => crypto::aes64(a, b, false, false),
        /* AES64ESM */ (0b0011011, 0b000) => crypto::aes64(a, b, false, true),
        /* AES64DS */ (0b0011101, 0b000) => crypto::aes64(a, b, true, false),
        /* AES64DSM */ (0b0011111, 0b000) => crypto::aes64(a, b, true, true),
        /* AES64KS2 */ (0b0111111, 0b000) => crypto::aes64ks2(a, b),
        // The top two bits select a byte
        /* SM4ED */ (0b0011000 | 0b0111000 | 0b1011000 | 0b1111000, 0b000) => crypto::sm4(a, b, funct7 >> 5, false),
        /* SM4KS */ (0b0011010 | 0b0111010 | 0b1011010 | 0b1111010, 0b000) => crypto::sm4(a, b, funct7 >> 5, true),
        _ => return None,
    })
}

#[inline(always)]
fn op_32(funct7: u32, funct3: u32, a: u64, b: u64) -> Option<u64> {
    let shamt = b as u32 & 0b11111;
    let (aw, bw) = (a as u32, b as u32);
    let result = match (funct7, funct3) {
        /* ADDW */ (0b0000000, 0b000) => aw.wrapping_add(bw),
        /* SUBW */ (0b0100000, 0b000) => aw.wrapping_sub(bw),
        /* SLLW */ (0b0000000, 0b001) => aw << shamt,
        /* SRLW */ (0b0000000, 0b101) => aw >> shamt,
        /* SRAW */ (0b0100000, 0b101) => ((aw as i32) >> shamt) as u32,

        /* MULW */ (0b0000001, 0b000) => aw.wrapping_mul(bw),
        /* DIVW */ (0b0000001, 0b100) => if bw == 0 { !0 } else { (aw as i32).wrapping_div(bw as i32) as u32 },
        /* DIVUW */ (0b0000001, 0b101) => aw.checked_div(bw).unwrap_or(!0),
        /* REMW */ (0b0000001, 0b110) => if bw == 0 { aw } else { (aw as i32).wrapping_rem(bw as i32) as u32 },
        /* REMUW */ (0b0000001, 0b111) => aw.checked_rem(bw).unwrap_or(aw),

        /* ROLW */ (0b0110000, 0b001) => aw.rotate_left(shamt),
        /* RORW */ (0b0110000, 0b101) => aw.rotate_right(shamt),
        /* PACKW, and ZEXT.H when rs2 is zero */ (0b0000100, 0b100) => aw & 0xffff | bw << 16,

        // These produce a full 64-bit result
        /* ADD.UW */ (0b0000100, 0b000) => return Some((aw as u64).wrapping_add(b)),
        /* SH1ADD.UW */ (0b0010000, 0b010) => return Some(((aw as u64) << 1).wrapping_add(b)),
        /* SH2ADD.UW */ (0b0010000, 0b100) => return Some(((aw as u64) << 2).wrapping_add(b)),
        /* SH3ADD.UW */ (0b0010000, 0b110) => return Some(((aw as u64) << 3).wrapping_add(b)),
        _ => return None,
    };
    Some(sext_w(result as u64))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn bits(letters: &[u8]) -> u64 {
        letters.iter().fold(0, |acc, &c| acc | 1 << (c - b'A'))
    }

    #[test]
    fn hwcap_from_isa() {
        assert_eq!(
            hwcap(
                Arch::Riscv64,
                Some("rv64i2p1_m2p0_a2p1_f2p2_d2p2_c2p0_zicsr2p0_zifencei2p0_zmmul1p0_zaamo1p0_zalrsc1p0_zca1p0_zcd1p0"),
            ),
            bits(b"IMAFDC"),
        );
        assert_eq!(
            hwcap(
                Arch::Riscv64,
                Some("rv64i2p1_m2p0_a2p1_f2p2_d2p2_c2p0_b1p0_v1p0_zicsr2p0_zba1p0_zbb1p0_zbs1p0_zvl128b1p0"),
            ),
            bits(b"IMAFDCBV"),
        );
        assert_eq!(
            hwcap(Arch::Riscv64, Some("rv64i2p1_m2p0_a2p1_f2p2_d2p2_c2p0_zba1p0_zbb1p0_zbs1p0")),
            bits(b"IMAFDCB"),
        );
        assert_eq!(hwcap(Arch::Riscv64, None), bits(b"IMAFDCBV"));
    }
}
