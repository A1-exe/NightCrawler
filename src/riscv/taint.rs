// Undefined bits in the instructions that `execute` performs (see il/taint.rs)

use crate::emu::{EmuExit, Emulator};
use crate::mmu::{MmuError, Undefined, VirtAddr};
use crate::riscv::Register;
use crate::state::Taint;

impl Emulator {
    fn require_x(&self, reg: usize) -> Result<(), EmuExit> {
        self.require(reg)
    }

    // Load `size` raw bytes for a floating-point register, and record the state
    // of the register
    #[cold]
    pub fn load_undefined_float(&mut self, rd: usize, addr: VirtAddr, size: usize, cause: MmuError) -> Result<u128, EmuExit> {
        let (data, undefined) = self.memory.read_undefined(addr, size, 0, cause)?;
        self.taint.set_f(rd, undefined.bits, undefined.origin);
        Ok(data)
    }

    // Execute one instruction while some register holds undefined bits
    #[cold]
    pub fn step_tainted(&mut self, instr: u32) -> Result<(), EmuExit> {
        let field = |lo: u32| (instr >> lo & 0b11111) as usize;
        let (rd, rs1, rs2) = (field(7), field(15), field(20));
        let (funct3, funct7) = (instr >> 12 & 0b111, instr >> 25);
        let origin = |taint: &Taint| if taint.x(rs1) != 0 { taint.origin_x(rs1) } else { taint.origin_x(rs2) };
        // Undefined bits of the integer result
        let result = match instr & 0b1111111 {
            /* OP-IMM, OP-IMM-32 */ 0b0010011 | 0b0011011 => if self.taint.x(rs1) != 0 { !0 } else { 0 },
            /* OP, OP-32 */ 0b0110011 | 0b0111011 => if self.taint.x(rs1) | self.taint.x(rs2) != 0 { !0 } else { 0 },
            /* CBO.ZERO */ 0b0001111 => {
                self.require_x(rs1)?;
                return self.execute(instr);
            }
            /* Atomics */ 0b0101111 => {
                self.require_x(rs1)?;
                self.require_x(rs2)?;
                if funct7 >> 2 == 0b00101 { self.require_x(rd)?; }
                self.taint.set_x(rd, 0, 0);
                return self.execute(instr);
            }
            /* CSR accesses */ 0b1110011 => {
                if funct3 & 0b100 == 0 { self.require_x(rs1)?; }
                0
            }
            _ => return self.step_tainted_unit(instr),
        };
        let origin = origin(&self.taint);
        self.execute(instr)?;
        self.taint.set_x(rd, result, origin);
        Ok(())
    }

    // Floating-point and vector instructions
    fn step_tainted_unit(&mut self, instr: u32) -> Result<(), EmuExit> {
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
                    return self.execute(instr);
                }
                let size = 1 << funct3;
                let bits = self.taint.f(rs2) & (!0 >> (128 - 8 * size));
                if bits == 0 { return self.execute(instr); }
                let offset = (instr as i32 >> 25 << 5) | rd as i32;
                let addr = VirtAddr(self.reg(Register::from(rs1 as u32)).wrapping_add(offset as u64) as usize);
                let data = self.raw_freg(rs2).to_le_bytes();
                let undefined = Undefined { bits, origin: self.taint.origin_f(rs2) };
                self.memory.write_undefined(addr, &data[..size], undefined)?;
                Ok(())
            }
            0b1000011 | 0b1000111 | 0b1001011 | 0b1001111 => {
                let source = [rs1, rs2, rs3].into_iter().find(|&r| self.taint.f(r) != 0);
                let origin = source.map_or(0, |r| self.taint.origin_f(r));
                self.execute(instr)?;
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
                self.execute(instr)?;
                if matches!(funct5, 0b10100 | 0b11000 | 0b11100) {
                    self.taint.set_x(rd, result as u64, origin);
                } else {
                    self.taint.set_f(rd, result, origin);
                }
                Ok(())
            }
            _ => self.step_tainted_vector(instr),
        }
    }
}
