// Scalar floating-point instructions (F, D, Q, Zfh, Zfa and Zfbfmin)

use crate::emu::{EmuExit, Emulator};
use crate::mmu::VirtAddr;
use crate::riscv::Register;
use crate::softfloat::{self as sf, Bits, Env, Format, Round, NX};

fn fields(instr: u32) -> (usize, usize, usize, u32) {
    let reg = |lo: u32| (instr >> lo & 0b11111) as usize;
    (reg(7), reg(15), reg(20), instr >> 12 & 0b111)
}

fn format(code: u32) -> Option<Format> {
    Some(match code {
        0b00 => sf::S,
        0b01 => sf::D,
        0b10 => sf::H,
        0b11 => sf::Q,
        _ => return None,
    })
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Arith { Add, Sub, Mul, Div }

// Use the host FPU for a double or single operation, if that is exact enough.
//
// The host always rounds to nearest even and its flags are out of reach. Both
// stop mattering once the guest uses that mode and NX is already set, as long as
// the operation cannot raise any other flag: finite operands and a result well
// inside the normal range rule those out.
#[inline(always)]
fn host_arith(f: Format, op: Arith, a: u64, b: u64, env: &Env) -> Option<u64> {
    if env.rm != Round::NearestEven || env.flags & NX == 0 {
        return None;
    }
    macro_rules! compute {
        ($float:ty, $bits:ty) => {{
            let (x, y) = (<$float>::from_bits(a as $bits), <$float>::from_bits(b as $bits));
            let r = match op {
                Arith::Add => x + y,
                Arith::Sub => x - y,
                Arith::Mul => x * y,
                Arith::Div => x / y,
            };
            let safe = x.is_finite() && y.is_finite() && r.is_finite()
                && r.abs() >= 2.0 * <$float>::MIN_POSITIVE;
            safe.then(|| r.to_bits() as u64)
        }};
    }
    if f == sf::D {
        compute!(f64, u64)
    } else if f == sf::S {
        compute!(f32, u32)
    } else {
        None
    }
}

pub fn arith<T: Bits>(f: Format, op: Arith, a: T, b: T, env: &mut Env) -> T {
    if let Some(result) = host_arith(f, op, a.wide() as u64, b.wide() as u64, env) {
        return T::narrow(result as u128);
    }
    match op {
        Arith::Add => sf::add(f, a, b, env),
        Arith::Sub => sf::sub(f, a, b, env),
        Arith::Mul => sf::mul(f, a, b, env),
        Arith::Div => sf::div(f, a, b, env),
    }
}

// fsgnj, fsgnjn and fsgnjx
pub fn sign_inject<T: Bits>(f: Format, kind: u32, a: T, b: T) -> T {
    let (a, b, mask) = (a.wide(), b.wide(), f.sign_bit::<u128>());
    let sign = match kind {
        0 => b,
        1 => !b,
        _ => a ^ b,
    };
    T::narrow((a & !mask) | (sign & mask))
}

// Compute ±(x * y) ± z with one rounding
pub fn fused<T: Bits>(f: Format, x: T, y: T, z: T, neg_product: bool, neg_addend: bool, env: &mut Env) -> T {
    let flip = |v: T, neg: bool| if neg { sign_inject(f, 1, v, v) } else { v };
    sf::fma(f, flip(x, neg_product), y, flip(z, neg_addend), env)
}

impl Emulator {
    // Read a register. A narrow value without a valid NaN box reads as NaN.
    #[inline(always)]
    pub fn freg<T: Bits>(&self, f: Format, reg: usize) -> T {
        let val = self.raw_freg(reg);
        if f == sf::Q {
            return T::narrow(val);
        }
        let boxed = !0u128 << f.width();
        if val & boxed == boxed { T::narrow(val & !boxed) } else { f.nan() }
    }

    #[inline(always)]
    pub fn set_freg<T: Bits>(&mut self, f: Format, reg: usize, val: T) {
        let val = val.wide();
        self.set_raw_freg(reg, if f == sf::Q { val } else { val | !0u128 << f.width() });
    }

    // Environment for an instruction's rounding mode field. 7 selects frm.
    pub fn float_env(&self, rm: u32) -> Option<Env> {
        let rm = if rm == 0b111 { self.frm } else { rm as u8 };
        Some(Env { rm: Round::from_frm(rm)?, flags: self.fflags })
    }

    pub fn exec_fp_memory(&mut self, instr: u32) -> Result<(), EmuExit> {
        let (rd, rs1, rs2, width) = fields(instr);
        let base = self.reg(Register::from(rs1 as u32));
        if instr & 0b0100000 == 0 {
            let addr = VirtAddr((base.wrapping_add((instr as i32 >> 20) as u64) & self.word_mask()) as usize);
            let (format, val) = match width {
                /* FLH */ 0b001 => (sf::H, self.memory.read::<u16>(addr).map(|v| v as u128)),
                /* FLW */ 0b010 => (sf::S, self.memory.read::<u32>(addr).map(|v| v as u128)),
                /* FLD */ 0b011 => (sf::D, self.memory.read::<u64>(addr).map(|v| v as u128)),
                /* FLQ */ 0b100 => (sf::Q, self.memory.read::<u128>(addr)),
                _ => return Err(self.illegal(instr)),
            };
            let val = match val {
                Ok(val) => val,
                Err(cause) => self.load_undefined_float(rd, addr, 1 << width, cause)?,
            };
            self.set_freg(format, rd, val);
        } else {
            let imm = (instr as i32 >> 25 << 5) | rd as i32;
            let addr = VirtAddr((base.wrapping_add(imm as u64) & self.word_mask()) as usize);
            // Stores copy the low bits and ignore the NaN box
            let val = self.raw_freg(rs2);
            match width {
                /* FSH */ 0b001 => self.memory.write(addr, val as u16)?,
                /* FSW */ 0b010 => self.memory.write(addr, val as u32)?,
                /* FSD */ 0b011 => self.memory.write(addr, val as u64)?,
                /* FSQ */ 0b100 => self.memory.write(addr, val)?,
                _ => return Err(self.illegal(instr)),
            }
        }
        Ok(())
    }

    // FMADD, FMSUB, FNMSUB and FNMADD
    pub fn exec_fp_fused(&mut self, instr: u32) -> Result<(), EmuExit> {
        if format(instr >> 25 & 0b11) == Some(sf::Q) {
            self.fp_fused::<u128>(instr)
        } else {
            self.fp_fused::<u64>(instr)
        }
    }

    fn fp_fused<T: Bits>(&mut self, instr: u32) -> Result<(), EmuExit> {
        let (rd, rs1, rs2, rm) = fields(instr);
        let rs3 = (instr >> 27) as usize;
        let (Some(f), Some(mut env)) = (format(instr >> 25 & 0b11), self.float_env(rm)) else {
            return Err(self.illegal(instr));
        };
        let (a, b, c) = (self.freg::<T>(f, rs1), self.freg::<T>(f, rs2), self.freg::<T>(f, rs3));
        let (negate_product, negate_addend) = match instr >> 2 & 0b11 {
            /* FMADD */ 0b00 => (false, false),
            /* FMSUB */ 0b01 => (false, true),
            /* FNMSUB */ 0b10 => (true, false),
            /* FNMADD */ _ => (true, true),
        };
        let result = fused(f, a, b, c, negate_product, negate_addend, &mut env);
        self.set_freg(f, rd, result);
        self.fflags = env.flags;
        Ok(())
    }

    // Every OP-FP instruction
    pub fn exec_fp(&mut self, instr: u32) -> Result<(), EmuExit> {
        let done = if format(instr >> 25 & 0b11) == Some(sf::Q) {
            self.try_fp::<u128>(instr)
        } else {
            self.try_fp::<u64>(instr)
        };
        done.ok_or_else(|| self.illegal(instr))
    }

    fn try_fp<T: Bits>(&mut self, instr: u32) -> Option<()> {
        let (rd, rs1, rs2, rm) = fields(instr);
        let f = format(instr >> 25 & 0b11)?;
        let int_rd = Register::from(rd as u32);
        let int_rs1 = self.reg(Register::from(rs1 as u32));

        match instr >> 27 {
            funct5 @ 0b00000..=0b00011 => {
                let op = match funct5 {
                    /* FADD */ 0b00000 => Arith::Add,
                    /* FSUB */ 0b00001 => Arith::Sub,
                    /* FMUL */ 0b00010 => Arith::Mul,
                    /* FDIV */ _ => Arith::Div,
                };
                let mut env = self.float_env(rm)?;
                let result = arith(f, op, self.freg::<T>(f, rs1), self.freg(f, rs2), &mut env);
                self.set_freg(f, rd, result);
                self.fflags = env.flags;
            }
            0b01011 if rs2 == 0 => {
                // FSQRT
                let mut env = self.float_env(rm)?;
                let result = sf::sqrt(f, self.freg::<T>(f, rs1), &mut env);
                self.set_freg(f, rd, result);
                self.fflags = env.flags;
            }
            0b00100 if rm <= 0b010 => {
                // FSGNJ, FSGNJN, FSGNJX
                let result = sign_inject(f, rm, self.freg::<T>(f, rs1), self.freg(f, rs2));
                self.set_freg(f, rd, result);
            }
            0b00101 if rm <= 0b011 => {
                // FMIN, FMAX, FMINM, FMAXM
                let mut env = self.float_env(0)?;
                let (a, b) = (self.freg::<T>(f, rs1), self.freg::<T>(f, rs2));
                let result = sf::min_max(f, a, b, rm & 1 != 0, rm & 2 != 0, &mut env);
                self.set_freg(f, rd, result);
                self.fflags = env.flags;
            }
            0b01000 if matches!(rs2, 4 | 5) => {
                // FROUND, FROUNDNX
                let mut env = self.float_env(rm)?;
                let result = sf::round_to_integral(f, self.freg::<T>(f, rs1), rs2 == 5, &mut env);
                self.set_freg(f, rd, result);
                self.fflags = env.flags;
            }
            0b01000 => {
                // FCVT between formats
                let mut env = self.float_env(rm)?;
                let (from, to) = match (f, rs2) {
                    /* FCVT.BF16.S */ (sf::H, 8) => (sf::S, sf::B),
                    /* FCVT.S.BF16 */ (sf::S, 6) => (sf::B, sf::S),
                    _ => (format(rs2 as u32)?, f),
                };
                if from == to { return None; }
                if from == sf::Q {
                    let result: T = sf::convert(from, to, self.freg::<u128>(from, rs1), &mut env);
                    self.set_freg(to, rd, result);
                } else {
                    let result: T = sf::convert(from, to, self.freg::<u64>(from, rs1), &mut env);
                    self.set_freg(to, rd, result);
                }
                self.fflags = env.flags;
            }
            0b10100 => {
                let mut env = self.float_env(0)?;
                let (a, b) = (self.freg::<T>(f, rs1), self.freg::<T>(f, rs2));
                let result = match rm {
                    /* FLE */ 0b000 => sf::le(f, a, b, true, &mut env),
                    /* FLT */ 0b001 => sf::lt(f, a, b, true, &mut env),
                    /* FEQ */ 0b010 => sf::eq(f, a, b, &mut env),
                    /* FLEQ */ 0b100 => sf::le(f, a, b, false, &mut env),
                    /* FLTQ */ 0b101 => sf::lt(f, a, b, false, &mut env),
                    _ => return None,
                };
                self.set_reg(int_rd, result as u64);
                self.fflags = env.flags;
            }
            0b11000 => {
                let mut env = self.float_env(rm)?;
                let a = self.freg::<T>(f, rs1);
                let result = match rs2 {
                    /* FCVT.W */ 0 => sf::to_int(f, a, 32, true, &mut env),
                    // Results of 32 bits sign-extend, even unsigned ones
                    /* FCVT.WU */ 1 => sf::to_int(f, a, 32, false, &mut env) as i32 as u64,
                    /* FCVT.L */ 2 => sf::to_int(f, a, 64, true, &mut env),
                    /* FCVT.LU */ 3 => sf::to_int(f, a, 64, false, &mut env),
                    /* FCVTMOD.W.D */ 8 if f == sf::D && rm == 0b001 => {
                        sf::to_int32_modular(a.wide() as u64, &mut env)
                    }
                    _ => return None,
                };
                self.set_reg(int_rd, result);
                self.fflags = env.flags;
            }
            0b11010 => {
                let mut env = self.float_env(rm)?;
                let signed = |v: i64| (v < 0, v.unsigned_abs());
                let (sign, mag) = match rs2 {
                    /* FCVT from W */ 0 => signed(int_rs1 as i32 as i64),
                    /* FCVT from WU */ 1 => (false, int_rs1 as u32 as u64),
                    /* FCVT from L */ 2 => signed(int_rs1 as i64),
                    /* FCVT from LU */ 3 => (false, int_rs1),
                    _ => return None,
                };
                let result: T = sf::from_int(f, sign, mag, &mut env);
                self.set_freg(f, rd, result);
                self.fflags = env.flags;
            }
            0b11100 if rs2 == 0 && rm == 0 && f != sf::Q => {
                // FMV.X copies the raw bits and sign-extends them
                let shift = 64 - f.width();
                let val = ((self.raw_freg(rs1) as u64) << shift) as i64 >> shift;
                self.set_reg(int_rd, val as u64);
            }
            0b11100 if rs2 == 1 && rm == 0 && f == sf::Q => {
                // FMVH.X.Q
                self.set_reg(int_rd, (self.raw_freg(rs1) >> 64) as u64);
            }
            0b10110 if rm == 0 && f == sf::Q => {
                // FMVP.Q.X
                let high = self.reg(Register::from(rs2 as u32));
                self.set_raw_freg(rd, (high as u128) << 64 | int_rs1 as u128);
            }
            0b11100 if rs2 == 0 && rm == 1 => {
                // FCLASS
                self.set_reg(int_rd, sf::classify(f, self.freg::<T>(f, rs1)));
            }
            0b11110 if rs2 == 0 && rm == 0 && f != sf::Q => {
                // FMV to a floating-point register
                self.set_freg(f, rd, int_rs1);
            }
            0b11110 if rs2 == 1 && rm == 0 => {
                // FLI
                self.set_freg(f, rd, sf::load_immediate::<T>(f, rs1));
            }
            _ => return None,
        }
        Some(())
    }
}
