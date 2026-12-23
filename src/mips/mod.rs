// Parts of the MIPS architecture that the intermediate language does not cover:
// the control registers of the floating-point unit and a few conversions

use crate::arm::fp::with_host;
use crate::emu::{EmuExit, Emulator};
use crate::il::fp::{ALL_FLAGS, ROUND_SHIFT};
use crate::il::mask;
use crate::lift::mips::NAN_2008;
use crate::softfloat::{Round, NV};
use crate::state::{CC_A, FPCR, FPSR, MODE, MXCSR};

// Sticky flags by bit of the host register and of FCSR
const FLAGS: [(u64, u64); 5] = [(1, 1 << 6), (4, 1 << 5), (8, 1 << 4), (16, 1 << 3), (32, 1 << 2)];
const FLUSH: u64 = 1 << 24;
// Parts of FCSR that only the guest reads: the enable bits, the flush mode and
// the rounding mode
const KEPT: u64 = FLUSH | 0xF80 | 3;

// The counter advances by one for each instruction
pub fn read_counter(emu: &mut Emulator, [rt, ..]: [u64; 3]) -> Result<(), EmuExit> {
    if rt != 0 { emu.set_gpr(rt as usize, crate::il::sext(emu.instret, 32)); }
    Ok(())
}

// MFC0, DMFC0, MTC0 and DMTC0. The arguments are the number of the register, the
// general register, and whether all 64 bits count.
pub fn read_system(emu: &mut Emulator, [id, rt, wide]: [u64; 3]) -> Result<(), EmuExit> {
    let val = emu.control(id)?;
    if rt != 0 { emu.set_gpr(rt as usize, if wide != 0 { val } else { crate::il::sext(val, 32) }); }
    Ok(())
}

pub fn write_system(emu: &mut Emulator, [id, rt, wide]: [u64; 3]) -> Result<(), EmuExit> {
    let val = if rt == 0 { 0 } else { emu.regs.get(rt as usize) };
    emu.set_control(id, if wide != 0 { val } else { crate::il::sext(val, 32) })
}

// Compose the control and status register
fn status(emu: &Emulator) -> u64 {
    let host = emu.regs.get(MXCSR);
    let flags: u64 = FLAGS.iter().filter(|(bit, _)| host & bit != 0).map(|(_, flag)| flag).sum();
    let codes = emu.regs.get(FPSR) & 0xFE | emu.regs.get(CC_A) & 1;
    let nan = if emu.regs.get(MODE) & NAN_2008 != 0 { 3 << 18 } else { 0 };
    emu.regs.get(FPCR) & KEPT | flags | nan | (codes & 1) << 23 | (codes >> 1) << 25
}

pub fn set_status(emu: &mut Emulator, val: u64) {
    let flags: u64 = FLAGS.iter().filter(|(_, flag)| val & flag != 0).map(|(bit, _)| bit).sum();
    let rounding = [0, 3, 2, 1][(val & 3) as usize];
    let flush = if val & FLUSH != 0 { 1 << 15 } else { 0 };
    emu.regs.set(FPCR, val & KEPT);
    emu.regs.set(CC_A, val >> 23 & 1);
    emu.regs.set(FPSR, val >> 24 & 0xFE);
    emu.regs.set(MXCSR, emu.regs.get(MXCSR) & !(ALL_FLAGS as u64 | 3 << ROUND_SHIFT | 1 << 15) | flags | rounding << ROUND_SHIFT | flush);
}

// CFC1. The other control registers show parts of FCSR.
pub fn read_control(emu: &mut Emulator, [register, rt, _]: [u64; 3]) -> Result<(), EmuExit> {
    let all = status(emu);
    let val = match register {
        // FIR: single, double and integer formats, and 64-bit registers
        0 => 0x0073_0000 | 1 << 22,
        25 => all >> 23 & 1 | (all >> 25) << 1,
        26 => all & 0x7C,
        28 => all & 0xF83 | all >> 22 & 4,
        31 => all,
        _ => return Err(emu.illegal(0x4440_0000 | (rt as u32) << 16 | (register as u32) << 11)),
    };
    if rt != 0 { emu.set_gpr(rt as usize, crate::il::sext(val, 32)); }
    Ok(())
}

pub fn write_control(emu: &mut Emulator, [register, rt, _]: [u64; 3]) -> Result<(), EmuExit> {
    let val = if rt == 0 { 0 } else { emu.regs.get(rt as usize) };
    let old = status(emu);
    let new = match register {
        25 => old & 0x017F_FFFF | (val & 1) << 23 | (val >> 1 & 0x7F) << 25,
        26 => old & !0x7C | val & 0x7C,
        28 => old & !(0xF83 | FLUSH) | val & 0xF83 | (val & 4) << 22,
        31 => val,
        _ => return Err(emu.illegal(0x44C0_0000 | (rt as u32) << 16 | (register as u32) << 11)),
    };
    set_status(emu, new);
    Ok(())
}

// Convert a number to an integer. `kind` holds the width of the number, the width
// of the integer, the rounding mode, and 1 for the rules of IEEE 754-2008.
pub extern "C" fn call_to_int(a: u64, kind: u64, _: u64) -> u64 {
    let to = (kind >> 8) as u8;
    let rm = [Round::NearestEven, Round::Up, Round::Down, Round::ToZero][(kind >> 16 & 3) as usize];
    with_host(0, |env| {
        let val = env.to_int(kind as u8, to, a, true, rm, 0);
        // Older processors give the largest integer for everything out of range
        if env.env.flags & NV != 0 && kind >> 24 & 1 == 0 { mask(to - 1) } else { val }
    })
}
