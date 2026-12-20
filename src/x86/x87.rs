// The older floating-point unit of x86 with its stack of 80-bit registers.
//
// The host has the same unit, so it does the arithmetic. This module keeps the
// guest's registers in memory between instructions and loads what each one needs.

use std::arch::asm;

use crate::emu::{EmuExit, Emulator};
use crate::mmu::VirtAddr;
use crate::state::{CC_A, CC_OP, SCRATCH};
use crate::x86::{T0, T1};

// Control word after a reset: round to nearest with the full precision
const CW_DEFAULT: u16 = 0x037F;

// Bits of the status word
const INVALID: u16 = 1;
const STACK: u16 = 0x40;
const C0: u16 = 0x100;
const C1: u16 = 0x200;
const C2: u16 = 0x400;
const C3: u16 = 0x4000;

// A register in the layout that FLD and FSTP use
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(C, align(16))]
pub struct F80 {
    fraction: u64,
    sign_exp: u16,
}

impl F80 {
    const ZERO: Self = Self { fraction: 0, sign_exp: 0 };
    // The NaN that stands for an invalid operation
    const INDEFINITE: Self = Self { fraction: 3 << 62, sign_exp: 0xFFFF };

    fn is_nan(self) -> bool { self.sign_exp & 0x7FFF == 0x7FFF && self.fraction << 1 != 0 }

    fn bytes(self) -> [u8; 10] {
        let mut out = [0; 10];
        out[..8].copy_from_slice(&self.fraction.to_le_bytes());
        out[8..].copy_from_slice(&self.sign_exp.to_le_bytes());
        out
    }

    fn from_bytes(bytes: &[u8]) -> Self {
        Self {
            fraction: u64::from_le_bytes(bytes[..8].try_into().unwrap()),
            sign_exp: u16::from_le_bytes(bytes[8..10].try_into().unwrap()),
        }
    }
}

#[derive(Clone)]
pub struct X87 {
    // Registers by their physical number
    regs: [F80; 8],
    // One bit for each register that holds a value
    valid: u8,
    top: u8,
    control: u16,
    // Status word without the top of the stack
    status: u16,
}

impl Default for X87 {
    fn default() -> Self { Self { regs: [F80::ZERO; 8], valid: 0, top: 0, control: CW_DEFAULT, status: 0 } }
}

// What the host's unit holds after FNSAVE
#[repr(C, align(16))]
struct Saved {
    control: u32,
    status: u32,
    tags: u32,
    pointers: [u32; 4],
    regs: [u8; 80],
}

// Run an instruction on one or two registers and save everything
fn special<const OP: u8>(control: u16, st0: F80, st1: F80) -> Saved {
    let mut out = Saved { control: 0, status: 0, tags: 0, pointers: [0; 4], regs: [0; 80] };
    unsafe {
        asm!("fldcw word ptr [{c}]", "fld tbyte ptr [{b}]", "fld tbyte ptr [{a}]", ".byte 0xD9, {op}", "fnsave [{out}]",
            c = in(reg) &control, a = in(reg) &st0, b = in(reg) &st1, out = in(reg) &mut out, op = const OP,
            out("st(0)") _, out("st(1)") _, out("st(2)") _, out("st(3)") _, out("st(4)") _, out("st(5)") _,
            out("st(6)") _, out("st(7)") _, options(nostack));
    }
    out
}

// Run some lines with the guest's control word. One of them has to fetch the
// status right after the operation, because later ones clear a bit of it.
macro_rules! unit {
    ($control:expr, $($op:expr),+ ; $($args:tt)*) => {{
        let status: u16;
        let (control, normal) = ($control | 0x3F, CW_DEFAULT);
        unsafe {
            asm!("fldcw word ptr [{c}]", $($op,)+ "fnclex", "fldcw word ptr [{n}]",
                c = in(reg) &control, n = in(reg) &normal, out("ax") status, $($args)*,
                out("st(0)") _, out("st(1)") _, out("st(2)") _, out("st(3)") _, out("st(4)") _, out("st(5)") _,
                out("st(6)") _, out("st(7)") _, options(nostack));
        }
        status & !0x3800
    }};
}

// st0 = a op b, with the numbers that instructions use for the operation
fn arithmetic(kind: u32, control: u16, a: F80, b: F80) -> (F80, u16) {
    let mut out = F80::ZERO;
    macro_rules! run {
        ($op:literal) => {
            unit!(control, "fld tbyte ptr [{b}]", "fld tbyte ptr [{a}]", $op, "fnstsw ax", "fstp tbyte ptr [{out}]", "fstp st(0)";
                a = in(reg) &a, b = in(reg) &b, out = in(reg) &mut out)
        };
    }
    let status = match kind {
        0 => run!(".byte 0xD8, 0xC1"),
        1 => run!(".byte 0xD8, 0xC9"),
        4 => run!(".byte 0xD8, 0xE1"),
        5 => run!(".byte 0xD8, 0xE9"),
        6 => run!(".byte 0xD8, 0xF1"),
        _ => run!(".byte 0xD8, 0xF9"),
    };
    (out, status)
}

// The same with a number of 32 or 64 bits in memory, or a comparison for the
// numbers 2 and 3. Converting it first would report exceptions that the whole
// operation does not.
fn arithmetic_memory(kind: u32, control: u16, a: F80, bytes: &[u8; 16], double: bool) -> (F80, u16) {
    let mut out = F80::ZERO;
    macro_rules! run {
        ($op:literal) => {{
            macro_rules! sized {
                ($size:literal) => {
                    unit!(control, "fld tbyte ptr [{a}]", concat!($op, $size, " ptr [{b}]"), "fnstsw ax", "fstp tbyte ptr [{out}]";
                        a = in(reg) &a, b = in(reg) bytes, out = in(reg) &mut out)
                };
            }
            if double { sized!(" qword") } else { sized!(" dword") }
        }};
    }
    let status = match kind {
        0 => run!("fadd"),
        1 => run!("fmul"),
        2 | 3 => run!("fcom"),
        4 => run!("fsub"),
        5 => run!("fsubr"),
        6 => run!("fdiv"),
        _ => run!("fdivr"),
    };
    (out, status)
}

// C0, C2 and C3 for a comparison
fn compare(quiet: bool, a: F80, b: F80) -> u16 {
    macro_rules! run {
        ($op:literal) => {
            unit!(CW_DEFAULT, "fld tbyte ptr [{b}]", "fld tbyte ptr [{a}]", $op, "fnstsw ax", "fstp st(0)", "fstp st(0)";
                a = in(reg) &a, b = in(reg) &b)
        };
    }
    // FUCOM and FCOM
    if quiet { run!(".byte 0xDD, 0xE1") } else { run!(".byte 0xD8, 0xD1") }
}

fn unary(op: u8, control: u16, a: F80) -> (F80, u16) {
    let mut out = F80::ZERO;
    macro_rules! run {
        ($op:literal) => {
            unit!(control, "fld tbyte ptr [{a}]", $op, "fnstsw ax", "fstp tbyte ptr [{out}]"; a = in(reg) &a, out = in(reg) &mut out)
        };
    }
    let status = match op {
        0xE0 => run!("fchs"),
        0xE1 => run!("fabs"),
        0xE4 => run!("ftst"),
        0xE5 => run!("fxam"),
        0xFA => run!("fsqrt"),
        _ => run!("frndint"),
    };
    (out, status)
}

fn constant(op: u8, control: u16) -> F80 {
    let mut out = F80::ZERO;
    macro_rules! run {
        ($op:literal) => { unit!(control, $op, "fnstsw ax", "fstp tbyte ptr [{out}]"; out = in(reg) &mut out) };
    }
    match op {
        0xE8 => run!("fld1"),
        0xE9 => run!("fldl2t"),
        0xEA => run!("fldl2e"),
        0xEB => run!("fldpi"),
        0xEC => run!("fldlg2"),
        0xED => run!("fldln2"),
        _ => run!("fldz"),
    };
    out
}

// Formats of operands in memory
#[derive(Clone, Copy, PartialEq, Eq)]
enum Format { Single, Double, Extended, Int16, Int32, Int64, Decimal }

impl Format {
    fn size(self) -> usize {
        match self {
            Format::Int16 => 2,
            Format::Single | Format::Int32 => 4,
            Format::Double | Format::Int64 => 8,
            Format::Extended | Format::Decimal => 10,
        }
    }
}

fn load(format: Format, bytes: &[u8; 16]) -> (F80, u16) {
    let mut out = F80::ZERO;
    macro_rules! run {
        ($op:literal) => {
            unit!(CW_DEFAULT, $op, "fnstsw ax", "fstp tbyte ptr [{out}]"; a = in(reg) bytes, out = in(reg) &mut out)
        };
    }
    let status = match format {
        Format::Single => run!("fld dword ptr [{a}]"),
        Format::Double => run!("fld qword ptr [{a}]"),
        Format::Extended => return (F80::from_bytes(bytes), 0),
        Format::Int16 => run!("fild word ptr [{a}]"),
        Format::Int32 => run!("fild dword ptr [{a}]"),
        Format::Int64 => run!("fild qword ptr [{a}]"),
        Format::Decimal => run!("fbld tbyte ptr [{a}]"),
    };
    (out, status)
}

fn store(format: Format, truncate: bool, control: u16, a: F80) -> ([u8; 16], u16) {
    let mut out = [0u8; 16];
    macro_rules! run {
        ($op:literal) => {
            unit!(control, "fld tbyte ptr [{a}]", $op, "fnstsw ax"; a = in(reg) &a, out = in(reg) &mut out)
        };
    }
    let status = match (format, truncate) {
        (Format::Single, _) => run!("fstp dword ptr [{out}]"),
        (Format::Double, _) => run!("fstp qword ptr [{out}]"),
        (Format::Extended, _) => {
            out[..10].copy_from_slice(&a.bytes());
            0
        }
        (Format::Int16, false) => run!("fistp word ptr [{out}]"),
        (Format::Int32, false) => run!("fistp dword ptr [{out}]"),
        (Format::Int64, false) => run!("fistp qword ptr [{out}]"),
        (Format::Int16, true) => run!("fisttp word ptr [{out}]"),
        (Format::Int32, true) => run!("fisttp dword ptr [{out}]"),
        (Format::Int64, true) => run!("fisttp qword ptr [{out}]"),
        (Format::Decimal, _) => run!("fbstp tbyte ptr [{out}]"),
    };
    (out, status)
}

impl X87 {
    fn index(&self, i: u8) -> usize { (self.top.wrapping_add(i) & 7) as usize }
    fn is_valid(&self, i: u8) -> bool { self.valid >> self.index(i) & 1 != 0 }

    // Report an access to a register that holds nothing
    fn underflow(&mut self) { self.status = self.status & !C1 | INVALID | STACK; }

    fn get(&mut self, i: u8) -> F80 {
        if self.is_valid(i) { return self.regs[self.index(i)]; }
        self.underflow();
        F80::INDEFINITE
    }

    fn set(&mut self, i: u8, val: F80) {
        let at = self.index(i);
        self.regs[at] = val;
        self.valid |= 1 << at;
    }

    fn pop(&mut self) {
        self.valid &= !(1 << self.index(0));
        self.top = (self.top + 1) & 7;
    }

    fn push(&mut self, val: F80) {
        self.top = self.top.wrapping_sub(1) & 7;
        if self.is_valid(0) {
            self.status |= INVALID | STACK | C1;
            self.set(0, F80::INDEFINITE);
        } else {
            self.status &= !C1;
            self.set(0, val);
        }
    }

    // Whether registers that an operation reads hold nothing. The result is then
    // the indefinite NaN, whatever the other operand.
    fn lacks(&mut self, registers: &[u8]) -> bool {
        let lacks = registers.iter().any(|&i| !self.is_valid(i));
        if lacks { self.underflow(); }
        lacks
    }

    // Add what an operation reported. Its condition bits replace the old ones
    // in `which`.
    fn report(&mut self, status: u16, which: u16) {
        self.status = self.status & !(which | C1) | status & (0x7F | which | C1);
        self.summarize();
    }

    // An exception that the program wants to hear about sets two more bits
    fn summarize(&mut self) {
        self.status &= !0x8080;
        if self.status & !self.control & 0x3F != 0 { self.status |= 0x8080; }
    }

    pub fn status_word(&self) -> u16 { self.status | (self.top as u16) << 11 }

    fn set_status_word(&mut self, val: u16) {
        self.status = val & !0x3800;
        self.top = (val >> 11 & 7) as u8;
    }

    // Two bits for each register: valid, zero, special and empty
    fn tags(&self) -> u16 {
        (0..8).fold(0, |acc, i| {
            let reg = self.regs[i];
            let tag = if self.valid >> i & 1 == 0 {
                3
            } else if reg.fraction == 0 && reg.sign_exp & 0x7FFF == 0 {
                1
            } else if reg.sign_exp & 0x7FFF == 0 || reg.sign_exp & 0x7FFF == 0x7FFF || reg.fraction >> 63 == 0 {
                2
            } else {
                0
            };
            acc | tag << (2 * i)
        })
    }

    fn set_tags(&mut self, tags: u16) {
        self.valid = (0..8).fold(0, |acc, i| acc | ((tags >> (2 * i) & 3 != 3) as u8) << i);
    }

    // Functions that take one or two registers and may leave a second result
    fn function(&mut self, op: u8) {
        let two = matches!(op, 0xF1 | 0xF3 | 0xF5 | 0xF8 | 0xF9 | 0xFD);
        if self.lacks(if two { &[0, 1] } else { &[0] }) {
            match op {
                0xF1 | 0xF3 | 0xF9 => {
                    self.pop();
                    self.set(0, F80::INDEFINITE);
                }
                0xF2 | 0xF4 | 0xFB => {
                    self.set(0, F80::INDEFINITE);
                    self.push(F80::INDEFINITE);
                }
                _ => self.set(0, F80::INDEFINITE),
            }
            return;
        }
        let a = self.get(0);
        let b = if two { self.get(1) } else { F80::ZERO };
        let control = self.control | 0x3F;
        macro_rules! table {
            ($($number:literal)+) => { match op { $($number => special::<$number>(control, a, b),)+ _ => unreachable!() } };
        }
        let out = table!(0xF0 0xF1 0xF2 0xF3 0xF4 0xF5 0xF8 0xF9 0xFB 0xFD 0xFE 0xFF);
        let status = out.status as u16;
        let reg = |i: usize| F80::from_bytes(&out.regs[10 * i..10 * i + 10]);
        // The host began with two values on its stack
        let depth = (8 - (status >> 11 & 7)) & 7;
        match depth {
            1 => {
                self.pop();
                self.set(0, reg(0));
            }
            3 => {
                self.set(0, reg(1));
                self.push(reg(0));
            }
            _ => self.set(0, reg(0)),
        }
        let which = match op {
            // An invalid operation leaves these bits alone, and so does a NaN
            _ if status & INVALID != 0 || reg(0).is_nan() => 0,
            0xF5 | 0xF8 => C0 | C2 | C3,
            0xF2 | 0xFB | 0xFE | 0xFF => C2,
            _ => 0,
        };
        self.report(status & !0x3800, which);
    }

    // The part of the state that FNSTENV writes
    fn environment(&self) -> [u8; 28] {
        let mut out = [0; 28];
        let words = [self.control as u32, self.status_word() as u32, self.tags() as u32, 0, 0, 0, 0];
        for (i, word) in words.into_iter().enumerate() {
            let word = if i < 3 || i == 6 { word | 0xFFFF_0000 } else { word };
            out[4 * i..4 * i + 4].copy_from_slice(&word.to_le_bytes());
        }
        out
    }

    fn set_environment(&mut self, bytes: &[u8]) {
        let word = |at: usize| u16::from_le_bytes([bytes[at], bytes[at + 1]]);
        self.control = word(0) & 0x1F3F | 0x40;
        self.set_status_word(word(4));
        self.set_tags(word(8));
        self.summarize();
    }

    // The first 160 bytes of what FXSAVE writes
    pub fn image(&self) -> [u8; 160] {
        let mut out = [0; 160];
        out[..2].copy_from_slice(&self.control.to_le_bytes());
        out[2..4].copy_from_slice(&self.status_word().to_le_bytes());
        out[4] = self.valid;
        for i in 0..8 { out[32 + 16 * i..42 + 16 * i].copy_from_slice(&self.regs[self.index(i as u8)].bytes()); }
        out
    }

    pub fn set_image(&mut self, bytes: &[u8]) {
        let word = |at: usize| u16::from_le_bytes([bytes[at], bytes[at + 1]]);
        self.control = word(0) & 0x1F3F | 0x40;
        self.set_status_word(word(2));
        self.valid = bytes[4];
        for i in 0..8 { self.regs[self.index(i as u8)] = F80::from_bytes(&bytes[32 + 16 * i..42 + 16 * i]); }
        self.summarize();
    }
}

// What a memory operand of an instruction means: its format and whether the
// instruction loads it
fn memory_form(escape: u32, reg: u32) -> Option<(Format, bool)> {
    use Format::*;
    Some(match (escape, reg) {
        (0, _) => (Single, true),
        (2, _) => (Int32, true),
        (4, _) => (Double, true),
        (6, _) => (Int16, true),
        (1, 0) => (Single, true),
        (1, 2 | 3) => (Single, false),
        (3, 0) => (Int32, true),
        (3, 1..=3) => (Int32, false),
        (3, 5) => (Extended, true),
        (3, 7) => (Extended, false),
        (5, 0) => (Double, true),
        (5, 1) => (Int64, false),
        (5, 2 | 3) => (Double, false),
        (7, 0) => (Int16, true),
        (7, 1..=3) => (Int16, false),
        (7, 4) => (Decimal, true),
        (7, 5) => (Int64, true),
        (7, 6) => (Decimal, false),
        (7, 7) => (Int64, false),
        _ => return None,
    })
}

// Number of bytes that the front end loads into T0 and T1 for an instruction
// with a memory operand, or None if the helper accesses memory itself
pub fn loads(escape: u32, reg: u32) -> Option<usize> {
    match (escape, reg) {
        // FLDCW
        (1, 5) => Some(2),
        _ => memory_form(escape, reg).filter(|form| form.1).map(|form| form.0.size()),
    }
}

// Whether an instruction exists. `modrm` tells registers from memory.
pub fn is_valid(escape: u32, modrm: u32) -> bool {
    let reg = modrm >> 3 & 7;
    if modrm < 0xC0 {
        return memory_form(escape, reg).is_some() || matches!((escape, reg), (1, 4..=7) | (5, 4 | 6 | 7));
    }
    match (escape, reg) {
        (0 | 4, _) | (2 | 3, 0..=3) | (1, 0 | 1) => true,
        (1, 2) => modrm == 0xD0,
        (1, 4) => matches!(modrm, 0xE0 | 0xE1 | 0xE4 | 0xE5),
        (1, 5) => modrm != 0xEF,
        (1, 6 | 7) => true,
        (2, 5) => modrm == 0xE9,
        (3, 4) => matches!(modrm, 0xE2 | 0xE3 | 0xE0 | 0xE1 | 0xE4),
        (3, 5 | 6) | (5, 0 | 2 | 3 | 4 | 5) | (7, 0 | 5 | 6) => true,
        (6, 0 | 1 | 4..=7) => true,
        (6, 3) => modrm == 0xD9,
        (7, 4) => modrm == 0xE0,
        _ => false,
    }
}

// Run one instruction. `escape` is the low part of its first byte. T0 and T1
// hold an operand from memory, and SCRATCH holds its address.
pub fn run(emu: &mut Emulator, [escape, modrm, _]: [u64; 3]) -> Result<(), EmuExit> {
    let (escape, modrm) = (escape as u32, modrm as u32);
    let mut x87 = emu.x87.clone();
    let reg = modrm >> 3 & 7;
    if modrm < 0xC0 {
        let addr = VirtAddr(emu.regs.get(SCRATCH) as usize);
        let Some((format, loaded)) = memory_form(escape, reg) else {
            environment(emu, &mut x87, escape, reg, addr)?;
            emu.x87 = x87;
            return Ok(());
        };
        if loaded {
            let mut bytes = [0; 16];
            bytes[..8].copy_from_slice(&emu.regs.get(T0).to_le_bytes());
            bytes[8..].copy_from_slice(&emu.regs.get(T1).to_le_bytes());
            let (val, status) = load(format, &bytes);
            if escape & 1 != 0 {
                // A full stack keeps the unit from looking at the operand
                if !x87.is_valid(7) { x87.report(status & !C1, 0); }
                x87.push(val);
            } else if matches!(format, Format::Single | Format::Double) && x87.is_valid(0) {
                let (val, status) = arithmetic_memory(reg, x87.control, x87.get(0), &bytes, format == Format::Double);
                if reg != 2 && reg != 3 {
                    x87.report(status, 0);
                    x87.set(0, val);
                } else {
                    x87.report(status, C0 | C2 | C3);
                    if reg == 3 { x87.pop(); }
                }
            } else {
                x87.operate(reg, 0, val, 0);
            }
        } else {
            let truncate = escape & 1 != 0 && escape != 1 && reg == 1;
            let a = x87.get(0);
            let (bytes, status) = store(format, truncate, x87.control, a);
            emu.memory.store_from(addr, &bytes[..format.size()])?;
            x87.report(status, 0);
            if truncate || reg == 3 || matches!((escape, reg), (3, 7) | (7, 6 | 7)) { x87.pop(); }
        }
        emu.x87 = x87;
        return Ok(());
    }
    let i = modrm as u8 & 7;
    match (escape, reg) {
        (0, _) if !matches!(reg, 2 | 3) && x87.lacks(&[0, i]) => x87.set(0, F80::INDEFINITE),
        (0, _) => {
            let b = x87.get(i);
            x87.operate(reg, 0, b, 0);
        }
        // The destination is the other register, and the reversed forms trade
        // places
        (4 | 6, 0 | 1 | 4..=7) => {
            if x87.lacks(&[0, i]) { x87.set(i, F80::INDEFINITE); } else {
                let (a, b) = (x87.get(i), x87.get(0));
                let kind = if reg >= 4 { reg ^ 1 } else { reg };
                let (val, status) = arithmetic(kind, x87.control, a, b);
                x87.report(status, 0);
                x87.set(i, val);
            }
            if escape == 6 { x87.pop(); }
        }
        (4, 2 | 3) | (6, 3) => {
            let b = x87.get(i);
            x87.operate(reg, 0, b, (escape == 6) as u32);
        }
        (1, 0) if x87.lacks(&[i]) => {
            x87.top = x87.top.wrapping_sub(1) & 7;
            x87.set(0, F80::INDEFINITE);
        }
        (1, 0) => {
            let val = x87.get(i);
            x87.push(val);
        }
        (1, 1) | (5 | 7, 1) => {
            let (a, b) = (x87.get(0), x87.get(i));
            x87.set(0, b);
            x87.set(i, a);
        }
        (1, 2) => {}
        (1, 4) => {
            let op = modrm as u8;
            if op == 0xE5 && !x87.is_valid(0) {
                let sign = if x87.regs[x87.index(0)].sign_exp >> 15 != 0 { C1 } else { 0 };
                x87.status = x87.status & !(C0 | C1 | C2 | C3) | C0 | C3 | sign;
            } else if op < 0xE4 && x87.lacks(&[0]) {
                x87.set(0, F80::INDEFINITE);
            } else {
                let a = x87.get(0);
                let (val, status) = unary(op, x87.control, a);
                x87.report(status, if op >= 0xE4 { C0 | C2 | C3 } else { 0 });
                if op < 0xE4 { x87.set(0, val); }
            }
        }
        (1, 5) => {
            let val = constant(modrm as u8, x87.control);
            x87.push(val);
        }
        (1, 6 | 7) => match modrm as u8 {
            0xF6 => x87.top = x87.top.wrapping_sub(1) & 7,
            0xF7 => x87.top = (x87.top + 1) & 7,
            op @ (0xFA | 0xFC) => {
                let a = x87.get(0);
                let (val, status) = unary(op, x87.control, a);
                x87.report(status, 0);
                x87.set(0, val);
            }
            op => x87.function(op),
        },
        // FCMOV: the front end puts the condition into T0
        (2 | 3, 0..=3) => {
            if x87.lacks(&[0, i]) { x87.set(0, F80::INDEFINITE); } else if emu.regs.get(T0) != 0 {
                let val = x87.get(i);
                x87.set(0, val);
            }
        }
        (2, _) => {
            let b = x87.get(1);
            x87.operate(2, 0, b, 3);
        }
        (3, 4) => match modrm {
            0xE2 => x87.status = 0,
            0xE3 => x87 = X87 { regs: x87.regs, ..X87::default() },
            _ => {}
        },
        // FUCOMI, FCOMI and their forms with a pop
        (3 | 7, 5 | 6) => {
            let (a, b) = (x87.get(0), x87.get(i));
            let status = compare(reg == 5, a, b);
            x87.report(status & !(C0 | C2 | C3), 0);
            emu.regs.set(CC_OP, 0);
            emu.regs.set(CC_A, (status & C0 != 0) as u64 | ((status & C2 != 0) as u64) << 2 | ((status & C3 != 0) as u64) << 6);
            if escape == 7 { x87.pop(); }
        }
        (5 | 7, 0) => {
            let at = x87.index(i);
            x87.valid &= !(1 << at);
            if escape == 7 { x87.pop(); }
        }
        (5, 2 | 3) => {
            let val = x87.get(0);
            x87.set(i, val);
            if reg == 3 { x87.pop(); }
        }
        (5, 4 | 5) => {
            let (a, b) = (x87.get(0), x87.get(i));
            let status = compare(true, a, b);
            x87.report(status, C0 | C2 | C3);
            if reg == 5 { x87.pop(); }
        }
        (7, 4) => {
            let rax = emu.regs.get(0) & !0xFFFF | x87.status_word() as u64;
            emu.regs.set(0, rax);
        }
        _ => return Err(emu.illegal(escape << 8 | modrm)),
    }
    emu.x87 = x87;
    Ok(())
}

impl X87 {
    // Arithmetic or comparison of register `i` with a value. `pops` counts the
    // registers that a comparison drops, where 3 marks the quiet kind with two.
    fn operate(&mut self, kind: u32, i: u8, b: F80, pops: u32) {
        let a = self.get(i);
        if kind == 2 || kind == 3 {
            let status = compare(pops == 3, a, b);
            self.report(status, C0 | C2 | C3);
            let pops = if pops == 3 { 2 } else { pops + (kind == 3) as u32 };
            for _ in 0..pops { self.pop(); }
            return;
        }
        if a == F80::INDEFINITE && self.lacks(&[i]) { return self.set(i, a); }
        let (val, status) = arithmetic(kind, self.control, a, b);
        self.report(status, 0);
        self.set(i, val);
    }
}

// FLDENV, FLDCW, FNSTENV, FNSTCW, FRSTOR, FNSAVE and FNSTSW
fn environment(emu: &mut Emulator, x87: &mut X87, escape: u32, reg: u32, addr: VirtAddr) -> Result<(), EmuExit> {
    match (escape, reg) {
        (1, 4) => {
            let mut bytes = [0; 28];
            emu.memory.read_into(addr, &mut bytes)?;
            x87.set_environment(&bytes);
        }
        (1, 5) => {
            x87.control = emu.regs.get(T0) as u16 & 0x1F3F | 0x40;
            x87.summarize();
        }
        (1, 6) => {
            emu.memory.store_from(addr, &x87.environment())?;
            x87.control |= 0x3F;
            x87.summarize();
        }
        (1, 7) => emu.memory.store_from(addr, &x87.control.to_le_bytes())?,
        (5, 4) => {
            let mut bytes = [0; 108];
            emu.memory.read_into(addr, &mut bytes)?;
            x87.set_environment(&bytes);
            for i in 0..8 { x87.regs[x87.index(i as u8)] = F80::from_bytes(&bytes[28 + 10 * i..38 + 10 * i]); }
        }
        (5, 6) => {
            let mut bytes = [0; 108];
            bytes[..28].copy_from_slice(&x87.environment());
            for i in 0..8 { bytes[28 + 10 * i..38 + 10 * i].copy_from_slice(&x87.regs[x87.index(i as u8)].bytes()); }
            emu.memory.store_from(addr, &bytes)?;
            *x87 = X87 { regs: x87.regs, ..X87::default() };
        }
        _ => emu.memory.store_from(addr, &x87.status_word().to_le_bytes())?,
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_host_computes_with_full_precision() {
        let number = |val: f64| load(Format::Double, &{
            let mut bytes = [0; 16];
            bytes[..8].copy_from_slice(&val.to_le_bytes());
            bytes
        }).0;
        let (third, status) = arithmetic(6, CW_DEFAULT, number(1.0), number(3.0));
        assert_eq!((third.fraction, third.sign_exp, status & 0x3F), (0xAAAA_AAAA_AAAA_AAAB, 0x3FFD, 0x20));
        let (bytes, _) = store(Format::Double, false, CW_DEFAULT, third);
        assert_eq!(f64::from_le_bytes(bytes[..8].try_into().unwrap()), 1.0 / 3.0);
        assert_eq!(compare(true, number(1.0), number(2.0)) & (C0 | C2 | C3), C0);
        // Subtraction keeps its order
        let (val, _) = arithmetic(4, CW_DEFAULT, number(5.0), number(3.0));
        assert_eq!(val, number(2.0));
    }

    #[test]
    fn the_stack_wraps_and_notices_misuse() {
        let mut x87 = X87::default();
        for _ in 0..8 { x87.push(constant(0xE8, CW_DEFAULT)); }
        assert_eq!((x87.valid, x87.top, x87.status & INVALID), (0xFF, 0, 0));
        x87.push(constant(0xE8, CW_DEFAULT));
        assert_eq!(x87.get(0), F80::INDEFINITE);
        assert_ne!(x87.status & STACK, 0);
        x87.function(0xFE);
        assert_eq!(x87.valid, 0xFF);
    }
}
