// Assembler for the x86-64 instructions that the code generators use.
//
// Instructions go into a buffer that starts at a known place in the code area,
// so they can refer to thunks and constants there directly.

pub const RAX: u8 = 0;
pub const RCX: u8 = 1;
pub const RDX: u8 = 2;
pub const RBX: u8 = 3;
pub const RSP: u8 = 4;
pub const RBP: u8 = 5;
pub const RSI: u8 = 6;
pub const RDI: u8 = 7;
pub const R8: u8 = 8;
pub const R9: u8 = 9;
pub const R10: u8 = 10;
pub const R11: u8 = 11;
pub const R12: u8 = 12;
pub const R13: u8 = 13;
pub const R14: u8 = 14;
pub const R15: u8 = 15;

// Register or memory operand
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Rm {
    R(u8),
    // base + index * scale + displacement
    M { base: u8, index: Option<(u8, u8)>, disp: i32 },
    // Offset in the code area
    At(usize),
    // Forward or backward label inside the current buffer (RIP-relative)
    Label(Label),
}

pub fn mem(base: u8, disp: i32) -> Rm { Rm::M { base, index: None, disp } }
pub fn indexed(base: u8, index: u8, scale: u8, disp: i32) -> Rm { Rm::M { base, index: Some((index, scale)), disp } }

// Conditions, as the processor numbers them. Bit 0 inverts one.
#[derive(Clone, Copy, Debug, PartialEq)]
#[repr(u8)]
pub enum Cond { Overflow = 0, Below = 2, AboveEqual = 3, Equal = 4, NotEqual = 5, BelowEqual = 6, Above = 7, Sign = 8, Parity = 10, NoParity = 11, Less = 12, GreaterEqual = 13, LessEqual = 14, Greater = 15 }

impl Cond {
    pub fn inverted(self) -> Self { Self::from(self as u8 ^ 1) }
    fn from(number: u8) -> Self {
        use Cond::*;
        [Below, AboveEqual, Equal, NotEqual, BelowEqual, Above, Parity, NoParity, Less, GreaterEqual, LessEqual, Greater]
            .into_iter().find(|&c| c as u8 == number).expect("condition without an inverse")
    }
}

// Operations that share one encoding scheme, by their number in it
#[derive(Clone, Copy, Debug, PartialEq)]
#[repr(u8)]
pub enum Alu { Add = 0, Or = 1, Adc = 2, Sbb = 3, And = 4, Sub = 5, Xor = 6, Cmp = 7 }

#[derive(Clone, Copy, Debug, PartialEq)]
#[repr(u8)]
pub enum Shift { Ror = 1, Shl = 4, Shr = 5, Sar = 7 }

// Operations with one operand and opcode F7
#[derive(Clone, Copy, Debug, PartialEq)]
#[repr(u8)]
pub enum Unary { Not = 2, Neg = 3, Mul = 4, Imul = 5, Div = 6, Idiv = 7 }

// Opcode maps of VEX instructions, and their mandatory prefixes
pub const M0F: u8 = 1;
pub const M38: u8 = 2;
pub const M3A: u8 = 3;
pub const P0: u8 = 0;
pub const P66: u8 = 1;
pub const PF3: u8 = 2;
pub const PF2: u8 = 3;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Label(u32);

pub struct Asm {
    pub code: Vec<u8>,
    // Offset of `code[0]` in the code area
    pub origin: usize,
    // Offset in `code` from which the code lies elsewhere, and its offset there
    cut: Option<(usize, usize)>,
    labels: Vec<usize>,
    // (offset of disp32 in `code`, target label, immediate bytes behind disp32)
    fixups: Vec<(usize, Label, usize)>,
}

const UNBOUND: usize = usize::MAX;

// Cursor over the 16-byte spare tail of `Asm::code` for assembling one instruction
struct Insn {
    ptr: *mut u8,
    len: usize,
    base: usize,
    fixup: Option<(usize, Label, usize)>,
}

impl Insn {
    #[inline(always)]
    fn byte(&mut self, byte: u8) {
        debug_assert!(self.len < 16);
        // SAFETY: `Asm::write` reserves 16 bytes and no x86-64 instruction exceeds 15 bytes
        unsafe { *self.ptr.add(self.len) = byte; }
        self.len += 1;
    }

    #[inline(always)]
    fn imm16(&mut self, val: u16) {
        debug_assert!(self.len + 2 <= 16);
        unsafe { (self.ptr.add(self.len) as *mut u16).write_unaligned(val.to_le()); }
        self.len += 2;
    }

    #[inline(always)]
    fn imm32(&mut self, val: i32) {
        debug_assert!(self.len + 4 <= 16);
        unsafe { (self.ptr.add(self.len) as *mut i32).write_unaligned(val.to_le()); }
        self.len += 4;
    }

    #[inline(always)]
    fn imm64(&mut self, val: u64) {
        debug_assert!(self.len + 8 <= 16);
        unsafe { (self.ptr.add(self.len) as *mut u64).write_unaligned(val.to_le()); }
        self.len += 8;
    }

    #[inline(always)]
    fn distance(&mut self, to: usize) {
        let next = self.base + self.len + 4;
        self.imm32((to as i64 - next as i64) as i32);
    }

    // ModRM byte and what follows it. `tail` counts the immediate bytes after
    // the operand, which matters for addresses relative to the next instruction.
    #[inline(always)]
    fn modrm(&mut self, reg: u8, rm: Rm, tail: usize) {
        let reg = (reg & 7) << 3;
        match rm {
            Rm::R(rm) => self.byte(0xC0 | reg | rm & 7),
            Rm::At(at) => {
                self.byte(reg | 5);
                let next = self.base + self.len + 4 + tail;
                self.imm32((at as i64 - next as i64) as i32);
            }
            Rm::Label(label) => {
                self.byte(reg | 5);
                self.fixup = Some((self.len, label, tail));
                self.imm32(0);
            }
            Rm::M { base, index, disp } => {
                let (mode, short) = match disp {
                    0 if base & 7 != RBP => (0x00, true),
                    -128..=127 => (0x40, true),
                    _ => (0x80, false),
                };
                match index {
                    None if base & 7 != RSP => self.byte(mode | reg | base & 7),
                    _ => {
                        let (index, scale) = index.unwrap_or((RSP, 1));
                        self.byte(mode | reg | 4);
                        self.byte((scale.trailing_zeros() as u8) << 6 | (index & 7) << 3 | base & 7);
                    }
                }
                if mode != 0 {
                    if short { self.byte(disp as u8) } else { self.imm32(disp) }
                }
            }
        }
    }
}

impl Asm {
    pub fn new(origin: usize) -> Self {
        Self { code: Vec::with_capacity(4096), origin, cut: None, labels: Vec::new(), fixups: Vec::new() }
    }

    pub fn reset(&mut self, origin: usize) {
        self.code.clear();
        self.origin = origin;
        self.cut = None;
        self.labels.clear();
        self.fixups.clear();
    }

    // Offset of the next instruction in the code area
    pub fn here(&self) -> usize { self.place(self.code.len()) }

    // Offset in the code area of the byte at `at` in `code`
    fn place(&self, at: usize) -> usize {
        match self.cut {
            Some((cut, far)) if at >= cut => far + (at - cut),
            _ => self.origin + at,
        }
    }

    // Put everything that follows at another offset in the code area. No code may
    // run across the cut.
    pub fn split(&mut self, far: usize) {
        debug_assert!(self.cut.is_none());
        self.cut = Some((self.code.len(), far));
    }

    // The code in front of the cut and the code behind it
    pub fn parts(&self) -> (&[u8], &[u8]) {
        self.code.split_at(self.cut.map_or(self.code.len(), |(cut, _)| cut))
    }

    // Let the jump whose distance lies at `field` in the code area lead to `target`
    pub fn point(&mut self, field: usize, target: usize) {
        let at = match self.cut {
            Some((cut, far)) if field >= far => cut + (field - far),
            _ => field - self.origin,
        };
        let distance = (target as i64 - (field + 4) as i64) as i32;
        self.code[at..at + 4].copy_from_slice(&distance.to_le_bytes());
    }

    pub fn label(&mut self) -> Label {
        self.labels.push(UNBOUND);
        Label(self.labels.len() as u32 - 1)
    }

    pub fn bind(&mut self, label: Label) {
        self.labels[label.0 as usize] = self.here();
    }

    pub fn bound_label(&mut self) -> Label {
        let label = self.label();
        self.bind(label);
        label
    }

    // Fill in the distances to all labels in place
    pub fn resolve(&mut self) {
        for &(at, label, tail) in &self.fixups {
            let target = self.labels[label.0 as usize];
            assert!(target != UNBOUND, "jump to an unbound label");
            let distance = target as i64 - (self.place(at) + 4 + tail) as i64;
            self.code[at..at + 4].copy_from_slice(&(distance as i32).to_le_bytes());
        }
        self.fixups.clear();
    }

    // Fill in the distances to all labels and return the code
    pub fn finish(mut self) -> Vec<u8> {
        self.resolve();
        self.code
    }

    // Assemble one instruction with a single capacity check and length update
    #[inline(always)]
    fn write(&mut self, f: impl FnOnce(&mut Insn)) {
        self.code.reserve(16);
        let len = self.code.len();
        let mut insn = Insn {
            ptr: unsafe { self.code.as_mut_ptr().add(len) },
            len: 0,
            base: self.place(len),
            fixup: None,
        };
        f(&mut insn);
        debug_assert!(insn.len <= 16);
        if let Some((off, label, tail)) = insn.fixup {
            self.fixups.push((len + off, label, tail));
        }
        // SAFETY: `f` initialized `insn.len` bytes inside the 16 reserved bytes
        unsafe { self.code.set_len(len + insn.len); }
    }

    pub fn byte(&mut self, byte: u8) { self.code.push(byte); }
    pub fn imm32(&mut self, val: i32) { self.write(|out| out.imm32(val)); }
    pub fn imm64(&mut self, val: u64) { self.write(|out| out.imm64(val)); }

    pub fn align(&mut self, to: usize) {
        while self.here() % to != 0 { self.byte(0xCC); }
    }

    // Upper bits of the registers in an operand, as REX.X and REX.B
    #[inline(always)]
    fn high_bits(rm: Rm) -> (u8, u8) {
        match rm {
            Rm::R(rm) => (0, rm >> 3),
            Rm::M { base, index, .. } => (index.map_or(0, |(index, _)| index >> 3), base >> 3),
            Rm::At(_) | Rm::Label(_) => (0, 0),
        }
    }

    // Legacy instruction of `w` bits. The opcode holds up to three bytes, with
    // the escape bytes on top. `low` marks register operands of 8 bits.
    fn legacy(&mut self, prefix: u8, w: u8, low: bool, opcode: u32, reg: u8, rm: Rm, tail: usize, imm: i32) {
        self.write(|out| {
            if w == 16 { out.byte(0x66); }
            if prefix != 0 { out.byte(prefix); }
            let (x, b) = Self::high_bits(rm);
            let rex = ((w == 64) as u8) << 3 | (reg >> 3) << 2 | x << 1 | b;
            let needs = low && (reg >= 4 || matches!(rm, Rm::R(4..)));
            if rex != 0 || needs { out.byte(0x40 | rex); }
            if opcode > 0xFFFF { out.byte((opcode >> 16) as u8); }
            if opcode > 0xFF { out.byte((opcode >> 8) as u8); }
            out.byte(opcode as u8);
            out.modrm(reg, rm, tail);
            match tail {
                0 => {}
                1 => out.byte(imm as u8),
                2 => out.imm16(imm as u16),
                _ => out.imm32(imm),
            }
        });
    }

    // Instruction with a VEX prefix. `long` selects 256 bits, and `wide` the
    // variant for 64-bit elements.
    pub fn vex(&mut self, prefix: u8, map: u8, wide: bool, long: bool, opcode: u8, reg: u8, other: u8, rm: Rm) {
        self.vex_tail(prefix, map, wide, long, opcode, reg, other, rm, None);
    }

    pub fn vex_imm(&mut self, prefix: u8, map: u8, wide: bool, long: bool, opcode: u8, reg: u8, other: u8, rm: Rm, imm: u8) {
        self.vex_tail(prefix, map, wide, long, opcode, reg, other, rm, Some(imm));
    }

    fn vex_tail(&mut self, prefix: u8, map: u8, wide: bool, long: bool, opcode: u8, reg: u8, other: u8, rm: Rm, imm: Option<u8>) {
        self.write(|out| {
            let (x, b) = Self::high_bits(rm);
            let last = (!other & 15) << 3 | (long as u8) << 2 | prefix;
            if map == M0F && !wide && x | b == 0 {
                out.byte(0xC5);
                out.byte((reg >> 3 ^ 1) << 7 | last);
            } else {
                out.byte(0xC4);
                out.byte((reg >> 3 ^ 1) << 7 | (x ^ 1) << 6 | (b ^ 1) << 5 | map);
                out.byte((wide as u8) << 7 | last);
            }
            out.byte(opcode);
            out.modrm(reg, rm, imm.is_some() as usize);
            if let Some(imm) = imm { out.byte(imm); }
        });
    }

    // reg = reg op rm, or flags only for a comparison
    pub fn alu(&mut self, op: Alu, w: u8, reg: u8, rm: Rm) {
        let opcode = (op as u32) << 3 | if w == 8 { 2 } else { 3 };
        self.legacy(0, w, w == 8, opcode, reg, rm, 0, 0);
    }

    // rm = rm op imm
    pub fn alu_imm(&mut self, op: Alu, w: u8, rm: Rm, imm: i32) {
        match w {
            8 => self.legacy(0, w, true, 0x80, op as u8, rm, 1, imm),
            _ if imm == imm as i8 as i32 || w == 16 && imm as u16 == imm as i8 as u16 => {
                self.legacy(0, w, false, 0x83, op as u8, rm, 1, imm);
            }
            16 => self.legacy(0, w, false, 0x81, op as u8, rm, 2, imm),
            _ => self.legacy(0, w, false, 0x81, op as u8, rm, 4, imm),
        }
    }

    // rm = rm op reg
    pub fn alu_store(&mut self, op: Alu, w: u8, rm: Rm, reg: u8) {
        self.legacy(0, w, w == 8, (op as u32) << 3 | if w == 8 { 0 } else { 1 }, reg, rm, 0, 0);
    }

    pub fn test(&mut self, w: u8, rm: Rm, reg: u8) {
        self.legacy(0, w, w == 8, if w == 8 { 0x84 } else { 0x85 }, reg, rm, 0, 0);
    }

    pub fn test_imm(&mut self, w: u8, rm: Rm, imm: i32) {
        if w == 8 {
            self.legacy(0, w, true, 0xF6, 0, rm, 1, imm);
        } else {
            self.legacy(0, w, false, 0xF7, 0, rm, 4, imm);
        }
    }

    // Copy between registers, or load. Widths below 32 bits fill with zeros.
    pub fn load(&mut self, w: u8, reg: u8, rm: Rm) {
        match w {
            8 => self.legacy(0, 32, true, 0x0FB6, reg, rm, 0, 0),
            16 => self.legacy(0, 32, false, 0x0FB7, reg, rm, 0, 0),
            _ => self.legacy(0, w, false, 0x8B, reg, rm, 0, 0),
        }
    }

    // The same with sign extension to `to` bits
    pub fn load_signed(&mut self, w: u8, to: u8, reg: u8, rm: Rm) {
        match w {
            8 => self.legacy(0, to, true, 0x0FBE, reg, rm, 0, 0),
            16 => self.legacy(0, to, false, 0x0FBF, reg, rm, 0, 0),
            _ => self.legacy(0, to, false, if to == 64 { 0x63 } else { 0x8B }, reg, rm, 0, 0),
        }
    }

    pub fn mov(&mut self, dst: u8, src: u8) {
        if dst != src { self.load(64, dst, Rm::R(src)); }
    }

    pub fn store(&mut self, w: u8, rm: Rm, reg: u8) {
        self.legacy(0, w, w == 8, if w == 8 { 0x88 } else { 0x89 }, reg, rm, 0, 0);
    }

    // Store a constant. Stores of 64 bits extend its sign.
    pub fn store_imm(&mut self, w: u8, rm: Rm, imm: i32) {
        let size = (w as usize / 8).min(4);
        self.legacy(0, w, false, if w == 8 { 0xC6 } else { 0xC7 }, 0, rm, size, imm);
    }

    pub fn constant(&mut self, reg: u8, val: u64) {
        if val >> 32 == 0 {
            self.write(|out| {
                if reg >= 8 { out.byte(0x41); }
                out.byte(0xB8 | reg & 7);
                out.imm32(val as i32);
            });
        } else if val as i64 == val as i32 as i64 {
            self.store_imm(64, Rm::R(reg), val as i32);
        } else {
            self.write(|out| {
                out.byte(0x48 | reg >> 3);
                out.byte(0xB8 | reg & 7);
                out.imm64(val);
            });
        }
    }

    pub fn lea(&mut self, w: u8, reg: u8, rm: Rm) { self.legacy(0, w, false, 0x8D, reg, rm, 0, 0); }

    pub fn shift_imm(&mut self, op: Shift, w: u8, rm: Rm, count: u8) {
        self.legacy(0, w, w == 8, if w == 8 { 0xC0 } else { 0xC1 }, op as u8, rm, 1, count as i32);
    }

    // Shift by the low byte of RCX
    pub fn shift_cl(&mut self, op: Shift, w: u8, rm: Rm) {
        self.legacy(0, w, w == 8, if w == 8 { 0xD2 } else { 0xD3 }, op as u8, rm, 0, 0);
    }

    // dst = rm shifted by `count`, without flags
    pub fn shift_by(&mut self, op: Shift, w: u8, dst: u8, rm: Rm, count: u8) {
        let prefix = match op {
            Shift::Shl => P66,
            Shift::Shr => PF2,
            Shift::Sar => PF3,
            Shift::Ror => unreachable!("no such instruction"),
        };
        self.vex(prefix, M38, w == 64, false, 0xF7, dst, count, rm);
    }

    pub fn unary(&mut self, op: Unary, w: u8, rm: Rm) {
        self.legacy(0, w, w == 8, if w == 8 { 0xF6 } else { 0xF7 }, op as u8, rm, 0, 0);
    }

    pub fn imul(&mut self, w: u8, reg: u8, rm: Rm) { self.legacy(0, w, false, 0x0FAF, reg, rm, 0, 0); }
    pub fn imul_imm(&mut self, w: u8, reg: u8, rm: Rm, imm: i32) {
        self.legacy(0, w, false, 0x69, reg, rm, 4, imm);
    }

    pub fn lzcnt(&mut self, w: u8, reg: u8, rm: Rm) { self.legacy(0xF3, w, false, 0x0FBD, reg, rm, 0, 0); }
    pub fn tzcnt(&mut self, w: u8, reg: u8, rm: Rm) { self.legacy(0xF3, w, false, 0x0FBC, reg, rm, 0, 0); }
    pub fn popcnt(&mut self, w: u8, reg: u8, rm: Rm) { self.legacy(0xF3, w, false, 0x0FB8, reg, rm, 0, 0); }

    pub fn bswap(&mut self, w: u8, reg: u8) {
        self.write(|out| {
            let rex = ((w == 64) as u8) << 3 | reg >> 3;
            if rex != 0 { out.byte(0x40 | rex); }
            out.byte(0x0F);
            out.byte(0xC8 | reg & 7);
        });
    }

    // Extend the sign of RAX into RDX
    pub fn sign_to_rdx(&mut self, w: u8) {
        self.write(|out| {
            if w == 64 { out.byte(0x48); }
            out.byte(0x99);
        });
    }

    pub fn set(&mut self, cond: Cond, reg: u8) { self.legacy(0, 32, true, 0x0F90 | cond as u32, 0, Rm::R(reg), 0, 0); }
    pub fn cmov(&mut self, cond: Cond, w: u8, reg: u8, rm: Rm) { self.legacy(0, w, false, 0x0F40 | cond as u32, reg, rm, 0, 0); }

    pub fn jump_if(&mut self, cond: Cond, label: Label) {
        self.fixups.push((self.code.len() + 2, label, 0));
        self.write(|out| {
            out.byte(0x0F);
            out.byte(0x80 | cond as u8);
            out.imm32(0);
        });
    }

    pub fn jump(&mut self, label: Label) {
        self.fixups.push((self.code.len() + 1, label, 0));
        self.write(|out| {
            out.byte(0xE9);
            out.imm32(0);
        });
    }

    // Jump to an offset in the code area
    pub fn jump_at(&mut self, to: usize) {
        self.write(|out| {
            out.byte(0xE9);
            out.distance(to);
        });
    }

    pub fn call_at(&mut self, to: usize) {
        self.write(|out| {
            out.byte(0xE8);
            out.distance(to);
        });
    }

    pub fn jump_rm(&mut self, rm: Rm) { self.legacy(0, 32, false, 0xFF, 4, rm, 0, 0); }
    pub fn call_rm(&mut self, rm: Rm) { self.legacy(0, 32, false, 0xFF, 2, rm, 0, 0); }
    pub fn ret(&mut self) { self.byte(0xC3); }

    pub fn push(&mut self, reg: u8) {
        self.write(|out| {
            if reg >= 8 { out.byte(0x41); }
            out.byte(0x50 | reg & 7);
        });
    }

    pub fn pop(&mut self, reg: u8) {
        self.write(|out| {
            if reg >= 8 { out.byte(0x41); }
            out.byte(0x58 | reg & 7);
        });
    }

    pub fn clear_carry(&mut self) { self.byte(0xF8); }
    pub fn set_carry(&mut self) { self.byte(0xF9); }

    // Control and status register of the SSE unit
    pub fn ldmxcsr(&mut self, rm: Rm) { self.vex(P0, M0F, false, false, 0xAE, 2, 0, rm); }
    pub fn stmxcsr(&mut self, rm: Rm) { self.vex(P0, M0F, false, false, 0xAE, 3, 0, rm); }

    // Move `w` bits, 32 or 64, between a vector register and anything else. The
    // rest of a vector register becomes zero.
    pub fn vmov_from(&mut self, w: u8, x: u8, rm: Rm) {
        match rm {
            Rm::R(_) => self.vex(P66, M0F, w == 64, false, 0x6E, x, 0, rm),
            _ if w == 64 => self.vex(PF3, M0F, false, false, 0x7E, x, 0, rm),
            _ => self.vex(P66, M0F, false, false, 0x6E, x, 0, rm),
        }
    }

    pub fn vmov_to(&mut self, w: u8, rm: Rm, x: u8) {
        match rm {
            Rm::R(_) => self.vex(P66, M0F, w == 64, false, 0x7E, x, 0, rm),
            _ if w == 64 => self.vex(P66, M0F, false, false, 0xD6, x, 0, rm),
            _ => self.vex(P66, M0F, false, false, 0x7E, x, 0, rm),
        }
    }

    // Copy the low 64 bits and clear the rest
    pub fn vmovq(&mut self, dst: u8, src: u8) { self.vex(PF3, M0F, false, false, 0x7E, dst, 0, Rm::R(src)); }

    // Whole vectors at any address
    pub fn vload(&mut self, long: bool, x: u8, rm: Rm) { self.vex(PF3, M0F, false, long, 0x6F, x, 0, rm); }
    pub fn vstore(&mut self, long: bool, rm: Rm, x: u8) { self.vex(PF3, M0F, false, long, 0x7F, x, 0, rm); }

    // Integer operation on vectors with the common encoding
    pub fn vop(&mut self, long: bool, opcode: u8, dst: u8, a: u8, b: Rm) { self.vex(P66, M0F, false, long, opcode, dst, a, b); }
    pub fn vop38(&mut self, long: bool, opcode: u8, dst: u8, a: u8, b: Rm) { self.vex(P66, M38, false, long, opcode, dst, a, b); }

    // Shift each element of `w` bits by a constant
    pub fn vshift(&mut self, long: bool, op: Shift, w: u8, dst: u8, src: u8, count: u8) {
        let opcode = match w { 16 => 0x71, 32 => 0x72, _ => 0x73 };
        let kind = match op { Shift::Shr => 2, Shift::Sar => 4, Shift::Shl => 6, Shift::Ror => unreachable!() };
        self.vex_imm(P66, M0F, false, long, opcode, kind, dst, Rm::R(src), count);
    }

    // Clear upper halves of YMM registers before calling non-AVX code
    pub fn vzeroupper(&mut self) {
        self.write(|out| {
            out.byte(0xC5);
            out.byte(0xF8);
            out.byte(0x77);
        });
    }

    // Broadcast a 64-bit value into all four lanes of a YMM register
    pub fn vpbroadcastq(&mut self, dst: u8, rm: Rm) { self.vex(P66, M38, false, true, 0x59, dst, 0, rm); }

    // Put a quadword into one half of a 128-bit register
    pub fn vpinsrq(&mut self, dst: u8, a: u8, b: Rm, half: u8) { self.vex_imm(P66, M3A, true, false, 0x22, dst, a, b, half); }
    pub fn vinserti128(&mut self, dst: u8, a: u8, b: Rm, half: u8) { self.vex_imm(P66, M3A, false, true, 0x38, dst, a, b, half); }

    // Store half 0 or 1 of an XMM register, and put the upper half of YMM into XMM
    pub fn vpextrq(&mut self, dst: Rm, src: u8, half: u8) { self.vex_imm(P66, M3A, true, false, 0x16, src, 0, dst, half); }
    pub fn vextracti128(&mut self, dst: u8, src: u8) { self.vex_imm(P66, M3A, false, true, 0x39, src, 0, Rm::R(dst), 1); }

    // Blend 32-bit dwords by an immediate mask
    pub fn vpblendd(&mut self, dst: u8, a: u8, b: Rm, imm: u8) { self.vex_imm(P66, M3A, false, true, 0x02, dst, a, b, imm); }

    // Blend bytes: pick `b` where bit 7 of `mask` is 1, else `a`
    pub fn vpblendvb(&mut self, dst: u8, a: u8, b: Rm, mask: u8) {
        self.vex_imm(P66, M3A, false, true, 0x4C, dst, a, b, mask << 4);
    }

    // Test vector bits: ZF = (a & b) == 0, CF = (!a & b) == 0
    pub fn vptest(&mut self, long: bool, a: u8, b: Rm) { self.vex(P66, M38, false, long, 0x17, a, 0, b); }

    // Extract sign bits of 64-bit, 32-bit, or 8-bit lanes into a general register
    pub fn vmovmskpd(&mut self, g: u8, y: u8) { self.vex(P66, M0F, false, true, 0x50, g, 0, Rm::R(y)); }
    pub fn vmovmskps(&mut self, g: u8, y: u8) { self.vex(P0, M0F, false, true, 0x50, g, 0, Rm::R(y)); }
    pub fn vpmovmskb(&mut self, g: u8, y: u8) { self.vex(P66, M0F, false, true, 0xD7, g, 0, Rm::R(y)); }

    // Zero-extend four bytes from XMM/m32 into four 64-bit lanes of YMM
    pub fn vpmovzxbq(&mut self, dst: u8, rm: Rm) { self.vex(P66, M38, false, true, 0x32, dst, 0, rm); }

    // Per-lane variable shifts (64-bit logical left/right, 32-bit arithmetic right)
    pub fn vpsllvq(&mut self, dst: u8, a: u8, b: Rm) { self.vex(P66, M38, true, true, 0x47, dst, a, b); }
    pub fn vpsrlvq(&mut self, dst: u8, a: u8, b: Rm) { self.vex(P66, M38, true, true, 0x45, dst, a, b); }
    pub fn vpsravd(&mut self, dst: u8, a: u8, b: Rm) { self.vex(P66, M38, false, true, 0x46, dst, a, b); }

    // BMI2 parallel bit extract and deposit
    pub fn pext(&mut self, w: u8, dst: u8, src: u8, mask: Rm) { self.vex(PF3, M38, w == 64, false, 0xF5, dst, src, mask); }
    pub fn pdep(&mut self, w: u8, dst: u8, src: u8, mask: Rm) { self.vex(PF2, M38, w == 64, false, 0xF5, dst, src, mask); }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn bytes(f: impl FnOnce(&mut Asm)) -> Vec<u8> {
        let mut asm = Asm::new(0);
        f(&mut asm);
        asm.finish()
    }

    #[test]
    fn encodings_match_the_manual() {
        // add rax, [r12 + r13*8 + 0x100]
        assert_eq!(bytes(|a| a.alu(Alu::Add, 64, RAX, indexed(R12, R13, 8, 0x100))), [0x4B, 0x03, 0x84, 0xEC, 0, 1, 0, 0]);
        // mov [rbp], sil and mov [r13], ecx need a displacement
        assert_eq!(bytes(|a| a.store(8, mem(RBP, 0), RSI)), [0x40, 0x88, 0x75, 0]);
        assert_eq!(bytes(|a| a.store(32, mem(R13, 0), RCX)), [0x41, 0x89, 0x4D, 0]);
        // cmp word [rsp+8], 0x606
        assert_eq!(bytes(|a| a.alu_imm(Alu::Cmp, 16, mem(RSP, 8), 0x606)), [0x66, 0x81, 0x7C, 0x24, 8, 6, 6]);
        // shlx r9, r10, rdx
        assert_eq!(bytes(|a| a.shift_by(Shift::Shl, 64, R9, Rm::R(R10), RDX)), [0xC4, 0x42, 0xE9, 0xF7, 0xCA]);
        // vpaddq ymm1, ymm2, ymm11
        assert_eq!(bytes(|a| a.vop(true, 0xD4, 1, 2, Rm::R(11))), [0xC4, 0xC1, 0x6D, 0xD4, 0xCB]);
        // vpinsrq xmm1, xmm2, [rax], 1 and vinserti128 ymm1, ymm2, xmm3, 1
        assert_eq!(bytes(|a| a.vpinsrq(1, 2, mem(RAX, 0), 1)), [0xC4, 0xE3, 0xE9, 0x22, 0x08, 1]);
        assert_eq!(bytes(|a| a.vinserti128(1, 2, Rm::R(3), 1)), [0xC4, 0xE3, 0x6D, 0x38, 0xCB, 1]);
        // vpextrq [rax], xmm1, 1 and vextracti128 xmm2, ymm3, 1
        assert_eq!(bytes(|a| a.vpextrq(mem(RAX, 0), 1, 1)), [0xC4, 0xE3, 0xF9, 0x16, 0x08, 1]);
        assert_eq!(bytes(|a| a.vextracti128(2, 3)), [0xC4, 0xE3, 0x7D, 0x39, 0xDA, 1]);
        // vmovq xmm3, r8
        assert_eq!(bytes(|a| a.vmov_from(64, 3, Rm::R(R8))), [0xC4, 0xC1, 0xF9, 0x6E, 0xD8]);
        // movabs, then the short forms
        assert_eq!(bytes(|a| a.constant(R8, 1 << 40))[..2], [0x49, 0xB8]);
        assert_eq!(bytes(|a| a.constant(RCX, 5)), [0xB9, 5, 0, 0, 0]);
        assert_eq!(bytes(|a| a.constant(RCX, !0)), [0x48, 0xC7, 0xC1, 0xFF, 0xFF, 0xFF, 0xFF]);
    }

    #[test]
    fn jumps_find_their_labels() {
        let code = bytes(|a| {
            let end = a.label();
            a.jump(end);
            a.ret();
            a.bind(end);
            a.jump_at(0);
        });
        assert_eq!(code, [0xE9, 1, 0, 0, 0, 0xC3, 0xE9, 0xF5, 0xFF, 0xFF, 0xFF]);
    }

    #[test]
    fn code_behind_a_cut_lies_elsewhere() {
        let mut a = Asm::new(0x100);
        let (rare, back) = (a.label(), a.label());
        a.jump(rare);
        a.bind(back);
        let field = a.here() + 1;
        a.jump_at(0);
        a.split(0x1000);
        a.bind(rare);
        a.jump(back);
        let stub = a.here();
        a.jump_at(0x100);
        a.point(field, stub);
        a.resolve();
        let distance = |code: &[u8], at: usize| i32::from_le_bytes(code[at..at + 4].try_into().unwrap());
        let (near, far) = a.parts();
        assert_eq!((near.len(), far.len(), stub), (10, 10, 0x1005));
        assert_eq!([distance(near, 1), distance(near, 6)], [0x1000 - 0x105, 0x1005 - 0x10A]);
        assert_eq!([distance(far, 1), distance(far, 6)], [0x105 - 0x1005, 0x100 - 0x100A]);
    }

    #[test]
    fn label_operands_account_for_trailing_immediates() {
        let code = bytes(|a| {
            let data = a.label();
            // vpblendd ymm1, ymm2, [rip + data], 0xAA  (1-byte immediate behind disp32)
            a.vpblendd(1, 2, Rm::Label(data), 0xAA);
            a.vzeroupper();
            a.bind(data);
        });
        // Instruction is 10 bytes (C4 E3 6D 02 0D <disp32> AA), followed by 3-byte vzeroupper,
        // so displacement from end of vpblendd to `data` is 3.
        assert_eq!(&code[0..5], &[0xC4, 0xE3, 0x6D, 0x02, 0x0D]);
        assert_eq!(i32::from_le_bytes(code[5..9].try_into().unwrap()), 3);
        assert_eq!(code[9], 0xAA);
        assert_eq!(&code[10..13], &[0xC5, 0xF8, 0x77]);
    }
}
