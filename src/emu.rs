use core::fmt;
use std::collections::HashMap;

use crate::coverage::Coverage;
use crate::crypto;
use crate::files::{FileType, Files};
use crate::heap::HeapCall;
use crate::mmu::{Mmu, MmuError, Perm, PermBit, UninitMode, VirtAddr};
use crate::taint::Taint;
use crate::threads::Process;
use crate::vector::VectorState;
use crate::rvc;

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

// An S-type instruction
#[derive(Debug)]
struct Stype {
    imm:    i32,
    rs2:    Register,
    rs1:    Register,
    funct3: u32,
}

impl From<u32> for Stype {
    fn from(inst: u32) -> Self {
        let imm115 = (inst >> 25) & 0b1111111;
        let imm40  = (inst >>  7) & 0b11111;

        let imm = (imm115 << 5) | imm40;
        let imm = ((imm as i32) << 20) >> 20;

        Stype {
            imm:    imm,
            rs2:    Register::from((inst >> 20) & 0b11111),
            rs1:    Register::from((inst >> 15) & 0b11111),
            funct3: (inst >> 12) & 0b111,
        }
    }
}

// A J-type instruction
#[derive(Debug)]
struct Jtype {
    imm: i32,
    rd:  Register,
}

impl From<u32> for Jtype {
    fn from(inst: u32) -> Self {
        let imm20   = (inst >> 31) & 1;
        let imm101  = (inst >> 21) & 0b1111111111;
        let imm11   = (inst >> 20) & 1;
        let imm1912 = (inst >> 12) & 0b11111111;

        let imm = (imm20 << 20) | (imm1912 << 12) | (imm11 << 11) |
            (imm101 << 1);
        let imm = ((imm as i32) << 11) >> 11;

        Jtype {
            imm: imm,
            rd:  Register::from((inst >> 7) & 0b11111),
        }
    }
}

// A B-type instruction
#[derive(Debug)]
struct Btype {
    imm:    i32,
    rs2:    Register,
    rs1:    Register,
    funct3: u32,
}

impl From<u32> for Btype {
    fn from(inst: u32) -> Self {
        let imm12  = (inst >> 31) & 1;
        let imm105 = (inst >> 25) & 0b111111;
        let imm41  = (inst >>  8) & 0b1111;
        let imm11  = (inst >>  7) & 1;

        let imm = (imm12 << 12) | (imm11 << 11) |(imm105 << 5) | (imm41 << 1);
        let imm = ((imm as i32) << 19) >> 19;

        Btype {
            imm:    imm,
            rs2:    Register::from((inst >> 20) & 0b11111),
            rs1:    Register::from((inst >> 15) & 0b11111),
            funct3: (inst >> 12) & 0b111,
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

#[derive(Debug)]
struct Utype {
    imm: i32,
    rd:  Register,
}

impl From<u32> for Utype {
    fn from(inst: u32) -> Self {
        Utype {
            imm: (inst & !0xfff) as i32,
            rd:  Register::from((inst >> 7) & 0b11111),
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

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum EmuExit {
    // Error loading program
    LoadError(String),
    // Exit due to syscall
    Syscall,
    // Error handling syscall,
    SyscallError(String),
    // Clean exit with a status code
    Exit(i32),
    // The program received a signal without a handler, as abort() sends it
    Signal(i32),
    // Every thread waits for another one
    Deadlock,
    // The program ran for more instructions than the caller allows
    Timeout,
    // EBREAK instruction
    Breakpoint(VirtAddr),
    // Instruction that this emulator or the architecture does not define
    IllegalInstruction(VirtAddr, u32),
    // Atomic access to a misaligned address
    MisalignedAtomic(VirtAddr),
    // Read/write caused overflow of address space
    AddressOverflow(VirtAddr, usize),
    // Fetch from non-executable memory
    ExecFault(VirtAddr),
    // Read of unmapped or non-readable memory
    ReadFault(VirtAddr),
    // Read of uninitialized memory
    UninitFault(VirtAddr),
    // Use of undefined bits for a decision, after a copy through registers. The
    // address names the uninitialized memory that they came from.
    UninitUse(VirtAddr),
    // Access to a freed allocation
    UseAfterFree(VirtAddr),
    // free or realloc of a freed allocation, or of any other address that starts
    // no allocation
    DoubleFree(VirtAddr),
    InvalidFree(VirtAddr),
    // Write to unmapped or non-writable memory
    WriteFault(VirtAddr),
}

impl From<MmuError> for EmuExit {
    fn from(err: MmuError) -> Self {
        match err {
            MmuError::InvalidPerms(Perm(expected), addr, _, Perm(actual)) => {
                if actual & PermBit::Freed as u8 != 0 {
                    EmuExit::UseAfterFree(addr)
                } else if expected & PermBit::Write as u8 != 0 {
                    EmuExit::WriteFault(addr)
                } else if expected & PermBit::Execute as u8 != 0 {
                    EmuExit::ExecFault(addr)
                } else if actual & PermBit::ReadAfterWrite as u8 != 0 {
                    EmuExit::UninitFault(addr)
                } else {
                    EmuExit::ReadFault(addr)
                }
            }
            MmuError::AddressOverflow(addr, size) => EmuExit::AddressOverflow(addr, size),
            MmuError::OutOfMemory(e) => EmuExit::LoadError(e),
        }
    }
}

// Emulated process/system state
pub struct Emulator {
    pub memory: Mmu,
    pub registers: [u64; 33],

    // Floating-point registers, 128 bits wide. Narrow values are NaN-boxed.
    pub fregs: [u128; 32],
    // Dynamic rounding mode and accrued exception flags
    pub frm: u8,
    pub fflags: u8,

    pub vector: VectorState,

    // Registers that hold undefined bits
    pub taint: Taint,

    // Edges and comparisons of this run
    pub coverage: Coverage,
    // Address of the last indirect jump, which explains a jump to nowhere
    pub jump_source: u64,

    // 32-bit equivalent of every compressed instruction
    rvc_table: &'static [u32; 1 << 16],

    // Address and size that the last load-reserved instruction reserved
    pub reservation: Option<(u64, usize)>,

    // Number of instructions executed, and the count at which `run` gives up
    pub instret: u64,
    pub instret_limit: u64,
    // Count at which `run` looks after threads, timers and the limit
    pub next_event: u64,

    // Threads and signals
    pub process: Process,

    // Whether to serve malloc and free, and the functions that this replaces
    pub check_heap: bool,
    pub heap_calls: HashMap<usize, HeapCall>,

    pub files: Files,

    // Directory that stands in for the guest's root directory
    pub sysroot: String,
    // Working directory
    pub directory: String,
    // Path of the program, for /proc/self/exe
    pub program: String,
    // Address range of each executable mapping, the file offset of its start and
    // the name of the file
    pub images: Vec<(std::ops::Range<usize>, usize, String)>,
    // Pass guest output to the host
    pub echo: bool,

    // Address range of the stack
    pub stack: std::ops::Range<usize>,

    // Current program break, and the region it may move in
    pub brk: VirtAddr,
    pub brk_region: std::ops::Range<usize>,
}

impl fmt::Debug for Emulator {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        const NAMES: [&str; 33] = [
            "zero", "ra", "sp", "gp", "tp", "t0", "t1", "t2", "s0", "s1", "a0", "a1", "a2", "a3",
            "a4", "a5", "a6", "a7", "s2", "s3", "s4", "s5", "s6", "s7", "s8", "s9", "s10", "s11",
            "t3", "t4", "t5", "t6", "pc",
        ];
        let mut out = f.debug_struct("Emulator");
        for (name, val) in NAMES.iter().zip(&self.registers) {
            out.field(name, val);
        }
        out.finish()
    }
}

// Sign-extend the low 32 bits
fn sext_w(val: u64) -> u64 {
    val as i32 as i64 as u64
}

impl Emulator {
    // Create new emulator with `size` bytes of memory
    pub fn new(size: usize, uninit: UninitMode) -> Self {
        Self {
            memory: Mmu::new(size, uninit),
            registers: [0; 33],
            fregs: [0; 32],
            frm: 0,
            fflags: 0,
            vector: VectorState::new(),
            taint: Taint::new(),
            coverage: Coverage::new(),
            jump_source: 0,
            rvc_table: rvc::table(),
            reservation: None,
            instret: 0,
            instret_limit: u64::MAX,
            next_event: u64::MAX,
            process: Process::new(),
            check_heap: true,
            heap_calls: HashMap::new(),
            files: Files::new(FileType::Null),
            sysroot: String::new(),
            directory: "/".to_string(),
            program: String::new(),
            images: Vec::new(),
            echo: true,
            stack: 0..0,
            brk: VirtAddr(0),
            brk_region: 0..0,
        }
    }

    // Fork from the existing emulator
    pub fn fork(&self) -> Self {
        Self {
            memory: self.memory.fork(),
            registers: self.registers,
            fregs: self.fregs,
            frm: self.frm,
            fflags: self.fflags,
            vector: self.vector.clone(),
            taint: self.taint.clone(),
            coverage: Coverage::new(),
            jump_source: self.jump_source,
            rvc_table: self.rvc_table,
            reservation: self.reservation,
            instret: self.instret,
            instret_limit: self.instret_limit,
            next_event: self.next_event,
            process: self.process.clone(),
            check_heap: self.check_heap,
            heap_calls: self.heap_calls.clone(),
            files: self.files.clone(),
            sysroot: self.sysroot.clone(),
            directory: self.directory.clone(),
            program: self.program.clone(),
            images: self.images.clone(),
            echo: self.echo,
            stack: self.stack.clone(),
            brk: self.brk,
            brk_region: self.brk_region.clone(),
        }
    }

    // Reset the emulator to the state of the emulator it was forked from
    pub fn reset(&mut self, other: &Self) {
        self.memory.reset(&other.memory);
        self.registers = other.registers;
        self.fregs = other.fregs;
        self.frm = other.frm;
        self.fflags = other.fflags;
        self.vector.clone_from(&other.vector);
        self.taint.reset(&other.taint);
        self.coverage.clear();
        self.jump_source = other.jump_source;
        self.reservation = other.reservation;
        self.instret = other.instret;
        self.process.reset(&other.process);
        if self.heap_calls.len() != other.heap_calls.len() { self.heap_calls.clone_from(&other.heap_calls); }
        self.files.reset(&other.files);
        self.directory.clone_from(&other.directory);
        self.images.truncate(other.images.len());
        self.brk = other.brk;
    }

    pub fn reg(&self, reg: Register) -> u64 {
        if reg == Register::Zero {
            0
        } else {
            self.registers[reg as usize]
        }
    }

    pub fn set_reg(&mut self, reg: Register, val: u64) {
        if reg != Register::Zero {
            self.registers[reg as usize] = val;
        }
    }

    // Write the result of a system or library call, which is always defined
    pub fn set_result(&mut self, val: u64) {
        self.set_reg(Register::A0, val);
        self.taint.set_x(Register::A0 as usize, 0, 0);
    }

    // Write the result of an addition or similar operation on `source`. An
    // instruction that lowers the stack pointer opens a new frame, and its bytes
    // hold leftovers of earlier calls. Those bytes count as uninitialized,
    // because the ABI leaves everything below the stack pointer undefined.
    //
    // A jump to another stack loads the pointer from a different register, so it
    // opens no frame.
    #[inline(always)]
    fn set_alu_reg(&mut self, reg: Register, source: Register, val: u64) {
        if reg == Register::Sp && source == Register::Sp {
            self.memory.forget(val as usize, self.reg(Register::Sp) as usize);
        }
        self.set_reg(reg, val);
    }

    // Describe the program counter for a report, such as
    // "0x11a8456 (libc.so.6+0x82456)". Offsets count from the start of the file,
    // which matches the addresses of objdump for the code of most libraries.
    pub fn location(&self) -> String {
        let pc = self.reg(Register::Pc);
        let place = self.describe(pc);
        let exec = Perm(PermBit::Execute as u8);
        if self.memory.peek(VirtAddr(pc as usize), 2, exec).is_ok() { return place; }
        format!("{place} after a jump at {}", self.describe(self.jump_source))
    }

    fn describe(&self, pc: u64) -> String {
        let pc = pc as usize;
        match self.images.iter().rev().find(|(range, ..)| range.contains(&pc)) {
            Some((range, offset, name)) => format!("{pc:#x} ({name}+{:#x})", pc - range.start + offset),
            None => format!("{pc:#x}"),
        }
    }

    // Remember where the code of a file lies
    pub fn add_image(&mut self, start: usize, size: usize, offset: usize, path: &str) {
        let name = path.rsplit('/').next().unwrap_or(path);
        self.images.push((start..start + size, offset, name.to_string()));
    }

    pub fn illegal(&self, inst: u32) -> EmuExit {
        EmuExit::IllegalInstruction(VirtAddr(self.reg(Register::Pc) as usize), inst)
    }

    // Run until the guest needs attention. The program counter then still points
    // at the instruction that stopped it.
    pub fn run(&mut self) -> EmuExit {
        self.plan_next_event();
        loop {
            if self.instret >= self.next_event {
                if let Err(exit) = self.handle_event() { return exit; }
            }
            self.instret += 1;
            if let Err(exit) = self.step() { return exit; }
        }
    }

    // Fetch one instruction. Returns it in its 32-bit form with its real length.
    #[inline(always)]
    fn fetch(&self, pc: u64) -> Result<(u32, u64), EmuExit> {
        let exec = Perm(PermBit::Execute as u8);
        let addr = VirtAddr(pc as usize);
        let inst = match self.memory.read_perms::<u32>(addr, exec) {
            Ok(inst) => inst,
            // A compressed instruction may occupy the last two mapped bytes
            Err(_) => self.memory.read_perms::<u16>(addr, exec)? as u32,
        };
        if inst & 0b11 != 0b11 {
            let half = inst as u16;
            // Zero marks an illegal encoding
            let full = self.rvc_table[half as usize];
            if full == 0 {
                return Err(self.illegal(half as u32));
            }
            return Ok((full, 2));
        }
        // Report the fault if only the first half was executable
        if inst >> 16 == 0 {
            self.memory.read_perms::<u32>(addr, exec)?;
        }
        Ok((inst, 4))
    }

    #[inline(always)]
    fn step(&mut self) -> Result<(), EmuExit> {
        let (instr, length) = self.fetch(self.reg(Register::Pc))?;
        if self.taint.any() {
            return self.step_tainted(instr, length);
        }
        self.execute(instr, length)
    }

    // Execute an instruction that occupies `length` bytes. Callers that hold
    // undefined bits in registers must use `step_tainted` instead.
    #[inline(always)]
    pub fn execute(&mut self, instr: u32, length: u64) -> Result<(), EmuExit> {
        let pc = self.reg(Register::Pc);
        let mut next_pc = pc.wrapping_add(length);

        // Notes:
        // - Remember to sign extend properly
        match instr & 0b1111111 {
            0b0110111 => {
                // LUI
                let utype: Utype = instr.into();
                self.set_reg(utype.rd, utype.imm as i64 as u64);
            }
            0b0010111 => {
                // AUIPC
                let utype: Utype = instr.into();
                self.set_reg(utype.rd, pc.wrapping_add(utype.imm as i64 as u64));
            }
            0b1101111 => {
                // JAL
                let jtype: Jtype = instr.into();
                self.set_reg(jtype.rd, next_pc);
                next_pc = pc.wrapping_add(jtype.imm as i64 as u64);
            }
            0b1100111 => {
                // JALR
                let itype: Itype = instr.into();
                if itype.funct3 != 0 {
                    return Err(self.illegal(instr));
                }
                // Read rs1 before writing rd, because they may be the same
                let target = self.reg(itype.rs1).wrapping_add(itype.imm as i64 as u64);
                self.set_reg(itype.rd, next_pc);
                next_pc = target & !1;
                self.jump_source = pc;
                self.coverage.edge(pc, next_pc);
            }
            0b1100011 => {
                // Branch instructions
                let btype: Btype = instr.into();
                let rs1_val = self.reg(btype.rs1);
                let rs2_val = self.reg(btype.rs2);

                let take_branch = match btype.funct3 {
                    /* BEQ */ 0b000 => rs1_val == rs2_val,
                    /* BNE */ 0b001 => rs1_val != rs2_val,
                    /* BLT */ 0b100 => (rs1_val as i64) < (rs2_val as i64),
                    /* BGE */ 0b101 => (rs1_val as i64) >= (rs2_val as i64),
                    /* BLTU */ 0b110 => rs1_val < rs2_val,
                    /* BGEU */ 0b111 => rs1_val >= rs2_val,
                    _ => return Err(self.illegal(instr)),
                };

                if take_branch {
                    next_pc = pc.wrapping_add(btype.imm as i64 as u64);
                }
                self.coverage.edge(pc, next_pc);
                self.coverage.compare(pc, rs1_val, rs2_val);
            }
            0b0000011 => {
                // Load instructions
                let itype: Itype = instr.into();
                let addr = VirtAddr(self.reg(itype.rs1).wrapping_add(itype.imm as i64 as u64) as usize);

                let val = match itype.funct3 {
                    /* LB */ 0b000 => self.memory.read::<i8>(addr).map(|v| v as u64),
                    /* LH */ 0b001 => self.memory.read::<i16>(addr).map(|v| v as u64),
                    /* LW */ 0b010 => self.memory.read::<i32>(addr).map(|v| v as u64),
                    /* LD */ 0b011 => self.memory.read::<i64>(addr).map(|v| v as u64),
                    /* LBU */ 0b100 => self.memory.read::<u8>(addr).map(|v| v as u64),
                    /* LHU */ 0b101 => self.memory.read::<u16>(addr).map(|v| v as u64),
                    /* LWU */ 0b110 => self.memory.read::<u32>(addr).map(|v| v as u64),
                    _ => return Err(self.illegal(instr)),
                };

                match val {
                    Ok(val) => self.set_reg(itype.rd, val),
                    Err(cause) => {
                        let (size, signed) = (1 << (itype.funct3 & 0b11), itype.funct3 & 0b100 == 0);
                        self.load_undefined(itype.rd, addr, size, signed, cause)?;
                    }
                }
            }
            0b0100011 => {
                // Store instructions
                let stype: Stype = instr.into();
                let rs2_val = self.reg(stype.rs2);
                let addr = VirtAddr(self.reg(stype.rs1).wrapping_add(stype.imm as i64 as u64) as usize);

                match stype.funct3 {
                    /* SB */ 0b000 => self.memory.write(addr, rs2_val as u8)?,
                    /* SH */ 0b001 => self.memory.write(addr, rs2_val as u16)?,
                    /* SW */ 0b010 => self.memory.write(addr, rs2_val as u32)?,
                    /* SD */ 0b011 => self.memory.write(addr, rs2_val as u64)?,
                    _ => return Err(self.illegal(instr)),
                };
            }
            0b0010011 => {
                // ALU instructions with an immediate. PREFETCH.* are ORI
                // instructions that target x0, so they need no special case.
                let itype: Itype = instr.into();
                let rs1_val = self.reg(itype.rs1);
                let val = op_imm(itype.funct3, rs1_val, itype.imm).ok_or_else(|| self.illegal(instr))?;
                // SLTI, SLTIU and XORI compare with a constant
                if matches!(itype.funct3, 0b010..=0b100) { self.coverage.compare(pc, rs1_val, itype.imm as i64 as u64); }
                self.set_alu_reg(itype.rd, itype.rs1, val);
            }
            0b0011011 => {
                // 32-bit ALU instructions with an immediate
                let itype: Itype = instr.into();
                let val = op_imm_32(itype.funct3, self.reg(itype.rs1), itype.imm)
                    .ok_or_else(|| self.illegal(instr))?;
                self.set_reg(itype.rd, val);
            }
            0b0110011 => {
                // R-type instructions
                let rtype: Rtype = instr.into();
                let (rs1_val, rs2_val) = (self.reg(rtype.rs1), self.reg(rtype.rs2));
                let val = op(rtype.funct7, rtype.funct3, rs1_val, rs2_val).ok_or_else(|| self.illegal(instr))?;
                // SUB, SLT, SLTU and XOR
                if matches!((rtype.funct7, rtype.funct3), (0b0100000, 0b000) | (0, 0b010..=0b100)) {
                    self.coverage.compare(pc, rs1_val, rs2_val);
                }
                self.set_alu_reg(rtype.rd, rtype.rs1, val);
            }
            0b0111011 => {
                // 32-bit R-type instructions
                let rtype: Rtype = instr.into();
                let (rs1_val, rs2_val) = (self.reg(rtype.rs1), self.reg(rtype.rs2));
                let val = op_32(rtype.funct7, rtype.funct3, rs1_val, rs2_val).ok_or_else(|| self.illegal(instr))?;
                /* SUBW */ if rtype.funct7 == 0b0100000 && rtype.funct3 == 0 { self.coverage.compare(pc, rs1_val, rs2_val); }
                self.set_reg(rtype.rd, val);
            }
            0b0001111 => {
                let itype: Itype = instr.into();
                match (itype.funct3, itype.imm) {
                    // FENCE, FENCE.TSO, PAUSE and FENCE.I order memory accesses
                    // between harts or fetches. A single hart that interprets
                    // memory directly already sees every access in order.
                    (0b000, _) | (0b001, _) => {}
                    (0b010, _) if itype.rd != Register::Zero => return Err(self.illegal(instr)),
                    /* CBO.INVAL, CBO.CLEAN, CBO.FLUSH */ (0b010, 0..=2) => {}
                    (0b010, 4) => {
                        // CBO.ZERO clears one 64-byte block
                        let addr = self.reg(itype.rs1) & !63;
                        self.memory.store_from(VirtAddr(addr as usize), &[0; 64])?;
                    }
                    _ => return Err(self.illegal(instr)),
                }
            }
            0b0101111 => self.exec_atomic(instr)?,
            0b1110011 => {
                if instr == 0x0010_0073 {
                    // EBREAK, which also marks the functions that heap.rs replaces
                    let Some(&call) = self.heap_calls.get(&(pc as usize)) else {
                        return Err(EmuExit::Breakpoint(VirtAddr(pc as usize)));
                    };
                    return self.heap_call(call);
                }
                self.exec_system(instr)?;
            }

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

        self.set_reg(Register::Pc, next_pc);
        Ok(())
    }

    // ECALL, CSR accesses and the may-be-operations of Zimop
    fn exec_system(&mut self, instr: u32) -> Result<(), EmuExit> {
        let itype: Itype = instr.into();
        match itype.funct3 {
            0b000 => match instr {
                /* ECALL */ 0x0000_0073 => Err(EmuExit::Syscall),
                /* WRS.NTO, WRS.STO */ 0x00d0_0073 | 0x01d0_0073 => Ok(()),
                _ => Err(self.illegal(instr)),
            },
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

                let old = self.read_csr(csr).ok_or_else(|| self.illegal(instr))?;
                let new = match funct3 & 0b11 {
                    /* CSRRW */ 0b01 => Some(operand),
                    /* CSRRS, CSRRC without side effects */ _ if field == 0 => None,
                    /* CSRRS */ 0b10 => Some(old | operand),
                    /* CSRRC */ _ => Some(old & !operand),
                };
                if let Some(new) = new {
                    self.write_csr(csr, new).ok_or_else(|| self.illegal(instr))?;
                }
                self.set_reg(itype.rd, old);
                Ok(())
            }
        }
    }

    fn read_csr(&self, csr: u32) -> Option<u64> {
        Some(match csr {
            /* fflags */ 0x001 => self.fflags as u64,
            /* frm */ 0x002 => self.frm as u64,
            /* fcsr */ 0x003 => (self.frm as u64) << 5 | self.fflags as u64,
            /* vstart */ 0x008 => self.vector.vstart,
            /* vxsat */ 0x009 => self.vector.vxsat as u64,
            /* vxrm */ 0x00a => self.vector.vxrm as u64,
            /* vcsr */ 0x00f => (self.vector.vxrm as u64) << 1 | self.vector.vxsat as u64,
            // The instruction count drives every clock, so runs repeat exactly
            /* cycle, instret */ 0xc00 | 0xc02 => self.instret,
            /* time */ 0xc01 => self.now(),
            /* hpmcounter3..31 */ 0xc03..=0xc1f => 0,
            /* vl */ 0xc20 => self.vector.vl,
            /* vtype */ 0xc21 => self.vector.vtype,
            /* vlenb */ 0xc22 => crate::vector::VLENB as u64,
            _ => return None,
        })
    }

    fn write_csr(&mut self, csr: u32, val: u64) -> Option<()> {
        match csr {
            0x001 => self.fflags = val as u8 & 0b11111,
            0x002 => self.frm = val as u8 & 0b111,
            0x003 => {
                self.fflags = val as u8 & 0b11111;
                self.frm = (val >> 5) as u8 & 0b111;
            }
            0x008 => self.vector.vstart = val % (crate::vector::VLENB as u64 * 8),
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
    fn read_sized(&self, addr: VirtAddr, size: usize) -> Result<u64, EmuExit> {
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
            return Err(EmuExit::MisalignedAtomic(VirtAddr(addr as usize)));
        }

        let vaddr = VirtAddr(addr as usize);
        let rs2_val = self.reg(rtype.rs2);
        match funct5 {
            0b00010 => {
                // LR
                if rtype.rs2 != Register::Zero {
                    return Err(self.illegal(instr));
                }
                let val = self.read_sized(vaddr, size)?;
                self.reservation = Some((addr, size));
                self.set_reg(rtype.rd, val);
            }
            0b00011 => {
                // SC
                let success = self.reservation.take() == Some((addr, size));
                if success {
                    self.write_sized(vaddr, size, rs2_val)?;
                }
                self.set_reg(rtype.rd, !success as u64);
            }
            0b00110 => self.set_reg(rtype.rd, self.read_sized(vaddr, size)?),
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
                let old = self.read_sized(vaddr, size)?;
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

    const ECALL: u32 = 0x0000_0073;

    // Place a program in executable memory, followed by an ECALL
    fn emulator(program: &[u32], uninit: UninitMode) -> Emulator {
        let mut emu = Emulator::new(1024 * 1024, uninit);
        let code: Vec<u8> = program.iter().chain(&[ECALL]).flat_map(|i| i.to_le_bytes()).collect();
        let base = emu.memory.reserve(code.len(), 16).unwrap();
        let rx = Perm(PermBit::Read as u8 | PermBit::Execute as u8);
        emu.memory.map(base, code.len(), &code, rx).unwrap();
        emu.set_reg(Register::Pc, base.0 as u64);
        emu
    }

    fn run(emu: &mut Emulator) -> EmuExit {
        emu.run()
    }

    // Execute one instruction with a1 and a2 set, and return a0
    fn alu(instr: u32, a1: u64, a2: u64) -> u64 {
        let mut emu = emulator(&[instr], UninitMode::Word);
        emu.set_reg(Register::A1, a1);
        emu.set_reg(Register::A2, a2);
        assert_eq!(run(&mut emu), EmuExit::Syscall);
        emu.reg(Register::A0)
    }

    // Compilers copy small structs with one wide load, padding included. For
    //   struct { char a; int b; }
    // the program stores bytes 0 and 4..8, then copies all 8 bytes with LD/SD.
    // Bytes 1..4 never receive a store, yet the program contains no bug.
    fn copy_struct(uninit: UninitMode) -> (EmuExit, VirtAddr) {
        let mut emu = emulator(&[
            0x00c50023, // sb a2, 0(a0)
            0x00d52223, // sw a3, 4(a0)
            0x00053283, // ld t0, 0(a0)
            0x0055b023, // sd t0, 0(a1)
        ], uninit);
        let src = emu.memory.alloc(8).unwrap();
        let dst = emu.memory.alloc(8).unwrap();
        emu.set_reg(Register::A0, src.0 as u64);
        emu.set_reg(Register::A1, dst.0 as u64);
        emu.set_reg(Register::A2, 0x41);
        emu.set_reg(Register::A3, 0x11223344);

        let exit = run(&mut emu);
        if exit == EmuExit::Syscall {
            assert_eq!(emu.memory.read::<u64>(dst).unwrap(), 0x11223344_00000041);
        }
        (exit, src)
    }

    #[test]
    fn struct_copy_with_uninit_padding() {
        assert_eq!(copy_struct(UninitMode::Off).0, EmuExit::Syscall);
        assert_eq!(copy_struct(UninitMode::Word).0, EmuExit::Syscall);

        let (exit, src) = copy_struct(UninitMode::Strict);
        assert_eq!(exit, EmuExit::UninitFault(VirtAddr(src.0 + 1)));
    }

    // Callers may report an uninitialized read and let the guest continue
    #[test]
    fn guest_resumes_after_an_uninitialized_read() {
        let program = [
            0x0005b503, // ld a0, 0(a1)
            0x00050463, // beqz a0, 8
        ];
        for (mode, at) in [(UninitMode::Strict, 0), (UninitMode::Word, 4), (UninitMode::Precise, 4)] {
            let mut emu = emulator(&program, mode);
            let start = emu.reg(Register::Pc);
            let data = emu.memory.alloc(8).unwrap();
            emu.set_reg(Register::A0, 7);
            emu.set_reg(Register::A1, data.0 as u64);
            let exit = run(&mut emu);
            let expected = if at == 0 { EmuExit::UninitFault(data) } else { EmuExit::UninitUse(data) };
            assert_eq!((&exit, emu.reg(Register::Pc) - start), (&expected, at));
            emu.accept_uninit(&exit);
            run(&mut emu);
            // The taken branch skips the ECALL
            assert_eq!((emu.reg(Register::A0), emu.reg(Register::Pc) - start), (0, 12));
        }
    }

    // A function must not see data that an earlier call left on the stack
    #[test]
    fn new_stack_frames_start_uninitialized() {
        let program = [
            0xff010113, // addi sp, sp, -16
            0x00013423, // sd zero, 8(sp)
            0x00813503, // ld a0, 8(sp)
            0x01010113, // addi sp, sp, 16
            0xff010113, // addi sp, sp, -16
            0x00813503, // ld a0, 8(sp)
            0x00051463, // bnez a0, 8
        ];
        type Report = fn(VirtAddr) -> EmuExit;
        let reports: [(UninitMode, Option<Report>); 4] = [
            (UninitMode::Off, None),
            (UninitMode::Word, Some(EmuExit::UninitUse)),
            (UninitMode::Precise, Some(EmuExit::UninitUse)),
            (UninitMode::Strict, Some(EmuExit::UninitFault)),
        ];
        for (mode, report) in reports {
            let mut emu = emulator(&program, mode);
            let stack = emu.memory.alloc(64).unwrap().0;
            emu.set_reg(Register::Sp, stack as u64 + 64);
            let expected = report.map_or(EmuExit::Syscall, |report| report(VirtAddr(stack + 56)));
            assert_eq!(run(&mut emu), expected, "{mode:?}");
        }
    }

    #[test]
    fn word_shifts_use_the_low_word() {
        assert_eq!(alu(0x0015951b, 0x8000_0000, 0), 0); // slliw a0, a1, 1
        assert_eq!(alu(0x0015d51b, 0xffff_ffff_0000_0002, 0), 1); // srliw a0, a1, 1
        assert_eq!(alu(0x4015d51b, 0x8000_0000, 0), 0xffff_ffff_c000_0000); // sraiw a0, a1, 1
        assert_eq!(alu(0x00c5953b, 0x8000_0000, 1), 0); // sllw a0, a1, a2
        assert_eq!(alu(0x00c5d53b, 0xffff_ffff_0000_0002, 1), 1); // srlw a0, a1, a2
    }

    // GNU as and QEMU do not know Zalasr yet
    #[test]
    fn load_acquire_and_store_release() {
        let mut emu = emulator(&[
            0x3ac5302f, // sd.rl a2, (a0)
            0x3405a52f, // lw.aq a0, (a1)
        ], UninitMode::Word);
        let data = emu.memory.alloc(8).unwrap().0 as u64;
        emu.set_reg(Register::A0, data);
        emu.set_reg(Register::A1, data);
        emu.set_reg(Register::A2, 0x1_8000_0000);
        assert_eq!(run(&mut emu), EmuExit::Syscall);
        assert_eq!(emu.reg(Register::A0), 0xffff_ffff_8000_0000);

        let mut emu = emulator(&[0x3005a52f], UninitMode::Word); // The same load without aq
        assert!(matches!(run(&mut emu), EmuExit::IllegalInstruction(..)));
    }

    #[test]
    fn fence_is_a_no_op() {
        assert_eq!(alu(0x0ff0000f, 0, 0), 0); // fence iorw, iorw
    }

    // The kind of fault must match the access that caused it
    #[test]
    fn faults_carry_the_right_label() {
        let fault = |instr: u32, perm: u8| {
            let mut emu = emulator(&[instr], UninitMode::Strict);
            let data = emu.memory.alloc(8).unwrap();
            emu.memory.set_perms(data, 8, Perm(perm)).unwrap();
            emu.set_reg(Register::A1, data.0 as u64);
            (run(&mut emu), data)
        };
        let (lw, sw) = (0x0005a503, 0x00a5a023); // lw a0, 0(a1) and sw a0, 0(a1)
        let read = PermBit::Read as u8;
        let write = PermBit::Write as u8;

        let (exit, at) = fault(sw, read);
        assert_eq!(exit, EmuExit::WriteFault(at));
        let (exit, at) = fault(lw, write);
        assert_eq!(exit, EmuExit::ReadFault(at));
        let (exit, at) = fault(lw, write | PermBit::ReadAfterWrite as u8);
        assert_eq!(exit, EmuExit::UninitFault(at));
        // Unmapped memory is not uninitialized memory
        let (exit, at) = fault(lw, 0);
        assert_eq!(exit, EmuExit::ReadFault(at));
        let (exit, at) = fault(0x00058067, read | write); // jr a1
        assert_eq!(exit, EmuExit::ExecFault(at));
    }

    #[test]
    fn unknown_instructions_stop_the_guest() {
        let mut emu = emulator(&[0xffff_ffff], UninitMode::Word);
        assert!(matches!(run(&mut emu), EmuExit::IllegalInstruction(_, 0xffff_ffff)));
    }

    #[test]
    fn instruction_limit_stops_endless_loops() {
        let mut emu = emulator(&[0x0000006f], UninitMode::Word); // j .
        emu.instret_limit = 1000;
        assert_eq!(emu.run(), EmuExit::Timeout);
        assert_eq!(emu.instret, 1000);
    }
}
