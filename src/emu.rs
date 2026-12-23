use core::fmt;
use std::collections::HashSet;
use std::sync::Arc;

use crate::arch::Arch;
use crate::coverage::Coverage;
use crate::files::{FileType, Files};
use crate::hash::FastMap;
use crate::heap::HeapCall;
use crate::routines::Routine;
use crate::il::interp::Scratch;
use crate::il::{Block, Builder, Stop};
use crate::jit::Engine;
use crate::lift;
use crate::machine::{Control, Machine};
use crate::mmu::{mix, Mmu, MmuError, Perm, PermBit, UninitMode, VirtAddr};
use crate::riscv::vector::VectorState;
use crate::profile::{self, Activity};
use crate::state::{Bank, Registers, Taint, FP, MODE, MXCSR, MXCSR_DEFAULT, PC, RESERVED, RESERVED_SIZE};
use crate::threads::Process;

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
    // The program received a signal without a handler, as abort() sends it.
    // The number is that of the guest's architecture.
    Signal(i32),
    // Every thread waits for another one
    Deadlock,
    // The program ran for more instructions than the caller allows
    Timeout,
    // Breakpoint instruction
    Breakpoint(VirtAddr),
    // The guest called a function that the emulator serves. `run` handles this
    // itself.
    Call,
    // Integer division by zero, or with a result that does not fit. Only some
    // architectures trap.
    DivideError(VirtAddr),
    // Instruction that this emulator or the architecture does not define
    IllegalInstruction(VirtAddr, u32),
    // Misaligned access by an instruction that requires alignment
    Misaligned(VirtAddr),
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
    // The guest reached a mark (see `set_marks`)
    Arrived,

    // Reports about a machine from outside (see machine.rs). The guest needed a
    // page or a register that its snapshot lacks, or something that only the rest
    // of the machine could do.
    Missing(VirtAddr),
    MissingRegister(String),
    Unsupported(VirtAddr),
    // An instruction that this emulator does not know, although the machine may
    // have known it
    UnknownInstruction(VirtAddr, u32),
    // The guest called a function that stands for a crash
    Abort(VirtAddr),
    // A kernel's check failed, but the kernel goes on
    Warning(VirtAddr),
    // A lane of a group reached the place where others wait
    Meeting,
}

impl EmuExit {
    // Whether the case left what its snapshot can run. That says nothing about the
    // program.
    pub fn leaves_snapshot(&self) -> bool {
        use EmuExit::*;
        matches!(self, Missing(_) | MissingRegister(_) | Unsupported(_) | UnknownInstruction(..))
    }

    // How reports name this exit: a signal by its name and number, anything
    // else as it is
    pub fn describe(&self, arch: Arch) -> String {
        match self {
            EmuExit::Signal(signal) => format!("{} (signal {signal})", arch.signal_name(*signal)),
            EmuExit::Missing(addr) => format!("the snapshot lacks the page of {:#x}, which the code uses", addr.0),
            EmuExit::MissingRegister(name) => format!("the snapshot lacks the register '{name}', which the code reads"),
            EmuExit::Unsupported(_) => "the code needs the rest of its machine".to_string(),
            EmuExit::UnknownInstruction(_, word) => format!("the emulator does not know the instruction {word:08x}"),
            exit => format!("{exit:x?}"),
        }
    }

    // The kind of the exit, which starts the names of fault files
    pub fn kind(&self, arch: Arch) -> String {
        match self {
            EmuExit::Signal(signal) => arch.signal_name(*signal),
            exit => format!("{exit:?}").split('(').next().unwrap_or_default().to_string(),
        }
    }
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

// Translated blocks by address, decoder mode and version of the code
#[derive(Default)]
pub struct Blocks {
    version: u64,
    current: FastMap<(u64, u64), Arc<Block>>,
    others: FastMap<u64, FastMap<(u64, u64), Arc<Block>>>,
    // Reused across lifts so finished blocks stay exact-sized
    builder: Builder,
    seen: Vec<(u64, u64)>,
}

impl Blocks {
    // Versions to keep before starting over
    const MAX_VERSIONS: usize = 32;

    fn select(&mut self, version: u64) {
        if self.version == version { return; }
        let next = self.others.remove(&version).unwrap_or_default();
        let last = std::mem::replace(&mut self.current, next);
        if self.others.len() >= Self::MAX_VERSIONS { self.others.clear(); }
        self.others.insert(self.version, last);
        self.version = version;
    }

    #[cfg(test)]
    pub fn insert_block_for_test(&mut self, version: u64, key: (u64, u64), block: Arc<Block>) {
        self.select(version);
        self.current.insert(key, block);
    }
}

// How to run translated blocks
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EngineKind {
    Interpreter,
    Jit,
    // Generated code for groups of lanes
    Vector,
    // Either of these two, whichever is faster
    Auto,
    // Run generated code and the interpreter, and compare them
    Verify,
    // Run groups of lanes and compare every lane with a single emulator
    VerifyVector,
    // Like Jit, but trace each input in translated code and in the
    // interpreter, and compare what the two record
    VerifyTrace,
}

// State of one guest process on one lane
pub struct Emulator {
    pub arch: Arch,
    pub memory: Mmu,
    // All registers, the program counter included
    pub regs: Registers,
    // Registers that hold undefined bits
    pub taint: Taint,

    // RISC-V: rounding mode, accrued exception flags that the host's unit does
    // not know about, and the vector unit
    pub frm: u8,
    pub fflags: u8,
    pub vector: VectorState,
    // x86: the older floating-point unit
    pub x87: crate::x86::x87::X87,

    // Edges and comparisons of this run
    pub coverage: Coverage,
    // Address of the last indirect jump, which explains a jump to nowhere
    pub jump_source: u64,

    // Number of instructions executed, and the count at which `run` gives up
    pub instret: u64,
    pub instret_limit: u64,
    // Count at which `run` looks after threads, timers and the limit
    pub next_event: u64,
    // A lane of a group returns to the scheduler around this instruction count
    pub pause_at: u64,
    // Count at which the running piece of generated code has to stop
    pub budget_end: u64,
    // Error of a helper that generated code called
    pub failure: Option<EmuExit>,
    // Block that generated code runs while registers hold undefined bits
    pub tainted_run: Option<crate::jit::runtime::TaintedRun>,

    // Threads and signals
    pub process: Process,

    // Whether to serve malloc and free, and the functions that this replaces
    pub check_heap: bool,
    pub heap_calls: FastMap<usize, HeapCall>,
    // Memory and string functions of the C library (see routines.rs)
    pub routine_calls: FastMap<usize, Routine>,
    // Whether the emulator serves these functions instead of running them
    pub serves_strings: bool,
    // Whether an integer division by zero stops the guest on processors that do
    // not trap
    pub divide_faults: bool,
    // Whether branches on equality also count the bytes that their operands
    // share. It stays the same for the life of the process, so translations
    // never mix.
    pub value_profile: bool,
    // Register coverage, with the number of values that count for one register
    pub register_coverage: Option<usize>,
    // Addresses that stop the guest, each with the lowest stack pointer at which
    // it does so
    pub marks: Vec<(u64, u64)>,
    // Instruction count at the snapshot. A mark there does not stop a new case.
    marks_from: u64,
    // The last code that ran in spite of a mark or a hook
    passed: Option<((u64, u64, u64), Arc<Block>)>,
    // Whether the front ends ignore marks and hooks right now
    pub bare: bool,

    // The machine that a snapshot from outside belongs to, and its registers that
    // have no slot
    pub machine: Option<Arc<Machine>>,
    pub control: Control,
    // Whether the front ends may read code from open memory right now, and how much
    // of the machine's list of code this memory knows
    pub finding_code: bool,
    pub code_known: usize,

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
    // Print every system call to the host's standard error
    pub strace: bool,

    // Address range of the stack
    pub stack: std::ops::Range<usize>,

    // Current program break, and the region it may move in
    pub brk: VirtAddr,
    pub brk_region: std::ops::Range<usize>,

    pub engine: EngineKind,
    pub jit: Option<Box<Engine>>,
    // The engine for traces, and whether traces use the interpreter instead
    pub trace_jit: Option<Box<Engine>>,
    pub trace_interpreted: bool,
    pub blocks: Box<Blocks>,
    // Addresses where lanes of a group may meet, so blocks end before them
    pub joins: Option<HashSet<u64>>,
    pub scratch: Scratch,
}

// SAFETY: generated code belongs to one emulator or one group, and only the
// host thread that runs it touches the code
unsafe impl Sync for Emulator {}

impl fmt::Debug for Emulator {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let mut out = f.debug_struct("Emulator");
        out.field("arch", &self.arch).field("pc", &self.pc());
        for slot in 0..32 { out.field(&format!("r{slot}"), &self.regs.get(slot)); }
        out.finish()
    }
}

impl Emulator {
    // Create new emulator with `size` bytes of memory
    pub fn new(arch: Arch, size: usize, uninit: UninitMode) -> Self {
        Self::over(arch, Mmu::new_for(size, arch.register_bits(), uninit))
    }

    // Create new emulator for this memory
    pub fn over(arch: Arch, memory: Mmu) -> Self {
        let bank = Bank::new(1);
        let mut regs = Registers::new(&bank, 0);
        regs.set(MXCSR, MXCSR_DEFAULT);
        regs.set(RESERVED, !0);
        Self {
            arch,
            memory,
            coverage: Coverage::new(&bank, 0),
            regs,
            taint: Taint::new(),
            frm: 0,
            fflags: 0,
            vector: VectorState::new(),
            x87: Default::default(),
            jump_source: 0,
            instret: 0,
            instret_limit: u64::MAX,
            next_event: u64::MAX,
            pause_at: u64::MAX,
            budget_end: 0,
            failure: None,
            tainted_run: None,
            process: Process::new(),
            check_heap: true,
            heap_calls: FastMap::default(),
            routine_calls: FastMap::default(),
            serves_strings: true,
            divide_faults: true,
            value_profile: false,
            register_coverage: None,
            marks: Vec::new(),
            marks_from: u64::MAX,
            passed: None,
            bare: false,
            finding_code: false,
            code_known: 0,
            machine: None,
            control: Control::default(),
            files: Files::new(FileType::Null),
            sysroot: String::new(),
            directory: "/".to_string(),
            program: String::new(),
            images: Vec::new(),
            echo: true,
            strace: false,
            stack: 0..0,
            brk: VirtAddr(0),
            brk_region: 0..0,
            engine: EngineKind::Interpreter,
            jit: None,
            trace_jit: None,
            trace_interpreted: false,
            blocks: Box::default(),
            joins: None,
            scratch: Scratch::default(),
        }
    }

    // Fork from the existing emulator
    pub fn fork(&self) -> Self {
        self.fork_lanes(1).pop().unwrap()
    }

    // Create a group of lanes that all start as copies of this emulator
    pub fn fork_lanes(&self, count: usize) -> Vec<Self> {
        let bank = Bank::new(count);
        self.memory.fork_lanes(count).into_iter().enumerate().map(|(lane, memory)| {
            let mut regs = Registers::new(&bank, lane);
            regs.load(&self.regs.save());
            Self {
                arch: self.arch,
                memory,
                regs,
                taint: self.taint.clone(),
                frm: self.frm,
                fflags: self.fflags,
                vector: self.vector.clone(),
                x87: self.x87.clone(),
                coverage: Coverage::new(&bank, lane),
                jump_source: self.jump_source,
                instret: self.instret,
                instret_limit: self.instret_limit,
                next_event: self.next_event,
                pause_at: u64::MAX,
                budget_end: 0,
                failure: None,
                tainted_run: None,
                process: self.process.clone(),
                check_heap: self.check_heap,
                heap_calls: self.heap_calls.clone(),
                routine_calls: self.routine_calls.clone(),
                serves_strings: self.serves_strings,
                divide_faults: self.divide_faults,
                value_profile: self.value_profile,
                register_coverage: self.register_coverage,
                marks: self.marks.clone(),
                marks_from: self.marks_from,
                passed: None,
                bare: false,
                finding_code: false,
                code_known: self.code_known,
                machine: self.machine.clone(),
                control: self.control.clone(),
                files: self.files.clone(),
                sysroot: self.sysroot.clone(),
                directory: self.directory.clone(),
                program: self.program.clone(),
                images: self.images.clone(),
                echo: self.echo,
                strace: self.strace,
                stack: self.stack.clone(),
                brk: self.brk,
                brk_region: self.brk_region.clone(),
                engine: self.engine,
                jit: None,
                trace_jit: None,
                trace_interpreted: self.trace_interpreted,
                blocks: Box::default(),
                joins: (count > 1).then(HashSet::new),
                scratch: Scratch::default(),
            }
        }).collect()
    }

    // Reset the emulator to the state of the emulator it was forked from
    pub fn reset(&mut self, other: &Self) {
        let _scope = profile::scope(Activity::Reset);
        self.memory.reset(&other.memory);
        for slot in 0..=MXCSR { self.regs.set(slot, other.regs.get(slot)); }
        self.reset_rest(other);
    }

    // The same for all lanes of a group at once
    pub fn reset_group(lanes: &mut [Self], other: &Self) {
        let _scope = profile::scope(Activity::Reset);
        let [a, b, c, d] = &mut *lanes else { panic!("A group has four lanes") };
        Mmu::reset_group([&mut a.memory, &mut b.memory, &mut c.memory, &mut d.memory], &other.memory);
        Coverage::clear(&mut [&mut a.coverage, &mut b.coverage, &mut c.coverage, &mut d.coverage]);
        for slot in 0..=MXCSR { a.regs.set_row(slot, other.regs.get(slot)); }
        for lane in lanes { lane.reset_rest(other); }
    }

    // Everything beside memory and registers
    fn reset_rest(&mut self, other: &Self) {
        self.taint.reset(&other.taint);
        self.frm = other.frm;
        self.fflags = other.fflags;
        if self.arch.is_riscv() { self.vector.clone_from(&other.vector); }
        if self.arch.is_x86() { self.x87.clone_from(&other.x87); }
        if self.regs.bank().lanes == 1 { Coverage::clear(&mut [&mut self.coverage]); }
        self.jump_source = other.jump_source;
        self.instret = other.instret;
        self.process.reset(&other.process);
        if self.heap_calls.len() != other.heap_calls.len() { self.heap_calls.clone_from(&other.heap_calls); }
        if self.machine.is_some() {
            self.control.reset(&other.control);
            self.share_code();
        }
        self.files.reset(&other.files);
        self.directory.clone_from(&other.directory);
        self.images.truncate(other.images.len());
        self.brk = other.brk;
    }

    pub fn pc(&self) -> u64 { self.regs.get(PC) }

    pub fn set_pc(&mut self, pc: u64) { self.regs.set(PC, pc); }

    pub fn sp(&self) -> u64 { self.regs.get(self.arch.abi().stack_pointer) }

    // All bits of a pointer
    pub fn word_mask(&self) -> u64 {
        if self.arch.word() == 8 { !0 } else { 0xFFFF_FFFF }
    }

    // Set an integer register to a value without undefined bits. Slots of 32-bit
    // architectures keep zeros in their upper halves.
    pub fn set_gpr(&mut self, slot: usize, val: u64) {
        self.regs.set(slot, if slot < 32 { val & crate::il::mask(self.arch.register_bits()) } else { val });
        self.taint.set(slot, 0, 0);
    }

    // Write the result of a system or library call, which is always defined
    pub fn set_result(&mut self, val: u64) {
        self.set_gpr(self.arch.abi().result, val);
    }

    // Both halves of a vector register
    pub fn vector_register(&self, reg: usize) -> u128 {
        (self.regs.get(FP + 2 * reg + 1) as u128) << 64 | self.regs.get(FP + 2 * reg) as u128
    }

    pub fn set_vector_register(&mut self, reg: usize, val: u128) {
        self.regs.set(FP + 2 * reg, val as u64);
        self.regs.set(FP + 2 * reg + 1, (val >> 64) as u64);
    }

    // Give up the reservation of the last load-linked instruction, and report
    // whether it covered this access
    pub fn take_reservation(&mut self, addr: u64, size: usize) -> bool {
        let covered = self.regs.get(RESERVED) == addr && self.regs.get(RESERVED_SIZE) == size as u64;
        self.regs.set(RESERVED, !0);
        covered
    }

    // Describe the program counter for a report, such as
    // "0x11a8456 (libc.so.6+0x82456)". Offsets count from the start of the file,
    // which matches the addresses of objdump for the code of most libraries.
    pub fn location(&self) -> String {
        let pc = self.pc();
        let place = self.describe(pc);
        // The caller matters more than the place of a function that never runs
        self.caller().map_or(place.clone(), |caller| format!("{place}, called from {}", self.describe(caller)))
    }

    // The same for the place where an exit happened. If the guest had no business
    // there, the last jump tells more.
    pub fn location_of(&self, exit: &EmuExit) -> String {
        if !self.is_astray(exit) { return self.location(); }
        format!("{} after a jump at {}", self.describe(self.pc()), self.describe(self.jump_source))
    }

    // Whether an exit means that the guest jumped to a place without code, most often
    // through a corrupt pointer
    pub fn is_astray(&self, exit: &EmuExit) -> bool {
        match *exit {
            EmuExit::ExecFault(_) => true,
            EmuExit::Misaligned(at) => at.0 as u64 == self.pc(),
            // Compilers place UD2 and UDF where the program must not go
            EmuExit::IllegalInstruction(_, word) => match self.arch {
                Arch::X86_64 | Arch::I386 => word >> 16 != 0x0F0B,
                Arch::Arm => word >> 8 != 0xDE && word & 0xFFF0_00F0 != 0xE7F0_00F0,
                _ => true,
            },
            _ => false,
        }
    }

    // Where the call returns to, if the program counter stands at a function that
    // the emulator serves
    pub fn caller(&self) -> Option<u64> {
        self.served_at(self.pc())?;
        self.return_target(0)
    }

    pub fn describe(&self, pc: u64) -> String {
        if let Some((name, distance)) = self.machine.as_ref().and_then(|machine| machine.nearest(pc)) {
            return format!("{pc:#x} ({name}+{distance:#x})");
        }
        let pc = pc as usize;
        match self.images.iter().rev().find(|(range, ..)| range.contains(&pc)) {
            Some((range, offset, path)) => {
                let name = path.rsplit('/').next().unwrap_or(path);
                format!("{pc:#x} ({name}+{:#x})", pc - range.start + offset)
            }
            None => format!("{pc:#x}"),
        }
    }

    // Remember where the code of a file lies
    pub fn add_image(&mut self, start: usize, size: usize, offset: usize, path: &str) {
        self.images.push((start..start + size, offset, path.to_string()));
    }

    // Stop the guest at these addresses from now on, and nowhere else. The second
    // number of each pair is the lowest stack pointer that counts. A case that
    // starts at one of them passes it first.
    pub fn set_marks(&mut self, marks: &[(u64, u64)]) {
        if marks.is_empty() && self.marks.is_empty() { return; }
        self.marks = marks.to_vec();
        self.marks_from = self.instret;
        // Existing translations of this code no longer apply
        self.memory.code_version = mix(self.memory.code_version, self.instret ^ marks.len() as u64);
    }

    // Whether the mark at the program counter ends the case
    pub fn ends_at_mark(&self) -> bool {
        self.instret != self.marks_from && self.marks.iter().any(|&(mark, stack)| mark == self.pc() && self.sp() >= stack)
    }

    // Run the instruction under a mark, which `run` refuses to do
    pub fn pass_mark(&mut self) -> Result<(), EmuExit> {
        if let Some(call) = self.served_at(self.pc()) {
            self.serve_call(call)?;
            self.instret += 1;
            return Ok(());
        }
        let block = self.bare_block()?;
        self.interpret_as(Activity::Plain, &block, 1)
    }

    // The translation of the code at the program counter, without regard for marks
    // and hooks
    pub fn bare_block(&mut self) -> Result<Arc<Block>, EmuExit> {
        let key = (self.memory.code_version, self.pc(), self.regs.get(MODE));
        if let Some((found, block)) = &self.passed {
            if *found == key { return Ok(block.clone()); }
        }
        self.bare = true;
        let result = lift::lift(self, key.1, key.2, &mut Builder::new(self.arch.register_bits()), &mut Vec::new(), None);
        self.bare = false;
        let block = Arc::new(result?);
        self.passed = Some((key, block.clone()));
        Ok(block)
    }

    // Where the function that starts at the program counter returns to, and the
    // stack pointer at that point
    pub fn return_address(&self) -> Result<(u64, u64), EmuExit> {
        let sp = self.sp();
        match self.arch.abi().link {
            Some(link) => {
                let thumb = (self.arch == Arch::Arm) as u64;
                Ok((self.regs.get(link) & self.word_mask() & !thumb, sp))
            }
            None => Ok((self.read_word(sp, 0)?, sp + self.arch.word() as u64)),
        }
    }

    // Whether `target` can be where the code of an outside snapshot returns to. The
    // register or the stack holds it only at the start of a function.
    pub fn check_return(&self, target: u64) -> Result<(), String> {
        let advice = "Capture the state at the first instruction of a function, or name the end of a case with --until";
        if let Some((name, distance)) = self.machine.as_ref().and_then(|machine| machine.nearest(self.pc())).filter(|&(_, distance)| distance > 0) {
            return Err(format!("the snapshot stands inside of {name}, {distance:#x} bytes behind its start. {advice}"));
        }
        if self.may_hold_code(target) { return Ok(()); }
        Err(format!("the snapshot would return to {target:#x}, which holds no code. {advice}"))
    }

    pub fn illegal(&self, inst: u32) -> EmuExit {
        EmuExit::IllegalInstruction(VirtAddr(self.pc() as usize), inst)
    }

    // The exit that a `Stop` in a block stands for
    pub fn stopped(&self, stop: Stop, pc: u64, operand: u64) -> EmuExit {
        let at = VirtAddr(pc as usize);
        match stop {
            Stop::Syscall => EmuExit::Syscall,
            Stop::Breakpoint => EmuExit::Breakpoint(at),
            Stop::Illegal => EmuExit::IllegalInstruction(at, operand as u32),
            Stop::Divide => EmuExit::DivideError(at),
            Stop::Misaligned => EmuExit::Misaligned(VirtAddr(operand as usize)),
            Stop::Call => EmuExit::Call,
            Stop::Fetch => EmuExit::ExecFault(VirtAddr(operand as usize)),
            Stop::Mark => EmuExit::Arrived,
            Stop::Leave => EmuExit::Unsupported(at),
            Stop::Abort => EmuExit::Abort(at),
            Stop::Lacks => EmuExit::MissingRegister(crate::machine::control_name(self.arch, operand)),
        }
    }

    // The translation of the code at a specific program counter and mode
    pub fn translation_at(&mut self, pc: u64, mode: u64) -> Result<Arc<Block>, EmuExit> {
        self.blocks.select(self.memory.code_version);
        let key = (pc, mode);
        if let Some(block) = self.blocks.current.get(&key) { return Ok(block.clone()); }
        let _scope = profile::scope(Activity::Lift);
        let mut builder = std::mem::take(&mut self.blocks.builder);
        let mut seen = std::mem::take(&mut self.blocks.seen);
        let mut joins = self.joins.take();
        let result = lift::lift(self, key.0, key.1, &mut builder, &mut seen, joins.as_mut());
        self.joins = joins;
        self.blocks.builder = builder;
        self.blocks.seen = seen;
        let block = Arc::new(result?);
        self.blocks.current.insert(key, block.clone());
        Ok(block)
    }

    // The translation of the code at the program counter
    pub fn translation(&mut self) -> Result<Arc<Block>, EmuExit> {
        self.translation_at(self.pc(), self.regs.get(MODE))
    }

    // Run until the guest needs attention. The program counter then still points
    // at the instruction that stopped it.
    pub fn run(&mut self) -> EmuExit {
        self.plan_next_event();
        self.run_with(|emu| match emu.engine {
            EngineKind::Interpreter => emu.translation().and_then(|block| {
                emu.interpret_as(Activity::Plain, &block, emu.next_event - emu.instret)
            }),
            EngineKind::Verify => emu.run_verified(),
            _ => emu.run_generated(),
        })
    }

    // Run one lane of a group until it finishes or meets the others. The caller
    // plans the next event.
    pub fn run_lane(&mut self, engine: &mut Engine) -> EmuExit {
        self.run_with(|emu| engine.run(emu))
    }

    fn run_with(&mut self, mut step: impl FnMut(&mut Self) -> Result<(), EmuExit>) -> EmuExit {
        loop {
            if self.instret >= self.next_event {
                let _scope = profile::scope(Activity::Event);
                if let Err(exit) = self.handle_event() { return exit; }
            }
            let result = match step(self) {
                Err(EmuExit::Call) => {
                    let call = self.served_at(self.pc()).expect("the block ends at a served function");
                    self.serve_call(call).map(|()| self.instret += 1)
                }
                result => result,
            };
            if let Err(exit) = result {
                if self.machine.is_none() { return exit; }
                if let Some(exit) = self.refine(exit) { return exit; }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::riscv::Register;

    const ECALL: u32 = 0x0000_0073;

    // Place a program in executable memory, followed by an ECALL
    fn emulator(program: &[u32], uninit: UninitMode) -> Emulator {
        let mut emu = Emulator::new(Arch::Riscv64, 1024 * 1024, uninit);
        let code: Vec<u8> = program.iter().chain(&[ECALL]).flat_map(|i| i.to_le_bytes()).collect();
        let base = emu.memory.reserve(code.len(), 16).unwrap();
        let rx = Perm(PermBit::Read as u8 | PermBit::Execute as u8);
        emu.memory.map(base, code.len(), &code, rx).unwrap();
        emu.set_pc(base.0 as u64);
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

    // Pushes and a new frame move bytes out of the red zone. The same ones must
    // lose their contents whether one block holds the prologue or several.
    #[test]
    fn prologues_forget_the_same_bytes_in_any_block() {
        let code = [
            0x41, 0x55, // push r13
            0x41, 0x54, // push r12
            0x55, // push rbp
            0x53, // push rbx
            0x48, 0x83, 0xEC, 0x18, // sub rsp, 24
            0x0F, 0x05, // syscall
        ];
        const FRAME: usize = 4 * 8 + 24;
        let runs = [u64::MAX, 1].map(|step| {
            let mut emu = Emulator::new(Arch::X86_64, 1024 * 1024, UninitMode::Word);
            let base = emu.memory.reserve(code.len(), 16).unwrap();
            let rx = Perm(PermBit::Read as u8 | PermBit::Execute as u8);
            emu.memory.map(base, code.len(), &code, rx).unwrap();
            let stack = emu.memory.alloc(1024).unwrap();
            emu.memory.write_from(stack, &[7; 1024]).unwrap();
            emu.set_pc(base.0 as u64);
            emu.regs.set(crate::lift::x86::RSP, stack.0 as u64 + 512);
            loop {
                emu.instret_limit = emu.instret.saturating_add(step);
                match emu.run() {
                    EmuExit::Timeout => continue,
                    exit => break assert_eq!(exit, EmuExit::Syscall),
                }
            }
            (0..1024).filter(|at| emu.memory.read::<u8>(VirtAddr(stack.0 + at)).is_err()).collect::<Vec<_>>()
        });
        let zone = 512 - 128;
        let expected: Vec<usize> = (zone - FRAME..zone).collect();
        assert_eq!(runs, [expected.clone(), expected]);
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
            let start = emu.pc();
            let data = emu.memory.alloc(8).unwrap();
            emu.set_reg(Register::A0, 7);
            emu.set_reg(Register::A1, data.0 as u64);
            let exit = run(&mut emu);
            let expected = if at == 0 { EmuExit::UninitFault(data) } else { EmuExit::UninitUse(data) };
            assert_eq!((&exit, emu.pc() - start), (&expected, at));
            emu.accept_uninit(&exit);
            run(&mut emu);
            // The taken branch skips the ECALL
            assert_eq!((emu.reg(Register::A0), emu.pc() - start), (0, 12));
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
