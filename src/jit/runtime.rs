// What generated code shares: its options, the host slots behind the guest's
// registers, and the thunks that every block calls for its rare cases.

use std::sync::Arc;

use crate::arch::Arch;
use crate::coverage::{Mode, MAP_SIZE};
use crate::emu::Emulator;
use crate::il::{self, fp, Block, Code, Helper, Op};
use crate::jit::asm::*;
use crate::mmu::{UninitMode, VirtAddr};
use crate::profile::{self, Activity};
use crate::state::{HOST_SLOTS, MODE, MXCSR, MXCSR_DEFAULT, PC, SLOTS};

// Host slots
pub const EMU: usize = MXCSR + 1;
// Operand of a `Stop`
pub const EXIT_ARG: usize = MXCSR + 2;
// Address of the last indirect jump
pub const JUMP_SOURCE: usize = MXCSR + 3;
// Lookup table for indirect jumps
pub const TABLE: usize = MXCSR + 4;
// Edge counters of this lane
pub const COUNTS: usize = MXCSR + 5;
// Zero, or entry 1 of the written-slot table of the block that runs now
pub const RUN_TABLE: usize = MXCSR + 6;
// Budget register R15 plus the block's instruction count when that block started
pub const RUN_START: usize = MXCSR + 7;
// Stack pointer of the meeting point where a lane of a group stops
pub const WAIT_SP: usize = MXCSR + 8;
pub const BUDGET: usize = MXCSR + 9;
pub const HOST_MXCSR: usize = MXCSR + 10;
// Last address where every access stays inside of memory
pub const LIMIT: usize = MXCSR + 11;
// Not zero while registers hold undefined bits. Each block then checks inline
// whether it may run.
pub const TAINTED: usize = MXCSR + 12;
// Low and high 64 bits of a copy of `taint.live` that generated code reads and
// clears (occupies LIVE and LIVE + 1)
pub const LIVE: usize = MXCSR + 13;
// Program counter of the meeting point
pub const WAIT_PC: usize = MXCSR + 15;
// Operands for thunks
pub const ARGS: usize = MXCSR + 16;
// Base of the interleaved edge counter rows and the group's shared edge list
pub const ROW_COUNTS: usize = MXCSR + 20;
pub const GROUP_TOUCHED: usize = MXCSR + 21;
// Non-zero while any lane in a group holds undefined bits
pub const GROUP_TAINTED: usize = MXCSR + 22;
// Per-lane status from the last vector helper call (0 ok, 1 error, 2 stop)
pub const HELPER_STATUS: usize = MXCSR + 23;
// Log of floating-point operands in vector code: where the next entry goes, the
// last place where one may start, and the start of the log
pub const FP_LOG: usize = MXCSR + 24;
// The MXCSR that vector code loads, with the flags that all lanes have, and the
// one that it left behind
pub const FP_ENV: usize = MXCSR + 25;

// Where translated code that traces writes the next comparison, and how far a
// block that checks for room may let the log grow (see `TraceLog`). While the
// code runs, LOG_AT holds the first of the two, and the slot is up to date only
// outside the code and in helpers.
pub const TRACE_AT: usize = MXCSR + 26;
pub const LOG_AT: u8 = R11;
pub const TRACE_LIMIT: usize = MXCSR + 27;
// Where translated code that traces leaves the values of a block for the
// interpreter, which finishes the block from operation RESUME_OP on. A block
// address in RESUME_BLOCK asks for that; zero means none.
pub const RESUME_AT: usize = MXCSR + 28;
pub const RESUME_BLOCK: usize = MXCSR + 29;
pub const RESUME_OP: usize = MXCSR + 30;

// Distance of the edge counters from the slots, without lanes
pub const COUNTS_OFFSET: i32 = ((SLOTS + HOST_SLOTS) * 8) as i32;
// Distance of the interleaved edge counter rows from lane 0's slots (L = 4)
pub const ROW_COUNTS_OFFSET: i32 = COUNTS_OFFSET * 4;
// Distance of the list of visited edges of a single lane
pub const TOUCHED_OFFSET: i32 = COUNTS_OFFSET + MAP_SIZE as i32;

// Spilled values that a block may have at the same time
pub const SPILLS: usize = 240;
const FRAME: i32 = SPILLS as i32 * 8 + 8;

// Size of the lookup table for indirect jumps, in pairs of address and code
pub const TABLE_SIZE: usize = 1 << 12;
// Back-edge hotness counters and executions required before forming a graph
pub const HOT_SIZE: usize = 1 << 12;
pub const HOT_START: u32 = 1000;

// Why generated code returned
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u64)]
pub enum Reason {
    // Link number `arg` has no target yet
    Link,
    // The lookup table lacks the program counter
    Miss,
    // Too few instructions remain for the next block
    Budget,
    // Something unusual happens at the program counter
    Interpret,
    // `Stop` number `arg`
    Stop,
    // A helper failed
    Error,
    // Go on at the program counter
    Continue,
    // The back edge of link number `arg` became hot enough to build a graph
    Hot,
    // The lane reached or passed its meeting key
    Meet,
    // Lanes diverged in vector code and need scalar scheduling
    Split,
    // A vector helper call stopped or failed on at least one lane
    Helpers,
}

impl Reason {
    pub fn from(number: u64) -> Self {
        use Reason::*;
        [Link, Miss, Budget, Interpret, Stop, Error, Continue, Hot, Meet, Split, Helpers][number as usize]
    }
}

// Jump to a block that did not exist when the jump came into being
#[derive(Clone, Copy, Debug)]
pub struct Link {
    // Offset of the distance field
    pub at: usize,
    pub pc: u64,
    pub mode: u64,
    // The same for the jump to the counter of a back edge, or 0
    pub detour: usize,
}

pub struct Options {
    pub lanes: usize,
    // Slot of the stack pointer
    pub sp: usize,
    // Size of guest memory
    pub size: usize,
    // Width of guest general registers in bits
    pub word: u8,
    pub edges: bool,
    // Whether a lower stack pointer makes memory uninitialized
    pub forgets: bool,
    // Whether blocks check for undefined bits in registers before they run
    pub watch_taint: bool,
    pub uninit: UninitMode,
    // Whether decoder modes exist
    pub has_modes: bool,
    // Alignment of instructions, as a power of two
    pub shift: u8,
    // Address of the engine's back-edge counter array, or 0 to disable graphs
    pub hot: u64,
    // Address of the `TraceLog` that receives comparisons, or 0 without a trace
    pub trace: u64,
    #[cfg(test)]
    pub stress: bool,
    pub thunks: Thunks,
}

// Offsets of the thunks in the code area. All of them keep every register but
// RAX, RCX, RDX and the flags.
#[derive(Clone, Copy, Default)]
pub struct Thunks {
    // fn(code, slots, contents, permissions, budget) -> Pair
    pub enter: usize,
    // Reason in RAX, argument in RDX
    pub exit: usize,
    // Address in RAX, value in RDX. The carry flag reports a failure.
    pub load: [usize; 4],
    pub store: [usize; 4],
    // New stack pointer in RAX, old one in RDX
    pub forget: usize,
    // Helper in RAX, remaining instructions in RDX. Returns a status in RAX.
    pub helper: usize,
    // Operands in the slots from ARGS on. RAX holds a function, an `Op` or a rule.
    pub call: usize,
    pub eval: usize,
    pub fix_nan: usize,
    pub fix_int: usize,
    // Continue at the program counter in its slot
    pub dispatch: usize,
    // Constants: permissions of ordinary data, and of data without a store
    pub writable: usize,
    pub fresh: usize,
}

impl Options {
    pub fn new(emu: &Emulator) -> Self {
        Self {
            lanes: emu.regs.bank().lanes,
            sp: emu.arch.abi().stack_pointer,
            size: emu.memory.len(),
            word: emu.arch.register_bits(),
            edges: emu.coverage.mode == Mode::Edges,
            forgets: emu.memory.uninit() != UninitMode::Off,
            watch_taint: emu.memory.uninit() != UninitMode::Off,
            uninit: emu.memory.uninit(),
            has_modes: emu.arch.is_riscv() || emu.arch == Arch::Arm,
            shift: match emu.arch {
                Arch::X86_64 | Arch::I386 => 0,
                Arch::Aarch64 | Arch::Mips { .. } => 2,
                _ => 1,
            },
            hot: 0,
            trace: 0,
            #[cfg(test)]
            stress: false,
            thunks: Thunks::default(),
        }
    }
}

// ---- Functions that the thunks call ----

// What a block defines: entry 0 holds the address of the block, and entry 1 + n
// the complement of the slots that its first n instructions write, low and high
// half. Generated code clears these bits in LIVE when the next block starts.
pub fn written_table(block: &Arc<Block>) -> Arc<[[u64; 2]]> {
    let mut table = Vec::with_capacity(block.insns as usize + 2);
    table.push([Arc::as_ptr(block) as u64, 0]);
    let mut written = 0u128;
    for op in &block.ops {
        match op.code {
            Code::Insn => table.push([!written as u64, !(written >> 64) as u64]),
            Code::Set => written |= 1 << op.imm,
            _ => {}
        }
    }
    table.push([!written as u64, !(written >> 64) as u64]);
    table.into()
}

// A block that runs although some registers hold undefined bits. None of them
// feeds the generated code, which therefore computes defined values only.
// Helpers still see the registers, so the slots that the block wrote before a
// helper have to lose their undefined bits first.
#[derive(Clone, Copy, Debug)]
pub struct TaintedRun {
    // Address of the block
    pub block: usize,
    // First operation whose writes still count as undefined
    pub next: usize,
    // Instruction count when the block started
    pub start: u64,
}

impl Emulator {
    // Generated code clears slots in LIVE as blocks define them, and names the block
    // that runs in RUN_TABLE. Bring the taint and the tainted run up to date.
    pub fn sync_taint(&mut self) {
        let live = (self.regs.get(LIVE + 1) as u128) << 64 | self.regs.get(LIVE) as u128;
        self.taint.keep_only(live);
        let table = self.regs.get(RUN_TABLE);
        if table == 0 { return; }
        // SAFETY: entry 0 of the table sits just before RUN_TABLE, and the engine holds the block
        let block = unsafe { *((table - 16) as *const u64) } as usize;
        let start = self.budget_end.wrapping_sub(self.regs.get(RUN_START));
        if !matches!(self.tainted_run, Some(run) if run.block == block && run.start == start) {
            self.tainted_run = Some(TaintedRun { block, next: 0, start });
        }
    }

    // Generated code returned, and `instret` tells how far it came. `watched`
    // tells whether it keeps track of undefined bits.
    #[inline]
    pub fn leave_code(&mut self, watched: bool) {
        if !self.taint.any() {
            self.tainted_run = None;
            return;
        }
        if watched { self.sync_taint(); }
        self.finish_tainted(self.instret);
    }

    // Show the taint to generated code
    pub fn publish_taint(&mut self) {
        let live = self.taint.live().0;
        self.regs.set(LIVE, live as u64);
        self.regs.set(LIVE + 1, (live >> 64) as u64);
        let any = self.taint.any();
        self.regs.set(TAINTED, any as u64);
        if !any {
            self.regs.set(RUN_TABLE, 0);
            self.tainted_run = None;
        }
    }

    // The block of the tainted run stopped at instruction count `now`: the
    // slots that it wrote now hold defined values
    pub fn finish_tainted(&mut self, now: u64) {
        let Some(run) = self.tainted_run.take() else { return };
        // SAFETY: the engine holds the block while its code runs
        let block = unsafe { &*(run.block as *const crate::il::Block) };
        self.define_written(block, run.next, now - run.start);
    }

    // Make the writes of the block before this helper count as defined
    fn define_before(&mut self, helper: *const Helper) {
        let Some(run) = self.tainted_run.as_mut() else { return };
        // SAFETY: the engine holds the block while its code runs
        let block = unsafe { &*(run.block as *const crate::il::Block) };
        let Some(index) = block.helpers.iter().position(|h| std::ptr::eq(h, helper)) else { return };
        let Some(at) = block.ops[run.next..].iter().position(|op| op.code == Code::Helper && op.imm == index as u64) else { return };
        let (from, to) = (run.next, run.next + at);
        run.next = to + 1;
        for op in &block.ops[from..to] {
            if op.code == Code::Set { self.taint.set(op.imm as usize, 0, 0); }
        }
    }
}

#[repr(C)]
pub struct Pair {
    pub first: u64,
    pub second: u64,
}

// SAFETY (for all of them): `emu` is the emulator that runs the code, and
// Engine::run touches it through the same pointer only.
pub(crate) extern "C" fn slow_load(emu: *mut Emulator, addr: u64, size: u64, wide: u64) -> Pair {
    let _scope = profile::scope(Activity::SlowLoad);
    let memory = unsafe { &(*emu).memory };
    let (addr, size) = (VirtAddr(addr as usize), size as usize);
    let result = match memory.read_sized(addr, size) {
        Ok(val) => Some(val),
        Err(cause) => match memory.read_undefined(addr, size, wide as usize, cause) {
            Ok((val, undefined)) if undefined.bits == 0 => Some(val as u64),
            _ => None,
        },
    };
    Pair { first: result.unwrap_or(0), second: result.is_some() as u64 }
}

extern "C" fn slow_store(emu: *mut Emulator, addr: u64, val: u64, size: u64) -> u64 {
    let _scope = profile::scope(Activity::SlowStore);
    unsafe { (*emu).memory.try_store(addr, val, size as usize) as u64 }
}

extern "C" fn slow_forget(emu: *mut Emulator, start: u64, end: u64) {
    let _scope = profile::scope(Activity::Forget);
    unsafe { (*emu).memory.forget(start as usize, end as usize); }
}

// Returns 0 to go on, 1 after an error, and 2 if the block must stop behind the
// instruction. Generated code may go on while undefined bits remain, as long as
// the helper added none: the engine made sure that the block reads none of them.
pub(crate) extern "C" fn run_helper(emu: *mut Emulator, helper: *const Helper, remaining: u64) -> u64 {
    let emu = unsafe { &mut *emu };
    let _scope = profile::scope_at(Activity::Helper, emu.pc());
    emu.instret = emu.budget_end - remaining;
    let (version, mode) = (emu.memory.code_version, emu.regs.get(MODE));
    // Without undefined bits, the helper runs as it is
    let result = if emu.taint.any() || emu.tainted_run.is_some() {
        emu.sync_taint();
        emu.define_before(helper);
        let before = emu.taint.live();
        let result = emu.run_helper(unsafe { &*helper });
        emu.publish_taint();
        if result.is_ok() && emu.taint.added_since(before) { return 2; }
        result
    } else {
        let helper = unsafe { &*helper };
        let result = (helper.run)(emu, helper.args);
        if result.is_ok() && emu.taint.any() {
            emu.publish_taint();
            return 2;
        }
        result
    };
    match result {
        Err(exit) => {
            emu.failure = Some(exit);
            1
        }
        Ok(()) if (emu.memory.code_version, emu.regs.get(MODE)) != (version, mode) => 2,
        Ok(()) => 0,
    }
}

extern "C" fn evaluate(op: *const Op, a: u64, b: u64, c: u64) -> u64 {
    let _scope = profile::scope(Activity::Evaluate);
    let op = unsafe { &*op };
    if il::is_integer(op.code) { il::eval(op, a, b, c) } else { fp::eval(op, a, b, c) }
}

// ---- Thunks ----

const SAVED_G: [u8; 6] = [RSI, RDI, R8, R9, R10, R11];
const SAVED_X: i32 = 14;

struct Writer<'a> {
    a: Asm,
    opts: &'a Options,
}

impl Writer<'_> {
    fn slot(&self, slot: usize) -> Rm { mem(RBP, (slot * 8 * self.opts.lanes) as i32) }

    // Save the registers that a Rust function may change. The stack is aligned
    // before the call of the thunk.
    fn save(&mut self) {
        for g in SAVED_G { self.a.push(g); }
        self.a.alu_imm(Alu::Sub, 64, Rm::R(RSP), SAVED_X * 8 + 8);
        for x in 0..SAVED_X { self.a.vmov_to(64, mem(RSP, x * 8), x as u8); }
    }

    fn restore(&mut self) {
        for x in 0..SAVED_X { self.a.vmov_from(64, x as u8, mem(RSP, x * 8)); }
        self.a.lea(64, RSP, mem(RSP, SAVED_X * 8 + 8));
        for g in SAVED_G.into_iter().rev() { self.a.pop(g); }
    }

    fn call(&mut self, function: usize) {
        self.a.constant(RAX, function as u64);
        self.a.call_rm(Rm::R(RAX));
    }

    // Find the word around an access of `w` bits at RAX. RSI then holds the
    // position of the data, and RCX the address of the word.
    fn locate(&mut self, w: u8, slow: Label) {
        self.a.alu(Alu::Cmp, 64, RAX, self.slot(LIMIT));
        self.a.jump_if(Cond::Above, slow);
        self.a.load(32, RSI, Rm::R(RAX));
        self.a.alu_imm(Alu::And, 32, Rm::R(RSI), 7);
        if w > 8 {
            self.a.alu_imm(Alu::Cmp, 32, Rm::R(RSI), 8 - w as i32 / 8);
            self.a.jump_if(Cond::Above, slow);
        }
        self.a.mov(RCX, RAX);
        self.a.alu(Alu::Sub, 64, RCX, Rm::R(RSI));
        self.a.lea(64, RSI, indexed(RSI, RCX, self.opts.lanes as u8, 0));
    }

    // Store to memory that no store has touched yet, which happens all the time
    // in new stack frames, and leave everything else to Rust
    fn store(&mut self, w: u8, thunks: &Thunks) {
        let lanes = self.opts.lanes as u8;
        if self.opts.uninit != UninitMode::Off {
            let slow = self.a.label();
            self.a.push(RSI);
            self.a.push(RDI);
            self.locate(w, slow);
            let word = self.opts.uninit == UninitMode::Word || w == 64;
            let (width, perms) = if word { (64, indexed(R13, RCX, lanes, 0)) } else { (w, indexed(R13, RSI, 1, 0)) };
            if word && w == 64 {
                // A word that spans two rows opens both of them
                self.a.test_imm(8, Rm::R(RAX), 7);
                self.a.jump_if(Cond::NotEqual, slow);
            }
            self.a.load(64, RDI, Rm::At(thunks.fresh));
            self.a.alu_store(Alu::Cmp, width, perms, RDI);
            self.a.jump_if(Cond::NotEqual, slow);
            self.a.load(64, RDI, Rm::At(thunks.writable));
            self.a.store(width, perms, RDI);
            self.a.store(w, indexed(R12, RSI, 1, 0), RDX);
            self.a.pop(RDI);
            self.a.pop(RSI);
            self.a.clear_carry();
            self.a.ret();
            self.a.bind(slow);
            self.a.pop(RDI);
            self.a.pop(RSI);
        }
        self.save();
        self.a.load(64, RDI, self.slot(EMU));
        self.a.mov(RSI, RAX);
        self.a.constant(RCX, w as u64 / 8);
        self.call(slow_store as *const () as usize);
        self.restore();
        self.a.alu_imm(Alu::Cmp, 64, Rm::R(RAX), 1);
        self.a.ret();
    }

    fn load(&mut self, w: u8) {
        self.save();
        self.a.load(64, RDI, self.slot(EMU));
        self.a.mov(RSI, RAX);
        self.a.mov(RCX, RDX);
        self.a.constant(RDX, w as u64 / 8);
        self.call(slow_load as *const () as usize);
        self.restore();
        self.a.alu_imm(Alu::Cmp, 64, Rm::R(RDX), 1);
        self.a.ret();
    }

    fn forget(&mut self, thunks: &Thunks) {
        let perms = indexed(R13, RCX, self.opts.lanes as u8, 0);
        let (slow, more, next, fresh, end) =
            (self.a.label(), self.a.label(), self.a.label(), self.a.label(), self.a.label());
        self.a.alu(Alu::Cmp, 64, RAX, Rm::R(RDX));
        let nothing = self.a.label();
        self.a.jump_if(Cond::AboveEqual, nothing);
        self.a.push(RSI);
        self.a.push(RDI);
        self.a.mov(RCX, RAX);
        self.a.alu(Alu::Or, 64, RCX, Rm::R(RDX));
        self.a.test_imm(8, Rm::R(RCX), 7);
        self.a.jump_if(Cond::NotEqual, slow);
        self.a.alu(Alu::Cmp, 64, RDX, self.slot(LIMIT));
        self.a.jump_if(Cond::Above, slow);
        self.a.mov(RCX, RDX);
        self.a.load(64, RDI, Rm::At(thunks.fresh));
        self.a.bind(next);
        self.a.alu_imm(Alu::Sub, 64, Rm::R(RCX), 8);
        self.a.load(64, RSI, perms);
        self.a.alu(Alu::Cmp, 64, RSI, Rm::At(thunks.writable));
        self.a.jump_if(Cond::NotEqual, fresh);
        self.a.store(64, perms, RDI);
        self.a.bind(more);
        self.a.alu(Alu::Cmp, 64, RCX, Rm::R(RAX));
        self.a.jump_if(Cond::Above, next);
        self.a.jump(end);
        self.a.bind(fresh);
        self.a.alu(Alu::Cmp, 64, RSI, Rm::R(RDI));
        self.a.jump_if(Cond::Equal, more);
        // Rust continues with the rest
        self.a.lea(64, RDX, mem(RCX, 8));
        self.a.bind(slow);
        self.a.pop(RDI);
        self.a.pop(RSI);
        self.save();
        self.a.load(64, RDI, self.slot(EMU));
        self.a.mov(RSI, RAX);
        self.call(slow_forget as *const () as usize);
        self.restore();
        self.a.ret();
        self.a.bind(end);
        self.a.pop(RDI);
        self.a.pop(RSI);
        self.a.bind(nothing);
        self.a.ret();
    }

    // Call a function with up to four operands from the slots
    fn function(&mut self, count: usize, first: bool, function: Option<usize>) {
        self.save();
        let registers = [RDI, RSI, RDX, RCX, R8];
        let skip = first as usize;
        if first { self.a.mov(RDI, RAX); }
        for at in 0..count { self.a.load(64, registers[skip + at], self.slot(ARGS + at)); }
        match function {
            Some(function) => self.call(function),
            None => self.a.call_rm(Rm::R(RAX)),
        }
        self.restore();
        self.a.ret();
    }
}

// Jump to the block at the key in a register, with one entry of the table
pub fn emit_dispatch(a: &mut Asm, opts: &Options, key: u8) {
    let slot = |slot: usize| mem(RBP, (slot * 8 * opts.lanes) as i32);
    a.load(32, RCX, Rm::R(key));
    a.alu_imm(Alu::And, 32, Rm::R(RCX), ((TABLE_SIZE - 1) << opts.shift) as i32);
    if opts.shift == 0 { a.lea(32, RCX, indexed(RCX, RCX, 1, 0)); }
    let scale = if opts.shift == 2 { 4 } else { 8 };
    a.load(64, RDX, slot(TABLE));
    a.alu(Alu::Cmp, 64, key, indexed(RDX, RCX, scale, 0));
    let miss = a.label();
    a.jump_if(Cond::NotEqual, miss);
    a.jump_rm(indexed(RDX, RCX, scale, 8));
    a.bind(miss);
    a.constant(RAX, Reason::Miss as u64);
    a.jump_at(opts.thunks.exit);
}

// Key of a block in the lookup table, and the position of its entry
pub fn table_key(opts: &Options, pc: u64, mode: u64) -> (u64, usize) {
    let mode = if opts.has_modes { mode } else { 0 };
    (pc.wrapping_add(mode << 48), (pc >> opts.shift) as usize & (TABLE_SIZE - 1))
}

// Generate all thunks and fill in `opts.thunks`
pub fn write_thunks(opts: &mut Options, origin: usize) -> Vec<u8> {
    let mut t = Thunks::default();
    let mut w = Writer { a: Asm::new(origin), opts };
    w.a.align(16);
    t.writable = w.a.here();
    w.a.imm64(0x0606_0606_0606_0606);
    t.fresh = w.a.here();
    w.a.imm64(0x0A0A_0A0A_0A0A_0A0A);

    let start = |w: &mut Writer| {
        w.a.align(16);
        w.a.here()
    };
    const KEPT: [u8; 6] = [RBX, RBP, R12, R13, R14, R15];
    t.enter = start(&mut w);
    for g in KEPT { w.a.push(g); }
    w.a.alu_imm(Alu::Sub, 64, Rm::R(RSP), FRAME);
    w.a.mov(RBP, RSI);
    w.a.mov(R12, RDX);
    w.a.mov(R13, RCX);
    w.a.mov(R15, R8);
    w.a.constant(R14, 0x0404_0404_0404_0404);
    w.a.ldmxcsr(w.slot(MXCSR));
    if w.opts.trace != 0 { w.a.load(64, LOG_AT, w.slot(TRACE_AT)); }
    w.a.jump_rm(Rm::R(RDI));

    t.exit = start(&mut w);
    if w.opts.trace != 0 { w.a.store(64, w.slot(TRACE_AT), LOG_AT); }
    w.a.store(64, w.slot(BUDGET), R15);
    w.a.stmxcsr(w.slot(MXCSR));
    w.a.ldmxcsr(w.slot(HOST_MXCSR));
    w.a.alu_imm(Alu::Add, 64, Rm::R(RSP), FRAME);
    for g in KEPT.into_iter().rev() { w.a.pop(g); }
    w.a.ret();

    for (i, width) in [8, 16, 32, 64].into_iter().enumerate() {
        t.load[i] = start(&mut w);
        w.load(width);
        t.store[i] = start(&mut w);
        w.store(width, &t);
    }
    t.forget = start(&mut w);
    w.forget(&t);

    // A helper may record comparisons, which may also sort the log and empty it
    t.helper = start(&mut w);
    if w.opts.trace != 0 { w.a.store(64, w.slot(TRACE_AT), LOG_AT); }
    w.save();
    w.a.stmxcsr(w.slot(MXCSR));
    w.a.ldmxcsr(w.slot(HOST_MXCSR));
    w.a.load(64, RDI, w.slot(EMU));
    w.a.mov(RSI, RAX);
    w.call(run_helper as *const () as usize);
    w.restore();
    if w.opts.trace != 0 { w.a.load(64, LOG_AT, w.slot(TRACE_AT)); }
    w.a.ldmxcsr(w.slot(MXCSR));
    w.a.ret();

    t.call = start(&mut w);
    w.function(3, false, None);
    t.eval = start(&mut w);
    w.function(3, true, Some(evaluate as *const () as usize));
    t.fix_nan = start(&mut w);
    w.function(4, true, Some(fp::fix_nan as *const () as usize));
    t.fix_int = start(&mut w);
    w.function(1, true, Some(fp::fix_int as *const () as usize));

    t.dispatch = start(&mut w);
    w.a.load(64, RAX, w.slot(PC));
    if w.opts.has_modes {
        w.a.load(64, RCX, w.slot(MODE));
        w.a.shift_imm(Shift::Shl, 64, Rm::R(RCX), 48);
        w.a.alu(Alu::Add, 64, RAX, Rm::R(RCX));
    }
    let code = w.a.finish();
    opts.thunks = t;
    let mut rest = Asm::new(origin + code.len());
    emit_dispatch(&mut rest, opts, RAX);
    [code, rest.finish()].concat()
}

// Fill in the host slots of a lane. They change only when the emulator moves.
#[inline]
pub fn prepare_slots(emu: &mut Emulator) {
    let emulator = emu as *mut Emulator as u64;
    if emu.regs.get(EMU) == emulator { return; }
    let bank = emu.regs.bank().clone();
    for (slot, val) in [
        (EMU, emulator), (COUNTS, bank.counts(emu.memory.lane) as u64), (HOST_MXCSR, MXCSR_DEFAULT), (LIMIT, emu.memory.len() as u64 - 8),
    ] {
        emu.regs.set(slot, val);
    }
    if bank.lanes > 1 {
        emu.regs.set(ROW_COUNTS, bank.counts(0) as u64);
        emu.regs.set(GROUP_TOUCHED, bank.touched() as u64);
    }
    const { assert!(MAP_SIZE <= 1 << 16) };
}
