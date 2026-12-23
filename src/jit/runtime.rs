// What generated code shares: its options, the host slots behind the guest's
// registers, and the thunks that every block calls for its rare cases.

use crate::arch::Arch;
use crate::coverage::{Mode, MAP_SIZE};
use crate::emu::Emulator;
use crate::heap::CALL_HELPERS;
use crate::il::carried::Carried;
use crate::il::{self, fp, Block, Code, Helper, Op};
use crate::jit::asm::*;
use crate::jit::serve::ServePlan;
use crate::mmu::{Undefined, UninitMode, VirtAddr};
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
// The last block that started while registers held undefined bits, or zero
pub const RUN_BLOCK: usize = MXCSR + 6;
// Budget register R15 while that block runs, which already lacks all of its
// instructions. R15 only falls from block to block, so the two slots together
// name one run of a block.
pub const RUN_BUDGET: usize = MXCSR + 7;
// Stack pointer of the meeting point where a lane of a group stops
pub const WAIT_SP: usize = MXCSR + 8;
pub const BUDGET: usize = MXCSR + 9;
pub const HOST_MXCSR: usize = MXCSR + 10;
// Last address where every access stays inside of memory
pub const LIMIT: usize = MXCSR + 11;
// TAINTED_LOW and TAINTED_HIGH while slots below 64 and from 64 on hold
// undefined bits. Each block then checks inline whether it may run.
pub const TAINTED: usize = MXCSR + 12;
pub const TAINTED_LOW: u64 = 1;
pub const TAINTED_HIGH: u64 = 2;
// The slots that hold undefined bits once the current block is through, low and
// high half (occupies LIVE and LIVE + 1)
pub const LIVE: usize = MXCSR + 13;
// Program counter of the meeting point
pub const WAIT_PC: usize = MXCSR + 15;
// Operands for thunks
pub const ARGS: usize = MXCSR + 16;
// Base of the interleaved edge counter rows and the group's shared edge list
pub const ROW_COUNTS: usize = MXCSR + 20;
pub const GROUP_TOUCHED: usize = MXCSR + 21;
// The same as TAINTED for all lanes of a group together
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
// LIVE as it was when block RUN_BLOCK started (occupies two slots). The high half
// is only up to date if the block needs it, see `checks_high`.
pub const SAVED: usize = MXCSR + 31;
// Loads of block RUN_BLOCK that brought undefined bits into a slot, one bit for each
// `Carried::name` (occupies two slots). The block may write the slot again, and an exit
// in between needs to know.
pub const CARRIED: usize = MXCSR + 33;
// The `Differ` of a group, or zero without register coverage
pub const DIFFER: usize = MXCSR + 35;

// Distance of the edge counters from the slots, without lanes
pub const COUNTS_OFFSET: i32 = ((SLOTS + HOST_SLOTS) * 8) as i32;
// Distance of the interleaved edge counter rows from lane 0's slots (L = 4)
pub const ROW_COUNTS_OFFSET: i32 = COUNTS_OFFSET * 4;
// Distance of the list of visited edges of a single lane
pub const TOUCHED_OFFSET: i32 = COUNTS_OFFSET + MAP_SIZE as i32;

// Spilled values that a block may have at the same time
pub const SPILLS: usize = 240;
const FRAME: i32 = SPILLS as i32 * 8 + 8;

// Bytes below the stack pointer that a call of an x86-64 guest makes uninitialized
pub const RED_ZONE: i64 = 128;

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
    pub arch: Arch,
    // Whether the guest uses the calling convention of Windows
    pub windows: bool,
    pub lanes: usize,
    // Slot of the stack pointer
    pub sp: usize,
    // Distance from the slots of a lane to where RBP points in the scalar code of a
    // group. Slots around that place need short displacements only.
    pub bias: i32,
    // Whether this processor takes hundreds of cycles for PDEP
    pub slow_pdep: bool,
    // Size of guest memory, or of its flat window
    pub size: usize,
    // Shape of the lookup table for scattered memory, whose `entries` are 0 without
    // one, and the size of the storage that it leads to (see `Mmu::scattered`)
    pub entries: usize,
    pub fold: u8,
    pub span: usize,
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
    // How to serve the functions that `Stop::Call` names, for vector code only
    pub calls: Box<[ServePlan]>,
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
    // The same for RED_ZONE bytes from RAX on
    pub forget_red: usize,
    // Helper in RAX, remaining instructions in RDX. Returns a status in RAX.
    pub helper: usize,
    // Number of an allocation function in RAX, remaining instructions in RDX.
    // Returns a status in RAX and keeps only RBX, RBP and R12 to R15, as the call
    // ends its block.
    pub serve: usize,
    // Operands in the slots from ARGS on. RAX holds a function, an `Op` or a rule.
    pub call: usize,
    pub eval: usize,
    pub fix_nan: usize,
    pub fix_int: usize,
    // Continue at the program counter in its slot
    pub dispatch: usize,
    // Constants: permissions of ordinary data, and of data without a store (four
    // words of them)
    pub writable: usize,
    pub fresh: usize,
    // Four words with the permission bits that tell whether a new stack frame may
    // cover a byte, and four words with the value that these bits must have
    pub telling: usize,
    // The bits that an address keeps in the memory of a group, where each of its
    // words takes the place of one row
    pub rows: usize,
}

impl Options {
    // Whether the code follows undefined bits that a load brings (see `Carried`)
    pub fn carries(&self) -> bool { self.watch_taint && self.trace == 0 }

    pub fn new(emu: &Emulator) -> Self {
        Self {
            arch: emu.arch,
            windows: emu.windows(),
            lanes: emu.regs.bank().lanes,
            sp: emu.arch.abi().stack_pointer,
            bias: slot_bias(emu.arch, emu.regs.bank().lanes),
            slow_pdep: slow_pdep(),
            size: emu.memory.len(),
            entries: emu.memory.table().entries,
            fold: emu.memory.table().fold as u8,
            span: emu.memory.span(),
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
            calls: Box::default(),
        }
    }

    // Where scalar code finds a slot of its lane
    pub fn slot(&self, slot: usize) -> Rm { mem(RBP, (slot * 8 * self.lanes) as i32 - self.bias) }
}

// AMD processors before Zen 3 run PDEP as a loop over the bits of its mask
fn slow_pdep() -> bool {
    use std::arch::x86_64::__cpuid;
    let (maker, version) = (__cpuid(0), __cpuid(1).eax);
    let maker = [maker.ebx, maker.edx, maker.ecx].map(u32::to_le_bytes);
    let family = (version >> 8 & 0xF) + (version >> 20 & 0xFF);
    matches!(maker.as_flattened(), b"AuthenticAMD" | b"HygonGenuine") && family < 0x19
}

// Displacements of one byte reach only 8 slots of a lane in a group, because they
// lie one row apart. The bias puts the most common registers there.
fn slot_bias(arch: Arch, lanes: usize) -> i32 {
    if lanes == 1 { return 0; }
    let first = match arch {
        // s0, s1 and a0 to a5
        Arch::Riscv64 | Arch::Riscv32 => 8,
        // v0, v1, a0 to a3 and two more
        Arch::Mips { .. } => 2,
        _ => 0,
    };
    first * lanes as i32 * 8 + 128
}

// Bring the place of a guest address in the storage into another register, through
// the lookup table. Jumps to `slow` if the table does not know the address. An
// access may still run past its piece, where no permission lets it pass.
pub fn emit_lookup(a: &mut Asm, opts: &Options, addr: u8, into: u8, slow: Label) {
    emit_distance(a, opts, addr, into);
    a.alu(Alu::Add, 64, into, Rm::R(addr));
    a.alu_imm(Alu::Cmp, 64, Rm::R(into), (opts.span - 8) as i32);
    a.jump_if(Cond::Above, slow);
}

// The distance alone, without a check
pub fn emit_distance(a: &mut Asm, opts: &Options, addr: u8, into: u8) {
    const PIECE: u8 = crate::mmu::FAR_PIECE.trailing_zeros() as u8;
    let (lanes, table) = (opts.lanes, (opts.entries * opts.lanes * 8) as i32);
    a.mov(into, addr);
    if opts.fold > 0 {
        a.shift_imm(Shift::Shr, 64, Rm::R(into), opts.fold);
        a.alu(Alu::Xor, 64, into, Rm::R(addr));
    }
    // The tables of the lanes interleave like their memory, and so does R12
    a.shift_imm(Shift::Shr, 64, Rm::R(into), PIECE - lanes.ilog2() as u8);
    a.alu_imm(Alu::And, 32, Rm::R(into), ((opts.entries - 1) * lanes) as i32);
    a.load(64, into, indexed(R12, into, 8, -table));
}

// ---- Functions that the thunks call ----

// Whether a block has to look at the undefined bits of the slots from 64 on, which
// are the vector registers. Most of them stay behind when a string function
// returns, and code for integers has no reason to care.
pub fn checks_high(block: &Block) -> bool {
    (block.reads | block.writes) >> 64 != 0 || !block.helpers.is_empty()
        || block.ops.last().is_some_and(|op| op.code == Code::Exit)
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

#[cfg(test)]
thread_local! {
    // Calls of `Emulator::carry`
    pub static CARRIES: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

impl Emulator {
    // The registers with undefined bits, as generated code notes them
    pub fn live_slots(&self) -> u128 { if self.regs.get(TAINTED) == 0 { 0 } else { self.slot_set(LIVE) } }

    // The result of a call that generated code served is a defined value
    pub fn define_result(&mut self, live: u128) {
        let result = 1 << self.arch.abi().result;
        if live & result != 0 { self.regs.set(LIVE, (live & !result) as u64); }
    }

    // Two slots that hold one bit for each slot
    fn slot_set(&self, at: usize) -> u128 { (self.regs.get(at + 1) as u128) << 64 | self.regs.get(at) as u128 }

    fn store_slot_set(&mut self, at: usize, slots: u128) {
        self.regs.set(at, slots as u64);
        self.regs.set(at + 1, (slots >> 64) as u64);
    }

    // Each block of generated code clears the slots that it defines in LIVE when it
    // starts, and names itself in RUN_BLOCK. A branch that leaves it early brings
    // back the ones behind the branch. Bring the taint and the tainted run up to
    // date. `instret` tells how far the code came.
    pub fn sync_taint(&mut self) {
        let mut live = self.slot_set(LIVE);
        let at = self.regs.get(RUN_BLOCK) as usize;
        if at != 0 {
            // SAFETY: the engine holds the block while its code may run
            let block = unsafe { &*(at as *const Block) };
            let start = self.budget_end.wrapping_sub(self.regs.get(RUN_BUDGET)).wrapping_sub(block.insns as u64);
            if self.instret.wrapping_sub(start) < block.insns as u64 {
                // The block is under way, so LIVE is ahead of it
                let stale = if checks_high(block) { 0 } else { !0 << 64 };
                live = live & stale | self.slot_set(SAVED) & !stale;
                if !matches!(self.tainted_run, Some(run) if run.block == at && run.start == start) {
                    self.tainted_run = Some(TaintedRun { block: at, next: 0, start });
                }
            } else {
                self.tainted_run = None;
            }
        }
        self.taint.keep_only(live);
    }

    // Generated code returned, and `instret` tells how far it came. `watched`
    // tells whether it keeps track of undefined bits.
    #[inline]
    pub fn leave_code(&mut self, watched: bool) {
        if !self.taint.any() {
            self.tainted_run = None;
            return;
        }
        if watched {
            // An exit that brought LIVE up to date ended the run of its block
            if self.regs.get(RUN_BLOCK) == 0 { self.tainted_run = None; }
            self.sync_taint();
        }
        self.finish_tainted(self.instret);
    }

    // Show the taint to generated code, which goes on behind operation `next` of
    // the tainted run if there is one
    pub fn publish_taint(&mut self) {
        self.show_taint(self.tainted_run.map_or(0, |run| {
            // SAFETY: the engine holds the block while its code runs
            let block = unsafe { &*(run.block as *const Block) };
            il::writes(&block.ops[run.next..])
        }));
    }

    // The same if the block is still about to write the slots `later`
    fn show_taint(&mut self, later: u128) {
        let live = self.taint.live().0;
        self.store_slot_set(SAVED, live);
        self.store_slot_set(LIVE, live & !later);
        // An exit in front of the later writes brings their slots back, so this counts
        // them too. The next block finds out whether anything is left.
        self.regs.set(TAINTED, tainted_halves(live));
    }

    // This load of a block brought undefined bits into its slot, and the generated code
    // goes on. Every lane of a group takes part, even if its own value is defined,
    // because the lanes share the record of the block.
    fn carry(&mut self, block: &Block, load: &Carried, remaining: u64, undefined: Undefined) {
        #[cfg(test)]
        CARRIES.with(|count| count.set(count.get() + 1));
        let at = block as *const Block as usize;
        let start = self.budget_end.wrapping_sub(remaining).wrapping_sub(block.insns as u64);
        let (mut live, mut carried, mut run) = (self.slot_set(LIVE), 0, None);
        // The block notes itself only if it finds undefined bits when it starts
        if (self.regs.get(RUN_BLOCK) as usize, self.regs.get(RUN_BUDGET)) == (at, remaining) {
            let stale = if checks_high(block) { 0 } else { !0 << 64 };
            live = live & stale | self.slot_set(SAVED) & !stale;
            carried = self.slot_set(CARRIED);
            run = self.tainted_run.filter(|run| (run.block, run.start) == (at, start));
        }
        let set = load.set as usize;
        // Without an earlier load or helper, everything up to here counts as undefined
        self.taint.keep_only(live & !run.map_or(load.before, |run| il::writes(&block.ops[run.next..set])));
        self.taint.set(load.slot as usize, undefined.bits as u64, undefined.origin);
        self.tainted_run = Some(TaintedRun { block: at, next: set + 1, start });
        self.regs.set(RUN_BLOCK, at as u64);
        self.regs.set(RUN_BUDGET, remaining);
        self.store_slot_set(CARRIED, if undefined.bits != 0 { carried | 1 << load.name } else { carried });
        self.show_taint(load.after);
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
        let Some(index) = block.helpers.iter().position(|h| std::ptr::eq(h, helper)) else {
            // A block that serves a function writes nothing before. Any other one ended
            // early, and the block of this helper had no undefined bits to note.
            if block.ops.last().is_some_and(|op| op.code != Code::Exit) {
                self.tainted_run = None;
                self.regs.set(RUN_BLOCK, 0);
                self.taint.keep_only(self.slot_set(LIVE));
            }
            return;
        };
        let Some(at) = block.ops[run.next..].iter().position(|op| op.code == Code::Helper && op.imm == index as u64) else { return };
        let (from, to) = (run.next, run.next + at);
        run.next = to + 1;
        for op in &block.ops[from..to] {
            if op.code == Code::Set { self.taint.set(op.imm as usize, 0, 0); }
        }
    }
}

// Slots that a block is about to write when it leaves early, so that LIVE lacks them
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Unwritten {
    // The block has not written them yet, and SAVED knows whether they are undefined
    slots: u128,
    // Others hold the value of a load, and CARRIED knows
    carried: bool,
    // The operation that leaves
    at: u32,
}

impl Unwritten {
    // For an exit at operation `at`
    pub fn at(block: &Block, at: usize, opts: &Options) -> Self {
        if !opts.watch_taint { return Self::default(); }
        let (before, after) = block.ops.split_at(at);
        let at = at as u32;
        Self { slots: il::writes(after) & !il::writes(before), carried: opts.carries() && block.carried_over(at, opts.sp).next().is_some(), at }
    }

    pub fn any(&self) -> bool { self.slots != 0 || self.carried }

    // Where to look them up
    pub fn sources(self, block: &Block, sp: usize) -> impl Iterator<Item = Source> + '_ {
        let half = |half: usize| Source { half, slots: (self.slots >> (64 * half)) as u64, from: SAVED + half, turn: 0 };
        let loads = block.carried_over(self.at, sp).filter(move |_| self.carried).map(|load| {
            let (slot, name) = (load.slot as usize, load.name as usize);
            Source { half: slot / 64, slots: 1 << (slot % 64), from: CARRIED + name / 64, turn: (name.wrapping_sub(slot) % 64) as u8 }
        });
        [half(0), half(1)].into_iter().filter(|source| source.slots != 0).chain(loads)
    }
}

// Bits that an exit brings back into one half of LIVE: those of `slots` in another host
// slot, once that turned to the right
#[derive(Clone, Copy, Debug)]
pub struct Source {
    pub half: usize,
    pub slots: u64,
    pub from: usize,
    pub turn: u8,
}

impl Source {
    pub fn flag(&self) -> u64 { [TAINTED_LOW, TAINTED_HIGH][self.half] }
}

// The value of TAINTED for a set of slots
pub fn tainted_halves(live: u128) -> u64 {
    (live as u64 != 0) as u64 * TAINTED_LOW | (live >> 64 != 0) as u64 * TAINTED_HIGH
}

#[repr(C)]
pub struct Pair {
    pub first: u64,
    pub second: u64,
}

// Marks a load that may take bytes of the input from a device
const MAY_TAKE: u64 = 1 << 32;
// The bits from here on hold the position in `Block::carried` plus one, or zero
const CARRY: u32 = 33;

// What the slow path of the load at `at` needs to know: the size of the access that
// it belongs to (`Op::imm`), and MAY_TAKE. If a later part of the instruction fails,
// the interpreter repeats all of it, and a repeated load would take further bytes.
// Such loads therefore leave the input to the interpreter.
fn load_kind(ops: &[Op], at: usize) -> u64 {
    let repeats = ops[at + 1..].iter().take_while(|op| op.code != Code::Insn).any(|op| op.code.may_exit() || op.code == Code::Require);
    ops[at].imm | if repeats { 0 } else { MAY_TAKE }
}

// The kind of a load for code that may go on with undefined bits, as `Carried` explains.
// It passes its block to the slow path, too.
pub fn carrying_kind(block: &Block, at: usize, opts: &Options) -> u64 {
    let carried = if opts.carries() { block.carried(opts.sp).iter().position(|load| load.load == at as u32) } else { None };
    load_kind(&block.ops, at) | carried.map_or(0, |n| (n as u64 + 1) << CARRY)
}

pub fn carries(kind: u64) -> bool { kind >> CARRY != 0 }

// The block of a load that `carrying_kind` describes, and the budget behind it
#[derive(Clone, Copy)]
pub(crate) struct Spot {
    pub block: *const Block,
    pub remaining: u64,
}

impl Spot {
    // SAFETY: the emulator runs a load of this kind in the block
    pub unsafe fn carry(self, emu: &mut Emulator, kind: u64, undefined: Undefined) {
        let block = unsafe { &*self.block };
        emu.carry(block, &block.carried(emu.arch.abi().stack_pointer)[(kind >> CARRY) as usize - 1], self.remaining, undefined);
    }
}

// What a load without the checks of generated code found
pub(crate) struct Loaded {
    pub val: u64,
    // Bytes of the input that it takes if the caller goes through with it
    pub taken: usize,
    pub undefined: Undefined,
}

pub(crate) fn load_slowly(emu: &Emulator, addr: u64, size: u64, kind: u64) -> Option<Loaded> {
    let (at, size, wide) = (VirtAddr(addr as usize), size as usize, kind as u32);
    let defined = |val, taken| Loaded { val, taken, undefined: Undefined::default() };
    let cause = match emu.memory.read_sized(at, size) {
        Ok(val) => return Some(defined(val, 0)),
        Err(cause) => cause,
    };
    match emu.memory.read_undefined(at, size, wide as usize, cause) {
        Ok((val, undefined)) => (undefined.bits == 0 || carries(kind)).then_some(Loaded { val: val as u64, taken: 0, undefined }),
        Err(_) => {
            let (val, taken) = emu.device_answer(addr, size)?.ok()?;
            (taken == 0 || kind & MAY_TAKE != 0).then_some(defined(val, taken))
        }
    }
}

// SAFETY (for all of them): `emu` is the emulator that runs the code, and
// Engine::run touches it through the same pointer only.
extern "C" fn slow_load(emu: *mut Emulator, addr: u64, size: u64, kind: u64, block: *const Block, remaining: u64) -> Pair {
    let _scope = profile::scope(Activity::SlowLoad);
    let emu = unsafe { &mut *emu };
    let Some(Loaded { val, taken, undefined }) = load_slowly(emu, addr, size, kind) else { return Pair { first: 0, second: 0 } };
    emu.control.taken += taken;
    if undefined.bits != 0 { unsafe { Spot { block, remaining }.carry(emu, kind, undefined); } }
    Pair { first: val, second: 1 }
}

extern "C" fn slow_store(emu: *mut Emulator, addr: u64, val: u64, size: u64) -> u64 {
    let _scope = profile::scope(Activity::SlowStore);
    let emu = unsafe { &mut *emu };
    (emu.memory.try_store(addr, val, size as usize) || emu.writes_device(addr)) as u64
}

extern "C" fn slow_forget(emu: *mut Emulator, start: u64, end: u64) {
    let _scope = profile::scope(Activity::Forget);
    unsafe { (*emu).memory.forget(start as usize, end as usize); }
}

extern "C" fn slow_forget_storage(emu: *mut Emulator, start: u64, end: u64) {
    let _scope = profile::scope(Activity::Forget);
    unsafe { (*emu).memory.forget_places(start as usize..end as usize); }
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
        if emu.taint.live() != before { emu.publish_taint(); }
        if result.is_ok() && emu.taint.added_since(before) { return 2; }
        result
    } else {
        let helper = unsafe { &*helper };
        let result = (helper.run)(emu, helper.args);
        if result.is_ok() && emu.taint.any() {
            // Whatever block noted itself knows nothing about these bits
            emu.regs.set(RUN_BLOCK, 0);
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

// Serve the function with number `call`, which ends its block. Returns the same as
// `run_helper`.
pub(crate) extern "C" fn run_call(emu: *mut Emulator, call: u64, remaining: u64) -> u64 {
    {
        let emu = unsafe { &mut *emu };
        let mode = emu.regs.get(MODE);
        let live = emu.live_slots();
        if emu.quick_call(call, live) {
            emu.define_result(live);
            return if emu.regs.get(MODE) == mode { 0 } else { 2 };
        }
    }
    run_helper(emu, &CALL_HELPERS[call as usize], remaining)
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
    fn slot(&self, slot: usize) -> Rm { self.opts.slot(slot) }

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
        if self.opts.entries > 0 {
            emit_lookup(&mut self.a, self.opts, RAX, RCX, slow);
        } else {
            self.a.alu(Alu::Cmp, 64, RAX, self.slot(LIMIT));
            self.a.jump_if(Cond::Above, slow);
            self.a.mov(RCX, RAX);
        }
        self.a.load(32, RSI, Rm::R(RAX));
        self.a.alu_imm(Alu::And, 32, Rm::R(RSI), 7);
        if w > 8 {
            self.a.alu_imm(Alu::Cmp, 32, Rm::R(RSI), 8 - w as i32 / 8);
            self.a.jump_if(Cond::Above, slow);
        }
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
        // The block, if the load may bring undefined bits
        self.a.mov(R8, RCX);
        self.a.mov(R9, R15);
        self.a.mov(RCX, RDX);
        self.a.constant(RDX, w as u64 / 8);
        self.call(slow_load as *const () as usize);
        self.restore();
        self.a.alu_imm(Alu::Cmp, 64, Rm::R(RDX), 1);
        self.a.ret();
    }

    // Four words of permissions at `perms` become fresh, unless a new stack frame
    // must not cover them or a reset would miss the change. YMM14 holds the fresh
    // permissions.
    fn forget_row(&mut self, perms: Rm, thunks: &Thunks, slow: Label) {
        self.a.vload(true, 15, perms);
        self.a.vop(true, 0xDB, 15, 15, Rm::At(thunks.telling));
        self.a.vop(true, 0xEF, 15, 15, Rm::At(thunks.telling + 32));
        self.a.vptest(true, 15, Rm::R(15));
        self.a.jump_if(Cond::NotEqual, slow);
        self.a.vstore(true, perms, 14);
    }

    // The red zone below a new stack pointer in RAX, which each call of an x86-64
    // guest leaves behind
    fn forget_red(&mut self, thunks: &Thunks) {
        let slow = self.a.label();
        self.a.lea(64, RDX, mem(RAX, RED_ZONE as i32));
        let base = if self.opts.entries > 0 {
            emit_lookup(&mut self.a, self.opts, RAX, RCX, slow);
            RCX
        } else {
            self.a.alu(Alu::Cmp, 64, RDX, self.slot(LIMIT));
            self.a.jump_if(Cond::Above, slow);
            RAX
        };
        // No byte behind the end of a piece passes the test
        let row = |i: i32| indexed(R13, base, 1, i * 32);
        // Bits that some byte has, and bits that all bytes have
        self.a.vload(true, 14, row(0));
        self.a.vop(true, 0xDB, 15, 14, row(1));
        self.a.vop(true, 0xEB, 14, 14, row(1));
        for i in 2..RED_ZONE as i32 / 32 {
            self.a.vop(true, 0xDB, 15, 15, row(i));
            self.a.vop(true, 0xEB, 14, 14, row(i));
        }
        self.a.vop(true, 0xDB, 14, 14, Rm::At(thunks.telling));
        self.a.vop(true, 0xEF, 14, 14, Rm::At(thunks.telling + 32));
        self.a.vptest(true, 14, Rm::R(14));
        self.a.jump_if(Cond::NotEqual, slow);
        // The carry tells whether every byte has the write bit
        self.a.vptest(true, 15, Rm::At(thunks.telling + 32));
        self.a.jump_if(Cond::AboveEqual, slow);
        self.a.vload(true, 14, Rm::At(thunks.fresh));
        for i in 0..RED_ZONE as i32 / 32 { self.a.vstore(true, row(i), 14); }
        self.a.vzeroupper();
        self.a.ret();
        self.a.bind(slow);
        self.a.jump_at(thunks.forget);
    }

    // The same for one word, or for half of it. This changes RSI and RDI.
    fn forget_word(&mut self, w: u8, perms: Rm, thunks: &Thunks, slow: Label) {
        self.a.load(w, RSI, perms);
        self.a.alu(Alu::And, w, RSI, Rm::At(thunks.telling));
        self.a.alu(Alu::Cmp, w, RSI, Rm::At(thunks.telling + 32));
        self.a.jump_if(Cond::NotEqual, slow);
        self.a.load(w, RDI, Rm::At(thunks.fresh));
        self.a.store(w, perms, RDI);
    }

    // The same for a lane of a group, whose words lie one row apart
    fn forget_red_of_lane(&mut self, thunks: &Thunks) {
        let (slow, lost) = (self.a.label(), self.a.label());
        self.a.lea(64, RDX, mem(RAX, RED_ZONE as i32));
        self.a.test_imm(8, Rm::R(RAX), 7);
        self.a.jump_if(Cond::NotEqual, lost);
        if self.opts.entries > 0 {
            emit_lookup(&mut self.a, self.opts, RAX, RCX, lost);
        } else {
            self.a.alu(Alu::Cmp, 64, RDX, self.slot(LIMIT));
            self.a.jump_if(Cond::Above, lost);
            self.a.mov(RCX, RAX);
        }
        self.a.push(RSI);
        self.forget_words(RCX, RED_ZONE as i32 / 8, thunks, slow);
        self.a.pop(RSI);
        self.a.ret();
        self.a.bind(slow);
        self.a.pop(RSI);
        self.a.lea(64, RDX, mem(RAX, RED_ZONE as i32));
        self.a.bind(lost);
        self.a.jump_at(thunks.forget);
    }

    // Make `count` words of a lane fresh, starting at the place in register `at`.
    // Jumps to `slow` before any change if a new stack frame must not cover all of
    // them, or a reset would miss the change. Uses RDX and RSI.
    fn forget_words(&mut self, at: u8, count: i32, thunks: &Thunks, slow: Label) {
        let lanes = self.opts.lanes as u8;
        let word = |i: i32| indexed(R13, at, lanes, i * 8 * lanes as i32);
        // Bits that all bytes have, and bits that some byte has
        self.a.load(64, RDX, word(0));
        self.a.mov(RSI, RDX);
        for i in 1..count {
            self.a.alu(Alu::And, 64, RDX, word(i));
            self.a.alu(Alu::Or, 64, RSI, word(i));
        }
        self.a.alu(Alu::And, 64, RSI, Rm::At(thunks.telling));
        self.a.alu(Alu::Cmp, 64, RSI, Rm::At(thunks.telling + 32));
        self.a.jump_if(Cond::NotEqual, slow);
        self.a.alu(Alu::And, 64, RDX, Rm::R(RSI));
        self.a.alu(Alu::Cmp, 64, RDX, Rm::R(RSI));
        self.a.jump_if(Cond::NotEqual, slow);
        self.a.load(64, RDX, Rm::At(thunks.fresh));
        for i in 0..count { self.a.store(64, word(i), RDX); }
    }

    // RAX and RDX hold the range. This returns from the thunk.
    fn forget_in_rust(&mut self, function: usize) {
        self.save();
        self.a.load(64, RDI, self.slot(EMU));
        self.a.mov(RSI, RAX);
        self.call(function);
        self.restore();
        self.a.ret();
    }

    fn forget(&mut self, thunks: &Thunks) {
        let (rust, slow, next, unusual, end) = (self.a.label(), self.a.label(), self.a.label(), self.a.label(), self.a.label());
        let scattered = self.opts.entries > 0;
        self.a.alu(Alu::Cmp, 64, RAX, Rm::R(RDX));
        let nothing = self.a.label();
        self.a.jump_if(Cond::AboveEqual, nothing);
        let lost = self.a.label();
        if scattered {
            // Go on with places in the storage, if both ends have the same distance
            // from theirs. The bytes between them then lie in one run of pieces, or
            // in a gap, which nobody may write.
            emit_lookup(&mut self.a, self.opts, RDX, RCX, lost);
            self.a.alu(Alu::Sub, 64, RCX, Rm::R(RDX));
            self.a.push(RSI);
            emit_distance(&mut self.a, self.opts, RAX, RSI);
            self.a.alu(Alu::Cmp, 64, RSI, Rm::R(RCX));
            self.a.pop(RSI);
            self.a.jump_if(Cond::NotEqual, lost);
            self.a.alu(Alu::Add, 64, RAX, Rm::R(RCX));
            self.a.alu(Alu::Add, 64, RDX, Rm::R(RCX));
        } else {
            self.a.alu(Alu::Cmp, 64, RDX, self.slot(LIMIT));
            self.a.jump_if(Cond::Above, rust);
        }
        if self.opts.lanes == 1 {
            // Four words at a time from the end. The last step may cover some of them
            // again. On the way, RDX leads behind the bytes that are left.
            let (small, wide, done) = (self.a.label(), self.a.label(), self.a.label());
            self.a.mov(RCX, RDX);
            self.a.alu(Alu::Sub, 64, RCX, Rm::R(RAX));
            self.a.alu_imm(Alu::Sub, 64, Rm::R(RCX), 32);
            self.a.jump_if(Cond::Below, small);
            self.a.vload(true, 14, Rm::At(thunks.fresh));
            self.a.bind(wide);
            self.forget_row(indexed(R13, RDX, 1, -32), thunks, rust);
            self.a.lea(64, RDX, mem(RDX, -32));
            self.a.alu_imm(Alu::Sub, 64, Rm::R(RCX), 32);
            self.a.jump_if(Cond::AboveEqual, wide);
            self.a.alu_imm(Alu::Cmp, 64, Rm::R(RCX), -32);
            self.a.jump_if(Cond::Equal, done);
            self.forget_row(indexed(R13, RAX, 1, 0), thunks, rust);
            self.a.bind(done);
            self.a.vzeroupper();
            self.a.ret();
            self.a.bind(small);
        }
        self.a.push(RSI);
        self.a.push(RDI);
        self.a.mov(RCX, RAX);
        self.a.alu(Alu::Or, 64, RCX, Rm::R(RDX));
        self.a.test_imm(8, Rm::R(RCX), 3);
        self.a.jump_if(Cond::NotEqual, slow);
        // From the end to the start. RDX leads behind the bytes that are left. Programs
        // with 32 bits move their stack pointer by half a word as well.
        let lanes = self.opts.lanes as i32;
        let word = |i: i32| indexed(R13, RCX, lanes as u8, i * 8 * lanes);
        let (even, words, last) = (self.a.label(), self.a.label(), self.a.label());
        self.a.test_imm(8, Rm::R(RDX), 4);
        self.a.jump_if(Cond::Equal, even);
        self.a.lea(64, RCX, mem(RDX, -4));
        self.forget_word(32, word(0), thunks, slow);
        self.a.mov(RDX, RCX);
        self.a.alu(Alu::Cmp, 64, RDX, Rm::R(RAX));
        self.a.jump_if(Cond::Equal, end);
        self.a.bind(even);
        if lanes > 1 {
            // A frame mixes words that are fresh with words that hold something, and a
            // branch for each would miss often. Four at a time need a single test, of
            // the bits that all of them have and those that one of them has.
            let four = self.a.label();
            self.a.lea(64, RCX, mem(RDX, -32));
            self.a.alu(Alu::Cmp, 64, RCX, Rm::R(RAX));
            self.a.jump_if(Cond::Less, words);
            self.a.bind(four);
            self.a.load(64, RSI, word(0));
            self.a.mov(RDI, RSI);
            for i in 1..4 {
                self.a.alu(Alu::And, 64, RSI, word(i));
                self.a.alu(Alu::Or, 64, RDI, word(i));
            }
            self.a.alu(Alu::And, 64, RDI, Rm::At(thunks.telling));
            self.a.alu(Alu::Cmp, 64, RDI, Rm::At(thunks.telling + 32));
            self.a.jump_if(Cond::NotEqual, words);
            self.a.alu_imm(Alu::Xor, 64, Rm::R(RSI), -1);
            self.a.test(64, Rm::At(thunks.telling + 32), RSI);
            self.a.jump_if(Cond::NotEqual, words);
            self.a.load(64, RDI, Rm::At(thunks.fresh));
            for i in 0..4 { self.a.store(64, word(i), RDI); }
            self.a.mov(RDX, RCX);
            self.a.alu_imm(Alu::Sub, 64, Rm::R(RCX), 32);
            self.a.alu(Alu::Cmp, 64, RCX, Rm::R(RAX));
            self.a.jump_if(Cond::GreaterEqual, four);
        }
        self.a.bind(words);
        self.a.lea(64, RCX, mem(RDX, -8));
        self.a.alu(Alu::Cmp, 64, RCX, Rm::R(RAX));
        self.a.jump_if(Cond::Less, last);
        self.a.bind(next);
        self.forget_word(64, word(0), thunks, unusual);
        self.a.alu_imm(Alu::Sub, 64, Rm::R(RCX), 8);
        self.a.alu(Alu::Cmp, 64, RCX, Rm::R(RAX));
        self.a.jump_if(Cond::GreaterEqual, next);
        self.a.bind(last);
        self.a.lea(64, RDX, mem(RCX, 8));
        self.a.alu(Alu::Cmp, 64, RDX, Rm::R(RAX));
        self.a.jump_if(Cond::Equal, end);
        // The upper half of the word that holds the start
        self.forget_word(32, indexed(R13, RCX, lanes as u8, 4), thunks, unusual);
        self.a.jump(end);
        // Rust continues with the rest
        self.a.bind(unusual);
        self.a.lea(64, RDX, mem(RCX, 8));
        self.a.bind(slow);
        self.a.pop(RDI);
        self.a.pop(RSI);
        self.a.bind(rust);
        if self.opts.lanes == 1 { self.a.vzeroupper(); }
        if scattered { self.forget_in_rust(slow_forget_storage as *const () as usize); }
        self.a.bind(lost);
        self.forget_in_rust(slow_forget as *const () as usize);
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
    a.load(32, RCX, Rm::R(key));
    a.alu_imm(Alu::And, 32, Rm::R(RCX), ((TABLE_SIZE - 1) << opts.shift) as i32);
    if opts.shift == 0 { a.lea(32, RCX, indexed(RCX, RCX, 1, 0)); }
    let scale = if opts.shift == 2 { 4 } else { 8 };
    a.load(64, RDX, opts.slot(TABLE));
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
    for _ in 0..4 { w.a.imm64(0x0A0A_0A0A_0A0A_0A0A); }
    // Neither executable, nor beyond an allocation, nor clean
    t.telling = w.a.here();
    for _ in 0..4 { w.a.imm64(0xB3B3_B3B3_B3B3_B3B3); }
    for _ in 0..4 { w.a.imm64(0x0202_0202_0202_0202); }
    if w.opts.lanes > 1 {
        t.rows = w.a.here();
        w.a.imm64(!(8 * w.opts.lanes as u64 - 8));
    }

    let start = |w: &mut Writer| {
        w.a.align(16);
        w.a.here()
    };
    const KEPT: [u8; 6] = [RBX, RBP, R12, R13, R14, R15];
    t.enter = start(&mut w);
    for g in KEPT { w.a.push(g); }
    w.a.alu_imm(Alu::Sub, 64, Rm::R(RSP), FRAME);
    w.a.lea(64, RBP, mem(RSI, w.opts.bias));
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
    t.forget_red = start(&mut w);
    if w.opts.lanes == 1 { w.forget_red(&t) } else { w.forget_red_of_lane(&t) }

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

    // Allocation functions compute nothing with floating-point numbers, so MXCSR
    // may stay as it is
    t.serve = start(&mut w);
    if w.opts.trace != 0 { w.a.store(64, w.slot(TRACE_AT), LOG_AT); }
    w.a.push(RAX);
    w.a.load(64, RDI, w.slot(EMU));
    w.a.mov(RSI, RAX);
    w.call(run_call as *const () as usize);
    w.a.lea(64, RSP, mem(RSP, 8));
    if w.opts.trace != 0 { w.a.load(64, LOG_AT, w.slot(TRACE_AT)); }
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
