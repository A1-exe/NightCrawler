// AVX2 code generator and engine for groups of four lanes.
//
// Vector code runs only while all four lanes agree on the program counter, the
// stack pointer, MODE, memory.code_version and the settings for floating-point
// numbers. Every guest value occupies a 256-bit YMM register (four 64-bit lanes). When the lanes diverge or hit an
// unhandled case, generated code writes back any owed register state and
// returns to the group scheduler.
//
// Register use:
//   rbp  slot base of lane 0 (stride 32)   r15  instructions until next event
//   r12  guest memory of lane 0            rbx  uniform stack pointer at entry
//   r13  permissions of lane 0             rax, rcx, rdx  scratch
//   ymm0..ymm12  allocated values          ymm13, ymm14   temporaries
//   ymm15        always zero
//
// Floating point: all lanes share the host's MXCSR, which cannot tell which lane
// raised a flag. So the code runs with the flags that every lane has already, and
// writes the operands of its operations to a log. As soon as somebody may look at
// the flags, or the log is full, one look at MXCSR shows whether a new flag came
// up. Only then Rust repeats the logged operations for each lane.

use std::cell::Cell;
use std::sync::Arc;

use crate::coverage::{branch_index, Mode, EDGE_FACTOR, EDGE_SHIFT, HASHED};
use crate::emu::{Blocks, EmuExit, Emulator};
use crate::hash::FastMap;
use crate::il::opt::{address_key, Analysis, Plan, NEVER};
use crate::heap::{HeapCall, HEAP_HELPERS};
use crate::il::fp::{self, ALL_FLAGS, INT_HOST, INT_ROUND, NAN_HOST};
use crate::il::{self, Block, Code, Helper, Op, Stop, Val, KEEP_MODE, NO_OPERAND};
use crate::jit::asm::*;
use crate::jit::group::LANES;
use crate::jit::runtime::*;
use crate::jit::{Cache, Core, Enter, Entry, Found, MAX_BUDGET};
use crate::mmu::{UninitMode, WINDOW_32};
use crate::profile::{self, Activity, Amount};
use crate::state::{MODE, MXCSR, PC, SLOTS};

const NONE: u8 = 0xFF;
const Y_POOL: std::ops::Range<u8> = 0..13;
const Y_TEMP: u8 = 13;
const Y_TEMP2: u8 = 14;
const Y_ZERO: u8 = 15;

// 240 32-byte spill rows plus 8 bytes for 16-byte stack alignment
const VEC_FRAME: i32 = SPILLS as i32 * 32 + 8;

// Offsets of vector thunks and shared 32-byte constants inside the code area
#[derive(Clone, Copy, Default)]
pub struct VecThunks {
    pub enter: usize,
    pub exit: usize,
    pub dispatch: usize,
    pub load: [usize; 4],
    pub store: [usize; 4],
    pub load_each: [usize; 4],
    pub store_each: [usize; 4],
    pub forget: usize,
    pub forget_each: usize,
    pub helper: usize,
    pub heap: usize,
    pub eval: usize,
    pub call: usize,
    // The same for floating point, and the check of the flags
    pub eval_float: usize,
    pub call_float: usize,
    pub settle: usize,
    // Space for the pool of constants
    pub pool: usize,
    // 32-byte aligned constants
    pub readable: usize,
    pub writable: usize,
    pub fresh: usize,
    pub fresh_xor_writable: usize,
    pub minus_one: usize,
    // For 8, 16 and 32 bits, and for each offset in a word: a mask, followed by
    // the shuffle that moves the value to the start of its word or back.
    // Loads test permissions with their mask, stores select bytes with it.
    pub narrow_load: [usize; 3],
    pub narrow_store: [usize; 3],
}

// ---- Rust helpers called by vector thunks ----

extern "C" fn vec_slow_load(slots: *mut u64, addr: u64, size: u64, wide: u64) -> u64 {
    for lane in 0..LANES {
        let emu = unsafe { *slots.add(EMU * LANES + lane) as *mut Emulator };
        let Pair { first, second } = slow_load(emu, addr, size, wide);
        if second == 0 { return 0; }
        unsafe { *slots.add(ARGS * LANES + lane) = first; }
    }
    1
}

extern "C" fn vec_load_each(slots: *mut u64, size: u64, wide: u64) -> u64 {
    for lane in 0..LANES {
        let emu = unsafe { *slots.add(EMU * LANES + lane) as *mut Emulator };
        let addr = unsafe { *slots.add((ARGS + 1) * LANES + lane) };
        let Pair { first, second } = slow_load(emu, addr, size, wide);
        if second == 0 { return 0; }
        unsafe { *slots.add(ARGS * LANES + lane) = first; }
    }
    1
}

extern "C" fn vec_slow_store(slots: *mut u64, addr: u64, size: u64) -> u64 {
    let _scope = profile::scope(Activity::SlowStore);
    for lane in 0..LANES {
        let emu = unsafe { &*(*slots.add(EMU * LANES + lane) as *const Emulator) };
        if !emu.memory.can_store(addr, size as usize) { return 0; }
    }
    for lane in 0..LANES {
        let emu = unsafe { &mut *(*slots.add(EMU * LANES + lane) as *mut Emulator) };
        let val = unsafe { *slots.add(ARGS * LANES + lane) };
        let ok = emu.memory.try_store(addr, val, size as usize);
        debug_assert!(ok);
    }
    1
}

extern "C" fn vec_store_each(slots: *mut u64, size: u64) -> u64 {
    let _scope = profile::scope(Activity::SlowStore);
    for lane in 0..LANES {
        let emu = unsafe { &*(*slots.add(EMU * LANES + lane) as *const Emulator) };
        let addr = unsafe { *slots.add((ARGS + 1) * LANES + lane) };
        if !emu.memory.can_store(addr, size as usize) { return 0; }
    }
    for lane in 0..LANES {
        let emu = unsafe { &mut *(*slots.add(EMU * LANES + lane) as *mut Emulator) };
        let addr = unsafe { *slots.add((ARGS + 1) * LANES + lane) };
        let val = unsafe { *slots.add((ARGS + 2) * LANES + lane) };
        let ok = emu.memory.try_store(addr, val, size as usize);
        debug_assert!(ok);
    }
    1
}

extern "C" fn vec_slow_forget(slots: *mut u64, start: u64, end: u64) {
    let _scope = profile::scope(Activity::Forget);
    for lane in 0..LANES {
        let emu = unsafe { &mut *(*slots.add(EMU * LANES + lane) as *mut Emulator) };
        emu.memory.forget(start as usize, end as usize);
    }
}

extern "C" fn vec_forget_each(slots: *mut u64, imm: u64) {
    let _scope = profile::scope(Activity::Forget);
    let (head, tail) = (imm & 0xFFFF_FFFF, imm >> 32);
    for lane in 0..LANES {
        let emu = unsafe { &mut *(*slots.add(EMU * LANES + lane) as *mut Emulator) };
        let a = unsafe { *slots.add(ARGS * LANES + lane) };
        let b = unsafe { *slots.add((ARGS + 1) * LANES + lane) };
        let (start, end) = (a.wrapping_add(head), b.wrapping_sub(tail));
        if a < b && start < end { emu.memory.forget(start as usize, end as usize); }
    }
}

extern "C" fn vec_run_helper(slots: *mut u64, helper: *const Helper, remaining: u64) -> u64 {
    // SAFETY: the thunk left the guest's floating-point environment before this
    unsafe { settle_flags(slots); }
    let run_table = unsafe { *slots.add(RUN_TABLE * LANES) };
    let run_start = unsafe { *slots.add(RUN_START * LANES) };
    for lane in 1..LANES {
        unsafe {
            *slots.add(RUN_TABLE * LANES + lane) = run_table;
            *slots.add(RUN_START * LANES + lane) = run_start;
        }
    }
    let mut any_nonzero = 0u64;
    let mut any_tainted = false;
    for lane in 0..LANES {
        let emu = unsafe { *slots.add(EMU * LANES + lane) as *mut Emulator };
        let status = run_helper(emu, helper, remaining);
        unsafe { *slots.add(HELPER_STATUS * LANES + lane) = status; }
        any_nonzero |= status;
        any_tainted |= unsafe { (*emu).taint.any() };
    }
    unsafe {
        *slots.add(GROUP_TAINTED * LANES) = any_tainted as u64;
        if any_tainted {
            *slots.add(RUN_TABLE * LANES) = run_table;
            *slots.add(RUN_START * LANES) = run_start;
        } else {
            *slots.add(RUN_TABLE * LANES) = 0;
        }
    }
    // SAFETY: as above
    let same = unsafe { share_env(slots) };
    (any_nonzero != 0 || !same) as u64
}

// An allocation function
extern "C" fn vec_heap(slots: *mut u64, call: u64, remaining: u64) -> u64 {
    // SAFETY: the slots lead to the lanes, which nothing else uses meanwhile
    let lanes = std::array::from_fn(|lane| unsafe { &mut *(*slots.add(EMU * LANES + lane) as *mut Emulator) });
    if !Emulator::heap_call_group(lanes, HeapCall::from(call)) {
        return vec_run_helper(slots, &HEAP_HELPERS[call as usize], remaining);
    }
    // SAFETY: as in `vec_run_helper`
    unsafe {
        settle_flags(slots);
        !share_env(slots) as u64
    }
}

extern "C" fn vec_eval(slots: *mut u64, op: *const Op) {
    let _scope = profile::scope(Activity::Evaluate);
    let op = unsafe { &*op };
    for lane in 0..LANES {
        let a = unsafe { *slots.add(ARGS * LANES + lane) };
        let b = unsafe { *slots.add((ARGS + 1) * LANES + lane) };
        let c = unsafe { *slots.add((ARGS + 2) * LANES + lane) };
        unsafe { *slots.add((ARGS + 3) * LANES + lane) = il::eval(op, a, b, c); }
    }
}

extern "C" fn vec_call(slots: *mut u64, func: il::Function) {
    for lane in 0..LANES {
        let a = unsafe { *slots.add(ARGS * LANES + lane) };
        let b = unsafe { *slots.add((ARGS + 1) * LANES + lane) };
        let c = unsafe { *slots.add((ARGS + 2) * LANES + lane) };
        unsafe { *slots.add((ARGS + 3) * LANES + lane) = func(a, b, c); }
    }
}

// The same for floating-point operations, whose flags stay in MXCSR
extern "C" fn vec_eval_float(slots: *mut u64, op: *const Op) {
    let _scope = profile::scope(Activity::Evaluate);
    let op = unsafe { &*op };
    for lane in 0..LANES {
        let arg = |at: usize| unsafe { *slots.add((ARGS + at) * LANES + lane) };
        unsafe { *slots.add((ARGS + 3) * LANES + lane) = fp::eval(op, arg(0), arg(1), arg(2)); }
    }
}

// Functions that raise flags get the environment of each lane
extern "C" fn vec_call_float(slots: *mut u64, func: il::Function) {
    for lane in 0..LANES {
        let arg = |at: usize| unsafe { *slots.add((ARGS + at) * LANES + lane) };
        // SAFETY: the slots of a lane stay in place while this runs
        let env = unsafe { &mut *slots.add(MXCSR * LANES + lane) };
        let result = fp::with_env(env, || func(arg(0), arg(1), arg(2)));
        unsafe { *slots.add((ARGS + 3) * LANES + lane) = result; }
    }
}

extern "C" fn vec_settle(slots: *mut u64) {
    // SAFETY: the thunk left the guest's floating-point environment before this
    unsafe {
        settle_flags(slots);
        share_env(slots);
    }
}

// ---- Log of floating-point operands ----

const LOG_SIZE: usize = 8 << 10;
// An entry starts in the first half of the log, so it always fits
const LOG_LIMIT: usize = LOG_SIZE / 2;

#[derive(Clone, Copy)]
enum Logged {
    Nothing,
    Const(u64),
    // Position in the entry, in words
    Row(usize),
    // Result of an earlier operation of the entry
    Result(usize),
}

// Floating-point operations of a block, or of its part between two helpers. An
// entry of the log holds the address of this, the number of operations that ran,
// and one row for each operand that none of them computed.
struct FloatPart {
    ops: Vec<(Op, [Logged; 3])>,
    rows: usize,
}

impl FloatPart {
    fn size(&self) -> usize { 32 + 32 * self.rows }
}

// What the code of one floating-point operation adds to the log
#[derive(Clone, Copy)]
struct LogStep {
    size: usize,
    // Set for the first operation of a part
    part: Option<*const FloatPart>,
    // Number of operations that run once this one does
    count: u32,
    // Places for the operands, or 0
    rows: [u16; 3],
}

// Conversions that never raise a flag
fn is_exact(op: &Op) -> bool { op.code == Code::FFromInt && op.w == 32 && op.imm == 64 }

// Decide what each floating-point operation writes to the log
fn plan_log(block: &Block, info: &Analysis, parts: &mut Vec<Box<FloatPart>>, steps: &mut Vec<Option<LogStep>>) -> bool {
    steps.clear();
    steps.resize(block.ops.len(), None);
    // Values that the current part has in store
    let mut known: Vec<(Val, Logged)> = Vec::new();
    let mut part: Option<(usize, Box<FloatPart>)> = None;
    // The operation that announces the ones behind it, up to the next one that
    // may leave the block
    let mut leader: Option<usize> = None;
    let mut fits = true;
    let mut close = |part: &mut Option<(usize, Box<FloatPart>)>, steps: &mut Vec<Option<LogStep>>, end: usize| {
        let Some((first, done)) = part.take() else { return };
        for step in steps[first..end].iter_mut().flatten() { step.size = done.size(); }
        fits &= done.size() <= LOG_SIZE - LOG_LIMIT;
        steps[first].as_mut().unwrap().part = Some(&*done);
        parts.push(done);
    };
    for (i, op) in block.ops.iter().enumerate() {
        if op.code.may_exit() { leader = None; }
        if op.code == Code::Helper {
            close(&mut part, steps, i);
            known.clear();
        }
        if !op.code.is_float() || info.plan[i] != Plan::Emit || is_exact(op) { continue; }
        let (_, current) = part.get_or_insert_with(|| (i, Box::new(FloatPart { ops: Vec::new(), rows: 0 })));
        let mut step = LogStep { size: 0, part: None, count: 0, rows: [0; 3] };
        let mut args = [Logged::Nothing; 3];
        for (at, val) in op.operands().into_iter().enumerate() {
            if val == NO_OPERAND { continue; }
            let source = &block.ops[val as usize];
            args[at] = if source.code == Code::Const {
                Logged::Const(source.imm)
            } else if let Some(&(_, place)) = known.iter().find(|&&(v, _)| v == val) {
                place
            } else {
                current.rows += 1;
                step.rows[at] = current.rows as u16;
                let place = Logged::Row(current.rows * LANES);
                known.push((val, place));
                place
            };
        }
        known.push((i as Val, Logged::Result(current.ops.len())));
        current.ops.push((*op, args));
        steps[i] = Some(step);
        let first = *leader.get_or_insert(i);
        steps[first].as_mut().unwrap().count = current.ops.len() as u32;
    }
    close(&mut part, steps, block.ops.len());
    fits
}

// Empty the log. If its operations raised a flag that some lane lacked, repeat
// them for the lanes in question.
unsafe fn settle_flags(slots: *mut u64) {
    unsafe {
        let (end, start) = (*slots.add(FP_LOG * LANES) as *const u64, *slots.add(FP_LOG * LANES + 2));
        if end as u64 == start { return; }
        *slots.add(FP_LOG * LANES) = start;
        let (before, after) = (*slots.add(FP_ENV * LANES) as u32, *slots.add(FP_ENV * LANES + 1) as u32);
        let new = (after & !before & ALL_FLAGS) as u64;
        if new == 0 { return; }
        let mut results = Vec::new();
        for lane in 0..LANES {
            let env = &mut *slots.add(MXCSR * LANES + lane);
            if *env & new == new { continue; }
            fp::with_env(env, || {
                let mut at = start as *const u64;
                while at < end {
                    let (part, count) = (&*(*at as *const FloatPart), *at.add(1) as u32 as usize);
                    results.clear();
                    for (op, args) in &part.ops[..count] {
                        let [a, b, c] = args.map(|arg| match arg {
                            Logged::Nothing => 0,
                            Logged::Const(val) => val,
                            Logged::Row(row) => *at.add(row + lane),
                            Logged::Result(number) => results[number],
                        });
                        results.push(fp::eval(op, a, b, c));
                    }
                    at = at.add(part.size() / 8);
                }
            });
        }
    }
}

// Prepare the environment that vector code loads. It fails if the lanes round
// in different ways.
unsafe fn share_env(slots: *mut u64) -> bool {
    let envs = unsafe { *(slots.add(MXCSR * LANES) as *const [u64; LANES]) };
    let flags = ALL_FLAGS as u64;
    let common = envs.iter().fold(!0, |common, env| common & env);
    unsafe { *slots.add(FP_ENV * LANES) = envs[0] & !flags | common & flags; }
    envs.iter().all(|env| env & !flags == envs[0] & !flags)
}

// ---- Vector thunk generation ----

const SAVED_G: [u8; 6] = [RSI, RDI, R8, R9, R10, R11];

// Registers for the offsets of accesses that differ between the lanes
const EACH: [u8; LANES] = [RAX, RCX, R8, R9];

// Constants for accesses to a different address in each lane
#[derive(Default)]
struct EachConsts {
    readable: usize,
    // Low three bits of an address, the bit above them, and the lanes' offsets
    low: usize,
    eight: usize,
    words: usize,
    lanes: usize,
    // For 16 and 32 bits: distance to the last byte of the access
    last: [usize; 2],
    // For 8, 16 and 32 bits: permissions and bits of a value at the start of a word
    readable_low: [usize; 3],
    value: [usize; 3],
}

struct ThunkWriter<'a> {
    a: Asm,
    opts: &'a Options,
    each: EachConsts,
}

impl ThunkWriter<'_> {
    fn slot(&self, slot: usize) -> Rm { mem(RBP, (slot * 32) as i32) }
    fn lane_slot(&self, slot: usize, lane: usize) -> Rm { mem(RBP, (slot * 32 + lane * 8) as i32) }

    fn emit_row(&mut self, bytes: [u8; 32]) -> usize {
        self.a.align(32);
        let at = self.a.here();
        for b in bytes { self.a.byte(b); }
        at
    }

    fn narrow_table(&mut self, size: usize, store: bool) -> usize {
        let mut at = None;
        for off in 0..=8 - size {
            let (mut mask, mut shuffle) = ([0u8; 32], [0x80u8; 32]);
            for (lane, b) in (0..LANES).flat_map(|lane| (0..size).map(move |b| (lane, b))) {
                // A shuffle reaches the 16 bytes around each byte
                let start = (lane % 2 * 8) as u8;
                mask[lane * 8 + off + b] = if store { 0xFF } else { 0x04 };
                let (to, from) = if store { (off + b, b) } else { (b, off + b) };
                shuffle[lane * 8 + to] = start + from as u8;
            }
            let row = self.emit_row(mask);
            self.emit_row(shuffle);
            at.get_or_insert(row);
        }
        at.unwrap()
    }

    fn save(&mut self) {
        for g in SAVED_G { self.a.push(g); }
        self.a.alu_imm(Alu::Sub, 64, Rm::R(RSP), 16 * 32 + 8);
        for y in 0..16u8 { self.a.vstore(true, mem(RSP, y as i32 * 32), y); }
        self.a.vzeroupper();
    }

    fn restore(&mut self) {
        for y in 0..16u8 { self.a.vload(true, y, mem(RSP, y as i32 * 32)); }
        self.a.lea(64, RSP, mem(RSP, 16 * 32 + 8));
        for g in SAVED_G.into_iter().rev() { self.a.pop(g); }
    }

    fn call(&mut self, function: usize) {
        self.a.constant(RAX, function as u64);
        self.a.call_rm(Rm::R(RAX));
    }

    // Leave the guest's floating-point environment. Without entries in the log,
    // no flag can be new, which saves a slow look. Overwrites RCX.
    fn leave_env(&mut self) {
        let empty = self.a.label();
        self.a.load(64, RCX, self.slot(FP_LOG));
        self.a.alu(Alu::Cmp, 64, RCX, self.lane_slot(FP_LOG, 2));
        self.a.jump_if(Cond::Equal, empty);
        self.a.stmxcsr(self.lane_slot(FP_ENV, 1));
        self.a.bind(empty);
        self.a.ldmxcsr(self.slot(HOST_MXCSR));
    }

    // Slow uniform load: RAX = addr, RDX = wide -> ymm13 = values, CF=1 on failure
    fn load(&mut self, w: u8) {
        self.save();
        self.a.mov(RDI, RBP);
        self.a.mov(RSI, RAX);
        self.a.mov(RCX, RDX);
        self.a.constant(RDX, w as u64 / 8);
        self.call(vec_slow_load as *const () as usize);
        self.restore();
        self.a.vload(true, Y_TEMP, self.slot(ARGS));
        self.a.alu_imm(Alu::Cmp, 64, Rm::R(RAX), 1);
        self.a.ret();
    }

    // Offsets of four accesses of `w` bits at the addresses in ymm14, for `EACH`.
    // Narrow accesses find the position of their value inside its word, in bits,
    // in the slots at ARGS + 3. Jumps to `slow` if an access leaves its word or
    // the guest's memory.
    fn locate_each(&mut self, w: u8, slow: Label) {
        // A limit below 2^63 allows a signed comparison, and the sign bit
        // catches the addresses above that
        self.a.vpbroadcastq(Y_TEMP, self.slot(LIMIT));
        self.a.vop38(true, 0x37, Y_TEMP, Y_TEMP2, Rm::R(Y_TEMP));
        self.a.vop(true, 0xEB, Y_TEMP, Y_TEMP, Rm::R(Y_TEMP2));
        self.a.vmovmskpd(RAX, Y_TEMP);
        self.a.test(32, Rm::R(RAX), RAX);
        self.a.jump_if(Cond::NotEqual, slow);
        if w > 8 {
            self.a.vop(true, 0xDB, Y_TEMP, Y_TEMP2, Rm::At(self.each.low));
            if w < 64 { self.a.vop(true, 0xD4, Y_TEMP, Y_TEMP, Rm::At(self.each.last[w.trailing_zeros() as usize - 4])); }
            self.a.vptest(true, Y_TEMP, Rm::At(if w == 64 { self.each.low } else { self.each.eight }));
            self.a.jump_if(Cond::NotEqual, slow);
        }
        if w < 64 {
            self.a.vop(true, 0xDB, Y_TEMP, Y_TEMP2, Rm::At(self.each.low));
            self.a.vshift(true, Shift::Shl, 64, Y_TEMP, Y_TEMP, 3);
            self.a.vstore(true, self.slot(ARGS + 3), Y_TEMP);
        }
        // offset = (addr & !7) * 4 + lane * 8
        self.a.vshift(true, Shift::Shl, 64, Y_TEMP2, Y_TEMP2, 2);
        self.a.vop(true, 0xDB, Y_TEMP2, Y_TEMP2, Rm::At(self.each.words));
        self.a.vop(true, 0xEB, Y_TEMP2, Y_TEMP2, Rm::At(self.each.lanes));
        self.a.vstore(true, self.slot(ARGS), Y_TEMP2);
        for (lane, at) in EACH.into_iter().enumerate() { self.a.load(64, at, self.lane_slot(ARGS, lane)); }
    }

    // Collect one word per lane in ymm13. Four small stores and a load of all
    // their bytes would stall the processor.
    fn collect(&mut self, base: u8) {
        let word = |lane: usize| indexed(base, EACH[lane], 1, 0);
        self.a.vmov_from(64, Y_TEMP, word(0));
        self.a.vpinsrq(Y_TEMP, Y_TEMP, word(1), 1);
        self.a.vmov_from(64, Y_TEMP2, word(2));
        self.a.vpinsrq(Y_TEMP2, Y_TEMP2, word(3), 1);
        self.a.vinserti128(Y_TEMP, Y_TEMP, Rm::R(Y_TEMP2), 1);
    }

    // Divergent load: ymm14 = addresses, RDX = wide -> ymm13 = values, CF=1 on failure
    fn load_each(&mut self, w: u8) {
        let size = w as i32 / 8;
        let slow = self.a.label();
        self.a.vstore(true, self.slot(ARGS + 1), Y_TEMP2);
        self.locate_each(w, slow);
        self.collect(R13);
        if w == 64 {
            self.a.vptest(true, Y_TEMP, Rm::At(self.each.readable));
        } else {
            self.a.vload(true, Y_TEMP2, Rm::At(self.each.readable_low[w.trailing_zeros() as usize - 3]));
            self.a.vpsllvq(Y_TEMP2, Y_TEMP2, self.slot(ARGS + 3));
            self.a.vptest(true, Y_TEMP, Rm::R(Y_TEMP2));
        }
        self.a.jump_if(Cond::AboveEqual, slow);
        self.collect(R12);
        if w < 64 {
            self.a.vpsrlvq(Y_TEMP, Y_TEMP, self.slot(ARGS + 3));
            self.a.vop(true, 0xDB, Y_TEMP, Y_TEMP, Rm::At(self.each.value[w.trailing_zeros() as usize - 3]));
        }
        self.a.clear_carry();
        self.a.ret();

        self.a.bind(slow);
        self.save();
        self.a.mov(RDI, RBP);
        self.a.constant(RSI, size as u64);
        // RDX already holds `wide`
        self.call(vec_load_each as *const () as usize);
        self.restore();
        self.a.vload(true, Y_TEMP, self.slot(ARGS));
        self.a.alu_imm(Alu::Cmp, 64, Rm::R(RAX), 1);
        self.a.ret();
    }

    // Slow uniform store: RAX = addr, ymm13 = values -> CF=1 on failure
    fn store(&mut self, w: u8, vt: &VecThunks) {
        let size = w as i32 / 8;
        if self.opts.uninit != UninitMode::Off {
            let slow = self.a.label();
            self.a.alu(Alu::Cmp, 64, RAX, self.slot(LIMIT));
            self.a.jump_if(Cond::Above, slow);
            if w == 64 {
                self.a.test_imm(8, Rm::R(RAX), 7);
                self.a.jump_if(Cond::NotEqual, slow);
                self.a.vload(true, Y_TEMP2, indexed(R13, RAX, 4, 0));
                self.a.vop(true, 0xEF, Y_TEMP2, Y_TEMP2, Rm::At(vt.fresh));
                self.a.vptest(true, Y_TEMP2, Rm::R(Y_TEMP2));
                self.a.jump_if(Cond::NotEqual, slow);
                self.a.vload(true, Y_TEMP2, Rm::At(vt.writable));
                self.a.vstore(true, indexed(R13, RAX, 4, 0), Y_TEMP2);
                self.a.vstore(true, indexed(R12, RAX, 4, 0), Y_TEMP);
                self.a.clear_carry();
                self.a.ret();
            } else {
                let slow_pop = self.a.label();
                self.a.load(32, RCX, Rm::R(RAX));
                self.a.alu_imm(Alu::And, 32, Rm::R(RCX), 7);
                if w > 8 {
                    self.a.alu_imm(Alu::Cmp, 32, Rm::R(RCX), 8 - size);
                    self.a.jump_if(Cond::Above, slow);
                }
                self.a.mov(RDX, RAX);
                self.a.alu(Alu::Sub, 64, RDX, Rm::R(RCX));
                self.a.push(RSI);
                self.a.push(RDI);
                self.a.load(32, RSI, Rm::R(RCX));
                self.a.shift_imm(Shift::Shl, 32, Rm::R(RSI), 6);
                let idx = w.trailing_zeros() as usize - 3;
                self.a.lea(64, RDI, Rm::At(vt.narrow_store[idx]));
                let mask_rm = indexed(RDI, RSI, 1, 0);
                self.a.vload(true, Y_TEMP2, indexed(R13, RDX, 4, 0));
                self.a.vop(true, 0xEF, Y_TEMP2, Y_TEMP2, Rm::At(vt.fresh));
                if self.opts.uninit == UninitMode::Word {
                    self.a.vptest(true, Y_TEMP2, Rm::R(Y_TEMP2));
                    self.a.jump_if(Cond::NotEqual, slow_pop);
                    self.a.vload(true, Y_TEMP2, Rm::At(vt.writable));
                    self.a.vstore(true, indexed(R13, RDX, 4, 0), Y_TEMP2);
                } else {
                    self.a.vptest(true, Y_TEMP2, mask_rm);
                    self.a.jump_if(Cond::NotEqual, slow_pop);
                    self.a.vload(true, Y_TEMP2, Rm::At(vt.fresh_xor_writable));
                    self.a.vop(true, 0xDB, Y_TEMP2, Y_TEMP2, mask_rm);
                    self.a.vop(true, 0xEF, Y_TEMP2, Y_TEMP2, indexed(R13, RDX, 4, 0));
                    self.a.vstore(true, indexed(R13, RDX, 4, 0), Y_TEMP2);
                }
                // Merge the values into the words
                self.a.vop38(true, 0x00, Y_TEMP, Y_TEMP, indexed(RDI, RSI, 1, 32));
                self.a.vload(true, Y_TEMP2, mask_rm);
                self.a.vop(true, 0xDF, Y_TEMP2, Y_TEMP2, indexed(R12, RDX, 4, 0));
                self.a.vop(true, 0xEB, Y_TEMP2, Y_TEMP2, Rm::R(Y_TEMP));
                self.a.vstore(true, indexed(R12, RDX, 4, 0), Y_TEMP2);
                self.a.pop(RDI);
                self.a.pop(RSI);
                self.a.clear_carry();
                self.a.ret();
                self.a.bind(slow_pop);
                self.a.pop(RDI);
                self.a.pop(RSI);
            }
            self.a.bind(slow);
        }
        self.a.vstore(true, self.slot(ARGS), Y_TEMP);
        self.save();
        self.a.mov(RDI, RBP);
        self.a.mov(RSI, RAX);
        self.a.constant(RDX, size as u64);
        self.call(vec_slow_store as *const () as usize);
        self.restore();
        self.a.alu_imm(Alu::Cmp, 64, Rm::R(RAX), 1);
        self.a.ret();
    }

    // Divergent store: ymm14 = addresses, ymm13 = values -> CF=1 on failure.
    // Verifies all four lanes before mutating any lane so retries stay exact.
    fn store_each(&mut self, w: u8, vt: &VecThunks) {
        let size = w as i32 / 8;
        self.a.vstore(true, self.slot(ARGS + 1), Y_TEMP2);
        self.a.vstore(true, self.slot(ARGS + 2), Y_TEMP);
        let slow = self.a.label();
        self.locate_each(w, slow);
        self.collect(R13);
        self.a.vop(true, 0xEF, Y_TEMP, Y_TEMP, Rm::At(vt.writable));
        if w == 64 {
            self.a.vptest(true, Y_TEMP, Rm::R(Y_TEMP));
        } else {
            self.a.vload(true, Y_TEMP2, Rm::At(self.each.value[w.trailing_zeros() as usize - 3]));
            self.a.vpsllvq(Y_TEMP2, Y_TEMP2, self.slot(ARGS + 3));
            self.a.vptest(true, Y_TEMP, Rm::R(Y_TEMP2));
        }
        self.a.jump_if(Cond::NotEqual, slow);
        if w == 64 {
            self.a.vload(true, Y_TEMP, self.slot(ARGS + 2));
            self.a.vextracti128(Y_TEMP2, Y_TEMP);
            for (lane, at) in EACH.into_iter().enumerate() {
                let (from, into) = ([Y_TEMP, Y_TEMP2][lane / 2], indexed(R12, at, 1, 0));
                if lane % 2 == 0 { self.a.vmov_to(64, into, from); } else { self.a.vpextrq(into, from, 1); }
            }
        } else {
            for (lane, at) in EACH.into_iter().enumerate() {
                self.a.load(32, RDX, self.lane_slot(ARGS + 1, lane));
                self.a.alu_imm(Alu::And, 32, Rm::R(RDX), 7);
                self.a.alu(Alu::Add, 64, at, Rm::R(RDX));
                self.a.load(64, RDX, self.lane_slot(ARGS + 2, lane));
                self.a.store(w, indexed(R12, at, 1, 0), RDX);
            }
        }
        self.a.clear_carry();
        self.a.ret();

        self.a.bind(slow);
        self.save();
        self.a.mov(RDI, RBP);
        self.a.constant(RSI, size as u64);
        self.call(vec_store_each as *const () as usize);
        self.restore();
        self.a.alu_imm(Alu::Cmp, 64, Rm::R(RAX), 1);
        self.a.ret();
    }

    // Uniform forget: RAX = start, RDX = end
    fn forget(&mut self, vt: &VecThunks) {
        let (nothing, slow, next, other, end) =
            (self.a.label(), self.a.label(), self.a.label(), self.a.label(), self.a.label());
        self.a.alu(Alu::Cmp, 64, RAX, Rm::R(RDX));
        self.a.jump_if(Cond::AboveEqual, nothing);
        self.a.mov(RCX, RAX);
        self.a.alu(Alu::Or, 64, RCX, Rm::R(RDX));
        self.a.test_imm(8, Rm::R(RCX), 7);
        self.a.jump_if(Cond::NotEqual, slow);
        self.a.alu(Alu::Cmp, 64, RDX, self.slot(LIMIT));
        self.a.jump_if(Cond::Above, slow);
        self.a.mov(RCX, RDX);
        self.a.bind(next);
        self.a.alu_imm(Alu::Sub, 64, Rm::R(RCX), 8);
        let perms = indexed(R13, RCX, 4, 0);
        // Each byte is either written or fresh already. The lanes may differ, so
        // turn the fresh ones into written ones before the comparison.
        self.a.vload(true, Y_TEMP, perms);
        self.a.vop(true, 0x74, Y_TEMP2, Y_TEMP, Rm::At(vt.fresh));
        self.a.vop(true, 0xDB, Y_TEMP2, Y_TEMP2, Rm::At(vt.fresh_xor_writable));
        self.a.vop(true, 0xEF, Y_TEMP, Y_TEMP, Rm::R(Y_TEMP2));
        self.a.vop(true, 0xEF, Y_TEMP, Y_TEMP, Rm::At(vt.writable));
        self.a.vptest(true, Y_TEMP, Rm::R(Y_TEMP));
        self.a.jump_if(Cond::NotEqual, other);
        self.a.vload(true, Y_TEMP2, Rm::At(vt.fresh));
        self.a.vstore(true, perms, Y_TEMP2);
        self.a.alu(Alu::Cmp, 64, RCX, Rm::R(RAX));
        self.a.jump_if(Cond::Above, next);
        self.a.jump(end);
        self.a.bind(other);
        self.a.lea(64, RDX, mem(RCX, 8));
        self.a.bind(slow);
        self.save();
        self.a.mov(RDI, RBP);
        self.a.mov(RSI, RAX);
        // RDX already holds end
        self.call(vec_slow_forget as *const () as usize);
        self.restore();
        self.a.bind(end);
        self.a.bind(nothing);
        self.a.ret();
    }
}

pub fn write_vector_thunks(opts: &mut Options, origin: usize) -> (Vec<u8>, VecThunks) {
    let mut vt = VecThunks::default();
    let mut w = ThunkWriter { a: Asm::new(origin), opts, each: EachConsts::default() };
    vt.readable = w.emit_row([0x04; 32]);
    vt.writable = w.emit_row([0x06; 32]);
    vt.fresh = w.emit_row([0x0A; 32]);
    vt.fresh_xor_writable = w.emit_row([0x0A ^ 0x06; 32]);
    vt.minus_one = w.emit_row([0xFF; 32]);
    for (i, size) in [1, 2, 4].into_iter().enumerate() {
        vt.narrow_load[i] = w.narrow_table(size, false);
        vt.narrow_store[i] = w.narrow_table(size, true);
    }
    let word = |w: &mut ThunkWriter, val: u64| w.emit_row([val.to_le_bytes(); LANES].concat().try_into().unwrap());
    w.each = EachConsts {
        readable: vt.readable,
        low: word(&mut w, 7),
        eight: word(&mut w, 8),
        words: word(&mut w, !31),
        lanes: w.emit_row([0u64, 8, 16, 24].map(u64::to_le_bytes).concat().try_into().unwrap()),
        last: [1, 3].map(|last| word(&mut w, last)),
        readable_low: [0x04, 0x0404, 0x0404_0404].map(|perms| word(&mut w, perms)),
        value: [0xFF, 0xFFFF, 0xFFFF_FFFF].map(|bits| word(&mut w, bits)),
    };

    let start = |w: &mut ThunkWriter| {
        w.a.align(16);
        w.a.here()
    };
    const KEPT: [u8; 6] = [RBX, RBP, R12, R13, R14, R15];
    vt.enter = start(&mut w);
    for g in KEPT { w.a.push(g); }
    w.a.alu_imm(Alu::Sub, 64, Rm::R(RSP), VEC_FRAME);
    w.a.mov(RBP, RSI);
    w.a.mov(R12, RDX);
    w.a.mov(R13, RCX);
    w.a.mov(R15, R8);
    w.a.vop(true, 0xEF, Y_ZERO, Y_ZERO, Rm::R(Y_ZERO));
    w.a.ldmxcsr(w.slot(FP_ENV));
    w.a.jump_rm(Rm::R(RDI));

    vt.exit = start(&mut w);
    w.a.store(64, w.slot(BUDGET), R15);
    w.leave_env();
    w.a.vzeroupper();
    w.a.alu_imm(Alu::Add, 64, Rm::R(RSP), VEC_FRAME);
    for g in KEPT.into_iter().rev() { w.a.pop(g); }
    w.a.ret();

    for (i, width) in [8, 16, 32, 64].into_iter().enumerate() {
        vt.load[i] = start(&mut w);
        w.load(width);
        vt.store[i] = start(&mut w);
        w.store(width, &vt);
        vt.load_each[i] = start(&mut w);
        w.load_each(width);
        vt.store_each[i] = start(&mut w);
        w.store_each(width, &vt);
    }
    vt.forget = start(&mut w);
    w.forget(&vt);

    vt.forget_each = start(&mut w);
    w.save();
    w.a.mov(RDI, RBP);
    w.a.mov(RSI, RAX);
    w.call(vec_forget_each as *const () as usize);
    w.restore();
    w.a.ret();

    vt.helper = start(&mut w);
    w.save();
    w.leave_env();
    w.a.mov(RDI, RBP);
    w.a.mov(RSI, RAX);
    // RDX holds `remaining`
    w.call(vec_run_helper as *const () as usize);
    w.restore();
    w.a.ldmxcsr(w.slot(FP_ENV));
    w.a.ret();

    vt.heap = start(&mut w);
    w.save();
    w.leave_env();
    w.a.mov(RDI, RBP);
    w.a.mov(RSI, RAX);
    w.call(vec_heap as *const () as usize);
    w.restore();
    w.a.ldmxcsr(w.slot(FP_ENV));
    w.a.ret();

    vt.settle = start(&mut w);
    w.save();
    w.leave_env();
    w.a.mov(RDI, RBP);
    w.call(vec_settle as *const () as usize);
    w.restore();
    w.a.ldmxcsr(w.slot(FP_ENV));
    w.a.ret();

    vt.eval_float = start(&mut w);
    w.save();
    w.a.mov(RDI, RBP);
    w.a.mov(RSI, RAX);
    w.call(vec_eval_float as *const () as usize);
    w.restore();
    w.a.ret();

    vt.call_float = start(&mut w);
    w.save();
    w.a.ldmxcsr(w.slot(HOST_MXCSR));
    w.a.mov(RDI, RBP);
    w.a.mov(RSI, RAX);
    w.call(vec_call_float as *const () as usize);
    w.restore();
    w.a.ldmxcsr(w.slot(FP_ENV));
    w.a.ret();

    vt.eval = start(&mut w);
    w.save();
    w.a.mov(RDI, RBP);
    w.a.mov(RSI, RAX);
    w.call(vec_eval as *const () as usize);
    w.restore();
    w.a.ret();

    vt.call = start(&mut w);
    w.save();
    w.a.mov(RDI, RBP);
    w.a.mov(RSI, RAX);
    w.call(vec_call as *const () as usize);
    w.restore();
    w.a.ret();

    vt.dispatch = start(&mut w);
    w.a.load(64, RAX, w.slot(PC));
    if w.opts.has_modes {
        w.a.load(64, RCX, w.slot(MODE));
        w.a.shift_imm(Shift::Shl, 64, Rm::R(RCX), 48);
        w.a.alu(Alu::Add, 64, RAX, Rm::R(RCX));
    }
    let code = w.a.finish();
    opts.thunks.enter = vt.enter;
    opts.thunks.exit = vt.exit;
    opts.thunks.dispatch = vt.dispatch;
    let mut rest = Asm::new(origin + code.len());
    emit_dispatch(&mut rest, opts, RAX);
    let mut code = [code, rest.finish()].concat();
    code.resize((origin + code.len()).next_multiple_of(64) - origin, 0);
    vt.pool = origin + code.len();
    code.resize(code.len() + Pool::SIZE, 0);
    (code, vt)
}

// ---- Vector block compiler ----

#[derive(Clone, Copy, PartialEq, Eq)]
enum MaskKind {
    None,
    Direct,
    Inverted,
}

#[derive(Clone, Copy)]
enum Uniform {
    Const(u64),
    // Initial stack pointer in RBX plus offset, optionally truncated to 32 bits
    Sp { off: i64, wrap32: bool },
}

#[derive(Clone, Copy)]
struct Place {
    y: u8,
    spill: u8,
    slot: u8,
}

const NOWHERE: Place = Place { y: NONE, spill: NONE, slot: NONE };

#[derive(Clone, Copy, Debug)]
enum Src { Y(u8), Spill(u8), Slot(u8), Const(u64) }

#[derive(Clone, Copy)]
struct Exit {
    pc: u64,
    refund: u32,
    start: u32,
    end: u32,
}

// Host registers that hold addresses on which the lanes agreed. The thunks for
// memory accesses and the calls of Rust functions leave them alone.
const BASES: [u8; 4] = [R14, RSI, RDI, R10];

// Stands in a base register after the lanes disagreed. Every address made from
// it fails the bounds check.
const DISAGREED: u64 = 1 << 63;

// A base register, and the distance to the address of an access
#[derive(Clone, Copy)]
struct Base {
    val: Val,
    offset: i32,
    // The address has 32 bits
    narrow: bool,
}

// How an access gets its address
#[derive(Clone, Copy)]
enum Target {
    // RAX holds the address of all lanes
    Uniform,
    // A YMM register holds the addresses. If the lanes agree, later accesses
    // want to use the base.
    Lanes { y: u8, base: Option<Base> },
    // The lanes agreed on the base in this register before
    Known { reg: u8, base: Base, addr: Addr },
}

// Addresses of all lanes, for code that runs only if they differ
#[derive(Clone, Copy)]
enum Addr {
    At(Src),
    Sum(Src, u64, u8),
}

// Path for an access where the lanes disagree
#[derive(Clone, Copy)]
struct Divergent {
    at: Label,
    addr: Addr,
    // Base register to spoil
    spoils: Option<u8>,
}

#[derive(Clone, Copy)]
enum Cold {
    // `check` names a base register that may hold DISAGREED
    LoadUniform { slow: Label, back: Label, dst: u8, w: u8, extend: u8, wide: u64, exit: Exit, check: Option<(u8, Label)> },
    LoadDivergent { path: Divergent, back: Label, dst: u8, w: u8, extend: u8, wide: u64, exit: Exit },
    StoreUniform { slow: Label, back: Label, val: Src, val_mask: MaskKind, w: u8, exit: Exit, check: Option<(u8, Label)> },
    StoreDivergent { path: Divergent, back: Label, val: Src, val_mask: MaskKind, w: u8, exit: Exit },
    Branch {
        at: Label, from: u64, target: u64, not_taken: u64,
        taken_mode: Option<u64>, not_taken_mode: Option<u64>,
        changes: bool, edge: Option<usize>, is_branch: bool,
        mask_reg: u8, inverted: bool, at_end: bool,
        sp_check: bool, mode_check: bool,
        exit: Exit, retry: Exit,
    },
    Trap { at: Label, retry: Exit },
    Helper { at: Label, next_pc: u64, fail_pc: u64, next_mode: Option<u64>, done_refund: u32 },
    EdgeFirst { at: Label, back: Label, index: Option<usize> },
    // Rust computes a floating-point operation again to apply the guest's rules
    Float { at: Label, back: Label, op: u64, operands: [Option<(Src, MaskKind)>; 3], dst: u8 },
    // The log of floating-point operands has no room left
    LogFull { at: Label, back: Label },
}

pub struct Workspace {
    pub a: Asm,
    pub links: Vec<Link>,
    pub marks: Vec<(u32, u64)>,
    info: Analysis,
    places: Vec<Place>,
    next: Vec<u32>,
    masks: Vec<MaskKind>,
    uniform: Vec<Option<Uniform>>,
    // Number of accesses that use a value as their base
    shared: Vec<u32>,
    waiting: Vec<(u8, Val)>,
    states: Vec<(u8, Src, MaskKind)>,
    cold: Vec<Cold>,
    consts: Vec<([u64; 4], Label)>,
    parts: Vec<Box<FloatPart>>,
    steps: Vec<Option<LogStep>>,
}

impl Workspace {
    pub fn new() -> Self {
        Self {
            a: Asm::new(0),
            links: Vec::new(),
            marks: Vec::new(),
            info: Analysis::default(),
            places: Vec::new(),
            next: Vec::new(),
            masks: Vec::new(),
            uniform: Vec::new(),
            shared: Vec::new(),
            waiting: Vec::new(),
            states: Vec::new(),
            cold: Vec::new(),
            consts: Vec::new(),
            parts: Vec::new(),
            steps: Vec::new(),
        }
    }

    fn reset(&mut self, origin: usize) {
        self.a.reset(origin);
        self.links.clear();
        self.marks.clear();
        self.consts.clear();
    }
}

pub struct Unit {
    pub cold: usize,
}

// Constants that all blocks share. Without it, each block would bring its own
// copies into the cache.
pub struct Pool {
    rows: FastMap<[u64; 4], usize>,
    // Free part of the code area for more of them
    next: usize,
    end: usize,
    write: *mut u8,
}

impl Pool {
    const SIZE: usize = 64 << 10;

    fn new(core: &Core, start: usize) -> Self {
        Self { rows: FastMap::default(), next: start, end: start + Self::SIZE, write: core.pages.write }
    }

    // Offset of the constant in the code area, if the pool holds it or has room
    fn find(&mut self, row: [u64; 4]) -> Option<usize> {
        if let Some(&at) = self.rows.get(&row) { return Some(at); }
        if self.next == self.end { return None; }
        let at = self.next;
        self.next += 32;
        self.rows.insert(row, at);
        // SAFETY: the pool lies in the code area, and no block uses this row yet
        unsafe { (self.write.add(at) as *mut [u64; 4]).write(row); }
        Some(at)
    }
}

// Reject blocks that vector code does not handle: a helper directly before JumpTo
fn supported(block: &Block) -> bool {
    for (i, op) in block.ops.iter().enumerate() {
        if op.code == Code::Helper && block.ops.get(i + 1).is_some_and(|n| n.code == Code::JumpTo) {
            return false;
        }
    }
    true
}

// Identify values known to agree across all four lanes at entry
fn analyze_uniform(block: &Block, opts: &Options, out: &mut Vec<Option<Uniform>>) -> bool {
    out.clear();
    out.resize(block.ops.len(), None);
    let mut sp_valid = true;
    let mut needs_rbx = false;
    for (i, op) in block.ops.iter().enumerate() {
        let u = match op.code {
            Code::Const => Some(Uniform::Const(op.imm)),
            Code::Get if op.imm as usize == opts.sp && sp_valid => Some(Uniform::Sp { off: 0, wrap32: false }),
            Code::Add | Code::Sub if op.w >= 32 => {
                let b_const = (block.ops[op.b as usize].code == Code::Const).then(|| block.ops[op.b as usize].imm);
                match (out[op.a as usize], b_const) {
                    (Some(Uniform::Sp { off, wrap32 }), Some(c)) if op.w == 32 || !wrap32 => {
                        let delta = if op.code == Code::Sub { (c as i64).wrapping_neg() } else { c as i64 };
                        Some(Uniform::Sp { off: off.wrapping_add(delta), wrap32: op.w == 32 })
                    }
                    _ => None,
                }
            }
            Code::Zext if op.w == 32 => match out[op.a as usize] {
                Some(Uniform::Sp { off, .. }) => Some(Uniform::Sp { off, wrap32: true }),
                _ => None,
            },
            Code::Helper => {
                if block.helpers[op.imm as usize].writes >> opts.sp & 1 != 0 { sp_valid = false; }
                None
            }
            Code::Set if op.imm as usize == opts.sp => {
                if out[op.a as usize].is_none() { sp_valid = false; }
                None
            }
            _ => None,
        };
        out[i] = u;
        if matches!(op.code, Code::Load | Code::Store) && matches!(out[op.a as usize], Some(Uniform::Sp { .. })) {
            needs_rbx = true;
        }
        if op.code == Code::Forget
            && (matches!(out[op.a as usize], Some(Uniform::Sp { .. }))
                || matches!(out[op.b as usize], Some(Uniform::Sp { .. })))
        {
            needs_rbx = true;
        }
    }
    needs_rbx
}

// Split an address into a value and a constant distance
fn base_of(block: &Block, info: &Analysis, opts: &Options, addr: Val) -> Option<Base> {
    let (val, offset, width) = address_key(&block.ops, &info.widths, addr, opts.word);
    let offset = if width == 32 { offset as i32 as i64 } else { offset as i64 };
    (val != NO_OPERAND && offset.abs() < 1 << 30).then_some(Base { val, offset: offset as i32, narrow: width == 32 })
}

struct Gen<'a> {
    a: &'a mut Asm,
    block: &'a Arc<Block>,
    info: &'a Analysis,
    opts: &'a Options,
    vt: &'a VecThunks,
    y: [Val; 16],
    lock_y: u16,
    places: &'a mut Vec<Place>,
    next: &'a mut Vec<u32>,
    masks: &'a mut Vec<MaskKind>,
    uniform: &'a [Option<Uniform>],
    shared: &'a [u32],
    steps: &'a [Option<LogStep>],
    // Values in the registers of BASES, and the register to replace next
    bases: [Val; BASES.len()],
    turn: usize,
    slots: [Val; SLOTS],
    waiting: &'a mut Vec<(u8, Val)>,
    states: &'a mut Vec<(u8, Src, MaskKind)>,
    spilled: [Val; SPILLS],
    cold: &'a mut Vec<Cold>,
    links: &'a mut Vec<Link>,
    consts: &'a mut Vec<([u64; 4], Label)>,
    pool: &'a mut Pool,
    first_link: usize,
    i: usize,
    pc: u64,
    done: u32,
    mode: Option<u64>,
    sp_may_diverge: bool,
    mode_may_diverge: bool,
    failed: bool,
    marks: &'a mut Vec<(u32, u64)>,
}

pub fn compile(
    work: &mut Workspace,
    block: &Arc<Block>,
    opts: &Options,
    vt: &VecThunks,
    pool: &mut Pool,
    (origin, far): (usize, usize),
    first_link: usize,
    table: u64,
) -> Option<Unit> {
    if !supported(block) { return None; }
    let count = block.ops.len();
    {
        let _scope = profile::scope(Activity::Optimize);
        work.info.analyze(&block.ops, opts.word, false, false);
    }
    let _scope = profile::scope(Activity::Generate);
    work.parts.clear();
    if !plan_log(block, &work.info, &mut work.parts, &mut work.steps) { return None; }
    let needs_rbx = analyze_uniform(block, opts, &mut work.uniform);
    work.shared.clear();
    work.shared.resize(count, 0);
    for op in &block.ops {
        if !matches!(op.code, Code::Load | Code::Store) || work.uniform[op.a as usize].is_some() { continue; }
        if let Some(base) = base_of(block, &work.info, opts, op.a) { work.shared[base.val as usize] += 1; }
    }
    work.reset(origin);
    work.places.clear();
    work.places.resize(count, NOWHERE);
    work.next.clear();
    work.next.resize(count, NEVER);
    work.masks.clear();
    work.masks.resize(count, MaskKind::None);
    work.waiting.clear();
    work.states.clear();
    work.cold.clear();

    let mut gen = Gen {
        a: &mut work.a,
        block,
        info: &work.info,
        opts,
        vt,
        y: [NO_OPERAND; 16],
        lock_y: 0,
        places: &mut work.places,
        next: &mut work.next,
        masks: &mut work.masks,
        uniform: &work.uniform,
        shared: &work.shared,
        steps: &work.steps,
        bases: [NO_OPERAND; BASES.len()],
        turn: 0,
        slots: [NO_OPERAND; SLOTS],
        waiting: &mut work.waiting,
        states: &mut work.states,
        spilled: [NO_OPERAND; SPILLS],
        cold: &mut work.cold,
        links: &mut work.links,
        consts: &mut work.consts,
        pool,
        first_link,
        i: 0,
        pc: block.pc,
        done: 0,
        mode: Some(block.mode),
        sp_may_diverge: false,
        mode_may_diverge: false,
        failed: false,
        marks: &mut work.marks,
    };

    // Budget check
    let bail = gen.a.label();
    gen.a.alu_imm(Alu::Sub, 64, Rm::R(R15), block.insns as i32);
    gen.a.jump_if(Cond::Sign, bail);

    // Inline undefined-bits check across all four lanes
    let taint = opts.watch_taint.then(|| {
        let (at, back) = (gen.a.label(), gen.a.label());
        gen.a.alu_imm(Alu::Cmp, 64, gen.slot(GROUP_TAINTED), 0);
        gen.a.jump_if(Cond::NotEqual, at);
        gen.a.bind(back);
        (at, back)
    });

    if needs_rbx {
        gen.a.load(64, RBX, gen.slot(opts.sp));
    }

    for i in 0..count { gen.operation(i); }
    let cold = gen.a.code.len();
    gen.cold_code(far);

    if let Some((at, back)) = taint {
        gen.mark_rare("check for undefined bits");
        let (fresh, clean, slow) = (gen.a.label(), gen.a.label(), gen.a.label());
        let insns = block.insns as i32;
        gen.a.bind(at);
        gen.a.load(64, RDX, gen.slot(RUN_TABLE));
        gen.a.test(64, Rm::R(RDX), RDX);
        gen.a.jump_if(Cond::Equal, fresh);
        // Apply the written-slot table of the previous block to LIVE and LIVE+1 of all lanes
        gen.a.load(64, RAX, gen.slot(RUN_START));
        gen.a.lea(64, RCX, mem(R15, insns));
        gen.a.alu(Alu::Sub, 64, RAX, Rm::R(RCX));
        gen.a.shift_imm(Shift::Shl, 64, Rm::R(RAX), 4);
        gen.a.alu(Alu::Add, 64, RDX, Rm::R(RAX));
        gen.a.vpbroadcastq(Y_TEMP, mem(RDX, 0));
        gen.a.vop(true, 0xDB, Y_TEMP, Y_TEMP, gen.slot(LIVE));
        gen.a.vstore(true, gen.slot(LIVE), Y_TEMP);
        gen.a.vpbroadcastq(Y_TEMP, mem(RDX, 8));
        gen.a.vop(true, 0xDB, Y_TEMP, Y_TEMP, gen.slot(LIVE + 1));
        gen.a.vstore(true, gen.slot(LIVE + 1), Y_TEMP);

        gen.a.bind(fresh);
        gen.a.vload(true, Y_TEMP, gen.slot(LIVE));
        gen.a.vload(true, Y_TEMP2, gen.slot(LIVE + 1));
        gen.a.vop(true, 0xEB, Y_TEMP2, Y_TEMP2, Rm::R(Y_TEMP));
        gen.a.vptest(true, Y_TEMP2, Rm::R(Y_TEMP2));
        gen.a.jump_if(Cond::Equal, clean);
        let (reads_lo, reads_hi) = (block.reads as u64, (block.reads >> 64) as u64);
        if reads_lo != 0 {
            let mask = gen.const_u64(reads_lo);
            gen.a.vptest(true, Y_TEMP, mask);
            gen.a.jump_if(Cond::NotEqual, slow);
        }
        if reads_hi != 0 {
            let mask = gen.const_u64(reads_hi);
            gen.a.vload(true, Y_TEMP2, gen.slot(LIVE + 1));
            gen.a.vptest(true, Y_TEMP2, mask);
            gen.a.jump_if(Cond::NotEqual, slow);
        }
        gen.a.constant(RAX, table);
        gen.a.store(64, gen.slot(RUN_TABLE), RAX);
        gen.a.lea(64, RAX, mem(R15, insns));
        gen.a.store(64, gen.slot(RUN_START), RAX);
        gen.a.jump(back);

        gen.a.bind(clean);
        gen.a.store_imm(64, gen.slot(GROUP_TAINTED), 0);
        gen.a.store_imm(64, gen.slot(RUN_TABLE), 0);
        gen.a.jump(back);

        gen.a.bind(slow);
        gen.a.store_imm(64, gen.slot(RUN_TABLE), 0);
        gen.a.alu_imm(Alu::Add, 64, Rm::R(R15), insns);
        gen.set_slot_all(PC, block.pc);
        gen.leave(Reason::Continue);
    }

    gen.mark_rare("end of the budget");
    gen.a.bind(bail);
    gen.a.alu_imm(Alu::Add, 64, Rm::R(R15), block.insns as i32);
    gen.set_slot_all(PC, block.pc);
    gen.leave(Reason::Budget);

    // Constant pool behind the block
    gen.emit_consts();
    let failed = gen.failed;
    if failed { return None; }
    work.a.resolve();
    Some(Unit { cold })
}

impl Gen<'_> {
    fn slot(&self, slot: usize) -> Rm { mem(RBP, (slot * 32) as i32) }
    fn lane_slot(&self, slot: usize, lane: usize) -> Rm { mem(RBP, (slot * 32 + lane * 8) as i32) }
    fn spill_slot(&self, at: u8) -> Rm { mem(RSP, at as i32 * 32) }

    fn const_row(&mut self, row: [u64; 4]) -> Rm {
        if let Some(at) = self.pool.find(row) { return Rm::At(at); }
        if let Some(&(_, label)) = self.consts.iter().find(|&&(r, _)| r == row) { return Rm::Label(label); }
        let label = self.a.label();
        self.consts.push((row, label));
        Rm::Label(label)
    }

    fn const_u64(&mut self, val: u64) -> Rm {
        self.const_row([val; 4])
    }

    // Fill `dst` with a constant. Few blocks share an address, so those stay in
    // the code instead of the pool. This uses R11.
    fn load_constant(&mut self, dst: u8, val: u64) {
        if val == 0 {
            self.a.vload(true, dst, Rm::R(Y_ZERO));
        } else if (val as i64).unsigned_abs() < 1 << 12 {
            let rm = self.const_u64(val);
            self.a.vload(true, dst, rm);
        } else {
            self.a.constant(R11, val);
            self.a.vmov_from(64, dst, Rm::R(R11));
            self.a.vpbroadcastq(dst, Rm::R(dst));
        }
    }

    fn const_rm(&mut self, val: u64) -> Rm {
        if val == 0 { Rm::R(Y_ZERO) } else { self.const_u64(val) }
    }

    fn emit_consts(&mut self) {
        if self.consts.is_empty() { return; }
        self.a.align(32);
        for i in 0..self.consts.len() {
            let (row, label) = self.consts[i];
            self.a.bind(label);
            for word in row { self.a.imm64(word); }
        }
    }

    fn set_slot_all(&mut self, slot: usize, val: u64) {
        if val == 0 {
            self.a.vstore(true, self.slot(slot), Y_ZERO);
        } else {
            self.load_constant(Y_TEMP, val);
            self.a.vstore(true, self.slot(slot), Y_TEMP);
        }
    }

    fn set_slot_lane(&mut self, slot: usize, lane: usize, val: u64) {
        let rm = self.lane_slot(slot, lane);
        if val as i64 == val as i32 as i64 {
            self.a.store_imm(64, rm, val as i32);
        } else {
            self.a.constant(RAX, val);
            self.a.store(64, rm, RAX);
        }
    }

    fn set_slot_lane0(&mut self, slot: usize, val: u64) {
        self.set_slot_lane(slot, 0, val);
    }

    fn leave(&mut self, reason: Reason) {
        self.a.constant(RAX, reason as u64);
        self.a.jump_at(self.vt.exit);
    }

    // ---- Values and register allocation ----

    fn known(&self, val: Val) -> Option<u64> {
        let op = &self.block.ops[val as usize];
        (op.code == Code::Const).then_some(op.imm)
    }

    fn alive(&self, val: Val) -> bool { self.next[val as usize] != NEVER }

    fn dies(&self, val: Val) -> bool {
        self.info.uses(self.i).iter().find(|&&(v, _)| v == val).map_or(!self.alive(val), |&(_, next)| next == NEVER)
    }

    fn source(&self, val: Val) -> Src {
        if let Some(c) = self.known(val) { return Src::Const(c); }
        let place = self.places[val as usize];
        match place {
            Place { y, .. } if y != NONE => Src::Y(y),
            Place { spill, .. } if spill != NONE => Src::Spill(spill),
            Place { slot, .. } => {
                assert!(self.failed || slot != NONE, "value {val} of operation {} got lost", self.i);
                if slot == NONE { Src::Const(0) } else { Src::Slot(slot) }
            }
        }
    }

    fn fetch_raw(&mut self, dst: u8, from: Src) {
        match from {
            Src::Y(y) => if dst != y { self.a.vload(true, dst, Rm::R(y)); },
            Src::Spill(at) => self.a.vload(true, dst, self.spill_slot(at)),
            Src::Slot(slot) => self.a.vload(true, dst, self.slot(slot as usize)),
            Src::Const(c) => self.load_constant(dst, c),
        }
    }

    // Convert a mask in `src` into 0/1 in `dst`
    fn unmask(&mut self, dst: u8, src: u8, kind: MaskKind) {
        match kind {
            MaskKind::None => if dst != src { self.a.vload(true, dst, Rm::R(src)); },
            MaskKind::Direct => self.a.vshift(true, Shift::Shr, 64, dst, src, 63),
            MaskKind::Inverted => {
                let one = self.const_u64(1);
                self.a.vop(true, 0xD4, dst, src, one);
            }
        }
    }

    fn fetch_num(&mut self, dst: u8, from: Src, kind: MaskKind) {
        match (from, kind) {
            (Src::Y(y), _) => self.unmask(dst, y, kind),
            (_, MaskKind::None) => self.fetch_raw(dst, from),
            _ => {
                self.fetch_raw(dst, from);
                self.unmask(dst, dst, kind);
            }
        }
    }

    fn put_slot_src(&mut self, slot: usize, from: Src, kind: MaskKind) {
        match (from, kind) {
            (Src::Y(y), MaskKind::None) => self.a.vstore(true, self.slot(slot), y),
            (Src::Const(0), MaskKind::None) => self.a.vstore(true, self.slot(slot), Y_ZERO),
            _ => {
                self.fetch_num(Y_TEMP, from, kind);
                self.a.vstore(true, self.slot(slot), Y_TEMP);
            }
        }
    }

    fn release(&mut self, val: Val) {
        let place = std::mem::replace(&mut self.places[val as usize], NOWHERE);
        if place.y != NONE { self.y[place.y as usize] = NO_OPERAND; }
        if place.spill != NONE { self.spilled[place.spill as usize] = NO_OPERAND; }
        if place.slot != NONE { self.slots[place.slot as usize] = NO_OPERAND; }
    }

    fn new_spill(&mut self, val: Val) -> u8 {
        match self.spilled.iter().position(|&v| v == NO_OPERAND) {
            Some(at) => {
                self.spilled[at] = val;
                self.places[val as usize].spill = at as u8;
                at as u8
            }
            None => {
                self.failed = true;
                0
            }
        }
    }

    fn vacate_slot(&mut self, slot: usize) {
        let old = std::mem::replace(&mut self.slots[slot], NO_OPERAND);
        if old == NO_OPERAND { return; }
        let place = self.places[old as usize];
        if self.alive(old) && place.y == NONE && place.spill == NONE {
            let at = self.new_spill(old);
            self.a.vload(true, Y_TEMP, self.slot(slot));
            self.a.vstore(true, self.spill_slot(at), Y_TEMP);
        }
        self.places[old as usize].slot = NONE;
    }

    fn write_slot(&mut self, slot: usize, val: Val) {
        if !self.waiting.is_empty() { self.waiting.retain(|&(at, _)| at as usize != slot); }
        if self.slots[slot] == val { return; }
        self.vacate_slot(slot);
        let from = self.source(val);
        let kind = self.masks[val as usize];
        self.put_slot_src(slot, from, kind);
        if self.known(val).is_none() && kind == MaskKind::None && self.places[val as usize].slot == NONE && self.alive(val) {
            self.places[val as usize].slot = slot as u8;
            self.slots[slot] = val;
        }
    }

    fn save(&mut self, val: Val) {
        let place = self.places[val as usize];
        if self.known(val).is_some() || place.spill != NONE || place.slot != NONE { return; }
        let kind = self.masks[val as usize];
        let free = |slot: u8| {
            let old = self.slots[slot as usize];
            old == NO_OPERAND || !self.alive(old)
        };
        if kind == MaskKind::None {
            if let Some(&(slot, _)) = self.waiting.iter().find(|&&(slot, v)| v == val && free(slot)) {
                self.write_slot(slot as usize, val);
                return;
            }
        }
        let from = self.source(val);
        let at = self.new_spill(val);
        match from {
            Src::Y(y) => self.a.vstore(true, self.spill_slot(at), y),
            _ => {
                self.fetch_raw(Y_TEMP, from);
                self.a.vstore(true, self.spill_slot(at), Y_TEMP);
            }
        }
    }

    fn alloc_y(&mut self) -> u8 {
        let free = Y_POOL.clone().find(|&r| self.y[r as usize] == NO_OPERAND && self.lock_y >> r & 1 == 0);
        let Some(y) = free.or_else(|| {
            Y_POOL.filter(|&r| self.lock_y >> r & 1 == 0).max_by_key(|&r| self.next[self.y[r as usize] as usize])
        }) else {
            self.failed = true;
            return Y_TEMP;
        };
        let old = self.y[y as usize];
        if old != NO_OPERAND {
            self.save(old);
            self.places[old as usize].y = NONE;
            self.y[y as usize] = NO_OPERAND;
        }
        self.lock_y |= 1 << y;
        y
    }

    // Bring a value into a YMM register in its raw representation (mask stays mask)
    fn use_raw(&mut self, val: Val) -> u8 {
        if self.known(val) == Some(0) { return Y_ZERO; }
        let y = self.places[val as usize].y;
        if y != NONE {
            self.lock_y |= 1 << y;
            return y;
        }
        let from = self.source(val);
        let y = self.alloc_y();
        self.fetch_raw(y, from);
        if self.known(val).is_none() {
            self.y[y as usize] = val;
            self.places[val as usize].y = y;
        }
        y
    }

    // Bring a value into a YMM register as a numeric value (converting masks to 0/1)
    fn use_y(&mut self, val: Val) -> u8 {
        let kind = self.masks[val as usize];
        if kind == MaskKind::None { return self.use_raw(val); }
        let from = self.source(val);
        if let Src::Y(r) = from { self.lock_y |= 1 << r; }
        let y = self.alloc_y();
        self.fetch_num(y, from, kind);
        y
    }

    // Value as a register or memory operand for numeric operations
    fn use_rm(&mut self, val: Val) -> Rm {
        if let Some(c) = self.known(val) { return self.const_rm(c); }
        if self.masks[val as usize] == MaskKind::None && self.dies(val) {
            match self.source(val) {
                Src::Y(y) => {
                    self.lock_y |= 1 << y;
                    return Rm::R(y);
                }
                Src::Spill(at) => return self.spill_slot(at),
                Src::Slot(slot) => return self.slot(slot as usize),
                Src::Const(_) => unreachable!(),
            }
        }
        Rm::R(self.use_y(val))
    }

    fn define_y(&mut self, y: u8, kind: MaskKind) {
        let val = self.i as Val;
        if self.info.first_use[self.i] == NEVER { return; }
        self.y[y as usize] = val;
        self.places[self.i].y = y;
        self.masks[self.i] = kind;
    }

    fn exit_at(&mut self, pc: u64, finished: u32) -> Exit {
        let start = self.states.len() as u32;
        for at in 0..self.waiting.len() {
            let (slot, val) = self.waiting[at];
            let src = self.source(val);
            let kind = self.masks[val as usize];
            self.states.push((slot, src, kind));
        }
        Exit { pc, refund: self.block.insns - finished, start, end: self.states.len() as u32 }
    }

    fn retry(&mut self) -> Exit { self.exit_at(self.pc, self.done - 1) }

    // ---- Operations ----

    fn operation(&mut self, i: usize) {
        let op = self.block.ops[i];
        self.i = i;
        self.lock_y = 0;
        self.next[i] = self.info.first_use[i];
        match self.info.plan[i] {
            Plan::Skip | Plan::Fused => return,
            Plan::Alias => {
                let place = std::mem::replace(&mut self.places[op.a as usize], NOWHERE);
                let val = i as Val;
                if place.y != NONE { self.y[place.y as usize] = val; }
                if place.spill != NONE { self.spilled[place.spill as usize] = val; }
                if place.slot != NONE { self.slots[place.slot as usize] = val; }
                self.places[i] = place;
                self.masks[i] = self.masks[op.a as usize];
                self.next[op.a as usize] = NEVER;
                return;
            }
            Plan::Emit => {}
            Plan::Logged => unreachable!("vector code does not trace"),
        }
        self.emit(&op);
        for at in 0..self.info.uses(i).len() {
            let (val, next) = self.info.uses(i)[at];
            self.next[val as usize] = next;
            if next == NEVER { self.release(val); }
        }
        if !self.waiting.is_empty() {
            let mut expired = 0u128;
            for slot in self.info.expiries(i) { expired |= 1 << slot; }
            if expired != 0 { self.waiting.retain(|&(slot, _)| expired >> slot & 1 == 0); }
        }
    }

    // dst = low `w` bits of `src`
    fn truncate(&mut self, dst: u8, src: u8, w: u8) {
        match w {
            64 => if dst != src { self.a.vload(true, dst, Rm::R(src)); },
            32 => self.a.vpblendd(dst, src, Rm::R(Y_ZERO), 0xAA),
            8 | 16 => {
                let mask = self.const_u64(if w == 8 { 0xFF } else { 0xFFFF });
                self.a.vop(true, 0xDB, dst, src, mask);
            }
            _ => unreachable!("unexpected width {w}"),
        }
    }

    // dst = low `w` bits of `src` with their sign up to bit `to`
    fn sign_extend(&mut self, dst: u8, src: u8, w: u8, to: u8, already_truncated: bool) {
        if w >= to { return self.truncate(dst, src, to); }
        if w == 32 {
            // A signed product takes the low half of both factors
            let one = self.const_u64(1);
            return self.a.vop38(true, 0x28, dst, src, one);
        }
        let mut src = src;
        if !already_truncated {
            self.truncate(dst, src, w);
            src = dst;
        }
        let sign = self.const_u64(1u64 << (w - 1));
        self.a.vop(true, 0xEF, dst, src, sign);
        self.a.vop(true, 0xFB, dst, dst, sign);
        if to < 64 { self.truncate(dst, dst, to); }
    }

    fn emit(&mut self, op: &Op) {
        use Code::*;
        let w = op.w;
        match op.code {
            Const | Require => {}
            Get => {
                let slot = op.imm as usize;
                self.vacate_slot(slot);
                self.slots[slot] = self.i as Val;
                self.places[self.i].slot = slot as u8;
            }
            Insn => {
                self.pc = op.imm;
                self.done += 1;
                if profile::sampling() { self.marks.push((self.a.code.len() as u32, op.imm)); }
            }
            Set => {
                let slot = op.imm as usize;
                if slot == MODE {
                    self.mode = self.known(op.a);
                    self.mode_may_diverge = self.mode.is_none();
                }
                if slot == self.opts.sp {
                    self.sp_may_diverge = self.uniform[op.a as usize].is_none();
                }
                if self.info.waits[self.i] {
                    if !self.waiting.is_empty() { self.waiting.retain(|&(at, _)| at as usize != slot); }
                    self.waiting.push((slot as u8, op.a));
                    return;
                }
                if self.known(op.a).is_none() && !self.dies(op.a) && self.masks[op.a as usize] == MaskKind::None {
                    if let Src::Spill(_) | Src::Slot(_) = self.source(op.a) {
                        self.use_y(op.a);
                    }
                }
                self.write_slot(slot, op.a);
            }
            Add | Sub | And | Or | Xor => {
                let opcode = match op.code { Add => 0xD4, Sub => 0xFB, And => 0xDB, Or => 0xEB, _ => 0xEF };
                let (a, b) = (self.use_y(op.a), self.use_rm(op.b));
                let dst = self.alloc_y();
                self.a.vop(true, opcode, dst, a, b);
                if matches!(op.code, Add | Sub) { self.truncate(dst, dst, w); }
                self.define_y(dst, MaskKind::None);
            }
            Mul => self.mul(op),
            MulHU | MulHS => self.mul_high(op),
            DivU | DivS | RemU | RemS => self.eval_in_rust(op),
            Shl | Shr | Sar | Ror => self.shift(op),
            Bswap => self.bswap(op),
            Popcnt | Ctz | Clz => self.bit_count(op),
            Zext => {
                let a = self.use_y(op.a);
                let dst = self.alloc_y();
                self.truncate(dst, a, w);
                self.define_y(dst, MaskKind::None);
            }
            Sext => {
                let a = self.use_y(op.a);
                let dst = self.alloc_y();
                self.sign_extend(dst, a, w, op.imm as u8, false);
                self.define_y(dst, MaskKind::None);
            }
            Eq | Ne | LtU | LeU | LtS | LeS => {
                let dst = self.alloc_y();
                let inverted = self.emit_compare(op, dst);
                self.define_y(dst, if inverted { MaskKind::Inverted } else { MaskKind::Direct });
            }
            Select => {
                let b = self.use_y(op.b);
                let c = self.use_y(op.c);
                let dst = self.alloc_y();
                let (mask_reg, inverted) = self.eval_mask(op.a);
                if inverted {
                    self.a.vpblendvb(dst, b, Rm::R(c), mask_reg);
                } else {
                    self.a.vpblendvb(dst, c, Rm::R(b), mask_reg);
                }
                self.define_y(dst, MaskKind::None);
            }
            FAdd | FSub | FMul | FDiv | FSqrt | FMa | PFAdd | PFSub | PFMul | PFDiv => self.float(op),
            FEq | FLt | FLe | FUnordered => self.float_compare(op),
            FConvert => self.float_convert(op),
            FFromInt => self.float_from_int(op),
            FToInt => self.float_to_int(op),
            code if code.is_packed() => self.packed(op),
            Call => self.call_fn(op),
            Load => self.load(op),
            Store => self.store(op),
            Forget => self.forget(op),
            Helper => self.helper(op),
            Cover => self.cover(op),
            Branch | Leave => self.branch(op),
            Trap => self.trap(op),
            Jump => self.jump(op),
            JumpTo => self.jump_to(op),
            Exit if op.imm == Stop::HeapCall as u64 => self.heap_call(op),
            Exit => {
                let from = self.source(op.b);
                let kind = self.masks[op.b as usize];
                self.put_slot_src(EXIT_ARG, from, kind);
                self.set_slot_all(PC, self.pc);
                self.a.alu_imm(Alu::Add, 64, Rm::R(R15), 1);
                self.a.constant(RDX, op.imm);
                self.leave(Reason::Stop);
            }
            _ => unreachable!("{:?} belongs to packed operations", op.code),
        }
    }

    // ---- Floating point ----

    // Write the operands of the current operation to the log. The registers in
    // `from` hold them. This uses RAX and RCX.
    fn log(&mut self, from: [u8; 3]) {
        let Some(step) = self.steps[self.i] else { return };
        if step.part.is_none() && step.count == 0 && step.rows == [0; 3] { return; }
        self.a.load(64, RAX, self.slot(FP_LOG));
        let mut start = -(step.size as i32);
        if let Some(part) = step.part {
            start = 0;
            let (at, back) = (self.a.label(), self.a.label());
            self.a.alu(Alu::Cmp, 64, RAX, self.lane_slot(FP_LOG, 1));
            self.a.jump_if(Cond::Above, at);
            self.a.bind(back);
            self.cold.push(Cold::LogFull { at, back });
            self.a.constant(RCX, part as u64);
            self.a.store(64, mem(RAX, 0), RCX);
            self.a.lea(64, RCX, mem(RAX, step.size as i32));
            self.a.store(64, self.slot(FP_LOG), RCX);
        }
        if step.count != 0 { self.a.store_imm(32, mem(RAX, start + 8), step.count as i32); }
        for (row, y) in step.rows.into_iter().zip(from) {
            if row != 0 { self.a.vstore(true, mem(RAX, start + 32 * row as i32), y); }
        }
    }

    // The register that holds a number of `w` bits and zeros above it: `y`, or
    // `temp` if the value may have other bits there
    fn number(&mut self, val: Val, y: u8, w: u8, temp: u8) -> u8 {
        if w == 64 || y == Y_ZERO || self.info.widths[val as usize] <= 32 { return y; }
        self.truncate(temp, y, 32);
        temp
    }

    // Let Rust repeat the operation if any element of `bad` is not zero
    fn repeat_if(&mut self, op: &Op, bad: u8, dst: u8) {
        let operands = op.operands().map(|val| (val != NO_OPERAND).then(|| (self.source(val), self.masks[val as usize])));
        self.a.vptest(true, bad, Rm::R(bad));
        let (at, back) = (self.a.label(), self.a.label());
        self.a.jump_if(Cond::NotEqual, at);
        self.a.bind(back);
        let op = &self.block.ops[self.i] as *const Op as u64;
        self.cold.push(Cold::Float { at, back, op, operands, dst });
    }

    // Apply the guest's rule to results of `w` bits that are no number
    fn check_nan(&mut self, op: &Op, dst: u8, w: u8) {
        if op.imm & 0xFF == NAN_HOST { return; }
        self.a.vex_imm(if w == 64 { P66 } else { P0 }, M0F, false, true, 0xC2, Y_TEMP, dst, Rm::R(dst), 3);
        self.repeat_if(op, Y_TEMP, dst);
    }

    fn float(&mut self, op: &Op) {
        let pair = op.code.is_packed();
        let w = if pair { 32 } else { op.w };
        let prefix = if w == 64 { P66 } else { P0 };
        // Pairs fill their lanes
        let zeros = if pair { 64 } else { w };
        let ya = self.use_y(op.a);
        match op.code {
            Code::FSqrt => {
                let dst = self.alloc_y();
                self.log([ya; 3]);
                let a = self.number(op.a, ya, w, Y_TEMP);
                self.a.vex(prefix, M0F, false, true, 0x51, dst, 0, Rm::R(a));
                self.check_nan(op, dst, w);
                self.define_y(dst, MaskKind::None);
            }
            Code::FMa => {
                let (yb, yc) = (self.use_y(op.b), self.use_y(op.c));
                let dst = self.alloc_y();
                self.log([ya, yb, yc]);
                self.truncate(dst, ya, w);
                let (b, c) = (self.number(op.b, yb, w, Y_TEMP), self.number(op.c, yc, w, Y_TEMP2));
                self.a.vex(P66, M38, w == 64, true, 0xA8, dst, b, Rm::R(c));
                self.check_nan(op, dst, w);
                self.define_y(dst, MaskKind::None);
            }
            _ => {
                let yb = self.use_y(op.b);
                let dst = self.alloc_y();
                self.log([ya, yb, 0]);
                let (a, mut b) = (self.number(op.a, ya, zeros, Y_TEMP), self.number(op.b, yb, zeros, Y_TEMP2));
                if op.code == Code::FDiv && w == 32 {
                    // The unused halves must not divide by zero
                    let one = self.const_u64((1f32.to_bits() as u64) << 32);
                    self.a.vop(true, 0xEB, Y_TEMP2, b, one);
                    b = Y_TEMP2;
                }
                let opcode = match op.code {
                    Code::FAdd | Code::PFAdd => 0x58,
                    Code::FSub | Code::PFSub => 0x5C,
                    Code::FMul | Code::PFMul => 0x59,
                    _ => 0x5E,
                };
                self.a.vex(prefix, M0F, false, true, opcode, dst, a, Rm::R(b));
                // Zero minus zero gives a negative zero if the guest rounds down
                if op.code == Code::FSub { self.truncate(dst, dst, w); }
                self.check_nan(op, dst, w);
                self.define_y(dst, MaskKind::None);
            }
        }
    }

    fn float_compare(&mut self, op: &Op) {
        let w = op.w;
        let (ya, yb) = (self.use_y(op.a), self.use_y(op.b));
        let dst = self.alloc_y();
        self.log([ya, yb, 0]);
        let (a, b) = (self.number(op.a, ya, w, Y_TEMP), self.number(op.b, yb, w, Y_TEMP2));
        let signals = op.imm & 1 != 0;
        let predicate = match op.code {
            Code::FEq => if signals { 0x10 } else { 0x00 },
            Code::FLt => if signals { 0x01 } else { 0x11 },
            Code::FLe => if signals { 0x02 } else { 0x12 },
            _ => if signals { 0x13 } else { 0x03 },
        };
        self.a.vex_imm(if w == 64 { P66 } else { P0 }, M0F, false, true, 0xC2, dst, a, Rm::R(b), predicate);
        // Extend the mask to the whole lane
        if w == 32 { self.a.vex_imm(P66, M0F, false, true, 0x70, dst, 0, Rm::R(dst), 0xA0); }
        self.define_y(dst, MaskKind::Direct);
    }

    // Move the low half of each lane into the lower half of `dst`
    fn gather_halves(&mut self, dst: u8, src: u8) {
        self.a.vextracti128(Y_TEMP2, src);
        self.a.vex_imm(P0, M0F, false, false, 0xC6, dst, src, Rm::R(Y_TEMP2), 0x88);
    }

    // The opposite, with zeros in the upper halves
    fn spread_halves(&mut self, dst: u8, src: u8) {
        self.a.vop38(true, 0x35, dst, 0, Rm::R(src));
    }

    fn float_convert(&mut self, op: &Op) {
        let ya = self.use_y(op.a);
        let dst = self.alloc_y();
        self.log([ya; 3]);
        if op.w == 32 {
            self.gather_halves(Y_TEMP, ya);
            self.a.vex(P0, M0F, false, true, 0x5A, dst, 0, Rm::R(Y_TEMP));
        } else {
            self.a.vex(P66, M0F, false, true, 0x5A, Y_TEMP, 0, Rm::R(ya));
            self.spread_halves(dst, Y_TEMP);
        }
        self.check_nan(op, dst, 96 - op.w);
        self.define_y(dst, MaskKind::None);
    }

    fn float_from_int(&mut self, op: &Op) {
        let ya = self.use_y(op.a);
        let dst = self.alloc_y();
        self.log([ya; 3]);
        if op.w == 32 {
            self.gather_halves(Y_TEMP, ya);
            if op.imm == 64 {
                self.a.vex(PF3, M0F, false, true, 0xE6, dst, 0, Rm::R(Y_TEMP));
            } else {
                self.a.vex(P0, M0F, false, false, 0x5B, Y_TEMP, 0, Rm::R(Y_TEMP));
                self.spread_halves(dst, Y_TEMP);
            }
        } else {
            // AVX2 converts integers of 64 bits one at a time
            let prefix = if op.imm == 32 { PF3 } else { PF2 };
            self.a.vextracti128(Y_TEMP2, ya);
            for (half, into) in [(ya, dst), (Y_TEMP2, Y_TEMP2)] {
                self.a.vmov_to(64, Rm::R(RAX), half);
                self.a.vpextrq(Rm::R(RCX), half, 1);
                self.a.vex(prefix, M0F, true, false, 0x2A, into, Y_ZERO, Rm::R(RAX));
                self.a.vex(prefix, M0F, true, false, 0x2A, Y_TEMP, Y_ZERO, Rm::R(RCX));
                // Join the low halves of both
                self.a.vop(false, 0x6C, into, into, Rm::R(Y_TEMP));
            }
            self.a.vinserti128(dst, dst, Rm::R(Y_TEMP2), 1);
        }
        self.define_y(dst, MaskKind::None);
    }

    fn float_to_int(&mut self, op: &Op) {
        let ya = self.use_y(op.a);
        let dst = self.alloc_y();
        self.log([ya; 3]);
        let (to, rounds) = (op.imm as u8, op.imm & INT_ROUND != 0);
        if to == 32 {
            if op.w == 64 {
                self.a.vex(if rounds { PF2 } else { P66 }, M0F, false, true, 0xE6, Y_TEMP, 0, Rm::R(ya));
            } else {
                self.gather_halves(Y_TEMP, ya);
                self.a.vex(if rounds { P66 } else { PF3 }, M0F, false, false, 0x5B, Y_TEMP, 0, Rm::R(Y_TEMP));
            }
            self.spread_halves(dst, Y_TEMP);
        } else {
            let prefix = if op.w == 32 { PF3 } else { PF2 };
            let opcode = if rounds { 0x2D } else { 0x2C };
            self.a.vextracti128(Y_TEMP2, ya);
            for (half, into) in [(ya, dst), (Y_TEMP2, Y_TEMP2)] {
                self.a.vop(false, 0x6D, Y_TEMP, half, Rm::R(half));
                self.a.vex(prefix, M0F, true, false, opcode, RAX, 0, Rm::R(half));
                self.a.vex(prefix, M0F, true, false, opcode, RCX, 0, Rm::R(Y_TEMP));
                self.a.vmov_from(64, into, Rm::R(RAX));
                self.a.vpinsrq(into, into, Rm::R(RCX), 1);
            }
            self.a.vinserti128(dst, dst, Rm::R(Y_TEMP2), 1);
        }
        if op.imm & 0xFF00 != INT_HOST {
            // The host gives the smallest integer for everything out of range
            let lowest = self.const_u64(1 << (to - 1));
            self.a.vop38(true, 0x29, Y_TEMP, dst, lowest);
            self.repeat_if(op, Y_TEMP, dst);
        }
        self.define_y(dst, MaskKind::None);
    }

    fn mul(&mut self, op: &Op) {
        let w = op.w;
        if w <= 32 {
            let a = self.use_y(op.a);
            let b = self.use_rm(op.b);
            let dst = self.alloc_y();
            self.a.vop(true, 0xF4, dst, a, b);
            self.truncate(dst, dst, w);
            self.define_y(dst, MaskKind::None);
            return;
        }
        if let Some(c) = self.known(op.b).filter(|&c| c >> 32 == 0) {
            let ya = self.use_y(op.a);
            let b_rm = self.const_rm(c);
            let dst = self.alloc_y();
            self.a.vshift(true, Shift::Shr, 64, Y_TEMP, ya, 32);
            self.a.vop(true, 0xF4, Y_TEMP, Y_TEMP, b_rm);
            self.a.vshift(true, Shift::Shl, 64, Y_TEMP, Y_TEMP, 32);
            self.a.vop(true, 0xF4, dst, ya, b_rm);
            self.a.vop(true, 0xD4, dst, dst, Rm::R(Y_TEMP));
            self.define_y(dst, MaskKind::None);
            return;
        }
        let ya = self.use_y(op.a);
        let yb = self.use_y(op.b);
        let dst = self.alloc_y();
        self.a.vshift(true, Shift::Shr, 64, Y_TEMP, ya, 32);
        self.a.vshift(true, Shift::Shr, 64, Y_TEMP2, yb, 32);
        self.a.vop(true, 0xF4, Y_TEMP, Y_TEMP, Rm::R(yb));
        self.a.vop(true, 0xF4, Y_TEMP2, Y_TEMP2, Rm::R(ya));
        self.a.vop(true, 0xD4, Y_TEMP, Y_TEMP, Rm::R(Y_TEMP2));
        self.a.vshift(true, Shift::Shl, 64, Y_TEMP, Y_TEMP, 32);
        self.a.vop(true, 0xF4, dst, ya, Rm::R(yb));
        self.a.vop(true, 0xD4, dst, dst, Rm::R(Y_TEMP));
        self.define_y(dst, MaskKind::None);
    }

    fn mul_high(&mut self, op: &Op) {
        let w = op.w;
        let signed = op.code == Code::MulHS;
        if !signed && w <= 32 {
            let ya = self.use_y(op.a);
            let rb = self.use_rm(op.b);
            let dst = self.alloc_y();
            self.a.vop(true, 0xF4, dst, ya, rb);
            self.a.vshift(true, Shift::Shr, 64, dst, dst, w);
            self.define_y(dst, MaskKind::None);
            return;
        }
        if signed && w == 32 {
            let ya = self.use_y(op.a);
            let rb = self.use_rm(op.b);
            let dst = self.alloc_y();
            self.a.vop38(true, 0x28, dst, ya, rb);
            self.a.vshift(true, Shift::Shr, 64, dst, dst, 32);
            self.define_y(dst, MaskKind::None);
            return;
        }
        if signed && w < 32 {
            let ya = self.use_y(op.a);
            let yb = self.use_y(op.b);
            let dst = self.alloc_y();
            let shift = 32 - w;
            self.a.vshift(true, Shift::Shl, 64, Y_TEMP, ya, shift);
            self.a.vshift(true, Shift::Sar, 32, Y_TEMP, Y_TEMP, shift);
            self.a.vshift(true, Shift::Shl, 64, Y_TEMP2, yb, shift);
            self.a.vshift(true, Shift::Sar, 32, Y_TEMP2, Y_TEMP2, shift);
            self.a.vop38(true, 0x28, dst, Y_TEMP, Rm::R(Y_TEMP2));
            self.a.vshift(true, Shift::Shr, 64, dst, dst, w);
            self.truncate(dst, dst, w);
            self.define_y(dst, MaskKind::None);
            return;
        }
        // 64x64 -> upper 64 bits from four unsigned 32x32 products, arranged so
        // no intermediate addition can overflow 64 bits
        let ya = self.use_y(op.a);
        let yb = self.use_y(op.b);
        let dst = self.alloc_y();
        self.a.vop(true, 0xF4, dst, ya, Rm::R(yb));                 // p00
        self.a.vshift(true, Shift::Shr, 64, dst, dst, 32);          // p00 >> 32
        self.a.vshift(true, Shift::Shr, 64, Y_TEMP, yb, 32);        // b1
        self.a.vop(true, 0xF4, Y_TEMP2, ya, Rm::R(Y_TEMP));         // p01 = a0 * b1
        self.a.vop(true, 0xD4, dst, dst, Rm::R(Y_TEMP2));           // mid1 = p01 + (p00 >> 32)
        self.a.vpblendd(Y_TEMP, dst, Rm::R(Y_ZERO), 0xAA);          // mid1_lo
        self.a.vshift(true, Shift::Shr, 64, dst, dst, 32);          // mid1_hi
        self.a.vshift(true, Shift::Shr, 64, Y_TEMP2, ya, 32);       // a1
        self.a.vop(true, 0xF4, Y_TEMP2, Y_TEMP2, Rm::R(yb));        // p10 = a1 * b0
        self.a.vop(true, 0xD4, Y_TEMP, Y_TEMP, Rm::R(Y_TEMP2));     // mid2 = p10 + mid1_lo
        self.a.vshift(true, Shift::Shr, 64, Y_TEMP, Y_TEMP, 32);    // mid2 >> 32
        self.a.vop(true, 0xD4, dst, dst, Rm::R(Y_TEMP));            // mid1_hi + (mid2 >> 32)
        self.a.vshift(true, Shift::Shr, 64, Y_TEMP, ya, 32);        // a1
        self.a.vshift(true, Shift::Shr, 64, Y_TEMP2, yb, 32);       // b1
        self.a.vop(true, 0xF4, Y_TEMP, Y_TEMP, Rm::R(Y_TEMP2));     // p11 = a1 * b1
        self.a.vop(true, 0xD4, dst, dst, Rm::R(Y_TEMP));            // unsigned hi
        if signed {
            self.a.vop38(true, 0x37, Y_TEMP, Y_ZERO, Rm::R(ya));
            self.a.vop(true, 0xDB, Y_TEMP, Y_TEMP, Rm::R(yb));
            self.a.vop(true, 0xFB, dst, dst, Rm::R(Y_TEMP));
            self.a.vop38(true, 0x37, Y_TEMP, Y_ZERO, Rm::R(yb));
            self.a.vop(true, 0xDB, Y_TEMP, Y_TEMP, Rm::R(ya));
            self.a.vop(true, 0xFB, dst, dst, Rm::R(Y_TEMP));
        }
        self.define_y(dst, MaskKind::None);
    }

    fn shift(&mut self, op: &Op) {
        let w = op.w;
        let ya = self.use_y(op.a);
        if let Some(c) = self.known(op.b) {
            let n = (c as u8) & (w - 1);
            let dst = self.alloc_y();
            match op.code {
                Code::Shl => {
                    if n == 0 {
                        if dst != ya { self.a.vload(true, dst, Rm::R(ya)); }
                    } else {
                        self.a.vshift(true, Shift::Shl, 64, dst, ya, n);
                    }
                    self.truncate(dst, dst, w);
                }
                Code::Shr => {
                    if n == 0 {
                        if dst != ya { self.a.vload(true, dst, Rm::R(ya)); }
                    } else {
                        self.a.vshift(true, Shift::Shr, 64, dst, ya, n);
                    }
                }
                Code::Sar if w == 32 => {
                    if n == 0 {
                        if dst != ya { self.a.vload(true, dst, Rm::R(ya)); }
                    } else {
                        self.a.vshift(true, Shift::Sar, 32, dst, ya, n);
                    }
                }
                Code::Sar if w < 32 => {
                    let s = 32 - w;
                    self.a.vshift(true, Shift::Shl, 64, dst, ya, s);
                    self.a.vshift(true, Shift::Sar, 32, dst, dst, s + n);
                    self.truncate(dst, dst, w);
                }
                Code::Sar => {
                    if n == 0 {
                        if dst != ya { self.a.vload(true, dst, Rm::R(ya)); }
                    } else {
                        self.a.vop38(true, 0x37, Y_TEMP, Y_ZERO, Rm::R(ya));
                        self.a.vop(true, 0xEF, dst, ya, Rm::R(Y_TEMP));
                        self.a.vshift(true, Shift::Shr, 64, dst, dst, n);
                        self.a.vop(true, 0xEF, dst, dst, Rm::R(Y_TEMP));
                    }
                }
                Code::Ror => {
                    if n == 0 {
                        if dst != ya { self.a.vload(true, dst, Rm::R(ya)); }
                    } else {
                        self.a.vshift(true, Shift::Shr, 64, Y_TEMP, ya, n);
                        self.a.vshift(true, Shift::Shl, 64, dst, ya, w - n);
                        self.a.vop(true, 0xEB, dst, dst, Rm::R(Y_TEMP));
                        self.truncate(dst, dst, w);
                    }
                }
                _ => unreachable!(),
            }
            self.define_y(dst, MaskKind::None);
            return;
        }
        let yb = self.use_y(op.b);
        let dst = self.alloc_y();
        let mask = self.const_u64(w as u64 - 1);
        match op.code {
            Code::Shl => {
                self.a.vop(true, 0xDB, Y_TEMP, yb, mask);
                self.a.vpsllvq(dst, ya, Rm::R(Y_TEMP));
                self.truncate(dst, dst, w);
            }
            Code::Shr => {
                self.a.vop(true, 0xDB, Y_TEMP, yb, mask);
                self.a.vpsrlvq(dst, ya, Rm::R(Y_TEMP));
            }
            Code::Sar if w == 32 => {
                self.a.vop(true, 0xDB, Y_TEMP, yb, mask);
                self.a.vpsravd(dst, ya, Rm::R(Y_TEMP));
            }
            Code::Sar if w < 32 => {
                let s = 32 - w;
                self.a.vshift(true, Shift::Shl, 64, Y_TEMP2, ya, s);
                self.a.vshift(true, Shift::Sar, 32, Y_TEMP2, Y_TEMP2, s);
                self.a.vop(true, 0xDB, Y_TEMP, yb, mask);
                self.a.vpsravd(dst, Y_TEMP2, Rm::R(Y_TEMP));
                self.truncate(dst, dst, w);
            }
            Code::Sar => {
                self.a.vop38(true, 0x37, Y_TEMP, Y_ZERO, Rm::R(ya));
                self.a.vop(true, 0xEF, dst, ya, Rm::R(Y_TEMP));
                self.a.vop(true, 0xDB, Y_TEMP2, yb, mask);
                self.a.vpsrlvq(dst, dst, Rm::R(Y_TEMP2));
                self.a.vop(true, 0xEF, dst, dst, Rm::R(Y_TEMP));
            }
            Code::Ror => {
                let cw = self.const_u64(w as u64);
                self.a.vop(true, 0xDB, Y_TEMP, yb, mask);
                self.a.vpsrlvq(dst, ya, Rm::R(Y_TEMP));
                self.a.vload(true, Y_TEMP2, cw);
                self.a.vop(true, 0xFB, Y_TEMP2, Y_TEMP2, Rm::R(Y_TEMP));
                self.a.vpsllvq(Y_TEMP2, ya, Rm::R(Y_TEMP2));
                self.a.vop(true, 0xEB, dst, dst, Rm::R(Y_TEMP2));
                self.truncate(dst, dst, w);
            }
            _ => unreachable!(),
        }
        self.define_y(dst, MaskKind::None);
    }

    fn bswap(&mut self, op: &Op) {
        let ya = self.use_y(op.a);
        let dst = self.alloc_y();
        let row = match op.w {
            8 => {
                if dst != ya { self.a.vload(true, dst, Rm::R(ya)); }
                self.define_y(dst, MaskKind::None);
                return;
            }
            16 => [0x8080_8080_8080_0001, 0x8080_8080_8080_0809, 0x8080_8080_8080_0001, 0x8080_8080_8080_0809],
            32 => [0x8080_8080_0001_0203, 0x8080_8080_0809_0A0B, 0x8080_8080_0001_0203, 0x8080_8080_0809_0A0B],
            _ => [0x0001_0203_0405_0607, 0x0809_0A0B_0C0D_0E0F, 0x0001_0203_0405_0607, 0x0809_0A0B_0C0D_0E0F],
        };
        let mask = self.const_row(row);
        self.a.vop38(true, 0x00, dst, ya, mask);
        self.define_y(dst, MaskKind::None);
    }

    fn emit_popcnt(&mut self, dst: u8, src: u8) {
        let nib = self.const_u64(0x0F0F_0F0F_0F0F_0F0F);
        let lut = self.const_row([
            0x0302_0201_0201_0100, 0x0403_0302_0302_0201,
            0x0302_0201_0201_0100, 0x0403_0302_0302_0201,
        ]);
        self.a.vop(true, 0xDB, Y_TEMP, src, nib);
        self.a.vshift(true, Shift::Shr, 64, Y_TEMP2, src, 4);
        self.a.vop(true, 0xDB, Y_TEMP2, Y_TEMP2, nib);
        self.a.vload(true, dst, lut);
        self.a.vop38(true, 0x00, Y_TEMP, dst, Rm::R(Y_TEMP));
        self.a.vop38(true, 0x00, Y_TEMP2, dst, Rm::R(Y_TEMP2));
        self.a.vop(true, 0xFC, dst, Y_TEMP, Rm::R(Y_TEMP2));
        self.a.vop(true, 0xF6, dst, dst, Rm::R(Y_ZERO));
    }

    fn bit_count(&mut self, op: &Op) {
        let w = op.w;
        let ya = self.use_y(op.a);
        let dst = self.alloc_y();
        match op.code {
            Code::Popcnt => self.emit_popcnt(dst, ya),
            Code::Ctz => {
                if w < 64 {
                    let marker = self.const_u64(1u64 << w);
                    self.a.vop(true, 0xEB, dst, ya, marker);
                } else if dst != ya {
                    self.a.vload(true, dst, Rm::R(ya));
                }
                let one = self.const_u64(1);
                self.a.vop(true, 0xFB, Y_TEMP, dst, one);
                self.a.vop(true, 0xDF, dst, dst, Rm::R(Y_TEMP));
                self.emit_popcnt(dst, dst);
            }
            Code::Clz => {
                self.a.vshift(true, Shift::Shr, 64, Y_TEMP, ya, 1);
                self.a.vop(true, 0xEB, dst, ya, Rm::R(Y_TEMP));
                for s in [2u8, 4, 8, 16, 32] {
                    if s < w {
                        self.a.vshift(true, Shift::Shr, 64, Y_TEMP, dst, s);
                        self.a.vop(true, 0xEB, dst, dst, Rm::R(Y_TEMP));
                    }
                }
                self.emit_popcnt(dst, dst);
                let cw = self.const_u64(w as u64);
                self.a.vload(true, Y_TEMP, cw);
                self.a.vop(true, 0xFB, dst, Y_TEMP, Rm::R(dst));
            }
            _ => unreachable!(),
        }
        self.define_y(dst, MaskKind::None);
    }

    fn packed(&mut self, op: &Op) {
        use Code::*;
        let w = op.w;
        let size = w.trailing_zeros() as usize - 3;
        const NO: (u8, bool) = (0, false);
        let opcode = match op.code {
            PAdd => [0xFC, 0xFD, 0xFE, 0xD4].map(|o| (o, false))[size],
            PSub => [0xF8, 0xF9, 0xFA, 0xFB].map(|o| (o, false))[size],
            PMul => [NO, (0xD5, false), (0x40, true), NO][size],
            PEq => [(0x74, false), (0x75, false), (0x76, false), (0x29, true)][size],
            PGtS => [(0x64, false), (0x65, false), (0x66, false), (0x37, true)][size],
            PMinU => [(0xDA, false), (0x3A, true), (0x3B, true), NO][size],
            PMaxU => [(0xDE, false), (0x3E, true), (0x3F, true), NO][size],
            PMinS => [(0x38, true), (0xEA, false), (0x39, true), NO][size],
            PMaxS => [(0x3C, true), (0xEE, false), (0x3D, true), NO][size],
            _ => NO,
        };
        if opcode != NO {
            let ya = self.use_y(op.a);
            let rb = self.use_rm(op.b);
            let dst = self.alloc_y();
            if opcode.1 { self.a.vop38(true, opcode.0, dst, ya, rb) } else { self.a.vop(true, opcode.0, dst, ya, rb) }
            self.define_y(dst, MaskKind::None);
            return;
        }
        match op.code {
            PShl | PShr | PSar if w >= 16 && (w < 64 || op.code != PSar) => {
                let ya = self.use_y(op.a);
                let dst = self.alloc_y();
                let kind = match op.code { PShl => Shift::Shl, PShr => Shift::Shr, _ => Shift::Sar };
                self.a.vshift(true, kind, w, dst, ya, op.imm as u8);
                self.define_y(dst, MaskKind::None);
            }
            PZipLow | PZipHigh if w < 64 => {
                let base = if op.code == PZipHigh { 4u8 } else { 0u8 };
                let bytes = w / 8;
                let build = |shift_out: u8| -> [u64; 4] {
                    let mut m = [0x80u8; 32];
                    for half in 0..2 {
                        for lane_in_half in 0..2 {
                            let lo = lane_in_half * 8;
                            for i in 0..(4 / bytes) {
                                for b in 0..bytes {
                                    let dst_byte = (2 * i * bytes + shift_out + b) as usize;
                                    let src_byte = lo as u8 + base + i * bytes + b;
                                    m[half * 16 + lo + dst_byte] = src_byte;
                                }
                            }
                        }
                    }
                    std::array::from_fn(|k| u64::from_le_bytes(m[k * 8..k * 8 + 8].try_into().unwrap()))
                };
                let mask_a = self.const_row(build(0));
                let mask_b = self.const_row(build(bytes));
                let ya = self.use_y(op.a);
                let yb = self.use_y(op.b);
                let dst = self.alloc_y();
                self.a.vop38(true, 0x00, Y_TEMP, ya, mask_a);
                self.a.vop38(true, 0x00, dst, yb, mask_b);
                self.a.vop(true, 0xEB, dst, dst, Rm::R(Y_TEMP));
                self.define_y(dst, MaskKind::None);
            }
            PMask => {
                let ya = self.use_y(op.a);
                let dst = self.alloc_y();
                match w {
                    8 => {
                        self.a.vpmovmskb(RAX, ya);
                        self.a.vmov_from(32, dst, Rm::R(RAX));
                        self.a.vpmovzxbq(dst, Rm::R(dst));
                    }
                    16 => {
                        self.a.vpmovmskb(RAX, ya);
                        self.a.constant(RCX, 0xAAAA_AAAA);
                        self.a.pext(32, RAX, RAX, Rm::R(RCX));
                        self.a.constant(RCX, 0x0F0F_0F0F);
                        self.a.pdep(32, RAX, RAX, Rm::R(RCX));
                        self.a.vmov_from(32, dst, Rm::R(RAX));
                        self.a.vpmovzxbq(dst, Rm::R(dst));
                    }
                    32 => {
                        self.a.vmovmskps(RAX, ya);
                        self.a.constant(RCX, 0x0303_0303);
                        self.a.pdep(32, RAX, RAX, Rm::R(RCX));
                        self.a.vmov_from(32, dst, Rm::R(RAX));
                        self.a.vpmovzxbq(dst, Rm::R(dst));
                    }
                    _ => self.a.vshift(true, Shift::Shr, 64, dst, ya, 63),
                }
                self.define_y(dst, MaskKind::None);
            }
            _ => self.eval_in_rust(op),
        }
    }

    fn write_args(&mut self, operands: [Val; 3]) {
        for (at, val) in operands.into_iter().enumerate() {
            if val == NO_OPERAND { continue; }
            let from = self.source(val);
            let kind = self.masks[val as usize];
            self.put_slot_src(ARGS + at, from, kind);
        }
    }

    fn eval_in_rust(&mut self, op: &Op) {
        self.write_args(op.operands());
        let dst = self.alloc_y();
        self.a.constant(RAX, &self.block.ops[self.i] as *const Op as u64);
        self.a.call_at(self.vt.eval);
        self.a.vload(true, dst, self.slot(ARGS + 3));
        self.define_y(dst, MaskKind::None);
    }

    fn call_fn(&mut self, op: &Op) {
        self.write_args([op.a, op.b, op.c]);
        let dst = self.alloc_y();
        self.a.constant(RAX, op.imm);
        self.a.call_at(if op.w == 1 { self.vt.call_float } else { self.vt.call });
        self.a.vload(true, dst, self.slot(ARGS + 3));
        self.define_y(dst, MaskKind::None);
    }

    fn forget(&mut self, op: &Op) {
        if !self.opts.forgets { return; }
        if let (Some(ua), Some(ub)) = (self.uniform[op.a as usize], self.uniform[op.b as usize]) {
            self.emit_uniform_addr(ua, RAX);
            self.emit_uniform_addr(ub, RDX);
            let (start, end) = (op.imm & 0xFFFF_FFFF, op.imm >> 32);
            if start != 0 { self.a.lea(64, RAX, mem(RAX, start as i32)); }
            if end != 0 { self.a.lea(64, RDX, mem(RDX, -(end as i32))); }
            self.a.call_at(self.vt.forget);
        } else {
            self.write_args([op.a, op.b, NO_OPERAND]);
            self.a.constant(RAX, op.imm);
            self.a.call_at(self.vt.forget_each);
        }
    }

    fn trap(&mut self, op: &Op) {
        let (mask_reg, inverted) = self.eval_mask(op.a);
        let retry = self.retry();
        let at = self.a.label();
        self.a.vmovmskpd(RAX, mask_reg);
        if inverted {
            self.a.alu_imm(Alu::Cmp, 32, Rm::R(RAX), 15);
            self.a.jump_if(Cond::NotEqual, at);
        } else {
            self.a.test(32, Rm::R(RAX), RAX);
            self.a.jump_if(Cond::NotEqual, at);
        }
        self.cold.push(Cold::Trap { at, retry });
    }

    fn jump_to(&mut self, op: &Op) {
        let target = self.use_y(op.a);
        self.a.vstore(true, self.slot(PC), target);
        self.set_slot_all(JUMP_SOURCE, self.pc);
        let split = self.a.label();
        self.a.vpbroadcastq(Y_TEMP, Rm::R(target));
        self.a.vop38(true, 0x29, Y_TEMP, Y_TEMP, Rm::R(target));
        self.a.vmovmskpd(RAX, Y_TEMP);
        self.a.alu_imm(Alu::Cmp, 32, Rm::R(RAX), 15);
        self.a.jump_if(Cond::NotEqual, split);
        self.a.vmov_to(64, Rm::R(R8), target);
        if self.opts.edges {
            self.a.constant(RCX, self.pc.rotate_left(32));
            self.a.alu(Alu::Xor, 64, RCX, Rm::R(R8));
            self.a.constant(RAX, EDGE_FACTOR);
            self.a.imul(64, RCX, Rm::R(RAX));
            self.a.shift_imm(Shift::Shr, 64, Rm::R(RCX), EDGE_SHIFT);
            self.count_row(indexed(RBP, RCX, 4, ROW_COUNTS_OFFSET), None, Rm::At(self.vt.minus_one));
        }
        let plain_split = (self.sp_may_diverge || (self.mode_may_diverge && self.opts.has_modes)).then(|| self.a.label());
        if self.sp_may_diverge { self.check_agreement(self.opts.sp, plain_split.unwrap()); }
        if self.mode_may_diverge && self.opts.has_modes { self.check_agreement(MODE, plain_split.unwrap()); }
        if self.opts.has_modes {
            self.a.jump_at(self.vt.dispatch);
        } else {
            emit_dispatch(self.a, self.opts, R8);
        }
        if let Some(lbl) = plain_split {
            self.a.bind(lbl);
            self.a.constant(RDX, 0);
            self.leave(Reason::Split);
        }
        self.a.bind(split);
        self.set_slot_lane0(EXIT_ARG, self.pc);
        self.a.constant(RDX, 2);
        self.leave(Reason::Split);
    }

    fn helper(&mut self, op: &Op) {
        let helper = &self.block.helpers[op.imm as usize];
        for slot in (0..SLOTS).filter(|slot| helper.writes >> slot & 1 != 0) { self.vacate_slot(slot); }
        debug_assert!(self.waiting.is_empty());
        self.set_slot_all(PC, self.pc);
        let following = self.block.ops[self.i + 1];
        let (next_pc, next_mode) = match following.code {
            Code::Insn => (following.imm, self.mode),
            Code::Jump if following.c as u64 != KEEP_MODE => (following.imm, Some(following.c as u64)),
            Code::Jump => (following.imm, None),
            _ => unreachable!("Helper followed by JumpTo should have been rejected"),
        };
        let failed = self.block.insns - (self.done - 1);
        let done_refund = self.block.insns - self.done;
        self.a.constant(RAX, helper as *const Helper as u64);
        self.a.lea(64, RDX, mem(R15, failed as i32));
        self.a.call_at(self.vt.helper);
        self.a.test(32, Rm::R(RAX), RAX);
        let at = self.a.label();
        self.a.jump_if(Cond::NotEqual, at);
        self.cold.push(Cold::Helper { at, next_pc, fail_pc: self.pc, next_mode, done_refund });
        if helper.writes >> self.opts.sp & 1 != 0 { self.sp_may_diverge = true; }
        if helper.writes >> MODE & 1 != 0 {
            self.mode = None;
            self.mode_may_diverge = true;
        }
    }

    fn heap_call(&mut self, op: &Op) {
        let call = self.known(op.b).expect("the lifter names the allocation function");
        debug_assert!(self.waiting.is_empty());
        self.set_slot_all(PC, self.pc);
        self.a.constant(RAX, call);
        self.a.lea(64, RDX, mem(R15, 1));
        self.a.call_at(self.vt.heap);
        self.a.test(32, Rm::R(RAX), RAX);
        let unusual = self.a.label();
        let split = self.a.label();
        self.a.jump_if(Cond::NotEqual, unusual);
        self.check_agreement(PC, split);
        self.check_agreement(self.opts.sp, split);
        if self.opts.has_modes { self.check_agreement(MODE, split); }
        self.a.jump_at(self.vt.dispatch);
        self.a.bind(split);
        self.a.constant(RDX, 0);
        self.leave(Reason::Split);
        self.a.bind(unusual);
        self.a.constant(RDX, 1);
        self.leave(Reason::Helpers);
    }

    fn mode_changed(&self, mode: u64) -> bool { self.opts.has_modes && mode != self.block.mode }

    // Compute a comparison mask into `dst`; returns true if the mask is inverted
    fn emit_compare(&mut self, op: &Op, dst: u8) -> bool {
        use Code::*;
        let w = op.w;
        match op.code {
            Eq | Ne => {
                let a = self.use_y(op.a);
                let b = self.use_rm(op.b);
                self.a.vop38(true, 0x29, dst, a, b);
                op.code == Ne
            }
            LtU | LeU if w < 64 => {
                let (first, second, inv) = if op.code == LtU { (op.b, op.a, false) } else { (op.a, op.b, true) };
                let x = self.use_y(first);
                let y = self.use_rm(second);
                self.a.vop38(true, 0x37, dst, x, y);
                inv
            }
            LtU | LeU => {
                // 64-bit unsigned: flip the sign bit of both operands
                let (first, second, inv) = if op.code == LtU { (op.b, op.a, false) } else { (op.a, op.b, true) };
                let sign = 1u64 << 63;
                let x = match self.known(first) {
                    Some(c) => {
                        let lbl = self.const_u64(c ^ sign);
                        self.a.vload(true, Y_TEMP, lbl);
                        Y_TEMP
                    }
                    None => {
                        let r = self.use_y(first);
                        let lbl = self.const_u64(sign);
                        self.a.vop(true, 0xEF, Y_TEMP, r, lbl);
                        Y_TEMP
                    }
                };
                let y_rm = match self.known(second) {
                    Some(c) => self.const_rm(c ^ sign),
                    None => {
                        let r = self.use_y(second);
                        let lbl = self.const_u64(sign);
                        self.a.vop(true, 0xEF, Y_TEMP2, r, lbl);
                        Rm::R(Y_TEMP2)
                    }
                };
                self.a.vop38(true, 0x37, dst, x, y_rm);
                inv
            }
            LtS | LeS if w == 64 => {
                let (first, second, inv) = if op.code == LtS { (op.b, op.a, false) } else { (op.a, op.b, true) };
                let x = self.use_y(first);
                let y = self.use_rm(second);
                self.a.vop38(true, 0x37, dst, x, y);
                inv
            }
            LtS | LeS => {
                // Signed below 64 bits: shift both left by 64 - w
                let shift = 64 - w;
                let (first, second, inv) = if op.code == LtS { (op.b, op.a, false) } else { (op.a, op.b, true) };
                let x = match self.known(first) {
                    Some(c) => {
                        let rm = self.const_rm(c << shift);
                        self.a.vload(true, Y_TEMP, rm);
                        Y_TEMP
                    }
                    None => {
                        let r = self.use_y(first);
                        self.a.vshift(true, Shift::Shl, 64, Y_TEMP, r, shift);
                        Y_TEMP
                    }
                };
                let y_rm = match self.known(second) {
                    Some(c) => self.const_rm(c << shift),
                    None => {
                        let r = self.use_y(second);
                        self.a.vshift(true, Shift::Shl, 64, Y_TEMP2, r, shift);
                        Rm::R(Y_TEMP2)
                    }
                };
                self.a.vop38(true, 0x37, dst, x, y_rm);
                inv
            }
            _ => unreachable!(),
        }
    }

    // Evaluate a truth value into a YMM mask (in `0..13` or `Y_TEMP`) and report if inverted
    fn eval_mask(&mut self, val: Val) -> (u8, bool) {
        if self.info.plan[val as usize] == Plan::Fused {
            let op = self.block.ops[val as usize];
            let inv = self.emit_compare(&op, Y_TEMP);
            return (Y_TEMP, inv);
        }
        match self.masks[val as usize] {
            MaskKind::Direct => (self.use_raw(val), false),
            MaskKind::Inverted => (self.use_raw(val), true),
            MaskKind::None => {
                let y = self.use_raw(val);
                self.a.vop38(true, 0x29, Y_TEMP, y, Rm::R(Y_ZERO));
                (Y_TEMP, true)
            }
        }
    }

    // ---- Memory ----

    fn emit_uniform_addr(&mut self, u: Uniform, dst: u8) {
        match u {
            Uniform::Const(c) => self.a.constant(dst, c),
            Uniform::Sp { off, wrap32 } => {
                let w = if wrap32 { 32 } else { 64 };
                if off == 0 {
                    self.a.load(w, dst, Rm::R(RBX));
                } else if let Ok(disp) = i32::try_from(off) {
                    self.a.lea(w, dst, mem(RBX, disp));
                } else {
                    self.a.constant(dst, off as u64);
                    self.a.alu(Alu::Add, w, dst, Rm::R(RBX));
                }
            }
        }
    }

    // Compute a fused `Add` into `dst` (vector)
    fn emit_fused_add(&mut self, a: Val, b: Val, w: u8, dst: u8) {
        let ya = self.use_y(a);
        let rb = self.use_rm(b);
        self.a.vop(true, 0xD4, dst, ya, rb);
        self.truncate(dst, dst, w);
    }

    // Find out how to get at an address. This allocates registers, so it comes
    // before the record of the exit state.
    fn target(&mut self, val: Val) -> Target {
        if let Some(u) = self.uniform[val as usize] {
            self.emit_uniform_addr(u, RAX);
            return Target::Uniform;
        }
        let base = base_of(self.block, self.info, self.opts, val).filter(|base| self.shared[base.val as usize] > 1);
        let fused = self.info.plan[val as usize] == Plan::Fused;
        let add = self.block.ops[val as usize];
        if let Some(base) = base {
            let plain = self.masks[if fused { add.a } else { val } as usize] == MaskKind::None;
            if let (Some(at), true) = (self.bases.iter().position(|&known| known == base.val), plain) {
                let addr = match self.known(add.b) {
                    Some(offset) if fused => Some(Addr::Sum(self.source(add.a), offset, add.w)),
                    None if fused => None,
                    _ => Some(Addr::At(self.source(val))),
                };
                if let Some(addr) = addr { return Target::Known { reg: BASES[at], base, addr }; }
            }
        }
        let y = if fused {
            self.emit_fused_add(add.a, add.b, add.w, Y_TEMP2);
            Y_TEMP2
        } else {
            self.use_y(val)
        };
        Target::Lanes { y, base }
    }

    // Put the address of all lanes into RAX. The results are the path for lanes
    // that disagree, and a base register that may turn out to hold DISAGREED.
    fn aim(&mut self, val: Val, target: Target) -> (Option<Divergent>, Option<(u8, Label)>) {
        match target {
            Target::Uniform => (None, None),
            Target::Lanes { y, base } => {
                let at = self.agree(y);
                let spoils = base.map(|base| {
                    let reg = BASES[self.turn];
                    self.bases[self.turn] = base.val;
                    self.turn = (self.turn + 1) % BASES.len();
                    self.a.lea(if base.narrow { 32 } else { 64 }, reg, mem(RAX, -base.offset));
                    reg
                });
                (Some(Divergent { at, addr: Addr::At(Src::Y(y)), spoils }), None)
            }
            Target::Known { reg, base, addr } => {
                let at = self.a.label();
                let early = base.narrow || !self.needs_bounds(val);
                if early {
                    self.a.test(64, Rm::R(reg), reg);
                    self.a.jump_if(Cond::Sign, at);
                }
                self.a.lea(if base.narrow { 32 } else { 64 }, RAX, mem(reg, base.offset));
                (Some(Divergent { at, addr, spoils: None }), (!early).then_some((reg, at)))
            }
        }
    }

    // Put the address of all lanes into RAX, or jump to the label if they
    // disagree. All registers must have their final contents before this, because
    // the path behind the label skips the code that follows here.
    fn agree(&mut self, addr: u8) -> Label {
        let divergent = self.a.label();
        self.a.vpbroadcastq(Y_TEMP, Rm::R(addr));
        self.a.vop38(true, 0x29, Y_TEMP, Y_TEMP, Rm::R(addr));
        self.a.vmovmskpd(RAX, Y_TEMP);
        self.a.alu_imm(Alu::Cmp, 32, Rm::R(RAX), 15);
        self.a.jump_if(Cond::NotEqual, divergent);
        self.a.vmov_to(64, Rm::R(RAX), addr);
        divergent
    }

    // The window of a 32-bit guest covers all addresses it can form
    fn needs_bounds(&self, val: Val) -> bool {
        self.opts.size != WINDOW_32 || self.info.widths[val as usize] > 32
    }

    // Check the address in host register `addr`, which holds the value `val`
    fn bounds_check(&mut self, addr: u8, val: Val, slow: Label) {
        if !self.needs_bounds(val) { return; }
        match i32::try_from(self.opts.size - 8) {
            Ok(limit) => self.a.alu_imm(Alu::Cmp, 64, Rm::R(addr), limit),
            Err(_) => self.a.alu(Alu::Cmp, 64, addr, self.slot(LIMIT)),
        }
        self.a.jump_if(Cond::Above, slow);
    }

    fn load(&mut self, op: &Op) {
        let w = op.w;
        let extend = self.info.extend[self.i];
        let (slow, back) = (self.a.label(), self.a.label());
        // The exit describes where values lie, so it comes behind the last
        // allocation and in front of the first jump
        let dst = self.alloc_y();
        let target = self.target(op.a);
        let exit = self.retry();
        let (divergent, check) = self.aim(op.a, target);
        self.bounds_check(RAX, op.a, slow);
        if w == 64 {
            self.a.test_imm(8, Rm::R(RAX), 7);
            self.a.jump_if(Cond::NotEqual, slow);
            self.a.vload(true, Y_TEMP, indexed(R13, RAX, 4, 0));
            self.a.vptest(true, Y_TEMP, Rm::At(self.vt.readable));
            self.a.jump_if(Cond::AboveEqual, slow);
            self.a.vload(true, dst, indexed(R12, RAX, 4, 0));
        } else {
            let size = w as i32 / 8;
            let idx = w.trailing_zeros() as usize - 3;
            self.a.load(32, RCX, Rm::R(RAX));
            self.a.alu_imm(Alu::And, 32, Rm::R(RCX), 7);
            if w > 8 {
                self.a.alu_imm(Alu::Cmp, 32, Rm::R(RCX), 8 - size);
                self.a.jump_if(Cond::Above, slow);
            }
            self.a.mov(RDX, RAX);
            self.a.alu(Alu::Sub, 64, RDX, Rm::R(RCX));
            self.a.shift_imm(Shift::Shl, 32, Rm::R(RCX), 6);
            self.a.lea(64, R9, Rm::At(self.vt.narrow_load[idx]));
            self.a.vload(true, Y_TEMP, indexed(R13, RDX, 4, 0));
            self.a.vptest(true, Y_TEMP, indexed(R9, RCX, 1, 0));
            self.a.jump_if(Cond::AboveEqual, slow);
            self.a.vload(true, dst, indexed(R12, RDX, 4, 0));
            // Move the value to the start of the word, and clear the rest
            self.a.vop38(true, 0x00, dst, dst, indexed(R9, RCX, 1, 32));
            if extend != 0 { self.sign_extend(dst, dst, w, extend, true); }
        }
        self.a.bind(back);
        self.cold.push(Cold::LoadUniform { slow, back, dst, w, extend, wide: op.imm, exit, check });
        if let Some(path) = divergent {
            self.cold.push(Cold::LoadDivergent { path, back, dst, w, extend, wide: op.imm, exit });
        }
        self.define_y(dst, MaskKind::None);
    }

    fn store(&mut self, op: &Op) {
        let w = op.w;
        let (slow, back) = (self.a.label(), self.a.label());
        let val_y = self.use_y(op.b);
        let target = self.target(op.a);
        let exit = self.retry();
        let (divergent, check) = self.aim(op.a, target);
        self.bounds_check(RAX, op.a, slow);
        if w == 64 {
            self.a.test_imm(8, Rm::R(RAX), 7);
            self.a.jump_if(Cond::NotEqual, slow);
            self.a.vload(true, Y_TEMP, indexed(R13, RAX, 4, 0));
            self.a.vop(true, 0xEF, Y_TEMP, Y_TEMP, Rm::At(self.vt.writable));
            self.a.vptest(true, Y_TEMP, Rm::R(Y_TEMP));
            self.a.jump_if(Cond::NotEqual, slow);
            self.a.vstore(true, indexed(R12, RAX, 4, 0), val_y);
        } else {
            let size = w as i32 / 8;
            let idx = w.trailing_zeros() as usize - 3;
            self.a.load(32, RCX, Rm::R(RAX));
            self.a.alu_imm(Alu::And, 32, Rm::R(RCX), 7);
            if w > 8 {
                self.a.alu_imm(Alu::Cmp, 32, Rm::R(RCX), 8 - size);
                self.a.jump_if(Cond::Above, slow);
            }
            self.a.mov(RDX, RAX);
            self.a.alu(Alu::Sub, 64, RDX, Rm::R(RCX));
            self.a.shift_imm(Shift::Shl, 32, Rm::R(RCX), 6);
            self.a.lea(64, R9, Rm::At(self.vt.narrow_store[idx]));
            let mask_rm = indexed(R9, RCX, 1, 0);
            self.a.vload(true, Y_TEMP, indexed(R13, RDX, 4, 0));
            self.a.vop(true, 0xEF, Y_TEMP, Y_TEMP, Rm::At(self.vt.writable));
            self.a.vptest(true, Y_TEMP, mask_rm);
            self.a.jump_if(Cond::NotEqual, slow);
            // Move the value to its place, and take all other bytes from memory
            self.a.vop38(true, 0x00, Y_TEMP, val_y, indexed(R9, RCX, 1, 32));
            self.a.vload(true, Y_TEMP2, mask_rm);
            self.a.vop(true, 0xDF, Y_TEMP2, Y_TEMP2, indexed(R12, RDX, 4, 0));
            self.a.vop(true, 0xEB, Y_TEMP2, Y_TEMP2, Rm::R(Y_TEMP));
            self.a.vstore(true, indexed(R12, RDX, 4, 0), Y_TEMP2);
        }
        self.a.bind(back);
        // `val_y` holds the numeric value already, so no mask conversion is needed
        let val_src = Src::Y(val_y);
        self.cold.push(Cold::StoreUniform { slow, back, val: val_src, val_mask: MaskKind::None, w, exit, check });
        if let Some(path) = divergent {
            self.cold.push(Cold::StoreDivergent { path, back, val: val_src, val_mask: MaskKind::None, w, exit });
        }
    }

    // ---- Edges & Control flow ----

    fn count_edge(&mut self, index: usize) {
        let row = mem(RBP, ROW_COUNTS_OFFSET + (index * LANES) as i32);
        self.count_row(row, Some(index), Rm::At(self.vt.minus_one));
    }

    // Count an equality test for each lane whose gate is open. The lanes may
    // count in different rows, so each one finds its own from its value in ARGS.
    fn cover(&mut self, op: &Op) {
        if !self.opts.edges { return; }
        let gated = self.known(op.b).is_none();
        self.write_args([op.a, if gated { op.b } else { NO_OPERAND }, NO_OPERAND]);
        for lane in 0..LANES {
            let skip = self.a.label();
            if gated {
                self.a.alu_imm(Alu::Cmp, 64, self.lane_slot(ARGS + 1, lane), 0);
                self.a.jump_if(Cond::Equal, skip);
            }
            // Minus one in the counter of this lane alone
            let step = self.const_u64(0xFF << (8 * lane));
            self.a.load(64, RCX, self.lane_slot(ARGS, lane));
            self.a.constant(RAX, op.imm.rotate_left(32));
            self.a.alu(Alu::Xor, 64, RCX, Rm::R(RAX));
            self.a.constant(RAX, EDGE_FACTOR);
            self.a.imul(64, RCX, Rm::R(RAX));
            self.a.shift_imm(Shift::Shr, 64, Rm::R(RCX), EDGE_SHIFT);
            self.count_row(indexed(RBP, RCX, 4, ROW_COUNTS_OFFSET), None, step);
            self.a.bind(skip);
        }
    }

    // Add `step` to a row of counters, with saturation. A row that was all zero
    // before goes to the list of hashed edges.
    fn count_row(&mut self, row: Rm, index: Option<usize>, step: Rm) {
        let hashed = index.is_none_or(|i| i < HASHED);
        self.a.vmov_from(32, Y_TEMP, row);
        if hashed { self.a.vptest(false, Y_TEMP, Rm::R(Y_TEMP)); }
        self.a.vop(false, 0xEC, Y_TEMP, Y_TEMP, step);
        self.a.vmov_to(32, row, Y_TEMP);
        if hashed {
            let (at, back) = (self.a.label(), self.a.label());
            self.a.jump_if(Cond::Equal, at);
            self.a.bind(back);
            self.cold.push(Cold::EdgeFirst { at, back, index });
        }
    }

    fn check_agreement(&mut self, slot: usize, on_split: Label) {
        self.a.vpbroadcastq(Y_TEMP, self.slot(slot));
        self.a.vop38(true, 0x29, Y_TEMP, Y_TEMP, self.slot(slot));
        self.a.vmovmskpd(RAX, Y_TEMP);
        self.a.alu_imm(Alu::Cmp, 32, Rm::R(RAX), 15);
        self.a.jump_if(Cond::NotEqual, on_split);
    }

    fn link(&mut self, pc: u64, mode: u64) {
        self.links.push(Link { at: self.a.here() + 1, pc, mode, detour: 0 });
        self.a.jump_at(0);
    }

    fn finish_exit(&mut self, pc: u64, mode: Option<u64>, sp_check: bool, mode_check: bool) {
        let sp_split = sp_check.then(|| self.a.label());
        let mode_split = (mode_check && mode.is_none() && self.opts.has_modes).then(|| self.a.label());
        if let Some(lbl) = sp_split { self.check_agreement(self.opts.sp, lbl); }
        if let Some(lbl) = mode_split { self.check_agreement(MODE, lbl); }
        match mode {
            Some(m) => self.link(pc, m),
            None => {
                self.set_slot_all(PC, pc);
                self.a.jump_at(self.vt.dispatch);
            }
        }
        if sp_split.is_some() || mode_split.is_some() {
            if let Some(lbl) = sp_split { self.a.bind(lbl); }
            if let Some(lbl) = mode_split { self.a.bind(lbl); }
            self.set_slot_all(PC, pc);
            self.a.constant(RDX, 0);
            self.leave(Reason::Split);
        }
    }

    fn branch(&mut self, op: &Op) {
        let is_branch = op.code == Code::Branch;
        let reports = is_branch && self.opts.edges;
        let next = self.pc.wrapping_add(op.c as i32 as u64);
        let edge = |to| reports.then(|| branch_index(self.pc, to));
        let (taken, passed) = (edge(op.imm), edge(next));
        if self.known(op.a) == Some(0) {
            if let Some(index) = passed { self.count_edge(index); }
            return;
        }
        let following = self.block.ops.get(self.i + 1).copied();
        let at_end = matches!(following, Some(Op { code: Code::Insn | Code::Jump, .. }));
        let not_taken = if is_branch {
            next
        } else if let Some(f) = following {
            f.imm
        } else {
            self.pc
        };
        let (mask_reg, inverted) = self.eval_mask(op.a);
        let exit = self.exit_at(op.imm, self.done);
        let retry = self.retry();
        let at = self.a.label();
        self.a.vmovmskpd(RAX, mask_reg);
        if inverted {
            self.a.alu_imm(Alu::Cmp, 32, Rm::R(RAX), 15);
            self.a.jump_if(Cond::NotEqual, at);
        } else {
            self.a.test(32, Rm::R(RAX), RAX);
            self.a.jump_if(Cond::NotEqual, at);
        }
        let taken_mode = if !is_branch && op.c as u64 != KEEP_MODE { Some(op.c as u64) } else { self.mode };
        let not_taken_mode = match following {
            Some(Op { code: Code::Jump, c, .. }) if c as u64 != KEEP_MODE => Some(c as u64),
            _ => self.mode,
        };
        let changes = taken_mode != self.mode;
        self.cold.push(Cold::Branch {
            at, from: self.pc, target: op.imm, not_taken,
            taken_mode, not_taken_mode, changes, edge: taken, is_branch,
            mask_reg, inverted, at_end,
            sp_check: self.sp_may_diverge, mode_check: self.mode_may_diverge,
            exit, retry,
        });
        if let Some(index) = passed { self.count_edge(index); }
    }

    fn jump(&mut self, op: &Op) {
        let mode = if op.c as u64 == KEEP_MODE { None } else { Some(op.c as u64) };
        if let Some(m) = mode {
            if self.mode != Some(m) { self.set_slot_all(MODE, m); }
        }
        self.finish_exit(op.imm, mode, self.sp_may_diverge, self.mode_may_diverge);
    }

    // ---- Rare cases ----

    fn settle(&mut self, exit: Exit) {
        let (start, end) = (exit.start as usize, exit.end as usize);
        let mut pushed = 0i32;
        for at in start..end {
            let (_, from, _) = self.states[at];
            if let Src::Slot(_) = from {
                self.fetch_raw(Y_TEMP, from);
                self.a.alu_imm(Alu::Sub, 64, Rm::R(RSP), 32);
                self.a.vstore(true, mem(RSP, 0), Y_TEMP);
                pushed += 1;
            }
        }
        for at in start..end {
            let (slot, from, kind) = self.states[at];
            let from = match from {
                Src::Slot(_) => continue,
                Src::Spill(sp) => {
                    self.a.vload(true, Y_TEMP, mem(RSP, sp as i32 * 32 + pushed * 32));
                    Src::Y(Y_TEMP)
                }
                _ => from,
            };
            self.put_slot_src(slot as usize, from, kind);
        }
        for at in (start..end).rev() {
            let (slot, from, kind) = self.states[at];
            if let Src::Slot(_) = from {
                self.a.vload(true, Y_TEMP, mem(RSP, 0));
                self.a.alu_imm(Alu::Add, 64, Rm::R(RSP), 32);
                self.put_slot_src(slot as usize, Src::Y(Y_TEMP), kind);
            }
        }
        if exit.refund != 0 { self.a.alu_imm(Alu::Add, 64, Rm::R(R15), exit.refund as i32); }
    }

    fn give_up(&mut self, exit: Exit) {
        self.settle(exit);
        self.set_slot_all(PC, exit.pc);
        self.leave(Reason::Interpret);
    }

    fn cold_code(&mut self, far: usize) {
        // Taken branches still run often, and so do first visits of an edge. Only
        // branches add edges to the list.
        let count = self.cold.len();
        for at in 0..count {
            if let Cold::Branch { .. } = self.cold[at] { self.rare_case(self.cold[at]); }
        }
        for at in 0..self.cold.len() {
            if let Cold::EdgeFirst { .. } = self.cold[at] { self.rare_case(self.cold[at]); }
        }
        self.a.split(far);
        for at in 0..count {
            if !matches!(self.cold[at], Cold::Branch { .. } | Cold::EdgeFirst { .. }) { self.rare_case(self.cold[at]); }
        }
        self.mark_rare("link");
        for at in 0..self.links.len() {
            let stub = self.a.here();
            self.a.constant(RDX, (self.first_link + at) as u64);
            self.leave(Reason::Link);
            self.a.point(self.links[at].at, stub);
        }
    }

    fn rare_case(&mut self, cold: Cold) {
        match cold {
            Cold::LoadUniform { slow, back, dst, w, extend, wide, exit, check } => {
                self.mark_rare("load");
                self.a.bind(slow);
                self.check_base(check);
                self.a.constant(RDX, wide);
                self.a.call_at(self.vt.load[w.trailing_zeros() as usize - 3]);
                let failed = self.a.label();
                self.a.jump_if(Cond::Below, failed);
                if dst != Y_TEMP { self.a.vload(true, dst, Rm::R(Y_TEMP)); }
                if extend != 0 { self.sign_extend(dst, dst, w, extend, true); }
                self.a.jump(back);
                self.a.bind(failed);
                self.give_up(exit);
            }
            Cold::LoadDivergent { path, back, dst, w, extend, wide, exit } => {
                self.mark_rare("divergent load");
                self.diverge(path);
                self.a.constant(RDX, wide);
                self.a.call_at(self.vt.load_each[w.trailing_zeros() as usize - 3]);
                let failed = self.a.label();
                self.a.jump_if(Cond::Below, failed);
                if dst != Y_TEMP { self.a.vload(true, dst, Rm::R(Y_TEMP)); }
                if extend != 0 { self.sign_extend(dst, dst, w, extend, true); }
                self.a.jump(back);
                self.a.bind(failed);
                self.give_up(exit);
            }
            Cold::StoreUniform { slow, back, val, val_mask, w, exit, check } => {
                self.mark_rare("store");
                self.a.bind(slow);
                self.check_base(check);
                self.fetch_num(Y_TEMP, val, val_mask);
                self.a.call_at(self.vt.store[w.trailing_zeros() as usize - 3]);
                self.a.jump_if(Cond::AboveEqual, back);
                self.give_up(exit);
            }
            Cold::StoreDivergent { path, back, val, val_mask, w, exit } => {
                self.mark_rare("divergent store");
                self.diverge(path);
                self.fetch_num(Y_TEMP, val, val_mask);
                self.a.call_at(self.vt.store_each[w.trailing_zeros() as usize - 3]);
                self.a.jump_if(Cond::AboveEqual, back);
                self.give_up(exit);
            }
            Cold::Branch {
                at, from, target, not_taken, taken_mode, not_taken_mode, changes, edge,
                is_branch, mask_reg, inverted, at_end, sp_check, mode_check, exit, retry,
            } => {
                self.mark_rare("exit of the block");
                self.a.bind(at);
                let split = self.a.label();
                if inverted {
                    self.a.test(32, Rm::R(RAX), RAX);
                    self.a.jump_if(Cond::NotEqual, split);
                } else {
                    self.a.alu_imm(Alu::Cmp, 32, Rm::R(RAX), 15);
                    self.a.jump_if(Cond::NotEqual, split);
                }
                // All four lanes took the branch
                self.settle(exit);
                if let (true, Some(m)) = (changes, taken_mode) { self.set_slot_all(MODE, m); }
                if let Some(index) = edge { self.count_edge(index); }
                self.finish_exit(target, taken_mode, sp_check, mode_check);

                // Lanes disagreed
                self.a.bind(split);
                if !at_end {
                    self.give_up(retry);
                } else {
                    if mask_reg != Y_TEMP2 { self.a.vload(true, Y_TEMP2, Rm::R(mask_reg)); }
                    self.settle(exit);
                    let (a_pc, b_pc) = if inverted { (target, not_taken) } else { (not_taken, target) };
                    let a_rm = self.const_rm(a_pc);
                    let b_rm = self.const_rm(b_pc);
                    self.a.vload(true, Y_TEMP, a_rm);
                    self.a.vpblendvb(Y_TEMP, Y_TEMP, b_rm, Y_TEMP2);
                    self.a.vstore(true, self.slot(PC), Y_TEMP);
                    if changes || not_taken_mode != self.mode {
                        if let (Some(tm), Some(nm)) = (taken_mode, not_taken_mode) {
                            if tm != nm {
                                let (a_m, b_m) = if inverted { (tm, nm) } else { (nm, tm) };
                                let a_rm = self.const_rm(a_m);
                                let b_rm = self.const_rm(b_m);
                                self.a.vload(true, Y_TEMP, a_rm);
                                self.a.vpblendvb(Y_TEMP, Y_TEMP, b_rm, Y_TEMP2);
                                self.a.vstore(true, self.slot(MODE), Y_TEMP);
                            }
                        } else if let Some(tm) = taken_mode {
                            let t_rm = self.const_rm(tm);
                            if inverted {
                                self.a.vload(true, Y_TEMP, t_rm);
                                self.a.vpblendvb(Y_TEMP, Y_TEMP, self.slot(MODE), Y_TEMP2);
                            } else {
                                self.a.vload(true, Y_TEMP, self.slot(MODE));
                                self.a.vpblendvb(Y_TEMP, Y_TEMP, t_rm, Y_TEMP2);
                            }
                            self.a.vstore(true, self.slot(MODE), Y_TEMP);
                        }
                    }
                    if is_branch {
                        self.set_slot_lane0(EXIT_ARG, from);
                        self.a.constant(RDX, 1);
                    } else {
                        self.a.constant(RDX, 0);
                    }
                    self.leave(Reason::Split);
                }
            }
            Cold::Trap { at, retry } => {
                self.mark_rare("trap");
                self.a.bind(at);
                self.give_up(retry);
            }
            Cold::Helper { at, next_pc, fail_pc, next_mode, done_refund } => {
                self.mark_rare("helper");
                self.a.bind(at);
                if done_refund != 0 { self.a.alu_imm(Alu::Add, 64, Rm::R(R15), done_refund as i32); }
                self.set_slot_lane(EXIT_ARG, 0, next_pc);
                self.set_slot_lane(EXIT_ARG, 1, fail_pc);
                let mode = match next_mode {
                    Some(m) if self.mode_changed(m) => m,
                    _ => KEEP_MODE,
                };
                self.set_slot_lane(EXIT_ARG, 2, mode);
                self.a.constant(RDX, 0);
                self.leave(Reason::Helpers);
            }
            Cold::Float { at, back, op, operands, dst } => {
                self.mark_rare("floating point");
                self.a.bind(at);
                for (at, operand) in operands.into_iter().enumerate() {
                    if let Some((from, kind)) = operand { self.put_slot_src(ARGS + at, from, kind); }
                }
                self.a.constant(RAX, op);
                self.a.call_at(self.vt.eval_float);
                self.a.vload(true, dst, self.slot(ARGS + 3));
                self.a.jump(back);
            }
            Cold::LogFull { at, back } => {
                self.mark_rare("floating-point flags");
                self.a.bind(at);
                self.a.call_at(self.vt.settle);
                self.a.load(64, RAX, self.slot(FP_LOG));
                self.a.jump(back);
            }
            Cold::EdgeFirst { at, back, index } => {
                self.mark_rare("edge");
                self.a.bind(at);
                self.a.load(64, RAX, self.slot(GROUP_TOUCHED));
                self.a.load(64, RDX, mem(RAX, 0));
                let entry = indexed(RAX, RDX, 2, 8);
                match index {
                    Some(idx) => self.a.store_imm(16, entry, idx as i32),
                    None => self.a.store(16, entry, RCX),
                }
                self.a.alu_imm(Alu::Add, 64, Rm::R(RDX), 1);
                self.a.store(64, mem(RAX, 0), RDX);
                self.a.jump(back);
            }
        }
    }

    // An access failed its check. Lanes that disagreed earlier have a path of
    // their own.
    fn check_base(&mut self, check: Option<(u8, Label)>) {
        let Some((reg, disagreed)) = check else { return };
        self.a.test(64, Rm::R(reg), reg);
        self.a.jump_if(Cond::Sign, disagreed);
    }

    // Start of the path for lanes that disagree: put their addresses into ymm14
    fn diverge(&mut self, Divergent { at, addr, spoils }: Divergent) {
        self.a.bind(at);
        if let Some(reg) = spoils { self.a.constant(reg, DISAGREED); }
        match addr {
            Addr::At(src) => self.fetch_raw(Y_TEMP2, src),
            Addr::Sum(src, offset, w) => {
                self.fetch_raw(Y_TEMP2, src);
                let offset = self.const_rm(offset);
                self.a.vop(true, 0xD4, Y_TEMP2, Y_TEMP2, offset);
                self.truncate(Y_TEMP2, Y_TEMP2, w);
            }
        }
    }

    fn mark_rare(&mut self, kind: &'static str) {
        if profile::sampling() { self.marks.push((self.a.code.len() as u32, profile::rare_kind(kind))); }
    }
}

// ---- Vector Engine ----

pub enum Turn {
    // Vector code cannot run here (budget, fault, unsupported block, taint);
    // run scalar code until a lane makes progress
    Stuck,
    // Lanes diverged in control flow or stack pointer
    Split,
    // One or more lanes produced an exit (syscall, fault, helper error)
    Exits([Option<EmuExit>; LANES]),
}

pub struct VectorEngine {
    pub(crate) opts: Options,
    vt: VecThunks,
    core: Core,
    pool: Pool,
    blocks: Box<Blocks>,
    work: Workspace,
    // Floating-point operations of all blocks, and the log of their operands
    parts: Vec<Box<FloatPart>>,
    log: Box<[[u64; 4]]>,
    // Instructions of all lanes that ran in vector code
    #[cfg(test)]
    pub executed: u64,
    #[cfg(test)]
    stress_state: u64,
}

impl VectorEngine {
    pub fn new(emu: &Emulator) -> Self {
        let mut opts = Options::new(emu);
        let (thunks, vt) = write_vector_thunks(&mut opts, 0);
        let core = Core::new(&thunks);
        if profile::sampling() {
            let mut starts = vec![
                (vt.enter, "vector thunk: enter"), (vt.exit, "vector thunk: exit"),
                (vt.load[0], "vector thunk: slow load"), (vt.store[0], "vector thunk: slow store"),
                (vt.load_each[0], "vector thunk: load each"), (vt.store_each[0], "vector thunk: store each"),
                (vt.forget, "vector thunk: forget"), (vt.forget_each, "vector thunk: forget each"),
                (vt.helper, "vector thunk: helper"), (vt.heap, "vector thunk: heap"), (vt.eval, "vector thunk: eval"),
                (vt.call, "vector thunk: call"), (vt.eval_float, "vector thunk: eval float"),
                (vt.call_float, "vector thunk: call float"), (vt.settle, "vector thunk: flags"), (vt.dispatch, "vector thunk: dispatch"),
                (thunks.len(), ""),
            ];
            starts.sort();
            for pair in starts.windows(2) {
                let ((start, name), (end, _)) = (pair[0], pair[1]);
                profile::code(core.exec(start), end - start, end - start, Vec::new(), name);
            }
        }
        Self {
            opts,
            vt,
            pool: Pool::new(&core, vt.pool),
            core,
            blocks: Box::default(),
            work: Workspace::new(),
            parts: Vec::new(),
            log: vec![[0; 4]; LOG_SIZE / 32].into_boxed_slice(),
            #[cfg(test)]
            executed: 0,
            #[cfg(test)]
            stress_state: 0x9E37_79B9_7F4A_7C15,
        }
    }

    #[cfg(test)]
    fn next_stress(&mut self) -> u64 {
        let mut x = self.stress_state;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.stress_state = x;
        x
    }

    fn version(&self, emu: &Emulator) -> (u64, u64) {
        (emu.memory.code_version, if self.opts.has_modes { 0 } else { emu.regs.get(MODE) })
    }

    fn translate(&mut self, emu: &mut Emulator) -> Result<Found, EmuExit> {
        let (version, key) = (self.version(emu), (emu.pc(), emu.regs.get(MODE)));
        if let Some(found) = self.core.find(version, key) { return Ok(found); }
        debug_assert!(emu.joins.is_none());
        std::mem::swap(&mut emu.blocks, &mut self.blocks);
        let block = emu.translation();
        std::mem::swap(&mut emu.blocks, &mut self.blocks);
        let block = block?;
        if self.core.needs_reset() {
            self.core.reset();
            self.parts.clear();
        }
        let mut entry = Entry { code: 0, body: 0, graph: Cell::new(0), block: block.clone(), table: None };
        profile::amount(Amount::Blocks, 1);
        profile::amount(Amount::Instructions, block.insns as u64);
        profile::amount(Amount::Operations, block.ops.len() as u64);
        let table = self.opts.watch_taint.then(|| written_table(&block));
        let table_addr = table.as_ref().map_or(0, |t| t.as_ptr().wrapping_add(1) as u64);
        if let Some(unit) = compile(&mut self.work, &block, &self.opts, &self.vt, &mut self.pool, self.core.next(), self.core.links.len(), table_addr) {
            let _scope = profile::scope(Activity::Install);
            let at = self.core.install(&self.work.a, &self.work.links, unit.cold, &mut self.work.marks, "vector code");
            entry.code = self.core.exec(at);
            entry.table = table;
            self.parts.append(&mut self.work.parts);
        }
        Ok(self.core.caches.entry(version).or_insert_with(Cache::new).add(key, entry))
    }

    pub fn run(&mut self, lanes: &mut [Emulator]) -> Turn {
        debug_assert_eq!(lanes.len(), LANES);
        let _scope = profile::scope(Activity::Engine);
        if lanes[0].coverage.mode == Mode::Trace { return Turn::Stuck; }
        for lane in lanes.iter_mut() { prepare_slots(lane); }
        let enter: Enter = unsafe { std::mem::transmute(self.core.pages.exec.add(self.vt.enter)) };
        let layout = lanes[0].memory.layout();
        let slots = lanes[0].regs.base;
        let mut waiting: Option<((u64, u64), u64, usize)> = None;
        let start = self.log.as_ptr() as u64;
        for (lane, val) in [start, start + LOG_LIMIT as u64, start].into_iter().enumerate() { lanes[lane].regs.set(FP_LOG, val); }

        loop {
            let left = lanes.iter().map(|l| l.next_event.saturating_sub(l.instret)).min().unwrap().min(MAX_BUDGET);
            if left == 0 { return Turn::Stuck; }

            let version = self.version(&lanes[0]);
            let Ok(found) = self.translate(&mut lanes[0]) else { return Turn::Stuck; };
            // SAFETY: the next translation belongs to the next round
            let entry = unsafe { found.entry() };
            if entry.code == 0 { return Turn::Stuck; }

            let table = found.announce(table_key(&self.opts, lanes[0].pc(), lanes[0].regs.get(MODE)), entry.code);
            if let Some((from, generation, at)) = waiting.take() {
                #[cfg(test)]
                let patch = !self.opts.stress;
                #[cfg(not(test))]
                let patch = true;
                if patch && (from, generation) == (version, self.core.generation) {
                    self.core.patch(at, (entry.code - self.core.pages.exec as u64) as usize);
                }
            }
            #[cfg(test)]
            if self.opts.stress && (self.next_stress() & 7) == 0 {
                return Turn::Stuck;
            }

            let block = &entry.block;
            let watched = self.opts.watch_taint;
            if left < block.insns as u64 { return Turn::Stuck; }
            if lanes.iter().any(|l| l.taint.any() && (l.taint.overlaps(block.reads) || !watched)) {
                return Turn::Stuck;
            }

            let mut any_tainted = false;
            let mut bases = [0u64; LANES];
            for (k, lane) in lanes.iter_mut().enumerate() {
                lane.publish_taint();
                any_tainted |= lane.taint.any();
                lane.regs.set(RUN_TABLE, 0);
                lane.regs.set(TABLE, table);
                let source = lane.jump_source;
                lane.regs.set(JUMP_SOURCE, source);
                bases[k] = lane.instret;
                lane.budget_end = lane.instret.wrapping_add(left);
            }
            lanes[0].regs.set(GROUP_TAINTED, any_tainted as u64);
            // SAFETY: `slots` leads to the registers of the lanes, and the log is valid
            let same = unsafe { share_env(slots) };
            debug_assert!(same, "the group checks the settings before it calls");

            let Pair { first, second } = {
                let _scope = profile::scope(Activity::Vector);
                enter(entry.code, slots, layout.contents, layout.permissions, left as i64)
            };

            // SAFETY: as above
            unsafe { settle_flags(slots); }
            let spent = (left as i64).wrapping_sub(lanes[0].regs.get(BUDGET) as i64) as u64;
            let run_table = lanes[0].regs.get(RUN_TABLE);
            let run_start = lanes[0].regs.get(RUN_START);
            let reason = Reason::from(first);

            if reason == Reason::Helpers {
                let mut total_instrs = 0u64;
                let mut exits: [Option<EmuExit>; LANES] = std::array::from_fn(|_| None);
                let is_heap = second == 1;
                let next_pc = lanes[0].regs.get(EXIT_ARG);
                let fail_pc = lanes[1].regs.get(EXIT_ARG);
                let next_mode = lanes[2].regs.get(EXIT_ARG);
                for (k, lane) in lanes.iter_mut().enumerate() {
                    let status = lane.regs.get(HELPER_STATUS);
                    let lane_spent = if status == 1 { spent - 1 } else { spent };
                    total_instrs += lane_spent;
                    lane.jump_source = lane.regs.get(JUMP_SOURCE);
                    lane.instret = bases[k] + lane_spent;
                    if watched {
                        lane.regs.set(RUN_TABLE, run_table);
                        lane.regs.set(RUN_START, run_start);
                    }
                    lane.leave_code(watched);
                    if status == 1 {
                        if !is_heap { lane.set_pc(fail_pc); }
                        exits[k] = Some(lane.failure.take().expect("a helper failed"));
                    } else if !is_heap {
                        lane.set_pc(next_pc);
                        if next_mode != KEEP_MODE { lane.regs.set(MODE, next_mode); }
                    }
                }
                profile::instructions(Activity::Vector, total_instrs);
                // Undefined bits may keep the lanes out of the next block, which
                // the next call finds out
                return if exits.iter().any(Option::is_some) { Turn::Exits(exits) } else { Turn::Split };
            }

            for (k, lane) in lanes.iter_mut().enumerate() {
                lane.jump_source = lane.regs.get(JUMP_SOURCE);
                lane.instret = bases[k] + spent;
                if watched {
                    lane.regs.set(RUN_TABLE, run_table);
                    lane.regs.set(RUN_START, run_start);
                }
                lane.leave_code(watched);
            }
            profile::instructions(Activity::Vector, spent * LANES as u64);
            #[cfg(test)]
            { self.executed += spent * LANES as u64; }

            match reason {
                Reason::Link => {
                    let link = self.core.links[second as usize];
                    for lane in lanes.iter_mut() { lane.set_pc(link.pc); }
                    waiting = Some((version, self.core.generation, link.at));
                    #[cfg(test)]
                    if self.opts.stress {
                        match self.next_stress() & 3 {
                            0 => return Turn::Split,
                            1 => return Turn::Stuck,
                            _ => {}
                        }
                    }
                }
                Reason::Miss | Reason::Continue => {
                    let (sp0, pc0, m0, v0) = (lanes[0].sp(), lanes[0].pc(), lanes[0].regs.get(MODE), lanes[0].memory.code_version);
                    if !(1..LANES).all(|k| {
                        lanes[k].sp() == sp0 && lanes[k].pc() == pc0
                            && lanes[k].regs.get(MODE) == m0 && lanes[k].memory.code_version == v0
                    }) {
                        return Turn::Split;
                    }
                }
                Reason::Split => {
                    if self.opts.edges {
                        let from = lanes[0].regs.get(EXIT_ARG);
                        if second == 1 {
                            for lane in lanes.iter_mut() { lane.coverage.branch(from, lane.pc()); }
                        } else if second == 2 {
                            for lane in lanes.iter_mut() { lane.coverage.edge(from, lane.pc()); }
                        }
                    }
                    return Turn::Split;
                }
                Reason::Budget | Reason::Interpret => return Turn::Stuck,
                Reason::Stop => {
                    let stop = Stop::from(second);
                    let exits = std::array::from_fn(|k| {
                        Some(Emulator::stopped(stop, lanes[k].pc(), lanes[k].regs.get(EXIT_ARG)))
                    });
                    return Turn::Exits(exits);
                }
                Reason::Error | Reason::Hot | Reason::Meet | Reason::Helpers => unreachable!(),
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::arch::Arch;
    use crate::coverage::Mode;
    use crate::emu::EngineKind;
    use crate::il::{mask, Builder};
    use crate::jit::group::Group;
    use crate::mmu::{Perm, PermBit, UninitMode, VirtAddr};
    use crate::riscv::Register;
    use crate::state::MXCSR_DEFAULT;
    use nightcrawler::Rng;

    // Compile one synthetic IL block with `vector::compile`, run it across four
    // lanes, and return the exit reason.
    fn run_block(block: &Arc<Block>, lanes: &mut [Emulator]) -> Reason {
        let mut opts = Options::new(&lanes[0]);
        let (thunks, vt) = write_vector_thunks(&mut opts, 0);
        let mut core = Core::new(&thunks);
        let mut work = Workspace::new();
        let unit = compile(&mut work, block, &opts, &vt, &mut Pool::new(&core, vt.pool), core.next(), 0, 0).expect("block must compile");
        let at = core.install(&work.a, &work.links, unit.cold, &mut work.marks, "test");
        let code = core.exec(at);
        for lane in lanes.iter_mut() {
            prepare_slots(lane);
            lane.publish_taint();
            lane.regs.set(RUN_TABLE, 0);
            lane.budget_end = lane.instret + 100;
        }
        lanes[0].regs.set(GROUP_TAINTED, 0);
        let log = vec![[0u64; 4]; LOG_SIZE / 32];
        let start = log.as_ptr() as u64;
        // Half of the blocks find the log full after its first entry
        let limit = if block.ops.len() % 2 == 0 { start } else { start + LOG_LIMIT as u64 };
        for (lane, val) in [start, limit, start].into_iter().enumerate() { lanes[lane].regs.set(FP_LOG, val); }
        let slots = lanes[0].regs.base;
        assert!(unsafe { share_env(slots) });
        let enter: Enter = unsafe { std::mem::transmute(core.pages.exec.add(vt.enter)) };
        let layout = lanes[0].memory.layout();
        let Pair { first, .. } = enter(code, slots, layout.contents, layout.permissions, 100);
        unsafe { settle_flags(slots); }
        Reason::from(first)
    }

    // Compare a synthetic block executed by vector code against `il::interp` on each lane
    fn check_block_against_interp(block: &Arc<Block>, init: impl Fn(usize, &mut Emulator), check_slots: &[usize]) {
        let base = Emulator::new(Arch::Riscv64, 1 << 20, UninitMode::Word);
        let mut lanes = base.fork_lanes(LANES);
        let mut refs: Vec<Emulator> = (0..LANES).map(|_| base.fork()).collect();
        for k in 0..LANES {
            init(k, &mut lanes[k]);
            init(k, &mut refs[k]);
        }
        let reason = run_block(block, &mut lanes);
        assert_eq!(reason, Reason::Stop, "block did not reach Exit");
        for k in 0..LANES {
            let res = refs[k].interpret(block, 100);
            assert_eq!(res, Err(EmuExit::Syscall), "interp lane {k}");
            for &slot in check_slots {
                assert_eq!(
                    lanes[k].regs.get(slot), refs[k].regs.get(slot),
                    "lane {k} slot {slot}: vector {:#x} != interp {:#x} for ops {:?}",
                    lanes[k].regs.get(slot), refs[k].regs.get(slot), block.ops
                );
            }
        }
    }

    // More values than registers, next to accesses whose addresses differ between
    // lanes or fail in all of them. Slow paths leave the block's code in the middle
    // of an operation and must find every value where they expect it.
    #[test]
    fn accesses_keep_values_under_register_pressure() {
        const ADDR: usize = 20;
        const WRONG: usize = 21;
        const RESULT: usize = 22;
        let mut rng = Rng::new_with_seed(0x5EED);
        let mut draw = |n: usize| (rng.rng() as u64 >> 8) as usize % n;
        for round in 0..600 {
            let mut b = Builder::new(64);
            let mut kept = Vec::new();
            let count = 16 + draw(24);
            // Two blocks out of three end with an access that fails
            let fails = round % 3;
            for n in 0..count {
                b.begin(0x1000 + 4 * n as u64);
                let slot = 1 + draw(18);
                let w = [8, 16, 32, 64][draw(4)];
                let val = match draw(5) {
                    _ if n < 14 => { let x = b.get(1 + n); b.add_c(64, x, 3 + n as u64) }
                    0 | 1 => { let (x, y) = (b.get(1 + draw(18)), b.get(1 + draw(18))); b.push(Code::Xor, 64, x, y, 0, 0) }
                    2 => { let x = b.get(ADDR); let at = b.add_c(64, x, 8 * draw(16) as u64); b.load(w, at) }
                    3 => {
                        let x = b.get(ADDR);
                        let at = b.add_c(64, x, 8 * draw(16) as u64);
                        let val: Val = kept[draw(kept.len())];
                        b.store(w, at, val);
                        continue;
                    }
                    _ => { let x = kept[draw(kept.len())]; b.add_c(64, x, 7) }
                };
                b.set(slot, val);
                kept.push(val);
            }
            // Fill the registers with values that only a slot needs, and only if the
            // access below fails: later writes replace them
            let filled = draw(19);
            for slot in 1..=filled {
                b.begin(0x1800 + 4 * slot as u64);
                let x = b.get(ADDR);
                let val = b.add_c(64, x, slot as u64);
                b.set(slot, val);
            }
            b.begin(0x2000);
            let wrong = b.get(WRONG);
            let mut sum = match fails {
                1 => b.load(64, wrong),
                2 => { let val = kept[draw(kept.len())]; b.store(64, wrong, val); kept[1] }
                _ => kept[0],
            };
            b.begin(0x2004);
            for &val in &kept { sum = b.push(Code::Add, 64, sum, val, 0, 0); }
            for slot in 1..=filled { b.set(slot, sum); }
            b.set(RESULT, sum);
            b.stop(Stop::Syscall, 0);
            let block = Arc::new(b.finish(0x1000, 0));

            let spread = if round % 2 == 0 { 128 } else { 0 };
            let base = Emulator::new(Arch::Riscv64, 1 << 20, UninitMode::Word);
            let mut lanes = base.fork_lanes(LANES);
            let mut refs: Vec<Emulator> = (0..LANES).map(|_| base.fork()).collect();
            for (k, emu) in lanes.iter_mut().enumerate().chain(refs.iter_mut().enumerate()) {
                let at = emu.memory.alloc(1024).unwrap();
                let data: Vec<u8> = (0..1024).map(|i| (i * 7 + k * 31) as u8).collect();
                emu.memory.write_from(at, &data).unwrap();
                for slot in 1..ADDR { emu.regs.set(slot, (slot * 0x0101_0101 + k * 0x1_0000_0000) as u64); }
                emu.regs.set(ADDR, (at.0 + k * spread) as u64);
                emu.regs.set(WRONG, (at.0 + 4096 + k * spread) as u64);
            }
            let reason = run_block(&block, &mut lanes);
            assert_eq!(reason, if fails == 0 { Reason::Stop } else { Reason::Interpret }, "round {round}");
            for (k, (lane, single)) in lanes.iter().zip(&mut refs).enumerate() {
                let end = single.interpret(&block, 100);
                assert_eq!(end == Err(EmuExit::Syscall), fails == 0, "round {round} lane {k}: {end:?}");
                for slot in 1..=RESULT {
                    assert_eq!(lane.regs.get(slot), single.regs.get(slot), "round {round} lane {k} slot {slot}");
                }
                assert_eq!(lane.pc(), single.pc(), "round {round} lane {k}");
                assert_eq!(lane.memory.first_difference(&single.memory), None, "round {round} lane {k}");
            }
        }
    }

    // Numbers of `w` bits: zeros, ordinary ones, the smallest and the largest,
    // infinities, both kinds of NaN, and the borders of the integers
    fn numbers(w: u8) -> Vec<u64> {
        let doubles = [
            0.0, 1.0, 1.5, 0.1, 3.0, 1e-3, 1e30, 2147483647.5, 2147483648.0, 9.3e18, 4294967296.0, f64::MAX, f64::MIN_POSITIVE,
            1e-310, 1e-40, 1e300, f64::INFINITY, 0.5, 2.5, 16777217.0,
        ];
        let mut all: Vec<u64> = doubles.iter().flat_map(|&d| [d, -d]).map(|d| if w == 32 { (d as f32).to_bits() as u64 } else { d.to_bits() }).collect();
        all.extend(if w == 32 { [0x7FC0_0000, 0x7F80_0001, 0xFFC1_2345, 0xFFA0_0007, 0x7F7F_FFFF, 1] } else {
            [0x7FF8 << 48, 0x7FF0_0000_0000_0001, 0xFFF8_1234_5678_9ABC, 0xFFF4_0000_0000_0007, 0x7FEF_FFFF_FFFF_FFFF, 1]
        });
        all
    }

    // Results and flags of floating point, for all rules and rounding modes, and
    // with different flags in each lane before the block
    #[test]
    fn floating_point_matches_interpreter() {
        use Code::*;
        let mut rng = Rng::new_with_seed(0xF10A7);
        let mut draw = |n: usize| (rng.rng() as u64 >> 8) as usize % n;
        let flags = [0u64, 0x20, 0x3F, 0x01, 0x22, 0x08];
        for round in 0..6000 {
            // Three operations that build on each other, some of them behind a branch
            let mut b = Builder::new(64);
            let mut vals: Vec<(Val, u8)> = Vec::new();
            b.begin(0x1000);
            for slot in 0..6 {
                let w = if slot < 3 { 32 } else { 64 };
                let val = b.get(1 + slot);
                vals.push((val, w));
            }
            let count = 1 + draw(6);
            for at in 0..count {
                b.begin(0x1004 + 4 * at as u64);
                if round % 5 == 4 && at == 2 {
                    // A branch that no lane takes splits the log's entry
                    let zero = b.get(20);
                    b.branch(zero, 0x9000, 4);
                }
                let w = [32u8, 64][draw(2)];
                let of = |w: u8, draw: &mut dyn FnMut(usize) -> usize| {
                    let fitting: Vec<Val> = vals.iter().filter(|v| v.1 == w).map(|v| v.0).collect();
                    fitting[draw(fitting.len())]
                };
                let (x, y, z) = (of(w, &mut draw), of(w, &mut draw), of(w, &mut draw));
                let rule = draw(4) as u64;
                let code = [FAdd, FSub, FMul, FDiv, FSqrt, FMa, FEq, FLt, FLe, FUnordered, FConvert, FFromInt, FToInt, PFAdd, PFSub, PFMul, PFDiv][draw(17)];
                let (val, to) = match code {
                    FEq | FLt | FLe | FUnordered => (b.push(code, w, x, y, 0, draw(2) as u64), 0),
                    FConvert => (b.push(code, w, x, 0, 0, rule), 96 - w),
                    FFromInt => {
                        let to = [32u8, 64][draw(2)];
                        (b.push(code, w, x, 0, 0, to as u64), to)
                    }
                    FToInt => {
                        let to = [32u8, 64][draw(2)];
                        (b.push(code, w, x, 0, 0, to as u64 | (draw(4) as u64) << 8 | (draw(2) as u64) << 16), 0)
                    }
                    PFAdd | PFSub | PFMul | PFDiv => {
                        let (x, y) = (of(64, &mut draw), of(64, &mut draw));
                        (b.push(code, 32, x, y, 0, rule), 0)
                    }
                    _ => (b.push(code, w, x, y, z, rule), w),
                };
                b.set(8 + at, val);
                if to != 0 { vals.push((val, to)); }
            }
            b.stop(Stop::Syscall, 0);
            let block = Arc::new(b.finish(0x1000, 0));
            let (singles, doubles) = (numbers(32), numbers(64));
            // Half of the rounds use ordinary numbers only, which raise few flags
            let range = if round % 2 == 0 { 12 } else { singles.len() };
            let inputs: [[u64; 6]; LANES] = std::array::from_fn(|_| std::array::from_fn(|slot| {
                if slot < 3 {
                    // Registers may hold anything above a number of 32 bits
                    singles[draw(range)] | if round % 3 == 0 { 0xFFFF_FFFF << 32 } else { 0 }
                } else {
                    doubles[draw(range)]
                }
            }));
            let control = MXCSR_DEFAULT | (draw(4) as u64) << fp::ROUND_SHIFT | if round % 7 == 0 { 0x8000 } else { 0 };
            let envs: [u64; LANES] = std::array::from_fn(|_| control | flags[draw(flags.len())]);
            let slots: Vec<usize> = (8..8 + count).chain([MXCSR]).collect();
            check_block_against_interp(&block, |k, emu| {
                for (slot, &val) in inputs[k].iter().enumerate() { emu.regs.set(1 + slot, val); }
                emu.regs.set(20, 0);
                emu.regs.set(MXCSR, envs[k]);
            }, &slots);
        }
    }

    extern "C" fn test_mix(a: u64, b: u64, c: u64) -> u64 {
        a.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ b.rotate_left(17) ^ c.wrapping_add(0x1234_5678)
    }

    fn edge_values(w: u8) -> Vec<u64> {
        let m = mask(w);
        let sign = 1u64 << (w - 1);
        vec![0, 1, 2, m, m - 1, sign, sign - 1, sign | 1, 0x5555_5555_5555_5555 & m, 0xAAAA_AAAA_AAAA_AAAA & m]
    }

    #[test]
    fn all_operations_match_interpreter() {
        let mut rng = Rng::new_with_seed(0xC0FFEE);
        let bin_ops = [
            Code::Add, Code::Sub, Code::Mul, Code::MulHU, Code::MulHS,
            Code::DivU, Code::DivS, Code::RemU, Code::RemS,
            Code::And, Code::Or, Code::Xor,
            Code::Shl, Code::Shr, Code::Sar, Code::Ror,
            Code::Eq, Code::Ne, Code::LtU, Code::LeU, Code::LtS, Code::LeS,
        ];
        // Test every binary op and width with (reg, reg), (reg, const), and (const, reg)
        for &code in &bin_ops {
            for w in [8u8, 16, 32, 64] {
                let m = mask(w);
                let edges = edge_values(w);
                let consts = [0u64, 1, m, 1u64 << (w - 1), 0x1234_5678 & m, 0x1234_5678_9ABC_DEF0 & m];
                // (reg, reg)
                let mut b = Builder::new(64);
                b.begin(0x1000);
                let (x, y) = (b.get(1), b.get(2));
                let r = b.push(code, w, x, y, y, 0);
                b.set(3, r);
                if code.is_comparison() {
                    // Also test unfused mask feeding Select
                    let (t, f) = (b.get(4), b.get(5));
                    let sel = b.select(r, t, f);
                    b.set(6, sel);
                }
                b.stop(Stop::Syscall, 0);
                let block = Arc::new(b.finish(0x1000, 0));
                let slots: &[usize] = if code.is_comparison() { &[3, 6] } else { &[3] };
                for round in 0..8 {
                    let mut a_vals = [0u64; LANES];
                    let mut b_vals = [0u64; LANES];
                    for k in 0..LANES {
                        a_vals[k] = if round < 4 { edges[(round * 4 + k) % edges.len()] } else { rng.rng() as u64 & m };
                        b_vals[k] = if round < 4 { edges[(round * 4 + k * 3 + 1) % edges.len()] } else { rng.rng() as u64 & m };
                    }
                    check_block_against_interp(&block, |k, emu| {
                        emu.regs.set(1, a_vals[k]);
                        emu.regs.set(2, b_vals[k]);
                        emu.regs.set(4, 0x1111_0000 + k as u64);
                        emu.regs.set(5, 0x2222_0000 + k as u64);
                    }, slots);
                }
                // (reg, const) and (const, reg)
                for &c in &consts {
                    for swap in [false, true] {
                        let mut b = Builder::new(64);
                        b.begin(0x1000);
                        let x = b.get(1);
                        let cv = b.c(c);
                        let (l, r_op) = if swap { (cv, x) } else { (x, cv) };
                        let r = b.push(code, w, l, r_op, r_op, 0);
                        b.set(3, r);
                        b.stop(Stop::Syscall, 0);
                        let block = Arc::new(b.finish(0x1000, 0));
                        let vals: [u64; LANES] = std::array::from_fn(|k| edges[(k * 2 + swap as usize) % edges.len()]);
                        check_block_against_interp(&block, |k, emu| emu.regs.set(1, vals[k]), &[3]);
                    }
                }
            }
        }

        // Unary integer operations across every width
        for &code in &[Code::Clz, Code::Ctz, Code::Popcnt, Code::Bswap, Code::Zext] {
            for w in [8u8, 16, 32, 64] {
                let m = mask(w);
                let edges = edge_values(w);
                let mut b = Builder::new(64);
                b.begin(0x1000);
                let x = b.get(1);
                let r = b.push(code, w, x, x, x, 0);
                b.set(3, r);
                b.stop(Stop::Syscall, 0);
                let block = Arc::new(b.finish(0x1000, 0));
                for round in 0..4 {
                    let vals: [u64; LANES] = std::array::from_fn(|k| {
                        let v = if round < 3 { edges[(round * 4 + k) % edges.len()] } else { rng.rng() as u64 & m };
                        // Zext ignores upper bits, so add garbage above `w`
                        if code == Code::Zext && w < 64 { v | ((rng.rng() as u64) << w) } else { v }
                    });
                    check_block_against_interp(&block, |k, emu| emu.regs.set(1, vals[k]), &[3]);
                }
            }
        }

        // Sext across every (from, to) pair
        for from in [8u8, 16, 32] {
            for to in [16u8, 32, 64] {
                if from >= to { continue; }
                let edges = edge_values(from);
                let mut b = Builder::new(64);
                b.begin(0x1000);
                let x = b.get(1);
                let r = b.push(Code::Sext, from, x, x, x, to as u64);
                b.set(3, r);
                b.stop(Stop::Syscall, 0);
                let block = Arc::new(b.finish(0x1000, 0));
                for round in 0..3 {
                    let vals: [u64; LANES] = std::array::from_fn(|k| {
                        edges[(round * 4 + k) % edges.len()] | ((rng.rng() as u64) << from)
                    });
                    check_block_against_interp(&block, |k, emu| emu.regs.set(1, vals[k]), &[3]);
                }
            }
        }

        // Fused comparison + Select, raw Select, and pure Call
        {
            for &cmp in &[Code::Eq, Code::Ne, Code::LtU, Code::LeU, Code::LtS, Code::LeS] {
                let mut b = Builder::new(64);
                b.begin(0x1000);
                let (a, b_v, t, f) = (b.get(1), b.get(2), b.get(4), b.get(5));
                let cond = b.push(cmp, 64, a, b_v, b_v, 0);
                let sel = b.select(cond, t, f);
                b.set(3, sel);
                let raw_sel = b.select(a, t, f);
                b.set(6, raw_sel);
                let called = b.call(test_mix, a, b_v, t);
                b.set(7, called);
                b.stop(Stop::Syscall, 0);
                let block = Arc::new(b.finish(0x1000, 0));
                let a_vals = [0u64, 1, u64::MAX, 1 << 63];
                let b_vals = [0u64, 2, 1 << 63, 1 << 63];
                check_block_against_interp(&block, |k, emu| {
                    emu.regs.set(1, a_vals[k]);
                    emu.regs.set(2, b_vals[k]);
                    emu.regs.set(4, 0xAAAA_0000 + k as u64);
                    emu.regs.set(5, 0xBBBB_0000 + k as u64);
                }, &[3, 6, 7]);
            }
        }

        // Packed binary operations across all widths
        let packed_bin = [
            Code::PAdd, Code::PSub, Code::PMul, Code::PEq, Code::PGtS,
            Code::PMinU, Code::PMaxU, Code::PMinS, Code::PMaxS,
        ];
        for &code in &packed_bin {
            for w in [8u8, 16, 32, 64] {
                let mut b = Builder::new(64);
                b.begin(0x1000);
                let (x, y) = (b.get(1), b.get(2));
                let r = b.push(code, w, x, y, y, 0);
                b.set(3, r);
                b.stop(Stop::Syscall, 0);
                let block = Arc::new(b.finish(0x1000, 0));
                let a_vals = [0u64, !0u64, 0x807F_0100_FFFE_8001, rng.rng() as u64];
                let b_vals = [0u64, 0x0101_0101_0101_0101, 0x7F80_FF00_0001_7FFF, rng.rng() as u64];
                check_block_against_interp(&block, |k, emu| {
                    emu.regs.set(1, a_vals[k]);
                    emu.regs.set(2, b_vals[k]);
                }, &[3]);
            }
        }

        // Packed shifts, PMask, PZipLow, PZipHigh
        for &code in &[Code::PShl, Code::PShr, Code::PSar] {
            for w in [8u8, 16, 32, 64] {
                for &imm in &[0u64, 1, (w / 2) as u64, (w - 1) as u64] {
                    let mut b = Builder::new(64);
                    b.begin(0x1000);
                    let x = b.get(1);
                    let r = b.push(code, w, x, x, x, imm);
                    b.set(3, r);
                    b.stop(Stop::Syscall, 0);
                    let block = Arc::new(b.finish(0x1000, 0));
                    let vals = [0u64, !0u64, 0x8000_8001_7FFF_0080, rng.rng() as u64];
                    check_block_against_interp(&block, |k, emu| emu.regs.set(1, vals[k]), &[3]);
                }
            }
        }
        for w in [8u8, 16, 32, 64] {
            let mut b = Builder::new(64);
            b.begin(0x1000);
            let x = b.get(1);
            let r = b.push(Code::PMask, w, x, x, x, 0);
            b.set(3, r);
            b.stop(Stop::Syscall, 0);
            let block = Arc::new(b.finish(0x1000, 0));
            let vals = [0u64, !0u64, 0x8001_7F80_00FF_8000, 0x7FFF_8000_FFFF_0001];
            check_block_against_interp(&block, |k, emu| emu.regs.set(1, vals[k]), &[3]);
        }
        for &code in &[Code::PZipLow, Code::PZipHigh] {
            for w in [8u8, 16, 32] {
                let mut b = Builder::new(64);
                b.begin(0x1000);
                let (x, y) = (b.get(1), b.get(2));
                let r = b.push(code, w, x, y, y, 0);
                b.set(3, r);
                b.stop(Stop::Syscall, 0);
                let block = Arc::new(b.finish(0x1000, 0));
                let a_vals = [0x0102_0304_0506_0708, 0x1112_1314_1516_1718, 0x2122_2324_2526_2728, 0x3132_3334_3536_3738];
                let b_vals = [0xA1A2_A3A4_A5A6_A7A8, 0xB1B2_B3B4_B5B6_B7B8, 0xC1C2_C3C4_C5C6_C7C8, 0xD1D2_D3D4_D5D6_D7D8];
                check_block_against_interp(&block, |k, emu| {
                    emu.regs.set(1, a_vals[k]);
                    emu.regs.set(2, b_vals[k]);
                }, &[3]);
            }
        }
    }

    #[test]
    fn loads_and_stores_at_all_offsets_and_permissions() {
        let rw = Perm(PermBit::Read as u8 | PermBit::Write as u8);
        let ro = Perm(PermBit::Read as u8);
        let wo = Perm(PermBit::Write as u8);
        for uninit in [UninitMode::Off, UninitMode::Word, UninitMode::Precise, UninitMode::Strict] {
            let mut base = Emulator::new(Arch::Riscv64, 1 << 20, uninit);
            let region = base.memory.alloc(128).unwrap().0 as u64;
            let fresh_region = base.memory.alloc(128).unwrap().0 as u64;
            // Fill `region` with distinct bytes per position
            let data: Vec<u8> = (0..128u8).map(|i| i.wrapping_mul(37).wrapping_add(0x83)).collect();
            base.memory.map(VirtAddr(region as usize), 128, &data, rw).unwrap();

            for w in [8u8, 16, 32, 64] {
                for off in 0..8u64 {
                    // 1. Uniform SP-relative load (zero-ext and sign-ext) and store
                    let mut b = Builder::new(64);
                    b.begin(0x1000);
                    let sp = b.get(2);
                    let addr = b.add_c(64, sp, off);
                    let loaded = b.load(w, addr);
                    b.set(10, loaded);
                    if w < 64 {
                        let loaded2 = b.load(w, addr);
                        let sext = b.sext(w, 64, loaded2);
                        b.set(11, sext);
                    }
                    let dst_base = b.get(12);
                    let dst_addr = b.add_c(64, dst_base, off);
                    let val = b.get(13);
                    b.store(w, dst_addr, val);
                    b.stop(Stop::Syscall, 0);
                    let block = Arc::new(b.finish(0x1000, 0));

                    // Uniform writable store AND uniform fresh store
                    for &store_base in &[region + 64, fresh_region] {
                        let mut lanes = base.fork_lanes(LANES);
                        let mut refs: Vec<Emulator> = (0..LANES).map(|_| base.fork()).collect();
                        for k in 0..LANES {
                            // Make memory contents differ across lanes
                            let extra = [0x11u8 * (k as u8 + 1); 16];
                            lanes[k].memory.write_from(VirtAddr(region as usize + 16), &extra).unwrap();
                            refs[k].memory.write_from(VirtAddr(region as usize + 16), &extra).unwrap();
                            for emu in [&mut lanes[k], &mut refs[k]] {
                                emu.regs.set(2, region + 16);
                                emu.regs.set(12, store_base);
                                emu.regs.set(13, 0xCAFE_BABE_1234_5678u64.wrapping_add(k as u64 * 0x0101_0101_0101_0101));
                            }
                        }
                        assert_eq!(run_block(&block, &mut lanes), Reason::Stop);
                        for k in 0..LANES {
                            assert_eq!(refs[k].interpret(&block, 100), Err(EmuExit::Syscall));
                            assert_eq!(lanes[k].regs.get(10), refs[k].regs.get(10), "uniform load w={w} off={off} lane={k}");
                            if w < 64 {
                                assert_eq!(lanes[k].regs.get(11), refs[k].regs.get(11), "uniform sext load w={w} off={off} lane={k}");
                            }
                            assert_eq!(lanes[k].memory.first_difference(&refs[k].memory), None, "uniform store w={w} off={off} {uninit:?} lane={k}");
                        }
                    }

                    // 2. Divergent addresses across lanes (mix of offsets inside and across words)
                    let mut b = Builder::new(64);
                    b.begin(0x1000);
                    let addr = b.get(10);
                    let loaded = b.load(w, addr);
                    b.set(11, loaded);
                    let saddr = b.get(12);
                    let val = b.get(13);
                    b.store(w, saddr, val);
                    b.stop(Stop::Syscall, 0);
                    let block = Arc::new(b.finish(0x1000, 0));

                    let mut lanes = base.fork_lanes(LANES);
                    let mut refs: Vec<Emulator> = (0..LANES).map(|_| base.fork()).collect();
                    for k in 0..LANES {
                        let lane_off = (off + k as u64 * 3) % 8;
                        let target = if k % 2 == 0 { region + 64 + k as u64 * 16 + lane_off } else { fresh_region + k as u64 * 16 + lane_off };
                        for emu in [&mut lanes[k], &mut refs[k]] {
                            emu.regs.set(10, region + k as u64 * 16 + lane_off);
                            emu.regs.set(12, target);
                            emu.regs.set(13, 0xDEAD_BEEF_0000_0000 | ((k as u64 + 1) * 0x1357_2468));
                        }
                    }
                    assert_eq!(run_block(&block, &mut lanes), Reason::Stop);
                    for k in 0..LANES {
                        assert_eq!(refs[k].interpret(&block, 100), Err(EmuExit::Syscall));
                        assert_eq!(lanes[k].regs.get(11), refs[k].regs.get(11), "divergent load w={w} off={off} lane={k}");
                        assert_eq!(lanes[k].memory.first_difference(&refs[k].memory), None, "divergent store w={w} off={off} {uninit:?} lane={k}");
                    }
                }

                // 3. One lane fails permissions: must return Reason::Interpret without corrupting other lanes
                // Load failure on lane 2 (write-only memory), both equal and divergent addresses
                for divergent in [false, true] {
                    let mut b = Builder::new(64);
                    b.begin(0x1000);
                    let a = b.get(10);
                    let v = b.load(w, a);
                    b.set(11, v);
                    b.stop(Stop::Syscall, 0);
                    let block = Arc::new(b.finish(0x1000, 0));

                    let mut lanes = base.fork_lanes(LANES);
                    lanes[2].memory.set_perms(VirtAddr(region as usize + 32), 16, wo).unwrap();
                    for k in 0..LANES {
                        lanes[k].regs.set(10, if divergent { region + 32 + if k == 2 { 0 } else { 16 } } else { region + 32 });
                    }
                    assert_eq!(run_block(&block, &mut lanes), Reason::Interpret, "load fault w={w} div={divergent}");
                    for k in 0..LANES { assert_eq!(lanes[k].pc(), 0x1000); }
                }

                // Store failure on lane 2 (read-only memory), both equal and divergent addresses
                for divergent in [false, true] {
                    let mut b = Builder::new(64);
                    b.begin(0x1000);
                    let a = b.get(10);
                    let v = b.get(11);
                    b.store(w, a, v);
                    b.stop(Stop::Syscall, 0);
                    let block = Arc::new(b.finish(0x1000, 0));

                    let mut lanes = base.fork_lanes(LANES);
                    let before = base.fork();
                    lanes[2].memory.set_perms(VirtAddr(region as usize + 32), 16, ro).unwrap();
                    for k in 0..LANES {
                        lanes[k].regs.set(10, if divergent { region + 32 + if k == 2 { 0 } else { 16 } } else { region + 32 });
                        lanes[k].regs.set(11, 0xFFFF_FFFF_FFFF_FFFF);
                    }
                    assert_eq!(run_block(&block, &mut lanes), Reason::Interpret, "store fault w={w} div={divergent}");
                    for k in 0..LANES {
                        assert_eq!(lanes[k].pc(), 0x1000);
                        // Other lanes must stay untouched so retrying an instruction cannot double-apply
                        if k != 2 {
                            assert_eq!(lanes[k].memory.first_difference(&before.memory), None, "store fault mutated lane {k}");
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn stress_splits_and_stucks_match_single_runs() {
        const ECALL: u32 = 0x0000_0073;
        let addi = |rd: u32, rs1: u32, imm: i32| (((imm as u32) & 0xfff) << 20) | (rs1 << 15) | (rd << 7) | 0x13;
        let andi = |rd: u32, rs1: u32, imm: i32| (((imm as u32) & 0xfff) << 20) | (rs1 << 15) | (7 << 12) | (rd << 7) | 0x13;
        let add = |rd: u32, rs1: u32, rs2: u32| (rs2 << 20) | (rs1 << 15) | (rd << 7) | 0x33;
        let xor = |rd: u32, rs1: u32, rs2: u32| (rs2 << 20) | (rs1 << 15) | (4 << 12) | (rd << 7) | 0x33;
        let sd = |rs2: u32, rs1: u32, imm: i32| {
            let u = imm as u32;
            (((u >> 5) & 0x7f) << 25) | (rs2 << 20) | (rs1 << 15) | (3 << 12) | ((u & 0x1f) << 7) | 0x23
        };
        let sb = |rs2: u32, rs1: u32, imm: i32| {
            let u = imm as u32;
            (((u >> 5) & 0x7f) << 25) | (rs2 << 20) | (rs1 << 15) | (0 << 12) | ((u & 0x1f) << 7) | 0x23
        };
        let ld = |rd: u32, rs1: u32, imm: i32| (((imm as u32) & 0xfff) << 20) | (rs1 << 15) | (3 << 12) | (rd << 7) | 0x03;
        let lbu = |rd: u32, rs1: u32, imm: i32| (((imm as u32) & 0xfff) << 20) | (rs1 << 15) | (4 << 12) | (rd << 7) | 0x03;
        let branch = |funct3: u32, rs1: u32, rs2: u32, off: i32| {
            let u = off as u32;
            (((u >> 12) & 1) << 31) | (((u >> 5) & 0x3f) << 25) | (rs2 << 20) | (rs1 << 15)
                | (funct3 << 12) | (((u >> 1) & 0xf) << 8) | (((u >> 11) & 1) << 7) | 0x63
        };
        let jal = |rd: u32, off: i32| {
            let u = off as u32;
            (((u >> 20) & 1) << 31) | (((u >> 1) & 0x3ff) << 21) | (((u >> 11) & 1) << 20)
                | (((u >> 12) & 0xff) << 12) | (rd << 7) | 0x6f
        };
        let jalr = |rd: u32, rs1: u32, imm: i32| (((imm as u32) & 0xfff) << 20) | (rs1 << 15) | (rd << 7) | 0x67;

        let (zero, ra, sp, t0, t1, t2) = (0, 1, 2, 5, 6, 7);
        let (a0, a1, a2, a3) = (10, 11, 12, 13);
        // Loop with a subroutine call (tests stack frames, Forget, Jump, JumpTo,
        // diverging branches, narrow stores/loads, and re-joining under stress).
        let program = [
            addi(t0, zero, 0),          // 0x00: acc = 0
            branch(0, a0, zero, 56),    // 0x04: if a0 == 0, goto 0x3c (done)
            andi(t1, a1, 1),            // 0x08: loop head
            branch(0, t1, zero, 16),    // 0x0c: if even, goto 0x1c
            jal(ra, 56),                // 0x10: call sub at 0x48
            add(t0, t0, a3),            // 0x14
            jal(zero, 12),              // 0x18: goto 0x24
            addi(t2, a1, 13),           // 0x1c: even path
            xor(t0, t0, t2),            // 0x20
            sb(t0, a2, 1),              // 0x24: narrow store + load
            lbu(t2, a2, 1),             // 0x28
            add(t0, t0, t2),            // 0x2c
            addi(a1, a1, 3),            // 0x30
            addi(a0, a0, -1),           // 0x34
            branch(1, a0, zero, -44),   // 0x38: bne a0, zero, 0x08
            sd(t0, a2, 8),              // 0x3c: store result
            sd(a1, a2, 16),             // 0x40
            ECALL,                      // 0x44: stop
            // Subroutine at 0x48: opens stack frame, stores/loads, returns via jalr
            addi(sp, sp, -32),          // 0x48
            addi(t2, a1, 77),           // 0x4c
            sd(t2, sp, 8),              // 0x50
            ld(a3, sp, 8),              // 0x54
            addi(sp, sp, 32),           // 0x58
            jalr(zero, ra, 0),          // 0x5c
        ];

        for uninit in [UninitMode::Off, UninitMode::Word, UninitMode::Precise, UninitMode::Strict] {
            let mut base = Emulator::new(Arch::Riscv64, 1 << 20, uninit);
            let code: Vec<u8> = program.iter().flat_map(|i| i.to_le_bytes()).collect();
            let base_pc = base.memory.reserve(code.len(), 16).unwrap();
            let rx = Perm(PermBit::Read as u8 | PermBit::Execute as u8);
            base.memory.map(base_pc, code.len(), &code, rx).unwrap();
            base.set_pc(base_pc.0 as u64);
            let stack = base.memory.alloc(512).unwrap().0 as u64 + 512;
            let out = base.memory.alloc(64).unwrap().0 as u64;
            base.set_reg(Register::Sp, stack);
            base.set_reg(Register::A2, out);
            base.engine = EngineKind::Jit;

            let mut group = Group::new(&base);
            group.set_stress(true);
            let mut single = base.fork();
            for round in [
                [(15u64, 2u64), (15, 3), (15, 4), (15, 5)],
                [(12, 1), (0, 7), (25, 8), (6, 19)],
                [(8, 0), (8, 0), (8, 0), (8, 0)],
            ] {
                group.reset(&base);
                for (lane, &(count, val)) in group.lanes.iter_mut().zip(&round) {
                    lane.coverage.mode = Mode::Edges;
                    lane.set_reg(Register::A0, count);
                    lane.set_reg(Register::A1, val);
                }
                let exits = group.run(|_, _, exit| Some(exit));

                for (i, &(count, val)) in round.iter().enumerate() {
                    single.reset(&base);
                    single.coverage.mode = Mode::Edges;
                    single.set_reg(Register::A0, count);
                    single.set_reg(Register::A1, val);
                    let expected = single.run();

                    let lane = &group.lanes[i];
                    assert_eq!(exits[i], expected, "{uninit:?} lane {i}");
                    assert_eq!(lane.instret, single.instret, "{uninit:?} lane {i} instret");
                    assert_eq!(lane.regs.save(), single.regs.save(), "{uninit:?} lane {i} regs");
                    assert_eq!(lane.memory.first_difference(&single.memory), None, "{uninit:?} lane {i} memory");
                    for slot in 0..SLOTS {
                        assert_eq!(lane.taint.get(slot), single.taint.get(slot), "{uninit:?} lane {i} taint {slot}");
                    }
                    assert_eq!(lane.coverage.signature(), single.coverage.signature(), "{uninit:?} lane {i} coverage");
                }
            }
        }
    }
}
