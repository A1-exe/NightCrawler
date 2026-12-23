// Code generator for one lane.
//
// Each block becomes a straight run of machine code with its rare cases behind
// it. Values live in host registers for as long as possible. Every guest
// register write goes to its slot, except where the block replaces it before
// anything but a fault could see it; the code that leaves the block early then
// does the missing writes.
//
// Register use:
//   rbp  slots of this lane              r14  0x0404040404040404, the read bits
//   r12  guest memory                    r15  instructions until the next event
//   r13  permissions of guest memory     rax, rcx, rdx, xmm14, xmm15  scratch
// All other registers hold values of the block.

use std::sync::Arc;

use crate::coverage::{branch_index, EDGE_FACTOR, EDGE_SHIFT, HASHED, LOG_SIZE, SATURATED};
use crate::jit::{LOG_HEADROOM, LOG_KEEP, LOG_RATIO};
use crate::il::taint::compares;
use crate::il::fp::{nan_rule, INT_HOST, INT_ROUND, NAN_ARM, NAN_HOST};
use crate::il::opt::{Analysis, Plan, NEVER};
use crate::heap::direct_call;
use crate::il::{forgotten, trimmed, Block, Code, Op, Stop, Val, KEEP_MODE, NO_OPERAND};
use crate::jit::asm::*;
use crate::jit::runtime::*;
use crate::mmu::WINDOW_32;
use crate::profile::{self, Activity, Amount};
use crate::state::{FP, MODE, PC, SLOTS};

const NONE: u8 = 0xFF;
const G_POOL: [u8; 7] = [RBX, RSI, RDI, R8, R9, R10, R11];
const X_POOL: std::ops::Range<u8> = 0..14;
const X_TEMP: u8 = 14;
const X_ZERO: u8 = 15;

// Everything that holds a copy of a value
#[derive(Clone, Copy)]
struct Place {
    g: u8,
    x: u8,
    spill: u8,
    slot: u8,
}

const NOWHERE: Place = Place { g: NONE, x: NONE, spill: NONE, slot: NONE };

// One copy of a value, for code that runs later
#[derive(Clone, Copy, Debug)]
enum Src { G(u8), X(u8), Spill(u8), Slot(u8), Const(u64) }

// How to leave the block in the middle of it
#[derive(Clone, Copy)]
struct Exit {
    // Instruction to continue at
    pc: u64,
    // Instructions that the block counted but did not finish
    refund: u32,
    // Range in `Gen::states` of the register writes that the block still owes
    start: u32,
    end: u32,
    // Comparisons that the instruction logged before it left for the
    // interpreter, which repeats them
    unlog: u32,
    // In a trace, the operation at which the interpreter takes over the block,
    // or NO_RESUME, and the range in `Gen::live` of the values that it reads
    resume: u32,
    live_start: u32,
    live_end: u32,
}

const NO_RESUME: u32 = u32::MAX;

// Most operations of a block that a trace can hand to the interpreter
pub const RESUME_SIZE: usize = 4096;

#[derive(Clone, Copy)]
enum Address { In(u8), Sum(u8, Rm), Const(u64) }

// Code that goes behind the block
#[derive(Clone, Copy)]
enum Cold {
    // `back` is None when this load proves a later unchecked access: the slow
    // path leaves directly for the interpreter so far memory, `Tail` or `wide`
    // loads never let a later unchecked inline access run.
    Load { slow: Label, back: Option<Label>, addr: u8, into: Place, w: u8, extend: u8, kind: u64, exit: Exit },
    // `fresh` handles a word that no store has touched since a new stack frame;
    // `bail` leaves directly for the interpreter when `locate` fails on a store
    // that proves a later unchecked store.
    Store { slow: Label, back: Label, fresh: Option<Label>, bail: Option<Label>, addr: u8, val: Src, w: u8, exit: Exit },
    // Leave the instruction at `from` for another block, with the edge to report
    // and the slots that only the rest of the block would write
    Go { at: Label, from: u64, target: u64, mode: Option<u64>, changes: bool, edge: Option<usize>, exit: Exit, later: Unwritten },
    // Slots that the block will not write after all, because it ends early
    Unwritten { at: Label, back: Label, slots: Unwritten },
    Trap { at: Label, stop: u64, operand: Src, exit: Exit },
    // The count of an edge went past 255, or (for groups) a hashed edge saw its
    // first visit on this lane
    Edge { at: Label, back: Label, counter: Rm, first: Option<(Label, Option<usize>)> },
    // An access of `w` bits at an address that is no multiple of its size. It may
    // still lie inside one word.
    Crooked { at: Label, back: Label, addr: u8, w: u8, slow: Label },
    // RAX and RDX hold the range, which is one word
    Forget { at: Label, back: Label },
    FixNan { at: Label, back: Label, rule: u64, operands: [Src; 3], x: u8 },
    // Evaluate an operation once more, in Rust
    Again { at: Label, back: Label, op: u64, operands: [Src; 3], x: u8 },
    FixInt { at: Label, back: Label, imm: u64, operand: Src, g: u8 },
    Divide { at: Label, back: Label, op: Op, dividend: Src, minus: bool, rem: bool },
    Helper { at: Label, back: Option<Label>, done: Exit, failed: u32, mode: Option<u64> },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Pin {
    G(u8),
    X(u8),
}

// Reusable buffers kept by the engine across translations
pub struct Workspace {
    pub a: Asm,
    pub links: Vec<Link>,
    pub marks: Vec<(u32, u64)>,
    info: Analysis,
    places: Vec<Place>,
    next: Vec<u32>,
    waiting: Vec<(u8, Val)>,
    states: Vec<(u8, Src)>,
    cold: Vec<Cold>,
    last_use: Vec<u32>,
    needed: Vec<Val>,
    live: Vec<(Val, Src)>,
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
            waiting: Vec::new(),
            states: Vec::new(),
            cold: Vec::new(),
            last_use: Vec::new(),
            needed: Vec::new(),
            live: Vec::new(),
        }
    }

    fn reset(&mut self, origin: usize) {
        self.a.reset(origin);
        self.links.clear();
        self.marks.clear();
    }
}

struct Graph {
    pinned: [Option<Pin>; SLOTS],
    pinned_g: u16,
    pinned_x: u16,
    members: Vec<((u64, u64), Label)>,
}

pub struct Gen<'a> {
    a: &'a mut Asm,
    block: &'a Arc<Block>,
    info: &'a Analysis,
    opts: &'a Options,
    // Value in each register
    g: [Val; 16],
    x: [Val; 16],
    // Registers that the current operation uses
    lock_g: u16,
    lock_x: u16,
    places: &'a mut Vec<Place>,
    next: &'a mut Vec<u32>,
    // Value that each slot holds, if the block knows it
    slots: [Val; SLOTS],
    waiting: &'a mut Vec<(u8, Val)>,
    states: &'a mut Vec<(u8, Src)>,
    spilled: [Val; SPILLS],
    cold: &'a mut Vec<Cold>,
    links: &'a mut Vec<Link>,
    // Number of the first link in the engine's list
    first_link: usize,
    // Current operation and instruction
    i: usize,
    pc: u64,
    done: u32,
    mode: Option<u64>,
    failed: bool,
    // Host offsets where guest instructions start
    marks: &'a mut Vec<(u32, u64)>,
    // Graph context when compiling a member of a loop graph
    graph: Option<&'a Graph>,
    // Counts of emitted and omitted memory checks in this block
    emitted_checks: u64,
    omitted_checks: u64,
    // Comparisons that the current instruction logged so far
    logged: u32,
    // For a trace: the operation that starts the current instruction, the
    // last operation that reads each value, the values that the interpreter
    // reads from the start of instruction `needed_at` on, and where the
    // values of each exit are
    insn_at: usize,
    last_use: &'a [u32],
    needed: &'a mut Vec<Val>,
    needed_at: usize,
    live: &'a mut Vec<(Val, Src)>,
}

// Offsets of a compiled unit inside `Workspace::code`
pub struct Unit {
    // Offset of the code behind the check of the instruction budget
    pub body: usize,
    // Offset of the code that runs rarely
    pub cold: usize,
}

// Emit one block into `work`, sharing links and marks across members of a graph
fn emit_block(
    work: &mut Workspace,
    block: &Arc<Block>,
    opts: &Options,
    first_link: usize,
    graph: Option<&Graph>,
    // Where code that rarely runs goes, unless it stays with the rest
    far: Option<usize>,
) -> Option<(usize, usize)> {
    let count = block.ops.len();
    {
        let _scope = profile::scope(if opts.trace == 0 { Activity::Optimize } else { Activity::TraceTranslate });
        // Each access to scattered memory needs its own lookup
        work.info.analyze(&block.ops, opts.word, opts.entries == 0, opts.trace != 0);
    }
    let _scope = profile::scope(if opts.trace == 0 { Activity::Generate } else { Activity::TraceTranslate });
    work.places.clear();
    work.places.resize(count, NOWHERE);
    work.next.clear();
    work.next.resize(count, NEVER);
    work.waiting.clear();
    work.states.clear();
    work.cold.clear();
    work.live.clear();
    work.last_use.clear();
    if opts.trace != 0 {
        if count > RESUME_SIZE { return None; }
        work.last_use.resize(count, 0);
        for i in 0..count {
            for &(val, _) in work.info.uses(i) { work.last_use[val as usize] = i as u32; }
        }
    }
    let link_start = work.links.len();
    let origin = work.a.origin;
    let mut gen = Gen {
        a: &mut work.a,
        block,
        info: &work.info,
        opts,
        g: [NO_OPERAND; 16],
        x: [NO_OPERAND; 16],
        lock_g: 0,
        lock_x: 0,
        places: &mut work.places,
        next: &mut work.next,
        slots: [NO_OPERAND; SLOTS],
        waiting: &mut work.waiting,
        states: &mut work.states,
        spilled: [NO_OPERAND; SPILLS],
        cold: &mut work.cold,
        links: &mut work.links,
        first_link,
        i: 0,
        pc: block.pc,
        done: 0,
        mode: Some(block.mode),
        failed: false,
        marks: &mut work.marks,
        graph,
        emitted_checks: 0,
        omitted_checks: 0,
        logged: 0,
        insn_at: 0,
        last_use: &work.last_use,
        needed: &mut work.needed,
        needed_at: usize::MAX,
        live: &mut work.live,
    };
    let bail = gen.a.label();
    gen.a.alu_imm(Alu::Sub, 64, Rm::R(R15), block.insns as i32);
    gen.a.jump_if(Cond::Sign, bail);
    // Groups stop at the meeting key so slower lanes can catch up
    let meet = (opts.lanes > 1).then(|| {
        let (at, back) = (gen.a.label(), gen.a.label());
        gen.a.load(64, RAX, gen.slot(WAIT_SP));
        gen.a.alu_store(Alu::Cmp, 64, gen.slot(opts.sp), RAX);
        gen.a.jump_if(Cond::AboveEqual, at);
        gen.a.bind(back);
        (at, back)
    });
    let body = gen.a.here() - origin;
    // A trace needs room in the log for every comparison of the block. A block
    // with few of them finds it in the headroom that the others leave (see
    // TRACE_STRETCH). Without room, it leaves, and Rust sorts the log before
    // it enters again.
    let traced = if opts.trace == 0 { 0 } else { block.ops.iter().filter(|op| compares(op.code)).count() };
    if traced > LOG_SIZE - LOG_HEADROOM - LOG_KEEP { return None; }
    let full = (traced > LOG_RATIO * block.insns as usize).then(|| {
        let full = gen.a.label();
        gen.a.lea(64, RDX, mem(LOG_AT, traced as i32 * 24));
        gen.a.alu(Alu::Cmp, 64, RDX, gen.slot(TRACE_LIMIT));
        gen.a.jump_if(Cond::Above, full);
        full
    });
    // While registers hold undefined bits, check inline whether the block may run
    let high = checks_high(block);
    let taint = opts.watch_taint.then(|| {
        let (at, back) = (gen.a.label(), gen.a.label());
        if high { gen.a.alu_imm(Alu::Cmp, 8, gen.slot(TAINTED), 0) } else { gen.a.test_imm(8, gen.slot(TAINTED), TAINTED_LOW as i32) }
        gen.a.jump_if(Cond::NotEqual, at);
        gen.a.bind(back);
        (at, back)
    });
    for i in 0..count { gen.operation(i); }
    let cold = gen.a.code.len();
    gen.cold_code(link_start, far);
    if let Some((at, back)) = taint {
        gen.mark_rare("check for undefined bits");
        let slow = gen.a.label();
        let insns = block.insns as i32;
        gen.a.bind(at);
        let halves = [(RAX, block.reads as u64, block.writes as u64), (RCX, (block.reads >> 64) as u64, (block.writes >> 64) as u64)];
        let halves = &halves[..1 + high as usize];
        for (i, &(reg, reads, _)) in halves.iter().enumerate() {
            gen.a.load(64, reg, gen.slot(LIVE + i));
            if reads != 0 {
                gen.a.constant(RDX, reads);
                gen.a.test(64, Rm::R(reg), RDX);
                gen.a.jump_if(Cond::NotEqual, slow);
            }
        }
        // The block will run and define what it writes
        for (i, &(reg, _, writes)) in halves.iter().enumerate() {
            gen.a.store(64, gen.slot(SAVED + i), reg);
            if writes != 0 {
                gen.a.constant(RDX, !writes);
                gen.a.alu(Alu::And, 64, reg, Rm::R(RDX));
                gen.a.store(64, gen.slot(LIVE + i), reg);
            }
        }
        gen.a.constant(RDX, &**block as *const Block as u64);
        gen.a.store(64, gen.slot(RUN_BLOCK), RDX);
        gen.a.store(64, gen.slot(RUN_BUDGET), R15);
        if opts.carries() && !block.carried(opts.sp).is_empty() {
            for i in 0..2 { gen.a.store_imm(64, gen.slot(CARRIED + i), 0); }
        }
        if high {
            gen.a.test(64, Rm::R(RAX), RAX);
            gen.a.set(Cond::NotEqual, RAX);
            gen.a.test(64, Rm::R(RCX), RCX);
            gen.a.set(Cond::NotEqual, RCX);
            gen.a.alu(Alu::Add, 32, RCX, Rm::R(RCX));
            gen.a.alu(Alu::Or, 32, RAX, Rm::R(RCX));
            gen.a.store(8, gen.slot(TAINTED), RAX);
        } else {
            gen.a.test(64, Rm::R(RAX), RAX);
            gen.a.jump_if(Cond::NotEqual, back);
            gen.a.alu_imm(Alu::And, 8, gen.slot(TAINTED), !(TAINTED_LOW as i32));
        }
        gen.a.jump(back);
        gen.a.bind(slow);
        gen.a.alu_imm(Alu::Add, 64, Rm::R(R15), insns);
        gen.set_slot(PC, block.pc);
        gen.leave(Reason::Continue);
    }

    if let Some(full) = full {
        gen.mark_rare("full log");
        gen.a.bind(full);
        gen.a.alu_imm(Alu::Add, 64, Rm::R(R15), block.insns as i32);
        gen.set_slot(PC, block.pc);
        gen.leave(Reason::Continue);
    }

    if let Some((at, back)) = meet {
        gen.mark_rare("meeting point");
        let stop = gen.a.label();
        gen.a.bind(at);
        gen.a.jump_if(Cond::Above, stop);
        gen.a.constant(RAX, block.pc);
        gen.a.alu(Alu::Cmp, 64, RAX, gen.slot(WAIT_PC));
        gen.a.jump_if(Cond::Below, back);
        gen.a.bind(stop);
        gen.a.alu_imm(Alu::Add, 64, Rm::R(R15), block.insns as i32);
        gen.set_slot(PC, block.pc);
        gen.leave(Reason::Meet);
    }

    gen.mark_rare("end of the budget");
    gen.a.bind(bail);
    gen.a.alu_imm(Alu::Add, 64, Rm::R(R15), block.insns as i32);
    gen.set_slot(PC, block.pc);
    gen.leave(Reason::Budget);
    if gen.failed { return None; }
    profile::amount(Amount::Checks, gen.emitted_checks);
    profile::amount(Amount::OmittedChecks, gen.omitted_checks);
    Some((body, cold))
}

// Returns None for a block with too many live values
pub fn compile(
    work: &mut Workspace,
    block: &Arc<Block>,
    opts: &Options,
    (origin, far): (usize, usize),
    first_link: usize,
) -> Option<Unit> {
    work.reset(origin);
    let (body, cold) = emit_block(work, block, opts, first_link, None, Some(far))?;
    work.a.resolve();
    Some(Unit { body, cold })
}

// Compile a loop graph: load pinned guest registers in the prologue, then emit
// every member block with direct internal jumps and pinned host registers.
pub fn compile_graph(
    work: &mut Workspace,
    members: &[Arc<Block>],
    pinned: &[(usize, Pin)],
    opts: &Options,
    origin: usize,
    first_link: usize,
) -> Option<Unit> {
    if members.is_empty() { return None; }
    work.reset(origin);
    let mut graph = Graph {
        pinned: [None; SLOTS],
        pinned_g: 0,
        pinned_x: 0,
        members: Vec::with_capacity(members.len()),
    };
    for &(slot, pin) in pinned {
        match pin {
            Pin::G(reg) => {
                debug_assert!(slot < 32);
                graph.pinned[slot] = Some(pin);
                graph.pinned_g |= 1 << reg;
                work.a.load(64, reg, opts.slot(slot));
            }
            Pin::X(reg) => {
                debug_assert!(slot >= FP && slot < SLOTS && (slot - FP).is_multiple_of(2));
                graph.pinned[slot] = Some(pin);
                graph.pinned_x |= 1 << reg;
                work.a.vmov_from(64, reg, opts.slot(slot));
            }
        }
    }
    for block in members {
        graph.members.push(((block.pc, block.mode), work.a.label()));
    }
    work.a.jump(graph.members[0].1);

    for (idx, block) in members.iter().enumerate() {
        work.a.bind(graph.members[idx].1);
        emit_block(work, block, opts, first_link, Some(&graph), None)?;
    }
    work.a.resolve();
    let cold = work.a.code.len();
    Some(Unit { body: 0, cold })
}

impl Gen<'_> {
    fn slot_memory(&self, slot: usize) -> Rm { self.opts.slot(slot) }
    fn pin(&self, slot: usize) -> Option<Pin> { self.graph?.pinned.get(slot).copied().flatten() }
    fn slot(&self, slot: usize) -> Rm {
        match self.pin(slot) {
            Some(Pin::G(reg)) => Rm::R(reg),
            Some(Pin::X(_)) => {
                debug_assert!(false, "slot {slot} is pinned in an XMM register");
                self.slot_memory(slot)
            }
            None => self.slot_memory(slot),
        }
    }

    fn spill_pinned(&mut self) {
        let Some(graph) = self.graph else { return; };
        for slot in 0..SLOTS {
            match graph.pinned[slot] {
                Some(Pin::G(reg)) => self.a.store(64, self.slot_memory(slot), reg),
                Some(Pin::X(reg)) => self.a.vmov_to(64, self.slot_memory(slot), reg),
                None => {}
            }
        }
    }

    fn reload_pinned(&mut self, slots: u128) {
        let Some(graph) = self.graph else { return; };
        for slot in 0..SLOTS {
            if slots >> slot & 1 == 0 { continue; }
            match graph.pinned[slot] {
                Some(Pin::G(reg)) => self.a.load(64, reg, self.slot_memory(slot)),
                Some(Pin::X(reg)) => self.a.vmov_from(64, reg, self.slot_memory(slot)),
                None => {}
            }
        }
    }

    // Store a constant into a slot
    fn set_slot(&mut self, slot: usize, val: u64) {
        let rm = self.slot(slot);
        if val as i64 == val as i32 as i64 {
            self.a.store_imm(64, rm, val as i32);
        } else {
            self.a.constant(RAX, val);
            self.a.store(64, rm, RAX);
        }
    }

    fn leave(&mut self, reason: Reason) {
        self.spill_pinned();
        self.a.constant(RAX, reason as u64);
        self.a.jump_at(self.opts.thunks.exit);
    }

    // ---- Values ----

    fn known(&self, val: Val) -> Option<u64> {
        let op = &self.block.ops[val as usize];
        (op.code == Code::Const).then_some(op.imm)
    }

    // The value as an immediate operand of `w` bits
    fn immediate(&self, val: Val, w: u8) -> Option<i32> {
        let val = self.known(val)?;
        (w <= 32 || val as i64 == val as i32 as i64).then_some(val as i32)
    }

    fn alive(&self, val: Val) -> bool { self.next[val as usize] != NEVER }

    // Whether nothing reads the value after the current operation
    fn dies(&self, val: Val) -> bool {
        self.info.uses(self.i).iter().find(|&&(v, _)| v == val).map_or(!self.alive(val), |&(_, next)| next == NEVER)
    }

    // A copy of the value that stays valid until the next operation
    fn source(&self, val: Val) -> Src {
        let place = self.places[val as usize];
        if let Some(val) = self.known(val) { return Src::Const(val); }
        match place {
            Place { g, .. } if g != NONE => Src::G(g),
            Place { x, .. } if x != NONE => Src::X(x),
            Place { spill, .. } if spill != NONE => Src::Spill(spill),
            Place { slot, .. } => {
                assert!(self.failed || slot != NONE, "value {val} of operation {} got lost", self.i);
                if slot == NONE { Src::Const(0) } else { Src::Slot(slot) }
            }
        }
    }

    fn spill_slot(&self, at: u8) -> Rm { mem(RSP, at as i32 * 8) }

    // Copy a value into a general register, which may be a scratch register
    fn fetch(&mut self, g: u8, from: Src) {
        match from {
            Src::G(from) => self.a.mov(g, from),
            Src::X(x) => self.a.vmov_to(64, Rm::R(g), x),
            Src::Spill(at) => self.a.load(64, g, self.spill_slot(at)),
            Src::Slot(slot) => match self.pin(slot as usize) {
                Some(Pin::X(p)) => self.a.vmov_to(64, Rm::R(g), p),
                _ => self.a.load(64, g, self.slot(slot as usize)),
            },
            Src::Const(val) => self.a.constant(g, val),
        }
    }

    fn put(&mut self, to: Rm, from: Src) {
        match from {
            Src::G(g) => self.a.store(64, to, g),
            Src::X(x) => self.a.vmov_to(64, to, x),
            Src::Slot(s) if matches!(self.pin(s as usize), Some(Pin::X(_))) => {
                let Some(Pin::X(p)) = self.pin(s as usize) else { unreachable!() };
                self.a.vmov_to(64, to, p);
            }
            Src::Const(val) if val as i64 == val as i32 as i64 => self.a.store_imm(64, to, val as i32),
            _ => {
                self.fetch(RAX, from);
                self.a.store(64, to, RAX);
            }
        }
    }

    fn put_slot(&mut self, slot: usize, from: Src) {
        if let Some(Pin::X(p)) = self.pin(slot) {
            match from {
                Src::X(x) => if p != x { self.a.vmovq(p, x); },
                Src::G(g) => self.a.vmov_from(64, p, Rm::R(g)),
                Src::Const(0) => self.a.vop(false, 0xEF, p, p, Rm::R(p)),
                Src::Const(val) => {
                    self.a.constant(RAX, val);
                    self.a.vmov_from(64, p, Rm::R(RAX));
                }
                Src::Spill(at) => self.a.vmov_from(64, p, self.spill_slot(at)),
                Src::Slot(s) => match self.pin(s as usize) {
                    Some(Pin::X(q)) => if p != q { self.a.vmovq(p, q); },
                    _ => self.a.vmov_from(64, p, self.slot(s as usize)),
                },
            }
            return;
        }
        self.put(self.slot(slot), from);
    }

    // ---- Register allocation ----

    fn release(&mut self, val: Val) {
        let place = std::mem::replace(&mut self.places[val as usize], NOWHERE);
        if place.g != NONE { self.g[place.g as usize] = NO_OPERAND; }
        if place.x != NONE { self.x[place.x as usize] = NO_OPERAND; }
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

    // Before a slot changes, save the value that only the slot holds
    fn vacate_slot(&mut self, slot: usize) {
        let old = std::mem::replace(&mut self.slots[slot], NO_OPERAND);
        if old == NO_OPERAND { return; }
        let place = self.places[old as usize];
        if self.alive(old) && place.g == NONE && place.x == NONE && place.spill == NONE {
            let at = self.new_spill(old);
            match self.pin(slot) {
                Some(Pin::X(p)) => self.a.vmov_to(64, self.spill_slot(at), p),
                _ => {
                    self.a.load(64, RAX, self.slot(slot));
                    self.a.store(64, self.spill_slot(at), RAX);
                }
            }
        }
        self.places[old as usize].slot = NONE;
    }

    // Write a value to its guest register
    fn write_slot(&mut self, slot: usize, val: Val) {
        if !self.waiting.is_empty() { self.waiting.retain(|&(at, _)| at as usize != slot); }
        if self.slots[slot] == val { return; }
        // The source may be the very slot that another one needs
        self.vacate_slot(slot);
        let from = self.source(val);
        self.put_slot(slot, from);
        if self.known(val).is_none() && self.places[val as usize].slot == NONE && self.alive(val) {
            self.places[val as usize].slot = slot as u8;
            self.slots[slot] = val;
        }
    }

    // Make sure that a value survives the loss of its register
    fn save(&mut self, val: Val) {
        let place = self.places[val as usize];
        if self.known(val).is_some() || place.spill != NONE || place.slot != NONE { return; }
        // A waiting write may as well happen now, unless something still needs
        // what the slot holds
        let free = |slot: u8| {
            let old = self.slots[slot as usize];
            old == NO_OPERAND || !self.alive(old)
        };
        if let Some(&(slot, _)) = self.waiting.iter().find(|&&(slot, v)| v == val && free(slot)) {
            self.write_slot(slot as usize, val);
            return;
        }
        let from = self.source(val);
        let at = self.new_spill(val);
        self.put(self.spill_slot(at), from);
    }

    // Find a register, and evict the value with the most distant use if needed
    fn pick(&self, regs: &[Val; 16], pool: impl Iterator<Item = u8> + Clone, locked: u16) -> Option<u8> {
        let free = pool.clone().find(|&r| regs[r as usize] == NO_OPERAND && locked >> r & 1 == 0);
        free.or_else(|| {
            pool.filter(|&r| locked >> r & 1 == 0).max_by_key(|&r| self.next[regs[r as usize] as usize])
        })
    }

    fn alloc_g(&mut self) -> u8 {
        let pinned = self.graph.map_or(0, |g| g.pinned_g) | if self.opts.trace != 0 { 1 << LOG_AT } else { 0 };
        let Some(g) = self.pick(&self.g, G_POOL.into_iter().filter(|&r| pinned >> r & 1 == 0), self.lock_g) else {
            self.failed = true;
            return RAX;
        };
        let old = self.g[g as usize];
        if old != NO_OPERAND {
            if self.places[old as usize].x == NONE { self.save(old); }
            self.places[old as usize].g = NONE;
            self.g[g as usize] = NO_OPERAND;
        }
        self.lock_g |= 1 << g;
        g
    }

    fn alloc_x(&mut self) -> u8 {
        let pinned = self.graph.map_or(0, |g| g.pinned_x);
        let Some(x) = self.pick(&self.x, X_POOL.filter(|&r| pinned >> r & 1 == 0), self.lock_x) else {
            self.failed = true;
            return X_TEMP;
        };
        let old = self.x[x as usize];
        if old != NO_OPERAND {
            if self.places[old as usize].g == NONE { self.save(old); }
            self.places[old as usize].x = NONE;
            self.x[x as usize] = NO_OPERAND;
        }
        self.lock_x |= 1 << x;
        x
    }

    // Bring a value into a general register
    fn use_g(&mut self, val: Val) -> u8 {
        let g = self.places[val as usize].g;
        if g != NONE {
            self.lock_g |= 1 << g;
            return g;
        }
        let from = self.source(val);
        if let Src::X(x) = from { self.lock_x |= 1 << x; }
        let g = self.alloc_g();
        self.fetch(g, from);
        self.g[g as usize] = val;
        self.places[val as usize].g = g;
        g
    }

    // Bring a value into a vector register
    fn use_x(&mut self, val: Val) -> u8 {
        let x = self.places[val as usize].x;
        if x != NONE {
            self.lock_x |= 1 << x;
            return x;
        }
        let from = self.source(val);
        if let Src::G(g) = from { self.lock_g |= 1 << g; }
        let x = self.alloc_x();
        match from {
            Src::G(g) => self.a.vmov_from(64, x, Rm::R(g)),
            Src::X(_) => unreachable!(),
            Src::Spill(at) => self.a.vmov_from(64, x, self.spill_slot(at)),
            Src::Slot(slot) => match self.pin(slot as usize) {
                Some(Pin::X(p)) => self.a.vmovq(x, p),
                _ => self.a.vmov_from(64, x, self.slot(slot as usize)),
            },
            Src::Const(0) => self.a.vop(false, 0xEF, x, x, Rm::R(x)),
            Src::Const(val) => {
                self.a.constant(RAX, val);
                self.a.vmov_from(64, x, Rm::R(RAX));
            }
        }
        self.x[x as usize] = val;
        self.places[val as usize].x = x;
        x
    }

    // Use a value where a register or memory operand fits
    fn use_rm(&mut self, val: Val) -> Rm {
        if self.known(val).is_none() && self.dies(val) {
            match self.source(val) {
                Src::Spill(at) => return self.spill_slot(at),
                Src::Slot(slot) if !matches!(self.pin(slot as usize), Some(Pin::X(_))) => {
                    return self.slot(slot as usize);
                }
                _ => {}
            }
        }
        Rm::R(self.use_g(val))
    }

    // A register with a copy of the value that the operation may overwrite
    fn take(&mut self, val: Val) -> u8 {
        let g = self.places[val as usize].g;
        if g != NONE && self.dies(val) {
            self.lock_g |= 1 << g;
            self.g[g as usize] = NO_OPERAND;
            self.places[val as usize].g = NONE;
            // The value remains reachable only if something else holds it
            return g;
        }
        let from = self.source(val);
        match from {
            Src::G(g) => self.lock_g |= 1 << g,
            Src::X(x) => self.lock_x |= 1 << x,
            _ => {}
        }
        let into = self.alloc_g();
        self.fetch(into, from);
        into
    }

    fn define_g(&mut self, g: u8) {
        let val = self.i as Val;
        if self.info.first_use[self.i] == NEVER { return; }
        self.g[g as usize] = val;
        self.places[self.i].g = g;
    }

    fn define_x(&mut self, x: u8) {
        let val = self.i as Val;
        if self.info.first_use[self.i] == NEVER { return; }
        self.x[x as usize] = val;
        self.places[self.i].x = x;
    }

    fn exit_at(&mut self, pc: u64, finished: u32) -> Exit {
        let start = self.states.len() as u32;
        for at in 0..self.waiting.len() {
            let (slot, val) = self.waiting[at];
            let src = self.source(val);
            self.states.push((slot, src));
        }
        Exit { pc, refund: self.block.insns - finished, start, end: self.states.len() as u32, unlog: 0, resume: NO_RESUME, live_start: 0, live_end: 0 }
    }

    // The exit that repeats the current instruction
    fn retry(&mut self) -> Exit { Exit { unlog: self.logged, ..self.exit_at(self.pc, self.done - 1) } }

    // The same for a memory access that the interpreter repeats. In a trace,
    // it does so as part of this block.
    fn retry_access(&mut self) -> Exit {
        let mut exit = self.retry();
        if self.opts.trace != 0 { self.resume(&mut exit, self.insn_at); }
        exit
    }

    // Let the interpreter take over the block at operation `at`, which starts an
    // instruction. A trace must record what the interpreter would record for
    // the whole block, and the block that starts at that instruction may differ:
    // the builder folds constants that the instructions before set. So the
    // interpreter goes on with this block, and needs the values that operations
    // before `at` computed for later ones.
    fn resume(&mut self, exit: &mut Exit, at: usize) {
        debug_assert_eq!(self.block.ops[at].code, Code::Insn);
        if self.needed_at != at {
            self.needed.clear();
            self.needed.extend((0..at as Val).filter(|&val| self.last_use[val as usize] >= at as u32));
            self.needed_at = at;
        }
        let start = self.live.len() as u32;
        for n in 0..self.needed.len() {
            let val = self.needed[n];
            let place = self.places[val as usize];
            let placed = place.g != NONE || place.x != NONE || place.spill != NONE || place.slot != NONE;
            if !placed && self.known(val).is_none() {
                // The interpreter runs the whole block instead
                self.failed = true;
                return;
            }
            let src = self.source(val);
            self.live.push((val, src));
        }
        *exit = Exit { resume: at as u32, live_start: start, live_end: self.live.len() as u32, ..*exit };
    }

    // Leave the values that the interpreter needs to go on with the block
    fn hand_over(&mut self, exit: &Exit) {
        if exit.resume == NO_RESUME { return; }
        self.a.load(64, RDX, self.slot(RESUME_AT));
        for at in exit.live_start..exit.live_end {
            let (val, src) = self.live[at as usize];
            self.put(mem(RDX, val as i32 * 8), src);
        }
        self.a.store_imm(64, self.slot(RESUME_OP), exit.resume as i32);
        self.a.constant(RAX, Arc::as_ptr(self.block) as u64);
        self.a.store(64, self.slot(RESUME_BLOCK), RAX);
    }

    // ---- Operations ----

    // Append the site and the operands of a comparison to the log of the trace,
    // as the interpreter would record them
    fn log(&mut self, op: &Op) {
        let (a, b) = (self.source(op.a), self.source(op.b));
        self.put(mem(LOG_AT, 0), Src::Const(self.pc));
        self.put(mem(LOG_AT, 8), a);
        self.put(mem(LOG_AT, 16), b);
        self.a.alu_imm(Alu::Add, 64, Rm::R(LOG_AT), 24);
        self.logged += 1;
    }

    fn operation(&mut self, i: usize) {
        let op = self.block.ops[i];
        self.i = i;
        self.lock_g = 0;
        self.lock_x = 0;
        self.next[i] = self.info.first_use[i];
        if op.code == Code::Insn { self.insn_at = i; }
        if self.opts.trace != 0 && compares(op.code) {
            debug_assert!(self.info.plan[i] != Plan::Skip, "a trace skips a comparison");
            self.log(&op);
        }
        match self.info.plan[i] {
            Plan::Skip | Plan::Fused => return,
            Plan::Alias => {
                // Take over everything that holds the operand
                let place = std::mem::replace(&mut self.places[op.a as usize], NOWHERE);
                let val = i as Val;
                if place.g != NONE { self.g[place.g as usize] = val; }
                if place.x != NONE { self.x[place.x as usize] = val; }
                if place.spill != NONE { self.spilled[place.spill as usize] = val; }
                self.places[i] = place;
                self.next[op.a as usize] = NEVER;
                return;
            }
            Plan::Emit => self.emit(&op),
            Plan::Logged => {}
        }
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

    fn emit(&mut self, op: &Op) {
        use Code::*;
        let w = op.w;
        match op.code {
            // This code runs only while its operands are defined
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
                self.logged = 0;
                if profile::sampling() { self.marks.push((self.a.code.len() as u32, op.imm)); }
            }
            Set => {
                let slot = op.imm as usize;
                if slot == MODE { self.mode = self.known(op.a); }
                if self.info.waits[self.i] {
                    if !self.waiting.is_empty() { self.waiting.retain(|&(at, _)| at as usize != slot); }
                    self.waiting.push((slot as u8, op.a));
                    return;
                }
                // Keep a value at hand that the block reads again
                if self.known(op.a).is_none() && !self.dies(op.a) {
                    if let Src::Spill(_) | Src::Slot(_) = self.source(op.a) {
                        if slot >= FP { self.use_x(op.a); } else { self.use_g(op.a); }
                    }
                }
                self.write_slot(slot, op.a);
            }
            And | Or | Xor if self.in_vectors(op) => {
                let opcode = match op.code { And => 0xDB, Or => 0xEB, _ => 0xEF };
                let (a, b) = (self.use_x(op.a), self.use_x(op.b));
                let x = self.alloc_x();
                self.a.vop(false, opcode, x, a, Rm::R(b));
                self.define_x(x);
            }
            Add => self.addition(op),
            Sub | And | Or | Xor => {
                let kind = match op.code { Sub => Alu::Sub, And => Alu::And, Or => Alu::Or, _ => Alu::Xor };
                // Start from the operand that the operation uses up
                let swap = op.code != Sub && self.known(op.b).is_none() && !self.dies(op.a) && self.dies(op.b)
                    && self.places[op.b as usize].g != NONE;
                let (a, b) = if swap { (op.b, op.a) } else { (op.a, op.b) };
                let wide = if op.code == Sub && w <= 32 { 32 } else { 64 };
                if op.code == And && self.immediate(b, 32).is_some() && self.known(b).unwrap() >> 32 == 0 {
                    // Clears the upper half as well
                    let imm = self.known(b).unwrap();
                    if matches!(imm, 0xFF | 0xFFFF | 0xFFFF_FFFF) {
                        let width = imm.count_ones() as u8;
                        let a = self.use_rm(a);
                        let g = self.alloc_g();
                        self.a.load(width, g, a);
                        self.define_g(g);
                        return;
                    }
                    let g = self.take(a);
                    self.a.alu_imm(Alu::And, 32, Rm::R(g), imm as i32);
                    self.define_g(g);
                    return;
                }
                let g = match self.immediate(b, wide) {
                    Some(imm) => {
                        let g = self.take(a);
                        self.a.alu_imm(kind, wide, Rm::R(g), imm);
                        g
                    }
                    None => {
                        let b = self.use_rm(b);
                        let g = self.take(a);
                        self.a.alu(kind, wide, g, b);
                        g
                    }
                };
                if op.code == Sub { self.truncate(g, w); }
                self.define_g(g);
            }
            Mul => {
                let wide = if w <= 32 { 32 } else { 64 };
                let g = match self.immediate(op.b, wide) {
                    Some(imm) => {
                        let a = self.use_rm(op.a);
                        let g = self.alloc_g();
                        self.a.imul_imm(wide, g, a, imm);
                        g
                    }
                    None => {
                        let b = self.use_rm(op.b);
                        let g = self.take(op.a);
                        self.a.imul(wide, g, b);
                        g
                    }
                };
                self.truncate(g, w);
                self.define_g(g);
            }
            MulHU | MulHS => {
                let (a, b) = (self.use_g(op.a), self.use_g(op.b));
                let g = self.alloc_g();
                if w == 64 {
                    self.a.mov(RAX, a);
                    self.a.unary(if op.code == MulHU { Unary::Mul } else { Unary::Imul }, 64, Rm::R(b));
                    self.a.mov(g, RDX);
                } else {
                    if op.code == MulHU {
                        self.a.load(64, RAX, Rm::R(a));
                        self.a.imul(64, RAX, Rm::R(b));
                    } else {
                        self.a.load_signed(w, 64, RAX, Rm::R(a));
                        self.a.load_signed(w, 64, RCX, Rm::R(b));
                        self.a.imul(64, RAX, Rm::R(RCX));
                    }
                    self.a.shift_imm(Shift::Shr, 64, Rm::R(RAX), w);
                    self.a.load(w, g, Rm::R(RAX));
                }
                self.define_g(g);
            }
            DivU | DivS | RemU | RemS => self.division(op),
            Shl | Shr | Sar | Ror => self.shift(op),
            Clz | Ctz | Popcnt | Bswap => {
                let a = self.use_g(op.a);
                let g = self.alloc_g();
                let wide = if w <= 32 { 32 } else { 64 };
                match op.code {
                    Clz => {
                        self.a.lzcnt(wide, g, Rm::R(a));
                        if w < 32 { self.a.alu_imm(Alu::Sub, 32, Rm::R(g), 32 - w as i32); }
                    }
                    Ctz if w < 32 => {
                        // A marker bit stops the count
                        self.a.mov(RAX, a);
                        self.a.alu_imm(Alu::Or, 32, Rm::R(RAX), 1 << w);
                        self.a.tzcnt(32, g, Rm::R(RAX));
                    }
                    Ctz => self.a.tzcnt(wide, g, Rm::R(a)),
                    Popcnt => self.a.popcnt(wide, g, Rm::R(a)),
                    _ => {
                        self.a.mov(g, a);
                        self.a.bswap(wide, g);
                        if w == 16 { self.a.shift_imm(Shift::Shr, 32, Rm::R(g), 16); }
                    }
                }
                self.define_g(g);
            }
            Zext => {
                let a = self.use_rm(op.a);
                let g = self.alloc_g();
                self.a.load(w, g, a);
                self.define_g(g);
            }
            Sext => {
                let a = self.use_rm(op.a);
                let g = self.alloc_g();
                let to = op.imm as u8;
                self.a.load_signed(w, if to <= 32 { 32 } else { 64 }, g, a);
                self.truncate(g, to);
                self.define_g(g);
            }
            Eq | Ne | LtU | LeU | LtS | LeS => {
                let operands = self.comparison(op);
                let g = self.alloc_g();
                let cond = self.compare(op, operands);
                self.a.set(cond, RAX);
                self.a.load(8, g, Rm::R(RAX));
                self.define_g(g);
            }
            Select => {
                let test = self.condition(op.a);
                let cond = self.decide(test);
                self.lock_g = 0;
                self.lock_x = 0;
                let (b, g) = if op.b == op.c { (self.use_rm(op.b), self.take(op.b)) } else {
                    let b = self.use_g(op.b);
                    (Rm::R(b), self.take(op.c))
                };
                self.a.cmov(cond, 64, g, b);
                self.define_g(g);
            }
            Load => self.load(op),
            Store => self.store(op),
            FAdd | FSub | FMul | FDiv | FSqrt | FMa | FConvert => self.float(op),
            FEq | FLt | FLe | FUnordered => {
                let (a, b) = (self.use_x(op.a), self.use_x(op.b));
                let g = self.alloc_g();
                let (first, second) = if matches!(op.code, FLt | FLe) { (b, a) } else { (a, b) };
                let opcode = if op.imm & 1 != 0 { 0x2F } else { 0x2E };
                self.a.vex(if w == 64 { P66 } else { P0 }, M0F, false, false, opcode, first, 0, Rm::R(second));
                match op.code {
                    FLt => self.a.set(Cond::Above, RAX),
                    FLe => self.a.set(Cond::AboveEqual, RAX),
                    FUnordered => self.a.set(Cond::Parity, RAX),
                    _ => {
                        self.a.set(Cond::Equal, RAX);
                        self.a.set(Cond::NoParity, RCX);
                        self.a.alu(Alu::And, 32, RAX, Rm::R(RCX));
                    }
                }
                self.a.load(8, g, Rm::R(RAX));
                self.define_g(g);
            }
            FFromInt => {
                let a = self.use_rm(op.a);
                let x = self.alloc_x();
                self.zero();
                let prefix = if op.imm == 32 { PF3 } else { PF2 };
                self.a.vex(prefix, M0F, w == 64, false, 0x2A, x, X_ZERO, a);
                self.define_x(x);
            }
            FToInt => {
                let a = self.use_x(op.a);
                let g = self.alloc_g();
                let to = op.imm as u8;
                let opcode = if op.imm & INT_ROUND != 0 { 0x2D } else { 0x2C };
                self.a.vex(if w == 32 { PF3 } else { PF2 }, M0F, to == 64, false, opcode, g, 0, Rm::R(a));
                if op.imm & 0xFF00 != INT_HOST {
                    // Subtracting one overflows only for the smallest integer
                    self.a.alu_imm(Alu::Cmp, to, Rm::R(g), 1);
                    let (at, back) = (self.a.label(), self.a.label());
                    self.a.jump_if(Cond::Overflow, at);
                    self.a.bind(back);
                    self.cold.push(Cold::FixInt { at, back, imm: op.imm | (w as u64) << 24, operand: Src::X(a), g });
                }
                self.define_g(g);
            }
            code if code.is_packed() => self.packed(op),
            Call => {
                let operands = [op.a, op.b, op.c].map(|v| self.source(v));
                self.arguments(&operands);
                let g = self.alloc_g();
                self.a.constant(RAX, op.imm);
                self.a.call_at(self.opts.thunks.call);
                self.a.mov(g, RAX);
                self.define_g(g);
            }
            Forget => {
                if !self.opts.forgets { return; }
                let (a, b) = (self.source(op.a), self.source(op.b));
                self.fetch(RAX, a);
                self.fetch(RDX, b);
                let (start, end) = trimmed(op.imm);
                // The words that the block overwrites first stay as they are
                if start != 0 { self.a.lea(64, RAX, mem(RAX, start as i32)); }
                if end != 0 { self.a.lea(64, RDX, mem(RDX, -(end as i32))); }
                match forgotten(&self.block.ops, op) {
                    Some(8) => {}
                    Some(RED_ZONE) => return self.a.call_at(self.opts.thunks.forget_red),
                    _ => return self.a.call_at(self.opts.thunks.forget),
                }
                // One word, such as each push of an x86-64 guest leaves behind
                let (at, back) = (self.a.label(), self.a.label());
                let mut word = RAX;
                if self.opts.entries > 0 {
                    emit_lookup(self.a, self.opts, RAX, RDX, at);
                    word = RDX;
                } else {
                    self.a.alu(Alu::Cmp, 64, RAX, self.slot(LIMIT));
                    self.a.jump_if(Cond::Above, at);
                }
                if self.opts.lanes > 1 {
                    self.a.test_imm(8, Rm::R(RAX), 7);
                    self.a.jump_if(Cond::NotEqual, at);
                }
                let perms = indexed(R13, word, self.opts.lanes as u8, 0);
                self.a.load(64, RCX, perms);
                self.a.alu(Alu::Cmp, 64, RCX, Rm::At(self.opts.thunks.fresh));
                self.a.jump_if(Cond::Equal, back);
                self.a.alu(Alu::Cmp, 64, RCX, Rm::At(self.opts.thunks.writable));
                self.a.jump_if(Cond::NotEqual, at);
                self.a.load(64, RCX, Rm::At(self.opts.thunks.fresh));
                self.a.store(64, perms, RCX);
                self.a.bind(back);
                self.cold.push(Cold::Forget { at, back });
            }
            Helper => self.helper(op),
            Cover => {
                if !self.opts.edges { return; }
                let value = self.use_g(op.a);
                let skip = self.a.label();
                if self.known(op.b).is_none() {
                    let gate = self.use_g(op.b);
                    self.a.test(64, Rm::R(gate), gate);
                    self.a.jump_if(Cond::Equal, skip);
                }
                self.count_hashed(op.imm, value);
                self.a.bind(skip);
            }
            Branch | Leave => {
                let next = self.pc.wrapping_add(op.c as i32 as u64);
                let reports = op.code == Branch && self.opts.edges;
                let edge = |to| reports.then(|| branch_index(self.pc, to));
                let (taken, passed) = (edge(op.imm), edge(next));
                if self.known(op.a) == Some(0) {
                    if let Some(index) = passed { self.count_edge(index); }
                    return;
                }
                let test = self.condition(op.a);
                let exit = self.exit_at(op.imm, self.done);
                let at = self.a.label();
                let cond = self.decide(test);
                self.a.jump_if(cond, at);
                let mode = if op.code == Leave && op.c as u64 != KEEP_MODE { Some(op.c as u64) } else { self.mode };
                let changes = mode != self.mode;
                let later = Unwritten::at(self.block, self.i, self.opts);
                self.cold.push(Cold::Go { at, from: self.pc, target: op.imm, mode, changes, edge: taken, exit, later });
                if let Some(index) = passed { self.count_edge(index); }
            }
            Trap => {
                let test = self.condition(op.a);
                let exit = self.retry();
                let at = self.a.label();
                let operand = self.source(op.b);
                let cond = self.decide(test);
                self.a.jump_if(cond, at);
                self.cold.push(Cold::Trap { at, stop: op.imm, operand, exit });
            }
            Jump => {
                let mode = if op.c as u64 == KEEP_MODE { None } else { Some(op.c as u64) };
                match mode {
                    Some(mode) => {
                        if self.mode != Some(mode) { self.set_slot(MODE, mode); }
                        self.link(self.pc, op.imm, mode);
                    }
                    None => {
                        self.set_slot(PC, op.imm);
                        self.spill_pinned();
                        self.a.jump_at(self.opts.thunks.dispatch);
                    }
                }
            }
            JumpTo => self.jump_to(op),
            Exit if op.imm == Stop::Call as u64 => self.serve(op),
            Exit => {
                let operand = self.source(op.b);
                self.put(self.slot(EXIT_ARG), operand);
                self.set_slot(PC, self.pc);
                // This instruction never finishes
                self.a.alu_imm(Alu::Add, 64, Rm::R(R15), 1);
                self.a.constant(RDX, op.imm);
                self.leave(Reason::Stop);
            }
            code => unreachable!("{code:?}"),
        }
    }

    // Clear everything above the low `w` bits. Operations of 32 bits did that.
    fn truncate(&mut self, g: u8, w: u8) {
        if w < 32 { self.a.load(w, g, Rm::R(g)); }
    }

    fn zero(&mut self) { self.a.vop(false, 0xEF, X_ZERO, X_ZERO, Rm::R(X_ZERO)); }

    // Whether a bitwise operation belongs into vector registers
    fn in_vectors(&self, op: &Op) -> bool {
        let ready = |val: Val| {
            let place = self.places[val as usize];
            place.g == NONE && (place.x != NONE || place.slot != NONE && place.slot as usize >= FP)
        };
        self.info.for_vectors[self.i] && (ready(op.a) || ready(op.b))
    }

    fn addition(&mut self, op: &Op) {
        let w = op.w;
        let wide = if w <= 32 { 32 } else { 64 };
        if let Some(imm) = self.immediate(op.b, wide) {
            if self.dies(op.a) || self.places[op.a as usize].g == NONE {
                let g = self.take(op.a);
                self.a.alu_imm(Alu::Add, wide, Rm::R(g), imm);
                self.truncate(g, w);
                self.define_g(g);
                return;
            }
            let a = self.use_g(op.a);
            let g = self.alloc_g();
            self.a.lea(wide, g, mem(a, imm));
            self.truncate(g, w);
            self.define_g(g);
            return;
        }
        let g = if self.dies(op.a) || self.dies(op.b) {
            let (a, b) = if self.dies(op.a) { (op.a, op.b) } else { (op.b, op.a) };
            let b = self.use_rm(b);
            let g = self.take(a);
            self.a.alu(Alu::Add, wide, g, b);
            g
        } else {
            let (a, b) = (self.use_g(op.a), self.use_g(op.b));
            let g = self.alloc_g();
            self.a.lea(wide, g, indexed(a, b, 1, 0));
            g
        };
        self.truncate(g, w);
        self.define_g(g);
    }

    fn shift(&mut self, op: &Op) {
        let w = op.w;
        let wide = if w <= 32 { 32 } else { 64 };
        let kind = match op.code {
            Code::Shl => Shift::Shl,
            Code::Shr => Shift::Shr,
            Code::Sar => Shift::Sar,
            _ => Shift::Ror,
        };
        if let Some(count) = self.known(op.b) {
            let count = count as u8 & (w - 1);
            let g = self.take(op.a);
            match kind {
                Shift::Sar if w < 32 => {
                    self.a.load_signed(w, 32, g, Rm::R(g));
                    self.a.shift_imm(kind, 32, Rm::R(g), count);
                    self.truncate(g, w);
                }
                Shift::Ror => self.a.shift_imm(kind, w, Rm::R(g), count),
                _ => {
                    if kind == Shift::Shl && count == 1 {
                        self.a.lea(wide, g, indexed(g, g, 1, 0));
                    } else {
                        self.a.shift_imm(kind, wide, Rm::R(g), count);
                    }
                    if kind == Shift::Shl { self.truncate(g, w); }
                }
            }
            self.define_g(g);
            return;
        }
        let b = self.use_g(op.b);
        if kind == Shift::Ror || w < 32 {
            let g = self.take(op.a);
            self.a.mov(RCX, b);
            if kind == Shift::Ror {
                self.a.shift_cl(kind, w, Rm::R(g));
            } else {
                self.a.alu_imm(Alu::And, 32, Rm::R(RCX), w as i32 - 1);
                if kind == Shift::Sar { self.a.load_signed(w, 32, g, Rm::R(g)); }
                self.a.shift_cl(kind, 32, Rm::R(g));
                if kind != Shift::Shr { self.truncate(g, w); }
            }
            self.define_g(g);
            return;
        }
        let a = self.use_rm(op.a);
        let g = self.alloc_g();
        self.a.shift_by(kind, wide, g, a, b);
        self.define_g(g);
    }

    fn division(&mut self, op: &Op) {
        let signed = matches!(op.code, Code::DivS | Code::RemS);
        let rem = matches!(op.code, Code::RemU | Code::RemS);
        let w = op.w;
        let wide = if w <= 32 { 32 } else { 64 };
        let (a, b) = (self.use_g(op.a), self.use_g(op.b));
        let g = self.alloc_g();
        let back = self.a.label();
        let divisor = if signed && w < 32 {
            self.a.load_signed(w, 32, RAX, Rm::R(a));
            self.a.load_signed(w, 32, RCX, Rm::R(b));
            RCX
        } else {
            self.a.mov(RAX, a);
            b
        };
        let fallback = self.known(op.b);
        if fallback.is_none_or(|b| b == 0) {
            self.a.test(wide, Rm::R(divisor), divisor);
            let at = self.a.label();
            self.a.jump_if(Cond::Equal, at);
            self.cold.push(Cold::Divide { at, back, op: *op, dividend: Src::G(a), minus: false, rem });
        }
        if signed && fallback.is_none_or(|b| b == crate::il::mask(w)) {
            self.a.alu_imm(Alu::Cmp, wide, Rm::R(divisor), -1);
            let at = self.a.label();
            self.a.jump_if(Cond::Equal, at);
            self.cold.push(Cold::Divide { at, back, op: *op, dividend: Src::G(a), minus: true, rem });
        }
        if signed {
            self.a.sign_to_rdx(wide);
            self.a.unary(Unary::Idiv, wide, Rm::R(divisor));
        } else {
            self.a.alu(Alu::Xor, 32, RDX, Rm::R(RDX));
            self.a.unary(Unary::Div, wide, Rm::R(divisor));
        }
        if rem { self.a.mov(RAX, RDX); }
        if w < 32 { self.a.load(w, RAX, Rm::R(RAX)); }
        self.a.bind(back);
        self.a.mov(g, RAX);
        self.define_g(g);
    }

    // ---- Conditions ----

    // Fetch the operands of a comparison: both sides, and whether they changed
    // places
    fn comparison(&mut self, op: &Op) -> (Rm, Result<u8, i32>, bool) {
        let width = op.w.max(8);
        if let Some(imm) = self.immediate(op.b, width) {
            if self.known(op.a).is_none() { return (self.use_rm(op.a), Err(imm), false); }
        }
        if let Some(imm) = self.immediate(op.a, width) { return (self.use_rm(op.b), Err(imm), true); }
        let (a, b) = (self.use_g(op.a), self.use_g(op.b));
        (Rm::R(a), Ok(b), false)
    }

    fn compare(&mut self, op: &Op, (first, second, swapped): (Rm, Result<u8, i32>, bool)) -> Cond {
        let w = op.w;
        match (second, first) {
            (Err(0), Rm::R(g)) => self.a.test(w, first, g),
            (Err(imm), _) => self.a.alu_imm(Alu::Cmp, w, first, imm),
            (Ok(g), _) => self.a.alu_store(Alu::Cmp, w, first, g),
        }
        let cond = match op.code {
            Code::Eq => Cond::Equal,
            Code::Ne => Cond::NotEqual,
            Code::LtU => Cond::Below,
            Code::LeU => Cond::BelowEqual,
            Code::LtS => Cond::Less,
            _ => Cond::LessEqual,
        };
        match (swapped, cond) {
            (true, Cond::Below) => Cond::Above,
            (true, Cond::BelowEqual) => Cond::AboveEqual,
            (true, Cond::Less) => Cond::Greater,
            (true, Cond::LessEqual) => Cond::GreaterEqual,
            _ => cond,
        }
    }

    // Prepare to test a truth value, without touching the flags yet
    fn condition(&mut self, val: Val) -> (Option<Op>, (Rm, Result<u8, i32>, bool)) {
        if self.info.plan[val as usize] == Plan::Fused {
            let op = self.block.ops[val as usize];
            return (Some(op), self.comparison(&op));
        }
        let g = self.use_g(val);
        (None, (Rm::R(g), Err(0), false))
    }

    fn decide(&mut self, (op, operands): (Option<Op>, (Rm, Result<u8, i32>, bool))) -> Cond {
        match op {
            Some(op) => self.compare(&op, operands),
            None => {
                let Rm::R(g) = operands.0 else { unreachable!() };
                self.a.test(64, Rm::R(g), g);
                Cond::NotEqual
            }
        }
    }

    // ---- Memory ----

    // Fetch the registers that make up an address
    fn address(&mut self, val: Val) -> Address {
        let op = self.block.ops[val as usize];
        if self.info.plan[val as usize] == Plan::Fused {
            let wide = if op.w <= 32 { 32 } else { 64 };
            let base = self.use_g(op.a);
            let parts = match self.immediate(op.b, wide) {
                Some(imm) => mem(base, imm),
                None => indexed(base, self.use_g(op.b), 1, 0),
            };
            return Address::Sum(wide, parts);
        }
        match self.known(val) {
            Some(val) => Address::Const(val),
            None => Address::In(self.use_g(val)),
        }
    }

    // Bring an address into one register. Sums go to RAX.
    fn finish_address(&mut self, address: Address) -> u8 {
        match address {
            Address::In(g) => return g,
            Address::Sum(wide, parts) => self.a.lea(wide, RAX, parts),
            Address::Const(val) => self.a.constant(RAX, val),
        }
        RAX
    }

    // Check the bounds of an access and return where its data and permissions
    // lie in the host. Groups need RCX as an index.
    fn locate(&mut self, addr: u8, w: u8, fits32: bool, slow: Label) -> (Rm, Rm) {
        if self.opts.entries > 0 { return self.look_up(addr, w, slow); }
        if !(self.opts.size == WINDOW_32 && fits32) {
            match i32::try_from(self.opts.size - 8) {
                Ok(limit) => self.a.alu_imm(Alu::Cmp, 64, Rm::R(addr), limit),
                Err(_) => self.a.alu(Alu::Cmp, 64, addr, self.slot(LIMIT)),
            }
            self.a.jump_if(Cond::Above, slow);
        }
        if self.opts.lanes == 1 { return (indexed(R12, addr, 1, 0), indexed(R13, addr, 1, 0)); }
        assert!(self.opts.lanes == 4);
        if w == 64 {
            self.a.test_imm(8, Rm::R(addr), 7);
            self.a.jump_if(Cond::NotEqual, slow);
            return (indexed(R12, addr, 4, 0), indexed(R13, addr, 4, 0));
        }
        self.stay_inside_word(addr, w, slow);
        self.spread(addr);
        (indexed(R12, RCX, 1, 0), indexed(R13, RCX, 1, 0))
    }

    // Jump to `slow` if an access of a group runs into the next word, which
    // belongs to another lane
    fn stay_inside_word(&mut self, addr: u8, w: u8, slow: Label) {
        if w == 8 { return; }
        let (at, back) = (self.a.label(), self.a.label());
        self.a.test_imm(8, Rm::R(addr), w as i32 / 8 - 1);
        self.a.jump_if(Cond::NotEqual, at);
        self.a.bind(back);
        self.cold.push(Cold::Crooked { at, back, addr, w, slow });
    }

    // RCX = place of a guest address in the memory of a group, where each word is
    // followed by the same word of the other lanes
    fn spread(&mut self, addr: u8) {
        if !self.opts.slow_pdep { return self.a.pdep(64, RCX, addr, Rm::At(self.opts.thunks.rows)); }
        // 4 * (addr - low) + low
        self.a.load(32, RCX, Rm::R(addr));
        self.a.alu_imm(Alu::And, 32, Rm::R(RCX), 7);
        self.a.unary(Unary::Neg, 64, Rm::R(RCX));
        self.a.lea(64, RCX, indexed(RCX, RCX, 2, 0));
        self.a.lea(64, RCX, indexed(RCX, addr, 4, 0));
    }

    // The same for scattered memory
    fn look_up(&mut self, addr: u8, w: u8, slow: Label) -> (Rm, Rm) {
        if self.opts.lanes == 1 {
            emit_lookup(self.a, self.opts, addr, RCX, slow);
            return (indexed(R12, RCX, 1, 0), indexed(R13, RCX, 1, 0));
        }
        emit_lookup(self.a, self.opts, addr, RDX, slow);
        if w == 64 {
            self.a.test_imm(8, Rm::R(RDX), 7);
            self.a.jump_if(Cond::NotEqual, slow);
            self.a.mov(RCX, RDX);
            return (indexed(R12, RCX, 4, 0), indexed(R13, RCX, 4, 0));
        }
        self.stay_inside_word(RDX, w, slow);
        self.spread(RDX);
        (indexed(R12, RCX, 1, 0), indexed(R13, RCX, 1, 0))
    }

    // Host data address for an access whose bounds and permissions an earlier
    // access in the same block already proved
    fn unchecked_data(&mut self, addr: u8, w: u8) -> Rm {
        if self.opts.lanes == 1 { return indexed(R12, addr, 1, 0); }
        assert!(self.opts.lanes == 4);
        if w == 64 { return indexed(R12, addr, 4, 0); }
        self.spread(addr);
        indexed(R12, RCX, 1, 0)
    }

    fn load(&mut self, op: &Op) {
        let w = op.w;
        let extend = self.info.extend[self.i];
        let to_x = self.info.for_vectors[self.i] && w >= 32 && extend == 0;
        let address = self.address(op.a);
        let mut into = NOWHERE;
        if to_x { into.x = self.alloc_x(); } else { into.g = self.alloc_g(); }
        if !self.info.checked[self.i] {
            self.omitted_checks += 1;
            let addr = self.finish_address(address);
            let data = self.unchecked_data(addr, w);
            if to_x { self.a.vmov_from(w, into.x, data); } else { self.extended_load(into.g, data, w, extend); }
            if to_x { self.define_x(into.x) } else { self.define_g(into.g) }
            return;
        }
        self.emitted_checks += 1;
        let proves = self.info.proves[self.i] != 0;
        let slow = self.a.label();
        let back = (!proves).then(|| self.a.label());
        let exit = self.retry_access();
        let addr = self.finish_address(address);
        let fits32 = self.info.widths[op.a as usize] <= 32;
        let (data, perms) = self.locate(addr, w, fits32, slow);
        match w {
            8 => {
                self.a.test_imm(8, perms, 4);
                self.a.jump_if(Cond::Equal, slow);
            }
            16 | 32 => {
                let bits = if w == 16 { 0x0404 } else { 0x0404_0404 };
                self.a.load(w, RDX, perms);
                self.a.alu_imm(Alu::And, 32, Rm::R(RDX), bits);
                self.a.alu_imm(Alu::Cmp, 32, Rm::R(RDX), bits);
                self.a.jump_if(Cond::NotEqual, slow);
            }
            _ => {
                self.a.mov(RDX, R14);
                self.a.alu(Alu::And, 64, RDX, perms);
                self.a.alu(Alu::Cmp, 64, RDX, Rm::R(R14));
                self.a.jump_if(Cond::NotEqual, slow);
            }
        }
        if to_x {
            self.a.vmov_from(w, into.x, data);
        } else {
            self.extended_load(into.g, data, w, extend);
        }
        if let Some(back) = back { self.a.bind(back); }
        let kind = carrying_kind(self.block, self.i, self.opts);
        self.cold.push(Cold::Load { slow, back, addr, into, w, extend, kind, exit });
        if to_x { self.define_x(into.x) } else { self.define_g(into.g) }
    }

    fn extended_load(&mut self, g: u8, from: Rm, w: u8, extend: u8) {
        if extend == 0 {
            self.a.load(w, g, from);
        } else {
            self.a.load_signed(w, if extend <= 32 { 32 } else { 64 }, g, from);
            self.truncate(g, extend);
        }
    }

    fn store(&mut self, op: &Op) {
        let w = op.w;
        let address = self.address(op.a);
        // A constant, or the register that holds the value
        let val = match self.known(op.b) {
            Some(val) if w <= 32 || val as i64 == val as i32 as i64 => Src::Const(val),
            _ => match self.source(op.b) {
                Src::X(x) if w >= 32 => {
                    self.lock_x |= 1 << x;
                    Src::X(x)
                }
                _ => Src::G(self.use_g(op.b)),
            },
        };
        if !self.info.checked[self.i] {
            self.omitted_checks += 1;
            let addr = self.finish_address(address);
            let data = self.unchecked_data(addr, w);
            self.put_store(w, data, val);
            return;
        }
        self.emitted_checks += 1;
        let proves = self.info.proves[self.i] != 0;
        let (slow, back) = (self.a.label(), self.a.label());
        // When a store proves a later unchecked store, `locate` must bail on
        // out-of-window (far) or cross-word 4-lane accesses so the later inline
        // store never misses a bounds or lane-boundary check. Once `locate`
        // passes, `slow_store` (`Mmu::try_store`) checks `Write`, rejects
        // `Execute`, marks dirty blocks (clearing `Clean`) and initializes
        // `ReadAfterWrite`/`Shadowed` bytes, so returning to the block is sound.
        let bail = proves.then(|| self.a.label());
        let exit = self.retry_access();
        let addr = self.finish_address(address);
        let fits32 = self.info.widths[op.a as usize] <= 32;
        let (data, perms) = self.locate(addr, w, fits32, bail.unwrap_or(slow));
        // Stores to words that no store touched since a new stack frame opened
        // happen all the time. The rare path handles aligned ones without a call.
        let fresh = (w == 64 && self.opts.forgets).then(|| self.a.label());
        // Writable, initialized, not executable, and already on the reset list
        match w {
            64 => {
                let temp = RDX;
                self.a.load(64, temp, perms);
                self.a.alu(Alu::Cmp, 64, temp, Rm::At(self.opts.thunks.writable));
            }
            16 => {
                self.a.load(16, RDX, perms);
                self.a.alu_imm(Alu::Cmp, 32, Rm::R(RDX), 0x0606);
            }
            _ => self.a.alu_imm(Alu::Cmp, w, perms, 0x0606_0606),
        }
        self.a.jump_if(Cond::NotEqual, fresh.unwrap_or(slow));
        self.put_store(w, data, val);
        self.a.bind(back);
        self.cold.push(Cold::Store { slow, back, fresh, bail, addr, val, w, exit });
    }

    fn put_store(&mut self, w: u8, data: Rm, val: Src) {
        match val {
            Src::Const(val) => self.a.store_imm(w, data, val as i32),
            Src::X(x) => self.a.vmov_to(w, data, x),
            Src::G(g) => self.a.store(w, data, g),
            _ => unreachable!(),
        }
    }

    // ---- Floating point ----

    // Hand operands to a thunk
    fn arguments(&mut self, operands: &[Src]) {
        for (at, &from) in operands.iter().enumerate() { self.put(self.slot(ARGS + at), from); }
    }

    // Check a result for NaN and let the guest's rule decide what it looks like
    fn check_nan(&mut self, op: &Op, x: u8) {
        if op.imm & 0xFF == NAN_HOST { return; }
        let rule = nan_rule(op);
        let to = (rule >> 24) as u8;
        self.a.vex(if to == 64 { P66 } else { P0 }, M0F, false, false, 0x2E, x, 0, Rm::R(x));
        let (at, back) = (self.a.label(), self.a.label());
        self.a.jump_if(Cond::Parity, at);
        self.a.bind(back);
        let source = |val: Val| if val == NO_OPERAND { Src::Const(0) } else { self.source(val) };
        let operands = op.operands().map(source);
        self.cold.push(Cold::FixNan { at, back, rule, operands, x });
    }

    fn float(&mut self, op: &Op) {
        let prefix = if op.w == 32 { PF3 } else { PF2 };
        let x;
        match op.code {
            Code::FMa => {
                let (a, b, c) = (self.use_x(op.a), self.use_x(op.b), self.use_x(op.c));
                x = self.alloc_x();
                self.a.vmovq(x, a);
                self.a.vex(P66, M38, op.w == 64, false, 0xA9, x, b, Rm::R(c));
            }
            Code::FSqrt | Code::FConvert => {
                let a = self.use_x(op.a);
                x = self.alloc_x();
                self.zero();
                self.a.vex(prefix, M0F, false, false, if op.code == Code::FSqrt { 0x51 } else { 0x5A }, x, X_ZERO, Rm::R(a));
            }
            _ => {
                let (a, b) = (self.use_x(op.a), self.use_x(op.b));
                // Rules that choose an operand need both of them afterwards
                let reuse = self.dies(op.a) && op.a != op.b && op.imm & 0xFF < NAN_ARM;
                if reuse {
                    self.x[a as usize] = NO_OPERAND;
                    self.places[op.a as usize].x = NONE;
                    x = a;
                } else {
                    x = self.alloc_x();
                }
                let opcode = match op.code { Code::FAdd => 0x58, Code::FSub => 0x5C, Code::FMul => 0x59, _ => 0x5E };
                self.a.vex(prefix, M0F, false, false, opcode, x, a, Rm::R(b));
                if reuse && op.imm & 0xFF != NAN_HOST {
                    // Nobody looks at the operands under these rules
                    let rule = nan_rule(op);
                    self.a.vex(if op.w == 64 { P66 } else { P0 }, M0F, false, false, 0x2E, x, 0, Rm::R(x));
                    let (at, back) = (self.a.label(), self.a.label());
                    self.a.jump_if(Cond::Parity, at);
                    self.a.bind(back);
                    self.cold.push(Cold::FixNan { at, back, rule, operands: [Src::Const(0); 3], x });
                    self.define_x(x);
                    return;
                }
            }
        }
        self.check_nan(op, x);
        self.define_x(x);
    }

    fn packed(&mut self, op: &Op) {
        use Code::*;
        let w = op.w;
        let size = w.trailing_zeros() as usize - 3;
        // Opcode and whether it belongs to the 0F38 map, by element size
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
            PZipLow | PZipHigh => [(0x60, false), (0x61, false), (0x62, false), NO][size],
            _ => NO,
        };
        if opcode != NO {
            let (a, b) = (self.use_x(op.a), self.use_x(op.b));
            let x = self.alloc_x();
            if opcode.1 { self.a.vop38(false, opcode.0, x, a, Rm::R(b)) } else { self.a.vop(false, opcode.0, x, a, Rm::R(b)) }
            if op.code == PZipHigh {
                // Both halves came out next to each other
                self.a.vex_imm(P66, M0F, false, false, 0x73, 3, x, Rm::R(x), 8);
            }
            self.define_x(x);
            return;
        }
        match op.code {
            PShl | PShr | PSar if w >= 16 && (w < 64 || op.code != PSar) => {
                let a = self.use_x(op.a);
                let x = self.alloc_x();
                let kind = match op.code { PShl => Shift::Shl, PShr => Shift::Shr, _ => Shift::Sar };
                self.a.vshift(false, kind, w, x, a, op.imm as u8);
                self.define_x(x);
            }
            PMask => {
                let a = self.use_x(op.a);
                let g = self.alloc_g();
                match w {
                    8 | 16 => {
                        let from = if w == 16 { X_TEMP } else { a };
                        if w == 16 { self.a.vop(false, 0x63, X_TEMP, a, Rm::R(a)); }
                        self.a.vex(P66, M0F, false, false, 0xD7, g, 0, Rm::R(from));
                        if w == 8 { self.a.load(8, g, Rm::R(g)) } else { self.a.alu_imm(Alu::And, 32, Rm::R(g), 15) }
                    }
                    32 => {
                        self.a.vex(P0, M0F, false, false, 0x50, g, 0, Rm::R(a));
                        self.a.alu_imm(Alu::And, 32, Rm::R(g), 3);
                    }
                    _ => {
                        self.a.vmov_to(64, Rm::R(g), a);
                        self.a.shift_imm(Shift::Shr, 64, Rm::R(g), 63);
                    }
                }
                self.define_g(g);
            }
            PFAdd | PFSub | PFMul | PFDiv => {
                let (a, b) = (self.use_x(op.a), self.use_x(op.b));
                let x = self.alloc_x();
                let opcode = match op.code { PFAdd => 0x58, PFSub => 0x5C, PFMul => 0x59, _ => 0x5E };
                // The upper halves must not raise exceptions of their own
                if op.code == PFDiv {
                    self.a.vex(P0, M0F, false, false, 0x16, X_TEMP, a, Rm::R(a));
                    self.a.vex(P0, M0F, false, false, 0x16, X_ZERO, b, Rm::R(b));
                } else {
                    self.a.vmovq(X_TEMP, a);
                    self.a.vmovq(X_ZERO, b);
                }
                self.a.vex(P0, M0F, false, false, opcode, x, X_TEMP, Rm::R(X_ZERO));
                if op.imm & 0xFF != NAN_HOST {
                    // Rust repeats the operation if a result is no number
                    self.a.vex_imm(P0, M0F, false, false, 0xC2, X_TEMP, x, Rm::R(x), 3);
                    self.a.vop38(false, 0x17, X_TEMP, 0, Rm::R(X_TEMP));
                    let (at, back) = (self.a.label(), self.a.label());
                    self.a.jump_if(Cond::NotEqual, at);
                    self.a.bind(back);
                    let operands = op.operands().map(|v| if v == NO_OPERAND { Src::Const(0) } else { self.source(v) });
                    let op = &self.block.ops[self.i] as *const Op as u64;
                    self.cold.push(Cold::Again { at, back, op, operands, x });
                }
                self.define_x(x);
            }
            _ => {
                // Rust evaluates the rest
                let operands = op.operands().map(|v| if v == NO_OPERAND { Src::Const(0) } else { self.source(v) });
                self.arguments(&operands);
                let x = self.alloc_x();
                self.a.constant(RAX, &self.block.ops[self.i] as *const Op as u64);
                self.a.call_at(self.opts.thunks.eval);
                self.a.vmov_from(64, x, Rm::R(RAX));
                self.define_x(x);
            }
        }
    }

    // ---- Control flow ----

    fn count_edge(&mut self, index: usize) {
        let counter = self.counter(index);
        self.count_at(counter, Some(index));
    }

    // Counters count down from zero (see coverage.rs). A single lane lists a
    // hashed edge on its first visit, which the borrow shows, and does so
    // without a branch. Groups check out of line whether the whole row was zero
    // before appending to the shared list. `None` stands for an index in RCX.
    fn count_at(&mut self, counter: Rm, index: Option<usize>) {
        let (at, back) = (self.a.label(), self.a.label());
        self.a.alu_imm(Alu::Sub, 8, counter, 1);
        self.a.jump_if(if self.opts.lanes > 1 { Cond::Overflow } else { Cond::Equal }, at);
        let hashed = index.is_none_or(|index| index < HASHED);
        let first = (self.opts.lanes > 1 && hashed).then(|| {
            let label = self.a.label();
            self.a.jump_if(Cond::Below, label);
            (label, index)
        });
        self.a.bind(back);
        self.cold.push(Cold::Edge { at, back, counter, first });
        if self.opts.lanes > 1 || !hashed { return; }
        self.a.load(64, RAX, mem(RBP, TOUCHED_OFFSET));
        let entry = indexed(RBP, RAX, 2, TOUCHED_OFFSET + 8);
        match index {
            Some(index) => self.a.store_imm(16, entry, index as i32),
            None => self.a.store(16, entry, RCX),
        }
        self.a.alu_imm(Alu::Adc, 64, Rm::R(RAX), 0);
        self.a.store(64, mem(RBP, TOUCHED_OFFSET), RAX);
    }

    // Address of an edge counter. Groups need RDX for it.
    fn counter(&mut self, index: usize) -> Rm {
        if self.opts.lanes == 1 { return mem(RBP, COUNTS_OFFSET + index as i32); }
        self.a.load(64, RDX, self.slot(COUNTS));
        mem(RDX, (index * self.opts.lanes) as i32)
    }

    // Count the hashed edge from `from` to the value in `to`, as `edge_index`
    // finds it
    fn count_hashed(&mut self, from: u64, to: u8) {
        self.a.constant(RCX, from.rotate_left(32));
        self.a.alu(Alu::Xor, 64, RCX, Rm::R(to));
        self.a.constant(RAX, EDGE_FACTOR);
        self.a.imul(64, RCX, Rm::R(RAX));
        self.a.shift_imm(Shift::Shr, 64, Rm::R(RCX), EDGE_SHIFT);
        let counter = if self.opts.lanes == 1 { indexed(RBP, RCX, 1, COUNTS_OFFSET) } else {
            self.a.load(64, RDX, self.slot(COUNTS));
            indexed(RDX, RCX, self.opts.lanes as u8, 0)
        };
        self.count_at(counter, None);
    }

    fn jump_to(&mut self, op: &Op) {
        let target = self.use_g(op.a);
        self.a.store(64, self.slot(PC), target);
        if self.opts.edges { self.count_hashed(self.pc, target); }
        self.set_slot(JUMP_SOURCE, self.pc);
        self.spill_pinned();
        if self.opts.has_modes {
            self.a.jump_at(self.opts.thunks.dispatch);
            return;
        }
        emit_dispatch(self.a, self.opts, target);
    }

    // Go on at a known block from the instruction at `from`
    fn link(&mut self, from: u64, pc: u64, mode: u64) {
        if let Some(graph) = self.graph {
            if let Some(&(_, label)) = graph.members.iter().find(|&&(key, _)| key == (pc, mode)) {
                self.a.jump(label);
                return;
            }
            self.spill_pinned();
        } else if self.opts.hot != 0 && pc <= from {
            // Count the rounds of a loop. The first jump leads to the counter, until
            // the engine has decided about a graph and lets it skip the rest.
            let index = ((pc ^ (from << 1)).wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 52) as usize & (HOT_SIZE - 1);
            let (count, hot) = (self.a.label(), self.a.label());
            let detour = self.a.here() + 1;
            self.a.jump(count);
            self.a.bind(count);
            self.a.constant(RAX, self.opts.hot + 4 * index as u64);
            self.a.alu_imm(Alu::Sub, 32, mem(RAX, 0), 1);
            self.a.jump_if(Cond::Equal, hot);
            let number = self.first_link + self.links.len();
            self.links.push(Link { at: self.a.here() + 1, pc, mode, detour });
            self.a.jump_at(0);
            self.a.bind(hot);
            self.set_slot(PC, pc);
            self.a.constant(RDX, number as u64);
            self.leave(Reason::Hot);
            return;
        }
        self.links.push(Link { at: self.a.here() + 1, pc, mode, detour: 0 });
        // The engine fills in the distance once the target exists
        self.a.jump_at(0);
    }

    fn helper(&mut self, op: &Op) {
        let helper = &self.block.helpers[op.imm as usize];
        for slot in (0..SLOTS).filter(|slot| helper.writes >> slot & 1 != 0) { self.vacate_slot(slot); }
        debug_assert!(self.waiting.is_empty());
        self.set_slot(PC, self.pc);
        let following = self.block.ops[self.i + 1];
        let (next, mode) = match following.code {
            Code::Insn => (following.imm, self.mode),
            Code::Jump if following.c as u64 != KEEP_MODE => (following.imm, Some(following.c as u64)),
            Code::Jump => (following.imm, None),
            _ => (self.pc, None),
        };
        debug_assert!(matches!(following.code, Code::Insn | Code::Jump | Code::JumpTo), "{:?} after a helper", following.code);
        let failed = self.block.insns - (self.done - 1);
        self.spill_pinned();
        self.a.constant(RAX, helper as *const crate::il::Helper as u64);
        self.a.lea(64, RDX, mem(R15, failed as i32));
        self.a.call_at(self.opts.thunks.helper);
        self.reload_pinned(helper.writes);
        self.a.test(32, Rm::R(RAX), RAX);
        let at = self.a.label();
        self.a.jump_if(Cond::NotEqual, at);
        let refund = self.block.insns - self.done;
        // A register decides where the block goes on, so it cannot stop here
        let back = (following.code == Code::JumpTo).then(|| self.a.bound_label());
        let mut done = Exit { pc: next, refund, start: 0, end: 0, unlog: 0, resume: NO_RESUME, live_start: 0, live_end: 0 };
        if self.opts.trace != 0 && following.code == Code::Insn { self.resume(&mut done, self.i + 1); }
        self.cold.push(Cold::Helper { at, back, done, failed, mode });
        if helper.writes >> MODE & 1 != 0 { self.mode = None; }
    }

    // Serve a function of the C library, then go on at the return address that the
    // call has set
    fn serve(&mut self, op: &Op) {
        let call = self.known(op.b).expect("the lifter names the function");
        debug_assert!(self.waiting.is_empty());
        self.set_slot(PC, self.pc);
        self.spill_pinned();
        self.serve_directly(call);
        self.a.constant(RAX, call);
        self.a.lea(64, RDX, mem(R15, 1));
        self.a.call_at(self.opts.thunks.serve);
        self.reload_pinned(!0);
        self.a.test(32, Rm::R(RAX), RAX);
        let unusual = self.a.label();
        self.a.jump_if(Cond::NotEqual, unusual);
        self.spill_pinned();
        self.a.jump_at(self.opts.thunks.dispatch);
        self.a.bind(unusual);
        // An error leaves the call unfinished. Otherwise undefined bits remain
        // somewhere, and the engine must see them.
        self.a.alu_imm(Alu::Cmp, 32, Rm::R(RAX), 1);
        let finished = self.a.label();
        self.a.jump_if(Cond::NotEqual, finished);
        self.a.alu_imm(Alu::Add, 64, Rm::R(R15), 1);
        self.leave(Reason::Error);
        self.a.bind(finished);
        self.leave(Reason::Continue);
    }

    // Call the function without the usual detours if no register holds undefined
    // bits. Otherwise, and if the function gives up, the code behind this goes on.
    fn serve_directly(&mut self, call: u64) {
        let abi = self.opts.arch.abi();
        if self.opts.trace != 0 || self.graph.is_some() { return; }
        let Some((function, arguments)) = direct_call(self.opts.arch, self.opts.windows, call) else { return };
        let otherwise = self.a.label();
        self.a.alu_imm(Alu::Cmp, 64, self.slot(TAINTED), 0);
        self.a.jump_if(Cond::NotEqual, otherwise);
        // The return address waits in RBX, which the function keeps
        match abi.link {
            Some(link) => self.a.load(64, RBX, self.slot(link)),
            None => {
                self.a.load(64, RAX, self.slot(abi.stack_pointer));
                if self.opts.entries > 0 {
                    emit_lookup(self.a, self.opts, RAX, RCX, otherwise);
                    self.a.mov(RAX, RCX);
                } else {
                    self.a.alu(Alu::Cmp, 64, RAX, self.slot(LIMIT));
                    self.a.jump_if(Cond::Above, otherwise);
                }
                if self.opts.lanes > 1 {
                    // An aligned word starts at a multiple of the row
                    self.a.test_imm(8, Rm::R(RAX), 7);
                    self.a.jump_if(Cond::NotEqual, otherwise);
                    self.a.shift_imm(Shift::Shl, 64, Rm::R(RAX), self.opts.lanes.ilog2() as u8);
                }
                self.a.mov(RDX, R14);
                self.a.alu(Alu::And, 64, RDX, indexed(R13, RAX, 1, 0));
                self.a.alu(Alu::Cmp, 64, RDX, Rm::R(R14));
                self.a.jump_if(Cond::NotEqual, otherwise);
                self.a.load(64, RBX, indexed(R12, RAX, 1, 0));
            }
        }
        self.a.load(64, RDI, self.slot(EMU));
        for (register, &slot) in [RSI, RDX, RCX].into_iter().zip(&arguments) { self.a.load(64, register, self.slot(slot)); }
        self.a.constant(RAX, function as u64);
        self.a.call_rm(Rm::R(RAX));
        self.a.test(64, Rm::R(RDX), RDX);
        self.a.jump_if(Cond::Equal, otherwise);
        self.a.store(64, self.slot(abi.result), RAX);
        if abi.link.is_none() { self.a.alu_imm(Alu::Add, 64, self.slot(abi.stack_pointer), 8); }
        self.a.store(64, self.slot(PC), RBX);
        if self.opts.has_modes {
            self.a.jump_at(self.opts.thunks.dispatch);
        } else {
            emit_dispatch(&mut self.a, self.opts, RBX);
        }
        self.a.bind(otherwise);
    }

    // ---- Rare cases ----

    // Do the register writes that the block still owes
    fn settle(&mut self, exit: Exit) {
        let (start, end) = (exit.start as usize, exit.end as usize);
        // First read all slots, because the writes below may change them
        let mut pushed = 0;
        for at in start..end {
            let (_, from) = self.states[at];
            if let Src::Slot(_) = from {
                self.fetch(RAX, from);
                self.a.push(RAX);
                pushed += 1;
            }
        }
        for at in start..end {
            let (slot, from) = self.states[at];
            let from = match from {
                Src::Slot(_) => continue,
                Src::Spill(at) => {
                    self.a.load(64, RAX, mem(RSP, (at as i32 + pushed) * 8));
                    Src::G(RAX)
                }
                _ => from,
            };
            self.put_slot(slot as usize, from);
        }
        for at in (start..end).rev() {
            let (slot, from) = self.states[at];
            if let Src::Slot(_) = from {
                self.a.pop(RAX);
                self.put_slot(slot as usize, Src::G(RAX));
            }
        }
        if exit.refund != 0 { self.a.alu_imm(Alu::Add, 64, Rm::R(R15), exit.refund as i32); }
    }

    // Let the interpreter repeat an instruction
    fn give_up(&mut self, exit: Exit) {
        self.hand_over(&exit);
        if exit.unlog != 0 { self.a.alu_imm(Alu::Sub, 64, Rm::R(LOG_AT), exit.unlog as i32 * 24); }
        self.settle(exit);
        self.set_slot(PC, exit.pc);
        self.leave(Reason::Interpret);
    }

    fn cold_code(&mut self, link_start: usize, far: Option<usize>) {
        let count = self.cold.len();
        // Taken branches and first stores to a new stack frame still run often
        for at in 0..count {
            match self.cold[at] {
                Cold::Go { at, from, target, mode, changes, edge, exit, later } => {
                    self.mark_rare("exit of the block");
                    self.a.bind(at);
                    if later.any() {
                        let (unwritten, back) = (self.a.label(), self.a.label());
                        self.a.alu(Alu::Cmp, 64, R15, self.slot(RUN_BUDGET));
                        self.a.jump_if(Cond::Equal, unwritten);
                        self.a.bind(back);
                        self.cold.push(Cold::Unwritten { at: unwritten, back, slots: later });
                    }
                    self.settle(exit);
                    if let (true, Some(mode)) = (changes, mode) { self.set_slot(MODE, mode); }
                    if let Some(index) = edge { self.count_edge(index); }
                    match mode {
                        Some(mode) => self.link(from, target, mode),
                        None => {
                            self.set_slot(PC, target);
                            self.spill_pinned();
                            self.a.jump_at(self.opts.thunks.dispatch);
                        }
                    }
                }
                Cold::Store { slow, back, fresh: Some(fresh), addr, val, w, .. } => {
                    self.mark_rare("first store");
                    // RDX still holds the permissions of the word. For groups
                    // `locate` already verified 8-byte alignment.
                    let scale = self.opts.lanes as u8;
                    // A lookup left the place in the storage in RCX
                    let place = if self.opts.entries > 0 { RCX } else { addr };
                    self.a.bind(fresh);
                    if scale == 1 {
                        self.a.test_imm(8, Rm::R(addr), 7);
                        self.a.jump_if(Cond::NotEqual, slow);
                    }
                    self.a.alu(Alu::Cmp, 64, RDX, Rm::At(self.opts.thunks.fresh));
                    self.a.jump_if(Cond::NotEqual, slow);
                    self.a.load(64, RDX, Rm::At(self.opts.thunks.writable));
                    self.a.store(64, indexed(R13, place, scale, 0), RDX);
                    self.put_store(w, indexed(R12, place, scale, 0), val);
                    self.a.jump(back);
                }
                _ => {}
            }
        }
        if let Some(far) = far { self.a.split(far); }
        for at in 0..count {
            let cold = self.cold[at];
            self.mark_rare(match &cold {
                Cold::Load { .. } => "load", Cold::Store { .. } => "store", Cold::Go { .. } | Cold::Unwritten { .. } => continue,
                Cold::Trap { .. } => "trap", Cold::Edge { .. } => "edge", Cold::FixNan { .. } => "NaN",
                Cold::Again { .. } => "operation in Rust", Cold::FixInt { .. } => "integer conversion",
                Cold::Divide { .. } => "division", Cold::Helper { .. } => "helper",
                Cold::Forget { .. } => "new stack frame", Cold::Crooked { .. } => "crooked access",
            });
            match cold {
                Cold::Load { slow, back, addr, into, w, extend, kind, exit } => {
                    self.a.bind(slow);
                    if let Some(back) = back {
                        self.a.mov(RAX, addr);
                        self.a.constant(RDX, kind);
                        if carries(kind) { self.a.constant(RCX, &**self.block as *const Block as u64); }
                        self.a.call_at(self.opts.thunks.load[w.trailing_zeros() as usize - 3]);
                        let failed = self.a.label();
                        self.a.jump_if(Cond::Below, failed);
                        if into.x != NONE { self.a.vmov_from(64, into.x, Rm::R(RAX)) } else { self.extended_load(into.g, Rm::R(RAX), w, extend) }
                        self.a.jump(back);
                        self.a.bind(failed);
                    }
                    self.give_up(exit);
                }
                Cold::Store { slow, back, bail, addr, val, w, exit, .. } => {
                    self.a.bind(slow);
                    self.a.mov(RAX, addr);
                    self.fetch(RDX, val);
                    self.a.call_at(self.opts.thunks.store[w.trailing_zeros() as usize - 3]);
                    self.a.jump_if(Cond::AboveEqual, back);
                    if let Some(bail) = bail { self.a.bind(bail); }
                    self.give_up(exit);
                }
                Cold::Go { .. } | Cold::Unwritten { .. } => {}
                Cold::Trap { at, stop, operand, exit } => {
                    self.a.bind(at);
                    self.put(self.slot(EXIT_ARG), operand);
                    self.settle(exit);
                    self.set_slot(PC, exit.pc);
                    self.a.constant(RDX, stop);
                    self.leave(Reason::Stop);
                }
                Cold::Edge { .. } => self.cold.push(cold),
                Cold::Crooked { at, back, addr, w, slow } => {
                    self.a.bind(at);
                    self.a.load(32, RCX, Rm::R(addr));
                    self.a.alu_imm(Alu::And, 32, Rm::R(RCX), 7);
                    self.a.alu_imm(Alu::Cmp, 32, Rm::R(RCX), 8 - w as i32 / 8);
                    self.a.jump_if(Cond::Above, slow);
                    self.a.jump(back);
                }
                Cold::Forget { at, back } => {
                    self.a.bind(at);
                    // The lookup took RDX
                    if self.opts.entries > 0 { self.a.lea(64, RDX, mem(RAX, 8)); }
                    self.a.call_at(self.opts.thunks.forget);
                    self.a.jump(back);
                }
                Cold::FixNan { at, back, rule, operands, x } => {
                    self.a.bind(at);
                    self.arguments(&operands);
                    self.a.vmov_to(64, self.slot(ARGS + 3), x);
                    self.a.constant(RAX, rule);
                    self.a.call_at(self.opts.thunks.fix_nan);
                    self.a.vmov_from(64, x, Rm::R(RAX));
                    self.a.jump(back);
                }
                Cold::Again { at, back, op, operands, x } => {
                    self.a.bind(at);
                    self.arguments(&operands);
                    self.a.constant(RAX, op);
                    self.a.call_at(self.opts.thunks.eval);
                    self.a.vmov_from(64, x, Rm::R(RAX));
                    self.a.jump(back);
                }
                Cold::FixInt { at, back, imm, operand, g } => {
                    self.a.bind(at);
                    self.arguments(&[operand]);
                    self.a.constant(RAX, imm);
                    self.a.call_at(self.opts.thunks.fix_int);
                    self.a.mov(g, RAX);
                    self.a.jump(back);
                }
                Cold::Divide { at, back, op, dividend, minus, rem } => {
                    self.a.bind(at);
                    match (minus, rem) {
                        (false, false) => self.a.constant(RAX, crate::il::mask(op.w)),
                        (false, true) => self.fetch(RAX, dividend),
                        (true, true) => self.a.constant(RAX, 0),
                        (true, false) => {
                            self.fetch(RAX, dividend);
                            self.a.unary(Unary::Neg, if op.w <= 32 { 32 } else { 64 }, Rm::R(RAX));
                            self.truncate(RAX, op.w);
                        }
                    }
                    self.a.jump(back);
                }
                Cold::Helper { at, back, done, failed, mode } => {
                    self.a.bind(at);
                    self.a.alu_imm(Alu::Cmp, 32, Rm::R(RAX), 1);
                    let finished = self.a.label();
                    self.a.jump_if(Cond::NotEqual, back.unwrap_or(finished));
                    self.a.alu_imm(Alu::Add, 64, Rm::R(R15), failed as i32);
                    self.leave(Reason::Error);
                    self.a.bind(finished);
                    self.hand_over(&done);
                    self.settle(done);
                    self.set_slot(PC, done.pc);
                    if let Some(mode) = mode { if self.mode_changed(mode) { self.set_slot(MODE, mode); } }
                    self.leave(Reason::Continue);
                }
            }
        }
        self.mark_rare("check for undefined bits");
        for at in count..self.cold.len() {
            let Cold::Unwritten { at, back, slots } = self.cold[at] else { continue };
            self.a.bind(at);
            self.a.constant(RDX, &**self.block as *const Block as u64);
            self.a.alu_store(Alu::Cmp, 64, self.slot(RUN_BLOCK), RDX);
            self.a.jump_if(Cond::NotEqual, back);
            for source in slots.sources(self.block, self.opts.sp) {
                self.a.load(64, RAX, self.slot(source.from));
                if source.turn != 0 { self.a.shift_imm(Shift::Ror, 64, Rm::R(RAX), source.turn); }
                self.a.constant(RDX, source.slots);
                self.a.alu(Alu::And, 64, RAX, Rm::R(RDX));
                self.a.alu_store(Alu::Or, 64, self.slot(LIVE + source.half), RAX);
                // The next block finds out whether anything is left
                self.a.alu_imm(Alu::Or, 8, self.slot(TAINTED), source.flag() as i32);
            }
            // LIVE is exact again
            self.a.store_imm(64, self.slot(RUN_BLOCK), 0);
            self.a.jump(back);
        }
        self.mark_rare("edge");
        for at in count..self.cold.len() {
            let Cold::Edge { at, back, counter, first } = self.cold[at] else { continue };
            self.a.bind(at);
            // Moves leave the carry clear for the list
            self.a.store_imm(8, counter, SATURATED as i32);
            self.a.jump(back);
            if let Some((first, index)) = first {
                self.a.bind(first);
                // Temporarily undo this lane's borrow to check whether the row
                // was all zeros before the update
                self.a.store_imm(8, counter, 0);
                self.a.load(64, RAX, self.slot(ROW_COUNTS));
                let row = match index {
                    Some(index) => mem(RAX, (index * self.opts.lanes) as i32),
                    None => indexed(RAX, RCX, self.opts.lanes as u8, 0),
                };
                self.a.alu_imm(Alu::Cmp, 32, row, 0);
                self.a.store_imm(8, counter, -1);
                self.a.jump_if(Cond::NotEqual, back);
                self.a.load(64, RAX, self.slot(GROUP_TOUCHED));
                self.a.load(64, RDX, mem(RAX, 0));
                let entry = indexed(RAX, RDX, 2, 8);
                match index {
                    Some(index) => self.a.store_imm(16, entry, index as i32),
                    None => self.a.store(16, entry, RCX),
                }
                self.a.alu_imm(Alu::Add, 64, Rm::R(RDX), 1);
                self.a.store(64, mem(RAX, 0), RDX);
                self.a.jump(back);
            }
        }
        // Links that have no target yet ask the engine for it
        self.mark_rare("link");
        for at in link_start..self.links.len() {
            let stub = self.a.here();
            self.a.constant(RDX, (self.first_link + at) as u64);
            self.leave(Reason::Link);
            self.a.point(self.links[at].at, stub);
        }
    }

    // Name the rare path that starts here, for the samples of the profile
    fn mark_rare(&mut self, kind: &'static str) {
        if profile::sampling() { self.marks.push((self.a.code.len() as u32, profile::rare_kind(kind))); }
    }

    fn mode_changed(&self, mode: u64) -> bool { self.opts.has_modes && mode != self.block.mode }
}
