// Runs blocks as machine code.
//
// The engine translates each block on its first visit and links it to the
// blocks around it, so that a loop never leaves generated code. The interpreter
// steps in where generated code gives up: accesses that fault or that touch
// uninitialized memory, undefined bits in registers, and the last few
// instructions before an event.
//
// Traces get an engine of their own beside the main one, so that a trace never
// throws away the main code. Its code logs the operands of every comparison
// (see `TraceLog`), and Rust records them after each exit. It runs single
// blocks without graphs.

pub mod asm;
mod chain;
mod graph;
pub mod group;
pub mod runtime;
pub mod scalar;
pub mod serve;
pub mod vector;
pub mod verify;

use std::cell::Cell;
use std::collections::HashSet;
use std::sync::Arc;

use crate::coverage::{Mode, LOG_SIZE};
use crate::emu::{Blocks, EmuExit, Emulator};
use crate::hash::FastMap;
use crate::host::CodePages;
use crate::il::{Block, Code, Stop};
use crate::jit::asm::Asm;
use crate::jit::runtime::*;
use crate::profile::{self, Activity, Amount};
use crate::state::MODE;

// Size of the code area. Only the pages in use cost memory.
pub(crate) const CODE_SIZE: usize = 128 << 20;
// Room that one block may need
pub(crate) const RESERVE: usize = 1 << 20;
// Chunk of code pages faulted in ahead of use
const POPULATE_CHUNK: usize = 256 << 10;

// Cached translation of one block
pub(crate) struct Entry {
    // Address of the code in the executable mapping, or 0 if only the
    // interpreter can run this block
    pub code: u64,
    // Distance to the code behind the budget check
    pub body: u64,
    // Address of the tier-2 graph entry in the executable mapping, or 0
    pub graph: Cell<u64>,
    pub block: Arc<Block>,
}

// Translations of one version of the code. Modes that only a helper can change get
// a cache of their own as well.
pub(crate) struct Cache {
    pub entries: FastMap<(u64, u64), Box<Entry>>,
    // Pairs of key and address for indirect jumps
    pub table: Box<[[u64; 2]]>,
}

impl Cache {
    pub fn new() -> Self {
        // No key of a row may stand for an address that belongs there
        let mut table = vec![[!0, 0]; TABLE_SIZE].into_boxed_slice();
        table[TABLE_SIZE - 1][0] = 0;
        Self { entries: FastMap::default(), table }
    }

    pub fn add(&mut self, key: (u64, u64), entry: Entry) -> Found {
        self.entries.insert(key, Box::new(entry));
        self.found(&key).unwrap()
    }

    pub fn found(&mut self, key: &(u64, u64)) -> Option<Found> {
        let entry: *const Entry = &**self.entries.get(key)?;
        Some(Found { entry, table: self.table.as_mut_ptr() })
    }
}

// A translation and the table for indirect jumps next to it. Engines look them up
// at every entry into generated code, where a reference count would cost more
// than the lookup itself. Both pointers hold until the next call of `translate`,
// because nothing else empties the caches.
#[derive(Clone, Copy)]
pub(crate) struct Found {
    entry: *const Entry,
    table: *mut [u64; 2],
}

// SAFETY: both pointers lead into the caches of the engine that holds the value
unsafe impl Send for Found {}

impl Found {
    // SAFETY: the caller drops the reference before it translates again
    pub unsafe fn entry<'a>(&self) -> &'a Entry { unsafe { &*self.entry } }

    // Let indirect jumps to the block find its code. Returns the table's address.
    pub fn announce(&self, (key, at): (u64, usize), code: u64) -> u64 {
        assert!(at < TABLE_SIZE);
        // SAFETY: the table has TABLE_SIZE rows, and no other reference to it exists
        unsafe { *self.table.add(at) = [key, code]; }
        self.table as u64
    }
}

// One half of the code area
pub(crate) struct Region {
    pub start: usize,
    pub used: usize,
    pub end: usize,
    // End of the bytes already faulted into both mappings
    ready: usize,
}

impl Region {
    fn new(start: usize, end: usize) -> Self { Self { start, used: start, end, ready: start } }

    fn append(&mut self, pages: &CodePages, code: &[u8]) -> usize {
        let at = self.used;
        let end = at + code.len();
        assert!(end <= self.end);
        if end > self.ready {
            let next = end.next_multiple_of(POPULATE_CHUNK).min(self.end);
            pages.populate(self.ready, next - self.ready);
            self.ready = next;
        }
        // SAFETY: the assertion keeps the copy inside the mapping
        unsafe { std::ptr::copy_nonoverlapping(code.as_ptr(), pages.write.add(at), code.len()); }
        self.used = end.next_multiple_of(16);
        at
    }
}

// A translation that an engine looked up lately
#[derive(Clone, Copy)]
struct Recent {
    version: (u64, u64),
    key: (u64, u64),
    found: Option<Found>,
}

// The lanes of a group switch often, so most lookups should not cost two hashes
const RECENT: usize = 1 << 10;

// Code area, translation caches, links and overflow generation shared by the
// scalar and vector engines
pub(crate) struct Core {
    pub pages: CodePages,
    // Most of the host code for a block runs rarely: slow paths of memory
    // accesses, exits to the engine. It lies in a region of its own, so that the
    // rest shares fewer cache lines and pages with it.
    pub near: Region,
    pub far: Region,
    pub caches: FastMap<(u64, u64), Cache>,
    recent: Box<[Recent]>,
    pub links: Vec<Link>,
    // Number of times that the code area overflowed
    pub generation: u64,
}

impl Entry {
    // The code that jumps to this block should reach
    pub fn best(&self) -> u64 { if self.graph.get() != 0 { self.graph.get() } else { self.code } }
}

impl Core {
    // Start with the thunks, which stay when the area overflows
    pub fn new(thunks: &[u8]) -> Self {
        let pages = CodePages::new(CODE_SIZE);
        let (mut near, far) = (Region::new(0, CODE_SIZE / 2), Region::new(CODE_SIZE / 2, CODE_SIZE));
        near.append(&pages, thunks);
        near.start = near.used;
        let recent = vec![Recent { version: (0, 0), key: (0, 0), found: None }; RECENT].into_boxed_slice();
        Self { pages, near, far, caches: FastMap::default(), recent, links: Vec::new(), generation: 0 }
    }

    // The translation of the code at `key`, which is an address and a mode
    #[inline]
    pub fn find(&mut self, version: (u64, u64), key: (u64, u64)) -> Option<Found> {
        let recent = &mut self.recent[(key.0 ^ key.0 >> 10) as usize % RECENT];
        if recent.key == key && recent.version == version && recent.found.is_some() { return recent.found; }
        let found = self.caches.get_mut(&version)?.found(&key)?;
        *recent = Recent { version, key, found: Some(found) };
        Some(found)
    }

    // Where the two parts of the next translation go
    pub fn next(&self) -> (usize, usize) { (self.near.used, self.far.used) }

    // Copy a translation into the area and return the offset of its first part.
    // `rare` and `marks` describe the code to the profile.
    pub fn install(&mut self, a: &Asm, links: &[Link], rare: usize, marks: &mut Vec<(u32, u64)>, name: &'static str) -> usize {
        profile::amount(Amount::Bytes, a.code.len() as u64);
        let (near, far) = a.parts();
        let (at, beyond) = (self.near.append(&self.pages, near), self.far.append(&self.pages, far));
        self.links.extend_from_slice(links);
        if profile::sampling() {
            let cut = near.len();
            let split = marks.partition_point(|&(at, _)| (at as usize) < cut);
            let rest = marks[split..].iter().map(|&(at, mark)| (at - cut as u32, mark)).collect();
            marks.truncate(split);
            profile::code(self.exec(at), rare.min(cut), cut, std::mem::take(marks), name);
            if !far.is_empty() { profile::code(self.exec(beyond), 0, far.len(), rest, name); }
        }
        at
    }

    // Let a jump lead to `target`
    pub fn patch(&mut self, at: usize, target: usize) {
        let distance = (target as i64 - (at + 4) as i64) as i32;
        unsafe { (self.pages.write.add(at) as *mut i32).write_unaligned(distance); }
    }

    // Let every jump to one place lead to another
    pub fn redirect(&mut self, from: usize, to: usize) {
        for at in 0..self.links.len() {
            let at = self.links[at].at;
            // SAFETY: a link names four bytes of code that this area holds
            let distance = unsafe { (self.pages.write.add(at) as *const i32).read_unaligned() };
            if (at + 4) as i64 + distance as i64 == from as i64 { self.patch(at, to); }
        }
    }

    pub fn needs_reset(&self) -> bool {
        [&self.near, &self.far].iter().any(|region| region.used + RESERVE > region.end)
    }

    pub fn reset(&mut self) {
        for region in [&mut self.near, &mut self.far] { region.used = region.start; }
        self.caches.clear();
        for recent in &mut self.recent { recent.found = None; }
        self.links.clear();
        self.generation += 1;
    }

    pub fn exec(&self, offset: usize) -> u64 {
        self.pages.exec as u64 + offset as u64
    }
}

pub struct Engine {
    pub(crate) opts: Options,
    pub(crate) core: Core,
    work: scalar::Workspace,
    // Back-edge counters for tier-1 code
    hot: Box<[u32]>,
    // (code_version, pc, mode) keys where graph formation ran or failed
    tried: FastMap<(u64, u64, u64), ()>,
    // Blocks kept alive for graph code
    graph_blocks: Vec<Arc<Block>>,
    // Return after each block, and the last block that ran. `verify` uses this
    // to find faulty ones.
    single: bool,
    last: Option<Arc<Block>>,
    // What the lanes of a group share
    shared: Option<Shared>,
    // Where trace code leaves the values of a block for the interpreter
    resume: Box<[u64]>,
}

// The blocks of a group, and the addresses at which its scalar code ends a block
// so that lanes can meet
#[derive(Default)]
pub(crate) struct Shared {
    blocks: Box<Blocks>,
    joins: Option<HashSet<u64>>,
}

pub(crate) type Enter = extern "C" fn(code: u64, slots: *mut u64, contents: *mut u8, permissions: *mut u8, budget: i64) -> Pair;

// Longest run without a look at the clock. It keeps the budget positive.
pub(crate) const MAX_BUDGET: u64 = 1 << 48;

// A trace returns to Rust after this many instructions at most. A block that
// logs no more than LOG_RATIO comparisons per instruction then needs no check
// for room in the log: the others keep enough room for them.
pub(crate) const TRACE_STRETCH: u64 = 8192;
pub(crate) const LOG_RATIO: usize = 4;
pub(crate) const LOG_HEADROOM: usize = LOG_RATIO * TRACE_STRETCH as usize;
// Before translated code runs, Rust sorts the log if more than this many
// comparisons wait in it. A block with more than LOG_RATIO per instruction then
// finds room for up to LOG_SIZE - LOG_HEADROOM - LOG_KEEP.
pub(crate) const LOG_KEEP: usize = (LOG_SIZE - LOG_HEADROOM) / 2;

impl Engine {
    pub fn new(emu: &Emulator) -> Self { Self::with(emu, |_| {}) }

    // An engine with options that `configure` changes before the thunks exist
    fn with(emu: &Emulator, configure: impl FnOnce(&mut Options)) -> Self {
        let mut opts = Options::new(emu);
        let hot = vec![HOT_START; HOT_SIZE].into_boxed_slice();
        if emu.regs.bank().lanes == 1 {
            opts.hot = hot.as_ptr() as u64;
        }
        configure(&mut opts);
        let thunks = write_thunks(&mut opts, 0);
        let core = Core::new(&thunks);
        if profile::sampling() {
            let t = &opts.thunks;
            let mut starts = vec![
                (t.enter, "thunk: enter"), (t.exit, "thunk: exit"), (t.load[0], "thunk: slow load"), (t.store[0], "thunk: slow store"),
                (t.forget, "thunk: forget"), (t.forget_red, "thunk: forget the red zone"), (t.helper, "thunk: helper"), (t.serve, "thunk: served call"), (t.call, "thunk: call"), (t.eval, "thunk: evaluate"),
                (t.fix_nan, "thunk: NaN"), (t.fix_int, "thunk: integer"), (t.dispatch, "thunk: dispatch"),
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
            core,
            work: scalar::Workspace::new(),
            hot,
            tried: FastMap::default(),
            graph_blocks: Vec::new(),
            single: false,
            last: None,
            shared: None,
            resume: Box::default(),
        }
    }

    // An engine that traces comparisons, for a single lane
    pub fn for_trace(emu: &mut Emulator) -> Self {
        assert_eq!(emu.regs.bank().lanes, 1);
        let log = emu.coverage.trace_log(emu.regs.slot_address(TRACE_AT));
        emu.regs.set(TRACE_LIMIT, log.end - LOG_HEADROOM as u64 * 24);
        let mut engine = Self::with(emu, |opts| {
            opts.edges = true;
            opts.hot = 0;
            opts.trace = log.start;
        });
        engine.resume = vec![0; scalar::RESUME_SIZE].into_boxed_slice();
        emu.regs.set(RESUME_AT, engine.resume.as_ptr() as u64);
        emu.regs.set(RESUME_BLOCK, 0);
        engine
    }

    // Let the interpreter finish the block that translated code handed over, if
    // it did. Returns whether it did.
    fn resume(&mut self, emu: &mut Emulator) -> Result<bool, EmuExit> {
        let block = emu.regs.get(RESUME_BLOCK);
        if block == 0 { return Ok(false); }
        emu.regs.set(RESUME_BLOCK, 0);
        let at = emu.regs.get(RESUME_OP) as usize;
        // SAFETY: the engine holds every block that has code, and no block went
        // since the code returned
        let block = unsafe { &*(block as *const Block) };
        emu.resume_as(Activity::Trace, block, at, &self.resume, emu.next_event - emu.instret)?;
        Ok(true)
    }

    // The activity that a profile charges for `reason`. A trace counts as such.
    fn activity(&self, reason: Activity) -> Activity {
        if self.opts.trace == 0 { reason } else { Activity::Trace }
    }

    // An engine for the scalar code of a group
    pub fn for_group(emu: &Emulator) -> Self {
        Self { shared: Some(Shared { blocks: Box::default(), joins: Some(HashSet::new()) }), ..Self::new(emu) }
    }

    // The block at the program counter
    fn block(&mut self, emu: &mut Emulator) -> Result<Arc<Block>, EmuExit> {
        let mut swap = |emu: &mut Emulator| if let Some(shared) = &mut self.shared {
            std::mem::swap(&mut emu.blocks, &mut shared.blocks);
            std::mem::swap(&mut emu.joins, &mut shared.joins);
        };
        swap(emu);
        let block = emu.translation();
        swap(emu);
        block
    }

    fn version(&self, emu: &Emulator) -> (u64, u64) {
        (emu.memory.code_version, if self.opts.has_modes { 0 } else { emu.regs.get(MODE) })
    }

    // The translation of the code at the program counter
    fn translate(&mut self, emu: &mut Emulator) -> Result<Found, EmuExit> {
        let (version, key) = (self.version(emu), (emu.pc(), emu.regs.get(MODE)));
        if let Some(found) = self.core.find(version, key) { return Ok(found); }
        let block = self.block(emu)?;
        if self.core.needs_reset() {
            // Start over with an empty code area
            self.core.reset();
            self.tried.clear();
            self.graph_blocks.clear();
            self.hot.fill(HOT_START);
        }
        let mut entry = Entry { code: 0, body: 0, graph: Cell::new(0), block: block.clone() };
        profile::amount(Amount::Blocks, 1);
        profile::amount(Amount::Instructions, block.insns as u64);
        profile::amount(Amount::Operations, block.ops.len() as u64);
        if let Some(unit) = scalar::compile(&mut self.work, &block, &self.opts, self.core.next(), self.core.links.len()) {
            let _scope = profile::scope(if self.opts.trace == 0 { Activity::Install } else { Activity::TraceTranslate });
            let at = self.core.install(&self.work.a, &self.work.links, unit.cold, &mut self.work.marks, "translated code");
            entry.code = self.core.exec(at);
            entry.body = unit.body as u64;
        }
        if !self.core.caches.contains_key(&version) {
            self.hot.fill(HOT_START);
            self.core.caches.insert(version, Cache::new());
        }
        Ok(self.core.caches.get_mut(&version).unwrap().add(key, entry))
    }

    pub fn run(&mut self, emu: *mut Emulator) -> Result<(), EmuExit> {
        // SAFETY: generated code reaches the emulator through a raw pointer, so
        // this function never holds a reference across a call of it
        let emu = || unsafe { &mut *emu };
        let _scope = profile::scope(Activity::Engine);
        prepare_slots(emu());
        let enter: Enter = unsafe { std::mem::transmute(self.core.pages.exec.add(self.opts.thunks.enter)) };
        let layout = emu().memory.layout();
        let slots = emu().regs.base;
        let start = emu().instret;
        // Jump that waits for the translation at the program counter
        let mut waiting: Option<((u64, u64), u64, usize)> = None;
        loop {
            let mut left = emu().next_event.saturating_sub(emu().instret).min(MAX_BUDGET);
            if left == 0 { return Ok(()); }
            if self.opts.trace != 0 { left = left.min(TRACE_STRETCH); }
            if self.opts.lanes > 1 && emu().instret > start {
                let emu = emu();
                if (emu.sp(), emu.pc()) >= (emu.regs.get(WAIT_SP), emu.regs.get(WAIT_PC)) {
                    return Err(EmuExit::Meeting);
                }
            }
            let version = self.version(emu());
            let found = self.translate(emu())?;
            // SAFETY: the next translation belongs to the next round
            let entry = unsafe { found.entry() };
            if self.opts.lanes > 1 {
                // Each call runs one block at least
                let (pause, insns) = (emu().pause_at.saturating_sub(emu().instret), entry.block.insns as u64);
                if pause < insns && emu().instret > start { return Err(EmuExit::Meeting); }
                left = left.min(pause.max(insns));
            }
            if entry.code == 0 {
                emu().interpret_as(self.activity(Activity::Plain), &entry.block, left)?;
                waiting = None;
                continue;
            }
            let table = found.announce(table_key(&self.opts, emu().pc(), emu().regs.get(MODE)), entry.code);
            if let Some((from, generation, at)) = waiting.take() {
                if (from, generation) == (version, self.core.generation) {
                    self.core.patch(at, (entry.code - self.core.pages.exec as u64) as usize);
                }
            }
            // Undefined bits in registers that the block reads leave it to the
            // interpreter. Helpers follow undefined bits themselves, and the
            // blocks behind this one clear written slots and check for overlap
            // inline. Without those checks, generated code returns after one block.
            let tainted = emu().taint.any();
            let block = &entry.block;
            let watched = self.opts.watch_taint;
            let single = (self.single || tainted && !watched) && left >= block.insns as u64;
            if tainted && (emu().taint.overlaps(block.reads) || !watched && !single) {
                emu().interpret_as(self.activity(Activity::Undefined), block, left)?;
                continue;
            }
            if self.opts.lanes > 1 && left < block.insns as u64 {
                emu().interpret_as(self.activity(Activity::Budget), block, left)?;
                continue;
            }
            emu().publish_taint();
            emu().regs.set(RUN_BLOCK, 0);
            emu().regs.set(TABLE, table);
            let source = emu().jump_source;
            emu().regs.set(JUMP_SOURCE, source);

            // With undefined bits around, the code must return after one block.
            // A negative budget makes the next check fail. Groups always enter
            // behind the entry checks so that every call makes progress.
            let skip_entry = single || self.opts.lanes > 1;
            let (code, budget, skipped) = if single {
                (entry.code + entry.body, -(MAX_BUDGET as i64), block.insns as u64)
            } else if self.opts.lanes > 1 {
                (entry.code + entry.body, (left - block.insns as u64) as i64, block.insns as u64)
            } else {
                (entry.code, left as i64, 0)
            };
            let base = emu().instret;
            if tainted && !watched {
                emu().tainted_run = Some(TaintedRun { block: Arc::as_ptr(block) as usize, next: 0, start: base });
            }
            // Helpers derive the instruction count from this. Entering behind
            // the budget check skips the subtraction of the block's own length.
            emu().budget_end = base.wrapping_add(budget as u64).wrapping_add(skipped);
            let code_activity = if self.opts.trace == 0 { Activity::Translated } else { Activity::TraceCode };
            if self.opts.trace != 0 { emu().coverage.make_room(); }
            let Pair { first, second } = {
                let _scope = profile::scope(code_activity);
                enter(code, slots, layout.contents, layout.permissions, budget)
            };
            let emu = emu();
            let spent = budget.wrapping_sub(emu.regs.get(BUDGET) as i64) as u64;
            emu.jump_source = emu.regs.get(JUMP_SOURCE);
            emu.instret = base + spent.wrapping_add(skipped);
            emu.leave_code(self.opts.watch_taint);
            profile::instructions(code_activity, emu.instret - base);

            match Reason::from(first) {
                Reason::Link => {
                    let link = self.core.links[second as usize];
                    emu.set_pc(link.pc);
                    waiting = Some((version, self.core.generation, link.at));
                }
                Reason::Miss => {}
                Reason::Continue => if self.opts.trace != 0 { self.resume(emu)?; },
                Reason::Meet => return Err(EmuExit::Meeting),
                Reason::Hot => {
                    self.build_graph(emu);
                    // Either way, this back edge needs no counter anymore
                    let link = self.core.links[second as usize];
                    let target = self.core.caches[&version].entries.get(&(link.pc, link.mode)).filter(|entry| entry.code != 0);
                    if let Some(target) = target {
                        let code = if target.graph.get() != 0 { target.graph.get() } else { target.code };
                        self.core.patch(link.detour, (code - self.core.pages.exec as u64) as usize);
                    }
                }
                Reason::Budget if skip_entry => {}
                Reason::Budget => {
                    let block = self.block(emu)?;
                    emu.interpret_as(self.activity(Activity::Budget), &block, emu.next_event - emu.instret)?;
                }
                Reason::Interpret => {
                    if self.opts.trace == 0 || !self.resume(emu)? {
                        let block = self.block(emu)?;
                        emu.interpret_as(self.activity(Activity::Retry), &block, emu.next_event - emu.instret)?;
                    }
                }
                Reason::Stop => {
                    let operand = emu.regs.get(EXIT_ARG);
                    return Err(emu.stopped(Stop::from(second), emu.pc(), operand));
                }
                Reason::Error => return Err(emu.failure.take().expect("a helper failed")),
                Reason::Split | Reason::Helpers => unreachable!("vector-only exit in scalar engine"),
            }
            if self.single {
                self.last = Some(entry.block.clone());
                return Ok(());
            }
        }
    }
}

impl Emulator {
    // After the first `count` instructions of a block: the slots that they wrote
    // from operation `from` on now hold defined values. Helpers took care of the
    // writes before that.
    pub fn define_written(&mut self, block: &Block, from: usize, count: u64) {
        if !self.taint.overlaps(block.writes) { return; }
        let mut started = 0;
        for (at, op) in block.ops.iter().enumerate() {
            match op.code {
                Code::Insn if started == count => return,
                Code::Insn => started += 1,
                Code::Set if at >= from => self.taint.set(op.imm as usize, 0, 0),
                _ => {}
            }
        }
    }

    // Run generated code up to the next event
    pub fn run_generated(&mut self) -> Result<(), EmuExit> {
        if self.coverage.mode == Mode::Trace {
            if self.trace_interpreted {
                let block = self.translation()?;
                return self.interpret_as(Activity::Trace, &block, self.next_event - self.instret);
            }
            let mut engine = match self.trace_jit.take() {
                Some(engine) => engine,
                None => Box::new(Engine::for_trace(self)),
            };
            let result = engine.run(self);
            self.trace_jit = Some(engine);
            return result;
        }
        let mut engine = match self.jit.take() {
            Some(engine) if engine.opts.edges == (self.coverage.mode == Mode::Edges) => engine,
            _ => Box::new(Engine::new(self)),
        };
        let result = engine.run(self);
        self.jit = Some(engine);
        result
    }
}
