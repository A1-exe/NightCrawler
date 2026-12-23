// The intermediate language between guest instructions and the engines.
//
// A front end (see lift/) translates a run of guest instructions into one block.
// A block is a straight list of operations with a single entry and any number of
// exits. The position of an operation names the value that it computes. Values
// occupy 64 bits, and narrower results keep zeros in the upper bits.
//
// Guest registers live in numbered slots (see state.rs). `Get` and `Set` move
// them, and everything else works on values. The builder holds back the `Set`s
// of an instruction until nothing in it can fault anymore, so that a fault
// always finds the registers as they were before the instruction.

pub mod carried;
pub mod fp;
pub mod interp;
pub mod opt;
pub mod taint;

use std::sync::OnceLock;

use crate::emu::{EmuExit, Emulator};
use crate::il::carried::Carried;
use crate::state::SLOTS;

pub type Val = u32;

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[repr(u8)]
pub enum Code {
    // The constant `imm`, and the register slot `imm`
    Const, Get,

    // Integer operations of `w` bits. Their operands must have zeros above those
    // bits, except for Add, Sub, Mul, Shl, Zext and Sext, which ignore the rest.
    Add, Sub, Mul,
    // Upper half of a product
    MulHU, MulHS,
    // A zero divisor gives all ones and leaves the dividend as the remainder.
    // The smallest integer divided by -1 wraps around.
    DivU, DivS, RemU, RemS,
    And, Or, Xor,
    // Shift amounts wrap at `w`
    Shl, Shr, Sar, Ror,
    // These give `w` for zero
    Clz, Ctz,
    Popcnt, Bswap,
    // Extend the low `w` bits. `Sext` fills up to `imm` bits.
    Zext, Sext,
    // Comparisons give 0 or 1
    Eq, Ne, LtU, LeU, LtS, LeS,
    // `b` if `a` is not zero, otherwise `c`
    Select,

    // Read `w` bits at the address `a`
    Load,

    // Scalar floating point on 32 or 64 bits. The low byte of `imm` selects how
    // results that are no number look (see fp.rs). `FMa` computes a * b + c.
    FAdd, FSub, FMul, FDiv, FSqrt, FMa,
    // Comparisons are false for operands that are no number. Bit 0 of `imm`
    // raises the invalid flag for every such operand, not just signaling ones.
    // Bit 1 marks a comparison whose flags another one raises as well.
    FEq, FLt, FLe, FUnordered,
    // Convert a number of `w` bits to the other width
    FConvert,
    // Convert a signed integer of `w` bits to a number of `imm` bits
    FFromInt,
    // Convert a number of `w` bits to a signed integer (see fp::to_int)
    FToInt,

    // Packed operations on the elements of `w` bits in one 64-bit half of a
    // vector register
    PAdd, PSub, PMul, PEq, PGtS, PMinU, PMaxU, PMinS, PMaxS,
    // Shift each element by `imm` bits, which lies below `w`
    PShl, PShr, PSar,
    // Gather the top bit of each element
    PMask,
    // Interleave the elements in the lower or the upper halves of `a` and `b`
    PZipLow, PZipHigh,
    // Pairs of 32-bit numbers
    PFAdd, PFSub, PFMul, PFDiv,

    // Call the function at host address `imm` with `a`, `b` and `c`. It has no
    // effect besides its result, and the floating-point flags if `w` is 1.
    Call,

    // The guest instruction at address `imm` starts here
    Insn,
    // Write `a` to the register slot `imm`
    Set,
    // Write the low `w` bits of `b` to the address `a`
    Store,
    // The stack pointer moves from `b` down to `a`. The bytes in between hold
    // leftovers, except for the low 32 bits of `imm` at the start and the high
    // 32 bits at the end, which the block overwrites before anything reads them.
    Forget,
    // Run helper number `imm` of this block
    Helper,
    // `a` decides where the guest continues, so it must have no undefined bits.
    // This comes before the register writes of the instruction, because the guest
    // repeats the instruction after the report. Generated code ignores it.
    Require,
    // Count a visit in the hashed half of the coverage map if `b` is not zero, at
    // the counter that the site `imm` and the value `a` select. Undefined bits
    // only choose another counter or none, so they need no report.
    Cover,
    // Conditional branch of the guest: continue at `imm` if `a` is not zero. The
    // other way leads `c` bytes past the branch.
    Branch,
    // Leave for `imm` if `a` is not zero, without a report to the coverage map.
    // `c` is the decoder mode there.
    Leave,
    // Stop with `Stop` number `imm` if `a` is not zero. `b` is its operand.
    Trap,
    // An indirect jump to address `a` inside a chain of blocks (see jit/chain.rs).
    // The chain goes on if the address is `imm`, and ends otherwise.
    Follow,

    // The last operation is one of these: continue at address `imm` in decoder
    // mode `c`, continue at address `a`, or stop with `Stop` number `imm`
    Jump, JumpTo, Exit,
}

impl Code {
    // Operations that exist for their effect
    pub fn has_effect(self) -> bool { self as u8 >= Code::Insn as u8 }
    pub fn ends_block(self) -> bool { self as u8 >= Code::Jump as u8 }
    pub fn is_packed(self) -> bool { (Code::PAdd as u8..=Code::PFDiv as u8).contains(&(self as u8)) }
    pub fn is_float(self) -> bool {
        (Code::FAdd as u8..=Code::FToInt as u8).contains(&(self as u8)) || self >= Code::PFAdd && self <= Code::PFDiv
    }
    // Operations whose operands belong into vector registers
    pub fn is_vector(self) -> bool { self != Code::FFromInt && (self.is_float() || self.is_packed()) }
    pub fn is_comparison(self) -> bool { self >= Code::Eq && self <= Code::LeS }
    // Whether this operation may leave the block before its end
    pub fn may_exit(self) -> bool {
        matches!(self, Code::Load | Code::Store | Code::Helper | Code::Branch | Code::Leave | Code::Trap | Code::Follow)
    }
}

// Reasons to leave generated code
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u64)]
pub enum Stop {
    Syscall,
    Breakpoint,
    // The operand is the instruction
    Illegal,
    // Integer division by zero, or with a result out of range
    Divide,
    // The operand is the address
    Misaligned,
    // A function starts here that the emulator serves itself. The operand is its
    // number.
    Call,
    // The instruction cannot be read
    Fetch,
    // A place where the emulator wants to stop
    Mark,
    // The instruction needs the rest of the machine behind a snapshot
    Leave,
    // The guest says that it found itself broken
    Abort,
    // The instruction needs a control register that the snapshot lacks. The operand
    // is its number.
    Lacks,
}

impl Stop {
    pub fn from(number: u64) -> Self {
        [
            Stop::Syscall, Stop::Breakpoint, Stop::Illegal, Stop::Divide, Stop::Misaligned, Stop::Call, Stop::Fetch,
            Stop::Mark, Stop::Leave, Stop::Abort, Stop::Lacks,
        ][number as usize]
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Op {
    pub code: Code,
    pub w: u8,
    pub a: Val,
    pub b: Val,
    pub c: Val,
    pub imm: u64,
}

// Marks an operand that an operation does not have
pub const NO_OPERAND: Val = Val::MAX;

impl Op {
    // Whether the operation matters although nothing reads its result
    pub fn is_needed(&self) -> bool {
        match self.code {
            Code::Load => true,
            Code::Call => self.w == 1,
            Code::FEq | Code::FLt | Code::FLe | Code::FUnordered => self.imm & 2 == 0,
            code => code.has_effect() || code.is_float(),
        }
    }

    // The values that this operation reads
    pub fn operands(&self) -> [Val; 3] {
        use Code::*;
        let (a, b, c, none) = (self.a, self.b, self.c, NO_OPERAND);
        match self.code {
            Const | Get | Insn | Helper | Require | Jump => [none; 3],
            Clz | Ctz | Popcnt | Bswap | Zext | Sext | Load | FSqrt | FConvert | FFromInt | FToInt | PShl | PShr | PSar
                | PMask | Set | Branch | Leave | Follow | JumpTo => [a, none, none],
            Exit => [none, b, none],
            Select | FMa | Call => [a, b, c],
            _ => [a, b, none],
        }
    }
}

pub type Function = extern "C" fn(u64, u64, u64) -> u64;

pub type HelperFn = fn(&mut Emulator, [u64; 3]) -> Result<(), EmuExit>;

// An instruction that a Rust function performs on the registers
#[derive(Clone)]
pub struct Helper {
    pub run: HelperFn,
    pub args: [u64; 3],
    // Slots that the function reads and writes
    pub reads: u128,
    pub writes: u128,
    // Slots that it reads to form addresses, which must hold defined bits
    pub addresses: u128,
    // The function follows undefined bits itself
    pub exact: bool,
}

// A value as a base value plus a constant
fn split(ops: &[Op], val: Val) -> (Val, i64) {
    let op = &ops[val as usize];
    match op.code {
        Code::Add if ops[op.b as usize].code == Code::Const => {
            let shift = 64 - op.w as u32;
            (op.a, ((ops[op.b as usize].imm << shift) as i64) >> shift)
        }
        _ => (val, 0),
    }
}

// Number of bytes that a `Forget` covers, if the block determines it
pub fn forgotten(ops: &[Op], op: &Op) -> Option<i64> {
    let (new, old) = (split(ops, op.a), split(ops, op.b));
    let (start, end) = trimmed(op.imm);
    (new.0 == old.0).then(|| old.1 - new.1 - start - end)
}

// Bytes that a `Forget` leaves out at the start and at the end of its range. A
// negative number adds bytes in front of the start.
pub fn trimmed(imm: u64) -> (i64, i64) { (imm as i32 as i64, (imm >> 32) as i64) }

// A function of an x86-64 guest starts with several instructions that each lower
// the stack pointer. The first `Forget` then covers the memory of all of them. The
// other bytes lie below the stack pointer and its red zone until the later
// instructions run, so nothing can tell the difference.
fn join_forgets(ops: &mut [Op]) {
    for i in 0..ops.len() {
        if ops[i].code != Code::Forget { continue; }
        let (new, old) = (split(ops, ops[i].a), split(ops, ops[i].b));
        if new.0 != old.0 || old.1 <= new.1 { continue; }
        let mut low = new.1;
        for j in i + 1..ops.len() {
            let op = ops[j];
            match op.code {
                Code::Forget => {
                    let (from, to) = (split(ops, op.a), split(ops, op.b));
                    if from.0 != new.0 || to != (new.0, low) || from.1 >= to.1 { break; }
                    low = from.1;
                    ops[j] = NOTHING;
                }
                // The function saves registers above all of these bytes
                Code::Store => {
                    let (base, at) = split(ops, op.a);
                    if base != new.0 || at < old.1 { break; }
                }
                Code::Helper => break,
                code if code.may_exit() || code.ends_block() => break,
                _ => {}
            }
        }
        ops[i].imm = (low - new.1) as i32 as u32 as u64;
    }
}

// Takes the place of a superfluous operation
const NOTHING: Op = Op { code: Code::Const, w: 64, a: 0, b: 0, c: 0, imm: 0 };

// A new stack frame mostly starts with stores of the registers that the
// function saves. Words that the block overwrites before anything could read
// them need no detour through "uninitialized" first. The search ends at the
// first operation that reads memory or may leave the block early, and it trusts
// the stack pointer to be aligned to 8 bytes.
fn trim_forgets(ops: &mut [Op]) {
    for i in 0..ops.len() {
        if ops[i].code != Code::Forget { continue; }
        // Joined ranges have no room for stores
        if ops[i].imm != 0 { continue; }
        let (new, old) = (split(ops, ops[i].a), split(ops, ops[i].b));
        let size = old.1 - new.1;
        if new.0 == old.0 && size <= 0 {
            // The stack pointer moved up
            ops[i] = NOTHING;
            continue;
        }
        if new.0 != old.0 || size % 8 != 0 || size > 128 * 4 { continue; }
        // One bit for every 4 bytes, which 32-bit guests store at a time
        let mut covered = 0u128;
        for op in &ops[i + 1..] {
            match op.code {
                Code::Store => {
                    let (base, at) = split(ops, op.a);
                    let offset = at - new.1;
                    if matches!(op.w, 32 | 64) && base == new.0 && offset >= 0 && offset + op.w as i64 / 8 <= size && offset % 4 == 0 {
                        covered |= (if op.w == 64 { 3 } else { 1 }) << (offset / 4);
                    }
                }
                Code::Load | Code::Helper | Code::Forget => break,
                code if code.may_exit() || code.ends_block() => break,
                _ => {}
            }
        }
        // Whole words only, so that the rest stays aligned
        let units = (size / 4) as u32;
        let start = covered.trailing_ones().min(units) & !1;
        let end = if start == units { 0 } else { (covered << (128 - units)).leading_ones() & !1 };
        ops[i].imm = start as u64 * 4 | (end as u64 * 4) << 32;
        if start == units { ops[i] = NOTHING; }
    }
}

// Set of slots, such as the pair of one floating-point register
pub fn slots(list: &[usize]) -> u128 {
    list.iter().fold(0, |acc, &slot| acc | 1 << slot)
}

#[derive(Clone)]
pub struct Block {
    pub pc: u64,
    pub mode: u64,
    pub ops: Vec<Op>,
    pub helpers: Vec<Helper>,
    // Number of guest instructions
    pub insns: u32,
    // Slots that the operations read and write, helpers aside
    pub reads: u128,
    pub writes: u128,
    // What `carried` found
    carried: OnceLock<Vec<Carried>>,
}

// Slots that these operations write, helpers aside
pub fn writes(ops: &[Op]) -> u128 {
    ops.iter().filter(|op| op.code == Code::Set).fold(0, |slots, op| slots | 1 << op.imm)
}

pub const fn mask(w: u8) -> u64 {
    if w >= 64 { !0 } else { (1 << w) - 1 }
}

pub fn sext(val: u64, w: u8) -> u64 {
    let shift = 64 - w as u32;
    ((val << shift) as i64 >> shift) as u64
}

// Apply a function to every element of `w` bits
fn each(a: u64, b: u64, w: u8, f: impl Fn(u64, u64) -> u64) -> u64 {
    (0..64).step_by(w as usize).fold(0, |acc, at| {
        acc | (f(a >> at & mask(w), b >> at & mask(w)) & mask(w)) << at
    })
}

// Number of low bits that may be set in a value. `word` is the width of the guest's
// general registers.
pub fn width(ops: &[Op], word: u8, val: Val) -> u8 {
    let op = &ops[val as usize];
    match op.code {
        Code::Const => 64 - op.imm.leading_zeros() as u8,
        Code::Get => if op.imm < 32 { word } else { 64 },
        Code::Sext => op.imm as u8,
        Code::Eq | Code::Ne | Code::LtU | Code::LeU | Code::LtS | Code::LeS => 1,
        Code::FEq | Code::FLt | Code::FLe | Code::FUnordered => 1,
        Code::And => width(ops, word, op.a).min(width(ops, word, op.b)),
        Code::Or | Code::Xor => width(ops, word, op.a).max(width(ops, word, op.b)),
        Code::Select => width(ops, word, op.b).max(width(ops, word, op.c)),
        Code::Clz | Code::Ctz | Code::Popcnt => 7,
        Code::PMask => 64 / op.w,
        Code::FConvert => 96 - op.w,
        Code::FFromInt | Code::FToInt => op.imm as u8,
        Code::Call => 64,
        code if code.is_packed() => 64,
        _ => op.w,
    }
}

// Compute an integer or packed integer operation
#[inline]
pub fn eval(op: &Op, a: u64, b: u64, c: u64) -> u64 {
    let w = op.w;
    let m = mask(w);
    let signed = |v: u64| sext(v, w) as i64;
    let flag = |v: bool| if v { m } else { 0 };
    match op.code {
        Code::Const => op.imm,
        Code::Add => a.wrapping_add(b) & m,
        Code::Sub => a.wrapping_sub(b) & m,
        Code::Mul => a.wrapping_mul(b) & m,
        Code::MulHU => ((a as u128 * b as u128) >> w) as u64 & m,
        Code::MulHS => ((signed(a) as i128 * signed(b) as i128) >> w) as u64 & m,
        Code::DivU => a.checked_div(b).unwrap_or(m),
        Code::RemU => a.checked_rem(b).unwrap_or(a),
        Code::DivS => if b == 0 { m } else { signed(a).wrapping_div(signed(b)) as u64 & m },
        Code::RemS => if b == 0 { a } else { signed(a).wrapping_rem(signed(b)) as u64 & m },
        Code::And => a & b,
        Code::Or => a | b,
        Code::Xor => a ^ b,
        Code::Shl => a << (b & (w as u64 - 1)) & m,
        Code::Shr => a >> (b & (w as u64 - 1)),
        Code::Sar => (signed(a) >> (b & (w as u64 - 1))) as u64 & m,
        Code::Ror => {
            let n = (b & (w as u64 - 1)) as u32;
            if n == 0 { a } else { (a >> n | a << (w as u32 - n)) & m }
        }
        Code::Clz => (a.leading_zeros() - (64 - w as u32)) as u64,
        Code::Ctz => a.trailing_zeros().min(w as u32) as u64,
        Code::Popcnt => a.count_ones() as u64,
        Code::Bswap => a.swap_bytes() >> (64 - w as u32),
        Code::Zext => a & m,
        Code::Sext => sext(a, w) & mask(op.imm as u8),
        Code::Eq => (a == b) as u64,
        Code::Ne => (a != b) as u64,
        Code::LtU => (a < b) as u64,
        Code::LeU => (a <= b) as u64,
        Code::LtS => (signed(a) < signed(b)) as u64,
        Code::LeS => (signed(a) <= signed(b)) as u64,
        Code::Select => if a != 0 { b } else { c },
        Code::PAdd => each(a, b, w, |a, b| a.wrapping_add(b)),
        Code::PSub => each(a, b, w, |a, b| a.wrapping_sub(b)),
        Code::PMul => each(a, b, w, |a, b| a.wrapping_mul(b)),
        Code::PEq => each(a, b, w, |a, b| flag(a == b)),
        Code::PGtS => each(a, b, w, |a, b| flag(signed(a) > signed(b))),
        Code::PMinU => each(a, b, w, |a, b| a.min(b)),
        Code::PMaxU => each(a, b, w, |a, b| a.max(b)),
        Code::PMinS => each(a, b, w, |a, b| signed(a).min(signed(b)) as u64),
        Code::PMaxS => each(a, b, w, |a, b| signed(a).max(signed(b)) as u64),
        Code::PShl => each(a, 0, w, |a, _| a << op.imm),
        Code::PShr => each(a, 0, w, |a, _| a >> op.imm),
        Code::PSar => each(a, 0, w, |a, _| (signed(a) >> op.imm) as u64),
        Code::PMask => (0..64 / w as u64).fold(0, |acc, i| acc | (a >> ((i + 1) * w as u64 - 1) & 1) << i),
        Code::PZipLow | Code::PZipHigh => {
            let from = if op.code == Code::PZipHigh { 32 } else { 0 };
            (0..32 / w as u64).fold(0, |acc, i| {
                let element = |v: u64| v >> (from + i * w as u64) & m;
                acc | (element(a) | element(b) << w) << (2 * i * w as u64)
            })
        }
        _ => unreachable!("{:?} is no integer operation", op.code),
    }
}

// Whether `eval` handles an operation
pub fn is_integer(code: Code) -> bool {
    use Code::*;
    !code.has_effect() && !matches!(
        code,
        Get | Load | FAdd | FSub | FMul | FDiv | FSqrt | FMa | FEq | FLt | FLe | FUnordered | FConvert | FFromInt
            | FToInt | PFAdd | PFSub | PFMul | PFDiv | Call
    )
}

// Decoder mode of a jump that keeps whatever the mode slot holds
pub const KEEP_MODE: u64 = u32::MAX as u64;

// Limits for the size of a block
pub const MAX_INSNS: u32 = 64;
pub const MAX_OPS: usize = 1500;

// Registers at some point of a block
pub struct Mark {
    known: [Option<Val>; SLOTS],
    at: usize,
    pending: usize,
}

// Operands of a test for equality of their low `w` bits, for `branch_on`. The
// test counts only where `gate` is not zero, if there is a gate.
#[derive(Clone, Copy)]
pub struct Equality {
    pub w: u8,
    pub x: Val,
    pub y: Val,
    pub gate: Option<Val>,
}

// Size of the direct-mapped constant cache in `Builder`
const CONST_CACHE: usize = 128;

// Collects the operations of one block
pub struct Builder {
    pub ops: Vec<Op>,
    pub helpers: Vec<Helper>,
    // Last known value of each slot
    known: [Option<Val>; SLOTS],
    // Writes of the current instruction
    pending: Vec<(usize, Val)>,
    constants: [Val; CONST_CACHE],
    pub insns: u32,
    // How many bytes of code each instruction takes
    pub sizes: Vec<u8>,
    // Width of the general registers
    pub word: u8,
    // Address of the current instruction
    pub pc: u64,
    pub done: bool,
    // Whether an integer division by zero stops the guest on processors that
    // define a result for it
    pub divide_faults: bool,
    // Whether branches on equality also count the bytes that their operands
    // share (see `branch_on`)
    pub value_profile: bool,
}

impl Default for Builder {
    fn default() -> Self {
        Self {
            ops: Vec::new(), helpers: Vec::new(), known: [None; SLOTS], pending: Vec::new(),
            constants: [NO_OPERAND; CONST_CACHE], insns: 0, sizes: Vec::new(), word: 64, pc: 0, done: false, divide_faults: true,
            value_profile: false,
        }
    }
}

impl Builder {
    pub fn new(word: u8) -> Self {
        Self { word, ..Self::default() }
    }

    pub fn reset(&mut self, word: u8) {
        self.ops.clear();
        self.helpers.clear();
        self.known.fill(None);
        self.pending.clear();
        self.constants.fill(NO_OPERAND);
        self.insns = 0;
        self.sizes.clear();
        self.word = word;
        self.pc = 0;
        self.done = false;
    }

    pub fn begin(&mut self, pc: u64) {
        self.flush();
        self.pc = pc;
        self.insns += 1;
        self.push(Code::Insn, 64, 0, 0, 0, pc);
    }

    // Drop the current instruction as if it had never begun
    pub fn withdraw(&mut self) {
        self.cancel();
        self.ops.pop();
        self.insns -= 1;
    }

    // Drop everything that the current instruction did so far
    pub fn cancel(&mut self) {
        let start = self.ops.iter().rposition(|op| op.code == Code::Insn).expect("an instruction has begun");
        self.ops.truncate(start + 1);
        self.helpers.truncate(self.ops.iter().filter(|op| op.code == Code::Helper).count());
        for c in &mut self.constants {
            if *c != NO_OPERAND && *c as usize > start { *c = NO_OPERAND; }
        }
        self.pending.clear();
        self.done = false;
        // Writes of earlier instructions may still wait for their exit, so a later
        // read must find the value here and not in the slot
        self.known = [None; SLOTS];
        for at in 0..start {
            let op = self.ops[at];
            match op.code {
                Code::Get => self.known[op.imm as usize] = Some(at as Val),
                Code::Set => self.known[op.imm as usize] = Some(op.a),
                Code::Helper => self.invalidate(self.helpers[op.imm as usize].writes),
                _ => {}
            }
        }
    }

    // Remember the registers before an instruction that may not run
    pub fn mark(&self) -> Mark { Mark { known: self.known, at: self.ops.len(), pending: self.pending.len() } }

    // Whether everything since then only computed values for registers
    pub fn is_pure(&self, mark: &Mark) -> bool {
        mark.pending == 0 && !self.done && self.ops[mark.at..].iter().all(|op| match op.code {
            Code::Load => false,
            Code::Call => op.w != 1,
            code => !code.has_effect() && !code.is_float(),
        })
    }

    // Keep the register writes since then only if `cond` is not zero
    pub fn merge(&mut self, cond: Val, mark: &Mark) {
        for at in 0..self.pending.len() {
            let (slot, new) = self.pending[at];
            let old = match mark.known[slot] {
                Some(old) => old,
                None => self.push(Code::Get, 64, 0, 0, 0, slot as u64),
            };
            let val = self.select(cond, new, old);
            self.pending[at].1 = val;
            self.known[slot] = Some(val);
        }
    }

    pub fn build(&mut self, pc: u64, mode: u64) -> Block {
        self.flush();
        debug_assert!(self.ops.last().is_some_and(|op| op.code.ends_block()));
        join_forgets(&mut self.ops);
        trim_forgets(&mut self.ops);
        self.pack(pc, mode)
    }

    // A block of the operations as they stand
    pub fn pack(&self, pc: u64, mode: u64) -> Block {
        let (mut reads, mut writes) = (0u128, 0u128);
        for op in &self.ops {
            match op.code {
                Code::Get => reads |= 1 << op.imm,
                Code::Set => writes |= 1 << op.imm,
                _ => {}
            }
        }
        // Copy to exact-sized vectors so finished blocks do not retain builder capacity
        Block {
            pc,
            mode,
            ops: self.ops.as_slice().to_vec(),
            helpers: self.helpers.as_slice().to_vec(),
            insns: self.insns,
            reads,
            writes,
            carried: OnceLock::new(),
        }
    }

    pub fn finish(mut self, pc: u64, mode: u64) -> Block {
        self.build(pc, mode)
    }

    pub fn push(&mut self, code: Code, w: u8, a: Val, b: Val, c: Val, imm: u64) -> Val {
        self.ops.push(Op { code, w, a, b, c, imm });
        self.ops.len() as Val - 1
    }

    // Emit the register writes of the current instruction
    pub fn flush(&mut self) {
        for at in 0..self.pending.len() {
            let (slot, val) = self.pending[at];
            self.ops.push(Op { code: Code::Set, w: 64, a: val, b: 0, c: 0, imm: slot as u64 });
        }
        self.pending.clear();
    }

    pub fn constant(&self, val: Val) -> Option<u64> {
        let op = &self.ops[val as usize];
        (op.code == Code::Const).then_some(op.imm)
    }

    pub fn c(&mut self, val: u64) -> Val {
        let slot = (val.wrapping_mul(0x9E37_79B9_7F4A_7C15) >> (64 - CONST_CACHE.trailing_zeros())) as usize;
        let cached = self.constants[slot];
        if cached != NO_OPERAND && self.ops[cached as usize].imm == val { return cached; }
        let new = self.push(Code::Const, 64, 0, 0, 0, val);
        self.constants[slot] = new;
        new
    }

    pub fn get(&mut self, slot: usize) -> Val {
        if let Some(val) = self.known[slot] { return val; }
        let val = self.push(Code::Get, 64, 0, 0, 0, slot as u64);
        self.known[slot] = Some(val);
        val
    }

    pub fn set(&mut self, slot: usize, val: Val) {
        if self.known[slot] == Some(val) && self.pending.iter().all(|&(at, _)| at != slot) { return; }
        self.known[slot] = Some(val);
        match self.pending.iter_mut().find(|(at, _)| *at == slot) {
            Some((_, old)) => *old = val,
            None => self.pending.push((slot, val)),
        }
    }

    pub fn set_c(&mut self, slot: usize, val: u64) {
        let val = self.c(val);
        self.set(slot, val);
    }

    // Forget what the slots in `changed` hold
    fn invalidate(&mut self, changed: u128) {
        for (slot, known) in self.known.iter_mut().enumerate() {
            if changed >> slot & 1 != 0 { *known = None; }
        }
    }

    // Strip extensions and masks that leave the low `w` bits unchanged
    fn strip_high(&self, mut val: Val, w: u8) -> Val {
        let m = mask(w);
        loop {
            let op = self.ops[val as usize];
            match op.code {
                Code::Zext | Code::Sext if op.w >= w => val = op.a,
                Code::And if self.constant(op.b).is_some_and(|c| c & m == m) => val = op.a,
                _ => return val,
            }
        }
    }

    // Add an integer operation, or its result if that is known already
    pub fn op(&mut self, code: Code, w: u8, mut a: Val, mut b: Val, mut c: Val, imm: u64) -> Val {
        // These operations ignore operand bits above `w` (for `Shl`, only in `a`)
        match code {
            Code::Add | Code::Sub | Code::Mul => {
                a = self.strip_high(a, w);
                b = self.strip_high(b, w);
                c = b;
            }
            Code::Shl => {
                if self.constant(b) == Some(0) && self.width(a) <= w { return a; }
                a = self.strip_high(a, w);
            }
            Code::Zext => {
                if self.width(a) <= w { return a; }
                a = self.strip_high(a, w);
                b = a;
                c = a;
            }
            Code::Sext => {
                let inner = self.ops[a as usize];
                if self.width(a) < w || inner.code == Code::Sext && inner.w == w && inner.imm == imm { return a; }
                a = self.strip_high(a, w);
                b = a;
                c = a;
            }
            _ => {}
        }
        let values = [a, b, c].map(|v| self.constant(v));
        let op = Op { code, w, a, b, c, imm };
        if let [Some(a), Some(b), Some(c)] = values {
            let val = eval(&op, a, b, c);
            return self.c(val);
        }
        let m = mask(w);
        match (code, values[0], values[1]) {
            (Code::Add, Some(0), _) if w == 64 => return b,
            (Code::Add | Code::Sub, _, Some(0)) if w == 64 => return a,
            (Code::Shl, _, Some(0)) => return self.zext(w, a),
            (Code::Or | Code::Xor, _, Some(0)) | (Code::Shr | Code::Sar | Code::Ror, _, Some(0)) => return a,
            (Code::Or | Code::Xor, Some(0), _) => return b,
            (Code::And, _, Some(0)) | (Code::And, Some(0), _) => return self.c(0),
            (Code::And, _, Some(val)) if val == m && w == 64 => return a,
            (Code::And | Code::Or, ..) if a == b => return a,
            (Code::Xor, ..) if a == b => return self.c(0),
            (Code::Select, Some(cond), _) => return if cond != 0 { b } else { c },
            (Code::Select, ..) if b == c => return b,
            (Code::PShl | Code::PShr | Code::PSar, ..) if imm == 0 => return a,
            // An extension of a value that already has the right form
            (Code::Zext, ..) if self.width(a) <= w => return a,
            (Code::Sext, ..) if self.width(a) < w => return a,
            _ => {}
        }
        // Constants go to the right
        if matches!(code, Code::Add | Code::Mul | Code::And | Code::Or | Code::Xor | Code::Eq | Code::Ne)
            && values[0].is_some()
        {
            return self.push(code, w, b, a, c, imm);
        }
        // Fold chains of additions, which address computations produce
        if let (Code::Add | Code::Sub, Some(second)) = (code, values[1]) {
            let inner = self.ops[a as usize];
            let second = if code == Code::Sub { second.wrapping_neg() } else { second };
            if inner.code == Code::Add && inner.w == w {
                if let Some(first) = self.constant(inner.b) {
                    let sum = self.c(first.wrapping_add(second) & m);
                    if self.constant(sum) == Some(0) && w == 64 { return inner.a; }
                    return self.push(Code::Add, w, inner.a, sum, 0, 0);
                }
            }
            let second = self.c(second & m);
            return self.push(Code::Add, w, a, second, 0, 0);
        }
        self.push(code, w, a, b, c, imm)
    }

    fn width(&self, val: Val) -> u8 { width(&self.ops, self.word, val) }

    pub fn add(&mut self, w: u8, a: Val, b: Val) -> Val { self.op(Code::Add, w, a, b, b, 0) }
    pub fn sub(&mut self, w: u8, a: Val, b: Val) -> Val { self.op(Code::Sub, w, a, b, b, 0) }
    pub fn add_c(&mut self, w: u8, a: Val, b: u64) -> Val {
        let b = self.c(b & mask(w));
        self.add(w, a, b)
    }
    // Any two-operand integer operation
    pub fn alu(&mut self, code: Code, w: u8, a: Val, b: Val) -> Val { self.op(code, w, a, b, b, 0) }
    pub fn alu_c(&mut self, code: Code, w: u8, a: Val, b: u64) -> Val {
        let b = self.c(b);
        self.op(code, w, a, b, b, 0)
    }
    pub fn and(&mut self, a: Val, b: Val) -> Val { self.op(Code::And, 64, a, b, b, 0) }
    pub fn and_c(&mut self, a: Val, b: u64) -> Val { self.alu_c(Code::And, 64, a, b) }
    pub fn or(&mut self, a: Val, b: Val) -> Val { self.op(Code::Or, 64, a, b, b, 0) }
    pub fn xor(&mut self, a: Val, b: Val) -> Val { self.op(Code::Xor, 64, a, b, b, 0) }
    pub fn not(&mut self, w: u8, a: Val) -> Val { self.alu_c(Code::Xor, w, a, mask(w)) }
    // Turn a truth value around
    pub fn flip(&mut self, a: Val) -> Val {
        let op = self.ops[a as usize];
        let (code, swap) = match op.code {
            Code::Eq => (Code::Ne, false),
            Code::Ne => (Code::Eq, false),
            Code::LtU => (Code::LeU, true),
            Code::LeU => (Code::LtU, true),
            Code::LtS => (Code::LeS, true),
            Code::LeS => (Code::LtS, true),
            _ => return self.alu_c(Code::Xor, 64, a, 1),
        };
        if swap { self.alu(code, op.w, op.b, op.a) } else { self.alu(code, op.w, op.a, op.b) }
    }
    pub fn shl(&mut self, w: u8, a: Val, n: u64) -> Val { self.alu_c(Code::Shl, w, a, n) }
    pub fn shr(&mut self, w: u8, a: Val, n: u64) -> Val { self.alu_c(Code::Shr, w, a, n) }
    pub fn un(&mut self, code: Code, w: u8, a: Val) -> Val { self.op(code, w, a, a, a, 0) }
    // Extend the low `w` bits. The code generators know the widths of the host,
    // and masks and shifts take care of the others.
    pub fn zext(&mut self, w: u8, a: Val) -> Val {
        if !matches!(w, 8 | 16 | 32 | 64) { return self.and_c(a, mask(w)); }
        self.op(Code::Zext, w, a, a, a, 0)
    }
    pub fn sext(&mut self, from: u8, to: u8, a: Val) -> Val {
        if from >= to { return self.zext(to, a); }
        if !matches!(from, 8 | 16 | 32) {
            let top = self.shl(64, a, 64 - from as u64);
            let val = self.alu_c(Code::Sar, 64, top, 64 - from as u64);
            return self.zext(to, val);
        }
        self.op(Code::Sext, from, a, a, a, to as u64)
    }
    pub fn select(&mut self, cond: Val, a: Val, b: Val) -> Val { self.op(Code::Select, 64, cond, a, b, 0) }
    pub fn packed(&mut self, code: Code, w: u8, a: Val, b: Val, imm: u64) -> Val { self.op(code, w, a, b, b, imm) }

    // Bits `low..low + count` of a value
    pub fn bits(&mut self, a: Val, low: u64, count: u8) -> Val {
        let shifted = self.shr(64, a, low);
        self.and_c(shifted, mask(count))
    }

    pub fn fp(&mut self, code: Code, w: u8, a: Val, b: Val, c: Val, imm: u64) -> Val {
        self.push(code, w, a, b, c, imm)
    }

    // Call a function whose result depends on its operands alone
    pub fn call(&mut self, function: Function, a: Val, b: Val, c: Val) -> Val {
        self.push(Code::Call, 64, a, b, c, function as usize as u64)
    }

    // Call a function that uses the rounding mode and raises flags
    pub fn call_fp(&mut self, function: Function, a: Val, b: Val, c: Val) -> Val {
        self.push(Code::Call, 1, a, b, c, function as usize as u64)
    }

    pub fn load(&mut self, w: u8, addr: Val) -> Val { self.push(Code::Load, w, addr, 0, 0, 0) }
    pub fn store(&mut self, w: u8, addr: Val, val: Val) { self.push(Code::Store, w, addr, val, 0, 0); }

    // Run a helper. It sees the registers as this instruction left them so far.
    pub fn helper(&mut self, helper: Helper) {
        self.flush();
        self.invalidate(helper.writes);
        self.helpers.push(helper);
        self.push(Code::Helper, 64, 0, 0, 0, self.helpers.len() as u64 - 1);
    }

    // Check a condition or a target for undefined bits. A front end calls this
    // itself only if a helper follows.
    pub fn require(&mut self, val: Val) {
        if self.constant(val).is_some() { return; }
        let known = self.ops.iter().rev().take_while(|op| op.code != Code::Insn)
            .any(|op| op.code == Code::Require && op.a == val);
        if !known { self.push(Code::Require, 64, val, 0, 0, 0); }
    }

    // Write the registers of an instruction that `val` ends
    fn commit(&mut self, val: Val) {
        if !self.pending.is_empty() { self.require(val); }
        self.flush();
    }

    pub fn branch(&mut self, cond: Val, target: u64, next: u64) { self.branch_on(cond, target, next, None); }

    // A branch on a test for equality. With the value profile on, it also counts
    // how many bytes the operands of the test have in common. A case that gets
    // one more byte right then reaches new coverage, long before the test holds.
    // The front end names the operands from the instruction or the flag slots
    // alone, because a translation that starts elsewhere must count the same.
    pub fn branch_on(&mut self, cond: Val, target: u64, next: u64, test: Option<Equality>) {
        self.commit(cond);
        if let Some(test) = test { self.cover(test); }
        self.push(Code::Branch, 64, cond, 0, next.wrapping_sub(self.pc) as u32, target);
    }

    fn cover(&mut self, test: Equality) {
        if !self.value_profile { return; }
        let gate = match test.gate {
            Some(gate) => gate,
            None => self.c(1),
        };
        if self.constant(gate) == Some(0) { return; }
        // The top bit of each byte that takes part
        let tops = 0x8080_8080_8080_8080 & mask(test.w);
        let diff = self.xor(test.x, test.y);
        // The low seven bits of a byte carry into its top bit if any of them is
        // set, and never into the next byte
        let low = self.and_c(diff, 0x7F7F_7F7F_7F7F_7F7F);
        let carried = self.add_c(64, low, 0x7F7F_7F7F_7F7F_7F7F);
        let nonzero = self.or(carried, diff);
        let differ = self.and_c(nonzero, tops);
        let same = self.alu_c(Code::Xor, 64, differ, tops);
        let count = self.un(Code::Popcnt, 64, same);
        self.push(Code::Cover, 64, count, gate, 0, crate::coverage::value_site(self.pc));
    }

    pub fn leave(&mut self, cond: Val, target: u64) {
        self.commit(cond);
        self.push(Code::Leave, 64, cond, 0, KEEP_MODE as u32, target);
    }

    // Skip the rest of an instruction whose condition does not hold
    pub fn skip(&mut self, cond: Val, next: u64, mode: u64) {
        self.commit(cond);
        self.push(Code::Leave, 64, cond, 0, mode as u32, next);
    }

    pub fn trap(&mut self, cond: Val, stop: Stop, operand: Val) {
        if self.constant(cond) == Some(0) { return; }
        self.push(Code::Trap, 64, cond, operand, 0, stop as u64);
    }

    pub fn jump(&mut self, target: u64, mode: u64) {
        self.flush();
        self.push(Code::Jump, 64, 0, 0, mode as u32, target);
        self.done = true;
    }

    pub fn jump_to(&mut self, target: Val) {
        self.commit(target);
        self.push(Code::JumpTo, 64, target, 0, 0, 0);
        self.done = true;
    }

    // An indirect jump that a chain follows as long as it leads to `next`
    pub fn follow(&mut self, target: Val, next: u64) {
        self.commit(target);
        self.push(Code::Follow, 64, target, 0, 0, next);
    }

    pub fn stop(&mut self, stop: Stop, operand: u64) {
        let operand = self.c(operand);
        self.flush();
        self.push(Code::Exit, 64, 0, operand, 0, stop as u64);
        self.done = true;
    }
}
