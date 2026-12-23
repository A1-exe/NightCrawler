// Loads that pop a word off the stack and may bring undefined bits without a stop.
//
// Generated code computes with defined values only, so a load of undefined bits is a
// case for the interpreter. But compilers also drop padding from the stack with a
// `pop` into a register that nobody reads afterwards. If the value goes to one slot
// and nowhere else, the code may go on, and follows the undefined bits of the slot
// instead of the value (see `Emulator::carry` in jit/runtime.rs).

use crate::il::opt::NEVER;
use crate::il::{writes, Block, Code, Op, Val, NO_OPERAND};
use crate::state::{MODE, SLOTS};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Carried {
    pub load: u32,
    // The operation that writes the slot, and the next one that replaces the value
    // (or NEVER)
    pub set: u32,
    pub until: u32,
    pub slot: u8,
    // The bit that stands for this load in `CARRIED` (see jit/runtime.rs), which is the
    // one of its slot if possible
    pub name: u8,
    // Slots that the block writes in front of `set`, and behind it
    pub before: u128,
    pub after: u128,
}

impl Block {
    // These loads, the last one first. `sp` is the slot of the stack pointer, the same
    // for every call.
    pub fn carried(&self, sp: usize) -> &[Carried] { self.carried.get_or_init(|| find(&self.ops, sp)) }

    // Those whose value a slot holds at operation `at`, but no longer at the end of the
    // block
    pub fn carried_over(&self, at: u32, sp: usize) -> impl Iterator<Item = &Carried> {
        self.carried(sp).iter().filter(move |load| load.until != NEVER && (load.set..load.until).contains(&at))
    }
}

// Whether an address is the stack pointer plus a constant
fn on_stack(ops: &[Op], addr: Val, sp: usize) -> bool {
    let mut op = &ops[addr as usize];
    while matches!(op.code, Code::Add | Code::Sub) && ops[op.b as usize].code == Code::Const { op = &ops[op.a as usize]; }
    op.code == Code::Get && op.imm == sp as u64
}

// Behind such a load, nothing in the same instruction may fail, so nobody ever has to
// repeat it. Loads that leave the stack pointer alone stay out, because each load of this
// kind costs the exits of the block a check, and they never drop padding.
fn find(ops: &[Op], sp: usize) -> Vec<Carried> {
    let mut found = Vec::new();
    // The operation that reads each value, and the next write of the slot that it
    // writes. SEVERAL stands for more than one.
    const SEVERAL: u32 = NEVER - 1;
    let mut readers = vec![(NEVER, NEVER); ops.len()];
    let mut next = [NEVER; SLOTS];
    // Slots that the rest of the block reads, and the end of the instruction
    let mut busy = 1u128 << MODE;
    let (mut end, mut fails, mut pops) = (ops.len() as u32, false, false);
    for (i, op) in ops.iter().enumerate().rev() {
        let (at, mut until) = (i as u32, NEVER);
        match op.code {
            Code::Insn => (end, fails, pops) = (at, false, false),
            // Helpers see all registers
            Code::Helper => break,
            Code::Get => busy |= 1 << op.imm,
            Code::Set => {
                until = std::mem::replace(&mut next[op.imm as usize], at);
                pops |= op.imm == sp as u64;
            }
            Code::Load if pops && !fails && readers[i].0 < end && on_stack(ops, op.a, sp) => {
                let (set, until) = readers[i];
                let write = &ops[set as usize];
                if write.code == Code::Set && busy >> write.imm & 1 == 0 {
                    let slot = write.imm as u8;
                    found.push(Carried { load: at, set, until, slot, name: slot, before: 0, after: 0 });
                }
            }
            _ => {}
        }
        fails |= op.code.may_exit() || op.code == Code::Require;
        for val in op.operands() {
            if val == NO_OPERAND { continue; }
            let reader = &mut readers[val as usize];
            *reader = if reader.0 == NEVER { (at, until) } else { (SEVERAL, NEVER) };
        }
    }
    // Several loads of one slot need different names
    let mut free = !found.iter().fold(0u128, |names, load| names | 1 << load.slot);
    let mut named = 0u128;
    found.retain_mut(|load| {
        if named >> load.slot & 1 != 0 {
            if free == 0 { return false; }
            load.name = free.trailing_zeros() as u8;
            free &= free - 1;
        }
        named |= 1 << load.name;
        true
    });
    let (mut after, mut to) = (0, ops.len());
    for load in &mut found {
        after |= writes(&ops[load.set as usize + 1..to]);
        (load.after, to) = (after, load.set as usize + 1);
    }
    let (mut before, mut from) = (0, 0);
    for load in found.iter_mut().rev() {
        before |= writes(&ops[from..load.set as usize]);
        (load.before, from) = (before, load.set as usize);
    }
    found
}
