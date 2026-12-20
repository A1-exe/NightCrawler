// Compares generated code with the interpreter.
//
// `--engine verify` runs every stretch of the guest twice, once per engine, and
// stops at the first difference in registers or memory. This is how new code
// generators and front ends get their tests on whole programs.

use crate::emu::{EmuExit, EngineKind, Emulator};
use crate::jit::Engine;
use crate::state::{MODE, MXCSR, PC, SLOTS};

// Most stretches stay short, so that a difference points at its cause
const STRETCHES: [u64; 5] = [1000, 1, 1000, 50, 5000];

impl Emulator {
    fn describe_last(&self) -> String {
        let Some(block) = self.jit.as_ref().and_then(|engine| engine.last.as_ref()) else { return String::new() };
        format!("block {:#x}:\n{}", block.pc, block.ops.iter().enumerate().map(|(i, op)| format!("{i:4} {op:x?}\n")).collect::<String>())
    }

    pub fn run_verified(&mut self) -> Result<(), EmuExit> {
        let mut twin = self.fork();
        twin.engine = EngineKind::Interpreter;
        let end = self.next_event;
        for round in 0.. {
            let (start, base) = (self.pc(), self.instret);
            if base >= end { break; }
            self.next_event = end.min(base + STRETCHES[round % STRETCHES.len()]);
            if self.jit.is_none() { self.jit = Some(Box::new(Engine::new(self))); }
            self.jit.as_mut().unwrap().single = round % 2 == 0;
            let result = self.run_generated();
            self.next_event = end;
            let mut other = Ok(());
            while other.is_ok() && twin.instret < self.instret {
                let limit = self.instret - twin.instret;
                other = twin.translation().and_then(|block| twin.interpret(&block, limit));
                // Generated code serves allocation functions without an exit
                if other == Err(EmuExit::HeapCall) {
                    let call = twin.heap_calls[&(twin.pc() as usize)];
                    other = twin.heap_call(call).map(|()| twin.instret += 1);
                }
            }
            // An exit leaves the instruction unfinished, so it needs one more step
            if result.is_err() && other.is_ok() { other = twin.translation().and_then(|block| twin.interpret(&block, 1)); }

            let context = format!("after {} instructions from {start:#x}", self.instret - base);
            if result != other { panic!("{context}: {result:?} at {:#x} instead of {other:?} at {:#x} {}", self.pc(), twin.pc(), self.describe_last()); }
            for slot in (0..SLOTS).chain([MXCSR]).filter(|slot| !matches!(*slot, MODE)) {
                let (got, expected) = (self.regs.get(slot), twin.regs.get(slot));
                assert!(got == expected, "{context}: slot {slot} holds {got:#x} instead of {expected:#x}, pc {:#x} {:#x}, {}", self.regs.get(PC), twin.pc(), self.describe_last());
                assert!(slot == MXCSR || self.taint.get(slot) == twin.taint.get(slot), "{context}: slot {slot} has undefined bits {:#x} instead of {:#x}",
                    self.taint.get(slot), twin.taint.get(slot));
            }
            if let Some(at) = self.memory.first_difference(&twin.memory) { panic!("{context}: memory differs at {at:#x}, {}", self.describe_last()); }
            result?;
        }
        Ok(())
    }
}
