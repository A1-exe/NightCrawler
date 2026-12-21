// Second-tier graph formation for hot loops.
//
// When a tier-1 back edge fires its hot counter, the engine gathers the blocks
// of the natural loop rooted at the target, picks up to four heavily used guest
// integer registers to pin in host registers R8-R11 and up to four floating-point
// low halves to pin in xmm13-xmm10, compiles all member blocks together, and
// patches the head's tier-1 entry to jump into the graph.

use std::sync::Arc;

use crate::emu::Emulator;
use crate::hash::FastMap;
use crate::il::{Block, Code, Op, KEEP_MODE};
use crate::jit::asm::{R10, R11, R8, R9};
use crate::jit::runtime::written_table;
use crate::jit::scalar::{self, Pin};
use crate::jit::Engine;
use crate::profile::{self, Activity, Amount};
use crate::state::{FP, MODE, SLOTS};

const MAX_GRAPH_BLOCKS: usize = 16;
const PIN_G: [u8; 4] = [R8, R9, R10, R11];
const PIN_X: [u8; 4] = [13, 12, 11, 10];

fn writes_mode(block: &Block) -> bool {
    block.writes >> MODE & 1 != 0 || block.helpers.iter().any(|h| h.writes >> MODE & 1 != 0)
}

fn op_target(block: &Block, op: &Op) -> Option<(u64, u64)> {
    match op.code {
        Code::Branch => Some((op.imm, block.mode)),
        Code::Leave => {
            let mode = if op.c as u64 == KEEP_MODE { block.mode } else { op.c as u64 };
            Some((op.imm, mode))
        }
        Code::Jump if op.c as u64 != KEEP_MODE => Some((op.imm, op.c as u64)),
        _ => None,
    }
}

fn successors(block: &Block) -> Vec<(u64, u64)> {
    if writes_mode(block) {
        return Vec::new();
    }
    let mut out = Vec::new();
    for op in &block.ops {
        if let Some(target) = op_target(block, op) {
            if !out.contains(&target) {
                out.push(target);
            }
        }
    }
    out
}

fn is_call(block: &Block) -> bool {
    let Some(last) = block.ops.last() else {
        return false;
    };
    if !matches!(last.code, Code::Jump | Code::JumpTo) {
        return false;
    }
    let Some(p) = block.ops.iter().rev().find(|op| op.code == Code::Insn).map(|op| op.imm) else {
        return false;
    };
    block.ops.iter().any(|op| {
        let val = match op.code {
            Code::Set => op.a,
            Code::Store => op.b,
            _ => return false,
        };
        let src = &block.ops[val as usize];
        src.code == Code::Const && src.imm > p && src.imm - p <= 16
    })
}

impl Engine {
    pub(super) fn build_graph(&mut self, emu: &mut Emulator) {
        let _scope = profile::scope(Activity::Graph);
        if self.opts.hot == 0 || self.core.needs_reset() {
            return;
        }
        let (pc, mode) = (emu.pc(), emu.regs.get(MODE));
        let version = self.version(emu);
        let head = (pc, mode);
        let tried_key = (emu.memory.code_version, pc, mode);
        if self.tried.contains_key(&tried_key) {
            return;
        }
        let Some(head_entry) = self.core.caches.get(&version).and_then(|c| c.entries.get(&head)) else {
            return;
        };
        if head_entry.code == 0 || head_entry.graph != 0 {
            return;
        }
        self.tried.insert(tried_key, ());

        let Ok(head_block) = emu.translation_at(pc, mode) else {
            return;
        };
        if writes_mode(&head_block) {
            return;
        }

        // Breadth-first exploration from the head, up to MAX_GRAPH_BLOCKS blocks.
        let mut explored: Vec<((u64, u64), Arc<Block>)> = vec![(head, head_block)];
        let mut index: FastMap<(u64, u64), usize> = FastMap::default();
        index.insert(head, 0);
        let mut edges: Vec<Vec<usize>> = Vec::new();
        let mut cursor = 0;
        while cursor < explored.len() {
            let block = explored[cursor].1.clone();
            let mut succs = Vec::new();
            for key in successors(&block) {
                let target = if let Some(&idx) = index.get(&key) {
                    Some(idx)
                } else if explored.len() < MAX_GRAPH_BLOCKS {
                    match emu.translation_at(key.0, key.1) {
                        Ok(b) if !writes_mode(&b) => {
                            let idx = explored.len();
                            index.insert(key, idx);
                            explored.push((key, b));
                            Some(idx)
                        }
                        _ => None,
                    }
                } else {
                    None
                };
                if let Some(idx) = target {
                    if !succs.contains(&idx) {
                        succs.push(idx);
                    }
                }
            }
            edges.push(succs);
            cursor += 1;
        }

        // Find all explored blocks that can reach the head through at least one edge.
        let mut rev = vec![Vec::new(); explored.len()];
        for (from, succs) in edges.iter().enumerate() {
            for &to in succs {
                rev[to].push(from);
            }
        }
        let mut in_loop = vec![false; explored.len()];
        let mut stack = Vec::new();
        for &pred in &rev[0] {
            if !in_loop[pred] {
                in_loop[pred] = true;
                stack.push(pred);
            }
        }
        while let Some(node) = stack.pop() {
            for &pred in &rev[node] {
                if !in_loop[pred] {
                    in_loop[pred] = true;
                    stack.push(pred);
                }
            }
        }
        if !in_loop[0] {
            return;
        }

        let members: Vec<Arc<Block>> = explored
            .into_iter()
            .enumerate()
            .filter_map(|(i, (_, b))| in_loop[i].then_some(b))
            .collect();
        let is_member = |key: (u64, u64)| index.get(&key).is_some_and(|&i| in_loop[i]);

        // Reject recursive functions: a member whose final Jump is a call to a member.
        if members.iter().any(|block| {
            block.ops.last().is_some_and(|op| {
                op.code == Code::Jump && op_target(block, op).is_some_and(&is_member)
            }) && is_call(block)
        }) {
            return;
        }

        // Count Get and Set operations on integer slots 0..32 and FP low-half
        // slots (even slots from FP on), restricted to each member's loop part.
        let mut g_counts = [0u32; 32];
        let mut x_counts = [0u32; (SLOTS - FP) / 2];
        for block in &members {
            let cutoff = block
                .ops
                .iter()
                .rposition(|op| op_target(block, op).is_some_and(&is_member))
                .map_or(0, |last| last + 1);
            for op in &block.ops[..cutoff] {
                if !matches!(op.code, Code::Get | Code::Set) {
                    continue;
                }
                let slot = op.imm as usize;
                if slot < 32 {
                    g_counts[slot] += 1;
                } else if slot >= FP && slot < SLOTS && (slot - FP).is_multiple_of(2) {
                    x_counts[(slot - FP) / 2] += 1;
                }
            }
        }
        let mut g_candidates: Vec<(usize, u32)> = g_counts
            .into_iter()
            .enumerate()
            .filter(|&(_, count)| count >= 2)
            .collect();
        g_candidates.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));

        let mut x_candidates: Vec<(usize, u32)> = x_counts
            .into_iter()
            .enumerate()
            .filter(|&(_, count)| count >= 2)
            .map(|(r, count)| (FP + 2 * r, count))
            .collect();
        x_candidates.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));

        let mut pinned: Vec<(usize, Pin)> = Vec::with_capacity(PIN_G.len() + PIN_X.len());
        for ((slot, _), reg) in g_candidates.into_iter().take(PIN_G.len()).zip(PIN_G) {
            pinned.push((slot, Pin::G(reg)));
        }
        for ((slot, _), reg) in x_candidates.into_iter().take(PIN_X.len()).zip(PIN_X) {
            pinned.push((slot, Pin::X(reg)));
        }

        let mut member_tables = Vec::new();
        let mut inputs = Vec::with_capacity(members.len());
        for block in &members {
            let table = self.opts.watch_taint.then(|| written_table(block));
            let addr = table.as_ref().map_or(0, |t| t.as_ptr().wrapping_add(1) as u64);
            if let Some(table) = table {
                member_tables.push(table);
            }
            inputs.push((block.clone(), addr));
        }

        let Some(unit) = scalar::compile_graph(&mut self.work, &inputs, &pinned, &self.opts, self.core.used, self.core.links.len()) else {
            return;
        };
        let len = self.work.code().len();
        if self.core.used + len > self.core.pages.len {
            return;
        }

        let at = self.append_work();
        let graph_addr = self.core.exec(at);
        self.tables.extend(member_tables);
        self.graph_blocks.extend(members);
        self.core.links.extend_from_slice(&self.work.links);
        profile::amount(Amount::Graphs, 1);
        if profile::sampling() {
            profile::code(graph_addr, unit.cold, len, std::mem::take(&mut self.work.marks), "graph code");
        }

        let entry = self.core.caches.get_mut(&version).unwrap().entries.get_mut(&head).unwrap();
        entry.graph = graph_addr;
        let head_offset = (entry.code - self.core.pages.exec as u64) as usize;
        let distance = (at as i64 - (head_offset + 5) as i64) as i32;
        // SAFETY: head_offset points to the start of the head's tier-1 entry,
        // which begins with at least 6 bytes before entry.body.
        unsafe {
            *self.core.pages.write.add(head_offset) = 0xE9;
            (self.core.pages.write.add(head_offset + 1) as *mut i32).write_unaligned(distance);
        }
    }
}
