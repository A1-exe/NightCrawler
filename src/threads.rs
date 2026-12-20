// Guest threads, futexes, signals and virtual time.
//
// All threads of a guest share one host thread and take turns. The scheduler
// switches after a fixed number of instructions, or when a thread blocks. Time
// follows the instruction count, and a sleep moves the clock forward instead of
// waiting. The same input therefore always produces the same interleaving.

use crate::arch::Arch;
use crate::emu::{EmuExit, Emulator};
use crate::files::{EINTR, EINVAL, ETIMEDOUT};
use crate::mmu::VirtAddr;
use crate::riscv::vector::VectorState;
use crate::state::{Taint, CC_OP, EFLAGS, MODE, NEXT_PC, PC, RESERVED};
use crate::sys::result_slots;
use crate::x86::x87::X87;

// Instructions that a thread runs before another one gets its turn
const QUANTUM: u64 = 10_000;

pub const PID: i32 = 1337;

pub const NANOSECOND: u64 = 1_000_000_000;

// Wall-clock second at which every guest starts
pub const EPOCH: u64 = 1_700_000_000;

const SIGKILL: i32 = 9;
const SIGSTOP: i32 = 19;

const SA_ONSTACK: u64 = 0x0800_0000;
const SA_NODEFER: u64 = 0x4000_0000;
const SA_RESETHAND: u64 = 0x8000_0000;
const SIG_DFL: u64 = 0;
const SIG_IGN: u64 = 1;

// Processor state of a thread that waits for its turn
#[derive(Clone)]
pub struct Context {
    registers: Vec<u64>,
    frm: u8,
    fflags: u8,
    // State that only one architecture has
    vector: Option<VectorState>,
    x87: Option<X87>,
    taint: Taint,
}

impl Context {
    fn set(&mut self, slot: usize, val: u64) {
        self.registers[slot] = val;
        self.taint.set(slot, 0, 0);
    }
}

// Interrupted state that returns once a signal handler ends
#[derive(Clone)]
struct Interrupted {
    // Stack pointer at the call of rt_sigreturn, and the address of the ucontext
    // in the handler's frame
    stack: u64,
    frame: u64,
    context: Box<Context>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Wait {
    Futex { addr: u64, bitset: u32 },
    // Only the deadline or a signal ends this wait
    Sleep,
    // rt_sigtimedwait waits for one of these signals, and describes it at `info`
    Signal { set: u64, info: u64 },
    // The thread repeats its system call once the pipe changes
    Pipe { node: u64 },
}

#[derive(Clone)]
pub struct Thread {
    pub tid: i32,
    // Saved state. The running thread keeps its state in the emulator.
    context: Option<Box<Context>>,
    waiting: Option<(Wait, Option<u64>)>,
    // The kernel clears this word when the thread exits, and wakes a waiter
    pub clear_tid: u64,
    // Blocked and pending signals, with signal n in bit n - 1
    pub mask: u64,
    pub pending: u64,
    // Mask to restore after sigsuspend or ppoll delivers a signal
    pub saved_mask: Option<u64>,
    // Alternate signal stack: base and size
    pub alt_stack: Option<(u64, u64)>,
    handlers: Vec<Interrupted>,
}

#[derive(Clone, Copy, Default)]
pub struct Action {
    pub handler: u64,
    pub flags: u64,
    pub mask: u64,
}

// The parts of a process that its threads share
#[derive(Clone)]
pub struct Process {
    pub threads: Vec<Thread>,
    pub current: usize,
    next_tid: i32,
    actions: [Action; 65],
    // Signals sent to the process rather than to one thread
    pending: u64,
    // Exit status of the first thread, which becomes that of the process
    status: i32,
    // Instruction count at which the running thread loses its turn
    quantum_end: u64,
    // Nanoseconds that sleeping threads skipped
    skew: u64,
    // Deadline and interval of the timers ITIMER_REAL, VIRTUAL and PROF
    pub timers: [Option<(u64, u64)>; 3],
    // Address of the code that returns from signal handlers
    pub trampoline: u64,
}

impl Process {
    pub fn new() -> Self {
        Self {
            threads: vec![Thread {
                tid: PID, context: None, waiting: None, clear_tid: 0, mask: 0, pending: 0, saved_mask: None,
                alt_stack: None, handlers: Vec::new(),
            }],
            current: 0,
            next_tid: PID + 1,
            actions: [Action::default(); 65],
            pending: 0,
            status: 0,
            quantum_end: u64::MAX,
            skew: 0,
            timers: [None; 3],
            trampoline: 0,
        }
    }

    // Return to the state of `other`, reusing memory
    pub fn reset(&mut self, other: &Self) {
        self.threads.clone_from(&other.threads);
        self.current = other.current;
        self.next_tid = other.next_tid;
        self.actions = other.actions;
        self.pending = other.pending;
        self.status = other.status;
        self.quantum_end = other.quantum_end;
        self.skew = other.skew;
        self.timers = other.timers;
    }

    pub fn thread(&mut self) -> &mut Thread {
        &mut self.threads[self.current]
    }

    pub fn find_thread(&mut self, tid: i32) -> Option<&mut Thread> {
        self.threads.iter_mut().find(|t| t.tid == tid)
    }

    pub fn shared_pending(&self) -> u64 {
        self.pending
    }

    pub fn action(&mut self, signal: usize) -> &mut Action {
        &mut self.actions[signal]
    }
}

fn bit(signal: i32) -> u64 {
    1 << (signal - 1)
}

// Signals that a process ignores unless it installs a handler: SIGCHLD,
// SIGCONT, SIGURG and SIGWINCH
fn ignored_by_default(signal: i32) -> bool {
    matches!(signal, 17 | 18 | 23 | 28)
}

impl Emulator {
    // Write a siginfo: si_signo, si_errno, si_code (SI_TKILL), si_pid, si_uid
    pub fn write_signal_info(&mut self, addr: u64, signal: i32) -> Result<(), EmuExit> {
        const SI_TKILL: u64 = -6i64 as u64;
        // MIPS swaps the error and the code
        let (second, third) = if self.arch.is_mips() { (SI_TKILL, 0) } else { (0, SI_TKILL) };
        let pad = self.arch.word() - 4;
        self.write_fields(addr, &[
            (4, signal as u64), (4, second), (4, third), (pad, 0), (4, PID as u64), (4, 1000), (4, 0), (8, 0), (8, 0),
        ])?;
        Ok(self.memory.write_from(VirtAddr(addr as usize + 40), &[0; 88])?)
    }

    // Nanoseconds since the guest started
    pub fn now(&self) -> u64 {
        self.instret.wrapping_add(self.process.skew)
    }

    // Offset of a clock from `now`
    pub fn clock_base(clock: u64) -> u64 {
        match clock {
            /* CLOCK_PROCESS_CPUTIME_ID, CLOCK_THREAD_CPUTIME_ID */ 2 | 3 => 0,
            /* CLOCK_MONOTONIC, _RAW, _COARSE and CLOCK_BOOTTIME */ 1 | 4 | 6 | 7 => 1000 * NANOSECOND,
            _ => EPOCH * NANOSECOND,
        }
    }

    // Instruction count at which `run` must leave its loop
    pub fn plan_next_event(&mut self) {
        let timer = self.process.timers.iter().flatten().map(|&(at, _)| at.saturating_sub(self.process.skew)).min();
        let turn = if self.process.threads.len() > 1 { self.process.quantum_end } else { u64::MAX };
        self.next_event = self.instret_limit.min(turn).min(timer.unwrap_or(u64::MAX));
    }

    // The instruction count reached `next_event`
    pub fn handle_event(&mut self) -> Result<(), EmuExit> {
        if self.instret >= self.instret_limit {
            return Err(EmuExit::Timeout);
        }
        self.expire();
        if self.instret >= self.process.quantum_end {
            self.yield_turn()?;
        }
        self.deliver_signal()?;
        self.plan_next_event();
        Ok(())
    }

    fn context(&self) -> Box<Context> {
        Box::new(Context {
            registers: self.regs.save(), frm: self.frm, fflags: self.fflags,
            vector: self.arch.is_riscv().then(|| self.vector.clone()),
            x87: self.arch.is_x86().then(|| self.x87.clone()),
            taint: self.taint.clone(),
        })
    }

    fn restore(&mut self, context: Context) {
        self.regs.load(&context.registers);
        self.frm = context.frm;
        self.fflags = context.fflags;
        if let Some(vector) = context.vector { self.vector = vector; }
        if let Some(x87) = context.x87 { self.x87 = x87; }
        self.taint = context.taint;
        self.regs.set(RESERVED, !0);
    }

    fn save_context(&mut self) {
        self.process.thread().context = Some(self.context());
    }

    fn load_context(&mut self, index: usize) {
        self.process.current = index;
        let context = self.process.thread().context.take().expect("The thread has no saved state");
        self.restore(*context);
        self.process.quantum_end = self.instret + QUANTUM;
    }

    // Let the next thread that can run take its turn. Returns at once if only
    // the current thread can.
    pub fn yield_turn(&mut self) -> Result<(), EmuExit> {
        let count = self.process.threads.len();
        loop {
            // The current thread comes last
            let next = (1..=count).map(|i| (self.process.current + i) % count)
                .find(|&i| self.process.threads[i].waiting.is_none());
            match next {
                Some(i) if i == self.process.current => {
                    self.process.quantum_end = self.instret + QUANTUM;
                    break;
                }
                Some(i) => {
                    self.save_context();
                    self.load_context(i);
                    break;
                }
                None => self.skip_time()?,
            }
        }
        self.plan_next_event();
        Ok(())
    }

    // Every thread waits. Move the clock to the next deadline.
    fn skip_time(&mut self) -> Result<(), EmuExit> {
        let deadlines = self.process.threads.iter().filter_map(|t| t.waiting?.1);
        let timers = self.process.timers.iter().flatten().map(|&(at, _)| at);
        let next = deadlines.chain(timers).min().ok_or(EmuExit::Deadlock)?;
        self.process.skew += next.saturating_sub(self.now());
        self.expire();
        Ok(())
    }

    // Wake threads whose deadline passed, and raise the signals of timers
    fn expire(&mut self) {
        // SIGALRM, SIGVTALRM and SIGPROF
        let signals = [14, 26, 27].map(|signal| self.arch.guest_signal(signal));
        let now = self.now();
        for i in 0..self.process.threads.len() {
            if let Some((wait, Some(deadline))) = self.process.threads[i].waiting {
                if deadline <= now {
                    let result = match wait {
                        Wait::Futex { .. } => -ETIMEDOUT,
                        Wait::Signal { .. } => -crate::files::EAGAIN,
                        _ => 0,
                    };
                    self.wake(i, Some(result));
                }
            }
        }
        for i in 0..3 {
            if let Some((at, interval)) = self.process.timers[i] {
                if at <= now {
                    self.process.timers[i] = (interval > 0).then(|| (now + interval, interval));
                    self.send_signal(None, signals[i]);
                }
            }
        }
    }

    // End a thread's wait, with the result of its system call
    fn wake(&mut self, index: usize, result: Option<i64>) {
        let running = index == self.process.current;
        let thread = &mut self.process.threads[index];
        thread.waiting = None;
        if let Some(result) = result {
            match &mut thread.context {
                Some(context) if !running => {
                    for (slot, val) in result_slots(self.arch, result) { context.set(slot, val); }
                }
                _ => self.set_syscall_result(result),
            }
        }
    }

    // Suspend the current thread until an event or the deadline
    pub fn block(&mut self, wait: Wait, deadline: Option<u64>) -> Result<(), EmuExit> {
        self.process.thread().waiting = Some((wait, deadline));
        self.expire();
        // A pending signal or an elapsed deadline ends the wait right away
        self.interrupt_waits();
        self.yield_turn()
    }

    // Absolute time of a relative or absolute timespec in guest memory
    pub fn read_deadline(&self, addr: u64, clock: Option<u64>, wide: bool) -> Result<Option<u64>, EmuExit> {
        if addr == 0 { return Ok(None); }
        let (seconds, nanos) = self.read_time(addr, wide)?;
        let time = seconds.saturating_mul(NANOSECOND).saturating_add(nanos);
        Ok(Some(match clock {
            Some(clock) => time.saturating_sub(Self::clock_base(clock)),
            None => self.now().saturating_add(time),
        }))
    }

    // Wake up to `count` threads that wait on a futex
    pub fn futex_wake(&mut self, addr: u64, count: u64, mask: u32) -> i64 {
        let mut woken = 0;
        // Start behind the current thread, so that every waiter gets its turn
        let (first, total) = (self.process.current + 1, self.process.threads.len());
        for i in (0..total).map(|i| (first + i) % total) {
            if woken == count { break; }
            match self.process.threads[i].waiting {
                Some((Wait::Futex { addr: at, bitset }, _)) if at == addr && bitset & mask != 0 => {
                    self.wake(i, Some(0));
                    woken += 1;
                }
                _ => {}
            }
        }
        woken as i64
    }

    // Move up to `count` waiters from one futex to another
    pub fn futex_requeue(&mut self, from: u64, to: u64, count: u64) -> i64 {
        let mut moved = 0;
        for thread in &mut self.process.threads {
            if moved == count { break; }
            if let Some((Wait::Futex { addr, .. }, _)) = &mut thread.waiting {
                if *addr == from {
                    *addr = to;
                    moved += 1;
                }
            }
        }
        moved as i64
    }

    // Let threads that wait for a pipe repeat their system call
    pub fn wake_pipe(&mut self, node: u64) {
        for i in 0..self.process.threads.len() {
            if matches!(self.process.threads[i].waiting, Some((Wait::Pipe { node: n }, _)) if n == node) {
                self.wake(i, None);
            }
        }
    }

    // Start a thread that continues after the current system call with its own
    // stack and thread pointer. Returns its id.
    pub fn spawn(&mut self, stack: u64, tls: Option<u64>, clear_tid: u64) -> i32 {
        let tid = self.process.next_tid;
        self.process.next_tid += 1;
        let mask = self.process.thread().mask;
        let mut context = self.context();
        for (slot, val) in result_slots(self.arch, 0) { context.set(slot, val); }
        context.set(PC, self.regs.get(NEXT_PC));
        let abi = self.arch.abi();
        if stack != 0 { context.set(abi.stack_pointer, stack); }
        if let Some(tls) = tls { context.set(abi.thread_pointer, tls); }
        self.process.threads.push(Thread {
            tid, context: Some(context), waiting: None, clear_tid, mask, pending: 0, saved_mask: None, alt_stack: None,
            handlers: Vec::new(),
        });
        if self.process.threads.len() == 2 {
            self.process.quantum_end = self.instret + QUANTUM;
        }
        self.plan_next_event();
        tid
    }

    // End the current thread. The process ends with its last thread.
    pub fn exit_thread(&mut self, status: i32) -> Result<(), EmuExit> {
        if self.process.thread().tid == PID { self.process.status = status; }
        if self.process.threads.len() == 1 {
            return Err(EmuExit::Exit(self.process.status));
        }
        let clear_tid = self.process.thread().clear_tid;
        if clear_tid != 0 {
            // The stack may already be gone, which the kernel ignores too
            let _ = self.memory.write_from(VirtAddr(clear_tid as usize), &[0; 4]);
            self.futex_wake(clear_tid, 1, !0);
        }
        let gone = self.process.current;
        self.process.threads.remove(gone);
        let count = self.process.threads.len();
        loop {
            let next = (0..count).map(|i| (gone + i) % count).find(|&i| self.process.threads[i].waiting.is_none());
            if let Some(next) = next {
                self.load_context(next);
                break;
            }
            // `skip_time` may touch only saved threads now
            self.process.current = usize::MAX;
            self.skip_time()?;
        }
        self.plan_next_event();
        Ok(())
    }

    // Send a signal to one thread, or to the process if `tid` is None
    pub fn send_signal(&mut self, tid: Option<i32>, signal: i32) {
        let pending = match tid {
            Some(tid) => match self.process.find_thread(tid) {
                Some(thread) => &mut thread.pending,
                None => return,
            },
            None => &mut self.process.pending,
        };
        *pending |= bit(signal);
        self.interrupt_waits();
    }

    // End the waits of threads that have a signal to handle
    fn interrupt_waits(&mut self) {
        for i in 0..self.process.threads.len() {
            let thread = &self.process.threads[i];
            let pending = thread.pending | self.process.pending;
            let Some((wait, _)) = thread.waiting else { continue };
            if let Wait::Signal { set, info } = wait {
                if pending & set != 0 {
                    let signal = (pending & set).trailing_zeros() as i32 + 1;
                    self.process.threads[i].pending &= !bit(signal);
                    self.process.pending &= !bit(signal);
                    if info != 0 { let _ = self.write_signal_info(info, signal); }
                    self.wake(i, Some(signal as i64));
                    continue;
                }
            }
            let handled = (1..=64).any(|signal| {
                pending & !self.process.threads[i].mask & bit(signal) != 0 && !self.ignores(signal)
            });
            if handled {
                self.wake(i, if matches!(wait, Wait::Pipe { .. }) { None } else { Some(-EINTR) });
            }
        }
    }

    fn ignores(&self, signal: i32) -> bool {
        match self.process.actions[signal as usize].handler {
            SIG_IGN => true,
            SIG_DFL => ignored_by_default(self.arch.signal(signal)),
            _ => false,
        }
    }

    // Take one of the signals in `set` that is already pending
    pub fn take_signal(&mut self, set: u64) -> Option<i32> {
        let thread = self.process.thread();
        let own = thread.pending & set;
        let shared = self.process.pending & set;
        let signal = (own | shared).trailing_zeros() as i32 + 1;
        if signal > 64 { return None; }
        if own & bit(signal) != 0 {
            self.process.thread().pending &= !bit(signal);
        } else {
            self.process.pending &= !bit(signal);
        }
        Some(signal)
    }

    // Enter the handler of a pending signal, or apply its default action. The
    // run loop calls this between instructions and after system calls.
    pub fn deliver_signal(&mut self) -> Result<(), EmuExit> {
        while (self.process.thread().pending | self.process.pending) & !self.process.thread().mask != 0 {
            let mask = self.process.thread().mask;
            let signal = self.take_signal(!mask).unwrap();
            if self.ignores(signal) { continue; }
            let action = self.process.actions[signal as usize];
            if action.handler == SIG_DFL {
                return Err(EmuExit::Signal(signal));
            }
            self.enter_handler(signal, action)?;
            return Ok(());
        }
        // A wait that replaced the mask ended without a signal
        if let Some(mask) = self.process.thread().saved_mask.take() {
            self.process.thread().mask = mask;
        }
        Ok(())
    }

    // Continue at a code address, whose lowest bit selects Thumb code on ARM
    pub fn enter_code(&mut self, target: u64) {
        let thumb = self.arch == Arch::Arm && target & 1 != 0;
        self.set_gpr(PC, target & !(thumb as u64));
        if self.arch == Arch::Arm { self.regs.set(MODE, thumb as u64); }
    }

    // Bytes of a siginfo in front of the ucontext
    const INFO_SIZE: u64 = 128;

    fn enter_handler(&mut self, signal: i32, action: Action) -> Result<(), EmuExit> {
        let thread = self.process.thread();
        let mask = thread.mask;
        let saved_mask = thread.saved_mask.take().unwrap_or(mask);
        let alt_stack = thread.alt_stack;
        thread.mask |= action.mask | if action.flags & SA_NODEFER == 0 { bit(signal) } else { 0 };
        if action.flags & SA_RESETHAND != 0 {
            self.process.actions[signal as usize].handler = SIG_DFL;
        }

        let layout = self.arch.signal_frame();
        let sp = self.sp();
        let top = match alt_stack {
            Some((base, size)) if action.flags & SA_ONSTACK != 0 && !(base..base + size).contains(&sp) => base + size,
            _ => sp.wrapping_sub(layout.red_zone),
        };
        let info = top.wrapping_sub(Self::INFO_SIZE + layout.size as u64) & !15;
        let frame = info + Self::INFO_SIZE;
        self.memory.write_from(VirtAddr(frame as usize), &vec![0; layout.size])?;
        self.write_signal_info(info, signal)?;
        self.write_stack_info(frame + layout.stack as u64, alt_stack)?;
        self.write_mask(frame + layout.mask as u64, saved_mask)?;
        for &(at, slot) in &layout.registers {
            self.write_fields(frame + at as u64, &[(layout.width, self.regs.get(slot))])?;
        }

        let trampoline = self.process.trampoline;
        let context = self.context();
        // The frame in memory keeps no record of undefined bits
        self.clear_taint();
        let abi = self.arch.abi();
        let arguments = [signal as u64, info, frame];
        for (&slot, &val) in abi.call_args.iter().zip(&arguments) { self.set_gpr(slot, val); }
        // x86 finds the return address on the stack, and the arguments of 32-bit
        // programs above it
        let (stack, after) = match self.arch {
            Arch::X86_64 => {
                self.write_words(info - 8, &[trampoline])?;
                (info - 8, info)
            }
            Arch::I386 => {
                self.write_words(info - 20, &[trampoline, arguments[0], arguments[1], arguments[2]])?;
                (info - 20, info - 16)
            }
            _ => (info, info),
        };
        if let Some(link) = abi.link { self.set_gpr(link, trampoline); }
        // Position-independent MIPS code expects its own address in t9
        if self.arch.is_mips() { self.set_gpr(25, action.handler); }
        // Handlers start with defined flags, and x86 clears the direction flag
        self.regs.set(CC_OP, 0);
        self.regs.set(EFLAGS, 0);
        self.set_gpr(abi.stack_pointer, stack);
        self.enter_code(action.handler);
        self.process.thread().handlers.push(Interrupted { stack: after, frame, context });
        Ok(())
    }

    // rt_sigreturn: restore the state that `enter_handler` saved. The handler
    // may have changed it, for example to continue elsewhere.
    pub fn leave_handler(&mut self) -> Result<(), EmuExit> {
        let sp = self.sp();
        // Handlers that ended with a jump left their entries behind
        let handlers = &mut self.process.thread().handlers;
        let Some(at) = handlers.iter().rposition(|h| h.stack == sp) else {
            return Err(EmuExit::Signal(11));
        };
        handlers.truncate(at + 1);
        let Interrupted { frame, context, .. } = handlers.pop().unwrap();
        let layout = self.arch.signal_frame();
        self.clear_taint();
        self.restore(*context);
        let mask = self.read_mask(frame + layout.mask as u64)?;
        self.process.thread().mask = mask;
        for &(at, slot) in &layout.registers {
            let val = self.read_uint(frame + at as u64, layout.width)?;
            if val != self.regs.get(slot) { self.set_gpr(slot, val); }
        }
        Ok(())
    }

    // kill, tkill and tgkill
    pub fn kill(&mut self, tid: Option<i32>, signal: i64) -> Result<i64, EmuExit> {
        if !(0..=64).contains(&signal) { return Ok(-EINVAL); }
        if let Some(tid) = tid {
            if self.process.find_thread(tid).is_none() { return Ok(-crate::files::ESRCH); }
        }
        if signal == 0 { return Ok(0); }
        let signal = signal as i32;
        if matches!(self.arch.signal(signal), SIGKILL | SIGSTOP) { return Err(EmuExit::Signal(signal)); }
        self.send_signal(tid, signal);
        Ok(0)
    }
}
