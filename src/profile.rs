// Where the time goes.
//
// Each thread has a clock that runs for one activity at a time. `scope` switches
// it to another activity until the returned guard goes away, so the activities add
// up to all the time of the thread, and whatever no scope covers shows up as
// "unaccounted". Cycles are those of the time stamp counter, which runs at a
// constant rate.
//
// Without `--profile`, a scope costs one predictable branch at either end.

use std::cell::{Cell, RefCell};
use std::collections::HashMap;
use std::sync::atomic::{AtomicU8, Ordering::Relaxed};
use std::sync::Mutex;

use crate::emu::Emulator;

macro_rules! activities {
    ($($name:ident $text:literal,)*) => {
        #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
        pub enum Activity { $($name),* }
        const ACTIVITIES: &[(Activity, &str)] = &[$((Activity::$name, $text)),*];
    };
}

activities! {
    Other "unaccounted",
    Translated "translated code",
    Vector "vector code",
    Helper "helpers",
    Evaluate "operations in Rust",
    SlowLoad "slow loads",
    SlowStore "slow stores",
    Forget "new stack frames",
    Undefined "interpreter: undefined bits",
    Trace "interpreter: tracing",
    TraceCode "tracing: translated code",
    Record "tracing: recording comparisons",
    Settle "tracing: sorting comparisons",
    TraceTranslate "tracing: translation",
    Retry "interpreter: access that failed",
    Budget "interpreter: end of the budget",
    Plain "interpreter: no translation",
    Engine "engine loop",
    Syscall "system calls",
    HeapCall "heap calls",
    Routine "memory and string functions",
    Event "events",
    Lift "lifting",
    Optimize "optimizing",
    Generate "register allocation and emission",
    Install "installing code",
    Graph "building graphs",
    Reset "reset",
    Mutate "mutation",
    Solve "solving comparisons",
    Corpus "corpus and coverage",
    Differ "register coverage",
}

const COUNT: usize = ACTIVITIES.len();

#[derive(Clone, Copy)]
pub enum Amount { Blocks, Instructions, Operations, Bytes, Graphs, Checks, OmittedChecks }

const AMOUNTS: usize = 7;

#[derive(Clone, Default)]
struct Totals {
    cycles: [u64; COUNT],
    entries: [u64; COUNT],
    instrs: [u64; COUNT],
    amounts: [u64; AMOUNTS],
    // Entries and cycles by place
    places: HashMap<(Activity, u64), (u64, u64)>,
}

struct Clock {
    since: Cell<u64>,
    cycles: [Cell<u64>; COUNT],
    entries: [Cell<u64>; COUNT],
    instrs: [Cell<u64>; COUNT],
    amounts: [Cell<u64>; AMOUNTS],
    places: RefCell<Option<HashMap<(Activity, u64), (u64, u64)>>>,
}

// Translated code, for the samples of the program counter
struct Code {
    start: u64,
    // Start of the code that runs rarely, and end of the whole
    cold: u64,
    end: u64,
    // Host offsets where guest instructions begin
    marks: Vec<(u32, u64)>,
    name: &'static str,
}

const SAMPLES: usize = 1 << 20;
static SAMPLE: [std::sync::atomic::AtomicU64; SAMPLES] = [const { std::sync::atomic::AtomicU64::new(0) }; SAMPLES];
static TAKEN: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
static CODE: Mutex<Vec<Code>> = Mutex::new(Vec::new());

// 0 without a profile, 1 for the summary, 2 to record places as well
static LEVEL: AtomicU8 = AtomicU8::new(0);
static TOTALS: Mutex<Option<Totals>> = Mutex::new(None);

thread_local! {
    // A signal handler reads this one. It has no destructor, so the first access
    // allocates nothing, not even in the middle of a `malloc`.
    static CURRENT: Cell<Activity> = const { Cell::new(Activity::Other) };
    static CLOCK: Clock = const { Clock {
        since: Cell::new(0),
        cycles: [const { Cell::new(0) }; COUNT],
        entries: [const { Cell::new(0) }; COUNT],
        instrs: [const { Cell::new(0) }; COUNT],
        amounts: [const { Cell::new(0) }; AMOUNTS],
        places: RefCell::new(None),
    } };
}

fn now() -> u64 { unsafe { std::arch::x86_64::_rdtsc() } }
fn add(cell: &Cell<u64>, val: u64) { cell.set(cell.get() + val); }

impl Clock {
    fn switch(&self, to: Activity) -> Activity {
        let now = now();
        let from = CURRENT.replace(to);
        add(&self.cycles[from as usize], now - self.since.replace(now));
        from
    }
}

pub fn enable(places: bool) {
    LEVEL.store(1 + places as u8, Relaxed);
    if places { start_sampling(); }
}

pub fn sampling() -> bool { LEVEL.load(Relaxed) > 1 }

// Remember where translated code lies. `marks` holds the host offsets where the
// guest instructions start.
pub fn code(start: u64, cold: usize, end: usize, marks: Vec<(u32, u64)>, name: &'static str) {
    CODE.lock().unwrap().push(Code { start, cold: start + cold as u64, end: start + end as u64, marks, name });
}

// Marks of translated code name the kind of a rare path with these numbers
const RARE: u64 = 1 << 63;
static RARE_KINDS: Mutex<Vec<&'static str>> = Mutex::new(Vec::new());

pub fn rare_kind(kind: &'static str) -> u64 {
    let mut kinds = RARE_KINDS.lock().unwrap();
    RARE | kinds.iter().position(|&k| k == kind).unwrap_or_else(|| {
        kinds.push(kind);
        kinds.len() - 1
    }) as u64
}

// Every 100 microseconds of processor time, the kernel interrupts a thread, and
// the handler notes where it was
fn start_sampling() {
    // glibc's layout, which differs from the kernel's
    #[repr(C)]
    struct SigAction { handler: usize, mask: [u64; 16], flags: i32, restorer: usize }
    #[repr(C)]
    struct Timer { interval: [i64; 2], value: [i64; 2] }
    extern "C" {
        fn sigaction(signal: i32, action: *const SigAction, old: *mut SigAction) -> i32;
        fn setitimer(which: i32, new: *const Timer, old: *mut Timer) -> i32;
    }
    extern "C" fn on_sample(_: i32, _: *mut u8, context: *mut u8) {
        // The program counter in the ucontext_t of x86-64 Linux
        let pc = unsafe { (context.add(168) as *const u64).read() };
        // The activity rides in the top byte
        let activity = CURRENT.get() as u64;
        let at = TAKEN.fetch_add(1, Relaxed);
        if at < SAMPLES { SAMPLE[at].store(pc | activity << 56, Relaxed); }
    }
    const SIGPROF: i32 = 27;
    const SA_SIGINFO: i32 = 4;
    const SA_RESTART: i32 = 0x1000_0000;
    const ITIMER_PROF: i32 = 2;
    let action = SigAction { handler: on_sample as *const () as usize, mask: [0; 16], flags: SA_SIGINFO | SA_RESTART, restorer: 0 };
    let timer = Timer { interval: [0, 100], value: [0, 100] };
    unsafe {
        sigaction(SIGPROF, &action, std::ptr::null_mut());
        setitimer(ITIMER_PROF, &timer, std::ptr::null_mut());
    }
}

// The file that holds a host address, with the address relative to the first
// mapping of the file, as its symbol table counts them
fn host_place(maps: &[(u64, u64, String)], pc: u64) -> (u64, &str) {
    let Some((_, _, path)) = maps.iter().find(|(start, end, _)| (*start..*end).contains(&pc)) else { return (pc, "?") };
    let base = maps.iter().find(|(_, _, p)| p == path).map_or(0, |(start, _, _)| *start);
    (pc - base, path)
}

fn host_maps() -> Vec<(u64, u64, String)> {
    let maps = std::fs::read_to_string("/proc/self/maps").unwrap_or_default();
    maps.lines().filter_map(|line| {
        let mut fields = line.split_whitespace();
        let (start, end) = fields.next()?.split_once('-')?;
        let path = fields.nth(4).unwrap_or("").to_string();
        Some((u64::from_str_radix(start, 16).ok()?, u64::from_str_radix(end, 16).ok()?, path))
    }).collect()
}

// Where the samples of the program counter fell
fn report_samples(emu: &Emulator) {
    let taken = TAKEN.load(Relaxed).min(SAMPLES);
    if taken == 0 { return; }
    let code = CODE.lock().unwrap();
    let mut order: Vec<usize> = (0..code.len()).collect();
    order.sort_by_key(|&i| code[i].start);
    let (mut host, mut kinds, mut places) = (0, HashMap::<&str, u64>::new(), HashMap::<(u64, bool), u64>::new());
    let mut rust = HashMap::<(u8, u64), u64>::new();
    for sample in &SAMPLE[..taken] {
        let (pc, activity) = (sample.load(Relaxed) & ((1 << 56) - 1), (sample.load(Relaxed) >> 56) as u8);
        // The latest code at an address wins, because the area gets reused
        let found = order.partition_point(|&i| code[i].start <= pc);
        let Some(code) = order[..found].iter().rev().map(|&i| &code[i]).take(64).filter(|c| pc < c.end).max_by_key(|c| c.start) else {
            host += 1;
            *rust.entry((activity, pc)).or_default() += 1;
            continue;
        };
        *kinds.entry(code.name).or_default() += 1;
        if code.marks.is_empty() { continue; }
        let offset = (pc - code.start) as u32;
        let mark = code.marks.partition_point(|&(at, _)| at <= offset).max(1) - 1;
        *places.entry((code.marks[mark].1, pc >= code.cold)).or_default() += 1;
    }
    let share = |n: u64| n as f64 * 100.0 / taken as f64;
    eprintln!("\n{taken} samples of the host's program counter: {:.1}% in Rust code", share(host));
    for (name, count) in kinds { eprintln!("{:6.2}%  {name}", share(count)); }
    // Offsets into the executable, for a later look with its symbol table
    if let Some(path) = std::env::var_os("NIGHTCRAWLER_SAMPLES") {
        let maps = host_maps();
        let text: String = rust.iter().map(|(&(activity, pc), count)| {
            let (offset, file) = host_place(&maps, pc);
            format!("{count} {offset:x} {}\t{file}\n", ACTIVITIES[activity as usize].1)
        }).collect();
        let _ = std::fs::write(path, text);
    }
    let mut places: Vec<_> = places.into_iter().collect();
    places.sort_by_key(|&(_, count)| std::cmp::Reverse(count));
    let rare: u64 = places.iter().filter(|&&((_, cold), _)| cold).map(|(_, count)| count).sum();
    eprintln!("{:6.2}%  of them on rare paths of translated code", share(rare));
    let kinds = RARE_KINDS.lock().unwrap();
    for &((pc, _), count) in places.iter().filter(|((pc, _), _)| pc & RARE != 0) {
        eprintln!("{:6.2}%    rare path: {}", share(count), kinds[(pc & !RARE) as usize]);
    }
    let places: Vec<_> = places.into_iter().filter(|((pc, _), _)| pc & RARE == 0).collect();
    for ((pc, cold), count) in places.into_iter().take(40) {
        let code = crate::lift::fetch(emu, pc, 4).map_or(String::new(), |code| format!("{code:08x}"));
        eprintln!("{:6.2}% {code:>10}  {}{}", share(count), emu.describe(pc), if cold { ", rare path" } else { "" });
    }
}

#[inline(always)]
pub fn enabled() -> bool { LEVEL.load(Relaxed) != 0 }

// Start the clock of this thread
pub fn begin() { CLOCK.with(|clock| clock.since.set(now())); }

#[must_use]
pub struct Scope {
    before: Option<Activity>,
    place: Option<(Activity, u64, u64)>,
}

#[inline(always)]
pub fn scope(activity: Activity) -> Scope {
    if !enabled() { return Scope { before: None, place: None }; }
    Scope { before: Some(open(activity)), place: None }
}

// The same for an activity at a certain address of the guest
#[inline(always)]
pub fn scope_at(activity: Activity, pc: u64) -> Scope {
    if !enabled() { return Scope { before: None, place: None }; }
    let place = (LEVEL.load(Relaxed) > 1).then(|| (activity, pc, now()));
    Scope { before: Some(open(activity)), place }
}

#[cold]
#[inline(never)]
fn open(activity: Activity) -> Activity {
    CLOCK.with(|clock| {
        add(&clock.entries[activity as usize], 1);
        clock.switch(activity)
    })
}

#[cold]
#[inline(never)]
fn close(before: Activity, place: Option<(Activity, u64, u64)>) {
    CLOCK.with(|clock| {
        clock.switch(before);
        let Some((activity, pc, start)) = place else { return };
        let mut places = clock.places.borrow_mut();
        let entry = places.get_or_insert_default().entry((activity, pc)).or_default();
        entry.0 += 1;
        entry.1 += clock.since.get() - start;
        // Nobody should pay for the map
        clock.since.set(now());
    });
}

impl Drop for Scope {
    #[inline(always)]
    fn drop(&mut self) {
        if let Some(before) = self.before { close(before, self.place); }
    }
}

// Instructions of the guest that ran under an activity
#[inline(always)]
pub fn instructions(activity: Activity, count: u64) {
    if enabled() { CLOCK.with(|clock| add(&clock.instrs[activity as usize], count)); }
}

pub fn amount(amount: Amount, count: u64) {
    if enabled() { CLOCK.with(|clock| add(&clock.amounts[amount as usize], count)); }
}

// Hand the numbers of this thread over
pub fn collect() {
    if !enabled() { return; }
    CLOCK.with(|clock| {
        clock.switch(CURRENT.get());
        let mut totals = TOTALS.lock().unwrap();
        let totals = totals.get_or_insert_default();
        let move_all = |to: &mut [u64], from: &[Cell<u64>]| for (to, from) in to.iter_mut().zip(from) { *to += from.replace(0); };
        move_all(&mut totals.cycles, &clock.cycles);
        move_all(&mut totals.entries, &clock.entries);
        move_all(&mut totals.instrs, &clock.instrs);
        move_all(&mut totals.amounts, &clock.amounts);
        for (key, (entries, cycles)) in clock.places.borrow_mut().take().unwrap_or_default() {
            let total = totals.places.entry(key).or_default();
            total.0 += entries;
            total.1 += cycles;
        }
        clock.since.set(now());
    });
}

// Cycles that a scope adds to the activity around it and to its own
fn price() -> f64 {
    const ROUNDS: u64 = 20_000;
    let start = now();
    for _ in 0..ROUNDS { let _scope = scope(Activity::Other); }
    (now() - start) as f64 / ROUNDS as f64
}

// Print everything that `collect` received. `emu` names places of the guest.
pub fn report(emu: &Emulator) {
    if !enabled() { return; }
    let Some(totals) = TOTALS.lock().unwrap().take() else { return };
    let all = totals.cycles.iter().sum::<u64>().max(1) as f64;
    let share = |cycles: u64| cycles as f64 * 100.0 / all;
    eprintln!("\nWhere {:.2} billion cycles went:", all / 1e9);
    eprintln!("{:>7} {:>14} {:>10} {:>16} {:>9}  activity", "share", "entries", "cycles", "instructions", "cycles");
    eprintln!("{:>7} {:>14} {:>10} {:>16} {:>9}", "", "", "per entry", "", "per inst.");
    let mut rows: Vec<_> = ACTIVITIES.iter().filter(|(a, _)| totals.cycles[*a as usize] > 0).collect();
    rows.sort_by_key(|(a, _)| std::cmp::Reverse(totals.cycles[*a as usize]));
    for &&(activity, name) in &rows {
        let i = activity as usize;
        let (cycles, entries, instrs) = (totals.cycles[i], totals.entries[i], totals.instrs[i]);
        let per = |count: u64| if count == 0 { String::new() } else { format!("{:.2}", cycles as f64 / count as f64) };
        let count = |n: u64| if n == 0 { String::new() } else { n.to_string() };
        eprintln!("{:6.2}% {:>14} {:>10} {:>16} {:>9}  {name}", share(cycles), count(entries), per(entries), count(instrs), per(instrs));
    }
    let [blocks, instrs, ops, bytes, graphs, checks, omitted] = totals.amounts;
    if blocks > 0 {
        eprintln!("Translated {blocks} blocks: {instrs} instructions, {ops} operations, {bytes} bytes, {:.1} bytes per instruction",
            bytes as f64 / instrs.max(1) as f64);
    }
    if graphs > 0 {
        eprintln!("Built {graphs} graphs");
    }
    if checks + omitted > 0 {
        eprintln!("Memory checks: {checks} emitted, {omitted} omitted ({:.1}%)",
            omitted as f64 * 100.0 / (checks + omitted) as f64);
    }
    let scopes: u64 = totals.entries.iter().sum();
    eprintln!("The clock itself took about {:.1}% of the time", scopes as f64 * price() * 100.0 / all);

    report_samples(emu);
    let mut places: Vec<_> = totals.places.iter().collect();
    places.sort_by_key(|(_, (_, cycles))| std::cmp::Reverse(*cycles));
    let shown = std::env::var("NIGHTCRAWLER_PLACES").ok().and_then(|n| n.parse().ok()).unwrap_or(40);
    for (&(activity, pc), &(entries, cycles)) in places.iter().take(shown) {
        let name = ACTIVITIES[activity as usize].1;
        let code = crate::lift::fetch(emu, pc, 4).map_or(String::new(), |code| format!("{code:08x}"));
        eprintln!("{:6.2}% {entries:>14} {:>10.1} {code:>10}  {name} at {}", share(cycles), cycles as f64 / entries as f64, emu.describe(pc));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn scopes_share_the_time_out() {
        enable(false);
        begin();
        {
            let _outer = scope(Activity::Reset);
            let _inner = scope(Activity::Lift);
            std::hint::black_box((0..1000).sum::<u64>());
        }
        CLOCK.with(|clock| {
            assert_eq!(CURRENT.get(), Activity::Other);
            assert_eq!([Activity::Reset, Activity::Lift].map(|a| clock.entries[a as usize].get()), [1, 1]);
            assert!(clock.cycles[Activity::Lift as usize].get() > 0);
        });
    }
}
