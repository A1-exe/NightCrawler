// The fuzzing loop. Worker threads share one snapshot, one corpus and one record
// of covered edges.
//
// A worker picks an input, changes it at random and runs the program. An input
// that reaches new code joins the corpus, after the worker cut away every part
// that does not matter. The worker then repeats the run with tracing, and tries
// to satisfy each comparison that the program made.

use std::collections::{HashMap, HashSet, VecDeque};
use std::mem::Discriminant;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, AtomicUsize, Ordering::Relaxed};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::{Duration, Instant};

use crate::coverage::{Coverage, Mode, Seen, EDGE_FACTOR};
use crate::emu::{EmuExit, EngineKind, Emulator};
use crate::jit::group::{Group, LANES};
use crate::mutate::{dictionary, mutate, solve, tokens, Source};
use crate::pace::{Cost, Pace};
use crate::profile::{self, Activity};
use crate::state::SLOTS;
use crate::harness::{Harness, Placement};
use crate::hash::FastMap;
use crate::{fail, run_guest, settle, Options};
use nightcrawler::{rdstc, set_thread_affinity, Rng};

const STATS_INTERVAL: Duration = Duration::from_millis(100);

// Mutations of an input before the worker picks another one
const ROUNDS: usize = 64;
// Extra runs that a worker spends to shorten an input for the corpus, and an
// input that a person will look at
const CORPUS_TRIMS: usize = 32;
const FAULT_TRIMS: usize = 256;
// Tokens that the workers collect
const MAX_TOKENS: usize = 1024;
// Steps of a chain of solved inputs that each satisfy one more comparison, the
// solved inputs that a worker traces at each step to find the next one, and
// those of them that may aim at one comparison
const MAX_CHAIN: usize = 64;
const MAX_PROBES: usize = 24;
const PROBES_PER_PAIR: usize = 8;
// Probes run in translated code of their own, which logs every comparison and
// takes three to four times as long per instruction as the main code. Their
// instructions stay below this share of all the instructions of a worker,
// beyond an allowance for the start. Each probe counts as a case, so this share
// costs a program that the solver cannot help, such as SimpleCmpTest, up to 142
// cases more than a 2,048th plus 100,000 did (see docs/roadmap.md).
const PROBE_SHARE: u64 = 512;
const PROBE_ALLOWANCE: u64 = 400_000;
// Cases that ran out of instructions and that a session reports. A slow program
// may run out in many places, so only the first few count.
const MAX_TIMEOUTS: usize = 8;

// Instructions that a case may run for, as a multiple of the slowest input in
// the corpus, and the bounds of that limit
const BUDGET_FACTOR: u64 = 50;
const MIN_BUDGET: u64 = 1_000_000;
const MAX_BUDGET: u64 = 1_000_000_000;

#[derive(Default)]
struct Stats {
    cases: u64,
    // Cases that ran in groups
    grouped: u64,
    crashes: u64,
    // Cases that used uninitialized memory. They do not count as crashes,
    // because the program may be correct.
    uninits: u64,
    // Cases that hit the instruction limit
    timeouts: u64,

    // Processor cycles: all of them, those that reset the guest and those that
    // ran it
    cycles: u64,
    reset_cycles: u64,
    run_cycles: u64,

    instrs: u64,
}

impl Stats {
    fn merge(&mut self, other: &Stats) {
        self.cases += other.cases;
        self.grouped += other.grouped;
        self.crashes += other.crashes;
        self.uninits += other.uninits;
        self.timeouts += other.timeouts;
        self.cycles += other.cycles;
        self.reset_cycles += other.reset_cycles;
        self.run_cycles += other.run_cycles;
        self.instrs += other.instrs;
    }
}

// An input of the corpus
struct Entry {
    data: Vec<u8>,
    // Instructions times length, the price of every mutation
    cost: u64,
    // Edges for which this is the cheapest input
    wins: AtomicU32,
}

#[derive(Default)]
struct Corpus {
    entries: Vec<Arc<Entry>>,
    // Cheapest input for each edge
    best: HashMap<usize, Arc<Entry>>,
    tokens: Vec<Arc<Vec<u8>>>,
    known_tokens: HashSet<Vec<u8>>,
    // Tokens from the user's dictionary, which come first in `tokens` and do
    // not count against the limit
    given_tokens: usize,
    // Hashes of inputs that came from disk or went there
    saved: HashSet<u64>,
}

// Kind and code address of a fault
// Kind, signal number and code address of a fault. Different signals at one
// place count as different faults.
type FaultKey = (Discriminant<EmuExit>, i32, u64);

struct Session {
    base: Emulator,
    placement: Placement,
    stats: Mutex<Stats>,
    // Cases that the workers have claimed so far
    started: AtomicU64,
    limit: u64,
    seen: Seen,
    corpus: Mutex<Corpus>,
    // Number of entries and tokens, so that workers notice new ones
    corpus_size: AtomicUsize,
    token_count: AtomicUsize,
    // Inputs to try first
    seeds: Mutex<VecDeque<Vec<u8>>>,
    faults: Mutex<HashSet<FaultKey>>,
    // Timeouts among them
    timeouts: AtomicUsize,
    // Instructions that a case may use, and whether the user chose the number
    budget: AtomicU64,
    fixed_budget: bool,
    max_len: usize,
    output: Option<PathBuf>,
    // Whether a write to the output directory failed
    disk_failed: AtomicBool,
}

// Read every file of a directory, in the order of their names
fn read_inputs(dir: &Path, max_len: usize) -> std::io::Result<Vec<Vec<u8>>> {
    let mut paths: Vec<PathBuf> = std::fs::read_dir(dir)?.map(|e| Ok(e?.path())).collect::<std::io::Result<_>>()?;
    paths.retain(|path| path.is_file());
    paths.sort();
    paths.iter().map(|path| {
        let mut data = std::fs::read(path)?;
        data.truncate(max_len);
        Ok(data)
    }).collect()
}

// FNV-1a, which names the files of the corpus
fn hash(data: &[u8]) -> u64 {
    data.iter().fold(0xcbf2_9ce4_8422_2325, |acc, &byte| (acc ^ byte as u64).wrapping_mul(0x0100_0000_01b3))
}

pub fn fuzz(mut base: Emulator, harness: &Harness, opts: &Options) {
    // No instruction before the snapshot depends on the input, so every case can
    // start from there
    let placement = harness.reach(&mut base, |emu, fault| {
        println!("Before the snapshot: {} at pc {}", fault.describe(emu.arch), emu.location());
    }).unwrap_or_else(|e| fail(e));
    println!("Snapshot taken after {} instructions at pc {}", base.instret, base.location());
    if let Err(exit) = placement.place(&mut base.fork(), &vec![b'A'; opts.max_len]) {
        fail(format!("an input of {} bytes does not fit: {exit:x?}. Lower --max-len", opts.max_len));
    }

    let mut seeds = Vec::new();
    let mut saved = HashSet::new();
    if let Some(output) = &opts.output {
        for dir in ["corpus", "faults"] {
            let dir = output.join(dir);
            if let Err(e) = std::fs::create_dir_all(&dir) { fail(format!("Cannot create {}: {e}", dir.display())); }
        }
        seeds = read_inputs(&output.join("corpus"), opts.max_len).unwrap_or_else(|e| fail(format!("Cannot read the corpus: {e}")));
        saved = seeds.iter().map(|seed| hash(seed)).collect();
    }
    if let Some(dir) = &opts.corpus {
        seeds.extend(read_inputs(dir, opts.max_len).unwrap_or_else(|e| fail(format!("Cannot read {}: {e}", dir.display()))));
    }
    let mut corpus = Corpus { saved, ..Corpus::default() };
    if let Some(path) = &opts.dictionary {
        let text = std::fs::read(path).unwrap_or_else(|e| fail(format!("Cannot read {}: {e}", path.display())));
        for token in dictionary(&text).unwrap_or_else(|e| fail(format!("{}: {e}", path.display()))) {
            if !token.is_empty() && corpus.known_tokens.insert(token.clone()) { corpus.tokens.push(Arc::new(token)); }
        }
        corpus.given_tokens = corpus.tokens.len();
        println!("Loaded {} tokens", corpus.given_tokens);
    }
    let seed = opts.seed.unwrap_or_else(rdstc);
    if seeds.is_empty() {
        let mut rng = Rng::new_with_seed(seed | 1);
        seeds.push(Vec::new());
        seeds.push((0..opts.max_len.min(64)).map(|_| rng.rng() as u8).collect());
    } else {
        println!("Loaded {} inputs", seeds.len());
    }

    let session = Arc::new(Session {
        base,
        placement,
        stats: Mutex::default(),
        started: AtomicU64::new(0),
        limit: opts.cases,
        seen: Seen::new(),
        token_count: AtomicUsize::new(corpus.tokens.len()),
        corpus: Mutex::new(corpus),
        corpus_size: AtomicUsize::new(0),
        seeds: Mutex::new(seeds.into()),
        faults: Mutex::default(),
        timeouts: AtomicUsize::new(0),
        budget: AtomicU64::new(opts.max_instrs.unwrap_or(MAX_BUDGET)),
        fixed_budget: opts.max_instrs.is_some(),
        max_len: opts.max_len,
        output: opts.output.clone(),
        disk_failed: AtomicBool::new(false),
    });
    let start = Instant::now();
    let threads: Vec<_> = opts.cores.iter().copied().enumerate().map(|(id, core)| {
        let session = session.clone();
        std::thread::spawn(move || {
            // Fuzzing still works if the host refuses to pin the thread
            if set_thread_affinity(core).is_err() { eprintln!("nightcrawler: Cannot pin a worker to core {core}"); }
            profile::begin();
            Worker::new(&session, seed ^ (id as u64).wrapping_mul(EDGE_FACTOR)).work();
            profile::collect();
            Instant::now()
        })
    }).collect();

    while !threads.iter().all(|t| t.is_finished()) {
        session.print_stats(start.elapsed().as_secs_f64());
        for _ in 0..10 {
            if threads.iter().all(|t| t.is_finished()) { break; }
            std::thread::sleep(Duration::from_millis(100));
        }
    }
    // The last line counts up to the end of the last worker, not to the next
    // look at the clock, so short sessions measure their speed exactly
    let end = threads.into_iter().filter_map(|t| t.join().ok()).max().unwrap_or_else(Instant::now);
    session.print_stats((end - start).as_secs_f64());
    profile::report(&session.base);
}

impl Session {
    // Reserve one case, unless `limit` cases have started
    fn claim(&self) -> bool {
        self.started.try_update(Relaxed, Relaxed, |n| (n < self.limit).then(|| n + 1)).is_ok()
    }

    fn print_stats(&self, elapsed: f64) {
        let stats = self.stats.lock().unwrap();
        let total_cycles = stats.cycles.max(1) as f64;
        let groups = if matches!(self.base.engine, EngineKind::Auto | EngineKind::Vector | EngineKind::VerifyVector) {
            format!(" | groups {:3.0}%", 100.0 * stats.grouped as f64 / stats.cases.max(1) as f64)
        } else {
            String::new()
        };
        println!("[{:10.6}] cases {:6} | crashes {:6} | uninit {:6} | timeouts {:4} \
            | corpus {:5} | edges {:5} | faults {:3} \
            | fcps {:8.2} | reset {:6.2} | run {:6.2} \
            | {:8.2} inst/s{groups}",
            elapsed, stats.cases, stats.crashes, stats.uninits, stats.timeouts,
            self.corpus_size.load(Relaxed), self.seen.count(), self.faults.lock().unwrap().len(),
            stats.cases as f64 / elapsed,
            stats.reset_cycles as f64 / total_cycles,
            stats.run_cycles as f64 / total_cycles,
            stats.instrs as f64 / elapsed,
        );
    }

    // Write one file below the output directory. A full disk must not end the
    // session, so a failure only draws one message.
    fn save(&self, name: &str, data: &[u8]) -> Option<PathBuf> {
        let path = self.output.as_ref()?.join(name);
        match std::fs::write(&path, data) {
            Ok(()) => Some(path),
            Err(e) => {
                if !self.disk_failed.swap(true, Relaxed) {
                    eprintln!("nightcrawler: Cannot write {}: {e}", path.display());
                }
                None
            }
        }
    }
}

// A fault that no case caused before
struct Fault {
    key: FaultKey,
    kind: String,
    description: String,
}

// What one run did. Its coverage stays in the lane until the next run.
struct Run {
    exit: EmuExit,
    // Whether it used uninitialized memory
    uninit: bool,
    // Every fault of the run, and those that this worker did not know before
    keys: Vec<FaultKey>,
    faults: Vec<Fault>,
    instrs: u64,
}

impl Run {
    fn ended(&self) -> bool { is_normal(&self.exit) }
}

// Whether a case ended as the program or the harness wanted
fn is_normal(exit: &EmuExit) -> bool { matches!(exit, EmuExit::Exit(_) | EmuExit::Arrived) }

// Coverage that no input reached before
struct Found {
    signature: u64,
    edges: Vec<(usize, u8)>,
}

impl Found {
    fn new(coverage: &Coverage) -> Self {
        Self { signature: coverage.signature(), edges: coverage.edges().collect() }
    }
}

// Next attempt to shorten an input: cut out the `size` bytes in front of `end`
#[derive(Clone)]
struct Cut {
    data: Vec<u8>,
    size: usize,
    end: usize,
}

impl Cut {
    fn new(data: &[u8]) -> Self {
        // It starts at the end, where most of the unused bytes lie
        Self { data: data.to_vec(), size: data.len().next_power_of_two() / 2, end: data.len() }
    }

    fn finished(&self) -> bool { self.size == 0 || self.data.is_empty() }

    // The input without the part
    fn candidate(&self) -> Vec<u8> {
        [&self.data[..self.end.saturating_sub(self.size)], &self.data[self.end..]].concat()
    }

    fn next(&self, accepted: bool) -> Self {
        let data = if accepted { self.candidate() } else { self.data.clone() };
        match self.end.saturating_sub(self.size) {
            0 => Self { end: data.len(), size: self.size / 2, data },
            end => Self { end, size: self.size, data },
        }
    }
}

// One attempt, and the places in a plan of those that follow a rejection and an
// acceptance
struct Step {
    cut: Cut,
    input: Vec<u8>,
    next: [Option<usize>; 2],
}

// Predict the attempts that follow `cut`, for one group. `odds` is the
// probability that an attempt succeeds. The most likely attempts come first.
fn plan(cut: Cut, count: usize, odds: f64) -> Vec<Step> {
    let mut steps: Vec<Step> = Vec::new();
    // Probability, preceding step with its result, attempt
    let mut open: Vec<(f64, Option<(usize, bool)>, Cut)> = vec![(1.0, None, cut)];
    while steps.len() < count {
        open.retain(|(_, _, cut)| !cut.finished());
        let Some(best) = (0..open.len()).reduce(|a, b| if open[b].0 > open[a].0 { b } else { a }) else { break };
        let (chance, before, cut) = open.swap_remove(best);
        if let Some((step, accepted)) = before { steps[step].next[accepted as usize] = Some(steps.len()); }
        for (accepted, odds) in [(false, 1.0 - odds), (true, odds)] {
            open.push((chance * odds, Some((steps.len(), accepted)), cut.next(accepted)));
        }
        steps.push(Step { input: cut.candidate(), cut, next: [None; 2] });
    }
    steps
}

// The case limit is exhausted
struct Finished;

// The cases of a worker by their source. Those that solve comparisons differ in a
// few bytes, so their lanes stay together for longer than those of mutated inputs.
#[derive(Clone, Copy)]
enum Work {
    Mutate,
    Solve,
}

struct Worker<'a> {
    session: &'a Session,
    emu: Emulator,
    // Exists from the first case that runs in a group on
    group: Option<Group>,
    // Whether the next cases run in groups, and what decides that for each kind
    // of `Work`
    grouped: bool,
    paces: Option<[Pace; 2]>,
    // Instructions of all cases so far
    executed: u64,
    // Instructions that probes took
    probed: u64,
    rng: Rng,
    stats: Stats,
    batch_start: u64,
    last_report: Instant,

    // Local view of the corpus
    entries: Vec<Arc<Entry>>,
    tokens: Vec<Arc<Vec<u8>>>,
    // Entries whose comparisons this worker still has to examine
    fresh: Vec<Arc<Entry>>,
    // Faults that this worker need not look up in the session
    known_faults: HashSet<FaultKey>,
    // Recent attempts to shorten an input, and how many of them succeeded
    cuts: [u32; 2],
}

impl<'a> Worker<'a> {
    fn new(session: &'a Session, seed: u64) -> Self {
        let engine = session.base.engine;
        Self {
            session,
            emu: session.base.fork(),
            grouped: matches!(engine, EngineKind::Vector | EngineKind::VerifyVector),
            group: None,
            paces: (engine == EngineKind::Auto).then(|| [Pace::new(), Pace::new()]),
            executed: 0,
            probed: 0,
            // The generator cannot leave a state of zero
            rng: Rng::new_with_seed(if seed == 0 { 1 } else { seed }),
            stats: Stats::default(),
            batch_start: rdstc(),
            last_report: Instant::now(),
            entries: Vec::new(),
            tokens: Vec::new(),
            fresh: Vec::new(),
            known_faults: HashSet::new(),
            cuts: [0; 2],
        }
    }

    fn work(&mut self) {
        let _: Result<(), Finished> = self.fuzz();
        self.flush_stats();
    }

    fn fuzz(&mut self) -> Result<(), Finished> {
        loop {
            let seed = self.session.seeds.lock().unwrap().pop_front();
            let Some(seed) = seed else { break };
            self.try_input(&seed)?;
        }
        let mut input = Vec::new();
        let mut inputs: [Vec<u8>; LANES] = std::array::from_fn(|_| Vec::new());
        loop {
            // Examining an entry takes many runs, so it alternates with mutation
            if let Some(entry) = self.fresh.pop() { self.examine(&entry)?; }
            self.update_corpus();
            let (Some(entry), Some(other)) = (self.pick(), self.pick()) else {
                // Every seed failed, so start from nothing
                input.clear();
                mutate(&mut input, &mut self.rng, &[], &[], self.session.max_len);
                self.try_input(&input)?;
                continue;
            };
            const { assert!(ROUNDS % LANES == 0) };
            self.paced(Work::Mutate, |worker| {
                for _ in 0..ROUNDS / LANES {
                    for slot in &mut inputs {
                        slot.clone_from(&entry.data);
                        let _scope = profile::scope(Activity::Mutate);
                        mutate(slot, &mut worker.rng, &other.data, &worker.tokens, worker.session.max_len);
                    }
                    worker.try_group(&inputs)?;
                }
                Ok(())
            })?;
        }
    }

    // Run some cases the way that suits this kind of work
    fn paced(&mut self, work: Work, cases: impl FnOnce(&mut Self) -> Result<(), Finished>) -> Result<(), Finished> {
        if let Some(paces) = &self.paces { self.grouped = paces[work as usize].grouped; }
        let (start, executed) = (rdstc(), self.executed);
        cases(self)?;
        let cost = Cost { cycles: rdstc() - start, instrs: self.executed - executed };
        if let Some(paces) = &mut self.paces { paces[work as usize].record(cost); }
        Ok(())
    }

    // Copy what other workers added to the shared corpus
    fn update_corpus(&mut self) {
        let _scope = profile::scope(Activity::Corpus);
        let session = self.session;
        if self.entries.len() != session.corpus_size.load(Relaxed) || self.tokens.len() != session.token_count.load(Relaxed) {
            let corpus = session.corpus.lock().unwrap();
            self.entries.extend_from_slice(&corpus.entries[self.entries.len()..]);
            self.tokens.extend_from_slice(&corpus.tokens[self.tokens.len()..]);
        }
    }

    // Choose an input, usually one that is the cheapest way to some edge
    fn pick(&mut self) -> Option<Arc<Entry>> {
        let _scope = profile::scope(Activity::Corpus);
        if self.entries.is_empty() { return None; }
        loop {
            let entry = &self.entries[(self.rng.rng() >> 8) % self.entries.len()];
            if entry.wins.load(Relaxed) > 0 || (self.rng.rng() >> 8) % 16 == 0 {
                return Some(entry.clone());
            }
        }
    }

    // Run the program on `input`. The guest keeps its final state until the next
    // run, for a look at its coverage.
    fn execute(&mut self, input: &[u8], mode: Mode) -> Result<Run, Finished> {
        if !self.session.claim() { return Err(Finished); }
        let run = self.run_single(input, mode);
        self.count(&run);
        Ok(run)
    }

    fn run_single(&mut self, input: &[u8], mode: Mode) -> Run {
        if mode == Mode::Trace && self.session.base.engine == EngineKind::VerifyTrace {
            return self.verify_trace(input);
        }
        self.run_once(input, mode)
    }

    fn run_once(&mut self, input: &[u8], mode: Mode) -> Run {
        let session = self.session;
        let reset_start = rdstc();
        self.emu.reset(&session.base);
        let run_start = rdstc();
        self.emu.coverage.mode = mode;
        self.emu.instret_limit = session.base.instret.saturating_add(session.budget.load(Relaxed));
        session.placement.place(&mut self.emu, input).expect("a longer input fitted before");

        let mut watch = Watch::new(&self.known_faults);
        let exit = run_guest(&mut self.emu, |_| false, |emu, fault| watch.uninit(emu, fault));
        let run = watch.finish(&self.emu, exit, &session.base);
        self.stats.reset_cycles += run_start - reset_start;
        self.stats.run_cycles += rdstc() - run_start;
        run
    }

    // Trace an input in translated code and then in the interpreter, and stop
    // the fuzzer if the two disagree on the comparisons, buffers, values that
    // held, edges, exit or final registers. Both runs must also record what the
    // earlier way of recording would have.
    fn verify_trace(&mut self, input: &[u8]) -> Run {
        self.emu.coverage.reference.get_or_insert_with(Box::default);
        let mut seen = Vec::new();
        for interpreted in [false, true] {
            self.emu.trace_interpreted = interpreted;
            let run = self.run_once(input, Mode::Trace);
            let engine = if interpreted { "interpreter" } else { "translated code" };
            if let Some(what) = self.emu.coverage.differs_from_reference() {
                eprintln!("verify-trace: {engine} recorded a different {what}, input {input:02x?}");
                std::process::exit(1);
            }
            let mut held: Vec<(u64, u64)> = self.emu.coverage.held().iter().map(|(&value, &count)| (value, count)).collect();
            let coverage = &self.emu.coverage;
            held.sort_unstable();
            let mut edges: Vec<(usize, u8)> = coverage.edges().collect();
            edges.sort_unstable();
            seen.push((run.exit.clone(), self.emu.instret, coverage.settled().to_vec(), coverage.strings.clone(),
                held, edges, self.emu.regs.save()));
            if !interpreted { continue; }

            let (got, expected) = (&seen[0], &seen[1]);
            let what = if got.0 != expected.0 {
                format!("exit {:?} != {:?}", got.0, expected.0)
            } else if got.1 != expected.1 {
                format!("instret {} != {}", got.1, expected.1)
            } else if let Some(at) = (0..got.2.len().max(expected.2.len())).find(|&i| got.2.get(i) != expected.2.get(i)) {
                format!("comparison {at} is {:x?} != {:x?}", got.2.get(at), expected.2.get(at))
            } else if got.3 != expected.3 {
                format!("strings {:x?} != {:x?}", got.3, expected.3)
            } else if got.4 != expected.4 {
                let at = (0..got.4.len().max(expected.4.len())).find(|&i| got.4.get(i) != expected.4.get(i)).unwrap();
                format!("held value {at} is {:x?} != {:x?}", got.4.get(at), expected.4.get(at))
            } else if got.5 != expected.5 {
                let at = (0..got.5.len().max(expected.5.len())).find(|&i| got.5.get(i) != expected.5.get(i)).unwrap();
                format!("edge {at} is {:x?} != {:x?}", got.5.get(at), expected.5.get(at))
            } else if let Some(slot) = (0..got.6.len()).find(|&s| got.6[s] != expected.6[s]) {
                format!("slot {slot} holds {:#x} != {:#x}", got.6[slot], expected.6[slot])
            } else {
                return run;
            };
            eprintln!("verify-trace mismatch, translated code against the interpreter, input {input:02x?}: {what}");
            std::process::exit(1);
        }
        unreachable!()
    }

    // Run up to LANES inputs as a group. Lanes without an input repeat the last
    // one, and their results do not count.
    fn run_group(&mut self, inputs: &[&[u8]]) -> Vec<Run> {
        let session = self.session;
        let limit = session.base.instret.saturating_add(session.budget.load(Relaxed));
        let group = self.group.get_or_insert_with(|| Group::new(&session.base));
        let reset_start = rdstc();
        group.reset(&session.base);
        let run_start = rdstc();
        for (at, lane) in group.lanes.iter_mut().enumerate() {
            lane.coverage.mode = Mode::Edges;
            lane.instret_limit = limit;
            session.placement.place(lane, inputs[at.min(inputs.len() - 1)]).expect("a longer input fitted before");
        }

        let mut watches: [Watch; LANES] = std::array::from_fn(|_| Watch::new(&self.known_faults));
        let exits = group.run(|lane, emu, exit| {
            settle(emu, exit, |_| false, |emu, fault| watches[lane].uninit(emu, fault))
        });
        let runs = watches.into_iter().zip(&group.lanes).zip(&exits).take(inputs.len())
            .map(|((watch, emu), exit)| watch.finish(emu, exit.clone(), &session.base)).collect();
        self.stats.reset_cycles += run_start - reset_start;
        self.stats.run_cycles += rdstc() - run_start;
        if session.base.engine == EngineKind::VerifyVector {
            self.verify_group(inputs, &exits, limit);
        }
        runs
    }

    // Add a run to the statistics
    fn count(&mut self, run: &Run) {
        self.stats.cases += 1;
        self.stats.crashes += !(run.ended() || run.exit == EmuExit::Timeout) as u64;
        self.stats.uninits += run.uninit as u64;
        self.stats.timeouts += (run.exit == EmuExit::Timeout) as u64;
        self.stats.instrs += run.instrs;
        self.executed += run.instrs;
        if self.last_report.elapsed() >= STATS_INTERVAL { self.flush_stats(); }
    }

    // Those faults of a run that no case caused before
    fn new_faults(&mut self, run: &mut Run) -> Vec<Fault> {
        let mut faults = std::mem::take(&mut run.faults);
        faults.retain(|fault| self.known_faults.insert(fault.key) && self.session.faults.lock().unwrap().insert(fault.key));
        faults.retain(|fault| fault.key.0 != timeout() || self.session.timeouts.fetch_add(1, Relaxed) < MAX_TIMEOUTS);
        faults
    }

    // Run an input, and keep it if it found something
    fn try_input(&mut self, input: &[u8]) -> Result<(), Finished> {
        let mut run = self.execute(input, Mode::Edges)?;
        let found = {
            let _scope = profile::scope(Activity::Corpus);
            let coverage = &self.emu.coverage;
            (run.ended() && self.session.seen.lacks(coverage)).then(|| Found::new(coverage))
        };
        self.learn(input, &mut run, found)
    }

    // Run several inputs together, then process them in order. The result matches
    // running them one after another, so a run counts only when its turn comes.
    fn try_group(&mut self, inputs: &[Vec<u8>]) -> Result<(), Finished> {
        if !self.grouped || inputs.len() < 2 {
            for input in inputs { self.try_input(input)?; }
            return Ok(());
        }
        let session = self.session;
        let budget = session.budget.load(Relaxed);
        let refs: Vec<&[u8]> = inputs.iter().map(|input| &input[..]).collect();
        let mut runs = self.run_group(&refs);
        // The next group overwrites the coverage, so take it out first
        let found: Vec<_> = {
            let _scope = profile::scope(Activity::Corpus);
            let coverage = self.group.as_ref().unwrap().coverage();
            let new = session.seen.lacks_group(&coverage);
            runs.iter().zip(coverage).zip(new)
                .map(|((run, coverage), new)| (run.ended() && new).then(|| Found::new(coverage)))
                .collect()
        };
        for ((input, run), found) in inputs.iter().zip(&mut runs).zip(found) {
            if run.exit == EmuExit::Timeout && session.budget.load(Relaxed) > budget {
                // An input before this one raised the limit
                self.try_input(input)?;
                continue;
            }
            if !session.claim() { return Err(Finished); }
            self.stats.grouped += 1;
            self.count(run);
            self.learn(input, run, found)?;
        }
        Ok(())
    }

    // Keep an input with new coverage, and report the new faults of its run
    fn learn(&mut self, input: &[u8], run: &mut Run, found: Option<Found>) -> Result<(), Finished> {
        let faults = self.new_faults(run);
        if let Some(found) = found.filter(|found| self.session.seen.add(&found.edges)) {
            let _scope = profile::scope(Activity::Corpus);
            self.add_entry(input, run.instrs, found)?;
        }
        for fault in faults { self.report(fault, input)?; }
        Ok(())
    }

    // Repeat every lane's input on the single emulator and stop on any mismatch
    fn verify_group(&mut self, inputs: &[&[u8]], exits: &[EmuExit; LANES], limit: u64) {
        let session = self.session;
        for lane in 0..inputs.len() {
            self.emu.reset(&session.base);
            self.emu.coverage.mode = Mode::Edges;
            self.emu.instret_limit = limit;
            session.placement.place(&mut self.emu, inputs[lane]).expect("a longer input fitted before");
            let expected_exit = run_guest(&mut self.emu, |_| false, |_, _| {});

            let got = &self.group.as_ref().unwrap().lanes[lane];
            let expected = &self.emu;
            let mut diff = None;
            if exits[lane] != expected_exit {
                diff = Some(format!("exit {:?} != {:?}", exits[lane], expected_exit));
            } else if got.instret != expected.instret {
                diff = Some(format!("instret {} != {}", got.instret, expected.instret));
            } else {
                let (got_regs, exp_regs) = (got.regs.save(), expected.regs.save());
                if let Some(slot) = (0..got_regs.len()).find(|&s| got_regs[s] != exp_regs[s]) {
                    diff = Some(format!("slot {slot} holds {:#x} != {:#x}", got_regs[slot], exp_regs[slot]));
                } else if let Some(at) = got.memory.first_difference(&expected.memory) {
                    diff = Some(format!("memory differs at {at:#x}"));
                } else if let Some(slot) = (0..SLOTS).find(|&s| got.taint.get(s) != expected.taint.get(s)) {
                    diff = Some(format!("taint of slot {slot} is {:#x} != {:#x}", got.taint.get(slot), expected.taint.get(slot)));
                } else if got.taint.live().1 != expected.taint.live().1 {
                    diff = Some(format!("vector taint is {:#x} != {:#x}", got.taint.live().1, expected.taint.live().1));
                } else {
                    let (got_sig, exp_sig) = (got.coverage.signature(), expected.coverage.signature());
                    if got_sig != exp_sig {
                        diff = Some(format!("coverage signature {got_sig:#x} != {exp_sig:#x}"));
                    }
                }
            }
            if let Some(what) = diff {
                eprintln!("verify-vector mismatch on lane {lane}, input {:02x?}: {what}", &inputs[lane]);
                std::process::exit(1);
            }
        }
    }

    // Add an input to the corpus after a run of `instrs` instructions
    fn add_entry(&mut self, input: &[u8], instrs: u64, found: Found) -> Result<(), Finished> {
        let (data, instrs) = self.shorten(input, instrs, CORPUS_TRIMS, |coverage, _| coverage.signature() == found.signature)?;
        let entry = Arc::new(Entry { cost: instrs.saturating_mul(data.len() as u64 + 16), data, wins: AtomicU32::new(0) });

        let session = self.session;
        if !session.fixed_budget {
            // Grow the limit with the slowest input, starting from the first one
            let budget = instrs.saturating_mul(BUDGET_FACTOR).clamp(MIN_BUDGET, MAX_BUDGET);
            let _ = session.budget.try_update(Relaxed, Relaxed, |old| {
                Some(if old == MAX_BUDGET { budget } else { old.max(budget) })
            });
        }
        let name = hash(&entry.data);
        let mut corpus = session.corpus.lock().unwrap();
        // An equal signature stands for equal edges
        for (edge, _) in found.edges {
            let best = corpus.best.get(&edge);
            if best.is_none_or(|best| entry.cost < best.cost) {
                if let Some(best) = best { best.wins.fetch_sub(1, Relaxed); }
                entry.wins.fetch_add(1, Relaxed);
                corpus.best.insert(edge, entry.clone());
            }
        }
        corpus.entries.push(entry.clone());
        session.corpus_size.store(corpus.entries.len(), Relaxed);
        let save = corpus.saved.insert(name);
        drop(corpus);
        if save { session.save(&format!("corpus/{name:016x}"), &entry.data); }
        self.fresh.push(entry);
        Ok(())
    }

    // Remove parts of an input while `same` accepts the result. This returns the
    // rest and the number of instructions that it takes.
    fn shorten(
        &mut self, input: &[u8], mut instrs: u64, limit: usize, same: impl Fn(&Coverage, &[FaultKey]) -> bool,
    ) -> Result<(Vec<u8>, u64), Finished> {
        let mut cut = Cut::new(input);
        let mut attempts = 0;
        while attempts < limit && !cut.finished() {
            // A group tries several cuts ahead of the decisions on earlier ones
            let count = if self.grouped { LANES.min(limit - attempts) } else { 1 };
            let odds = (self.cuts[1] + 1) as f64 / (self.cuts[0] + 2) as f64;
            let steps = plan(cut, count, odds);
            let mut runs = match &steps[..] {
                [step] => vec![self.run_single(&step.input, Mode::Edges)],
                _ => self.run_group(&steps.iter().map(|step| &step.input[..]).collect::<Vec<_>>()),
            };
            let mut at = 0;
            cut = loop {
                if !self.session.claim() { return Err(Finished); }
                attempts += 1;
                self.stats.grouped += (steps.len() > 1) as u64;
                self.count(&runs[at]);
                let coverage = if steps.len() == 1 { &self.emu.coverage } else { &self.group.as_ref().unwrap().lanes[at].coverage };
                let accepted = same(coverage, &runs[at].keys);
                if accepted { instrs = runs[at].instrs; }
                self.cuts = [self.cuts[0] + 1, self.cuts[1] + accepted as u32];
                if self.cuts[0] >= 256 { self.cuts = self.cuts.map(|count| count / 2); }
                // A new fault belongs to the candidate, whether `same` accepts it or not
                for fault in self.new_faults(&mut runs[at]) { self.announce(fault, &steps[at].input); }
                match steps[at].next[accepted as usize] {
                    Some(next) => at = next,
                    None => break steps[at].cut.next(accepted),
                }
            };
        }
        Ok((cut.data, instrs))
    }

    // Repeat an entry with tracing, and try to satisfy its comparisons.
    //
    // A solved input counts as progress, even without new coverage, if the value
    // that it aims at holds in more comparisons than in any input of the chain
    // so far. A byte loop such as memcmp lands in the same bucket after five
    // matching bytes as after four, and four checks that each set one bit may
    // only count together. The worker then examines that input in turn, up to
    // MAX_CHAIN times, while the probes stay within their share of the work.
    fn examine(&mut self, entry: &Entry) -> Result<(), Finished> {
        // Expensive inputs get fewer attempts
        const INSTRUCTIONS: u64 = 50_000_000;
        let level = compares_level();
        let mut data = entry.data.clone();
        self.execute(&data, Mode::Trace)?;
        // How often each value held in a comparison, at most, along the chain.
        // Progress must beat that, or two comparisons that want different values
        // in one place would take turns until the chain ends.
        let mut record: FastMap<u64, u64> = FastMap::default();
        for step in 0..MAX_CHAIN {
            let instrs = (self.emu.instret - self.session.base.instret).max(1);
            let limit = (INSTRUCTIONS / instrs).clamp(64, 1024) as usize;
            let comparisons = std::mem::take(self.emu.coverage.comparisons());
            let strings = std::mem::take(&mut self.emu.coverage.strings);
            for (value, count) in self.emu.coverage.held().drain() {
                let most = record.entry(value).or_default();
                *most = (*most).max(count);
            }
            let scope = profile::scope(Activity::Solve);
            let solutions = solve(&data, &comparisons, &strings, self.session.max_len, limit);
            let found = tokens(&comparisons, &strings);
            if level > 0 {
                eprintln!("entry {:02x?} step {step} -> {} inputs", &data[..data.len().min(40)], solutions.len());
                for &(a, b) in &comparisons { eprintln!("  compare {a:#x} {b:#x}"); }
                for (a, b) in &strings { eprintln!("  buffers {:02x?} {:02x?}", &a[..a.len().min(40)], &b[..b.len().min(40)]); }
                if level == 2 {
                    for solution in &solutions {
                        eprintln!("  try {:?} {:02x?}", solution.source, &solution.input[..solution.input.len().min(40)]);
                    }
                }
            }
            // The next reset clears the tables that belong to this list
            *self.emu.coverage.comparisons() = comparisons;
            drop(scope);

            let mut corpus = self.session.corpus.lock().unwrap();
            for token in found {
                if corpus.tokens.len() < MAX_TOKENS + corpus.given_tokens && corpus.known_tokens.insert(token.clone()) {
                    corpus.tokens.push(Arc::new(token));
                }
            }
            self.session.token_count.store(corpus.tokens.len(), Relaxed);
            drop(corpus);

            // Probes look for progress, first among the inputs that satisfy
            // several comparisons or whole buffers. The comparison that stopped
            // the program comes late in its run, so single operands go from the
            // last comparison to the first.
            let mut order: Vec<usize> =
                (0..solutions.len()).filter(|&i| matches!(solutions[i].source, Source::Joint | Source::Buffers)).collect();
            let mut operands: Vec<usize> = (0..solutions.len()).filter(|&i| solutions[i].source == Source::Operands).collect();
            operands.sort_by_key(|&i| std::cmp::Reverse(solutions[i].pair));
            for pair in operands.chunk_by(|&a, &b| solutions[a].pair == solutions[b].pair) {
                order.extend(pair.iter().take(PROBES_PER_PAIR));
            }
            let probes: Vec<usize> =
                order.into_iter().filter(|&i| solutions[i].targets.iter().all(|&t| t > 1)).take(MAX_PROBES).collect();

            // The entry tries all of its solutions. A later step tries only its
            // probes, which keeps the cost of a step at a few cases. These are
            // small changes to one input, so they share groups.
            let inputs: Vec<Vec<u8>> = match step {
                0 => solutions.iter().map(|solution| solution.input.clone()).collect(),
                _ => probes.iter().map(|&i| solutions[i].input.clone()).collect(),
            };
            for some in inputs.chunks(ROUNDS) {
                self.paced(Work::Solve, |worker| some.chunks(LANES).try_for_each(|inputs| worker.try_group(inputs)))?;
            }

            let score = |held: &FastMap<u64, u64>, targets: &[u64]| -> u64 {
                targets.iter().map(|target| held.get(target).copied().unwrap_or(0)).sum()
            };
            let mut next = None;
            for &i in &probes {
                if self.probed > PROBE_ALLOWANCE + self.executed / PROBE_SHARE {
                    if level > 0 { eprintln!("  the probes used up their share of the work"); }
                    return Ok(());
                }
                let solution = &solutions[i];
                self.probed += self.execute(&solution.input, Mode::Trace)?.instrs;
                if level > 0 {
                    eprintln!("  probe {:?} targets {:x?} held {} record {} {:02x?}", solution.source, solution.targets,
                        score(self.emu.coverage.held(), &solution.targets), score(&record, &solution.targets),
                        &solution.input[..solution.input.len().min(40)]);
                }
                if score(self.emu.coverage.held(), &solution.targets) > score(&record, &solution.targets) {
                    next = Some(solution.input.clone());
                    break;
                }
            }
            // The emulator keeps the comparisons of the last trace for the next step
            let Some(input) = next else { break };
            data = input;
        }
        Ok(())
    }

    // Shorten the input behind a new fault, then report it
    fn report(&mut self, fault: Fault, input: &[u8]) -> Result<(), Finished> {
        let key = fault.key;
        // Every attempt to shorten a timeout would use up the whole limit
        if key.0 == timeout() {
            self.announce(fault, input);
            return Ok(());
        }
        let shortened = self.shorten(input, 0, FAULT_TRIMS, |_, keys| keys.contains(&key));
        // Report the fault even if the case limit cut this short
        self.announce(fault, shortened.as_ref().map_or(input, |(data, _)| data));
        shortened.map(|_| ())
    }

    fn announce(&self, fault: Fault, input: &[u8]) {
        const SHOWN: usize = 64;
        let name = format!("faults/{}-{:x}", fault.kind, fault.key.2);
        let place = self.session.save(&name, input).map_or(String::new(), |path| format!(", saved to {}", path.display()));
        let more = if input.len() > SHOWN { format!(" and {} more bytes", input.len() - SHOWN) } else { String::new() };
        println!("New fault: {}, input {:02x?}{more}{place}", fault.description, &input[..input.len().min(SHOWN)]);
    }

    fn flush_stats(&mut self) {
        let now = rdstc();
        self.stats.cycles = now - self.batch_start;
        self.batch_start = now;
        self.session.stats.lock().unwrap().merge(&std::mem::take(&mut self.stats));
        self.last_report = Instant::now();
    }
}

// Collects the faults of a run
struct Watch<'a> {
    known: &'a HashSet<FaultKey>,
    uninit: bool,
    keys: Vec<FaultKey>,
    faults: Vec<Fault>,
}

impl<'a> Watch<'a> {
    fn new(known: &'a HashSet<FaultKey>) -> Self {
        Self { known, uninit: false, keys: Vec::new(), faults: Vec::new() }
    }

    fn uninit(&mut self, emu: &Emulator, exit: &EmuExit) {
        self.uninit = true;
        self.record(emu, exit);
    }

    fn record(&mut self, emu: &Emulator, exit: &EmuExit) {
        let key = fault_key(emu, exit);
        if !self.keys.contains(&key) {
            self.keys.push(key);
            // Only a new fault needs a description
            if !self.known.contains(&key) { self.faults.push(Fault::new(key, emu, exit)); }
        }
    }

    fn finish(mut self, emu: &Emulator, exit: EmuExit, base: &Emulator) -> Run {
        if !is_normal(&exit) { self.record(emu, &exit); }
        Run { uninit: self.uninit, keys: self.keys, faults: self.faults, instrs: emu.instret - base.instret, exit }
    }
}

// NIGHTCRAWLER_COMPARES=1 makes a worker print each input that it examines, with
// the operands of its comparisons, the buffers of its string functions and the
// probes of each step of the chain. A value of 2 adds every input that the
// solver derives from them.
fn compares_level() -> u8 {
    static LEVEL: OnceLock<u8> = OnceLock::new();
    *LEVEL.get_or_init(|| match std::env::var_os("NIGHTCRAWLER_COMPARES") {
        None => 0,
        Some(level) if level == "2" => 2,
        Some(_) => 1,
    })
}

fn timeout() -> Discriminant<EmuExit> { std::mem::discriminant(&EmuExit::Timeout) }

fn fault_key(emu: &Emulator, exit: &EmuExit) -> FaultKey {
    // A jump through a corrupt pointer may lead anywhere, so its origin counts
    let place = if matches!(exit, EmuExit::ExecFault(_)) { emu.jump_source } else { emu.pc() };
    let signal = if let EmuExit::Signal(signal) = exit { *signal } else { 0 };
    (std::mem::discriminant(exit), signal, place)
}

impl Fault {
    fn new(key: FaultKey, emu: &Emulator, exit: &EmuExit) -> Self {
        let description = format!("{} at pc {}", exit.describe(emu.arch), emu.location());
        Self { key, kind: exit.kind(emu.arch), description }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // A group tries cuts ahead of time. It must follow the same decisions as
    // one attempt after the other, whatever the odds say.
    #[test]
    fn a_plan_follows_the_decisions_of_single_attempts() {
        let input: Vec<u8> = (0..57).collect();
        for (keep, odds) in [(0u8, 0.5), (7, 0.1), (7, 0.9), (3, 0.5), (1, 0.3)] {
            // The input needs each byte that divides by `keep`
            let accepts = |data: &[u8]| input.iter().filter(|&&b| keep != 0 && b % keep == 0).all(|b| data.contains(b));
            let mut single = Cut::new(&input);
            let mut group = single.clone();
            let mut decisions = 0;
            while !group.finished() {
                let steps = plan(group, LANES, odds);
                assert!((1..=LANES).contains(&steps.len()));
                let mut at = 0;
                group = loop {
                    assert_eq!(steps[at].input, single.candidate());
                    let accepted = accepts(&steps[at].input);
                    single = single.next(accepted);
                    decisions += 1;
                    match steps[at].next[accepted as usize] {
                        Some(next) => at = next,
                        None => break steps[at].cut.next(accepted),
                    }
                };
            }
            assert!(single.finished());
            assert_eq!(group.data, single.data);
            assert!(decisions > 5 || keep == 0, "{decisions}");
            assert!(accepts(&group.data));
        }
    }

    #[test]
    fn cuts_cover_an_input_from_its_end() {
        let mut cut = Cut::new(b"abcdefg");
        let mut seen = Vec::new();
        while !cut.finished() {
            seen.push(String::from_utf8(cut.candidate()).unwrap());
            cut = cut.next(false);
        }
        assert_eq!(seen, ["abc", "defg", "abcde", "abcfg", "adefg", "bcdefg",
            "abcdef", "abcdeg", "abcdfg", "abcefg", "abdefg", "acdefg", "bcdefg"]);
    }
}
