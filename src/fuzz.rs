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
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use crate::coverage::{Mode, Seen, EDGE_FACTOR};
use crate::emu::{EmuExit, EngineKind, Emulator};
use crate::jit::group::{Group, LANES};
use crate::mutate::{mutate, solve, tokens};
use crate::profile::{self, Activity};
use crate::state::SLOTS;
use crate::sys::reads_fuzz_input;
use crate::{run_guest, settle, Options};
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

// Instructions that a case may run for, as a multiple of the slowest input in
// the corpus, and the bounds of that limit
const BUDGET_FACTOR: u64 = 50;
const MIN_BUDGET: u64 = 1_000_000;
const MAX_BUDGET: u64 = 1_000_000_000;

#[derive(Default)]
struct Stats {
    cases: u64,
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
    // Hashes of inputs that came from disk or went there
    saved: HashSet<u64>,
}

// Kind and code address of a fault
type FaultKey = (Discriminant<EmuExit>, u64);

struct Session {
    base: Emulator,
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
    // Instructions that a case may use, and whether the user chose the number
    budget: AtomicU64,
    fixed_budget: bool,
    max_len: usize,
    output: Option<PathBuf>,
    // Whether a write to the output directory failed
    disk_failed: AtomicBool,
}

fn fail(message: String) -> ! {
    eprintln!("nightcrawler: {message}");
    std::process::exit(1);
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

pub fn fuzz(mut base: Emulator, opts: &Options) {
    // Run up to the first read from stdin. No earlier instruction depends on
    // the input, so every case can start from here.
    let exit = run_guest(&mut base, reads_fuzz_input, |emu, fault| {
        println!("Before the snapshot: {fault:x?} at pc {}", emu.location());
    });
    if exit != EmuExit::Syscall {
        fail(format!("the program stopped before it read from stdin: {exit:x?} at pc {}", base.location()));
    }
    println!("Snapshot taken after {} instructions", base.instret);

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
        stats: Mutex::default(),
        started: AtomicU64::new(0),
        limit: opts.cases,
        seen: Seen::new(),
        corpus: Mutex::new(Corpus { saved, ..Corpus::default() }),
        corpus_size: AtomicUsize::new(0),
        token_count: AtomicUsize::new(0),
        seeds: Mutex::new(seeds.into()),
        faults: Mutex::default(),
        budget: AtomicU64::new(opts.max_instrs.unwrap_or(MAX_BUDGET)),
        fixed_budget: opts.max_instrs.is_some(),
        max_len: opts.max_len,
        output: opts.output.clone(),
        disk_failed: AtomicBool::new(false),
    });
    let start = Instant::now();
    let threads: Vec<_> = (0..opts.jobs).map(|id| {
        let session = session.clone();
        std::thread::spawn(move || {
            // Fuzzing still works if the host refuses to pin the thread
            let cores = std::thread::available_parallelism().map_or(1, |n| n.get());
            let _ = set_thread_affinity(id % cores);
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
    // Reserve `count` cases if at least that many remain before `limit`
    fn claim(&self, count: u64) -> bool {
        self.started.try_update(Relaxed, Relaxed, |n| {
            (self.limit.saturating_sub(n) >= count).then(|| n + count)
        }).is_ok()
    }

    fn print_stats(&self, elapsed: f64) {
        let stats = self.stats.lock().unwrap();
        let total_cycles = stats.cycles.max(1) as f64;
        println!("[{:10.6}] cases {:6} | crashes {:6} | uninit {:6} | timeouts {:4} \
            | corpus {:5} | edges {:5} | faults {:3} \
            | fcps {:8.2} | reset {:6.2} | run {:6.2} \
            | {:8.2} inst/s",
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

// What one case did
struct Outcome {
    // Whether it covered something new, and ended in an ordinary way
    interesting: bool,
    // Every fault of the run, and those that no case caused before
    keys: Vec<FaultKey>,
    faults: Vec<Fault>,
}

// The case limit is exhausted
struct Finished;

struct Worker<'a> {
    session: &'a Session,
    emu: Emulator,
    group: Option<Group>,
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
}

impl<'a> Worker<'a> {
    fn new(session: &'a Session, seed: u64) -> Self {
        let group = matches!(session.base.engine, EngineKind::Vector | EngineKind::VerifyVector)
            .then(|| Group::new(&session.base));
        Self {
            session,
            emu: session.base.fork(),
            group,
            // The generator cannot leave a state of zero
            rng: Rng::new_with_seed(if seed == 0 { 1 } else { seed }),
            stats: Stats::default(),
            batch_start: rdstc(),
            last_report: Instant::now(),
            entries: Vec::new(),
            tokens: Vec::new(),
            fresh: Vec::new(),
            known_faults: HashSet::new(),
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
            if self.group.is_some() {
                const { assert!(ROUNDS % LANES == 0) };
                for _ in 0..ROUNDS / LANES {
                    for slot in &mut inputs {
                        slot.clone_from(&entry.data);
                        let _scope = profile::scope(Activity::Mutate);
                        mutate(slot, &mut self.rng, &other.data, &self.tokens, self.session.max_len);
                    }
                    self.try_group(&inputs)?;
                }
            } else {
                for _ in 0..ROUNDS {
                    input.clone_from(&entry.data);
                    {
                        let _scope = profile::scope(Activity::Mutate);
                        mutate(&mut input, &mut self.rng, &other.data, &self.tokens, self.session.max_len);
                    }
                    self.try_input(&input)?;
                }
            }
        }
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
    fn execute(&mut self, input: &[u8], mode: Mode) -> Result<Outcome, Finished> {
        let session = self.session;
        if !session.claim(1) { return Err(Finished); }

        let reset_start = rdstc();
        self.emu.reset(&session.base);
        let run_start = rdstc();
        self.emu.coverage.mode = mode;
        self.emu.instret_limit = session.base.instret.saturating_add(session.budget.load(Relaxed));
        // This reuses the buffer of the previous case
        let buffer = Arc::make_mut(&mut self.emu.files.input);
        buffer.clear();
        buffer.extend_from_slice(input);

        let (mut keys, mut faults) = (Vec::new(), Vec::new());
        let known = &mut self.known_faults;
        let mut record = |emu: &Emulator, exit: &EmuExit| {
            let key = fault_key(emu, exit);
            keys.push(key);
            if known.insert(key) && session.faults.lock().unwrap().insert(key) {
                faults.push(Fault::new(key, emu, exit));
            }
        };
        let mut uninit = false;
        let exit = run_guest(&mut self.emu, |_| false, |emu, fault| {
            uninit = true;
            record(emu, fault);
        });
        let crashed = !matches!(exit, EmuExit::Exit(_) | EmuExit::Timeout);
        if crashed { record(&self.emu, &exit); }

        self.stats.cases += 1;
        self.stats.crashes += crashed as u64;
        self.stats.uninits += uninit as u64;
        self.stats.timeouts += (exit == EmuExit::Timeout) as u64;
        self.stats.instrs += self.emu.instret - session.base.instret;
        self.stats.reset_cycles += run_start - reset_start;
        self.stats.run_cycles += rdstc() - run_start;
        if self.last_report.elapsed() >= STATS_INTERVAL { self.flush_stats(); }

        let ended = matches!(exit, EmuExit::Exit(_));
        let _scope = profile::scope(Activity::Corpus);
        self.emu.coverage.collect();
        Ok(Outcome { interesting: ended && session.seen.lacks(&self.emu.coverage), keys, faults })
    }

    // Run an input, and keep it if it found something
    fn try_input(&mut self, input: &[u8]) -> Result<(), Finished> {
        let outcome = self.execute(input, Mode::Edges)?;
        if outcome.interesting && self.session.seen.add(&self.emu.coverage) {
            let _scope = profile::scope(Activity::Corpus);
            let signature = self.emu.coverage.signature();
            self.add_entry(input, signature)?;
        }
        for fault in outcome.faults { self.report(fault, input)?; }
        Ok(())
    }

    // Run LANES mutated inputs as a group, then process the lanes in order so
    // the result matches running them one after another
    fn try_group(&mut self, inputs: &[Vec<u8>; LANES]) -> Result<(), Finished> {
        let session = self.session;
        if !session.claim(LANES as u64) {
            for input in inputs { self.try_input(input)?; }
            return Ok(());
        }
        let limit = session.base.instret.saturating_add(session.budget.load(Relaxed));
        let mut lane_faults: [Vec<Fault>; LANES] = std::array::from_fn(|_| Vec::new());
        let mut uninits = [false; LANES];

        let group = self.group.as_mut().unwrap();
        let reset_start = rdstc();
        group.reset(&session.base);
        let run_start = rdstc();
        for (lane, input) in group.lanes.iter_mut().zip(inputs) {
            lane.coverage.mode = Mode::Edges;
            lane.instret_limit = limit;
            let buffer = Arc::make_mut(&mut lane.files.input);
            buffer.clear();
            buffer.extend_from_slice(input);
        }

        let known = &self.known_faults;
        let exits = group.run(|lane, emu, exit| {
            settle(emu, exit, |_| false, |emu, fault| {
                uninits[lane] = true;
                let key = fault_key(emu, fault);
                if !known.contains(&key) {
                    lane_faults[lane].push(Fault::new(key, emu, fault));
                }
            })
        });

        let run_end = rdstc();
        for lane in 0..LANES {
            let crashed = !matches!(exits[lane], EmuExit::Exit(_) | EmuExit::Timeout);
            if crashed {
                let emu = &group.lanes[lane];
                let key = fault_key(emu, &exits[lane]);
                if !known.contains(&key) {
                    lane_faults[lane].push(Fault::new(key, emu, &exits[lane]));
                }
            }
            self.stats.cases += 1;
            self.stats.crashes += crashed as u64;
            self.stats.uninits += uninits[lane] as u64;
            self.stats.timeouts += (exits[lane] == EmuExit::Timeout) as u64;
            self.stats.instrs += group.lanes[lane].instret - session.base.instret;
        }
        self.stats.reset_cycles += run_start - reset_start;
        self.stats.run_cycles += run_end - run_start;
        {
            let _scope = profile::scope(Activity::Corpus);
            group.collect_coverage();
        }
        if self.last_report.elapsed() >= STATS_INTERVAL { self.flush_stats(); }
        if session.base.engine == EngineKind::VerifyVector {
            self.verify_group(inputs, &exits, limit);
        }

        for lane in 0..LANES {
            let ended = matches!(exits[lane], EmuExit::Exit(_));
            let found = {
                let _scope = profile::scope(Activity::Corpus);
                let cov = &self.group.as_ref().unwrap().lanes[lane].coverage;
                (ended && session.seen.lacks(cov) && session.seen.add(cov)).then(|| cov.signature())
            };
            if let Some(signature) = found {
                let _scope = profile::scope(Activity::Corpus);
                self.add_entry(&inputs[lane], signature)?;
            }
            for fault in std::mem::take(&mut lane_faults[lane]) {
                if self.known_faults.insert(fault.key) && session.faults.lock().unwrap().insert(fault.key) {
                    self.report(fault, &inputs[lane])?;
                }
            }
        }
        Ok(())
    }

    // Repeat every lane's input on the single emulator and stop on any mismatch
    fn verify_group(&mut self, inputs: &[Vec<u8>; LANES], exits: &[EmuExit; LANES], limit: u64) {
        let session = self.session;
        for lane in 0..LANES {
            self.emu.reset(&session.base);
            self.emu.coverage.mode = Mode::Edges;
            self.emu.instret_limit = limit;
            let buffer = Arc::make_mut(&mut self.emu.files.input);
            buffer.clear();
            buffer.extend_from_slice(&inputs[lane]);
            let expected_exit = run_guest(&mut self.emu, |_| false, |_, _| {});
            self.emu.coverage.collect();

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

    // Add an input to the corpus, right after it ran
    fn add_entry(&mut self, input: &[u8], signature: u64) -> Result<(), Finished> {
        let data = self.shorten(input, CORPUS_TRIMS, |worker, _| worker.emu.coverage.signature() == signature)?;
        // Measure the final version
        self.execute(&data, Mode::Edges)?;
        let instrs = self.emu.instret - self.session.base.instret;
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
        for (edge, _) in self.emu.coverage.edges() {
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

    // Remove parts of an input while `same` accepts the result
    fn shorten(&mut self, input: &[u8], limit: usize, same: impl Fn(&Self, &Outcome) -> bool) -> Result<Vec<u8>, Finished> {
        let mut data = input.to_vec();
        let mut runs = 0;
        let mut size = data.len().next_power_of_two() / 2;
        while size > 0 {
            // Cut from the end, where most of the unused bytes lie
            let mut end = data.len();
            while end > 0 && runs < limit {
                let start = end.saturating_sub(size);
                let candidate = [&data[..start], &data[end..]].concat();
                let outcome = self.execute(&candidate, Mode::Edges)?;
                runs += 1;
                if same(self, &outcome) { data = candidate; }
                end = start;
                for fault in outcome.faults { self.announce(fault, &[&data[..start], &data[end..]].concat()); }
            }
            size /= 2;
        }
        Ok(data)
    }

    // Repeat an entry with tracing, and try to satisfy its comparisons
    fn examine(&mut self, entry: &Entry) -> Result<(), Finished> {
        // Expensive inputs get fewer attempts
        const INSTRUCTIONS: u64 = 50_000_000;
        self.execute(&entry.data, Mode::Trace)?;
        let instrs = (self.emu.instret - self.session.base.instret).max(1);
        let limit = (INSTRUCTIONS / instrs).clamp(64, 1024) as usize;
        let comparisons = std::mem::take(&mut self.emu.coverage.comparisons);
        let scope = profile::scope(Activity::Solve);
        let inputs = solve(&entry.data, &comparisons, self.session.max_len, limit);
        let found = tokens(&comparisons);
        // The next reset clears the tables that belong to this list
        self.emu.coverage.comparisons = comparisons;

        drop(scope);

        let mut corpus = self.session.corpus.lock().unwrap();
        for token in found {
            if corpus.tokens.len() < MAX_TOKENS && corpus.known_tokens.insert(token.clone()) {
                corpus.tokens.push(Arc::new(token));
            }
        }
        self.session.token_count.store(corpus.tokens.len(), Relaxed);
        drop(corpus);
        // These are small changes to one input as well, so they share groups
        for inputs in inputs.chunks(LANES) {
            match <&[Vec<u8>; LANES]>::try_from(inputs) {
                Ok(inputs) if self.group.is_some() => self.try_group(inputs)?,
                _ => for input in inputs { self.try_input(input)?; }
            }
        }
        Ok(())
    }

    // Shorten the input behind a new fault, then report it
    fn report(&mut self, fault: Fault, input: &[u8]) -> Result<(), Finished> {
        let key = fault.key;
        let shortened = self.shorten(input, FAULT_TRIMS, |_, outcome| outcome.keys.contains(&key));
        // Report the fault even if the case limit cut this short
        self.announce(fault, shortened.as_deref().unwrap_or(input));
        shortened.map(|_| ())
    }

    fn announce(&self, fault: Fault, input: &[u8]) {
        const SHOWN: usize = 64;
        let name = format!("faults/{}-{:x}", fault.kind, fault.key.1);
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

fn fault_key(emu: &Emulator, exit: &EmuExit) -> FaultKey {
    // A jump through a corrupt pointer may lead anywhere, so its origin counts
    let place = if matches!(exit, EmuExit::ExecFault(_)) { emu.jump_source } else { emu.pc() };
    (std::mem::discriminant(exit), place)
}

impl Fault {
    fn new(key: FaultKey, emu: &Emulator, exit: &EmuExit) -> Self {
        let debug = format!("{exit:x?}");
        let kind = debug.split('(').next().unwrap_or_default().to_string();
        Self { key, kind, description: format!("{debug} at pc {}", emu.location()) }
    }
}
