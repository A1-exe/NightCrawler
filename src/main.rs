pub mod arch;
pub mod arm;
pub mod coverage;
pub mod differ;
pub mod emu;
pub mod files;
pub mod fuzz;
pub mod harness;
pub mod hash;
pub mod heap;
pub mod host;
pub mod il;
pub mod jit;
pub mod lift;
pub mod loader;
pub mod machine;
pub mod mips;
pub mod mmu;
pub mod mutate;
pub mod pace;
pub mod profile;
pub mod riscv;
pub mod routines;
pub mod snapshot;
pub mod softfloat;
pub mod state;
pub mod sys;
pub mod syscalls;
pub mod threads;
pub mod x86;

use arch::Arch;
use emu::{EmuExit, EngineKind, Emulator};
use files::FileType;
use harness::Harness;
use machine::{Kind, System};
use mmu::{Mmu, UninitMode};
use nightcrawler::allowed_cores;
use profile::Activity;
use snapshot::Snapshot;
use sys::handle_sys;

use std::collections::HashSet;
use std::io::Read;
use std::path::PathBuf;

const DEFAULT_PROGRAM: &str = "./test_overflow";

const USAGE: &str = "\
Usage: nightcrawler [fuzz|run] [options] [program [args...]]
       nightcrawler [fuzz|run] [options] <snapshot directory>

Commands:
  fuzz   Feed random input to the program (default)
  run    Run the program once, connected to this terminal. With --snapshot,
         --input or --until, it runs one case, with stdin as the input

A snapshot directory holds the state of a process, a kernel, firmware or a
Windows program that a debugger stopped. tools/capture.py and
tools/windows_dump.py write such directories, and docs/snapshots.md shows how.

Options:
  --uninit <off|word|precise|strict>
                              Policy for reads of uninitialized memory
                              (default: word)
  --heap <on|off>             Check malloc, free and accesses to the heap
                              (default: on)
  --strings <native|guest>    Serve functions such as memcpy and strlen with
                              exact checks (default), or run the program's own
  --divide-by-zero <fault|value>
                              What an integer division by zero does where the
                              processor does not trap, as on RISC-V, AArch64,
                              ARM and MIPS: stop with a fault (default), or give
                              the result that the processor defines
  --value-profile <on|off>    Count how many bytes the operands of a branch on
                              equality have in common, as coverage that guides
                              the fuzzer towards magic values (default: off)
  --register-coverage <off|on|n>
                              Also keep inputs that do something new to a
                              register in which the inputs of a group differ:
                              the first n values at a place (on: 16), then a
                              new lowest or highest value (default: off)
  --solver <on|off>           Trace new inputs and solve the comparisons that
                              they met (default: on)
  --sysroot <dir>             Root directory for the guest's shared libraries
                              (default: the first that exists of the host's
                              cross-compiler directories for the architecture)
  --mem <MiB>                 Guest memory beyond the program (default: 64)
  --engine <auto|vector|jit|interpreter|verify|verify-vector|verify-trace>
                              How to run guest code (default: auto). 'vector'
                              fuzzes with groups of four inputs that run at the
                              same time, 'jit' runs one input after another, and
                              'auto' measures both and uses the faster one.
                              'verify' checks the jit against the interpreter,
                              and 'verify-vector' does so for groups.
                              'verify-trace' fuzzes like 'jit' and checks the
                              traces of the comparison solver: it traces each
                              input in translated code and in the interpreter,
                              and stops if the two record anything different
  --strace <on|off>           Print every system call (default: off)
  --profile <off|on|places>   Report where the processor time went, and at
                              which addresses (default: off)
  --max-instrs <n>            Instruction limit per run or case (default:
                              unlimited for run; fuzz allows 50 times as many
                              as its slowest corpus entry needs)

Options for the cases (docs/harness.md has the details):
  --snapshot <input|place[@n]>
                              Where every case starts: before the program first
                              uses the input (default), or at the n-th visit to
                              a place, such as parse, parse+0x1c or 0x10a3c
  --input <stdin|file:path|list>
                              Where the input goes: to stdin (default), into the
                              file with this path, or into memory. The list for
                              memory holds pointer=<where to store its address>
                              or at=<address>, end=<where to store its end>,
                              length=<where to store its length>, and zero for
                              a zero byte behind it.
                              Example: pointer=arg0,length=arg1
  --until <exit|return|place>
                              Where a case ends besides the end of the process.
                              'return' stands for the return of the function at
                              the snapshot, which is the default if that
                              function gets its input in memory

Options for fuzz:
  --corpus <dir>              Start with the files in this directory
  --output <dir>              Save inputs that reach new code to <dir>/corpus,
                              and inputs that cause faults to <dir>/faults.
                              A later session continues from that corpus.
  --max-len <n>               Longest input in bytes (default: 4096)
  --dictionary <file>         Also insert these values into inputs. The file
                              uses the format of AFL and libFuzzer: one
                              \"value\" or name=\"value\" on each line, with
                              \\xNN for any byte.
  --cores <all|list>          Run one worker on each of these cores and pin it
                              there. A list such as 0,2,4-7 names single cores
                              and ranges (default: the first two cores)
  --cases <n>                 Stop after this many cases
  --seed <n>                  Seed of the random number generator. With one
                              core, equal seeds repeat a session exactly.

Without a program, nightcrawler uses ./test_overflow.";

pub struct Options {
    fuzz: bool,
    uninit: UninitMode,
    check_heap: bool,
    serves_strings: bool,
    divide_faults: bool,
    value_profile: bool,
    register_coverage: Option<usize>,
    solver: bool,
    strace: bool,
    sysroot: Option<String>,
    engine: Option<EngineKind>,
    memory: usize,
    max_instrs: Option<u64>,
    // One worker runs on each of these
    cores: Vec<usize>,
    cases: u64,
    corpus: Option<PathBuf>,
    output: Option<PathBuf>,
    dictionary: Option<PathBuf>,
    max_len: usize,
    seed: Option<u64>,
    snapshot: Option<String>,
    input: Option<String>,
    until: Option<String>,
    // Program path followed by its arguments
    command: Vec<String>,
}

// Cores for the workers: `all`, or a list of single cores and ranges
fn parse_cores(val: &str, allowed: &[usize]) -> Result<Vec<usize>, String> {
    if val == "all" { return Ok(allowed.to_vec()); }
    let mut cores = Vec::new();
    for part in val.split(',') {
        let (first, last) = part.split_once('-').unwrap_or((part, part));
        let range = match (first.parse::<usize>(), last.parse::<usize>()) {
            (Ok(first), Ok(last)) if first <= last => first..=last,
            _ => return Err(format!("--cores needs 'all' or a list such as 0,2,4-7, got '{val}'")),
        };
        for core in range {
            if !allowed.contains(&core) { return Err(format!("this process cannot use core {core}, only {allowed:?}")); }
            if cores.contains(&core) { return Err(format!("--cores names core {core} twice")); }
            cores.push(core);
        }
    }
    Ok(cores)
}

fn parse_args(mut args: impl Iterator<Item = String>) -> Result<Options, String> {
    let allowed = allowed_cores();
    let mut opts = Options {
        fuzz: true,
        uninit: UninitMode::Word,
        check_heap: true,
        serves_strings: true,
        divide_faults: true,
        value_profile: false,
        register_coverage: None,
        solver: true,
        strace: false,
        sysroot: None,
        engine: None,
        memory: 64,
        max_instrs: None,
        cores: allowed.iter().copied().take(2).collect(),
        cases: u64::MAX,
        corpus: None,
        output: None,
        dictionary: None,
        max_len: 4096,
        seed: None,
        snapshot: None,
        input: None,
        until: None,
        command: Vec::new(),
    };
    let switch = |flag: &str, val: String| match val.as_str() {
        "on" => Ok(true),
        "off" => Ok(false),
        _ => Err(format!("{flag} needs 'on' or 'off', got '{val}'")),
    };
    let number = |flag: &str, val: String| val.parse::<u64>().map_err(|_| format!("{flag} needs a number, got '{val}'"));

    let mut first = true;
    while let Some(arg) = args.next() {
        let is_first = std::mem::take(&mut first);
        if !arg.starts_with('-') {
            if is_first && (arg == "fuzz" || arg == "run") {
                opts.fuzz = arg == "fuzz";
                continue;
            }
            // Everything after the program belongs to the program
            opts.command.push(arg);
            opts.command.extend(args);
            break;
        }
        if arg == "-h" || arg == "--help" {
            println!("{USAGE}");
            std::process::exit(0);
        }
        let val = args.next().ok_or(format!("{arg} needs a value"))?;
        match arg.as_str() {
            "--uninit" => opts.uninit = match val.as_str() {
                "off" => UninitMode::Off,
                "word" => UninitMode::Word,
                "precise" => UninitMode::Precise,
                "strict" => UninitMode::Strict,
                _ => return Err(format!("unknown uninit mode '{val}'")),
            },
            "--heap" => opts.check_heap = switch(&arg, val)?,
            "--strings" => opts.serves_strings = match val.as_str() {
                "native" => true,
                "guest" => false,
                _ => return Err(format!("{arg} needs 'native' or 'guest', got '{val}'")),
            },
            "--divide-by-zero" => opts.divide_faults = match val.as_str() {
                "fault" => true,
                "value" => false,
                _ => return Err(format!("{arg} needs 'fault' or 'value', got '{val}'")),
            },
            "--value-profile" => opts.value_profile = switch(&arg, val)?,
            "--register-coverage" => opts.register_coverage = match val.as_str() {
                "off" => None,
                "on" => Some(differ::LIMIT),
                _ => Some(val.parse().ok().filter(|limit| (1..=256).contains(limit))
                    .ok_or_else(|| format!("{arg} needs 'on', 'off' or a number from 1 to 256, got '{val}'"))?),
            },
            "--solver" => opts.solver = switch(&arg, val)?,
            "--strace" => opts.strace = switch(&arg, val)?,
            "--profile" => match val.as_str() {
                "off" => {}
                "on" => profile::enable(false),
                "places" => profile::enable(true),
                _ => return Err(format!("unknown profile '{val}'")),
            },
            "--sysroot" => opts.sysroot = Some(val),
            "--engine" => opts.engine = Some(match val.as_str() {
                "interpreter" => EngineKind::Interpreter,
                "auto" => EngineKind::Auto,
                "jit" => EngineKind::Jit,
                "vector" => EngineKind::Vector,
                "verify" => EngineKind::Verify,
                "verify-vector" => EngineKind::VerifyVector,
                "verify-trace" => EngineKind::VerifyTrace,
                _ => return Err(format!("unknown engine '{val}'")),
            }),
            "--snapshot" => opts.snapshot = Some(val),
            "--input" => opts.input = Some(val),
            "--until" => opts.until = Some(val),
            "--mem" => opts.memory = number(&arg, val)? as usize,
            "--max-instrs" => opts.max_instrs = Some(number(&arg, val)?),
            "--cores" => opts.cores = parse_cores(&val, &allowed)?,
            "--cases" => opts.cases = number(&arg, val)?,
            "--corpus" => opts.corpus = Some(val.into()),
            "--output" => opts.output = Some(val.into()),
            "--dictionary" => opts.dictionary = Some(val.into()),
            "--max-len" => opts.max_len = number(&arg, val)?.max(1) as usize,
            "--seed" => opts.seed = Some(number(&arg, val)?),
            _ => return Err(format!("unknown option '{arg}'")),
        }
    }
    if opts.register_coverage.is_some() && !matches!(opts.engine, None | Some(EngineKind::Auto | EngineKind::Vector | EngineKind::VerifyVector)) {
        return Err("--register-coverage compares the inputs of a group, so it needs the engine 'auto', 'vector' or 'verify-vector'".to_string());
    }
    if opts.command.is_empty() {
        opts.command.push(DEFAULT_PROGRAM.to_string());
    }
    Ok(opts)
}

fn main() {
    let opts = parse_args(std::env::args().skip(1)).unwrap_or_else(|e| {
        eprintln!("nightcrawler: {e}\n\n{USAGE}");
        std::process::exit(2);
    });

    // Generated code uses these instructions without another check
    let host = is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") && is_x86_feature_detected!("bmi1")
        && is_x86_feature_detected!("bmi2") && is_x86_feature_detected!("lzcnt") && is_x86_feature_detected!("popcnt");
    if !host {
        eprintln!("nightcrawler: this processor lacks AVX2, FMA, BMI, LZCNT or POPCNT");
        std::process::exit(1);
    }

    let outside = snapshot::is_snapshot(&opts.command[0]).then(|| Snapshot::open(&opts.command[0]).unwrap_or_else(|e| fail(e)));
    if outside.is_some() && opts.command.len() > 1 { fail(format!("a snapshot takes no arguments, and options stand in front of it: {}", opts.command[1..].join(" "))); }
    // Whether this process runs one case instead of a whole session or program
    let single = !opts.fuzz && (outside.is_some() || opts.snapshot.is_some() || opts.input.is_some() || opts.until.is_some());
    let stdin = if opts.fuzz || single { FileType::FuzzInput } else { FileType::HostInput };
    let configure = |emu: &mut Emulator| {
        let sysroot = opts.sysroot.clone().or_else(|| emu.arch.sysroots().into_iter().next()).unwrap_or_default();
        emu.sysroot = std::fs::canonicalize(&sysroot).map_or(sysroot, |dir| dir.to_string_lossy().into_owned());
        emu.echo = !opts.fuzz;
        emu.check_heap = opts.check_heap;
        emu.serves_strings = opts.serves_strings;
        emu.divide_faults = opts.divide_faults;
        emu.value_profile = opts.value_profile;
        emu.register_coverage = opts.register_coverage;
        emu.strace = opts.strace;
        emu.engine = opts.engine.unwrap_or(EngineKind::Auto);
    };
    let load = || -> Result<Emulator, EmuExit> {
        if let Some(outside) = &outside {
            return outside.load(opts.memory * 1024 * 1024, opts.uninit, configure).map_err(EmuExit::LoadError);
        }
        let program = loader::inspect(&opts.command[0])?;
        // Images linked above 1 GiB on 64-bit guests live in scattered memory, so
        // they do not inflate the flat window.
        let room = opts.memory * 1024 * 1024;
        let mut emu = if program.arch.register_bits() == 64 && program.end > 1 << 30 {
            Emulator::over(program.arch, Mmu::scattered(0x10_0000 + room, &program.pieces, opts.uninit)?)
        } else {
            Emulator::new(program.arch, program.end + room, opts.uninit)
        };
        configure(&mut emu);
        // Resolve library functions at the start, not at their first call. That
        // call comes after the snapshot, so every case would repeat the work.
        emu.load(&opts.command[0], &opts.command, &["LD_BIND_NOW=1".to_string()], stdin)?;
        Ok(emu)
    };
    let mut emu = load().unwrap_or_else(|e| {
        match e {
            EmuExit::LoadError(message) => eprintln!("nightcrawler: {message}"),
            e => eprintln!("nightcrawler: could not load the program: {e:x?}"),
        }
        std::process::exit(1);
    });

    let settings = outside.as_ref().map(|outside| &outside.settings);
    let option = |own: &Option<String>, saved: fn(&snapshot::Settings) -> &Option<String>| own.clone().or_else(|| settings.and_then(|settings| saved(settings).clone()));
    // Only Linux programs ask for their input with system calls that we serve
    let waits = outside.as_ref().is_none_or(|outside| outside.kind == Kind::User && outside.system == System::Linux)
        && !option(&opts.input, |settings| &settings.input).is_some_and(|input| outside.is_some() && input.contains('='));
    let [start, input, until] = [
        option(&opts.snapshot, |settings| &settings.snapshot), option(&opts.input, |settings| &settings.input),
        option(&opts.until, |settings| &settings.until),
    ];
    let harness = Harness::parse(&emu, waits, start.as_deref(), input.as_deref(), until.as_deref())
        .unwrap_or_else(|e| {
            eprintln!("nightcrawler: {e}");
            std::process::exit(2);
        });
    if opts.fuzz {
        fuzz::fuzz(emu, &harness, &opts);
    } else {
        if single { start_case(&mut emu, &harness); }
        emu.instret_limit = opts.max_instrs.unwrap_or(u64::MAX);
        profile::begin();
        let code = run_once(&mut emu);
        profile::collect();
        profile::report(&emu);
        std::process::exit(code);
    }
}

fn fail(message: String) -> ! {
    eprintln!("nightcrawler: {message}");
    std::process::exit(1);
}

// Go to the snapshot of a harness, and place what stdin holds there
fn start_case(emu: &mut Emulator, harness: &Harness) {
    let placement = harness.reach(emu, |emu, fault| {
        eprintln!("nightcrawler: warning: {fault:x?} at pc {}", emu.location());
    }).unwrap_or_else(|e| fail(e));
    eprintln!("nightcrawler: the case starts after {} instructions at pc {}", emu.instret, emu.location());
    let mut input = Vec::new();
    if let Err(e) = std::io::stdin().read_to_end(&mut input) { fail(format!("Cannot read the input: {e}")); }
    if let Err(exit) = placement.place(emu, &input) { fail(format!("an input of {} bytes does not fit: {exit:x?}", input.len())); }
}

// Handle one exit from `emu.run()`. Returns `None` if the guest can continue,
// or the final exit if the run is over.
pub fn settle(
    emu: &mut Emulator,
    exit: EmuExit,
    stop: impl Fn(&Emulator) -> bool,
    mut on_report: impl FnMut(&mut Emulator, &EmuExit),
) -> Option<EmuExit> {
    let exit = match exit {
        EmuExit::Arrived if emu.ends_at_mark() => return Some(EmuExit::Arrived),
        EmuExit::Arrived => match emu.pass_mark() {
            Ok(()) => return None,
            Err(exit) => exit,
        },
        exit => exit,
    };
    let exit = match exit {
        EmuExit::Syscall if stop(emu) => return Some(EmuExit::Syscall),
        EmuExit::Syscall => {
            let _scope = profile::scope_at(Activity::Syscall, emu.pc());
            match handle_sys(emu) {
                Ok(()) => return None,
                Err(exit) => exit,
            }
        }
        exit => exit,
    };
    match exit {
        EmuExit::UninitFault(_) | EmuExit::UninitUse(_) => {
            on_report(emu, &exit);
            emu.accept_uninit(&exit);
        }
        EmuExit::Warning(_) => {
            on_report(emu, &exit);
            emu.pass_warning();
        }
        exit => return Some(exit),
    }
    None
}

// Run until the guest exits or fails. `stop` sees every system call first, and
// ends the run early by returning true.
//
// A read of uninitialized memory does not end the run. It may be harmless, and
// stopping there would hide every real crash behind it. `on_report` receives the
// fault, then the guest repeats the instruction. A warning of a kernel works the
// same way.
pub fn run_guest(
    emu: &mut Emulator,
    stop: impl Fn(&Emulator) -> bool,
    mut on_report: impl FnMut(&mut Emulator, &EmuExit),
) -> EmuExit {
    loop {
        let exit = emu.run();
        if let Some(done) = settle(emu, exit, &stop, &mut on_report) { return done; }
    }
}

// Run the program once. Returns the exit status that a shell would report.
fn run_once(emu: &mut Emulator) -> i32 {
    const SIGILL: i32 = 4;
    const SIGTRAP: i32 = 5;
    const SIGABRT: i32 = 6;
    const SIGBUS: i32 = 7;
    const SIGFPE: i32 = 8;
    const SIGKILL: i32 = 9;
    const SIGSEGV: i32 = 11;

    let mut seen = HashSet::new();
    let exit = run_guest(emu, |_| false, |emu, fault| {
        let pc = emu.pc();
        if seen.insert(pc) {
            eprintln!("nightcrawler: warning: {} at pc {}", fault.describe(emu.arch), emu.location());
        }
    });
    let signal = match exit {
        EmuExit::Exit(code) => return code & 0xff,
        EmuExit::Arrived => {
            eprintln!("nightcrawler: the case ended at pc {}", emu.location());
            return 0;
        }
        EmuExit::Signal(signal) => signal,
        EmuExit::IllegalInstruction(..) => SIGILL,
        EmuExit::Breakpoint(_) => SIGTRAP,
        // Linux answers a misaligned SSE access with SIGSEGV
        EmuExit::Misaligned(_) if !matches!(emu.arch, Arch::X86_64 | Arch::I386) => SIGBUS,
        EmuExit::DivideError(_) => SIGFPE,
        EmuExit::Timeout | EmuExit::Deadlock => SIGKILL,
        EmuExit::Abort(_) => SIGABRT,
        _ => SIGSEGV,
    };
    eprintln!("nightcrawler: {} at pc {}", exit.describe(emu.arch), emu.location_of(&exit));
    128 + signal
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn core_lists_name_single_cores_and_ranges() {
        let allowed = [0, 1, 2, 3, 6, 7];
        let parse = |val: &str| parse_cores(val, &allowed);
        assert_eq!(parse("all").unwrap(), allowed);
        assert_eq!(parse("3").unwrap(), [3]);
        assert_eq!(parse("6,0-2").unwrap(), [6, 0, 1, 2]);
        for wrong in ["", "0,", "a", "-1", "2-1", "0-", "1,1", "0-2,1", "4", "2-6", "0-99999999999"] {
            assert!(parse(wrong).is_err(), "{wrong}");
        }
    }
}
