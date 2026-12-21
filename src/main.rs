pub mod arch;
pub mod arm;
pub mod coverage;
pub mod emu;
pub mod files;
pub mod fuzz;
pub mod hash;
pub mod heap;
pub mod host;
pub mod il;
pub mod jit;
pub mod lift;
pub mod loader;
pub mod mips;
pub mod mmu;
pub mod mutate;
pub mod pace;
pub mod profile;
pub mod riscv;
pub mod softfloat;
pub mod state;
pub mod sys;
pub mod syscalls;
pub mod threads;
pub mod x86;

use arch::Arch;
use emu::{EmuExit, EngineKind, Emulator};
use files::FileType;
use mmu::UninitMode;
use nightcrawler::allowed_cores;
use profile::Activity;
use sys::handle_sys;

use std::collections::HashSet;
use std::path::PathBuf;

const DEFAULT_PROGRAM: &str = "./test_overflow";

const USAGE: &str = "\
Usage: nightcrawler [fuzz|run] [options] [program [args...]]

Commands:
  fuzz   Feed random input to the program's stdin (default)
  run    Run the program once, connected to this terminal

Options:
  --uninit <off|word|precise|strict>
                              Policy for reads of uninitialized memory
                              (default: word)
  --heap <on|off>             Check malloc, free and accesses to the heap
                              (default: on)
  --sysroot <dir>             Root directory for the guest's shared libraries
                              (default: the first that exists of the host's
                              cross-compiler directories for the architecture)
  --mem <MiB>                 Guest memory beyond the program (default: 64)
  --engine <auto|vector|jit|interpreter|verify|verify-vector>
                              How to run guest code (default: auto). 'vector'
                              fuzzes with groups of four inputs that run at the
                              same time, 'jit' runs one input after another, and
                              'auto' measures both and uses the faster one.
                              'verify' checks the jit against the interpreter,
                              and 'verify-vector' does so for groups
  --strace <on|off>           Print every system call (default: off)
  --profile <off|on|places>   Report where the processor time went, and at
                              which addresses (default: off)
  --max-instrs <n>            Instruction limit per run or case (default:
                              unlimited for run; fuzz allows 50 times as many
                              as its slowest corpus entry needs)

Options for fuzz:
  --corpus <dir>              Start with the files in this directory
  --output <dir>              Save inputs that reach new code to <dir>/corpus,
                              and inputs that cause faults to <dir>/faults.
                              A later session continues from that corpus.
  --max-len <n>               Longest input in bytes (default: 4096)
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
    max_len: usize,
    seed: Option<u64>,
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
        strace: false,
        sysroot: None,
        engine: None,
        memory: 64,
        max_instrs: None,
        cores: allowed.iter().copied().take(2).collect(),
        cases: u64::MAX,
        corpus: None,
        output: None,
        max_len: 4096,
        seed: None,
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
                _ => return Err(format!("unknown engine '{val}'")),
            }),
            "--mem" => opts.memory = number(&arg, val)? as usize,
            "--max-instrs" => opts.max_instrs = Some(number(&arg, val)?),
            "--cores" => opts.cores = parse_cores(&val, &allowed)?,
            "--cases" => opts.cases = number(&arg, val)?,
            "--corpus" => opts.corpus = Some(val.into()),
            "--output" => opts.output = Some(val.into()),
            "--max-len" => opts.max_len = number(&arg, val)?.max(1) as usize,
            "--seed" => opts.seed = Some(number(&arg, val)?),
            _ => return Err(format!("unknown option '{arg}'")),
        }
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

    let stdin = if opts.fuzz { FileType::FuzzInput } else { FileType::HostInput };
    let load = || -> Result<Emulator, EmuExit> {
        let program = loader::inspect(&opts.command[0])?;
        // Images linked above 1 GiB on 64-bit guests live in far memory so they
        // do not inflate the flat window.
        let start = if program.arch.register_bits() == 64 && program.end > 1 << 30 { 0x10_0000 } else { program.end };
        let mut emu = Emulator::new(program.arch, start + opts.memory * 1024 * 1024, opts.uninit);
        let sysroot = opts.sysroot.clone().or_else(|| program.arch.sysroots().into_iter().next()).unwrap_or_default();
        emu.sysroot = std::fs::canonicalize(&sysroot).map_or(sysroot, |dir| dir.to_string_lossy().into_owned());
        emu.echo = !opts.fuzz;
        emu.check_heap = opts.check_heap;
        emu.strace = opts.strace;
        emu.engine = opts.engine.unwrap_or(EngineKind::Auto);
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

    if opts.fuzz {
        fuzz::fuzz(emu, &opts);
    } else {
        emu.instret_limit = opts.max_instrs.unwrap_or(u64::MAX);
        profile::begin();
        let code = run_once(&mut emu);
        profile::collect();
        profile::report(&emu);
        std::process::exit(code);
    }
}

// Handle one exit from `emu.run()`. Returns `None` if the guest can continue,
// or the final exit if the run is over.
pub fn settle(
    emu: &mut Emulator,
    exit: EmuExit,
    stop: impl Fn(&Emulator) -> bool,
    mut on_uninit: impl FnMut(&mut Emulator, &EmuExit),
) -> Option<EmuExit> {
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
    if !matches!(exit, EmuExit::UninitFault(_) | EmuExit::UninitUse(_)) { return Some(exit); }
    on_uninit(emu, &exit);
    emu.accept_uninit(&exit);
    None
}

// Run until the guest exits or fails. `stop` sees every system call first, and
// ends the run early by returning true.
//
// A read of uninitialized memory does not end the run. It may be harmless, and
// stopping there would hide every real crash behind it. `on_uninit` receives the
// fault, then the guest repeats the instruction.
pub fn run_guest(
    emu: &mut Emulator,
    stop: impl Fn(&Emulator) -> bool,
    mut on_uninit: impl FnMut(&mut Emulator, &EmuExit),
) -> EmuExit {
    loop {
        let exit = emu.run();
        if let Some(done) = settle(emu, exit, &stop, &mut on_uninit) { return done; }
    }
}

// Run the program once. Returns the exit status that a shell would report.
fn run_once(emu: &mut Emulator) -> i32 {
    const SIGILL: i32 = 4;
    const SIGTRAP: i32 = 5;
    const SIGBUS: i32 = 7;
    const SIGFPE: i32 = 8;
    const SIGKILL: i32 = 9;
    const SIGSEGV: i32 = 11;

    let mut seen = HashSet::new();
    let exit = run_guest(emu, |_| false, |emu, fault| {
        let pc = emu.pc();
        if seen.insert(pc) {
            eprintln!("nightcrawler: warning: {fault:x?} at pc {}", emu.location());
        }
    });
    let signal = match exit {
        EmuExit::Exit(code) => return code & 0xff,
        EmuExit::Signal(signal) => signal,
        EmuExit::IllegalInstruction(..) => SIGILL,
        EmuExit::Breakpoint(_) => SIGTRAP,
        // Linux answers a misaligned SSE access with SIGSEGV
        EmuExit::Misaligned(_) if !matches!(emu.arch, Arch::X86_64 | Arch::I386) => SIGBUS,
        EmuExit::DivideError(_) => SIGFPE,
        EmuExit::Timeout | EmuExit::Deadlock => SIGKILL,
        _ => SIGSEGV,
    };
    eprintln!("nightcrawler: {exit:x?} at pc {}", emu.location());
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
