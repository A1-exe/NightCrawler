// End-to-end tests. They compile C and C++ programs with the RISC-V GCC, mostly
// with its default flags, and compare NightCrawler with QEMU.
//
// The tests need gcc-riscv64-linux-gnu, g++-riscv64-linux-gnu, qemu-user and
// python3. Without those tools they report a skip and pass.

use std::io::Write;
use std::path::PathBuf;
use std::process::{Command, Output, Stdio};

const SYSROOT: &str = "/usr/riscv64-linux-gnu";
const NIGHTCRAWLER: &str = env!("CARGO_BIN_EXE_nightcrawler");

fn tools_present() -> bool {
    let present = ["riscv64-linux-gnu-gcc", "riscv64-linux-gnu-g++", "qemu-riscv64", "python3"]
        .iter()
        .all(|tool| Command::new(tool).arg("--version").output().is_ok());
    if !present {
        eprintln!("skipped: the RISC-V toolchain, QEMU or Python is missing");
    }
    present
}

fn compile(source: &str, flags: &[&str]) -> PathBuf {
    let compiler = if source.ends_with(".cpp") { "riscv64-linux-gnu-g++" } else { "riscv64-linux-gnu-gcc" };
    let name = format!("{source}{}", flags.concat()).replace(['/', '='], "_");
    let output = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join(name);
    let source = format!("{}/tests/guest/{source}", env!("CARGO_MANIFEST_DIR"));
    let result = Command::new(compiler).arg(source).args(["-w", "-lm", "-o"]).arg(&output).args(flags).output().unwrap();
    assert!(result.status.success(), "{}", String::from_utf8_lossy(&result.stderr));
    output
}

fn run(command: &mut Command, stdin: &[u8]) -> Output {
    let mut child = command.stdin(Stdio::piped()).stdout(Stdio::piped()).stderr(Stdio::piped()).spawn().unwrap();
    // The guest may exit without reading its input
    let _ = child.stdin.take().unwrap().write_all(stdin);
    child.wait_with_output().unwrap()
}

fn nightcrawler(uninit: &str, program: &PathBuf, stdin: &[u8]) -> Output {
    run(Command::new(NIGHTCRAWLER).args(["run", "--uninit", uninit]).arg(program), stdin)
}

fn warnings(output: &Output) -> Vec<String> {
    let reports = |line: &&str| line.contains("UninitFault") || line.contains("UninitUse");
    String::from_utf8_lossy(&output.stderr).lines().filter(reports).map(String::from).collect()
}

fn check_against_qemu(source: &str) {
    if !tools_present() { return; }
    let input = b"one\ntwo\n";
    // The first entry is the plain default: RVA23, PIE and dynamic linking
    for flags in [&[][..], &["-O2"], &["-O3"], &["-static", "-O2"], &["-static-pie"], &["-march=rv64gc", "-O2"]] {
        let program = compile(source, flags);
        let expected = run(Command::new("qemu-riscv64").args(["-cpu", "max", "-L", SYSROOT]).arg(&program), input);
        assert!(expected.status.code().is_some(), "QEMU failed on {source} {flags:?}");
        for uninit in ["off", "word", "precise", "strict"] {
            let actual = nightcrawler(uninit, &program, input);
            let context = format!("{source} {flags:?} --uninit {uninit}: {}", String::from_utf8_lossy(&actual.stderr));
            assert_eq!(String::from_utf8_lossy(&actual.stdout), String::from_utf8_lossy(&expected.stdout), "{context}");
            assert_eq!(actual.status.code(), expected.status.code(), "{context}");
        }
    }
}

#[test] fn integer_program_matches_qemu() { check_against_qemu("integer.c"); }
#[test] fn floating_point_program_matches_qemu() { check_against_qemu("floating.c"); }
#[test] fn string_functions_match_qemu() { check_against_qemu("strings.c"); }
#[test] fn vectorized_loops_match_qemu() { check_against_qemu("vectorized.c"); }
#[test] fn memory_and_files_match_qemu() { check_against_qemu("memory.c"); }
#[test] fn cpp_runtime_matches_qemu() { check_against_qemu("exceptions.cpp"); }
#[test] fn allocation_functions_match_qemu() { check_against_qemu("heap.c"); }
#[test] fn threads_and_signals_match_qemu() { check_against_qemu("threads.c"); }

// QEMU really creates files, so each run needs a fresh directory. NightCrawler
// must leave no trace of the same calls.
#[test]
fn file_changes_stay_in_the_guest() {
    if !tools_present() { return; }
    let program = compile("files.c", &[]);
    let root = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join(format!("files-{}", std::process::id()));
    std::fs::create_dir_all(&root).unwrap();
    std::fs::write(root.join("kept"), "host").unwrap();
    let expected = run(Command::new("qemu-riscv64").args(["-cpu", "max", "-L", SYSROOT]).arg(&program).current_dir(&root), b"");
    let actual = run(Command::new(NIGHTCRAWLER).arg("run").arg(&program).current_dir(&root), b"");
    assert_eq!(String::from_utf8_lossy(&actual.stdout), String::from_utf8_lossy(&expected.stdout));
    assert_eq!(actual.status.code(), Some(0));
    let left: Vec<_> = std::fs::read_dir(&root).unwrap().map(|e| e.unwrap().file_name()).collect();
    assert_eq!(left, ["kept"]);
    std::fs::remove_dir_all(&root).unwrap();
}

// QEMU has no quad precision, so this program checks itself against libgcc
#[test]
fn quad_precision_matches_libgcc() {
    if !tools_present() { return; }
    let program = compile("quad.c", &["-O1", "-frounding-math", "-fsignaling-nans"]);
    let output = nightcrawler("word", &program, b"");
    assert!(output.status.success(), "{}{}", String::from_utf8_lossy(&output.stdout), String::from_utf8_lossy(&output.stderr));
}

#[test]
fn word_mode_accepts_compiler_idioms() {
    if !tools_present() { return; }
    for flags in [&[][..], &["-O2"], &["-O3"]] {
        let program = compile("uninit_clean.c", flags);
        assert_eq!(warnings(&nightcrawler("word", &program, b"")), [""; 0], "{flags:?}");
        // Strict mode shows that the program does read unwritten bytes
        assert!(!warnings(&nightcrawler("strict", &program, b"")).is_empty(), "{flags:?}");
    }
}

#[test]
fn word_mode_reports_real_bugs() {
    if !tools_present() { return; }
    for flags in [&[][..], &["-O1"]] {
        let program = compile("uninit_bug.c", flags);
        assert_eq!(warnings(&nightcrawler("off", &program, b"abc")).len(), 0);
        let output = nightcrawler("word", &program, b"abc");
        assert!(warnings(&output).len() >= 3, "{flags:?}: {:?}", warnings(&output));
        // Each report lets the guest continue to the next bug
        assert_eq!(output.status.code(), Some(0));
    }
}

#[test]
fn heap_errors_stop_the_guest() {
    if !tools_present() { return; }
    let modes = [
        ("write-past", "WriteFault"),
        ("read-past", "ReadFault"),
        ("write-before", "WriteFault"),
        ("use-after-free", "UseAfterFree"),
        ("write-after-free", "UseAfterFree"),
        ("use-after-realloc", "UseAfterFree"),
        ("double-free", "DoubleFree"),
        ("free-inside", "InvalidFree"),
        ("free-stack", "InvalidFree"),
    ];
    let unset = ["unset", "unset-size", "unset-address"];
    for flags in [&["-O1"][..], &["-O1", "-static"]] {
        let program = compile("heap.c", flags);
        let check = |uninit: &str, heap: &str, mode: &str| {
            run(Command::new(NIGHTCRAWLER).args(["run", "--uninit", uninit, "--heap", heap]).arg(&program).arg(mode), b"")
        };
        for (mode, error) in modes {
            let output = check("word", "on", mode);
            let text = String::from_utf8_lossy(&output.stderr);
            assert!(text.contains(&format!("nightcrawler: {error}(")), "{flags:?} {mode}: {text}");
            assert_eq!(output.status.code(), Some(128 + 11), "{flags:?} {mode}");
        }
        // Undefined values draw a warning, and the guest continues
        for mode in unset {
            for uninit in ["word", "precise"] {
                let output = check(uninit, "on", mode);
                assert_eq!(warnings(&output).len(), 1, "{flags:?} {mode} {uninit}");
                assert_eq!(output.status.code(), Some(0), "{flags:?} {mode} {uninit}");
            }
        }
        // The C library itself notices none of these
        for mode in ["write-past", "read-past", "use-after-free", "write-after-free", "use-after-realloc"] {
            let output = check("off", "off", mode);
            assert_eq!(String::from_utf8_lossy(&output.stdout), "survived\n", "{flags:?} {mode}");
        }
    }
}

#[test]
fn fuzzer_labels_each_crash() {
    if !tools_present() { return; }
    let program = compile("crash.c", &[]);
    let output = run(Command::new(NIGHTCRAWLER)
        .args(["fuzz", "--cases", "400", "--max-instrs", "1000000"]).arg(&program), b"");
    let text = String::from_utf8_lossy(&output.stdout);
    for label in ["WriteFault(VirtAddr(4141414141414141))", "WriteFault(VirtAddr(0))", "Signal(6)", "ExecFault"] {
        assert!(text.contains(label), "missing {label} in:\n{text}");
    }
    let last = text.lines().last().unwrap();
    let field = |name: &str| -> u64 {
        let mut words = last.split_whitespace().skip_while(|&w| w != name);
        words.nth(1).unwrap().parse().unwrap()
    };
    assert_eq!(field("cases"), 400);
    assert!(field("crashes") > 100 && field("crashes") < 400, "{last}");
    assert!(field("timeouts") > 0, "{last}");
}

// Fuzz one program with a fixed seed, and return its output without the timings
fn fuzz(program: &PathBuf, extra: &[&str]) -> String {
    let output = run(Command::new(NIGHTCRAWLER).args(["fuzz", "--jobs", "1", "--seed", "1"]).args(extra).arg(program), b"");
    assert!(output.status.success(), "{}", String::from_utf8_lossy(&output.stderr));
    String::from_utf8_lossy(&output.stdout).lines().filter(|line| !line.starts_with('[')).map(|l| format!("{l}\n")).collect()
}

#[test]
fn feedback_solves_comparisons() {
    if !tools_present() { return; }
    for flags in [&[][..], &["-O2"]] {
        let program = compile("magic.c", flags);
        let arguments = ["--cases", "200000", "--uninit", "off"];
        let text = fuzz(&program, &arguments);
        assert!(text.contains("New fault: Signal(6)"), "{flags:?}:\n{text}");
        // One job with one seed repeats the whole session
        assert_eq!(text, fuzz(&program, &arguments), "{flags:?}");
    }
}

#[test]
fn sessions_continue_from_their_output() {
    if !tools_present() { return; }
    let program = compile("magic.c", &[]);
    let root = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join(format!("session-{}", std::process::id()));
    let output = root.to_str().unwrap();
    let count = |dir: &str| std::fs::read_dir(root.join(dir)).unwrap().count();
    fuzz(&program, &["--cases", "200000", "--uninit", "off", "--output", output]);
    let found = count("corpus");
    assert!(found >= 5, "{found} inputs");
    // The saved input reproduces the crash
    let fault = std::fs::read_dir(root.join("faults")).unwrap().next().unwrap().unwrap().path();
    assert!(fault.file_name().unwrap().to_str().unwrap().starts_with("Signal-"));
    let replay = nightcrawler("off", &program, &std::fs::read(&fault).unwrap());
    assert_eq!(replay.status.code(), Some(128 + 6));
    // A few cases suffice to load the corpus again
    let text = fuzz(&program, &["--cases", "100", "--uninit", "off", "--output", output]);
    assert!(text.contains(&format!("Loaded {found} inputs")), "{text}");
    std::fs::remove_dir_all(&root).unwrap();
}

// Randomized comparison of every instruction. Run tests/isa_diff.py directly for
// more cases or other seeds.
#[test]
fn instructions_match_qemu() {
    if !tools_present() { return; }
    let script = format!("{}/tests/isa_diff.py", env!("CARGO_MANIFEST_DIR"));
    let output = Command::new("python3").args([&script, NIGHTCRAWLER, "--count", "10"]).output().unwrap();
    assert!(output.status.success(), "{}{}", String::from_utf8_lossy(&output.stdout), String::from_utf8_lossy(&output.stderr));
}
