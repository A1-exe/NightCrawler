// End-to-end tests. They compile C and C++ programs with the RISC-V GCC, mostly
// with its default flags, and compare NightCrawler with QEMU.
//
// The tests need gcc-riscv64-linux-gnu, g++-riscv64-linux-gnu, qemu-user and
// python3, and one of them gdb-multiarch. Without those tools they report a skip
// and pass. The last tests cover the other architectures with the toolchains of
// tests/toolchains.sh.

use std::io::Write;
use std::path::PathBuf;
use std::process::{Command, Output, Stdio};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::OnceLock;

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
    // Several tests share a program and run at the same time. A rename shows them
    // either the old file or the new one, never half of it.
    static PARTS: AtomicUsize = AtomicUsize::new(0);
    let part = output.with_extension(format!("{}-{}.part", std::process::id(), PARTS.fetch_add(1, Ordering::Relaxed)));
    let result = Command::new(compiler).arg(source).args(["-w", "-lm", "-o"]).arg(&part).args(flags).output().unwrap();
    assert!(result.status.success(), "{}", String::from_utf8_lossy(&result.stderr));
    std::fs::rename(&part, &output).unwrap();
    output
}

// The core for sessions with one worker: the first that this process may use, so
// that `taskset` can move the tests
fn core() -> &'static str {
    static CORE: OnceLock<String> = OnceLock::new();
    CORE.get_or_init(|| nightcrawler::allowed_cores()[0].to_string())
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
#[test] fn loops_match_qemu() { check_against_qemu("loops.c"); }
#[test] fn far_memory_matches_qemu() { check_against_qemu("far.c"); }

#[test]
fn far_memory_matches_under_verify() {
    if !tools_present() { return; }
    let program = compile("far.c", &["-O2"]);
    let expected = run(Command::new("qemu-riscv64").args(["-cpu", "max", "-L", SYSROOT]).arg(&program), b"");
    assert_eq!(expected.status.code(), Some(0), "QEMU failed on far.c");
    let actual = run(Command::new(NIGHTCRAWLER).args(["run", "--engine", "verify"]).arg(&program), b"");
    let context = format!("far.c verify: {}", String::from_utf8_lossy(&actual.stderr));
    assert_eq!(String::from_utf8_lossy(&actual.stdout), String::from_utf8_lossy(&expected.stdout), "{context}");
    assert_eq!(actual.status.code(), expected.status.code(), "{context}");
}

#[test]
fn loops_match_under_verify() {
    if !tools_present() { return; }
    let program = compile("loops.c", &["-O2"]);
    let expected = run(Command::new("qemu-riscv64").args(["-cpu", "max", "-L", SYSROOT]).arg(&program), b"");
    assert_eq!(expected.status.code(), Some(0), "QEMU failed on loops.c");
    let actual = run(Command::new(NIGHTCRAWLER).args(["run", "--engine", "verify"]).arg(&program), b"");
    let context = format!("loops.c verify: {}", String::from_utf8_lossy(&actual.stderr));
    assert_eq!(String::from_utf8_lossy(&actual.stdout), String::from_utf8_lossy(&expected.stdout), "{context}");
    assert_eq!(actual.status.code(), expected.status.code(), "{context}");
}

#[test]
fn faults_leave_hot_loops_intact() {
    if !tools_present() { return; }
    let program = compile("loop_fault.c", &["-O2"]);
    let reports = ["interpreter", "jit", "verify"].map(|engine| {
        let result = run(Command::new(NIGHTCRAWLER).args(["run", "--engine", engine]).arg(&program), b"");
        assert_eq!(result.status.code(), Some(139), "{engine}: {}", String::from_utf8_lossy(&result.stderr));
        String::from_utf8_lossy(&result.stderr).into_owned()
    });
    assert!(reports[0].contains("ReadFault") && reports.iter().all(|report| *report == reports[0]), "{reports:?}");
}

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
    for label in ["WriteFault(VirtAddr(4141414141414141))", "WriteFault(VirtAddr(0))", "SIGABRT (signal 6)", "ExecFault"] {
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

// Each worker may use a single core, and no two workers share one
#[test]
fn workers_stay_on_their_cores() {
    if !tools_present() { return; }
    let program = compile("magic.c", &[]);
    let allowed = nightcrawler::allowed_cores();
    let last = allowed.last().unwrap();
    for (list, expected) in [("all".to_string(), allowed.clone()), (last.to_string(), vec![*last])] {
        let mut child = Command::new(NIGHTCRAWLER).args(["fuzz", "--cores", &list]).arg(&program)
            .stdin(Stdio::null()).stdout(Stdio::null()).spawn().unwrap();
        let tasks = PathBuf::from(format!("/proc/{}/task", child.id()));
        let pinned = || {
            let mut cores: Vec<usize> = std::fs::read_dir(&tasks).unwrap()
                .map(|task| task.unwrap().path())
                .filter(|task| task.file_name().unwrap().to_str().unwrap() != child.id().to_string())
                .filter_map(|task| {
                    let status = std::fs::read_to_string(task.join("status")).ok()?;
                    status.lines().find_map(|line| line.strip_prefix("Cpus_allowed_list:"))?.trim().parse().ok()
                }).collect();
            cores.sort();
            cores
        };
        let start = std::time::Instant::now();
        while pinned() != expected && start.elapsed().as_secs() < 20 {
            std::thread::sleep(std::time::Duration::from_millis(20));
        }
        let found = pinned();
        child.kill().unwrap();
        child.wait().unwrap();
        assert_eq!(found, expected, "--cores {list}");
    }
}

#[test]
fn vector_fuzzer_matches_single_lane() {
    if !tools_present() { return; }
    let program = compile("crash.c", &[]);
    let output = run(Command::new(NIGHTCRAWLER)
        .args(["fuzz", "--engine", "verify-vector", "--cores", core(), "--seed", "1", "--cases", "200", "--max-instrs", "1000000"])
        .arg(&program), b"");
    assert!(output.status.success(), "{}{}", String::from_utf8_lossy(&output.stdout), String::from_utf8_lossy(&output.stderr));
}

// Fuzz one program with a fixed seed, and return its output without the timings
fn fuzz(program: &PathBuf, extra: &[&str]) -> String {
    let output = run(Command::new(NIGHTCRAWLER).args(["fuzz", "--cores", core(), "--seed", "1"]).args(extra).arg(program), b"");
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
        assert!(text.contains("New fault: SIGABRT (signal 6)"), "{flags:?}:\n{text}");
        // One core with one seed repeats the whole session
        assert_eq!(text, fuzz(&program, &arguments), "{flags:?}");
    }
}

// The input meets the magic number only through an exclusive or, so no operand
// of the comparison shows up in it. The bytes that the operands share lead the
// way instead.
#[test]
fn value_profile_finds_a_magic_number_behind_a_xor() {
    if !tools_present() { return; }
    for flags in [&[][..], &["-O2"]] {
        let program = compile("value_profile.c", flags);
        let arguments = ["--cases", "400000", "--max-len", "64", "--value-profile", "on"];
        let text = fuzz(&program, &arguments);
        assert!(text.contains("New fault: SIGABRT (signal 6)"), "{flags:?}:\n{text}");
        assert_eq!(text, fuzz(&program, &arguments), "{flags:?}");
    }
}

// No edge and no comparison tells how far an input leads into a state machine
#[test]
fn register_coverage_opens_a_state_machine() {
    if !tools_present() { return; }
    let program = compile("registers.c", &["-O2"]);
    let arguments = ["--cases", "300000", "--max-len", "16", "--snapshot", "walk", "--input", "pointer=arg0,length=arg1"];
    assert!(!fuzz(&program, &arguments).contains("New fault"));
    for values in ["on", "8"] {
        let arguments = [&arguments[..], &["--register-coverage", values]].concat();
        let text = fuzz(&program, &arguments);
        assert!(text.contains("New fault"), "{values}:\n{text}");
        assert_eq!(text, fuzz(&program, &arguments), "{values}");
    }
    // Groups report what single runs do, with the checks in their code
    let output = run(Command::new(NIGHTCRAWLER)
        .args(["fuzz", "--engine", "verify-vector", "--cores", core(), "--seed", "1", "--cases", "4000", "--max-len", "16"])
        .args(["--register-coverage", "4"]).arg(&program), b"");
    assert!(output.status.success(), "{}", String::from_utf8_lossy(&output.stderr));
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
    assert!(fault.file_name().unwrap().to_str().unwrap().starts_with("SIGABRT-"));
    let replay = nightcrawler("off", &program, &std::fs::read(&fault).unwrap());
    assert_eq!(replay.status.code(), Some(128 + 6));
    // A few cases suffice to load the corpus again
    let text = fuzz(&program, &["--cases", "100", "--uninit", "off", "--output", output]);
    assert!(text.contains(&format!("Loaded {found} inputs")), "{text}");
    std::fs::remove_dir_all(&root).unwrap();
}

#[test]
fn a_fault_found_while_shortening_keeps_its_input() {
    if !tools_present() { return; }
    let program = compile("short.c", &["-O2"]);
    let root = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join(format!("short-{}", std::process::id()));
    std::fs::create_dir_all(root.join("seeds")).unwrap();
    std::fs::write(root.join("seeds/long"), [b'a'; 64]).unwrap();
    fuzz(&program, &["--cases", "50", "--corpus", root.join("seeds").to_str().unwrap(), "--output", root.to_str().unwrap()]);
    let faults: Vec<_> = std::fs::read_dir(root.join("faults")).unwrap().map(|entry| entry.unwrap().path()).collect();
    assert_eq!(faults.len(), 1, "{faults:?}");
    let input = std::fs::read(&faults[0]).unwrap();
    assert!(input.len() < 48, "{} bytes", input.len());
    let replay = nightcrawler("word", &program, &input);
    assert_eq!(replay.status.code(), Some(128 + 11), "{}", String::from_utf8_lossy(&replay.stderr));
    std::fs::remove_dir_all(&root).unwrap();
}

// What the last statistics of a session say, up to the speed, and the share of
// cases that ran in groups
fn summary(program: &PathBuf, engine: &str, cases: u32) -> (String, u32) {
    let output = run(Command::new(NIGHTCRAWLER)
        .args(["fuzz", "--cores", core(), "--seed", "3", "--uninit", "off", "--engine", engine, "--cases", &cases.to_string()])
        .arg(program), b"");
    assert!(output.status.success(), "{}", String::from_utf8_lossy(&output.stderr));
    let text = String::from_utf8_lossy(&output.stdout).into_owned();
    let last = text.lines().rfind(|line| line.starts_with('[')).unwrap();
    let share = last.split_once("| groups").map_or(0, |(_, share)| share.trim().trim_end_matches('%').parse().unwrap());
    (last[last.find("cases").unwrap()..last.find("| fcps").unwrap()].to_string(), share)
}

// The case limit may end a session in the middle of a group. Lanes behind that
// point must leave no trace, because the other engines never run their inputs.
#[test]
fn groups_and_single_lanes_agree_at_every_case_limit() {
    if !tools_present() { return; }
    let program = compile("magic.c", &["-O2"]);
    for cases in 56..80 {
        let (single, share) = summary(&program, "jit", cases);
        assert_eq!(share, 0);
        let (grouped, share) = summary(&program, "vector", cases);
        assert_eq!(single, grouped, "{cases} cases");
        // Some attempts to shorten an input run alone
        assert!(share > 80, "{share}% in groups");
    }
}

// The automatic choice depends on the clock, but the results must not
#[test]
fn a_session_that_changes_between_engines_finds_the_same() {
    if !tools_present() { return; }
    let program = compile("magic.c", &["-O2"]);
    // The first groups run after about a second of work. How many cases that takes
    // depends on the machine, so look for a session that is long enough.
    let mut cases = 250_000;
    let found = loop {
        let (found, share) = summary(&program, "auto", cases);
        if (1..100).contains(&share) { break found; }
        assert!(cases < 16_000_000, "{share}% in groups after {cases} cases");
        cases *= 2;
    };
    assert_eq!(found, summary(&program, "jit", cases).0);
}

// Start cases in the middle of a program, and hand them their input in every way
// that a harness knows
#[test]
fn harnesses_place_inputs_at_any_snapshot() {
    if !tools_present() { return; }
    let program = compile("harness.c", &["-O2"]);
    let root = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join(format!("harness-{}", std::process::id()));
    let session = |engine: &str, cases: &str, options: &[&str], arguments: &[&str]| {
        let _ = std::fs::remove_dir_all(&root);
        let output = run(Command::new(NIGHTCRAWLER)
            .args(["fuzz", "--cores", core(), "--seed", "1", "--max-len", "40", "--cases", cases, "--engine", engine])
            .arg("--output").arg(&root).args(options).arg(&program).args(arguments), b"");
        assert!(output.status.success(), "{options:?}: {}", String::from_utf8_lossy(&output.stderr));
        let text = String::from_utf8_lossy(&output.stdout).into_owned();
        text.lines().filter(|line| !line.starts_with('[')).map(|line| format!("{line}\n")).collect::<String>()
    };
    // Options, arguments of the program, input of the crash and what it causes
    let path = "/tmp/an input that no file of the host holds";
    let file = format!("file:{path}");
    let harnesses: [(&[&str], &[&str], &[u8], &str); 9] = [
        (&["--until", "exit"], &[], b"?", "SIGABRT (signal 6)"),
        (&["--snapshot", "parse", "--input", "pointer=arg0,length=arg1"], &[], b"PK", "ReadFault"),
        (&["--snapshot", "parse@3", "--input", "pointer=a0,length=a1", "--until", "return"], &[], b"PK", "ReadFault"),
        (&["--snapshot", "parse_line", "--input", "pointer=arg0,zero"], &[], b"<", "SIGABRT (signal 6)"),
        (&["--snapshot", "parse_price", "--input", "pointer=arg0,end=arg1"], &[], b"$", "ReadFault"),
        (&["--snapshot", "serve", "--input", "pointer=[[arg0]+8],length=[[arg0]+4]:4"], &[], b"PK", "ReadFault"),
        (&["--input", &file, "--until", "parse"], &[path], b"#", "ReadFault"),
        (&["--snapshot", "handle_packet", "--input", "at=packet,length=[packet_size]:4"], &[], b"N", "SIGABRT (signal 6)"),
        // Every round of a loop is one case
        (&["--snapshot", "handle_packet@9", "--input", "at=packet,length=[packet_size]:4", "--until", "handle_packet"], &[], b"N", "SIGABRT (signal 6)"),
    ];
    for (options, arguments, start, fault) in harnesses {
        let text = session("jit", "4000", options, arguments);
        assert!(text.contains(&format!("New fault: {fault}")), "{options:?}: {text}");
        // Both checks compare every register and every byte of memory
        session("verify", "40", options, arguments);
        session("verify-vector", "1000", options, arguments);
        assert_eq!(text, session("vector", "4000", options, arguments), "{options:?}");

        // The same options replay a crash
        let kind = fault.split([' ', '(']).next().unwrap();
        let crash = std::fs::read_dir(root.join("faults")).unwrap().map(|entry| entry.unwrap().path())
            .find(|path| path.file_name().unwrap().to_str().unwrap().starts_with(kind)).unwrap();
        let input = std::fs::read(crash).unwrap();
        assert!(input.starts_with(start), "{options:?}: {input:02x?}");
        let replay = |input: &[u8]| {
            let output = run(Command::new(NIGHTCRAWLER).arg("run").args(options).arg(&program).args(arguments), input);
            (output.status.code().unwrap(), String::from_utf8_lossy(&output.stderr).into_owned())
        };
        let (code, message) = replay(&input);
        assert!(code >= 128 && message.contains(fault), "{options:?}: {code} {message}");
        let (code, message) = replay(b"good");
        assert_eq!(code, 0, "{options:?}: {message}");
        assert_eq!(message.contains("the case ended at pc"), options[1] != "exit", "{options:?}: {message}");
    }
    std::fs::remove_dir_all(&root).unwrap();
}

#[test]
fn a_harness_that_cannot_work_says_why() {
    if !tools_present() { return; }
    let program = compile("harness.c", &["-O2"]);
    for (options, message) in [
        (&["--snapshot", "nothing"][..], "no file of the guest defines 'nothing'"),
        (&["--snapshot", "parse@99", "--input", "pointer=arg0"], "stopped after 4 of the 99 visits"),
        // The program calls this only after it has read its input
        (&["--snapshot", "__printf_chk"], "uses its input at pc"),
        (&["--snapshot", "parse", "--input", "pointer=[nowhere]"], "no file of the guest defines 'nowhere'"),
        (&["--snapshot", "parse", "--input", "at=0x10"], "does not fit"),
        (&["--input", "pointer=arg0"], "needs --snapshot"),
    ] {
        let output = run(Command::new(NIGHTCRAWLER).args(["fuzz", "--cores", core(), "--cases", "10"]).args(options).arg(&program), b"");
        assert!(!output.status.success(), "{options:?}");
        let text = String::from_utf8_lossy(&output.stderr);
        assert!(text.contains(message), "{options:?}: {text}");
    }
}

// Memory dumps of Windows, for programs and for whole machines
#[test]
fn windows_dumps_become_snapshots() {
    if Command::new("python3").arg("--version").output().is_err() { return eprintln!("skipped: Python is missing"); }
    let output = Command::new("python3").args([concat!(env!("CARGO_MANIFEST_DIR"), "/tests/windows_dump.py"), NIGHTCRAWLER]).output().unwrap();
    let report = String::from_utf8_lossy(&output.stdout);
    assert!(report.contains(" 0 failures"), "{report}{}", String::from_utf8_lossy(&output.stderr));
}

// A program that a debugger stopped finds the same faults as one that NightCrawler
// ran to the same function
#[test]
fn debuggers_capture_programs() {
    if !tools_present() { return; }
    if Command::new("gdb-multiarch").arg("--version").output().is_err() { return eprintln!("skipped: gdb-multiarch is missing"); }
    let source = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/guest/harness.c");
    let mut programs = vec![("riscv64", PathBuf::from("qemu-riscv64"), compile("harness.c", &["-O1"]), PathBuf::from(SYSROOT))];
    for (directory, prefix, qemu) in ARCHITECTURES {
        if !matches!(directory, "aarch64" | "x86-i686" | "mips32") || Command::new(qemu).arg("--version").output().is_err() { continue; }
        let Some((compiler, sysroot)) = toolchain(directory, prefix) else { continue };
        let program = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join(format!("captured-{directory}"));
        let result = Command::new(compiler).args(["-O1", "-w", source, "-o"]).arg(&program).output().unwrap();
        assert!(result.status.success(), "{}", String::from_utf8_lossy(&result.stderr));
        programs.push((directory, qemu.into(), program, sysroot));
    }
    for (name, qemu, program, sysroot) in programs {
        let root = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join(format!("capture-{name}-{}", std::process::id()));
        std::fs::create_dir_all(&root).unwrap();
        // The path of a socket has a limit of about a hundred bytes, so it is a relative one
        let mut stopped = Command::new(&qemu).current_dir(&root).arg("-L").arg(&sysroot).args(["-g", "gdb"]).arg(&program)
            .stdin(Stdio::null()).stdout(Stdio::null()).stderr(Stdio::null()).spawn().unwrap();
        for _ in 0..200 {
            if root.join("gdb").exists() { break; }
            std::thread::sleep(std::time::Duration::from_millis(10));
        }
        let output = Command::new("gdb-multiarch").current_dir(&root).args(["-q", "-nx", "-batch", "-iex", "set debuginfod enabled off"])
            .args(["-iex", &format!("set sysroot {}", sysroot.display()), "-ex", "target remote gdb", "-ex", "break *parse", "-ex", "continue"])
            .args(["-ex", concat!("source ", env!("CARGO_MANIFEST_DIR"), "/tools/capture.py"), "-ex", "capture state", "-ex", "kill"])
            .arg(&program).output().unwrap();
        let _ = stopped.kill();
        stopped.wait().unwrap();
        assert!(root.join("state/registers").exists(), "{name}: {}{}", String::from_utf8_lossy(&output.stdout), String::from_utf8_lossy(&output.stderr));

        let session = |from: &[&str], target: &PathBuf| {
            let output = run(Command::new(NIGHTCRAWLER)
                .args(["fuzz", "--cores", core(), "--seed", "1", "--max-len", "40", "--cases", "4000", "--input", "pointer=arg0,length=arg1", "--until", "return"])
                .arg("--sysroot").arg(&sysroot).args(from).arg(target), b"");
            assert!(output.status.success(), "{name}: {}", String::from_utf8_lossy(&output.stderr));
            let text = String::from_utf8_lossy(&output.stdout).into_owned();
            // Addresses differ between QEMU and NightCrawler
            let mut faults: Vec<String> = text.lines().filter(|line| line.starts_with("New fault"))
                .map(|line| format!("{} {}", line.split('(').next().unwrap(), line.split("input").nth(1).unwrap())).collect();
            faults.sort();
            assert!(!faults.is_empty(), "{name}: {text}");
            faults
        };
        assert_eq!(session(&[], &root.join("state")), session(&["--snapshot", "parse"], &program), "{name}");
        std::fs::remove_dir_all(&root).unwrap();
    }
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

// Directory of the toolchain, prefix of its programs, QEMU and the processor that
// QEMU plays. tests/toolchains.sh installs the toolchains.
const ARCHITECTURES: [(&str, &str, &str); 9] = [
    ("aarch64", "aarch64", "qemu-aarch64"),
    ("armv7-eabihf", "arm", "qemu-arm"),
    ("x86-64", "x86_64", "qemu-x86_64"),
    ("x86-i686", "i686", "qemu-i386"),
    ("mips32", "mips", "qemu-mips"),
    ("mips32el", "mipsel", "qemu-mipsel"),
    ("mips64", "mips64", "qemu-mips64"),
    ("mips64el", "mips64el", "qemu-mips64el"),
    ("mips64el-n32", "mips64el", "qemu-mipsn32el"),
];

fn toolchain(directory: &str, prefix: &str) -> Option<(PathBuf, PathBuf)> {
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("target/toolchains").join(directory);
    let suffix = if prefix == "arm" { "gnueabihf" } else { "gnu" };
    let triple = format!("{prefix}-buildroot-linux-{suffix}");
    let compiler = root.join(format!("bin/{triple}-gcc"));
    compiler.exists().then(|| (compiler, root.join(triple).join("sysroot")))
}

// The engines must agree with QEMU, and `verify` compares them step by step
#[test]
fn programs_run_on_every_architecture() {
    for (directory, prefix, qemu) in ARCHITECTURES {
        let Some((compiler, sysroot)) = toolchain(directory, prefix) else {
            eprintln!("skipped {directory}: tests/toolchains.sh installs its toolchain");
            continue;
        };
        for flags in [&["-O2"][..], &["-O0", "-static"]] {
            let program = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join(format!("everywhere-{directory}{}", flags.concat()));
            let source = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/guest/everywhere.c");
            let built = Command::new(&compiler).args(["-w", "-o"]).arg(&program).arg(source).args(flags).arg("-lm").output().unwrap();
            assert!(built.status.success(), "{directory}: {}", String::from_utf8_lossy(&built.stderr));
            let expected = run(Command::new(qemu).arg("-L").arg(&sysroot).arg(&program), b"");
            assert_eq!(expected.status.code(), Some(7), "{qemu}");
            for (engine, uninit) in [("interpreter", "word"), ("jit", "off"), ("jit", "word"), ("jit", "precise"), ("verify", "word")] {
                let actual = run(Command::new(NIGHTCRAWLER).args(["run", "--engine", engine, "--uninit", uninit, "--sysroot"])
                    .arg(&sysroot).arg(&program), b"");
                let context = format!("{directory} {flags:?} {engine} {uninit}: {}", String::from_utf8_lossy(&actual.stderr));
                assert_eq!(String::from_utf8_lossy(&actual.stdout), String::from_utf8_lossy(&expected.stdout), "{context}");
                assert_eq!(actual.status.code(), Some(7), "{context}");
            }
        }
    }
}

#[test]
fn high_32bit_mapping_matches_qemu() {
    for (directory, prefix, qemu) in [("x86-i686", "i686", "qemu-i386"), ("armv7-eabihf", "arm", "qemu-arm")] {
        let Some((compiler, sysroot)) = toolchain(directory, prefix) else {
            eprintln!("skipped {directory}: tests/toolchains.sh installs its toolchain");
            continue;
        };
        let program = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join(format!("high32-{directory}"));
        let source = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/guest/high32.c");
        let built = Command::new(&compiler).args(["-O2", "-w", "-o"]).arg(&program).arg(source).output().unwrap();
        assert!(built.status.success(), "{directory}: {}", String::from_utf8_lossy(&built.stderr));
        let expected = run(Command::new(qemu).arg("-L").arg(&sysroot).arg(&program), b"");
        assert_eq!(expected.status.code(), Some(0), "{qemu}: {}", String::from_utf8_lossy(&expected.stderr));
        for engine in ["interpreter", "jit", "verify"] {
            let actual = run(Command::new(NIGHTCRAWLER).args(["run", "--engine", engine, "--sysroot"])
                .arg(&sysroot).arg(&program), b"");
            let context = format!("{directory} {engine}: {}", String::from_utf8_lossy(&actual.stderr));
            assert_eq!(String::from_utf8_lossy(&actual.stdout), String::from_utf8_lossy(&expected.stdout), "{context}");
            assert_eq!(actual.status.code(), Some(0), "{context}");
        }
    }
}

#[test]
fn mips64el_high_static_runs_in_far_memory() {
    let Some((compiler, sysroot)) = toolchain("mips64el", "mips64el") else {
        eprintln!("skipped mips64el: tests/toolchains.sh installs its toolchain");
        return;
    };
    let program = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join("everywhere-mips64el-nopie");
    let source = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/guest/everywhere.c");
    let built = Command::new(&compiler).args(["-O2", "-static", "-no-pie", "-w", "-o"]).arg(&program).arg(source).arg("-lm").output().unwrap();
    assert!(built.status.success(), "mips64el: {}", String::from_utf8_lossy(&built.stderr));
    let expected = run(Command::new("qemu-mips64el").arg("-L").arg(&sysroot).arg(&program), b"");
    assert_eq!(expected.status.code(), Some(7), "qemu-mips64el");
    for engine in ["interpreter", "jit", "verify"] {
        let actual = run(Command::new(NIGHTCRAWLER).args(["run", "--mem", "64", "--engine", engine, "--sysroot"])
            .arg(&sysroot).arg(&program), b"");
        let context = format!("mips64el nopie {engine}: {}", String::from_utf8_lossy(&actual.stderr));
        assert_eq!(String::from_utf8_lossy(&actual.stdout), String::from_utf8_lossy(&expected.stdout), "{context}");
        assert_eq!(actual.status.code(), Some(7), "{context}");
    }
}

#[test]
fn random_instructions_match_the_reference() {
    for (arch, directory, prefix) in [
        ("aarch64", "aarch64", "aarch64"), ("arm", "armv7-eabihf", "arm"), ("thumb", "armv7-eabihf", "arm"), ("x86_64", "x86-64", "x86_64"),
        ("i386", "x86-i686", "i686"), ("mips", "mips32", "mips"), ("mips64el", "mips64el", "mips64el"),
    ] {
        if toolchain(directory, prefix).is_none() { continue; }
        let output = Command::new("python3").arg(concat!(env!("CARGO_MANIFEST_DIR"), "/tests/random_diff.py"))
            .args([NIGHTCRAWLER, arch, "--seed", "7", "--count", "4000"]).output().unwrap();
        let report = String::from_utf8_lossy(&output.stdout);
        assert!(report.contains(" 0 failures"), "{arch}: {report}{}", String::from_utf8_lossy(&output.stderr));
    }
}
