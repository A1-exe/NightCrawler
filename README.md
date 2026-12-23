# NightCrawler
NightCrawler is a snapshot fuzzer and emulator, written in Rust, for programs built for RISC-V, ARM, x86 and MIPS. It starts Linux programs by itself, and it fuzzes single functions of Linux kernels, firmware and Windows code from snapshots that a debugger took. It translates guest code into one intermediate language. An interpreter, a scalar JIT and a vector engine that runs four inputs at once execute that language.

Heavily derived from the work of Brandon Falk (gamozolabs).

## Usage
Build a Linux binary for any supported guest, then fuzz it over stdin or run it once in the terminal:

```sh
riscv64-linux-gnu-gcc program.c -o program
cargo run --release -- fuzz ./program
cargo run --release -- run ./program arg1 arg2

aarch64-linux-gnu-gcc program.c -o program-arm64
cargo run --release -- run ./program-arm64
```

NightCrawler reads the ELF header (`e_machine`, class, byte order, and MIPS ABI flags) to pick the guest architecture automatically. Running `cargo run --release -- --help` prints the command summary. Without a program path, NightCrawler fuzzes `./test_overflow`.

Dynamic binaries load shared libraries from a sysroot. NightCrawler checks candidate directories in order and picks the first one that contains a `lib` subdirectory: `/` first for x86-64 guests, then the Buildroot toolchain path under `target/toolchains/<toolchain>/<triple>-buildroot-linux-gnu[eabihf]/sysroot`, and finally the host cross-compiler directory such as `/usr/riscv64-linux-gnu` or `/usr/aarch64-linux-gnu`. Pass `--sysroot` to choose another directory.

The guest's environment holds one variable, `LD_BIND_NOW=1`. It makes the dynamic linker resolve every library function before the snapshot, because a lookup at the first call would run again in each fuzz case.

To fuzz code that NightCrawler cannot start, stop it with a debugger at the function that matters and save the state into a directory. `fuzz` and `run` accept this directory in place of a program:

```sh
cargo run --release -- fuzz --output session ./state
```

[docs/snapshots.md](docs/snapshots.md) shows the steps for a Linux program, a Linux kernel, firmware, a Windows program and a Windows kernel.

The host must run Linux on an x86-64 processor with AVX2, FMA, BMI, LZCNT and POPCNT, such as Intel Haswell or AMD Zen and anything later. NightCrawler checks for them when it starts.

## Demo
[`demo/run.sh`](demo/run.sh) compiles a small image parser with a heap overflow for all twelve guests, finds the bug on each one, and replays the crashing input. [demo/README.md](demo/README.md) shows a screenshot of every session. [`demo/targets.sh`](demo/targets/README.md) runs 27 small test programs from LLVM, LibAFL and Google, and lists what NightCrawler finds in each. [`demo/snapshots`](demo/snapshots/README.md) holds a kernel module, firmware for a Cortex-M3 and a Windows library to take snapshots of.

![NightCrawler finds the overflow on RISC-V](demo/screenshots/riscv64.png)

## Options
| Option | Default | Effect |
| --- | --- | --- |
| `--uninit <off\|word\|precise\|strict>` | `word` | Sets the policy for reads of uninitialized memory |
| `--heap <on\|off>` | `on` | Intercepts `malloc`, `free`, and related calls to check heap bounds and lifetimes |
| `--strings <native\|guest>` | `native` | Serves functions such as `memcpy` and `strlen` itself, with a check of exactly the bytes that they may touch. `guest` runs the program's own code (see [String functions](#string-functions)) |
| `--divide-by-zero <fault\|value>` | `fault` | Stops the guest with `DivideError` at an integer division by zero. RISC-V, AArch64, 32-bit ARM and MIPS processors return a value instead, which `value` keeps |
| `--sysroot <dir>` | First existing candidate | Sets the root directory for guest shared libraries and shadowed system paths |
| `--mem <MiB>` | `64` | Sets guest memory beyond the program, or caps allocations inside a 32-bit guest's 4 GiB window |
| `--engine <auto\|vector\|jit\|interpreter\|verify\|verify-vector\|verify-trace>` | `auto` | Chooses the execution engine for both `fuzz` and `run` |
| `--snapshot <input\|place[@n]>` | `input` | Starts every case before the program first uses its input, or at the n-th visit to a function or an address |
| `--input <stdin\|file:path\|list>` | `stdin` | Puts the input into stdin, a file, or memory, for example `pointer=arg0,length=arg1` |
| `--until <exit\|return\|place>` | `exit`, or `return` for a function that gets its input in memory | Ends every case at the end of the process, at the return of the function, or at an address |
| `--strace <on\|off>` | `off` | Prints every guest system call and its result to stderr |
| `--profile <off\|on\|places>` | `off` | Reports host TSC cycle shares by activity, and hot addresses under `places` |
| `--max-instrs <n>` | Unlimited (`run`); 50x slowest corpus entry (`fuzz`) | Caps guest instructions per run or case (`fuzz` clamps the automatic limit between 1,000,000 and 1,000,000,000) |
| `--corpus <dir>` | None | (`fuzz`) Loads initial seed files from `<dir>` in sorted name order |
| `--output <dir>` | None | (`fuzz`) Saves corpus entries to `<dir>/corpus` and fault inputs to `<dir>/faults`; later runs resume from `<dir>/corpus` |
| `--max-len <n>` | `4096` | (`fuzz`) Caps fuzz input length in bytes |
| `--value-profile <on\|off>` | `off` | (`fuzz`) Counts how many bytes the two operands of a branch on equality share, as extra coverage (see [Fuzzing](#fuzzing)) |
| `--register-coverage <off\|on\|n>` | `off` | (`fuzz`) Also keeps inputs that do something new to a register in which the inputs of a group differ: the first `n` values at a place (`on`: 16), then a new lowest or highest one. Needs the engine `auto`, `vector` or `verify-vector` (see [Fuzzing](#fuzzing)) |
| `--solver <on\|off>` | `on` | (`fuzz`) Traces new inputs and solves the comparisons that they met |
| `--dictionary <file>` | None | (`fuzz`) Adds tokens to insert into inputs. The file uses the format of AFL and libFuzzer: one `"value"` or `name="value"` per line, with `\xNN` for any byte |
| `--cores <all\|list>` | First two cores | (`fuzz`) Starts one worker for each core and pins it there. `all` takes every core that the process may use, and a list such as `0,2,4-7` names single cores and ranges |
| `--cases <n>` | Unlimited | (`fuzz`) Stops the session after `<n>` cases |
| `--seed <n>` | Host `rdtsc` | (`fuzz`) Seeds the RNG; equal seeds with a single core repeat a session exactly |

| Engine | Effect |
| --- | --- |
| `auto` | Measures `vector` against `jit` during the session and uses the faster one. The default |
| `vector` | Fuzzes with groups of four inputs. It runs at 0.7 to 1.2 times the speed of `jit` on parsers, and at up to 4.3 times on hashes and other loops of arithmetic. `run` has a single guest and uses the scalar JIT instead |
| `jit` | Translates code for one input at a time |
| `interpreter` | Runs the intermediate language step by step. Slow, and the reference for the others |
| `verify` | Runs the JIT, repeats each stretch in the interpreter, and stops at the first difference |
| `verify-vector` | Fuzzes with groups, repeats each lane in the interpreter, and stops at the first difference |
| `verify-trace` | Fuzzes like `jit`, traces each input for the comparison solver both in translated code and in the interpreter, and stops at the first difference in comparisons, compared buffers, counts of values that held, edges, registers or exit |

Guests with 32-bit registers (RV32, i386, 32-bit ARM, and MIPS o32) reserve a 4 GiB flat address window when the host permits it, and `--mem` caps how much memory the allocator hands out. Guests with 64-bit registers use `--mem` to size the flat window beyond the program image.

With `--strace on`, NightCrawler writes one line per system call to stderr, showing the thread ID, call name, decoded ASCII string arguments, and return value. Passing `--profile on` prints host time-stamp counter cycles, entry counts, guest instruction counts, translation metrics, memory-check counts, and estimated clock overhead. For address-level detail, `--profile places` starts a 100-microsecond `ITIMER_PROF` sampling timer (`SIGPROF`) that maps host program-counter samples back to Rust binaries, rare JIT paths, and guest addresses, then lists the costliest `(activity, guest PC)` pairs. Two environment variables tune `places`: `NIGHTCRAWLER_SAMPLES` writes host Rust-code samples (`<count> <offset_hex> <activity>\t<file>`) to the given path, and `NIGHTCRAWLER_PLACES` sets how many hot places the report prints (default `40`).

## Fuzzing
NightCrawler executes the target until its first `read`, `readv`, or `pread64` from stdin and takes a snapshot there. Each fuzz case resets to that snapshot with a fresh input buffer.

Three options move the snapshot, the input and the end of a case. This session starts each case at the function `parse(data, size)`, hands it the input as arguments, and stops when it returns:

```sh
nightcrawler fuzz --snapshot parse --input pointer=arg0,length=arg1 --output session ./program
```

[docs/harness.md](docs/harness.md) explains how to pick a snapshot and pair it with an input in stdin, a file, or memory. [docs/targets.md](docs/targets.md) shows which compiler flags and which parts of a program cost the most speed.

Conditional branches and indirect jumps report edge coverage. When an input hits new edges, the worker trims unused bytes and adds it to the shared corpus. It then replays the input under tracing, which records the operands of comparisons and the buffers that reach `memcmp`, `bcmp`, `__memcmpeq`, `strcmp`, `strncmp`, `strcasecmp`, `strncasecmp`, `strlen`, `strnlen`, `strstr` and `memmem`. The solver writes each operand into the input in place of the other: in either byte order, as decimal text, and for two neighbouring operands at once, which covers both halves of a 64-bit comparison on a 32-bit guest. Magic numbers, strings, and length checks therefore seldom block progress.

Some checks pay off only together: four letters that each set one bit, or a byte loop in which the fifth matching byte reaches no new edge. For these, a solved input counts as progress if the value that it aims at holds in more comparisons than in any earlier input of the chain. The worker follows such a chain for up to 64 steps. Tracing runs in translated code of its own, which logs the operands of every comparison, and the chains of a worker may take only a 512th of its instructions, plus 400,000 at the start.

Between these steps, the mutator changes inputs as the havoc stage of AFL and LibAFL does. It flips, sets and adjusts bytes and integers, uses their lists of interesting values, inserts, deletes, fills and swaps blocks, takes pieces of other inputs, and inserts the tokens that the solver collected. `--dictionary` adds tokens of your own.

The solver cannot undo a calculation, so a magic number behind an exclusive or with a key in memory stays out of its reach. `--value-profile on` helps there: every branch on equality also counts how many bytes its two operands share, so an input that gets one more byte right reaches new coverage. The option costs about 30% of the speed on the JSON parser, and an earlier trial measured fewer edges with such a signal on real programs, so it stays off by default.

Some programs make progress that no branch shows: a state machine that reads its transitions from a table, or a counter without a comparison. `--register-coverage on` follows such progress in the registers, by comparing the four inputs of a group with each other ([docs/vector.md](docs/vector.md#register-coverage)). On ordinary parsers such a session finds fewer edges, so run it beside a normal one. Choose 64 instead of `on` if the machine may have more than 16 states.

```sh
nightcrawler fuzz --corpus seeds --output session ./program
nightcrawler run ./program < session/faults/WriteFault-11f48
```

With `--output`, the fuzzer stores corpus files in `session/corpus` (using each input's 64-bit FNV-1a hash as the file name) and saves one trimmed reproducer per unique fault kind and address in `session/faults`. File names carry the fault kind and hexadecimal address (using the jump source for `ExecFault`). A signal goes by its name, as in `SIGABRT-11f48`, and the reports add its number: `SIGABRT (signal 6)`. Starting another session with the same directory reloads its corpus. Without `--output`, NightCrawler writes no files.

A case that uses up its instructions counts as a timeout. A session saves the first eight places where that happens as `Timeout-<address>` faults, without trimming them. Replay such an input with `--max-instrs`, because the guest does not end on its own, and expect it to stop at another address in the same loop.

## Guests
| Architecture | Supported | Lacks |
| --- | --- | --- |
| RISC-V (`RV64`, `RV32`) | RV64I/RV32I, M, A, C, B, Zicond, Zacas, Zabha, Zalasr; half, single, double, quad, and bfloat16 FP; V 1.0 (128-bit registers, Zvbb, Zvbc, Zvfh, Zvfbfmin, Zvfbfwma); scalar and vector crypto (AES, SHA-2, SM3, SM4, GHASH) | RV32E, privileged instructions |
| AArch64 | ARMv8 base, ARMv8.1 atomics, scalar FP, base NEON/ASIMD | Cryptography extensions, SVE, privileged instructions |
| 32-bit ARM | ARMv7 A32 and Thumb-2, VFPv4 (16 double registers), packed/saturating media ops, Linux `kuser` helpers (`0xFFFF0FA0`, `0xFFFF0FC0`, `0xFFFF0FE0`) | NEON, privileged instructions |
| x86-64 and i386 | Base integer set, MMX, SSE through SSE4.2, POPCNT, x87 | AVX, AVX2, x86-64 vsyscall page, privileged instructions |
| MIPS (`o32`, `n32`, `n64`, big and little endian) | MIPS32 and MIPS64 releases 1 to 5 (tests run against R2 toolchains), 32- and 64-bit FPU modes, legacy and IEEE 754-2008 NaNs | Release 6, MSA, DSP, microMIPS, MIPS16, privileged instructions |

The kernel layer (`src/sys.rs`, `src/threads.rs`, `src/files.rs`, `src/loader.rs`) supports threads via `clone` (`CLONE_VM | CLONE_THREAD`, up to 1,024 threads), futexes, signals with alternate stacks and `rt_sigreturn` trampolines, pipes, files, and interval timers. Guest threads take turns on one host thread in 10,000-instruction slices. Virtual clocks, thread switches, `getrandom`, and the loader's fixed `AT_RANDOM` bytes depend solely on the instruction count, so identical input produces an identical run.

These kernel limits remain:
- NightCrawler cannot boot a kernel, because it emulates no devices, interrupts or page tables. It fuzzes functions of a kernel from a [snapshot](docs/snapshots.md) instead.
- Guests cannot start other processes (`fork` and `execve` do not exist, and `clone` without `CLONE_VM | CLONE_THREAD` returns `ENOSYS`).
- Guests read host files, while file writes, creations, and deletions stay in memory (up to 256 MiB written and 1,024 open descriptors) and vanish when the guest exits.
- Any memory fault ends the run as a crash, even if the guest installs a `SIGSEGV` handler.

## Memory checks and uninitialized memory
Every byte of guest memory carries its own permission byte, so a one-byte overflow past an allocation faults immediately.

NightCrawler replaces `malloc`, `calloc`, `realloc`, `free`, `memalign`, `aligned_alloc`, `posix_memalign`, `valloc`, `pvalloc`, and `malloc_usable_size`. It places an inaccessible gap behind every block (16 bytes, or 64 bytes on x86-64 and i386) and holds freed blocks in quarantine before reuse. Fault reports distinguish `UseAfterFree`, `DoubleFree`, and `InvalidFree`. Interception depends on ELF symbol tables, so it skips stripped static binaries. Pass `--heap off` to run the C library's allocator instead, which matters when a guest inspects `errno` after a failed allocation.

Beyond the flat window, 64-bit guests may map up to 256 MiB of far memory (`FAR_SIZE`) in 1 MiB pieces at addresses below `1 << 47` (`src/mmu.rs`: `reach`). A snapshot from a debugger may hold up to 2 GiB at any address.

NightCrawler also tracks which bytes the guest wrote. Compilers copy padding inside structures with wide loads, so undefined bits travel through registers and memory until they decide a branch, an address, an allocation size, or a system call. `--uninit` selects the policy:

| Mode | Effect |
| --- | --- |
| `off` | Never reports uninitialized memory |
| `word` (default) | A store defines every byte in the same 8-byte word, silencing whole-word library scans while hiding an unwritten field that shares a word with a written one |
| `precise` | A store defines only its own bytes, catching sub-word bugs while flagging `strcmp` and similar word-wide scans |
| `strict` | Reports every load of an unwritten byte, harmless or not |

A report never stops the guest, and the fuzzer counts these cases apart from crashes.

On x86-64, every `call` also forgets the 128 bytes below the new stack pointer, where a function that calls no other may keep its variables without moving the stack pointer. Data that an earlier call left there no longer counts as written.

### String functions
The memory and string functions of a C library read whole words or vectors, and run past the end of a string on the way. NightCrawler therefore serves these calls itself: `memcpy`, `memmove`, `mempcpy`, `memset`, `memcmp`, `bcmp`, `__memcmpeq`, `memchr`, `memrchr`, `rawmemchr`, `memmem`, `strlen`, `strnlen`, `strcmp`, `strncmp`, `strcasecmp`, `strncasecmp`, `strchr`, `strchrnul`, `strrchr`, `strstr`, `strcpy`, `stpcpy`, `strncpy` and `strcat`.

- **Exact checks.** A call that touches one byte too many stops the guest, and the report names the caller.
- **Fewer false reports.** Under `word` and `precise`, a call whose result depends on an unwritten byte reports `UninitUse` at that byte. Copies move unwritten bytes along without a report.
- **Speed.** libxml2 on x86-64 gained 41% when these replacements arrived.
- **Fewer edges.** The replacements count no edges of the library, so do not compare the edges of a session with those of an older version.

Like the replacements for `malloc`, they depend on symbols, and a stripped static binary keeps its own functions.

`--strings guest` runs the program's own code. NightCrawler then only checks the arguments of the functions that compare or measure strings. Some functions of glibc cause false reports this way, because they decide branches with bytes behind the end of a string and correct the result later. I know of `strchr` and `strcmp` on i386. On x86-64, `strchr` can even cause a false `ReadFault`, because it loads the first 64 bytes of a string before it looks for the end. NightCrawler does not serve `strspn` and `strcspn`, so both still cause false reports on AArch64.

## Tests and toolchains
`cargo test` runs unit tests and the integration suite in `tests/guest.rs`. The RISC-V integration tests require `gcc-riscv64-linux-gnu`, `g++-riscv64-linux-gnu`, `qemu-user`, and Python 3, and skip themselves when any tool is absent. The test that captures programs also needs `gdb-multiarch`. Multi-architecture tests in `tests/guest.rs` compile `tests/guest/everywhere.c` (plus `high32.c` for i386 and ARM) with the cross toolchains in `target/toolchains/` and compare the interpreter, scalar JIT, and `--engine verify` against QEMU.

Four Python scripts under `tests/` exercise instructions, tables and snapshots directly:
- `tests/isa_diff.py` compares RISC-V instructions with `qemu-riscv64` on randomized operands (`python3 tests/isa_diff.py target/release/nightcrawler --count 300 --seed 7`).
- `tests/random_diff.py` draws random instruction words for `aarch64`, `x86_64`, `i386`, `arm`, `thumb`, `mips`, `mipsel`, `mips64`, and `mips64el` and checks them against QEMU or the host loader (`python3 tests/random_diff.py target/release/nightcrawler aarch64 --count 4000 --seed 7`).
- `tests/windows_dump.py` builds small Windows dumps of several kinds, converts them with `tools/windows_dump.py` and fuzzes the results (`python3 tests/windows_dump.py target/release/nightcrawler`).
- `tests/syscall_table.py` regenerates `src/syscalls.rs` from the kernel headers of the installed toolchains.

Two shell scripts fetch or build cross toolchains without root:
- `tests/toolchains.sh [arch...]` downloads Bootlin Buildroot toolchains (`aarch64`, `armv7-eabihf`, `x86-64`, `x86-i686`, `mips32`, `mips32el`, `mips64el-n32`, `riscv32-ilp32d`) and Debian Trixie cross packages (`mips64`, `mips64el`) into `target/toolchains/` (about 1 GB to download, 4 GB on disk for all ten).
- `tests/rv64gc_sysroot.sh` builds GCC 15.2.0 and glibc 2.43 for plain `rv64gc` (no RVV or Zbb instructions) and installs the compiler and stripped sysroot into `target/toolchains/riscv64-rv64gc/`.

Use the verification engines to cross-check generated code against the interpreter:

```sh
nightcrawler run --engine verify ./program
nightcrawler fuzz --engine verify-vector --cores 0 --seed 1 --cases 200 ./program
nightcrawler fuzz --engine verify-trace --cores 0 --seed 1 --cases 200 ./program
```

`bench/` holds the programs behind the speed figures in the design documents. `bench/engines.sh` compares the engines on six of them and fails if `auto` falls more than 5% behind the JIT. Each case there covers only the function under test, from its first instruction to its return.

## Documents
- [docs/harness.md](docs/harness.md) explains how to choose the snapshot and place the input.
- [docs/targets.md](docs/targets.md) shows how to build a target so that it runs fast.
- [docs/design.md](docs/design.md) records the architecture, design decisions, and evidence.
- [docs/il.md](docs/il.md) specifies the intermediate language and the loop-graph tier.
- [docs/vector.md](docs/vector.md) describes four-lane AVX2 vectorized emulation.
- [docs/avx512.md](docs/avx512.md) explains why gamozolabs' AVX-512 emulator beats it, and what we did about the gap.
- [docs/roadmap.md](docs/roadmap.md) tracks the performance steps and measurements.
- [docs/snapshots.md](docs/snapshots.md) shows how to fuzz Linux kernels, firmware and Windows code from the state that a debugger saved.

## Current
This project is an educational project, primarily centered around learning:
- More about implementing userland and system emulators.
- How to implement coverage and feedback from scratch.
- The process for implementing an fuzzer, especially one that is emulator-based fuzzer.
- How to write and maintain more code in Rust.
