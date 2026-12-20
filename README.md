# NightCrawler
A Rust-based RISC-V emulator for snapshot fuzzing Linux ELF binaries.
Heavily derived from the work of Brandon Falk (gamozolabs).

## Usage
Fuzz a program that reads from stdin, or run it once in this terminal:

```sh
riscv64-linux-gnu-gcc program.c -o program
cargo run --release -- fuzz ./program
cargo run --release -- run ./program arg1 arg2
```

`cargo run --release -- --help` lists every option. Without arguments, NightCrawler fuzzes `./test_overflow`.

Shared libraries come from `/usr/riscv64-linux-gnu`, where Ubuntu's cross compiler installs them. Use `--sysroot` to select another directory.

## Fuzzing
NightCrawler runs the program up to its first read from stdin and takes a snapshot there. Each case starts from that snapshot with a new input.

Branches and indirect jumps report coverage. An input that reaches new code joins the corpus, and later cases mutate it. The fuzzer also watches the values that the program compares, and writes them into the input. Magic numbers, strings and length fields therefore rarely stop it.

```sh
nightcrawler fuzz --corpus seeds --output session ./program
nightcrawler run ./program < session/faults/WriteFault-11f48
```

With `--output`, the session saves its corpus to `session/corpus` and one input for each fault to `session/faults`. File names carry the kind of fault and the code address. A later session with the same directory continues from its corpus. Without `--output`, the fuzzer writes no files.

## Guest support
NightCrawler executes 64-bit user-mode programs, including those that Ubuntu's `riscv64-linux-gnu-gcc` builds with default flags. It implements:

- **Integers:** RV64I with the M, A, C and B extensions, conditional operations, compare-and-swap, and byte and halfword atomics
- **Floating point:** half, single, double and quad precision, and bfloat16 conversions
- **Vectors:** version 1.0 with 128-bit registers, plus half precision, bfloat16, bit manipulation and carry-less multiplication
- **Cryptography:** the scalar and vector instructions for AES, SHA-2, SM3, SM4 and GHASH

Guests may create threads, handle signals, and use files, pipes and timers. Threads take turns on one host thread. Time and random numbers depend only on the instruction count, so equal input gives an equal run.

These limits remain:
- The privileged architecture, RV32 and RV32E do not exist here, so NightCrawler cannot boot a kernel.
- Guests cannot start other processes.
- Guests read the files of the host. Their changes to files stay in memory and disappear when the guest ends.
- A memory fault ends the case as a crash, even if the guest handles `SIGSEGV`.

## Memory checks
Every byte of guest memory has its own permissions, so an access one byte behind an allocation faults.

NightCrawler serves `malloc`, `free` and related functions itself. It leaves a gap behind each allocation and delays the reuse of freed memory. Reports tell apart use after free, double free and invalid free. The check needs the symbol names of these functions, so it skips a stripped static binary. `--heap off` runs the C library's own functions instead, which matters for programs that inspect `errno` after a failed allocation.

### Uninitialized memory
NightCrawler also tracks which bytes a program has written. Compilers copy unwritten bytes on purpose, for example in the padding of a structure. Undefined values may therefore travel through registers and memory, and a report appears only once such a value decides a branch, an address, an allocation size or a system call. `--uninit` selects the policy:

| Mode | Effect |
| --- | --- |
| `off` | Never reports uninitialized memory |
| `word` (default) | A store also initializes unwritten bytes in the same 8-byte word. Library functions that compare whole words cause no reports, but a bug hides if the unwritten field shares a word with a written one |
| `precise` | A store initializes exactly its own bytes. This finds such bugs, and reports `strcmp` and similar functions that read past the end of a string |
| `strict` | Faults at every load of an unwritten byte, harmless or not |

A report never stops the guest, and the fuzzer counts these cases apart from crashes.

## Tests
`cargo test` runs everything. The end-to-end tests need `gcc-riscv64-linux-gnu`, `g++-riscv64-linux-gnu`, `qemu-user` and Python 3, and skip themselves if a tool is missing.

`tests/isa_diff.py` compares each instruction with QEMU on random operands. Run it directly for more cases:

```sh
python3 tests/isa_diff.py target/release/nightcrawler --count 300 --seed 7
```

`bench/` holds the programs behind the speed figures in the design documents.

## Future
The next step replaces the direct interpreter with an intermediate language. That language will carry more instruction sets, a JIT, and a vectorized emulator that runs several guests at once:

- [docs/design.md](docs/design.md) records the decisions and their evidence.
- [docs/il.md](docs/il.md) specifies the intermediate language.
- [docs/vector.md](docs/vector.md) describes vectorized emulation.
- [docs/roadmap.md](docs/roadmap.md) lists the milestones.

Further ahead lie whole-system emulation and symbolic analysis for concolic (concrete and symbolic) fuzzing.

## Current
This project is an educational project, primarily centered around learning:
- More about implementing userland and system emulators.
- How to implement coverage and feedback from scratch.
- The process for implementing an fuzzer, especially one that is emulator-based fuzzer.
- How to write and maintain more code in Rust.
