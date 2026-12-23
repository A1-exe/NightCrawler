# Design: one emulator for many instruction sets

NightCrawler translates the machine code of every guest into one intermediate language (IL). Guests may use RISC-V, AArch64, 32-bit ARM, x86-64, i386 or MIPS. An interpreter, a scalar JIT and a vector engine execute the language on x86-64 Linux hosts. This document records the decisions, the evidence for each one, and the structure that came out of them. Five companions cover the details:

- [il.md](il.md) specifies the intermediate language and the graph tier.
- [vector.md](vector.md) describes vectorized emulation.
- [avx512.md](avx512.md) compares it with gamozolabs' AVX-512 emulator.
- [harness.md](harness.md) explains how to choose the snapshot and place the input.
- [targets.md](targets.md) shows how to build programs that run fast.
- [roadmap.md](roadmap.md) tracks the performance steps and measurements.

## Decisions

| Question | Decision |
| --- | --- |
| Custom IL or an existing one? | Custom, and small (`src/il/`) |
| Who writes the front ends? | We write every front end by hand in Rust (`src/lift/`), after dropping the earlier plan to read Ghidra's SLEIGH specifications |
| Which code generator? | Our own x86-64 and AVX2 emitter (`src/jit/`) |
| What comes first? | The scalar JIT first, then loop graphs, then the AVX2 vector engine |

### Why the language is custom

Vectorized emulation puts demands on a language that general-purpose ones do not meet. One translated block runs for four virtual machines at once, so a branch inside a block, a hidden fault or an undefined shift result becomes a correctness problem in every lane. The IL must also state the checks that make this project a fuzzer: byte permissions, undefined bits and coverage.

| Candidate | Strength | Reason against it |
| --- | --- | --- |
| LLVM IR | Best optimizer | Compiles slowly, and gives overflowing shifts and similar cases no fixed result. Precise guest faults fight its memory model |
| Cranelift IR | Fast, written in Rust | The x64 back end rejects any vector wider than 128 bits, so it can never produce the vector engine's code |
| VEX | Covers many instruction sets | Large, with hundreds of operations that each back end must support, and written in C |
| QEMU TCG | Mature front ends | Ties the project to QEMU's build and its scalar execution model |
| P-code | Small, with over 35 processor families | Allows jumps within an instruction, and its reference names no rounding modes, exception flags, or vector operations |

P-code comes closest. Icicle, an open-source fuzzing emulator in Rust, proves that the route from SLEIGH through P-code to a JIT works. Its JIT relies on Cranelift and runs one guest at a time, which is where our goals part ways.

gamozolabs made the same choice and wrote FalkIL. His MMU article calls it "a simple SSA IL", and his introduction announces an article on its "specific designs for vectorized emulation". His blog lists no such article, and he keeps the emulator closed, so NightCrawler follows his ideas rather than his code.

### Why we write the front ends by hand

The original plan proposed writing only RISC-V by hand and reading Ghidra's SLEIGH specifications through Icicle's `sleigh-compile`, `sleigh-runtime`, and `pcode` crates for AArch64, x86, ARM, and MIPS. Counting named but undefined operations in Ghidra commit `795a611` showed how much SLEIGH leaves unfinished:

| Specification | Instructions | With an undefined operation |
| --- | --- | --- |
| AArch64 base | 624 | 164 |
| AArch64 NEON | 1,780 | 734 |
| ARM | 431 | 174 |
| ARM NEON | 573 | 373 |
| MIPS32 | 272 | 65 |
| x86 general, with MMX and SSE | 1,820 | 522 |
| x86 AVX | 359 | 253 |
| x86 AVX2 | 149 | 134 |
| RISC-V vector | 475 | 475 |

A text search produced these numbers, so treat them as estimates. About a quarter of the instructions or more in every specification, and the whole vector extension of RISC-V, would still need code of our own.

The project therefore uses no part of SLEIGH, and `elf` is its only dependency. The front ends in `src/lift/` translate directly into the IL. Helpers in Rust take the instructions that the IL does not express, such as RISC-V vectors, x87 arithmetic and the rare forms of NEON, as [il.md](il.md#helpers) describes.

### Why the code generator is custom

The vector engine needs an AVX2 emitter in any case, because Cranelift cannot serve it. One assembler, `src/jit/asm.rs`, now serves the scalar and the vector engine, and both share the code cache, the runtime routines and the treatment of faults. Blocks contain straight-line code only, which keeps the register allocator simple. Unit tests check the encodings, and `--engine verify` and `--engine verify-vector` compare generated code with the interpreter on whole programs.

### Why the scalar JIT came first

Four measurements on this machine, a Ryzen 7 5800X, set the build order:

| Engine | Guest instructions per second | Source |
| --- | --- | --- |
| Original interpreter | 118 million | `bench/bench.c`, 218 million instructions in 1.85 s |
| QEMU | 1.1 billion | The same program in 0.19 s |
| Ideal scalar JIT code | 5.2 billion | `bench/lanes.rs`, a hand-written loop with every check |
| Ideal AVX2 code, 4 lanes | 20 billion | The same loop in 4 virtual machines |

QEMU shows that an ordinary JIT gains about ten times. Vectorization multiplies that by a factor of two at best on realistic programs, as [vector.md](vector.md#expected-gain) shows. Our scalar JIT reaches 2.0 billion instructions per second on `bench/bench.c`. The vector engine also needs the scalar one, because lanes that travel alone run scalar code.

## Architecture

```text
 guest code
     |
     v
 front ends ---- hand-written in src/lift/ (RISC-V, AArch64, ARM, x86, MIPS)
     |
     v
 IL block ------ src/il/mod.rs (constant folding, register forwarding, deferred Sets)
     |
     v
 analysis ------ src/il/opt.rs (dead-code skipping, fused branches, sign-extension
     |           aliases, waiting register writes, shared memory checks)
     |
     +---------> IL interpreter (src/il/interp.rs, src/il/taint.rs):
     |             reference semantics, undefined-bit tracking, comparison tracing
     +---------> scalar JIT tier 1 (src/jit/scalar.rs):
     |             single-block x86-64 code, generating 1-lane or 4-lane layouts
     +---------> scalar JIT tier 2 (src/jit/graph.rs + src/jit/scalar.rs):
     |             hot loops (up to 16 blocks), pinning up to 4 GPRs and 4 FP halves
     +---------> vector groups (src/jit/group.rs + src/jit/vector.rs):
                   4-lane AVX2 blocks when all lanes match on (SP, PC, MODE, version),
                   switching to 4-lane scalar code on divergence

 All engines share one interleaved lane state, one set of helpers, and the guest kernel.
```

### Lane state

All engines work on the same structure (`src/state.rs`, `src/mmu.rs`), using lane count `L = 1` for standalone runs and `L = 4` for vector groups.

- **Registers (`src/state.rs`):** `Bank` lays out 128 guest slots and 128 host slots of 64 bits each, interleaved across lanes (`slot * L + lane`), followed by interleaved per-edge coverage counters and one list (`Touched`) of the hashed edges that any lane visited. With four lanes, one 256-bit load reads a guest register of the whole group.
- **Memory (`src/mmu.rs`):** 8-byte words alternate across lanes at `(a / 8) * 8 * L + n * 8 + a % 8`. With one lane, this matches a flat byte array. Guests with 32-bit registers reserve a 4 GiB flat window per lane (removing bounds checks); 64-bit guests (and MIPS n32) pair a flat window with up to 256 MiB of far memory in 1 MiB pieces below `1 << 47`. Snapshots of other machines, and programs linked above 1 GiB, have no flat window. All of their memory lies in such pieces, and generated code finds them through a lookup table in front of the contents.
- **Permissions (`src/mmu.rs`):** One byte per guest byte in the same interleaved layout, encoding `Execute`, `Write`, `Read`, `ReadAfterWrite`, `Tail`, `Freed`, `Shadowed`, and `Clean`. Pages inside of large new blocks get theirs at the first access (`Mmu::settle`), as [vector.md](vector.md#lanes-in-memory) explains.

`src/jit/scalar.rs` and `src/jit/runtime.rs` parameterize code generation by `opts.lanes` (`1` or `4`). One shared scalar engine can therefore run a lone diverging lane directly inside a four-lane group's interleaved memory and register bank without copying state ([vector.md](vector.md#two-kinds-of-code)).

### Host code

`Core` (`src/jit/mod.rs`) splits its 128 MiB code area into two regions. The near one receives the path through each block, its taken branches and, in the scalar JIT, first stores to a new stack frame. Slow paths of memory accesses and exits to the engine go to the far one. The constants of vector code lie in a pool of 64 KiB behind the shared routines at the start of the near region, and a block that finds the pool full keeps its own copy in the far one. Blocks that run one after the other therefore occupy fewer cache lines and pages. Loop graphs stay in one piece in the near region.

### What an instruction set provides

The IL covers instructions. A Linux program needs more, and each architecture describes the rest in these places:

| Interface | Location | What each architecture supplies |
| --- | --- | --- |
| `Arch`, `Abi`, `SignalFrame` | `src/arch.rs` | ELF identification (`Arch::of`), pointer and register widths, byte order, `uname` machine string, stack pointer, syscall and function-call registers, link register, thread-pointer slot, signal frame offsets, `rt_sigreturn` trampoline bytes, MIPS signal remapping, and default sysroot search paths |
| `FrontEnd` trait | `src/lift/mod.rs` | `lift` (translate one instruction into `Builder`), `mode` (decoder mode word), and `finish` (flush lazy condition flags at block end) |
| System call tables and glue | `src/syscalls.rs`, `src/sys.rs` | Per-ABI syscall tables (`tests/syscall_table.py` generates `src/syscalls.rs`), MIPS `a3` error flag and errno remapping, `open` flag translation, `stat` and `time` structure layouts, and `clone` argument order |
| Loader metadata | `src/loader.rs` | `AT_HWCAP` bits, RISC-V `Tag_RISCV_arch` parsing, MIPS `PT_MIPS_ABIFLAGS`/`e_flags` FPU mode detection, and heap guard-gap sizes (64 bytes on x86, 16 bytes elsewhere) |
| Special addresses and TLS | `src/lift/*.rs`, `src/sys.rs` | 32-bit ARM intercepts Linux `kuser` helpers (`0xFFFF_0FA0`, `0xFFFF_0FC0`, `0xFFFF_0FE0`) in `src/lift/arm.rs`; x86-64 has no vsyscall page here. RISC-V keeps TLS in `tp` (`x4`), while the others keep it in `TLS` or `TLS2` slots; guests set those slots through `arch_prctl`, `set_thread_area`, `set_tls`, or `clone` and read them via segment prefixes, `mrs`/`mrc`, or `rdhwr 29` |

### Modules under `src/`

| Path | Responsibility |
| --- | --- |
| `src/main.rs` | CLI parsing, program loading, single-run execution, and fault exit-code mapping |
| `src/lib.rs` | Xorshift RNG, `Prim` marker trait, host `rdtsc`, and thread affinity |
| `src/arch.rs` | Guest `Arch` enum, ABI register maps, signal frame layouts, trampolines, and sysroot lookup |
| `src/state.rs` | Interleaved `Bank`, `Registers`, `Taint` masks, and slot assignments |
| `src/emu.rs` | `Emulator` state, `EmuExit` types, block cache (`Blocks`), and top-level run loop |
| `src/mmu.rs` | Interleaved guest memory, per-byte permissions, dirty-block reset, far-memory page table, and uninitialized-byte shadows |
| `src/heap.rs` | ELF symbol discovery and helper replacements for `malloc`, `free`, and related allocators |
| `src/loader.rs` | ELF segment mapping, dynamic linker loading, stack and auxiliary vector setup |
| `src/sys.rs`, `src/syscalls.rs` | Linux system call dispatch, structure encoding, and per-ABI syscall number tables |
| `src/threads.rs` | Cooperative thread scheduler, futexes, signals, and deterministic virtual clocks/timers |
| `src/files.rs` | Copy-on-write in-memory file system, descriptors, and pipes shadowing host files |
| `src/harness.rs` | Options `--snapshot`, `--input` and `--until`: running up to the snapshot, and placing each input |
| `src/snapshot.rs` | Reads the directory that a debugger's state comes in, and builds an emulator from it |
| `src/machine.rs` | What belongs to such a machine: control registers, devices, replaced functions, exception tables, and the meaning of each exit |
| `src/routines.rs` | Replacements for the memory and string functions of the C library |
| `src/pace.rs` | Choice between single runs and groups for `--engine auto` |
| `src/fuzz.rs`, `src/mutate.rs`, `src/coverage.rs` | Snapshot fuzzing loop, corpus management, comparison solver, mutator, and edge-coverage maps |
| `src/differ.rs` | Register coverage: news in the registers in which the lanes of a group differ |
| `src/profile.rs` | Per-thread TSC activity scopes, `SIGPROF` PC sampling, and profile reports |
| `src/host.rs`, `src/hash.rs` | Direct `mmap`/`madvise` wrappers (`Pages`, `CodePages`) and fast non-cryptographic hash maps |
| `src/softfloat.rs` | Integer-based IEEE 754 arithmetic for half, bfloat16, single, double, and quad precision |
| `src/il/` | IL definitions and builder (`mod.rs`), SSE-backed FP ops (`fp.rs`), interpreter (`interp.rs`), block analysis (`opt.rs`), undefined-bit propagation (`taint.rs`), and loads whose undefined bits need no exit (`carried.rs`) |
| `src/lift/` | Block lifter (`mod.rs`), five guest front ends (`riscv.rs`, `aarch64.rs`, `arm.rs`, `x86.rs` + `sse.rs`, `mips.rs`), and lazy flag trackers (`nzcv.rs`, `cpsr.rs`, `eflags.rs`) |
| `src/jit/` | Code cache (`mod.rs`), x86-64/AVX2 assembler (`asm.rs`), shared thunks (`runtime.rs`), scalar JIT (`scalar.rs`), loop graphs (`graph.rs`), four-lane scheduler (`group.rs`), AVX2 JIT (`vector.rs`), chains of blocks for its hot loops (`chain.rs`), library and heap calls of a whole group (`serve.rs`), and differential verifier (`verify.rs`) |
| `src/riscv/`, `src/arm/`, `src/x86/`, `src/mips/` | Architecture-specific helper functions for vectors, cryptography, floating-point corner cases, media ops, x87, and host SSE stubs |

## Invariants

Every engine preserves six properties, and tests check each one:

1. **Equal input gives an equal run.** `src/threads.rs` derives clocks, timers, and thread switches (`QUANTUM = 10_000`) from `instret`, and `src/loader.rs` supplies a fixed `AT_RANDOM` buffer. `tests/guest.rs` (`feedback_solves_comparisons`) runs a fuzz session on one core twice with the same `--seed` and asserts identical output.
2. **A fault leaves the registers as they were before the faulting instruction.** `Builder` (`src/il/mod.rs`) holds back every `Set` until the instruction finishes, and both JITs commit waiting writes only up to a faulting instruction before handing control to the interpreter to retry it. Unit tests in `src/emu.rs` (`guest_resumes_after_an_uninitialized_read`, `faults_carry_the_right_label`), `src/jit/verify.rs` (`thirty_two_bit_end_of_space_accesses_match`, `dominating_permission_checks_match_interpreter`), and `tests/guest.rs` (`faults_leave_hot_loops_intact`, `word_mode_reports_real_bugs`) enforce this behavior.
3. **Instruction counts and coverage match across engines.** `--engine verify` (`src/jit/verify.rs`) compares exits, registers, undefined bits, and memory between the scalar JIT (including loop graphs) and the interpreter across short stretches. `--engine verify-vector` (`src/fuzz.rs`) repeats every lane of a four-lane group on a single emulator and compares exits, instruction counts, registers, memory, undefined bits, and coverage signatures. `tests/guest.rs` (`programs_run_on_every_architecture`, `loops_match_under_verify`, `far_memory_matches_under_verify`, `vector_fuzzer_matches_single_lane`) runs both verifiers.
4. **A lane never observes another lane.** Each lane has its own interleaved register and memory slots (`src/state.rs`, `src/mmu.rs`). The reset of a group restores a block in all lanes as soon as one lane changed it, which leaves the others at the snapshot's contents (`a_group_resets_together`), and vector stores check permissions for all four lanes before modifying memory (`src/jit/vector.rs`). `--engine verify-vector`, `src/jit/group.rs` (`diverging_lanes_match_single_runs`), and `src/jit/vector.rs` (`stress_splits_and_stucks_match_single_runs`, which forces random scheduler splits) verify lane isolation.
5. **Results do not depend on where blocks begin.** Groups end blocks at points where lanes can meet, and an interrupted block goes on in a new one, so a front end may carry nothing from one instruction to the next that a later block would miss. `src/emu.rs` (`prologues_forget_the_same_bytes_in_any_block`) runs an x86-64 prologue as one block and as single instructions and compares the bytes that lose their contents.
6. **All engines reach the same results.** Case counts, corpus, edges and faults depend on the seed and not on the engine, so `--engine auto` may change between single runs and groups whenever it likes. `--register-coverage` compares the lanes of a group, so a session with it runs mutated inputs in groups only. `tests/guest.rs` (`groups_and_single_lanes_agree_at_every_case_limit`, `a_session_that_changes_between_engines_finds_the_same`) compares whole sessions.

## Risks

| Risk | Status and outcome |
| --- | --- |
| Front-end semantics contain errors | Open for as long as front ends change. `tests/isa_diff.py` (RISC-V), `tests/random_diff.py` (AArch64, ARM, Thumb, x86-64, i386, MIPS32/64 against QEMU or the host), and `tests/guest.rs` (`programs_run_on_every_architecture`) catch mismatches |
| The vector engine gains too little on AVX2 | This happened on real programs. The goal was 1.5 times the speed of the scalar JIT. Groups reach up to 4.3 times on loops of arithmetic, but 0.7 to 1.2 times on parsers. The default engine `auto` measures both ways and uses the faster one, and [vector.md](vector.md#results) names the causes |
| This processor lacks AVX-512 | No AVX-512 back end exists. `src/jit/vector.rs` targets AVX2 only, because the Ryzen 7 5800X development machine cannot run or test AVX-512 code. [avx512.md](avx512.md) shows what that costs |
| Floating-point flags differ between lanes | Solved. Vector code logs the operands, and Rust repeats the operations for each lane if a new flag appears, as [vector.md](vector.md#vector-code) explains. `floating_point_matches_interpreter` compares results and flags with the interpreter |
| A change breaks one guest or engine unnoticed | Open. Every change must pass `cargo test`, `--engine verify`, `--engine verify-vector`, `tests/isa_diff.py`, and `tests/random_diff.py` |

## Sources

- gamozolabs: [introduction](https://gamozolabs.github.io/fuzzing/2018/10/14/vectorized_emulation.html), [MMU design](https://gamozolabs.github.io/fuzzing/2018/11/19/vectorized_emulation_mmu.html), [conditional branches](https://gamozolabs.github.io/fuzzing/2019/10/07/vectorized_emulation_condbranch.html)
- Icicle: [paper](https://arxiv.org/abs/2301.13346), [repository](https://github.com/icicle-emu/icicle-emu), commit `ee87d6c`
- [P-code reference](https://ghidra.re/ghidra_docs/languages/html/pcoderef.html) and [Ghidra](https://github.com/NationalSecurityAgency/ghidra), commit `795a611`
- Cranelift's limit: `rc_for_type` in `cranelift/codegen/src/isa/x64/inst/mod.rs` of [Wasmtime](https://github.com/bytecodealliance/wasmtime), commit `150776e`
- Sylvain Collange: "Stack-less SIMT reconvergence at low cost" (2011)
