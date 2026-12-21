# Design: one emulator for many instruction sets

NightCrawler will translate every guest instruction set into one intermediate language (IL). An interpreter, a scalar JIT and a vector JIT then execute that language. This document records the decisions behind the plan and the evidence for each one. Three companions cover the details:

- [il.md](il.md) specifies the language.
- [vector.md](vector.md) describes vectorized emulation.
- [roadmap.md](roadmap.md) orders the work and defines when each step counts as finished.

Only RISC-V exists today. Every other part of this document describes work that has not started.

## Decisions

| Question | Decision |
| --- | --- |
| Custom IL or an existing one? | Custom, and small |
| Who writes the front ends? | We write RISC-V by hand. Ghidra's SLEIGH specifications supply AArch64, x86, ARM and MIPS |
| Which code generator? | Our own, for x86-64 hosts |
| What comes first? | The scalar JIT. The vector engine builds on it |

### Why the language is custom

Vectorized emulation puts demands on a language that general-purpose ones do not meet. One translated block runs for several virtual machines at once, so a branch inside a block, a hidden fault or an undefined shift result becomes a correctness problem in every lane. The IL must also state the checks that make this project a fuzzer: byte permissions, undefined bits and coverage.

| Candidate | Strength | Reason against it |
| --- | --- | --- |
| LLVM IR | Best optimizer | Compiles slowly, and it gives overflowing shifts and similar cases no fixed result. Precise guest faults fight its memory model |
| Cranelift IR | Fast, written in Rust | The x64 back end rejects any vector wider than 128 bits, so it can never produce the vector engine's code |
| VEX | Covers many instruction sets | Large, with hundreds of operations that each back end must support, and written in C |
| QEMU TCG | Mature front ends | Ties the project to QEMU's build and its scalar execution model |
| P-code | Small, with over 35 processor families | Allows jumps within an instruction, and its reference names no rounding modes, exception flags or vector operations |

P-code comes closest. Icicle, an open-source fuzzing emulator in Rust, proves that the route from SLEIGH through P-code to a JIT works. Its JIT relies on Cranelift and runs one guest at a time, which is where our goals part ways.

gamozolabs made the same choice and wrote FalkIL. His MMU article calls it "a simple SSA IL", and his introduction announces an article on its "specific designs for vectorized emulation". His blog lists no such article, and he keeps the emulator closed, so we can follow his ideas but not his code.

### Why the front ends are not custom

A small IL costs little. A correct x86 decoder with semantics costs a great deal, and rewriting one teaches nothing about fuzzing. Ghidra's specifications carry the Apache 2.0 licence, and Icicle's `sleigh-compile`, `sleigh-runtime` and `pcode` crates read them under the MIT or Apache 2.0 licence. Those crates have few dependencies and need no other part of Icicle.

SLEIGH does not finish the job. It leaves many instructions as calls to a named but undefined operation. I counted the instructions that contain such a call in Ghidra commit `795a611`:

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

A text search produced these numbers, so treat them as estimates. They lead to three conclusions:

1. **RISC-V keeps a hand-written front end.** SLEIGH marks its whole vector extension as unimplemented, while our interpreter already executes it and matches QEMU.
2. **AArch64 comes second.** It offers good coverage, fixed-length instructions, the same system call numbers as RISC-V and a compiler in Ubuntu.
3. **Every front end needs helpers.** The undefined operations become Rust functions that the IL calls, and [il.md](il.md#helpers) defines how.

### Why the code generator is custom

The vector engine needs an AVX2 emitter in any case, because Cranelift cannot serve it. One emitter for both engines then shares the register allocator, the code cache and the fault handling. Blocks contain straight-line code only, which keeps the allocator simple. GNU `objdump` checks the encodings, as it does for the RISC-V tests today.

Cranelift remains the fallback for the scalar engine if our emitter takes too long to reach the exit criteria in the roadmap.

### Why the scalar JIT comes first

Four measurements on this machine, a Ryzen 7 5800X, decide the order:

| Engine | Guest instructions per second | Source |
| --- | --- | --- |
| Interpreter today | 118 million | `bench/bench.c`, 218 million instructions in 1.85 s |
| QEMU | 1.1 billion | The same program in 0.19 s |
| Ideal scalar JIT code | 5.2 billion | `bench/lanes.rs`, a hand-written loop with every check |
| Ideal AVX2 code, 4 lanes | 20 billion | The same loop in 4 virtual machines |

QEMU shows that an ordinary JIT gains about ten times. Vectorization multiplies that by little more than two on realistic programs, at best, as [vector.md](vector.md#expected-gain) shows. The vector engine also needs the scalar one, because a lane that leaves the group runs fastest as ordinary scalar code.

## Architecture

```text
 guest code
     |
     v
 front end ----- RISC-V by hand; others from SLEIGH through P-code
     |
     v
 IL block -----> verifier, in debug builds
     |
     v
 passes -------- instruction count, coverage, comparisons, undefined bits,
     |           then constant folding and removal of dead code
     |
     +---------> IL interpreter: the reference for every other engine
     +---------> scalar x86-64 code
     +---------> AVX2 code, later AVX-512

 All engines share one lane state, one set of helpers and the guest kernel.
```

### Lane state

All engines work on the same structure, with the number of lanes as a constant parameter. The interpreter and the scalar JIT use one lane, and the AVX2 engine uses four.

- **Registers:** `regs[slot][lane]`. Every register, flag and status field of an instruction set occupies one or more 64-bit slots.
- **Memory:** 8-byte words of all lanes alternate, so the word at one guest address lies side by side for all of them. With one lane, this equals the flat layout of today.
- **Permissions:** One byte per guest byte, in the same layout and with the meaning that `src/mmu.rs` defines.

The scalar JIT takes the lane count as a parameter of code generation from its first version. It can then run a single lane inside the memory of a vector group, which [vector.md](vector.md#two-kinds-of-code) depends on.

### What an instruction set must provide

The IL covers instructions. A Linux program needs more, and each architecture describes the rest in one Rust trait:

| Part | Differences to expect |
| --- | --- |
| ELF | Machine number, 32 or 64 bits, byte order |
| System calls | Numbers, argument registers and error convention. MIPS reports errors in a separate register |
| Structures | Layout of `stat`, `termios` and signal frames. 32-bit guests also use older time formats |
| Process start | Width of the stack words and the auxiliary vector |
| Fixed addresses | x86-64's vsyscall page and ARM's kernel helpers lie outside guest memory, so the engine must catch jumps to them |
| Thread pointer | A register on RISC-V, a system call on x86-64 and ARM, an instruction that traps on MIPS |

### What happens to the existing code

| Files | Future |
| --- | --- |
| `mmu.rs`, `heap.rs`, `files.rs`, `threads.rs`, `fuzz.rs`, `mutate.rs`, `coverage.rs` | Stay. `mmu.rs` gains the lane parameter |
| `sys.rs`, `loader.rs` | Stay, and lose their RISC-V assumptions to the architecture trait |
| `softfloat.rs`, `float.rs`, `vector.rs`, `crypto.rs` | Become RISC-V helpers. `softfloat.rs` serves every architecture |
| `taint.rs` | Its rules move into an IL pass, which makes them work for every instruction set |
| `emu.rs` | The instruction loop remains as a second opinion until AArch64 works, then goes |

The new modules are `src/il/`, `src/lift/`, `src/jit/` and `src/arch/`.

## Invariants

Every engine must preserve these properties. The test suite checks them today, and it will run against each engine.

1. **Equal input gives an equal run.** Time, random numbers and thread switches depend only on the instruction count.
2. **A fault leaves the registers as they were before the faulting instruction.** Reports of undefined memory repeat the instruction, so this includes instructions with several memory accesses.
3. **Instruction counts and coverage match across engines.** A corpus entry then means the same thing everywhere.
4. **A lane never observes another lane.** A vector run of one input equals its scalar run.

## Risks

| Risk | Response |
| --- | --- |
| SLEIGH semantics contain errors | Compare random instructions with QEMU for each instruction set, as `tests/isa_diff.py` does for RISC-V. x86-64 guests can also run directly on the host processor |
| The vector engine gains too little on AVX2 | [roadmap.md](roadmap.md) sets a measured limit, and the project keeps the scalar JIT if the engine misses it |
| This processor lacks AVX-512 | AVX2 comes first. The AVX-512 version needs other hardware for any performance claim |
| Floating-point flags differ between lanes | Blocks with floating point run in scalar code, as [vector.md](vector.md#vector-code) explains |
| A change breaks RISC-V unnoticed | Every step must pass the complete suite with each engine |

## Sources

- gamozolabs: [introduction](https://gamozolabs.github.io/fuzzing/2018/10/14/vectorized_emulation.html), [MMU design](https://gamozolabs.github.io/fuzzing/2018/11/19/vectorized_emulation_mmu.html), [conditional branches](https://gamozolabs.github.io/fuzzing/2019/10/07/vectorized_emulation_condbranch.html)
- Icicle: [paper](https://arxiv.org/abs/2301.13346), [repository](https://github.com/icicle-emu/icicle-emu), commit `ee87d6c`
- [P-code reference](https://ghidra.re/ghidra_docs/languages/html/pcoderef.html) and [Ghidra](https://github.com/NationalSecurityAgency/ghidra), commit `795a611`
- Cranelift's limit: `rc_for_type` in `cranelift/codegen/src/isa/x64/inst/mod.rs` of [Wasmtime](https://github.com/bytecodealliance/wasmtime), commit `150776e`
