# Roadmap

Each milestone ends with conditions that a command can check. The next one starts after the previous one meets them all. [design.md](design.md) explains the order.

```text
1 IL core -> 2 RISC-V front end -> 3 scalar JIT -> 4 AArch64
                                                     |
                             +-----------------------+
                             v                       v
                       5 AVX2 engine           6 x86-64 guests
                             |                       |
                             v                       v
                       8 AVX-512 and           7 32-bit guests:
                         32-bit lanes            MIPS and ARM
```

Milestones 5 and 6 do not depend on each other. Either may come first.

## Baseline

The engines have these numbers to beat, all from one thread of a Ryzen 7 5800X:

| Measurement | Today |
| --- | --- |
| Interpreter speed, `bench/bench.c` | 118 million instructions per second |
| QEMU speed, same program | 1.1 billion instructions per second |
| Fuzzing speed, `bench/json.c` | About 7,500 cases per second |
| Random instruction tests | 1,167 forms, no difference from QEMU |
| End-to-end tests | 17 |

These commands produce the speeds:

```sh
riscv64-linux-gnu-gcc -O2 -march=rv64gc bench/bench.c -o /tmp/bench
time nightcrawler run /tmp/bench
riscv64-linux-gnu-gcc -O2 bench/json.c -o /tmp/json
nightcrawler fuzz --jobs 1 --seed 1 --cases 100000 --corpus bench/json /tmp/json
```

## 1. IL core

Write `src/il/`: the types, a builder, the verifier, the text form and the interpreter. [il.md](il.md) serves as the specification, and any change to it happens in the same commit as the code.

Finished when:
- every rule of the verifier has a test that breaks it,
- parsing the printed form of a block returns the same block,
- each operation has tests for its edge cases, such as division by zero and oversized shifts.

## 2. RISC-V front end

Translate the integer, compressed, atomic and bit-manipulation instructions to IL. Floating-point, vector and cryptography instructions call the existing Rust code as helpers. A new option, `--engine`, selects between the old interpreter and the IL.

Finished when:
- all end-to-end tests pass with `--engine il` in every `--uninit` mode,
- `tests/isa_diff.py` reports no difference,
- both engines produce the same coverage map and instruction count for every input of a saved corpus.

## 3. Scalar JIT

Write the cleanup passes, an x86-64 assembler, the register allocator and the code cache. Basic floating-point instructions move from helpers to IL. The undefined-bit rules become a pass.

Code generation takes the lane count as a parameter from the start, because milestone 5 depends on it.

Finished when:
- all tests of milestone 2 pass with `--engine jit`,
- `bench/bench.c` runs at 1 billion instructions per second or more,
- fuzzing the JSON parser runs at least five times as many cases per second as today.

## 4. AArch64 through SLEIGH

Define the architecture trait, and move RISC-V behind it. Add the P-code translator with Icicle's SLEIGH crates, pinned to one commit. Write helpers for the NEON instructions that the C library uses.

This milestone tests whether the IL suits a second instruction set while changes to it remain cheap.

Finished when:
- the end-to-end tests pass for programs from `aarch64-linux-gnu-gcc` with default flags, compared with `qemu-aarch64`,
- a random instruction test like `isa_diff.py` reports no difference for the base instructions,
- the old RISC-V loop in `emu.rs` is gone.

## 5. AVX2 engine

Give `Mmu` and the registers their lane parameter. Write the scheduler, the masked and plain block versions, and the AVX2 emitter.

Finished when:
- every comparison in [vector.md](vector.md#testing) passes with forced divergence,
- the JSON parser and Lua each run at least 1.5 times as many cases per second as with the scalar JIT.

If tuning cannot reach that factor, the scalar JIT stays the default. The engine then waits for AVX-512 hardware.

## 6. x86-64 guests

Reuse the P-code translator. The new work lies in flags, instructions with repeat prefixes, SSE2 and the legacy x87 unit. The host processor can run the same programs directly, which gives an exact reference.

Finished when:
- the end-to-end tests pass for programs from the host's GCC with default flags,
- a random instruction test against the host processor reports no difference.

## 7. 32-bit guests: MIPS and ARM

MIPS adds big-endian memory, delay slots and 32-bit system calls. ARM adds Thumb, conditional instructions and the kernel helper page. Both start on 64-bit lanes.

This Ubuntu release packages a cross compiler for ARM but none for MIPS, so MIPS needs another source for its toolchain.

Finished when the end-to-end tests pass for little- and big-endian MIPS32 and for ARM, compared with QEMU.

## 8. AVX-512 and narrow lanes

Add the AVX-512 emitter. Then let 32-bit guests use 32-bit lanes, which doubles their number to 8 with AVX2 and 16 with AVX-512. A 64-bit IL value occupies two registers in that mode.

This step needs a machine with AVX-512 for its measurements.

Finished when the tests of milestone 5 pass on both instruction sets, and a benchmark shows the gain over AVX2.

## Open questions

Each question has a default, which stands unless you decide otherwise.

| Question | Default | Needed by |
| --- | --- | --- |
| May the project depend on Icicle's SLEIGH crates through Git? | Yes, pinned to one commit | Milestone 4 |
| Does the vector engine come before x86-64 guests? | Yes | Milestone 5 |
| Which machine will run AVX-512? | None yet, so milestone 8 waits | Milestone 8 |
| Does whole-system emulation stay a goal? | Not before milestone 8. It needs address translation, which the memory operations of the IL leave room for | Milestone 8 |
