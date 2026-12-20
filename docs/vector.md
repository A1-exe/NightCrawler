# Vectorized emulation

A vectorized emulator runs one translated block for several virtual machines at once. Each machine occupies one lane of the host's vector registers. This document describes how NightCrawler will do that, and what the measurements promise. The design follows gamozolabs' work and departs from it in three places: it supports AVX2, it schedules lanes differently, and it moves lonely lanes to scalar code.

Nothing here exists yet. [roadmap.md](roadmap.md) places this engine after the scalar JIT.

## Hardware

gamozolabs built his emulator for AVX-512. This project's development machine, a Ryzen 7 5800X, supports AVX2 only, so the first version must work without the features that made his design simple:

| Need | AVX-512 | AVX2 |
| --- | --- | --- |
| Lanes of 64 bits | 8 | 4 |
| Vector registers | 32 | 16 |
| Update active lanes only | Mask on every instruction | Extra blend after each result |
| Unsigned 64-bit comparison | One instruction | Flip both sign bits, then compare signed |
| Low 64-bit product | One instruction | Three partial products |
| Arithmetic right shift of 64 bits | One instruction | Several instructions |
| Store to unrelated addresses | Scatter | One store for each lane |

One emitter interface hides these differences. The AVX-512 version arrives later as a second implementation of that interface.

## Expected gain

I measured two things before planning this engine: the speed of vector code, and how often fuzz cases agree on their path.

**Speed.** The test loop holds ten RISC-V instructions, including a checked load and a checked store. `bench/lanes.rs` contains the code, written by hand as a JIT would emit it:

| Code | Instructions per second | Relative |
| --- | --- | --- |
| Scalar | 5.2 billion | 1.0 |
| AVX2, all four lanes active | 20 billion | 3.8 |
| AVX2 with masks, all four lanes active | 9.2 billion | 1.8 |
| AVX2, every lane at its own address | 5.3 billion | 1.0 |

Masked code only pays off with at least three active lanes, because 4 / 1.8 = 2.2. Memory accesses at different addresses cancel the gain completely.

**Agreement.** I recorded the instructions of real fuzz cases, grouped the cases that came from the same corpus entry, and simulated their execution in lanes. The JSON parser is `bench/json.c`, and Lua is version 5.4.7. The table gives the mean share of active lanes for three scheduling rules:

| Program | Lanes | Follow one lane | Lowest address first | Lowest stack pointer, then lowest address |
| --- | --- | --- | --- | --- |
| `test_overflow` | 4 | 72% | 96% | 96% |
| JSON parser | 4 | 34% | 68% | 73% |
| Lua interpreter | 4 | 28% | 43% | 65% |
| JSON parser | 8 | 21% | 55% | 60% |
| Lua interpreter | 8 | 15% | 31% | 49% |

Three facts stand out:

- The third rule wins everywhere, and by a wide margin on Lua.
- One lane runs alone for 29% of the steps in the JSON parser and 39% in Lua, even under the best rule.
- All lanes of a step use the same address in at least 97% of the memory accesses. Steps with a single active lane count as agreement here.

**Result.** Combining both measurements gives an upper bound for four AVX2 lanes against the scalar JIT. Each step costs its measured time for one, some or all active lanes:

| Program | Gain |
| --- | --- |
| `test_overflow` | 3.6 |
| JSON parser | 2.4 |
| Lua interpreter | 2.2 |

System calls, calls to `malloc` and resets run once per lane, so real programs will gain less. The estimate also shows why lonely lanes need scalar code: at masked speed, they would cost more than twice as much.

With eight lanes and cheap masks, AVX-512 promises more. No figure belongs here until we can measure it.

## Lanes in memory

Guest memory keeps the flat layout of `src/mmu.rs`, and the words of all lanes alternate. For `L` lanes, guest address `a` of lane `n` lies at this offset:

```text
(a / 8) * 8 * L  +  n * 8  +  a % 8
```

A load from one address for all lanes then reads a single aligned vector. Permission bytes use the same formula in a second array, so one more vector load fetches every permission.

An access takes the first of these paths that fits:

1. **One address, inside one word.** Check the bounds once, check all permissions with one comparison, then load or store a vector.
2. **One address, across two words.** Do the same for both words, then shift and combine.
3. **Different addresses.** Handle each active lane with scalar code.

Guest memory needs no page tables, because a user-mode guest has one address space whose size we choose. gamozolabs' design walks five levels to cover any 64-bit address. We would need such a step only for whole-system emulation.

With 64 MiB per guest, four lanes reserve 512 MiB for each worker thread, half of it for permissions. The host commits only the pages that a guest touches, provided that forks copy just those pages. `Mmu::fork` copies everything today and must change.

### Reset

One dirty bitmap serves the whole group, and a reset restores a dirty block for all lanes. The group starts its cases together and resets once all of them finish. The measurements above include the idle time of lanes that finish early.

## Control flow

Each group keeps one program counter per lane and a mask of active lanes. Two versions of every block exist on demand:

- **The plain version** assumes that all lanes are active. It uses no masks and reaches the full speed.
- **The masked version** updates registers and memory for active lanes only.

A branch tests whether the active lanes agree. If they do, the block jumps straight to its successor, as scalar code does. Otherwise the scheduler takes over.

### The scheduler

Waiting lanes sort by stack pointer, then by address. The scheduler always picks the lowest pair and activates every lane at that address. Both parts have a reason:

- **The stack pointer comes first** because a deeper call has a lower one. Lanes inside a function finish it before the others continue, so all of them meet at the return.
- **The address comes second** because compilers place the code after a loop or an `if` behind its body. Lanes that leave early wait at that point until the others arrive.

While lanes wait, each block compares its exit with the lowest waiting pair. It returns to the scheduler once the running lanes reach or pass that point. This costs one comparison per block, and only in masked or scalar code.

The rule belongs to a known family of techniques for graphics processors, which Sylvain Collange studied in "Stack-less SIMT reconvergence at low cost" (2011).

### Lanes that run alone

A single active lane switches to scalar code. The scalar JIT addresses registers and memory through the formula above, with `L` and `n` as constants of the generated code. No state moves, so the switch costs only a jump. The same mechanism serves any instruction that the vector engine cannot translate.

### Faults

A fault stops only the lane that caused it. Permission checks produce a mask of failing lanes, and the engine runs the instruction again for those lanes through the interpreter. The interpreter then reports the fault, or continues after an undefined read, exactly as it does today.

## Floating point

Lanes share one rounding mode and one set of exception flags in the host's MXCSR register. Two rules keep the results exact:

- **Rounding:** The vector code requires that all active lanes select the same mode. Other groups fall back to scalar code.
- **Flags:** The block clears the host's flags, computes, and reads them back. If every active lane already has all of the new flags, the block needs no more work. Otherwise scalar code repeats the block's floating-point part for each lane. The inexact flag soon appears in every lane, so repeats stay rare.

## Helpers and system calls

The engine calls a helper once for each active lane. `LaneView` in [il.md](il.md#helpers) hides the layout, so the same Rust function serves all engines.

System calls work the same way. Each lane owns its files, threads and signals. When the threads of one guest switch, the program counters of the lanes diverge, and the scheduler treats this like any other divergence.

## Differential coverage

Lanes that start from the same state offer information that a single run cannot. Wherever registers or memory differ between two lanes, the input influenced that state. gamozolabs counts such differences as coverage and calls it "the holy grail of coverage", because it ignores all state that no input reaches.

This engine can add the idea cheaply: compare each lane with its neighbour at block exits, and record which registers differ. The feature comes after the engine itself works, and a comparison of corpora must first show that it finds more bugs.

## Testing

1. **Against scalar code.** Run the same inputs in lanes and alone, then compare registers, memory, instruction counts and coverage.
2. **With forced divergence.** A debug option masks random lanes and picks random addresses, so the rare paths run often.
3. **Against the IL interpreter.** The random instruction tests run with different operands in each lane.

AVX-512 code cannot run on the development machine. Its tests need an emulator for those instructions, or other hardware.
