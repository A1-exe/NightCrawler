# Vectorized emulation

A vectorized emulator runs translated code for several virtual machines at once. Each machine occupies one lane of the host's vector registers. This document describes how NightCrawler will do that, and what the measurements promise. The design follows gamozolabs' work and departs from it in two places: it supports AVX2, and it schedules lanes differently.

The engine does not exist yet. [roadmap.md](roadmap.md) places it behind cheaper exits and the graph tier, because those two decide how much time vector code can save at all.

## Hardware

gamozolabs built his emulator for AVX-512. This project's development machine, a Ryzen 7 5800X, supports AVX2 only, so the first version must work without the features that made his design simple:

| Need | AVX-512 | AVX2 |
| --- | --- | --- |
| Lanes of 64 bits | 8 | 4 |
| Lanes of 32 bits | 16 | 8 |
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
| AVX2, all four lanes active | 14 billion | 2.7 |
| AVX2 with masks, all four lanes active | 9.2 billion | 1.8 |
| AVX2, every lane at its own address | 5.3 billion | 1.0 |

An earlier version of this table gave agreeing lanes a factor of 3.8. That figure left out work that real code must do, and 2.7 replaces it. Masks on every instruction cost a third of what remains, and accesses at different addresses cancel the gain completely.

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

**Result.** Combining both measurements gives an upper bound for four AVX2 lanes against the scalar JIT:

| Program | Gain |
| --- | --- |
| `test_overflow` | 2.6 |
| JSON parser | 2.1 |
| Lua interpreter | 1.9 |

These factors apply to translated code only. A simulation of the design below predicts 1.7 to 2.1 for it. Everything else, such as resets and system calls, gains only what the group saves by doing it once for all lanes.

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

Flat memory stays the fast path. A bounds check that fails leads to a page table, so addresses far away still work, and no access pays for the table otherwise. A software TLB would cost every access: flat memory ran at 18.6 billion instructions per second, a TLB that always hits at 12.7, and a walk of five levels at 9.4.

A guest of 32 bits cannot leave 4 GiB. The engine reserves that range for each lane and drops the bounds check.

With 64 MiB per guest, four lanes reserve 512 MiB for each worker thread, half of it for permissions. The host commits only the pages that a guest touches.

### Reset

One dirty bitmap serves the whole group, and a reset restores a dirty block for all lanes. The group starts its cases together and resets once all of them finish. The measurements above include the idle time of lanes that finish early.

### Coverage

The edge counters of the lanes alternate like memory words. Each edge of a branch owns a counter that the translation fixes, in the upper half of the map, and indirect jumps hash into the lower half (see `src/coverage.rs`). A single lane appends each hashed edge to a list on its first visit, without a branch, because the borrow of the counter decides whether the list grows. That trick needs one list position per lane, so a group scans the whole map after the run instead. The vector engine needs a per-lane list before that scan shows up in its profile: on one lane, the scan took 12% of the time before numbered counters and the list replaced it.

## Control flow

Each group keeps one program counter per lane and a set of active lanes. One kind of code serves any number of active lanes, from one to all of them.

### Idle lanes

Most instructions need no mask. When a lane becomes idle, the engine saves its registers once. Plain code then overwrites them without harm, and the lane gets them back before it continues. Only three kinds of operations look at the set of active lanes:

- **Stores** must not change the memory of an idle lane.
- **Memory checks** must not report a fault for one.
- **Branches** ask the active lanes alone.

Idle lanes must not raise floating-point flags either, so their operands become harmless numbers before such an instruction.

### The scheduler

Waiting lanes sort by stack pointer, then by address. The scheduler picks the lowest pair and activates every lane at that address, so lanes with the same target join again. Both parts have a reason:

- **The stack pointer comes first** because a deeper call has a lower one. Lanes inside a function finish it before the others continue, so all of them meet at the return.
- **The address comes second** because compilers place the code after a loop or an `if` behind its body. Lanes that leave early wait at that point until the others arrive.

While lanes wait, each graph compares its exits with the lowest waiting pair, and returns to the scheduler once the running lanes reach or pass that point.

The rule belongs to a known family of techniques for graphics processors, which Sylvain Collange studied in "Stack-less SIMT reconvergence at low cost" (2011).

### Lanes that run alone

A single lane stays in vector code. A switch to scalar code would add a second set of translations and a conversion at every change. It joins the design only if a measurement shows a gain of at least 10%.

### Which inputs share a group

Lanes agree longest when their inputs resemble each other. A group therefore receives small mutations of one input, and different groups work on different inputs.

### Faults

A fault stops only the lane that caused it. Permission checks produce a mask of failing lanes, and the engine runs the instruction again for those lanes through the interpreter. The interpreter then reports the fault, or continues after an undefined read, exactly as it does today.

## Floating point

Lanes share one rounding mode and one set of exception flags in the host's MXCSR register. Two rules keep the results exact:

- **Rounding:** All active lanes must select the same mode. Lanes with another mode wait, as at a branch that divides them.
- **Flags:** The block clears the host's flags, computes, and reads them back. If every active lane already has all of the new flags, the block needs no more work. Otherwise the engine repeats the floating-point part for each lane. The inexact flag soon appears in every lane, so repeats stay rare.

## Helpers and system calls

Lanes usually reach a helper, a heap function or a system call together, and often with equal arguments. The engine then does the work once for the group, and once per lane otherwise.

Equal allocations must return equal addresses in all lanes. Otherwise, every later access through such a pointer would take the slow path for different addresses.

Each lane owns its files, threads and signals. When the threads of one guest switch, the program counters of the lanes diverge, and the scheduler treats this like any other divergence.

## Differential coverage

Lanes that start from the same state offer information that a single run cannot. Wherever registers or memory differ between two lanes, the input influenced that state. gamozolabs counts such differences as coverage and calls it "the holy grail of coverage", because it ignores all state that no input reaches.

This engine can add the idea cheaply: compare each lane with its neighbour at block exits, and record which registers differ. The feature comes after the engine itself works, and a comparison of corpora must first show that it finds more bugs.

## Testing

1. **The same input in every lane** must never diverge.
2. **Different inputs** must give the registers, memory, instruction counts and coverage of separate scalar runs.
3. **A stress mode** forces divergence at random points, so the rare paths run often.
4. **Random instructions** run with different operands in each lane.

AVX-512 code cannot run on the development machine. Its tests need an emulator for those instructions, or other hardware.
