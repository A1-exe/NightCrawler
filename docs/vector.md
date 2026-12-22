# Vectorized emulation

A vectorized emulator runs translated code for several virtual machines at once. Each machine occupies one lane of the host's vector registers. NightCrawler runs groups of four lanes: `--engine vector` fuzzes with them, the default `--engine auto` does so where they pay off, and `--engine verify-vector` compares every lane with a run of its own in the interpreter. The design follows gamozolabs' work and departs from it in two places: it supports AVX2, and it schedules lanes differently.

Two files hold the engine. `src/jit/group.rs` schedules the lanes, and `src/jit/vector.rs` generates and runs the AVX2 code. The scalar JIT of `src/jit/scalar.rs` serves lanes that travel alone. `run --engine vector` has a single guest and no group, so it uses the scalar JIT.

## Hardware

gamozolabs built his emulator for AVX-512. This project's development machine, a Ryzen 7 5800X, supports AVX2 only, so the engine works without the features that made his design simple:

| Need | AVX-512 | AVX2 |
| --- | --- | --- |
| Lanes of 64 bits | 8 | 4 |
| Vector registers | 32 | 16 |
| Update active lanes only | Mask on every instruction | Extra blend after each result |
| Unsigned 64-bit comparison | One instruction | Flip both sign bits, then compare signed |
| Low 64-bit product | One instruction | Three partial products |
| Arithmetic right shift of 64 bits | One instruction | Several instructions |
| Store to unrelated addresses | Scatter | One store for each lane |

No AVX-512 version exists. The development machine cannot run one, so its code would have no test.

## Expected gain

I took two measurements before building this engine: the speed of vector code, and how often fuzz cases agree on their path.

**Speed.** The test loop holds ten RISC-V instructions, including a checked load and a checked store. `bench/lanes.rs` contains the code, written by hand as a JIT would emit it:

| Code | Instructions per second | Relative |
| --- | --- | --- |
| Scalar | 4.95 billion | 1.0 |
| AVX2, all four lanes active, no masks | 18.05 billion | 3.65 |
| AVX2 with masks on stores, checks and branches | 13.26 billion | 2.68 |
| AVX2 with masks on every instruction | 10.97 billion | 2.22 |
| AVX2, every lane at its own address | 4.92 billion | 0.99 |

Accesses at different addresses cancel the gain completely.

**Agreement.** I recorded the instructions of real fuzz cases, grouped the cases that came from the same corpus entry, and simulated their execution in lanes. The JSON parser is `bench/json.c`, and Lua is version 5.4.7. The table gives the mean share of active lanes for three scheduling rules:

| Program | Lanes | Follow one lane | Lowest address first | Lowest stack pointer, then lowest address |
| --- | --- | --- | --- | --- |
| `test_overflow` | 4 | 72% | 96% | 96% |
| JSON parser | 4 | 34% | 68% | 73% |
| Lua interpreter | 4 | 28% | 43% | 65% |
| JSON parser | 8 | 21% | 55% | 60% |
| Lua interpreter | 8 | 15% | 31% | 49% |

The third rule wins everywhere, and by a wide margin on Lua. All lanes of a step use the same address in at least 97% of the memory accesses, where a step with a single active lane counts as agreement.

**Bound.** With a factor of 2.7 for a full step, the simulation gives a gain of 1.95 for the JSON parser and 1.96 for Lua over the scalar JIT. Both apply to translated code only and ignore the cost of a switch between lanes. Everything else, such as resets and system calls, gains only what a group saves by sharing work. [Results](#results) shows what the engine reaches.

## Two kinds of code

Vector code runs while all four lanes agree on five things: the program counter, the stack pointer, the guest's mode, the version of the guest's code, and the settings for floating point, such as the rounding mode. In every other state, one lane at a time runs scalar code. Vector code therefore needs no masks and never holds an idle lane.

The original plan asked for one kind of code that serves any number of active lanes, and allowed scalar code only for a gain of at least 10%. The figures above decide that question. In units of one scalar instruction, a step without masks costs 1.10, and a step with the few masks of the plan costs 1.49. The simulation counts the steps:

| Program | Steps with all lanes | Remaining lane steps | Steps of the masked design |
| --- | --- | --- | --- |
| JSON parser | 3,982 | 4,709 | 7,059 |
| Lua interpreter | 32,848 | 37,911 | 60,557 |

| Program | This design | Masks on stores, checks and branches | Gain |
| --- | --- | --- | --- |
| JSON parser | 9,077 | 10,539 | 16% |
| Lua interpreter | 73,945 | 90,230 | 22% |

A masked design with a second, unmasked translation for full steps would cost 8,914 and 77,300, about the same as this one. It would need two kinds of vector code instead of one, while the scalar code exists already.

## The scheduler

Each lane has a key: its stack pointer, then its program counter. The lane with the lowest key runs scalar code until it reaches or passes the highest key among the others. The scheduler then picks again. Once all four keys match, vector code takes over. Both parts of the key have a reason:

- **The stack pointer comes first** because a deeper call has a lower one. Lanes inside a function finish it before the others continue, so all of them meet at the return.
- **The address comes second** because compilers place the code after a loop or an `if` behind its body. Lanes that leave early wait at that point until the others arrive.

If all lanes agree on a block that vector code cannot run, each of them runs that one block alone. The group then tries vector code again. A loop full of such blocks would cost a round trip per block, so the scheduler counts the tries that bring less than 100 instructions of progress. From the third one in a row on, each lane stays alone for 64 instructions, then for 128, and so on up to 16,384. Progress resets the count.

A switch between lanes happens every few hundred instructions, so its cost matters. `Group::run` keeps the four keys and updates only the one that changed. The lanes share one scalar engine, which remembers its last 1,024 lookups by address, and each lane plans its next event only after a system call.

A running lane compares its key at block exits only. The lifter therefore ends blocks at the points where lanes can meet: the later of the two addresses that follow a conditional branch. All lanes share one scalar engine, its translations, and the list of these points.

The rule belongs to a known family of techniques for graphics processors, which Sylvain Collange studied in "Stack-less SIMT reconvergence at low cost" (2011).

**Which inputs share a group.** Lanes agree longest when their inputs resemble each other. A group receives mutations of one corpus entry. Inputs that the fuzzer derives by solving comparisons also run in groups, and so do the trials that shorten a new corpus entry.

Each of those trials cuts a part out of the result of the trial before it, so four of them have no obvious way to run at once. The fuzzer predicts them: from the share of recent cuts that succeeded, it picks the four trials most likely to come next and runs them together. It then takes the decisions in the order of single trials and drops the lanes that no decision reaches. Dropped lanes do not count as cases, so the engine still reports what a session with single runs would report.

## Single runs or groups

Groups win on some programs and lose a little on others, and the answer can change during a session. `--engine auto` therefore measures. Both ways reach the same results, so a worker may change over at any time.

A worker starts with single runs. Now and then it holds a trial (`src/pace.rs`): it runs the other way for a while, then its own way for as long, and compares the host cycles per guest instruction. The first quarter of each half does not count, because code that has not run for a while must return to the caches first. Trials take at most a sixteenth of the time for the other way, apart from the first one, which also has to translate the program. They grow from 64 million cycles to a billion. Groups win a draw: single runs must be 3% faster.

The worker decides separately for two kinds of cases. Inputs that solve comparisons differ from a corpus entry in a few bytes, so their lanes stay together for long. Mutated inputs part sooner. On Lua, groups need about 15% fewer cycles than single runs for the first kind, and 4% more for the second.

The first trial waits for 4 billion cycles of work, about a second. Shorter sessions never pay for translations that they cannot use.

## Lanes in memory

Guest memory keeps the flat layout of `src/mmu.rs`, and the words of all lanes alternate. For `L` lanes, guest address `a` of lane `n` lies at this offset:

```text
(a / 8) * 8 * L  +  n * 8  +  a % 8
```

A load from one address for all lanes then reads a single aligned vector. Permission bytes use the same formula in a second array, so one more vector load fetches every permission. Registers and edge counters alternate in the same way.

An access takes the first of these paths that fits:

1. **One address, inside one word.** The code checks the bounds once and all permissions with one comparison, then loads or stores a vector. An address that comes from the stack pointer needs no test for agreement, because the lanes share that register.
2. **Different addresses.** A shared routine computes the four places and checks bounds, alignment and permissions with vector instructions. The contents and the permissions still take one load or store per lane. A store checks all four lanes before it changes any of them.
3. **Everything else.** Accesses across two words, undefined bytes and failed checks go to a Rust function.

**Shared base registers.** Compiled code often reaches several fields through one pointer. Once the lanes agree on such a pointer, the block keeps it in one of four general registers, and later accesses through it skip the test for agreement. If the lanes disagree, that register receives the value 2^63. An address made from it fails the bounds check, which sends the access to the second path, so the common path pays nothing for this case. Accesses that need no bounds check test the register's sign instead.

If an access fails in any lane, the block restores the state before the instruction and leaves. Scalar code then runs each lane, so the lane at fault reports the same error as a single run.

**Window.** The bounds check compares an address with the end of the flat window. Behind a failed check, a table finds memory that a 64-bit guest mapped at a high address, so no ordinary access pays for that table. A software TLB would cost every access: in a test of the scalar loop, flat memory ran at 18.6 billion instructions per second, a TLB that always hits at 12.7, and a walk of five levels at 9.4. A guest of 32 bits owns a window of 4 GiB per lane and needs no bounds check.

A group reserves its memory without using it: four lanes of a 32-bit guest take 32 GiB of host addresses, half of them for permissions. The host commits only the pages that a guest touches.

**Reset.** The group starts its cases together and resets once all of them finish. Each lane keeps its own list of dirty blocks, but the reset merges the four lists and restores every listed block in all lanes: one load from the snapshot and one store of 32 bytes bring back a word of the whole group.

## Vector code

`compile` translates the same optimized blocks as the scalar JIT. Every value of a block occupies one 256-bit register with four lanes of 64 bits, for guests of 32 bits too. Blocks link to each other with direct jumps, and a table finds the target of an indirect jump that all lanes agree on. All blocks share one pool of constants, so each of them occupies one place in the cache instead of one per block. Large values, mostly addresses, stay in the code.

**Branches.** If all lanes choose the same way, the code follows it. Otherwise it writes each lane's own program counter and returns to the scheduler. After a change to the stack pointer that could differ between lanes, the exit of the block compares it.

**Operations without vector form.** AVX2 has no instruction for divisions, for most calls to small functions, and for some packed operations. A Rust function computes those for each lane.

**Floating point.** The four lanes share the host's MXCSR register, which holds one rounding mode and one set of exception flags. A group therefore enters vector code only if its lanes agree on the rounding mode. The flags need more work, because a flag that one lane raises would show up in all four. Vector code starts with the flags that all lanes have in common, and it writes the operands of each operation into a log of 8 KiB. When the code returns or the log fills up, it checks MXCSR for new flags. Most of the time there are none, since a lane that rounded once keeps its `inexact` flag. Otherwise a Rust function repeats the logged operations for each lane alone and adds the right flags to the right lane.

Results that are NaN, and conversions of values that do not fit, also go to a Rust function, because each architecture defines them in its own way.

**Undefined bits.** Vector code follows the scalar rule: a block runs as long as it reads no register with undefined bits. If one lane holds undefined bits in a register that the block reads, all lanes leave vector code for that block.

**Helpers, heap and system calls.** A helper or a heap function runs for each lane in turn, without leaving vector code unless a lane stops. `malloc` and `free` go further: if all lanes pass the same argument and their heaps have the same state, one pass serves all four. System calls return to the scheduler, and each lane performs its own.

**Coverage.** The counters of one edge form four neighbouring bytes, and one vector instruction updates them. They stop at 128, which falls into the same class as every higher count.

## Differences from the plan

The appendix of [roadmap.md](roadmap.md) holds the original directive. The engine departs from it in these points:

- **Idle lanes.** Lanes that travel alone use scalar code instead of masks, for the gain shown above.
- **Guests of 32 bits** use four lanes of 64 bits instead of eight lanes of 32 bits.
- **Equal allocations** return the addresses of separate runs. The plan wanted equal addresses in all lanes after equal requests, but `verify-vector` can only compare lanes with single runs if the addresses match those runs.
- **Equal system calls** run once per lane instead of once per group.
- **Graphs** exist for scalar code only. Vector code runs single blocks.
- **Differential coverage** does not exist. [roadmap.md](roadmap.md#6-later) records what the measurements for it showed.

## Results

Vector code runs most of the guest's instructions: about 59% in the JSON parser and 74% to 79% in Lua. Whether that makes fuzzing faster depends on the program and on the length of the session. The table gives the cases per second of all three ways in alternation, with seed 2. Rows of up to 600,000 parser cases or 6,000 Lua cases show the median of three or five runs, and the others a single run.

A parser case starts at the function `parse_value` and ends when it returns. The Lua rows come from an earlier build, and their cases cover everything from the first read to the end of the process:

| Program | Cases | Scalar JIT | Vector groups | `auto` | Groups / JIT | `auto` / JIT |
| --- | --- | --- | --- | --- | --- | --- |
| JSON parser, rv64gc library | 100,000 | 229,890 | 199,960 | 234,030 | 0.87 | 1.02 |
| | 600,000 | 217,210 | 204,180 | 216,240 | 0.94 | 1.00 |
| | 2,500,000 | 263,790 | 248,250 | 270,710 | 0.94 | 1.03 |
| JSON parser, Ubuntu's library | 100,000 | 185,770 | 164,480 | 187,900 | 0.89 | 1.01 |
| Lua, RISC-V | 6,000 | 6,560 | 5,960 | 6,680 | 0.91 | 1.02 |
| | 20,000 | 7,590 | 7,890 | 7,760 | 1.04 | 1.02 |
| | 60,000 | 8,220 | 9,230 | 8,860 | 1.12 | 1.08 |
| | 200,000 | 7,880 | 8,770 | 8,770 | 1.11 | 1.11 |
| Lua, AArch64 | 6,000 | 7,120 | 6,160 | 7,160 | 0.87 | 1.01 |
| | 60,000 | 10,710 | 11,330 | 11,010 | 1.06 | 1.03 |
| Lua, 32-bit ARM | 6,000 | 6,370 | 5,900 | 6,450 | 0.93 | 1.01 |
| | 60,000 | 8,600 | 9,540 | 9,130 | 1.11 | 1.06 |
| Lua, x86-64 | 6,000 | 5,630 | 5,050 | 5,690 | 0.90 | 1.01 |
| | 60,000 | 7,440 | 7,810 | 7,490 | 1.05 | 1.01 |

Sessions of one second favor the JIT. The groups gain ground in longer ones, but only on Lua do they pass it. Short sessions spend much of their time on new corpus entries and on translation, and a group translates more code: vector code for the common path, and scalar code for lanes that travel alone. `auto` covers both cases. It matches the JIT in short sessions and stays within 5% of the faster engine in all others.

Programs that treat every input alike gain far more. `bench/groups/` holds such loops. Their cases cover the function `work`, which contains the loop. The sessions ran for 2 to 5 seconds, and each figure is the median of three:

| Program | Scalar JIT | Vector groups | `auto` | Groups / JIT |
| --- | --- | --- | --- | --- |
| SHA-256 | 8,110 | 20,440 | 14,970 | 2.52 |
| Integer arithmetic | 10,340 | 21,780 | 16,850 | 2.11 |
| Floating point | 8,860 | 15,170 | 12,890 | 1.71 |
| CRC-32, bit by bit | 6,530 | 8,890 | 8,040 | 1.36 |
| CRC-32 with a table | 29,590 | 23,880 | 29,640 | 0.81 |

When the engine first worked, the ratios for the parser and Lua lay between 0.54 and 0.79. The roadmap lists the changes since then, in [two](roadmap.md#most-instructions-in-vector-code) [rounds](roadmap.md#groups-in-everyday-use).

Both engines build the same corpus and find the same edges and faults, wherever a case limit ends the session. A group runs its four cases first, and then counts and evaluates them one by one, in the order of single runs.

The engine reaches its target of 1.5 times the JIT's speed on three of the five loops, and misses it on both real programs. Profiles of the JSON parser (200,000 cases) and of Lua on RISC-V (60,000 cases) show why. Both cover the whole program. The table counts host cycles per guest instruction and lane:

| Program | Scalar JIT | Vector code | Scalar code in a group | Mean of a group |
| --- | --- | --- | --- | --- |
| JSON parser, rv64gc library | 3.9 | 2.8 | 5.2 | 3.5 |
| Lua, RISC-V | 5.6 | 3.6 | 7.0 | 4.4 |

- **Vector code gains less than its four lanes promise.** A step that serves four lanes costs 11.1 cycles in the parser and 14.3 in Lua, against 15.6 and 22.2 for four scalar instructions. Fuzz cases are short walks through a large amount of code, so waiting for code and data takes more time than the arithmetic that vectors speed up.
- **Lanes that travel alone cost more than in a session of their own.** Their blocks end at every meeting point and compare their keys there.
- **Much of the work happens outside of translated code, once per lane.** Helpers take 30% of the JIT's time in Lua, and heap calls another 12%. A group saves nothing on the former, and little on the latter. In the parser, the scheduler adds its own cost: the engine loop takes 7.0% of a group's time and 2.9% of the JIT's.

`fuzz` therefore uses `--engine auto` by default. `--engine vector` and `--engine jit` fix the choice, which helps to compare them.

## Testing

1. **`--engine verify-vector`** runs each group of fuzz cases again, lane by lane, in the interpreter. It compares exits, registers, memory, undefined bits, instruction counts and coverage. Short sessions miss rare paths: a [false crash](roadmap.md#errors-that-this-work-exposed) stayed hidden in sessions of 5,000 Lua cases, so a full check runs 20,000 cases for each guest and several seeds.
2. **Whole sessions** with one seed must reach the same corpus, edges and faults as the scalar JIT. A test repeats this for every case limit from 56 to 79 (`groups_and_single_lanes_agree_at_every_case_limit`), because a limit may fall inside a group.
3. **A stress mode** in the unit tests returns to the scheduler at random points, so the rare paths run often.
4. **Unit tests** run every operation with different operands in each lane, and loads and stores at all offsets with all permissions, against the interpreter. One of them fills all registers first, so that each access must move values to memory (`accesses_keep_values_under_register_pressure`).
