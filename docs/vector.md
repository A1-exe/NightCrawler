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

No AVX-512 version exists. The development machine cannot run one, so its code would have no test. [avx512.md](avx512.md) explains what that costs.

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

Lanes that travel alone share the scalar JIT's code generator, but not all of its advantages: the words of their memory lie one row apart, and their blocks end wherever lanes can meet. Values that cross two words take the instruction `pdep` where the processor runs it fast, and shorter encodings keep the code small. An instruction of such a lane costs 1.4 to 1.6 times as much as one of the scalar JIT.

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

**Window.** The bounds check compares an address with the end of the flat window. Behind a failed check, a table finds memory that a 64-bit guest mapped at a high address, so no ordinary access pays for that table. A software TLB would cost every access: in a test of the scalar loop, flat memory ran at 18.6 billion instructions per second, a TLB that always hits at 12.7, and a walk of five levels at 9.4. A guest of 32 bits owns a window of 4 GiB per lane and needs no bounds check. In a [snapshot of another machine](snapshots.md), all memory of a 64-bit guest lies in pieces of 1 MiB at scattered addresses, and the code looks up the place of a piece before each access. The lanes share the layout of these pieces, so one lookup serves all four. Only lanes that disagree on the address call a shared routine, which looks up each one.

A group reserves its memory without using it: four lanes of a 32-bit guest take 32 GiB of host addresses, half of them for permissions. The host commits only the pages that a guest touches.

**Reset.** The group starts its cases together and resets once all of them finish. Each lane keeps its own list of dirty blocks, but the reset merges the four lists and restores every listed block in all lanes: one load from the snapshot and one store of 32 bytes bring back a word of the whole group. A block that no lane changed leaves the list. Memory that the heap or `mmap` handed out during the case never enters it, because the reset turns all of that back into zeros at once.

**Large blocks.** Image parsers and compressors ask for megabytes and touch a few pages. A page table handles that for free. In a flat window, every byte needs its permission before the first access and loses it at the end, four times over in a group. The memory manager therefore postpones that work for whole pages inside of blocks from 32 KiB on. A side table notes the permissions of such a page, while the page itself keeps none. Generated code then finds an access that it may not do and asks Rust, which prepares the page, mostly for all four lanes at once. A `free` changes the note only, and a reset skips the page. A program that allocates 8 MiB and touches 60 bytes runs over 60 times as many cases per second this way, in single runs and in groups.

## Vector code

`compile` translates the same optimized blocks as the scalar JIT. Every value of a block occupies one 256-bit register with four lanes of 64 bits, for guests of 32 bits too. Blocks link to each other with direct jumps, and a table finds the target of an indirect jump that all lanes agree on. All blocks share one pool of constants, so each of them occupies one place in the cache instead of one per block. Large values, mostly addresses, stay in the code.

**Branches.** If all lanes choose the same way, the code follows it. Otherwise it writes each lane's own program counter and returns to the scheduler. After a change to the stack pointer that could differ between lanes, the exit of the block compares it.

**Operations without vector form.** AVX2 has no instruction for divisions, for most calls to small functions, and for some packed operations. A Rust function computes those for each lane.

**Floating point.** The four lanes share the host's MXCSR register, which holds one rounding mode and one set of exception flags. A group therefore enters vector code only if its lanes agree on the rounding mode. The flags need more work, because a flag that one lane raises would show up in all four. Vector code starts with the flags that all lanes have in common, and it writes the operands of each operation into a log of 8 KiB. When the code returns or the log fills up, it checks MXCSR for new flags. Most of the time there are none, since a lane that rounded once keeps its `inexact` flag. Otherwise a Rust function repeats the logged operations for each lane alone and adds the right flags to the right lane.

Results that are NaN, and conversions of values that do not fit, also go to a Rust function, because each architecture defines them in its own way.

**Undefined bits.** Vector code follows the scalar rule: a block runs as long as it reads no register with undefined bits. If one lane holds undefined bits in a register that the block reads, all lanes leave vector code for that block. One case is common enough for a rule of its own: functions save registers that their caller never set, and `pop` brings the undefined words back. The code goes on after such a load, notes in a flag of the block that the register is undefined, and settles the matter when it leaves the block (`src/il/carried.rs`).

**Chains.** Vector code used to run one block at a time, with a check of the instruction limit and of undefined bits at the top of each. Hot loops now run as chains (`src/jit/chain.rs`): the engine interrupts vector code now and then, notes the block, and watches four runs from a block that comes up eight times. The rounds that all four took the same way become one long block, with a single check at its top. Registers keep their values across the seams, and the counters of the edges change once per chain instead of once per round. Loops gain 9% to 74% from this. Other hot paths gained nothing in the same trial, so chains cover loops only.

**Heap and library functions.** NightCrawler serves the memory and string functions of the C library itself. The lanes of a group mostly call them with the same arguments, and then one pass over the rows of their memory does the work of four calls (`src/jit/serve.rs`). This covers `malloc`, `calloc`, `realloc`, `free`, copies, fills, searches and comparisons. Each lane receives its own result, and the byte of a fill or a search may differ between lanes. If other arguments differ, each lane gets a quick answer of its own. Only a lane that meets something unusual, such as undefined bytes, takes the long way through a helper.

These calls decide more than they seem to. GCC compiles the inner loop of SHA-256 to 64 overlapping moves of 28 bytes per block. While one pass could not serve an overlap, that loop ran at a fifth of the JIT's speed in groups. A test now counts how such calls end, so a loss of this kind can no longer hide. Generated code calls these functions directly, and only an unusual call still goes through a helper.

**Helpers and system calls.** A helper runs for each lane in turn, without leaving vector code unless a lane stops. System calls return to the scheduler, and each lane performs its own. A shared call would save 2% at most on real programs.

**Coverage.** The counters of one edge form four neighbouring bytes, and one vector instruction updates them. They stop at 128, which falls into the same class as every higher count.

## Register coverage

All lanes of a group start from the same state and differ in their input alone. A register that holds different values at the same instruction therefore depends on the input. gamozolabs calls this comparison the main reason to vectorize an emulator, and `--register-coverage on` makes use of it (`src/differ.rs`).

**Checks.** At each exit of a block, vector code compares the registers that the block wrote with those of lane 0. It leaves out copies, and registers that cannot differ. One test and one jump end the check, and only a difference leads to Rust code. Lanes that ran alone skip these checks, so the scheduler compares all registers when the lanes meet or part. The result of a served function such as `strcmp` gets a check of its own.

**Events.** The first 16 different values of a register at an instruction count as news. After those, only a new lowest or highest value does. The reason lies in two kinds of registers: one with few values looks like a state, and one with many like a number. Each caller of a function counts separately, because two state machines may share one loop that walks their tables.

**Use.** Inputs with such events never enter the corpus. They wait in a queue of their own, which receives one in four rounds of mutation, and leave it once later inputs own all of their events. The status line shows their number as `hints`.

`bench/stages.c` holds seven locks, each with a crash behind it. Five seeds with 20 seconds each opened them as follows. A cell gives the median time to the crash and the number of seeds that got there:

| Lock, x86-64 | Edges only | `--value-profile on` | `--register-coverage on` | `--register-coverage 64` |
| --- | --- | --- | --- | --- |
| Eight magic bytes | 0.02 s | 0.03 s | 0.05 s | 0.06 s |
| Three strings through one loop | 1 of 5 | 1 of 5 | 1 of 5 | 1 of 5 |
| A number behind an exclusive or | never | 1 of 5 | never | never |
| State machine with 9 states | never | never | 0.40 s | 0.73 s |
| 12 records, counted without a branch | never | never | 1.39 s | 4.84 s |
| More than 40 separators | 0.21 s | 0.07 s | 0.19 s | 0.52 s |
| State machine with 25 states | never | never | never | 0.98 s |

The same three locks fall on RISC-V, and only with register coverage. A simpler form, which counts each register once per place, opened none of them. gamozolabs tried that form in 2022 and saw "almost no effects" either. It has one advantage: a check can remove itself after its report, as his did. Ours look for new values, so they have to stay in the code.

The signal has a price. The checks take up to 21% of the speed, and the queue takes cases from the rest of the session. On libtiff and libxml2, sessions of a minute ended with 5% to 11% fewer edges in the median, and all 20 pairs of sessions with equal seeds lost some. The JSON parser showed no difference. The option therefore stays off by default, and [chains](#vector-code) pause while it is on, because they keep registers out of the places where the checks look.

## Differences from the plan

The appendix of [roadmap.md](roadmap.md) holds the original directive. The engine departs from it in these points:

- **Idle lanes.** Lanes that travel alone use scalar code instead of masks, for the gain shown above.
- **Guests of 32 bits** use four lanes of 64 bits instead of eight lanes of 32 bits.
- **Equal allocations** return the addresses of separate runs. The plan wanted equal addresses in all lanes after equal requests, but `verify-vector` can only compare lanes with single runs if the addresses match those runs.
- **Equal system calls** run once per lane instead of once per group.
- **Graphs** exist for scalar code only. Vector code runs single blocks and [chains](#vector-code) for hot loops.
- **Differential coverage** looks at registers only, and stays off by default. The plan also wanted the addresses of loads and stores, but they come from registers that the checks see already.

## Results

Groups win on programs that treat every input alike, by a factor of up to 4.3. On parsers they come close to single runs, and mostly stay behind them. All figures count cases per second on one core. The engines took turns on that core, and each figure is the median of three rounds.

**Parsers.** Each case starts at the function under test and ends when it returns. The sessions took 2 to 5 seconds and started from a few small files:

| Program | Architecture | Scalar JIT | Vector groups | Groups / JIT |
| --- | --- | --- | --- | --- |
| JSON parser | x86-64 | 179,345 | 153,194 | 0.85 |
| | RISC-V | 132,268 | 152,316 | 1.15 |
| | i386 | 83,460 | 80,775 | 0.97 |
| | 32-bit ARM | 84,880 | 83,389 | 0.98 |
| libtiff | x86-64 | 11,354 | 9,168 | 0.81 |
| | RISC-V | 13,484 | 10,164 | 0.75 |
| | i386 | 6,946 | 6,215 | 0.89 |
| | 32-bit ARM | 12,141 | 9,251 | 0.76 |
| libxml2 | x86-64 | 13,458 | 10,147 | 0.75 |
| | RISC-V | 14,990 | 11,779 | 0.79 |
| | i386 | 9,478 | 8,187 | 0.86 |
| | 32-bit ARM | 12,767 | 9,192 | 0.72 |

The machine also ran other work, so a single ratio may be off by several percent. The JSON parser on RISC-V shows this: a repeat with longer sessions gave 0.92 instead of 1.15.

**Longer sessions.** Here `auto` has time to measure both ways:

| Program | Cases | Scalar JIT | Vector groups | `auto` | Groups / JIT | `auto` / JIT |
| --- | --- | --- | --- | --- | --- | --- |
| JSON parser, x86-64 | 2,000,000 | 193,509 | 185,572 | 206,449 | 0.96 | 1.07 |
| JSON parser, RISC-V | 2,000,000 | 224,265 | 206,302 | 218,676 | 0.92 | 0.98 |
| libtiff, x86-64 | 120,000 | 14,421 | 13,210 | 15,476 | 0.92 | 1.07 |
| libtiff, RISC-V | 120,000 | 17,198 | 13,374 | 16,899 | 0.78 | 0.98 |
| libxml2, x86-64 | 120,000 | 18,212 | 18,028 | 17,832 | 0.99 | 0.98 |
| libxml2, RISC-V | 120,000 | 22,011 | 20,565 | 22,275 | 0.93 | 1.01 |
| SHA-256, x86-64 | 100,000 | 12,524 | 26,289 | 21,968 | 2.10 | 1.75 |

**Uniform loops.** `bench/groups/` holds programs whose cases take the same path for every input. `auto` needs a second of work before its first comparison, so short sessions show the speed of the JIT:

| Program | Architecture | Scalar JIT | Vector groups | Groups / JIT |
| --- | --- | --- | --- | --- |
| SHA-256 | x86-64 | 9,821 | 20,341 | 2.07 |
| | RISC-V | 10,156 | 27,817 | 2.74 |
| | i386 | 3,908 | 16,296 | 4.17 |
| | 32-bit ARM | 6,017 | 25,665 | 4.27 |
| Integer arithmetic | x86-64 | 6,287 | 23,433 | 3.73 |
| | RISC-V | 7,660 | 18,315 | 2.39 |
| | i386 | 7,359 | 21,178 | 2.88 |
| | 32-bit ARM | 7,587 | 21,871 | 2.88 |
| Floating point | x86-64 | 6,672 | 16,712 | 2.50 |
| | RISC-V | 6,449 | 14,435 | 2.24 |
| | 32-bit ARM | 6,622 | 18,518 | 2.80 |
| CRC-32 with a table | x86-64 | 17,749 | 25,717 | 1.45 |
| | RISC-V | 23,430 | 25,934 | 1.11 |
| | i386 | 18,039 | 25,786 | 1.43 |
| | 32-bit ARM | 28,338 | 28,400 | 1.00 |

When the engine first worked, the ratios for the parser and Lua lay between 0.54 and 0.79. The roadmap lists the changes since then, in three rounds: [one](roadmap.md#most-instructions-in-vector-code), [two](roadmap.md#groups-in-everyday-use) and [three](roadmap.md#gaps-to-avx-512).

Both engines build the same corpus and find the same edges and faults, wherever a case limit ends the session. A group runs its four cases first, and then counts and evaluates them one by one, in the order of single runs.

The original target asked for 1.5 times the JIT's speed. The engine reaches it on every architecture for the first three kinds of loops, and on no parser. Profiles show why. The table counts host cycles per guest instruction and lane:

| Program | Scalar JIT | Vector code | Lanes that travel alone | Instructions in vector code |
| --- | --- | --- | --- | --- |
| JSON parser, x86-64 | 3.9 | 2.4 | 6.2 | 63% |
| JSON parser, RISC-V | 4.0 | 1.8 | 5.6 | 63% |
| libtiff, x86-64 | 3.3 | 1.8 | 4.8 | 46% |
| libtiff, RISC-V | 2.8 | 1.9 | 4.4 | 38% |
| libxml2, x86-64 | 7.8 | 6.0 | 10.9 | 53% |

- **Vector code gains less than its four lanes promise.** Fuzz cases are short walks through a large amount of code. Waiting for code and data takes more time than the arithmetic that vectors speed up, above all in libxml2.
- **Lanes that travel alone cost 1.4 to 1.6 times as much as single runs.** Their blocks end at every meeting point and compare their keys there. Their data also lies in four times as many cache lines, because the lanes interleave.
- **Work outside of translated code costs more per case.** This covers resets, heap calls, the scheduler, and the translation of code in two forms. The [third round](roadmap.md#gaps-to-avx-512) removed most of the excess.

`fuzz` therefore uses `--engine auto` by default. `--engine vector` and `--engine jit` fix the choice, which helps to compare them.

## Testing

1. **`--engine verify-vector`** runs each group of fuzz cases again, lane by lane, in the interpreter. It compares exits, registers, memory, undefined bits, instruction counts and coverage. Short sessions miss rare paths: a [false crash](roadmap.md#errors-that-this-work-exposed) stayed hidden in sessions of 5,000 Lua cases, so a full check runs 20,000 cases for each guest and several seeds.
2. **Whole sessions** with one seed must reach the same corpus, edges and faults as the scalar JIT. A test repeats this for every case limit from 56 to 79 (`groups_and_single_lanes_agree_at_every_case_limit`), because a limit may fall inside a group.
3. **A stress mode** in the unit tests returns to the scheduler at random points, so the rare paths run often.
4. **Unit tests** run every operation with different operands in each lane, and loads and stores at all offsets with all permissions, against the interpreter. One of them fills all registers first, so that each access must move values to memory (`accesses_keep_values_under_register_pressure`).
