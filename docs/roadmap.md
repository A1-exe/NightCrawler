# Roadmap

**Status:** Branch `main` holds all six steps, the [profile of the whole system](#profile-of-the-whole-system) and three later rounds: [most instructions in vector code](#most-instructions-in-vector-code), [groups in everyday use](#groups-in-everyday-use) and [fewer misses on test programs](#fewer-misses-on-test-programs). The second of them also added [snapshots at any place](harness.md). Branch `trace-jit` adds a fourth round, [tracing in translated code](#tracing-in-translated-code), and branch `long-cases` a fifth, [long cases](#long-cases), together with [snapshots from debuggers](snapshots.md), and a sixth, [gaps to AVX-512](#gaps-to-avx-512). Steps 3 and 4 miss their speed targets on real programs. The fourth round reached its own, ten times the interpreter's speed, in one set of measurements, but three later sets gave about eight times. Its probe budget also costs `SimpleCmpTest` 10 to 142 cases on four guests. The measurements of step 6 spoke against all three of its ideas, but the sixth round found a form of register coverage that pays on state machines. No step is open.

NightCrawler runs programs for RISC-V, ARM, x86 and MIPS, each with 32 and 64 bits, on an interpreter and a scalar JIT. The work ahead makes it faster. Six steps lead there, in this order, and each one ends with numbers that a command can check.

## Finished

| Milestone | Result |
| --- | --- |
| IL core | `src/il/`: builder, interpreter, rules for undefined bits ([il.md](il.md)) |
| Scalar JIT | `src/jit/`: translates one block at a time to x86-64 code |
| RISC-V | RV32 and RV64 with the extensions that Ubuntu's compiler uses |
| AArch64 | ARMv8.1 without cryptography |
| x86-64 and i386 | SSE4.2 and the x87 unit |
| MIPS | o32, n32 and n64 in both byte orders, MIPS32R2 and MIPS64R2 |
| 32-bit ARM | A32 and Thumb-2 of ARMv7 with VFPv4, without NEON |

`tests/random_diff.py` compares single instructions with QEMU or the host processor, and `tests/guest.rs` compares whole programs.

## Where the time goes

Faster code alone no longer helps much. At commit `f038d0e`, the JSON parser in `bench/json.c` spent only 44% of its time in translated code:

| Share | Activity |
| --- | --- |
| 44% | Translated code |
| 13% | Interpreter, after a register received undefined bits |
| 9% | System calls and heap calls |
| 8% | Helpers |
| 6% | Reset |
| 5% | Slow paths of memory accesses |
| 3% | Translation and tracing |
| 12% | Everything else |

Twice the speed in translated code would therefore gain a factor of 1.29 overall. The order of the steps follows from this table.

## 1. Cycle accounting

`--profile on` prints such a table for any run, and `--profile places` adds the guest addresses that cost the most. The activities add up to the whole time, so a line called "unaccounted" shows what the profile misses.

## 2. Cheaper exits

- Keep blocks in translated code when a register holds undefined bits.
- Translate the vector and bit-manipulation instructions that string functions use. Check the other guests for the same pattern.
- Serve `malloc`, `free` and frequent system calls without leaving translated code.
- Move slow paths out of line.
- Explain why the JSON parser runs at 270 million instructions per second in translated code, while loops reach 1.9 billion.

Done when the JSON parser reaches 37,500 cases per second on one thread and spends at least 75% of its time in translated code.

**Outcome.** The parser now handles 43,270 cases per second, which meets the first condition. Translated code takes 45% of the time, so the step misses the second one by a wide margin. With the C library built for rv64gc, described below, the share rises to 56% and still misses: corpus and coverage take 10.4%, reset 8.4%, heap calls 5.4%, helpers 3.7% and system calls 3.2%. These changes produced the gain, roughly in the order of their effect:

- **Coverage.** Each edge of a branch gets a fixed counter when the JIT translates its block, so the counters of one case share a few cache lines and a short scan finds them. Indirect jumps hash into the other half of the map, and translated code lists such an edge on its first visit without a branch. Finding the edges of a case used to take 12% of the time.
- **Undefined bits.** A block that reads no affected register stays in translated code. The interpreter's share for this reason fell from 13% to 0.4%, and the checks in translated code cost another 1.5%.
- **Heap calls.** Allocation functions run as helpers inside translated code instead of a full exit.
- **Stack frames.** `Forget` leaves out the words that the block overwrites first, and 64-bit stores into fresh stack memory stay inline.
- **Reset.** Blocks that most cases write stay dirty across resets, and a single lane copies them whole.
- **Smaller items.** The engine, the memory manager and the heap use a cheaper hash. System calls encode their structures on the stack, which brought `fstat` from 6,000 to 1,900 cycles. The comparison solver stops at its limit. `orc.b` became packed operations.

The profile of the final build:

| Share | Activity |
| --- | --- |
| 45.4% | Translated code |
| 18.5% | Helpers |
| 8.8% | Corpus and coverage |
| 7.7% | Reset |
| 3.9% | Heap calls, besides their helper path |
| 3.4% | System calls |
| 12.3% | Everything else |

The profile's own clock took 14% of that time. `--profile places` puts RISC-V vector instructions at about 15% and heap calls at about 9% with their helper path. A translation of the vector instructions needs room for 32 more registers, which the slot masks of the IL cannot describe yet ([il.md](il.md#helpers)).

The other guests show a different pattern. Their string functions need no helpers, which take under 0.05% of the Lua script's time on each of them. Undefined bits cost them instead: while any register held such bits, every block entry asked the engine whether the block read them. With `--uninit word`, those questions took 27.6% of the Lua script's time on AArch64, 17.4% on 32-bit ARM and 15.5% on i386.

Each block now answers the question itself. Generated code keeps a copy of the mask of undefined registers in two host slots. On entry, a block clears the registers that the previous block wrote, using a table of written registers per instruction count, and then tests its own register mask against the copy. Only a block that reads an affected register leaves for the interpreter, and Rust brings its own record up to date whenever control returns to it. The Lua script, median of five runs with `--uninit word`:

| Guest | Before | After |
| --- | --- | --- |
| AArch64 | 0.275 s | 0.200 s |
| 32-bit ARM | 0.32 s | 0.29 s |
| i386 | 0.38 s | 0.34 s |

With `--uninit off` the times stay the same, and the profile of AArch64 no longer lists the check at all. Every block carries the check, so the code per guest instruction grows by about 5 bytes in word mode: from 76.0 to 80.7 bytes for the Lua script on AArch64, and from 59.8 to 64.1 bytes for the parser.

**A C library without vector instructions.** `tests/rv64gc_sysroot.sh` builds GCC 15.2 and glibc 2.43 for plain rv64gc, and installs glibc, libgcc_s and libstdc++ into `target/toolchains/riscv64-rv64gc/sysroot`. objdump finds no `vsetvli`, no `orc.b` and no other vector instruction in ld.so, libc, libm, libgcc_s or libstdc++. The loader reads the architecture attribute of ld.so, or of a static program, and reports only IMAFDC in `AT_HWCAP` when the attribute names neither B nor V. The benchmarks now come from that compiler as well.

The same parser binary, built with `-march=rv64gc`, ran against both libraries. Medians of two rounds of five runs:

| C library | Cases per second | Translated code | Helpers | Guest instructions for 40,000 cases |
| --- | --- | --- | --- | --- |
| Ubuntu, RVA23 | 31,800 | 43% | 31% | 444 million |
| rv64gc | 46,700 | 56% | 3.7% | 525 million |

The rv64gc library becomes the baseline for the steps that follow. It is a new starting point, not a speedup: the scalar string functions run more guest instructions, and the parser compiled for RVA23 against Ubuntu's library still reaches 49,800 cases per second on the same build. The corpora also differ, because each library has its own branches. Ubuntu's library ran 8.8 million helpers per 40,000 cases, the rv64gc one 1.3 million.

Vector instructions take about 15% of the time with Ubuntu's library and none with the baseline. A translation would need wider slot masks, and the baseline cannot gain from it, so the masks keep their 128 slots and the vector instructions keep their helpers.

Translated code itself now runs at about 610 million guest instructions per second, or 6.9 cycles of the 4.2 GHz time-stamp counter per instruction, up from 270 million. The loops of `bench/bench.c` reach about 2.5 billion by the same measure. 4,405 samples of the host's program counter over 200,000 cases split the time of translated code and its thunks this way:

| Share | Part |
| --- | --- |
| 55% | Straight-line code |
| 11% | Store paths out of line, almost all of them first stores into memory that holds no data yet |
| 10% | The thunk that forgets new stack frames |
| 7% | Block exits, which write registers back |
| 7% | Lookups of indirect jumps and returns |
| 7% | Entries into helpers |
| 2% | Checks for undefined bits |

Function calls drive two of these parts, the new frames and the returns through the lookup table, and add first stores into each frame. Graphs keep registers across blocks and absorb small callees, so step 3 attacks the block exits and part of the calls.

## 3. Graphs as a second tier

Today's blocks stay for cold code. A hot block becomes a graph with branches, joins and loops, which keeps guest registers in host registers across blocks. [il.md](il.md#graphs) holds the design.

Done when all tests and `--engine verify` pass, and `bench/bench.c` moves from 1.8 toward 3.5 billion instructions per second without a slower Lua script.

**Outcome.** Hot loops now run as graphs that keep up to eight guest registers in host registers, and all tests and `--engine verify` pass. The step misses its speed target of 3.5 billion instructions per second by almost half: `bench/bench.c` reaches 1.8 billion at best and 1.55 billion at the median of nine runs, against 1.6 and 1.5 billion for the build before, measured in alternation on a busy machine. [il.md](il.md#graphs) describes the design and lists what the directive asks for and this step leaves out.

Best user time of seven alternating runs, on programs and libraries built for rv64gc:

| Program | Before | After |
| --- | --- | --- |
| Integer loop of `bench/bench.c` alone | 0.272 s | 0.258 s |
| Floating-point loop alone | 0.333 s | 0.271 s |
| Recursive `fib(37)` | 0.224 s | 0.254 s |
| `bench/bench.c` | 0.092 s | 0.088 s |
| Lua script | 0.115 s | 0.103 s |

Loops with a chain of floating-point additions gain the most, because the running sum no longer travels through memory. The integer loop already ran at about one cycle per instruction. Recursion loses 13%: the calls of `fib` form no graph, and I have not traced what slows them down. The whole benchmark spends about 71% of its time in translated code, and translation takes most of the rest.

Shorter translation became the second half of this step. The assembler, the optimizer and the register allocator now reuse their memory between blocks and write whole instructions at once. On the Lua script, the best of seven runs went from 63,400 to 33,200 cycles per block for emission, from 21,000 to 15,400 for optimizing, and from 34,100 to 32,100 for lifting. That pays for the graphs, and the Lua script gets faster rather than slower.

The JSON parser reached a median of 34,190 cases per second against 31,250 before, and 35,390 against 32,150 with Ubuntu's library. The machine ran slower on the day of this comparison than for step 2, so only the ratios of 1.09 and 1.10 count. Translated code takes 61% of the parser's time, up from 56%.

`--profile places` used to abort about one run in 60 with an error from glibc's allocator. Its signal handler touched a thread-local value with a destructor, whose registration allocates memory, and it passed `sigaction` a structure in the kernel's layout instead of glibc's. After the fix, 2,300 sampled runs finished without a failure.

The first target therefore stays open. The later [profile of the whole system](#profile-of-the-whole-system) pointed to other costs, and this loop stays as it was.

## 4. Vector engine

One engine runs 1 to N lanes: four of 64 bits, or eight of 32 bits for guests of that size. [vector.md](vector.md) holds the design.

Done when the JSON parser and Lua run at least 1.5 times as many cases per second as on the scalar JIT. The simulation predicts a factor of 1.7 to 2.1 on translated code with four lanes.

**Outcome.** Groups of four lanes run AVX2 code while they agree and scalar code while they do not. `--engine verify-vector` finds no difference between a lane and a single run on the JSON parser or on Lua for seven guests, in every mode for uninitialized memory. The step misses its speed target: vector groups reach 0.79 times the scalar JIT's cases per second on the JSON parser and 0.77 to 0.78 times on Lua. [vector.md](vector.md#results) holds later figures and their causes, and lists [where the engine departs from the directive](vector.md#differences-from-the-plan). Longer sessions have since found [two faults](#errors-that-this-work-exposed) that the checks of this step missed.

The first groups ran scalar code only. Vector code then took over 50% of the parser's instructions and 16% of Lua's. The [profile of the whole system](#profile-of-the-whole-system) led to further gains, and [a later round](#most-instructions-in-vector-code) raised both shares to 70% or more.

## 5. Memory

- Flat memory stays the fast path, and a page table only serves addresses behind a failed bounds check. A software TLB costs too much: flat accesses ran at 18.6 billion instructions per second, a TLB that always hits at 12.7, and a walk of five levels at 9.4.
- Guests of 32 bits get 4 GiB of reserved addresses per lane, which removes the bounds check.
- One permission check serves every access that it dominates.

**Outcome.** All three parts work, and all tests pass, including `--engine verify` and `--engine verify-vector`.

- **Far addresses.** A guest of 64 bits may now map memory at any address below 2^47, up to 256 MiB outside its flat window. Programs with a high link address no longer enlarge the window. An access that fails the bounds check looks its address up in a table of 1 MiB pieces, and no other access pays for that.
- **Windows of 4 GiB.** Guests with registers of 32 bits get the whole range of their addresses, so translated code checks no bounds. `--mem` still limits what the allocator hands out. MIPS programs for n32 use 64-bit registers and keep the ordinary window.
- **Shared checks.** An access that lies inside an earlier access of the same block, with the same base register, runs without a check of its own. This removes 2.3% of the checks in the JSON parser's code and 2.2% in Lua's. The compiler already merges most accesses that would qualify, so the idea gains almost nothing here. Vector code still checks each access.

| Session | Step 4 | Step 5 | Change |
| --- | --- | --- | --- |
| JSON parser, RISC-V, scalar JIT | 41,410 | 40,770 | -2% |
| JSON parser, RISC-V, vector groups | 32,550 | 32,280 | -1% |
| Lua, RISC-V, scalar JIT | 4,980 | 4,900 | -2% |
| Lua, 32-bit ARM, scalar JIT | 4,730 | 4,960 | +5% |
| Lua, i386, scalar JIT | 2,870 | 3,020 | +5% |
| Lua, MIPS o32, scalar JIT | 5,460 | 5,690 | +4% |
| Lua, 32-bit ARM, vector groups | 3,240 | 3,490 | +8% |

The figures count cases per second and give the median of five to seven sessions in alternation. The losses on 64-bit guests lie within the spread of the sessions, which reaches 7%.

The first version of the window made 32-bit guests up to 40% slower. Its permissions began exactly 4 GiB behind the contents, so the addresses of a word and of its permissions agreed in their low 32 bits, and the processor confused the two lines in its first cache. One more page between the arrays cured that. The distance no longer depends on the size of the program, which used to change the speed by accident.

## 6. Later

The directive names three ideas and asks for a measurement before each one: coverage from comparisons, coverage from registers that differ between lanes, and snapshot memory as a constant. I built a trial version of each on the interpreter, in a branch that never joins this one, and measured what it would gain.

**Outcome.** None of the three pays on the two real programs, so the fuzzer keeps edge coverage and ordinary loads. Two of the signals later became options for programs that need them: [`--value-profile`](#fewer-misses-on-test-programs) and [`--register-coverage`](#gaps-to-avx-512).

### Coverage from comparisons and registers

The trial for comparisons gives a new corpus entry to each input that matches more bytes of a comparison of 16 bits or more than any input before. The trial for registers imitates a group: it compares each case with its neighbour among four mutations of one entry, at the first four visits of each conditional branch, and counts each register that differs. Every cell below holds the mean number of edges over the seeds 1 to 5, with the lowest and the highest value in brackets. The JSON parser ran 40,000 cases per seed, and Lua 20,000:

| Program | Edges alone | With comparisons | With registers |
| --- | --- | --- | --- |
| JSON parser | 1,590 (1,499 to 1,652) | 1,471 (1,407 to 1,528) | 1,508 (1,400 to 1,612) |
| Lua | 3,600 (3,479 to 3,692) | 3,511 (3,383 to 3,573) | 3,462 (3,407 to 3,556) |

Both signals add corpus entries that reach no new code, and the fuzzer then spends its cases on them. A trial that compares registers at the first visit only did no better, with 1,503 and 3,416 edges.

Comparisons do help one kind of program. A test program for this measurement transforms each field of its input before it compares it: it swaps the bytes, adds a constant, or applies an exclusive or. The solver that copies compared values into the input cannot pass such a check. In sessions of 1,000,000 cases with three seeds, plain edge coverage and register coverage stopped at 178 edges. Comparison coverage passed the first check with every seed, after 283,000 to 873,000 cases, and reached 180, 192 and 192 edges. No session reached the crash behind the sixth check. An option that switches this signal on would serve such targets, and the trial shows that it must stay off by default.

The same sessions question an existing part. Without the solver, Lua reaches 3,887 edges instead of 3,600, and the JSON parser 1,624 instead of 1,590. The solver earns its place on magic values, where it finds a crash that mutation alone misses, but it takes too many cases from programs without them.

### Snapshot memory as a constant

A translated block could treat a load as a constant if no case ever wrote the loaded word. I recorded 5,000 cases of each program and counted:

| Measurement | JSON parser | Lua |
| --- | --- | --- |
| Loads from words that no case wrote | 36.6% | 15.3% |
| Such loads as a share of all instructions | 8.6% | 3.9% |
| Instructions that constant folding removes without the idea | 11.7% | 11.6% |
| Instructions that it removes with the idea | 13.2% | 12.6% |
| The same two figures if each block knew all registers at its entry | 17.2% and 24.5% | 15.1% and 17.5% |

The idea removes another 1.5% and 1.0% of the instructions. Even perfect knowledge of the registers would raise the gain to 7.4% and 2.4% only. Against that stands a check on every store for memory that code took as a constant. I did not build it.

## Profile of the whole system

With all steps in place, I profiled one session of the JSON parser per engine (`--profile places`, seed 2, 200,000 cases) and worked on the largest costs, one after the other:

| Cost | Change | Gain in cases per second |
| --- | --- | --- |
| The guest's dynamic linker looked up library functions at their first call. That call comes after the snapshot, so each case repeated the work, which took two thirds of the time in translated code | The guest starts with `LD_BIND_NOW=1`, so the linker does this work before the snapshot | JIT +67%, groups +41% |
| Collecting, comparing and clearing the edge counters took 12% | AVX2 code handles 32 counters at a time, and each group makes one pass for all lanes | +1%, and the share falls to 5% |
| Groups changed the permissions of heap blocks and stack frames byte by byte | Whole words | Groups +5% |
| Rare paths make up most of the host code and spread the common path over more cache lines and pages | They moved to a [region of their own](design.md#host-code) | JIT +3% to +6%, groups +1% to +9% |
| The scheduler of a group copied a table of 1.6 KiB twice per turn | It swaps two pointers | Groups +3% |

The first change helps programs that bind lazily. Ubuntu's compiler already asks for early binding, so its build of the parser gains nothing from it. The linker's own edges had also raised the totals. After 40,000 cases, seed 1 now ends at 1,409 edges instead of 1,576, and seed 2 at 1,377 instead of 1,652, so the edge counts of earlier sections do not compare with later ones.

All changes together give these medians of cases per second. Each comes from five sessions of the build before and the build after, in alternation, or seven for seed 1:

| Session | JIT before | JIT after | Groups before | Groups after |
| --- | --- | --- | --- | --- |
| JSON parser, rv64gc library, seed 1 | 40,540 | 73,810 | 32,620 | 57,000 |
| JSON parser, rv64gc library, seed 2 | 42,450 | 66,320 | 34,120 | 49,530 |
| JSON parser, Ubuntu's library, seed 2 | 43,750 | 49,650 | 33,670 | 40,440 |
| Lua, RISC-V | 5,710 | 5,920 | 4,960 | 5,330 |
| Lua, AArch64 | 6,780 | 7,160 | 5,710 | 6,100 |
| Lua, 32-bit ARM | 5,200 | 6,020 | 4,540 | 5,430 |
| Lua, x86-64 | 5,390 | 5,500 | 4,510 | 4,810 |

Afterwards, the time of the profiled sessions divides like this:

| Activity | JIT | Groups |
| --- | --- | --- |
| Translated code, scalar | 52.8% | 25.8% |
| Vector code | | 17.7% |
| Reset | 11.5% | 11.7% |
| Heap calls | 5.8% | 7.3% |
| Engine loop, with the scheduler of a group | 5.5% | 8.9% |
| System calls | 5.3% | 6.1% |
| Corpus and coverage | 5.2% | 4.5% |
| Helpers | 4.0% | 3.4% |
| Unaccounted | 3.4% | 6.6% |
| Tracing and solving | 4.8% | 3.9% |
| Everything else | 1.7% | 4.3% |

Translated code stays the largest cost. An instruction takes 4.2 cycles in these short cases, against about one in a long loop, because each case walks once through a large amount of code that the caches do not hold. I tried pages of 2 MiB against that. For guest memory they gain 2% to 4% in groups and nothing in the scalar JIT, while each worker needs 20 to 35 MiB more. For host code they gain 5%, but the settings of this host grant them to private memory only. Such pages would have to accept writes and execute at the same time, which the code area avoids. Neither change is part of the code.

### Errors that this work exposed

The new sessions reached code that earlier checks had missed, and four older faults came to light:

- **Uninitialized stack bytes on x86-64.** Below the stack pointer lies a red zone of 128 bytes, and a new stack frame must also forget the bytes that earlier pushes moved out of that zone. The front end counted those pushes within one block only, so the result depended on where blocks begin, and groups cut blocks at other places. Each push now forgets its own word. This costs the scalar JIT 5% on Lua for x86-64 and nothing on other guests.
- **A false crash in groups.** If the lanes disagree about an address, vector code leaves for a slower path. It did so before it moved another value out of a register to make room, and the slower path never made that move. Lua on AArch64 then read through a wrong pointer: 52 of 10,000 cases crashed that end normally in a single run.
- **Wrong registers after a fault in groups.** Vector code noted where each register's value lies before the last values had moved. A failing access could then restore a wrong value.
- **The wrong input in a crash report.** The fuzzer shortens each new corpus entry by cutting parts out. If such a shorter input crashed, the fuzzer saved the input as it was before the cut, and that one does not crash. This fault dates from the first version of the fuzzer.

My sessions of `--engine verify-vector` had 3,000 to 5,000 cases for Lua, too few to reach the second fault. They now run 20,000 cases for each of seven guests and five seeds, and a second check compares the corpus, the edges and the faults of whole sessions between both engines. New tests reproduce all four faults.

## Most instructions in vector code

Groups exist to run four inputs at once, yet after the profile above vector code still ran fewer than half of the guest's instructions. This round raised that share. `--profile on` counts the instructions of both kinds of code. All sessions use seed 2, with 40,000 cases for the JSON parser and 20,000 for Lua:

| Program | Before | After |
| --- | --- | --- |
| JSON parser, rv64gc library | 42% | 70% |
| Lua, RISC-V | 42% | 74% |
| Lua, AArch64 | 43% | 77% |
| Lua, 32-bit ARM | 47% | 79% |
| Lua, i386 | 31% | 75% |
| Lua, x86-64 | 32% | 74% |
| Lua, MIPS o32 | 39% | 74% |
| Lua, MIPS n64, little endian | 46% | 79% |

The [simulation](vector.md#expected-gain) puts the limit of this design at 77% and 78%. Short sessions stay below these figures: after 3,000 Lua cases on RISC-V, the share reaches 55%, where it was 4% before.

| Cause | Change |
| --- | --- |
| The trials that shorten a new corpus entry ran one at a time | The fuzzer predicts four trials and [runs them as a group](vector.md#the-scheduler) |
| After a block without vector form, the scheduler compared old positions, and lanes ran ahead of each other through whole functions | Each lane runs that one block, and then the group tries vector code again |
| Accesses to different addresses went through scalar checks, one lane after the other | Vector instructions check all four |
| Every access asked again whether the lanes agree on its pointer | [Shared base registers](vector.md#lanes-in-memory) keep the answer |
| Each block brought its own constants into the cache | All blocks share one pool |
| A group reset its lanes one after the other | One store restores a word of all lanes |
| Heap blocks and stack frames changed their permissions byte by byte, and each entry into translated code updated reference counts | Whole words, and no reference counts. This helps both engines |

The speed in median cases per second, from five sessions of the build before and the build after in alternation, or seven for the JSON parser with the rv64gc library:

| Session | JIT before | JIT after | Groups before | Groups after |
| --- | --- | --- | --- | --- |
| JSON parser, rv64gc library, seed 1 | 80,620 | 83,690 | 62,460 | 70,930 |
| JSON parser, rv64gc library, seed 2 | 71,290 | 72,090 | 53,910 | 62,220 |
| The same with 250,000 cases | 87,950 | 89,210 | 70,210 | 80,090 |
| JSON parser, Ubuntu's library, seed 2 | 54,370 | 55,670 | 44,210 | 50,720 |
| Lua, RISC-V | 6,080 | 6,420 | 5,290 | 5,570 |
| Lua, AArch64 | 6,850 | 7,010 | 5,740 | 5,930 |
| Lua, 32-bit ARM | 5,720 | 6,210 | 4,910 | 5,700 |
| Lua, x86-64 | 5,270 | 5,560 | 4,600 | 4,770 |

The sessions with 250,000 cases ran three times each, and Lua ran 6,000 cases. Groups gained 3% to 16%, and the JIT 1% to 9%. In these short sessions, groups reach 0.85 to 0.92 times the JIT's speed. Longer ones favor them: with 60,000 Lua cases, they reach 1.00 to 1.07 times its speed. [vector.md](vector.md#results) holds those figures and explains why step 4 still misses its target of 1.5.

Three faults came to light:

- **Different edges at a case limit.** A group claimed and evaluated its four cases at once. If the limit fell inside the group, a session on AArch64 ended with 3,423 edges on one engine and 3,426 on the other. Each case now counts in its turn, and a test compares both engines at 24 limits in a row.
- **Needless turns in scalar code.** A Rust function that ended a block without an error reported that vector code cannot run the block, so each lane ran one more block alone. The results were correct, but the group lost time.
- **A race in the test suite.** Two tests compiled the same program to the same file at once, and one of them could read it half written. The compiler now writes to a private file, and the test renames it.

[`demo/`](../demo/README.md) shows the result on all twelve guests: groups find a heap overflow in a small image parser on each of them.

## Groups in everyday use

After the round above, groups ran most instructions in vector code and still lost to the JIT in ordinary sessions. An experiment with programs built for groups then exposed something worse: a loop of floating-point operations ran at 474 cases per second in groups and at 8,410 in the JIT. This round set two goals. Groups must not fall behind in everyday use, and no kind of program may slow down as badly as that loop.

| Cause | Change |
| --- | --- |
| Floating point had no vector form, so each lane left vector code for every block that used it | Vector code [computes it](vector.md#vector-code) and keeps the exception flags of the lanes apart |
| A loop that vector code cannot run cost a round trip per block | The lanes [stay alone for longer](vector.md#the-scheduler) after each fruitless try |
| Each switch between lanes moved the engine, two tables and the plan for the next event from lane to lane | The scheduler calls the shared engine directly, updates one key instead of four, and finds recent translations without a hash table |
| `malloc` and `free` ran once per lane | One pass serves all lanes if they agree |
| The user had to know which engine suits a program | The new default [`auto`](vector.md#single-runs-or-groups) measures both |

The table shows cases per second, seed 2, one session each. "Before" is commit `94fb10c`, and the JIT runs as fast as before:

| Program | Cases | JIT | Groups before | Groups after | `auto` |
| --- | --- | --- | --- | --- | --- |
| Floating point | 2,000 before, 60,000 after | 9,300 | 474 | 15,340 | 13,510 |
| JSON parser, rv64gc library | 250,000 | 94,020 | 81,030 | 90,360 | 90,400 |
| Lua, RISC-V | 60,000 | 8,220 | 8,640 | 9,230 | 8,860 |
| SHA-256 | 8,000 before, 120,000 after | 7,980 | 19,840 | 21,390 | 17,280 |

**What it reached.** `auto` stays between 0.96 and 1.11 times the JIT's speed in all fourteen sessions of this round, so the default no longer costs speed. Groups alone win on Lua from 20,000 cases on. On the JSON parser they need a million cases, about twelve seconds, to pass the JIT. These cases cover the whole program. With cases that contain only `parse_value`, groups [stay behind the JIT](vector.md#results) in sessions of any measured length.

**What it missed.** Groups alone still lose 7% to 15% in sessions of about a second, because they translate the program twice, for vector code and for lanes that travel alone. The factor of 1.5 from step 4 remains out of reach for both real programs.

One idea did not pay. I gave each size of heap block slots of its own, so that lanes agree on more addresses after they allocated strings of different lengths. The speed of groups against the JIT did not change on the parser, and the code went away again.

The first versions of `auto` were wrong in an instructive way. They compared both ways on halves of one round of 64 cases, which measured groups with cold caches, and they stayed with the JIT although groups ran Lua 15% faster. They also mixed two kinds of cases that need different answers. The trials now run longer, start with a warm-up, and decide separately for solved comparisons and for mutated inputs.

Three faults came to light:

- **Garbage in NaN results.** A NaN of 32 bits kept bits of its operand above bit 31. The new test for floating point found this.
- **Files on 32-bit RISC-V.** `fseek` failed for every file, because the table of system calls lacked `llseek` for this guest.
- **A slow start.** With the first version of `auto`, each worker prepared a group before its first case, which halved the speed of sessions of 20 milliseconds. It now does so when the first group runs.

### Snapshots at any place

The same round added `--snapshot`, `--input` and `--until`. A case can start at any function or address, receive its input in stdin, a file, a buffer or global memory, and end when the function returns. [harness.md](harness.md) explains the options, and [targets.md](targets.md) shows what else makes a target fast. On the JSON parser, a snapshot at `parse_value` doubles the speed.

The tests run nine harnesses on `tests/guest/harness.c` with every engine and replay each crash. Eight of them also ran on all twelve guests, where every engine gave the same results and every crash replayed.

## Fewer misses on test programs

[`demo/targets.sh`](../demo/targets/README.md) fuzzes 27 test programs from LLVM, LibAFL and Google on each guest. Before this round, NightCrawler missed 4 to 10 of them on each guest that built all 27. The two MIPS guests with 64-bit pointers built only the 4 programs in C, and missed one of those. Each miss pointed at something that the emulator or the fuzzer lacked:

| Cause | Change |
| --- | --- |
| The string functions of glibc compare words or vectors, so their operands rarely match bytes of the input | [`src/routines.rs`](../src/routines.rs) hooks `memcmp`, `strcmp` and nine related functions, also their IFUNC versions behind the GOT, and records the buffers that they compare |
| A byte loop reaches the same coverage bucket after five matching bytes as after four, and four separate checks that each set one bit only count together | The solver follows a chain of solved inputs that satisfy more comparisons, up to 64 steps |
| The halves of a 64-bit comparison on a 32-bit guest decide one branch together, and so do the pieces of a vector comparison | The solver writes two operands that lie side by side in the input at once |
| A big-endian guest loads the bytes of a string in reverse order, and solved operands left out their short forms | The solver also writes text in big-endian order and in the fewest bytes that hold the value |
| Library functions read whole words, so `word` mode accepted unwritten bytes behind a string | The hooks check the bytes that decide the result of each call |
| A function that calls no other keeps its variables below the stack pointer on x86-64, where earlier calls left data that counted as written | Each `call` forgets the 128 bytes below the new stack pointer |
| RISC-V, AArch64, 32-bit ARM and MIPS processors return a value for a division by zero | `--divide-by-zero fault`, the default, stops there with `DivideError` |
| A loop without end gave no saved input | Timeouts count as faults, up to eight per session |
| A signed overflow looks like any other addition | The demo builds that test with the trap mode of UBSan, as libFuzzer's tests use UBSan |
| [`tests/toolchains.sh`](../tests/toolchains.sh) installed only the C compiler for mips64 and mips64el | It also installs Debian's `g++-14` and `libstdc++` for both |

The mutator also follows the havoc stage of AFL and LibAFL more closely now. It inverts and negates bytes, writes AFL's interesting values in 1, 2, 4 and 8 bytes, fills and swaps blocks, takes a block from the same place in another input, and splices two inputs. `--dictionary` reads tokens in the format of AFL and libFuzzer. I ported these mutations instead of linking LibAFL, because its mutators expect LibAFL's own types for inputs and state. On the JSON parser, the new mutator made no measurable difference: 1,574 edges against 1,585 for the old one, over three seeds of 80,000 cases.

`--value-profile on` adds the signal that the trial of [step 6](#coverage-from-comparisons-and-registers) measured, now in every engine. Each branch on equality counts how many bytes its two operands share, in the hashed half of the coverage map. The lifters name the operands from the instruction or from the flag slots, not from the IL of the block. A group cuts blocks at other places than a single lane does, and both must count the same values. A test program compares `value ^ key` with a magic number, where the key lies in a volatile variable, so the solver cannot copy the answer into the input. With the option off, no session found the crash in 5,000,000 cases on arm, aarch64 and i386, or in 20,000,000 on riscv64 and x86_64. With it on, seed 1 found it after this many cases, built with `-O2`:

| riscv64 | arm | aarch64 | i386 | x86_64 | mips64 | mipsel |
| --- | --- | --- | --- | --- | --- | --- |
| 17,890 | 37,465 | 77,023 | 83,779 | 162,023 | 21,050 | 340,377 |

With the option off, the IL stays as it was, and the JSON parser reaches the same edges as before. With it on, the parser's sessions take about 30% longer with `jit` and 40% longer with groups. `--engine verify` and `--engine verify-vector` agree with the interpreter on seven guests with the option on. Some branches do not count yet: the branch-likely instructions of MIPS, a MIPS branch whose delay slot needs a helper, `tbz` and `tbnz` on AArch64, `loop` and `jrcxz` on x86, and instructions that test a condition without a branch.

**What it reached.** Each guest now reports 26 of the 27 programs, and every saved input causes the same report again on replay. The one miss, `LeakTest`, needs a rule for leaks.

**What it cost.** The first version of the chain halved the speed of the JSON parser. Each step ran every solution of the input again, and the probes that look for progress run in the interpreter, which took about 200 cycles per instruction against 5 for translated code. In `StrncmpTest`, two comparisons also kept a chain alive by taking turns: one input satisfied `strncmp(S, "123", 8)`, the next one `strncmp(S, "01234567", 8)`. Now only the entry tries all of its solutions, a later step tries its probes, progress must beat the best count of the whole chain, and probes may use a 2,048th of a worker's instructions plus 100,000. Every guest still finds all 26 programs with half the allowance and half the share. The round on [tracing in translated code](#tracing-in-translated-code) later moved the probes out of the interpreter and gave them four times this budget.

The string hooks cost time as well. The JSON parser calls `strlen` about 259,000 times in 80,000 cases, and each check of the string took 222 cycles. The check now compares both buffers side by side, starts with small pieces, and finds the end of a heap block in one pass over the permissions, which brought it to 178 cycles, measured with a read of the time-stamp counter on either side.

Single sessions of the parser vary by up to 10% in speed, so the comparison pairs the builds: for each seed, both run on the same core, one after the other, in alternating order. On the JSON parser, 80,000 cases, the mean of seeds 1 to 8 against commit `8a9a26c`:

| Engine | Cases per second before | After | Edges before | After |
| --- | --- | --- | --- | --- |
| `jit` | 61,677 | 61,796 | 1,571 | 1,585 |
| `auto` | 59,717 | 60,278 | 1,571 | 1,585 |

Four such pairs ran at a time on separate cores. After the value profile joined the build, a second paired run with the option off gave 30,529 against 30,960 cases per second with `jit`, and 30,031 against 29,888 with `auto`. Another program kept the machine busy during that run, so only the ratios count.

### Left for later

- **Leak reports.** The heap layer knows every live block, so the end of a case could report blocks that no register and no word of memory points to. A leak does not cross a security boundary, so this belongs behind an option, off by default.
- **Grammars.** LibAFL offers Nautilus, which mutates derivation trees of a context-free grammar, and Gramatron, which walks an automaton built from one. Both need a grammar for each target and inputs that are trees or paths instead of bytes. The corpus, the trimming and the solver would all have to learn that form. A dictionary covers keywords today.
- **Value profile by default.** The trial of [step 6](#coverage-from-comparisons-and-registers) measured fewer edges on the JSON parser and Lua with such a signal, so `--value-profile` stays off. A default would need a way to keep its corpus entries from crowding out the others, for example a smaller share of the cases for them.

## Tracing in translated code

Until this round, `examine` in `src/fuzz.rs` traced each new corpus entry and each probe of the solver in the IL interpreter, at about 160 cycles per guest instruction against 4 for translated code. `Coverage::record` also looked up two tables with Rust's default hasher for every comparing operation. The round moves tracing into translated code of its own, makes recording cheaper, and spends part of the time saved on four times the probe budget. It started from commit `c98e258` on branch `vectorized`.

### Baseline

The JSON parser, built for rv64gc and fuzzed for 80,000 cases with seed 1 on one core, spent its time at `c98e258` as follows:

| Activity | Share of the session | Cycles per traced instruction |
| --- | --- | --- |
| Tracing in the interpreter | 3.79% | 161 |
| Solving comparisons | 2.31% | |

Recording took about 7% of the trace time, at 113 cycles per comparison. Over seeds 1 to 8, tracing and solving took 6.7% of a session on average. Because tracing takes so small a share, cases per second could rise by a few percent at most. The larger gain lies in more probes for the same time.

### Design

**Recording.** `record` first got a counter per site and the fast hasher of `src/hash.rs`, which brought it to 39 cycles per comparison. The round then replaced it with a log. The interpreter and translated code both append the address of the instruction and both operands to the same log of 65,536 entries, and `Coverage` reads it only when it must. `Coverage::held` counts the values that held in the entries it has not seen yet. `Coverage::comparisons` sorts the other entries into the list and empties the log. `Coverage` also sorts the log when it fills, and before translated code runs with more than 16,384 entries waiting. A probe needs only the values that held, so its traces never sort. The profile shows the counting as "tracing: recording comparisons" and the rest as "tracing: sorting comparisons".

**Translated code.** `Engine::for_trace` builds a second scalar engine with its own code cache, so tracing leaves the main engine's code alone. After each operation that `compares` accepts, the code appends its entry to the log, and register R11 holds the position. The code keeps comparing operations even when nothing uses their result. A string hook counts the values that held before it adds its own, because the table of such values has a limit and they must count in order. A trace returns to Rust after at most 8,192 instructions, and a block that logs more than four comparisons per instruction checks for room first. A block with more comparisons than the log can take stays in the interpreter. String hooks, vector helpers, edges and the value profile behave as in the interpreter.

**Block boundaries.** The IL builder folds a constant that an earlier instruction of the same block loaded, so `sub x, C` may become an addition of `-C`. If the interpreter started such a block in the middle, it would record other comparisons than the whole block does. Translated code therefore never lets the interpreter run a block again from its start. When it must leave in the middle, at a memory access that needs the slow path or behind a helper, it stores its live values in a buffer, and `Emulator::resume_as` finishes the same block from that instruction. If the instruction already logged comparisons, the exit takes them back first, because the interpreter repeats the instruction. To keep every live value in a register or in memory, trace code treats each instruction, load and store as a possible exit and merges no operations across instructions.

### Checks

`--engine verify-trace` traces each input twice, in translated code and in the interpreter. It stops at the first difference in comparisons, buffers, values that held, edges, exit, instruction count or final registers. Both runs must also match the old way of recording, which runs beside them. It passes on all 27 demo programs on all twelve guests, with each `--uninit` mode and the value profile on and off: 2,592 sessions of 200,000 cases. It also passes on the JSON parser in all eight of those modes.

A unit test feeds random comparisons and buffers to the log and to the old way of recording and requires the same comparisons, buffers and values that held, in order, also when the limits cut a run short. It runs once as the interpreter appends and once as translated code does, and it reads the values that held in the middle of a run. A second test checks that translated code always finds room in the log. Nine broken versions of the log, among them one that counted a value twice and one that left too little room, each failed one of these tests. A third test, `traces_record_alike_in_translated_code_and_the_interpreter`, runs a RISC-V loop full of comparisons in five rounds, among them a load that faults, a load of undefined bits and an atomic operation whose store fails. It fails if the log swaps the operands, if an exit forgets to take entries back, or if the interpreter starts the block over instead of resuming it.

### Speed

A session can trace either way, and both ways trace the same instructions with the same results, so the profile compares them directly. These are the medians of five rounds of JSON sessions on a quiet machine, in cycles per traced instruction. At the default probe budget, a session traces 2.06 million instructions. At the budget of `c98e258`, it traces 1.0 million:

| Part | Interpreter, default budget | Translated code, default budget | Interpreter, old budget | Translated code, old budget |
| --- | --- | --- | --- | --- |
| Running the guest code | 125.6 | 12.1 | 138.5 | 17.4 |
| Recording | 1.24 | 1.17 | 0.85 | 0.82 |
| Sorting comparisons | 3.0 | 3.2 | 5.9 | 5.7 |
| All of tracing | 129.9 | 16.4 | 145.2 | 24.0 |

At the default budget, translated code runs 10.4 times as many instructions per second as the interpreter. The goal of this round was ten times, but later measurements fell short of it, as the next paragraphs show. With recording and sorting, tracing as a whole runs 7.9 times as fast. At the old budget, the code runs 8.0 times as fast as the interpreter, and 9.3 times as fast as the interpreter of `c98e258`, which took 160.9 cycles per instruction.

The ratio depends on the machine. Later the same day, every build ran slower: the main engine of `c98e258` needed 4.7 cycles per instruction instead of 4.0, and its interpreter 202 instead of 160.9. I did not find the cause. Slower memory would fit, because translated code spends more of its time on cache misses than the interpreter does. Three sets of rounds at the default budget in that state gave 8.0, 7.9 and 8.0 times the interpreter's speed. The last set, seven rounds, alternated both budgets:

| Budget | Interpreter | Translated code | Code alone | All of tracing |
| --- | --- | --- | --- | --- |
| Default | 160.8 | 20.1 | 8.0 times as fast | 6.5 times |
| Old | 178.1 | 30.9 | 5.8 times as fast | 4.7 times |

The larger budget thus helps in both states, but only the first set of measurements reached ten times.

The budget changes the speed because the trace code runs rarely and finds cold caches. Most of the extra instructions belong to probes of inputs that the worker has just traced, so they find the code warm. At the old budget, a build that traced each entry a second time right after the first measured both runs: translated code took 15.5 cycles per instruction the first time and 6.3 the second, while the interpreter took 133 and 118. Warm, translated code runs 18.7 times as fast as the interpreter.

These attempts to warm the trace code or to cut its cost did not pay off:

- Huge pages for the trace code cache saved about 1.2 cycles per instruction. They need a mapping that is writable and executable at once, so the code cache does not use them.
- Prefetching the trace code before a trace made it slower. Prefetching the log changed nothing.
- Sorting the log once 512 or 2,048 entries wait, instead of 16,384, kept it in a smaller part of the cache but changed nothing beyond the noise.
- Tracing the probes of an entry before running its solutions saved 0.8 to 1.7 cycles but reached fewer edges, 1,552 against 1,611.
- On logs saved from a session, tables with 32-bit slots sorted an entry in 27 cycles from a cold cache against 31 for the current hash tables. Prefetching and a branch-free first pass made sorting slower.

Translating trace code now takes the largest part of tracing: 1.5% of the JSON session, about 1.7 times what running it takes. Two attempts to cut costs failed:

- Interpreting a block until it had run 8 to 64 times saved translation but cost as much in interpretation. Tracing took 2.6% of the session with 8 runs, the same as without, and 3.6% with 64.
- Skipping comparisons of two values that are each zero or one inside the code cut recording by 0.85 cycles per instruction but added 0.5 to the code.

### More probes

Probes now cost less than a sixth as much per instruction as before, so the round tried letting a worker spend more of its instructions on them. Each row below gives the mean over seeds 1 to 8 on the JSON parser, measured before the log replaced `record`. All rows but the first trace in translated code:

| Probe budget | Probes per session | Tracing and solving |
| --- | --- | --- |
| `c98e258`, in the interpreter: a 2,048th of the instructions plus 100,000 | 40 | 6.7% |
| A 2,048th plus 100,000 | 40 | 5.2% |
| A 512th plus 400,000 | 180 | 5.4% |
| A 256th plus 800,000 | 420 | 6.4% |
| A 512th plus 400,000, with 12 probes per step and 2 per pair | 200 | 5.8% |

The larger budget alone cost `SimpleCmpTest` 21 to 54 cases on every seed, because the extra probes found nothing there and still counted as cases. Shorter steps fixed that on riscv64 and helped the string tests. The table below gives the median cases to the first fault over seeds 1 to 5 on riscv64. I measured its last column at commit `7f73c91`:

| Program | `c98e258` | Now: a 512th plus 400,000 | Also 12 probes per step, 2 per pair |
| --- | --- | --- | --- |
| `AbsNegAndConstant64Test` | 9,859 | 9,859 | 9,859 |
| `FourIndependentBranchesTest` | 74 | 74 | 74 |
| `Memcmp64BytesTest` | 36 | 36 | 36 |
| `MemcmpTest` | 1,323 | 1,323 | 1,317 |
| `SimpleCmpTest` | 109,543 | 109,568 | 109,510 |
| `SingleMemcmpTest` | 36 | 36 | 36 |
| `StrcmpTest` | 1,105 | 1,105 | 1,100 |
| `StrncmpTest` | 3,347 | 3,347 | 2,999 |
| `SwapCmpTest` | 241,689 | 241,689 | 241,683 |
| `cmplog` | 104 | 104 | 104 |
| `redqueen` | 221 | 221 | 217 |

On all twelve guests, the shorter steps lowered 52 of these 132 medians and kept 79, but one rose: `StrncmpTest` on mips64el, from 1,297 to 1,362 cases. Over seeds 1 to 20, its median rose from 1,299 to 1,380. I tried about twenty other settings, with 12 to 24 probes per step, 2 to 8 per pair, budgets from a 2,048th to a 512th of the instructions, and two other ways to order or count the probes. Each one raised a median somewhere. Every setting with fewer than 24 probes per step raised `StrncmpTest` on mips64el. With 24 per step and fewer than 8 per pair, or with a larger budget, `SimpleCmpTest` rose on riscv64, by 4 to 99 cases. With the settings of `c98e258`, 24 probes per step, 8 per pair and a 2,048th of the instructions plus 100,000, all 132 medians match `c98e258`, but translated code runs only 8.0 times as fast as the interpreter, even on a quiet machine.

The goal of the round asked for both: ten times the interpreter's speed, and no median that rises. No setting met both. The default now keeps 24 probes per step and 8 per pair and raises only the budget, to a 512th of the instructions plus 400,000, which brings translated code to 10.4 times the interpreter's speed in a session on a quiet machine. `SimpleCmpTest` pays for it on four of the twelve guests: its median rose by 25 cases on riscv64, 10 on aarch64, 10 on x86_64 and 142 on mips64, and fell by 792 on mips64el. The other 127 medians stayed the same, `StrncmpTest` on mips64el included. The user chose the speed over those cases, before the later measurements showed a ratio of eight.

### Deferring the solver

The solver examines each new entry right away. I tried two ways to defer it: examine only entries that are still the cheapest way to some edge, or examine only after mutation has gone a number of cases without a new entry. The medians on riscv64, measured with 12 probes per step and 2 per pair:

| Program | Right away | Cheapest entries only | After 128 cases | After 1,000 cases |
| --- | --- | --- | --- | --- |
| `AbsNegAndConstant64Test` | 9,859 | 9,859 | 35,529 | 27,208 |
| `FourIndependentBranchesTest` | 74 | 74 | 419 | 1,698 |
| `Memcmp64BytesTest` | 36 | 36 | 164 | 1,476 |
| `MemcmpTest` | 1,317 | 1,398 | 2,045 | 8,778 |
| `SimpleCmpTest` | 109,510 | 109,510 | 3,199 | 5,409 |
| `SingleMemcmpTest` | 36 | 36 | 164 | 1,604 |
| `StrcmpTest` | 1,100 | not found | 1,567 | 4,259 |
| `StrncmpTest` | 2,999 | 2,999 | 3,457 | 8,673 |
| `SwapCmpTest` | 241,683 | 241,683 | 49,488 | 242,579 |
| `cmplog` | 104 | 104 | 232 | 1,513 |
| `redqueen` | 217 | 217 | 345 | 1,241 |

Both ways slow most programs, so the solver still runs right away. `StrcmpTest` found nothing in 1,000,000 cases when the solver examined only the cheapest entries. `SimpleCmpTest` stands out: with a wait of 1,000 cases, every seed found the crash within 4,900 to 7,200 cases, against 8,700 to 227,000 when the solver ran right away. The order in which entries reach the solver matters there, and the probe budget does not: an unlimited budget gave the same 109,510.

### Before and after

On the JSON parser with seed 1, pinned to one core, as medians of three pairs of sessions in the slower state that [Speed](#speed) describes:

| Activity | `c98e258` | Now |
| --- | --- | --- |
| Tracing in the interpreter | 4.13%, 202 cycles per instruction | 0.00% |
| Tracing in translated code | | 0.89%, 19.7 cycles per instruction |
| Translating trace code | | 1.5% |
| Recording and sorting | inside tracing | 0.23% |
| Solving comparisons | 2.29% | 3.00% |
| Instructions traced | 1.0 million | 2.06 million |

Tracing thus takes 2.6% of the session instead of 4.1%, while it covers twice the instructions. With solving, the share fell from 6.4% to 5.6%. Paired runs as in the [previous round](#fewer-misses-on-test-programs), on one core, seeds 1 to 8, 80,000 cases, against `c98e258`, on the quiet machine. The speeds are geometric means, the edges arithmetic ones:

| Engine | Cases per second before | After | Edges before | After |
| --- | --- | --- | --- | --- |
| `jit` | 86,307 | 86,352 | 1,586 | 1,595 |
| `auto` | 84,393 | 85,634 | 1,586 | 1,595 |

The probes change each session's path, so single seeds move in both directions. Seeds 1, 3, 7 and 8 lost 35 to 46 edges each, while the other four gained 1 to 92. Speed moved between -9% and +11% with `jit`, and between -7% and +10% with `auto`. The demo still reports 26 of the 27 programs on every guest, and every saved input causes the same report on replay. `--engine verify` and `--engine verify-vector` agree with the interpreter on the JSON parser.

On the demo programs, the sessions trace few instructions, so translating trace code can cost more than interpreting did. With 200,000 cases on riscv64, all of tracing took 0.28% instead of 1.46% for `StrncmpTest`, but 0.83% instead of 0.42% for `MemcmpTest` and 0.13% instead of 0.07% for `cmplog`.

### Left for later

- **Colorization.** Redqueen replaces the bytes of an input with random values that keep the path the same, then sees which operands change with them. That finds the bytes behind a comparison even when the program transforms them first, which copying operands cannot do.
- **Warmer trace code.** Trace code runs at 6.3 cycles per instruction with warm caches and at 12.1 in a session on a quiet machine, or 20.2 in the slower state. Denser code, or huge pages under a mapping that stays either writable or executable, could close part of that gap.
- **Cheaper trace translation.** Translation is now the largest cost of tracing, and a run-count threshold did not lower it.
- **Probes that do not delay other programs.** Each probe counts as a case, so the larger budget costs `SimpleCmpTest` 10 to 142 cases on four guests. A budget that grows only while probes keep finding progress could avoid that.
- **Order of examination.** The `SimpleCmpTest` results above suggest that examining entries in another order could pay off on some programs.

## Long cases

The JSON parser ran far ahead of the QEMU mode of AFL++, while on libtiff and libxml2 it led by a factor of 1.6 at best. This round looked for the cause. It started from commit `49b153b` on branch `trace-jit`.

**Outcome.** Most of the difference comes from the work itself. A case of the JSON parser takes 1,500 to 4,000 instructions, one of libxml2 26,000, and one of libtiff 66,000 or more. Everything that NightCrawler saves around a case, such as a new process or a system call, weighs less the longer the case runs. Waste caused the rest. Without it, the same sessions run 14% to 83% faster.

### Where the time went

The profiles come from x86-64 builds of libtiff and libxml2, with the scalar JIT:

| Cause | Evidence | Change |
| --- | --- | --- |
| Resets restored blocks that no longer changed | libtiff restored about 1,500 blocks after each case, and 250 of them had changed. That took 14% of its time | A block that stays the same in three resets leaves the list. The heap of a case goes back to zeros as a whole |
| Each `call` and `push` marked its own piece of the stack as unwritten | 13% of the time in libxml2 and 15% in libtiff | One mark covers the start of a function, and a short routine handles the 128 bytes below a `call` |
| Undefined bits in registers that nobody reads | 40% of the instructions in libxml2 ran with such bits in the upper halves of XMM registers, and every block looked them up in a table | Each block tests one flag, and only blocks that use vector registers test the flag for those |
| Vector code of glibc left translated code | `strlen` and `memcpy` read bytes that nobody wrote, so the interpreter repeated them at about 250 cycles per instruction. That took 13% of the time in libxml2 | NightCrawler serves [25 functions](../README.md#string-functions) itself |
| Heap calls | 8% in libxml2, at 420 cycles per call | A table by address replaces the hash map, and generated code calls the function without a detour through the engine |

Serving the string functions also removed false reports: a session on libxml2 with 40,000 cases reported 616 reads of undefined memory before, and 8 after.

One cost remains. Translated code for x86-64 guests takes about 33 bytes per guest instruction on the common path. libxml2 walks through so much of it that the processor waits for instructions, at 7 cycles for each against 3 in libtiff.

### Speed

Old and new sessions of one minute ran side by side, with three seeds for each program and `--engine auto`. The figures are medians in cases per second, and the gain is the median of the three pairs:

| Program | Before | After | Gain |
| --- | --- | --- | --- |
| JSON parser, x86-64 | 105,607 | 153,666 | 46% |
| libtiff, x86-64 | 5,420 | 9,939 | 83% |
| libxml2, x86-64 | 5,069 | 9,143 | 81% |
| JSON parser, RISC-V | 143,564 | 175,752 | 21% |
| libtiff, RISC-V | 6,897 | 10,849 | 56% |
| libxml2, RISC-V | 9,177 | 10,457 | 14% |

RISC-V gains less, because two of the causes above belong to x86-64: the undefined halves of XMM registers and the vector code of glibc.

### Against AFL++

AFL++ 5.04a ran on the same cores, with the same seeds, for one minute per session. On x86-64 it used its fastest setup, persistent mode with CMPLOG. Its QEMU has no persistent mode for RISC-V, so the fork server ran there. Both tools start each case at the same function. The lead compares medians in cases per second. `afl-showmap` counted the edges of both corpora with the same instrumentation:

| Program | AFL++ | Lead before | Lead after | Edges of AFL++ | Edges before | Edges after |
| --- | --- | --- | --- | --- | --- | --- |
| JSON parser, x86-64 | 15,717 | 6.7 | 9.8 | 323 | 322 | 322 |
| libtiff, x86-64 | 3,382 | 1.6 | 2.9 | 4,017 | 4,568 | 4,962 |
| libxml2, x86-64 | 4,865 | 1.04 | 1.9 | 9,463 | 10,696 | 12,525 |
| JSON parser, RISC-V | 1,055 | 136 | 167 | 285 | 337 | 337 |
| libtiff, RISC-V | 649 | 10.6 | 16.7 | 3,590 | 4,901 | 4,923 |
| libxml2, RISC-V | 582 | 15.8 | 18 | 8,479 | 12,130 | 12,541 |

NightCrawler checks every access to memory during these cases, and AFL++ in this setup does not.

### Groups

Vectors do not close this gap on AVX2, although they run four machines on one core. On libtiff, one step of a group costs 9 cycles, or 2.3 for each lane, against 3.3 for an instruction of the scalar JIT. Even lanes that never part would therefore gain a factor of 1.4 only. About half of the instructions run in lanes that travel alone, at 5.9 cycles each. The sum of both leaves groups behind single runs:

| Program | Scalar JIT | Vector groups | `auto` |
| --- | --- | --- | --- |
| JSON parser, x86-64 | 189,415 | 156,451 | 185,731 |
| libtiff, x86-64 | 13,045 | 8,313 | 12,234 |
| libxml2, x86-64 | 13,499 | 9,816 | 13,117 |
| JSON parser, RISC-V | 187,657 | 153,381 | 175,787 |
| libtiff, RISC-V | 15,667 | 10,120 | 14,541 |
| libxml2, RISC-V | 20,482 | 15,733 | 19,779 |

The figures count cases per second, with six sessions at a time. Every build ran at about half of these speeds when I measured the final one, and its groups reached 0.52 to 0.72 of the JIT. This round made the groups faster too, by up to 12% on libtiff, but the scalar JIT gained more. Groups keep their place on loops that treat every input alike, where they reach 2.5 times the speed of the JIT ([vector.md](vector.md#results)).

AVX-512 would change this calculation. It offers eight lanes, masks on every instruction, and twice the registers. The development machine lacks it, so nobody can test such code here.

### Snapshots from debuggers

This round also added [snapshots of other machines](snapshots.md): Linux programs and kernels, firmware, and Windows code. Their memory lies at scattered addresses, and three changes made it fast:

- **A table without tags.** All accesses of a kernel would fail the bounds check of the flat window. Generated code therefore looks each piece of 1 MiB up in a small table first. An entry that belongs to another address leads behind the end of the storage, where the usual bounds check stops the access. libtiff on RISC-V spends 3.5 cycles per instruction that way, against 2.7 in a flat window.
- **A fold of the address.** Kernels place their regions at round addresses, so the code, the stack and the heap all competed for the same entries, and slow accesses took 45% of the time. If the pieces of a snapshot clash, generated code now mixes higher bits of the address into the index with two more instructions.
- **One lookup for four lanes.** The tables of all lanes stay equal, so a group looks an address up once if its lanes agree on it.

The fold gave these speeds on the scalar JIT, in cases per second:

| Target | Before | After | Factor |
| --- | --- | --- | --- |
| `x509_cert_parse`, Linux on AArch64 | 7,348 | 20,917 | 2.8 |
| `x509_cert_parse`, Linux on RISC-V | 4,852 | 16,208 | 3.3 |
| Module with planted mistakes, Linux on x86-64 | 251,894 | 515,358 | 2.0 |

On these kernels, groups come closer to the JIT than on ordinary programs, with 0.79 to 0.90 of its speed.

Linux on MIPS lets programs run their stacks. Every store to the stack therefore counted as a change of the code, and NightCrawler translated the program again and again. User programs now follow the rule for firmware: only code from the snapshot runs, unless `target` says `writes-code`. A captured test program for `mipsel` went from about 570 to 9,226 cases per second.

Firmware gained from two more changes:

- **Devices in translated code.** Every access to a register of a device used to fall back to the interpreter, at 1,700 cycles each. That took 40% to 60% of a session. The slow path of translated code now answers such accesses itself. One kind of access still goes to the interpreter: a read of the input by an instruction that may have to run twice, because the second run would take further bytes.
- **Blocks for empty memory.** Zeros are harmless instructions on ARM and MIPS, so a corrupt jump into empty flash runs through all of it. Each of these runs started at another offset and needed about 2,000 new blocks. Long blocks now end at round addresses there, and all runs share them.

| Firmware | Before | After | Factor |
| --- | --- | --- | --- |
| Example board, Cortex-M3 | 41,792 | 223,522 | 5.3 |
| Test program in RAM, AArch64 | 149,970 | 292,835 | 2.0 |
| Test program in RAM, RISC-V | 149,236 | 277,073 | 1.9 |

### Left for later

- **Smaller code.** Stores that accept new and written memory on one path, and shorter encodings for the flags of x86, would shrink the common path.
- **A faster check of large snapshots.** `--engine verify` compares all memory of a machine after each stretch, which takes most of its time there.

## Gaps to AVX-512

[avx512.md](avx512.md) explains why gamozolabs' emulator for AVX-512 beats the vector engine of this project. This round closed the gaps that do not depend on the instruction set. It started from the state of the round before, on branch `long-cases`.

**Outcome.** Groups run 51% faster on parsers, on average over twelve pairs of program and architecture, and 2.8 times as fast on 15 pairs with uniform loops. Single runs gained 17% on the parsers. The ratio between groups and single runs rose from 0.66 to 0.85 on parsers and from 0.94 to 2.30 on loops. [vector.md](vector.md#results) holds the tables. The target of 1.5 stays out of reach on parsers.

### What changed

| Change | Reason | Gain |
| --- | --- | --- |
| **One pass for four calls** (`src/jit/serve.rs`) | `malloc`, `memcpy` and their relatives ran once per lane. SHA-256 made 64 overlapping copies per block that way | SHA-256 in groups 14 to 18 times as fast, parsers in groups 11% to 41% |
| **Chains** (`src/jit/chain.rs`) | Vector code ran single blocks, with checks at the top of each and all registers in memory | Loops 9% to 74%, parsers 2% to 8% |
| **Loads that may carry undefined bits** (`src/il/carried.rs`) | A `pop` of a register that the caller never set sent every lane to the interpreter or out of vector code | libtiff on x86-64: 46% in single runs, 26% in groups |
| **Pages that wait for their first access** (`src/mmu.rs`) | Large blocks received permissions for every byte, although programs touch a few pages | libtiff 7% to 54%, and over 60 times as many cases on a target with blocks of 8 MiB |
| **Heap memory behind the arena** (`src/mmu.rs`) | Blocks that did not fit into the arena went through the list of changed blocks | Part of the row above |
| **Cheaper lone lanes** (`src/jit/scalar.rs`) | The place of an address took five instructions, and slots of registers had long encodings | libtiff and libxml2 in groups 3% to 7% |
| **Resets that ask each lane** (`src/mmu.rs`) | A page that one lane never asked for counted as touched. libtiff on RISC-V wiped 121 KB per group instead of 23 KB | libtiff in groups 11% to 31%, together with the next row |
| **One signature for four lanes** (`src/coverage.rs`) | Shortening a new entry scanned all counters edge by edge, once per lane | |
| **Register coverage** (`src/differ.rs`) | Nothing compared the lanes | Three locks of `bench/stages.c` open that no other signal opens |

### What did not pay off

- **Eight lanes of 32 bits.** A model with recorded paths predicts 14% less speed without masks. With masks, short sessions would gain 12%, and sessions that mostly mutate would lose 10%.
- **Masks from three lanes on.** They would gain 4% at first, lose 3% later, and carry one parser across the line, by 1%.
- **Chains for every hot path.** They covered most steps of the parsers and gained nothing. Only closed loops pay for their translation.
- **Shared access checks inside a block.** Compilers leave too few checks that could share one.
- **Equal heap addresses in all lanes.** They would save 2% at most in libxml2, and nothing elsewhere.
- **One event for each register and place.** This form of register coverage opened nothing that edges miss.

### Left for later

- **The x87 unit.** Its instructions run in helpers. Floating point on i386 therefore reaches 51 cases per second on `bench/groups/floats.c`, against 6,600 on 32-bit ARM. libtiff on i386 spends 23% of its time there.
- **Register checks that retire.** The checks of `--register-coverage` take up to 21% of the speed, because they look for new values and never finish. A check without news for a long time could leave the code, at the risk of missing a later value. Nobody has measured the gain or the loss. The change would not return all of the edges that the option costs, because its queue also takes cases from the rest of the session.
- **Work of one lane in a group.** If a single lane frees a large block, that costs four to six times as much as in a single run.
- **The solver's share.** In sessions of a minute, libtiff for x86-64 found 24% more edges without the solver, and libxml2 15% more. Each of five seeds agreed. A better rule for its share could keep both strengths.
- **An AVX-512 back end.** It needs a machine that runs one.

## Measurements

All numbers come from one thread of a Ryzen 7 5800X, which supports AVX2 but not AVX-512.

**Two kinds of cases.** Every speed of the JSON parser and of the loops in this document comes from cases that cover the whole program, from its first read to its exit. `bench/engines.sh` now starts each case at the function under test and ends it when that function returns, so its figures do not compare with those below. The JSON parser runs 2.6 times as many cases per second that way, at about the same number of instructions per second. `bench/groups/crc.c` also changed: its loop now lies in a function of its own, for which the compiler generates 11% fewer instructions.

| Measurement | `f038d0e` | Step 1 | Step 2 | rv64gc baseline | Baseline again | Step 3 | After the profile | Target |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| JSON parser, cases per second | 19,000 | 18,960 | 43,270 | 46,700 | 31,250 | 34,190 | 73,810 | 37,500 |
| JSON parser, share of translated code | 44% | 43% | 45% | 56% | | 61% | 47% | 75% |
| `bench/bench.c`, instructions per second | 1.8 billion | 1.8 billion | 1.8 billion | 1.8 billion | 1.6 billion | 1.8 billion | 2.0 billion | 3.5 billion |
| Lua script, seconds | 0.12 | 0.16 | 0.16 | 0.155 | 0.115 | 0.103 | 0.08 | |
| Lua script, share of translation | | 59% | 58% | 60% | 65% | 55% | 60% | |
| Translated code per guest instruction | 51 bytes | 50 bytes | 59 bytes | 64 bytes | | 65 bytes | 66 bytes | |

The rv64gc baseline uses the build that ends step 2, with programs and libraries from `tests/rv64gc_sysroot.sh`. The steps from here on compare against it.

"Baseline again" repeats that build on the day of step 3, in alternation with the new one. Other programs ran at the same time, and the same build handled a third fewer cases than before. The baseline's Lua and `bench/bench.c` runs also carried about 10 milliseconds for reading a C library full of debug information, which `tests/rv64gc_sysroot.sh` now strips. The columns from there on give the best of several runs for Lua, as user time, and for `bench/bench.c`.

"After the profile" shows the build that ends the [profile of the whole system](#profile-of-the-whole-system), on a quiet machine. The build before it ran `bench/bench.c` at 2.1 billion instructions per second and the Lua script in 0.08 seconds on the same day, so the work after step 6 did not cause the gain over step 3 in those two rows. The share of translated code fell because the guest no longer resolves library functions in each case.

The Lua script is `t.lua` from the test programs, run with `--uninit off` on Lua 5.4.7 for RISC-V. A build of `f038d0e` takes 0.16 seconds for it as well, so the 0.12 seconds of the plan came from another setup.

The JSON figures from step 2 on are medians of runs pinned to one core, and comparisons between two builds alternate their runs. The seven runs behind the 43,270 of step 2 ranged from 39,360 to 45,060. Later, on a quieter machine, ten runs of the same build ranged from 49,130 to 50,890, with a median of 50,300, so the machine's state moves these figures by more than some of the changes they compare. `e5167c4`, the commit after step 1, reaches 19,756 cases per second this way. Seed 1 now builds a corpus of 296 entries and 1,341 edges instead of 308 and 1,366. Branch edges get their counters in the order in which code first runs, so a change to that order also changes the corpus. Over seeds 2 to 6, the old hash and the numbering both averaged 1,307 edges.

`bench/bench.c` counts all guest instructions over the wall time of the run, translation included. The code per guest instruction grew with the code for undefined bits: with `--uninit off`, `bench/bench.c` stays at 49.9 bytes, as before.

The same build of `f038d0e` fuzzes the JSON parser at 20,950 cases per second. Since commit `1ca608c`, the session covers 1,366 edges instead of 1,332 and runs longer inputs. It does more work per case, while its speed rose from 143 to 150 million instructions per second. With `--profile on`, the clock itself costs between 0.2% and 7% of the time, and the report says how much.

These commands produce the figures of the rv64gc baseline:

```sh
tests/rv64gc_sysroot.sh
TC=target/toolchains/riscv64-rv64gc
$TC/gcc/bin/riscv64-linux-gnu-gcc -O2 bench/json.c -o /tmp/json
nightcrawler fuzz --engine jit --cores 0 --seed 1 --cases 40000 --corpus bench/json --sysroot $TC/sysroot --profile on /tmp/json
$TC/gcc/bin/riscv64-linux-gnu-gcc -O2 bench/bench.c -o /tmp/bench
nightcrawler run --sysroot $TC/sysroot --profile on /tmp/bench
```

Earlier columns used Ubuntu's `riscv64-linux-gnu-gcc` and its libraries in `/usr/riscv64-linux-gnu`, with `-march=rv64gc` for `bench/bench.c` only.

## Appendix: Original directive

The user's plan, word for word, except that `counters.diff` stood there with its full local path. The repository does not hold that file. The plan holds the requirements, and the sections above form the working plan.

```text
Finish and commit the guest architecture you are working on (ARM32). Then follow this order.

Reason: at f038d0e, fuzzing bench/json.c (RISC-V, -O2, --engine jit --jobs 1 --seed 1 --cases 40000 --corpus bench/json) spends only 44% of its time in translated code. The rest: interpreter after undefined bits 13%, system and heap calls 9%, helpers 8%, reset 6%, slow memory paths 5%, translation and tracing 3%, other 12%. Doubling the speed of translated code gains only 1.29x overall.

1. CYCLE ACCOUNTING
   - Count cycles for: translated code, helpers, slow memory paths, interpreter fallback (by reason), system calls, heap calls, reset, lifting, optimizing, register allocation, emission, mutation and corpus work.
   - Print an "unaccounted" share. Make the counters optional and cheap.
   - Starting point, against f038d0e (apply with -p1; it counts TSC cycles even where a name ends in _ns):
     counters.diff

2. CHEAPER EXITS (before any vector work)
   - Undefined bits: 2% of the instructions cost 13% of the time. Keep such blocks in translated code where possible.
   - Helpers: 78% of the calls in a 300-case sample run RISC-V vector instructions and 9% run orc.b, because Ubuntu's libc uses both. Translate the forms that glibc's string functions use. Check the other guests for the same pattern.
   - Handle malloc, free and frequent system calls without a full exit.
   - Move slow paths out of line. Translated code now takes 51 bytes per guest instruction.
   - Find out why JSON's translated code runs at 270 million instructions/s while loops reach 1.9 billion/s.
   Done when: JSON reaches 37,500 cases/s on one thread (19,000 at f038d0e) and at least 75% of the time goes to translated code.

3. GRAPH IL AS A SECOND TIER
   - Keep today's blocks for cold code. Build a graph once a block is hot. A 0.12 s Lua script spends 77 ms translating, so report translation time.
   - Graphs hold branches, joins and loops. Blocks need not match a guest address, so repeat prefixes and instrumentation can use internal loops.
   - A call ends the graph and its return site is an entry. Inline only small callees, under a fixed limit.
   - Keep guest registers in host registers across blocks and loop back edges. Start with dominator-based propagation, then add block parameters at loop heads.
   - Build spilling into the first version: spill the value whose next use is farthest away. Test values that live across a back edge.
   - Give every exit a list of guest registers to write back. Test faults, system calls and helpers in the middle of a graph for stale registers.
   - Keep optimizer passes small and repeat them until nothing changes. Use dense tables indexed by number, no hash maps. Validate graphs in debug builds only.
   - Compare optimized and unoptimized graphs at every exit.
   Done when: all tests and --engine verify pass, and bench/bench.c moves from 1.8 toward 3.5 billion instructions/s without slowing the Lua script.

4. VECTOR ENGINE
   - One engine for 1 to N active lanes: 4x64-bit, and 8x32-bit for 32-bit guests from the start.
   - Run the waiting lanes with the lowest stack pointer, then the lowest address. Lanes with the same target join again.
   - Save an idle lane's registers once and let plain code overwrite them. Mask only stores, memory checks and branches. Idle lanes must not set floating-point flags.
   - Keep a lone lane in vector code. Add a switch to scalar code only if it gains at least 10%.
   - Group identical helper, heap and system calls. Equal allocations must return equal addresses in all lanes.
   - Fill one group with small mutations of one input. Use different inputs in different groups.
   - Tests: the same input in every lane must never diverge, different inputs must match separate scalar runs, and a stress mode forces divergence.
   Done when: JSON and Lua run at least 1.5x as many cases/s as the scalar JIT. Simulation predicts 1.7 to 2.1x on translated code with four lanes.

5. MEMORY
   - Keep flat memory as the fast path. Use a page table only behind a failed bounds check. Do not add a software TLB: flat access measured 18.6, an always-hitting TLB 12.7 and a five-level walk 9.4 billion instructions/s.
   - For 32-bit guests, reserve 4 GiB per lane and drop the bounds check.
   - Check permissions once when a dominating check already covers the access.

6. LATER, each behind a measurement
   - Comparison coverage by matching bytes, and register differences between lanes.
   - Treating snapshot memory as constant until a write. Estimate the gain from recorded runs before building it.

Update docs/vector.md, docs/il.md and docs/roadmap.md to match. Correct the gain for agreeing lanes from 3.8x to 2.7x, and the program estimates from 3.6/2.4/2.2 to 2.6/2.1/1.9. Report measured numbers after each step, including those that miss their target. Commit after each step.
```
