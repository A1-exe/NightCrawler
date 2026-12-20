# Roadmap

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

**Outcome.** The parser now handles 43,270 cases per second, which meets the first condition. Translated code takes 45% of the time, so the step misses the second one by a wide margin. These changes produced the gain, roughly in the order of their effect:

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

The other guests show a different pattern. Their string functions need no helpers, which take under 0.05% of the Lua script's time on each of them. Undefined bits cost them instead. While any register holds such bits, every block entry asks the engine whether the block reads them. With `--uninit word`, those questions take 27.6% of the Lua script's time on AArch64, 17.4% on 32-bit ARM and 15.5% on i386. A block could compare its own register mask with the mask of undefined registers inline and clear the registers it writes. This step leaves that open.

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

## 4. Vector engine

One engine runs 1 to N lanes: four of 64 bits, or eight of 32 bits for guests of that size. [vector.md](vector.md) holds the design.

Done when the JSON parser and Lua run at least 1.5 times as many cases per second as on the scalar JIT. The simulation predicts a factor of 1.7 to 2.1 on translated code with four lanes.

## 5. Memory

- Flat memory stays the fast path, and a page table only serves addresses behind a failed bounds check. A software TLB costs too much: flat accesses ran at 18.6 billion instructions per second, a TLB that always hits at 12.7, and a walk of five levels at 9.4.
- Guests of 32 bits get 4 GiB of reserved addresses per lane, which removes the bounds check.
- One permission check serves every access that it dominates.

## 6. Later

Each of these waits for a measurement:

- Coverage from comparisons that match byte by byte, and from registers that differ between lanes.
- Snapshot memory as a constant until somebody writes it. Recorded runs must first show the gain.

## Measurements

All numbers come from one thread of a Ryzen 7 5800X, which supports AVX2 but not AVX-512.

| Measurement | `f038d0e` | Step 1 | Step 2 | Target |
| --- | --- | --- | --- | --- |
| JSON parser, cases per second | 19,000 | 18,960 | 43,270 | 37,500 |
| JSON parser, share of translated code | 44% | 43% | 45% | 75% |
| `bench/bench.c`, instructions per second | 1.8 billion | 1.8 billion | 1.8 billion | 3.5 billion |
| Lua script, seconds | 0.12 | 0.16 | 0.16 | |
| Lua script, share of translation | | 59% | 58% | |
| Translated code per guest instruction | 51 bytes | 50 bytes | 59 bytes | |

The Lua script is `t.lua` from the test programs, run with `--uninit off` on Lua 5.4.7 for RISC-V. A build of `f038d0e` takes 0.16 seconds for it as well, so the 0.12 seconds of the plan came from another setup.

The JSON figures from step 2 on are medians of seven runs pinned to one core. The seven single runs of the final build ranged from 39,360 to 45,060, so comparisons between two builds alternate their runs. `e5167c4`, the commit after step 1, reaches 19,756 cases per second this way. Seed 1 now builds a corpus of 296 entries and 1,341 edges instead of 308 and 1,366. Branch edges get their counters in the order in which code first runs, so a change to that order also changes the corpus. Over seeds 2 to 6, the old hash and the numbering both averaged 1,307 edges.

`bench/bench.c` counts all guest instructions over the wall time of the run, translation included. The code per guest instruction grew with the code for undefined bits: with `--uninit off`, `bench/bench.c` stays at 49.9 bytes, as before.

The same build of `f038d0e` fuzzes the JSON parser at 20,950 cases per second. Since commit `1ca608c`, the session covers 1,366 edges instead of 1,332 and runs longer inputs. It does more work per case, while its speed rose from 143 to 150 million instructions per second. With `--profile on`, the clock itself costs between 0.2% and 7% of the time, and the report says how much.

These commands produce them:

```sh
riscv64-linux-gnu-gcc -O2 bench/json.c -o /tmp/json
nightcrawler fuzz --engine jit --jobs 1 --seed 1 --cases 40000 --corpus bench/json --profile on /tmp/json
riscv64-linux-gnu-gcc -O2 -march=rv64gc bench/bench.c -o /tmp/bench
nightcrawler run --profile on /tmp/bench
```
