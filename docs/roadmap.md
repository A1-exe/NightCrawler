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

| Measurement | `f038d0e` | Step 1 | Target |
| --- | --- | --- | --- |
| JSON parser, cases per second | 19,000 | 18,960 | 37,500 |
| JSON parser, share of translated code | 44% | 43% | 75% |
| `bench/bench.c`, instructions per second | 1.8 billion | 1.8 billion | 3.5 billion |
| Lua script, seconds | 0.12 | 0.16 | |
| Lua script, share of translation | | 59% | |
| Translated code per guest instruction | 51 bytes | 50 bytes | |

The Lua script is `t.lua` from the test programs, run with `--uninit off` on Lua 5.4.7 for RISC-V. A build of `f038d0e` takes 0.16 seconds for it as well, so the 0.12 seconds of the plan came from another setup.

The same build of `f038d0e` fuzzes the JSON parser at 20,950 cases per second. Since commit `1ca608c`, the session covers 1,366 edges instead of 1,332 and runs longer inputs. It does more work per case, while its speed rose from 143 to 150 million instructions per second. With `--profile on`, the clock itself costs between 0.2% and 7% of the time, and the report says how much.

These commands produce them:

```sh
riscv64-linux-gnu-gcc -O2 bench/json.c -o /tmp/json
nightcrawler fuzz --engine jit --jobs 1 --seed 1 --cases 40000 --corpus bench/json --profile on /tmp/json
riscv64-linux-gnu-gcc -O2 -march=rv64gc bench/bench.c -o /tmp/bench
nightcrawler run --profile on /tmp/bench
```
