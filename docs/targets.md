# Building targets for speed

If you have the source of a target, the way you build it changes the speed of a session more than any option of NightCrawler. The four rules below start with the largest effect. All of them keep the program's logic, and therefore its bugs.

All figures count cases per second on one core of a Ryzen 7 5800X.

## 1. Leave out vector extensions

NightCrawler translates scalar instructions into machine code. Most instructions of the RISC-V vector extension run in Rust functions instead, one call at a time. The hash function below runs seven times slower because of that, and groups suffer as much as single runs.

Recent versions of Ubuntu compile for the RVA23 profile, which includes that extension. The compiler then uses it wherever a loop allows, even at `-O2`. One flag prevents this:

```sh
riscv64-linux-gnu-gcc -O2 -march=rv64gc -o program program.c
```

| `bench/groups/sha256.c`, 64 bytes of input | JIT | Groups |
| --- | --- | --- |
| Ubuntu's default | 1,010 | 1,030 |
| `-march=rv64gc`, Ubuntu's C library | 7,150 | 17,550 |
| Compiler and C library for rv64gc | 7,900 | 19,150 |

**The C library counts as well.** The flag affects your own code only, and `strlen` or `memcpy` come from the library. `tests/rv64gc_sysroot.sh` builds GCC and glibc for plain rv64gc:

```sh
tests/rv64gc_sysroot.sh
TC=target/toolchains/riscv64-rv64gc
$TC/gcc/bin/riscv64-linux-gnu-gcc -O2 -o program program.c
nightcrawler fuzz --sysroot $TC/sysroot ./program
```

The JSON parser `bench/json.c` reaches 92,600 cases per second this way, and 60,500 with Ubuntu's compiler and library.

Other architectures need less care. NightCrawler does not support AVX on x86-64 or NEON on 32-bit ARM, so a program that contains them stops with an illegal instruction. The default flags of the usual compilers avoid AVX, but `-march=native` does not.

## 2. Start each case at the function that matters

By default, a case covers everything from the first `read` to the end of the process: the buffers of the C library, the output, and the exit. A snapshot at the function under test skips all of it. [harness.md](harness.md) explains the options, and the target needs no change:

| JSON parser | Options | JIT |
| --- | --- | --- |
| Whole program | none | 92,600 |
| The function `parse_value` alone | `--snapshot parse_value --input 'pointer=[at],end=[end]'` | 183,600 |

The edges drop from about 1,610 to 760, since the count no longer includes the library's code for input and output. The session spends its time on the parser instead.

## 3. Avoid formatted output and number conversion

`printf`, `scanf` and `strtod` run a lot of code in the C library. In the JSON parser, they make up more than half of all guest instructions: a version that converts numbers with a short integer loop and prints nothing needs 3,000 instructions per case instead of 7,000. It reaches 183,600 cases per second, and the original 80,000 in the same measurement. If the bugs that you look for do not lie in such calls, remove them from the build for fuzzing, for instance with a macro.

Such a change also removes code from the test. Replay every crash on the original build, so that you do not report a bug of the changed version.

## 4. Keep the allocator

Do not replace `malloc` with an allocator of your own, such as one that hands out pieces of a large array. NightCrawler recognizes `malloc` and its relatives by name and surrounds every block with unusable memory. A custom allocator hides overflows between its blocks. For the same reason, do not strip a static binary: without its symbols, NightCrawler cannot find these functions.

## What suits groups

`--engine auto`, the default, measures single runs against groups of four inputs and uses whatever runs faster. You need not decide. It still helps to know what groups like, because the difference reaches a factor of 2.7:

| Program | JIT | Groups | Ratio |
| --- | --- | --- | --- |
| SHA-256 | 7,980 | 21,390 | 2.68 |
| Integer arithmetic | 10,110 | 23,330 | 2.31 |
| Floating point | 9,300 | 15,340 | 1.65 |
| CRC-32, bit by bit | 6,150 | 8,770 | 1.43 |
| CRC-32 with a table | 21,420 | 21,470 | 1.00 |

- **Loops of arithmetic over the whole input** gain most. All inputs take the same path through hashes, checksums, ciphers and filters, so the four lanes never part.
- **Parsers gain little.** Each input takes its own way, and lanes that separate run one after the other. On `bench/json.c`, groups reach 0.85 to 1.02 times the speed of single runs, and on the Lua interpreter 0.87 to 1.12 times. Longer sessions suit them better.
- **Tables gain nothing.** The lanes read from different addresses, and AVX2 has no fast way to do that.

Do not rewrite a program only to please the groups. The version of CRC-32 without a table gains more from them, and still runs at less than half the speed of the version with one.

`bench/engines.sh` prints such a table for your machine. It takes about a minute and needs the toolchain from the first section. Its sessions last about a second, so `auto` mostly shows the speed of the JIT there: it starts to compare the engines after about a second of work.
