# Building targets for speed

If you have the source of a target, the way you build it changes the speed of a session more than any option of NightCrawler. The four rules below start with the largest effect. All of them keep the program's logic, and therefore its bugs.

All figures count cases per second on one core of a Ryzen 7 5800X. Unless a table says otherwise, each case starts at the function under test and ends when it returns, as [rule 2](#2-start-each-case-at-the-function-that-matters) recommends.

## 1. Leave out vector extensions

NightCrawler translates scalar instructions into machine code. Most instructions of the RISC-V vector extension run in Rust functions instead, one call at a time. The hash function below runs 13 times slower because of that, and groups lose even more.

Recent versions of Ubuntu compile for the RVA23 profile, which includes that extension. The compiler then uses it wherever a loop allows, even at `-O2`. One flag prevents this:

```sh
riscv64-linux-gnu-gcc -O2 -march=rv64gc -o program program.c
```

| `bench/groups/sha256.c`, 64 bytes of input | JIT | Groups |
| --- | --- | --- |
| Ubuntu's default | 990 | 1,040 |
| `-march=rv64gc`, Ubuntu's C library | 12,770 | 33,570 |
| Compiler and C library for rv64gc | 13,280 | 32,140 |

**The C library counts as well.** The flag affects your own code only, and `strlen` or `memcpy` come from the library. `tests/rv64gc_sysroot.sh` builds GCC and glibc for plain rv64gc:

```sh
tests/rv64gc_sysroot.sh
TC=target/toolchains/riscv64-rv64gc
$TC/gcc/bin/riscv64-linux-gnu-gcc -O2 -o program program.c
nightcrawler fuzz --sysroot $TC/sysroot ./program
```

The JSON parser `bench/json.c` reaches 233,000 cases per second this way, and 160,100 with Ubuntu's compiler and library.

Other architectures need less care. NightCrawler does not support AVX on x86-64 or NEON on 32-bit ARM, so a program that contains them stops with an illegal instruction. The default flags of the usual compilers avoid AVX, but `-march=native` does not.

## 2. Start each case at the function that matters

By default, a case covers everything from the first `read` to the end of the process: the buffers of the C library, the output, and the exit. A snapshot at the function under test skips all of it. [harness.md](harness.md) explains the options, and the target needs no change:

| JSON parser | Options | JIT | Instructions per case |
| --- | --- | --- | --- |
| Whole program | none | 88,700 | 6,110 |
| The function `parse_value` alone | `--snapshot parse_value --input 'pointer=[at],end=[end]'` | 233,000 | 2,590 |

Each row shows the median of seeds 2 to 6. The edges drop from about 1,640 to 830, since the count no longer includes the library's code for input and output. The session spends its time on the parser instead.

Compare two sessions only if their cases start and end at the same places. A later start multiplies the cases per second here, yet the emulator runs about as many instructions per second as before. The gain depends on the length of a case as well: `objdump` with 350,000 instructions per case shows none.

## 3. Avoid formatted output and number conversion

`printf`, `scanf` and `strtod` run a lot of code in the C library. Rule 2 keeps the output of the JSON parser out of its cases, but `strtod` still makes up more than half of their instructions: a version that converts numbers with a short integer loop needs 840 instructions per case instead of 2,590. It reaches 367,000 cases per second, and the original 213,000 in the same measurement. If the bugs that you look for do not lie in such calls, remove them from the build for fuzzing, for instance with a macro.

Such a change also removes code from the test. Replay every crash on the original build, so that you do not report a bug of the changed version.

## 4. Keep the allocator

Do not replace `malloc` with an allocator of your own, such as one that hands out pieces of a large array. NightCrawler recognizes `malloc` and its relatives by name and surrounds every block with unusable memory. A custom allocator hides overflows between its blocks. For the same reason, do not strip a static binary: without its symbols, NightCrawler cannot find these functions.

## What suits groups

`--engine auto`, the default, measures single runs against groups of four inputs and uses whatever runs faster. You need not decide. It still helps to know what groups like, because the difference reaches a factor of 2.8 on RISC-V, and [more than 4](vector.md#results) on 32-bit targets:

| Program | JIT | Groups | Ratio |
| --- | --- | --- | --- |
| CRC-32, bit by bit | 5,878 | 16,604 | 2.82 |
| Integer arithmetic | 8,790 | 21,663 | 2.46 |
| SHA-256 | 10,823 | 25,597 | 2.37 |
| Floating point | 7,960 | 17,582 | 2.21 |
| CRC-32 with a table | 27,395 | 26,170 | 0.96 |
| JSON parser | 180,031 | 172,073 | 0.96 |

- **Loops of arithmetic over the whole input** gain most. All inputs take the same path through hashes, checksums, ciphers and filters, so the four lanes never part.
- **Parsers gain nothing, or little.** Each input takes its own way, and lanes that separate run one after the other. In short sessions, groups reach 0.72 to 1.15 times the speed of single runs on `bench/json.c`, libtiff and libxml2. Longer sessions suit them better: with 120,000 cases, they draw level on libxml2 for x86-64.
- **Tables cost most of the gain.** The lanes read from different addresses, and AVX2 has no fast way to do that.

Do not rewrite a program only to please the groups. The version of CRC-32 without a table gains more from them, and still runs at less than two thirds of the speed of the version with one.

`bench/engines.sh` prints such a table for your machine. It takes about a minute and needs the toolchain from the first section. Its sessions last about a second, so `auto` mostly shows the speed of the JIT there: it starts to compare the engines after about a second of work.
