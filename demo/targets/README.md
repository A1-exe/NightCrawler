# Demo: published test programs

Fuzzer authors test their tools on small programs that each hide one difficulty: a string to guess, a checksum, a use after free. This folder holds 27 such programs from three public sources, without changes. [`demo/targets.sh`](../targets.sh) fuzzes each of them for a million cases, replays every input that it saves, and prints a table. On RISC-V, all of that takes about 45 seconds.

![The table of demo/targets.sh on RISC-V](../screenshots/targets.png)

## Run it

```sh
demo/targets.sh                      # all programs, on RISC-V
demo/targets.sh x86_64               # all programs, on another architecture
demo/targets.sh riscv64 qasan SimpleTest
```

The compilers come from [`tests/toolchains.sh`](../../tests/toolchains.sh). RISC-V uses `tests/toolchains.sh riscv64-lp64d`, whose C library runs faster in NightCrawler than Ubuntu's. The inputs land in `demo/output/targets/<architecture>/<program>/faults`. `CASES` changes the number of cases, and `CORE` the core of the session.

Every program defines `LLVMFuzzerTestOneInput(data, size)`, so one harness fits all of them: each case starts at that function with a heap block of exactly the input's size (see [harness.md](../../docs/harness.md)). The script builds without optimization, so that the compiler keeps every check. It builds `SignedIntOverflowTest` with the trap mode of UndefinedBehaviorSanitizer (`-fsanitize=signed-integer-overflow -fsanitize-undefined-trap-on-error`), because a signed overflow looks like any other addition in machine code. libFuzzer runs this test with UBSan as well. Many tests announce success with `exit`, and the script renames that call to `abort` in the object file, so that it counts as a crash. LLVM's [`StandaloneFuzzTargetMain.c`](llvm/StandaloneFuzzTargetMain.c) provides `main`.

## The programs

**Comparisons** that random input almost never satisfies:

| Program | The fuzzer must find |
| --- | --- |
| [`fuzz_me`](google/fuzz_me.cc) | `FUZZ`, compared one letter after the other. The test reads a fourth byte of a three-byte input, which NightCrawler reports |
| [`SimpleTest`](llvm/SimpleTest.cpp) | `Hi!` |
| [`SimpleCmpTest`](llvm/SimpleCmpTest.cpp) | Several numbers in narrow ranges |
| [`StrcmpTest`](llvm/StrcmpTest.cpp), [`StrncmpTest`](llvm/StrncmpTest.cpp) | Strings behind `strcmp` and `strncmp` |
| [`SingleMemcmpTest`](llvm/SingleMemcmpTest.cpp), [`Memcmp64BytesTest`](llvm/Memcmp64BytesTest.cpp), [`MemcmpTest`](llvm/MemcmpTest.cpp) | Strings behind `memcmp`, up to 64 bytes long, and five of them in a row |
| [`SwitchTest`](llvm/SwitchTest.cpp) | Values of `switch` statements |
| [`SimpleHashTest`](llvm/SimpleHashTest.cpp) | A checksum over the rest of the input |
| [`RepeatedBytesTest`](llvm/RepeatedBytesTest.cpp) | A long run of the same byte |
| [`AbsNegAndConstant64Test`](llvm/AbsNegAndConstant64Test.cpp) | A 64-bit number whose absolute value is negative |
| [`SwapCmpTest`](llvm/SwapCmpTest.cpp), [`redqueen`](libafl/redqueen.c) | Constants of 16, 32 and 64 bits, some in reversed byte order |
| [`FourIndependentBranchesTest`](llvm/FourIndependentBranchesTest.cpp) | `FUZZ` again, but four separate checks only count together |
| [`fuzzbench`](libafl/fuzzbench.c), [`cmplog`](libafl/cmplog.c) | Magic numbers and `memcmp`, mixed |

**Bugs** of different kinds:

| Program | Bug |
| --- | --- |
| [`qasan`](libafl/qasan.c) | One byte picks a heap error: `U` writes before a block, `O` behind it, `M` lets `memset` run past it, `A` writes after `free`, and `D` frees twice |
| [`NullDerefTest`](llvm/NullDerefTest.cpp) | A write through a null pointer |
| [`TwoDifferentBugsTest`](llvm/TwoDifferentBugsTest.cpp) | Two writes through bad pointers, behind different inputs |
| [`StackOverflowTest`](llvm/StackOverflowTest.cpp) | Recursion without end |
| [`OutOfMemoryTest`](llvm/OutOfMemoryTest.cpp) | An allocation that cannot succeed |
| [`TimeoutTest`](llvm/TimeoutTest.cpp) | A loop without end |
| [`UninitializedStrlen`](llvm/UninitializedStrlen.cpp) | `strlen` on memory that nobody wrote |
| [`DivTest`](llvm/DivTest.cpp) | A division by zero |
| [`LeakTest`](llvm/LeakTest.cpp) | Memory that the program never frees |
| [`SignedIntOverflowTest`](llvm/SignedIntOverflowTest.cpp) | An overflow of a signed integer |

## Results

NightCrawler reports a find for 26 of the 27 programs on each of the twelve architectures:

| | riscv64 | riscv32 | aarch64 | arm | x86_64 | i386 | mips | mipsel | mips64 | mips64el | mipsn32 | mipsn32el |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Found | 26 | 26 | 26 | 26 | 26 | 26 | 26 | 26 | 26 | 26 | 26 | 26 |
| Programs | 27 | 27 | 27 | 27 | 27 | 27 | 27 | 27 | 27 | 27 | 27 | 27 |

Every input that a session saves causes the same report again when `nightcrawler run` replays it. "Found" also counts `TimeoutTest`, whose cases end at the instruction limit. The script replays such an input with `--max-instrs 100000000` and accepts a timeout at any address, because the limit can fall anywhere in the loop.

The reports differ between guests where the machine code differs:

- `SignedIntOverflowTest` stops at the trap that the compiler inserted: `Breakpoint` on nine guests, and `IllegalInstruction` on x86-64, i386 and 32-bit ARM, whose compilers use an undefined instruction for it.
- `DivTest` reports `DivideError` on eleven guests. RISC-V, AArch64 and MIPS processors return a value for a division by zero, and NightCrawler stops there anyway, unless `--divide-by-zero value` says otherwise. On 32-bit ARM, the program divides with the routine `__aeabi_idiv`, which raises `SIGFPE` before any division happens, so the report names that signal.

**What NightCrawler does not detect.** `LeakTest` loses memory that it never frees. A leak does not cross a security boundary, so NightCrawler has no rule for it. [The roadmap](../../docs/roadmap.md#left-for-later) lists leak reports as an optional feature for later.

## Sources

| Folder | Source | Version | License |
| --- | --- | --- | --- |
| [`llvm`](llvm) | [compiler-rt/test/fuzzer](https://github.com/llvm/llvm-project/tree/llvmorg-18.1.8/compiler-rt/test/fuzzer) and the standalone `main` of libFuzzer | Tag `llvmorg-18.1.8` | Apache 2.0 with LLVM exceptions |
| [`libafl`](libafl) | [LibAFL's fuzzers](https://github.com/AFLplusplus/LibAFL/tree/eebb9c7f778f3f2c2a11a18aed45f578065df986/fuzzers): `qasan.c` from `binary_only/qemu_launcher/tests/asan`, `redqueen.c` from `baby/baby_fuzzer_redqueen/fuzz.c`, `fuzzbench.c` from `binary_only/fuzzbench_qemu/fuzz.c`, `cmplog.c` from `forkserver/libafl-fuzz/test/test-cmplog.c` | Commit `eebb9c7` | Apache 2.0 or MIT. `qasan.c` names AFL++ as its origin |
| [`google`](google) | [Google's libFuzzer tutorial](https://github.com/google/fuzzing/blob/master/tutorial/libFuzzer/fuzz_me.cc) | Commit `b937a7b` | Apache 2.0 |

[`LICENSE`](LICENSE) holds the text of the Apache License 2.0.
