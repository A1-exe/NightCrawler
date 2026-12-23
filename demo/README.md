# Demo: one bug on twelve guests

This demo fuzzes a small program on every architecture that NightCrawler supports and finds the same heap overflow on each of them. All twelve sessions together take about ten seconds.

![The crash and the crashing input for every guest](screenshots/all.png)

A second demo, [`demo/targets.sh`](targets/README.md), runs 27 small test programs that other fuzzers publish, from comparisons with magic strings to use after free and double free.

A third demo, [`demo/fuzzweek/run.sh`](fuzzweek/run.sh), fuzzes the programs that gamozo fuzzed in and after his Fuzz Week: objdump from binutils 2.24 and 2.34, libtiff 4.0.4 and libxml2 2.9.2, all on RISC-V. It downloads and builds each program once, starts from the small files in [`fuzzweek/seeds`](fuzzweek/seeds), and replays the first report. All four sessions together take about 25 seconds after the build. They need the compiler from `tests/toolchains.sh riscv64-lp64d`.

The directory [`demo/snapshots`](snapshots/README.md) holds code that NightCrawler cannot start by itself: a module of the Linux kernel, firmware for a Cortex-M3 and a Windows library. [docs/snapshots.md](../docs/snapshots.md) stops each of them with a debugger and fuzzes the saved state.

## The bug

[`target.c`](target.c) reads an image with a palette. A file starts with the magic number `NCIM`, the version 2 and the number of colors, and three bytes per color follow. The program allocates space for 16 colors and never compares the number in the file with that limit, so a file with 17 colors or more writes behind the heap block.

The fuzzer starts without a seed file. It solves the comparisons with the magic number and the version, makes the input long enough for its own color count, and then hits the gap that NightCrawler keeps behind each heap block. The first write into the gap stops the guest.

## Run it

```sh
demo/run.sh                 # every architecture
demo/run.sh aarch64 mips    # some of them
```

For each guest, the script compiles the target, fuzzes it with `--engine vector`, prints the crashing input and replays it. Each case starts at the function `parse`, which receives the input as a heap block of its exact size, and ends when `parse` returns ([harness.md](../docs/harness.md) explains the options). The script keeps the input in `demo/output/<architecture>/faults`. One core and a fixed seed make each session repeat exactly, so with the same compilers and libraries you get the files of this directory again.

`riscv64` needs the package `gcc-riscv64-linux-gnu`. [`tests/toolchains.sh`](../tests/toolchains.sh) installs the other compilers without root. Its default list lacks the one for `mipsn32`, which `tests/toolchains.sh mips64-n32` fetches. The demo skips a guest whose compiler is missing.

To replay one input by hand after a session:

```sh
cargo run --release -- run --snapshot parse --input pointer=arg0,length=arg1 \
    demo/build/riscv64 < demo/output/riscv64/faults/WriteFault-10092c
```

NightCrawler prints the fault and exits with status 139, the status of a program that dies from a segmentation fault.

## Crashes

| Guest | Faulting instruction | Crashing input | Screenshot |
| --- | --- | --- | --- |
| RISC-V, 64 bits | `riscv64+0x92c` | [`demo/output/riscv64/faults/WriteFault-10092c`](output/riscv64/faults/WriteFault-10092c) | [Image](#riscv64) |
| RISC-V, 32 bits | `libc.so.6+0x9ce80` | [`demo/output/riscv32/faults/WriteFault-1190e80`](output/riscv32/faults/WriteFault-1190e80) | [Image](#riscv32) |
| AArch64 | `libc.so.6+0x9c6e4` | [`demo/output/aarch64/faults/WriteFault-11906e4`](output/aarch64/faults/WriteFault-11906e4) | [Image](#aarch64) |
| 32-bit ARM | `libc.so.6+0x9e544` | [`demo/output/arm/faults/WriteFault-1191544`](output/arm/faults/WriteFault-1191544) | [Image](#arm) |
| x86-64 | `x86_64+0x1377` | [`demo/output/x86_64/faults/WriteFault-101377`](output/x86_64/faults/WriteFault-101377) | [Image](#x86_64) |
| i386 | `i386+0x133b` | [`demo/output/i386/faults/WriteFault-10133b`](output/i386/faults/WriteFault-10133b) | [Image](#i386) |
| MIPS o32, big endian | `libc.so.6+0xb0564` | [`demo/output/mips/faults/WriteFault-11e0564`](output/mips/faults/WriteFault-11e0564) | [Image](#mips) |
| MIPS o32, little endian | `libc.so.6+0xb0a74` | [`demo/output/mipsel/faults/WriteFault-11e0a74`](output/mipsel/faults/WriteFault-11e0a74) | [Image](#mipsel) |
| MIPS n64, big endian | `libc.so.6+0xdf284` | [`demo/output/mips64/faults/WriteFault-11ff284`](output/mips64/faults/WriteFault-11ff284) | [Image](#mips64) |
| MIPS n64, little endian | `libc.so.6+0xdfaf4` | [`demo/output/mips64el/faults/WriteFault-11ffaf4`](output/mips64el/faults/WriteFault-11ffaf4) | [Image](#mips64el) |
| MIPS n32, big endian | `mipsn32+0x960` | [`demo/output/mipsn32/faults/WriteFault-10000960`](output/mipsn32/faults/WriteFault-10000960) | [Image](#mipsn32) |
| MIPS n32, little endian | `libc.so.6+0xb3254` | [`demo/output/mipsn32el/faults/WriteFault-11e3254`](output/mipsn32el/faults/WriteFault-11e3254) | [Image](#mipsn32el) |

Some compilers turn the copy loop into a call of `memcpy`, and the fault then lies in `libc.so.6`. A copy routine writes at several places, so a few guests report more than one fault for this bug. The table names the first file of each guest.

On MIPS, NightCrawler also reports an `UninitUse` in the dynamic linker (`ld.so.1`), before the program reads its input. That report does not concern this bug.

## Screenshots

[`screenshot.py`](screenshot.py) runs the script above in a real terminal session and draws what the terminal shows. It needs `tmux` and Pillow.

### riscv64

![NightCrawler finds the overflow on RISC-V, 64 bits](screenshots/riscv64.png)

### riscv32

![NightCrawler finds the overflow on RISC-V, 32 bits](screenshots/riscv32.png)

### aarch64

![NightCrawler finds the overflow on AArch64](screenshots/aarch64.png)

### arm

![NightCrawler finds the overflow on 32-bit ARM](screenshots/arm.png)

### x86_64

![NightCrawler finds the overflow on x86-64](screenshots/x86_64.png)

### i386

![NightCrawler finds the overflow on i386](screenshots/i386.png)

### mips

![NightCrawler finds the overflow on MIPS o32, big endian](screenshots/mips.png)

### mipsel

![NightCrawler finds the overflow on MIPS o32, little endian](screenshots/mipsel.png)

### mips64

![NightCrawler finds the overflow on MIPS n64, big endian](screenshots/mips64.png)

### mips64el

![NightCrawler finds the overflow on MIPS n64, little endian](screenshots/mips64el.png)

### mipsn32

![NightCrawler finds the overflow on MIPS n32, big endian](screenshots/mipsn32.png)

### mipsn32el

![NightCrawler finds the overflow on MIPS n32, little endian](screenshots/mipsn32el.png)
