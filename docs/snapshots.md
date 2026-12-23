# Snapshots of other machines

NightCrawler can start its cases from the state of a machine that another tool stopped: a process, a Linux or Windows kernel, a Windows program, or the firmware of a board. The debugger saves the registers and the memory at the first instruction of a function. NightCrawler then runs this function millions of times, with a new input in each case.

It does not emulate the rest of the machine. No devices work, no interrupts arrive, and no system call reaches the kernel behind a program. A case that needs one of them ends, and the session says so. Good targets therefore take a buffer, work on it and return: parsers, decoders, handlers of messages and control requests.

If you have the program as an ELF file for Linux, you need none of this. NightCrawler starts it and takes its own snapshot ([harness.md](harness.md)).

| Target | Tool that saves the state |
| --- | --- |
| Linux program or core file | gdb with [`tools/capture.py`](../tools/capture.py) |
| Linux kernel | QEMU, and gdb with the same script |
| Firmware | QEMU or a debug probe, and gdb with the same script |
| Windows program | WinDbg, cdb or procdump, then [`tools/windows_dump.py`](../tools/windows_dump.py) |
| Windows kernel, or a program inside of a whole machine | WinDbg with bdump.js, then the same script |

[What works](#what-works) says which of these I tested, and on what.

## The steps

1. **Capture.** Stop the machine at the first instruction of the function, and save its state into a directory.
2. **Describe the case.** The file `target` in that directory says where the input goes. Uncomment or change its lines.
3. **Try one input.** `nightcrawler run DIR < input` runs one case and says how it ends.
4. **Fuzz.** `nightcrawler fuzz --output session DIR` starts a session. All options stand in front of the directory, and those for programs work here as well.

The examples below use the sources in [`demo/snapshots`](../demo/snapshots/README.md), whose page says how to build them. Each holds a few planted mistakes.

### A Linux program

Stop the program with gdb, either on this machine or in QEMU, and load the script:

```sh
qemu-aarch64 -L "$sysroot" -g 1234 ./server &
gdb-multiarch -ex "set sysroot $sysroot" -ex 'target remote :1234' ./server
```

```text
(gdb) break *parse
(gdb) continue
(gdb) source tools/capture.py
(gdb) capture state
```

The star in `break *parse` matters. Without it, gdb stops behind the first instructions of the function. A core file works in the same way: open it with gdb and run `capture`. For a program that uses shared libraries, pass the same directory to NightCrawler with `--sysroot`, because the names of functions come from the files.

### A Linux kernel

Boot the kernel in QEMU without random addresses, and with a processor that lacks what NightCrawler lacks:

```sh
qemu-system-x86_64 -enable-kvm -cpu Nehalem -m 512 -kernel vmlinuz -initrd initrd.gz \
    -append "console=ttyS0 nokaslr" -nographic -gdb tcp::1234
```

Copy `/proc/kallsyms` out of the machine as root, so that addresses get names. Then stop at the function. For the module in [`demo/snapshots/linux`](../demo/snapshots/linux/records.c), a write to `/dev/records` leads there:

```text
(gdb) set architecture i386:x86-64
(gdb) target remote :1234
(gdb) hbreak *0xffffffffc0400040
(gdb) continue
(gdb) source tools/capture.py
(gdb) capture state --kind kernel --symbols kallsyms
capture: saved 100 KiB and 66 registers in state
```

A kernel maps too much memory to save all of it. `capture` therefore lists everything and saves only the pages near the registers. The next command supplies the rest while the machine stands still. It fuzzes, reads the pages that the cases missed, and repeats this until none is missing:

```text
(gdb) capture-fill state nightcrawler fuzz --cases 100000 state
Left the snapshot: the snapshot lacks the page of 0xffff888003442000, which the code uses at pc …
…
capture-fill: added 712 KiB
```

Leave gdb after that. The directory holds all that later sessions need. If a longer session still misses a page, capture again and give `capture-fill` more cases.

### Firmware

Build the example for a Cortex-M3 and start its board:

```sh
arm-none-eabi-gcc -mcpu=cortex-m3 -mthumb -O1 -g -ffreestanding -nostdlib \
    -T demo/snapshots/firmware/link.ld -o firmware.elf demo/snapshots/firmware/main.c
qemu-system-arm -M lm3s6965evb -kernel firmware.elf -S -gdb tcp::1234 -display none &
gdb-multiarch -ex 'target remote :1234' firmware.elf
```

```text
(gdb) break *serve
(gdb) continue
(gdb) source tools/capture.py
(gdb) capture board
capture: saved 320 KiB and 23 registers in board
```

QEMU tells the script which memory the board has. Behind a debug probe, name it yourself: `capture board --kind firmware --range 0 0x40000 r-x --range 0x20000000 0x10000 rw-`.

This firmware reads its input from a serial port, so the input comes from a device. `capture` writes one comment per device into `target`. Two of them matter here:

```text
arch    arm
kind    firmware
until   return
device  0x4000C000 4 input:1    # each read takes one byte of the input
device  0x4000C018 4 0          # the port is neither full nor empty
crash   fail
```

```sh
nightcrawler fuzz --max-len 64 --output session board
```

```text
New fault: DivideError(VirtAddr(116)) at pc 0x116 (command+0xa6), input [1c, 64, 69, 76, 07, …
```

### A Windows program

Take a minidump with all memory at the first instruction of the function. The first line does so with cdb from the Debugging Tools for Windows:

```bat
cdb -c "bu records!parse_records; g; .dump /ma records.dmp; q" program.exe
```

Any host with Python converts the file:

```sh
python3 tools/windows_dump.py records.dmp records
```

```text
windows_dump: saved 22056 KiB and 5173 names in records
windows_dump: cases start at 0x6ffffb9c1310 (records+0x1310)
```

Remove the comment signs in front of `input` and `until` in `records/target`, and fuzz:

```text
New fault: DoubleFree(VirtAddr(1000d0)) at pc 0x6fffffd0aac0 (ntdll!RtlFreeHeap+0x0), called from 0x6ffffb9c161d (records!parse_records+0x30d), input [57, 52, 45, 43, 01, 02, 03, 04, 37, 13, 03, 00]
```

A crash dump works too. Its cases start at the instruction that crashed, though, so it only helps to look at the crash. For a 32-bit program, use the 32-bit version of cdb or procdump.

### A Windows kernel

Connect WinDbg to the virtual machine, stop at the function of the driver, and let [bdump.js](https://github.com/yrp604/bdump) save the state:

```text
kd> bp driver!ParseMessage; g
kd> .scriptload C:\bdump\bdump.js
kd> !bdump_active_kernel "C:\\state"
```

It writes the memory to `mem.dmp` and the registers to `regs.json`. Both belong together, because a dump lacks registers such as the base of `gs`, which most functions of the kernel need. The script takes the names of `ntoskrnl` and of all drivers from the dump:

```sh
python3 tools/windows_dump.py mem.dmp state --registers regs.json \
    --fill "nightcrawler fuzz --cases 100000 state"
```

`--fill` does what `capture-fill` does for gdb. It needs a `target` with an input, so convert once without it, edit `target`, and run the command again. If the machine stopped inside of a program, the snapshot covers that program instead of the kernel.

## Prepare the machine

- **Choose a modest processor.** Libraries and kernels pick instructions when they start, and NightCrawler lacks AVX on x86, SVE and cryptography on AArch64, and NEON on 32-bit ARM. `-cpu Nehalem` for x86-64 and `-cpu cortex-a57` for AArch64 suit QEMU. On Windows, `bcdedit /set xsavedisable 1` and a restart turn AVX off.
- **Turn random addresses off** (`nokaslr` on Linux). A snapshot works with any address, but names and lines in `target` stay valid for the next capture.
- **Let the function run once before you stop it.** The first call loads code and data from files. Pages that the system has not read yet, or has written to its paging file, are missing in every dump.
- **Stop at the first instruction.** The registers and the stack then hold the arguments and the address of the caller, which `arg0` and `until return` need.

## The directory

| File | Contents |
| --- | --- |
| `registers` | One `name value` pair per line, with the names of gdb |
| `memory` | One range per line |
| `pages` | The contents of these ranges |
| `symbols` | Names of addresses, in the format of `nm` and `/proc/kallsyms`. You may leave this file out |
| `target` | How to fuzz. The scripts write it once and never change it after that |
| `missing` | The pages that cases missed. NightCrawler writes it, and the scripts read it |

Every file but `pages` holds text, so another tool can write a snapshot as well. A line of `memory` has these fields:

```text
<address> <size> <permissions> <contents> [<offset in the file> <name of the file>]
```

`contents` is an offset into `pages`, `<file>@<offset>` for another file of the directory, `zero`, or `-` for memory that the machine has and the snapshot lacks. Later lines replace earlier ones. The last two fields name the file that the machine mapped there, which gives the functions of Linux programs their names.

## The file `target`

A `#` starts a comment. A place is an address or a symbol, with a constant added or subtracted if necessary. For Windows, `module!name`, the name alone and `module+0x1234` work.

| Line | Meaning |
| --- | --- |
| `arch <name>` | The architecture, such as `x86_64` or `mipsel` |
| `kind user\|kernel\|firmware` | Which rules apply (default: `user`) |
| `system linux\|windows\|none` | The calling convention and the usual names of functions (default: `linux`, or `none` for firmware) |
| `input`, `until`, `snapshot` | The options of the same names ([harness.md](harness.md)). The command line wins |
| `stub <place> [value] [pops=<n>]` | The function returns this value, or 0, and does nothing |
| `crash <place>` | A case that gets here counts as a crash |
| `heap <place> <kind> <arguments>` | The function belongs to an allocator (see [below](#heap)) |
| `device <address> <size> [answer]` | Registers of a device (see [below](#devices)) |
| `repairs <start> <end>` | A further exception table of a Linux kernel, for example that of a module |
| `bugs <start> <end>` | A further table of `BUG` and `WARN`, for example that of a module |
| `writes-code` | The code that a case writes may run (see [below](#code-in-writable-memory)) |

`pops=` tells how many bytes of arguments a function of 32-bit Windows removes from the stack.

`until return` applies by itself if the input goes to memory. If a device supplies the input, a case without `until` ends when the input runs out.

### What NightCrawler knows by itself

| System | Crash | Skipped | Heap |
| --- | --- | --- | --- |
| Linux kernel | `panic`, `__stack_chk_fail`, `kasan_report`, `fortify_panic`, `__fortify_panic` | `_printk`, `printk`, `vprintk`, `__warn_printk` | `kmalloc`, `krealloc`, `kfree` and their relatives |
| Windows | `KeBugCheck`, `KeBugCheckEx`, `RtlReportFatalFailure` | | `RtlAllocateHeap`, `RtlReAllocateHeap`, `RtlFreeHeap`, `RtlSizeHeap`, `ExAllocatePoolWithTag`, `ExAllocatePool2`, `ExFreePool`, `ExFreePoolWithTag` |

These rules need the names in `symbols`. A line in `target` for the same place wins.

A Linux kernel also has tables for faults on purpose. `copy_from_user` may touch an address that does not exist, and the kernel then continues at a repair routine. NightCrawler reads the exception table and does the same. The bug table tells `BUG` apart from `WARN`: the first ends the case as a crash, and the second gives a report and lets the case go on. Both tables of the main kernel come from `symbols`. A module has tables of its own, whose addresses stand in `/sys/module/<name>/sections/__ex_table` and `__bug_table`.

### Heap

Blocks from the replaced functions have exact bounds, a gap behind them, and a late reuse, as in [ordinary programs](../README.md#memory-checks-and-uninitialized-memory). A block from before the snapshot stays with the original allocator, whose code runs unchanged. The kinds are:

```text
heap <place> alloc size=<n> [zero | zero=<n>&<bits>]
heap <place> realloc pointer=<n> size=<n> [zero | zero=<n>&<bits>]
heap <place> free pointer=<n> [result=<value>]
heap <place> size pointer=<n>
```

`n` counts arguments from 0. `zero` says that new blocks hold zeros, and `zero=1&0x100` says so if argument 1 has the bit `0x100`.

One case causes false crashes. A kernel can compute the description of the page behind a pointer (`virt_to_page` on Linux), and none exists for the blocks of the emulator. Lists of buffers for the cryptographic code do so. `--heap off` runs the kernel's own allocator, which costs the exact bounds and avoids the problem.

### Devices

A read of a listed device returns the answer of its line, and a write has no effect:

| Answer | A read returns |
| --- | --- |
| None | 0 |
| A number | This number |
| `input` | As many bytes of the input as the instruction reads |
| `input:1` | One byte of the input, whatever the width of the register is. 1 to 8 are possible |

A case ends without a fault when a read asks for more input than there is. Code that waits for a change of a register that never changes runs into the instruction limit and counts as a timeout, so answer with the value for which it waits.

### Code in writable memory

Firmware often runs from memory that it may also write, and Linux on MIPS lets programs run their stacks. In such memory, NightCrawler lets the guest run what the snapshot held, and nothing else. A jump into data from the input therefore ends as an `ExecFault` and not as a series of random instructions. The report then says that the case wrote this code.

Some targets load or generate code during a case, such as a JavaScript engine or a boot loader. Allow it with the line `writes-code`. Every store to such memory then costs more, because it may change the program.

For firmware, the script marks memory as executable only if gdb knows a function there. Without any symbols, it marks all memory of the board.

## Cases that leave the snapshot

The status line counts them as `left`, apart from crashes. They say nothing about the target, but each one is a part of the code that the session cannot reach:

| Message | Cause | Remedy |
| --- | --- | --- |
| `the snapshot lacks the page of …` | The code uses memory that the machine has and nobody saved | Fill the snapshot. If the page belongs to a paging file, make the system read it before the capture |
| `the snapshot lacks the register '…'` | The debugger did not show it | Add a line to `registers` |
| `the code needs the rest of its machine` | A system call, a device, a wait for an interrupt, a switch of the address space, or a return to another privilege | Replace the function with `stub`, describe the device, or end the case earlier with `until` |
| `the emulator does not know the instruction …` | An extension of the processor that NightCrawler lacks | Capture on an older processor |

A session names the first 16 places. `run` shows the place of a single input.

Time stands still at the moment of the capture and moves with the number of instructions, so equal inputs give equal cases.

## Limits

- **One thread and one processor.** A lock that another thread holds never opens, and the case ends as a timeout.
- **The first fault ends a case.** A handler of the program, such as `__try` in Windows code or a handler for `SIGSEGV`, does not get to see it. Exceptions that a Windows program raises itself run through the code of `ntdll`.
- **Reports about undefined memory cover new blocks and stack frames.** All memory from before the snapshot counts as written.
- **Dumps of 32-bit Windows kernels and of Windows kernels on ARM64** have no support.
- **2 GiB** is the most memory that a snapshot of a 64-bit machine may hold.

## What works

I tested these combinations in December 2026. All of them gave the same corpus, edges and faults on the scalar, the vector and the automatic engine, and the verification engines compared their cases with the interpreter. The speeds come from sessions of 30 seconds with the default engine, six at a time on a virtual machine with a Ryzen 7 5800X:

| Target | Source of the state | Cases per second and core |
| --- | --- | --- |
| Module with planted mistakes, Linux 7.0 on x86-64 | QEMU with KVM | 272,000 |
| The certificate parser `x509_cert_parse` in the kernels of Debian 13 | QEMU, AArch64 and RISC-V | 10,200 and 11,600 |
| The board of the example, Cortex-M3 | QEMU | 81,000 |
| Firmware that runs from RAM, AArch64 and RISC-V | QEMU | 194,000 and 35,000 |
| The Windows library of the example, x64 and x86 | Wine 10, dumps from its `MiniDumpWriteDump` | 161,000 and 55,000 |
| Dumps of a machine, types 1, 5, 8 and 10 | The state of the Linux machine above, written in the format of Windows | 202,000 to 214,000 |
| Linux programs on all twelve guests | QEMU in user mode | Same as in [harness.md](harness.md) |

Speeds fall during a session, because the corpus moves on to longer cases. The RISC-V firmware shows how much one kind of case can cost. It ran 137,000 cases per second in the first five seconds. Later, the session found inputs that overwrite a return address and lead into an endless loop, and 1,075 timeouts took most of its time.

**No snapshot of a real Windows went through this yet.** Wine writes the same file format, but its `ntdll` differs from that of Microsoft. The converter for whole machines follows the layout in [kdmp-parser](https://github.com/0vercl0k/kdmp-parser) and bdump. If one of them fails on your dump, the message says at which point.

## How it works

- `src/snapshot.rs` reads the directory and builds an emulator from it. Memory of 64-bit guests lies in pieces of 1 MiB, which translated code finds through a small table. That costs about 29% more cycles per instruction than the flat window of ordinary programs, measured on libtiff. [roadmap.md](roadmap.md#snapshots-from-debuggers) explains the table.
- `src/machine.rs` holds what belongs to a machine: control registers, devices, replaced functions, and the tables of the kernel. `Emulator::refine` gives every exit of the engines its meaning there.
- `tools/snapshot_files.py` writes the directory for both scripts, and `tools/page_tables.py` walks the page tables of x86, AArch64, ARM and RISC-V.
- The tests `windows_dumps_become_snapshots` and `debuggers_capture_programs` in `tests/guest.rs` build dumps and stop programs, convert them, and compare the faults. The unit tests in `src/snapshot.rs` and `src/machine.rs` cover the rules above.
