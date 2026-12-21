# Idea: fuzzing from external snapshots

**Status:** An idea for later. No code exists. Build it when a real target needs it, and answer the [questions about that target](#questions-to-answer-for-each-target) first, because they decide which parts matter.

Today, NightCrawler starts a program from its ELF file and takes its own snapshot at the first read from stdin. This document describes a second way in: load the memory and registers of a machine that another tool, usually QEMU, stopped at an interesting point, and fuzz from there. The goal covers every architecture that NightCrawler supports, for user programs and for kernel code.

The facts about NightCrawler below hold for commit `1ead212`. Those about QEMU and Linux come from their sources as of December 2026.

## When this pays off

An external snapshot helps if a target needs state that a fresh start cannot produce cheaply: a long boot, a network session, a loaded driver, or data that only the kernel holds.

Try the simpler way first. If you have the source of a function, compile it into an ordinary program and replace the kernel or library calls that it makes. NightCrawler fuzzes such a program today, with all heap checks.

## What exists already

The fuzzer works on snapshots now, so most of it stays as it is:

| Part | Where | Use |
| --- | --- | --- |
| Fork, reset and dirty blocks | `src/emu.rs`, `src/mmu.rs` | Every case starts from a saved state |
| Coverage, mutation, comparisons, reports | `src/fuzz.rs`, `src/coverage.rs`, `src/mutate.rs` | Nothing in them depends on an ELF file |
| Permissions for each byte | `src/mmu.rs` | A snapshot supplies them for each page |
| Hooks at the start of a function | `hook_heap_call` in `src/heap.rs` | The same mechanism can stop a case or replace a function |
| Memory at scattered addresses | `reach` in `src/mmu.rs` | Holds pieces of 1 MiB, up to 256 MiB in total |

## What is missing

1. **A loader for the state.** `Emulator::load` reads ELF files only.
2. **A place for the input.** Three spots in `src/fuzz.rs` fill `files.input`, which the guest sees through `read`. A snapshot needs the input at a given address, and its length in a register or a memory word.
3. **An end for each case.** A run ends when the guest exits, crashes or reaches the instruction limit. A snapshot needs stop addresses, such as the return address of the function under test.
4. **Replacements for functions.** A stub returns a fixed value, so the case can pass a call that would print, sleep or touch a device.
5. **A report for missing memory.** If the guest touches a page that the snapshot lacks, NightCrawler must say so. A plain `ReadFault` would look like a bug in the target.
6. **Fast access to scattered memory.** The section on [addresses](#addresses) explains why.
7. **Kernel instructions.** The section on [kernel code](#kernel-code) lists them.

## Capture

QEMU will supply most snapshots. It runs every guest that we support, stops at any address, and can hide processor features. It does not show every register, though, and the gaps differ between architectures. The loader and the file format must therefore not depend on QEMU: a hardware debugger, a core file or a small kernel module could write the same files.

### Choose an old enough processor

Pick the processor with `-cpu` before the target starts. glibc chooses its string functions for the processor when a program starts, and Linux rewrites parts of its own code during boot. A snapshot from a modern processor can therefore contain instructions that NightCrawler rejects. I tested one instruction each from AVX, SVE, the ARM cryptography extension, pointer authentication (`retaa`) and memory tagging, and all five stop the run as illegal. The [README](../README.md#guests) lists what each front end lacks.

### Read the state through the debugger interface

For most of the state, a script connects to QEMU's gdb stub, waits for a breakpoint at the target function, and reads registers and memory. By default the stub translates virtual addresses with the page tables of the running code, so the same script works for a kernel function and for a process.

QEMU's own dump command covers too little to replace the script:

| Architecture | `dump-guest-memory` | Permissions of pages |
| --- | --- | --- |
| x86-64, i386 | Virtual addresses with `-p` | `info mem` prints them |
| RISC-V | Physical memory only | `info mem` prints them |
| AArch64, ARM | Physical memory only | The script must read the page tables |
| MIPS | None | The script must read the TLB or the page tables |

Even on x86, the dump leaves the permission field of each segment empty.

### Fetch pages on demand

Loading all memory of a virtual machine wastes space and would exceed the 256 MiB for scattered memory. A loop finds the few pages that the target needs:

1. The script saves the registers, the stack and the code around the program counter. It also calls `savevm`, which allows a return to this exact moment.
2. NightCrawler runs the target and stops at the first page that the snapshot lacks.
3. The script reads that page from the stopped machine and adds it.
4. Both repeat this until the case ends, and again whenever fuzzing reaches a new page.

Some pages exist nowhere in memory yet. A process that has not touched a page of a mapped file has no entry for it in its page tables, and QEMU cannot read it. Run the target once before the capture, or lock the memory of the process with `mlockall`.

### Registers to save

`src/state.rs` keeps every register in a numbered slot. Beside the general registers and the program counter, a snapshot must hold:

| Architecture | Further registers |
| --- | --- |
| x86-64 | Flags, base of `fs` (`TLS`), base of `gs` (`TLS2`), XMM0 to XMM15, `mxcsr`, x87 unit |
| i386 | The same with XMM0 to XMM7. User code uses the base of `gs`, and the kernel uses `fs` |
| AArch64 | Stack pointer, condition flags, `tpidr_el0`, V0 to V31, `fpcr`, `fpsr` |
| 32-bit ARM | Condition and GE flags, Thumb state (`MODE`), `TPIDRURO`, D0 to D15, `fpscr` |
| RISC-V | F0 to F31, `fcsr`, V0 to V31 and the settings of the vector unit |
| MIPS | `HI`, `LO`, thread pointer (`UserLocal`), floating-point registers with their mode and `fcsr` |

Kernel code needs the registers of the table under [Instructions](#instructions) as well.

### Fill the gaps that QEMU leaves

The gdb stub shows only the registers that somebody added to it for each architecture. I compared its source with the lists above and tested nothing yet, so expect further gaps:

| Architecture | Missing from the gdb stub | Effect |
| --- | --- | --- |
| MIPS | `UserLocal`, `KScratch`, `EntryHi`, `Context` and the DSP registers | User programs lose their thread pointer. Without it, thread-local variables such as `errno` have no address |
| x86-64, i386 | Model-specific registers apart from the segment bases and `EFER`, and the upper halves of the YMM registers | Kernel code that reads such a register gets no value. Code with AVX cannot run here anyway |
| AArch64, ARM | No gap found. The source passes on most system registers, `sp_el0`, `tpidr_el1` and `TPIDRPRW` among them | Confirm this on a running machine first, because kernel code depends on them |
| RISC-V | No gap found. The source passes on the control registers that the chosen processor has | Confirm this as well |

Three ways lead to a missing register:

1. **The migration stream.** QEMU writes the processor state to it to continue the machine elsewhere, including registers that the gdb stub hides, such as `UserLocal` and `KScratch` on MIPS. QEMU's `scripts/analyze-migration.py` turns the stream into JSON. This works for whole machines, not for `qemu-user`.
2. **One instruction in the guest.** The script writes an instruction at the program counter that copies the register into a general one, steps once, reads the result and restores both. That works for each register that the code may read at its current privilege, for example with `rdhwr` for `UserLocal`.
3. **A patch for QEMU.** A few lines in `gdbstub.c` of the target add a register for good.

A TCG plugin does not help, because it reads registers through the same list as the gdb stub.

NightCrawler must never guess. The loader should name every register that the snapshot lacks, and a case that reads one should stop with a report. A silent zero in a thread pointer would look like a crash in the target.

## Format

One directory per snapshot keeps the parts readable and easy to change:

- `registers` holds one `name value` pair per line. A register that the capture could not read stays out of the file, so that the loader can report it.
- `memory` lists address, size, permissions and file offset of each range, and `pages` holds the contents.
- `target` describes the experiment, and you write it by hand.

A target file could look like this:

```
arch    x86_64
kind    kernel
stop    0xffffffffc0201410
input   0xffff888004a31000 512
length  rsi
stub    _printk 0
```

`nightcrawler fuzz --snapshot <dir>` would then replace the program on the command line, and `nightcrawler run --snapshot <dir> < input` would repeat one case. A mode for kernel addresses makes no sense as an option of its own: `kind` says which rules apply, and the memory list says which addresses.

## Addresses

Guests with 32 bits need no change. Their window covers all 4 GiB, so kernel addresses work too: small programs linked at `0xc0100000` for i386 and ARM, `0x80100000` for MIPS and `0xc0000000` for RISC-V run today.

Guests with 64 bits have two problems.

**The limit at 2^47.** The loader, `mmap` and `reach` reject every address from `MAX_FAR_ADDR` on, and all 64-bit kernels live above it:

| Architecture | Typical kernel addresses |
| --- | --- |
| x86-64 | `0xffff888000000000` for all physical memory, `0xffffc90000000000` for `vmalloc` and stacks, `0xffffffff80000000` for the kernel, `0xffffffffa0000000` for modules |
| AArch64, 48-bit addresses | `0xffff000000000000` for all physical memory, `0xffff800000000000` upwards for modules, the kernel and `vmalloc` |
| RISC-V, Sv39 | `0xffffffc600000000` for `vmalloc`, `0xffffffd600000000` for all physical memory, `0xffffffff80000000` for the kernel |
| MIPS64 | `0xffffffff80000000` (CKSEG0) for the kernel, `0x8000000000000000` upwards (XKPHYS) for physical memory |

Random placement moves most of these regions at each boot. The table for scattered memory uses the upper bits of an address as its key, so it can hold these addresses once the limit goes. An access that ends exactly at 2^64 overflows in `Mmu::range` and needs a rule of its own.

**The cost of scattered memory.** Only addresses near zero lie in the fast window. A program or library that QEMU ran sits at an address such as `0x7f0000000000`, so even snapshots of 64-bit user programs live outside it. There, each access takes a slow path through Rust code: a loop with 40 million accesses took 1.2 seconds, against 0.03 seconds inside the window.

Translated code for snapshots therefore needs an inline lookup: take the upper bits of the address, compare them with the tag in a small table, and add the offset that the table holds. In an earlier test loop, a lookup that always hits ran at 12.7 billion instructions per second, and flat memory at 18.6 billion ([roadmap.md](roadmap.md#5-memory)). Ordinary programs should keep the flat window and pay nothing. Moving the window to another base would not help, because a snapshot touches several regions that lie far apart.

Start with the scalar JIT. The [vector engine](vector.md) needs a lookup for four lanes and a review of how it treats addresses above 2^63.

## User programs

A process has state that memory and registers do not show. These parts need a decision for each target:

- **Open files and sockets.** NightCrawler serves system calls itself and does not know the files that the process opened. The target file can name them, or a stub can replace the function that uses them.
- **New memory.** `brk` and `mmap` need free addresses, so the loader must find the current end of the heap and keep clear of existing mappings.
- **Threads.** The first version should run only the thread that stopped. A lock that another thread holds then never opens, and the case ends in a deadlock or at the instruction limit.
- **Time.** On x86-64 and others, glibc reads the clock through the vDSO, which looks at pages that belong to the kernel. A stub for `clock_gettime` avoids them.
- **Heap.** NightCrawler can replace `malloc` and `free` from the snapshot on, if symbols give their addresses. Blocks from before the snapshot have no record, so `free` reports `InvalidFree` for them now. The hook must pass such pointers to the original function.

All memory from before the snapshot counts as written. Reports of uninitialized memory therefore cover new stack frames and new heap blocks only.

## Kernel code

### Instructions

Every kernel finds its current task and the data of its processor in its own way, and turns interrupts off with its own instructions. I ran the main ones on NightCrawler:

| Architecture | Current task and processor data | Interrupts | Access to user memory |
| --- | --- | --- | --- |
| x86-64 | `gs`: works | `cli`, `sti`: illegal | `stac`, `clac`: illegal |
| i386 | `fs`: works | `cli`, `sti`: illegal | `stac`, `clac`: illegal |
| AArch64 | `sp_el0`, `tpidr_el1`: illegal | `msr daifset`: illegal | `ldtr`, `sttr`: work. `msr pan`: illegal |
| 32-bit ARM | `TPIDRURO`: works. `TPIDRPRW`: illegal | `cpsid`, `cpsie`: illegal | `ldrt`, `strt`: work. Domain register: illegal |
| RISC-V | `tp`: works | `csrsi sstatus`: illegal | `sstatus`: illegal |
| MIPS | Register 28: works | `mfc0`, `mtc0`: illegal | Not tested |

Each illegal entry needs little: a slot for the register, or nothing at all for an interrupt mask, because no interrupts arrive. Instructions that change page tables, start devices or return to user mode should stay errors, since a case that reaches them has left the code that we can emulate.

### What counts as a crash

A fault in kernel code does not always mean a bug, and a trap does not always mean the end:

- **`BUG()` and `WARN()`** use a trap on every architecture: `ud2` on x86, `brk #0x800` on AArch64, `ebreak` on RISC-V, an undefined instruction on ARM and `break` on MIPS. x86 uses `ud2` for both, and only the kernel's bug table tells them apart. A warning should produce a report and let the case continue.
- **User memory.** Functions such as `copy_from_user` may fault on purpose. The kernel then looks the address up in its exception table and jumps to a repair routine, and NightCrawler must do the same.
- **`panic`, `__stack_chk_fail` and the report functions of KASAN** should end the case as a crash.

### Heap

Hooks for `kmalloc` and `kfree` would bring the byte-exact bounds and use-after-free checks to kernel objects. Three details make this harder than `malloc`:

- **Names change.** The kernel on the development machine exports `__kmalloc_noprof` and `__kmalloc_cache_noprof`, where older ones have `__kmalloc`.
- **Caches** from `kmem_cache_create` may run a constructor on each object, and some release memory only after a delay (RCU).
- **Old objects** need the original `kfree`, like old blocks in a user program.

A kernel built with KASAN offers another way. Its checks run as ordinary code in the snapshot, at the price of more instructions and more memory.

### Out of scope

Code that sleeps, waits for an interrupt, talks to a device or races with another processor cannot run from such a snapshot. Good targets take a buffer and return: parsers, `ioctl` handlers, file system and packet code.

## Order of work

Each stage works on its own and ends with a check.

1. **Snapshots of 32-bit user programs.** Build the capture script, the loader, the input, the stop addresses and the report for missing pages. No change to addresses or to the JIT is necessary. *Check:* `tests/guest/crash.c`, captured at its `read`, shows the same faults as a normal session.
2. **64-bit user programs.** Add the inline lookup. *Check:* the JSON parser of `bench/json.c` finds the same corpus from a snapshot as from its ELF file, `--engine verify` passes, and the loss of speed stands in [roadmap.md](roadmap.md).
3. **Kernel addresses.** Lift the limit at 2^47. *Check:* programs linked at `0xffffffff80000000` for RISC-V and `0xffff800080000000` for AArch64 run. Both fail now with "segments lie too high".
4. **Kernel code, one architecture at a time.** Add its registers, interrupt masks, trap rules and exception table. *Check:* a small module with a planted overflow crashes from a snapshot, and the saved input crashes the same module in QEMU.
5. **Kernel heap.** Add the hooks. *Check:* a planted overflow by one byte and a use after free both produce reports.

Stage 4 costs work for each architecture, so take the one that the first real target uses. If that target runs on a 32-bit kernel, it needs neither stage 2 nor stage 3. For stage 1, i386 or ARM makes a better start than MIPS, whose thread pointer needs one of the detours above.

## Questions to answer for each target

- Which architecture, kernel or program version, and configuration does it use?
- Does it run in the kernel or as a user program?
- Where does the input enter? One buffer suits the plan above, while several buffers or a structure with pointers need a small routine that places them.
- Which functions does the code call, and which of them need stubs?
- Can it sleep, take a lock or touch a device before it returns?
- Can QEMU run it on a processor without the features that NightCrawler lacks?
- Which registers does the code read, and can the capture tool show all of them?
- Do we have symbols for the heap functions, and does the kernel use KASAN?
- What counts as a bug: memory errors, warnings, wrong results?

## Sources

- Linux: memory layouts of [x86-64](https://github.com/torvalds/linux/blob/master/Documentation/arch/x86/x86_64/mm.rst), [AArch64](https://github.com/torvalds/linux/blob/master/arch/arm64/include/asm/memory.h) and [RISC-V](https://github.com/torvalds/linux/blob/master/Documentation/arch/riscv/vm-layout.rst), address ranges of [MIPS](https://github.com/torvalds/linux/blob/master/arch/mips/include/asm/addrspace.h), and `bug.h`, `current.h` and `percpu.h` of each architecture
- QEMU: [gdb stub](https://github.com/qemu/qemu/blob/master/docs/system/gdb.rst), [`dump-guest-memory`](https://github.com/qemu/qemu/blob/master/qapi/dump.json) and [`dump.c`](https://github.com/qemu/qemu/blob/master/dump/dump.c), [monitor commands](https://github.com/qemu/qemu/blob/master/hmp-commands-info.hx), `gdbstub.c` and `machine.c` of each target, [`plugins/api.c`](https://github.com/qemu/qemu/blob/master/plugins/api.c), and [`analyze-migration.py`](https://github.com/qemu/qemu/blob/master/scripts/analyze-migration.py)
