# Code for snapshots

These three examples cannot start in NightCrawler by themselves: a module of the Linux kernel, firmware for a Cortex-M3, and a Windows library. Each parses records and holds a few planted mistakes. [docs/snapshots.md](../../docs/snapshots.md) shows how to stop them with a debugger, save their state and fuzz it. This page adds the commands that build them.

## Linux module

```sh
make -C /lib/modules/$(uname -r)/build M=$PWD/demo/snapshots/linux
```

Boot the same kernel in QEMU, load `records.ko` there with `insmod`, and copy `/proc/kallsyms` out of the machine afterwards, so that it holds the module's names. Any write to `/dev/records` calls `records_parse(data, size)`:

```sh
printf 'A\004noteN\003abc' > /dev/records
```

The file `target` of the snapshot needs one more line, because a module brings its own table of `BUG` and `WARN`. Its start stands in `/sys/module/records/sections/__bug_table` inside the machine. The end may lie anywhere up to the next section:

```text
input   pointer=arg0,length=arg1
bugs    0xffffffffc0201000 0xffffffffc0201020
```

| Record | Mistake | Report |
| --- | --- | --- |
| `N` | Copies up to 255 bytes into 16 | `WriteFault` |
| `D` | Frees a note and leaves it in the list | `UseAfterFree` |
| `V` | Sets a divisor to zero | `DivideError` |
| `P` | Writes through a pointer from the input | `WriteFault` |
| `W` | Triggers a `WARN_ON` | `Warning`, and the case goes on |
| `B` | Triggers a `BUG_ON` | `Abort` |

## Firmware

```sh
arm-none-eabi-gcc -mcpu=cortex-m3 -mthumb -O1 -g -ffreestanding -nostdlib \
    -T demo/snapshots/firmware/link.ld -o firmware.elf demo/snapshots/firmware/main.c
```

The board `lm3s6965evb` of QEMU runs it. The first byte on the serial port gives the length of a command, and the next one its kind:

| Command | Mistake | Report |
| --- | --- | --- |
| `s` | Takes an index from the input | `WriteFault` |
| `c` | Copies up to 64 bytes into 16 | `ExecFault`, or a fault in the callers that find their stack overwritten |
| `d` | Divides by a value from the input | `DivideError` |
| `x` | Calls `fail` | `Abort`, with the line `crash fail` in `target` |

## Windows library

MinGW builds the library and a program that calls it once:

```sh
x86_64-w64-mingw32-gcc -shared -O1 -g -o records.dll demo/snapshots/windows/records.c
x86_64-w64-mingw32-gcc -O1 -o program.exe demo/snapshots/windows/program.c records.dll
```

`i686-w64-mingw32-gcc` builds both for 32 bits. A file starts with `WREC` and the bytes 1 and 2. Records follow:

| Record | Mistake | Report |
| --- | --- | --- |
| 1 | Copies up to 255 bytes into 24 on the stack | A fault behind the return |
| 2 | Writes up to 248 bytes behind a table that may be shorter | `WriteFault` |
| 3 | Frees the table and goes on | `UseAfterFree` or `DoubleFree` |
| 4 | Writes to an address close to zero | `WriteFault` |
| 5 | Raises an exception that nobody handles | `ReadFault` in `ntdll!ZwRaiseException` under Wine, where the code reaches the end of the snapshot |
