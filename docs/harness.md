# Snapshots and harnesses

Every fuzz case starts from one snapshot of the running program, receives its input there, and ends at a point that you choose. Three options control this:

| Option | Question | Default |
| --- | --- | --- |
| `--snapshot` | Where does each case start? | Right before the program first uses its input |
| `--input` | Where does the input go? | To stdin |
| `--until` | Where does each case end? | At the end of the process |

A harness is a pair of `--snapshot` and `--input` that fit together: the snapshot stops the program at a point that expects data, and the input option puts the data where that code looks for it. You write no code for this and need not rebuild the program. `fuzz` and `run` take the same three options, so the command that finds a crash also replays it.

The examples use [`tests/guest/harness.c`](../tests/guest/harness.c), a small server that receives data in several ways and has a bug behind each of them. This prepares them:

```sh
riscv64-linux-gnu-gcc -O2 -o server tests/guest/harness.c
```

## A first harness

The function `parse` receives a buffer and its size:

```c
int parse(const unsigned char *data, unsigned long size);
```

Start each case at its first instruction, and pass a buffer of your own:

```sh
nightcrawler fuzz --snapshot parse --input pointer=arg0,length=arg1 --output session ./server
```

```text
Snapshot taken after 132275 instructions at pc 0x100d9a (server+0xd9a)
New fault: ReadFault(VirtAddr(401012)) at pc 0x100dc2 (server+0xdc2), input [50, 4b], saved to session/faults/ReadFault-100dc2
```

NightCrawler runs the program up to `parse` once. Each case then goes back to that moment, copies the input into a new heap block of exactly its size, stores the address of the block in the first argument and the size in the second, and runs until `parse` returns. The setup of 132,275 instructions happens a single time.

The bug here reads one byte behind the input `PK`. A block of the exact size has unusable memory behind it, which makes the program fault at the first byte too far.

## Step 1: choose the snapshot

`--snapshot` takes `input` or a place in the program.

| Value | Meaning |
| --- | --- |
| `input` | Before the first system call that depends on the input |
| `parse` | At the first instruction of a function |
| `parse+0x1c` | At an address inside of it |
| `0x10a3c` | At an absolute address |
| `server+0xd9a` | At an offset into a file, in the form that NightCrawler prints. The name can belong to a library as well |
| `parse@3` | At the third visit to the place |

A good snapshot lies as late as possible. Whatever runs before it costs time once, and whatever runs after it costs time in every case. Look for the point where setup ends and the work on your data starts: past option parsing, configuration files and tables, but before the program looks at the first byte of input.

**Find the place.** `nm program` lists the symbols, and `objdump -d program` shows the instructions. A place must be the first byte of an instruction that the program executes. Functions that the compiler inlined have no address of their own, so mark the target with `__attribute__((noinline))` if you can rebuild it. In a program without symbols, use `file+0x…` or an absolute address. The load address never changes between runs.

**Pick the visit.** Programs often call a function during their setup as well. `@n` skips those calls. To learn how often a program reaches a place, ask for far too many visits and read the message:

```text
nightcrawler: the program stopped after 4 of the 99 visits that the snapshot waits for: Exit(0) at pc 0x11966d6 (libc.so.6+0xa76d6)
```

**Stay in front of the input.** With the input in stdin or in a file, the program must reach the snapshot before it uses that input, because all cases share what happened earlier. NightCrawler stops with a message otherwise. An input in memory has no such limit. While the program runs up to such a snapshot, its stdin is empty.

## Step 2: pair it with an input

`--input` takes one of three forms.

### Stdin

`--input stdin` is the default. It suits programs that call `read`, `fgets` or `scanf` after the snapshot. You can combine it with a snapshot of your own, for example to start at the top of a request loop.

### A file

`--input file:<path>` replaces the contents of one file. The path need not exist on the host, and the host's file never changes:

```sh
nightcrawler fuzz --input file:/tmp/image.bin ./server /tmp/image.bin
```

The program sees the input's size through `stat`, `lseek` and `mmap` as well. The default snapshot therefore comes before the first of these calls on the file, not only before the first `read`.

### Memory

A list separated by commas describes an input in memory:

| Part | Effect |
| --- | --- |
| `pointer=<place>` | Stores the address of the input in this place |
| `end=<place>` | Stores the address behind its last byte in this place |
| `length=<place>` | Stores the number of bytes in this place |
| `at=<address>` | Copies the input to this address. Without it, every case gets a new heap block of exactly the right size |
| `zero` | Adds a zero byte behind the input, for functions that expect a string. `length` does not count it |

The list needs `pointer=` or `at=`, and you may repeat `pointer=`, `end=` and `length=` if the program keeps several copies.

A **place** holds a value, so it is an argument, a register or memory:

| Place | Meaning |
| --- | --- |
| `arg0`, `arg1`, … | Arguments of a function, counted from 0. NightCrawler knows the calling convention of each architecture, including arguments on the stack. They are valid at the first instruction of a function only |
| `a0`, `rdi`, `x0`, `r4`, … | A register, by its usual name on the architecture |
| `[address]` | The memory at an address, one pointer wide |
| `[address]:4` | The same with a size of 1, 2, 4 or 8 bytes. Check the type in the source: `int` needs `:4` on every guest |

An **address** can be a number, a symbol, `file+offset`, an argument, a register, or another `[address]`, each with constants added or subtracted. NightCrawler works out all addresses once, at the snapshot. In a shell, put brackets into quotes.

Prefer `pointer=` over `at=`. A block of its own catches the first byte that the program reads or writes too far. `at=` writes into memory that already exists, and three rules apply to it:

- Set `--max-len` to the size of the buffer. A longer input overwrites whatever lies behind it, and the crash that follows is not a bug of the program.
- The bytes behind a short input keep the contents that they had at the snapshot.
- Reads past the input stay unnoticed as long as they stay inside of the buffer.

### Common pairs

| The code expects | Options |
| --- | --- |
| `parse(data, size)` | `--snapshot parse --input pointer=arg0,length=arg1` |
| `parse_price(at, end)` | `--snapshot parse_price --input pointer=arg0,end=arg1` |
| `parse_line(string)` | `--snapshot parse_line --input pointer=arg0,zero` |
| Global variables `packet` and `packet_size` | `--snapshot handle_packet --input 'at=packet,length=[packet_size]:4' --max-len 256` |
| A pointer to a structure with `size` at offset 4 and `data` at offset 8 | `--snapshot process --input 'pointer=[arg0+8],length=[arg0+4]:4'` |
| The same structure behind one more pointer | `--snapshot serve --input 'pointer=[[arg0]+8],length=[[arg0]+4]:4'` |
| A file named on the command line | `--input file:/tmp/in ./program /tmp/in` |
| A buffer that a call has just filled, with the size in the result `a0` (RISC-V) | `--snapshot <address behind the call> --input 'at=buffer,length=a0'`, with the buffer's size as `--max-len` |

The offsets of structure members depend on the architecture. For a program with debug information, `gdb -batch -ex 'ptype /o struct request' program` prints them.

## Step 3: end the case

`--until` names one or more ends, separated by commas. A case always ends when the process exits or crashes, whatever the option says.

| Value | A case ends when |
| --- | --- |
| `exit` | The process ends |
| `return` | The function at the snapshot returns to its caller. This needs a snapshot at the first instruction of a function |
| A place | The program reaches it |

The default is `return` if the input goes to memory and `--snapshot` names a function, and `exit` in all other cases. A snapshot at an address, such as `server+0xd9a`, therefore needs `--until return` if it is the start of a function.

End a case as soon as the interesting work is over. A program that parses a file and then formats a report in its function `render` needs only the first half:

```sh
nightcrawler fuzz --input file:/tmp/image.bin --until render ./program /tmp/image.bin
```

One round of a loop makes a case if the place of the snapshot is also the end:

```sh
nightcrawler fuzz --snapshot handle_packet@9 --until handle_packet \
    --input 'at=packet,length=[packet_size]:4' --max-len 256 ./server
```

Recursion does no harm. NightCrawler compares the stack pointer as well, so an inner call of the same function does not end the case.

## Step 4: check the pair

A wrong harness still runs, but it finds nothing or reports false crashes. Three checks take a minute.

1. **Run one good input.** `run` places what it reads from its own stdin and says where the case starts and ends:

   ```sh
   printf good | nightcrawler run --snapshot parse --input pointer=arg0,length=arg1 ./server
   ```

   ```text
   nightcrawler: the case starts after 132275 instructions at pc 0x100d9a (server+0xd9a)
   nightcrawler: the case ended at pc 0x100b1a (server+0xb1a)
   ```

   A valid input must not crash. If it does, look for a wrong size such as a missing `:4`, or for a structure member that the code also needs.

2. **Watch the coverage.** Start a short session with `--cases 20000`. The corpus and the edges must grow. With seed 1, the correct pair for `parse` ends with 4 corpus entries, 8 edges and one fault. The wrong arguments, `pointer=arg1,length=arg2`, leave the function with its old data: 1 entry, 3 edges and no fault. Without `length=arg1`, the function reads past the end of short inputs and reports three faults, and two of them do not exist in the program.

3. **Replay a crash on the program without NightCrawler,** if its interface allows it. A function may rely on checks that its callers make. A crash that no caller can cause is a fault of the harness and not of the program.

## Replay a crash

Use the same three options with `run`, and pass the saved input on stdin, wherever the harness places it:

```sh
nightcrawler run --snapshot parse --input pointer=arg0,length=arg1 ./server < session/faults/ReadFault-100dc2
```

```text
nightcrawler: the case starts after 132275 instructions at pc 0x100d9a (server+0xd9a)
nightcrawler: ReadFault(VirtAddr(401012)) at pc 0x100dc2 (server+0xdc2)
```

`run` exits with the status that a shell reports for the signal, here 139, and with 0 if the case ended normally.

## Messages

| Message | Cause |
| --- | --- |
| `no file of the guest defines 'name'` | The name has a typing error, the compiler inlined the function, or the program holds no symbols |
| `the program uses its input at pc …, before it reaches the snapshot` | The snapshot lies behind the first read. Choose an earlier place, or put the input into memory |
| `the program stopped before it reached the snapshot` | The program never executes that address. It may lie in the middle of an instruction or on a path that needs other arguments |
| `the program stopped after 4 of the 99 visits …` | The number behind `@` is too large |
| `an input of 4096 bytes does not fit: …` | The address in `at=` is wrong, or the memory behind it is too small. Lower `--max-len` or correct the address |
| `an input in memory needs --snapshot …` | No system call asks for such an input, so NightCrawler cannot choose the place |

## Limits

- **All cases share one snapshot.** A target that needs several states takes one session for each.
- **The snapshot belongs to the session.** NightCrawler does not save it to a file. Every start runs the program up to that point again. For the server above, this takes a few hundredths of a second. If NightCrawler cannot run the program that far, let a debugger save the state instead, as [snapshots.md](snapshots.md) shows.
- **One input per case.** Two buffers, or a file and a buffer, cannot change together.
- **Arguments beyond the pointer and the length keep the values of the call at the snapshot.** Choose the visit whose other arguments suit you.
- **A place that ends the case applies to the whole program.** Nothing ends a case that runs in circles except the instruction limit, `--max-instrs`.

## How it works

`src/harness.rs` parses the options and runs the program up to the snapshot. A place becomes a mark (`Emulator::set_marks`): the front ends end a block in front of it, and every engine leaves its code there with `EmuExit::Arrived`. Marks therefore cost nothing elsewhere. `Placement::place` then writes the input into each copy of the snapshot, for single runs and for all lanes of a group. The tests `harnesses_place_inputs_at_any_snapshot` and `a_harness_that_cannot_work_says_why` in `tests/guest.rs` cover the forms above on all engines.
