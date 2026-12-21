# The intermediate language

Front ends translate guest instructions into this language, and the engines run it: the interpreter in `src/il/interp.rs` and the JIT in `src/jit/`. `src/il/mod.rs` defines it, and this document explains its rules and the second tier that comes next.

## Principles

1. **Every operation has one result for every input.** The interpreter and the JIT must agree bit for bit, so the language leaves nothing undefined.
2. **A block runs straight through.** Control enters at the top and leaves through its exits. Loops and joins exist only between blocks.
3. **Operations that can fault stand alone.** A load never hides inside an addition, so a fault always points at one operation.
4. **The language never mentions lanes.** Each operation acts on one virtual machine.

## Blocks

A block holds up to 64 consecutive guest instructions. It ends after a jump, at a loop back to one of its own instructions, or where the next instruction cannot be read.

Its key consists of the guest address and a decoder mode, since the same bytes can mean different things:

| Architecture | Decoder mode |
| --- | --- |
| RISC-V | Vector length and element type |
| 32-bit ARM | Thumb, the state of an IT block, and default-NaN mode |
| AArch64 | Default-NaN mode |
| MIPS | 64-bit floating-point registers, and the NaN encoding of 2008 |

A mode that only a helper can change, such as default-NaN mode, needs no work in translated code: the helper leaves it, and the engine picks the code for the new mode.

## Values

The position of an operation names its value, and nothing ever changes a value. Values hold 64 bits, and an operation of `w` bits leaves zeros above them. Wider guest registers occupy several values, so a 128-bit vector becomes two packed operations of 64 bits.

## Guest state

Registers live in numbered 64-bit slots that `src/state.rs` lists. `Get` reads a slot and `Set` writes one. Condition flags stay lazy: a slot holds the kind of the last operation, others hold its operands, and a block computes a flag only where an instruction reads it.

## Operations

| Group | Operations |
| --- | --- |
| Integers | `Add` `Sub` `Mul` `MulHU` `MulHS` `DivU` `DivS` `RemU` `RemS` `And` `Or` `Xor` `Shl` `Shr` `Sar` `Ror` `Clz` `Ctz` `Popcnt` `Bswap` `Zext` `Sext` |
| Comparison and choice | `Eq` `Ne` `LtU` `LeU` `LtS` `LeS` give 0 or 1. `Select` picks one of two values |
| Packed | `PAdd` `PSub` `PMul` `PEq` `PGtS` `PMinU` `PMaxU` `PMinS` `PMaxS` `PShl` `PShr` `PSar` `PMask` `PZipLow` `PZipHigh` on elements of 8, 16 or 32 bits |
| Floating point | `FAdd` `FSub` `FMul` `FDiv` `FSqrt` `FMa` `FEq` `FLt` `FLe` `FUnordered` `FConvert` `FFromInt` `FToInt`, and pairs of single numbers |
| Calls | `Call` runs a Rust function of three arguments that has no effect besides its result |

Guests disagree about division by zero and large shifts. The language picks one rule, and each front end adds what its processor does differently. A division by zero gives all ones as RISC-V does, for example, and the ARM front ends select zero instead.

Results that are no number differ as well. Each floating-point operation names a rule: the host's, RISC-V's canonical NaN, ARM's first signaling operand, or the default NaN of older MIPS processors. The JIT computes with host instructions and calls Rust code only when a result is NaN.

## Side effects

| Operation | Effect |
| --- | --- |
| `Load` | Reads memory. Faults unless every byte allows reading |
| `Store` | Writes memory. Faults unless every byte allows writing |
| `Forget` | The stack pointer moved down, so the bytes below it lose their contents. `imm` leaves out the words at either end that the block overwrites before anything reads them |
| `Helper` | Runs a Rust function on the registers and memory |
| `Trap` | Stops with a fault if its operand is not zero |
| `Require` | Reports a decision that depends on undefined bits |

Some string functions read whole words or vectors that reach past the end of their data. A load may say so in its `imm` field: a vector piece accepts bytes behind an allocation, and `PARTIAL` marks a word of which the instruction uses only some bytes, as MIPS's `LWL` does.

## Precise faults

One rule binds all front ends: within an instruction, no register changes before an operation that can fault. The builder enforces it. It holds back every `Set` of an instruction until the instruction ends, or until an exit forces the writes out.

A fault therefore finds the registers as they were before the instruction, and the guest can repeat it. An instruction with several stores, such as ARM's `STM`, may have written part of its data by then. Repeating it writes the same bytes again.

`Require` follows the same idea. It stands before the register writes of an instruction, so a report about undefined bits leaves the instruction unfinished, and the guest repeats it after the report.

## Exits

| Exit | Meaning |
| --- | --- |
| `Branch` | Continue at a constant address if the operand is not zero. The coverage map sees both ways |
| `Leave` | The same without coverage, for conditions inside an instruction. It may name a new decoder mode |
| `Jump` | Continue at a constant address in a given mode |
| `JumpTo` | Continue at a computed address |
| `Exit` | Stop for a system call, a breakpoint or another reason. The JIT serves a call of an allocation function itself and goes on at the return address |

A conditional ARM instruction that only computes registers needs no exit: the block selects between the old and the new values. Other conditional instructions leave the block when their condition fails.

## Helpers

A helper is a Rust function for work that the language cannot express. Its declaration lists the slots it reads and writes, and the slots that form addresses. Engines write back the registers that it reads and forget those that it writes. Profiles show which helpers run often, and those deserve a translation into the language.

A call costs about 23 nanoseconds even when the work itself takes none. In a loop of 20 million `orc.b` instructions, 8 nanoseconds of each call went to the call site and the saved host registers, 2.5 to decoding, and 13 to `run_helper` and the functions below it. `orc.b` has since become a packed comparison with zero, and the loop runs seven times as fast. `run_helper` also gained a short path for the case without undefined bits, which brought a loop of `frrm` from 21.5 to 18 nanoseconds per call.

`src/heap.rs` serves `malloc`, `free` and the other allocation functions through helpers as well, so translated code handles them without a full exit.

The vector instructions that glibc's string functions use still run as helpers on RISC-V. A translation needs room for the 32 vector registers, 64 more slots, while helper declarations, block summaries and the masks of undefined bits all hold the 128 existing slots in one `u128`. The C library from `tests/rv64gc_sysroot.sh` contains no vector instructions, so the baseline of [roadmap.md](roadmap.md) cannot gain from wider masks, and they stay as they are.

## Undefined bits

`src/il/taint.rs` gives every value a second value with its undefined bits. The rules stay exact for copies and bit manipulation, and turn pessimistic for multiplication and the like. A report appears once such a bit decides a branch, an address, an allocation size or a system call.

The interpreter follows these bits. Translated code keeps running while registers hold some, as long as it reads none of them. A host slot tells each block that undefined bits exist, and two more hold a copy of the mask of affected registers. A block that starts first clears the registers that the previous block wrote: a table per block lists them for each count of finished instructions. It then tests its own register mask against the copy. If they overlap, the interpreter runs the block, and otherwise the block goes on and its writes count as defined. Rust brings its own record up to date from the copy whenever control returns to it, at exits and in helpers.

## Graphs

Step 3 of [roadmap.md](roadmap.md) adds graphs as a second tier. Blocks stay for code that runs a few times, and a block that runs often becomes part of a graph.

**Shape.** A graph holds blocks with branches, joins and loops between them. Its blocks need not start at guest addresses, so repeated instructions and instrumentation can use internal loops. A call ends the graph and its return address starts another one. Only small callees, under a fixed limit, join the graph of their caller.

**Registers.** Guest registers stay in host registers across blocks and loop back edges. The first version propagates values along the dominator tree, and the second adds block parameters at loop heads. Spilling exists from the first version on: the value whose next use lies farthest away goes to memory. Tests cover values that live across a back edge.

**Exits.** Every exit carries the list of guest registers that it must write back. Tests check faults, system calls and helpers in the middle of a graph for stale registers.

**Passes.** Each pass stays small, and the passes repeat until nothing changes. Tables indexed by number replace hash maps. Debug builds validate each graph after every pass.

**Checks.** `--engine verify` compares optimized and unoptimized graphs at every exit. `--profile on` reports the time of lifting, optimizing, register allocation and emission, because a short Lua script spends 77 of its 120 milliseconds on translation.
