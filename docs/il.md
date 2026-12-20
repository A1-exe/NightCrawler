# The intermediate language

This document specifies the language between the front ends and the engines. Status: draft. Nothing implements it yet, and the first milestone in [roadmap.md](roadmap.md) will turn it into `src/il/`.

## Principles

1. **Every operation has a defined result for every input.** Engines must agree bit for bit, so the language contains no undefined behaviour.
2. **Blocks contain straight-line code.** Control enters at the top and leaves through exits. No block contains a loop or a join.
3. **Side effects stand alone and carry a guard.** An operation that can fault never hides inside another one.
4. **The language never mentions lanes.** Each operation acts on one virtual machine. The vector engine applies it to all of them.

The last two principles make vectorization possible. A guard turns into a lane mask, and a pure operation may run for idle lanes because its result harms nobody.

## Blocks

A block holds the translation of consecutive guest instructions. Its key consists of the guest address and a mode, since the same bytes can mean different things:

| Architecture | Mode |
| --- | --- |
| ARM | ARM or Thumb, and the state of an IT block |
| MIPS | MIPS32, MIPS16 or microMIPS |
| x86 | 16, 32 or 64 bits |
| RISC-V | Vector length and element type, once vector instructions leave the helpers |

A block ends after a branch, at a page boundary or after 64 guest instructions.

## Values

Each operation defines one value, and nothing ever changes it. A value belongs to its block and has a width of 1, 8, 16, 32 or 64 bits. The language says nothing about bits above the width. Each engine decides whether to keep them clean, because the cheapest choice differs between scalar and vector registers.

Wider guest registers occupy several values. An addition of two 128-bit vectors becomes two packed additions of 64 bits. This limit matches the 64-bit lanes of the vector engine, so one packed instruction of the host serves all lanes.

## Guest state

Registers live in numbered 64-bit slots that outlast the block:

| Operation | Meaning |
| --- | --- |
| `get slot` | Read a slot |
| `set slot, v` | Write a slot |

A front end maps narrow and overlapping registers onto slots itself. Writing `AL` on x86 reads the slot of `RAX`, inserts eight bits and writes it back. Condition flags get one slot each with a value of 0 or 1. Most flags never matter, and the pass that removes dead writes drops their computation.

## Operations

`W` stands for the width. Binary operations take operands of equal width.

### Integers

| Operation | Result |
| --- | --- |
| `const.W n` | A constant |
| `add.W` `sub.W` `mul.W` | The low `W` bits |
| `mulhu.W` `mulhs.W` `mulhsu.W` | The high `W` bits of the product |
| `divu.W` `divs.W` | Quotient rounded toward zero. Division by zero gives all ones, and signed overflow gives the dividend |
| `remu.W` `rems.W` | Remainder. Division by zero gives the dividend, and signed overflow gives zero |
| `and.W` `or.W` `xor.W` `not.W` | Bitwise result |
| `shl.W` `shr.W` `sar.W` | Shift. An amount of `W` or more gives zero, or copies of the sign bit for `sar` |
| `rotl.W` `rotr.W` | Rotation by the amount modulo `W` |
| `clz.W` `ctz.W` `popcnt.W` | Bit counts. `clz` and `ctz` of zero give `W` |
| `bswap.W` `bitrev.W` | Reversed bytes or bits |
| `clmul.64` `clmulh.64` | Product without carries, low and high half |

Guests disagree about division by zero and large shifts. RISC-V's division rules match the table. An ARM front end selects zero instead, and an x86 front end places a guarded trap before the division. Likewise, a front end masks the shift amount where its processor does.

### Comparison, selection and width

| Operation | Result |
| --- | --- |
| `cmp.eq.W` `cmp.ne.W` `cmp.ltu.W` `cmp.lts.W` `cmp.leu.W` `cmp.les.W` | One bit |
| `select.W c, a, b` | `a` if `c` is 1, otherwise `b` |
| `zext.W v` `sext.W v` `trunc.W v` | Changed width |
| `extract.W v, n` | `W` bits of `v` from bit `n` |
| `insert.W v, x, n` | `v` with `x` placed at bit `n` |

### Packed operations

These treat a 64-bit value as elements of `E` bits: 8, 16 or 32.

| Operation | Result |
| --- | --- |
| `p.add.E` `p.sub.E` `p.mul.E` `p.avg.E` | Elementwise arithmetic |
| `p.addus.E` `p.addss.E` `p.subus.E` `p.subss.E` | The same with saturation |
| `p.minu.E` `p.mins.E` `p.maxu.E` `p.maxs.E` | Minimum and maximum |
| `p.eq.E` `p.gts.E` `p.gtu.E` | All ones or all zeros in each element |
| `p.shl.E` `p.shr.E` `p.sar.E` | Shift of every element by one amount |
| `p.zip.E` `p.unzip.E` `p.narrow.E` | Moves between elements of two values |
| `p.table lo, hi, i` | Each byte of `i` selects one of 16 bytes |

### Floating point

| Operation | Result |
| --- | --- |
| `f.add.F` `f.sub.F` `f.mul.F` `f.div.F` `f.sqrt.F` `f.fma.F` | Arithmetic for `F` = 32 or 64, with a rounding mode |
| `f.eq.F` `f.lt.F` `f.le.F` | One bit |
| `f.toint` `f.fromint` `f.convert` | Conversions with a rounding mode |

Operands and results are ordinary values that hold the bits of the number. The rounding mode is a constant, or a value if the guest selects it at run time.

Processors differ when the result is not a number. Each architecture therefore names its policy: RISC-V's canonical NaN, x86's first operand, or ARM's configurable rule. Engines compute with host instructions and call a helper only if a result is NaN, which keeps the common path fast.

Other formats, among them half precision, x87's 80 bits and quad precision, go through helpers.

## Side effects

Each operation here takes an optional guard, a one-bit value. Nothing happens if the guard is 0, and a guarded load then returns zero.

| Operation | Effect |
| --- | --- |
| `load.W.e addr` | Read memory in byte order `e`, which is `le` or `be`. Faults unless every byte allows reading |
| `store.W.e addr, v` | Write memory. Faults unless every byte allows writing |
| `trap kind` | Stop with a fault, such as a breakpoint, a misaligned access or a division error |
| `call helper, args` | Run a Rust function |

Loads and stores accept any alignment. A front end whose processor rejects misaligned accesses adds a guarded `trap`.

Guest threads take turns on one host thread, and switches happen only between blocks. Atomic instructions thus need nothing beyond an ordinary load and store in one block. A store-conditional compares the reservation, which lives in slots, and guards its store with the result.

## Instructions and precise faults

`insn address, length` marks the start of each guest instruction. Every engine uses these marks to count instructions and to find the program counter after a fault.

One rule binds all front ends:

> Within an instruction, no `set` may precede an operation that can fault.

A fault then leaves all registers as they were, and the guest can repeat the instruction. An instruction with several stores, such as ARM's `stm`, may have written part of its data by then. Repeating it writes the same bytes again, which the rule permits. The verifier rejects blocks that break the rule.

MIPS executes the instruction after a branch before the branch takes effect. The front end treats such a pair as one instruction: it evaluates the condition, emits the second instruction and then branches.

## Exits

| Exit | Meaning |
| --- | --- |
| `jump address` | Continue at a constant address |
| `branch c, taken, next` | Choose between two constant addresses |
| `jumpreg v` | Continue at a computed address |
| `exit_if c, address` | Leave from the middle of the block |
| `syscall` | Hand control to the guest kernel |

An instruction that repeats itself, such as x86's `rep movsb`, becomes a block that performs one step and jumps to its own address. Front ends that receive P-code turn its short forward jumps into guards, and its backward jumps into such repeating blocks.

## Helpers

A helper is a Rust function for work that the language cannot express. Its declaration lists the slots it reads, the slots it writes and whether it accesses memory:

```rust
pub struct Helper {
    pub name: &'static str,
    pub reads: &'static [SlotRange],
    pub writes: &'static [SlotRange],
    pub memory: bool,
    pub run: fn(&mut LaneView, args: &[u64]) -> Result<u64, EmuExit>,
}
```

Engines use the lists to save exactly the registers that the helper needs. `LaneView` gives access to the registers and memory of one lane, and the vector engine calls the function once for each active lane. An entire instruction set can therefore start out on helpers. Profiles then show which instructions deserve a translation into IL.

## Passes

Instrumentation is a transformation of the IL, so each pass works for every guest and every engine. Passes run in this order:

1. **Coverage:** Record the edge at each `branch` and `jumpreg`. The map keeps the hash that `src/coverage.rs` defines.
2. **Comparisons:** On request, record the operands of `cmp`, `sub` and `xor`.
3. **Undefined bits:** Give each value a shadow value with the rules of `src/taint.rs`, and check it at branches, addresses, system calls and helpers.
4. **Cleanup:** Forward slots to later reads, fold constants, and remove dead writes and unused values.

Undefined bits are rare, so each block gets two versions on demand. The plain version runs while no register holds an undefined bit. A load of undefined memory switches to the other one.

## Text form

Tests and debug output use a readable form with one operation per line. The four examples below show how each architecture's peculiarities look in it.

RISC-V, `ld a5, 8(a0)` followed by `bne a5, a4, 0x10c0`:

```text
block 0x10a4
  insn 0x10a4, 2
    v0 = get x10
    v1 = const.64 8
    v2 = add.64 v0, v1
    v3 = load.64.le v2
    set x15, v3
  insn 0x10a6, 4
    v4 = get x14
    v5 = cmp.ne.64 v3, v4
    branch v5, 0x10c0, 0x10aa
```

x86-64, `add dword [rax], ecx`. The store precedes the flags because it may fault:

```text
  insn 0x401000, 2
    v0 = get rax
    v1 = load.32.le v0
    v2 = get rcx
    v3 = trunc.32 v2
    v4 = add.32 v1, v3
    store.32.le v0, v4
    v5 = cmp.ltu.32 v4, v1
    set cf, v5
    ...                       ; zf, sf, of, pf and af follow the same way
```

ARM, `ldrne r0, [r1]`. The condition guards the load and selects the result:

```text
  insn 0x8000, 4
    v0 = get zf
    v1 = const.1 1
    v2 = xor.1 v0, v1
    v3 = get r1
    v4 = load.32.le v3 if v2
    v5 = get r0
    v6 = zext.64 v4
    v7 = select.64 v2, v6, v5
    set r0, v7
```

Big-endian MIPS, `beq a0, zero, 0x420` with `lw t0, 4(sp)` in its delay slot:

```text
  insn 0x400, 8
    v0 = get a0
    v1 = const.64 0
    v2 = cmp.eq.64 v0, v1
    v3 = get sp
    v4 = const.64 4
    v5 = add.64 v3, v4
    v6 = load.32.be v5
    v7 = sext.64 v6
    set t0, v7
    branch v2, 0x420, 0x408
```

## Verifier

Debug builds check each block after every pass. The verifier rejects:

- a value that an operation uses before its definition,
- operands of the wrong width,
- a `set` before an operation of the same instruction that can fault,
- a block without a final exit, or with code behind it,
- a helper call whose arguments do not match its declaration.
