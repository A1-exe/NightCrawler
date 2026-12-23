"""Walks the page tables of a stopped machine.

Each function takes `table(address, count, width)`, which returns entries at a
physical address, and the registers by name. It yields start, size, physical
address, and whether the kernel may write to and execute the memory. The physical
address is None if the kernel knows the page, but keeps it somewhere else.
"""

import functools

PAGE = 4096


def walk_x86(table, registers, paged=False):
    """`paged` tells that an entry without the present bit stands for a page in a file."""
    cr3, cr4, efer = registers["cr3"], registers.get("cr4", 0), registers.get("efer", 0)
    present, write, large, frame, never = 1, 2, 0x80, 0x000F_FFFF_FFFF_F000, 1 << 63
    if efer & 0x400:
        levels, shifts, first = 9, [48, 39, 30, 21, 12] if cr4 & 1 << 12 else [39, 30, 21, 12], 512
    elif cr4 & 0x20:
        levels, shifts, first = 9, [30, 21, 12], 4
    else:
        levels, shifts, first, frame, never = 10, [22, 12], 1024, 0xFFFF_F000, 0
    top = shifts[0] + levels

    def walk(root, depth, base, writable, runs):
        shift = shifts[depth]
        for i, entry in enumerate(table(root, first if depth == 0 else 1 << levels, 8 if levels == 9 else 4)):
            start = base + (i << shift)
            if top == 48 and start >> 47 or top == 57 and start >> 56:
                start |= (1 << 64) - (1 << top)
            if not entry & present:
                if paged and entry:
                    yield start, 1 << shift, None, False, False
                continue
            # An entry of the first level under PAE has no permissions
            plain = first == 4 and depth == 0
            may_write, may_run = writable and (plain or bool(entry & write)), runs and not entry & never
            if shift == 12 or entry & large and not plain:
                yield start, 1 << shift, entry & frame & ~((1 << shift) - 1), may_write, may_run
            else:
                yield from walk(entry & frame, depth + 1, start, may_write, may_run)

    root = cr3 & (~31 if first == 4 else ~(PAGE - 1)) & 0x000F_FFFF_FFFF_FFFF
    yield from walk(root, 0, 0, True, True)


def walk_long_descriptors(table, root, bits, granule, base):
    """Tables of AArch64, and of 32-bit ARM with LPAE."""
    width = granule - 3
    levels = -(-(bits - granule) // width)
    frame = (1 << 48) - (1 << granule)

    def walk(root, level, start, writable, runs):
        shift = granule + width * (levels - 1 - level)
        count = 1 << (bits - shift if level == 0 else width)
        for i, entry in enumerate(table(root, count, 8)):
            if not entry & 1:
                continue
            at, last = start + (i << shift), level == levels - 1
            if last and not entry & 2:
                continue
            if not last and entry & 2:
                yield from walk(entry & frame, level + 1, at, writable and not entry >> 62 & 1, runs and not entry >> 59 & 1)
                continue
            # The processor may set the dirty bit itself
            may_write = writable and (not entry & 0x80 or bool(entry >> 51 & 1))
            yield at, 1 << shift, entry & frame & ~((1 << shift) - 1), may_write, runs and not entry >> 53 & 1

    yield from walk(root & ((1 << 48) - 1) & ~1, 0, base, True, True)


def walk_aarch64(table, registers):
    tcr = registers["tcr_el1"]
    for name, size, granule, low in [
        ("ttbr0_el1", tcr & 63, {0: 12, 1: 16, 2: 14}, True),
        ("ttbr1_el1", tcr >> 16 & 63, {2: 12, 3: 16, 1: 14}, False),
    ]:
        shift = granule[(tcr >> 14 if low else tcr >> 30) & 3]
        bits = 64 - size
        # Bit 7 and bit 23 turn a half of the address space off
        if registers.get(name) and not tcr >> (7 if low else 23) & 1:
            yield from walk_long_descriptors(table, registers[name], bits, shift, 0 if low else (1 << 64) - (1 << bits))


def walk_arm(table, registers):
    control = registers.get("ttbcr", 0)
    if control >> 31:
        ttbr0 = registers.get("ttbr0", 0) & 0xFFFF_FFFF | registers.get("ttbr0_hi", 0) << 32
        size0, size1 = control & 7, control >> 16 & 7
        yield from walk_long_descriptors(table, ttbr0, 32 - size0, 12, 0)
        if size1:
            yield from walk_long_descriptors(table, registers.get("ttbr1", 0), 32 - size1, 12, (1 << 32) - (1 << (32 - size1)))
        return
    split = control & 7
    low = table(registers["ttbr0"] & ~((1 << (14 - split)) - 1), 4096 >> split, 4)
    high = table(registers.get("ttbr1", 0) & ~0x3FFF, 4096, 4) if split else low
    for i in range(4096):
        entry, start = low[i] if i < len(low) else high[i], i << 20
        if entry & 2:
            large = entry >> 18 & 1
            yield start, 1 << 20, (entry & 0xFF00_0000 | start & 0xF0_0000) if large else entry & 0xFFF0_0000, not entry >> 15 & 1, not entry >> 4 & 1
        elif entry & 3 == 1:
            for j, page in enumerate(table(entry & ~0x3FF, 256, 4)):
                if page & 2:
                    yield start + (j << 12), PAGE, page & ~0xFFF, not page >> 9 & 1, not page & 1
                elif page & 1:
                    yield start + (j << 12), PAGE, page & 0xFFFF_0000 | (j & 15) << 12, not page >> 9 & 1, not page >> 15 & 1


def walk_riscv(table, registers, wide=True):
    satp = registers["satp"]
    if not wide:
        levels, bits, width, root = 2 if satp >> 31 else 0, 10, 4, (satp & 0x3F_FFFF) << 12
    else:
        levels, bits, width, root = {8: 3, 9: 4, 10: 5}.get(satp >> 60, 0), 9, 8, (satp & (1 << 44) - 1) << 12

    def walk(root, level, base):
        shift = 12 + bits * (levels - 1 - level)
        for i, entry in enumerate(table(root, 1 << bits, width)):
            if not entry & 1:
                continue
            start, target = base + (i << shift), (entry >> 10 & (1 << 44) - 1) << 12
            if entry & 0xE == 0:
                if level + 1 < levels:
                    yield from walk(target, level + 1, start)
                continue
            top = 12 + bits * levels
            if width == 8 and start >> (top - 1):
                start |= (1 << 64) - (1 << top)
            yield start, 1 << shift, target, bool(entry & 4), bool(entry & 8)

    if levels:
        yield from walk(root, 0, 0)


WALKERS = {
    "x86_64": walk_x86, "i386": walk_x86, "aarch64": walk_aarch64, "arm": walk_arm, "riscv64": walk_riscv,
    "riscv32": functools.partial(walk_riscv, wide=False),
}
