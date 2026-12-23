"""Turns a memory dump of Windows into a snapshot for NightCrawler.

    python3 tools/windows_dump.py DUMP DIRECTORY [options]

DUMP is one of two kinds of file:
  - a minidump of a program with its full memory (`.dump /ma` in WinDbg, or
    `procdump -ma`), for x64, x86 and ARM64
  - a dump of the whole machine (`.dump /f` or `.dump /ka` in WinDbg, or the
    MEMORY.DMP of a crash), for x64

Options:
  --thread ID        The thread that the cases continue (default: the one that hit
                     the breakpoint or the exception)
  --registers FILE   Registers that a dump of the machine lacks, such as gs_base:
                     the regs.json that bdump.js writes, or lines `name value`
  --symbols FILE     Names besides the exports of all modules: the output of `x
                     module!*` in WinDbg, or lines in the format of nm
  --all              Save all memory of the machine, not only the pages near the
                     registers
  --fill COMMAND     Run COMMAND, which fuzzes the snapshot, save the pages that it
                     missed, and repeat this until none is missing. A snapshot that
                     exists already stays, apart from the new pages.

docs/snapshots.md shows complete sessions.
"""

import argparse
import bisect
import json
import mmap
import os
import re
import struct
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from page_tables import walk_x86  # noqa: E402
from snapshot_files import PAGE, Kernel, Snapshot, pe_symbols  # noqa: E402

# Longest list of modules that makes sense
MOST_MODULES = 4096


class Problem(Exception):
    """Something that the user has to know."""


class Dump:
    """Common to both kinds: numbers at offsets of the file."""

    def __init__(self, data):
        self.data = data

    def unpack(self, form, offset):
        try:
            return struct.unpack_from("<" + form, self.data, offset)
        except struct.error:
            raise Problem(f"the dump ends before offset {offset:#x}, so it is not complete") from None

    def number(self, offset, size=8):
        return self.unpack({1: "B", 2: "H", 4: "I", 8: "Q"}[size], offset)[0]


# ---- Contexts of processors ----

def x87_registers(control, status, empty, values):
    """The names that gdb gives to the x87 unit. `empty` tells which registers hold nothing."""
    tags = sum(3 << 2 * i for i in range(8) if empty[i])
    pairs = [("fctrl", control), ("fstat", status), ("ftag", tags)]
    return pairs + [(f"st{i}", value & (1 << 80) - 1) for i, value in enumerate(values)]


def context_x64(dump, at):
    pairs = [("mxcsr", dump.number(at + 0x34, 4))]
    pairs += zip(("cs", "ds", "es", "fs", "gs", "ss"), dump.unpack("6H", at + 0x38))
    pairs.append(("eflags", dump.number(at + 0x44, 4)))
    pairs += zip(("dr0", "dr1", "dr2", "dr3", "dr6", "dr7"), dump.unpack("6Q", at + 0x48))
    names = "rax rcx rdx rbx rsp rbp rsi rdi r8 r9 r10 r11 r12 r13 r14 r15 rip".split()
    pairs += zip(names, dump.unpack("17Q", at + 0x78))
    control, status, tags = dump.unpack("HHB", at + 0x100)
    halves = dump.unpack("48Q", at + 0x120)
    wide = [low | high << 64 for low, high in zip(halves[::2], halves[1::2])]
    pairs += x87_registers(control, status, [not tags >> i & 1 for i in range(8)], wide[:8])
    return pairs + [(f"xmm{i}", value) for i, value in enumerate(wide[8:])]


def context_x86(dump, at):
    pairs = [*zip(("dr0", "dr1", "dr2", "dr3", "dr6", "dr7"), dump.unpack("6I", at + 4))]
    control, status, tags = dump.unpack("3I", at + 0x1C)
    values = [int.from_bytes(dump.data[at + 0x38 + 10 * i:at + 0x42 + 10 * i], "little") for i in range(8)]
    pairs += x87_registers(control & 0xFFFF, status & 0xFFFF, [tags >> 2 * i & 3 == 3 for i in range(8)], values)
    names = "gs fs es ds edi esi ebx edx ecx eax ebp eip cs eflags esp ss".split()
    pairs += zip(names, dump.unpack("16I", at + 0x8C))
    # An image of FXSAVE follows
    pairs.append(("mxcsr", dump.number(at + 0xCC + 24, 4)))
    halves = dump.unpack("16Q", at + 0xCC + 160)
    return pairs + [(f"xmm{i}", halves[2 * i] | halves[2 * i + 1] << 64) for i in range(8)]


def context_arm64(dump, at):
    pairs = [("cpsr", dump.number(at + 4, 4))]
    pairs += zip([f"x{i}" for i in range(31)] + ["sp", "pc"], dump.unpack("33Q", at + 8))
    halves = dump.unpack("64Q", at + 0x110)
    pairs += [(f"v{i}", halves[2 * i] | halves[2 * i + 1] << 64) for i in range(32)]
    return pairs + [*zip(("fpcr", "fpsr"), dump.unpack("2I", at + 0x310))]


# By the number of the architecture: its name, the function that reads a context, the
# size of a context, and the name of the program counter
CONTEXTS = {
    0: ("i386", context_x86, 0x2CC, "eip"),
    9: ("x86_64", context_x64, 0x4D0, "rip"),
    12: ("aarch64", context_arm64, 0x390, "pc"),
}


# ---- Dumps of programs ----

THREADS, MODULES, EXCEPTION, SYSTEM, MEMORY_LIST, FULL_MEMORY, MEMORY_INFO = 3, 4, 6, 7, 5, 9, 16
BREAKPOINT = (0x8000_0003, 0x8000_0004, 0x4000_001F, 0x4000_001E)


class UserDump(Dump):
    kind = "user"

    def __init__(self, data):
        super().__init__(data)
        count, directory = self.unpack("II", 8)
        self.streams = {}
        for i in range(count):
            kind, size, at = self.unpack("3I", directory + 12 * i)
            if size and kind:
                self.streams.setdefault(kind, (at, size))
        for kind, name in ((SYSTEM, "system"), (THREADS, "threads"), (MODULES, "modules")):
            if kind not in self.streams:
                raise Problem(f"the dump holds no list of the {name}")
        machine = self.number(self.streams[SYSTEM][0], 2)
        if machine not in CONTEXTS:
            raise Problem(f"architecture {machine} of this dump has no support. x64, x86 and ARM64 do")
        self.arch, self.read_context, self.context_size, self.counter = CONTEXTS[machine]
        self.word = 4 if self.arch == "i386" else 8
        self.memory = self._memory()
        self.starts = [start for start, _, _ in self.memory]
        self.modules = self._modules()

    def _memory(self):
        """Start, size and offset in the file of all saved memory."""
        if FULL_MEMORY not in self.streams:
            raise Problem("the dump holds only parts of the memory. Write it with '.dump /ma' or 'procdump -ma'")
        at, _ = self.streams[FULL_MEMORY]
        count, offset = self.unpack("QQ", at)
        ranges = []
        for i in range(count):
            start, size = self.unpack("QQ", at + 16 + 16 * i)
            ranges.append((start, size, offset))
            offset += size
        if offset > len(self.data):
            raise Problem("the dump ends before its memory does, so it is not complete")
        return sorted(ranges)

    def _modules(self):
        """Start, size and name of every module."""
        at, _ = self.streams[MODULES]
        modules = []
        for i in range(self.number(at, 4)):
            start, size, _, _, name = self.unpack("QIIII", at + 4 + 108 * i)
            length = self.number(name, 4)
            path = self.data[name + 4:name + 4 + length].decode("utf-16-le", "replace")
            modules.append((start, size, path))
        return sorted(modules)

    def read(self, address, size):
        """Bytes at an address, or None if the dump lacks some of them."""
        found = b""
        while len(found) < size:
            at = bisect.bisect_right(self.starts, address) - 1
            if at < 0:
                return None
            start, length, offset = self.memory[at]
            if address >= start + length:
                return None
            piece = min(size - len(found), start + length - address)
            found += self.data[offset + address - start:offset + address - start + piece]
            address += piece
        return found

    def threads(self):
        """Number, address of the environment block, and place of the context of every thread."""
        at, _ = self.streams[THREADS]
        for i in range(self.number(at, 4)):
            number, _, _, _, block, _, _, _, size, context = self.unpack("4IQQ4I", at + 4 + 48 * i)
            if size < self.context_size:
                raise Problem(f"thread {number:#x} has no complete context")
            yield number, block, context

    def registers(self, wanted):
        threads = {number: (block, context) for number, block, context in self.threads()}
        chosen = wanted
        exception = self.streams.get(EXCEPTION)
        code = context = None
        if exception:
            thread, _, code = self.unpack("3I", exception[0])
            size, context = self.unpack("II", exception[0] + 160)
            if chosen is None and thread in threads:
                chosen = thread
            if size < self.context_size or thread != chosen or code in BREAKPOINT:
                context = None
        if chosen is None and len(threads) == 1:
            chosen = next(iter(threads))
        if chosen not in threads:
            lines = [f"  --thread {number:#x}   stands at {self.name(dict(self.read_context(self, at))[self.counter])}"
                     for number, (_, at) in threads.items()]
            what = "the dump does not tell which thread matters" if chosen is None else f"the dump has no thread {chosen:#x}"
            raise Problem(what + ". Choose one of these:\n" + "\n".join(lines))
        block, own = threads[chosen]
        # A program that saves itself after an exception has moved on since then
        pairs = [*self.read_context(self, context or own)]
        if self.arch == "x86_64":
            if any(self.name_of(path).lower() == "wow64cpu" for _, _, path in self.modules):
                raise Problem("this is a 32-bit program seen by a 64-bit debugger. Write the dump with the 32-bit version of the tool")
            pairs += [("fs_base", 0), ("gs_base", block)]
        elif self.arch == "i386":
            # The block starts with a list, and holds its own address
            if self.read(block + 0x18, 4) != struct.pack("<I", block & 0xFFFF_FFFF):
                raise Problem(f"no environment block of a 32-bit thread lies at {block:#x}")
            pairs += [("fs_base", block), ("gs_base", 0)]
        self.block = block
        return pairs

    @staticmethod
    def name_of(path):
        return re.split(r"[\\/]", path)[-1].rsplit(".", 1)[0]

    def name(self, address):
        for start, size, path in self.modules:
            if start <= address < start + size:
                return f"{self.name_of(path)}+{address - start:#x}"
        return f"{address:#x}"

    def file(self, address):
        for start, size, path in self.modules:
            if start <= address < start + size:
                return address - start, re.split(r"[\\/]", path)[-1]
        return None

    def save_memory(self, snapshot):
        for start, size in self._stack():
            snapshot.add(start, bytes(size), "rw-")
        return sum(snapshot.save(self.read, start, size, perms, self.file(start)) for start, size, perms in self._permissions())

    def _permissions(self):
        """Start, size and permissions of the memory that the program may use."""
        if MEMORY_INFO in self.streams:
            at, _ = self.streams[MEMORY_INFO]
            header, entry, count = self.unpack("IIQ", at)
            for i in range(count):
                start, _, _, _, size, state, protection = self.unpack("QQIIQII", at + header + entry * i)
                committed, guard = state == 0x1000, protection & 0x100
                perms = {
                    2: "r--", 4: "rw-", 8: "rw-", 0x10: "r-x", 0x20: "r-x", 0x40: "rwx", 0x80: "rwx",
                }.get(protection & 0xFF)
                if committed and perms and not guard:
                    yield from self._by_module(start, size, perms)
            return
        # Without that list, the headers of the modules tell what may run
        print("windows_dump: the dump holds no permissions, so they follow from the headers of the modules")
        for start, size, _ in self.memory:
            at = start
            while at < start + size:
                end, perms = self._section(at)
                end = min(end, start + size)
                yield at, end - at, perms
                at = end

    def _by_module(self, start, size, perms):
        """The same range, cut where modules start, because each names its own file."""
        cuts = sorted({at for first, length, _ in self.modules for at in (first, first + length) if start < at < start + size})
        for first, last in zip([start, *cuts], [*cuts, start + size]):
            yield first, last - first, perms

    def _section(self, address):
        """The end of the section around an address, and its permissions."""
        after = next((start for start, _, _ in self.modules if start > address), 1 << 64)
        for base, size, _ in self.modules:
            if not base <= address < base + size:
                continue
            header = base + int.from_bytes(self.read(base + 0x3C, 4) or b"", "little")
            fields = self.read(header, 24)
            if not fields or fields[:4] != b"PE\0\0":
                return base + size, "rw-"
            count, optional = struct.unpack_from("<H", fields, 6)[0], struct.unpack_from("<H", fields, 20)[0]
            table = self.read(header + 24 + optional, 40 * count) or b""
            first = base + size
            for i in range(len(table) // 40):
                length, start = struct.unpack_from("<II", table, 40 * i + 8)
                flags, = struct.unpack_from("<I", table, 40 * i + 36)
                start += base
                end = start + (length + PAGE - 1) // PAGE * PAGE
                if start <= address < end:
                    return end, "r" + "-w"[flags >> 31] + "-x"[flags >> 29 & 1]
                if start > address:
                    first = min(first, start)
            return first, "r--"
        return after, "rw-"

    def _stack(self):
        """The part of the stack that Windows would add when the thread needs it."""
        wide = self.word == 8
        base = getattr(self, "block", 0)
        limit = self.read(base + (0x10 if wide else 8), self.word)
        reserved = self.read(base + (0x1478 if wide else 0xE0C), self.word)
        if not limit or not reserved:
            return []
        limit, reserved = (int.from_bytes(field, "little") for field in (limit, reserved))
        # The lowest page never belongs to the thread. A stack takes 1 MiB in most
        # programs, and no more than 1 GiB in any.
        if not reserved or not reserved + PAGE < limit <= reserved + (1 << 30) or limit % PAGE or reserved % PAGE:
            return []
        return [(reserved + PAGE, limit - reserved - PAGE)]


# ---- Dumps of the machine ----

class KernelDump(Dump):
    arch, word = "x86_64", 8

    def __init__(self, data):
        super().__init__(data)
        machine = self.number(0x30, 4)
        if machine != 0x8664:
            raise Problem(f"machine {machine:#x} of this dump has no support. Only x64 does")
        self.runs = self._runs()
        self.starts = [first for first, _, _ in self.runs]
        self.values = {}
        self.tables = {}
        self.block = 0

    def _runs(self):
        """First page, number of pages, and offset in the file of all saved memory."""
        kind = self.number(0xF98, 4)
        if kind == 1:
            pairs = [self.unpack("QQ", 0x98 + 16 * i) for i in range(self.number(0x88, 4))]
            offset = 0x2000
        elif kind in (2, 5, 6) and self.data[0x2000:0x2008] in (b"SDMPDUMP", b"FDMPDUMP"):
            offset, _, pages = self.unpack("3Q", 0x2020)
            pairs = self._bits(self.data[0x2038:0x2038 + (pages + 7) // 8])
        elif self.data[0x2004:0x200C] == b"RDMPDUMP":
            size, offset = self.unpack("QQ", 0x2010)
            left = self.number(0x2028) if kind == 10 else None
            pairs = []
            for at in range(0x2030, 0x2030 + size, 16):
                first, count = self.unpack("QQ", at)
                if left == 0 or not first:
                    break
                pairs.append((first, count))
                left = left and left - count
        else:
            raise Problem(f"this dump has type {kind}, which holds too little memory. Write it with '.dump /f'")
        runs = []
        for first, count in pairs:
            runs.append((first, count, offset))
            offset += count * PAGE
        if offset > len(self.data):
            raise Problem("the dump ends before its memory does, so it is not complete")
        return sorted(runs)

    @staticmethod
    def _bits(bitmap):
        """Ranges of the bits that are set."""
        ranges, start = [], None
        for i, byte in enumerate(bitmap + b"\0"):
            # Most bytes continue what the last one did
            if byte == (0 if start is None else 0xFF):
                continue
            for bit in range(8 * i, 8 * i + 8):
                if byte >> bit % 8 & 1:
                    start = bit if start is None else start
                elif start is not None:
                    ranges.append((start, bit - start))
                    start = None
        return ranges

    def physical(self, address):
        """The page at a physical address, or None."""
        page = address // PAGE
        at = bisect.bisect_right(self.starts, page) - 1
        if at < 0 or page >= self.runs[at][0] + self.runs[at][1]:
            return None
        offset = self.runs[at][2] + (page - self.runs[at][0]) * PAGE
        return self.data[offset:offset + PAGE]

    def table(self, address, count, width):
        base = address & ~(PAGE - 1)
        if base not in self.tables:
            self.tables[base] = struct.unpack("<512Q", self.physical(base) or bytes(PAGE))
        return self.tables[base]

    def translate(self, address):
        """The physical address behind a virtual one, or None."""
        entry = self.values["cr3"]
        for shift in (48, 39, 30, 21, 12) if self.values["cr4"] & 1 << 12 else (39, 30, 21, 12):
            entry = self.table(entry & 0x000F_FFFF_FFFF_F000, 512, 8)[address >> shift & 511]
            if not entry & 1:
                return None
            if shift == 12 or shift <= 30 and entry & 0x80:
                low = (1 << shift) - 1
                return entry & 0x000F_FFFF_FFFF_F000 & ~low | address & low
        return None

    def read(self, address, size):
        found = b""
        while len(found) < size:
            at = (address + len(found)) & (1 << 64) - 1
            physical = self.translate(at)
            page = None if physical is None else self.physical(physical)
            if page is None:
                return None
            found += page[at % PAGE:][:size - len(found)]
        return found

    def registers(self, wanted):
        if wanted is not None:
            raise Problem("--thread belongs to dumps of programs")
        # The context that the debugger or the crash left in the header
        pairs = [*context_x64(self, 0x348), ("cr3", self.number(0x10))]
        return pairs

    def settle(self, registers):
        """Learn the control registers that the page tables need."""
        self.values = {"cr3": 0, "cr4": 0, "efer": 0x500, **registers}
        self.values["cr3"] &= 0x000F_FFFF_FFFF_F000
        code = self.values.get("rip", 0)
        self.kind = "kernel" if code >> 63 else "user"
        self.modules = [*self._modules()]

    def _modules(self):
        """Start, size and name of every module, from the lists of the kernel and the process."""
        heads = [self.number(0x20)]
        if self.kind == "user":
            # The block of the thread leads to that of the process, and this to the loader
            loader = self._follow(self.values.get("gs_base", 0) + 0x60, 0x18)
            heads.append(loader and loader + 0x10)
        for head in filter(None, heads):
            at = self._follow(head)
            for _ in range(MOST_MODULES):
                entry = self.read(at, 0x68) if at and at != head else None
                if not entry:
                    break
                start, _, size = struct.unpack_from("<QQI", entry, 0x30)
                length, _, _, name = struct.unpack_from("<HHIQ", entry, 0x58)
                yield start, size, (self.read(name, length) or b"").decode("utf-16-le", "replace")
                at = struct.unpack_from("<Q", entry)[0]

    def _follow(self, address, *offsets):
        """The pointer at an address, or the one that a chain of pointers leads to."""
        value = self.read(address, 8)
        for offset in offsets:
            value = value and self.read(int.from_bytes(value, "little") + offset, 8)
        return int.from_bytes(value, "little") if value else 0

    name_of = staticmethod(UserDump.name_of)

    def kernel(self, snapshot):
        ranges = []
        for start, size, target, writable, runs in walk_x86(self.table, self.values, paged=True):
            # Code of a program cannot reach the memory of the kernel
            if self.kind == "user" and start >> 63:
                continue
            present = target is not None
            entry = (start, size, "r" + "-w"[writable or not present] + "-x"[runs], present)
            last = ranges[-1] if ranges else None
            if last and last[0] + last[1] == start and last[2:] == entry[2:]:
                ranges[-1] = (last[0], last[1] + size, *last[2:])
            else:
                ranges.append(entry)
        if not ranges:
            raise Problem(f"no page tables lie at {self.values['cr3']:#x}")
        return Kernel(snapshot, self.read, ranges)


def open_dump(path):
    with open(path, "rb") as file:
        data = mmap.mmap(file.fileno(), 0, access=mmap.ACCESS_READ)
    if data[:4] == b"MDMP":
        return UserDump(data)
    if data[:8] == b"PAGEDU64":
        return KernelDump(data)
    if data[:8] == b"PAGEDUMP":
        raise Problem("a dump of a 32-bit machine has no support")
    raise Problem("this file is neither a minidump nor a dump of the machine")


# ---- Files next to the dump ----

def number(value):
    return value if isinstance(value, int) else int(value, 0)


def read_registers(path):
    """Pairs of name and value from regs.json of bdump.js, or from lines `name value`."""
    with open(path) as file:
        text = file.read()
    if not text.lstrip().startswith("{"):
        words = [line.split("#")[0].split() for line in text.splitlines()]
        return [(pair[0].lower(), int(pair[1].replace("`", ""), 16 if "`" in pair[1] else 0)) for pair in words if len(pair) == 2]
    given = json.loads(text)
    pairs = []
    names = {"rflags": "eflags", "kernel_gs_base": "k_gs_base"}
    plain = "rip rflags cr0 cr2 cr3 cr4 cr8 xcr0 dr0 dr1 dr2 dr3 dr6 dr7 mxcsr efer tsc tsc_aux kernel_gs_base".split()
    for name in "rax rbx rcx rdx rsi rdi rsp rbp r8 r9 r10 r11 r12 r13 r14 r15".split() + plain:
        if given.get(name) is not None:
            pairs.append((names.get(name, name), number(given[name])))
    models = {"apic_base": 0x1B, "sysenter_cs": 0x174, "sysenter_esp": 0x175, "sysenter_eip": 0x176, "pat": 0x277,
              "star": 0xC000_0081, "lstar": 0xC000_0082, "cstar": 0xC000_0083, "sfmask": 0xC000_0084}
    pairs += [(f"msr_{at:x}", number(given[name])) for name, at in models.items() if given.get(name) is not None]
    for name in ("es", "cs", "ss", "ds", "fs", "gs"):
        segment = given.get(name) or {}
        if segment.get("selector") is not None:
            pairs.append((name, number(segment["selector"])))
        if name in ("fs", "gs") and segment.get("base") is not None:
            pairs.append((name + "_base", number(segment["base"])))
    return pairs


def read_symbols(path):
    """Pairs of address and name from the output of WinDbg, or from the format of nm."""
    symbols = []
    with open(path, errors="replace") as lines:
        for line in lines:
            # WinDbg writes 00007ff6`12345678 module!name (type), with flags in between
            found = re.match(r"\s*([0-9a-fA-F]{8})`([0-9a-fA-F]{8})\s+(?:(?:prv|pub|inline)\s+\S+\s+)*(\S+!\S+)", line)
            if found:
                symbols.append((int(found[1] + found[2], 16), found[3]))
                continue
            found = re.match(r"\s*(?:0x)?([0-9a-fA-F]{8,16})\s+(?:[a-zA-Z]\s+)?(\S+)", line)
            if found:
                symbols.append((int(found[1], 16), found[2]))
    if not symbols:
        raise Problem(f"{path} holds no names")
    return symbols


def module_symbols(dump):
    """The start of every module, and what it exports, as module!name."""
    symbols = []
    for start, _, path in dump.modules:
        # Places such as module+0x10 need a name without signs
        module = re.sub(r"\W", "_", dump.name_of(path))
        if not module or not start:
            continue
        symbols.append((start, module))
        symbols += [(address, f"{module}!{name}") for address, name in pe_symbols(dump.read, start, imports=False)]
    return symbols


# ---- Work ----

def convert(options):
    dump = open_dump(options.dump)
    registers = dict(dump.registers(options.thread))
    if options.registers:
        registers.update(read_registers(options.registers))
    whole = isinstance(dump, KernelDump)
    if whole:
        dump.settle(registers)
    exists = os.path.exists(os.path.join(options.directory, "registers"))
    extend = options.fill and exists
    snapshot = Snapshot(options.directory, new=not extend)
    memory = dump.kernel(snapshot) if whole else None

    if not extend:
        saved = 0
        if whole:
            memory.list_all()
            saved = memory.save_all() if options.all else memory.save_near(registers)
        else:
            saved = dump.save_memory(snapshot)
        snapshot.write_registers(registers.items())
        symbols = module_symbols(dump) + (read_symbols(options.symbols) if options.symbols else [])
        if symbols:
            snapshot.write_symbols(symbols)
        kept = "" if snapshot.write_target([
            f"arch    {dump.arch}", f"kind    {dump.kind}", "system  windows",
            "# The input and the end of a case (docs/snapshots.md):", "# input   pointer=arg0,length=arg1", "# until   return",
        ]) else ", and kept the file 'target'"
        place = registers[{"i386": "eip", "aarch64": "pc"}.get(dump.arch, "rip")]
        modules = [f"{dump.name_of(path)}+{place - start:#x}" for start, size, path in dump.modules if start <= place < start + size]
        print(f"windows_dump: saved {saved >> 10} KiB and {len(symbols)} names in {options.directory}{kept}")
        print(f"windows_dump: cases start at {place:#x}{f' ({modules[0]})' if modules else ''}")
        if dump.arch != "aarch64" and dump.read(place, 1) == b"\xCC":
            print("windows_dump: a breakpoint stands there. Remove it in the debugger before you write the dump")
        if whole and "gs_base" not in registers:
            print("windows_dump: the dump lacks gs_base, which most functions of the kernel need. Give it with --registers")
    if options.fill:
        if not whole:
            raise Problem("--fill belongs to dumps of the machine. A dump of a program holds all of its memory")
        total, lost = memory.fill(options.fill)
        if lost:
            print(f"windows_dump: the dump lacks these pages: {', '.join(f'{page:#x}' for page in lost)}")
        print(f"windows_dump: added {total >> 10} KiB")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter, usage=argparse.SUPPRESS, add_help=True)
    parser.add_argument("dump", help=argparse.SUPPRESS)
    parser.add_argument("directory", help=argparse.SUPPRESS)
    parser.add_argument("--thread", type=lambda text: int(text, 0), help=argparse.SUPPRESS)
    for name in ("--registers", "--symbols", "--fill"):
        parser.add_argument(name, help=argparse.SUPPRESS)
    parser.add_argument("--all", action="store_true", help=argparse.SUPPRESS)
    try:
        convert(parser.parse_args())
    except (Problem, OSError, ValueError) as problem:
        sys.exit(f"windows_dump: {problem}")


if __name__ == "__main__":
    main()
