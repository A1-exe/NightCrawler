"""Checks tools/windows_dump.py without Windows.

    python3 tests/windows_dump.py NIGHTCRAWLER

This builds a small program and a small driver in memory, writes them as minidumps
and as dumps of a machine, converts each, and fuzzes the snapshots. Both hold the
same two mistakes, which every session has to find.
"""

import json
import os
import struct
import subprocess
import sys
import tempfile

PAGE = 4096
TOOLS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "tools")

# int parse(const unsigned char *data, size_t size)
#
# Return unless the size is at least 3, the first byte is 'W', and the block of the
# thread holds its own address. Allocate 16 bytes, write to the byte whose number is
# data[1], free the block, and report an error if data[2] is '!'. The functions of
# the other module lie 1 MiB above, at the offsets 0, 16 and 32 of its code.
CODE = {
    "x86_64": "53564883ec284889cb31c04883fa037247803b57754265488b34253000000065483b7030753231c9ba1000000041b810000000e8c8ff0f000f"
              "b64b01c60408014889c131d24989c0e8c3ff0f00807b02217505e8c8ff0f004883c4285e5bc3",
    "i386": "538b5c240831c0837c240c03723a803b577535648b0d18000000643b481875286a106a006a00e8d5ff0f000fb64b01c6040801506a006a00e8"
            "d3ff0f00807b02217505e8d8ff0f005bc3",
    "aarch64": "fd7bbea9f30b00f9f30300aa3f0c00f143020054620240395f5c0171e1010054431a40f97f0012eb81010054020280d2f4ff039461064039"
               "2200805202682138e20300aaf3ff0394620a40395f84007141000054f3ff0394f30b40f9fd7bc2a8c0035fd6",
}
# Numbers of the architecture in images and in dumps
MACHINES = {"x86_64": (0x8664, 9), "i386": (0x14C, 0), "aarch64": (0xAA64, 12)}
OTHER = 0x10_0000


def image(arch, code, exports):
    """A Windows image as the loader leaves it: headers, code, and the exported names."""
    wide = arch != "i386"
    header = bytearray(PAGE)
    header[:2] = b"MZ"
    struct.pack_into("<I", header, 0x3C, 0x80)
    optional = (112 if wide else 96) + 128
    struct.pack_into("<4sHHIIIHH", header, 0x80, b"PE\0\0", MACHINES[arch][0], 2, 0, 0, 0, optional, 0x2022)
    struct.pack_into("<H", header, 0x98, 0x20B if wide else 0x10B)
    struct.pack_into("<I", header, 0x98 + 56, 3 * PAGE)
    struct.pack_into("<II", header, 0x98 + optional - 128, 2 * PAGE, PAGE)
    for i, (name, flags) in enumerate([(b".text", 0x6000_0020), (b".rdata", 0x4000_0040)]):
        struct.pack_into("<8sIIIIIIHHI", header, 0x98 + optional + 40 * i, name, PAGE, (i + 1) * PAGE, PAGE, 0, 0, 0, 0, 0, flags)
    names = b"".join(name.encode() + b"\0" for name, _ in exports)
    table, count = bytearray(PAGE), len(exports)
    functions, pointers, ordinals, strings = (0x28 + offset * count for offset in (0, 4, 8, 10))
    struct.pack_into("<10I", table, 0, 0, 0, 0, 2 * PAGE + strings, 1, count, count, *(2 * PAGE + at for at in (functions, pointers, ordinals)))
    table[strings:strings + len(names)] = names
    for i, (name, offset) in enumerate(exports):
        struct.pack_into("<I", table, functions + 4 * i, PAGE + offset)
        struct.pack_into("<I", table, pointers + 4 * i, 2 * PAGE + strings + names.index(name.encode() + b"\0"))
        struct.pack_into("<H", table, ordinals + 2 * i, i)
    return bytes(header) + code.ljust(PAGE, b"\0") + bytes(table)


class Machine:
    """The memory and the registers of a stopped program or driver."""

    def __init__(self, arch, kernel=False):
        self.arch, self.kernel, self.word = arch, kernel, 4 if arch == "i386" else 8
        self.base, self.block, self.stack, self.data = {
            True: (0xFFFF_F801_0000_0000, 0xFFFF_F802_0000_0000, 0xFFFF_9A00_0010_0000, 0xFFFF_A800_0000_0000),
            False: (0x7FF6_0000_0000, 0x7F_F000_0000, 0x7F_E010_0000, 0x1_0000_0000),
        }[kernel] if self.word == 8 else (0x40_0000, 0x7F_D000, 0x30_0000, 0x90_0000)
        functions = ["ExAllocatePoolWithTag", "ExFreePoolWithTag", "KeBugCheckEx"] if kernel else [
            "RtlAllocateHeap", "RtlFreeHeap", "RtlReportFatalFailure"]
        self.names = ("sample.sys", "ntoskrnl.exe") if kernel else ("sample.dll", "ntdll.dll")
        self.pages = {}
        self.write(self.base, image(arch, bytes.fromhex(CODE[arch]), [("parse", 0)]))
        # Nobody may run the functions that the fuzzer replaces
        self.write(self.base + OTHER, image(arch, b"\xCC" * 48, [(name, 16 * i) for i, name in enumerate(functions)]))
        self.write(self.block, bytes(2 * PAGE))
        self.write(self.stack - 2 * PAGE, bytes(2 * PAGE))
        self.write(self.data, b"W\x01\x02".ljust(PAGE, b"\0"))
        # The block of the thread: its own address, and the limits of the stack
        word = self.word
        self.write_word(self.block + 6 * word, self.block)
        self.write_word(self.block + 2 * word, self.stack - 2 * PAGE)
        self.write_word(self.block + (0x1478 if word == 8 else 0xE0C), self.stack - 0x10_0000)
        self.pointer = self.stack - 0x100 - word
        self.caller = self.base + PAGE + 0x5F0
        self.write_word(self.pointer, self.caller)
        if word == 4:
            self.write_word(self.pointer + 4, self.data)
            self.write_word(self.pointer + 8, 3)

    def write(self, address, data):
        for at in range(0, len(data), PAGE):
            page = self.pages.setdefault((address + at) & -PAGE, bytearray(PAGE))
            offset = (address + at) % PAGE
            page[offset:offset + min(PAGE, len(data) - at)] = data[at:at + PAGE]

    def write_word(self, address, value):
        self.write(address, value.to_bytes(self.word, "little"))

    def runs(self, address):
        return address in (self.base + PAGE, self.base + OTHER + PAGE)

    def writable(self, address):
        return not any(start <= address < start + 3 * PAGE for start in (self.base, self.base + OTHER))

    def registers(self):
        return {"rcx": self.data, "rdx": 3, "rsp": self.pointer, "rip": self.base + PAGE}

    def context(self, counter=None):
        counter = counter or self.base + PAGE
        if self.arch == "x86_64":
            data = bytearray(0x4D0)
            struct.pack_into("<II6HI", data, 0x30, 0x10_000F, 0x1F80, 0x10 if self.kernel else 0x33, 0x2B, 0x2B, 0x53, 0x2B, 0x18 if self.kernel else 0x2B, 0x246)
            struct.pack_into("<17Q", data, 0x78, 0, self.data, 3, 0, self.pointer, *[0] * 11, counter)
            struct.pack_into("<HHB", data, 0x100, 0x37F, 0, 0)
        elif self.arch == "i386":
            data = bytearray(0x2CC)
            struct.pack_into("<4I", data, 0, 0x1_003F, 0, 0, 0)
            struct.pack_into("<3I", data, 0x1C, 0x37F, 0, 0xFFFF)
            struct.pack_into("<16I", data, 0x8C, 0x2B, 0x53, 0x2B, 0x2B, *[0] * 7, counter, 0x23, 0x246, self.pointer, 0x2B)
            struct.pack_into("<I", data, 0xCC + 24, 0x1F80)
        else:
            data = bytearray(0x390)
            struct.pack_into("<II33Q", data, 0, 0x40_000F, 0x6000_0000, self.data, 3, *[0] * 16, self.block, *[0] * 11, self.caller, self.pointer, counter)
        return bytes(data)


def minidump(machine, with_permissions, crashed):
    """What MiniDumpWriteDump saves of a program with all of its memory."""
    parts, size = [], 0

    def place(data):
        nonlocal size
        at = size
        data = data.ljust((len(data) + 7) // 8 * 8, b"\0")
        parts.append(data)
        size += len(data)
        return at

    place(bytes(32))
    streams = [(7, struct.pack("<HHHBBIIIII", MACHINES[machine.arch][1], 6, 0, 1, 1, 10, 0, 19045, 2, 0).ljust(56, b"\0"))]
    # After a crash, the thread waits for the program that saves it
    thread = place(machine.context(machine.base + OTHER + PAGE if crashed else None))
    idle = place(machine.context(machine.base + OTHER + PAGE))
    length = len(machine.context())
    threads = [struct.pack("<4IQQ4I", number, 0, 0, 0, block, 0, 0, 0, length, at)
               for number, block, at in ((0x111, machine.block + PAGE, idle), (0x222, machine.block, thread))]
    streams.append((3, struct.pack("<I", 2) + b"".join(threads)))
    modules = []
    for start, name in zip((machine.base, machine.base + OTHER), machine.names):
        text = ("C:\\work dir\\" + name).encode("utf-16-le")
        modules.append(struct.pack("<QIIII", start, 3 * PAGE, 0, 0, place(struct.pack("<I", len(text)) + text)).ljust(108, b"\0"))
    streams.append((4, struct.pack("<I", 2) + b"".join(modules)))
    context = place(machine.context())
    streams.append((6, struct.pack("<IIIIQQII", 0x222, 0, 0xC000_0005 if crashed else 0x8000_0003, 0, 0, machine.base + PAGE, 0, 0).ljust(160, b"\0")
                    + struct.pack("<II", length, context)))
    pages = sorted(machine.pages)
    if with_permissions:
        entries = [struct.pack("<QQIIQIIII", at, at, 0, 0, PAGE, 0x1000, 0x20 if machine.runs(at) else 4 if machine.writable(at) else 2, 0, 0) for at in pages]
        # Reserved memory, and a page that guards the stack
        for state, protection in ((0x2000, 0), (0x1000, 0x104)):
            entries.append(struct.pack("<QQIIQIIII", machine.stack - 3 * PAGE, 0, 0, 0, PAGE, state, protection, 0, 0))
        streams.append((16, struct.pack("<IIQ", 16, 48, len(entries)) + b"".join(entries)))
    memory = 16 + 16 * len(pages)
    directory = place(bytes(12 * (len(streams) + 1)))
    locations = [(kind, len(data), place(data)) for kind, data in streams]
    at = size
    locations.append((9, memory, at))
    place(struct.pack("<QQ", len(pages), at + memory) + b"".join(struct.pack("<QQ", page, PAGE) for page in pages))
    data = bytearray(b"".join(parts) + b"".join(machine.pages[page] for page in pages))
    data[:32] = struct.pack("<4sIIIIIQ", b"MDMP", 0xA793, len(locations), directory, 0, 0, 2)
    for i, location in enumerate(locations):
        struct.pack_into("<3I", data, directory + 12 * i, *location)
    return bytes(data)


def machine_dump(machine, kind):
    """What Windows and WinDbg save of a whole machine, and the registers beside it."""
    # The list of modules lies behind the blocks of the thread
    lists = machine.block + PAGE
    entries = [lists + 0x100, lists + 0x200]
    head = lists
    for i, (entry, start, name) in enumerate(zip(entries, (machine.base, machine.base + OTHER), machine.names)):
        machine.write_word([head, entries[0]][i], entry)
        text = name.encode("utf-16-le")
        machine.write(entry + 0x30, struct.pack("<QQQ", start, 0, 3 * PAGE))
        machine.write(entry + 0x58, struct.pack("<HHIQ", len(text), len(text), 0, entry + 0x80))
        machine.write(entry + 0x80, text)
    machine.write_word(entries[1], head)
    if not machine.kernel:
        # A program finds the list through two more blocks
        machine.write_word(machine.block + 0x60, lists + 0x400)
        machine.write_word(lists + 0x400 + 0x18, head - 0x10)

    physical, tables = {}, {}
    # Memory of a machine has holes
    numbers = iter([*range(0x10, 0x13), *range(0x100, 0x400)])

    def new_page(data):
        number = next(numbers)
        physical[number] = data
        return number

    root = new_page(bytearray(PAGE))
    tables[()] = root
    entries = {address: new_page(page) << 12 | 1 | machine.writable(address) << 1 | (not machine.runs(address)) << 63
               for address, page in sorted(machine.pages.items())}
    # A page that Windows wrote to its file
    away = machine.data + PAGE
    entries[away] = 0x1234_0000_0080
    for address, entry in entries.items():
        path = tuple(address >> shift & 511 for shift in (39, 30, 21, 12))
        for depth in range(1, 4):
            if path[:depth] not in tables:
                tables[path[:depth]] = new_page(bytearray(PAGE))
                struct.pack_into("<Q", physical[tables[path[:depth - 1]]], 8 * path[depth - 1], tables[path[:depth]] << 12 | 7)
        struct.pack_into("<Q", physical[tables[path[:3]]], 8 * path[3], entry)

    held = sorted(physical)
    runs = []
    for number in held:
        if runs and sum(runs[-1]) == number:
            runs[-1][1] += 1
        else:
            runs.append([number, 1])
    header = bytearray(0x2000)
    header[:8] = b"PAGEDU64"
    struct.pack_into("<QQQ", header, 0x10, root << 12, 0, head if machine.kernel else 0)
    struct.pack_into("<I", header, 0x30, 0x8664)
    struct.pack_into("<IIQ", header, 0x88, len(runs), 0, len(held))
    for i, run in enumerate(runs):
        struct.pack_into("<QQ", header, 0x98 + 16 * i, *run)
    header[0x348:0x348 + 0x4D0] = machine.context()
    struct.pack_into("<I", header, 0xF98, kind)
    if kind == 5:
        bits = bytearray(0x400 // 8)
        for number in held:
            bits[number // 8] |= 1 << number % 8
        header += b"SDMPDUMP" + bytes(24) + struct.pack("<3Q", 0x3000, len(held), 0x400) + bits
    elif kind == 10:
        header += struct.pack("<I4s4sIQQIIQ", 0x40, b"RDMP", b"DUMP", 0, 16 * len(runs), 0x3000, len(runs), 0, len(held))
        header += b"".join(struct.pack("<QQ", *run) for run in runs)
    if kind != 1:
        header = header.ljust(0x3000, b"\0")
    segment = {"present": True, "selector": "0x2b", "base": "0x0", "limit": "0xffffffff", "attr": "0xcf3"}
    registers = {name: hex(value) for name, value in machine.registers().items()}
    registers |= {"rflags": "0x246", "cr3": hex(root << 12), "cr4": "0x370678", "efer": "0xd01", "fpst": ["0x-Infinity"] * 8,
                  "gs": {**segment, "base": hex(machine.block)}, "fs": segment, "kernel_gs_base": "0x0"}
    return bytes(header) + b"".join(physical[number] for number in held), json.dumps(registers), away


def run(command):
    done = subprocess.run(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, timeout=60)
    return done.returncode, done.stdout.decode(errors="replace")


def check(binary, directory, name, dump, options, places, away=None):
    """Convert and fuzz one dump. Returns what went wrong."""
    path, snapshot = os.path.join(directory, name + ".dmp"), os.path.join(directory, name)
    with open(path, "wb") as out:
        out.write(dump)
    code, text = run([sys.executable, os.path.join(TOOLS, "windows_dump.py"), path, snapshot, *options])
    if code or "(sample+0x1000)" not in text:
        return text
    if away is not None:
        with open(os.path.join(snapshot, "memory")) as memory:
            if f"{away:#x} 0x1000 rw- -\n" not in memory.read():
                return "a page that lies in a file is missing in the list"
    # One case more than a group holds, on every engine
    for engine in ("jit", "vector"):
        code, text = run([binary, "fuzz", "--cores", str(min(os.sched_getaffinity(0))), "--engine", engine, "--seed", "1", "--cases", "20001", "--max-len", "16", "--input", "pointer=arg0,length=arg1", snapshot])
        faults = [line for line in text.splitlines() if line.startswith("New fault")]
        if code or len(faults) != len(places) or not all(any(place in line for line in faults) for place in places):
            return text
    return None


def main():
    failures = count = 0
    with tempfile.TemporaryDirectory() as directory:
        sessions = []
        for arch in CODE:
            for permissions, crashed in ((True, False), (False, True)):
                name = f"{arch}-{'full' if permissions else 'crash'}"
                sessions.append((name, minidump(Machine(arch), permissions, crashed), [], ("(sample!parse+", "Abort"), None))
        for kernel in (True, False):
            for kind in (1, 5, 10):
                name = f"{'kernel' if kernel else 'program'}-{kind}"
                dump, registers, away = machine_dump(Machine("x86_64", kernel), kind)
                path = os.path.join(directory, name + ".json")
                with open(path, "w") as out:
                    out.write(registers)
                sessions.append((name, dump, ["--registers", path], ("(sample!parse+", "Abort"), away))
        for name, dump, options, places, away in sessions:
            problem = check(sys.argv[1], directory, name, dump, options, places, away)
            count += 1
            if problem:
                failures += 1
                print(f"---- {name} ----\n{problem}")
    print(f"{count} dumps, {failures} failures")
    return failures != 0


if __name__ == "__main__":
    sys.exit(main())
