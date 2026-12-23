"""Commands for gdb that save a stopped machine for NightCrawler.

    (gdb) source tools/capture.py
    (gdb) capture DIRECTORY [options]
    (gdb) capture-fill DIRECTORY COMMAND

`capture` writes the registers and the memory of a process, a core file, a
virtual machine of QEMU, or a processor behind a debug probe. `capture-fill` runs
COMMAND, adds the pages that it missed, and repeats this until none is missing.

Options of `capture`:
  --kind user|kernel|firmware   What runs there (default: user if gdb knows the
                                mappings of a process, firmware on a Cortex-M or
                                with --range, otherwise kernel)
  --system linux|windows|none   Whose conventions it follows
  --all                         Save all memory of a kernel, not only the pages
                                near the registers
  --range START SIZE [PERMS]    Memory of firmware, such as 0x20000000 0x20000 rw-.
                                Without this, QEMU supplies the list, and memory
                                without any function that gdb knows cannot run
  --symbols FILE                Names of addresses in the format of nm, such as a
                                copy of /proc/kallsyms (default: what gdb knows)

docs/snapshots.md explains the files and shows complete sessions.
"""

import bisect
import os
import re
import sys
import tempfile

import gdb

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from page_tables import WALKERS  # noqa: E402
from snapshot_files import PAGE, Kernel, Snapshot, pe_symbols  # noqa: E402

MIPS_NAMES = (
    "zero at v0 v1 a0 a1 a2 a3 a4 a5 a6 a7 t0 t1 t2 t3 t4 t5 t6 t7 s0 s1 s2 s3 s4 s5 s6 s7 t8 t9 k0 k1 gp sp s8 ra "
    "sr lo hi bad cause pc fsr fir"
).split() + [f"f{n}" for n in range(32)]


def run(command):
    return gdb.execute(command, to_string=True)


def monitor(command):
    """The answer of QEMU's monitor, or None without QEMU."""
    try:
        answer = run(f"monitor {command}")
    except gdb.error:
        return None
    return None if "unknown command" in answer else answer


def architecture():
    name = gdb.selected_frame().architecture().name()
    big = "big endian" in run("show endian")
    if name.startswith("i386:x86-64"):
        return "x86_64"
    if name.startswith("i386"):
        return "i386"
    if name.startswith("aarch64"):
        return "aarch64"
    if name.startswith("arm"):
        return "arm"
    if name.startswith("riscv"):
        return "riscv32" if "32" in name else "riscv64"
    if name.startswith("mips"):
        abi = run("show mips abi")
        family = "mipsn32" if "n32" in abi else "mips64" if "n64" in abi else "mips"
        return family if big else family + "el"
    raise gdb.GdbError(f"NightCrawler has no front end for {name}")


# ---- Memory ----

def read(start, size):
    """Bytes at an address, or None if gdb cannot read all of them."""
    try:
        return bytes(gdb.selected_inferior().read_memory(start, size))
    except (gdb.error, OverflowError):
        return None


def process_mappings():
    """Ranges of a process: start, size, permissions, and offset and name of the file."""
    pid = gdb.selected_inferior().pid
    try:
        text = run("info proc mappings")
    except gdb.error:
        text = ""
    ranges = []
    for line in text.splitlines():
        found = re.match(r"\s*(0x\w+)\s+0x\w+\s+(0x\w+)\s+(0x\w+)\s+(?:([r-][w-][x-])\S\s*)?(.*)$", line)
        if found:
            start, size, offset = (int(found[i], 16) for i in (1, 2, 3))
            ranges.append((start, size, found[4], (offset, found[5].strip())))
    if ranges and all(perms for _, _, perms, _ in ranges):
        return ranges
    if os.path.exists(f"/proc/{pid}/maps") and gdb.selected_inferior().connection.type == "native":
        with open(f"/proc/{pid}/maps") as maps:
            for line in maps:
                area, perms, offset, _, _, *name = line.rstrip("\n").split(maxsplit=5)
                start, end = (int(part, 16) for part in area.split("-"))
                ranges.append((start, end - start, perms[:3], (int(offset, 16), name[0] if name else "")))
        return ranges
    # A core file lists its memory as sections, and only the names of files as mappings
    files = [(start, start + size, file) for start, size, _, file in ranges]
    ranges = []
    for line in run("maintenance info sections").splitlines():
        found = re.search(r"(0x\w+)->(0x\w+) at 0x\w+: load\w* (.*)$", line)
        if not found:
            continue
        start, end = int(found[1], 16), int(found[2], 16)
        perms = "r" + ("-" if "READONLY" in found[3] else "w") + ("x" if "CODE" in found[3] else "-")
        file = next(((offset + start - first, name) for first, last, (offset, name) in files if first <= start < last), (0, ""))
        ranges.append((start, end - start, perms, file))
    return ranges


def physical_ranges():
    """The memory of a virtual machine without its devices, as QEMU lists it."""
    answer = monitor("info mtree -f") or ""
    ram, devices = set(), set()
    # Every processor and every bus has a view, and the first one of each kind is enough
    for view in answer.split("FlatView #")[1:]:
        if not re.search(r"AS \"(memory|cpu-memory\S*|cpu-secure-memory\S*)\"", view):
            continue
        for line in view.splitlines():
            found = re.match(r"\s*([0-9a-f]{8,})-([0-9a-f]{8,}) \(prio \S+ (\S+)\): (.*)$", line)
            if not found:
                continue
            start, end = int(found[1], 16), int(found[2], 16) + 1
            if found[3] in ("ram", "rom", "romd", "ramd", "nv-ram"):
                ram.add((start, end, found[3]))
            else:
                devices.add((start, end, found[4].split(" @")[0]))
    return sorted(ram), sorted(devices)


class Physical:
    """Reads physical memory through QEMU's debugger interface."""

    def __init__(self):
        self.pages = {}

    def __enter__(self):
        self.mode(1)
        return self

    def __exit__(self, *_):
        self.mode(0)

    @staticmethod
    def mode(on):
        if "OK" not in run(f"maintenance packet Qqemu.PhyMemMode:{on}"):
            raise gdb.GdbError("only QEMU gives access to page tables. Use --kind firmware with --range")
        run("maintenance flush dcache")

    def table(self, address, count, width):
        """`count` entries of `width` bytes. The memory next to them comes along."""
        base = address & ~(PAGE - 1)
        size = max(PAGE, count * width)
        if (base, size) not in self.pages:
            self.pages[base, size] = read(base, size) or bytes(size)
        data = memoryview(self.pages[base, size])[address - base:]
        return [int.from_bytes(data[i * width:(i + 1) * width], "little") for i in range(count)]


# ---- Page tables ----

def kernel_mappings(arch, registers):
    """Ranges of virtual memory: start, size, permissions, and whether RAM lies there."""
    walker = WALKERS.get(arch)
    if not walker:
        raise gdb.GdbError(f"the page tables of {arch} are out of reach. Name the memory with --kind firmware --range")
    ram, _ = physical_ranges()
    starts = [start for start, _, _ in ram]

    def is_ram(address):
        at = bisect.bisect_right(starts, address) - 1
        return not ram or at >= 0 and address < ram[at][1]

    ranges = []
    needed = {"aarch64": "tcr_el1", "arm": "ttbr0", "riscv64": "satp", "riscv32": "satp"}.get(arch, "cr3")
    if needed not in registers:
        raise gdb.GdbError(f"gdb shows no {needed}, so the page tables are out of reach. Name the memory with --kind firmware --range")
    with Physical() as physical:
        for start, size, target, writable, runs in walker(physical.table, registers):
            # A large page may cover both RAM and holes between devices
            for at in range(0, size, size if size <= 1 << 21 else 1 << 21):
                step = min(size, 1 << 21)
                perms = "r" + "-w"[writable] + "-x"[runs]
                entry = (start + at, step, perms, is_ram(target + at))
                last = ranges[-1] if ranges else None
                if last and last[0] + last[1] == entry[0] and last[2:] == entry[2:]:
                    ranges[-1] = (last[0], last[1] + step, *last[2:])
                else:
                    ranges.append(entry)
    run("maintenance flush dcache")
    return ranges


# ---- Registers ----

def read_registers(arch):
    """Pairs of name and value for every register that gdb shows."""
    if arch.startswith("mips"):
        # gdb has no names for some of them, and QEMU refuses to show others
        registers = read_each(MIPS_NAMES, "little" if arch.endswith("el") else "big")
        # Only an instruction of the guest can read the thread pointer
        value = run_instruction(arch, 0x7C03_E83B, "v1")
        return registers + ([] if value is None else [("userlocal", value)])
    line = re.compile(r"(\S+)\s+\d+\s+\d+\s+\d+\s+\d+\s+\S.*$", re.MULTILINE)
    try:
        shown = line.finditer(run("maintenance print raw-registers"))
    except gdb.error:
        # QEMU offers registers of RISC-V that it then refuses to show
        return read_each([found[1] for found in line.finditer(run("maintenance print registers"))], "little")
    pairs = [(found[1].lower(), re.search(r"\s(0x[0-9a-f]+)\s*$", found[0])) for found in shown]
    return [(name, int(value[1], 16)) for name, value in pairs if value]


def read_each(names, order):
    """The same, for those of the registers that gdb can read one at a time."""
    frame, registers = gdb.selected_frame(), []
    for name in names:
        try:
            registers.append((name.lower(), int.from_bytes(raw_bytes(frame.read_register(name)), order)))
        except (gdb.error, ValueError):
            continue
    return registers


def raw_bytes(value):
    """The bytes of a register as the guest would store them."""
    if hasattr(value, "bytes"):
        return value.bytes
    size = value.type.sizeof
    return bytes(value.reinterpret_cast(gdb.lookup_type("unsigned char").array(size - 1)))


def run_instruction(arch, instruction, result):
    """Let the guest run one instruction, and undo it. Returns the register that it wrote."""
    inferior = gdb.selected_inferior()
    pc, old = int(gdb.parse_and_eval("(unsigned long)$pc")), int(gdb.parse_and_eval(f"(unsigned long)${result}"))
    code = read(pc, 4)
    try:
        inferior.write_memory(pc, instruction.to_bytes(4, "little" if arch.endswith("el") else "big"))
        # A program that stopped at a signal would get it now
        run("queue-signal 0")
        run("stepi")
        value = int(gdb.parse_and_eval(f"(unsigned long)${result}"))
        done = int(gdb.parse_and_eval("(unsigned long)$pc")) == pc + 4
        inferior.write_memory(pc, code)
        run(f"set var $pc = {pc:#x}")
        run(f"set var ${result} = {old:#x}")
        return value if done else None
    except gdb.error as error:
        print(f"capture: cannot read the thread pointer: {error}")
        return None


# ---- Symbols ----

def known_symbols():
    """All names that gdb knows: the address in memory, the name, and whether it names code."""
    symbols = []
    with tempfile.TemporaryDirectory() as directory:
        for i, objfile in enumerate(gdb.objfiles()):
            path = os.path.join(directory, str(i))
            try:
                run(f"maintenance print msymbols -objfile {objfile.filename} -- {path}")
            except gdb.error:
                continue
            with open(path, errors="replace") as lines:
                for line in lines:
                    found = re.match(r"\s*\[\s*\d+\] (\w) (0x[0-9a-f]+) (\S+)", line)
                    if found:
                        symbols.append((int(found[2], 16), found[3], found[1] in "tT"))
    return symbols


def windows_symbols(addresses, limit=32 << 20):
    """Names from the images around these addresses."""
    symbols, seen = [], set()
    for address in addresses:
        base = address & ~(PAGE - 1)
        while address - base < limit and base > 0:
            head = read(base, 2)
            if head is None:
                break
            if head == b"MZ":
                found = [] if base in seen else pe_symbols(read, base)
                if found or base in seen:
                    seen.add(base)
                    symbols += found
                    break
            base -= PAGE
    return symbols


# ---- Commands ----

class Capture(gdb.Command):
    """Save the stopped machine for NightCrawler: capture DIRECTORY [options]"""

    def __init__(self):
        super().__init__("capture", gdb.COMMAND_DATA, gdb.COMPLETE_FILENAME)

    def invoke(self, text, _):
        words = gdb.string_to_argv(text)
        options = {"--kind": None, "--system": None, "--symbols": None}
        directory, everything, ranges = None, False, []
        while words:
            word = words.pop(0)
            if word == "--all":
                everything = True
            elif word == "--range" and len(words) >= 2:
                start, size = int(words.pop(0), 0), int(words.pop(0), 0)
                perms = words.pop(0) if words and re.fullmatch("[rwx-]+", words[0]) else "rwx"
                ranges.append((start, size, perms))
            elif word in options and words:
                options[word] = words.pop(0)
            elif directory is None and not word.startswith("-"):
                directory = os.path.expanduser(word)
            else:
                raise gdb.GdbError(__doc__)
        if directory is None:
            raise gdb.GdbError(__doc__)

        arch = architecture()
        kind = options["--kind"]
        registers = read_registers(arch)
        values = dict(registers)
        mappings = process_mappings() if kind in (None, "user") else []
        # Microcontrollers have no page tables, and a register of their own
        kind = kind or ("firmware" if ranges or "xpsr" in values else "user" if mappings else "kernel")
        system = options["--system"] or ("none" if kind == "firmware" else "linux")
        snapshot = Snapshot(directory, new=True)
        snapshot.write_registers(registers)

        devices = []
        if kind == "user":
            if not mappings:
                raise gdb.GdbError("gdb lists no memory for this process")
            saved = sum(snapshot.save(read, *mapping) for mapping in mappings if "r" in mapping[2])
        elif kind == "firmware":
            if not ranges:
                ram, devices = physical_ranges()
                # A jump to data is a fault only if the data may not run. Firmware rarely says
                # so, but the symbols show where its code lies.
                code = [address for address, _, is_code in known_symbols() if is_code]
                ranges = [
                    (start, end - start, "r-x" if what.startswith("rom") else
                     "rwx" if not code or any(start <= address < end for address in code) else "rw-")
                    for start, end, what in ram
                ]
            if not ranges:
                raise gdb.GdbError("name the memory of the firmware with --range START SIZE [PERMS]")
            saved = sum(snapshot.save(read, *mapping) for mapping in ranges)
        else:
            kernel = Kernel(snapshot, read, kernel_mappings(arch, values))
            kernel.list_all()
            saved = kernel.save_all() if everything else kernel.save_near(values)
            KERNELS[os.path.abspath(directory)] = kernel

        if options["--symbols"]:
            with open(options["--symbols"]) as given, open(snapshot.path("symbols"), "w") as out:
                out.write(given.read())
        else:
            symbols = [(address, name) for address, name, _ in known_symbols()] if kind != "user" else []
            if system == "windows":
                stack = values.get("rsp", values.get("esp", values.get("sp", 0)))
                word = 4 if arch in ("i386", "arm") else 8
                caller = int.from_bytes(read(stack, word) or b"", "little")
                symbols += windows_symbols([values.get("rip", values.get("eip", values.get("pc", 0))), caller])
            if symbols:
                snapshot.write_symbols(symbols)
        target = [
            f"arch    {arch}", f"kind    {kind}", f"system  {system}",
            "# The input and the end of a case (docs/snapshots.md):", "# input   pointer=arg0,length=arg1", "# until   return",
        ]
        target += [f"# device  {start:#x} {end - start:#x} input:1    {name}" for start, end, name in devices]
        kept = "" if snapshot.write_target(target) else ", and kept the file 'target'"
        print(f"capture: saved {saved >> 10} KiB and {len(registers)} registers in {directory}{kept}")


# The kernels that this session captured, by directory
KERNELS = {}


class CaptureFill(gdb.Command):
    """Run a command, add the pages that it missed, and repeat: capture-fill DIRECTORY COMMAND"""

    def __init__(self):
        super().__init__("capture-fill", gdb.COMMAND_DATA, gdb.COMPLETE_FILENAME)

    def invoke(self, text, _):
        directory, _, command = text.strip().partition(" ")
        if not command.strip():
            raise gdb.GdbError("capture-fill DIRECTORY COMMAND")
        directory = os.path.expanduser(directory)
        kernel = KERNELS.get(os.path.abspath(directory))
        if kernel is None:
            arch = architecture()
            kernel = Kernel(Snapshot(directory, new=False), read, kernel_mappings(arch, dict(read_registers(arch))))
            KERNELS[os.path.abspath(directory)] = kernel
        total, lost = kernel.fill(command)
        if lost:
            print(f"capture-fill: these pages belong to devices or do not exist: {', '.join(f'{page:#x}' for page in lost)}")
        print(f"capture-fill: added {total >> 10} KiB")


Capture()
CaptureFill()
