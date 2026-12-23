"""Writes the snapshot directories that NightCrawler loads (docs/snapshots.md)."""

import bisect
import os
import struct
import subprocess

PAGE = 4096
# Bytes that one request reads
CHUNK = 1 << 20
# Pages that come along with a missing one
CLUSTER = 16
# Bytes on both sides of the program counter that every snapshot of a kernel holds
NEAR_CODE = 64 << 10


class Snapshot:
    """A directory with the files `registers`, `memory`, `pages`, `symbols` and `target`."""

    def __init__(self, directory, new):
        self.directory = directory
        # The last line of `memory` if it lists only zeros: where it starts in the file,
        # the range, and the permissions
        self.last = None
        os.makedirs(directory, exist_ok=True)
        if new:
            for name in ("memory", "pages", "missing"):
                path = self.path(name)
                if os.path.exists(path):
                    os.remove(path)

    def path(self, name):
        return os.path.join(self.directory, name)

    def write_registers(self, registers):
        with open(self.path("registers"), "w") as out:
            for name, value in registers:
                out.write(f"{name} {value:#x}\n")

    def write_symbols(self, symbols):
        """`symbols` holds pairs of address and name."""
        with open(self.path("symbols"), "w") as out:
            for address, name in sorted(symbols):
                out.write(f"{address:x} T {name}\n")

    def write_target(self, lines):
        """Keep a file that exists, because people edit it."""
        if os.path.exists(self.path("target")):
            return False
        with open(self.path("target"), "w") as out:
            out.write("\n".join(lines) + "\n")
        return True

    def add_absent(self, start, size, perms, file=None):
        """Memory that the machine has, but that nobody saved."""
        self._list(start, size, perms, "-", file)

    def add(self, start, data, perms, file=None):
        """Save memory. `file` holds the offset and the name of what the machine mapped."""
        with open(self.path("pages"), "ab") as out:
            offset = out.tell()
            at = 0
            while at < len(data):
                zero = self._is_zero(data, at)
                end = at + PAGE
                while end < len(data) and self._is_zero(data, end) == zero:
                    end += PAGE
                end = min(end, len(data))
                contents = "zero"
                if not zero:
                    contents = f"{offset:#x}"
                    out.write(data[at:end])
                    offset += end - at
                shifted = file and (file[0] + at, file[1])
                self._list(start + at, end - at, perms, contents, shifted)
                at = end

    def save(self, read, start, size, perms, file=None):
        """Save a range, and list the pages that nobody can read as absent.

        `read(address, size)` returns bytes, or None if a part is missing. Returns
        the number of bytes saved.
        """
        saved, at = 0, start
        while at < start + size:
            step = min(CHUNK - at % CHUNK, start + size - at)
            data = read(at, step)
            # Smaller pieces find out which pages are missing
            pieces = [(at, step, data)] if data is not None else [
                (page, min(PAGE, at + step - page), read(page, min(PAGE, at + step - page))) for page in range(at, at + step, PAGE)
            ]
            for first, length, data in pieces:
                shifted = file and (file[0] + first - start, file[1])
                if data is None:
                    self.add_absent(first, length, perms, shifted)
                else:
                    self.add(first, data, perms, shifted)
                    saved += length
            at += step
        return saved

    @staticmethod
    def _is_zero(data, at):
        return not any(data[at:at + PAGE])

    def _list(self, start, size, perms, contents, file):
        file = file if file and file[1] else None
        plain = contents == "zero" and not file
        with open(self.path("memory"), "a") as out:
            at = out.tell()
            if plain and self.last and self.last[2:] == (start, perms):
                # This range continues the last one, so one line replaces both
                at, first = self.last[:2]
                out.truncate(at)
                start, size = first, start + size - first
            name = f" {file[0]:#x} {file[1]}" if file else ""
            out.write(f"{start:#x} {size:#x} {perms} {contents}{name}\n")
        self.last = (at, start, start + size, perms) if plain else None


class Kernel:
    """Saves the memory of a kernel page by page, as the cases ask for it."""

    def __init__(self, snapshot, read, mappings):
        """`mappings` holds start, size, permissions, and whether RAM lies there."""
        self.snapshot, self.read = snapshot, read
        self.mappings = sorted(mappings)
        self.starts = [mapping[0] for mapping in self.mappings]
        self.done = set()

    def list_all(self):
        """Tell the snapshot which memory the kernel has."""
        for start, size, perms, _ in self.mappings:
            self.snapshot.add_absent(start, size, perms)

    def save_all(self):
        return sum(self.snapshot.save(self.read, *mapping[:3]) for mapping in self.mappings if mapping[3])

    def save_pages(self, addresses):
        """Save the pages at these addresses, as far as RAM lies there. Returns the bytes saved."""
        wanted = {}
        for address in addresses:
            at = bisect.bisect_right(self.starts, address) - 1
            page = address & ~(PAGE - 1)
            if at >= 0 and address < self.starts[at] + self.mappings[at][1] and page not in self.done:
                wanted[page] = self.mappings[at]
        saved, pages = 0, sorted(wanted)
        while pages:
            # Neighbours with equal permissions form one range
            count = 1
            while count < len(pages) and pages[count] == pages[0] + count * PAGE and wanted[pages[count]] == wanted[pages[0]]:
                count += 1
            _, _, perms, is_ram = wanted[pages[0]]
            if is_ram:
                saved += self.snapshot.save(self.read, pages[0], count * PAGE, perms)
            self.done.update(pages[:count])
            pages = pages[count:]
        return saved

    def save_near(self, registers):
        """Save what the code will most likely use: the memory around it, the stack, and
        the page behind every register."""
        code = registers.get("rip", registers.get("eip", registers.get("pc", 0)))
        stack = registers.get("rsp", registers.get("esp", registers.get("sp", registers.get("r29", 0))))
        near_code = range(code - NEAR_CODE, code + NEAR_CODE, PAGE)
        near_stack = range(stack - 4 * PAGE, stack + 4 * PAGE, PAGE)
        return self.save_pages([*near_code, *near_stack, *registers.values()])

    def fill(self, command):
        """Run a command, save the pages that it missed, and repeat this until none is
        missing. Returns the bytes saved, and the pages that nobody has."""
        missing, total = self.snapshot.path("missing"), 0
        self.done.clear()
        while True:
            if os.path.exists(missing):
                os.remove(missing)
            # The guest needs no input from this terminal
            subprocess.run(command, shell=True, check=False, stdin=subprocess.DEVNULL)
            if not os.path.exists(missing):
                return total, []
            with open(missing) as lines:
                pages = [int(line, 16) for line in lines if line.strip()]
            saved = 0
            for page in pages:
                first = page // PAGE // CLUSTER * CLUSTER * PAGE
                saved += self.save_pages(range(first, first + CLUSTER * PAGE, PAGE))
            total += saved
            if saved == 0:
                return total, pages


def pe_symbols(read, base, imports=True):
    """Names of a Windows image in memory: what it exports, and where its imports lead.

    `read(address, size)` returns bytes, or None if the memory is absent. Returns the
    pairs of address and name, or an empty list if no image starts at `base`.
    """
    def number(address, size):
        data = read(address, size)
        return None if data is None else int.from_bytes(data, "little")

    def text(address):
        name = b""
        while len(name) < 512:
            piece = read(address + len(name), 1)
            if not piece or piece == b"\0":
                break
            name += piece
        return name.decode("ascii", "replace")

    header = number(base + 0x3C, 4)
    if number(base, 2) != 0x5A4D or header is None or header > PAGE or number(base + header, 4) != 0x4550:
        return []
    magic = number(base + header + 24, 2)
    wide = magic == 0x20B
    size = number(base + header + 24 + 56, 4)
    directories = base + header + 24 + (112 if wide else 96)
    tables = read(directories, 16)
    if tables is None or size is None:
        return []
    exports, exports_size, import_table, _ = struct.unpack("<4I", tables)
    symbols = []

    table = read(base + exports, 40) if exports else None
    if table:
        count, named, functions, names, ordinals = struct.unpack("<5I", table[20:40])
        functions = read(base + functions, 4 * count)
        names = read(base + names, 4 * named)
        ordinals = read(base + ordinals, 2 * named)
        if functions and names and ordinals:
            for i in range(named):
                (name,) = struct.unpack_from("<I", names, 4 * i)
                (ordinal,) = struct.unpack_from("<H", ordinals, 2 * i)
                if ordinal >= count:
                    continue
                (function,) = struct.unpack_from("<I", functions, 4 * ordinal)
                # An address inside of the table names a function of another image
                if not exports <= function < exports + exports_size:
                    symbols.append((base + function, text(base + name)))

    word = 8 if wide else 4
    entry = base + import_table
    while imports and import_table:
        table = read(entry, 20)
        if not table or not any(table):
            break
        names, _, _, _, addresses = struct.unpack("<5I", table)
        at = 0
        while names:
            name, address = number(base + names + at, word), number(base + addresses + at, word)
            if not name or address is None:
                break
            # The highest bit marks an import by number
            if name >> (8 * word - 1) == 0 and address:
                symbols.append((address, text(base + name + 2)))
            at += word
        entry += 20
    return symbols
