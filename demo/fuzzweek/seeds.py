#!/usr/bin/env python3
"""Write the seed files of the Fuzz Week demo to demo/fuzzweek/seeds.

The repository holds the result, so the demo does not need this script. It wants
gcc for x86-64. Another version of gcc writes different ELF files, and a session
that starts from them takes another course.
"""
import pathlib
import struct
import subprocess
import tempfile

SEEDS = pathlib.Path(__file__).resolve().parent / "seeds"


def save(kind, name, data):
    (SEEDS / kind).mkdir(parents=True, exist_ok=True)
    (SEEDS / kind / name).write_bytes(data)


# ELF: one small program with several kinds of debug information, and linked files
# with the tables that `objdump -x` prints
SOURCE = """
#define SCALE 3
struct point { int x, y; union { char tag; short code : 5; } kind; };
enum color { RED, GREEN = 7 };
static struct point points[2] = { { 1, 2, { 'a' } } };
__thread int calls;
extern int printer(const char *, ...);
static inline int area(const struct point *p) { return p->x * p->y * SCALE; }
int add(int a, enum color c) {
    calls++;
    for (int i = 0; i < a; i++) {
        int step = area(&points[i & 1]);
        if (step > c) a -= printer("%d", step);
    }
    return a;
}
"""
START = 'void _start(void) { __asm__("mov $60, %eax; xor %edi, %edi; syscall"); }\n'
VERSIONS = "V1 { global: add; local: *; };\n"
SMALL = ["-nostdlib", "-s", "-Wl,-z,noseparate-code,-z,norelro,-z,max-page-size=512"]
ELF = {
    "dwarf5.o": ["-gdwarf-5", "-c", "small.c"],
    "dwarf4-types.o": ["-gdwarf-4", "-fdebug-types-section", "-c", "small.c"],
    "dwarf2.o": ["-gdwarf-2", "-c", "small.c"],
    "compressed.o": ["-gdwarf-5", "-gz=zlib", "-c", "small.c"],
    "library.so": ["-fPIC", "-shared", "-Wl,--version-script=versions,--build-id,-soname,small.so", *SMALL, "small.c"],
    "program": ["-static", "-no-pie", *SMALL, "start.c"],
}


def elf():
    with tempfile.TemporaryDirectory() as work:
        for name, text in (("small.c", SOURCE), ("start.c", START), ("versions", VERSIONS)):
            pathlib.Path(work, name).write_text(text)
        for name, options in ELF.items():
            # Debug information names the working directory, which differs each time.
            # The assembler ignores the map, so the compiler writes the line table.
            subprocess.run(["gcc", "-O1", "-fcf-protection=none", "-fno-asynchronous-unwind-tables",
                            f"-ffile-prefix-map={work}=/", "-gno-as-loc-support", "-o", name, *options],
                           cwd=work, check=True)
            save("elf", name, pathlib.Path(work, name).read_bytes())


# TIFF: one tiny image for each decoder and each color model of libtiff
WIDTH, HEIGHT = 8, 4
SHORT, LONG = 3, 4


def tiff(name, photometric, bits, samples, compression, data, extra={}):
    tags = {256: (SHORT, [WIDTH]), 257: (SHORT, [HEIGHT]), 258: (SHORT, [bits] * samples), 259: (SHORT, [compression]),
            262: (SHORT, [photometric]), 273: (LONG, [0]), 277: (SHORT, [samples]), 278: (SHORT, [HEIGHT]),
            279: (LONG, [len(data)]), 284: (SHORT, [1]), **extra}
    raw = {tag: struct.pack(f"<{len(values)}{'HI'[kind == LONG]}", *values) for tag, (kind, values) in tags.items()}
    # Header, directory, values that do not fit into the directory, pixels
    at, behind = 8 + 2 + 12 * len(tags) + 4, b""
    for tag in sorted(tags):
        if len(raw[tag]) > 4:
            value, raw[tag] = raw[tag], struct.pack("<I", at + len(behind))
            behind += value
    raw[273] = struct.pack("<I", at + len(behind))
    directory = b"".join(struct.pack("<HHI", tag, tags[tag][0], len(tags[tag][1])) + raw[tag].ljust(4, b"\0") for tag in sorted(tags))
    save("tiff", name + ".tiff", b"II*\0" + struct.pack("<IH", 8, len(tags)) + directory + bytes(4) + behind + data)


def tiffs():
    some = lambda size: bytes(i * 37 & 255 for i in range(size))
    pixels = WIDTH * HEIGHT
    tiff("gray", 1, 8, 1, 1, some(pixels))
    tiff("rgb", 2, 8, 3, 1, some(pixels * 3))
    tiff("rgba-16", 2, 16, 4, 1, some(pixels * 8), {338: (SHORT, [1])})
    tiff("palette", 3, 4, 1, 1, some(pixels // 2), {320: (SHORT, [i * 1365 for i in range(16)] * 3)})
    tiff("cmyk", 5, 8, 4, 1, some(pixels * 4))
    tiff("ycbcr", 6, 8, 3, 1, some(pixels * 3 // 2), {530: (SHORT, [2, 2])})
    tiff("lab", 8, 8, 3, 1, some(pixels * 3))
    tiff("fax3", 0, 1, 1, 3, some(12))
    tiff("fax4", 0, 1, 1, 4, some(12))
    tiff("lzw", 1, 8, 1, 5, bytes.fromhex("800020501804"))
    tiff("packbits", 1, 8, 1, 32773, (bytes([WIDTH - 1]) + some(WIDTH)) * HEIGHT)
    tiff("next", 1, 2, 1, 32766, b"\0\x12\x34" * HEIGHT)
    tiff("thunder", 1, 4, 1, 32809, some(pixels // 2))
    tiff("sgi-log", 32844, 16, 1, 34676, some(48))
    tiff("sgi-logluv", 32845, 16, 3, 34676, some(64))


# XML: small documents that use different parts of the language
XML = {
    "plain": '<?xml version="1.0" encoding="utf-8" ?>\n<a b="1" c=\'2\'>text<d/>&lt;&#65;&#x42;</a>\n',
    "elements": "<!DOCTYPE a [\n<!ELEMENT a (b, (c | d)*, e?)>\n<!ELEMENT b (#PCDATA | c)*>\n<!ELEMENT c EMPTY>\n<!ELEMENT d ANY>\n]>\n<a><b>x<c/></b><c/></a>\n",
    "attributes": '<!DOCTYPE a [\n<!ATTLIST a i ID #IMPLIED r IDREF #IMPLIED k (x | y) "x" f CDATA #FIXED "1">\n]>\n<a i="n1" r="n1" k="y"/>\n',
    "entities": '<!DOCTYPE a [\n<!ENTITY e "some <b>text</b>">\n<!ENTITY % p "<!ENTITY f \'more\'>">\n%p;\n<!ENTITY g SYSTEM "file.xml">\n]>\n<a>&e;&f;&g;</a>\n',
    "namespaces": '<a xmlns="urn:one" xmlns:n="urn:two" n:b="1"><n:c xmlns:n="urn:three"/></a>\n',
    "cdata": '<?go now?>\n<!-- comment -->\n<a xml:space="preserve" xml:lang="en"><![CDATA[<x> & ]]></a>\n',
    "external": '<?xml version="1.0" standalone="no"?>\n<!DOCTYPE a PUBLIC "-//X//Y" "a.dtd" [\n<!NOTATION n SYSTEM "n">\n<!ENTITY u SYSTEM "u.gif" NDATA n>\n]>\n<a/>\n',
    "latin": '<?xml version="1.0" encoding="iso-8859-1"?>\n<a>\xe9\xe8</a>\n',
}


def xmls():
    for name, text in XML.items():
        # The harness takes its parser options from the last four bytes
        save("xml", name + ".xml", text.encode("latin-1") + bytes(4))


elf()
tiffs()
xmls()
