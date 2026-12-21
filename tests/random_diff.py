#!/usr/bin/env python3
"""Compare NightCrawler with QEMU or the host on random instructions.

The script draws random instruction words, keeps those that objdump and the
reference both accept, and runs each one on a random set of registers. All
registers, flags and the memory around the base register must agree afterwards.

Usage: random_diff.py <nightcrawler binary> <arch> [--seed N] [--count N] [--only REGEX]
"""

import argparse
import random
import re
import resource
import subprocess
import sys
import tempfile
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TOOLCHAINS = ROOT / "target/toolchains"

# The C half of the test program. `enter` runs one case: it loads the registers
# from `state`, executes the instruction and stores the registers back.
HARNESS = """
#define _GNU_SOURCE
#include <signal.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <stdlib.h>
#include <ucontext.h>

{defines}
#define SCRATCH 1024
struct state {{
    {fields}
    uint8_t scratch[SCRATCH] __attribute__((aligned(64)));
}} __attribute__((aligned(64))) state;

extern void enter(void *code);
extern void *cases[];
extern const uint32_t ids[];
static const unsigned count = {count}, seed = {seed};
static volatile int illegal;

static uint64_t seeds;
static uint64_t next(void) {{
    seeds ^= seeds << 13; seeds ^= seeds >> 7; seeds ^= seeds << 17;
    return seeds * 0x2545F4914F6CDD1Dull;
}}

static const uint32_t singles[] = {{
    0, 0x80000000, 0x3F800000, 0xBF800000, 0x7F800000, 0xFF800000, 0x7FC00000, 0xFFC00001, 0x7F800001, 0x7FBFFFFF,
    1, 0x807FFFFF, 0x00800000, 0x7F7FFFFF, 0x4F000000, 0xCF000000, 0x5F000000, 0x3F000000, 0x40200000, 0xC0200000,
    0x4B000001, 0x3EAAAAAB, 0x5F800000, 0x4F800000,
}};
static const uint64_t doubles[] = {{
    0, 1ull << 63, 0x3FF0000000000000, 0xBFF0000000000000, 0x7FF0000000000000, 0xFFF0000000000000, 0x7FF8000000000000,
    0xFFF8000000000001, 0x7FF0000000000001, 0x7FF7FFFFFFFFFFFF, 1, 0x800FFFFFFFFFFFFF, 0x0010000000000000,
    0x7FEFFFFFFFFFFFFF, 0x41E0000000000000, 0xC1E0000000000000, 0x43E0000000000000, 0xC3E0000000000000,
    0x3FE0000000000000, 0x4004000000000000, 0xC004000000000000, 0x41DFFFFFFFC00000, 0x3FD5555555555555,
    0x36A0000000000000, 0x47EFFFFFF0000000, 0x43F0000000000000, 0x41F0000000000000,
}};
static const uint64_t integers[] = {{
    0, 1, 2, 7, 0x7F, 0x80, 0xFF, 0x7FFF, 0x8000, 0xFFFF, 0x7FFFFFFF, 0x80000000, 0xFFFFFFFF, 0x100000000,
    0x7FFFFFFFFFFFFFFF, 0x8000000000000000, 0xFFFFFFFFFFFFFFFF, 0xFFFFFFFF80000000, 0x0101010101010101,
    0x8080808080808080, 0x7F807F807F807F80, 0x8000800080008000, 0x0000000100000001,
}};
#define PICK(list) list[next() % (sizeof(list) / sizeof(*list))]

static uint64_t integer(void) {{
    switch (next() % 4) {{
        case 0: return PICK(integers);
        case 1: return next() % 64;
        case 2: return (int64_t)next() >> (next() % 64);
        default: return next();
    }}
}}

static uint64_t number(void) {{
    uint64_t low = PICK(singles), high = PICK(singles);
    switch (next() % 8) {{
        case 0: case 1: return PICK(doubles);
        case 2: case 3: return low | high << 32;
        // Numbers of moderate size
        case 4: return (next() & ~(0x7FFull << 52)) | (uint64_t)(1023 - 8 + next() % 60) << 52;
        case 5: return (next() & 0x807FFFFF807FFFFFull) | (uint64_t)(127 - 8 + next() % 40) << 23
            | (uint64_t)(127 - 8 + next() % 40) << 55;
        case 6: return integer();
        default: return next();
    }}
}}

{extra}

static void on_illegal(int sig, siginfo_t *info, void *context) {{
    ucontext_t *uc = context;
    illegal = 1;
    (void)sig; (void)info;
    {skip};
}}

int main(int argc, char **argv) {{
    int probe = argc > 1;
    if (probe) {{
        struct sigaction action = {{ .sa_sigaction = on_illegal, .sa_flags = SA_SIGINFO | SA_NODEFER }};
        sigaction(SIGILL, &action, 0);
        sigaction(SIGFPE, &action, 0);
        sigaction(SIGTRAP, &action, 0);
        sigaction(SIGSEGV, &action, 0);
        sigaction(SIGBUS, &action, 0);
    }}
    for (unsigned i = 0; i < count; i++) {{
        seeds = (seed + 1) * 0x9E3779B97F4A7C15ull + (ids[i] + 1) * 0xD1342543DE82EF95ull;
        for (int j = 0; j < 4; j++) next();
        for (unsigned j = 0; j < SCRATCH / 8; j++) {{
            uint64_t val = number();
            memcpy(state.scratch + 8 * j, &val, 8);
        }}
        {fill}
        illegal = 0;
        enter(cases[i]);
        {after}
        if (probe) putchar('0' + illegal); else fwrite(&state, 1, sizeof state, stdout);
    }}
    return 0;
}}
"""


class Aarch64:
    toolchain = ("aarch64", "aarch64-buildroot-linux-gnu")
    qemu = ["qemu-aarch64", "-cpu", "max"]
    flags = ["-O1", "-no-pie", "-march=armv8.1-a"]
    directive = ".inst"
    fields = "uint64_t x[10]; uint64_t sp; uint64_t flags, fpcr, fpsr; uint64_t pad[2]; uint64_t v[16][2];"
    # x8 points to the scratch memory and x9 is a small index
    fill = """
        for (int j = 0; j < 8; j++) state.x[j] = integer();
        state.x[8] = (uintptr_t)state.scratch + SCRATCH / 2;
        state.x[9] = next() % 17;
        state.flags = next() & 0xF0000000;
        state.fpcr = (next() % 4 ? 0 : next() % 16) << 22;
        state.fpsr = 0;
        for (int j = 0; j < 32; j++) state.v[j / 2][j % 2] = number();
    """
    skip = "uc->uc_mcontext.pc += 4"
    # x28 points to the registers, x27 holds the return address
    enter = """
    .text
    .globl enter
    enter:
        stp x27, x28, [sp, #-112]!
        stp x29, x30, [sp, #16]
        stp d8, d9, [sp, #32]
        stp d10, d11, [sp, #48]
        stp d12, d13, [sp, #64]
        stp d14, d15, [sp, #80]
        mov x16, x0
        adrp x28, state
        add x28, x28, :lo12:state
        ldp x0, x1, [x28, #88]
        msr nzcv, x0
        msr fpcr, x1
        ldr x1, [x28, #104]
        msr fpsr, x1
        add x1, x28, #128
        ldp q0, q1, [x1]
        ldp q2, q3, [x1, #32]
        ldp q4, q5, [x1, #64]
        ldp q6, q7, [x1, #96]
        ldp q8, q9, [x1, #128]
        ldp q10, q11, [x1, #160]
        ldp q12, q13, [x1, #192]
        ldp q14, q15, [x1, #224]
        ldp x0, x1, [x28]
        ldp x2, x3, [x28, #16]
        ldp x4, x5, [x28, #32]
        ldp x6, x7, [x28, #48]
        ldp x8, x9, [x28, #64]
        blr x16
        stp x0, x1, [x28]
        stp x2, x3, [x28, #16]
        stp x4, x5, [x28, #32]
        stp x6, x7, [x28, #48]
        stp x8, x9, [x28, #64]
        mrs x0, nzcv
        mrs x1, fpcr
        stp x0, x1, [x28, #88]
        mrs x1, fpsr
        // Both emulators may disagree on underflow of results that round up to
        // the smallest normal number
        and x1, x1, #~8
        // The host does not report small numbers that it takes for zero
        mrs x0, fpcr
        tbz x0, #24, 1f
        mov x0, #0x90
        bic x1, x1, x0
    1:  str x1, [x28, #104]
        msr fpcr, xzr
        add x1, x28, #128
        stp q0, q1, [x1]
        stp q2, q3, [x1, #32]
        stp q4, q5, [x1, #64]
        stp q6, q7, [x1, #96]
        stp q8, q9, [x1, #128]
        stp q10, q11, [x1, #160]
        stp q12, q13, [x1, #192]
        stp q14, q15, [x1, #224]
        ldp x29, x30, [sp, #16]
        ldp d8, d9, [sp, #32]
        ldp d10, d11, [sp, #48]
        ldp d12, d13, [sp, #64]
        ldp d14, d15, [sp, #80]
        ldp x27, x28, [sp], #112
        ret
    """
    ret = "ret"
    names = [f"x{i}" for i in range(10)] + ["sp", "nzcv", "fpcr", "fpsr", "pad", "pad"] \
        + [f"v{i}.{half}" for i in range(16) for half in ("low", "high")]
    # Extensions that the emulator does not claim to have
    missing = re.compile(
        r"^(aes|sha|sm[34]|rax|eor3|xar|bcax|[su]dot|su?dot|us?dot|[su]mmla|usmmla|bf|fcmla|fcadd|fmlal|fmlsl|sqrdmla|sqrdmls|"
        r"pac|aut|xpac|irg|gmi|subp|cmpp|addg|subg|stz?2?g|ldg|rmif|setf|cfinv|axflag|xaflag|frint(32|64)|fjcvtzs|"
        r"ldraa|ldrab|stlur|ldapur|ld64|st64|wfet|wfit|smax|smin|umax|umin|abs$|cnt$|ctz$|cpy|set[pmeg]|ldiapp|stilp|"
        r"ldclrp|ldsetp|swpp|stlr$|rprfm|sys|hint|movt|luti|fscale|famax|famin|fdot|fmlall|fmmla|f1cvtl|f2cvtl|bf1|bf2|fcvtn$xx|"
        r"rcw|ldtadd|ldtset|ldtclr|swpt|cast|fprcvt|tst$xx)")
    # The same names without an extension, which have a vector form
    vector_forms = re.compile(r"^(smax|smin|umax|umin|abs|cnt)")

    def words(self, rng):
        group = rng.choice(["imm", "reg", "reg", "simd", "simd", "simd", "mem", "mem"])
        word = rng.getrandbits(32)
        registers = [0, 5, 16, 10]
        if group == "imm":
            word = word & ~(7 << 26) | 4 << 26
        elif group == "reg":
            word = word & ~(7 << 25) | 5 << 25
        elif group == "simd":
            word |= 7 << 25
        else:
            word = word & ~(1 << 25) | 1 << 27
        for at in registers:
            if rng.random() < 0.85:
                val = 31 if rng.random() < 0.05 else rng.randrange(8)
                word = word & ~(31 << at) | val << at
        if group == "mem":
            word = word & ~(31 << 5) | 8 << 5
            # Small offsets, and x9 as the index
            if word >> 27 & 7 == 7 and word >> 24 & 1:
                word &= ~(0xFF << 14)
            if word >> 27 & 7 == 7 and not word >> 24 & 1 and word >> 21 & 1 and word >> 10 & 3 == 2:
                word = word & ~(31 << 16) | 9 << 16
            if word >> 27 & 7 == 5:
                offset = rng.randrange(-16, 16) & 0x7F
                word = word & ~(0x7F << 15) | offset << 15
            if word >> 26 & 15 == 3:
                word = word & ~(31 << 16) | rng.choice([0, 9, 31]) << 16
        return word

    def accept(self, text):
        name = text.split()[0]
        if self.missing.match(name) and not (self.vector_forms.match(name) and re.search(r"\bv\d|[bhsd]\d+,", text)):
            return False
        if re.match(r"^(b|bl|br|blr|ret|b\..*|bc\..*|cbn?z|tbn?z|svc|hvc|smc|brk|hlt|msr|mrs|dcps.|udf|eret.*|drps|.inst|adrp?)$", name):
            return False
        # Half-precision arithmetic needs an extension, conversions do not
        if re.search(r"\bv\d+\.[48]h\b", text) and name.startswith("f") and not re.match("fcvt(n|l)2?$", name): return False
        if re.search(r"\bh\d+\b", text) and (name.startswith("f") and name != "fcvt" or name.endswith("cvtf")): return False
        if re.search(r"\.[48]h", text) and name.endswith("cvtf") or "undefined" in text or "unallocated" in text: return False
        for kind, number in re.findall(r"\b([xwvqdshb])(\d+)\b", text):
            number = int(number)
            if kind in "xw" and number > 9 or kind not in "xw" and number > 15: return False
        if "sp" in text.replace("sp]", "") or "[sp" in text or re.search(r"\bz\d|\bp\d|za", text): return False
        if name[:2] in ("ld", "st", "pr", "ca", "sw", "ub") and "[" in text:
            if "[x8" not in text: return False
            # The base register must not double as a target with write-back
            if re.search(r"\b[xw]8\b.*\[", text) or re.search(r"\b[xw]8\b", text.split("]")[-1]): return False
        elif name.startswith("ldr") or name.startswith("prfm") or name.startswith("ldrsw"):
            return False
        # A status register that overlaps another operand has no defined result
        if name.startswith("stx") or name.startswith("stlx"): return False
        return True

    def key(self, text):
        return re.sub(r"#?-?0x[0-9a-f]+|#-?[0-9.e+-]+|\b([xwvqdshb])(?:\d+|zr)\b", lambda m: m.group(1) or "#", text.split("//")[0])


class X86:
    """Runs on the host itself, which is the best reference there is."""

    qemu = None
    skip = "uc->uc_mcontext.gregs[IP] = (uintptr_t)resume"
    ret = "ret"
    prelude = "extern char resume[];"
    # Instructions that would leave the case, reach beyond the scratch memory, or
    # read what differs between machines
    unwanted = re.compile(
        r"^(j|call|ret|iret|lret|lcall|ljmp|sys|int|into|ud|hlt|in|out|ins|outs|push|pop|enter|leave|loop|bound|cli|sti|"
        r"cpuid|rd|wr|xget|xset|xsave|xrst|fx|ldmx|stmx|clflush|clwb|cldemote|clzero|clac|stac|monitor|mwait|umon|umwait|"
        r"tpause|l[defgs]s|lgdt|lidt|lldt|lmsw|ltr|lar|lsl|sgdt|sidt|sldt|smsw|str |emms|ver[rw]|swapgs|inv|wbinvd|vm|v|encl|getsec|"
        r"skinit|svm|xbegin|xend|xabort|xtest|prefetch|data16|addr|rex|lock|rep|bnd|cs|ds|es|ss|fs|gs|\\(bad\\)|nop|endbr|"
        r"pconfig|rsm|arpl|movabs|maskmov|aes|sha|pclmul|gf2p8|adcx|adox|mulx|pdep|pext|bextr|bls|tzmsk|bzhi|andn[lq ]|rorx|"
        r"sar[xlq]x|sh[lr]x|f(n?stenv|ldenv|n?save|rstor|n?init|wait)|rmp|ptwrite|movdir|enq|serialize|xsusldtrk|"
        r"xresldtrk|senduipi|uiret|testui|stui|clui|hreset|cmpxchg16b|extrq|insertq|movnts|phmin$|lwpins|lwpval|llwpcb|slwpcb|"
        r"pf|pi2f|pswapd|femms|pavgusb|pmulhrw |paddsiw|pdistib|pmachriw|psubsiw|pmvz|pmagw|pmvn|pmvl|pmvg|mov[sz]?[bwlq]? %[c-g]s|"
        r"mov.*%[c-g]s|sal[cq]?$|salc|icebp|ffreep|f(sin|cos|sincos|ptan|patan|2xm1|yl2x|yl2xp1)$|cmc$x)")

    def words(self, rng):
        prefix = rng.choice([b"", b"", b"", b"\x66", b"\x66", b"\xf2", b"\xf3"])
        rex = bytes([0x40 | rng.getrandbits(4) & self.rex_bits]) if self.rex_bits and rng.random() < 0.4 else b""
        opcode = rng.choice([
            lambda: bytes([rng.getrandbits(8)]), lambda: bytes([rng.getrandbits(8)]),
            lambda: b"\x0f" + bytes([rng.getrandbits(8)]), lambda: b"\x0f" + bytes([rng.getrandbits(8)]),
            lambda: b"\x0f\x38" + bytes([rng.getrandbits(6)]), lambda: b"\x0f\x3a" + bytes([rng.choice([rng.getrandbits(5), 0x40, 0x41, 0x42, 0x60, 0x61, 0x62, 0x63])]),
            lambda: bytes([0xD8 + rng.getrandbits(3)]),
        ])()
        if rng.random() < 0.6:
            rest = bytes([0xC0 | rng.getrandbits(6)])
        else:
            # disp8(base), and disp8(base, index, scale)
            reg = rng.getrandbits(3) << 3
            rest = rng.choice([bytes([0x43 | reg]), bytes([0x44 | reg, 0x03 | rng.getrandbits(2) << 6 | self.index << 3])])
            if rest[0] & 7 == 4 and not self.index_rex: pass
            elif rest[0] & 7 == 4: rex = bytes([(rex or b"\x40")[0] & 0x4D | 2])
            else: rex = bytes([rex[0] & 0x4E]) if rex else rex
        return prefix + rex + opcode + rest + rng.randbytes(9)

    def draw(self, rng, count, only, work):
        words = [self.words(rng) for _ in range(max(count * 10, 80000))]
        source = work / "words.s"
        source.write_text("\n".join(
            f".type c{i}, @function\nc{i}: .byte {','.join(map(str, word))}" for i, word in enumerate(words)) + "\n")
        subprocess.run([tool(self, "gcc"), "-c", "-o", work / "words.o", source], check=True)
        listing = subprocess.run([tool(self, "objdump"), "-d", "-w", "-z", work / "words.o"], check=True, capture_output=True, text=True)
        forms = defaultdict(list)
        first = False
        for line in listing.stdout.splitlines():
            if line.endswith(">:"):
                first = True
                continue
            if not first: continue
            first = False
            match = re.match(r"^\s*[0-9a-f]+:\s+((?:[0-9a-f]{2} )+)\s*(.*)$", line)
            if not match: continue
            code, text = bytes.fromhex(match.group(1)), re.sub(r"\s+", " ", match.group(2).strip())
            if not text or not self.accept(text) or only and not re.search(only, text): continue
            forms[self.key(text)].append((code, text))
        return share(list(forms.values()), count, rng), len(forms)

    def accept(self, text):
        name = text.split()[0]
        if self.unwanted.match(text) or "bad" in text or "rip" in text or "%mm" in text or "ymm" in text: return False
        for register in re.findall(r"%(\w+)", text):
            if register not in self.allowed and register != "st": return False
        memory = re.search(r"(-?0x[0-9a-f]+|-?\d+)?\(([^)]*)\)", text.replace("%st(", "%st["))
        if memory:
            if not re.fullmatch(self.base, memory.group(2)): return False
            # Bit offsets in a register reach anywhere
            if re.match(r"bt[src]?[wlq]? %", text): return False
            # Operands that must lie on a boundary get one
            if int(memory.group(1) or "0", 16 if "x" in (memory.group(1) or "") else 10) % 16 and not self.unaligned(name): return False
            if "," in memory.group(2) and not self.unaligned(name): return False
        elif re.search(r"(^|[ ,])-?0x[0-9a-f]+(,|$)", re.sub(r"\$-?0x[0-9a-f]+", "", text)):
            return False
        # Counts beyond 16 bits have no defined result
        if re.match(r"(shld|shrd)w? .*%(ax|cx|dx|bp|r\d+w)\b", text): return False
        return True

    @staticmethod
    def unaligned(name):
        return not re.search(r"^(p|cvt|round|blend|and[np]|or[p]|xorp|unpck|shuf|mov[ahnsd]|mpsad|insert|add[ps]|sub[ps]|mul[ps]|div[ps]|"
                             r"min|max|sqrt|rcp|rsqrt|cmp[a-z]*[ps][sd]|h(add|sub)|addsub|dpp|u?comis|extract|lddqu)", name) \
            or name in ("movups", "movupd", "movdqu", "movss", "movsd", "movd", "movq", "lddqu")

    def key(self, text):
        text = re.sub(r"\$?-?0x[0-9a-f]+", "#", text)
        def shape(match):
            name = match.group(1)
            if name.startswith("xmm") or name == "st": return "%" + name[:2]
            if name in ("ah", "bh", "ch", "dh"): return "%high"
            return "%" + (name[-1] if name[-1] in "lbwd" else "r") + str(len(name) > 2)
        return re.sub(r"%(\w+)", shape, text)

    def undefined(self, text):
        """Flags that the instruction leaves undefined."""
        cf, pf, af, zf, sf, of = 1, 4, 0x10, 0x40, 0x80, 0x800
        name = text.split()[0]
        if re.match(r"(and|or|xor|test)[bwlq]?$", name): return af
        if re.match(r"(shl|shr|sar|sal)[bwlq]?$", name):
            once = re.match(r"\w+ \$0x1,|\w+ (?:%\w+|[-0-9a-fx]*\([^)]*\))$", text)
            narrow = re.search(r"(^\w+[bw] )|%([a-ds][lhix]|[sdb][ip]l?|r\d+[bw])$", text)
            return af | (0 if once else of) | (cf if narrow and not once else 0)
        if re.match(r"(rol|ror|rcl|rcr)[bwlq]?$", name): return of
        if re.match(r"sh[lr]d", name): return af | of
        if re.match(r"i?mul[bwlq]?$", name): return sf | zf | af | pf
        if re.match(r"i?div[bwlq]?$", name): return cf | pf | af | zf | sf | of
        if re.match(r"bt", name): return of | sf | af | pf
        if re.match(r"(bsf|bsr)", name): return cf | of | sf | af | pf
        if re.match(r"(tzcnt|lzcnt)", name): return of | sf | af | pf
        if name in ("aam", "aad"): return of | af | cf
        if name in ("daa", "das"): return of
        if name in ("aaa", "aas"): return of | sf | zf | pf
        return 0


class X8664(X86):
    toolchain = ("x86-64", "x86_64-buildroot-linux-gnu")
    flags = ["-O1", "-no-pie", "-mno-red-zone"]
    directive = ".byte"
    loader = "lib/ld-linux-x86-64.so.2"
    rex_bits = 15
    index, index_rex = 1, True      # r9
    base = r"%rbx(,%r9,\d)?"
    order = ["rax", "rcx", "rdx", "rbx", "rbp", "rsi", "rdi", "r8", "r9", "r10", "r11"]
    allowed = set(order) | {"e" + r for r in ("ax", "cx", "dx", "bp")} | {f"r{n}d" for n in range(8, 12)} \
        | {"ax", "cx", "dx", "bp"} | {f"r{n}w" for n in range(8, 12)} | {"al", "cl", "dl", "ah", "ch", "dh", "bpl"} \
        | {f"r{n}b" for n in range(8, 12)} | {f"xmm{n}" for n in range(16)}
    fields = "uint64_t x[11]; uint64_t flags; uint64_t pad[4]; uint8_t fx[512];"
    defines = "#define IP REG_RIP\n#define FLOATS 16\n"
    fill = """
        for (int j = 0; j < 11; j++) state.x[j] = integer();
        state.x[3] = (uintptr_t)state.scratch + SCRATCH / 2;
        state.x[5] = (uintptr_t)state.scratch + 256;
        state.x[6] = (uintptr_t)state.scratch + 768;
        state.x[8] = (next() % 3) * 16;
        fill_fx();
    """
    names = order + ["flags"] + ["pad"] * 4 + [f"fx+{8 * i}" for i in range(64)]

    @property
    def enter(self):
        load = "\n".join(f"mov state+{8 * i}(%rip), %{r}" for i, r in enumerate(self.order))
        save = "\n".join(f"mov %{r}, state+{8 * i}(%rip)" for i, r in enumerate(self.order))
        return f"""
        .data
        .balign 8
        target: .quad 0
        normal: .long 0x1F80
        .text
        .globl enter, resume
        enter:
            push %rbx; push %rbp; push %r12; push %r13; push %r14; push %r15; sub $8, %rsp
            mov %rdi, target(%rip)
            fxrstor state+128(%rip)
            pushq state+88(%rip)
            popfq
            {load}
            call *target(%rip)
            jmp 1f
        resume:
            lea 8(%rsp), %rsp
        1:  {save}
            pushfq
            popq state+88(%rip)
            cld
            fxsave state+128(%rip)
            fninit
            ldmxcsr normal(%rip)
            add $8, %rsp; pop %r15; pop %r14; pop %r13; pop %r12; pop %rbp; pop %rbx
            ret
        """


class I386(X86):
    toolchain = ("x86-i686", "i686-buildroot-linux-gnu")
    flags = ["-O1", "-no-pie"]
    directive = ".byte"
    loader = "lib/ld-linux.so.2"
    pointer = ".long"
    unit = 4
    rex_bits = 0
    index, index_rex = 1, False     # ecx
    base = r"%ebx(,%ecx,\d)?"
    order = ["eax", "ecx", "edx", "ebx", "ebp", "esi", "edi"]
    allowed = {"eax", "ecx", "edx", "ebp", "ebx", "ax", "cx", "dx", "bp", "al", "cl", "dl", "ah", "ch", "dh", "esi", "edi"} \
        | {f"xmm{n}" for n in range(8)}
    fields = "uint32_t x[7]; uint32_t flags; uint32_t pad[24]; uint8_t fx[512];"
    defines = "#define IP REG_EIP\n#define FLOATS 8\n"
    fill = """
        for (int j = 0; j < 7; j++) state.x[j] = integer();
        state.x[3] = (uintptr_t)state.scratch + SCRATCH / 2;
        state.x[5] = (uintptr_t)state.scratch + 256;
        state.x[6] = (uintptr_t)state.scratch + 768;
        state.x[1] = (next() % 3) * 16;
        fill_fx();
    """
    names = order + ["flags"] + ["pad"] * 24 + [f"fx+{4 * i}" for i in range(128)]

    @property
    def enter(self):
        load = "\n".join(f"mov state+{4 * i}, %{r}" for i, r in enumerate(self.order))
        save = "\n".join(f"mov %{r}, state+{4 * i}" for i, r in enumerate(self.order))
        return f"""
        .data
        target: .long 0
        normal: .long 0x1F80
        .text
        .globl enter, resume
        enter:
            mov 4(%esp), %eax
            push %ebx; push %ebp; push %esi; push %edi
            mov %eax, target
            fxrstor state+128
            pushl state+28
            popfl
            {load}
            call *target
            jmp 1f
        resume:
            lea 4(%esp), %esp
        1:  {save}
            pushfl
            popl state+28
            cld
            fxsave state+128
            fninit
            ldmxcsr normal
            pop %edi; pop %esi; pop %ebp; pop %ebx
            ret
        """


FILL_FX = """
static void fill_fx(void) {{
    static const uint16_t rounding[] = {{ 0x037F, 0x037F, 0x037F, 0x077F, 0x0B7F, 0x0F7F, 0x027F, 0x007F }};
    memset(state.fx, 0, sizeof state.fx);
    uint16_t control = PICK(rounding), status = (next() % 8) << 11;
    memcpy(state.fx, &control, 2);
    memcpy(state.fx + 2, &status, 2);
    state.fx[4] = next() % 4 ? 0xFF : next();
    uint32_t mxcsr = 0x1F80 | (next() % 3 ? 0 : (next() % 4) << 13);
    memcpy(state.fx + 24, &mxcsr, 4);
    for (int i = 0; i < 8; i++) {{
        uint64_t fraction = number();
        uint16_t top = next() % 2 << 15;
        switch (next() % 6) {{
            case 0: fraction = 0; break;
            case 1: top |= 0x7FFF; fraction = next() % 2 ? 1ull << 63 : fraction | 1ull << 63; break;
            case 2: top |= 0x3FFF + next() % 66; fraction = (1ull << 63) | (uint64_t)next() << (next() % 63); break;
            case 3: top |= 0x3FFF + next() % 20; fraction = (1ull + next() % 1000) << 53 | 1ull << 63; break;
            default: top |= 0x3FF0 + next() % 32; fraction |= 1ull << 63; break;
        }}
        memcpy(state.fx + 32 + 16 * i, &fraction, 8);
        memcpy(state.fx + 40 + 16 * i, &top, 2);
    }}
    for (int i = 0; i < 2 * FLOATS; i++) {{
        uint64_t val = number();
        memcpy(state.fx + 160 + 8 * i, &val, 8);
    }}
    state.flags = next() & 0x8D5;
}}
"""

class Mips:
    """All forms of MIPS. The registers $2 to $5 hold 32-bit values with their
    sign extended, because the narrow instructions of MIPS64 expect nothing else.
    $10 points to the scratch memory and $11 is a small index."""
    fields = "uint64_t r[8]; uint64_t hi, lo; uint64_t fcsr, pad; uint64_t f[16];"
    fill = """
        for (int j = 0; j < 8; j++) state.r[j] = j < 4 ? (uint64_t)(int64_t)(int32_t)integer() : integer();
        // A zero divisor has no defined result
        state.r[0] |= 1;
        state.hi = (int64_t)(int32_t)integer();
        state.lo = (int64_t)(int32_t)integer();
        state.fcsr = (next() % 4 ? 0 : next() % 4) | (next() & 0xFE800000);
        for (int j = 0; j < 16; j++) state.f[j] = number();
    """
    skip = "uc->uc_mcontext.pc += 4"
    directive = ".word"
    # The instruction takes the place of a delay slot otherwise
    ret = "jr $31\n    nop"
    names = [f"r{i}" for i in range(2, 10)] + ["hi", "lo", "fcsr", "pad"] + [f"f{i}" for i in range(16)]
    listing = ["-M", "gpr-names=numeric,fpr-names=numeric"]
    unwanted = re.compile(
        r"^(b|j|syscall|sdbbp|d?m[ft]c[02]|d?m[ft]h?c[02]|rdhwr|rdpgpr|wrpgpr|wait|eret|deret|sync|cache|pref|[ls][ld]x?c2|"
        r"ll|sc|c[tf]c[0-3]|tlb|ei|di|c[0-3]$|cop|addsc|addwc|modsub|dextp|\.word|d?mfc3|d?mtc3|lwc[23]|swc[23]|ldc[23]|sdc[23]|.*\.ps|.*\.ob|.*\.qh|"
        r"cvt\.ps|pause|ehb|ssnop|jalx|.*abs2|bc|prefx|movn\.l|yield|fork|mftr|mttr|dmt|emt|dvp|evp|hypcall|ginv|"
        r"alnv|rsqrt[12]|recip[12]|undefined|udi|cabs|d?lsa|[a-z_]+\.(qb|ph|ob|qh|pw|[lw]|s)(\.|$)|"
        r"[a-z_]+_s?[ra]*\.|dextr|extr|insv|bitrev|dpa|dps|repl|shilo|mthlip|maq|mulsa|append|balign|prepend|dshilo|dmth|dinsv|lbux|lhx|lwx$|ldx)")
    # Formats of numbers share their suffixes with the DSP instructions
    numbers = re.compile(r"^(c\.[a-z]+|add|sub|mul|div|sqrt|abs|mov[ftzn]?|neg|recip|rsqrt|n?madd|n?msub|cvt\.[sdwl]|(trunc|round|ceil|floor)\.[wl])"
                         r"\.[sdwl]$")
    narrow = re.compile(r"^(add|addu|addi|addiu|sub|subu|neg|negu|mul|mult|multu|div|divu|madd|maddu|msub|msubu|sll|srl|sra|"
                        r"sllv|srlv|srav|rorv?|rotrv?|move|clz|clo|ext|ins|seb|seh|wsbh)$")

    def __init__(self, wide, big, pointer):
        self.wide, self.big = wide, big
        self.pointer = ".dword" if pointer == 8 else ".word"
        load, store, at = ("ld", "sd", 0) if wide else ("lw", "sw", 4 * big)
        wide_pointer = pointer == 8
        restore = "\n".join(f"{load} ${j + 2}, {8 * j + at}($16)" for j in range(8))
        save = "\n".join(f"{store} ${j + 2}, {8 * j + at}($16)" for j in range(8))
        # Without 64-bit floating-point registers, pairs of them share a slot
        step = 1 if wide else 2
        self.enter = f"""
        .set noreorder
        .set noat
        .set nomacro
        .globl enter
        .type enter, @function
        .ent enter
        enter:
            {"daddiu" if wide_pointer else "addiu"} $sp, $sp, -64
            {store} $16, 24($sp)
            {store} $31, 32($sp)
            move $25, $4
            .set macro
            {"dla" if wide_pointer else "la"} $16, state
            .set nomacro
            lw $12, {80 + 4 * big}($16)
            ctc1 $12, $31
            {load} $12, {64 + at}($16)
            mthi $12
            {load} $12, {72 + at}($16)
            mtlo $12
            {chr(10).join(f"ldc1 $f{j}, {96 + 8 * (j // step)}($16)" for j in range(0, 16, step))}
            {restore}
            {"daddiu" if wide_pointer else "addiu"} $10, $16, 224+512
            andi $11, $9, 15
            jalr $25
            nop
            {save}
            mfhi $12
            {store} $12, {64 + at}($16)
            mflo $12
            {store} $12, {72 + at}($16)
            cfc1 $12, $31
            # Leave out the causes of the last instruction. Older processors mark
            # quiet NaNs the other way around, so the host raises the invalid flag
            # for the wrong ones.
            .set macro
            li $13, 0xFFFC0FBF - 0x100000000
            .set nomacro
            and $12, $12, $13
            sw $12, {80 + 4 * big}($16)
            {chr(10).join(f"sdc1 $f{j}, {96 + 8 * (j // step)}($16)" for j in range(0, 16, step))}
            ctc1 $0, $31
            {load} $16, 24($sp)
            {load} $31, 32($sp)
            jr $31
            {"daddiu" if wide_pointer else "addiu"} $sp, $sp, 64
        .end enter
        """

    def words(self, rng):
        word = rng.getrandbits(32)
        kind = rng.choice(["special", "special", "special2", "special3", "immediate", "float", "float", "float", "indexed", "memory"])
        opcode = {"special": lambda: 0, "special2": lambda: 28, "special3": lambda: 31, "float": lambda: 17, "indexed": lambda: 19,
                  "immediate": lambda: rng.choice([8, 9, 10, 11, 12, 13, 14, 15, 24, 25]),
                  "memory": lambda: rng.choice([26, 27, *range(32, 64)])}[kind]()
        word = word & 0x3FFFFFF | opcode << 26
        floating = kind in ("float", "indexed")
        for at in (21, 16, 11, 6):
            if at == 21 and kind == "float":
                if rng.random() < 0.9: word = word & ~(31 << 21) | rng.choice([0, 1, 3, 4, 5, 7, 16, 16, 17, 17, 20, 21]) << 21
                continue
            if at == 6 and not floating: continue
            if rng.random() < 0.9:
                word = word & ~(31 << at) | (rng.randrange(16) if floating else rng.choice([0, *range(2, 10)])) << at
        if kind in ("special", "special2") and rng.random() < 0.6: word &= ~(31 << 6)
        if kind == "special3" and rng.random() < 0.5: word &= ~(31 << 21)
        if kind == "float" and rng.random() < 0.5 and word & 0x3F < 48: word &= ~(31 << 16)
        if kind == "float" and word >> 21 & 31 < 8: word &= ~0x7FF
        if kind == "memory":
            word = word & ~(31 << 21 | 0xFFFF) | 10 << 21 | rng.randrange(-16, 17) & 0xFFFF
        if kind == "indexed" and word & 0x3F < 16: word = word & ~(1023 << 16) | 10 << 21 | 11 << 16
        return word

    def accept(self, text):
        name = text.split()[0]
        if self.unwanted.match(name) and not self.numbers.match(name) or "0x" in name or "<" in text: return False
        if ".ps" in name or ".ob" in name or ".qb" in name or name.startswith("ext") and name != "ext": return False
        # Pairs of narrow registers start at an even one
        if not self.wide and (".d" in name or "dc1" in name or "xc1" in name) and re.search(r"\$f\d*[13579]\b", text): return False
        for number in re.findall(r"\$(\d+)\b", text):
            if int(number) not in (0, *range(2, 12)): return False
        for number in re.findall(r"\$f(\d+)\b", text):
            if int(number) > 15: return False
        # $10 and $11 keep their values
        if re.search(r"\$1[01]\b(?!\))", re.sub(r"\$11\(\$10\)", "", text)): return False
        operands = re.findall(r"\$(\d+)\b", text)
        if re.match(r"d?divu?$", name) and operands[-1:] != ["2"]: return False
        if self.wide and self.narrow.match(name) and any(int(number) > 5 for number in operands): return False
        return True

    def key(self, text):
        return re.sub(r"\$f\d+|\$\d+|\b-?\d+\b|0x[0-9a-f]+", lambda m: "$f" if m.group(0).startswith("$f") else "#", text)

    def same(self, text, name, first, second):
        """A narrow result leaves the upper half of a wide register undefined."""
        name_ok = re.match(r"f\d+$", name) and self.wide
        low = 0xFFFFFFFF
        one, two = (int.from_bytes(part, "big" if self.big else "little") for part in (first, second))
        target = re.search(r"\$f\d+", text.split(",", 1)[1] if text.startswith("mtc1") else text)
        narrow = re.search(r"^(mtc1|lwc1|lwxc1|cvt\.[sw]|(trunc|round|ceil|floor)\.w|(add|sub|mul|div|sqrt|abs|mov|movf|movt|movz|movn|neg|recip|"
                           r"rsqrt|n?madd|n?msub)\.s)", text)
        return bool(name_ok and narrow and target and target.group(0)[1:] == name and one & low == two & low)


def mips(directory, triple, qemu, cpu, march, wide, big, pointer, *options):
    class Variant(Mips):
        toolchain = (directory, triple + "-buildroot-linux-gnu")
        assemble = [f"-march={march}"]
        flags = ["-O1", "-no-pie", f"-march={march}", *options]

        def __init__(self): super().__init__(wide, big, pointer)
    Variant.qemu = [qemu, "-cpu", cpu]
    return Variant


class Arm:
    """A32 instructions, with a condition on some of them. r8 points to the
    scratch memory and r9 is a small index."""

    toolchain = ("armv7-eabihf", "arm-buildroot-linux-gnueabihf")
    qemu = ["qemu-arm", "-cpu", "cortex-a15"]
    flags = ["-O1", "-no-pie", "-marm", "-march=armv7ve", "-mfpu=vfpv4"]
    # The processor would execute NEON instructions, which the emulator does not claim
    assemble = ["-march=armv7ve", "-mfpu=vfpv4"]
    directive = ".inst"
    pointer = ".word"
    unit = 4
    thumb = False
    fields = "uint32_t r[10]; uint32_t cpsr, fpscr; uint64_t pad[2]; uint64_t d[16];"
    fill = """
        for (int j = 0; j < 8; j++) state.r[j] = integer();
        state.r[8] = (uintptr_t)state.scratch + SCRATCH / 2;
        state.r[9] = next() % 17;
        state.cpsr = next() & 0xF80F0000;
        state.fpscr = (next() % 4 ? 0 : next() % 16) << 22 | (next() & 0xF0000000);
        for (int j = 0; j < 16; j++) state.d[j] = number();
    """
    # Return from the case, and forget an IT block
    skip = "uc->uc_mcontext.arm_pc = uc->uc_mcontext.arm_lr; uc->uc_mcontext.arm_cpsr &= ~0x0600FC20"
    enter = """
    .syntax unified
    .arm
    .globl enter
    .type enter, %function
    enter:
        push {r4-r11, lr}
        vpush {d8-d15}
        sub sp, sp, #4
        mov lr, r0
        movw r10, #:lower16:state
        movt r10, #:upper16:state
        ldr r0, [r10, #40]
        msr cpsr_fs, r0
        ldr r0, [r10, #44]
        vmsr fpscr, r0
        add r0, r10, #64
        vldmia r0, {d0-d15}
        ldmia r10, {r0-r9}
        mov r11, lr
        blx r11
        stmia r10, {r0-r9}
        mrs r0, cpsr
        movw r1, #0
        movt r1, #0xF80F
        and r0, r0, r1
        str r0, [r10, #40]
        vmrs r0, fpscr
        @ Leave out the same flags as above
        bic r0, r0, #8
        tst r0, #1 << 24
        bicne r0, r0, #0x90
        str r0, [r10, #44]
        mov r0, #0
        vmsr fpscr, r0
        add r0, r10, #64
        vstmia r0, {d0-d15}
        add sp, sp, #4
        vpop {d8-d15}
        pop {r4-r11, pc}
    """
    ret = "bx lr"
    names = [f"r{i}" for i in range(10)] + ["cpsr", "fpscr"] + ["pad"] * 4 + [f"s{i}" for i in range(32)]
    unwanted = re.compile(
        r"^(b|bl|blx|bx|bxj|b(l|lx|x|xj)?(eq|ne|cs|cc|mi|pl|vs|vc|hi|ls|ge|lt|gt|le|al)|cbn?z|tb[bh]|it[te]*|svc|bkpt|hlt|udf|swi|smc|hvc|eret|rfe|srs|cps|setend|"
        r"mcr|mrc|mcrr|mrrc|cdp|ldc|stc|lda|stl|crc32|sevl|wf[ei]|sev|yield|dbg|dcps|und|\.inst|\.word|\.short|undefined|"
        r"v.*\.([ius]?8|[ius]?16|[ius]64|p\d+|f16)(?!\.f)|vld[1-4]|vst[1-4]|vand|vbic|vorr|vorn|veor|vmvn|vbsl|vbi[tf]|vtb|vext|vdup|vswp|vsel|vrint|"
        r"vmaxnm|vminnm|vcvt[anpm]|vlldm|vlstm|vscclrm|aes|sha|bf[^ci]|w?ls|le|lctp|clrm|csel|cs[inv]|cinc|cset|pac|aut|bti|"
        r"f(ld|st)m|fldmx|ldrexd.*sp|mrs.*(spsr|_)|msr.*spsr|cfs|w[a-z]+|t?mi[art]|mra|mar|vmrs|vmsr)")

    def words(self, rng):
        word = rng.getrandbits(32)
        kind = rng.choice(["data", "data", "data", "multiply", "misc", "media", "media", "memory", "extra", "many",
                           "float", "float", "float", "floatmemory", "status"])
        cond = 14 if rng.random() < 0.6 else rng.randrange(14)
        registers = [16, 12, 8, 0]
        if kind == "data": word = word & 0x3FFFFFF
        elif kind == "multiply": word = word & 0x1FFFF0F | 0x90
        elif kind == "misc": word = word & 0x7FFFFF | 1 << 24
        elif kind == "media": word = word & 0x1FFFFFF | 3 << 25 | 1 << 4
        elif kind == "float":
            word = word & 0x7FFFFF | 14 << 24 | rng.getrandbits(1) << 23 | 10 << 8 | rng.getrandbits(1) << 8
            registers = []
            if rng.random() < 0.6: word = word & ~(1 << 4)
            if word >> 8 & 1 and not word >> 4 & 1: word &= ~(1 << 7 | 1 << 5 | 1 << 22) if rng.random() < 0.7 else ~0
            elif word >> 4 & 1: registers = [12]
        elif kind == "status":
            word = rng.choice([0x010F0000 | word & 0xF000, 0x0128F000 | (word & 0xC0000) | word & 15, 0x0320F000 | (word & 0xC0FFF)])
        for at in registers:
            if rng.random() < 0.92: word = word & ~(15 << at) | rng.randrange(8) << at
        if kind == "misc" and rng.random() < 0.8: word = word & ~(15 << 8)
        if kind == "media" and rng.random() < 0.6: word |= 15 << rng.choice([8, 12, 16, 16])
        if kind == "memory":
            word = word & 0x1F0FFFF & ~(1 << 25) | 1 << 26 | 8 << 16 | rng.getrandbits(2) << 22
            if rng.random() < 0.5: word = word & ~0xFFF | rng.randrange(65)
            else: word = word & ~0xFFF | 1 << 25 | rng.randrange(4) << 7 | 9 | (rng.getrandbits(2) << 5 if rng.random() < 0.2 else 0)
        if kind == "extra":
            word = word & 0x1F0FFFF | 8 << 16 | rng.randrange(1, 4) << 5 | 0x90
            word = word & ~0xF0F | (rng.getrandbits(1) << 22 and rng.randrange(64) & 0xF | 1 << 22 | rng.randrange(3) << 8 or 9)
        if kind == "many": word = word & 0x1B000FF | 4 << 25 | 8 << 16
        if kind == "floatmemory":
            word = word & 0x1F0F000 | 13 << 25 if False else word & 0x1F0F000 | 0x0C000000 | 8 << 16 | 10 << 8 | rng.getrandbits(1) << 8
            word |= rng.getrandbits(1) << 22 | rng.randrange(33)
        return word & 0x0FFFFFFF | cond << 28

    def defined(self, word, text):
        """Reject what the manual leaves open but objdump and QEMU accept."""
        if "illegal shifter" in text or re.match(r"[us]sat16.*#(1[6-9]|[23]\d)", text) or re.match(r"vcvt.*#-|tstp|teqp|cmpp|cmnp|m[rs][sr].*UNDEF|.*\?\?|.*\{\}|"
                                                         r"v(?!cvt|mov).*\.[ius]32|pl[di].*(\]!|\], #)|setpan|msr.*SPSR|v.*\[\d\]$", text): return False
        # These name their operand twice
        if self.thumb and word >> 20 in (0xFA9, 0xFAB) and word >> 7 & 1 and word >> 16 & 15 != word & 15: return False
        if re.match(r"(tst|teq|cmp|cmn)", text) and not self.thumb and not word >> 20 & 1: return False
        if re.match(r"vmov.*r\d, d\d+\[", text) and word >> 23 & 1: return False
        if re.match(r"(ld|st)rd", text) and not self.thumb and word >> 12 & 1: return False
        if re.match(r"[us]bfx", text):
            low, count = re.findall(r"#(\d+)", text)
            if int(low) + int(count) > 32: return False
        if any(int(number) > 31 for number in re.findall(r"\bs(\d+)", text)): return False
        span = re.search(r"\{[sd](\d+)-[sd](-?\d+)", text)
        if span and int(span.group(1)) >= int(span.group(2)): return False
        # Two results in one register
        both = re.match(r"(?:[us]m[ul][al]\w*|umaal\w*|smlsl\w*|ldrd\w*|vmov\w*) (r\d), (r\d)", text)
        return not (both and both.group(1) == both.group(2)) and not re.search(r"\[.*ror", text)

    def accept(self, text):
        if "UNPREDICTABLE" in text or "UNDEFINED" in text or "undefined" in text: return False
        text = text.split("@")[0].strip()
        name = text.split()[0]
        if self.unwanted.match(text) or "<" in text or re.search(r"\b(sl|fp|ip|sp|lr|pc|r1\d|q\d+|d1[6-9]|d[23]\d|apsr|spsr|r8_|CPSR_[a-z]*[xc])\b", text): return False
        if re.match(r"(ld|st|vld|vst|pld|pli|swp|push|pop)", name):
            if "[" in text and "[r8" not in text or "{" in text and not re.search(r"r8!?, ", text): return False
            # Neither the base nor the index may change through a load
            if re.search(r"\br[89]\b", re.sub(r"\[r8[^]]*\]|r8!?, \{", "", text).split("{")[0]) and not re.search(r"\], -?r9", text): return False
            if re.search(r"\br[89]\b.*\[", text) or "strex" in name: return False
            return True
        # The other instructions leave both registers alone
        first = re.split(r"[ ,]", text)[1] if " " in text else ""
        return first not in ("r8", "r9") and not re.search(r"mov.*r[89], (r\d, )?[sd]\d", text)

    def key(self, text):
        return re.sub(r"#?-?0x[0-9a-f]+|#-?[0-9.e+-]+|\b([rsd])\d+\b|\b(eq|ne|cs|cc|mi|pl|vs|vc|hi|ls|ge|lt|gt|le)\b",
                      lambda m: m.group(1) or "#", text.split("@")[0])


class Thumb(Arm):
    """T32 instructions. Every third one runs under an IT instruction."""

    assemble = ["-mthumb", *Arm.assemble]
    directive = ".inst"
    ret = "bx lr"
    thumb = True
    start = ".thumb\n.syntax unified"

    def label(self, i): return f".balign 4\n.thumb_func\n.type case_{i}, %function"

    def encode(self, number, word):
        prefix = f".inst.n {0xBF08 | (number // 3 % 14) << 4:#x}; " if number % 3 == 0 else ""
        return prefix + (f".inst.w {word:#x}" if word >> 16 else f".inst.n {word:#x}")

    def words(self, rng):
        word = rng.getrandbits(32)
        registers = []
        kind = rng.choice(["short", "short", "short", "data", "data", "constant", "constant", "plain", "registers", "registers",
                           "multiply", "long", "memory", "memory", "pairs", "many", "float"])
        if kind == "short":
            word = word & 0xFFFF
            if word >> 13 == 3 or word >> 12 == 8: word = word & ~(7 << 3) | 0
            return word
        if kind == "float":
            word = Arm.words(self, rng)
            while word >> 24 & 15 not in (12, 13, 14) or not 10 <= word >> 8 & 15 <= 11: word = Arm.words(self, rng)
            return word & 0x0FFFFFFF | 14 << 28
        if kind == "data": word, registers = word & 0x1FFFFFF & ~(1 << 15) | 0xEA000000, [16, 8, 0]
        elif kind == "constant": word, registers = word & 0x5FFFFFF & ~(1 << 15) | 0xF0000000, [16, 8]
        elif kind == "plain": word, registers = word & 0x5FFFFFF & ~(1 << 15) | 0xF2000000, [16, 8]
        elif kind == "registers": word, registers = word & 0xFFFFFF | 0xFA00F000, [16, 8, 0]
        elif kind == "multiply": word, registers = word & 0x7FFF3F | 0xFB000000, [16, 12, 8, 0]
        elif kind == "long": word, registers = word & 0x7FFFFF | 0xFB800000, [16, 12, 8, 0]
        elif kind == "memory":
            word, registers = word & 0x170F000 | 0xF8000000 | 8 << 16, [12]
            word |= rng.choice([lambda: 1 << 23 | rng.randrange(65), lambda: rng.randrange(4) << 4 | 9,
                                lambda: 1 << 11 | rng.randrange(8) << 8 | rng.randrange(65)])()
        elif kind == "pairs": word, registers = word & 0x1F0FF1F & ~0xC0 | 0xE8400000 | 8 << 16 | 1 << 24, [12, 8]
        elif kind == "many": word, registers = word & 0x1B000FF | 0xE8000000 | 8 << 16, []
        for at in registers:
            if rng.random() < 0.92: word = word & ~(15 << at) | rng.randrange(8) << at
            elif rng.random() < 0.5: word |= 15 << at
        if kind == "data" and rng.random() < 0.3: word |= 15 << 16
        if kind == "registers" and rng.random() < 0.4: word = word & ~0xF | word >> 16 & 0xF
        return word


ARCHES = {
    "aarch64": Aarch64, "x86_64": X8664, "i386": I386, "arm": Arm, "thumb": Thumb,
    "mips": mips("mips32", "mips", "qemu-mips", "24Kf", "mips32r2", False, True, 4, "-mfp32"),
    "mipsel": mips("mips32el", "mipsel", "qemu-mipsel", "24Kf", "mips32r2", False, False, 4, "-mfp32"),
    "mips64": mips("mips64", "mips64", "qemu-mips64", "MIPS64R2-generic", "mips64r2", True, True, 8),
    "mips64el": mips("mips64el", "mips64el", "qemu-mips64el", "MIPS64R2-generic", "mips64r2", True, False, 8),
}


def share(lists, count, rng):
    """Take the same number of cases from each form, as far as they go."""
    chosen = []
    rng.shuffle(lists)
    while len(chosen) < count and lists:
        for form in lists: chosen.append(form.pop())
        lists = [form for form in lists if form]
    return chosen[:count]


def tool(arch, name):
    directory, triple = arch.toolchain
    return str(TOOLCHAINS / directory / "bin" / f"{triple}-{name}")


def draw(arch, rng, count, only, work):
    """Choose instructions so that every form gets about the same share."""
    if hasattr(arch, "draw"): return arch.draw(rng, count, only, work)
    words = [arch.words(rng) for _ in range(max(count * 12, 60000))]
    source = work / "words.s"
    encode = getattr(arch, "encode", None)
    source.write_text("\n".join([getattr(arch, "start", "")] + [
        encode(1, word) if encode else f"{arch.directive} {word:#x}" for word in words]) + "\n")
    subprocess.run([tool(arch, "gcc"), "-c", *getattr(arch, "assemble", []), "-o", work / "words.o", source], check=True)
    listing = subprocess.run([tool(arch, "objdump"), "-d", "-z", *getattr(arch, "listing", []), work / "words.o"], check=True, capture_output=True, text=True)
    forms = defaultdict(list)
    for line in listing.stdout.splitlines():
        match = re.match(r"^\s*[0-9a-f]+:\s+([0-9a-f]{8}|[0-9a-f]{4}(?: [0-9a-f]{4})?)\s+(.*)$", line)
        if not match: continue
        word, text = int(match.group(1).replace(" ", ""), 16), match.group(2).strip()
        text = re.sub(r"\s+", " ", text)
        if hasattr(arch, "defined") and not arch.defined(word, text): continue
        if not text or not arch.accept(text) or only and not re.search(only, text): continue
        forms[arch.key(text)].append((word, text))
    return share(list(forms.values()), count, rng), len(forms)


def build(arch, cases, seed, work):
    x86 = isinstance(arch, X86)
    # The unit remembers the address of its last instruction
    after = "memset(state.fx + 5, 0, 19); memset(state.fx + 28, 0, 4); memset(state.fx + 160 + 16 * FLOATS, 0, 352 - 16 * FLOATS);" if x86 else ""
    harness = HARNESS.format(count=len(cases), seed=seed, fields=arch.fields, fill=arch.fill, skip=arch.skip, after=after,
                             defines=getattr(arch, "defines", ""), extra=FILL_FX.format() + arch.prelude if x86 else "")
    (work / "main.c").write_text(harness)
    lines = ['.section .note.GNU-stack, "", %progbits', ".text", arch.enter, ".data", ".globl cases", ".balign 8", "cases:"]
    lines += [f"{getattr(arch, 'pointer', '.quad')} case_{i}" for i in range(len(cases))]
    # A case keeps its random state when others drop out
    lines += [".globl ids", ".balign 4", "ids:"] + [f".long {number}" for number, *_ in cases]
    lines += [".text", getattr(arch, "start", "")]
    for i, (number, word, _) in enumerate(cases):
        encoding = ",".join(map(str, word)) if isinstance(word, bytes) else f"{word:#x}"
        code = arch.encode(number, word) if hasattr(arch, "encode") else f"{arch.directive} {encoding}"
        label = arch.label(i) if hasattr(arch, "label") else ""
        lines += [label, f"case_{i}:", f"    {code}", f"    {arch.ret}"]
    (work / "cases.s").write_text("\n".join(lines) + "\n")
    program = work / "program"
    subprocess.run([tool(arch, "gcc"), *arch.flags, "-o", program, work / "main.c", work / "cases.s"], check=True)
    return program


def case_at(arch, program, pc):
    """Number of the case that contains an address."""
    listing = subprocess.run([tool(arch, "nm"), "-n", program], check=True, capture_output=True, text=True)
    found = None
    for line in listing.stdout.splitlines():
        address, _, name = line.split()[-3:] if len(line.split()) == 3 else (None, None, "")
        if address is None or int(address, 16) > pc: continue
        found = int(name[5:]) if re.fullmatch(r"case_\d+", name) else None
    return found


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("binary")
    parser.add_argument("arch", choices=ARCHES)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--count", type=int, default=10000)
    parser.add_argument("--only")
    parser.add_argument("--engine", default="jit")
    args = parser.parse_args()
    arch = ARCHES[args.arch]()
    rng = random.Random(args.seed)
    directory, triple = arch.toolchain
    sysroot = TOOLCHAINS / directory / triple / "sysroot"
    if arch.qemu: reference = [*arch.qemu, "-L", str(sysroot)]
    else: reference = [sysroot / arch.loader, "--library-path", f"{sysroot}/lib:{sysroot}/usr/lib"]
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    with tempfile.TemporaryDirectory() as work:
        work = Path(work)
        cases, forms = draw(arch, rng, args.count, args.only, work)
        cases = [(number, *case) for number, case in enumerate(cases)]
        program = build(arch, cases, args.seed, work)
        probe = subprocess.run([*reference, program, "probe"], capture_output=True, timeout=600)
        if probe.returncode: sys.exit(f"The reference stopped with {probe.returncode}: {probe.stderr.decode()}")
        cases = [case for case, mark in zip(cases, probe.stdout.decode()) if mark == "0"]
        unsupported = []
        while True:
            program = build(arch, cases, args.seed, work)
            actual = subprocess.run([args.binary, "run", "--engine", args.engine, "--uninit", "off", "--divide-by-zero", "value", "--sysroot", sysroot,
                                     program], capture_output=True, timeout=1200)
            if actual.returncode == 0: break
            message = actual.stderr.decode()
            match = re.search(r"at pc (0x\w+)", message)
            index = case_at(arch, program, int(match.group(1), 16)) if match else None
            if index is None: sys.exit(f"NightCrawler stopped with {actual.returncode}: {message[-600:]}")
            found = cases[index]
            # Go on without this form
            unsupported.append((*found[1:], message.split("nightcrawler: ")[-1].split("(")[0]))
            cases = [case for case in cases if arch.key(case[2]) != arch.key(found[2])]
        expected = subprocess.run([*reference, program], capture_output=True, timeout=600)
        size = len(expected.stdout) // len(cases)
    failures = defaultdict(list)
    names = arch.names
    unit = getattr(arch, "unit", 8)
    for i, (_, word, text) in enumerate(cases):
        first, second = expected.stdout[i * size:(i + 1) * size], actual.stdout[i * size:(i + 1) * size]
        if first == second: continue
        differences = []
        for at in range(0, size, unit):
            if first[at:at + unit] != second[at:at + unit]:
                if names[at // unit:at // unit + 1] == ["flags"]:
                    one, two = (int.from_bytes(part[at:at + unit], "little") for part in (first, second))
                    if (one ^ two) & 0x8D5 & ~arch.undefined(text) == 0: continue
                name = names[at // unit] if at // unit < len(names) else f"memory+{at - (size - 1024)}"
                if hasattr(arch, "same") and arch.same(text, name, first[at:at + unit], second[at:at + unit]): continue
                differences.append(f"{name}: expected {first[at:at + unit][::-1].hex()}, here {second[at:at + unit][::-1].hex()}")
        if not differences: continue
        code = word.hex() if isinstance(word, bytes) else f"{word:#010x}"
        failures[arch.key(text)].append(f"{code} {text}: " + "; ".join(differences[:3]))
    for key, found in sorted(failures.items())[:60]: print(f"{len(found):4} {found[0]}")
    for word, text, reason in unsupported: print(f"{reason}: {word.hex() if isinstance(word, bytes) else hex(word)} {text}")
    print(f"{len(cases)} cases over {forms} forms, {sum(map(len, failures.values()))} failures in {len(failures)} forms")
    sys.exit(bool(failures or unsupported))


if __name__ == "__main__":
    main()
