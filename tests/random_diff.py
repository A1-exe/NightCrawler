#!/usr/bin/env python3
"""Compare NightCrawler with QEMU on random instructions.

The script draws random instruction words, keeps those that objdump and QEMU
both accept, and runs each one on a random set of registers. All registers,
flags and the memory around the base register must agree afterwards.

Usage: random_diff.py <nightcrawler binary> <arch> [--seed N] [--count N] [--only REGEX]
"""

import argparse
import random
import re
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
#include <signal.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <stdlib.h>
#include <ucontext.h>

#define SCRATCH 1024
struct state {{
    {fields}
    uint8_t scratch[SCRATCH] __attribute__((aligned(64)));
}} __attribute__((aligned(64))) state;

extern void enter(void *code);
extern void *cases[];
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
    }}
    for (unsigned i = 0; i < count; i++) {{
        seeds = (seed + 1) * 0x9E3779B97F4A7C15ull + (i + 1) * 0xD1342543DE82EF95ull;
        for (int j = 0; j < 4; j++) next();
        for (unsigned j = 0; j < SCRATCH / 8; j++) {{
            uint64_t val = number();
            memcpy(state.scratch + 8 * j, &val, 8);
        }}
        {fill}
        illegal = 0;
        enter(cases[i]);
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
        state.fpcr = (next() % 4 ? 0 : next() % 4) << 22;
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
        str x1, [x28, #104]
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


ARCHES = {"aarch64": Aarch64}


def tool(arch, name):
    directory, triple = arch.toolchain
    return str(TOOLCHAINS / directory / "bin" / f"{triple}-{name}")


def draw(arch, rng, count, only, work):
    """Choose instructions so that every form gets about the same share."""
    words = [arch.words(rng) for _ in range(max(count * 12, 60000))]
    source = work / "words.s"
    source.write_text("\n".join(f"{arch.directive} {word:#x}" for word in words) + "\n")
    subprocess.run([tool(arch, "gcc"), "-c", "-o", work / "words.o", source], check=True)
    listing = subprocess.run([tool(arch, "objdump"), "-d", "-z", work / "words.o"], check=True, capture_output=True, text=True)
    forms = defaultdict(list)
    for line in listing.stdout.splitlines():
        match = re.match(r"^\s*[0-9a-f]+:\s+([0-9a-f]+)\s+(.*)$", line)
        if not match: continue
        word, text = int(match.group(1), 16), match.group(2).strip()
        text = re.sub(r"\s+", " ", text)
        if not text or not arch.accept(text) or only and not re.search(only, text): continue
        forms[arch.key(text)].append((word, text))
    chosen = []
    lists = list(forms.values())
    rng.shuffle(lists)
    while len(chosen) < count and lists:
        for form in lists: chosen.append(form.pop())
        lists = [form for form in lists if form]
    return chosen[:count], len(forms)


def build(arch, cases, seed, work):
    harness = HARNESS.format(count=len(cases), seed=seed, fields=arch.fields, fill=arch.fill, skip=arch.skip)
    (work / "main.c").write_text(harness)
    lines = [arch.enter, ".data", ".globl cases", ".balign 8", "cases:"]
    lines += [f"{getattr(arch, 'pointer', '.quad')} case_{i}" for i in range(len(cases))]
    lines.append(".text")
    for i, (word, _) in enumerate(cases):
        lines += [f"case_{i}:", f"    {arch.directive} {word:#x}", f"    {arch.ret}"]
    (work / "cases.s").write_text("\n".join(lines) + "\n")
    program = work / "program"
    subprocess.run([tool(arch, "gcc"), *arch.flags, "-o", program, work / "main.c", work / "cases.s"], check=True)
    return program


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
    qemu = [*arch.qemu, "-L", str(sysroot)]
    with tempfile.TemporaryDirectory() as work:
        work = Path(work)
        cases, forms = draw(arch, rng, args.count, args.only, work)
        program = build(arch, cases, args.seed, work)
        probe = subprocess.run([*qemu, program, "probe"], capture_output=True, timeout=600)
        if probe.returncode: sys.exit(f"QEMU stopped with {probe.returncode}: {probe.stderr.decode()}")
        cases = [case for case, mark in zip(cases, probe.stdout.decode()) if mark == "0"]
        unsupported = []
        while True:
            program = build(arch, cases, args.seed, work)
            actual = subprocess.run([args.binary, "run", "--engine", args.engine, "--uninit", "off", "--sysroot", sysroot,
                                     program], capture_output=True, timeout=1200)
            if actual.returncode == 0: break
            message = actual.stderr.decode()
            match = re.search(r"IllegalInstruction\(VirtAddr\(\w+\), (\w+)\)", message)
            found = match and next((case for case in cases if case[0] == int(match.group(1), 16)), None)
            if not found: sys.exit(f"NightCrawler stopped with {actual.returncode}: {message[-600:]}")
            # Go on without this form
            unsupported.append(found)
            cases = [case for case in cases if arch.key(case[1]) != arch.key(found[1])]
        expected = subprocess.run([*qemu, program], capture_output=True, timeout=600)
        size = len(expected.stdout) // len(cases)
    failures = defaultdict(list)
    names = arch.names
    unit = getattr(arch, "unit", 8)
    for i, (word, text) in enumerate(cases):
        first, second = expected.stdout[i * size:(i + 1) * size], actual.stdout[i * size:(i + 1) * size]
        if first == second: continue
        differences = []
        for at in range(0, size, unit):
            if first[at:at + unit] != second[at:at + unit]:
                name = names[at // unit] if at // unit < len(names) else f"memory+{at - (size - 1024)}"
                differences.append(f"{name}: QEMU {first[at:at + unit][::-1].hex()}, here {second[at:at + unit][::-1].hex()}")
        failures[arch.key(text)].append(f"{word:#010x} {text}: " + "; ".join(differences[:3]))
    for key, found in sorted(failures.items())[:60]: print(f"{len(found):4} {found[0]}")
    for word, text in unsupported: print(f"unsupported: {word:#010x} {text}")
    print(f"{len(cases)} cases over {forms} forms, {sum(map(len, failures.values()))} failures in {len(failures)} forms")
    sys.exit(bool(failures or unsupported))


if __name__ == "__main__":
    main()
