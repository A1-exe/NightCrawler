#!/usr/bin/env python3
"""Compare NightCrawler with QEMU, instruction by instruction.

The script assembles randomized cases for every instruction, runs the same
program under both emulators, and compares all registers, flags and scratch
memory after each case. GNU as encodes the instructions, so the test shares no
encoding knowledge with the emulator.

Usage: isa_diff.py <nightcrawler binary> [--seed N] [--count N] [--only REGEX]
"""

import argparse
import random
import re
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

GCC = "riscv64-linux-gnu-gcc"
QEMU = ["qemu-riscv64", "-cpu", "max,vlen=128"]
MARCH = ("rv64gcbv_zfh_zfa_zbc_zicond_zcb_zimop_zcmop_zawrs_zicbom_zicboz_zicbop_"
         "zihintpause_zacas_zabha_zvfh_zvbb_zvbc_zbkb_zbkx_zknd_zkne_zknh_zksed_zksh_"
         "zfbfmin_zvfbfmin_zvfbfwma_zvkg_zvkned_zvknhb_zvksed_zvksh")

BLOCKS = 256            # Number of random register images
SCRATCH = 1024          # Bytes of scratch memory
RECORD = 8 * 4 + 8 * 4 + 8 * 4 + 512 + SCRATCH

# Registers that cases may use: a0-a3, fa0-fa3 and every vector register.
# t0-t6 and ra belong to the harness.
HARNESS = """
.option norelax
.option nopic
.text
.globl _start
_start:
{cases}
    li a0, 0
    li a7, 93
    ecall

# t6 points to a register image
setup:
    ld a0, 0(t6)
    ld a1, 8(t6)
    ld a2, 16(t6)
    ld a3, 24(t6)
    fld fa0, 32(t6)
    fld fa1, 40(t6)
    fld fa2, 48(t6)
    fld fa3, 56(t6)
    ld t0, 64(t6)
    fscsr t0
    ld t0, 72(t6)
    csrw vcsr, t0
    addi t0, t6, 80
    vl8re8.v v0, (t0)
    addi t0, t0, 128
    vl8re8.v v8, (t0)
    addi t0, t0, 128
    vl8re8.v v16, (t0)
    addi t0, t0, 128
    vl8re8.v v24, (t0)
    la t0, scratch
    la t1, pattern
    li t2, {scratch}
1:  ld t3, 0(t1)
    sd t3, 0(t0)
    addi t0, t0, 8
    addi t1, t1, 8
    addi t2, t2, -8
    bnez t2, 1b
    ret

dump:
    la t0, record
    sd a0, 0(t0)
    sd a1, 8(t0)
    sd a2, 16(t0)
    sd a3, 24(t0)
    fsd fa0, 32(t0)
    fsd fa1, 40(t0)
    fsd fa2, 48(t0)
    fsd fa3, 56(t0)
    frcsr t1
    sd t1, 64(t0)
    csrr t1, vcsr
    sd t1, 72(t0)
    csrr t1, vl
    sd t1, 80(t0)
    csrr t1, vtype
    sd t1, 88(t0)
    addi t1, t0, 96
    vs8r.v v0, (t1)
    addi t1, t1, 128
    vs8r.v v8, (t1)
    addi t1, t1, 128
    vs8r.v v16, (t1)
    addi t1, t1, 128
    vs8r.v v24, (t1)
    li a0, 1
    mv a1, t0
    li a2, {record}
    li a7, 64
    ecall
    ret

.data
.balign 64
images:
    .incbin "{images}"
.balign 64
pattern:
    .incbin "{pattern}"
.bss
.balign 64
record: .space {record} - {scratch}
# The scratch area directly follows the registers, so each record includes it
scratch: .space {scratch}
"""

ROUNDING = ["rne", "rtz", "rdn", "rup", "rmm", "dyn"]


def special_float(rng, width):
    exp_bits, man_bits = {16: (5, 10), 32: (8, 23), 64: (11, 52)}[width]
    sign = rng.getrandbits(1) << (width - 1)
    man = rng.getrandbits(man_bits)
    bias = (1 << (exp_bits - 1)) - 1
    top = (1 << exp_bits) - 1
    kind = rng.randrange(12)
    if kind == 0:
        exp, man = 0, 0
    elif kind == 1:
        exp, man = top, 0
    elif kind == 2:
        exp = top                                    # NaN, quiet or signaling
    elif kind == 3:
        exp = 0                                      # Subnormal
    elif kind == 4:
        exp, man = rng.choice([1, top - 1]), rng.choice([0, 1, (1 << man_bits) - 1])
    elif kind == 5:
        # Few mantissa bits, which makes exact results and ties likely
        exp, man = bias + rng.randrange(-3, 12), rng.getrandbits(3) << (man_bits - 3)
    elif kind == 6:
        exp = rng.randrange(1, top)
    else:
        exp = bias + rng.randrange(-man_bits // 4, man_bits // 4 + 1)
    return sign | exp << man_bits | man


def special_int(rng, width):
    edge = [0, 1, 2, -1, -2, 1 << (width - 1), (1 << (width - 1)) - 1, 0x80, 0x7f, 0xff, width]
    value = rng.choice([rng.choice(edge), rng.getrandbits(width), rng.getrandbits(6), -rng.getrandbits(6)])
    return value & ((1 << width) - 1)


def register_image(rng):
    out = b"".join(struct.pack("<Q", special_int(rng, 64)) for _ in range(4))
    for _ in range(4):
        # Mostly valid NaN boxes, sometimes a broken one
        width = rng.choice([16, 32, 64])
        box = (1 << 64) - (1 << width) if rng.random() < 0.9 else 0
        out += struct.pack("<Q", box | special_float(rng, width))
    out += struct.pack("<QQ", rng.randrange(5) << 5 | rng.choice([0, 0, 1, rng.getrandbits(5)]), rng.getrandbits(3))
    vectors = b""
    while len(vectors) < 512:
        width = rng.choice([8, 16, 32, 64])
        # Fill a whole register with one type, so that wide elements stay sensible
        make = special_float if width != 8 and rng.random() < 0.6 else special_int
        for _ in range(128 // width):
            vectors += make(rng, width).to_bytes(width // 8, "little")
    return (out + vectors).ljust(640, b"\0")


# --- Scalar instructions ---------------------------------------------------

def scalar_cases():
    """Yield (name, function that returns the assembly text)."""
    def simple(names, operands):
        for name in names.split():
            yield name, lambda r, name=name: f"{name} {operands(r) if callable(operands) else operands}"

    regs = lambda r: f"a0, {r.choice(['a1', 'a2', 'zero'])}, {r.choice(['a2', 'a3', 'zero'])}"
    yield from simple("add sub sll slt sltu xor srl sra or and addw subw sllw srlw sraw "
                      "mul mulh mulhsu mulhu div divu rem remu mulw divw divuw remw remuw "
                      "sh1add sh2add sh3add add.uw sh1add.uw sh2add.uw sh3add.uw "
                      "andn orn xnor min minu max maxu rol ror rolw rorw clmul clmulr clmulh "
                      "bset bclr binv bext czero.eqz czero.nez "
                      "pack packh packw xperm4 xperm8 "
                      "aes64es aes64esm aes64ds aes64dsm aes64ks2", regs)
    yield from simple("sm4ed sm4ks", lambda r: f"a0, a1, a2, {r.randrange(4)}")
    yield from simple("brev8 aes64im sha256sum0 sha256sum1 sha256sig0 sha256sig1 sha512sum0 sha512sum1 "
                      "sha512sig0 sha512sig1 sm3p0 sm3p1", "a0, a1")
    yield from simple("aes64ks1i", lambda r: f"a0, a1, {r.randrange(11)}")
    yield from simple("clz ctz cpop clzw ctzw cpopw sext.b sext.h zext.h orc.b rev8", "a0, a1")
    imm12 = lambda r: f"a0, a1, {r.randrange(-2048, 2048)}"
    yield from simple("addi slti sltiu xori ori andi addiw", imm12)
    yield from simple("slli srli srai rori bseti bclri binvi bexti slli.uw", lambda r: f"a0, a1, {r.randrange(64)}")
    yield from simple("slliw srliw sraiw roriw", lambda r: f"a0, a1, {r.randrange(32)}")
    yield from simple("lui auipc", lambda r: f"a0, {r.randrange(1 << 20)}")

    # Compressed instructions
    imm6 = lambda r: r.choice([i for i in range(-32, 32) if i])
    yield from simple("c.addi c.addiw c.li", lambda r: f"a0, {imm6(r)}")
    yield from simple("c.andi", lambda r: f"a0, {r.randrange(-32, 32)}")
    yield from simple("c.lui", lambda r: f"a0, {r.choice([1, 5, 31, 0xfffe0, 0xfffff])}")
    yield from simple("c.slli c.srli c.srai", lambda r: f"a0, {r.randrange(1, 64)}")
    yield from simple("c.mv c.add c.sub c.xor c.or c.and c.subw c.addw c.mul", "a0, a1")
    yield from simple("c.zext.b c.sext.b c.zext.h c.sext.h c.zext.w c.not", "a0")
    yield from simple("c.addi4spn", lambda r: f"a0, sp, {4 * r.randrange(1, 256)}; sub a0, a0, sp")
    yield "c.addi16sp", lambda r: (lambda n: f"mv a0, sp; c.addi16sp sp, {n}; sub a1, sp, a0; mv sp, a0; li a0, 0")(
        16 * r.choice([i for i in range(-32, 32) if i]))
    yield from simple("c.nop c.mop.1 c.mop.5 c.mop.15 pause wrs.nto wrs.sto fence.tso fence.i", "")
    yield from simple("fence", lambda r: f"{r.choice(['rw', 'iorw', 'r'])}, {r.choice(['rw', 'w', 'io'])}")
    yield from simple("mop.r.0 mop.r.17 mop.r.31", "a0, a1")
    yield from simple("mop.rr.0 mop.rr.7", "a0, a1, a2")

    # Control flow
    for name in "beq bne blt bge bltu bgeu".split():
        yield name, lambda r, name=name: f"{name} a1, {r.choice(['a1', 'a2'])}, 1f; li a0, 7; 1:"
        yield name + " back", lambda r, name=name: f"j 2f; 1: li a0, 9; j 3f; 2: {name} a1, a2, 1b; 3:"
    for name in "c.beqz c.bnez".split():
        yield name, lambda r, name=name: f"{name} a1, 1f; li a0, 7; 1:"
        yield name + " back", lambda r, name=name: f"j 2f; 1: li a0, 9; j 3f; 2: {name} a1, 1b; 3:"
    yield "jal", lambda r: "jal a0, 1f; li a1, 1; 1: la a2, 1b; sub a0, a0, a2; li a2, 0"
    yield "c.j", lambda r: "c.j 1f; li a0, 1; 1:"
    yield "jalr", lambda r: "la a0, 1f + 1; jalr a0, 0(a0); li a1, 1; 1: la a2, 1b; sub a0, a0, a2; li a2, 0"
    yield "c.jr", lambda r: "la a0, 1f; c.jr a0; li a1, 1; 1: li a0, 0"
    yield "c.jalr", lambda r: "mv a2, ra; la a0, 1f; c.jalr a0; li a1, 1; 1: sub a0, a0, ra; mv ra, a2; li a2, 0"

    # CSR accesses
    for name in "csrrw csrrs csrrc".split():
        for csr in "fcsr frm fflags vxrm vxsat vcsr vstart".split():
            # A nonzero vstart would leak into the dump, and an frm above 4 is reserved
            fix = "; csrw vstart, 0" if csr == "vstart" else "; fsrmi 0"
            # QEMU keeps bits of vxrm that the specification defines as zero
            limit = 3 if csr == "vxrm" else 0x7f
            yield f"{name} {csr}", lambda r, n=name, c=csr, f=fix, m=limit: f"andi a1, a1, {m}; {n} a0, {c}, {r.choice(['a1', 'zero'])}" + f
            yield f"{name}i {csr}", lambda r, n=name, c=csr, f=fix, m=limit: f"{n}i a0, {c}, {r.randrange(32) & m}" + f
    yield "csrr vlenb", lambda r: "csrr a0, vlenb"

    # Memory. Misaligned offsets are legal for ordinary accesses.
    place = lambda r: f"{r.randrange(-256, 256)}(a1)"
    for name in "lb lh lw ld lbu lhu lwu".split():
        yield name, lambda r, n=name: f"la a1, scratch + 512; {n} a0, {place(r)}; li a1, 0"
    for name in "sb sh sw sd".split():
        yield name, lambda r, n=name: f"la a1, scratch + 512; {n} a2, {place(r)}; li a1, 0"
    for name in "flh flw fld".split():
        yield name, lambda r, n=name: f"la a1, scratch + 512; {n} fa0, {place(r)}; li a1, 0"
    for name in "fsh fsw fsd".split():
        yield name, lambda r, n=name: f"la a1, scratch + 512; {n} fa2, {place(r)}; li a1, 0"
    for name, reg, step, top in [("c.lw", "a0", 4, 32), ("c.ld", "a0", 8, 32), ("c.fld", "fa0", 8, 32),
                                 ("c.sw", "a2", 4, 32), ("c.sd", "a2", 8, 32), ("c.fsd", "fa2", 8, 32),
                                 ("c.lbu", "a0", 1, 4), ("c.lhu", "a0", 2, 2), ("c.lh", "a0", 2, 2),
                                 ("c.sb", "a2", 1, 4), ("c.sh", "a2", 2, 2)]:
        yield name, lambda r, n=name, g=reg, s=step, t=top: (
            f"la a1, scratch + 512; {n} {g}, {s * r.randrange(t)}(a1); li a1, 0")
    for name, reg, step in [("c.lwsp", "a0", 4), ("c.ldsp", "a0", 8), ("c.fldsp", "fa0", 8),
                            ("c.swsp", "a2", 4), ("c.sdsp", "a2", 8), ("c.fsdsp", "fa2", 8)]:
        yield name, lambda r, n=name, g=reg, s=step: (
            f"mv a1, sp; la sp, scratch + 256; {n} {g}, {s * r.randrange(64)}(sp); mv sp, a1; li a1, 0")
    for name in "cbo.zero".split():
        yield name, lambda r, n=name: f"la a1, scratch + {r.randrange(64, 900)}; {n} (a1); li a1, 0"
    for name in "cbo.clean cbo.flush cbo.inval".split():
        yield name, lambda r, n=name: f"la a1, scratch + 64; {n} (a1); li a1, 0"
    yield "prefetch.r", lambda r: "prefetch.r 32(a1)"

    # Atomics
    order = lambda r: r.choice(["", ".aq", ".rl", ".aqrl"])
    for base in "amoswap amoadd amoxor amoand amoor amomin amomax amominu amomaxu amocas".split():
        for size, bytes_ in [("b", 1), ("h", 2), ("w", 4), ("d", 8)]:
            def case(r, base=base, size=size, n=bytes_):
                at = n * r.randrange(1024 // n)
                # Make some comparisons succeed
                prep = f"l{size} a0, 0(a1); " if base == "amocas" and r.random() < 0.5 else ""
                return f"la a1, scratch + {at}; {prep}{base}.{size}{order(r)} a0, a2, (a1); li a1, 0"
            yield f"{base}.{size}", case
    yield "amocas.q", lambda r: (
        "la a1, scratch + 64; mv t3, a3; mv t4, a1; "
        + ("ld a2, 0(a1); ld a3, 8(a1); " if r.random() < 0.5 else "")
        + "mv t5, a0; mv a0, a2; mv a1, a3; mv a2, t5; mv a3, t3; amocas.q a0, a2, (t4)")
    for size, n in [("w", 4), ("d", 8)]:
        yield f"lr/sc.{size}", lambda r, s=size: (
            f"la a1, scratch + 64; lr.{s}{order(r)} a0, (a1); sc.{s}{order(r)} a3, a2, (a1); li a1, 0")
        yield f"sc.{size} alone", lambda r, s=size: (
            f"la a1, scratch + 64; lr.{s} a0, (a1); sc.{s} a3, a2, (a1); sc.{s} a3, a2, (a1); li a1, 0")

    # Floating point
    rm = lambda r: r.choice(ROUNDING)
    for f in "hsd":
        for name in "fadd fsub fmul fdiv".split():
            yield f"{name}.{f}", lambda r, n=name, f=f: f"{n}.{f} fa0, fa1, fa2, {rm(r)}"
        yield f"fsqrt.{f}", lambda r, f=f: f"fsqrt.{f} fa0, fa1, {rm(r)}"
        for name in "fmadd fmsub fnmadd fnmsub".split():
            yield f"{name}.{f}", lambda r, n=name, f=f: f"{n}.{f} fa0, fa1, fa2, fa3, {rm(r)}"
        for name in "fmin fmax fminm fmaxm fsgnj fsgnjn fsgnjx".split():
            yield f"{name}.{f}", lambda r, n=name, f=f: f"{n}.{f} fa0, fa1, fa2"
        for name in "feq flt fle fltq fleq".split():
            yield f"{name}.{f}", lambda r, n=name, f=f: f"{n}.{f} a0, fa1, {r.choice(['fa1', 'fa2'])}"
        yield f"fclass.{f}", lambda r, f=f: f"fclass.{f} a0, fa1"
        for name in "fround froundnx".split():
            yield f"{name}.{f}", lambda r, n=name, f=f: f"{n}.{f} fa0, fa1, {rm(r)}"
        for i in "w wu l lu".split():
            yield f"fcvt.{i}.{f}", lambda r, i=i, f=f: f"fcvt.{i}.{f} a0, fa1, {rm(r)}"
            # GNU as accepts no rounding mode where the conversion is always exact
            exact = f == "d" and i.startswith("w")
            yield f"fcvt.{f}.{i}", lambda r, i=i, f=f, e=exact: f"fcvt.{f}.{i} fa0, a1" + ("" if e else f", {rm(r)}")
        for g in "hsd":
            if f != g:
                yield f"fcvt.{f}.{g}", lambda r, f=f, g=g: f"fcvt.{f}.{g} fa0, fa1" + (
                    f", {rm(r)}" if "hsd".index(f) < "hsd".index(g) else "")
        for i in range(32):
            constant = ["-1.0", "min"] + [str(v) for v in [
                2**-16, 2**-15, 2**-8, 2**-7, 0.0625, 0.125, 0.25, 0.3125, 0.375, 0.4375, 0.5, 0.625, 0.75, 0.875,
                1.0, 1.25, 1.5, 1.75, 2.0, 2.5, 3.0, 4.0, 8.0, 16.0, 128.0, 256.0, 32768.0, 65536.0]] + ["inf", "nan"]
            yield f"fli.{f}", lambda r, f=f, c=constant[i]: f"fli.{f} fa0, {c}"
    yield "fcvt.bf16.s", lambda r: f"fcvt.bf16.s fa0, fa1, {rm(r)}"
    yield "fcvt.s.bf16", lambda r: "fcvt.s.bf16 fa0, fa1"
    yield from simple("fcvtmod.w.d", "a0, fa1, rtz")
    yield from simple("fmv.x.h fmv.x.w fmv.x.d", "a0, fa1")
    yield from simple("fmv.h.x fmv.w.x fmv.d.x", "fa0, a1")


# --- Vector instructions ---------------------------------------------------

def supported(sew, lmul):
    """Smaller fractional groups are reserved: QEMU accepts some, hardware may not."""
    return lmul >= 0 or sew <= 64 >> -lmul


class Config:
    """A random vtype and vl that the instruction can use."""

    def __init__(self, rng, sews=(8, 16, 32, 64), max_lmul=3, min_lmul=-3):
        while True:
            self.sew = rng.choice(sews)
            self.lmul = rng.randint(min_lmul, max_lmul)
            if supported(self.sew, self.lmul):
                break
        self.vlmax = int(128 / self.sew * 2.0 ** self.lmul)
        self.vl = rng.choice([self.vlmax, self.vlmax, rng.randint(0, self.vlmax), 1])

    def setup(self):
        lmul = f"m{1 << self.lmul}" if self.lmul >= 0 else f"mf{1 << -self.lmul}"
        policy = "tu, mu"
        return f"li t0, {self.vl}; vsetvli zero, t0, e{self.sew}, {lmul}, {policy}; "


def mask(rng):
    return rng.choice(["", "", ", v0.t"])


def vector_cases():
    vv, vx, vi, vf = "vv", "vx", "vi", "vf"
    src = {"v": "v24", "x": "a1", "f": "fa1"}

    def emit(name, form, make_config, unsigned_imm=False, reverse=False, maskable=True, overlap=True):
        def case(r):
            c = make_config(r)
            imm = r.randrange(32) if unsigned_imm else r.randrange(-16, 16)
            b = str(imm) if form[-1] == "i" else src[form[-1]]
            vd = r.choice(["v8", "v8", "v16"]) if overlap else "v8"
            operands = f"{vd}, {b}, v16" if reverse else f"{vd}, v16, {b}"
            return f"{c.setup()}{name}.{form} {operands}{mask(r) if maskable else ''}"
        return f"{name}.{form}", case

    any_ = lambda r: Config(r)
    narrow = lambda r: Config(r, sews=(8, 16, 32), max_lmul=2)
    fp = lambda r: Config(r, sews=(16, 32, 64), min_lmul=-2)
    fp_narrow = lambda r: Config(r, sews=(16, 32), max_lmul=2, min_lmul=-2)

    for name in ("vadd vand vor vxor vsadd vsaddu vmseq vmsne vmsleu vmsle").split():
        for form in (vv, vx, vi):
            yield emit(name, form, any_)
    for name in ("vsub vandn vminu vmin vmaxu vmax vssubu vssub vmsltu vmslt vsmul vaaddu vaadd vasubu vasub "
                 "vmul vmulh vmulhu vmulhsu vdivu vdiv vremu vrem vrol").split():
        for form in (vv, vx):
            yield emit(name, form, any_)
    for name in "vrsub vmsgtu vmsgt".split():
        for form in (vx, vi):
            yield emit(name, form, any_)
    for name in "vsll vsrl vsra vssrl vssra".split():
        for form in (vv, vx, vi):
            yield emit(name, form, any_, unsigned_imm=True)
    yield emit("vror", vv, any_)
    yield emit("vror", vx, any_)
    yield "vror.vi", lambda r: f"{Config(r).setup()}vror.vi v8, v16, {r.randrange(64)}{mask(r)}"
    for name in "vclmul vclmulh".split():
        for form in (vv, vx):
            yield emit(name, form, lambda r: Config(r, sews=(64,)))
    for name in "vmadd vnmsub vmacc vnmsac".split():
        for form in (vv, vx):
            yield emit(name, form, any_, reverse=True, overlap=False)

    for name in "vwaddu vwadd vwsubu vwsub vwmulu vwmulsu vwmul".split():
        for form in (vv, vx):
            yield emit(name, form, narrow, overlap=False)
    for name in "vwaddu vwadd vwsubu vwsub".split():
        for form in ("wv", "wx"):
            yield emit(name, form, narrow)
    for name in "vwmaccu vwmacc vwmaccsu".split():
        for form in (vv, vx):
            yield emit(name, form, narrow, reverse=True, overlap=False)
    yield emit("vwmaccus", vx, narrow, reverse=True, overlap=False)
    for form in (vv, vx, vi):
        yield emit("vwsll", form, narrow, unsigned_imm=True, overlap=False)
    for name in "vnsrl vnsra vnclipu vnclip".split():
        for form in ("wv", "wx", "wi"):
            yield emit(name, form, narrow, unsigned_imm=True)

    # Operations that read a carry or selector from v0
    for name, forms in [("vadc", "vvm vxm vim"), ("vsbc", "vvm vxm"), ("vmerge", "vvm vxm vim"),
                        ("vmadc", "vvm vxm vim vv vx vi"), ("vmsbc", "vvm vxm vv vx")]:
        for form in forms.split():
            def case(r, name=name, form=form):
                b = {"v": "v24", "x": "a1", "i": str(r.randrange(-16, 16))}[form[1]]
                return f"{Config(r).setup()}{name}.{form} v8, v16, {b}{', v0' if form.endswith('m') else ''}"
            yield f"{name}.{form}", case
    yield "vfmerge.vfm", lambda r: f"{fp(r).setup()}vfmerge.vfm v8, v16, fa1, v0"
    yield "vmv.v.v", lambda r: f"{Config(r).setup()}vmv.v.v v8, v16"
    yield "vmv.v.x", lambda r: f"{Config(r).setup()}vmv.v.x v8, a1"
    yield "vmv.v.i", lambda r: f"{Config(r).setup()}vmv.v.i v8, {r.randrange(-16, 16)}"
    yield "vfmv.v.f", lambda r: f"{fp(r).setup()}vfmv.v.f v8, fa1"
    yield "vmv.x.s", lambda r: f"{Config(r).setup()}vmv.x.s a0, v16"
    yield "vmv.s.x", lambda r: f"{Config(r).setup()}vmv.s.x v8, a1"
    yield "vfmv.f.s", lambda r: f"{fp(r).setup()}vfmv.f.s fa0, v16"
    yield "vfmv.s.f", lambda r: f"{fp(r).setup()}vfmv.s.f v8, fa1"
    for n in (1, 2, 4, 8):
        yield f"vmv{n}r.v", lambda r, n=n: f"{Config(r).setup()}vmv{n}r.v v8, v16"

    # Reductions
    for name in "vredsum vredand vredor vredxor vredminu vredmin vredmaxu vredmax".split():
        yield name, lambda r, n=name: f"{Config(r).setup()}{n}.vs v8, v16, v24{mask(r)}"
    for name in "vwredsumu vwredsum".split():
        yield name, lambda r, n=name: f"{Config(r, sews=(8, 16, 32)).setup()}{n}.vs v8, v16, v24{mask(r)}"
    # The unordered sums may legally differ between implementations
    for name in "vfredosum vfredmin vfredmax".split():
        yield name, lambda r, n=name: f"{fp(r).setup()}{n}.vs v8, v16, v24{mask(r)}"
    yield "vfwredosum", lambda r: (
        f"{Config(r, sews=(16, 32), min_lmul=-2).setup()}vfwredosum.vs v8, v16, v24{mask(r)}")

    # Masks
    for name in "vmandn vmand vmor vmxor vmorn vmnand vmnor vmxnor".split():
        yield name, lambda r, n=name: f"{Config(r).setup()}{n}.mm v8, v16, {r.choice(['v16', 'v24'])}"
    for name in "vmsbf vmsof vmsif viota".split():
        yield name, lambda r, n=name: f"{Config(r).setup()}{n}.m v8, v16{mask(r)}"
    for name in "vcpop vfirst".split():
        yield name, lambda r, n=name: f"{Config(r).setup()}{n}.m a0, v16{mask(r)}"
    yield "vid", lambda r: f"{Config(r).setup()}vid.v v8{mask(r)}"

    # Permutations. Small scalars keep most offsets in range.
    small = lambda r: f"li a1, {r.choice([0, 1, 2, 3, 7, 15, 200, -1])}; "
    for name in "vslideup vslidedown".split():
        yield f"{name}.vx", lambda r, n=name: f"{Config(r).setup()}{small(r)}{n}.vx v8, v16, a1{mask(r)}"
        yield f"{name}.vi", lambda r, n=name: f"{Config(r).setup()}{n}.vi v8, v16, {r.randrange(8)}{mask(r)}"
    for name in "vslide1up vslide1down".split():
        yield name, lambda r, n=name: f"{Config(r).setup()}{n}.vx v8, v16, a1{mask(r)}"
        yield "vf" + name[1:], lambda r, n="vf" + name[1:]: f"{fp(r).setup()}{n}.vf v8, v16, fa1{mask(r)}"

    def gather(r, index16):
        c = Config(r)
        # Reduce the indices so that most of them are in range
        shrink = f"vand.vi v24, v24, {r.choice([7, 15])}; "
        if index16:
            while not -3 <= c.lmul + {8: 1, 16: 0, 32: -1, 64: -2}[c.sew] <= 3:
                c = Config(r)
            shrink = f"li t0, 64; vsetvli zero, t0, e16, m8, tu, mu; {shrink}"
            return f"{shrink}{c.setup()}vrgatherei16.vv v8, v16, v24{mask(r)}"
        return f"{c.setup()}{shrink}vrgather.vv v8, v16, v24{mask(r)}"
    yield "vrgather.vv", lambda r: gather(r, False)
    yield "vrgatherei16.vv", lambda r: gather(r, True)
    yield "vrgather.vx", lambda r: f"{Config(r).setup()}{small(r)}vrgather.vx v8, v16, a1{mask(r)}"
    yield "vrgather.vi", lambda r: f"{Config(r).setup()}vrgather.vi v8, v16, {r.randrange(8)}{mask(r)}"
    yield "vcompress", lambda r: f"{Config(r).setup()}vcompress.vm v8, v16, v24"

    # Integer extension and Zvbb
    for ratio, sews in [(2, (16, 32, 64)), (4, (32, 64)), (8, (64,))]:
        for sign in "zs":
            def case(r, ratio=ratio, sews=sews, sign=sign):
                c = Config(r, sews=sews, min_lmul=-3 + {2: 1, 4: 2, 8: 3}[ratio])
                return f"{c.setup()}v{sign}ext.vf{ratio} v8, v16{mask(r)}"
            yield f"v{sign}ext.vf{ratio}", case
    for name in "vbrev vbrev8 vrev8 vclz vctz vcpop".split():
        yield f"{name}.v", lambda r, n=name: f"{Config(r).setup()}{n}.v v8, v16{mask(r)}"

    # Floating point
    for name in "vfadd vfsub vfmul vfdiv vfmin vfmax vfsgnj vfsgnjn vfsgnjx vmfeq vmfne vmflt vmfle".split():
        for form in (vv, vf):
            yield emit(name, form, fp)
    for name in "vfrsub vfrdiv vmfgt vmfge".split():
        yield emit(name, vf, fp)
    for name in "vfmadd vfnmadd vfmsub vfnmsub vfmacc vfnmacc vfmsac vfnmsac".split():
        for form in (vv, vf):
            yield emit(name, form, fp, reverse=True, overlap=False)
    for name in "vfwadd vfwsub vfwmul".split():
        for form in (vv, vf):
            yield emit(name, form, fp_narrow, overlap=False)
    for name in "vfwadd vfwsub".split():
        for form in ("wv", "wf"):
            yield emit(name, form, fp_narrow)
    for name in "vfwmacc vfwnmacc vfwmsac vfwnmsac".split():
        for form in (vv, vf):
            yield emit(name, form, fp_narrow, reverse=True, overlap=False)
    for name in "vfsqrt vfrsqrt7 vfrec7 vfclass".split():
        yield f"{name}.v", lambda r, n=name: f"{fp(r).setup()}{n}.v v8, v16{mask(r)}"
    for kind in "xu.f x.f f.xu f.x rtz.xu.f rtz.x.f".split():
        yield f"vfcvt.{kind}.v", lambda r, k=kind: f"{fp(r).setup()}vfcvt.{k}.v v8, v16{mask(r)}"
        # Integer elements may be bytes as long as the float side has 16 bits
        widen_min = 8 if kind.startswith("f.") else 16
        narrow_min = 16 if kind.startswith("f.") else 8
        for op, low in [("vfwcvt", widen_min), ("vfncvt", narrow_min)]:
            def case(r, k=kind, op=op, low=low):
                sews = tuple(s for s in (8, 16, 32) if s >= low)
                c = Config(r, sews=sews, max_lmul=2)
                return f"{c.setup()}{op}.{k}.{'v' if op == 'vfwcvt' else 'w'} v8, v16{mask(r)}"
            yield f"{op}.{kind}", case
    yield "vfwcvt.f.f", lambda r: f"{fp_narrow(r).setup()}vfwcvt.f.f.v v8, v16{mask(r)}"
    yield "vfncvt.f.f", lambda r: f"{fp_narrow(r).setup()}vfncvt.f.f.w v8, v16{mask(r)}"
    yield "vfncvt.rod.f.f", lambda r: f"{fp_narrow(r).setup()}vfncvt.rod.f.f.w v8, v16{mask(r)}"

    bf16 = lambda r: Config(r, sews=(16,), max_lmul=2, min_lmul=-2)
    yield "vfwcvtbf16", lambda r: f"{bf16(r).setup()}vfwcvtbf16.f.f.v v8, v16{mask(r)}"
    yield "vfncvtbf16", lambda r: f"{bf16(r).setup()}vfncvtbf16.f.f.w v8, v16{mask(r)}"
    yield emit("vfwmaccbf16", vv, bf16, reverse=True, overlap=False)
    # Box the scalar first. QEMU replaces a badly boxed one with the NaN of half
    # precision, which is a finite bfloat16 value.
    name, case = emit("vfwmaccbf16", vf, bf16, reverse=True, overlap=False)
    yield name, lambda r: f"fmv.x.h a0, fa1; fmv.h.x fa1, a0; {case(r)}"

    # Cryptography works on whole element groups
    def crypto(name, operands, sews=(32,), group=4):
        def case(r):
            sew = r.choice(sews)
            c = Config(r, sews=(sew,), min_lmul=0 if sew * group == 128 else 1)
            c.vl = c.vl // group * group
            return f"{c.setup()}{name} v8, {operands(r) if callable(operands) else operands}"
        return name, case
    for name in "vaesdf vaesdm vaesef vaesem vsm4r".split():
        yield crypto(name + ".vv", "v16")
        yield crypto(name + ".vs", "v16")
    yield crypto("vaesz.vs", "v16")
    yield crypto("vgmul.vv", "v16")
    yield crypto("vghsh.vv", "v16, v24")
    for name in "vaeskf1 vaeskf2".split():
        yield crypto(name + ".vi", lambda r: f"v16, {r.randrange(32)}")
    yield crypto("vsm4k.vi", lambda r: f"v16, {r.randrange(8)}")
    for name in "vsha2ms vsha2ch vsha2cl".split():
        yield crypto(name + ".vv", "v16, v24", sews=(32, 64))
    yield crypto("vsm3me.vv", "v16, v24", group=8)
    yield crypto("vsm3c.vi", lambda r: f"v16, {r.randrange(32)}", group=8)

    # Configuration
    for sew in (8, 16, 32, 64):
        for exponent, lmul in enumerate("mf8 mf4 mf2 m1 m2 m4 m8".split(), start=-3):
            if not supported(sew, exponent):
                continue
            yield f"vsetvli e{sew} {lmul}", lambda r, s=sew, l=lmul: (
                f"vsetvli a0, {r.choice(['a1', 'zero'])}, e{s}, {l}, {r.choice(['ta, ma', 'tu, mu'])}")
    yield "vsetivli", lambda r: f"vsetivli a0, {r.randrange(32)}, e{r.choice([8, 16, 32, 64])}, m1, ta, ma"
    yield "vsetvl", lambda r: f"li a2, {r.choice([0, 0x51, 0xc3, 0x1c0, 0x24, 0xd7, 7, 6, 5])}; vsetvl a0, a1, a2"

    # Memory. The index registers hold small aligned offsets.
    point = "la a1, scratch + 512; "
    done = "; li a1, 0"

    def unit(r, store, eew, fields, ff=False):
        while True:
            c = Config(r)
            emul = c.lmul + (eew.bit_length() - c.sew.bit_length())
            if -3 <= emul <= 3 and fields * max(1, 1 << max(emul, 0)) <= 8:
                break
        seg = f"seg{fields}" if fields > 1 else ""
        # A partial load makes vl visible through the scratch area's end only in
        # QEMU's page granularity, so fault-only-first loads stay in bounds here
        op = f"vs{seg}e{eew}.v" if store else f"vl{seg}e{eew}{'ff' if ff else ''}.v"
        return f"{c.setup()}{point}{op} v8, (a1){mask(r)}{done}"

    def strided(r, store, eew, fields):
        while True:
            c = Config(r)
            emul = c.lmul + (eew.bit_length() - c.sew.bit_length())
            if -3 <= emul <= 3 and fields * max(1, 1 << max(emul, 0)) <= 8 and c.vlmax <= 32:
                break
        seg = f"seg{fields}" if fields > 1 else ""
        limit = 440 // max(1, c.vlmax) // 8 * 8
        stride = r.choice([0, eew // 8 * fields, -(eew // 8 * fields), r.randrange(0, limit + 1)])
        if abs(stride) * c.vlmax > 448:
            stride = 0
        return f"{c.setup()}{point}li a2, {stride}; v{'s' if store else 'l'}s{seg}e{eew}.v v8, (a1), a2{mask(r)}{done}"

    def indexed(r, store, ordered, eew, fields):
        while True:
            c = Config(r)
            emul = c.lmul + (eew.bit_length() - c.sew.bit_length())
            if -3 <= emul <= 3 and fields * max(1, 1 << max(emul, 0), 1 << max(c.lmul, 0)) <= 8:
                break
        seg = f"seg{fields}" if fields > 1 else ""
        prep = f"li t0, 128; li t1, 127; vsetvli zero, t0, e{eew}, m8, tu, mu; vand.vx v24, v24, t1; "
        op = f"v{'s' if store else 'l'}{'o' if ordered else 'u'}x{seg}ei{eew}.v"
        return f"{prep}{c.setup()}{point}{op} v8, (a1), v24{mask(r)}{done}"

    for eew in (8, 16, 32, 64):
        for fields in range(1, 9):
            seg = f"seg{fields}" if fields > 1 else ""
            for store in (False, True):
                kind = "s" if store else "l"
                yield f"v{kind}{seg}e{eew}", lambda r, s=store, e=eew, n=fields: unit(r, s, e, n)
                yield f"v{kind}s{seg}e{eew}", lambda r, s=store, e=eew, n=fields: strided(r, s, e, n)
                for ordered in (False, True):
                    # Overlapping unordered stores have no defined result
                    if store and not ordered:
                        continue
                    yield f"v{kind}{'o' if ordered else 'u'}x{seg}ei{eew}", (
                        lambda r, s=store, o=ordered, e=eew, n=fields: indexed(r, s, o, e, n))
            yield f"vl{seg}e{eew}ff", lambda r, e=eew, n=fields: unit(r, False, e, n, ff=True)
        for n in (1, 2, 4, 8):
            yield f"vl{n}re{eew}", lambda r, n=n, e=eew: f"{Config(r).setup()}{point}vl{n}re{e}.v v8, (a1){done}"
    for n in (1, 2, 4, 8):
        yield f"vs{n}r", lambda r, n=n: f"{Config(r).setup()}{point}vs{n}r.v v8, (a1){done}"
    yield "vlm", lambda r: f"{Config(r).setup()}{point}vlm.v v8, (a1){done}"
    yield "vsm", lambda r: f"{Config(r).setup()}{point}vsm.v v8, (a1){done}"


# --- Comparison ------------------------------------------------------------

def run(command, program):
    return subprocess.run([*command, str(program)], stdout=subprocess.PIPE, stderr=subprocess.PIPE)


def describe(record):
    names = ["a0", "a1", "a2", "a3", "fa0", "fa1", "fa2", "fa3", "fcsr", "vcsr", "vl", "vtype"]
    out = dict(zip(names, (f"{v:#x}" for v in struct.unpack_from("<12Q", record))))
    for i in range(32):
        out[f"v{i}"] = record[96 + 16 * i:112 + 16 * i].hex()
    for at in range(96 + 512, len(record), 16):
        out[f"scratch+{at - 96 - 512:#x}"] = record[at:at + 16].hex()
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("emulator")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--count", type=int, default=10, help="cases per instruction form")
    parser.add_argument("--only", default="", help="regular expression that selects instructions")
    args = parser.parse_args()

    rng = random.Random(args.seed)
    selected = [(n, f) for n, f in [*scalar_cases(), *vector_cases()] if re.search(args.only, n)]
    tests = [(name, make(rng)) for name, make in selected for _ in range(args.count)]

    failures, total = {}, 0
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        for start in range(0, len(tests), 4000):
            batch = tests[start:start + 4000]
            images = b"".join(register_image(rng) for _ in range(BLOCKS))
            (tmp / "images").write_bytes(images)
            (tmp / "pattern").write_bytes(b"".join(
                special_float(rng, 32).to_bytes(4, "little") for _ in range(SCRATCH // 4)))
            blocks = [rng.randrange(BLOCKS) for _ in batch]
            cases = "\n".join(
                f"    la t6, images + {640 * block}\n    call setup\n    {text}\n    call dump"
                for block, (_, text) in zip(blocks, batch))
            source = tmp / "cases.S"
            source.write_text(HARNESS.format(cases=cases, scratch=SCRATCH, record=RECORD,
                                             images=tmp / "images", pattern=tmp / "pattern"))
            program = tmp / "cases"
            subprocess.run([GCC, "-nostdlib", "-static", "-no-pie", f"-march={MARCH}", "-o", program, source], check=True)

            expected = run(QEMU, program)
            # The comparison needs the result that the processor defines
            actual = run([args.emulator, "run", "--divide-by-zero", "value"], program)
            if len(expected.stdout) != RECORD * len(batch):
                stopped = batch[len(expected.stdout) // RECORD]
                sys.exit(f"QEMU stopped at '{stopped[1]}' (status {expected.returncode}): {expected.stderr.decode()}")
            for i, (name, text) in enumerate(batch):
                total += 1
                want = expected.stdout[RECORD * i:RECORD * (i + 1)]
                got = actual.stdout[RECORD * i:RECORD * (i + 1)]
                if len(got) < RECORD:
                    failures.setdefault(name, []).append((text, f"emulator stopped: {actual.stderr.decode().strip()}"))
                    break
                if want != got:
                    image = images[640 * blocks[i]:]
                    inputs = [hex(v) for v in struct.unpack_from("<10Q", image)]
                    a, b = describe(want), describe(got)
                    diff = "\n".join(f"      {k}: expected {a[k]}, got {b[k]}" for k in a if a[k] != b[k])
                    failures.setdefault(name, []).append((text, f"inputs {inputs}\n{diff}"))

    for name, items in failures.items():
        print(f"FAIL {name}: {len(items)} case(s), first: {items[0][0]}\n    {items[0][1][:900]}")
    print(f"{total} cases over {len(selected)} instruction forms, {sum(map(len, failures.values()))} failures")
    sys.exit(bool(failures))


if __name__ == "__main__":
    main()
