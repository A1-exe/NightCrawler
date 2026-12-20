// Checks every quad precision (Q) instruction against the software versions in
// libgcc and glibc, with four rounding modes and all exception flags. libgcc
// lacks the fifth mode, RMM. isa_diff.py covers that one for the other formats,
// which share their arithmetic with Q.
//
// QEMU does not implement Q, so the guest itself does the comparison.

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

typedef long double quad;
typedef unsigned __int128 u128;

#define Q ".option push\n.option arch, +q\n"
#define POP "\n.option pop"

static uint64_t seed = 88172645463325252;
static uint64_t rng(void) {
    seed ^= seed << 13;
    seed ^= seed >> 7;
    return seed ^= seed << 17;
}

static u128 bits(quad x) { u128 u; memcpy(&u, &x, 16); return u; }
static quad value(u128 u) { quad x; memcpy(&x, &u, 16); return x; }

static u128 make(int exp_bits, int man_bits) {
    u128 man = ((u128)rng() << 64 | rng()) >> (128 - man_bits);
    u128 top = ((u128)1 << exp_bits) - 1, bias = top >> 1, exp;
    switch (rng() % 12) {
    case 0: exp = 0; man = 0; break;
    case 1: exp = top; man = 0; break;
    case 2: exp = top; break;                           // NaN, quiet or signaling
    case 3: exp = 0; man >>= rng() % man_bits; break;   // Subnormal
    case 4: exp = rng() & 1 ? 1 : top - 1; man = rng() & 1 ? man : -(u128)(rng() & 1) >> (128 - man_bits); break;
    case 5: exp = bias - 3 + rng() % 70; man = man >> (man_bits - 4) << (man_bits - 4); break;
    case 6: exp = rng() % top; break;
    default: exp = bias - man_bits / 2 + rng() % (man_bits + 1);
    }
    return (u128)(rng() & 1) << (exp_bits + man_bits) | exp << man_bits | man;
}
static quad any(void) { return value(make(15, 112)); }

#define CANONICAL_NAN ((u128)0x7fff8 << 108)

static long checks, failures;
static unsigned rm;

static unsigned start(void) {
    asm volatile("fscsr %0" : : "r"(rm << 5));
    return 0;
}
static unsigned flags(void) {
    unsigned f;
    asm volatile("frflags %0" : "=r"(f));
    return f;
}

static void check(const char *name, u128 got, unsigned got_flags, u128 want, unsigned want_flags, quad a, quad b) {
    checks++;
    if (got == want && got_flags == want_flags) return;
    if (failures++ < 20) {
        u128 x = bits(a), y = bits(b);
        printf("%s rm=%u a=%016lx%016lx b=%016lx%016lx got %016lx%016lx/%02x want %016lx%016lx/%02x\n", name, rm,
               (uint64_t)(x >> 64), (uint64_t)x, (uint64_t)(y >> 64), (uint64_t)y, (uint64_t)(got >> 64),
               (uint64_t)got, got_flags, (uint64_t)(want >> 64), (uint64_t)want, want_flags);
    }
}

// Quad result from up to three quad operands
#define HARD(insn, a, b, c) ({ quad r_, a_ = a, b_ = b, c_ = c; \
    asm volatile(Q "flq fa0, %1\nflq fa1, %2\nflq fa2, %3\n" insn "\nfsq fa3, %0" POP \
                 : "=m"(r_) : "m"(a_), "m"(b_), "m"(c_) : "fa0", "fa1", "fa2", "fa3"); r_; })
// Integer result
#define HARD_INT(insn, a, b) ({ uint64_t r_; quad a_ = a, b_ = b; \
    asm volatile(Q "flq fa0, %1\nflq fa1, %2\n" insn POP : "=r"(r_) : "m"(a_), "m"(b_) : "fa0", "fa1"); r_; })
// Quad result from an integer register
#define HARD_FROM(insn, x) ({ quad r_; uint64_t x_ = (uint64_t)(x); \
    asm volatile(Q insn "\nfsq fa3, %0" POP : "=m"(r_) : "r"(x_) : "fa3"); r_; })

// The volatile result keeps the compiler from moving or folding the software version
#define COMPARE(name, hard, soft, a, b) do { \
    start(); u128 got_ = (u128)(hard); unsigned gf_ = flags(); \
    start(); volatile typeof(soft) s_ = (soft); unsigned wf_ = flags(); \
    asm volatile("fscsr zero"); \
    check(name, got_, gf_, (u128)(s_), wf_, a, b); \
} while (0)
// libgcc keeps the payload of a NaN when it widens one, but RISC-V never does
#define COMPARE_QUAD(name, hard, soft, a, b) do { \
    start(); quad g_ = (hard); unsigned gf_ = flags(); \
    start(); volatile quad s_ = (soft); unsigned wf_ = flags(); \
    asm volatile("fscsr zero"); \
    check(name, bits(g_), gf_, isnan(s_) ? CANONICAL_NAN : bits(s_), wf_, a, b); \
} while (0)

int main(void) {
    for (int i = 0; i < 20000; i++) {
        volatile quad a = any(), b = any(), c = any();
        if (rng() % 4 == 0) b = value(bits(a) ^ (u128)(rng() & 3) ^ (u128)(rng() & 1) << 127);
        if (rng() % 8 == 0) c = -(a * b);
        rm = rng() % 4;

        COMPARE_QUAD("fadd.q", HARD("fadd.q fa3, fa0, fa1", a, b, c), a + b, a, b);
        COMPARE_QUAD("fsub.q", HARD("fsub.q fa3, fa0, fa1", a, b, c), a - b, a, b);
        COMPARE_QUAD("fmul.q", HARD("fmul.q fa3, fa0, fa1", a, b, c), a * b, a, b);
        COMPARE_QUAD("fdiv.q", HARD("fdiv.q fa3, fa0, fa1", a, b, c), a / b, a, b);
        COMPARE_QUAD("fsqrt.q", HARD("fsqrt.q fa3, fa0", a, b, c), sqrtl(a), a, b);

        COMPARE("feq.q", HARD_INT("feq.q %0, fa0, fa1", a, b), (uint64_t)(a == b), a, b);
        COMPARE("flt.q", HARD_INT("flt.q %0, fa0, fa1", a, b), (uint64_t)(a < b), a, b);
        COMPARE("fle.q", HARD_INT("fle.q %0, fa0, fa1", a, b), (uint64_t)(a <= b), a, b);
        COMPARE("fltq.q", HARD_INT("fltq.q %0, fa0, fa1", a, b), (uint64_t)!!isless(a, b), a, b);
        COMPARE("fleq.q", HARD_INT("fleq.q %0, fa0, fa1", a, b), (uint64_t)!!islessequal(a, b), a, b);

        // Conversions to the narrower formats, and back
        COMPARE("fcvt.d.q", HARD_INT("fcvt.d.q fa0, fa0\nfmv.x.d %0, fa0", a, b),
                ({ double d = a; uint64_t u; memcpy(&u, &d, 8); u; }), a, b);
        COMPARE("fcvt.s.q", (uint32_t)HARD_INT("fcvt.s.q fa0, fa0\nfmv.x.s %0, fa0", a, b),
                ({ float s = a; uint32_t u; memcpy(&u, &s, 4); u; }), a, b);
        COMPARE("fcvt.h.q", (uint16_t)HARD_INT("fcvt.h.q fa0, fa0\nfmv.x.h %0, fa0", a, b),
                ({ _Float16 h = a; uint16_t u; memcpy(&u, &h, 2); u; }), a, b);
        uint64_t raw = make(11, 52);
        double d; memcpy(&d, &raw, 8);
        COMPARE_QUAD("fcvt.q.d", HARD_FROM("fmv.d.x fa3, %1\nfcvt.q.d fa3, fa3", raw), (quad)d, a, b);
        uint32_t raw32 = make(8, 23);
        float s; memcpy(&s, &raw32, 4);
        COMPARE_QUAD("fcvt.q.s", HARD_FROM("fmv.s.x fa3, %1\nfcvt.q.s fa3, fa3", raw32), (quad)s, a, b);
        uint16_t raw16 = make(5, 10);
        _Float16 h; memcpy(&h, &raw16, 2);
        COMPARE_QUAD("fcvt.q.h", HARD_FROM("fmv.h.x fa3, %1\nfcvt.q.h fa3, fa3", raw16), (quad)h, a, b);

        // Conversions from integers
        uint64_t n = rng() >> rng() % 64;
        if (rng() & 1) n = -n;
        COMPARE_QUAD("fcvt.q.w", HARD_FROM("fcvt.q.w fa3, %1", n), (quad)(int32_t)n, n, b);
        COMPARE_QUAD("fcvt.q.wu", HARD_FROM("fcvt.q.wu fa3, %1", n), (quad)(uint32_t)n, n, b);
        COMPARE_QUAD("fcvt.q.l", HARD_FROM("fcvt.q.l fa3, %1", n), (quad)(int64_t)n, n, b);
        COMPARE_QUAD("fcvt.q.lu", HARD_FROM("fcvt.q.lu fa3, %1", n), (quad)n, n, b);

        // C always converts to integers by truncation. Round first for the rest.
        // Software leaves out-of-range results undefined, so compare the range here.
        quad whole = rintl(a);
        start();
        whole = rintl(a);
        unsigned inexact = flags();
        asm volatile("fscsr zero");
        int nan = isnan(a);
#define TO_INT(name, insn, low, high, type) do { \
        start(); uint64_t got = HARD_INT(insn, a, b); unsigned gf = flags(); \
        asm volatile("fscsr zero"); \
        int under = !nan && whole < (low), over = nan || whole > (high); \
        uint64_t want = under ? (uint64_t)(type)(low) : over ? (uint64_t)(type)(high) : (uint64_t)(type)whole; \
        if (sizeof(type) == 4) want = (int32_t)want; \
        check(name, got, gf, want, under || over ? 16 : inexact, a, b); \
    } while (0)
        TO_INT("fcvt.w.q", "fcvt.w.q %0, fa0", -0x1p31L, 0x1p31L - 1, int32_t);
        TO_INT("fcvt.wu.q", "fcvt.wu.q %0, fa0", 0.0L, 0x1p32L - 1, uint32_t);
        TO_INT("fcvt.l.q", "fcvt.l.q %0, fa0", -0x1p63L, 0x1p63L - 1, int64_t);
        TO_INT("fcvt.lu.q", "fcvt.lu.q %0, fa0", 0.0L, 0x1p64L - 1, uint64_t);

        COMPARE_QUAD("froundnx.q", HARD("froundnx.q fa3, fa0", a, b, c), issignaling(a) ? a + a : rintl(a), a, b);
        COMPARE_QUAD("fround.q", HARD("fround.q fa3, fa0", a, b, c), issignaling(a) ? a + a : nearbyintl(a), a, b);

        // Sign manipulation and classification raise no flags
        u128 x = bits(a), y = bits(b), top = (u128)1 << 127;
        check("fsgnj.q", bits(HARD("fsgnj.q fa3, fa0, fa1", a, b, c)), 0, (x & ~top) | (y & top), 0, a, b);
        check("fsgnjn.q", bits(HARD("fsgnjn.q fa3, fa0, fa1", a, b, c)), 0, (x & ~top) | (~y & top), 0, a, b);
        check("fsgnjx.q", bits(HARD("fsgnjx.q fa3, fa0, fa1", a, b, c)), 0, x ^ (y & top), 0, a, b);
        int neg = x >> 127;
        int class = isnan(a) ? (issignaling(a) ? 8 : 9) : isinf(a) ? (neg ? 0 : 7) : a == 0 ? (neg ? 3 : 4)
                  : isnormal(a) ? (neg ? 1 : 6) : (neg ? 2 : 5);
        check("fclass.q", HARD_INT("fclass.q %0, fa0", a, b), 0, 1 << class, 0, a, b);
        check("fmvh.x.q", HARD_INT("fmvh.x.q %0, fa0", a, b), 0, x >> 64, 0, a, b);
        quad pair;
        asm volatile(Q "fmvp.q.x fa3, %1, %2\nfsq fa3, %0" POP
                     : "=m"(pair) : "r"((uint64_t)x), "r"((uint64_t)(x >> 64)) : "fa3");
        check("fmvp.q.x", bits(pair), 0, x, 0, a, b);

        // IEEE 754-2019 minimum and maximum, with -0 below +0
        int less = a < b || (a == b && neg);
        unsigned invalid = issignaling(a) || issignaling(b) ? 16 : 0;
        u128 low = less ? x : y, high = less ? y : x;
        if (a == b && x == y) low = high = x;
        if (a == b && x != y) { low = top; high = 0; }
#define MIN_MAX(name, insn, number, propagate) do { \
        start(); quad got = HARD(insn, a, b, c); unsigned gf = flags(); \
        asm volatile("fscsr zero"); \
        u128 want = !isnan(a) && !isnan(b) ? number : propagate || (isnan(a) && isnan(b)) ? CANONICAL_NAN : isnan(a) ? y : x; \
        check(name, bits(got), gf, want, invalid, a, b); \
    } while (0)
        MIN_MAX("fmin.q", "fmin.q fa3, fa0, fa1", low, 0);
        MIN_MAX("fmax.q", "fmax.q fa3, fa0, fa1", high, 0);
        MIN_MAX("fminm.q", "fminm.q fa3, fa0, fa1", low, 1);
        MIN_MAX("fmaxm.q", "fmaxm.q fa3, fa0, fa1", high, 1);

        COMPARE_QUAD("fmadd.q", HARD("fmadd.q fa3, fa0, fa1, fa2", a, b, c), fmal(a, b, c), a, b);
        COMPARE_QUAD("fmsub.q", HARD("fmsub.q fa3, fa0, fa1, fa2", a, b, c), fmal(a, b, -c), a, b);
        COMPARE_QUAD("fnmsub.q", HARD("fnmsub.q fa3, fa0, fa1, fa2", a, b, c), fmal(-a, b, c), a, b);
        COMPARE_QUAD("fnmadd.q", HARD("fnmadd.q fa3, fa0, fa1, fa2", a, b, c), fmal(-a, b, -c), a, b);
    }
    check("fli.q", bits(HARD_FROM("fli.q fa3, 0.3125", 0)), 0, bits(0.3125L), 0, 0, 0);
    check("fli.q min", bits(HARD_FROM("fli.q fa3, min", 0)), 0, (u128)1 << 112, 0, 0, 0);
    printf("%ld checks, %ld failures\n", checks, failures);
    return failures != 0;
}
