// Hot loops for tier-2 graph compilation: single-block LCG, branching body,
// nested loops, heap allocation, periodic output, function calls, and FP math.
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

static uint64_t branches[2] = {1, 2};

static __attribute__((noinline)) void touch_buf(uint64_t *p, uint64_t v) {
    p[0] = v;
    p[1] = v ^ 0x55aa55aa55aa55aaULL;
}

static __attribute__((noinline)) uint64_t mix(uint64_t x, uint64_t i) {
    x ^= x >> 13;
    x *= 0xff51afd7ed558ccdULL;
    x ^= x >> 17;
    return x + i;
}

int main(void) {
    volatile uint64_t count = 100000;
    uint64_t n = count;

    // 1. Single-block loop with a loop-carried integer register (LCG)
    uint64_t lcg = 0x123456789abcdef0ULL;
    for (uint64_t i = 0; i < n; i++) {
        lcg = lcg * 6364136223846793005ULL + 1442695040888963407ULL;
    }

    // 2. Multi-block loop with an if/else body
    uint64_t acc_branch = 7;
    for (uint64_t i = 0; i < n; i++) {
        if ((acc_branch & 1) == 0) {
            acc_branch = (acc_branch >> 1) ^ 0x9e3779b97f4a7c15ULL;
            branches[0] += acc_branch ^ i;
        } else {
            acc_branch = acc_branch * 3 + 1;
            branches[1] += acc_branch + i;
        }
    }
    acc_branch ^= branches[0] ^ branches[1];

    // 3. Nested loops
    uint64_t nested = 1;
    uint64_t outer_n = n / 100;
    for (uint64_t i = 0; i < outer_n; i++) {
        uint64_t inner = nested ^ i;
        for (uint64_t j = 0; j < 150; j++) {
            inner = (inner * 1103515245ULL + 12345ULL + j) ^ (inner >> 17);
        }
        nested = nested * 31 + inner;
    }

    // 4. Loop calling malloc/free every iteration
    uint64_t heap_sum = 0;
    for (uint64_t i = 0; i < n; i++) {
        uint64_t *p = malloc(32);
        if (!p) return 1;
        touch_buf(p, i * 17 + heap_sum);
        heap_sum = heap_sum * 131 + p[0] + p[1];
        free(p);
    }

    // 5. Loop calling printf every 10,000 iterations
    uint64_t io_sum = 0;
    for (uint64_t i = 0; i < n; i++) {
        io_sum = io_sum * 33 + (i ^ 0x5a5a);
        if ((i % 10000) == 0) {
            printf("step %lu %016lx\n", (unsigned long)i, (unsigned long)io_sum);
        }
    }

    // 6. Loop with a function call in its body
    uint64_t call_sum = 0xdeadbeefULL;
    for (uint64_t i = 0; i < n; i++) {
        call_sum = mix(call_sum, i);
    }

    // 7. Floating-point accumulation loop
    double fp_sum = 0.0;
    for (uint64_t i = 1; i <= n; i++) {
        double d = (double)i;
        fp_sum += 1.0 / (d * d);
    }

    printf("checksum %016lx %016lx %016lx %016lx %016lx %016lx %.9f\n",
           (unsigned long)lcg,
           (unsigned long)acc_branch,
           (unsigned long)nested,
           (unsigned long)heap_sum,
           (unsigned long)io_sum,
           (unsigned long)call_sum,
           fp_sum);
    return 0;
}
