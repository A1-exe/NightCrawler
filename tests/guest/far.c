// Far mappings on 64-bit guests: MAP_FIXED above the flat window, accesses of
// every size, copies between near and far memory, mprotect, executable far
// code, and munmap followed by a fresh zeroed mapping.

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>

static void *map_fixed(uintptr_t addr, size_t len, int prot) {
    void *p = mmap((void *)addr, len, prot, MAP_PRIVATE | MAP_ANONYMOUS | MAP_FIXED, -1, 0);
    if (p != (void *)addr) {
        fprintf(stderr, "mmap(%#lx) failed\n", (unsigned long)addr);
        exit(1);
    }
    return p;
}

static uint64_t exercise(uintptr_t addr) {
    uint8_t *p = map_fixed(addr, 8192, PROT_READ | PROT_WRITE);
    // All four access widths, aligned and unaligned
    p[0] = 0x12;
    *(uint16_t *)(p + 2) = 0x3456;
    *(uint32_t *)(p + 4) = 0x789abcdeU;
    *(uint64_t *)(p + 8) = 0x0123456789abcdefULL;
    *(uint32_t *)(p + 17) = 0xdeadbeefU;

    uint64_t sum = p[0];
    sum = sum * 31 + *(uint16_t *)(p + 2);
    sum = sum * 31 + *(uint32_t *)(p + 4);
    sum = sum * 31 + *(uint64_t *)(p + 8);
    sum = sum * 31 + *(uint32_t *)(p + 17);

    // Copy between near (stack and heap) and far memory
    uint8_t near_src[256], near_dst[256];
    for (int i = 0; i < 256; i++) near_src[i] = (uint8_t)(i * 7 + 3);
    memcpy(p + 1024, near_src, sizeof near_src);
    memset(near_dst, 0, sizeof near_dst);
    memcpy(near_dst, p + 1024, sizeof near_dst);
    if (memcmp(near_src, near_dst, sizeof near_src) != 0) exit(2);

    uint8_t *heap = malloc(4096);
    for (int i = 0; i < 4096; i++) heap[i] = (uint8_t)(i ^ 0x5a);
    memcpy(p + 4096, heap, 4096);
    memset(heap, 0, 4096);
    memcpy(heap, p + 4096, 4096);
    for (int i = 0; i < 4096; i++) {
        if (heap[i] != (uint8_t)(i ^ 0x5a)) exit(3);
    }
    free(heap);

    // Toggle permissions with mprotect and read back
    if (mprotect(p, 8192, PROT_READ) != 0) exit(4);
    sum ^= *(uint64_t *)(p + 8);
    if (mprotect(p, 8192, PROT_READ | PROT_WRITE) != 0) exit(5);
    *(uint64_t *)(p + 8) = 0xfedcba9876543210ULL;
    sum += *(uint64_t *)(p + 8);

    // Unmap and remap at the same address; fresh pages must hold zeros
    if (munmap(p, 8192) != 0) exit(6);
    p = map_fixed(addr, 8192, PROT_READ | PROT_WRITE);
    for (int i = 0; i < 8192; i++) {
        if (p[i] != 0) exit(7);
    }
    if (munmap(p, 8192) != 0) exit(8);
    return sum;
}

static int run_far_code(uintptr_t addr) {
    void *page = map_fixed(addr, 4096, PROT_READ | PROT_WRITE);
#if defined(__riscv)
    // add a0, a0, a1; addi a0, a0, 7; ret
    static const uint32_t code[] = { 0x00b50533U, 0x00750513U, 0x00008067U };
#elif defined(__x86_64__)
    // lea eax, [rdi + rsi + 7]; ret
    static const uint8_t code[] = { 0x8d, 0x44, 0x37, 0x07, 0xc3 };
#elif defined(__aarch64__)
    // add w0, w0, w1; add w0, w0, #7; ret
    static const uint32_t code[] = { 0x0b010000U, 0x11001c00U, 0xd65f03c0U };
#else
#error "unsupported architecture"
#endif
    memcpy(page, code, sizeof code);
    if (mprotect(page, 4096, PROT_READ | PROT_EXEC) != 0) exit(9);
    __builtin___clear_cache((char *)page, (char *)page + sizeof code);
#if defined(__riscv)
    __asm__ volatile("fence.i" ::: "memory");
#endif
    typedef int (*fn_t)(int, int);
    fn_t fn = (fn_t)page;
    int r1 = fn(10, 25);
    int r2 = fn(-3, 100);
    if (munmap(page, 4096) != 0) exit(10);
    return r1 * 1000 + r2;
}

int main(void) {
    uint64_t a = exercise(0x120000000ULL);
    uint64_t b = exercise(0x7f0000000000ULL);
    int c1 = run_far_code(0x120100000ULL);
    int c2 = run_far_code(0x7f0000100000ULL);
    printf("far %llx %llx %d %d\n", (unsigned long long)a, (unsigned long long)b, c1, c2);
    return 0;
}
