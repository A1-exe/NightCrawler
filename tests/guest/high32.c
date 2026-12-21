// High fixed mapping on a 32-bit guest (0xC0000000), above the --mem limit.

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>

int main(void) {
    uintptr_t addr = 0xC0000000U;
    uint8_t *p = mmap((void *)addr, 8192, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_FIXED, -1, 0);
    if (p != (uint8_t *)addr) {
        fprintf(stderr, "mmap(%#x) failed\n", (unsigned)addr);
        return 1;
    }
    p[0] = 0x55;
    *(uint16_t *)(p + 2) = 0x1234;
    *(uint32_t *)(p + 4) = 0x89abcdefU;
    *(uint64_t *)(p + 8) = 0x0102030405060708ULL;
    // Repeated loads in the same block exercise dominating checks on 32-bit guests
    volatile uint32_t a = *(uint32_t *)(p + 4);
    uint32_t b = *(uint32_t *)(p + 4) + *(uint16_t *)(p + 2) + p[0];
    uint64_t c = *(uint64_t *)(p + 8);
    if (mprotect(p, 8192, PROT_READ) != 0) return 2;
    uint64_t d = *(uint64_t *)(p + 8);
    if (munmap(p, 8192) != 0) return 3;

    // Remapping at the same address returns zeroed memory
    p = mmap((void *)addr, 4096, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_FIXED, -1, 0);
    if (p != (uint8_t *)addr) return 4;
    for (int i = 0; i < 4096; i++) {
        if (p[i] != 0) return 5;
    }
    if (munmap(p, 4096) != 0) return 6;
    printf("high32 %x %x %llx %llx\n", a, b, (unsigned long long)c, (unsigned long long)d);
    return 0;
}
