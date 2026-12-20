// Integer arithmetic, recursion, sorting and hashing
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

static int compare(const void *a, const void *b) {
    uint32_t x = *(const uint32_t *)a, y = *(const uint32_t *)b;
    return (x > y) - (x < y);
}

static uint64_t ackermann(uint64_t m, uint64_t n) {
    if (m == 0) return n + 1;
    return ackermann(m - 1, n == 0 ? 1 : ackermann(m, n - 1));
}

static uint32_t crc32(const unsigned char *data, size_t len) {
    uint32_t crc = ~0u;
    while (len--) {
        crc ^= *data++;
        for (int i = 0; i < 8; i++) crc = crc >> 1 ^ (crc & 1 ? 0xedb88320 : 0);
    }
    return ~crc;
}

int main(void) {
    uint32_t *values = malloc(5000 * sizeof *values);
    uint32_t seed = 12345;
    for (int i = 0; i < 5000; i++) values[i] = seed = seed * 1664525 + 1013904223;
    qsort(values, 5000, sizeof *values, compare);
    for (int i = 1; i < 5000; i++) if (values[i - 1] > values[i]) return 1;
    printf("crc %08x\n", crc32((unsigned char *)values, 5000 * sizeof *values));
    printf("ackermann %lu\n", ackermann(2, 300));

    int64_t numbers[] = {0, 1, -1, 7, -7, INT64_MAX, INT64_MIN, 1000000007};
    uint64_t sum = 0;
    for (int i = 0; i < 8; i++)
        for (int j = 0; j < 8; j++) {
            int64_t a = numbers[i], b = numbers[j];
            if (b != 0 && !(a == INT64_MIN && b == -1)) sum = sum * 31 + a / b + a % b;
            if ((uint32_t)b != 0) sum = sum * 31 + (uint32_t)a / (uint32_t)b;
            sum += ((__int128)a * b) >> 64;
            sum ^= __builtin_popcountll(a) + (b ? __builtin_clzll(b) + __builtin_ctzll(b) : 0);
        }
    printf("sum %016lx\n", sum);
    free(values);
    return 42;
}
