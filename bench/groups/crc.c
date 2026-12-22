// CRC-32 of the input, 200 times. The usual version looks up one table entry per
// byte, at an address that differs from lane to lane. -DBITWISE computes each
// byte with shifts instead.
#include <stdint.h>
#include <unistd.h>

unsigned char input[64];
static uint32_t table[256];

static uint32_t step(uint32_t crc) {
    for (int bit = 0; bit < 8; bit++) crc = crc >> 1 ^ (0xEDB88320 & -(crc & 1));
    return crc;
}

__attribute__((noinline)) static void work(void) {
    static volatile uint32_t sink;
    uint32_t crc = ~0u;
    for (int round = 0; round < 200; round++) {
        for (int i = 0; i < 64; i++) {
#ifdef BITWISE
            crc = step(crc ^ input[i]);
#else
            crc = table[(crc ^ input[i]) & 255] ^ crc >> 8;
#endif
        }
    }
    sink = crc;
}

int main(void) {
    for (uint32_t i = 0; i < 256; i++) table[i] = step(i);
    if (read(0, input, sizeof input) < 0) return 1;
    work();
    return 0;
}
