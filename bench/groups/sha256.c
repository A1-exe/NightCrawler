// 40 blocks of SHA-256. Every input takes the same path, and all values stay in
// integer registers and at equal addresses, so groups gain the most here.
#include <stdint.h>
#include <unistd.h>

#define ROTATE(x, n) ((x) >> (n) | (x) << (32 - (n)))

uint32_t input[16];
static uint32_t constants[64], hash[8];

static void compress(void) {
    uint32_t w[64], s[8];
    for (int i = 0; i < 16; i++) w[i] = input[i];
    for (int i = 16; i < 64; i++) {
        uint32_t x = w[i - 15], y = w[i - 2];
        w[i] = w[i - 16] + w[i - 7] + (ROTATE(x, 7) ^ ROTATE(x, 18) ^ x >> 3) + (ROTATE(y, 17) ^ ROTATE(y, 19) ^ y >> 10);
    }
    for (int i = 0; i < 8; i++) s[i] = hash[i];
    for (int i = 0; i < 64; i++) {
        uint32_t a = s[0], e = s[4];
        uint32_t first = s[7] + (ROTATE(e, 6) ^ ROTATE(e, 11) ^ ROTATE(e, 25)) + ((e & s[5]) ^ (~e & s[6])) + constants[i] + w[i];
        uint32_t second = (ROTATE(a, 2) ^ ROTATE(a, 13) ^ ROTATE(a, 22)) + ((a & s[1]) ^ (a & s[2]) ^ (s[1] & s[2]));
        for (int k = 7; k > 0; k--) s[k] = s[k - 1];
        s[4] += first;
        s[0] = first + second;
    }
    for (int i = 0; i < 8; i++) hash[i] += s[i];
}

__attribute__((noinline)) static void work(void) {
    static volatile uint32_t sink;
    for (int round = 0; round < 40; round++) compress();
    sink = hash[0];
}

int main(void) {
    // Any constants do for a measurement
    for (int i = 0; i < 64; i++) constants[i] = 0x9E3779B9u * (i + 1);
    if (read(0, input, sizeof input) < 0) return 1;
    work();
    return 0;
}
