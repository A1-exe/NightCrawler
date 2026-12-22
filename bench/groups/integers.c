// The loop of floats.c with 64-bit integers
#include <unistd.h>

unsigned char input[64];

__attribute__((noinline)) static void work(void) {
    static volatile unsigned long sink;
    unsigned long s[8];
    for (int i = 0; i < 8; i++) s[i] = input[i] + 1;
    for (int round = 0; round < 4000; round++) {
        for (int i = 0; i < 8; i++) s[i] = s[i] * 7 + s[(i + 1) & 7] * 3 + input[(round + i) & 63];
    }
    sink = s[0] + s[5];
}

int main(void) {
    if (read(0, input, sizeof input) < 0) return 1;
    work();
    return 0;
}
