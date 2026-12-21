// The loop of floats.c with 64-bit integers
#include <unistd.h>

int main(void) {
    static unsigned char input[64];
    static volatile unsigned long sink;
    unsigned long s[8];
    if (read(0, input, sizeof input) < 0) return 1;
    for (int i = 0; i < 8; i++) s[i] = input[i] + 1;
    for (int round = 0; round < 4000; round++) {
        for (int i = 0; i < 8; i++) s[i] = s[i] * 7 + s[(i + 1) & 7] * 3 + input[(round + i) & 63];
    }
    sink = s[0] + s[5];
    return 0;
}
