// Processor-bound work for speed comparisons: calls, integer and memory
// operations, and floating point
#include <stdio.h>

static int fib(int n) { return n < 2 ? n : fib(n - 1) + fib(n - 2); }

int main(void) {
    printf("%d\n", fib(32));

    static unsigned table[4096];
    unsigned state = 1;
    for (int round = 0; round < 3000; round++) {
        for (int i = 0; i < 4096; i++) {
            state = state * 1664525 + 1013904223;
            table[i] ^= state >> 3;
        }
    }
    printf("%u\n", table[7]);

    double sum = 1;
    for (int i = 1; i < 10000000; i++) sum += 1.0 / i / i;
    printf("%.9f\n", sum);
    return 0;
}
