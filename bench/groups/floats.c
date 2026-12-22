// 96,000 operations on doubles that round differently for each input. A group
// must collect the exception flags of its lanes one by one.
#include <unistd.h>

unsigned char input[64];

__attribute__((noinline)) static void work(void) {
    static volatile double sink;
    double s[8];
    for (int i = 0; i < 8; i++) s[i] = input[i] + 1;
    for (int round = 0; round < 4000; round++) {
        for (int i = 0; i < 8; i++) s[i] = s[i] * 0.999 + s[(i + 1) & 7] * 0.001 + input[(round + i) & 63];
    }
    sink = s[0] + s[5];
}

int main(void) {
    if (read(0, input, sizeof input) < 0) return 1;
    work();
    return 0;
}
