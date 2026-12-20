// Crash in a different way for each first byte of the input
#include <stdlib.h>
#include <unistd.h>

static char global[16];

int main(void) {
    unsigned char buf[64];
    if (read(0, buf, sizeof buf) < 1) return 0;
    volatile char *p;
    switch (buf[0] % 8) {
        case 0: *(volatile long *)0x4141414141414141 = 0; break;
        case 1: p = 0; *p = 1; break;
        case 2: p = global; p[sizeof global + 0x2000] = 1; break;
        case 3: abort();
        case 4: p = (char *)buf; for (int i = 0; i < 200; i++) p[i] = i; break; // Stack smash
        case 5: ((void (*)(void))buf)(); break;
        case 6: for (;;) {}
    }
    return 0;
}
