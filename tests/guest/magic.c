// A chain of checks that random input passes with negligible probability
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

int main(void) {
    char buf[256];
    ssize_t n = read(0, buf, sizeof buf - 1);
    if (n < 24) return 1;
    buf[n] = 0;
    uint32_t magic, size;
    memcpy(&magic, buf, 4);
    if (magic != 0xfeedf00d) return 2;
    // Big-endian field that must hold the length of the input
    memcpy(&size, buf + 4, 4);
    if (__builtin_bswap32(size) != n) return 3;
    if (strncmp(buf + 8, "sesame", 6)) return 4;
    if (atoi(buf + 14) != 31337) return 5;
    abort();
}
