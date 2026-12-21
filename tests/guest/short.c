// Read past a heap block for any input shorter than 48 bytes. The fuzzer meets
// this fault while it shortens a long input.
#include <stdlib.h>
#include <unistd.h>

int main(void) {
    char buf[64];
    volatile char *block = calloc(1, 64);
    long n = read(0, buf, sizeof buf);
    block[111 - n];
    return 0;
}
