// A small image parser with a bug, as a target for the fuzzer demo.
//
//   offset 0   4 bytes   magic number "NCIM"
//   offset 4   1 byte    version, always 2
//   offset 5   1 byte    number of colors
//   offset 6   3 bytes for each color
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

enum { MAX_COLORS = 16 };

// A function of its own, so that each case can start and end with it
__attribute__((noinline)) int parse(const unsigned char *file, size_t size) {
    if (size < 6 || memcmp(file, "NCIM", 4) != 0) return 1;
    if (file[4] != 2) return 2;
    size_t colors = file[5];
    if (size < 6 + 3 * colors) return 3;

    // The bug: nothing compares `colors` with MAX_COLORS
    unsigned char *palette = malloc(3 * MAX_COLORS);
    if (palette == NULL) return 4;
    for (size_t i = 0; i < 3 * colors; i++) palette[i] = file[6 + i];

    unsigned sum = 0;
    for (size_t i = 0; i < 3 * colors; i++) sum += palette[i];
    free(palette);
    printf("%zu colors, sum %u\n", colors, sum);
    return 0;
}

int main(void) {
    unsigned char file[1024];
    ssize_t size = read(STDIN_FILENO, file, sizeof file);
    return size < 0 ? 5 : parse(file, size);
}
