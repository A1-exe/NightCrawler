// Heap, mmap, files and alloca
#include <alloca.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <unistd.h>

int main(int argc, char **argv) {
    void *blocks[64];
    for (int round = 0; round < 10; round++) {
        for (int i = 0; i < 64; i++) memset(blocks[i] = malloc(1 << (i % 18)), i, 1 << (i % 18));
        for (int i = 0; i < 64; i += 2) blocks[i] = realloc(blocks[i], 3 << (i % 18));
        for (int i = 0; i < 64; i++) free(blocks[(i * 5) % 64]);
    }
    int *zeroed = calloc(1000, sizeof *zeroed);
    int sum = 0;
    for (int i = 0; i < 1000; i++) sum += zeroed[i];
    printf("calloc %d\n", sum);
    free(zeroed);

    char *map = mmap(NULL, 3 * 4096, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    strcpy(map + 4096, "mapped");
    mprotect(map, 3 * 4096, PROT_READ);
    printf("mmap %s %d\n", map + 4096, map[0]);
    munmap(map, 3 * 4096);

    char *stack = alloca(100 * argc);
    memset(stack, 'x', 99);
    stack[99] = 0;
    printf("alloca %zu\n", strlen(stack));

    FILE *self = fopen(argv[0], "rb");
    char magic[5] = {0};
    size_t got = fread(magic, 1, 4, self);
    fseek(self, 0, SEEK_END);
    printf("file %zu %s %d\n", got, magic + 1, ftell(self) > 1000);
    fclose(self);
    printf("missing %d\n", fopen("/nonexistent/file", "r") == NULL);
    printf("env %s\n", getenv("NOT_SET") ? "set" : "unset");

    char line[100];
    while (fgets(line, sizeof line, stdin)) printf("stdin %s", line);
    return 0;
}
