// Heap errors, one per mode. Mode "ok" runs correct code that covers every
// allocation function, and prints the same text with any allocator.
#define _GNU_SOURCE
#include <malloc.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static volatile int sink;

__attribute__((noinline)) static int decide(int value) { return value ? puts("yes") : puts("no"); }

static int ok(void) {
    char *text = malloc(6);
    strcpy(text, "hello");
    text = realloc(text, 12);
    strcat(text, " heap");
    char *copy = strdup(text);
    free(text);
    puts(copy);

    int *zeros = calloc(100, sizeof *zeros), sum = 0;
    for (int i = 0; i < 100; i++) sum += zeros[i];
    zeros = reallocarray(zeros, 10, sizeof *zeros);
    printf("%d %d\n", sum, calloc(SIZE_MAX / 2, 4) == NULL);

    void *a = aligned_alloc(256, 512), *b = memalign(64, 10), *c, *d = valloc(5);
    int status = posix_memalign(&c, 4096, 100), bad = posix_memalign(&c + 0, 3, 8);
    printf("%d %d %d %d %d %d\n", (int)((uintptr_t)a % 256), (int)((uintptr_t)b % 64),
        (int)((uintptr_t)c % 4096), (int)((uintptr_t)d % 4096), status, bad);
    printf("%d\n", malloc_usable_size(b) >= 10);
    free(a); free(b); free(c); free(d); free(zeros); free(NULL);

    // More than the whole guest memory, if nothing reused a freed block
    for (int i = 0; i < 4000; i++) {
        char *block = malloc(100000);
        block[i] = i;
        if (block[i] != (char)i) return 1;
        free(block);
    }
    size_t length = 0;
    char *line = NULL;
    while (getline(&line, &length, stdin) > 0) printf("%s", line);
    free(line);
    free(copy);
    return 0;
}

int main(int argc, char **argv) {
    const char *mode = argc > 1 ? argv[1] : "ok";
    char *p = malloc(13);
    memset(p, 'a', 13);
    if (!strcmp(mode, "ok")) { free(p); return ok(); }
    if (!strcmp(mode, "write-past")) p[13] = 1;
    if (!strcmp(mode, "read-past")) sink = p[13];
    if (!strcmp(mode, "write-before")) p[-1] = 1;
    if (!strcmp(mode, "use-after-free")) { free(p); sink = p[2]; }
    if (!strcmp(mode, "write-after-free")) { free(p); p[2] = 1; }
    if (!strcmp(mode, "use-after-realloc")) { char *q = realloc(p, 20); sink = p[0]; free(q); }
    if (!strcmp(mode, "double-free")) { free(p); free(p); }
    if (!strcmp(mode, "free-inside")) free(p + 1);
    if (!strcmp(mode, "free-stack")) free(&p);
    // realloc must keep the state of each byte
    if (!strcmp(mode, "unset")) { int *q = malloc(64); q[0] = 1; q = realloc(q, 128); decide(q[9]); free(q); }
    if (!strcmp(mode, "unset-size")) { size_t *q = malloc(64); void *volatile r = malloc(q[3] & 63); free(r); free(q); }
    if (!strcmp(mode, "unset-address")) { size_t *q = malloc(64); sink = p[q[3] & 7]; free(q); }
    puts("survived");
    return 0;
}
