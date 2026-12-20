// Correct code that still reads bytes it never wrote: struct padding and
// string functions that scan whole words
#include <stdio.h>
#include <string.h>

struct Small { char a; int b; };
struct Mixed { char a; short b; char c; long d; char e; };

__attribute__((noinline)) static struct Small make(int x) {
    struct Small s;
    s.a = x;
    s.b = x * 2;
    return s;
}

__attribute__((noinline)) static void show(struct Mixed m) {
    printf("%d %d %d %ld %d\n", m.a, m.b, m.c, m.d, m.e);
}

int main(int argc, char **argv) {
    struct Small array[4], one = make(argc);
    for (int i = 0; i < 4; i++) array[i] = one;
    printf("%d %d\n", array[2].a, array[3].b);

    struct Mixed m;
    m.a = argc; m.b = 2; m.c = 3; m.d = 4; m.e = 5;
    struct Mixed copy = m;
    show(copy);

    char text[64];
    strcpy(text + 3, "find=me");
    puts(strchr(text + 3, '=') + 1);
    return 0;
}
