// Three real bugs: an unset variable, a partly filled array and a short read
#include <stdio.h>
#include <unistd.h>

__attribute__((noinline)) static void maybe_set(int *p, int count) { if (count > 5) *p = 1; }
__attribute__((noinline)) static void fill(int *p, int n) { for (int i = 0; i < n; i++) p[i] = i; }

__attribute__((noinline)) static void unset_variable(int argc) {
    int value;
    maybe_set(&value, argc);
    puts(value ? "set" : "unset");
}

__attribute__((noinline)) static void partial_array(int argc) {
    int table[16], sum = 0;
    fill(table, 8 + argc);
    for (int i = 0; i < 16; i++) sum += table[i];
    puts(sum ? "nonzero" : "zero");
}

__attribute__((noinline)) static void short_read(void) {
    char buf[64];
    read(0, buf, sizeof buf);
    puts(buf[5] == 'x' ? "x" : "other");
}

int main(int argc, char **argv) {
    unset_variable(argc);
    partial_array(argc);
    short_read();
    return 0;
}
