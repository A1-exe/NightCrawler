// A table leads from state to state, so every input runs the same code. Only the
// number of the state shows how much of the word an input holds.
#include <stdint.h>
#include <stdio.h>

static uint8_t next[6][256];

__attribute__((noinline)) void walk(const uint8_t *in, size_t size) {
    unsigned state = 0;
    for (size_t i = 0; i < size; i++) state = next[state][in[i]];
    if (state == 4) __builtin_trap();
}

int main(void) {
    static const char word[] = "Qz7:.";
    static const uint8_t order[] = {0, 5, 2, 1, 3, 4};
    uint8_t in[16];
    for (int i = 0; i < 5; i++) next[order[i]][(uint8_t)word[i]] = order[i + 1];
    walk(in, fread(in, 1, sizeof in, stdin));
    return 0;
}
