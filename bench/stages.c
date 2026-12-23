// Seven locks that a fuzzer has to open, for comparing kinds of feedback. The
// first byte of the input chooses the lock, and each one ends in a crash of its
// own. The idea follows gamozolabs' Hellscape, the code does not.
//
//   0  magic bytes, one branch each: new edges lead the way
//   1  three calls of one comparison loop: all of them share their edges
//   2  a number compared after an exclusive or, a byte swap and an addition
//   3  a state machine whose state only lives in a register
//   4  a counter of valid records, without a branch for each of them
//   5  a counter of separators that must pass the size of a table
//   6  like 3, with 25 states
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

// Each crash needs an instruction of its own
static volatile char *volatile nowhere;
#define CRASH(n) (*nowhere = (n))

static volatile uint32_t key = 0x5bd1e995, step = 0x1b873593;

// Returns the number of equal bytes. All callers share it, like memcmp.
__attribute__((noinline)) static size_t common(const uint8_t *a, const uint8_t *b, size_t size) {
    size_t i = 0;
    while (i < size && a[i] == b[i]) i++;
    return i;
}

__attribute__((noinline)) static void magic(const uint8_t *in, size_t size) {
    if (size < 8) return;
    if (in[0] != 0x93) return;
    if (in[1] != 'N') return;
    if (in[2] != 'C') return;
    if (in[3] != 0x07) return;
    if (in[4] != 'l') return;
    if (in[5] != 0xe2) return;
    if (in[6] != '?') return;
    if (in[7] != 0x1a) return;
    CRASH(1);
}

__attribute__((noinline)) static void strings(const uint8_t *in, size_t size) {
    static const uint8_t first[] = "Header", second[] = "\x01Table", third[] = "Footer\xff";
    if (size < 20) return;
    if (common(in, first, 6) != 6) return;
    if (common(in + 6, second, 6) != 6) return;
    if (common(in + 12, third, 7) != 7) return;
    CRASH(2);
}

__attribute__((noinline)) static void transformed(const uint8_t *in, size_t size) {
    uint32_t number;
    if (size < 4) return;
    memcpy(&number, in, 4);
    if (__builtin_bswap32(number ^ key) + step == 0xcafe4a11) CRASH(3);
}

// Each character of the word leads to the next state, any other one back to the
// start. Table lookups choose the state, so every path runs the same code.
static uint8_t next[9][256], longer[25][256];

__attribute__((noinline)) static unsigned walk(uint8_t (*table)[256], const uint8_t *in, size_t size) {
    unsigned state = 0;
    for (size_t i = 0; i < size; i++) state = table[state][in[i]];
    return state;
}

static void build(uint8_t (*table)[256], const char *word, const uint8_t *order, unsigned length) {
    for (unsigned i = 0; i < length; i++) table[order[i]][(uint8_t)word[i]] = order[i + 1];
    memset(table[order[length]], order[length], 256);
}

#ifndef RECORDS
#define RECORDS 12
#endif

__attribute__((noinline)) static void records(const uint8_t *in, size_t size) {
    unsigned valid = 0;
    for (size_t i = 0; i + 4 <= size; i += 4)
        valid += ((in[i] ^ in[i + 1]) == 0x5a) & (in[i + 2] < 16);
    if (valid == RECORDS) CRASH(5);
}

// Every ';' starts a field, and the table has room for 40 of them
__attribute__((noinline)) static void fields(const uint8_t *in, size_t size) {
    static uint16_t starts[40];
    unsigned count = 0;
    for (size_t i = 0; i < size; i++) {
        starts[count < 40 ? count : 0] = i;
        count += in[i] == ';';
    }
    if (count > 40) CRASH(6 + starts[0]);
}

__attribute__((noinline)) void stages(const uint8_t *in, size_t size) {
    if (size == 0) return;
    switch (in[0]) {
        case 0: magic(in + 1, size - 1); break;
        case 1: strings(in + 1, size - 1); break;
        case 2: transformed(in + 1, size - 1); break;
        case 3: if (walk(next, in + 1, size - 1) == 4) CRASH(4); break;
        case 4: records(in + 1, size - 1); break;
        case 5: fields(in + 1, size - 1); break;
        case 6: if (walk(longer, in + 1, size - 1) == 14) CRASH(7); break;
    }
}

int main(void) {
    static uint8_t input[1024];
    // The numbers of the states follow no order, as in a real table
    static const uint8_t order[] = {0, 5, 2, 7, 1, 8, 3, 6, 4};
    uint8_t steps[25];
    for (unsigned i = 0; i < 25; i++) steps[i] = i * 11 % 25;
    build(next, "Qz7:end.", order, 8);
    build(longer, "<?config Version=\"2.7\"?>", steps, 24);
    stages(input, fread(input, 1, sizeof input, stdin));
    return 0;
}
