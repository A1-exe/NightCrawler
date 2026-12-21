// A hot loop that faults. Its running values live in host registers by then, and
// --engine verify checks that the fault wrote them back.
#include <stdint.h>
#include <stdlib.h>

int main(void) {
    volatile uint64_t *p = calloc(8, 8);
    uint64_t sum = 1, old = 2;
    for (uint64_t i = 0; ; i++) {
        uint64_t next = sum * 3 + old + p[(i & 7) + (i > 50000 ? i << 24 : 0)];
        old = sum;
        p[i & 7] = sum = next;
    }
}
