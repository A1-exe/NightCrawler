// A magic number that the input meets only through an exclusive or. The key is
// volatile, so that the compiler cannot fold it into the magic number. The
// comparison then shows the fuzzer no operand that the input holds, and only
// the bytes that the operands share point the way.
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

static volatile uint32_t key = 0x5a3c96e1;

int main(void) {
    char buf[64];
    if (read(0, buf, sizeof buf) < 4) return 1;
    uint32_t value;
    memcpy(&value, buf, 4);
    if ((value ^ key) == 0xfeedf00d) abort();
    return 0;
}
