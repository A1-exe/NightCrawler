// Calls the library once, with a small but valid input.
#include <windows.h>
#include <stdio.h>
#include <string.h>

__declspec(dllimport) int parse_records(const unsigned char *data, size_t size);

int main(void) {
    static const char sample[] = "WREC\x01\x02" "\x01\x04\x03Nab" "\x02\x0b\x04\x01" "abcdefghi" "\x03\x04\x05\0\0\0" "\x04\x04quit";
    unsigned char data[sizeof sample - 1];
    memcpy(data, sample, sizeof data);
    printf("%d\n", parse_records(data, sizeof data));
    return 0;
}
