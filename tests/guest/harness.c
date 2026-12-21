// A small server with a bug behind each way in: a buffer with a length, a pair of
// pointers, a string, a global buffer, a file, and stdin. docs/harness.md uses it for its examples.
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

struct request { int kind; unsigned size; const unsigned char *data; };

unsigned char packet[256];
int packet_size;
static unsigned table[4096];
static volatile int sink;

// Reads one byte too many if the data ends after "PK"
__attribute__((noinline)) int parse(const unsigned char *data, unsigned long size) {
    if (size < 2 || data[0] != 'P' || data[1] != 'K') return -1;
    return data[2] + table[size % 4096];
}

// Looks for the end of a price, and forgets to look for the end of the data
__attribute__((noinline)) int parse_price(const char *at, const char *end) {
    int cents = 0;
    if (at == end || *at++ != '$') return -1;
    for (; *at >= '0' && *at <= '9'; at++) cents = cents * 10 + *at - '0';
    return cents;
}

// Fails on a tag that nothing closes
__attribute__((noinline)) int parse_line(const char *line) {
    if (line[0] == '<' && !strchr(line, '>')) abort();
    return strlen(line);
}

// Trusts the length inside the packet
__attribute__((noinline)) void handle_packet(void) {
    char name[16];
    if (packet_size > 2 && packet[0] == 'N') memcpy(name, packet + 2, packet[1]);
    sink += packet_size > 2 ? name[0] : 0;
}

// The data hangs behind two pointers
__attribute__((noinline)) int serve(struct request **queue) {
    const struct request *request = queue[0];
    if (request->kind != 7) return 0;
    return parse(request->data, request->size);
}

static void load(const char *path) {
    FILE *file = fopen(path, "rb");
    if (!file) return;
    fseek(file, 0, SEEK_END);
    long size = ftell(file);
    rewind(file);
    unsigned char *data = malloc(size);
    if (fread(data, 1, size, file) == size && size > 0 && data[0] == '#') sink = data[size];
    free(data);
    fclose(file);
}

int main(int argc, char **argv) {
    // Work that no case should repeat
    for (unsigned round = 0; round < 3; round++) {
        for (unsigned i = 0; i < 4096; i++) table[i] = table[i] * 31 + (i ^ round);
    }
    if (argc > 1) load(argv[1]);
    static const char *const greetings[] = { "hello", "PK0", "x" };
    for (int i = 0; i < 3; i++) sink += parse((const unsigned char *)greetings[i], strlen(greetings[i]));
    static const char price[] = "$1995,";
    sink += parse_price(price, price + 6);
    sink += parse_line("a line");
    struct request request = { 7, 5, (const unsigned char *)"hello" }, *queue[] = { &request };
    sink += serve(queue);
    for (packet_size = 3; packet_size < 1000; packet_size++) handle_packet();

    char line[64];
    if (fgets(line, sizeof line, stdin) && line[0] == '?') abort();
    printf("done %d\n", sink != 0);
    return 0;
}
