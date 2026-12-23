// A Windows library that parses records, with planted mistakes. docs/snapshots.md
// captures and fuzzes it.
#include <windows.h>
#include <stdlib.h>
#include <string.h>

typedef struct { unsigned char *data; size_t size; } Table;

static int name_of(const unsigned char *data, size_t size) {
    char name[24];
    // Mistake: the length comes from the file
    memcpy(name, data + 1, data[0]);
    return size > data[0] && name[0] == 'N';
}

static int grow(Table *table, const unsigned char *data, size_t size) {
    size_t wanted = data[0] * 8;
    unsigned char *new = HeapReAlloc(GetProcessHeap(), HEAP_ZERO_MEMORY, table->data, wanted + 1);
    if (!new) return 0;
    table->data = new;
    table->size = wanted;
    // Mistake: the last value of a table lies one block behind it
    if (size > 9) memcpy(new + (data[1] & 31) * 8, data + 2, 8);
    return 1;
}

__declspec(dllexport) int parse_records(const unsigned char *data, size_t size) {
    if (size < 8 || memcmp(data, "WREC", 4) || *(const unsigned short *)(data + 4) != 0x0201) return -1;
    Table table = { HeapAlloc(GetProcessHeap(), HEAP_ZERO_MEMORY, 64), 64 };
    int count = 0;
    size_t at = 6;
    while (at + 2 <= size) {
        unsigned kind = data[at], length = data[at + 1];
        const unsigned char *body = data + at + 2;
        if (at + 2 + length > size) break;
        switch (kind) {
        case 1: if (length) count += name_of(body, length); break;
        case 2: if (length > 2) count += grow(&table, body, length); break;
        case 3: if (length == 4 && table.size) {
            unsigned index = *(const unsigned *)body;
            if (index < table.size) table.data[index]++;
            // Mistake: the block may be gone already
            if (index == 0x31337) { HeapFree(GetProcessHeap(), 0, table.data); count++; }
        } break;
        case 4: {
            char *text = malloc(length + 1);
            memcpy(text, body, length);
            text[length] = 0;
            if (!strcmp(text, "quit")) { free(text); goto done; }
            if (strlen(text) > 40) *(volatile int *)(size_t)length = 1;
            free(text);
        } break;
        case 5: if (length == 2 && body[0] == body[1]) RaiseException(0xE0001234, 0, 0, NULL); break;
        }
        at += 2 + length;
    }
done:
    HeapFree(GetProcessHeap(), 0, table.data);
    return count;
}
