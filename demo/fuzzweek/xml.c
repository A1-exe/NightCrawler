// Harness for libxml2. gamozo's XML target had a function `fuzzme` with the same
// arguments, and its last four input bytes held options, as they do here.
//
//   xml < file
#include <libxml/parser.h>
#include <stdio.h>
#include <stdlib.h>

#define LONGEST (1 << 16)

// Files of the host would make the results depend on it
static xmlParserInputPtr no_file(const char *url, const char *id, xmlParserCtxtPtr context) {
    (void)url, (void)id, (void)context;
    return NULL;
}

static void quiet(void *context, const char *format, ...) { (void)context, (void)format; }

// NightCrawler takes its snapshot at the first instruction of this function
__attribute__((noinline)) void fuzzme(const unsigned char *data, size_t size) {
    if (size < 4) return;
    size -= 4;
    int options = data[size] | data[size + 1] << 8 | data[size + 2] << 16 | (data[size + 3] & 0x7f) << 24;
    xmlDocPtr document = xmlReadMemory((const char *)data, (int)size, "noname.xml", NULL, options);
    if (document) xmlFreeDoc(document);
}

int main(void) {
    unsigned char *data = malloc(LONGEST);
    size_t size = fread(data, 1, LONGEST, stdin);
    xmlInitParser();
    xmlSetExternalEntityLoader(no_file);
    xmlSetGenericErrorFunc(NULL, quiet);
    fuzzme(data, size);
    return 0;
}
