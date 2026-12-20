// glibc's string routines, which use the vector unit, at every alignment
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

int main(void) {
    char a[300], b[300];
    unsigned long check = 0;
    for (int start = 0; start < 20; start++)
        for (int len = 0; len < 200; len += 1 + len / 8) {
            for (int i = 0; i < len; i++) a[start + i] = 'a' + (i * 7 + start) % 26;
            a[start + len] = 0;
            strcpy(b + 3, a + start);
            check = check * 31 + strlen(b + 3);
            check = check * 31 + (strcmp(a + start, b + 3) == 0);
            check = check * 31 + (memcmp(a + start, b + 3, len + 1) == 0);
            char *z = strchr(b + 3, 'z');
            check = check * 31 + (z ? z - b : 0);
            char *q = strrchr(b + 3, 'q');
            check = check * 31 + (q ? q - b : 0);
            memmove(b + 5, b + 3, len + 1);
            check = check * 31 + strlen(b + 5) + (unsigned char)b[5 + len / 2];
            memset(b, start, sizeof b);
            check = check * 31 + (memchr(b, start + 1, sizeof b) == NULL);
        }
    printf("%016lx\n", check);

    char text[] = "the quick brown fox jumps over the lazy dog";
    for (char *word = strtok(text, " "); word; word = strtok(NULL, " ")) printf("%zu%s ", strlen(word), word);
    printf("\n%s %d\n", strstr("needle in haystack", "in"), atoi("-1234"));
    char line[64];
    snprintf(line, sizeof line, "%05d|%-8s|%+.2e|%#x", 42, "left", 12345.678, 255);
    puts(line);
    int number;
    char name[20];
    printf("%d %d %s\n", sscanf("17 seventeen", "%d %19s", &number, name), number, name);
    return 0;
}
