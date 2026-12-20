// File system changes, which must stay inside the emulator

#define _GNU_SOURCE
#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <poll.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

static int by_name(const void *a, const void *b) { return strcmp(*(char **)a, *(char **)b); }

static void list(const char *path) {
    char *names[32];
    int count = 0;
    DIR *dir = opendir(path);
    if (!dir) { printf("opendir: %s\n", strerror(errno)); return; }
    for (struct dirent *e; (e = readdir(dir)) && count < 32;) names[count++] = strdup(e->d_name);
    closedir(dir);
    qsort(names, count, sizeof *names, by_name);
    printf("%d entries:", count);
    for (int i = 0; i < count; i++) printf(" %s", names[i]);
    printf("\n");
}

static void slurp(const char *path) {
    char text[256];
    FILE *f = fopen(path, "r");
    if (!f) { printf("fopen: %s\n", strerror(errno)); return; }
    size_t n = fread(text, 1, sizeof text - 1, f);
    text[n] = 0;
    fclose(f);
    printf("%zu bytes: %s\n", n, text);
}

int main(int argc, char **argv) {
    // The caller passes a directory that does not exist yet
    const char *dir = argc > 1 ? argv[1] : "nightcrawler-scratch";
    printf("mkdir %d, again %d %s\n", mkdir(dir, 0755), mkdir(dir, 0755), strerror(errno));
    printf("chdir %d\n", chdir(dir));
    list(".");

    FILE *f = fopen("notes", "w");
    for (int i = 0; i < 10; i++) fprintf(f, "%d,", i * i);
    fclose(f);
    slurp("notes");

    f = fopen("notes", "a");
    fputs("end", f);
    fclose(f);
    f = fopen("notes", "r+");
    fseek(f, 2, SEEK_SET);
    fputs("XX", f);
    fclose(f);
    slurp("notes");

    int fd = open("notes", O_RDWR), copy = dup(fd);
    char text[16] = { 0 };
    lseek(copy, 4, SEEK_SET);                     // Duplicates share their cursor
    read(fd, text, 3);
    struct stat st;
    fstat(fd, &st);
    printf("read %s at %ld, size %ld, regular %d\n", text, (long)lseek(fd, 0, SEEK_CUR), (long)st.st_size, S_ISREG(st.st_mode));
    ftruncate(fd, 5);
    pwrite(fd, "tail", 4, 8);
    fstat(fd, &st);
    char *map = mmap(NULL, 4096, PROT_READ, MAP_PRIVATE, fd, 0);
    printf("size %ld, gap %d %d %d, tail %.4s\n", (long)st.st_size, map[5], map[6], map[7], map + 8);

    printf("exclusive %d %s\n", open("notes", O_CREAT | O_EXCL | O_WRONLY, 0600), strerror(errno));
    printf("read-only write %zd %s\n", write(open("notes", O_RDONLY), "x", 1), strerror(errno));
    printf("rename %d\n", rename("notes", "renamed"));
    slurp("notes");
    mkdir("inner", 0700);
    close(creat("inner/leaf", 0640));
    stat("inner/leaf", &st);
    printf("mode %o\n", st.st_mode & 0777);
    chmod("inner/leaf", 0600);
    stat("inner/leaf", &st);
    printf("mode %o, access %d %d\n", st.st_mode & 0777, access("inner/leaf", F_OK), access("inner/none", F_OK));
    list(".");
    list("inner");
    printf("rmdir %d %s\n", rmdir("inner"), strerror(errno));
    printf("unlink %d, rmdir %d, then %d\n", unlink("inner/leaf"), rmdir("inner"), rmdir("inner"));

    // An unlinked file lives on until the last descriptor closes
    unlink("renamed");
    printf("orphan %zd %.4s\n", pread(fd, text, 4, 8), text);
    f = tmpfile();
    fputs("temporary", f);
    rewind(f);
    fgets(text, sizeof text, f);
    printf("%s\n", text);

    int null = open("/dev/null", O_RDWR), zero = open("/dev/zero", O_RDONLY);
    printf("null %zd %zd, ", write(null, "abc", 3), read(null, text, 3));
    printf("zero %zd %d\n", read(zero, text, 3), text[0] | text[1] | text[2]);
    struct pollfd p = { .fd = null, .events = POLLIN | POLLOUT };
    printf("poll %d\n", poll(&p, 1, 0));
    dup2(fd, 20);
    printf("dup2 %d\n", fcntl(20, F_GETFL) & O_ACCMODE);

    chdir("..");
    list(dir);
    printf("rmdir %d\n", rmdir(dir));
    printf("directory write %d %s\n", open("/", O_WRONLY), strerror(errno));
    return 0;
}
