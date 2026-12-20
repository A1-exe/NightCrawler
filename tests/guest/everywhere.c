// Integers, floating point, strings, the heap and files on every architecture.
// The exit code is 7.

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>
#include <errno.h>
#include <fcntl.h>
#include <unistd.h>
#include <sys/stat.h>
static int cmp(const void *a, const void *b) { return *(const int *)a - *(const int *)b; }
int main(int argc, char **argv) {
    printf("hello %d %s\n", argc, argv[1] ? argv[1] : "none");
    int v[100]; unsigned s = 1;
    for (int i = 0; i < 100; i++) { s = s * 1103515245 + 12345; v[i] = s >> 16 & 1023; }
    qsort(v, 100, sizeof v[0], cmp);
    for (int i = 0; i < 100; i += 9) printf("%d ", v[i]);
    puts("");
    double d = 0; for (int i = 1; i < 50; i++) d += sqrt(i) / (i + 1) + sin(i) * exp(-i / 10.0);
    printf("%.15g %.6e %a %g\n", d, d * 1e100, d, 1.0 / 3);
    float f = 1.1f; for (int i = 0; i < 10; i++) f = f * f - 0.5f * i;
    printf("%g %d %u %lld\n", f, (int)1e5, (unsigned)3e9, (long long)-1.5e15);
    printf("%Lg\n", (long double)d / 3);
    long long ll = 0x123456789abcdefLL; printf("%lld %llx %lld %lld\n", ll / 1234567, ll >> 13, ll % 1000003, ll * 77);
    char buf[256]; memset(buf, 'x', sizeof buf); buf[200] = 0; strcpy(buf + 3, "world"); printf("%s %zu\n", buf, strlen(buf));
    char *p = malloc(1000); strcpy(p, "heap string"); p = realloc(p, 100000); printf("%s %s\n", p, strchr(p, 's')); free(p);
    struct stat st; int r = stat("/etc/passwd", &st); printf("%d %d\n", r, S_ISREG(st.st_mode));
    r = open("/nonexistent", O_RDONLY); printf("%d %s\n", r, strerror(errno));
    FILE *fp = fopen("/etc/hostname", "r"); if (fp) { printf("%d\n", fgets(buf, 100, fp) != 0); fclose(fp); }
    time_t t = 86400 * 365; struct tm *tm = gmtime(&t); printf("%d-%d-%d\n", tm->tm_year, tm->tm_mon, tm->tm_mday);
    double x; sscanf("3.25e2 17", "%lf %d", &x, &r); printf("%g %d\n", x, r);
    return 7;
}
