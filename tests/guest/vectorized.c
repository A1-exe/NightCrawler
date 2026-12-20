// Loops that GCC vectorizes at -O3
#include <stdint.h>
#include <stdio.h>

#define N 1003
static int32_t a[N], b[N], c[N];
static double x[N], y[N];
static float f[N];
static uint8_t bytes[N], out[N];
static int64_t wide[N];
static int16_t shorts[N];

int main(void) {
    for (int i = 0; i < N; i++) {
        a[i] = i * 7919 - 400000; b[i] = (i ^ 0x55) + 1; x[i] = i * 0.37; f[i] = i * 1.5f - 300;
        bytes[i] = i * 13; shorts[i] = i * 77;
    }
    int64_t sum = 0;
    for (int i = 0; i < N; i++) c[i] = a[i] * 3 + (b[i] << 2) - (a[i] >> 3);
    for (int i = 0; i < N; i++) sum += c[i];
    for (int i = 0; i < N; i++) y[i] = x[i] * 2.5 + (a[i] > 0 ? x[i] : -x[i]);
    double total = 0;
    for (int i = 0; i < N; i++) total += y[i];
    int32_t max = INT32_MIN;
    for (int i = 0; i < N; i++) max = c[i] > max ? c[i] : max;
    for (int i = 0; i < N; i++) wide[i] = (int64_t)a[i] * b[i] + shorts[i];
    for (int i = 0; i < N; i++) sum ^= wide[i];
    for (int i = 0; i < N; i++) out[i] = (bytes[i] + bytes[N - 1 - i] + 1) >> 1;
    for (int i = 0; i < N; i++) sum = sum + out[i];
    for (int i = 0; i < N; i++) c[i] = (int32_t)f[i] / b[i];
    for (int i = 0; i < N; i++) sum += c[i];
    for (int i = 0; i < N / 3; i++) { bytes[3 * i] = i; bytes[3 * i + 1] = i >> 1; bytes[3 * i + 2] = ~i; }
    for (int i = 0; i < N; i++) sum = sum + bytes[i];
    printf("%ld %a %d\n", sum, total, max);
    return 0;
}
