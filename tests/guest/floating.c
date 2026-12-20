// Floating point: libm, conversions, rounding modes and exception flags
#include <fenv.h>
#include <float.h>
#include <math.h>
#include <stdio.h>

int main(void) {
    volatile double values[] = {0.0, 0.5, 1.0, 2.5, 3.5, -1.25, 1e10, 1e-10, 1e300, 123.456};
    for (int i = 0; i < 10; i++) {
        double x = values[i];
        printf("%a %a %a %a %a\n", sin(x), exp(x / 100), log(fabs(x) + 1), sqrt(fabs(x)), atan2(x, 2));
        printf("%a %a %ld %d\n", pow(fabs(x), 0.3), cbrt(x), lrint(fmin(x, 1e9)), (int)fmin(x, 1e9));
        printf("%a %a %g\n", (double)sinf((float)x), fma(x, x, -1), (double)(float)x);
    }
    int modes[] = {FE_TONEAREST, FE_TOWARDZERO, FE_DOWNWARD, FE_UPWARD};
    for (int i = 0; i < 4; i++) {
        fesetround(modes[i]);
        volatile double one = 1, three = 3;
        double third = one / three;
        long rounded = lrint(values[3]);
        fesetround(FE_TONEAREST);
        printf("%a %ld\n", third, rounded);
    }
    volatile double zero = 0, huge = DBL_MAX, sink;
    feclearexcept(FE_ALL_EXCEPT);
    sink = 1 / zero;
    printf("%d\n", fetestexcept(FE_ALL_EXCEPT));
    sink = huge * huge;
    sink = sqrt(-1 - zero);
    printf("%d %f\n", fetestexcept(FE_ALL_EXCEPT), sink);
    volatile long double quad = 1.0L / 3;
    printf("%.30Lf\n", quad * 2);
    volatile _Float16 half = 1.0f16 / 3;
    printf("%a\n", (double)half);
    return 0;
}
