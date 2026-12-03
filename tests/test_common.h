#ifndef CRATER_TEST_COMMON_H
#define CRATER_TEST_COMMON_H

#include <math.h>
#include <stdio.h>
#include <stdlib.h>

static int g_test_pass = 0;
static int g_test_fail = 0;

#define TEST_ASSERT(cond)                                                       \
    do {                                                                        \
        if (!(cond)) {                                                          \
            fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);     \
            g_test_fail++;                                                      \
            return;                                                             \
        }                                                                       \
    } while (0)

#define TEST_ASSERT_NEAR(a, b, tol)                                             \
    do {                                                                        \
        double _a = (double)(a);                                                \
        double _b = (double)(b);                                                \
        double _d = fabs(_a - _b);                                              \
        if (!(_d <= (tol))) {                                                   \
            fprintf(stderr,                                                     \
                    "FAIL %s:%d: |%s (%.10g) - %s (%.10g)| = %.10g > %.10g\n",  \
                    __FILE__, __LINE__, #a, _a, #b, _b, _d, (double)(tol));     \
            g_test_fail++;                                                      \
            return;                                                             \
        }                                                                       \
    } while (0)

#define RUN_TEST(fn)                                                            \
    do {                                                                        \
        int _before = g_test_fail;                                              \
        fn();                                                                   \
        if (g_test_fail == _before) {                                           \
            printf("  [PASS] %s\n", #fn);                                       \
            g_test_pass++;                                                      \
        } else {                                                                \
            printf("  [FAIL] %s\n", #fn);                                       \
        }                                                                       \
    } while (0)

#define TEST_SUMMARY()                                                          \
    do {                                                                        \
        printf("Summary: %d passed, %d failed\n", g_test_pass, g_test_fail);    \
        return g_test_fail == 0 ? 0 : 1;                                        \
    } while (0)

#endif /* CRATER_TEST_COMMON_H */
