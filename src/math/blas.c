#include "crater/math.h"
#include "crater/thread_pool.h"

#include <math.h>
#include <stdatomic.h>
#include <stdlib.h>
#include <string.h>

#if defined(CRATER_HAVE_OPENBLAS)
#include <cblas.h>
#endif

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
#include <immintrin.h>
#define CRATER_CAN_AVX2_FMA 1
#define CRATER_AVX2_TARGET __attribute__((target("avx2,fma")))
#else
#define CRATER_CAN_AVX2_FMA 0
#define CRATER_AVX2_TARGET
#endif

#if defined(__aarch64__)
#include <arm_neon.h>
#define CRATER_USE_NEON 1
#else
#define CRATER_USE_NEON 0
#endif

#if CRATER_CAN_AVX2_FMA
static inline bool blas_has_avx2_fma(void) {
#if defined(__AVX2__) && defined(__FMA__)
    return true;
#else
    static atomic_int cached = -1;
    int v = atomic_load_explicit(&cached, memory_order_relaxed);
    if (CRATER_UNLIKELY(v < 0)) {
        CraterCpuFeatures f = crater_cpu_features();
        v = (f.avx2 && f.fma) ? 1 : 0;
        atomic_store_explicit(&cached, v, memory_order_relaxed);
    }
    return v != 0;
#endif
}

CRATER_AVX2_TARGET
static inline double hsum256_pd(__m256d v) {
    __m128d lo = _mm256_castpd256_pd128(v);
    __m128d hi = _mm256_extractf128_pd(v, 1);
    lo = _mm_add_pd(lo, hi);
    __m128d shuf = _mm_unpackhi_pd(lo, lo);
    return _mm_cvtsd_f64(_mm_add_sd(lo, shuf));
}

CRATER_AVX2_TARGET
static double ddot_avx2(size_t n, const double *x, const double *y) {
    size_t i = 0u;
    __m256d s0 = _mm256_setzero_pd();
    __m256d s1 = _mm256_setzero_pd();
    __m256d s2 = _mm256_setzero_pd();
    __m256d s3 = _mm256_setzero_pd();
    for (; i + 16u <= n; i += 16u) {
        s0 = _mm256_fmadd_pd(_mm256_loadu_pd(x + i), _mm256_loadu_pd(y + i), s0);
        s1 = _mm256_fmadd_pd(_mm256_loadu_pd(x + i + 4u),
                             _mm256_loadu_pd(y + i + 4u), s1);
        s2 = _mm256_fmadd_pd(_mm256_loadu_pd(x + i + 8u),
                             _mm256_loadu_pd(y + i + 8u), s2);
        s3 = _mm256_fmadd_pd(_mm256_loadu_pd(x + i + 12u),
                             _mm256_loadu_pd(y + i + 12u), s3);
    }
    s0 = _mm256_add_pd(_mm256_add_pd(s0, s1), _mm256_add_pd(s2, s3));
    for (; i + 4u <= n; i += 4u) {
        s0 = _mm256_fmadd_pd(_mm256_loadu_pd(x + i), _mm256_loadu_pd(y + i), s0);
    }
    double sum = hsum256_pd(s0);
    for (; i < n; ++i) {
        sum += x[i] * y[i];
    }
    return sum;
}

CRATER_AVX2_TARGET
static void daxpy_avx2(size_t n, double alpha, const double *x, double *y) {
    size_t i = 0u;
    __m256d va = _mm256_set1_pd(alpha);
    for (; i + 16u <= n; i += 16u) {
        _mm256_storeu_pd(y + i, _mm256_fmadd_pd(va, _mm256_loadu_pd(x + i),
                                                _mm256_loadu_pd(y + i)));
        _mm256_storeu_pd(
            y + i + 4u,
            _mm256_fmadd_pd(va, _mm256_loadu_pd(x + i + 4u),
                            _mm256_loadu_pd(y + i + 4u)));
        _mm256_storeu_pd(
            y + i + 8u,
            _mm256_fmadd_pd(va, _mm256_loadu_pd(x + i + 8u),
                            _mm256_loadu_pd(y + i + 8u)));
        _mm256_storeu_pd(
            y + i + 12u,
            _mm256_fmadd_pd(va, _mm256_loadu_pd(x + i + 12u),
                            _mm256_loadu_pd(y + i + 12u)));
    }
    for (; i + 4u <= n; i += 4u) {
        _mm256_storeu_pd(y + i, _mm256_fmadd_pd(va, _mm256_loadu_pd(x + i),
                                                _mm256_loadu_pd(y + i)));
    }
    for (; i < n; ++i) {
        y[i] += alpha * x[i];
    }
}

CRATER_AVX2_TARGET
static void dscal_avx2(size_t n, double alpha, double *x) {
    size_t i = 0u;
    __m256d va = _mm256_set1_pd(alpha);
    for (; i + 8u <= n; i += 8u) {
        _mm256_storeu_pd(x + i, _mm256_mul_pd(va, _mm256_loadu_pd(x + i)));
        _mm256_storeu_pd(x + i + 4u,
                         _mm256_mul_pd(va, _mm256_loadu_pd(x + i + 4u)));
    }
    for (; i + 4u <= n; i += 4u) {
        _mm256_storeu_pd(x + i, _mm256_mul_pd(va, _mm256_loadu_pd(x + i)));
    }
    for (; i < n; ++i) {
        x[i] *= alpha;
    }
}

CRATER_AVX2_TARGET
static double dist_sq_avx2(size_t n, const double *x, const double *y) {
    size_t i = 0u;
    __m256d s0 = _mm256_setzero_pd();
    __m256d s1 = _mm256_setzero_pd();
    for (; i + 8u <= n; i += 8u) {
        __m256d d0 = _mm256_sub_pd(_mm256_loadu_pd(x + i), _mm256_loadu_pd(y + i));
        __m256d d1 = _mm256_sub_pd(_mm256_loadu_pd(x + i + 4u),
                                   _mm256_loadu_pd(y + i + 4u));
        s0 = _mm256_fmadd_pd(d0, d0, s0);
        s1 = _mm256_fmadd_pd(d1, d1, s1);
    }
    s0 = _mm256_add_pd(s0, s1);
    for (; i + 4u <= n; i += 4u) {
        __m256d d0 = _mm256_sub_pd(_mm256_loadu_pd(x + i), _mm256_loadu_pd(y + i));
        s0 = _mm256_fmadd_pd(d0, d0, s0);
    }
    double sum = hsum256_pd(s0);
    for (; i < n; ++i) {
        double d = x[i] - y[i];
        sum += d * d;
    }
    return sum;
}

CRATER_AVX2_TARGET
static double dist_l1_avx2(size_t n, const double *x, const double *y) {
    size_t i = 0u;
    __m256d sign_mask = _mm256_set1_pd(-0.0);
    __m256d s0 = _mm256_setzero_pd();
    __m256d s1 = _mm256_setzero_pd();
    for (; i + 8u <= n; i += 8u) {
        __m256d d0 = _mm256_andnot_pd(
            sign_mask,
            _mm256_sub_pd(_mm256_loadu_pd(x + i), _mm256_loadu_pd(y + i)));
        __m256d d1 = _mm256_andnot_pd(
            sign_mask, _mm256_sub_pd(_mm256_loadu_pd(x + i + 4u),
                                     _mm256_loadu_pd(y + i + 4u)));
        s0 = _mm256_add_pd(s0, d0);
        s1 = _mm256_add_pd(s1, d1);
    }
    s0 = _mm256_add_pd(s0, s1);
    for (; i + 4u <= n; i += 4u) {
        __m256d d0 = _mm256_andnot_pd(
            sign_mask,
            _mm256_sub_pd(_mm256_loadu_pd(x + i), _mm256_loadu_pd(y + i)));
        s0 = _mm256_add_pd(s0, d0);
    }
    double sum = hsum256_pd(s0);
    for (; i < n; ++i) {
        sum += fabs(x[i] - y[i]);
    }
    return sum;
}
#endif

double crater_ddot(size_t n, const double *x, const double *y) {
#if defined(CRATER_HAVE_OPENBLAS)
    if (n >= 256u) {
        return cblas_ddot((int)n, x, 1, y, 1);
    }
#endif
#if CRATER_CAN_AVX2_FMA
    if (blas_has_avx2_fma()) {
        return ddot_avx2(n, x, y);
    }
#elif CRATER_USE_NEON
    size_t i = 0u;
    float64x2_t s0 = vdupq_n_f64(0.0), s1 = vdupq_n_f64(0.0);
    for (; i + 4u <= n; i += 4u) {
        s0 = vfmaq_f64(s0, vld1q_f64(x + i), vld1q_f64(y + i));
        s1 = vfmaq_f64(s1, vld1q_f64(x + i + 2u), vld1q_f64(y + i + 2u));
    }
    s0 = vaddq_f64(s0, s1);
    double sum = vgetq_lane_f64(s0, 0) + vgetq_lane_f64(s0, 1);
    for (; i < n; ++i) {
        sum += x[i] * y[i];
    }
    return sum;
#endif
#if !CRATER_USE_NEON
    double s0 = 0.0, s1 = 0.0, s2 = 0.0, s3 = 0.0;
    size_t i = 0u;
    for (; i + 4u <= n; i += 4u) {
        s0 += x[i] * y[i];
        s1 += x[i + 1u] * y[i + 1u];
        s2 += x[i + 2u] * y[i + 2u];
        s3 += x[i + 3u] * y[i + 3u];
    }
    double sum = (s0 + s1) + (s2 + s3);
    for (; i < n; ++i) {
        sum += x[i] * y[i];
    }
    return sum;
#endif
}

double crater_dnrm2_sq(size_t n, const double *x) {
    return crater_ddot(n, x, x);
}

void crater_daxpy(size_t n, double alpha, const double *x, double *y) {
    if (alpha == 0.0 || n == 0u) {
        return;
    }
#if defined(CRATER_HAVE_OPENBLAS)
    if (n >= 512u) {
        cblas_daxpy((int)n, alpha, x, 1, y, 1);
        return;
    }
#endif
#if CRATER_CAN_AVX2_FMA
    if (blas_has_avx2_fma()) {
        daxpy_avx2(n, alpha, x, y);
        return;
    }
#elif CRATER_USE_NEON
    size_t i = 0u;
    float64x2_t va = vdupq_n_f64(alpha);
    for (; i + 4u <= n; i += 4u) {
        vst1q_f64(y + i, vfmaq_f64(vld1q_f64(y + i), va, vld1q_f64(x + i)));
        vst1q_f64(y + i + 2u,
                  vfmaq_f64(vld1q_f64(y + i + 2u), va, vld1q_f64(x + i + 2u)));
    }
    for (; i < n; ++i) {
        y[i] += alpha * x[i];
    }
    return;
#endif
#if !CRATER_USE_NEON
    for (size_t i = 0u; i < n; ++i) {
        y[i] += alpha * x[i];
    }
#endif
}

void crater_dscal(size_t n, double alpha, double *x) {
    if (n == 0u || alpha == 1.0) {
        return;
    }
    if (alpha == 0.0) {
        memset(x, 0, n * sizeof(double));
        return;
    }
#if defined(CRATER_HAVE_OPENBLAS)
    if (n >= 512u) {
        cblas_dscal((int)n, alpha, x, 1);
        return;
    }
#endif
#if CRATER_CAN_AVX2_FMA
    if (blas_has_avx2_fma()) {
        dscal_avx2(n, alpha, x);
        return;
    }
#elif CRATER_USE_NEON
    size_t i = 0u;
    float64x2_t va = vdupq_n_f64(alpha);
    for (; i + 4u <= n; i += 4u) {
        vst1q_f64(x + i, vmulq_f64(va, vld1q_f64(x + i)));
        vst1q_f64(x + i + 2u, vmulq_f64(va, vld1q_f64(x + i + 2u)));
    }
    for (; i < n; ++i) {
        x[i] *= alpha;
    }
    return;
#endif
#if !CRATER_USE_NEON
    for (size_t i = 0u; i < n; ++i) {
        x[i] *= alpha;
    }
#endif
}

double crater_dist_sq(size_t n, const double *x, const double *y) {
#if CRATER_CAN_AVX2_FMA
    if (blas_has_avx2_fma()) {
        return dist_sq_avx2(n, x, y);
    }
#elif CRATER_USE_NEON
    size_t i = 0u;
    float64x2_t s0 = vdupq_n_f64(0.0);
    for (; i + 2u <= n; i += 2u) {
        float64x2_t d = vsubq_f64(vld1q_f64(x + i), vld1q_f64(y + i));
        s0 = vfmaq_f64(s0, d, d);
    }
    double sum = vgetq_lane_f64(s0, 0) + vgetq_lane_f64(s0, 1);
    for (; i < n; ++i) {
        double d = x[i] - y[i];
        sum += d * d;
    }
    return sum;
#endif
#if !CRATER_USE_NEON
    double sum = 0.0;
    for (size_t i = 0u; i < n; ++i) {
        double d = x[i] - y[i];
        sum += d * d;
    }
    return sum;
#endif
}

double crater_dist_l1(size_t n, const double *x, const double *y) {
#if CRATER_CAN_AVX2_FMA
    if (blas_has_avx2_fma()) {
        return dist_l1_avx2(n, x, y);
    }
#elif CRATER_USE_NEON
    size_t i = 0u;
    float64x2_t s0 = vdupq_n_f64(0.0);
    for (; i + 2u <= n; i += 2u) {
        float64x2_t d = vabdq_f64(vld1q_f64(x + i), vld1q_f64(y + i));
        s0 = vaddq_f64(s0, d);
    }
    double sum = vgetq_lane_f64(s0, 0) + vgetq_lane_f64(s0, 1);
    for (; i < n; ++i) {
        sum += fabs(x[i] - y[i]);
    }
    return sum;
#endif
#if !CRATER_USE_NEON
    double sum = 0.0;
    for (size_t i = 0u; i < n; ++i) {
        sum += fabs(x[i] - y[i]);
    }
    return sum;
#endif
}

#if !defined(CRATER_HAVE_OPENBLAS)
typedef struct GemvNoTransCtx {
    size_t n;
    size_t lda;
    double alpha;
    double beta;
    const double *A;
    const double *x;
    double *y;
} GemvNoTransCtx;

#if CRATER_CAN_AVX2_FMA
CRATER_AVX2_TARGET
static void gemv_notrans_avx2(size_t start, size_t end,
                              const GemvNoTransCtx *ctx) {
    const size_t n = ctx->n, lda = ctx->lda;
    const double alpha = ctx->alpha, beta = ctx->beta;
    const double *A = ctx->A, *x = ctx->x;
    double *y = ctx->y;
    size_t i = start;
    for (; i + 4u <= end; i += 4u) {
        const double *a0 = A + i * lda;
        const double *a1 = A + (i + 1u) * lda;
        const double *a2 = A + (i + 2u) * lda;
        const double *a3 = A + (i + 3u) * lda;
        __m256d s0 = _mm256_setzero_pd(), s1 = _mm256_setzero_pd();
        __m256d s2 = _mm256_setzero_pd(), s3 = _mm256_setzero_pd();
        size_t j = 0u;
        for (; j + 4u <= n; j += 4u) {
            __m256d xv = _mm256_loadu_pd(x + j);
            s0 = _mm256_fmadd_pd(_mm256_loadu_pd(a0 + j), xv, s0);
            s1 = _mm256_fmadd_pd(_mm256_loadu_pd(a1 + j), xv, s1);
            s2 = _mm256_fmadd_pd(_mm256_loadu_pd(a2 + j), xv, s2);
            s3 = _mm256_fmadd_pd(_mm256_loadu_pd(a3 + j), xv, s3);
        }
        double d0 = hsum256_pd(s0), d1 = hsum256_pd(s1);
        double d2 = hsum256_pd(s2), d3 = hsum256_pd(s3);
        for (; j < n; ++j) {
            double xv = x[j];
            d0 += a0[j] * xv;
            d1 += a1[j] * xv;
            d2 += a2[j] * xv;
            d3 += a3[j] * xv;
        }
        if (beta == 0.0) {
            y[i] = alpha * d0;
            y[i + 1u] = alpha * d1;
            y[i + 2u] = alpha * d2;
            y[i + 3u] = alpha * d3;
        } else {
            y[i] = alpha * d0 + beta * y[i];
            y[i + 1u] = alpha * d1 + beta * y[i + 1u];
            y[i + 2u] = alpha * d2 + beta * y[i + 2u];
            y[i + 3u] = alpha * d3 + beta * y[i + 3u];
        }
    }
    for (; i < end; ++i) {
        double d = ddot_avx2(n, A + i * lda, x);
        y[i] = (beta == 0.0) ? (alpha * d) : (alpha * d + beta * y[i]);
    }
}
#endif

static void gemv_notrans_worker(size_t start, size_t end, size_t worker_id,
                                void *ctx_ptr) {
    (void)worker_id;
    const GemvNoTransCtx *ctx = (const GemvNoTransCtx *)ctx_ptr;
#if CRATER_CAN_AVX2_FMA
    if (blas_has_avx2_fma()) {
        gemv_notrans_avx2(start, end, ctx);
        return;
    }
#endif
    const size_t n = ctx->n, lda = ctx->lda;
    const double alpha = ctx->alpha, beta = ctx->beta;
    const double *A = ctx->A, *x = ctx->x;
    double *y = ctx->y;
    for (size_t i = start; i < end; ++i) {
        double d = crater_ddot(n, A + i * lda, x);
        y[i] = (beta == 0.0) ? (alpha * d) : (alpha * d + beta * y[i]);
    }
}

typedef struct GemvTransCtx {
    size_t n;
    size_t lda;
    double alpha;
    const double *A;
    const double *x;
    double *t_y;
} GemvTransCtx;

static void gemv_trans_worker(size_t start, size_t end, size_t worker_id,
                              void *ctx_ptr) {
    const GemvTransCtx *ctx = (const GemvTransCtx *)ctx_ptr;
    const size_t n = ctx->n, lda = ctx->lda;
    const double alpha = ctx->alpha;
    const double *A = ctx->A, *x = ctx->x;
    double *my_y = ctx->t_y + worker_id * n;
    for (size_t i = start; i < end; ++i) {
        double ax = alpha * x[i];
        if (ax != 0.0) {
            crater_daxpy(n, ax, A + i * lda, my_y);
        }
    }
}
#endif

void crater_dgemv(bool trans_a, size_t m, size_t n, double alpha,
                  const double *A, size_t lda, const double *x, double beta,
                  double *y) {
    if (m == 0u || n == 0u) {
        return;
    }
#if defined(CRATER_HAVE_OPENBLAS)
    cblas_dgemv(CblasRowMajor, trans_a ? CblasTrans : CblasNoTrans, (int)m,
                (int)n, alpha, A, (int)lda, x, 1, beta, y, 1);
    return;
#else
    if (!trans_a) {
        GemvNoTransCtx ctx = {n, lda, alpha, beta, A, x, y};
        if (m * n >= 1048576u && m >= 256u) {
            crater_pool_parallel_for(crater_global_pool(), m, 128u,
                                     gemv_notrans_worker, &ctx);
        } else {
            gemv_notrans_worker(0u, m, 0u, &ctx);
        }
    } else {
        if (beta == 0.0) {
            memset(y, 0, n * sizeof(double));
        } else if (beta != 1.0) {
            crater_dscal(n, beta, y);
        }
        size_t nt = crater_get_num_threads();
        if (nt > 1u && m * n >= 1048576u && m >= 512u && n <= 4096u) {
            double *t_y = (double *)crater_aligned_calloc(CRATER_SIMD_ALIGN,
                                                          nt * n, sizeof(double));
            if (t_y) {
                GemvTransCtx ctx = {n, lda, alpha, A, x, t_y};
                crater_pool_parallel_for(crater_global_pool(), m, 128u,
                                         gemv_trans_worker, &ctx);
                for (size_t t = 0u; t < nt; ++t) {
                    crater_daxpy(n, 1.0, t_y + t * n, y);
                }
                crater_aligned_free(t_y);
                return;
            }
        }
        for (size_t i = 0u; i < m; ++i) {
            double ax = alpha * x[i];
            if (ax != 0.0) {
                crater_daxpy(n, ax, A + i * lda, y);
            }
        }
    }
#endif
}

/* =========================================================================
 * GotoBLAS / BLIS-style Cache-Blocked GEMM with Runtime AVX2/FMA + NEON
 * ========================================================================= */
#if !defined(CRATER_HAVE_OPENBLAS)

#define GEMM_MR 6u
#define GEMM_NR 8u
#define GEMM_MC 96u
#define GEMM_KC 256u
#define GEMM_NC 256u

static void pack_panel_a(bool trans_a, size_t mc, size_t kc, const double *A,
                         size_t lda, double *packed) {
    size_t i = 0u;
    for (; i + GEMM_MR <= mc; i += GEMM_MR) {
        for (size_t p = 0u; p < kc; ++p) {
            if (!trans_a) {
                packed[0] = A[(i + 0u) * lda + p];
                packed[1] = A[(i + 1u) * lda + p];
                packed[2] = A[(i + 2u) * lda + p];
                packed[3] = A[(i + 3u) * lda + p];
                packed[4] = A[(i + 4u) * lda + p];
                packed[5] = A[(i + 5u) * lda + p];
            } else {
                const double *row = A + p * lda + i;
                packed[0] = row[0];
                packed[1] = row[1];
                packed[2] = row[2];
                packed[3] = row[3];
                packed[4] = row[4];
                packed[5] = row[5];
            }
            packed += GEMM_MR;
        }
    }
    size_t rem = mc - i;
    if (rem > 0u) {
        for (size_t p = 0u; p < kc; ++p) {
            for (size_t r = 0u; r < rem; ++r) {
                packed[r] = trans_a ? A[p * lda + (i + r)] : A[(i + r) * lda + p];
            }
            for (size_t r = rem; r < GEMM_MR; ++r) {
                packed[r] = 0.0;
            }
            packed += GEMM_MR;
        }
    }
}

static void pack_panel_b(bool trans_b, size_t kc, size_t nc, const double *B,
                         size_t ldb, double *packed) {
    size_t j = 0u;
    for (; j + GEMM_NR <= nc; j += GEMM_NR) {
        for (size_t p = 0u; p < kc; ++p) {
            if (!trans_b) {
                memcpy(packed, B + p * ldb + j, GEMM_NR * sizeof(double));
            } else {
                for (size_t c = 0u; c < GEMM_NR; ++c) {
                    packed[c] = B[(j + c) * ldb + p];
                }
            }
            packed += GEMM_NR;
        }
    }
    size_t rem = nc - j;
    if (rem > 0u) {
        for (size_t p = 0u; p < kc; ++p) {
            for (size_t c = 0u; c < rem; ++c) {
                packed[c] = trans_b ? B[(j + c) * ldb + p] : B[p * ldb + (j + c)];
            }
            for (size_t c = rem; c < GEMM_NR; ++c) {
                packed[c] = 0.0;
            }
            packed += GEMM_NR;
        }
    }
}

#if CRATER_CAN_AVX2_FMA
CRATER_AVX2_TARGET
static void microkernel_6x8_avx2(size_t kc, double alpha,
                                 const double *CRATER_RESTRICT pa,
                                 const double *CRATER_RESTRICT pb,
                                 double *CRATER_RESTRICT C, size_t ldc,
                                 size_t mr_eff, size_t nr_eff) {
    __m256d c00 = _mm256_setzero_pd(), c01 = _mm256_setzero_pd();
    __m256d c10 = _mm256_setzero_pd(), c11 = _mm256_setzero_pd();
    __m256d c20 = _mm256_setzero_pd(), c21 = _mm256_setzero_pd();
    __m256d c30 = _mm256_setzero_pd(), c31 = _mm256_setzero_pd();
    __m256d c40 = _mm256_setzero_pd(), c41 = _mm256_setzero_pd();
    __m256d c50 = _mm256_setzero_pd(), c51 = _mm256_setzero_pd();

    for (size_t p = 0u; p < kc; ++p) {
        __m256d b0 = _mm256_loadu_pd(pb);
        __m256d b1 = _mm256_loadu_pd(pb + 4u);
        __m256d a0 = _mm256_broadcast_sd(pa + 0u);
        __m256d a1 = _mm256_broadcast_sd(pa + 1u);
        c00 = _mm256_fmadd_pd(a0, b0, c00);
        c01 = _mm256_fmadd_pd(a0, b1, c01);
        c10 = _mm256_fmadd_pd(a1, b0, c10);
        c11 = _mm256_fmadd_pd(a1, b1, c11);

        a0 = _mm256_broadcast_sd(pa + 2u);
        a1 = _mm256_broadcast_sd(pa + 3u);
        c20 = _mm256_fmadd_pd(a0, b0, c20);
        c21 = _mm256_fmadd_pd(a0, b1, c21);
        c30 = _mm256_fmadd_pd(a1, b0, c30);
        c31 = _mm256_fmadd_pd(a1, b1, c31);

        a0 = _mm256_broadcast_sd(pa + 4u);
        a1 = _mm256_broadcast_sd(pa + 5u);
        c40 = _mm256_fmadd_pd(a0, b0, c40);
        c41 = _mm256_fmadd_pd(a0, b1, c41);
        c50 = _mm256_fmadd_pd(a1, b0, c50);
        c51 = _mm256_fmadd_pd(a1, b1, c51);

        pa += GEMM_MR;
        pb += GEMM_NR;
    }

    __m256d va = _mm256_set1_pd(alpha);
    if (CRATER_LIKELY(mr_eff == GEMM_MR && nr_eff == GEMM_NR)) {
        _mm256_storeu_pd(C + 0u * ldc, _mm256_fmadd_pd(va, c00, _mm256_loadu_pd(C + 0u * ldc)));
        _mm256_storeu_pd(C + 0u * ldc + 4u, _mm256_fmadd_pd(va, c01, _mm256_loadu_pd(C + 0u * ldc + 4u)));
        _mm256_storeu_pd(C + 1u * ldc, _mm256_fmadd_pd(va, c10, _mm256_loadu_pd(C + 1u * ldc)));
        _mm256_storeu_pd(C + 1u * ldc + 4u, _mm256_fmadd_pd(va, c11, _mm256_loadu_pd(C + 1u * ldc + 4u)));
        _mm256_storeu_pd(C + 2u * ldc, _mm256_fmadd_pd(va, c20, _mm256_loadu_pd(C + 2u * ldc)));
        _mm256_storeu_pd(C + 2u * ldc + 4u, _mm256_fmadd_pd(va, c21, _mm256_loadu_pd(C + 2u * ldc + 4u)));
        _mm256_storeu_pd(C + 3u * ldc, _mm256_fmadd_pd(va, c30, _mm256_loadu_pd(C + 3u * ldc)));
        _mm256_storeu_pd(C + 3u * ldc + 4u, _mm256_fmadd_pd(va, c31, _mm256_loadu_pd(C + 3u * ldc + 4u)));
        _mm256_storeu_pd(C + 4u * ldc, _mm256_fmadd_pd(va, c40, _mm256_loadu_pd(C + 4u * ldc)));
        _mm256_storeu_pd(C + 4u * ldc + 4u, _mm256_fmadd_pd(va, c41, _mm256_loadu_pd(C + 4u * ldc + 4u)));
        _mm256_storeu_pd(C + 5u * ldc, _mm256_fmadd_pd(va, c50, _mm256_loadu_pd(C + 5u * ldc)));
        _mm256_storeu_pd(C + 5u * ldc + 4u, _mm256_fmadd_pd(va, c51, _mm256_loadu_pd(C + 5u * ldc + 4u)));
    } else {
        double tmp[GEMM_MR * GEMM_NR];
        _mm256_storeu_pd(tmp + 0u, _mm256_mul_pd(va, c00));
        _mm256_storeu_pd(tmp + 4u, _mm256_mul_pd(va, c01));
        _mm256_storeu_pd(tmp + 8u, _mm256_mul_pd(va, c10));
        _mm256_storeu_pd(tmp + 12u, _mm256_mul_pd(va, c11));
        _mm256_storeu_pd(tmp + 16u, _mm256_mul_pd(va, c20));
        _mm256_storeu_pd(tmp + 20u, _mm256_mul_pd(va, c21));
        _mm256_storeu_pd(tmp + 24u, _mm256_mul_pd(va, c30));
        _mm256_storeu_pd(tmp + 28u, _mm256_mul_pd(va, c31));
        _mm256_storeu_pd(tmp + 32u, _mm256_mul_pd(va, c40));
        _mm256_storeu_pd(tmp + 36u, _mm256_mul_pd(va, c41));
        _mm256_storeu_pd(tmp + 40u, _mm256_mul_pd(va, c50));
        _mm256_storeu_pd(tmp + 44u, _mm256_mul_pd(va, c51));
        for (size_t r = 0u; r < mr_eff; ++r) {
            for (size_t c = 0u; c < nr_eff; ++c) {
                C[r * ldc + c] += tmp[r * GEMM_NR + c];
            }
        }
    }
}
#endif

static void microkernel_6x8(size_t kc, double alpha,
                            const double *CRATER_RESTRICT pa,
                            const double *CRATER_RESTRICT pb,
                            double *CRATER_RESTRICT C, size_t ldc,
                            size_t mr_eff, size_t nr_eff) {
#if CRATER_CAN_AVX2_FMA
    if (blas_has_avx2_fma()) {
        microkernel_6x8_avx2(kc, alpha, pa, pb, C, ldc, mr_eff, nr_eff);
        return;
    }
#elif CRATER_USE_NEON
    float64x2_t acc[GEMM_MR][4];
    for (size_t r = 0u; r < GEMM_MR; ++r) {
        acc[r][0] = vdupq_n_f64(0.0);
        acc[r][1] = vdupq_n_f64(0.0);
        acc[r][2] = vdupq_n_f64(0.0);
        acc[r][3] = vdupq_n_f64(0.0);
    }
    for (size_t p = 0u; p < kc; ++p) {
        float64x2_t b0 = vld1q_f64(pb + 0u);
        float64x2_t b1 = vld1q_f64(pb + 2u);
        float64x2_t b2 = vld1q_f64(pb + 4u);
        float64x2_t b3 = vld1q_f64(pb + 6u);
        for (size_t r = 0u; r < mr_eff; ++r) {
            float64x2_t av = vdupq_n_f64(pa[r]);
            acc[r][0] = vfmaq_f64(acc[r][0], av, b0);
            acc[r][1] = vfmaq_f64(acc[r][1], av, b1);
            acc[r][2] = vfmaq_f64(acc[r][2], av, b2);
            acc[r][3] = vfmaq_f64(acc[r][3], av, b3);
        }
        pa += GEMM_MR;
        pb += GEMM_NR;
    }
    float64x2_t va = vdupq_n_f64(alpha);
    for (size_t r = 0u; r < mr_eff; ++r) {
        double tmp[8];
        vst1q_f64(tmp + 0u, vmulq_f64(va, acc[r][0]));
        vst1q_f64(tmp + 2u, vmulq_f64(va, acc[r][1]));
        vst1q_f64(tmp + 4u, vmulq_f64(va, acc[r][2]));
        vst1q_f64(tmp + 6u, vmulq_f64(va, acc[r][3]));
        for (size_t c = 0u; c < nr_eff; ++c) {
            C[r * ldc + c] += tmp[c];
        }
    }
    return;
#endif
#if !CRATER_USE_NEON
    double acc[GEMM_MR][GEMM_NR];
    memset(acc, 0, sizeof(acc));
    for (size_t p = 0u; p < kc; ++p) {
        for (size_t r = 0u; r < mr_eff; ++r) {
            double av = pa[r];
            for (size_t c = 0u; c < nr_eff; ++c) {
                acc[r][c] += av * pb[c];
            }
        }
        pa += GEMM_MR;
        pb += GEMM_NR;
    }
    for (size_t r = 0u; r < mr_eff; ++r) {
        for (size_t c = 0u; c < nr_eff; ++c) {
            C[r * ldc + c] += alpha * acc[r][c];
        }
    }
#endif
}

typedef struct GemmParallelCtx {
    bool trans_a;
    bool trans_b;
    size_t m;
    size_t n;
    size_t k;
    double alpha;
    double beta;
    const double *A;
    size_t lda;
    const double *B;
    size_t ldb;
    double *C;
    size_t ldc;
} GemmParallelCtx;

static void gemm_row_range(size_t row_start, size_t row_end, size_t worker_id,
                           void *ctx_ptr) {
    (void)worker_id;
    const GemmParallelCtx *ctx = (const GemmParallelCtx *)ctx_ptr;
    const size_t n = ctx->n, k = ctx->k;
    const double alpha = ctx->alpha, beta = ctx->beta;
    const double *A = ctx->A, *B = ctx->B;
    double *C = ctx->C;
    const size_t lda = ctx->lda, ldb = ctx->ldb, ldc = ctx->ldc;
    const bool trans_a = ctx->trans_a, trans_b = ctx->trans_b;

    if (beta == 0.0) {
        for (size_t i = row_start; i < row_end; ++i) {
            memset(C + i * ldc, 0, n * sizeof(double));
        }
    } else if (beta != 1.0) {
        for (size_t i = row_start; i < row_end; ++i) {
            crater_dscal(n, beta, C + i * ldc);
        }
    }

    if (alpha == 0.0 || k == 0u) {
        return;
    }

    size_t pa_elems = ((GEMM_MC + GEMM_MR - 1u) / GEMM_MR) * GEMM_MR * GEMM_KC;
    size_t pb_elems = ((GEMM_NC + GEMM_NR - 1u) / GEMM_NR) * GEMM_NR * GEMM_KC;
    double *packed_a =
        (double *)crater_aligned_alloc(CRATER_SIMD_ALIGN, pa_elems * sizeof(double));
    double *packed_b =
        (double *)crater_aligned_alloc(CRATER_SIMD_ALIGN, pb_elems * sizeof(double));
    if (!packed_a || !packed_b) {
        crater_aligned_free(packed_a);
        crater_aligned_free(packed_b);
        return;
    }

    for (size_t jc = 0u; jc < n; jc += GEMM_NC) {
        size_t nc = (jc + GEMM_NC <= n) ? GEMM_NC : (n - jc);
        for (size_t pc = 0u; pc < k; pc += GEMM_KC) {
            size_t kc = (pc + GEMM_KC <= k) ? GEMM_KC : (k - pc);
            const double *B_sub = trans_b ? (B + jc * ldb + pc) : (B + pc * ldb + jc);
            pack_panel_b(trans_b, kc, nc, B_sub, ldb, packed_b);

            for (size_t ic = row_start; ic < row_end; ic += GEMM_MC) {
                size_t mc = (ic + GEMM_MC <= row_end) ? GEMM_MC : (row_end - ic);
                const double *A_sub =
                    trans_a ? (A + pc * lda + ic) : (A + ic * lda + pc);
                pack_panel_a(trans_a, mc, kc, A_sub, lda, packed_a);

                size_t n_jb = (nc + GEMM_NR - 1u) / GEMM_NR;
                size_t n_ib = (mc + GEMM_MR - 1u) / GEMM_MR;
                for (size_t jb = 0u; jb < n_jb; ++jb) {
                    size_t j_off = jb * GEMM_NR;
                    size_t nr_eff = (j_off + GEMM_NR <= nc) ? GEMM_NR : (nc - j_off);
                    const double *pb_cur = packed_b + jb * kc * GEMM_NR;
                    for (size_t ib = 0u; ib < n_ib; ++ib) {
                        size_t i_off = ib * GEMM_MR;
                        size_t mr_eff =
                            (i_off + GEMM_MR <= mc) ? GEMM_MR : (mc - i_off);
                        const double *pa_cur = packed_a + ib * kc * GEMM_MR;
                        microkernel_6x8(kc, alpha, pa_cur, pb_cur,
                                        C + (ic + i_off) * ldc + (jc + j_off),
                                        ldc, mr_eff, nr_eff);
                    }
                }
            }
        }
    }

    crater_aligned_free(packed_a);
    crater_aligned_free(packed_b);
}
#endif

void crater_dgemm(bool trans_a, bool trans_b, size_t m, size_t n, size_t k,
                  double alpha, const double *A, size_t lda, const double *B,
                  size_t ldb, double beta, double *C, size_t ldc) {
    if (m == 0u || n == 0u) {
        return;
    }
#if defined(CRATER_HAVE_OPENBLAS)
    cblas_dgemm(CblasRowMajor, trans_a ? CblasTrans : CblasNoTrans,
                trans_b ? CblasTrans : CblasNoTrans, (int)m, (int)n, (int)k,
                alpha, A, (int)lda, B, (int)ldb, beta, C, (int)ldc);
    return;
#else
    GemmParallelCtx ctx = {trans_a, trans_b, m, n, k, alpha, beta,
                           A,       lda,     B, ldb, C,     ldc};
    double flops = (double)m * (double)n * (double)k;
    if (flops >= 250000.0 && m >= 24u) {
        size_t grain = (m >= 192u) ? 24u : 6u;
        crater_pool_parallel_for(crater_global_pool(), m, grain, gemm_row_range,
                                 &ctx);
    } else {
        gemm_row_range(0u, m, 0u, &ctx);
    }
#endif
}

#if !defined(CRATER_HAVE_OPENBLAS)
typedef struct SyrkKParCtx {
    size_t n;
    size_t lda;
    double alpha;
    const double *A;
    double *t_C;
} SyrkKParCtx;

static void syrk_trans_k_worker(size_t k_start, size_t k_end, size_t worker_id,
                                void *ctx_ptr) {
    const SyrkKParCtx *ctx = (const SyrkKParCtx *)ctx_ptr;
    size_t n = ctx->n, lda = ctx->lda;
    size_t k_len = k_end - k_start;
    const double *A_sub = ctx->A + k_start * lda;
    double *C_loc = ctx->t_C + worker_id * n * n;
    const size_t B = 64u;
    if (n <= B) {
        GemmParallelCtx gctx = {true,  false, n,     n,     k_len, ctx->alpha,
                                1.0,   A_sub, lda,   A_sub, lda,   C_loc, n};
        gemm_row_range(0u, n, worker_id, &gctx);
        return;
    }
    for (size_t i = 0u; i < n; i += B) {
        size_t mb = (i + B <= n) ? B : (n - i);
        for (size_t j = i; j < n; j += B) {
            size_t nb = (j + B <= n) ? B : (n - j);
            GemmParallelCtx gctx = {true,
                                    false,
                                    mb,
                                    nb,
                                    k_len,
                                    ctx->alpha,
                                    1.0,
                                    A_sub + i,
                                    lda,
                                    A_sub + j,
                                    lda,
                                    C_loc + i * n + j,
                                    n};
            gemm_row_range(0u, mb, worker_id, &gctx);
        }
    }
}
#endif

void crater_dsyrk(bool trans, size_t n, size_t k, double alpha,
                  const double *A, size_t lda, double beta, double *C,
                  size_t ldc) {
    if (n == 0u) {
        return;
    }
#if defined(CRATER_HAVE_OPENBLAS)
    cblas_dsyrk(CblasRowMajor, CblasUpper, trans ? CblasTrans : CblasNoTrans,
                (int)n, (int)k, alpha, A, (int)lda, beta, C, (int)ldc);
    for (size_t i = 0u; i < n; ++i) {
        for (size_t j = 0u; j < i; ++j) {
            C[i * ldc + j] = C[j * ldc + i];
        }
    }
    return;
#else
    size_t nt = crater_get_num_threads();
    if (trans && nt > 1u && k >= 512u && n <= 256u && k >= n * 4u) {
        double *t_C = (double *)crater_aligned_calloc(
            CRATER_SIMD_ALIGN, nt * n * n, sizeof(double));
        if (t_C) {
            if (beta == 0.0) {
                for (size_t i = 0u; i < n; ++i) {
                    memset(C + i * ldc, 0, n * sizeof(double));
                }
            } else if (beta != 1.0) {
                for (size_t i = 0u; i < n; ++i) {
                    crater_dscal(n, beta, C + i * ldc);
                }
            }
            SyrkKParCtx ctx = {n, lda, alpha, A, t_C};
            crater_pool_parallel_for(crater_global_pool(), k, 256u,
                                     syrk_trans_k_worker, &ctx);
            for (size_t t = 0u; t < nt; ++t) {
                const double *Cl = t_C + t * n * n;
                for (size_t i = 0u; i < n; ++i) {
                    crater_daxpy(n - i, 1.0, Cl + i * n + i, C + i * ldc + i);
                }
            }
            for (size_t i = 0u; i < n; ++i) {
                for (size_t j = 0u; j < i; ++j) {
                    C[i * ldc + j] = C[j * ldc + i];
                }
            }
            crater_aligned_free(t_C);
            return;
        }
    }

    const size_t B = 64u;
    if (n <= B) {
        crater_dgemm(trans, !trans, n, n, k, alpha, A, lda, A, lda, beta, C, ldc);
        return;
    }
    for (size_t i = 0u; i < n; i += B) {
        size_t mb = (i + B <= n) ? B : (n - i);
        const double *Ai = trans ? (A + i) : (A + i * lda);
        for (size_t j = i; j < n; j += B) {
            size_t nb = (j + B <= n) ? B : (n - j);
            const double *Aj = trans ? (A + j) : (A + j * lda);
            crater_dgemm(trans, !trans, mb, nb, k, alpha, Ai, lda, Aj, lda,
                         beta, C + i * ldc + j, ldc);
        }
    }
    for (size_t i = 0u; i < n; ++i) {
        for (size_t j = 0u; j < i; ++j) {
            C[i * ldc + j] = C[j * ldc + i];
        }
    }
#endif
}

typedef struct PairwiseAddCtx {
    size_t n_b;
    size_t ldd;
    const double *a_norms;
    const double *b_norms;
    double *D;
} PairwiseAddCtx;

#if CRATER_CAN_AVX2_FMA
CRATER_AVX2_TARGET
static void pairwise_add_avx2(size_t start, size_t end,
                              const PairwiseAddCtx *ctx) {
    const size_t n_b = ctx->n_b, ldd = ctx->ldd;
    const double *a_norms = ctx->a_norms, *b_norms = ctx->b_norms;
    double *D = ctx->D;
    __m256d zero = _mm256_setzero_pd();
    for (size_t i = start; i < end; ++i) {
        double an = a_norms[i];
        double *row = D + i * ldd;
        size_t j = 0u;
        __m256d van = _mm256_set1_pd(an);
        for (; j + 4u <= n_b; j += 4u) {
            __m256d v = _mm256_add_pd(
                _mm256_loadu_pd(row + j),
                _mm256_add_pd(van, _mm256_loadu_pd(b_norms + j)));
            _mm256_storeu_pd(row + j, _mm256_max_pd(v, zero));
        }
        for (; j < n_b; ++j) {
            double v = row[j] + an + b_norms[j];
            row[j] = v > 0.0 ? v : 0.0;
        }
    }
}
#endif

static void pairwise_add_norms_worker(size_t start, size_t end,
                                      size_t worker_id, void *ctx_ptr) {
    (void)worker_id;
    const PairwiseAddCtx *ctx = (const PairwiseAddCtx *)ctx_ptr;
#if CRATER_CAN_AVX2_FMA
    if (blas_has_avx2_fma()) {
        pairwise_add_avx2(start, end, ctx);
        return;
    }
#endif
    const size_t n_b = ctx->n_b, ldd = ctx->ldd;
    const double *a_norms = ctx->a_norms, *b_norms = ctx->b_norms;
    double *D = ctx->D;
    for (size_t i = start; i < end; ++i) {
        double an = a_norms[i];
        double *row = D + i * ldd;
        for (size_t j = 0u; j < n_b; ++j) {
            double v = row[j] + an + b_norms[j];
            row[j] = v > 0.0 ? v : 0.0;
        }
    }
}

void crater_pairwise_sq_dists(const double *A, size_t n_a, size_t lda,
                              const double *B, size_t n_b, size_t ldb,
                              size_t d, double *D, size_t ldd) {
    if (n_a == 0u || n_b == 0u) {
        return;
    }
    if (n_a <= 4u || n_b <= 4u) {
        for (size_t i = 0u; i < n_a; ++i) {
            for (size_t j = 0u; j < n_b; ++j) {
                D[i * ldd + j] = crater_dist_sq(d, A + i * lda, B + j * ldb);
            }
        }
        return;
    }
    double *a_norms =
        (double *)crater_aligned_alloc(CRATER_SIMD_ALIGN, n_a * sizeof(double));
    double *b_norms =
        (double *)crater_aligned_alloc(CRATER_SIMD_ALIGN, n_b * sizeof(double));
    if (!a_norms || !b_norms) {
        crater_aligned_free(a_norms);
        crater_aligned_free(b_norms);
        for (size_t i = 0u; i < n_a; ++i) {
            for (size_t j = 0u; j < n_b; ++j) {
                D[i * ldd + j] = crater_dist_sq(d, A + i * lda, B + j * ldb);
            }
        }
        return;
    }
    for (size_t i = 0u; i < n_a; ++i) {
        a_norms[i] = crater_dnrm2_sq(d, A + i * lda);
    }
    for (size_t j = 0u; j < n_b; ++j) {
        b_norms[j] = crater_dnrm2_sq(d, B + j * ldb);
    }
    crater_dgemm(false, true, n_a, n_b, d, -2.0, A, lda, B, ldb, 0.0, D, ldd);
    PairwiseAddCtx ctx = {n_b, ldd, a_norms, b_norms, D};
    if (n_a * n_b >= 65536u && n_a >= 32u) {
        crater_pool_parallel_for(crater_global_pool(), n_a, 16u,
                                 pairwise_add_norms_worker, &ctx);
    } else {
        pairwise_add_norms_worker(0u, n_a, 0u, &ctx);
    }
    crater_aligned_free(a_norms);
    crater_aligned_free(b_norms);
}
