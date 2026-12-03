#include "crater/preprocess.h"
#include "crater/math.h"
#include "crater/thread_pool.h"

#include <float.h>
#include <math.h>
#include <stdatomic.h>
#include <stdlib.h>
#include <string.h>

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
#include <immintrin.h>
#define CRATER_PP_CAN_AVX2 1
#define CRATER_PP_AVX2_TARGET __attribute__((target("avx2,fma")))
static inline bool pp_has_avx2_fma(void) {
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

CRATER_PP_AVX2_TARGET
static void pp_add_row_avx2(double *acc, const double *row, size_t d) {
    size_t j = 0u;
    for (; j + 4u <= d; j += 4u) {
        __m256d m = _mm256_loadu_pd(acc + j);
        m = _mm256_add_pd(m, _mm256_loadu_pd(row + j));
        _mm256_storeu_pd(acc + j, m);
    }
    for (; j < d; ++j) {
        acc[j] += row[j];
    }
}

CRATER_PP_AVX2_TARGET
static void pp_var_row_avx2(double *acc, const double *row, const double *mean,
                            size_t d) {
    size_t j = 0u;
    for (; j + 4u <= d; j += 4u) {
        __m256d diff =
            _mm256_sub_pd(_mm256_loadu_pd(row + j), _mm256_loadu_pd(mean + j));
        __m256d v = _mm256_loadu_pd(acc + j);
        v = _mm256_fmadd_pd(diff, diff, v);
        _mm256_storeu_pd(acc + j, v);
    }
    for (; j < d; ++j) {
        double diff = row[j] - mean[j];
        acc[j] += diff * diff;
    }
}

CRATER_PP_AVX2_TARGET
static void pp_affine_rows_avx2(size_t start, size_t end,
                                const CraterMatrixView *X, CraterMatrix *X_out,
                                const double *shift, const double *mul,
                                bool subtract_shift) {
    const size_t d = X->n_cols;
    for (size_t i = start; i < end; ++i) {
        const double *src = X->data + i * X->stride;
        double *dst = X_out->data + i * X_out->stride;
        size_t j = 0u;
        if (subtract_shift) {
            for (; j + 4u <= d; j += 4u) {
                __m256d v = _mm256_sub_pd(_mm256_loadu_pd(src + j),
                                          _mm256_loadu_pd(shift + j));
                v = _mm256_mul_pd(v, _mm256_loadu_pd(mul + j));
                _mm256_storeu_pd(dst + j, v);
            }
            for (; j < d; ++j) {
                dst[j] = (src[j] - shift[j]) * mul[j];
            }
        } else {
            for (; j + 4u <= d; j += 4u) {
                __m256d v = _mm256_fmadd_pd(_mm256_loadu_pd(src + j),
                                            _mm256_loadu_pd(mul + j),
                                            _mm256_loadu_pd(shift + j));
                _mm256_storeu_pd(dst + j, v);
            }
            for (; j < d; ++j) {
                dst[j] = src[j] * mul[j] + shift[j];
            }
        }
    }
}
#else
#define CRATER_PP_CAN_AVX2 0
#endif

static int cmp_f64(const void *a, const void *b) {
    double da = *(const double *)a;
    double db = *(const double *)b;
    return (da > db) - (da < db);
}

static int cmp_i64(const void *a, const void *b) {
    int64_t ia = *(const int64_t *)a;
    int64_t ib = *(const int64_t *)b;
    return (ia > ib) - (ia < ib);
}

static double sorted_percentile(const double *sorted, size_t n, double q_pct) {
    if (n == 0u) {
        return 0.0;
    }
    if (n == 1u) {
        return sorted[0];
    }
    double pos = (q_pct / 100.0) * (double)(n - 1u);
    size_t lo = (size_t)floor(pos);
    size_t hi = (size_t)ceil(pos);
    if (hi >= n) {
        hi = n - 1u;
    }
    double frac = pos - (double)lo;
    return sorted[lo] * (1.0 - frac) + sorted[hi] * frac;
}

static ptrdiff_t bsearch_i64(const int64_t *arr, size_t n, int64_t key) {
    size_t lo = 0u, hi = n;
    while (lo < hi) {
        size_t mid = lo + (hi - lo) / 2u;
        if (arr[mid] < key) {
            lo = mid + 1u;
        } else if (arr[mid] > key) {
            hi = mid;
        } else {
            return (ptrdiff_t)mid;
        }
    }
    return -1;
}

/* =========================================================================
 * StandardScaler
 * ========================================================================= */
void crater_standard_scaler_init(CraterStandardScaler *s, bool with_mean,
                                 bool with_std) {
    memset(s, 0, sizeof(*s));
    s->with_mean = with_mean;
    s->with_std = with_std;
}

void crater_standard_scaler_destroy(CraterStandardScaler *s) {
    if (!s) {
        return;
    }
    crater_aligned_free(s->mean);
    crater_aligned_free(s->scale);
    crater_aligned_free(s->var);
    memset(s, 0, sizeof(*s));
}

typedef struct StdFitCtx {
    const CraterMatrixView *X;
    const double *mean;
    double *t_acc; /* n_threads x d */
} StdFitCtx;

static void std_mean_worker(size_t start, size_t end, size_t worker_id,
                            void *ctx_ptr) {
    const StdFitCtx *ctx = (const StdFitCtx *)ctx_ptr;
    size_t d = ctx->X->n_cols;
    double *acc = ctx->t_acc + worker_id * d;
#if CRATER_PP_CAN_AVX2
    if (pp_has_avx2_fma()) {
        for (size_t i = start; i < end; ++i) {
            pp_add_row_avx2(acc, ctx->X->data + i * ctx->X->stride, d);
        }
        return;
    }
#endif
    for (size_t i = start; i < end; ++i) {
        const double *row = ctx->X->data + i * ctx->X->stride;
        for (size_t j = 0u; j < d; ++j) {
            acc[j] += row[j];
        }
    }
}

static void std_var_worker(size_t start, size_t end, size_t worker_id,
                           void *ctx_ptr) {
    const StdFitCtx *ctx = (const StdFitCtx *)ctx_ptr;
    size_t d = ctx->X->n_cols;
    const double *mean = ctx->mean;
    double *acc = ctx->t_acc + worker_id * d;
#if CRATER_PP_CAN_AVX2
    if (pp_has_avx2_fma()) {
        for (size_t i = start; i < end; ++i) {
            pp_var_row_avx2(acc, ctx->X->data + i * ctx->X->stride, mean, d);
        }
        return;
    }
#endif
    for (size_t i = start; i < end; ++i) {
        const double *row = ctx->X->data + i * ctx->X->stride;
        for (size_t j = 0u; j < d; ++j) {
            double diff = row[j] - mean[j];
            acc[j] += diff * diff;
        }
    }
}

CraterStatus crater_standard_scaler_fit(CraterStandardScaler *s,
                                        const CraterMatrixView *X) {
    if (!s || !X || !X->data || X->n_rows == 0u || X->n_cols == 0u) {
        return crater_set_last_error(
            CRATER_ERR_INVALID_ARG,
            "crater_standard_scaler_fit: invalid scaler or empty matrix");
    }
    bool wm = s->with_mean, ws = s->with_std;
    crater_standard_scaler_destroy(s);
    s->with_mean = wm;
    s->with_std = ws;
    s->n_features = X->n_cols;
    size_t n = X->n_rows, d = X->n_cols;

    s->mean = (double *)crater_aligned_calloc(CRATER_SIMD_ALIGN, d, sizeof(double));
    s->var = (double *)crater_aligned_calloc(CRATER_SIMD_ALIGN, d, sizeof(double));
    s->scale = (double *)crater_aligned_calloc(CRATER_SIMD_ALIGN, d, sizeof(double));
    if (!s->mean || !s->var || !s->scale) {
        crater_standard_scaler_destroy(s);
        return CRATER_ERR_OOM;
    }

    size_t nt = crater_get_num_threads();
    double inv_n = 1.0 / (double)n;
    if (nt > 1u && n * d >= 65536u && n >= 256u && d <= 4096u) {
        double *t_acc = (double *)crater_aligned_calloc(CRATER_SIMD_ALIGN,
                                                        nt * d, sizeof(double));
        if (t_acc) {
            StdFitCtx ctx = {X, s->mean, t_acc};
            crater_pool_parallel_for(crater_global_pool(), n, 128u,
                                     std_mean_worker, &ctx);
            for (size_t t = 0u; t < nt; ++t) {
                crater_daxpy(d, 1.0, t_acc + t * d, s->mean);
            }
            crater_dscal(d, inv_n, s->mean);

            memset(t_acc, 0, nt * d * sizeof(double));
            crater_pool_parallel_for(crater_global_pool(), n, 128u,
                                     std_var_worker, &ctx);
            for (size_t t = 0u; t < nt; ++t) {
                crater_daxpy(d, 1.0, t_acc + t * d, s->var);
            }
            crater_aligned_free(t_acc);
            for (size_t j = 0u; j < d; ++j) {
                s->var[j] *= inv_n;
                double st = sqrt(s->var[j]);
                s->scale[j] = (st <= 10.0 * DBL_EPSILON) ? 1.0 : st;
            }
            s->fitted = true;
            return CRATER_OK;
        }
    }

    /* Serial two-pass numerically stable mean & population variance */
#if CRATER_PP_CAN_AVX2
    bool use_avx2 = pp_has_avx2_fma();
#endif
    for (size_t i = 0u; i < n; ++i) {
        const double *row = X->data + i * X->stride;
#if CRATER_PP_CAN_AVX2
        if (use_avx2) {
            pp_add_row_avx2(s->mean, row, d);
            continue;
        }
#endif
        for (size_t j = 0u; j < d; ++j) {
            s->mean[j] += row[j];
        }
    }
    for (size_t j = 0u; j < d; ++j) {
        s->mean[j] *= inv_n;
    }

    for (size_t i = 0u; i < n; ++i) {
        const double *row = X->data + i * X->stride;
#if CRATER_PP_CAN_AVX2
        if (use_avx2) {
            pp_var_row_avx2(s->var, row, s->mean, d);
            continue;
        }
#endif
        for (size_t j = 0u; j < d; ++j) {
            double diff = row[j] - s->mean[j];
            s->var[j] += diff * diff;
        }
    }
    for (size_t j = 0u; j < d; ++j) {
        s->var[j] *= inv_n;
        double st = sqrt(s->var[j]);
        s->scale[j] = (st <= 10.0 * DBL_EPSILON) ? 1.0 : st;
    }
    s->fitted = true;
    return CRATER_OK;
}

CraterStatus crater_standard_scaler_fit_columnar(CraterStandardScaler *s,
                                                 const CraterColumnarView *X) {
    if (!s || !X || !X->cols || X->n_rows == 0u || X->n_cols == 0u) {
        return crater_set_last_error(
            CRATER_ERR_INVALID_ARG,
            "crater_standard_scaler_fit_columnar: invalid arg");
    }
    bool wm = s->with_mean, ws = s->with_std;
    crater_standard_scaler_destroy(s);
    s->with_mean = wm;
    s->with_std = ws;
    s->n_features = X->n_cols;
    size_t n = X->n_rows, d = X->n_cols;
    s->mean = (double *)crater_aligned_calloc(CRATER_SIMD_ALIGN, d, sizeof(double));
    s->var = (double *)crater_aligned_calloc(CRATER_SIMD_ALIGN, d, sizeof(double));
    s->scale = (double *)crater_aligned_calloc(CRATER_SIMD_ALIGN, d, sizeof(double));
    if (!s->mean || !s->var || !s->scale) {
        crater_standard_scaler_destroy(s);
        return CRATER_ERR_OOM;
    }
    for (size_t f = 0u; f < d; ++f) {
        const double *col = X->cols[f];
        const uint64_t *bm = X->validities ? X->validities[f] : NULL;
        double sum = 0.0;
        size_t cnt = 0u;
        for (size_t i = 0u; i < n; ++i) {
            if (bm && !crater_bitmap_is_valid(bm, i)) {
                continue;
            }
            double v = col[i];
            if (!isnan(v)) {
                sum += v;
                cnt++;
            }
        }
        if (cnt == 0u) {
            s->mean[f] = 0.0;
            s->var[f] = 0.0;
            s->scale[f] = 1.0;
            continue;
        }
        double mean = sum / (double)cnt;
        s->mean[f] = mean;
        double vsum = 0.0;
        for (size_t i = 0u; i < n; ++i) {
            if (bm && !crater_bitmap_is_valid(bm, i)) {
                continue;
            }
            double v = col[i];
            if (!isnan(v)) {
                double diff = v - mean;
                vsum += diff * diff;
            }
        }
        s->var[f] = vsum / (double)cnt;
        double st = sqrt(s->var[f]);
        s->scale[f] = (st <= 10.0 * DBL_EPSILON) ? 1.0 : st;
    }
    s->fitted = true;
    return CRATER_OK;
}

typedef struct AffineScaleCtx {
    const CraterMatrixView *X;
    CraterMatrix *X_out;
    const double *shift;
    const double *mul;
    bool subtract_shift;
} AffineScaleCtx;

static void affine_scale_worker(size_t start, size_t end, size_t worker_id,
                                void *ctx_ptr) {
    (void)worker_id;
    const AffineScaleCtx *ctx = (const AffineScaleCtx *)ctx_ptr;
#if CRATER_PP_CAN_AVX2
    if (pp_has_avx2_fma()) {
        pp_affine_rows_avx2(start, end, ctx->X, ctx->X_out, ctx->shift,
                            ctx->mul, ctx->subtract_shift);
        return;
    }
#endif
    const size_t d = ctx->X->n_cols;
    for (size_t i = start; i < end; ++i) {
        const double *src = ctx->X->data + i * ctx->X->stride;
        double *dst = ctx->X_out->data + i * ctx->X_out->stride;
        if (ctx->subtract_shift) {
            for (size_t j = 0u; j < d; ++j) {
                dst[j] = (src[j] - ctx->shift[j]) * ctx->mul[j];
            }
        } else {
            for (size_t j = 0u; j < d; ++j) {
                dst[j] = src[j] * ctx->mul[j] + ctx->shift[j];
            }
        }
    }
}

CraterStatus crater_standard_scaler_transform(const CraterStandardScaler *s,
                                              const CraterMatrixView *X,
                                              CraterMatrix *X_out) {
    if (!s || !X || !X_out) {
        return CRATER_ERR_INVALID_ARG;
    }
    if (!s->fitted) {
        return CRATER_ERR_NOT_FITTED;
    }
    if (X->n_cols != s->n_features) {
        return CRATER_ERR_SHAPE;
    }
    CraterStatus st = crater_matrix_init(X_out, X->n_rows, X->n_cols);
    if (st != CRATER_OK) {
        return st;
    }
    double *shift = (double *)crater_aligned_alloc(CRATER_SIMD_ALIGN,
                                                   s->n_features * sizeof(double));
    double *mul = (double *)crater_aligned_alloc(CRATER_SIMD_ALIGN,
                                                 s->n_features * sizeof(double));
    if (!shift || !mul) {
        crater_aligned_free(shift);
        crater_aligned_free(mul);
        crater_matrix_destroy(X_out);
        return CRATER_ERR_OOM;
    }
    for (size_t j = 0u; j < s->n_features; ++j) {
        shift[j] = s->with_mean ? s->mean[j] : 0.0;
        mul[j] = s->with_std ? (1.0 / s->scale[j]) : 1.0;
    }
    AffineScaleCtx ctx = {X, X_out, shift, mul, true};
    if (X->n_rows * X->n_cols >= 65536u && X->n_rows >= 64u) {
        crater_pool_parallel_for(crater_global_pool(), X->n_rows, 64u,
                                 affine_scale_worker, &ctx);
    } else {
        affine_scale_worker(0u, X->n_rows, 0u, &ctx);
    }
    crater_aligned_free(shift);
    crater_aligned_free(mul);
    return CRATER_OK;
}

CraterStatus crater_standard_scaler_fit_transform(CraterStandardScaler *s,
                                                  const CraterMatrixView *X,
                                                  CraterMatrix *X_out) {
    CraterStatus st = crater_standard_scaler_fit(s, X);
    if (st != CRATER_OK) {
        return st;
    }
    return crater_standard_scaler_transform(s, X, X_out);
}

CraterStatus crater_standard_scaler_inverse_transform(
    const CraterStandardScaler *s, const CraterMatrixView *X,
    CraterMatrix *X_out) {
    if (!s || !X || !X_out) {
        return CRATER_ERR_INVALID_ARG;
    }
    if (!s->fitted) {
        return CRATER_ERR_NOT_FITTED;
    }
    if (X->n_cols != s->n_features) {
        return CRATER_ERR_SHAPE;
    }
    CraterStatus st = crater_matrix_init(X_out, X->n_rows, X->n_cols);
    if (st != CRATER_OK) {
        return st;
    }
    double *shift = (double *)crater_aligned_alloc(CRATER_SIMD_ALIGN,
                                                   s->n_features * sizeof(double));
    double *mul = (double *)crater_aligned_alloc(CRATER_SIMD_ALIGN,
                                                 s->n_features * sizeof(double));
    if (!shift || !mul) {
        crater_aligned_free(shift);
        crater_aligned_free(mul);
        crater_matrix_destroy(X_out);
        return CRATER_ERR_OOM;
    }
    for (size_t j = 0u; j < s->n_features; ++j) {
        shift[j] = s->with_mean ? s->mean[j] : 0.0;
        mul[j] = s->with_std ? s->scale[j] : 1.0;
    }
    AffineScaleCtx ctx = {X, X_out, shift, mul, false};
    affine_scale_worker(0u, X->n_rows, 0u, &ctx);
    crater_aligned_free(shift);
    crater_aligned_free(mul);
    return CRATER_OK;
}

CraterStatus crater_standard_scaler_save(const CraterStandardScaler *s,
                                         CraterWriter *w) {
    if (!s || !w || !s->fitted) {
        return CRATER_ERR_INVALID_ARG;
    }
    crater_writer_begin_model(w, CRATER_MODEL_STANDARD_SCALER);
    crater_write_u8(w, s->with_mean ? 1u : 0u);
    crater_write_u8(w, s->with_std ? 1u : 0u);
    crater_write_f64_array(w, s->mean, s->n_features);
    crater_write_f64_array(w, s->scale, s->n_features);
    crater_write_f64_array(w, s->var, s->n_features);
    return crater_writer_finish_model(w);
}

CraterStatus crater_standard_scaler_load(CraterStandardScaler *s,
                                         CraterReader *r) {
    if (!s || !r) {
        return CRATER_ERR_INVALID_ARG;
    }
    CraterStatus st =
        crater_reader_verify_model(r, CRATER_MODEL_STANDARD_SCALER, NULL);
    if (st != CRATER_OK) {
        return st;
    }
    crater_standard_scaler_destroy(s);
    s->with_mean = crater_read_u8(r) != 0u;
    s->with_std = crater_read_u8(r) != 0u;
    size_t n1 = 0u, n2 = 0u, n3 = 0u;
    st = crater_read_f64_array_alloc(r, &s->mean, &n1);
    if (st == CRATER_OK) {
        st = crater_read_f64_array_alloc(r, &s->scale, &n2);
    }
    if (st == CRATER_OK) {
        st = crater_read_f64_array_alloc(r, &s->var, &n3);
    }
    if (st != CRATER_OK || n1 != n2 || n1 != n3) {
        crater_standard_scaler_destroy(s);
        return st != CRATER_OK ? st : CRATER_ERR_FORMAT;
    }
    s->n_features = n1;
    s->fitted = true;
    return CRATER_OK;
}

/* =========================================================================
 * MinMaxScaler
 * ========================================================================= */
void crater_minmax_scaler_init(CraterMinMaxScaler *s, double feature_min,
                               double feature_max) {
    memset(s, 0, sizeof(*s));
    s->feature_min = feature_min;
    s->feature_max = feature_max;
}

void crater_minmax_scaler_destroy(CraterMinMaxScaler *s) {
    if (!s) {
        return;
    }
    crater_aligned_free(s->data_min);
    crater_aligned_free(s->data_max);
    crater_aligned_free(s->scale);
    crater_aligned_free(s->min_offset);
    memset(s, 0, sizeof(*s));
}

CraterStatus crater_minmax_scaler_fit(CraterMinMaxScaler *s,
                                      const CraterMatrixView *X) {
    if (!s || !X || !X->data || X->n_rows == 0u || X->n_cols == 0u ||
        !(s->feature_max > s->feature_min)) {
        return CRATER_ERR_INVALID_ARG;
    }
    double fmin = s->feature_min, fmax = s->feature_max;
    crater_minmax_scaler_destroy(s);
    s->feature_min = fmin;
    s->feature_max = fmax;
    size_t d = X->n_cols;
    s->n_features = d;
    s->data_min = (double *)crater_aligned_alloc(CRATER_SIMD_ALIGN, d * sizeof(double));
    s->data_max = (double *)crater_aligned_alloc(CRATER_SIMD_ALIGN, d * sizeof(double));
    s->scale = (double *)crater_aligned_alloc(CRATER_SIMD_ALIGN, d * sizeof(double));
    s->min_offset = (double *)crater_aligned_alloc(CRATER_SIMD_ALIGN, d * sizeof(double));
    if (!s->data_min || !s->data_max || !s->scale || !s->min_offset) {
        crater_minmax_scaler_destroy(s);
        return CRATER_ERR_OOM;
    }
    memcpy(s->data_min, X->data, d * sizeof(double));
    memcpy(s->data_max, X->data, d * sizeof(double));
    for (size_t i = 1u; i < X->n_rows; ++i) {
        const double *row = X->data + i * X->stride;
        for (size_t j = 0u; j < d; ++j) {
            if (row[j] < s->data_min[j]) {
                s->data_min[j] = row[j];
            }
            if (row[j] > s->data_max[j]) {
                s->data_max[j] = row[j];
            }
        }
    }
    double frange = fmax - fmin;
    for (size_t j = 0u; j < d; ++j) {
        double drange = s->data_max[j] - s->data_min[j];
        if (drange <= 10.0 * DBL_EPSILON) {
            drange = 1.0;
        }
        s->scale[j] = frange / drange;
        s->min_offset[j] = fmin - s->data_min[j] * s->scale[j];
    }
    s->fitted = true;
    return CRATER_OK;
}

CraterStatus crater_minmax_scaler_fit_columnar(CraterMinMaxScaler *s,
                                               const CraterColumnarView *X) {
    if (!s || !X || !X->cols || X->n_rows == 0u || X->n_cols == 0u) {
        return crater_set_last_error(
            CRATER_ERR_INVALID_ARG,
            "crater_minmax_scaler_fit_columnar: invalid arg");
    }
    double fmin = s->feature_min, fmax = s->feature_max;
    crater_minmax_scaler_destroy(s);
    s->feature_min = fmin;
    s->feature_max = fmax;
    size_t n = X->n_rows, d = X->n_cols;
    s->n_features = d;
    s->data_min =
        (double *)crater_aligned_alloc(CRATER_SIMD_ALIGN, d * sizeof(double));
    s->data_max =
        (double *)crater_aligned_alloc(CRATER_SIMD_ALIGN, d * sizeof(double));
    s->scale =
        (double *)crater_aligned_alloc(CRATER_SIMD_ALIGN, d * sizeof(double));
    s->min_offset =
        (double *)crater_aligned_alloc(CRATER_SIMD_ALIGN, d * sizeof(double));
    if (!s->data_min || !s->data_max || !s->scale || !s->min_offset) {
        crater_minmax_scaler_destroy(s);
        return CRATER_ERR_OOM;
    }
    double frange = fmax - fmin;
    for (size_t f = 0u; f < d; ++f) {
        const double *col = X->cols[f];
        const uint64_t *bm = X->validities ? X->validities[f] : NULL;
        double mn = DBL_MAX, mx = -DBL_MAX;
        bool any = false;
        for (size_t i = 0u; i < n; ++i) {
            if (bm && !crater_bitmap_is_valid(bm, i)) {
                continue;
            }
            double v = col[i];
            if (!isnan(v)) {
                if (v < mn) {
                    mn = v;
                }
                if (v > mx) {
                    mx = v;
                }
                any = true;
            }
        }
        if (!any) {
            mn = 0.0;
            mx = 0.0;
        }
        s->data_min[f] = mn;
        s->data_max[f] = mx;
        double drange = mx - mn;
        if (drange <= 10.0 * DBL_EPSILON) {
            drange = 1.0;
        }
        s->scale[f] = frange / drange;
        s->min_offset[f] = fmin - mn * s->scale[f];
    }
    s->fitted = true;
    return CRATER_OK;
}

CraterStatus crater_minmax_scaler_transform(const CraterMinMaxScaler *s,
                                            const CraterMatrixView *X,
                                            CraterMatrix *X_out) {
    if (!s || !X || !X_out) {
        return CRATER_ERR_INVALID_ARG;
    }
    if (!s->fitted) {
        return CRATER_ERR_NOT_FITTED;
    }
    if (X->n_cols != s->n_features) {
        return CRATER_ERR_SHAPE;
    }
    CraterStatus st = crater_matrix_init(X_out, X->n_rows, X->n_cols);
    if (st != CRATER_OK) {
        return st;
    }
    AffineScaleCtx ctx = {X, X_out, s->min_offset, s->scale, false};
    if (X->n_rows * X->n_cols >= 65536u && X->n_rows >= 64u) {
        crater_pool_parallel_for(crater_global_pool(), X->n_rows, 64u,
                                 affine_scale_worker, &ctx);
    } else {
        affine_scale_worker(0u, X->n_rows, 0u, &ctx);
    }
    return CRATER_OK;
}

CraterStatus crater_minmax_scaler_inverse_transform(const CraterMinMaxScaler *s,
                                                    const CraterMatrixView *X,
                                                    CraterMatrix *X_out) {
    if (!s || !X || !X_out) {
        return CRATER_ERR_INVALID_ARG;
    }
    if (!s->fitted) {
        return CRATER_ERR_NOT_FITTED;
    }
    if (X->n_cols != s->n_features) {
        return CRATER_ERR_SHAPE;
    }
    CraterStatus st = crater_matrix_init(X_out, X->n_rows, X->n_cols);
    if (st != CRATER_OK) {
        return st;
    }
    double *inv_scale = (double *)crater_aligned_alloc(
        CRATER_SIMD_ALIGN, s->n_features * sizeof(double));
    if (!inv_scale) {
        crater_matrix_destroy(X_out);
        return CRATER_ERR_OOM;
    }
    for (size_t j = 0u; j < s->n_features; ++j) {
        inv_scale[j] = 1.0 / s->scale[j];
    }
    AffineScaleCtx ctx = {X, X_out, s->min_offset, inv_scale, true};
    affine_scale_worker(0u, X->n_rows, 0u, &ctx);
    crater_aligned_free(inv_scale);
    return CRATER_OK;
}

CraterStatus crater_minmax_scaler_save(const CraterMinMaxScaler *s,
                                       CraterWriter *w) {
    if (!s || !w || !s->fitted) {
        return CRATER_ERR_INVALID_ARG;
    }
    crater_writer_begin_model(w, CRATER_MODEL_MINMAX_SCALER);
    crater_write_f64(w, s->feature_min);
    crater_write_f64(w, s->feature_max);
    crater_write_f64_array(w, s->data_min, s->n_features);
    crater_write_f64_array(w, s->data_max, s->n_features);
    crater_write_f64_array(w, s->scale, s->n_features);
    crater_write_f64_array(w, s->min_offset, s->n_features);
    return crater_writer_finish_model(w);
}

CraterStatus crater_minmax_scaler_load(CraterMinMaxScaler *s, CraterReader *r) {
    if (!s || !r) {
        return CRATER_ERR_INVALID_ARG;
    }
    CraterStatus st =
        crater_reader_verify_model(r, CRATER_MODEL_MINMAX_SCALER, NULL);
    if (st != CRATER_OK) {
        return st;
    }
    crater_minmax_scaler_destroy(s);
    s->feature_min = crater_read_f64(r);
    s->feature_max = crater_read_f64(r);
    size_t n1 = 0u, n2 = 0u, n3 = 0u, n4 = 0u;
    st = crater_read_f64_array_alloc(r, &s->data_min, &n1);
    if (st == CRATER_OK) {
        st = crater_read_f64_array_alloc(r, &s->data_max, &n2);
    }
    if (st == CRATER_OK) {
        st = crater_read_f64_array_alloc(r, &s->scale, &n3);
    }
    if (st == CRATER_OK) {
        st = crater_read_f64_array_alloc(r, &s->min_offset, &n4);
    }
    if (st != CRATER_OK || n1 != n2 || n1 != n3 || n1 != n4) {
        crater_minmax_scaler_destroy(s);
        return st != CRATER_OK ? st : CRATER_ERR_FORMAT;
    }
    s->n_features = n1;
    s->fitted = true;
    return CRATER_OK;
}

/* =========================================================================
 * RobustScaler
 * ========================================================================= */
void crater_robust_scaler_init(CraterRobustScaler *s, bool with_centering,
                               bool with_scaling, double q_low, double q_high) {
    memset(s, 0, sizeof(*s));
    s->with_centering = with_centering;
    s->with_scaling = with_scaling;
    s->q_low = q_low;
    s->q_high = q_high;
}

void crater_robust_scaler_destroy(CraterRobustScaler *s) {
    if (!s) {
        return;
    }
    crater_aligned_free(s->center);
    crater_aligned_free(s->scale);
    memset(s, 0, sizeof(*s));
}

CraterStatus crater_robust_scaler_fit(CraterRobustScaler *s,
                                      const CraterMatrixView *X) {
    if (!s || !X || !X->data || X->n_rows == 0u || X->n_cols == 0u ||
        s->q_low < 0.0 || s->q_high > 100.0 || s->q_low >= s->q_high) {
        return CRATER_ERR_INVALID_ARG;
    }
    bool wc = s->with_centering, ws = s->with_scaling;
    double ql = s->q_low, qh = s->q_high;
    crater_robust_scaler_destroy(s);
    s->with_centering = wc;
    s->with_scaling = ws;
    s->q_low = ql;
    s->q_high = qh;
    size_t n = X->n_rows, d = X->n_cols;
    s->n_features = d;
    s->center = (double *)crater_aligned_alloc(CRATER_SIMD_ALIGN, d * sizeof(double));
    s->scale = (double *)crater_aligned_alloc(CRATER_SIMD_ALIGN, d * sizeof(double));
    double *buf = (double *)malloc(n * sizeof(double));
    if (!s->center || !s->scale || !buf) {
        free(buf);
        crater_robust_scaler_destroy(s);
        return CRATER_ERR_OOM;
    }
    for (size_t j = 0u; j < d; ++j) {
        size_t cnt = 0u;
        for (size_t i = 0u; i < n; ++i) {
            double v = X->data[i * X->stride + j];
            if (!isnan(v)) {
                buf[cnt++] = v;
            }
        }
        qsort(buf, cnt, sizeof(double), cmp_f64);
        s->center[j] = sorted_percentile(buf, cnt, 50.0);
        double lo = sorted_percentile(buf, cnt, ql);
        double hi = sorted_percentile(buf, cnt, qh);
        double iqr = hi - lo;
        s->scale[j] = (iqr <= 10.0 * DBL_EPSILON) ? 1.0 : iqr;
    }
    free(buf);
    s->fitted = true;
    return CRATER_OK;
}

CraterStatus crater_robust_scaler_transform(const CraterRobustScaler *s,
                                            const CraterMatrixView *X,
                                            CraterMatrix *X_out) {
    if (!s || !X || !X_out) {
        return CRATER_ERR_INVALID_ARG;
    }
    if (!s->fitted) {
        return CRATER_ERR_NOT_FITTED;
    }
    if (X->n_cols != s->n_features) {
        return CRATER_ERR_SHAPE;
    }
    CraterStatus st = crater_matrix_init(X_out, X->n_rows, X->n_cols);
    if (st != CRATER_OK) {
        return st;
    }
    double *shift = (double *)crater_aligned_alloc(CRATER_SIMD_ALIGN,
                                                   s->n_features * sizeof(double));
    double *mul = (double *)crater_aligned_alloc(CRATER_SIMD_ALIGN,
                                                 s->n_features * sizeof(double));
    if (!shift || !mul) {
        crater_aligned_free(shift);
        crater_aligned_free(mul);
        crater_matrix_destroy(X_out);
        return CRATER_ERR_OOM;
    }
    for (size_t j = 0u; j < s->n_features; ++j) {
        shift[j] = s->with_centering ? s->center[j] : 0.0;
        mul[j] = s->with_scaling ? (1.0 / s->scale[j]) : 1.0;
    }
    AffineScaleCtx ctx = {X, X_out, shift, mul, true};
    affine_scale_worker(0u, X->n_rows, 0u, &ctx);
    crater_aligned_free(shift);
    crater_aligned_free(mul);
    return CRATER_OK;
}

CraterStatus crater_robust_scaler_inverse_transform(const CraterRobustScaler *s,
                                                    const CraterMatrixView *X,
                                                    CraterMatrix *X_out) {
    if (!s || !X || !X_out) {
        return CRATER_ERR_INVALID_ARG;
    }
    if (!s->fitted) {
        return CRATER_ERR_NOT_FITTED;
    }
    if (X->n_cols != s->n_features) {
        return CRATER_ERR_SHAPE;
    }
    CraterStatus st = crater_matrix_init(X_out, X->n_rows, X->n_cols);
    if (st != CRATER_OK) {
        return st;
    }
    double *shift = (double *)crater_aligned_alloc(CRATER_SIMD_ALIGN,
                                                   s->n_features * sizeof(double));
    double *mul = (double *)crater_aligned_alloc(CRATER_SIMD_ALIGN,
                                                 s->n_features * sizeof(double));
    if (!shift || !mul) {
        crater_aligned_free(shift);
        crater_aligned_free(mul);
        crater_matrix_destroy(X_out);
        return CRATER_ERR_OOM;
    }
    for (size_t j = 0u; j < s->n_features; ++j) {
        shift[j] = s->with_centering ? s->center[j] : 0.0;
        mul[j] = s->with_scaling ? s->scale[j] : 1.0;
    }
    AffineScaleCtx ctx = {X, X_out, shift, mul, false};
    affine_scale_worker(0u, X->n_rows, 0u, &ctx);
    crater_aligned_free(shift);
    crater_aligned_free(mul);
    return CRATER_OK;
}

CraterStatus crater_robust_scaler_save(const CraterRobustScaler *s,
                                       CraterWriter *w) {
    if (!s || !w || !s->fitted) {
        return CRATER_ERR_INVALID_ARG;
    }
    crater_writer_begin_model(w, CRATER_MODEL_ROBUST_SCALER);
    crater_write_u8(w, s->with_centering ? 1u : 0u);
    crater_write_u8(w, s->with_scaling ? 1u : 0u);
    crater_write_f64(w, s->q_low);
    crater_write_f64(w, s->q_high);
    crater_write_f64_array(w, s->center, s->n_features);
    crater_write_f64_array(w, s->scale, s->n_features);
    return crater_writer_finish_model(w);
}

CraterStatus crater_robust_scaler_load(CraterRobustScaler *s, CraterReader *r) {
    if (!s || !r) {
        return CRATER_ERR_INVALID_ARG;
    }
    CraterStatus st =
        crater_reader_verify_model(r, CRATER_MODEL_ROBUST_SCALER, NULL);
    if (st != CRATER_OK) {
        return st;
    }
    crater_robust_scaler_destroy(s);
    s->with_centering = crater_read_u8(r) != 0u;
    s->with_scaling = crater_read_u8(r) != 0u;
    s->q_low = crater_read_f64(r);
    s->q_high = crater_read_f64(r);
    size_t n1 = 0u, n2 = 0u;
    st = crater_read_f64_array_alloc(r, &s->center, &n1);
    if (st == CRATER_OK) {
        st = crater_read_f64_array_alloc(r, &s->scale, &n2);
    }
    if (st != CRATER_OK || n1 != n2) {
        crater_robust_scaler_destroy(s);
        return st != CRATER_OK ? st : CRATER_ERR_FORMAT;
    }
    s->n_features = n1;
    s->fitted = true;
    return CRATER_OK;
}

/* =========================================================================
 * MaxAbsScaler
 * ========================================================================= */
void crater_maxabs_scaler_init(CraterMaxAbsScaler *s) {
    memset(s, 0, sizeof(*s));
}

void crater_maxabs_scaler_destroy(CraterMaxAbsScaler *s) {
    if (!s) {
        return;
    }
    crater_aligned_free(s->max_abs);
    crater_aligned_free(s->scale);
    memset(s, 0, sizeof(*s));
}

CraterStatus crater_maxabs_scaler_fit(CraterMaxAbsScaler *s,
                                      const CraterMatrixView *X) {
    if (!s || !X || !X->data || X->n_rows == 0u || X->n_cols == 0u) {
        return CRATER_ERR_INVALID_ARG;
    }
    crater_maxabs_scaler_destroy(s);
    size_t d = X->n_cols;
    s->n_features = d;
    s->max_abs = (double *)crater_aligned_calloc(CRATER_SIMD_ALIGN, d, sizeof(double));
    s->scale = (double *)crater_aligned_alloc(CRATER_SIMD_ALIGN, d * sizeof(double));
    if (!s->max_abs || !s->scale) {
        crater_maxabs_scaler_destroy(s);
        return CRATER_ERR_OOM;
    }
    for (size_t i = 0u; i < X->n_rows; ++i) {
        const double *row = X->data + i * X->stride;
        for (size_t j = 0u; j < d; ++j) {
            double av = fabs(row[j]);
            if (av > s->max_abs[j]) {
                s->max_abs[j] = av;
            }
        }
    }
    for (size_t j = 0u; j < d; ++j) {
        s->scale[j] = (s->max_abs[j] <= 10.0 * DBL_EPSILON) ? 1.0 : s->max_abs[j];
    }
    s->fitted = true;
    return CRATER_OK;
}

CraterStatus crater_maxabs_scaler_transform(const CraterMaxAbsScaler *s,
                                            const CraterMatrixView *X,
                                            CraterMatrix *X_out) {
    if (!s || !X || !X_out) {
        return CRATER_ERR_INVALID_ARG;
    }
    if (!s->fitted) {
        return CRATER_ERR_NOT_FITTED;
    }
    if (X->n_cols != s->n_features) {
        return CRATER_ERR_SHAPE;
    }
    CraterStatus st = crater_matrix_init(X_out, X->n_rows, X->n_cols);
    if (st != CRATER_OK) {
        return st;
    }
    double *zero = (double *)crater_aligned_calloc(CRATER_SIMD_ALIGN, s->n_features,
                                                   sizeof(double));
    double *inv = (double *)crater_aligned_alloc(CRATER_SIMD_ALIGN,
                                                 s->n_features * sizeof(double));
    if (!zero || !inv) {
        crater_aligned_free(zero);
        crater_aligned_free(inv);
        crater_matrix_destroy(X_out);
        return CRATER_ERR_OOM;
    }
    for (size_t j = 0u; j < s->n_features; ++j) {
        inv[j] = 1.0 / s->scale[j];
    }
    AffineScaleCtx ctx = {X, X_out, zero, inv, false};
    affine_scale_worker(0u, X->n_rows, 0u, &ctx);
    crater_aligned_free(zero);
    crater_aligned_free(inv);
    return CRATER_OK;
}

CraterStatus crater_maxabs_scaler_inverse_transform(const CraterMaxAbsScaler *s,
                                                    const CraterMatrixView *X,
                                                    CraterMatrix *X_out) {
    if (!s || !X || !X_out) {
        return CRATER_ERR_INVALID_ARG;
    }
    if (!s->fitted) {
        return CRATER_ERR_NOT_FITTED;
    }
    if (X->n_cols != s->n_features) {
        return CRATER_ERR_SHAPE;
    }
    CraterStatus st = crater_matrix_init(X_out, X->n_rows, X->n_cols);
    if (st != CRATER_OK) {
        return st;
    }
    double *zero = (double *)crater_aligned_calloc(CRATER_SIMD_ALIGN, s->n_features,
                                                   sizeof(double));
    if (!zero) {
        crater_matrix_destroy(X_out);
        return CRATER_ERR_OOM;
    }
    AffineScaleCtx ctx = {X, X_out, zero, s->scale, false};
    affine_scale_worker(0u, X->n_rows, 0u, &ctx);
    crater_aligned_free(zero);
    return CRATER_OK;
}

CraterStatus crater_maxabs_scaler_save(const CraterMaxAbsScaler *s,
                                       CraterWriter *w) {
    if (!s || !w || !s->fitted) {
        return CRATER_ERR_INVALID_ARG;
    }
    crater_writer_begin_model(w, CRATER_MODEL_MAXABS_SCALER);
    crater_write_f64_array(w, s->max_abs, s->n_features);
    crater_write_f64_array(w, s->scale, s->n_features);
    return crater_writer_finish_model(w);
}

CraterStatus crater_maxabs_scaler_load(CraterMaxAbsScaler *s, CraterReader *r) {
    if (!s || !r) {
        return CRATER_ERR_INVALID_ARG;
    }
    CraterStatus st =
        crater_reader_verify_model(r, CRATER_MODEL_MAXABS_SCALER, NULL);
    if (st != CRATER_OK) {
        return st;
    }
    crater_maxabs_scaler_destroy(s);
    size_t n1 = 0u, n2 = 0u;
    st = crater_read_f64_array_alloc(r, &s->max_abs, &n1);
    if (st == CRATER_OK) {
        st = crater_read_f64_array_alloc(r, &s->scale, &n2);
    }
    if (st != CRATER_OK || n1 != n2) {
        crater_maxabs_scaler_destroy(s);
        return st != CRATER_OK ? st : CRATER_ERR_FORMAT;
    }
    s->n_features = n1;
    s->fitted = true;
    return CRATER_OK;
}

/* =========================================================================
 * Normalizer
 * ========================================================================= */
CraterStatus crater_normalize(const CraterMatrixView *X, CraterNormKind norm,
                              CraterMatrix *X_out) {
    if (!X || !X->data || !X_out) {
        return CRATER_ERR_INVALID_ARG;
    }
    CraterStatus st = crater_matrix_init(X_out, X->n_rows, X->n_cols);
    if (st != CRATER_OK) {
        return st;
    }
    size_t d = X->n_cols;
    for (size_t i = 0u; i < X->n_rows; ++i) {
        const double *src = X->data + i * X->stride;
        double *dst = X_out->data + i * X_out->stride;
        double denom = 0.0;
        if (norm == CRATER_NORM_L2) {
            denom = sqrt(crater_dnrm2_sq(d, src));
        } else if (norm == CRATER_NORM_L1) {
            for (size_t j = 0u; j < d; ++j) {
                denom += fabs(src[j]);
            }
        } else {
            for (size_t j = 0u; j < d; ++j) {
                double av = fabs(src[j]);
                if (av > denom) {
                    denom = av;
                }
            }
        }
        if (denom > 0.0) {
            double inv = 1.0 / denom;
            for (size_t j = 0u; j < d; ++j) {
                dst[j] = src[j] * inv;
            }
        } else {
            memcpy(dst, src, d * sizeof(double));
        }
    }
    return CRATER_OK;
}

/* =========================================================================
 * SimpleImputer
 * ========================================================================= */
void crater_simple_imputer_init(CraterSimpleImputer *imp,
                                CraterImputeStrategy strategy,
                                double fill_value) {
    memset(imp, 0, sizeof(*imp));
    imp->strategy = strategy;
    imp->fill_value = fill_value;
}

void crater_simple_imputer_destroy(CraterSimpleImputer *imp) {
    if (!imp) {
        return;
    }
    crater_aligned_free(imp->statistics);
    memset(imp, 0, sizeof(*imp));
}

CraterStatus crater_simple_imputer_fit(CraterSimpleImputer *imp,
                                       const CraterMatrixView *X) {
    if (!imp || !X || !X->data || X->n_rows == 0u || X->n_cols == 0u) {
        return CRATER_ERR_INVALID_ARG;
    }
    CraterImputeStrategy strat = imp->strategy;
    double fill = imp->fill_value;
    crater_simple_imputer_destroy(imp);
    imp->strategy = strat;
    imp->fill_value = fill;
    size_t n = X->n_rows, d = X->n_cols;
    imp->n_features = d;
    imp->statistics =
        (double *)crater_aligned_alloc(CRATER_SIMD_ALIGN, d * sizeof(double));
    double *buf = (double *)malloc(n * sizeof(double));
    if (!imp->statistics || !buf) {
        free(buf);
        crater_simple_imputer_destroy(imp);
        return CRATER_ERR_OOM;
    }
    for (size_t j = 0u; j < d; ++j) {
        if (strat == CRATER_IMPUTE_CONSTANT) {
            imp->statistics[j] = fill;
            continue;
        }
        size_t cnt = 0u;
        double sum = 0.0;
        for (size_t i = 0u; i < n; ++i) {
            double v = X->data[i * X->stride + j];
            if (!isnan(v)) {
                buf[cnt++] = v;
                sum += v;
            }
        }
        if (cnt == 0u) {
            imp->statistics[j] = 0.0;
        } else if (strat == CRATER_IMPUTE_MEAN) {
            imp->statistics[j] = sum / (double)cnt;
        } else if (strat == CRATER_IMPUTE_MEDIAN) {
            qsort(buf, cnt, sizeof(double), cmp_f64);
            imp->statistics[j] = sorted_percentile(buf, cnt, 50.0);
        } else {
            /* Most frequent (smallest value breaks ties, matching sklearn) */
            qsort(buf, cnt, sizeof(double), cmp_f64);
            double best_val = buf[0];
            size_t best_run = 1u, cur_run = 1u;
            for (size_t i = 1u; i < cnt; ++i) {
                if (buf[i] == buf[i - 1u]) {
                    cur_run++;
                } else {
                    if (cur_run > best_run) {
                        best_run = cur_run;
                        best_val = buf[i - 1u];
                    }
                    cur_run = 1u;
                }
            }
            if (cur_run > best_run) {
                best_val = buf[cnt - 1u];
            }
            imp->statistics[j] = best_val;
        }
    }
    free(buf);
    imp->fitted = true;
    return CRATER_OK;
}

CraterStatus crater_simple_imputer_transform(const CraterSimpleImputer *imp,
                                             const CraterMatrixView *X,
                                             CraterMatrix *X_out) {
    if (!imp || !X || !X_out) {
        return CRATER_ERR_INVALID_ARG;
    }
    if (!imp->fitted) {
        return CRATER_ERR_NOT_FITTED;
    }
    if (X->n_cols != imp->n_features) {
        return CRATER_ERR_SHAPE;
    }
    CraterStatus st = crater_matrix_init(X_out, X->n_rows, X->n_cols);
    if (st != CRATER_OK) {
        return st;
    }
    for (size_t i = 0u; i < X->n_rows; ++i) {
        const double *src = X->data + i * X->stride;
        double *dst = X_out->data + i * X_out->stride;
        for (size_t j = 0u; j < X->n_cols; ++j) {
            dst[j] = isnan(src[j]) ? imp->statistics[j] : src[j];
        }
    }
    return CRATER_OK;
}

CraterStatus crater_simple_imputer_save(const CraterSimpleImputer *imp,
                                        CraterWriter *w) {
    if (!imp || !w || !imp->fitted) {
        return CRATER_ERR_INVALID_ARG;
    }
    crater_writer_begin_model(w, CRATER_MODEL_SIMPLE_IMPUTER);
    crater_write_u32(w, (uint32_t)imp->strategy);
    crater_write_f64(w, imp->fill_value);
    crater_write_f64_array(w, imp->statistics, imp->n_features);
    return crater_writer_finish_model(w);
}

CraterStatus crater_simple_imputer_load(CraterSimpleImputer *imp,
                                        CraterReader *r) {
    if (!imp || !r) {
        return CRATER_ERR_INVALID_ARG;
    }
    CraterStatus st =
        crater_reader_verify_model(r, CRATER_MODEL_SIMPLE_IMPUTER, NULL);
    if (st != CRATER_OK) {
        return st;
    }
    crater_simple_imputer_destroy(imp);
    imp->strategy = (CraterImputeStrategy)crater_read_u32(r);
    imp->fill_value = crater_read_f64(r);
    st = crater_read_f64_array_alloc(r, &imp->statistics, &imp->n_features);
    if (st != CRATER_OK) {
        crater_simple_imputer_destroy(imp);
        return st;
    }
    imp->fitted = true;
    return CRATER_OK;
}

/* =========================================================================
 * LabelEncoder
 * ========================================================================= */
void crater_label_encoder_init(CraterLabelEncoder *enc) {
    memset(enc, 0, sizeof(*enc));
}

void crater_label_encoder_destroy(CraterLabelEncoder *enc) {
    if (!enc) {
        return;
    }
    crater_aligned_free(enc->classes);
    memset(enc, 0, sizeof(*enc));
}

CraterStatus crater_label_encoder_fit(CraterLabelEncoder *enc,
                                      const int64_t *y, size_t n) {
    if (!enc || !y || n == 0u) {
        return CRATER_ERR_INVALID_ARG;
    }
    crater_label_encoder_destroy(enc);
    int64_t *tmp = (int64_t *)malloc(n * sizeof(int64_t));
    if (!tmp) {
        return CRATER_ERR_OOM;
    }
    memcpy(tmp, y, n * sizeof(int64_t));
    qsort(tmp, n, sizeof(int64_t), cmp_i64);
    size_t uniq = 1u;
    for (size_t i = 1u; i < n; ++i) {
        if (tmp[i] != tmp[uniq - 1u]) {
            tmp[uniq++] = tmp[i];
        }
    }
    enc->classes = (int64_t *)crater_aligned_alloc(CRATER_SIMD_ALIGN,
                                                   uniq * sizeof(int64_t));
    if (!enc->classes) {
        free(tmp);
        return CRATER_ERR_OOM;
    }
    memcpy(enc->classes, tmp, uniq * sizeof(int64_t));
    free(tmp);
    enc->n_classes = uniq;
    enc->fitted = true;
    return CRATER_OK;
}

CraterStatus crater_label_encoder_transform(const CraterLabelEncoder *enc,
                                            const int64_t *y, size_t n,
                                            int64_t *y_out) {
    if (!enc || !y || !y_out) {
        return CRATER_ERR_INVALID_ARG;
    }
    if (!enc->fitted) {
        return CRATER_ERR_NOT_FITTED;
    }
    for (size_t i = 0u; i < n; ++i) {
        ptrdiff_t idx = bsearch_i64(enc->classes, enc->n_classes, y[i]);
        if (idx < 0) {
            return CRATER_ERR_INVALID_ARG;
        }
        y_out[i] = (int64_t)idx;
    }
    return CRATER_OK;
}

CraterStatus crater_label_encoder_inverse_transform(
    const CraterLabelEncoder *enc, const int64_t *y_enc, size_t n,
    int64_t *y_out) {
    if (!enc || !y_enc || !y_out) {
        return CRATER_ERR_INVALID_ARG;
    }
    if (!enc->fitted) {
        return CRATER_ERR_NOT_FITTED;
    }
    for (size_t i = 0u; i < n; ++i) {
        if (y_enc[i] < 0 || (size_t)y_enc[i] >= enc->n_classes) {
            return CRATER_ERR_INVALID_ARG;
        }
        y_out[i] = enc->classes[y_enc[i]];
    }
    return CRATER_OK;
}

CraterStatus crater_label_encoder_save(const CraterLabelEncoder *enc,
                                       CraterWriter *w) {
    if (!enc || !w || !enc->fitted) {
        return CRATER_ERR_INVALID_ARG;
    }
    crater_writer_begin_model(w, CRATER_MODEL_LABEL_ENCODER);
    crater_write_i64_array(w, enc->classes, enc->n_classes);
    return crater_writer_finish_model(w);
}

CraterStatus crater_label_encoder_load(CraterLabelEncoder *enc,
                                       CraterReader *r) {
    if (!enc || !r) {
        return CRATER_ERR_INVALID_ARG;
    }
    CraterStatus st =
        crater_reader_verify_model(r, CRATER_MODEL_LABEL_ENCODER, NULL);
    if (st != CRATER_OK) {
        return st;
    }
    crater_label_encoder_destroy(enc);
    st = crater_read_i64_array_alloc(r, &enc->classes, &enc->n_classes);
    if (st != CRATER_OK) {
        return st;
    }
    enc->fitted = true;
    return CRATER_OK;
}

/* =========================================================================
 * OrdinalEncoder
 * ========================================================================= */
void crater_ordinal_encoder_init(CraterOrdinalEncoder *enc, bool handle_unknown,
                                 double unknown_value) {
    memset(enc, 0, sizeof(*enc));
    enc->handle_unknown = handle_unknown;
    enc->unknown_value = unknown_value;
}

void crater_ordinal_encoder_destroy(CraterOrdinalEncoder *enc) {
    if (!enc) {
        return;
    }
    if (enc->categories) {
        for (size_t j = 0u; j < enc->n_features; ++j) {
            free(enc->categories[j]);
        }
        free(enc->categories);
    }
    free(enc->n_categories);
    memset(enc, 0, sizeof(*enc));
}

CraterStatus crater_ordinal_encoder_fit(CraterOrdinalEncoder *enc,
                                        const int64_t *X_cat, size_t n_rows,
                                        size_t n_cols) {
    if (!enc || !X_cat || n_rows == 0u || n_cols == 0u) {
        return CRATER_ERR_INVALID_ARG;
    }
    bool hu = enc->handle_unknown;
    double uv = enc->unknown_value;
    crater_ordinal_encoder_destroy(enc);
    enc->handle_unknown = hu;
    enc->unknown_value = uv;
    enc->n_features = n_cols;
    enc->n_categories = (size_t *)calloc(n_cols, sizeof(size_t));
    enc->categories = (int64_t **)calloc(n_cols, sizeof(int64_t *));
    int64_t *col_buf = (int64_t *)malloc(n_rows * sizeof(int64_t));
    if (!enc->n_categories || !enc->categories || !col_buf) {
        free(col_buf);
        crater_ordinal_encoder_destroy(enc);
        return CRATER_ERR_OOM;
    }
    for (size_t j = 0u; j < n_cols; ++j) {
        for (size_t i = 0u; i < n_rows; ++i) {
            col_buf[i] = X_cat[i * n_cols + j];
        }
        qsort(col_buf, n_rows, sizeof(int64_t), cmp_i64);
        size_t u = 1u;
        for (size_t i = 1u; i < n_rows; ++i) {
            if (col_buf[i] != col_buf[u - 1u]) {
                col_buf[u++] = col_buf[i];
            }
        }
        enc->categories[j] = (int64_t *)malloc(u * sizeof(int64_t));
        if (!enc->categories[j]) {
            free(col_buf);
            crater_ordinal_encoder_destroy(enc);
            return CRATER_ERR_OOM;
        }
        memcpy(enc->categories[j], col_buf, u * sizeof(int64_t));
        enc->n_categories[j] = u;
    }
    free(col_buf);
    enc->fitted = true;
    return CRATER_OK;
}

CraterStatus crater_ordinal_encoder_transform(const CraterOrdinalEncoder *enc,
                                              const int64_t *X_cat,
                                              size_t n_rows, size_t n_cols,
                                              CraterMatrix *X_out) {
    if (!enc || !X_cat || !X_out) {
        return CRATER_ERR_INVALID_ARG;
    }
    if (!enc->fitted) {
        return CRATER_ERR_NOT_FITTED;
    }
    if (n_cols != enc->n_features) {
        return CRATER_ERR_SHAPE;
    }
    CraterStatus st = crater_matrix_init(X_out, n_rows, n_cols);
    if (st != CRATER_OK) {
        return st;
    }
    for (size_t i = 0u; i < n_rows; ++i) {
        for (size_t j = 0u; j < n_cols; ++j) {
            ptrdiff_t idx = bsearch_i64(enc->categories[j], enc->n_categories[j],
                                        X_cat[i * n_cols + j]);
            if (idx < 0) {
                if (!enc->handle_unknown) {
                    crater_matrix_destroy(X_out);
                    return CRATER_ERR_INVALID_ARG;
                }
                X_out->data[i * X_out->stride + j] = enc->unknown_value;
            } else {
                X_out->data[i * X_out->stride + j] = (double)idx;
            }
        }
    }
    return CRATER_OK;
}

/* =========================================================================
 * OneHotEncoder
 * ========================================================================= */
void crater_onehot_encoder_init(CraterOneHotEncoder *enc, bool drop_first,
                                bool handle_unknown_ignore) {
    memset(enc, 0, sizeof(*enc));
    enc->drop_first = drop_first;
    enc->handle_unknown_ignore = handle_unknown_ignore;
}

void crater_onehot_encoder_destroy(CraterOneHotEncoder *enc) {
    if (!enc) {
        return;
    }
    if (enc->categories) {
        for (size_t j = 0u; j < enc->n_features; ++j) {
            free(enc->categories[j]);
        }
        free(enc->categories);
    }
    free(enc->n_categories);
    memset(enc, 0, sizeof(*enc));
}

CraterStatus crater_onehot_encoder_fit(CraterOneHotEncoder *enc,
                                       const int64_t *X_cat, size_t n_rows,
                                       size_t n_cols) {
    if (!enc || !X_cat || n_rows == 0u || n_cols == 0u) {
        return CRATER_ERR_INVALID_ARG;
    }
    bool df = enc->drop_first, hui = enc->handle_unknown_ignore;
    crater_onehot_encoder_destroy(enc);
    enc->drop_first = df;
    enc->handle_unknown_ignore = hui;
    enc->n_features = n_cols;
    enc->n_categories = (size_t *)calloc(n_cols, sizeof(size_t));
    enc->categories = (int64_t **)calloc(n_cols, sizeof(int64_t *));
    int64_t *col_buf = (int64_t *)malloc(n_rows * sizeof(int64_t));
    if (!enc->n_categories || !enc->categories || !col_buf) {
        free(col_buf);
        crater_onehot_encoder_destroy(enc);
        return CRATER_ERR_OOM;
    }
    size_t total_out = 0u;
    for (size_t j = 0u; j < n_cols; ++j) {
        for (size_t i = 0u; i < n_rows; ++i) {
            col_buf[i] = X_cat[i * n_cols + j];
        }
        qsort(col_buf, n_rows, sizeof(int64_t), cmp_i64);
        size_t u = 1u;
        for (size_t i = 1u; i < n_rows; ++i) {
            if (col_buf[i] != col_buf[u - 1u]) {
                col_buf[u++] = col_buf[i];
            }
        }
        enc->categories[j] = (int64_t *)malloc(u * sizeof(int64_t));
        if (!enc->categories[j]) {
            free(col_buf);
            crater_onehot_encoder_destroy(enc);
            return CRATER_ERR_OOM;
        }
        memcpy(enc->categories[j], col_buf, u * sizeof(int64_t));
        enc->n_categories[j] = u;
        total_out += (df && u > 0u) ? (u - 1u) : u;
    }
    free(col_buf);
    enc->n_output_features = total_out;
    enc->fitted = true;
    return CRATER_OK;
}

CraterStatus crater_onehot_encoder_transform(const CraterOneHotEncoder *enc,
                                             const int64_t *X_cat,
                                             size_t n_rows, size_t n_cols,
                                             CraterMatrix *X_out) {
    if (!enc || !X_cat || !X_out) {
        return CRATER_ERR_INVALID_ARG;
    }
    if (!enc->fitted) {
        return CRATER_ERR_NOT_FITTED;
    }
    if (n_cols != enc->n_features) {
        return CRATER_ERR_SHAPE;
    }
    CraterStatus st = crater_matrix_zeros(X_out, n_rows, enc->n_output_features);
    if (st != CRATER_OK) {
        return st;
    }
    for (size_t i = 0u; i < n_rows; ++i) {
        double *row = X_out->data + i * X_out->stride;
        size_t col_off = 0u;
        for (size_t j = 0u; j < n_cols; ++j) {
            size_t nc = enc->n_categories[j];
            size_t width = (enc->drop_first && nc > 0u) ? (nc - 1u) : nc;
            ptrdiff_t idx = bsearch_i64(enc->categories[j], nc,
                                        X_cat[i * n_cols + j]);
            if (idx < 0) {
                if (!enc->handle_unknown_ignore) {
                    crater_matrix_destroy(X_out);
                    return CRATER_ERR_INVALID_ARG;
                }
            } else if (!enc->drop_first) {
                row[col_off + (size_t)idx] = 1.0;
            } else if (idx > 0) {
                row[col_off + (size_t)(idx - 1)] = 1.0;
            }
            col_off += width;
        }
    }
    return CRATER_OK;
}

CraterStatus crater_onehot_encoder_save(const CraterOneHotEncoder *enc,
                                        CraterWriter *w) {
    if (!enc || !w || !enc->fitted) {
        return CRATER_ERR_INVALID_ARG;
    }
    crater_writer_begin_model(w, CRATER_MODEL_ONEHOT_ENCODER);
    crater_write_u8(w, enc->drop_first ? 1u : 0u);
    crater_write_u8(w, enc->handle_unknown_ignore ? 1u : 0u);
    crater_write_u64(w, (uint64_t)enc->n_features);
    crater_write_u64(w, (uint64_t)enc->n_output_features);
    for (size_t j = 0u; j < enc->n_features; ++j) {
        crater_write_i64_array(w, enc->categories[j], enc->n_categories[j]);
    }
    return crater_writer_finish_model(w);
}

CraterStatus crater_onehot_encoder_load(CraterOneHotEncoder *enc,
                                        CraterReader *r) {
    if (!enc || !r) {
        return CRATER_ERR_INVALID_ARG;
    }
    CraterStatus st =
        crater_reader_verify_model(r, CRATER_MODEL_ONEHOT_ENCODER, NULL);
    if (st != CRATER_OK) {
        return st;
    }
    crater_onehot_encoder_destroy(enc);
    enc->drop_first = crater_read_u8(r) != 0u;
    enc->handle_unknown_ignore = crater_read_u8(r) != 0u;
    enc->n_features = (size_t)crater_read_u64(r);
    enc->n_output_features = (size_t)crater_read_u64(r);
    if (r->status != CRATER_OK || enc->n_features == 0u ||
        enc->n_features > (r->len - r->pos) / 8u) {
        crater_onehot_encoder_destroy(enc);
        return CRATER_ERR_FORMAT;
    }
    enc->n_categories = (size_t *)calloc(enc->n_features, sizeof(size_t));
    enc->categories = (int64_t **)calloc(enc->n_features, sizeof(int64_t *));
    if (!enc->n_categories || !enc->categories) {
        crater_onehot_encoder_destroy(enc);
        return CRATER_ERR_OOM;
    }
    for (size_t j = 0u; j < enc->n_features; ++j) {
        int64_t *arr = NULL;
        size_t nc = 0u;
        st = crater_read_i64_array_alloc(r, &arr, &nc);
        if (st != CRATER_OK) {
            crater_onehot_encoder_destroy(enc);
            return st;
        }
        if (nc > 0u) {
            enc->categories[j] = (int64_t *)malloc(nc * sizeof(int64_t));
            if (!enc->categories[j]) {
                crater_aligned_free(arr);
                crater_onehot_encoder_destroy(enc);
                return CRATER_ERR_OOM;
            }
            memcpy(enc->categories[j], arr, nc * sizeof(int64_t));
        }
        crater_aligned_free(arr);
        enc->n_categories[j] = nc;
    }
    enc->fitted = true;
    return CRATER_OK;
}

/* =========================================================================
 * PolynomialFeatures
 * ========================================================================= */
static size_t n_choose_k(size_t n, size_t k) {
    if (k > n) {
        return 0u;
    }
    if (k > n - k) {
        k = n - k;
    }
    size_t res = 1u;
    for (size_t i = 0u; i < k; ++i) {
        res = res * (n - i) / (i + 1u);
    }
    return res;
}

size_t crater_poly_n_output_features(size_t n_features, size_t degree,
                                     bool interaction_only, bool include_bias) {
    size_t total = include_bias ? 1u : 0u;
    for (size_t deg = 1u; deg <= degree; ++deg) {
        if (interaction_only) {
            total += n_choose_k(n_features, deg);
        } else {
            total += n_choose_k(n_features + deg - 1u, deg);
        }
    }
    return total;
}

static void poly_emit_rec(const CraterMatrixView *X, CraterMatrix *X_out,
                          size_t start_feat, size_t rem_deg,
                          bool interaction_only, size_t *comb, size_t comb_len,
                          size_t *out_col) {
    if (rem_deg == 0u) {
        size_t c = (*out_col)++;
        for (size_t i = 0u; i < X->n_rows; ++i) {
            const double *row = X->data + i * X->stride;
            double prod = 1.0;
            for (size_t k = 0u; k < comb_len; ++k) {
                prod *= row[comb[k]];
            }
            X_out->data[i * X_out->stride + c] = prod;
        }
        return;
    }
    for (size_t f = start_feat; f < X->n_cols; ++f) {
        comb[comb_len] = f;
        size_t next_start = interaction_only ? (f + 1u) : f;
        poly_emit_rec(X, X_out, next_start, rem_deg - 1u, interaction_only,
                      comb, comb_len + 1u, out_col);
    }
}

CraterStatus crater_poly_transform(const CraterPolynomialFeatures *pf,
                                   const CraterMatrixView *X,
                                   CraterMatrix *X_out) {
    if (!pf || !X || !X->data || !X_out || pf->degree == 0u) {
        return CRATER_ERR_INVALID_ARG;
    }
    size_t n_out = crater_poly_n_output_features(
        X->n_cols, pf->degree, pf->interaction_only, pf->include_bias);
    CraterStatus st = crater_matrix_init(X_out, X->n_rows, n_out);
    if (st != CRATER_OK) {
        return st;
    }
    size_t *comb = (size_t *)malloc(pf->degree * sizeof(size_t));
    if (!comb) {
        crater_matrix_destroy(X_out);
        return CRATER_ERR_OOM;
    }
    size_t col = 0u;
    if (pf->include_bias) {
        for (size_t i = 0u; i < X->n_rows; ++i) {
            X_out->data[i * X_out->stride + col] = 1.0;
        }
        col++;
    }
    for (size_t deg = 1u; deg <= pf->degree; ++deg) {
        poly_emit_rec(X, X_out, 0u, deg, pf->interaction_only, comb, 0u, &col);
    }
    free(comb);
    return CRATER_OK;
}
