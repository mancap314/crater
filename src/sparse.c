#include "crater/sparse.h"

#include "crater/math.h"
#include "crater/thread_pool.h"

#include <float.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>

#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#define CRATER_SPARSE_HAS_X86 1
#else
#define CRATER_SPARSE_HAS_X86 0
#endif

/* =========================================================================
 * Lifecycle, Validation & Conversions
 * ========================================================================= */
CraterStatus crater_csr_init(CraterCsrMatrix *m, size_t n_rows, size_t n_cols,
                             size_t nnz) {
    if (!m) {
        return crater_set_last_error(CRATER_ERR_INVALID_ARG,
                                     "crater_csr_init: NULL matrix");
    }
    memset(m, 0, sizeof(*m));
    m->indptr = (size_t *)crater_aligned_calloc(CRATER_SIMD_ALIGN, n_rows + 1u,
                                                sizeof(size_t));
    if (!m->indptr) {
        return crater_set_last_error(CRATER_ERR_OOM,
                                     "crater_csr_init: indptr OOM");
    }
    if (nnz > 0u) {
        m->indices = (uint32_t *)crater_aligned_alloc(
            CRATER_SIMD_ALIGN, nnz * sizeof(uint32_t));
        m->data = (double *)crater_aligned_alloc(CRATER_SIMD_ALIGN,
                                                 nnz * sizeof(double));
        if (!m->indices || !m->data) {
            crater_aligned_free(m->indptr);
            crater_aligned_free(m->indices);
            crater_aligned_free(m->data);
            memset(m, 0, sizeof(*m));
            return crater_set_last_error(CRATER_ERR_OOM,
                                         "crater_csr_init: data OOM");
        }
    }
    m->n_rows = n_rows;
    m->n_cols = n_cols;
    m->nnz = nnz;
    return CRATER_OK;
}

void crater_csr_destroy(CraterCsrMatrix *m) {
    if (!m) {
        return;
    }
    crater_aligned_free(m->indptr);
    crater_aligned_free(m->indices);
    crater_aligned_free(m->data);
    memset(m, 0, sizeof(*m));
}

CraterStatus crater_csr_validate(const CraterCsrMatrix *m) {
    if (!m || !m->indptr || m->n_rows == 0u || m->n_cols == 0u) {
        return crater_set_last_error(CRATER_ERR_INVALID_ARG,
                                     "crater_csr_validate: empty or NULL CSR");
    }
    if (m->nnz > 0u && (!m->indices || !m->data)) {
        return crater_set_last_error(CRATER_ERR_INVALID_ARG,
                                     "crater_csr_validate: NULL buffers");
    }
    if (m->indptr[0] != 0u || m->indptr[m->n_rows] != m->nnz) {
        return crater_set_last_error(CRATER_ERR_INVALID_ARG,
                                     "crater_csr_validate: invalid indptr bounds");
    }
    for (size_t i = 0u; i < m->n_rows; ++i) {
        size_t s = m->indptr[i];
        size_t e = m->indptr[i + 1u];
        if (e < s || e > m->nnz) {
            return crater_set_last_error(CRATER_ERR_INVALID_ARG,
                                         "crater_csr_validate: non-monotonic indptr");
        }
        for (size_t k = s; k < e; ++k) {
            if ((size_t)m->indices[k] >= m->n_cols) {
                return crater_set_last_error(
                    CRATER_ERR_INVALID_ARG,
                    "crater_csr_validate: column index out of bounds");
            }
            if (!isfinite(m->data[k])) {
                return crater_set_last_error(
                    CRATER_ERR_INVALID_ARG,
                    "crater_csr_validate: non-finite value in CSR");
            }
        }
    }
    return CRATER_OK;
}

CraterStatus crater_csr_from_dense(const CraterMatrixView *X, double tol,
                                   CraterCsrMatrix *out) {
    if (!X || !X->data || !out || X->n_rows == 0u || X->n_cols == 0u ||
        tol < 0.0) {
        return crater_set_last_error(CRATER_ERR_INVALID_ARG,
                                     "crater_csr_from_dense: invalid arg");
    }
    size_t n = X->n_rows;
    size_t p = X->n_cols;
    size_t nnz = 0u;
    for (size_t i = 0u; i < n; ++i) {
        const double *row = X->data + i * X->stride;
        for (size_t j = 0u; j < p; ++j) {
            if (!isfinite(row[j])) {
                return crater_set_last_error(
                    CRATER_ERR_INVALID_ARG,
                    "crater_csr_from_dense: non-finite entry");
            }
            if (fabs(row[j]) > tol) {
                ++nnz;
            }
        }
    }
    CraterStatus st = crater_csr_init(out, n, p, nnz);
    if (st != CRATER_OK) {
        return st;
    }
    size_t pos = 0u;
    for (size_t i = 0u; i < n; ++i) {
        out->indptr[i] = pos;
        const double *row = X->data + i * X->stride;
        for (size_t j = 0u; j < p; ++j) {
            if (fabs(row[j]) > tol) {
                out->indices[pos] = (uint32_t)j;
                out->data[pos] = row[j];
                ++pos;
            }
        }
    }
    out->indptr[n] = pos;
    return CRATER_OK;
}

CraterStatus crater_csr_to_dense(const CraterCsrMatrix *X, CraterMatrix *out) {
    CraterStatus st = crater_csr_validate(X);
    if (st != CRATER_OK || !out) {
        return st != CRATER_OK ? st : CRATER_ERR_INVALID_ARG;
    }
    st = crater_matrix_zeros(out, X->n_rows, X->n_cols);
    if (st != CRATER_OK) {
        return st;
    }
    for (size_t i = 0u; i < X->n_rows; ++i) {
        double *row = out->data + i * out->stride;
        for (size_t k = X->indptr[i]; k < X->indptr[i + 1u]; ++k) {
            row[X->indices[k]] += X->data[k];
        }
    }
    return CRATER_OK;
}

CraterStatus crater_csr_transpose(const CraterCsrMatrix *X,
                                  CraterCsrMatrix *out) {
    CraterStatus st = crater_csr_validate(X);
    if (st != CRATER_OK || !out) {
        return st != CRATER_OK ? st : CRATER_ERR_INVALID_ARG;
    }
    st = crater_csr_init(out, X->n_cols, X->n_rows, X->nnz);
    if (st != CRATER_OK) {
        return st;
    }
    size_t *counts = (size_t *)calloc(X->n_cols, sizeof(size_t));
    if (!counts) {
        crater_csr_destroy(out);
        return CRATER_ERR_OOM;
    }
    for (size_t k = 0u; k < X->nnz; ++k) {
        counts[X->indices[k]]++;
    }
    size_t sum = 0u;
    for (size_t j = 0u; j < X->n_cols; ++j) {
        out->indptr[j] = sum;
        sum += counts[j];
        counts[j] = out->indptr[j];
    }
    out->indptr[X->n_cols] = sum;

    for (size_t i = 0u; i < X->n_rows; ++i) {
        for (size_t k = X->indptr[i]; k < X->indptr[i + 1u]; ++k) {
            uint32_t col = X->indices[k];
            size_t dst = counts[col]++;
            out->indices[dst] = (uint32_t)i;
            out->data[dst] = X->data[k];
        }
    }
    free(counts);
    return CRATER_OK;
}

/* =========================================================================
 * Sparse-Dense BLAS (AVX2/FMA runtime-dispatched + multi-threaded)
 * ========================================================================= */
#if CRATER_SPARSE_HAS_X86
__attribute__((target("avx2,fma"))) static double
csr_row_dot_avx2(const uint32_t *idx, const double *val, size_t len,
                 const double *x) {
    __m256d acc = _mm256_setzero_pd();
    size_t k = 0u;
    for (; k + 4u <= len; k += 4u) {
        __m256d v = _mm256_loadu_pd(val + k);
        __m256d xv = _mm256_set_pd(x[idx[k + 3u]], x[idx[k + 2u]],
                                   x[idx[k + 1u]], x[idx[k]]);
        acc = _mm256_fmadd_pd(v, xv, acc);
    }
    double buf[4];
    _mm256_storeu_pd(buf, acc);
    double s = (buf[0] + buf[1]) + (buf[2] + buf[3]);
    for (; k < len; ++k) {
        s += val[k] * x[idx[k]];
    }
    return s;
}

__attribute__((target("avx2,fma"))) static void
csr_axpy_row_avx2(double scale, const double *src, double *dst, size_t k) {
    __m256d vs = _mm256_set1_pd(scale);
    size_t j = 0u;
    for (; j + 4u <= k; j += 4u) {
        __m256d d = _mm256_loadu_pd(dst + j);
        __m256d b = _mm256_loadu_pd(src + j);
        _mm256_storeu_pd(dst + j, _mm256_fmadd_pd(vs, b, d));
    }
    for (; j < k; ++j) {
        dst[j] += scale * src[j];
    }
}
#endif

static inline double csr_row_dot_scalar(const uint32_t *idx, const double *val,
                                        size_t len, const double *x) {
    double s = 0.0;
    for (size_t k = 0u; k < len; ++k) {
        s += val[k] * x[idx[k]];
    }
    return s;
}

static inline void csr_axpy_row_scalar(double scale, const double *src,
                                       double *dst, size_t k) {
    for (size_t j = 0u; j < k; ++j) {
        dst[j] += scale * src[j];
    }
}

typedef struct CsrDgemvCtx {
    double alpha;
    double beta;
    const CraterCsrMatrix *A;
    const double *x;
    double *y;
    bool use_avx2;
} CsrDgemvCtx;

static void csr_dgemv_worker(size_t start, size_t end, size_t tid, void *arg) {
    (void)tid;
    CsrDgemvCtx *c = (CsrDgemvCtx *)arg;
    const CraterCsrMatrix *A = c->A;
    for (size_t i = start; i < end; ++i) {
        size_t s = A->indptr[i];
        size_t len = A->indptr[i + 1u] - s;
        double dot = 0.0;
        if (len > 0u) {
#if CRATER_SPARSE_HAS_X86
            if (c->use_avx2 && len >= 8u) {
                dot = csr_row_dot_avx2(A->indices + s, A->data + s, len, c->x);
            } else
#endif
            {
                dot = csr_row_dot_scalar(A->indices + s, A->data + s, len, c->x);
            }
        }
        c->y[i] = (c->beta == 0.0) ? (c->alpha * dot)
                                   : (c->beta * c->y[i] + c->alpha * dot);
    }
}

CraterStatus crater_csr_dgemv(double alpha, const CraterCsrMatrix *A,
                              const double *x, double beta, double *y) {
    if (!A || !A->indptr || !x || !y) {
        return CRATER_ERR_INVALID_ARG;
    }
    bool use_avx2 = false;
#if CRATER_SPARSE_HAS_X86
    CraterCpuFeatures f = crater_cpu_features();
    use_avx2 = f.avx2 && f.fma;
#endif
    CsrDgemvCtx ctx = {alpha, beta, A, x, y, use_avx2};
    if (A->nnz >= 16384u && A->n_rows >= 64u) {
        crater_pool_parallel_for(crater_global_pool(), A->n_rows, 64u,
                                 csr_dgemv_worker, &ctx);
    } else {
        csr_dgemv_worker(0u, A->n_rows, 0u, &ctx);
    }
    return CRATER_OK;
}

CraterStatus crater_csr_dgemv_t(double alpha, const CraterCsrMatrix *A,
                                const double *x, double beta, double *y) {
    if (!A || !A->indptr || !x || !y) {
        return CRATER_ERR_INVALID_ARG;
    }
    if (beta == 0.0) {
        memset(y, 0, A->n_cols * sizeof(double));
    } else if (beta != 1.0) {
        for (size_t j = 0u; j < A->n_cols; ++j) {
            y[j] *= beta;
        }
    }
    for (size_t i = 0u; i < A->n_rows; ++i) {
        double xi = alpha * x[i];
        if (xi == 0.0) {
            continue;
        }
        size_t s = A->indptr[i];
        size_t e = A->indptr[i + 1u];
        for (size_t k = s; k < e; ++k) {
            y[A->indices[k]] += xi * A->data[k];
        }
    }
    return CRATER_OK;
}

typedef struct CsrDgemmCtx {
    const CraterCsrMatrix *A;
    const double *B;
    size_t k;
    double *C;
    bool use_avx2;
} CsrDgemmCtx;

static void csr_dgemm_worker(size_t start, size_t end, size_t tid, void *arg) {
    (void)tid;
    CsrDgemmCtx *c = (CsrDgemmCtx *)arg;
    const CraterCsrMatrix *A = c->A;
    size_t k = c->k;
    for (size_t i = start; i < end; ++i) {
        double *ci = c->C + i * k;
        memset(ci, 0, k * sizeof(double));
        size_t s = A->indptr[i];
        size_t e = A->indptr[i + 1u];
        for (size_t p = s; p < e; ++p) {
            double a_val = A->data[p];
            const double *b_row = c->B + (size_t)A->indices[p] * k;
#if CRATER_SPARSE_HAS_X86
            if (c->use_avx2 && k >= 4u) {
                csr_axpy_row_avx2(a_val, b_row, ci, k);
            } else
#endif
            {
                csr_axpy_row_scalar(a_val, b_row, ci, k);
            }
        }
    }
}

CraterStatus crater_csr_dgemm_dense(const CraterCsrMatrix *A, const double *B,
                                    size_t k, double *C) {
    if (!A || !A->indptr || !B || !C || k == 0u) {
        return CRATER_ERR_INVALID_ARG;
    }
    bool use_avx2 = false;
#if CRATER_SPARSE_HAS_X86
    CraterCpuFeatures f = crater_cpu_features();
    use_avx2 = f.avx2 && f.fma;
#endif
    CsrDgemmCtx ctx = {A, B, k, C, use_avx2};
    if (A->nnz * k >= 32768u && A->n_rows >= 32u) {
        crater_pool_parallel_for(crater_global_pool(), A->n_rows, 32u,
                                 csr_dgemm_worker, &ctx);
    } else {
        csr_dgemm_worker(0u, A->n_rows, 0u, &ctx);
    }
    return CRATER_OK;
}

CraterStatus crater_csr_dgemm_t_dense(const CraterCsrMatrix *A, const double *B,
                                      size_t k, double *C) {
    if (!A || !A->indptr || !B || !C || k == 0u) {
        return CRATER_ERR_INVALID_ARG;
    }
    bool use_avx2 = false;
#if CRATER_SPARSE_HAS_X86
    CraterCpuFeatures f = crater_cpu_features();
    use_avx2 = f.avx2 && f.fma;
#endif
    memset(C, 0, A->n_cols * k * sizeof(double));
    for (size_t i = 0u; i < A->n_rows; ++i) {
        const double *bi = B + i * k;
        size_t s = A->indptr[i];
        size_t e = A->indptr[i + 1u];
        for (size_t p = s; p < e; ++p) {
            double a_val = A->data[p];
            double *c_row = C + (size_t)A->indices[p] * k;
#if CRATER_SPARSE_HAS_X86
            if (use_avx2 && k >= 4u) {
                csr_axpy_row_avx2(a_val, bi, c_row, k);
            } else
#endif
            {
                csr_axpy_row_scalar(a_val, bi, c_row, k);
            }
        }
    }
    return CRATER_OK;
}

CraterStatus crater_csr_col_sums(const CraterCsrMatrix *A,
                                 const double *sample_weight, double *out) {
    if (!A || !A->indptr || !out) {
        return CRATER_ERR_INVALID_ARG;
    }
    memset(out, 0, A->n_cols * sizeof(double));
    for (size_t i = 0u; i < A->n_rows; ++i) {
        double sw = sample_weight ? sample_weight[i] : 1.0;
        for (size_t k = A->indptr[i]; k < A->indptr[i + 1u]; ++k) {
            out[A->indices[k]] += sw * A->data[k];
        }
    }
    return CRATER_OK;
}

CraterStatus crater_csr_col_norms_sq(const CraterCsrMatrix *A,
                                     const double *sample_weight, double *out) {
    if (!A || !A->indptr || !out) {
        return CRATER_ERR_INVALID_ARG;
    }
    memset(out, 0, A->n_cols * sizeof(double));
    for (size_t i = 0u; i < A->n_rows; ++i) {
        double sw = sample_weight ? sample_weight[i] : 1.0;
        for (size_t k = A->indptr[i]; k < A->indptr[i + 1u]; ++k) {
            double v = A->data[k];
            out[A->indices[k]] += sw * v * v;
        }
    }
    return CRATER_OK;
}

/* =========================================================================
 * Sparse OneHotEncoder Transform
 * ========================================================================= */
static int64_t bsearch_cat(const int64_t *cats, size_t n, int64_t val) {
    size_t lo = 0u, hi = n;
    while (lo < hi) {
        size_t mid = lo + (hi - lo) / 2u;
        if (cats[mid] < val) {
            lo = mid + 1u;
        } else if (cats[mid] > val) {
            hi = mid;
        } else {
            return (int64_t)mid;
        }
    }
    return -1;
}

CraterStatus crater_onehot_encoder_transform_csr(
    const CraterOneHotEncoder *enc, const int64_t *X_cat, size_t n_rows,
    size_t n_cols, CraterCsrMatrix *out) {
    if (!enc || !enc->fitted || !X_cat || !out || n_rows == 0u) {
        return crater_set_last_error(
            CRATER_ERR_INVALID_ARG,
            "crater_onehot_encoder_transform_csr: invalid arg");
    }
    if (n_cols != enc->n_features) {
        return crater_set_last_error(
            CRATER_ERR_SHAPE,
            "crater_onehot_encoder_transform_csr: n_cols mismatch");
    }
    /* Pass 1: count nnz and validate unknown categories */
    size_t nnz = 0u;
    for (size_t i = 0u; i < n_rows; ++i) {
        for (size_t j = 0u; j < n_cols; ++j) {
            int64_t val = X_cat[i * n_cols + j];
            int64_t pos = bsearch_cat(enc->categories[j], enc->n_categories[j], val);
            if (pos < 0) {
                if (!enc->handle_unknown_ignore) {
                    return crater_set_last_error(
                        CRATER_ERR_INVALID_ARG,
                        "crater_onehot_encoder_transform_csr: unknown category");
                }
                continue;
            }
            if (enc->drop_first && pos == 0) {
                continue;
            }
            ++nnz;
        }
    }
    CraterStatus st =
        crater_csr_init(out, n_rows, enc->n_output_features, nnz);
    if (st != CRATER_OK) {
        return st;
    }
    /* Compute column offsets */
    size_t *col_off = (size_t *)malloc(n_cols * sizeof(size_t));
    if (!col_off) {
        crater_csr_destroy(out);
        return CRATER_ERR_OOM;
    }
    size_t off = 0u;
    for (size_t j = 0u; j < n_cols; ++j) {
        col_off[j] = off;
        size_t k = enc->n_categories[j];
        if (enc->drop_first && k > 0u) {
            k -= 1u;
        }
        off += k;
    }
    size_t p_idx = 0u;
    for (size_t i = 0u; i < n_rows; ++i) {
        out->indptr[i] = p_idx;
        for (size_t j = 0u; j < n_cols; ++j) {
            int64_t val = X_cat[i * n_cols + j];
            int64_t pos = bsearch_cat(enc->categories[j], enc->n_categories[j], val);
            if (pos < 0) {
                continue;
            }
            if (enc->drop_first) {
                if (pos == 0) {
                    continue;
                }
                out->indices[p_idx] = (uint32_t)(col_off[j] + (size_t)(pos - 1));
            } else {
                out->indices[p_idx] = (uint32_t)(col_off[j] + (size_t)pos);
            }
            out->data[p_idx] = 1.0;
            ++p_idx;
        }
    }
    out->indptr[n_rows] = p_idx;
    free(col_off);
    return CRATER_OK;
}

/* =========================================================================
 * Sparse Ridge Regression (Implicit-Centering Conjugate Gradient)
 * ========================================================================= */
CraterStatus crater_ridge_fit_csr(CraterRidge *m, const CraterCsrMatrix *X,
                                  const double *y,
                                  const double *sample_weight) {
    if (!m || !X || !y || m->alpha < 0.0) {
        return crater_set_last_error(CRATER_ERR_INVALID_ARG,
                                     "crater_ridge_fit_csr: invalid arg");
    }
    CraterStatus st = crater_csr_validate(X);
    if (st != CRATER_OK) {
        return st;
    }
    size_t n = X->n_rows;
    size_t p = X->n_cols;
    double sum_w = 0.0;
    st = crater_validate_sample_weight(sample_weight, n, &sum_w);
    if (st != CRATER_OK) {
        return st;
    }
    for (size_t i = 0u; i < n; ++i) {
        if (!isfinite(y[i])) {
            return crater_set_last_error(CRATER_ERR_INVALID_ARG,
                                         "crater_ridge_fit_csr: non-finite y");
        }
    }

    double alpha = m->alpha;
    bool fi = m->fit_intercept;
    crater_ridge_destroy(m);
    m->alpha = alpha;
    m->fit_intercept = fi;
    m->n_features = p;
    m->coef = (double *)crater_aligned_calloc(CRATER_SIMD_ALIGN, p,
                                              sizeof(double));
    if (!m->coef) {
        return CRATER_ERR_OOM;
    }

    double *x_mean = (double *)crater_aligned_calloc(CRATER_SIMD_ALIGN, p,
                                                     sizeof(double));
    double *rhs = (double *)crater_aligned_calloc(CRATER_SIMD_ALIGN, p,
                                                  sizeof(double));
    double *wy = (double *)crater_aligned_alloc(CRATER_SIMD_ALIGN,
                                                n * sizeof(double));
    double *r = (double *)crater_aligned_alloc(CRATER_SIMD_ALIGN,
                                               p * sizeof(double));
    double *d = (double *)crater_aligned_alloc(CRATER_SIMD_ALIGN,
                                               p * sizeof(double));
    double *Ad = (double *)crater_aligned_alloc(CRATER_SIMD_ALIGN,
                                                p * sizeof(double));
    double *tmp_n = (double *)crater_aligned_alloc(CRATER_SIMD_ALIGN,
                                                   n * sizeof(double));
    if (!x_mean || !rhs || !wy || !r || !d || !Ad || !tmp_n) {
        crater_aligned_free(x_mean);
        crater_aligned_free(rhs);
        crater_aligned_free(wy);
        crater_aligned_free(r);
        crater_aligned_free(d);
        crater_aligned_free(Ad);
        crater_aligned_free(tmp_n);
        crater_ridge_destroy(m);
        return CRATER_ERR_OOM;
    }

    double y_mean = 0.0;
    if (fi) {
        crater_csr_col_sums(X, sample_weight, x_mean);
        for (size_t j = 0u; j < p; ++j) {
            x_mean[j] /= sum_w;
        }
        double sy = 0.0;
        for (size_t i = 0u; i < n; ++i) {
            double sw = sample_weight ? sample_weight[i] : 1.0;
            sy += sw * y[i];
        }
        y_mean = sy / sum_w;
    }

    /* rhs = X_c^T W y_c = X^T (sw * y) - sum_w * y_mean * x_mean */
    for (size_t i = 0u; i < n; ++i) {
        double sw = sample_weight ? sample_weight[i] : 1.0;
        wy[i] = sw * y[i];
    }
    crater_csr_dgemv_t(1.0, X, wy, 0.0, rhs);
    if (fi) {
        double c = -sum_w * y_mean;
        for (size_t j = 0u; j < p; ++j) {
            rhs[j] += c * x_mean[j];
        }
    }

    /* Conjugate Gradient solving (X_c^T W X_c + alpha I) w = rhs */
    memcpy(r, rhs, p * sizeof(double));
    memcpy(d, r, p * sizeof(double));
    double rr = crater_ddot(p, r, r);
    double rhs_norm2 = rr;
    double tol2 = 1e-20 * (rhs_norm2 > 1.0 ? rhs_norm2 : 1.0);
    size_t max_cg = p < 2000u ? (p + 50u) : 2000u;

    for (size_t it = 0u; it < max_cg && rr > tol2; ++it) {
        /* Ad = X^T (sw * (X d)) - fi * sum_w * (x_mean^T d) * x_mean + alpha * d */
        crater_csr_dgemv(1.0, X, d, 0.0, tmp_n);
        if (sample_weight) {
            for (size_t i = 0u; i < n; ++i) {
                tmp_n[i] *= sample_weight[i];
            }
        }
        crater_csr_dgemv_t(1.0, X, tmp_n, 0.0, Ad);
        if (fi) {
            double md = crater_ddot(p, x_mean, d);
            double c = -sum_w * md;
            for (size_t j = 0u; j < p; ++j) {
                Ad[j] += c * x_mean[j];
            }
        }
        if (alpha > 0.0) {
            for (size_t j = 0u; j < p; ++j) {
                Ad[j] += alpha * d[j];
            }
        }
        double dAd = crater_ddot(p, d, Ad);
        if (dAd <= 1e-30) {
            break;
        }
        double step = rr / dAd;
        crater_daxpy(p, step, d, m->coef);
        crater_daxpy(p, -step, Ad, r);
        double rr_new = crater_ddot(p, r, r);
        double beta = rr_new / rr;
        for (size_t j = 0u; j < p; ++j) {
            d[j] = r[j] + beta * d[j];
        }
        rr = rr_new;
    }

    m->intercept = fi ? (y_mean - crater_ddot(p, x_mean, m->coef)) : 0.0;
    m->fitted = true;

    crater_aligned_free(x_mean);
    crater_aligned_free(rhs);
    crater_aligned_free(wy);
    crater_aligned_free(r);
    crater_aligned_free(d);
    crater_aligned_free(Ad);
    crater_aligned_free(tmp_n);
    return CRATER_OK;
}

static CraterStatus csr_linear_predict_common(const double *coef,
                                              double intercept,
                                              size_t n_features,
                                              const CraterCsrMatrix *X,
                                              double *y_out) {
    CraterStatus st = crater_csr_validate(X);
    if (st != CRATER_OK || !y_out) {
        return st != CRATER_OK ? st : CRATER_ERR_INVALID_ARG;
    }
    if (X->n_cols != n_features) {
        return crater_set_last_error(CRATER_ERR_SHAPE,
                                     "csr_linear_predict: n_cols mismatch");
    }
    crater_csr_dgemv(1.0, X, coef, 0.0, y_out);
    if (intercept != 0.0) {
        for (size_t i = 0u; i < X->n_rows; ++i) {
            y_out[i] += intercept;
        }
    }
    return CRATER_OK;
}

CraterStatus crater_ridge_predict_csr(const CraterRidge *m,
                                      const CraterCsrMatrix *X, double *y_out) {
    if (!m || !m->fitted) {
        return m ? CRATER_ERR_NOT_FITTED : CRATER_ERR_INVALID_ARG;
    }
    return csr_linear_predict_common(m->coef, m->intercept, m->n_features, X,
                                     y_out);
}

/* =========================================================================
 * Sparse Lasso & ElasticNet (O(nnz) Centered CSC Coordinate Descent)
 * ========================================================================= */
static inline double csr_soft_threshold(double x, double lam) {
    if (x > lam) {
        return x - lam;
    }
    if (x < -lam) {
        return x + lam;
    }
    return 0.0;
}

static CraterStatus csr_cd_elasticnet_fit(
    const CraterCsrMatrix *X, const double *y, const double *sample_weight,
    double alpha, double l1_ratio, bool fit_intercept, size_t max_iter,
    double tol, double *w_out, double *intercept_out, size_t *n_iter_out) {
    size_t n = X->n_rows;
    size_t p = X->n_cols;
    double sum_w = 0.0;
    CraterStatus st = crater_validate_sample_weight(sample_weight, n, &sum_w);
    if (st != CRATER_OK) {
        return st;
    }
    for (size_t i = 0u; i < n; ++i) {
        if (!isfinite(y[i])) {
            return crater_set_last_error(CRATER_ERR_INVALID_ARG,
                                         "csr_cd_elasticnet_fit: non-finite y");
        }
    }

    CraterCsrMatrix X_csc;
    st = crater_csr_transpose(X, &X_csc);
    if (st != CRATER_OK) {
        return st;
    }

    double *x_mean = (double *)crater_aligned_calloc(CRATER_SIMD_ALIGN, p,
                                                     sizeof(double));
    double *col_norm2 = (double *)crater_aligned_calloc(CRATER_SIMD_ALIGN, p,
                                                        sizeof(double));
    double *r = (double *)crater_aligned_alloc(CRATER_SIMD_ALIGN,
                                               n * sizeof(double));
    if (!x_mean || !col_norm2 || !r) {
        crater_aligned_free(x_mean);
        crater_aligned_free(col_norm2);
        crater_aligned_free(r);
        crater_csr_destroy(&X_csc);
        return CRATER_ERR_OOM;
    }

    double y_mean = 0.0;
    if (fit_intercept) {
        double sy = 0.0;
        for (size_t i = 0u; i < n; ++i) {
            double sw = sample_weight ? sample_weight[i] : 1.0;
            sy += sw * y[i];
        }
        y_mean = sy / sum_w;
    }

    for (size_t j = 0u; j < p; ++j) {
        double s1 = 0.0;
        double s2 = 0.0;
        for (size_t k = X_csc.indptr[j]; k < X_csc.indptr[j + 1u]; ++k) {
            uint32_t row = X_csc.indices[k];
            double sw = sample_weight ? sample_weight[row] : 1.0;
            double v = X_csc.data[k];
            s1 += sw * v;
            s2 += sw * v * v;
        }
        if (fit_intercept) {
            x_mean[j] = s1 / sum_w;
            double cn2 = s2 - sum_w * x_mean[j] * x_mean[j];
            col_norm2[j] = cn2 > 0.0 ? cn2 : 0.0;
        } else {
            x_mean[j] = 0.0;
            col_norm2[j] = s2;
        }
    }

    /* True residual = r[i] + r_offset. Initially w = 0, so r[i] = y[i] - y_mean,
     * r_offset = 0, and S_r = sum_i sw_i * r[i] = 0 (when fit_intercept). */
    double sum_wr = 0.0;
    for (size_t i = 0u; i < n; ++i) {
        r[i] = y[i] - y_mean;
        double sw = sample_weight ? sample_weight[i] : 1.0;
        sum_wr += sw * r[i];
    }

    memset(w_out, 0, p * sizeof(double));
    double l1_reg = sum_w * alpha * l1_ratio;
    double l2_reg = sum_w * alpha * (1.0 - l1_ratio);
    size_t iters = 0u;

    for (size_t iter = 0u; iter < max_iter; ++iter) {
        iters = iter + 1u;
        double max_dw = 0.0;
        double max_w = 0.0;
        for (size_t j = 0u; j < p; ++j) {
            double denom = col_norm2[j] + l2_reg;
            if (denom <= 0.0) {
                continue;
            }
            double old_wj = w_out[j];
            /* dot = sum_i sw_i * (x_ij - mu_j) * (r_i + r_offset)
             *     = sum_{i in col j} sw_i * x_ij * r_i - mu_j * sum_wr */
            double dot = 0.0;
            size_t s = X_csc.indptr[j];
            size_t e = X_csc.indptr[j + 1u];
            if (sample_weight) {
                for (size_t k = s; k < e; ++k) {
                    uint32_t row = X_csc.indices[k];
                    dot += sample_weight[row] * X_csc.data[k] * r[row];
                }
            } else {
                for (size_t k = s; k < e; ++k) {
                    dot += X_csc.data[k] * r[X_csc.indices[k]];
                }
            }
            if (fit_intercept) {
                dot -= x_mean[j] * sum_wr;
            }
            double rho = dot + col_norm2[j] * old_wj;
            double new_wj = csr_soft_threshold(rho, l1_reg) / denom;
            double dw = new_wj - old_wj;
            if (dw != 0.0) {
                w_out[j] = new_wj;
                for (size_t k = s; k < e; ++k) {
                    r[X_csc.indices[k]] -= dw * X_csc.data[k];
                }
                if (fit_intercept) {
                    sum_wr -= dw * sum_w * x_mean[j];
                }
                double adw = fabs(dw);
                if (adw > max_dw) {
                    max_dw = adw;
                }
            }
            double aw = fabs(w_out[j]);
            if (aw > max_w) {
                max_w = aw;
            }
        }
        if (max_dw <= tol * (max_w > 1.0 ? max_w : 1.0)) {
            break;
        }
    }

    *intercept_out =
        fit_intercept ? (y_mean - crater_ddot(p, x_mean, w_out)) : 0.0;
    if (n_iter_out) {
        *n_iter_out = iters;
    }

    crater_aligned_free(x_mean);
    crater_aligned_free(col_norm2);
    crater_aligned_free(r);
    crater_csr_destroy(&X_csc);
    return CRATER_OK;
}

CraterStatus crater_lasso_fit_csr(CraterLasso *m, const CraterCsrMatrix *X,
                                  const double *y,
                                  const double *sample_weight) {
    if (!m || !X || !y || m->alpha < 0.0) {
        return crater_set_last_error(CRATER_ERR_INVALID_ARG,
                                     "crater_lasso_fit_csr: invalid arg");
    }
    CraterStatus st = crater_csr_validate(X);
    if (st != CRATER_OK) {
        return st;
    }
    double alpha = m->alpha;
    bool fi = m->fit_intercept;
    size_t max_iter = m->max_iter > 0u ? m->max_iter : 1000u;
    double tol = m->tol > 0.0 ? m->tol : 1e-4;
    crater_lasso_destroy(m);
    m->alpha = alpha;
    m->fit_intercept = fi;
    m->max_iter = max_iter;
    m->tol = tol;
    m->n_features = X->n_cols;
    m->coef = (double *)crater_aligned_alloc(CRATER_SIMD_ALIGN,
                                             X->n_cols * sizeof(double));
    if (!m->coef) {
        return CRATER_ERR_OOM;
    }
    st = csr_cd_elasticnet_fit(X, y, sample_weight, alpha, 1.0, fi, max_iter,
                               tol, m->coef, &m->intercept, &m->n_iter);
    if (st != CRATER_OK) {
        crater_lasso_destroy(m);
        return st;
    }
    m->fitted = true;
    return CRATER_OK;
}

CraterStatus crater_lasso_predict_csr(const CraterLasso *m,
                                      const CraterCsrMatrix *X, double *y_out) {
    if (!m || !m->fitted) {
        return m ? CRATER_ERR_NOT_FITTED : CRATER_ERR_INVALID_ARG;
    }
    return csr_linear_predict_common(m->coef, m->intercept, m->n_features, X,
                                     y_out);
}

CraterStatus crater_elasticnet_fit_csr(CraterElasticNet *m,
                                       const CraterCsrMatrix *X,
                                       const double *y,
                                       const double *sample_weight) {
    if (!m || !X || !y || m->alpha < 0.0 || m->l1_ratio < 0.0 ||
        m->l1_ratio > 1.0) {
        return crater_set_last_error(CRATER_ERR_INVALID_ARG,
                                     "crater_elasticnet_fit_csr: invalid arg");
    }
    CraterStatus st = crater_csr_validate(X);
    if (st != CRATER_OK) {
        return st;
    }
    double alpha = m->alpha;
    double l1_ratio = m->l1_ratio;
    bool fi = m->fit_intercept;
    size_t max_iter = m->max_iter > 0u ? m->max_iter : 1000u;
    double tol = m->tol > 0.0 ? m->tol : 1e-4;
    crater_elasticnet_destroy(m);
    m->alpha = alpha;
    m->l1_ratio = l1_ratio;
    m->fit_intercept = fi;
    m->max_iter = max_iter;
    m->tol = tol;
    m->n_features = X->n_cols;
    m->coef = (double *)crater_aligned_alloc(CRATER_SIMD_ALIGN,
                                             X->n_cols * sizeof(double));
    if (!m->coef) {
        return CRATER_ERR_OOM;
    }
    st = csr_cd_elasticnet_fit(X, y, sample_weight, alpha, l1_ratio, fi,
                               max_iter, tol, m->coef, &m->intercept,
                               &m->n_iter);
    if (st != CRATER_OK) {
        crater_elasticnet_destroy(m);
        return st;
    }
    m->fitted = true;
    return CRATER_OK;
}

CraterStatus crater_elasticnet_predict_csr(const CraterElasticNet *m,
                                           const CraterCsrMatrix *X,
                                           double *y_out) {
    if (!m || !m->fitted) {
        return m ? CRATER_ERR_NOT_FITTED : CRATER_ERR_INVALID_ARG;
    }
    return csr_linear_predict_common(m->coef, m->intercept, m->n_features, X,
                                     y_out);
}

/* =========================================================================
 * Sparse Logistic Regression (Binary & Multinomial L-BFGS)
 * ========================================================================= */
static int cmp_i64_sparse(const void *a, const void *b) {
    int64_t va = *(const int64_t *)a;
    int64_t vb = *(const int64_t *)b;
    return (va > vb) - (va < vb);
}

static size_t extract_classes_sparse(const int64_t *y, size_t n,
                                     int64_t **out_classes) {
    int64_t *tmp = (int64_t *)malloc(n * sizeof(int64_t));
    if (!tmp) {
        return 0u;
    }
    memcpy(tmp, y, n * sizeof(int64_t));
    qsort(tmp, n, sizeof(int64_t), cmp_i64_sparse);
    size_t k = 0u;
    for (size_t i = 0u; i < n; ++i) {
        if (k == 0u || tmp[i] != tmp[k - 1u]) {
            tmp[k++] = tmp[i];
        }
    }
    int64_t *cls = (int64_t *)crater_aligned_alloc(CRATER_SIMD_ALIGN,
                                                   k * sizeof(int64_t));
    if (!cls) {
        free(tmp);
        return 0u;
    }
    memcpy(cls, tmp, k * sizeof(int64_t));
    free(tmp);
    *out_classes = cls;
    return k;
}

static size_t find_class_sparse(const int64_t *classes, size_t k, int64_t val) {
    size_t lo = 0u, hi = k;
    while (lo < hi) {
        size_t mid = lo + (hi - lo) / 2u;
        if (classes[mid] < val) {
            lo = mid + 1u;
        } else if (classes[mid] > val) {
            hi = mid;
        } else {
            return mid;
        }
    }
    return k;
}

typedef struct CsrLogLossCtx {
    const CraterCsrMatrix *X;
    const CraterCsrMatrix *X_csc; /* optional precomputed transpose */
    const int64_t *y_idx;
    const double *weights;
    size_t n_classes;
    bool fit_intercept;
    double l2;
    double inv_sw; /* 1 / sum_w for well-scaled L-BFGS */
    double *scores; /* n or n * K */
    double *diff;   /* n or n * K */
} CsrLogLossCtx;

static double csr_binary_loss_grad(const double *theta, double *grad,
                                   void *arg) {
    CsrLogLossCtx *c = (CsrLogLossCtx *)arg;
    size_t n = c->X->n_rows;
    size_t p = c->X->n_cols;
    size_t stride = p + (c->fit_intercept ? 1u : 0u);
    double b = c->fit_intercept ? theta[p] : 0.0;
    double inv_sw = c->inv_sw;

    crater_csr_dgemv(1.0, c->X, theta, 0.0, c->scores);
    double loss = 0.0;
    double grad_b = 0.0;
    for (size_t i = 0u; i < n; ++i) {
        double z = c->scores[i] + b;
        double yi = (c->y_idx[i] == 1) ? 1.0 : -1.0;
        double yz = yi * z;
        double wi = (c->weights ? c->weights[i] : 1.0) * inv_sw;
        double log_term;
        if (yz >= 0.0) {
            log_term = log1p(exp(-yz));
        } else {
            log_term = -yz + log1p(exp(yz));
        }
        loss += wi * log_term;
        double prob_pos = 1.0 / (1.0 + exp(-z));
        double d = wi * (prob_pos - (c->y_idx[i] == 1 ? 1.0 : 0.0));
        c->diff[i] = d;
        grad_b += d;
    }
    if (c->X_csc) {
        crater_csr_dgemv(1.0, c->X_csc, c->diff, 0.0, grad);
    } else {
        crater_csr_dgemv_t(1.0, c->X, c->diff, 0.0, grad);
    }
    double l2_s = c->l2 * inv_sw;
    double reg = 0.0;
    for (size_t j = 0u; j < p; ++j) {
        reg += theta[j] * theta[j];
        grad[j] += l2_s * theta[j];
    }
    loss += 0.5 * l2_s * reg;
    if (c->fit_intercept) {
        grad[p] = grad_b;
    }
    (void)stride;
    return loss;
}

static double csr_multi_loss_grad(const double *theta, double *grad,
                                  void *arg) {
    CsrLogLossCtx *c = (CsrLogLossCtx *)arg;
    size_t n = c->X->n_rows;
    size_t p = c->X->n_cols;
    size_t K = c->n_classes;
    size_t stride = p + (c->fit_intercept ? 1u : 0u);
    double inv_sw = c->inv_sw;

    memset(grad, 0, K * stride * sizeof(double));
    for (size_t k = 0u; k < K; ++k) {
        const double *wk = theta + k * stride;
        double *sk = c->scores + k * n;
        crater_csr_dgemv(1.0, c->X, wk, 0.0, sk);
        if (c->fit_intercept) {
            double bk = wk[p];
            for (size_t i = 0u; i < n; ++i) {
                sk[i] += bk;
            }
        }
    }

    double loss = 0.0;
    for (size_t i = 0u; i < n; ++i) {
        double wi = (c->weights ? c->weights[i] : 1.0) * inv_sw;
        double max_z = c->scores[i];
        for (size_t k = 1u; k < K; ++k) {
            double v = c->scores[k * n + i];
            if (v > max_z) {
                max_z = v;
            }
        }
        double sum_exp = 0.0;
        for (size_t k = 0u; k < K; ++k) {
            double e = exp(c->scores[k * n + i] - max_z);
            c->diff[k * n + i] = e;
            sum_exp += e;
        }
        size_t yi = (size_t)c->y_idx[i];
        loss += wi * (max_z + log(sum_exp) - c->scores[yi * n + i]);
        double inv_s = 1.0 / sum_exp;
        for (size_t k = 0u; k < K; ++k) {
            double pk = c->diff[k * n + i] * inv_s;
            double d = wi * (pk - (k == yi ? 1.0 : 0.0));
            c->diff[k * n + i] = d;
            if (c->fit_intercept) {
                grad[k * stride + p] += d;
            }
        }
    }

    double l2_s = c->l2 * inv_sw;
    double reg = 0.0;
    for (size_t k = 0u; k < K; ++k) {
        const double *wk = theta + k * stride;
        double *gk = grad + k * stride;
        if (c->X_csc) {
            crater_csr_dgemv(1.0, c->X_csc, c->diff + k * n, 0.0, gk);
        } else {
            crater_csr_dgemv_t(1.0, c->X, c->diff + k * n, 0.0, gk);
        }
        for (size_t j = 0u; j < p; ++j) {
            reg += wk[j] * wk[j];
            gk[j] += l2_s * wk[j];
        }
    }
    loss += 0.5 * l2_s * reg;
    return loss;
}

static size_t csr_lbfgs_solve(size_t dim, double *x,
                              double (*fn)(const double *, double *, void *),
                              void *ctx, size_t max_iter, double tol) {
    const size_t M = 10u;
    double *g = (double *)calloc(dim, sizeof(double));
    double *g_new = (double *)calloc(dim, sizeof(double));
    double *x_new = (double *)calloc(dim, sizeof(double));
    double *q = (double *)calloc(dim, sizeof(double));
    double *d = (double *)calloc(dim, sizeof(double));
    double *S = (double *)calloc(M * dim, sizeof(double));
    double *Y = (double *)calloc(M * dim, sizeof(double));
    double *rho = (double *)calloc(M, sizeof(double));
    double *alpha = (double *)calloc(M, sizeof(double));
    if (!g || !g_new || !x_new || !q || !d || !S || !Y || !rho || !alpha) {
        free(g);
        free(g_new);
        free(x_new);
        free(q);
        free(d);
        free(S);
        free(Y);
        free(rho);
        free(alpha);
        return 0u;
    }

    double f = fn(x, g, ctx);
    size_t hist = 0u;
    size_t head = 0u;
    size_t iters = 0u;

    for (size_t it = 0u; it < max_iter; ++it) {
        iters = it + 1u;
        double g_inf = 0.0;
        for (size_t j = 0u; j < dim; ++j) {
            double a = fabs(g[j]);
            if (a > g_inf) {
                g_inf = a;
            }
        }
        if (g_inf <= tol) {
            break;
        }

        /* Two-loop recursion */
        memcpy(q, g, dim * sizeof(double));
        for (size_t idx = 0u; idx < hist; ++idx) {
            size_t slot = (head + M - 1u - idx) % M;
            double a = rho[slot] * crater_ddot(dim, S + slot * dim, q);
            alpha[slot] = a;
            crater_daxpy(dim, -a, Y + slot * dim, q);
        }
        double gamma = 1.0;
        if (hist > 0u) {
            size_t last = (head + M - 1u) % M;
            double yy = crater_ddot(dim, Y + last * dim, Y + last * dim);
            double sy = crater_ddot(dim, S + last * dim, Y + last * dim);
            if (yy > 1e-30 && sy > 0.0) {
                gamma = sy / yy;
            }
        }
        for (size_t j = 0u; j < dim; ++j) {
            d[j] = gamma * q[j];
        }
        for (size_t idx = hist; idx > 0u; --idx) {
            size_t slot = (head + M - idx) % M;
            double beta = rho[slot] * crater_ddot(dim, Y + slot * dim, d);
            crater_daxpy(dim, alpha[slot] - beta, S + slot * dim, d);
        }
        for (size_t j = 0u; j < dim; ++j) {
            d[j] = -d[j];
        }

        double dg = crater_ddot(dim, d, g);
        if (dg >= 0.0) {
            for (size_t j = 0u; j < dim; ++j) {
                d[j] = -g[j];
            }
            dg = -crater_ddot(dim, g, g);
            hist = 0u;
        }

        /* Armijo backtracking line search */
        double step = 1.0;
        double f_new = f;
        bool accepted = false;
        for (int ls = 0; ls < 30; ++ls) {
            for (size_t j = 0u; j < dim; ++j) {
                x_new[j] = x[j] + step * d[j];
            }
            f_new = fn(x_new, g_new, ctx);
            if (isfinite(f_new) && f_new <= f + 1e-4 * step * dg) {
                accepted = true;
                break;
            }
            step *= 0.5;
        }
        if (!accepted) {
            break;
        }

        double *s_slot = S + head * dim;
        double *y_slot = Y + head * dim;
        for (size_t j = 0u; j < dim; ++j) {
            s_slot[j] = x_new[j] - x[j];
            y_slot[j] = g_new[j] - g[j];
        }
        double sy = crater_ddot(dim, s_slot, y_slot);
        if (sy > 1e-20) {
            rho[head] = 1.0 / sy;
            head = (head + 1u) % M;
            if (hist < M) {
                ++hist;
            }
        }
        double rel = fabs(f - f_new) / (fabs(f) > 1.0 ? fabs(f) : 1.0);
        memcpy(x, x_new, dim * sizeof(double));
        memcpy(g, g_new, dim * sizeof(double));
        f = f_new;
        if (rel <= 1e-12) {
            break;
        }
    }

    free(g);
    free(g_new);
    free(x_new);
    free(q);
    free(d);
    free(S);
    free(Y);
    free(rho);
    free(alpha);
    return iters;
}

CraterStatus crater_logistic_fit_csr(CraterLogisticRegression *m,
                                     const CraterCsrMatrix *X,
                                     const int64_t *y,
                                     const double *sample_weight) {
    if (!m || !X || !y || m->C <= 0.0) {
        return crater_set_last_error(CRATER_ERR_INVALID_ARG,
                                     "crater_logistic_fit_csr: invalid arg");
    }
    CraterStatus st = crater_csr_validate(X);
    if (st != CRATER_OK) {
        return st;
    }
    size_t n = X->n_rows;
    size_t p = X->n_cols;
    st = crater_validate_sample_weight(sample_weight, n, NULL);
    if (st != CRATER_OK) {
        return st;
    }

    int64_t *classes = NULL;
    size_t K = extract_classes_sparse(y, n, &classes);
    if (K < 2u) {
        crater_aligned_free(classes);
        return crater_set_last_error(
            CRATER_ERR_INVALID_ARG,
            "crater_logistic_fit_csr: need at least 2 classes");
    }

    int64_t *y_idx = (int64_t *)malloc(n * sizeof(int64_t));
    if (!y_idx) {
        crater_aligned_free(classes);
        return CRATER_ERR_OOM;
    }
    for (size_t i = 0u; i < n; ++i) {
        y_idx[i] = (int64_t)find_class_sparse(classes, K, y[i]);
    }

    double *eff_w = NULL;
    if (sample_weight || m->class_weight_balanced) {
        st = crater_compute_clf_weights(y_idx, n, K, sample_weight,
                                        m->class_weight_balanced, &eff_w);
        if (st != CRATER_OK) {
            free(y_idx);
            crater_aligned_free(classes);
            return st;
        }
    }

    double C = m->C;
    bool fi = m->fit_intercept;
    size_t max_iter = m->max_iter > 0u ? m->max_iter : 200u;
    double tol = m->tol > 0.0 ? m->tol : 1e-4;
    bool balanced = m->class_weight_balanced;
    crater_logistic_destroy(m);
    m->C = C;
    m->fit_intercept = fi;
    m->max_iter = max_iter;
    m->tol = tol;
    m->class_weight_balanced = balanced;
    m->n_features = p;
    m->n_classes = K;
    m->classes = classes;

    size_t n_rows_w = (K == 2u) ? 1u : K;
    size_t stride = p + (fi ? 1u : 0u);
    size_t dim = n_rows_w * stride;
    double *theta = (double *)calloc(dim, sizeof(double));
    double *scores = (double *)malloc(n_rows_w * n * sizeof(double));
    double *diff = (double *)malloc(n_rows_w * n * sizeof(double));
    m->coef = (double *)crater_aligned_calloc(CRATER_SIMD_ALIGN, n_rows_w * p,
                                              sizeof(double));
    m->intercept = (double *)crater_aligned_calloc(CRATER_SIMD_ALIGN, n_rows_w,
                                                   sizeof(double));
    if (!theta || !scores || !diff || !m->coef || !m->intercept) {
        free(theta);
        free(scores);
        free(diff);
        crater_aligned_free(eff_w);
        free(y_idx);
        crater_logistic_destroy(m);
        return CRATER_ERR_OOM;
    }

    double sum_w = 0.0;
    if (eff_w) {
        for (size_t i = 0u; i < n; ++i) sum_w += eff_w[i];
    } else {
        sum_w = (double)n;
    }
    CraterCsrMatrix X_csc;
    memset(&X_csc, 0, sizeof(X_csc));
    bool has_csc = false;
    if (X->nnz >= 16384u && crater_csr_transpose(X, &X_csc) == CRATER_OK) {
        has_csc = true;
    }

    CsrLogLossCtx ctx = {X, has_csc ? &X_csc : NULL, y_idx, eff_w, K, fi,
                         1.0 / C, sum_w > 0.0 ? 1.0 / sum_w : 1.0, scores,
                         diff};
    m->n_iter = csr_lbfgs_solve(
        dim, theta, (K == 2u) ? csr_binary_loss_grad : csr_multi_loss_grad,
        &ctx, max_iter, tol);
    if (has_csc) {
        crater_csr_destroy(&X_csc);
    }

    for (size_t r = 0u; r < n_rows_w; ++r) {
        memcpy(m->coef + r * p, theta + r * stride, p * sizeof(double));
        m->intercept[r] = fi ? theta[r * stride + p] : 0.0;
    }
    m->fitted = true;

    free(theta);
    free(scores);
    free(diff);
    crater_aligned_free(eff_w);
    free(y_idx);
    return CRATER_OK;
}

CraterStatus crater_logistic_predict_proba_csr(
    const CraterLogisticRegression *m, const CraterCsrMatrix *X,
    double *proba_out) {
    if (!m || !m->fitted) {
        return m ? CRATER_ERR_NOT_FITTED : CRATER_ERR_INVALID_ARG;
    }
    CraterStatus st = crater_csr_validate(X);
    if (st != CRATER_OK || !proba_out) {
        return st != CRATER_OK ? st : CRATER_ERR_INVALID_ARG;
    }
    if (X->n_cols != m->n_features) {
        return crater_set_last_error(CRATER_ERR_SHAPE,
                                     "crater_logistic_predict_proba_csr: dim");
    }
    size_t n = X->n_rows;
    size_t K = m->n_classes;
    if (K == 2u) {
        double *z = (double *)malloc(n * sizeof(double));
        if (!z) {
            return CRATER_ERR_OOM;
        }
        crater_csr_dgemv(1.0, X, m->coef, 0.0, z);
        for (size_t i = 0u; i < n; ++i) {
            double s = z[i] + m->intercept[0];
            double p1 = 1.0 / (1.0 + exp(-s));
            proba_out[2u * i] = 1.0 - p1;
            proba_out[2u * i + 1u] = p1;
        }
        free(z);
    } else {
        double *z = (double *)malloc(K * n * sizeof(double));
        if (!z) {
            return CRATER_ERR_OOM;
        }
        for (size_t k = 0u; k < K; ++k) {
            crater_csr_dgemv(1.0, X, m->coef + k * m->n_features, 0.0,
                             z + k * n);
            for (size_t i = 0u; i < n; ++i) {
                z[k * n + i] += m->intercept[k];
            }
        }
        for (size_t i = 0u; i < n; ++i) {
            double max_z = z[i];
            for (size_t k = 1u; k < K; ++k) {
                if (z[k * n + i] > max_z) {
                    max_z = z[k * n + i];
                }
            }
            double sum_e = 0.0;
            for (size_t k = 0u; k < K; ++k) {
                double e = exp(z[k * n + i] - max_z);
                proba_out[i * K + k] = e;
                sum_e += e;
            }
            double inv_s = 1.0 / sum_e;
            for (size_t k = 0u; k < K; ++k) {
                proba_out[i * K + k] *= inv_s;
            }
        }
        free(z);
    }
    return CRATER_OK;
}

CraterStatus crater_logistic_predict_csr(const CraterLogisticRegression *m,
                                         const CraterCsrMatrix *X,
                                         int64_t *y_out) {
    if (!m || !m->fitted || !X || !y_out) {
        return m && !m->fitted ? CRATER_ERR_NOT_FITTED : CRATER_ERR_INVALID_ARG;
    }
    double *proba = (double *)malloc(X->n_rows * m->n_classes * sizeof(double));
    if (!proba) {
        return CRATER_ERR_OOM;
    }
    CraterStatus st = crater_logistic_predict_proba_csr(m, X, proba);
    if (st != CRATER_OK) {
        free(proba);
        return st;
    }
    for (size_t i = 0u; i < X->n_rows; ++i) {
        size_t best = 0u;
        double best_p = proba[i * m->n_classes];
        for (size_t k = 1u; k < m->n_classes; ++k) {
            if (proba[i * m->n_classes + k] > best_p) {
                best_p = proba[i * m->n_classes + k];
                best = k;
            }
        }
        y_out[i] = m->classes[best];
    }
    free(proba);
    return CRATER_OK;
}

/* =========================================================================
 * Sparse LinearSVC & LinearSVR (LIBLINEAR Sparse Dual Coordinate Descent)
 * ========================================================================= */
static CraterStatus csr_dcd_binary_svc(const CraterCsrMatrix *X,
                                       const int8_t *y_bin,
                                       const double *eff_w, double C,
                                       CraterSvmLoss loss, bool fit_intercept,
                                       double tol, size_t max_iter,
                                       uint64_t seed, double *w_out,
                                       double *b_out) {
    size_t n = X->n_rows;
    size_t p = X->n_cols;
    double *alpha = (double *)calloc(n, sizeof(double));
    double *QD = (double *)malloc(n * sizeof(double));
    double *diag = (double *)malloc(n * sizeof(double));
    double *upper = (double *)malloc(n * sizeof(double));
    size_t *perm = (size_t *)malloc(n * sizeof(size_t));
    if (!alpha || !QD || !diag || !upper || !perm) {
        free(alpha);
        free(QD);
        free(diag);
        free(upper);
        free(perm);
        return CRATER_ERR_OOM;
    }

    memset(w_out, 0, p * sizeof(double));
    double b = 0.0;
    double b_sq = fit_intercept ? 1.0 : 0.0;
    for (size_t i = 0u; i < n; ++i) {
        double sw = eff_w ? eff_w[i] : 1.0;
        double Ci = C * sw;
        if (loss == CRATER_SVM_LOSS_L2) {
            diag[i] = (Ci > 0.0) ? (0.5 / Ci) : 1e30;
            upper[i] = DBL_MAX;
        } else {
            diag[i] = 0.0;
            upper[i] = Ci;
        }
        double norm2 = b_sq;
        for (size_t k = X->indptr[i]; k < X->indptr[i + 1u]; ++k) {
            norm2 += X->data[k] * X->data[k];
        }
        QD[i] = norm2 + diag[i];
        perm[i] = i;
    }

    CraterRng rng;
    crater_rng_seed(&rng, seed ? seed : 42u);
    size_t active = n;
    double PGmax_old = DBL_MAX;
    double PGmin_old = -DBL_MAX;

    for (size_t iter = 0u; iter < max_iter; ++iter) {
        double PGmax_new = -DBL_MAX;
        double PGmin_new = DBL_MAX;

        for (size_t i = 0u; i < active; ++i) {
            size_t j = i + (size_t)(crater_rng_u64(&rng) % (active - i));
            size_t tmp = perm[i];
            perm[i] = perm[j];
            perm[j] = tmp;
        }

        for (size_t s_idx = 0u; s_idx < active; ++s_idx) {
            size_t i = perm[s_idx];
            if (eff_w && eff_w[i] <= 0.0) {
                continue;
            }
            double yi = (double)y_bin[i];
            size_t start = X->indptr[i];
            size_t end = X->indptr[i + 1u];
            double dot = fit_intercept ? b : 0.0;
            for (size_t k = start; k < end; ++k) {
                dot += w_out[X->indices[k]] * X->data[k];
            }
            double G = yi * dot - 1.0 + diag[i] * alpha[i];
            double PG = 0.0;
            if (alpha[i] == 0.0) {
                if (G > PGmax_old) {
                    --active;
                    size_t tmp = perm[s_idx];
                    perm[s_idx] = perm[active];
                    perm[active] = tmp;
                    --s_idx;
                    continue;
                } else if (G < 0.0) {
                    PG = G;
                }
            } else if (alpha[i] == upper[i]) {
                if (G < PGmin_old) {
                    --active;
                    size_t tmp = perm[s_idx];
                    perm[s_idx] = perm[active];
                    perm[active] = tmp;
                    --s_idx;
                    continue;
                } else if (G > 0.0) {
                    PG = G;
                }
            } else {
                PG = G;
            }
            if (PG > PGmax_new) {
                PGmax_new = PG;
            }
            if (PG < PGmin_new) {
                PGmin_new = PG;
            }
            if (fabs(PG) > 1e-12 && QD[i] > 0.0) {
                double alpha_old = alpha[i];
                double alpha_new = alpha_old - G / QD[i];
                if (alpha_new < 0.0) {
                    alpha_new = 0.0;
                } else if (alpha_new > upper[i]) {
                    alpha_new = upper[i];
                }
                double d = (alpha_new - alpha_old) * yi;
                if (d != 0.0) {
                    alpha[i] = alpha_new;
                    for (size_t k = start; k < end; ++k) {
                        w_out[X->indices[k]] += d * X->data[k];
                    }
                    if (fit_intercept) {
                        b += d;
                    }
                }
            }
        }

        if (PGmax_new - PGmin_new <= tol) {
            if (active == n) {
                break;
            }
            active = n;
            PGmax_old = DBL_MAX;
            PGmin_old = -DBL_MAX;
        } else {
            PGmax_old = PGmax_new > 0.0 ? PGmax_new : DBL_MAX;
            PGmin_old = PGmin_new < 0.0 ? PGmin_new : -DBL_MAX;
        }
    }

    *b_out = fit_intercept ? b : 0.0;
    free(alpha);
    free(QD);
    free(diag);
    free(upper);
    free(perm);
    return CRATER_OK;
}

CraterStatus crater_linear_svc_fit_csr(CraterLinearSVC *m,
                                       const CraterCsrMatrix *X,
                                       const int64_t *y,
                                       const double *sample_weight) {
    if (!m || !X || !y || m->C <= 0.0) {
        return crater_set_last_error(CRATER_ERR_INVALID_ARG,
                                     "crater_linear_svc_fit_csr: invalid arg");
    }
    CraterStatus st = crater_csr_validate(X);
    if (st != CRATER_OK) {
        return st;
    }
    size_t n = X->n_rows;
    size_t p = X->n_cols;
    st = crater_validate_sample_weight(sample_weight, n, NULL);
    if (st != CRATER_OK) {
        return st;
    }

    int64_t *classes = NULL;
    size_t K = extract_classes_sparse(y, n, &classes);
    if (K < 2u) {
        crater_aligned_free(classes);
        return crater_set_last_error(
            CRATER_ERR_INVALID_ARG,
            "crater_linear_svc_fit_csr: need at least 2 classes");
    }

    int64_t *y_idx_svc = (int64_t *)malloc(n * sizeof(int64_t));
    if (!y_idx_svc) {
        crater_aligned_free(classes);
        return CRATER_ERR_OOM;
    }
    for (size_t i = 0u; i < n; ++i) {
        y_idx_svc[i] = (int64_t)find_class_sparse(classes, K, y[i]);
    }
    double *eff_w = NULL;
    if (sample_weight || m->class_weight_balanced) {
        st = crater_compute_clf_weights(y_idx_svc, n, K, sample_weight,
                                        m->class_weight_balanced, &eff_w);
        if (st != CRATER_OK) {
            free(y_idx_svc);
            crater_aligned_free(classes);
            return st;
        }
    }

    double C = m->C;
    CraterSvmLoss loss = m->loss;
    bool fi = m->fit_intercept;
    double tol = m->tol > 0.0 ? m->tol : 1e-4;
    size_t max_iter = m->max_iter > 0u ? m->max_iter : 1000u;
    uint64_t seed = m->seed;
    bool balanced = m->class_weight_balanced;

    crater_linear_svc_destroy(m);
    m->C = C;
    m->loss = loss;
    m->fit_intercept = fi;
    m->tol = tol;
    m->max_iter = max_iter;
    m->seed = seed;
    m->class_weight_balanced = balanced;
    m->n_features = p;
    m->n_classes = K;
    m->classes = classes;

    size_t n_models = (K == 2u) ? 1u : K;
    m->coef = (double *)crater_aligned_calloc(CRATER_SIMD_ALIGN, n_models * p,
                                              sizeof(double));
    m->intercept = (double *)crater_aligned_calloc(CRATER_SIMD_ALIGN, n_models,
                                                   sizeof(double));
    int8_t *y_bin = (int8_t *)malloc(n * sizeof(int8_t));
    if (!m->coef || !m->intercept || !y_bin) {
        free(y_bin);
        crater_aligned_free(eff_w);
        free(y_idx_svc);
        crater_linear_svc_destroy(m);
        return CRATER_ERR_OOM;
    }

    for (size_t k = 0u; k < n_models; ++k) {
        int64_t pos_class = (K == 2u) ? 1 : (int64_t)k;
        for (size_t i = 0u; i < n; ++i) {
            y_bin[i] = (y_idx_svc[i] == pos_class) ? 1 : -1;
        }
        st = csr_dcd_binary_svc(X, y_bin, eff_w, C, loss, fi, tol, max_iter,
                                seed + k * 997u, m->coef + k * p,
                                &m->intercept[k]);
        if (st != CRATER_OK) {
            free(y_bin);
            crater_aligned_free(eff_w);
            free(y_idx_svc);
            crater_linear_svc_destroy(m);
            return st;
        }
    }

    m->fitted = true;
    free(y_bin);
    crater_aligned_free(eff_w);
    free(y_idx_svc);
    return CRATER_OK;
}

CraterStatus crater_linear_svc_decision_function_csr(
    const CraterLinearSVC *m, const CraterCsrMatrix *X, double *scores_out) {
    if (!m || !m->fitted) {
        return m ? CRATER_ERR_NOT_FITTED : CRATER_ERR_INVALID_ARG;
    }
    CraterStatus st = crater_csr_validate(X);
    if (st != CRATER_OK || !scores_out) {
        return st != CRATER_OK ? st : CRATER_ERR_INVALID_ARG;
    }
    if (X->n_cols != m->n_features) {
        return crater_set_last_error(
            CRATER_ERR_SHAPE,
            "crater_linear_svc_decision_function_csr: dim");
    }
    size_t n = X->n_rows;
    if (m->n_classes == 2u) {
        crater_csr_dgemv(1.0, X, m->coef, 0.0, scores_out);
        for (size_t i = 0u; i < n; ++i) {
            scores_out[i] += m->intercept[0];
        }
    } else {
        double *col = (double *)malloc(n * sizeof(double));
        if (!col) {
            return CRATER_ERR_OOM;
        }
        for (size_t k = 0u; k < m->n_classes; ++k) {
            crater_csr_dgemv(1.0, X, m->coef + k * m->n_features, 0.0, col);
            for (size_t i = 0u; i < n; ++i) {
                scores_out[i * m->n_classes + k] = col[i] + m->intercept[k];
            }
        }
        free(col);
    }
    return CRATER_OK;
}

CraterStatus crater_linear_svc_predict_csr(const CraterLinearSVC *m,
                                           const CraterCsrMatrix *X,
                                           int64_t *y_out) {
    if (!m || !m->fitted || !X || !y_out) {
        return m && !m->fitted ? CRATER_ERR_NOT_FITTED : CRATER_ERR_INVALID_ARG;
    }
    size_t n_cols_out = (m->n_classes == 2u) ? 1u : m->n_classes;
    double *scores = (double *)malloc(X->n_rows * n_cols_out * sizeof(double));
    if (!scores) {
        return CRATER_ERR_OOM;
    }
    CraterStatus st = crater_linear_svc_decision_function_csr(m, X, scores);
    if (st != CRATER_OK) {
        free(scores);
        return st;
    }
    if (m->n_classes == 2u) {
        for (size_t i = 0u; i < X->n_rows; ++i) {
            y_out[i] = (scores[i] >= 0.0) ? m->classes[1] : m->classes[0];
        }
    } else {
        for (size_t i = 0u; i < X->n_rows; ++i) {
            size_t best = 0u;
            double best_s = scores[i * m->n_classes];
            for (size_t k = 1u; k < m->n_classes; ++k) {
                if (scores[i * m->n_classes + k] > best_s) {
                    best_s = scores[i * m->n_classes + k];
                    best = k;
                }
            }
            y_out[i] = m->classes[best];
        }
    }
    free(scores);
    return CRATER_OK;
}

CraterStatus crater_linear_svr_fit_csr(CraterLinearSVR *m,
                                       const CraterCsrMatrix *X,
                                       const double *y,
                                       const double *sample_weight) {
    if (!m || !X || !y || m->C <= 0.0 || m->epsilon < 0.0) {
        return crater_set_last_error(CRATER_ERR_INVALID_ARG,
                                     "crater_linear_svr_fit_csr: invalid arg");
    }
    CraterStatus st = crater_csr_validate(X);
    if (st != CRATER_OK) {
        return st;
    }
    size_t n = X->n_rows;
    size_t p = X->n_cols;
    st = crater_validate_sample_weight(sample_weight, n, NULL);
    if (st != CRATER_OK) {
        return st;
    }

    double C = m->C;
    double eps = m->epsilon;
    CraterSvmLoss loss = m->loss;
    bool fi = m->fit_intercept;
    double tol = m->tol > 0.0 ? m->tol : 1e-4;
    size_t max_iter = m->max_iter > 0u ? m->max_iter : 1000u;
    uint64_t seed = m->seed;

    crater_linear_svr_destroy(m);
    m->C = C;
    m->epsilon = eps;
    m->loss = loss;
    m->fit_intercept = fi;
    m->tol = tol;
    m->max_iter = max_iter;
    m->seed = seed;
    m->n_features = p;
    m->coef = (double *)crater_aligned_calloc(CRATER_SIMD_ALIGN, p,
                                              sizeof(double));
    double *beta = (double *)calloc(n, sizeof(double));
    double *QD = (double *)malloc(n * sizeof(double));
    double *lambda = (double *)malloc(n * sizeof(double));
    double *upper = (double *)malloc(n * sizeof(double));
    size_t *perm = (size_t *)malloc(n * sizeof(size_t));
    if (!m->coef || !beta || !QD || !lambda || !upper || !perm) {
        free(beta);
        free(QD);
        free(lambda);
        free(upper);
        free(perm);
        crater_linear_svr_destroy(m);
        return CRATER_ERR_OOM;
    }

    double b = 0.0;
    double b_sq = fi ? 1.0 : 0.0;
    for (size_t i = 0u; i < n; ++i) {
        double sw = sample_weight ? sample_weight[i] : 1.0;
        double Ci = C * sw;
        if (loss == CRATER_SVM_LOSS_L2) {
            lambda[i] = (Ci > 0.0) ? (0.5 / Ci) : 1e30;
            upper[i] = DBL_MAX;
        } else {
            lambda[i] = 0.0;
            upper[i] = Ci;
        }
        double norm2 = b_sq;
        for (size_t k = X->indptr[i]; k < X->indptr[i + 1u]; ++k) {
            norm2 += X->data[k] * X->data[k];
        }
        QD[i] = norm2 + lambda[i];
        perm[i] = i;
    }

    CraterRng rng;
    crater_rng_seed(&rng, seed ? seed : 42u);
    for (size_t iter = 0u; iter < max_iter; ++iter) {
        double Gmax_new = 0.0;
        for (size_t i = 0u; i < n; ++i) {
            size_t j = i + (size_t)(crater_rng_u64(&rng) % (n - i));
            size_t tmp = perm[i];
            perm[i] = perm[j];
            perm[j] = tmp;
        }
        for (size_t s_idx = 0u; s_idx < n; ++s_idx) {
            size_t i = perm[s_idx];
            if (sample_weight && sample_weight[i] <= 0.0) {
                continue;
            }
            size_t start = X->indptr[i];
            size_t end = X->indptr[i + 1u];
            double dot = fi ? b : 0.0;
            for (size_t k = start; k < end; ++k) {
                dot += m->coef[X->indices[k]] * X->data[k];
            }
            double G = dot - y[i] + lambda[i] * beta[i];
            double Gp = G + eps;
            double Gn = G - eps;
            double violation = 0.0;
            double d = 0.0;
            if (beta[i] == 0.0) {
                if (Gp < 0.0) {
                    violation = -Gp;
                } else if (Gn > 0.0) {
                    violation = Gn;
                }
            } else if (beta[i] >= upper[i]) {
                if (Gp > 0.0) {
                    violation = Gp;
                }
            } else if (beta[i] <= -upper[i]) {
                if (Gn < 0.0) {
                    violation = -Gn;
                }
            } else {
                violation = (beta[i] > 0.0) ? fabs(Gp) : fabs(Gn);
            }
            if (violation > Gmax_new) {
                Gmax_new = violation;
            }
            if (QD[i] <= 0.0) {
                continue;
            }
            double H = QD[i];
            if (Gp < H * beta[i]) {
                d = -Gp / H;
            } else if (Gn > H * beta[i]) {
                d = -Gn / H;
            } else {
                d = -beta[i];
            }
            if (fabs(d) < 1e-12) {
                continue;
            }
            double beta_old = beta[i];
            double beta_new = beta_old + d;
            if (beta_new > upper[i]) {
                beta_new = upper[i];
            } else if (beta_new < -upper[i]) {
                beta_new = -upper[i];
            }
            d = beta_new - beta_old;
            if (d != 0.0) {
                beta[i] = beta_new;
                for (size_t k = start; k < end; ++k) {
                    m->coef[X->indices[k]] += d * X->data[k];
                }
                if (fi) {
                    b += d;
                }
            }
        }
        if (Gmax_new <= tol) {
            break;
        }
    }

    m->intercept = fi ? b : 0.0;
    m->fitted = true;
    free(beta);
    free(QD);
    free(lambda);
    free(upper);
    free(perm);
    return CRATER_OK;
}

CraterStatus crater_linear_svr_predict_csr(const CraterLinearSVR *m,
                                           const CraterCsrMatrix *X,
                                           double *y_out) {
    if (!m || !m->fitted) {
        return m ? CRATER_ERR_NOT_FITTED : CRATER_ERR_INVALID_ARG;
    }
    return csr_linear_predict_common(m->coef, m->intercept, m->n_features, X,
                                     y_out);
}
