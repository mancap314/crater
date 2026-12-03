#include "crater/svm.h"
#include "crater/math.h"
#include "crater/preprocess.h"

#include <float.h>
#include <math.h>
#include <stdatomic.h>
#include <stdlib.h>
#include <string.h>

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
#include <immintrin.h>
#define CRATER_LSVM_CAN_AVX2 1
static inline bool lsvm_has_avx2_fma(void) {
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

__attribute__((target("avx2,fma")))
static double svm_dot_avx2(size_t n, const double *CRATER_RESTRICT a,
                           const double *CRATER_RESTRICT b) {
    size_t i = 0u;
    __m256d s0 = _mm256_setzero_pd();
    __m256d s1 = _mm256_setzero_pd();
    for (; i + 8u <= n; i += 8u) {
        s0 = _mm256_fmadd_pd(_mm256_loadu_pd(a + i), _mm256_loadu_pd(b + i), s0);
        s1 = _mm256_fmadd_pd(_mm256_loadu_pd(a + i + 4u),
                             _mm256_loadu_pd(b + i + 4u), s1);
    }
    s0 = _mm256_add_pd(s0, s1);
    for (; i + 4u <= n; i += 4u) {
        s0 = _mm256_fmadd_pd(_mm256_loadu_pd(a + i), _mm256_loadu_pd(b + i), s0);
    }
    __m128d lo = _mm256_castpd256_pd128(s0);
    __m128d hi = _mm256_extractf128_pd(s0, 1);
    lo = _mm_add_pd(lo, hi);
    double sum = _mm_cvtsd_f64(_mm_add_sd(lo, _mm_unpackhi_pd(lo, lo)));
    for (; i < n; ++i) {
        sum += a[i] * b[i];
    }
    return sum;
}

__attribute__((target("avx2,fma")))
static void svm_axpy_avx2(size_t n, double alpha,
                          const double *CRATER_RESTRICT x,
                          double *CRATER_RESTRICT y) {
    size_t i = 0u;
    __m256d va = _mm256_set1_pd(alpha);
    for (; i + 8u <= n; i += 8u) {
        _mm256_storeu_pd(y + i, _mm256_fmadd_pd(va, _mm256_loadu_pd(x + i),
                                                _mm256_loadu_pd(y + i)));
        _mm256_storeu_pd(
            y + i + 4u,
            _mm256_fmadd_pd(va, _mm256_loadu_pd(x + i + 4u),
                            _mm256_loadu_pd(y + i + 4u)));
    }
    for (; i + 4u <= n; i += 4u) {
        _mm256_storeu_pd(y + i, _mm256_fmadd_pd(va, _mm256_loadu_pd(x + i),
                                                _mm256_loadu_pd(y + i)));
    }
    for (; i < n; ++i) {
        y[i] += alpha * x[i];
    }
}
#else
#define CRATER_LSVM_CAN_AVX2 0
#endif

static inline double svm_dot_inline(size_t n, const double *a, const double *b) {
#if CRATER_LSVM_CAN_AVX2
    if (lsvm_has_avx2_fma()) {
        return svm_dot_avx2(n, a, b);
    }
#endif
    double s = 0.0;
    for (size_t i = 0u; i < n; ++i) {
        s += a[i] * b[i];
    }
    return s;
}

static inline void svm_axpy_inline(size_t n, double alpha, const double *x,
                                   double *y) {
#if CRATER_LSVM_CAN_AVX2
    if (lsvm_has_avx2_fma()) {
        svm_axpy_avx2(n, alpha, x, y);
        return;
    }
#endif
    for (size_t i = 0u; i < n; ++i) {
        y[i] += alpha * x[i];
    }
}

static inline size_t fast_rng_range(CraterRng *rng, size_t bound) {
    uint64_t r = crater_rng_u64(rng) >> 32u;
    return (size_t)((r * (uint64_t)bound) >> 32u);
}

/* =========================================================================
 * LIBLINEAR Dual Coordinate Descent (L1/L2-loss Linear SVC)
 * ========================================================================= */
static CraterStatus solve_linear_svc_binary(const CraterMatrixView *X,
                                            const double *y_pm1,
                                            const double *sample_weight,
                                            double C, CraterSvmLoss loss,
                                            bool fit_intercept, double tol,
                                            size_t max_iter, uint64_t seed,
                                            double *w_out, double *b_out) {
    size_t n = X->n_rows, p = X->n_cols;
    double *alpha =
        (double *)crater_aligned_calloc(CRATER_SIMD_ALIGN, n, sizeof(double));
    double *qd =
        (double *)crater_aligned_alloc(CRATER_SIMD_ALIGN, n * sizeof(double));
    double *diag_v =
        (double *)crater_aligned_alloc(CRATER_SIMD_ALIGN, n * sizeof(double));
    double *upper_v =
        (double *)crater_aligned_alloc(CRATER_SIMD_ALIGN, n * sizeof(double));
    size_t *index = (size_t *)malloc(n * sizeof(size_t));
    if (!alpha || !qd || !diag_v || !upper_v || !index) {
        crater_aligned_free(alpha);
        crater_aligned_free(qd);
        crater_aligned_free(diag_v);
        crater_aligned_free(upper_v);
        free(index);
        return CRATER_ERR_OOM;
    }

    double bias_sq = fit_intercept ? 1.0 : 0.0;
    size_t n_act = 0u;
    for (size_t i = 0u; i < n; ++i) {
        double wi = sample_weight ? sample_weight[i] : 1.0;
        if (wi <= 0.0) {
            diag_v[i] = 0.0;
            upper_v[i] = 0.0;
            qd[i] = 1.0;
            continue;
        }
        double Ci = C * wi;
        diag_v[i] = (loss == CRATER_SVM_LOSS_L2) ? (0.5 / Ci) : 0.0;
        upper_v[i] = (loss == CRATER_SVM_LOSS_L2) ? DBL_MAX : Ci;
        qd[i] = crater_dnrm2_sq(p, X->data + i * X->stride) + bias_sq + diag_v[i];
        index[n_act++] = i;
    }

    memset(w_out, 0, p * sizeof(double));
    double b = 0.0;
    CraterRng rng;
    crater_rng_seed(&rng, seed);

    size_t active_size = n_act;
    double PGmax_old = DBL_MAX;
    double PGmin_old = -DBL_MAX;

    for (size_t iter = 0u; iter < max_iter && n_act > 0u; ++iter) {
        double PGmax_new = -DBL_MAX;
        double PGmin_new = DBL_MAX;

        /* Fast division-free Fisher-Yates shuffle on active set */
        for (size_t i = 0u; i < active_size; ++i) {
            size_t j = i + fast_rng_range(&rng, active_size - i);
            size_t tmp = index[i];
            index[i] = index[j];
            index[j] = tmp;
        }

        for (size_t s = 0u; s < active_size; ++s) {
            size_t i = index[s];
            const double *xi = X->data + i * X->stride;
            double yi = y_pm1[i];
            double G = yi * (svm_dot_inline(p, w_out, xi) + b) - 1.0 +
                       diag_v[i] * alpha[i];

            double PG = 0.0;
            if (alpha[i] == 0.0) {
                if (G > PGmax_old) {
                    active_size--;
                    size_t tmp = index[s];
                    index[s] = index[active_size];
                    index[active_size] = tmp;
                    s--;
                    continue;
                } else if (G < 0.0) {
                    PG = G;
                }
            } else if (alpha[i] == upper_v[i]) {
                if (G < PGmin_old) {
                    active_size--;
                    size_t tmp = index[s];
                    index[s] = index[active_size];
                    index[active_size] = tmp;
                    s--;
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

            if (fabs(PG) > 1e-12 && qd[i] > 0.0) {
                double alpha_old = alpha[i];
                double alpha_new = alpha_old - G / qd[i];
                if (alpha_new < 0.0) {
                    alpha_new = 0.0;
                } else if (alpha_new > upper_v[i]) {
                    alpha_new = upper_v[i];
                }
                double d = (alpha_new - alpha_old) * yi;
                if (d != 0.0) {
                    alpha[i] = alpha_new;
                    svm_axpy_inline(p, d, xi, w_out);
                    if (fit_intercept) {
                        b += d;
                    }
                }
            }
        }

        if (PGmax_new - PGmin_new <= tol) {
            if (active_size == n_act) {
                break;
            }
            active_size = n_act;
            PGmax_old = DBL_MAX;
            PGmin_old = -DBL_MAX;
            continue;
        }
        PGmax_old = PGmax_new > 0.0 ? PGmax_new : DBL_MAX;
        PGmin_old = PGmin_new < 0.0 ? PGmin_new : -DBL_MAX;
    }

    *b_out = b;
    crater_aligned_free(alpha);
    crater_aligned_free(qd);
    crater_aligned_free(diag_v);
    crater_aligned_free(upper_v);
    free(index);
    return CRATER_OK;
}

void crater_linear_svc_init(CraterLinearSVC *m, double C, CraterSvmLoss loss,
                            bool fit_intercept, double tol, size_t max_iter,
                            uint64_t seed) {
    memset(m, 0, sizeof(*m));
    m->C = C > 0.0 ? C : 1.0;
    m->loss = loss;
    m->fit_intercept = fit_intercept;
    m->tol = tol > 0.0 ? tol : 1e-4;
    m->max_iter = max_iter > 0u ? max_iter : 1000u;
    m->seed = seed;
}

void crater_linear_svc_set_balanced(CraterLinearSVC *m, bool balanced) {
    if (m) {
        m->class_weight_balanced = balanced;
    }
}

void crater_linear_svc_destroy(CraterLinearSVC *m) {
    if (!m) {
        return;
    }
    crater_aligned_free(m->classes);
    crater_aligned_free(m->coef);
    crater_aligned_free(m->intercept);
    memset(m, 0, sizeof(*m));
}

CraterStatus crater_linear_svc_fit(CraterLinearSVC *m,
                                   const CraterMatrixView *X,
                                   const int64_t *y,
                                   const double *sample_weight) {
    if (!m || !X || !X->data || !y || X->n_rows == 0u || X->n_cols == 0u ||
        !(m->C > 0.0)) {
        return CRATER_ERR_INVALID_ARG;
    }
    double C = m->C, tol = m->tol;
    CraterSvmLoss loss = m->loss;
    bool fi = m->fit_intercept, balanced = m->class_weight_balanced;
    size_t max_iter = m->max_iter;
    uint64_t seed = m->seed;
    crater_linear_svc_destroy(m);
    m->C = C;
    m->loss = loss;
    m->fit_intercept = fi;
    m->tol = tol;
    m->max_iter = max_iter;
    m->seed = seed;
    m->class_weight_balanced = balanced;

    CraterLabelEncoder le;
    crater_label_encoder_init(&le);
    CraterStatus st = crater_label_encoder_fit(&le, y, X->n_rows);
    if (st != CRATER_OK || le.n_classes < 2u) {
        crater_label_encoder_destroy(&le);
        return st != CRATER_OK ? st : CRATER_ERR_INVALID_ARG;
    }

    size_t n = X->n_rows, p = X->n_cols, k = le.n_classes;
    int64_t *y_idx = (int64_t *)malloc(n * sizeof(int64_t));
    if (!y_idx) {
        crater_label_encoder_destroy(&le);
        return CRATER_ERR_OOM;
    }
    crater_label_encoder_transform(&le, y, n, y_idx);
    double *eff_w = NULL;
    st = crater_compute_clf_weights(y_idx, n, k, sample_weight, balanced, &eff_w);
    free(y_idx);
    if (st != CRATER_OK) {
        crater_label_encoder_destroy(&le);
        return st;
    }

    size_t n_models = (k == 2u) ? 1u : k;
    m->n_features = p;
    m->n_classes = k;
    m->classes = (int64_t *)crater_aligned_alloc(CRATER_SIMD_ALIGN,
                                                 k * sizeof(int64_t));
    m->coef = (double *)crater_aligned_calloc(CRATER_SIMD_ALIGN, n_models * p,
                                              sizeof(double));
    m->intercept = (double *)crater_aligned_calloc(CRATER_SIMD_ALIGN, n_models,
                                                   sizeof(double));
    double *y_pm1 =
        (double *)crater_aligned_alloc(CRATER_SIMD_ALIGN, n * sizeof(double));
    if (!m->classes || !m->coef || !m->intercept || !y_pm1) {
        crater_aligned_free(eff_w);
        crater_aligned_free(y_pm1);
        crater_label_encoder_destroy(&le);
        crater_linear_svc_destroy(m);
        return CRATER_ERR_OOM;
    }
    memcpy(m->classes, le.classes, k * sizeof(int64_t));
    crater_label_encoder_destroy(&le);

    if (k == 2u) {
        for (size_t i = 0u; i < n; ++i) {
            y_pm1[i] = (y[i] == m->classes[1]) ? 1.0 : -1.0;
        }
        st = solve_linear_svc_binary(X, y_pm1, eff_w, C, loss, fi, tol,
                                     max_iter, seed, m->coef, &m->intercept[0]);
    } else {
        for (size_t c = 0u; c < k; ++c) {
            for (size_t i = 0u; i < n; ++i) {
                y_pm1[i] = (y[i] == m->classes[c]) ? 1.0 : -1.0;
            }
            st = solve_linear_svc_binary(X, y_pm1, eff_w, C, loss, fi, tol,
                                         max_iter, seed + (uint64_t)c,
                                         m->coef + c * p, &m->intercept[c]);
            if (st != CRATER_OK) {
                break;
            }
        }
    }

    crater_aligned_free(eff_w);
    crater_aligned_free(y_pm1);
    if (st == CRATER_OK) {
        m->fitted = true;
    } else {
        crater_linear_svc_destroy(m);
    }
    return st;
}

CraterStatus crater_linear_svc_decision_function(const CraterLinearSVC *m,
                                                 const CraterMatrixView *X,
                                                 double *scores_out) {
    if (!m || !X || !X->data || !scores_out) {
        return CRATER_ERR_INVALID_ARG;
    }
    if (!m->fitted) {
        return CRATER_ERR_NOT_FITTED;
    }
    if (X->n_cols != m->n_features) {
        return CRATER_ERR_SHAPE;
    }
    size_t n = X->n_rows, p = m->n_features, k = m->n_classes;
    if (k == 2u) {
        crater_dgemv(false, n, p, 1.0, X->data, X->stride, m->coef, 0.0,
                     scores_out);
        for (size_t i = 0u; i < n; ++i) {
            scores_out[i] += m->intercept[0];
        }
    } else {
        crater_dgemm(false, true, n, k, p, 1.0, X->data, X->stride, m->coef, p,
                     0.0, scores_out, k);
        for (size_t i = 0u; i < n; ++i) {
            for (size_t c = 0u; c < k; ++c) {
                scores_out[i * k + c] += m->intercept[c];
            }
        }
    }
    return CRATER_OK;
}

CraterStatus crater_linear_svc_predict(const CraterLinearSVC *m,
                                       const CraterMatrixView *X,
                                       int64_t *y_out) {
    if (!m || !X || !y_out) {
        return CRATER_ERR_INVALID_ARG;
    }
    if (!m->fitted) {
        return CRATER_ERR_NOT_FITTED;
    }
    size_t n = X->n_rows, k = m->n_classes;
    size_t n_cols = (k == 2u) ? 1u : k;
    double *scores = (double *)crater_aligned_alloc(
        CRATER_SIMD_ALIGN, n * n_cols * sizeof(double));
    if (!scores) {
        return CRATER_ERR_OOM;
    }
    CraterStatus st = crater_linear_svc_decision_function(m, X, scores);
    if (st == CRATER_OK) {
        if (k == 2u) {
            for (size_t i = 0u; i < n; ++i) {
                y_out[i] = scores[i] >= 0.0 ? m->classes[1] : m->classes[0];
            }
        } else {
            for (size_t i = 0u; i < n; ++i) {
                size_t best = 0u;
                double best_s = scores[i * k];
                for (size_t c = 1u; c < k; ++c) {
                    if (scores[i * k + c] > best_s) {
                        best_s = scores[i * k + c];
                        best = c;
                    }
                }
                y_out[i] = m->classes[best];
            }
        }
    }
    crater_aligned_free(scores);
    return st;
}

CraterStatus crater_linear_svc_save(const CraterLinearSVC *m, CraterWriter *w) {
    if (!m || !w || !m->fitted) {
        return CRATER_ERR_INVALID_ARG;
    }
    size_t n_models = (m->n_classes == 2u) ? 1u : m->n_classes;
    crater_writer_begin_model(w, CRATER_MODEL_LINEAR_SVC);
    crater_write_f64(w, m->C);
    crater_write_u32(w, (uint32_t)m->loss);
    crater_write_u8(w, m->fit_intercept ? 1u : 0u);
    crater_write_u64(w, (uint64_t)m->n_features);
    crater_write_i64_array(w, m->classes, m->n_classes);
    crater_write_f64_array(w, m->coef, n_models * m->n_features);
    crater_write_f64_array(w, m->intercept, n_models);
    return crater_writer_finish_model(w);
}

CraterStatus crater_linear_svc_load(CraterLinearSVC *m, CraterReader *r) {
    if (!m || !r) {
        return CRATER_ERR_INVALID_ARG;
    }
    CraterStatus st =
        crater_reader_verify_model(r, CRATER_MODEL_LINEAR_SVC, NULL);
    if (st != CRATER_OK) {
        return st;
    }
    crater_linear_svc_destroy(m);
    m->C = crater_read_f64(r);
    m->loss = (CraterSvmLoss)crater_read_u32(r);
    m->fit_intercept = crater_read_u8(r) != 0u;
    m->n_features = (size_t)crater_read_u64(r);
    m->tol = 1e-4;
    m->max_iter = 1000u;
    size_t nc = 0u, ni = 0u;
    st = crater_read_i64_array_alloc(r, &m->classes, &m->n_classes);
    if (st == CRATER_OK) {
        st = crater_read_f64_array_alloc(r, &m->coef, &nc);
    }
    if (st == CRATER_OK) {
        st = crater_read_f64_array_alloc(r, &m->intercept, &ni);
    }
    if (st != CRATER_OK) {
        crater_linear_svc_destroy(m);
        return st;
    }
    m->fitted = true;
    return CRATER_OK;
}

/* =========================================================================
 * LIBLINEAR Dual Coordinate Descent (L1/L2-loss Linear SVR)
 * ========================================================================= */
void crater_linear_svr_init(CraterLinearSVR *m, double C, double epsilon,
                            CraterSvmLoss loss, bool fit_intercept, double tol,
                            size_t max_iter, uint64_t seed) {
    memset(m, 0, sizeof(*m));
    m->C = C > 0.0 ? C : 1.0;
    m->epsilon = epsilon >= 0.0 ? epsilon : 0.0;
    m->loss = loss;
    m->fit_intercept = fit_intercept;
    m->tol = tol > 0.0 ? tol : 1e-4;
    m->max_iter = max_iter > 0u ? max_iter : 1000u;
    m->seed = seed;
}

void crater_linear_svr_destroy(CraterLinearSVR *m) {
    if (!m) {
        return;
    }
    crater_aligned_free(m->coef);
    memset(m, 0, sizeof(*m));
}

CraterStatus crater_linear_svr_fit(CraterLinearSVR *m,
                                   const CraterMatrixView *X, const double *y,
                                   const double *sample_weight) {
    if (!m || !X || !X->data || !y || X->n_rows == 0u || X->n_cols == 0u ||
        !(m->C > 0.0) || m->epsilon < 0.0) {
        return CRATER_ERR_INVALID_ARG;
    }
    CraterStatus wst =
        crater_validate_sample_weight(sample_weight, X->n_rows, NULL);
    if (wst != CRATER_OK) {
        return wst;
    }
    double C = m->C, eps = m->epsilon, tol = m->tol;
    CraterSvmLoss loss = m->loss;
    bool fi = m->fit_intercept;
    size_t max_iter = m->max_iter;
    uint64_t seed = m->seed;
    crater_linear_svr_destroy(m);
    m->C = C;
    m->epsilon = eps;
    m->loss = loss;
    m->fit_intercept = fi;
    m->tol = tol;
    m->max_iter = max_iter;
    m->seed = seed;

    size_t n = X->n_rows, p = X->n_cols;
    m->n_features = p;
    m->coef = (double *)crater_aligned_calloc(CRATER_SIMD_ALIGN, p, sizeof(double));
    double *beta =
        (double *)crater_aligned_calloc(CRATER_SIMD_ALIGN, n, sizeof(double));
    double *qd =
        (double *)crater_aligned_alloc(CRATER_SIMD_ALIGN, n * sizeof(double));
    double *lam_v =
        (double *)crater_aligned_alloc(CRATER_SIMD_ALIGN, n * sizeof(double));
    double *upper_v =
        (double *)crater_aligned_alloc(CRATER_SIMD_ALIGN, n * sizeof(double));
    size_t *index = (size_t *)malloc(n * sizeof(size_t));
    if (!m->coef || !beta || !qd || !lam_v || !upper_v || !index) {
        crater_aligned_free(beta);
        crater_aligned_free(qd);
        crater_aligned_free(lam_v);
        crater_aligned_free(upper_v);
        free(index);
        crater_linear_svr_destroy(m);
        return CRATER_ERR_OOM;
    }

    double bias_sq = fi ? 1.0 : 0.0;
    size_t n_act = 0u;
    for (size_t i = 0u; i < n; ++i) {
        double wi = sample_weight ? sample_weight[i] : 1.0;
        if (wi <= 0.0) {
            lam_v[i] = 0.0;
            upper_v[i] = 0.0;
            qd[i] = 0.0;
            continue;
        }
        double Ci = C * wi;
        lam_v[i] = (loss == CRATER_SVM_LOSS_L2) ? (0.5 / Ci) : 0.0;
        upper_v[i] = (loss == CRATER_SVM_LOSS_L2) ? DBL_MAX : Ci;
        qd[i] = crater_dnrm2_sq(p, X->data + i * X->stride) + bias_sq + lam_v[i];
        index[n_act++] = i;
    }

    double b = 0.0;
    CraterRng rng;
    crater_rng_seed(&rng, seed);
    double Gmax_init = 0.0;

    for (size_t iter = 0u; iter < max_iter && n_act > 0u; ++iter) {
        crater_rng_shuffle_size(&rng, index, n_act);
        double Gmax_new = 0.0;
        for (size_t s = 0u; s < n_act; ++s) {
            size_t i = index[s];
            const double *xi = X->data + i * X->stride;
            double G =
                -y[i] + lam_v[i] * beta[i] + svm_dot_inline(p, m->coef, xi) + b;
            double H = qd[i];
            double up = upper_v[i];
            if (H <= 0.0) {
                continue;
            }
            double Gp = G + eps;
            double Gn = G - eps;
            double violation = 0.0;
            if (beta[i] == 0.0) {
                if (Gp < 0.0) {
                    violation = -Gp;
                } else if (Gn > 0.0) {
                    violation = Gn;
                }
            } else if (beta[i] >= up) {
                if (Gp > 0.0) {
                    violation = Gp;
                }
            } else if (beta[i] <= -up) {
                if (Gn < 0.0) {
                    violation = -Gn;
                }
            } else if (beta[i] > 0.0) {
                violation = fabs(Gp);
            } else {
                violation = fabs(Gn);
            }
            if (violation > Gmax_new) {
                Gmax_new = violation;
            }

            double d = 0.0;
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
            if (beta_new > up) {
                beta_new = up;
            } else if (beta_new < -up) {
                beta_new = -up;
            }
            d = beta_new - beta_old;
            if (d != 0.0) {
                beta[i] = beta_new;
                svm_axpy_inline(p, d, xi, m->coef);
                if (fi) {
                    b += d;
                }
            }
        }
        if (iter == 0u) {
            Gmax_init = Gmax_new;
        }
        if (Gmax_new <= tol * (Gmax_init > 1.0 ? Gmax_init : 1.0)) {
            break;
        }
    }

    m->intercept = b;
    m->fitted = true;
    crater_aligned_free(beta);
    crater_aligned_free(qd);
    crater_aligned_free(lam_v);
    crater_aligned_free(upper_v);
    free(index);
    return CRATER_OK;
}

CraterStatus crater_linear_svr_predict(const CraterLinearSVR *m,
                                       const CraterMatrixView *X,
                                       double *y_out) {
    if (!m || !X || !X->data || !y_out) {
        return CRATER_ERR_INVALID_ARG;
    }
    if (!m->fitted) {
        return CRATER_ERR_NOT_FITTED;
    }
    if (X->n_cols != m->n_features) {
        return CRATER_ERR_SHAPE;
    }
    crater_dgemv(false, X->n_rows, m->n_features, 1.0, X->data, X->stride,
                 m->coef, 0.0, y_out);
    for (size_t i = 0u; i < X->n_rows; ++i) {
        y_out[i] += m->intercept;
    }
    return CRATER_OK;
}

CraterStatus crater_linear_svr_save(const CraterLinearSVR *m, CraterWriter *w) {
    if (!m || !w || !m->fitted) {
        return CRATER_ERR_INVALID_ARG;
    }
    crater_writer_begin_model(w, CRATER_MODEL_LINEAR_SVR);
    crater_write_f64(w, m->C);
    crater_write_f64(w, m->epsilon);
    crater_write_u32(w, (uint32_t)m->loss);
    crater_write_u8(w, m->fit_intercept ? 1u : 0u);
    crater_write_f64(w, m->intercept);
    crater_write_f64_array(w, m->coef, m->n_features);
    return crater_writer_finish_model(w);
}

CraterStatus crater_linear_svr_load(CraterLinearSVR *m, CraterReader *r) {
    if (!m || !r) {
        return CRATER_ERR_INVALID_ARG;
    }
    CraterStatus st =
        crater_reader_verify_model(r, CRATER_MODEL_LINEAR_SVR, NULL);
    if (st != CRATER_OK) {
        return st;
    }
    crater_linear_svr_destroy(m);
    m->C = crater_read_f64(r);
    m->epsilon = crater_read_f64(r);
    m->loss = (CraterSvmLoss)crater_read_u32(r);
    m->fit_intercept = crater_read_u8(r) != 0u;
    m->intercept = crater_read_f64(r);
    m->tol = 1e-4;
    m->max_iter = 1000u;
    st = crater_read_f64_array_alloc(r, &m->coef, &m->n_features);
    if (st != CRATER_OK) {
        crater_linear_svr_destroy(m);
        return st;
    }
    m->fitted = true;
    return CRATER_OK;
}
