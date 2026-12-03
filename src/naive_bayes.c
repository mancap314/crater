#include "crater/naive_bayes.h"

#include "crater/math.h"
#include "crater/thread_pool.h"

#include <float.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

static int cmp_i64_nb(const void *a, const void *b) {
    int64_t va = *(const int64_t *)a;
    int64_t vb = *(const int64_t *)b;
    return (va > vb) - (va < vb);
}

static size_t extract_classes_nb(const int64_t *y, size_t n,
                                 int64_t **out_classes) {
    int64_t *tmp = (int64_t *)malloc(n * sizeof(int64_t));
    if (!tmp) {
        return 0u;
    }
    memcpy(tmp, y, n * sizeof(int64_t));
    qsort(tmp, n, sizeof(int64_t), cmp_i64_nb);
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

static size_t find_class_nb(const int64_t *classes, size_t k, int64_t val) {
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

static void normalize_log_proba_rows(double *jll, size_t n, size_t K) {
    for (size_t i = 0u; i < n; ++i) {
        double *row = jll + i * K;
        double max_v = row[0];
        for (size_t k = 1u; k < K; ++k) {
            if (row[k] > max_v) {
                max_v = row[k];
            }
        }
        double sum_e = 0.0;
        for (size_t k = 0u; k < K; ++k) {
            sum_e += exp(row[k] - max_v);
        }
        double lse = max_v + log(sum_e);
        for (size_t k = 0u; k < K; ++k) {
            row[k] -= lse;
        }
    }
}

/* =========================================================================
 * Gaussian Naive Bayes
 * ========================================================================= */
void crater_gaussian_nb_init(CraterGaussianNB *m, double var_smoothing) {
    memset(m, 0, sizeof(*m));
    m->var_smoothing = var_smoothing >= 0.0 ? var_smoothing : 1e-9;
}

void crater_gaussian_nb_destroy(CraterGaussianNB *m) {
    if (!m) {
        return;
    }
    crater_aligned_free(m->classes);
    crater_aligned_free(m->class_count);
    crater_aligned_free(m->class_prior);
    crater_aligned_free(m->theta);
    crater_aligned_free(m->var);
    memset(m, 0, sizeof(*m));
}

CraterStatus crater_gaussian_nb_fit(CraterGaussianNB *m,
                                    const CraterMatrixView *X,
                                    const int64_t *y,
                                    const double *sample_weight) {
    if (!m || !X || !X->data || !y || X->n_rows == 0u || X->n_cols == 0u ||
        m->var_smoothing < 0.0) {
        return crater_set_last_error(CRATER_ERR_INVALID_ARG,
                                     "crater_gaussian_nb_fit: invalid arg");
    }
    size_t n = X->n_rows;
    size_t p = X->n_cols;
    double total_w = 0.0;
    CraterStatus st = crater_validate_sample_weight(sample_weight, n, &total_w);
    if (st != CRATER_OK) {
        return st;
    }
    for (size_t i = 0u; i < n; ++i) {
        const double *row = X->data + i * X->stride;
        for (size_t j = 0u; j < p; ++j) {
            if (!isfinite(row[j])) {
                return crater_set_last_error(
                    CRATER_ERR_INVALID_ARG,
                    "crater_gaussian_nb_fit: non-finite X");
            }
        }
    }

    int64_t *classes = NULL;
    size_t K = extract_classes_nb(y, n, &classes);
    if (K == 0u) {
        return CRATER_ERR_OOM;
    }

    double vs = m->var_smoothing;
    crater_gaussian_nb_destroy(m);
    m->var_smoothing = vs;
    m->n_features = p;
    m->n_classes = K;
    m->classes = classes;
    m->class_count = (double *)crater_aligned_calloc(CRATER_SIMD_ALIGN, K,
                                                     sizeof(double));
    m->class_prior = (double *)crater_aligned_calloc(CRATER_SIMD_ALIGN, K,
                                                     sizeof(double));
    m->theta = (double *)crater_aligned_calloc(CRATER_SIMD_ALIGN, K * p,
                                               sizeof(double));
    m->var = (double *)crater_aligned_calloc(CRATER_SIMD_ALIGN, K * p,
                                             sizeof(double));
    double *global_mean = (double *)calloc(p, sizeof(double));
    double *global_var = (double *)calloc(p, sizeof(double));
    if (!m->class_count || !m->class_prior || !m->theta || !m->var ||
        !global_mean || !global_var) {
        free(global_mean);
        free(global_var);
        crater_gaussian_nb_destroy(m);
        return CRATER_ERR_OOM;
    }

    /* Pass 1: weighted sums per class and global */
    for (size_t i = 0u; i < n; ++i) {
        double sw = sample_weight ? sample_weight[i] : 1.0;
        size_t c = find_class_nb(classes, K, y[i]);
        m->class_count[c] += sw;
        const double *row = X->data + i * X->stride;
        double *tc = m->theta + c * p;
        for (size_t j = 0u; j < p; ++j) {
            tc[j] += sw * row[j];
            global_mean[j] += sw * row[j];
        }
    }

    for (size_t j = 0u; j < p; ++j) {
        global_mean[j] /= total_w;
    }
    for (size_t k = 0u; k < K; ++k) {
        m->class_prior[k] = m->class_count[k] / total_w;
        double inv_c = m->class_count[k] > 0.0 ? (1.0 / m->class_count[k]) : 0.0;
        for (size_t j = 0u; j < p; ++j) {
            m->theta[k * p + j] *= inv_c;
        }
    }

    /* Pass 2: weighted variance per class and global */
    for (size_t i = 0u; i < n; ++i) {
        double sw = sample_weight ? sample_weight[i] : 1.0;
        size_t c = find_class_nb(classes, K, y[i]);
        const double *row = X->data + i * X->stride;
        const double *tc = m->theta + c * p;
        double *vc = m->var + c * p;
        for (size_t j = 0u; j < p; ++j) {
            double d = row[j] - tc[j];
            vc[j] += sw * d * d;
            double dg = row[j] - global_mean[j];
            global_var[j] += sw * dg * dg;
        }
    }

    double max_gvar = 0.0;
    for (size_t j = 0u; j < p; ++j) {
        double v = global_var[j] / total_w;
        if (v > max_gvar) {
            max_gvar = v;
        }
    }
    m->epsilon = vs * max_gvar;
    if (m->epsilon == 0.0 && vs > 0.0) {
        m->epsilon = vs;
    }

    for (size_t k = 0u; k < K; ++k) {
        double inv_c = m->class_count[k] > 0.0 ? (1.0 / m->class_count[k]) : 0.0;
        for (size_t j = 0u; j < p; ++j) {
            m->var[k * p + j] = m->var[k * p + j] * inv_c + m->epsilon;
        }
    }

    free(global_mean);
    free(global_var);
    m->fitted = true;
    return CRATER_OK;
}

typedef struct GnbPredCtx {
    const CraterGaussianNB *m;
    const CraterMatrixView *X;
    const double *log_prior_const; /* K: log(prior) - 0.5*sum_j log(2*pi*var) */
    const double *inv_2var;        /* K * p: 0.5 / var */
    double *out;
} GnbPredCtx;

static void gnb_pred_worker(size_t start, size_t end, size_t tid, void *arg) {
    (void)tid;
    GnbPredCtx *c = (GnbPredCtx *)arg;
    const CraterGaussianNB *m = c->m;
    size_t p = m->n_features;
    size_t K = m->n_classes;
    for (size_t i = start; i < end; ++i) {
        const double *row = c->X->data + i * c->X->stride;
        double *out = c->out + i * K;
        for (size_t k = 0u; k < K; ++k) {
            const double *th = m->theta + k * p;
            const double *iv = c->inv_2var + k * p;
            double s = c->log_prior_const[k];
            for (size_t j = 0u; j < p; ++j) {
                double d = row[j] - th[j];
                s -= d * d * iv[j];
            }
            out[k] = s;
        }
    }
}

CraterStatus crater_gaussian_nb_predict_log_proba(const CraterGaussianNB *m,
                                                  const CraterMatrixView *X,
                                                  double *log_proba_out) {
    if (!m || !m->fitted) {
        return m ? CRATER_ERR_NOT_FITTED : CRATER_ERR_INVALID_ARG;
    }
    if (!X || !X->data || !log_proba_out || X->n_rows == 0u) {
        return CRATER_ERR_INVALID_ARG;
    }
    if (X->n_cols != m->n_features) {
        return crater_set_last_error(
            CRATER_ERR_SHAPE,
            "crater_gaussian_nb_predict_log_proba: n_cols mismatch");
    }
    size_t n = X->n_rows;
    size_t p = m->n_features;
    size_t K = m->n_classes;

    double *log_prior_const = (double *)malloc(K * sizeof(double));
    double *inv_2var = (double *)malloc(K * p * sizeof(double));
    if (!log_prior_const || !inv_2var) {
        free(log_prior_const);
        free(inv_2var);
        return CRATER_ERR_OOM;
    }
    const double two_pi = 2.0 * M_PI;
    for (size_t k = 0u; k < K; ++k) {
        double c0 = m->class_prior[k] > 0.0 ? log(m->class_prior[k]) : -1e300;
        double sum_log = 0.0;
        for (size_t j = 0u; j < p; ++j) {
            double v = m->var[k * p + j];
            sum_log += log(two_pi * v);
            inv_2var[k * p + j] = 0.5 / v;
        }
        log_prior_const[k] = c0 - 0.5 * sum_log;
    }

    GnbPredCtx ctx = {m, X, log_prior_const, inv_2var, log_proba_out};
    if (n * K * p >= 65536u && n >= 64u) {
        crater_pool_parallel_for(crater_global_pool(), n, 64u, gnb_pred_worker,
                                 &ctx);
    } else {
        gnb_pred_worker(0u, n, 0u, &ctx);
    }
    normalize_log_proba_rows(log_proba_out, n, K);

    free(log_prior_const);
    free(inv_2var);
    return CRATER_OK;
}

CraterStatus crater_gaussian_nb_predict_proba(const CraterGaussianNB *m,
                                              const CraterMatrixView *X,
                                              double *proba_out) {
    CraterStatus st = crater_gaussian_nb_predict_log_proba(m, X, proba_out);
    if (st != CRATER_OK) {
        return st;
    }
    size_t total = X->n_rows * m->n_classes;
    for (size_t i = 0u; i < total; ++i) {
        proba_out[i] = exp(proba_out[i]);
    }
    return CRATER_OK;
}

CraterStatus crater_gaussian_nb_predict(const CraterGaussianNB *m,
                                        const CraterMatrixView *X,
                                        int64_t *y_out) {
    if (!m || !m->fitted || !X || !y_out) {
        return m && !m->fitted ? CRATER_ERR_NOT_FITTED : CRATER_ERR_INVALID_ARG;
    }
    double *lp = (double *)malloc(X->n_rows * m->n_classes * sizeof(double));
    if (!lp) {
        return CRATER_ERR_OOM;
    }
    CraterStatus st = crater_gaussian_nb_predict_log_proba(m, X, lp);
    if (st != CRATER_OK) {
        free(lp);
        return st;
    }
    for (size_t i = 0u; i < X->n_rows; ++i) {
        size_t best = 0u;
        double best_v = lp[i * m->n_classes];
        for (size_t k = 1u; k < m->n_classes; ++k) {
            if (lp[i * m->n_classes + k] > best_v) {
                best_v = lp[i * m->n_classes + k];
                best = k;
            }
        }
        y_out[i] = m->classes[best];
    }
    free(lp);
    return CRATER_OK;
}

CraterStatus crater_gaussian_nb_save(const CraterGaussianNB *m,
                                     CraterWriter *w) {
    if (!m || !w || !m->fitted) {
        return CRATER_ERR_INVALID_ARG;
    }
    crater_writer_begin_model(w, CRATER_MODEL_GAUSSIAN_NB);
    crater_write_f64(w, m->var_smoothing);
    crater_write_f64(w, m->epsilon);
    crater_write_u64(w, (uint64_t)m->n_features);
    crater_write_i64_array(w, m->classes, m->n_classes);
    crater_write_f64_array(w, m->class_count, m->n_classes);
    crater_write_f64_array(w, m->class_prior, m->n_classes);
    crater_write_f64_array(w, m->theta, m->n_classes * m->n_features);
    crater_write_f64_array(w, m->var, m->n_classes * m->n_features);
    return crater_writer_finish_model(w);
}

CraterStatus crater_gaussian_nb_load(CraterGaussianNB *m, CraterReader *r) {
    if (!m || !r) {
        return CRATER_ERR_INVALID_ARG;
    }
    CraterStatus st =
        crater_reader_verify_model(r, CRATER_MODEL_GAUSSIAN_NB, NULL);
    if (st != CRATER_OK) {
        return st;
    }
    crater_gaussian_nb_destroy(m);
    m->var_smoothing = crater_read_f64(r);
    m->epsilon = crater_read_f64(r);
    m->n_features = (size_t)crater_read_u64(r);
    size_t n_cc = 0u, n_cp = 0u, n_th = 0u, n_v = 0u;
    if (crater_read_i64_array_alloc(r, &m->classes, &m->n_classes) !=
            CRATER_OK ||
        crater_read_f64_array_alloc(r, &m->class_count, &n_cc) != CRATER_OK ||
        crater_read_f64_array_alloc(r, &m->class_prior, &n_cp) != CRATER_OK ||
        crater_read_f64_array_alloc(r, &m->theta, &n_th) != CRATER_OK ||
        crater_read_f64_array_alloc(r, &m->var, &n_v) != CRATER_OK) {
        crater_gaussian_nb_destroy(m);
        return CRATER_ERR_FORMAT;
    }
    if (m->n_classes == 0u || m->n_features == 0u || n_cc != m->n_classes ||
        n_cp != m->n_classes || n_th != m->n_classes * m->n_features ||
        n_v != m->n_classes * m->n_features) {
        crater_gaussian_nb_destroy(m);
        return CRATER_ERR_FORMAT;
    }
    m->fitted = true;
    return CRATER_OK;
}

/* =========================================================================
 * Multinomial Naive Bayes (Dense & Sparse CSR)
 * ========================================================================= */
void crater_multinomial_nb_init(CraterMultinomialNB *m, double alpha,
                                bool fit_prior) {
    memset(m, 0, sizeof(*m));
    m->alpha = alpha >= 0.0 ? alpha : 1.0;
    m->fit_prior = fit_prior;
}

void crater_multinomial_nb_destroy(CraterMultinomialNB *m) {
    if (!m) {
        return;
    }
    crater_aligned_free(m->classes);
    crater_aligned_free(m->class_count);
    crater_aligned_free(m->feature_count);
    crater_aligned_free(m->class_log_prior);
    crater_aligned_free(m->feature_log_prob);
    memset(m, 0, sizeof(*m));
}

static void mnb_finalize_log_params(CraterMultinomialNB *m, double total_w) {
    size_t K = m->n_classes;
    size_t p = m->n_features;
    double alpha = m->alpha;
    for (size_t k = 0u; k < K; ++k) {
        if (m->fit_prior) {
            m->class_log_prior[k] =
                m->class_count[k] > 0.0 ? log(m->class_count[k] / total_w)
                                        : -1e300;
        } else {
            m->class_log_prior[k] = -log((double)K);
        }
        const double *fc = m->feature_count + k * p;
        double *flp = m->feature_log_prob + k * p;
        double denom = alpha * (double)p;
        for (size_t j = 0u; j < p; ++j) {
            denom += fc[j];
        }
        double log_denom = denom > 0.0 ? log(denom) : 0.0;
        for (size_t j = 0u; j < p; ++j) {
            double num = fc[j] + alpha;
            flp[j] = (num > 0.0) ? (log(num) - log_denom) : -1e300;
        }
    }
}

CraterStatus crater_multinomial_nb_fit(CraterMultinomialNB *m,
                                       const CraterMatrixView *X,
                                       const int64_t *y,
                                       const double *sample_weight) {
    if (!m || !X || !X->data || !y || X->n_rows == 0u || X->n_cols == 0u ||
        m->alpha < 0.0) {
        return crater_set_last_error(CRATER_ERR_INVALID_ARG,
                                     "crater_multinomial_nb_fit: invalid arg");
    }
    size_t n = X->n_rows;
    size_t p = X->n_cols;
    double total_w = 0.0;
    CraterStatus st = crater_validate_sample_weight(sample_weight, n, &total_w);
    if (st != CRATER_OK) {
        return st;
    }
    for (size_t i = 0u; i < n; ++i) {
        const double *row = X->data + i * X->stride;
        for (size_t j = 0u; j < p; ++j) {
            if (!isfinite(row[j]) || row[j] < 0.0) {
                return crater_set_last_error(
                    CRATER_ERR_INVALID_ARG,
                    "crater_multinomial_nb_fit: X must be finite and >= 0");
            }
        }
    }

    int64_t *classes = NULL;
    size_t K = extract_classes_nb(y, n, &classes);
    if (K == 0u) {
        return CRATER_ERR_OOM;
    }
    double alpha = m->alpha;
    bool fp = m->fit_prior;
    crater_multinomial_nb_destroy(m);
    m->alpha = alpha;
    m->fit_prior = fp;
    m->n_features = p;
    m->n_classes = K;
    m->classes = classes;
    m->class_count = (double *)crater_aligned_calloc(CRATER_SIMD_ALIGN, K,
                                                     sizeof(double));
    m->feature_count = (double *)crater_aligned_calloc(CRATER_SIMD_ALIGN, K * p,
                                                       sizeof(double));
    m->class_log_prior = (double *)crater_aligned_calloc(CRATER_SIMD_ALIGN, K,
                                                         sizeof(double));
    m->feature_log_prob = (double *)crater_aligned_calloc(
        CRATER_SIMD_ALIGN, K * p, sizeof(double));
    if (!m->class_count || !m->feature_count || !m->class_log_prior ||
        !m->feature_log_prob) {
        crater_multinomial_nb_destroy(m);
        return CRATER_ERR_OOM;
    }

    for (size_t i = 0u; i < n; ++i) {
        double sw = sample_weight ? sample_weight[i] : 1.0;
        size_t c = find_class_nb(classes, K, y[i]);
        m->class_count[c] += sw;
        const double *row = X->data + i * X->stride;
        double *fc = m->feature_count + c * p;
        for (size_t j = 0u; j < p; ++j) {
            fc[j] += sw * row[j];
        }
    }

    mnb_finalize_log_params(m, total_w);
    m->fitted = true;
    return CRATER_OK;
}

CraterStatus crater_multinomial_nb_fit_csr(CraterMultinomialNB *m,
                                           const CraterCsrMatrix *X,
                                           const int64_t *y,
                                           const double *sample_weight) {
    if (!m || !X || !y || m->alpha < 0.0) {
        return crater_set_last_error(
            CRATER_ERR_INVALID_ARG,
            "crater_multinomial_nb_fit_csr: invalid arg");
    }
    CraterStatus st = crater_csr_validate(X);
    if (st != CRATER_OK) {
        return st;
    }
    for (size_t k = 0u; k < X->nnz; ++k) {
        if (X->data[k] < 0.0) {
            return crater_set_last_error(
                CRATER_ERR_INVALID_ARG,
                "crater_multinomial_nb_fit_csr: negative entry in CSR");
        }
    }
    size_t n = X->n_rows;
    size_t p = X->n_cols;
    double total_w = 0.0;
    st = crater_validate_sample_weight(sample_weight, n, &total_w);
    if (st != CRATER_OK) {
        return st;
    }

    int64_t *classes = NULL;
    size_t K = extract_classes_nb(y, n, &classes);
    if (K == 0u) {
        return CRATER_ERR_OOM;
    }
    double alpha = m->alpha;
    bool fp = m->fit_prior;
    crater_multinomial_nb_destroy(m);
    m->alpha = alpha;
    m->fit_prior = fp;
    m->n_features = p;
    m->n_classes = K;
    m->classes = classes;
    m->class_count = (double *)crater_aligned_calloc(CRATER_SIMD_ALIGN, K,
                                                     sizeof(double));
    m->feature_count = (double *)crater_aligned_calloc(CRATER_SIMD_ALIGN, K * p,
                                                       sizeof(double));
    m->class_log_prior = (double *)crater_aligned_calloc(CRATER_SIMD_ALIGN, K,
                                                         sizeof(double));
    m->feature_log_prob = (double *)crater_aligned_calloc(
        CRATER_SIMD_ALIGN, K * p, sizeof(double));
    if (!m->class_count || !m->feature_count || !m->class_log_prior ||
        !m->feature_log_prob) {
        crater_multinomial_nb_destroy(m);
        return CRATER_ERR_OOM;
    }

    for (size_t i = 0u; i < n; ++i) {
        double sw = sample_weight ? sample_weight[i] : 1.0;
        size_t c = find_class_nb(classes, K, y[i]);
        m->class_count[c] += sw;
        double *fc = m->feature_count + c * p;
        for (size_t k = X->indptr[i]; k < X->indptr[i + 1u]; ++k) {
            fc[X->indices[k]] += sw * X->data[k];
        }
    }

    mnb_finalize_log_params(m, total_w);
    m->fitted = true;
    return CRATER_OK;
}

CraterStatus crater_multinomial_nb_predict_log_proba(
    const CraterMultinomialNB *m, const CraterMatrixView *X,
    double *log_proba_out) {
    if (!m || !m->fitted) {
        return m ? CRATER_ERR_NOT_FITTED : CRATER_ERR_INVALID_ARG;
    }
    if (!X || !X->data || !log_proba_out || X->n_rows == 0u) {
        return CRATER_ERR_INVALID_ARG;
    }
    if (X->n_cols != m->n_features) {
        return crater_set_last_error(
            CRATER_ERR_SHAPE,
            "crater_multinomial_nb_predict_log_proba: n_cols mismatch");
    }
    size_t n = X->n_rows;
    size_t p = m->n_features;
    size_t K = m->n_classes;
    /* jll (n x K) = X (n x p) * feature_log_prob^T (p x K) */
    crater_dgemm(false, true, n, K, p, 1.0, X->data, X->stride,
                 m->feature_log_prob, p, 0.0, log_proba_out, K);
    for (size_t i = 0u; i < n; ++i) {
        for (size_t k = 0u; k < K; ++k) {
            log_proba_out[i * K + k] += m->class_log_prior[k];
        }
    }
    normalize_log_proba_rows(log_proba_out, n, K);
    return CRATER_OK;
}

CraterStatus crater_multinomial_nb_predict_proba(const CraterMultinomialNB *m,
                                                 const CraterMatrixView *X,
                                                 double *proba_out) {
    CraterStatus st = crater_multinomial_nb_predict_log_proba(m, X, proba_out);
    if (st != CRATER_OK) {
        return st;
    }
    size_t total = X->n_rows * m->n_classes;
    for (size_t i = 0u; i < total; ++i) {
        proba_out[i] = exp(proba_out[i]);
    }
    return CRATER_OK;
}

CraterStatus crater_multinomial_nb_predict(const CraterMultinomialNB *m,
                                           const CraterMatrixView *X,
                                           int64_t *y_out) {
    if (!m || !m->fitted || !X || !y_out) {
        return m && !m->fitted ? CRATER_ERR_NOT_FITTED : CRATER_ERR_INVALID_ARG;
    }
    double *lp = (double *)malloc(X->n_rows * m->n_classes * sizeof(double));
    if (!lp) {
        return CRATER_ERR_OOM;
    }
    CraterStatus st = crater_multinomial_nb_predict_log_proba(m, X, lp);
    if (st != CRATER_OK) {
        free(lp);
        return st;
    }
    for (size_t i = 0u; i < X->n_rows; ++i) {
        size_t best = 0u;
        double best_v = lp[i * m->n_classes];
        for (size_t k = 1u; k < m->n_classes; ++k) {
            if (lp[i * m->n_classes + k] > best_v) {
                best_v = lp[i * m->n_classes + k];
                best = k;
            }
        }
        y_out[i] = m->classes[best];
    }
    free(lp);
    return CRATER_OK;
}

CraterStatus crater_multinomial_nb_predict_log_proba_csr(
    const CraterMultinomialNB *m, const CraterCsrMatrix *X,
    double *log_proba_out) {
    if (!m || !m->fitted) {
        return m ? CRATER_ERR_NOT_FITTED : CRATER_ERR_INVALID_ARG;
    }
    CraterStatus st = crater_csr_validate(X);
    if (st != CRATER_OK || !log_proba_out) {
        return st != CRATER_OK ? st : CRATER_ERR_INVALID_ARG;
    }
    if (X->n_cols != m->n_features) {
        return crater_set_last_error(
            CRATER_ERR_SHAPE,
            "crater_multinomial_nb_predict_log_proba_csr: dim");
    }
    size_t n = X->n_rows;
    size_t p = m->n_features;
    size_t K = m->n_classes;
    double *flp_t = (double *)calloc(p * K, sizeof(double));
    if (!flp_t) {
        return CRATER_ERR_OOM;
    }
    for (size_t k = 0u; k < K; ++k) {
        for (size_t j = 0u; j < p; ++j) {
            flp_t[j * K + k] = m->feature_log_prob[k * p + j];
        }
    }
    crater_csr_dgemm_dense(X, flp_t, K, log_proba_out);
    free(flp_t);
    for (size_t i = 0u; i < n; ++i) {
        for (size_t k = 0u; k < K; ++k) {
            log_proba_out[i * K + k] += m->class_log_prior[k];
        }
    }
    normalize_log_proba_rows(log_proba_out, n, K);
    return CRATER_OK;
}

CraterStatus crater_multinomial_nb_predict_proba_csr(
    const CraterMultinomialNB *m, const CraterCsrMatrix *X, double *proba_out) {
    CraterStatus st =
        crater_multinomial_nb_predict_log_proba_csr(m, X, proba_out);
    if (st != CRATER_OK) {
        return st;
    }
    size_t total = X->n_rows * m->n_classes;
    for (size_t i = 0u; i < total; ++i) {
        proba_out[i] = exp(proba_out[i]);
    }
    return CRATER_OK;
}

CraterStatus crater_multinomial_nb_predict_csr(const CraterMultinomialNB *m,
                                               const CraterCsrMatrix *X,
                                               int64_t *y_out) {
    if (!m || !m->fitted || !X || !y_out) {
        return m && !m->fitted ? CRATER_ERR_NOT_FITTED : CRATER_ERR_INVALID_ARG;
    }
    double *lp = (double *)malloc(X->n_rows * m->n_classes * sizeof(double));
    if (!lp) {
        return CRATER_ERR_OOM;
    }
    CraterStatus st = crater_multinomial_nb_predict_log_proba_csr(m, X, lp);
    if (st != CRATER_OK) {
        free(lp);
        return st;
    }
    for (size_t i = 0u; i < X->n_rows; ++i) {
        size_t best = 0u;
        double best_v = lp[i * m->n_classes];
        for (size_t k = 1u; k < m->n_classes; ++k) {
            if (lp[i * m->n_classes + k] > best_v) {
                best_v = lp[i * m->n_classes + k];
                best = k;
            }
        }
        y_out[i] = m->classes[best];
    }
    free(lp);
    return CRATER_OK;
}

CraterStatus crater_multinomial_nb_save(const CraterMultinomialNB *m,
                                        CraterWriter *w) {
    if (!m || !w || !m->fitted) {
        return CRATER_ERR_INVALID_ARG;
    }
    crater_writer_begin_model(w, CRATER_MODEL_MULTINOMIAL_NB);
    crater_write_f64(w, m->alpha);
    crater_write_u8(w, m->fit_prior ? 1u : 0u);
    crater_write_u64(w, (uint64_t)m->n_features);
    crater_write_i64_array(w, m->classes, m->n_classes);
    crater_write_f64_array(w, m->class_count, m->n_classes);
    crater_write_f64_array(w, m->feature_count, m->n_classes * m->n_features);
    crater_write_f64_array(w, m->class_log_prior, m->n_classes);
    crater_write_f64_array(w, m->feature_log_prob,
                           m->n_classes * m->n_features);
    return crater_writer_finish_model(w);
}

CraterStatus crater_multinomial_nb_load(CraterMultinomialNB *m,
                                        CraterReader *r) {
    if (!m || !r) {
        return CRATER_ERR_INVALID_ARG;
    }
    CraterStatus st =
        crater_reader_verify_model(r, CRATER_MODEL_MULTINOMIAL_NB, NULL);
    if (st != CRATER_OK) {
        return st;
    }
    crater_multinomial_nb_destroy(m);
    m->alpha = crater_read_f64(r);
    m->fit_prior = crater_read_u8(r) != 0u;
    m->n_features = (size_t)crater_read_u64(r);
    size_t n_cc = 0u, n_fc = 0u, n_clp = 0u, n_flp = 0u;
    if (crater_read_i64_array_alloc(r, &m->classes, &m->n_classes) !=
            CRATER_OK ||
        crater_read_f64_array_alloc(r, &m->class_count, &n_cc) != CRATER_OK ||
        crater_read_f64_array_alloc(r, &m->feature_count, &n_fc) != CRATER_OK ||
        crater_read_f64_array_alloc(r, &m->class_log_prior, &n_clp) !=
            CRATER_OK ||
        crater_read_f64_array_alloc(r, &m->feature_log_prob, &n_flp) !=
            CRATER_OK) {
        crater_multinomial_nb_destroy(m);
        return CRATER_ERR_FORMAT;
    }
    if (m->n_classes == 0u || m->n_features == 0u || n_cc != m->n_classes ||
        n_clp != m->n_classes || n_fc != m->n_classes * m->n_features ||
        n_flp != m->n_classes * m->n_features) {
        crater_multinomial_nb_destroy(m);
        return CRATER_ERR_FORMAT;
    }
    m->fitted = true;
    return CRATER_OK;
}
