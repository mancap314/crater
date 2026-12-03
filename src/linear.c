#include "crater/linear.h"
#include "crater/math.h"
#include "crater/thread_pool.h"

#include <float.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>

typedef struct ColMeanCtx {
    const CraterMatrixView *X;
    double *t_sum; /* nt x p */
} ColMeanCtx;

static void col_mean_worker(size_t start, size_t end, size_t worker_id,
                            void *ctx_ptr) {
    const ColMeanCtx *ctx = (const ColMeanCtx *)ctx_ptr;
    size_t p = ctx->X->n_cols;
    double *acc = ctx->t_sum + worker_id * p;
    for (size_t i = start; i < end; ++i) {
        crater_daxpy(p, 1.0, ctx->X->data + i * ctx->X->stride, acc);
    }
}

static void compute_col_means(const CraterMatrixView *X, double *x_mean) {
    size_t n = X->n_rows, p = X->n_cols;
    memset(x_mean, 0, p * sizeof(double));
    size_t nt = crater_get_num_threads();
    if (nt > 1u && n * p >= 65536u && n >= 256u && p <= 4096u) {
        double *t_sum = (double *)crater_aligned_calloc(CRATER_SIMD_ALIGN,
                                                        nt * p, sizeof(double));
        if (t_sum) {
            ColMeanCtx ctx = {X, t_sum};
            crater_pool_parallel_for(crater_global_pool(), n, 128u,
                                     col_mean_worker, &ctx);
            for (size_t t = 0u; t < nt; ++t) {
                crater_daxpy(p, 1.0, t_sum + t * p, x_mean);
            }
            crater_aligned_free(t_sum);
            crater_dscal(p, 1.0 / (double)n, x_mean);
            return;
        }
    }
    for (size_t i = 0u; i < n; ++i) {
        crater_daxpy(p, 1.0, X->data + i * X->stride, x_mean);
    }
    crater_dscal(p, 1.0 / (double)n, x_mean);
}

/*
 * Computes centered Gram G = Xc^T Xc and rhs = Xc^T yc WITHOUT allocating Xc
 * using G = X^T X - n * x_mean * x_mean^T when numerically safe (returns true).
 */
static bool compute_centered_gram_nocopy(const CraterMatrixView *X,
                                         const double *y, bool fit_intercept,
                                         double *x_mean, double *y_mean_out,
                                         double *G, double *rhs,
                                         double *y_norm2_out) {
    size_t n = X->n_rows, p = X->n_cols;
    double ym = 0.0;
    if (fit_intercept) {
        compute_col_means(X, x_mean);
        for (size_t i = 0u; i < n; ++i) {
            ym += y[i];
        }
        ym /= (double)n;
    } else {
        memset(x_mean, 0, p * sizeof(double));
    }
    *y_mean_out = ym;

    crater_dsyrk(true, p, n, 1.0, X->data, X->stride, 0.0, G, p);

    /* Guard against catastrophic cancellation if |mean|^2 >> var */
    if (fit_intercept) {
        double dn = (double)n;
        for (size_t j = 0u; j < p; ++j) {
            double shift = dn * x_mean[j] * x_mean[j];
            if (G[j * p + j] > 0.0 && shift > 0.99 * G[j * p + j]) {
                return false;
            }
        }
        for (size_t i = 0u; i < p; ++i) {
            double mi = -dn * x_mean[i];
            crater_daxpy(p, mi, x_mean, G + i * p);
        }
    }

    crater_dgemv(true, n, p, 1.0, X->data, X->stride, y, 0.0, rhs);
    if (fit_intercept) {
        crater_daxpy(p, -(double)n * ym, x_mean, rhs);
    }
    if (y_norm2_out) {
        double y2 = 0.0;
        for (size_t i = 0u; i < n; ++i) {
            double dy = y[i] - ym;
            y2 += dy * dy;
        }
        *y_norm2_out = y2;
    }
    return true;
}

static CraterStatus center_xy(const CraterMatrixView *X, const double *y,
                              const double *sample_weight, bool fit_intercept,
                              CraterMatrix *Xc, double **yc_out, double *x_mean,
                              double *y_mean_out, double *sum_w_out) {
    size_t n = X->n_rows, p = X->n_cols;
    double sum_w = 0.0;
    CraterStatus st = crater_validate_sample_weight(sample_weight, n, &sum_w);
    if (st != CRATER_OK) {
        return st;
    }
    if (sum_w_out) {
        *sum_w_out = sum_w;
    }
    st = crater_matrix_init(Xc, n, p);
    if (st != CRATER_OK) {
        return st;
    }
    double *yc =
        (double *)crater_aligned_alloc(CRATER_SIMD_ALIGN, n * sizeof(double));
    if (!yc) {
        crater_matrix_destroy(Xc);
        return CRATER_ERR_OOM;
    }
    if (fit_intercept) {
        double ym = 0.0;
        if (!sample_weight) {
            compute_col_means(X, x_mean);
            for (size_t i = 0u; i < n; ++i) {
                ym += y[i];
            }
            ym /= (double)n;
        } else {
            memset(x_mean, 0, p * sizeof(double));
            for (size_t i = 0u; i < n; ++i) {
                double wi = sample_weight[i];
                if (wi > 0.0) {
                    crater_daxpy(p, wi, X->data + i * X->stride, x_mean);
                    ym += wi * y[i];
                }
            }
            crater_dscal(p, 1.0 / sum_w, x_mean);
            ym /= sum_w;
        }
        *y_mean_out = ym;
        for (size_t i = 0u; i < n; ++i) {
            const double *src = X->data + i * X->stride;
            double *dst = Xc->data + i * Xc->stride;
            double sw = sample_weight ? sqrt(sample_weight[i]) : 1.0;
            for (size_t j = 0u; j < p; ++j) {
                dst[j] = sw * (src[j] - x_mean[j]);
            }
            yc[i] = sw * (y[i] - ym);
        }
    } else {
        memset(x_mean, 0, p * sizeof(double));
        *y_mean_out = 0.0;
        for (size_t i = 0u; i < n; ++i) {
            const double *src = X->data + i * X->stride;
            double *dst = Xc->data + i * Xc->stride;
            if (!sample_weight) {
                memcpy(dst, src, p * sizeof(double));
                yc[i] = y[i];
            } else {
                double sw = sqrt(sample_weight[i]);
                for (size_t j = 0u; j < p; ++j) {
                    dst[j] = sw * src[j];
                }
                yc[i] = sw * y[i];
            }
        }
    }
    *yc_out = yc;
    return CRATER_OK;
}

static CraterStatus linear_predict_common(const double *coef, double intercept,
                                          size_t n_features,
                                          const CraterMatrixView *X,
                                          double *y_out) {
    if (!X || !X->data || !y_out) {
        return CRATER_ERR_INVALID_ARG;
    }
    if (X->n_cols != n_features) {
        return CRATER_ERR_SHAPE;
    }
    crater_dgemv(false, X->n_rows, n_features, 1.0, X->data, X->stride, coef,
                 0.0, y_out);
    if (intercept != 0.0) {
        for (size_t i = 0u; i < X->n_rows; ++i) {
            y_out[i] += intercept;
        }
    }
    return CRATER_OK;
}

/* =========================================================================
 * LinearRegression (OLS)
 * ========================================================================= */
void crater_linear_reg_init(CraterLinearRegression *m, bool fit_intercept) {
    memset(m, 0, sizeof(*m));
    m->fit_intercept = fit_intercept;
}

void crater_linear_reg_destroy(CraterLinearRegression *m) {
    if (!m) {
        return;
    }
    crater_aligned_free(m->coef);
    memset(m, 0, sizeof(*m));
}

CraterStatus crater_linear_reg_fit(CraterLinearRegression *m,
                                   const CraterMatrixView *X, const double *y,
                                   const double *sample_weight) {
    if (!m || !X || !X->data || !y || X->n_rows == 0u || X->n_cols == 0u) {
        return crater_set_last_error(CRATER_ERR_INVALID_ARG,
                                     "crater_linear_reg_fit: invalid arg");
    }
    CraterStatus wst = crater_validate_sample_weight(sample_weight, X->n_rows, NULL);
    if (wst != CRATER_OK) {
        return wst;
    }
    bool fi = m->fit_intercept;
    crater_linear_reg_destroy(m);
    m->fit_intercept = fi;
    size_t n = X->n_rows, p = X->n_cols;
    m->n_features = p;
    m->coef = (double *)crater_aligned_calloc(CRATER_SIMD_ALIGN, p, sizeof(double));
    double *x_mean =
        (double *)crater_aligned_alloc(CRATER_SIMD_ALIGN, p * sizeof(double));
    if (!m->coef || !x_mean) {
        crater_aligned_free(x_mean);
        crater_linear_reg_destroy(m);
        return CRATER_ERR_OOM;
    }

    /* Zero-copy Gram fast path when unweighted and n >= p */
    bool solved = false;
    double y_mean = 0.0;
    if (!sample_weight && n >= p) {
        double *G =
            (double *)crater_aligned_alloc(CRATER_SIMD_ALIGN, p * p * sizeof(double));
        double *rhs =
            (double *)crater_aligned_alloc(CRATER_SIMD_ALIGN, p * sizeof(double));
        if (G && rhs &&
            compute_centered_gram_nocopy(X, y, fi, x_mean, &y_mean, G, rhs,
                                         NULL)) {
            if (crater_solve_spd(p, G, p, rhs, m->coef) == CRATER_OK) {
                bool finite = true;
                for (size_t j = 0u; j < p; ++j) {
                    if (!isfinite(m->coef[j])) {
                        finite = false;
                        break;
                    }
                }
                solved = finite;
            }
        }
        crater_aligned_free(G);
        crater_aligned_free(rhs);
    }

    if (!solved) {
        CraterMatrix Xc;
        double *yc = NULL;
        CraterStatus st =
            center_xy(X, y, sample_weight, fi, &Xc, &yc, x_mean, &y_mean, NULL);
        if (st != CRATER_OK) {
            crater_aligned_free(x_mean);
            crater_linear_reg_destroy(m);
            return st;
        }
        if (n >= p) {
            double *G = (double *)crater_aligned_alloc(CRATER_SIMD_ALIGN,
                                                       p * p * sizeof(double));
            double *rhs = (double *)crater_aligned_alloc(CRATER_SIMD_ALIGN,
                                                         p * sizeof(double));
            if (G && rhs) {
                crater_dsyrk(true, p, n, 1.0, Xc.data, Xc.stride, 0.0, G, p);
                crater_dgemv(true, n, p, 1.0, Xc.data, Xc.stride, yc, 0.0, rhs);
                if (crater_solve_spd(p, G, p, rhs, m->coef) == CRATER_OK) {
                    bool finite = true;
                    for (size_t j = 0u; j < p; ++j) {
                        if (!isfinite(m->coef[j])) {
                            finite = false;
                            break;
                        }
                    }
                    solved = finite;
                }
            }
            crater_aligned_free(G);
            crater_aligned_free(rhs);
        }
        if (!solved) {
            st = crater_lstsq_svd(n, p, Xc.data, Xc.stride, yc, -1.0, m->coef);
            if (st != CRATER_OK) {
                crater_aligned_free(x_mean);
                crater_aligned_free(yc);
                crater_matrix_destroy(&Xc);
                crater_linear_reg_destroy(m);
                return st;
            }
        }
        crater_aligned_free(yc);
        crater_matrix_destroy(&Xc);
    }

    m->intercept = fi ? (y_mean - crater_ddot(p, x_mean, m->coef)) : 0.0;
    m->fitted = true;
    crater_aligned_free(x_mean);
    return CRATER_OK;
}

CraterStatus crater_linear_reg_predict(const CraterLinearRegression *m,
                                       const CraterMatrixView *X,
                                       double *y_out) {
    if (!m || !m->fitted) {
        return m ? CRATER_ERR_NOT_FITTED : CRATER_ERR_INVALID_ARG;
    }
    return linear_predict_common(m->coef, m->intercept, m->n_features, X, y_out);
}

CraterStatus crater_linear_reg_save(const CraterLinearRegression *m,
                                    CraterWriter *w) {
    if (!m || !w || !m->fitted) {
        return CRATER_ERR_INVALID_ARG;
    }
    crater_writer_begin_model(w, CRATER_MODEL_LINEAR_REG);
    crater_write_u8(w, m->fit_intercept ? 1u : 0u);
    crater_write_f64(w, m->intercept);
    crater_write_f64_array(w, m->coef, m->n_features);
    return crater_writer_finish_model(w);
}

CraterStatus crater_linear_reg_load(CraterLinearRegression *m, CraterReader *r) {
    if (!m || !r) {
        return CRATER_ERR_INVALID_ARG;
    }
    CraterStatus st =
        crater_reader_verify_model(r, CRATER_MODEL_LINEAR_REG, NULL);
    if (st != CRATER_OK) {
        return st;
    }
    crater_linear_reg_destroy(m);
    m->fit_intercept = crater_read_u8(r) != 0u;
    m->intercept = crater_read_f64(r);
    st = crater_read_f64_array_alloc(r, &m->coef, &m->n_features);
    if (st != CRATER_OK) {
        crater_linear_reg_destroy(m);
        return st;
    }
    m->fitted = true;
    return CRATER_OK;
}

/* =========================================================================
 * Ridge Regression (L2)
 * ========================================================================= */
void crater_ridge_init(CraterRidge *m, double alpha, bool fit_intercept) {
    memset(m, 0, sizeof(*m));
    m->alpha = alpha;
    m->fit_intercept = fit_intercept;
}

void crater_ridge_destroy(CraterRidge *m) {
    if (!m) {
        return;
    }
    crater_aligned_free(m->coef);
    memset(m, 0, sizeof(*m));
}

CraterStatus crater_ridge_fit(CraterRidge *m, const CraterMatrixView *X,
                              const double *y, const double *sample_weight) {
    if (!m || !X || !X->data || !y || X->n_rows == 0u || X->n_cols == 0u ||
        m->alpha < 0.0) {
        return crater_set_last_error(CRATER_ERR_INVALID_ARG,
                                     "crater_ridge_fit: invalid arg");
    }
    CraterStatus wst = crater_validate_sample_weight(sample_weight, X->n_rows, NULL);
    if (wst != CRATER_OK) {
        return wst;
    }
    double alpha = m->alpha;
    bool fi = m->fit_intercept;
    crater_ridge_destroy(m);
    m->alpha = alpha;
    m->fit_intercept = fi;
    size_t n = X->n_rows, p = X->n_cols;
    m->n_features = p;
    m->coef = (double *)crater_aligned_calloc(CRATER_SIMD_ALIGN, p, sizeof(double));
    double *x_mean =
        (double *)crater_aligned_alloc(CRATER_SIMD_ALIGN, p * sizeof(double));
    if (!m->coef || !x_mean) {
        crater_aligned_free(x_mean);
        crater_ridge_destroy(m);
        return CRATER_ERR_OOM;
    }

    double y_mean = 0.0;
    CraterStatus st = CRATER_OK;
    bool solved = false;
    if (!sample_weight && n >= p && alpha > 0.0) {
        double *G =
            (double *)crater_aligned_alloc(CRATER_SIMD_ALIGN, p * p * sizeof(double));
        double *rhs =
            (double *)crater_aligned_alloc(CRATER_SIMD_ALIGN, p * sizeof(double));
        if (G && rhs &&
            compute_centered_gram_nocopy(X, y, fi, x_mean, &y_mean, G, rhs,
                                         NULL)) {
            for (size_t j = 0u; j < p; ++j) {
                G[j * p + j] += alpha;
            }
            if (crater_solve_spd(p, G, p, rhs, m->coef) == CRATER_OK) {
                solved = true;
            }
        }
        crater_aligned_free(G);
        crater_aligned_free(rhs);
    }

    if (!solved) {
        CraterMatrix Xc;
        double *yc = NULL;
        st = center_xy(X, y, sample_weight, fi, &Xc, &yc, x_mean, &y_mean, NULL);
        if (st != CRATER_OK) {
            crater_aligned_free(x_mean);
            crater_ridge_destroy(m);
            return st;
        }
        if (n >= p || alpha == 0.0) {
            double *G = (double *)crater_aligned_alloc(CRATER_SIMD_ALIGN,
                                                       p * p * sizeof(double));
            double *rhs = (double *)crater_aligned_alloc(CRATER_SIMD_ALIGN,
                                                         p * sizeof(double));
            if (!G || !rhs) {
                crater_aligned_free(G);
                crater_aligned_free(rhs);
                crater_aligned_free(x_mean);
                crater_aligned_free(yc);
                crater_matrix_destroy(&Xc);
                crater_ridge_destroy(m);
                return CRATER_ERR_OOM;
            }
            crater_dsyrk(true, p, n, 1.0, Xc.data, Xc.stride, 0.0, G, p);
            for (size_t j = 0u; j < p; ++j) {
                G[j * p + j] += alpha;
            }
            crater_dgemv(true, n, p, 1.0, Xc.data, Xc.stride, yc, 0.0, rhs);
            st = crater_solve_spd(p, G, p, rhs, m->coef);
            crater_aligned_free(G);
            crater_aligned_free(rhs);
            if (st != CRATER_OK && alpha == 0.0) {
                st = crater_lstsq_svd(n, p, Xc.data, Xc.stride, yc, -1.0,
                                      m->coef);
            }
        } else {
            double *K = (double *)crater_aligned_alloc(CRATER_SIMD_ALIGN,
                                                       n * n * sizeof(double));
            double *u = (double *)crater_aligned_alloc(CRATER_SIMD_ALIGN,
                                                       n * sizeof(double));
            if (!K || !u) {
                crater_aligned_free(K);
                crater_aligned_free(u);
                crater_aligned_free(x_mean);
                crater_aligned_free(yc);
                crater_matrix_destroy(&Xc);
                crater_ridge_destroy(m);
                return CRATER_ERR_OOM;
            }
            crater_dsyrk(false, n, p, 1.0, Xc.data, Xc.stride, 0.0, K, n);
            for (size_t i = 0u; i < n; ++i) {
                K[i * n + i] += alpha;
            }
            st = crater_solve_spd(n, K, n, yc, u);
            if (st == CRATER_OK) {
                crater_dgemv(true, n, p, 1.0, Xc.data, Xc.stride, u, 0.0,
                             m->coef);
            }
            crater_aligned_free(K);
            crater_aligned_free(u);
        }
        crater_aligned_free(yc);
        crater_matrix_destroy(&Xc);
    }

    if (st == CRATER_OK) {
        m->intercept = fi ? (y_mean - crater_ddot(p, x_mean, m->coef)) : 0.0;
        m->fitted = true;
    } else {
        crater_ridge_destroy(m);
    }
    crater_aligned_free(x_mean);
    return st;
}

CraterStatus crater_ridge_predict(const CraterRidge *m,
                                  const CraterMatrixView *X, double *y_out) {
    if (!m || !m->fitted) {
        return m ? CRATER_ERR_NOT_FITTED : CRATER_ERR_INVALID_ARG;
    }
    return linear_predict_common(m->coef, m->intercept, m->n_features, X, y_out);
}

CraterStatus crater_ridge_save(const CraterRidge *m, CraterWriter *w) {
    if (!m || !w || !m->fitted) {
        return CRATER_ERR_INVALID_ARG;
    }
    crater_writer_begin_model(w, CRATER_MODEL_RIDGE);
    crater_write_f64(w, m->alpha);
    crater_write_u8(w, m->fit_intercept ? 1u : 0u);
    crater_write_f64(w, m->intercept);
    crater_write_f64_array(w, m->coef, m->n_features);
    return crater_writer_finish_model(w);
}

CraterStatus crater_ridge_load(CraterRidge *m, CraterReader *r) {
    if (!m || !r) {
        return CRATER_ERR_INVALID_ARG;
    }
    CraterStatus st = crater_reader_verify_model(r, CRATER_MODEL_RIDGE, NULL);
    if (st != CRATER_OK) {
        return st;
    }
    crater_ridge_destroy(m);
    m->alpha = crater_read_f64(r);
    m->fit_intercept = crater_read_u8(r) != 0u;
    m->intercept = crater_read_f64(r);
    st = crater_read_f64_array_alloc(r, &m->coef, &m->n_features);
    if (st != CRATER_OK) {
        crater_ridge_destroy(m);
        return st;
    }
    m->fitted = true;
    return CRATER_OK;
}

/* =========================================================================
 * Shared Coordinate Descent Engine for Lasso & ElasticNet
 *   min 0.5/n * ||y - Xw - b||_2^2 + alpha*l1*||w||_1 + 0.5*alpha*(1-l1)*||w||_2^2
 * ========================================================================= */
static inline double soft_threshold(double x, double thr) {
    if (x > thr) {
        return x - thr;
    }
    if (x < -thr) {
        return x + thr;
    }
    return 0.0;
}

static CraterStatus cd_elasticnet_fit(const CraterMatrixView *X,
                                      const double *y,
                                      const double *sample_weight, double alpha,
                                      double l1_ratio, bool fit_intercept,
                                      size_t max_iter, double tol, double *w,
                                      double *intercept_out,
                                      size_t *n_iter_out) {
    size_t n = X->n_rows, p = X->n_cols;
    double sum_w = 0.0;
    CraterStatus wst = crater_validate_sample_weight(sample_weight, n, &sum_w);
    if (wst != CRATER_OK) {
        return wst;
    }
    double *x_mean =
        (double *)crater_aligned_alloc(CRATER_SIMD_ALIGN, p * sizeof(double));
    if (!x_mean) {
        return CRATER_ERR_OOM;
    }
    memset(w, 0, p * sizeof(double));
    double l1_reg = sum_w * alpha * l1_ratio;
    double l2_reg = sum_w * alpha * (1.0 - l1_ratio);
    size_t iters = 0u;
    double y_mean = 0.0;

    if (p <= 1024u && n > p) {
        /* Gram-matrix coordinate descent: O(p) per coordinate update! */
        double *G =
            (double *)crater_aligned_alloc(CRATER_SIMD_ALIGN, p * p * sizeof(double));
        double *xty =
            (double *)crater_aligned_alloc(CRATER_SIMD_ALIGN, p * sizeof(double));
        double *Gw =
            (double *)crater_aligned_calloc(CRATER_SIMD_ALIGN, p, sizeof(double));
        if (!G || !xty || !Gw) {
            crater_aligned_free(G);
            crater_aligned_free(xty);
            crater_aligned_free(Gw);
            crater_aligned_free(x_mean);
            return CRATER_ERR_OOM;
        }
        double y_norm2 = 0.0;
        if (sample_weight ||
            !compute_centered_gram_nocopy(X, y, fit_intercept, x_mean, &y_mean,
                                          G, xty, &y_norm2)) {
            CraterMatrix Xc;
            double *yc = NULL;
            CraterStatus st = center_xy(X, y, sample_weight, fit_intercept, &Xc,
                                        &yc, x_mean, &y_mean, NULL);
            if (st != CRATER_OK) {
                crater_aligned_free(G);
                crater_aligned_free(xty);
                crater_aligned_free(Gw);
                crater_aligned_free(x_mean);
                return st;
            }
            crater_dsyrk(true, p, n, 1.0, Xc.data, Xc.stride, 0.0, G, p);
            crater_dgemv(true, n, p, 1.0, Xc.data, Xc.stride, yc, 0.0, xty);
            y_norm2 = crater_dnrm2_sq(n, yc);
            crater_aligned_free(yc);
            crater_matrix_destroy(&Xc);
        }
        double dual_tol = tol * (y_norm2 > 1e-12 ? y_norm2 : 1.0);

        for (size_t iter = 0u; iter < max_iter; ++iter) {
            iters = iter + 1u;
            double max_dw = 0.0;
            double max_w = 0.0;
            for (size_t j = 0u; j < p; ++j) {
                double gjj = G[j * p + j];
                double denom = gjj + l2_reg;
                if (denom <= 0.0) {
                    continue;
                }
                double old_wj = w[j];
                double rho = xty[j] - Gw[j] + gjj * old_wj;
                double new_wj = soft_threshold(rho, l1_reg) / denom;
                double dw = new_wj - old_wj;
                if (dw != 0.0) {
                    w[j] = new_wj;
                    crater_daxpy(p, dw, G + j * p, Gw);
                    double adw = fabs(dw);
                    if (adw > max_dw) {
                        max_dw = adw;
                    }
                }
                double aw = fabs(w[j]);
                if (aw > max_w) {
                    max_w = aw;
                }
            }
            if (max_dw <= tol * (max_w > 1.0 ? max_w : 1.0)) {
                double r_norm2 = y_norm2 - 2.0 * crater_ddot(p, w, xty) +
                                 crater_ddot(p, w, Gw);
                if (r_norm2 < 0.0) {
                    r_norm2 = 0.0;
                }
                double dual_norm = 0.0;
                double l1_norm = 0.0;
                double w_norm2 = 0.0;
                for (size_t j = 0u; j < p; ++j) {
                    double g_j = fabs((xty[j] - Gw[j]) - l2_reg * w[j]);
                    if (g_j > dual_norm) {
                        dual_norm = g_j;
                    }
                    l1_norm += fabs(w[j]);
                    w_norm2 += w[j] * w[j];
                }
                double gap = 0.0;
                if (l1_reg > 0.0 && dual_norm > l1_reg) {
                    double s = l1_reg / dual_norm;
                    double r_dot_y = y_norm2 - crater_ddot(p, w, xty);
                    double primal = 0.5 * r_norm2 + l1_reg * l1_norm +
                                    0.5 * l2_reg * w_norm2;
                    double dual = -0.5 * s * s * r_norm2 + s * r_dot_y -
                                  0.5 * l2_reg * s * s * w_norm2;
                    gap = primal - dual;
                } else {
                    double r_dot_y = y_norm2 - crater_ddot(p, w, xty);
                    double primal = 0.5 * r_norm2 + l1_reg * l1_norm +
                                    0.5 * l2_reg * w_norm2;
                    double dual =
                        -0.5 * r_norm2 + r_dot_y - 0.5 * l2_reg * w_norm2;
                    gap = primal - dual;
                }
                if (gap <= dual_tol || max_dw <= 1e-12) {
                    break;
                }
            }
        }
        crater_aligned_free(G);
        crater_aligned_free(xty);
        crater_aligned_free(Gw);
        *intercept_out =
            fit_intercept ? (y_mean - crater_ddot(p, x_mean, w)) : 0.0;
        if (n_iter_out) {
            *n_iter_out = iters;
        }
        crater_aligned_free(x_mean);
        return CRATER_OK;
    }

    CraterMatrix Xc;
    double *yc = NULL;
    CraterStatus st = center_xy(X, y, sample_weight, fit_intercept, &Xc, &yc,
                                x_mean, &y_mean, NULL);
    if (st != CRATER_OK) {
        crater_aligned_free(x_mean);
        return st;
    }
    {
        /* Column-major residual coordinate descent for high-dimensional p */
        CraterMatrixView Xcv = crater_matrix_as_view(&Xc);
        CraterMatrix Xt;
        st = crater_matrix_transpose(&Xcv, &Xt);
        if (st != CRATER_OK) {
            crater_aligned_free(x_mean);
            crater_aligned_free(yc);
            crater_matrix_destroy(&Xc);
            return st;
        }
        double *col_norm2 =
            (double *)crater_aligned_alloc(CRATER_SIMD_ALIGN, p * sizeof(double));
        double *r =
            (double *)crater_aligned_alloc(CRATER_SIMD_ALIGN, n * sizeof(double));
        if (!col_norm2 || !r) {
            crater_aligned_free(col_norm2);
            crater_aligned_free(r);
            crater_matrix_destroy(&Xt);
            crater_aligned_free(x_mean);
            crater_aligned_free(yc);
            crater_matrix_destroy(&Xc);
            return CRATER_ERR_OOM;
        }
        for (size_t j = 0u; j < p; ++j) {
            col_norm2[j] = crater_dnrm2_sq(n, Xt.data + j * n);
        }
        memcpy(r, yc, n * sizeof(double));

        for (size_t iter = 0u; iter < max_iter; ++iter) {
            iters = iter + 1u;
            double max_dw = 0.0;
            double max_w = 0.0;
            for (size_t j = 0u; j < p; ++j) {
                double denom = col_norm2[j] + l2_reg;
                if (denom <= 0.0) {
                    continue;
                }
                const double *xj = Xt.data + j * n;
                double old_wj = w[j];
                double rho = crater_ddot(n, xj, r) + col_norm2[j] * old_wj;
                double new_wj = soft_threshold(rho, l1_reg) / denom;
                double dw = new_wj - old_wj;
                if (dw != 0.0) {
                    w[j] = new_wj;
                    crater_daxpy(n, -dw, xj, r);
                    double adw = fabs(dw);
                    if (adw > max_dw) {
                        max_dw = adw;
                    }
                }
                double aw = fabs(w[j]);
                if (aw > max_w) {
                    max_w = aw;
                }
            }
            if (max_dw <= tol * (max_w > 1.0 ? max_w : 1.0)) {
                break;
            }
        }
        crater_aligned_free(col_norm2);
        crater_aligned_free(r);
        crater_matrix_destroy(&Xt);
    }

    *intercept_out = fit_intercept ? (y_mean - crater_ddot(p, x_mean, w)) : 0.0;
    if (n_iter_out) {
        *n_iter_out = iters;
    }
    crater_aligned_free(x_mean);
    crater_aligned_free(yc);
    crater_matrix_destroy(&Xc);
    return CRATER_OK;
}

/* =========================================================================
 * Lasso
 * ========================================================================= */
void crater_lasso_init(CraterLasso *m, double alpha, bool fit_intercept,
                       size_t max_iter, double tol) {
    memset(m, 0, sizeof(*m));
    m->alpha = alpha;
    m->fit_intercept = fit_intercept;
    m->max_iter = max_iter > 0u ? max_iter : 1000u;
    m->tol = tol > 0.0 ? tol : 1e-4;
}

void crater_lasso_destroy(CraterLasso *m) {
    if (!m) {
        return;
    }
    crater_aligned_free(m->coef);
    memset(m, 0, sizeof(*m));
}

CraterStatus crater_lasso_fit(CraterLasso *m, const CraterMatrixView *X,
                              const double *y, const double *sample_weight) {
    if (!m || !X || !X->data || !y || X->n_rows == 0u || X->n_cols == 0u ||
        m->alpha < 0.0) {
        return CRATER_ERR_INVALID_ARG;
    }
    double alpha = m->alpha, tol = m->tol;
    bool fi = m->fit_intercept;
    size_t max_iter = m->max_iter;
    crater_lasso_destroy(m);
    m->alpha = alpha;
    m->fit_intercept = fi;
    m->max_iter = max_iter;
    m->tol = tol;
    m->n_features = X->n_cols;
    m->coef =
        (double *)crater_aligned_calloc(CRATER_SIMD_ALIGN, X->n_cols, sizeof(double));
    if (!m->coef) {
        return CRATER_ERR_OOM;
    }
    CraterStatus st =
        cd_elasticnet_fit(X, y, sample_weight, alpha, 1.0, fi, max_iter, tol,
                          m->coef, &m->intercept, &m->n_iter);
    if (st == CRATER_OK) {
        m->fitted = true;
    } else {
        crater_lasso_destroy(m);
    }
    return st;
}

CraterStatus crater_lasso_predict(const CraterLasso *m,
                                  const CraterMatrixView *X, double *y_out) {
    if (!m || !m->fitted) {
        return m ? CRATER_ERR_NOT_FITTED : CRATER_ERR_INVALID_ARG;
    }
    return linear_predict_common(m->coef, m->intercept, m->n_features, X, y_out);
}

CraterStatus crater_lasso_save(const CraterLasso *m, CraterWriter *w) {
    if (!m || !w || !m->fitted) {
        return CRATER_ERR_INVALID_ARG;
    }
    crater_writer_begin_model(w, CRATER_MODEL_LASSO);
    crater_write_f64(w, m->alpha);
    crater_write_u8(w, m->fit_intercept ? 1u : 0u);
    crater_write_f64(w, m->intercept);
    crater_write_f64_array(w, m->coef, m->n_features);
    return crater_writer_finish_model(w);
}

CraterStatus crater_lasso_load(CraterLasso *m, CraterReader *r) {
    if (!m || !r) {
        return CRATER_ERR_INVALID_ARG;
    }
    CraterStatus st = crater_reader_verify_model(r, CRATER_MODEL_LASSO, NULL);
    if (st != CRATER_OK) {
        return st;
    }
    crater_lasso_destroy(m);
    m->alpha = crater_read_f64(r);
    m->fit_intercept = crater_read_u8(r) != 0u;
    m->intercept = crater_read_f64(r);
    m->max_iter = 1000u;
    m->tol = 1e-4;
    st = crater_read_f64_array_alloc(r, &m->coef, &m->n_features);
    if (st != CRATER_OK) {
        crater_lasso_destroy(m);
        return st;
    }
    m->fitted = true;
    return CRATER_OK;
}

/* =========================================================================
 * ElasticNet
 * ========================================================================= */
void crater_elasticnet_init(CraterElasticNet *m, double alpha, double l1_ratio,
                            bool fit_intercept, size_t max_iter, double tol) {
    memset(m, 0, sizeof(*m));
    m->alpha = alpha;
    m->l1_ratio = l1_ratio;
    m->fit_intercept = fit_intercept;
    m->max_iter = max_iter > 0u ? max_iter : 1000u;
    m->tol = tol > 0.0 ? tol : 1e-4;
}

void crater_elasticnet_destroy(CraterElasticNet *m) {
    if (!m) {
        return;
    }
    crater_aligned_free(m->coef);
    memset(m, 0, sizeof(*m));
}

CraterStatus crater_elasticnet_fit(CraterElasticNet *m,
                                   const CraterMatrixView *X, const double *y,
                                   const double *sample_weight) {
    if (!m || !X || !X->data || !y || X->n_rows == 0u || X->n_cols == 0u ||
        m->alpha < 0.0 || m->l1_ratio < 0.0 || m->l1_ratio > 1.0) {
        return CRATER_ERR_INVALID_ARG;
    }
    double alpha = m->alpha, l1r = m->l1_ratio, tol = m->tol;
    bool fi = m->fit_intercept;
    size_t max_iter = m->max_iter;
    crater_elasticnet_destroy(m);
    m->alpha = alpha;
    m->l1_ratio = l1r;
    m->fit_intercept = fi;
    m->max_iter = max_iter;
    m->tol = tol;
    m->n_features = X->n_cols;
    m->coef =
        (double *)crater_aligned_calloc(CRATER_SIMD_ALIGN, X->n_cols, sizeof(double));
    if (!m->coef) {
        return CRATER_ERR_OOM;
    }
    CraterStatus st =
        cd_elasticnet_fit(X, y, sample_weight, alpha, l1r, fi, max_iter, tol,
                          m->coef, &m->intercept, &m->n_iter);
    if (st == CRATER_OK) {
        m->fitted = true;
    } else {
        crater_elasticnet_destroy(m);
    }
    return st;
}

CraterStatus crater_elasticnet_predict(const CraterElasticNet *m,
                                       const CraterMatrixView *X,
                                       double *y_out) {
    if (!m || !m->fitted) {
        return m ? CRATER_ERR_NOT_FITTED : CRATER_ERR_INVALID_ARG;
    }
    return linear_predict_common(m->coef, m->intercept, m->n_features, X, y_out);
}

CraterStatus crater_elasticnet_save(const CraterElasticNet *m, CraterWriter *w) {
    if (!m || !w || !m->fitted) {
        return CRATER_ERR_INVALID_ARG;
    }
    crater_writer_begin_model(w, CRATER_MODEL_ELASTICNET);
    crater_write_f64(w, m->alpha);
    crater_write_f64(w, m->l1_ratio);
    crater_write_u8(w, m->fit_intercept ? 1u : 0u);
    crater_write_f64(w, m->intercept);
    crater_write_f64_array(w, m->coef, m->n_features);
    return crater_writer_finish_model(w);
}

CraterStatus crater_elasticnet_load(CraterElasticNet *m, CraterReader *r) {
    if (!m || !r) {
        return CRATER_ERR_INVALID_ARG;
    }
    CraterStatus st =
        crater_reader_verify_model(r, CRATER_MODEL_ELASTICNET, NULL);
    if (st != CRATER_OK) {
        return st;
    }
    crater_elasticnet_destroy(m);
    m->alpha = crater_read_f64(r);
    m->l1_ratio = crater_read_f64(r);
    m->fit_intercept = crater_read_u8(r) != 0u;
    m->intercept = crater_read_f64(r);
    m->max_iter = 1000u;
    m->tol = 1e-4;
    st = crater_read_f64_array_alloc(r, &m->coef, &m->n_features);
    if (st != CRATER_OK) {
        crater_elasticnet_destroy(m);
        return st;
    }
    m->fitted = true;
    return CRATER_OK;
}
