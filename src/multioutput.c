#include "crater/multioutput.h"

#include "crater/math.h"
#include "crater/thread_pool.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

/* =========================================================================
 * Multi-Output Linear / Ridge Regression (Shared Cholesky Factorization)
 * ========================================================================= */
void crater_multi_linear_init(CraterMultiOutputLinear *m, double alpha,
                              bool fit_intercept) {
    memset(m, 0, sizeof(*m));
    m->alpha = alpha >= 0.0 ? alpha : 0.0;
    m->fit_intercept = fit_intercept;
}

void crater_multi_linear_destroy(CraterMultiOutputLinear *m) {
    if (!m) {
        return;
    }
    crater_aligned_free(m->coef);
    crater_aligned_free(m->intercept);
    memset(m, 0, sizeof(*m));
}

CraterStatus crater_multi_linear_fit(CraterMultiOutputLinear *m,
                                     const CraterMatrixView *X,
                                     const CraterMatrixView *Y,
                                     const double *sample_weight) {
    if (!m || !X || !X->data || !Y || !Y->data || X->n_rows == 0u ||
        X->n_cols == 0u || Y->n_cols == 0u || X->n_rows != Y->n_rows ||
        m->alpha < 0.0) {
        return crater_set_last_error(CRATER_ERR_INVALID_ARG,
                                     "crater_multi_linear_fit: invalid arg");
    }
    size_t n = X->n_rows;
    size_t p = X->n_cols;
    size_t T = Y->n_cols;
    double sum_w = 0.0;
    CraterStatus st = crater_validate_sample_weight(sample_weight, n, &sum_w);
    if (st != CRATER_OK) {
        return st;
    }

    double alpha = m->alpha;
    bool fi = m->fit_intercept;
    crater_multi_linear_destroy(m);
    m->alpha = alpha;
    m->fit_intercept = fi;
    m->n_features = p;
    m->n_targets = T;
    m->coef = (double *)crater_aligned_calloc(CRATER_SIMD_ALIGN, T * p,
                                              sizeof(double));
    m->intercept = (double *)crater_aligned_calloc(CRATER_SIMD_ALIGN, T,
                                                   sizeof(double));
    double *x_mean = (double *)crater_aligned_calloc(CRATER_SIMD_ALIGN, p,
                                                     sizeof(double));
    double *y_mean = (double *)crater_aligned_calloc(CRATER_SIMD_ALIGN, T,
                                                     sizeof(double));
    CraterMatrix Xc, Yc;
    memset(&Xc, 0, sizeof(Xc));
    memset(&Yc, 0, sizeof(Yc));
    if (!m->coef || !m->intercept || !x_mean || !y_mean ||
        crater_matrix_init(&Xc, n, p) != CRATER_OK ||
        crater_matrix_init(&Yc, n, T) != CRATER_OK) {
        crater_matrix_destroy(&Xc);
        crater_matrix_destroy(&Yc);
        crater_aligned_free(x_mean);
        crater_aligned_free(y_mean);
        crater_multi_linear_destroy(m);
        return CRATER_ERR_OOM;
    }

    if (fi) {
        for (size_t i = 0u; i < n; ++i) {
            double sw = sample_weight ? sample_weight[i] : 1.0;
            const double *xr = X->data + i * X->stride;
            const double *yr = Y->data + i * Y->stride;
            for (size_t j = 0u; j < p; ++j) {
                x_mean[j] += sw * xr[j];
            }
            for (size_t t = 0u; t < T; ++t) {
                y_mean[t] += sw * yr[t];
            }
        }
        for (size_t j = 0u; j < p; ++j) {
            x_mean[j] /= sum_w;
        }
        for (size_t t = 0u; t < T; ++t) {
            y_mean[t] /= sum_w;
        }
    }

    for (size_t i = 0u; i < n; ++i) {
        double sw_sqrt = sample_weight ? sqrt(sample_weight[i]) : 1.0;
        const double *xr = X->data + i * X->stride;
        const double *yr = Y->data + i * Y->stride;
        double *xd = Xc.data + i * Xc.stride;
        double *yd = Yc.data + i * Yc.stride;
        for (size_t j = 0u; j < p; ++j) {
            if (!isfinite(xr[j])) {
                crater_matrix_destroy(&Xc);
                crater_matrix_destroy(&Yc);
                crater_aligned_free(x_mean);
                crater_aligned_free(y_mean);
                crater_multi_linear_destroy(m);
                return crater_set_last_error(
                    CRATER_ERR_INVALID_ARG,
                    "crater_multi_linear_fit: non-finite X");
            }
            xd[j] = sw_sqrt * (xr[j] - x_mean[j]);
        }
        for (size_t t = 0u; t < T; ++t) {
            if (!isfinite(yr[t])) {
                crater_matrix_destroy(&Xc);
                crater_matrix_destroy(&Yc);
                crater_aligned_free(x_mean);
                crater_aligned_free(y_mean);
                crater_multi_linear_destroy(m);
                return crater_set_last_error(
                    CRATER_ERR_INVALID_ARG,
                    "crater_multi_linear_fit: non-finite Y");
            }
            yd[t] = sw_sqrt * (yr[t] - y_mean[t]);
        }
    }

    /* Try shared Gram + Cholesky solve: (Xc^T Xc + alpha I) W^T = Xc^T Yc */
    double *G = (double *)crater_aligned_alloc(CRATER_SIMD_ALIGN,
                                               p * p * sizeof(double));
    double *XTY = (double *)crater_aligned_alloc(CRATER_SIMD_ALIGN,
                                                 p * T * sizeof(double));
    bool solved = false;
    if (G && XTY) {
        crater_dsyrk(true, p, n, 1.0, Xc.data, Xc.stride, 0.0, G, p);
        for (size_t j = 0u; j < p; ++j) {
            G[j * p + j] += alpha;
        }
        crater_dgemm(true, false, p, T, n, 1.0, Xc.data, Xc.stride, Yc.data,
                     Yc.stride, 0.0, XTY, T);
        if (crater_dpotrf(p, G, p) == CRATER_OK &&
            crater_dpotrs(p, T, G, p, XTY, T) == CRATER_OK) {
            solved = true;
            for (size_t t = 0u; t < T; ++t) {
                double *wt = m->coef + t * p;
                for (size_t j = 0u; j < p; ++j) {
                    double v = XTY[j * T + t];
                    if (!isfinite(v)) {
                        solved = false;
                        break;
                    }
                    wt[j] = v;
                }
                if (!solved) {
                    break;
                }
            }
        }
    }
    crater_aligned_free(G);
    crater_aligned_free(XTY);

    if (!solved) {
        /* Fallback to SVD least squares per target */
        double *yt = (double *)malloc(n * sizeof(double));
        if (!yt) {
            crater_matrix_destroy(&Xc);
            crater_matrix_destroy(&Yc);
            crater_aligned_free(x_mean);
            crater_aligned_free(y_mean);
            crater_multi_linear_destroy(m);
            return CRATER_ERR_OOM;
        }
        for (size_t t = 0u; t < T; ++t) {
            for (size_t i = 0u; i < n; ++i) {
                yt[i] = Yc.data[i * Yc.stride + t];
            }
            st = crater_lstsq_svd(n, p, Xc.data, Xc.stride, yt, -1.0,
                                  m->coef + t * p);
            if (st != CRATER_OK) {
                free(yt);
                crater_matrix_destroy(&Xc);
                crater_matrix_destroy(&Yc);
                crater_aligned_free(x_mean);
                crater_aligned_free(y_mean);
                crater_multi_linear_destroy(m);
                return st;
            }
        }
        free(yt);
    }

    for (size_t t = 0u; t < T; ++t) {
        m->intercept[t] =
            fi ? (y_mean[t] - crater_ddot(p, x_mean, m->coef + t * p)) : 0.0;
    }

    crater_matrix_destroy(&Xc);
    crater_matrix_destroy(&Yc);
    crater_aligned_free(x_mean);
    crater_aligned_free(y_mean);
    m->fitted = true;
    return CRATER_OK;
}

CraterStatus crater_multi_linear_predict(const CraterMultiOutputLinear *m,
                                         const CraterMatrixView *X,
                                         CraterMatrix *Y_out) {
    if (!m || !m->fitted) {
        return m ? CRATER_ERR_NOT_FITTED : CRATER_ERR_INVALID_ARG;
    }
    if (!X || !X->data || !Y_out || X->n_rows == 0u) {
        return CRATER_ERR_INVALID_ARG;
    }
    if (X->n_cols != m->n_features) {
        return crater_set_last_error(
            CRATER_ERR_SHAPE,
            "crater_multi_linear_predict: n_cols mismatch");
    }
    CraterStatus st = crater_matrix_init(Y_out, X->n_rows, m->n_targets);
    if (st != CRATER_OK) {
        return st;
    }
    /* Y_out (n x T) = X (n x p) * coef^T (p x T) + intercept */
    crater_dgemm(false, true, X->n_rows, m->n_targets, m->n_features, 1.0,
                 X->data, X->stride, m->coef, m->n_features, 0.0, Y_out->data,
                 Y_out->stride);
    for (size_t i = 0u; i < X->n_rows; ++i) {
        double *row = Y_out->data + i * Y_out->stride;
        for (size_t t = 0u; t < m->n_targets; ++t) {
            row[t] += m->intercept[t];
        }
    }
    return CRATER_OK;
}

CraterStatus crater_multi_linear_save(const CraterMultiOutputLinear *m,
                                      CraterWriter *w) {
    if (!m || !w || !m->fitted) {
        return CRATER_ERR_INVALID_ARG;
    }
    crater_writer_begin_model(w, CRATER_MODEL_MULTIOUTPUT_LINEAR);
    crater_write_f64(w, m->alpha);
    crater_write_u8(w, m->fit_intercept ? 1u : 0u);
    crater_write_u64(w, (uint64_t)m->n_features);
    crater_write_f64_array(w, m->intercept, m->n_targets);
    crater_write_f64_array(w, m->coef, m->n_targets * m->n_features);
    return crater_writer_finish_model(w);
}

CraterStatus crater_multi_linear_load(CraterMultiOutputLinear *m,
                                      CraterReader *r) {
    if (!m || !r) {
        return CRATER_ERR_INVALID_ARG;
    }
    CraterStatus st =
        crater_reader_verify_model(r, CRATER_MODEL_MULTIOUTPUT_LINEAR, NULL);
    if (st != CRATER_OK) {
        return st;
    }
    crater_multi_linear_destroy(m);
    m->alpha = crater_read_f64(r);
    m->fit_intercept = crater_read_u8(r) != 0u;
    m->n_features = (size_t)crater_read_u64(r);
    size_t n_coef = 0u;
    if (crater_read_f64_array_alloc(r, &m->intercept, &m->n_targets) !=
            CRATER_OK ||
        crater_read_f64_array_alloc(r, &m->coef, &n_coef) != CRATER_OK ||
        m->n_targets == 0u || m->n_features == 0u ||
        n_coef != m->n_targets * m->n_features) {
        crater_multi_linear_destroy(m);
        return CRATER_ERR_FORMAT;
    }
    m->fitted = true;
    return CRATER_OK;
}

/* =========================================================================
 * Generic Parallel Multi-Output Regressor Wrapper
 * ========================================================================= */
static void destroy_reg_estimator(CraterEstimatorKind kind, void *est) {
    if (!est) {
        return;
    }
    switch (kind) {
    case CRATER_EST_LINEAR_REG:
        crater_linear_reg_destroy((CraterLinearRegression *)est);
        break;
    case CRATER_EST_RIDGE:
        crater_ridge_destroy((CraterRidge *)est);
        break;
    case CRATER_EST_LASSO:
        crater_lasso_destroy((CraterLasso *)est);
        break;
    case CRATER_EST_ELASTICNET:
        crater_elasticnet_destroy((CraterElasticNet *)est);
        break;
    case CRATER_EST_LINEAR_SVR:
        crater_linear_svr_destroy((CraterLinearSVR *)est);
        break;
    case CRATER_EST_SVR:
        crater_svr_destroy((CraterSVR *)est);
        break;
    case CRATER_EST_DT_REG:
        crater_dt_reg_destroy((CraterDecisionTreeRegressor *)est);
        break;
    case CRATER_EST_RF_REG:
        crater_rf_reg_destroy((CraterRandomForestRegressor *)est);
        break;
    case CRATER_EST_HIST_GBDT_REG:
        crater_hist_gbdt_reg_destroy((CraterHistGBDTRegressor *)est);
        break;
    case CRATER_EST_KNN_REG:
        crater_knn_reg_destroy((CraterKNNRegressor *)est);
        break;
    default:
        break;
    }
    free(est);
}

static void *clone_reg_template(CraterEstimatorKind kind, const void *tpl) {
    switch (kind) {
    case CRATER_EST_LINEAR_REG: {
        const CraterLinearRegression *s = (const CraterLinearRegression *)tpl;
        CraterLinearRegression *d =
            (CraterLinearRegression *)malloc(sizeof(*d));
        if (d) {
            crater_linear_reg_init(d, s->fit_intercept);
        }
        return d;
    }
    case CRATER_EST_RIDGE: {
        const CraterRidge *s = (const CraterRidge *)tpl;
        CraterRidge *d = (CraterRidge *)malloc(sizeof(*d));
        if (d) {
            crater_ridge_init(d, s->alpha, s->fit_intercept);
        }
        return d;
    }
    case CRATER_EST_LASSO: {
        const CraterLasso *s = (const CraterLasso *)tpl;
        CraterLasso *d = (CraterLasso *)malloc(sizeof(*d));
        if (d) {
            crater_lasso_init(d, s->alpha, s->fit_intercept, s->max_iter,
                              s->tol);
        }
        return d;
    }
    case CRATER_EST_ELASTICNET: {
        const CraterElasticNet *s = (const CraterElasticNet *)tpl;
        CraterElasticNet *d = (CraterElasticNet *)malloc(sizeof(*d));
        if (d) {
            crater_elasticnet_init(d, s->alpha, s->l1_ratio, s->fit_intercept,
                                   s->max_iter, s->tol);
        }
        return d;
    }
    case CRATER_EST_LINEAR_SVR: {
        const CraterLinearSVR *s = (const CraterLinearSVR *)tpl;
        CraterLinearSVR *d = (CraterLinearSVR *)malloc(sizeof(*d));
        if (d) {
            crater_linear_svr_init(d, s->C, s->epsilon, s->loss,
                                   s->fit_intercept, s->tol, s->max_iter,
                                   s->seed);
        }
        return d;
    }
    case CRATER_EST_SVR: {
        const CraterSVR *s = (const CraterSVR *)tpl;
        CraterSVR *d = (CraterSVR *)malloc(sizeof(*d));
        if (d) {
            crater_svr_init(d, s->C, s->epsilon, s->kernel, s->gamma, s->coef0,
                            s->degree, s->tol, s->max_iter);
        }
        return d;
    }
    case CRATER_EST_DT_REG: {
        const CraterDecisionTreeRegressor *s =
            (const CraterDecisionTreeRegressor *)tpl;
        CraterDecisionTreeRegressor *d =
            (CraterDecisionTreeRegressor *)malloc(sizeof(*d));
        if (d) {
            crater_dt_reg_init(d, s->params);
        }
        return d;
    }
    case CRATER_EST_RF_REG: {
        const CraterRandomForestRegressor *s =
            (const CraterRandomForestRegressor *)tpl;
        CraterRandomForestRegressor *d =
            (CraterRandomForestRegressor *)malloc(sizeof(*d));
        if (d) {
            crater_rf_reg_init(d, s->params);
        }
        return d;
    }
    case CRATER_EST_HIST_GBDT_REG: {
        const CraterHistGBDTRegressor *s =
            (const CraterHistGBDTRegressor *)tpl;
        CraterHistGBDTRegressor *d =
            (CraterHistGBDTRegressor *)malloc(sizeof(*d));
        if (d) {
            crater_hist_gbdt_reg_init(d, s->params);
        }
        return d;
    }
    case CRATER_EST_KNN_REG: {
        const CraterKNNRegressor *s = (const CraterKNNRegressor *)tpl;
        CraterKNNRegressor *d = (CraterKNNRegressor *)malloc(sizeof(*d));
        if (d) {
            crater_knn_reg_init(d, s->n_neighbors, s->metric, s->weights,
                                s->algorithm);
        }
        return d;
    }
    default:
        return NULL;
    }
}

static CraterStatus fit_reg_estimator(CraterEstimatorKind kind, void *est,
                                      const CraterMatrixView *X,
                                      const double *y,
                                      const double *sample_weight) {
    switch (kind) {
    case CRATER_EST_LINEAR_REG:
        return crater_linear_reg_fit((CraterLinearRegression *)est, X, y,
                                     sample_weight);
    case CRATER_EST_RIDGE:
        return crater_ridge_fit((CraterRidge *)est, X, y, sample_weight);
    case CRATER_EST_LASSO:
        return crater_lasso_fit((CraterLasso *)est, X, y, sample_weight);
    case CRATER_EST_ELASTICNET:
        return crater_elasticnet_fit((CraterElasticNet *)est, X, y,
                                     sample_weight);
    case CRATER_EST_LINEAR_SVR:
        return crater_linear_svr_fit((CraterLinearSVR *)est, X, y,
                                     sample_weight);
    case CRATER_EST_SVR:
        return crater_svr_fit((CraterSVR *)est, X, y, sample_weight);
    case CRATER_EST_DT_REG:
        return crater_dt_reg_fit((CraterDecisionTreeRegressor *)est, X, y,
                                 sample_weight);
    case CRATER_EST_RF_REG:
        return crater_rf_reg_fit((CraterRandomForestRegressor *)est, X, y,
                                 sample_weight);
    case CRATER_EST_HIST_GBDT_REG:
        return crater_hist_gbdt_reg_fit((CraterHistGBDTRegressor *)est, X, y,
                                        sample_weight);
    case CRATER_EST_KNN_REG:
        return crater_knn_reg_fit((CraterKNNRegressor *)est, X, y);
    default:
        return CRATER_ERR_INVALID_ARG;
    }
}

static CraterStatus predict_reg_estimator(CraterEstimatorKind kind,
                                          const void *est,
                                          const CraterMatrixView *X,
                                          double *y_out) {
    switch (kind) {
    case CRATER_EST_LINEAR_REG:
        return crater_linear_reg_predict((const CraterLinearRegression *)est, X,
                                         y_out);
    case CRATER_EST_RIDGE:
        return crater_ridge_predict((const CraterRidge *)est, X, y_out);
    case CRATER_EST_LASSO:
        return crater_lasso_predict((const CraterLasso *)est, X, y_out);
    case CRATER_EST_ELASTICNET:
        return crater_elasticnet_predict((const CraterElasticNet *)est, X,
                                         y_out);
    case CRATER_EST_LINEAR_SVR:
        return crater_linear_svr_predict((const CraterLinearSVR *)est, X,
                                         y_out);
    case CRATER_EST_SVR:
        return crater_svr_predict((const CraterSVR *)est, X, y_out);
    case CRATER_EST_DT_REG:
        return crater_dt_reg_predict((const CraterDecisionTreeRegressor *)est,
                                     X, y_out);
    case CRATER_EST_RF_REG:
        return crater_rf_reg_predict((const CraterRandomForestRegressor *)est,
                                     X, y_out);
    case CRATER_EST_HIST_GBDT_REG:
        return crater_hist_gbdt_reg_predict(
            (const CraterHistGBDTRegressor *)est, X, y_out);
    case CRATER_EST_KNN_REG:
        return crater_knn_reg_predict((const CraterKNNRegressor *)est, X, y_out);
    default:
        return CRATER_ERR_INVALID_ARG;
    }
}

void crater_multi_reg_init(CraterMultiOutputRegressor *m,
                           CraterEstimatorKind base_kind, void *base_template) {
    memset(m, 0, sizeof(*m));
    m->base_kind = base_kind;
    m->base_template = base_template;
}

void crater_multi_reg_destroy(CraterMultiOutputRegressor *m) {
    if (!m) {
        return;
    }
    if (m->estimators) {
        for (size_t t = 0u; t < m->n_targets; ++t) {
            destroy_reg_estimator(m->base_kind, m->estimators[t]);
        }
        free(m->estimators);
    }
    CraterEstimatorKind kind = m->base_kind;
    void *tpl = m->base_template;
    memset(m, 0, sizeof(*m));
    m->base_kind = kind;
    m->base_template = tpl;
}

typedef struct MultiRegFitCtx {
    CraterEstimatorKind kind;
    const void *tpl;
    const CraterMatrixView *X;
    const CraterMatrixView *Y;
    const double *sample_weight;
    void **estimators;
    CraterStatus *statuses;
} MultiRegFitCtx;

static void multi_reg_fit_worker(size_t start, size_t end, size_t tid,
                                 void *arg) {
    (void)tid;
    MultiRegFitCtx *c = (MultiRegFitCtx *)arg;
    size_t n = c->X->n_rows;
    double *yt = (double *)malloc(n * sizeof(double));
    if (!yt) {
        for (size_t t = start; t < end; ++t) {
            c->statuses[t] = CRATER_ERR_OOM;
        }
        return;
    }
    for (size_t t = start; t < end; ++t) {
        void *est = clone_reg_template(c->kind, c->tpl);
        if (!est) {
            c->statuses[t] = CRATER_ERR_OOM;
            continue;
        }
        for (size_t i = 0u; i < n; ++i) {
            yt[i] = c->Y->data[i * c->Y->stride + t];
        }
        CraterStatus st =
            fit_reg_estimator(c->kind, est, c->X, yt, c->sample_weight);
        if (st != CRATER_OK) {
            destroy_reg_estimator(c->kind, est);
            c->statuses[t] = st;
        } else {
            c->estimators[t] = est;
            c->statuses[t] = CRATER_OK;
        }
    }
    free(yt);
}

CraterStatus crater_multi_reg_fit(CraterMultiOutputRegressor *m,
                                  const CraterMatrixView *X,
                                  const CraterMatrixView *Y,
                                  const double *sample_weight) {
    if (!m || !m->base_template || !X || !X->data || !Y || !Y->data ||
        X->n_rows == 0u || X->n_cols == 0u || Y->n_cols == 0u ||
        X->n_rows != Y->n_rows) {
        return crater_set_last_error(CRATER_ERR_INVALID_ARG,
                                     "crater_multi_reg_fit: invalid arg");
    }
    crater_multi_reg_destroy(m);
    size_t T = Y->n_cols;
    m->estimators = (void **)calloc(T, sizeof(void *));
    CraterStatus *statuses = (CraterStatus *)calloc(T, sizeof(CraterStatus));
    if (!m->estimators || !statuses) {
        free(statuses);
        crater_multi_reg_destroy(m);
        return CRATER_ERR_OOM;
    }
    m->n_targets = T;
    m->n_features = X->n_cols;

    MultiRegFitCtx ctx = {m->base_kind, m->base_template, X, Y, sample_weight,
                          m->estimators, statuses};
    if (T >= 2u) {
        crater_pool_parallel_for(crater_global_pool(), T, 1u,
                                 multi_reg_fit_worker, &ctx);
    } else {
        multi_reg_fit_worker(0u, T, 0u, &ctx);
    }

    CraterStatus first_err = CRATER_OK;
    for (size_t t = 0u; t < T; ++t) {
        if (statuses[t] != CRATER_OK && first_err == CRATER_OK) {
            first_err = statuses[t];
        }
    }
    free(statuses);
    if (first_err != CRATER_OK) {
        crater_multi_reg_destroy(m);
        return first_err;
    }
    m->fitted = true;
    return CRATER_OK;
}

CraterStatus crater_multi_reg_predict(const CraterMultiOutputRegressor *m,
                                      const CraterMatrixView *X,
                                      CraterMatrix *Y_out) {
    if (!m || !m->fitted) {
        return m ? CRATER_ERR_NOT_FITTED : CRATER_ERR_INVALID_ARG;
    }
    if (!X || !X->data || !Y_out || X->n_rows == 0u) {
        return CRATER_ERR_INVALID_ARG;
    }
    if (X->n_cols != m->n_features) {
        return crater_set_last_error(
            CRATER_ERR_SHAPE,
            "crater_multi_reg_predict: n_cols mismatch");
    }
    size_t n = X->n_rows;
    size_t T = m->n_targets;
    CraterStatus st = crater_matrix_init(Y_out, n, T);
    if (st != CRATER_OK) {
        return st;
    }
    double *col = (double *)malloc(n * sizeof(double));
    if (!col) {
        crater_matrix_destroy(Y_out);
        return CRATER_ERR_OOM;
    }
    for (size_t t = 0u; t < T; ++t) {
        st = predict_reg_estimator(m->base_kind, m->estimators[t], X, col);
        if (st != CRATER_OK) {
            free(col);
            crater_matrix_destroy(Y_out);
            return st;
        }
        for (size_t i = 0u; i < n; ++i) {
            Y_out->data[i * Y_out->stride + t] = col[i];
        }
    }
    free(col);
    return CRATER_OK;
}
