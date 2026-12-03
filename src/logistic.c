#include "crater/linear.h"
#include "crater/math.h"
#include "crater/preprocess.h"
#include "crater/thread_pool.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

static inline double log1pexp(double x) {
    if (x > 35.0) {
        return x;
    }
    if (x < -35.0) {
        return exp(x);
    }
    return log1p(exp(x));
}

static inline double sigmoid_stable(double z) {
    if (z >= 0.0) {
        double ez = exp(-z);
        return 1.0 / (1.0 + ez);
    }
    double ez = exp(z);
    return ez / (1.0 + ez);
}

typedef struct LogisticObjCtx {
    const CraterMatrixView *X;
    const int64_t *y_idx;
    const double *sample_weight;
    size_t n_classes;
    bool fit_intercept;
    double l2_reg; /* 1.0 / C */
    double *scores;
    double *probs;
    double *W_buf;
    double *Gw_buf;
    double *t_loss;
    double *t_gb;
    size_t n_threads;
} LogisticObjCtx;

typedef struct BinLossWorkerCtx {
    const LogisticObjCtx *ctx;
    double b;
} BinLossWorkerCtx;

static void bin_loss_worker(size_t start, size_t end, size_t worker_id,
                            void *ctx_ptr) {
    const BinLossWorkerCtx *w = (const BinLossWorkerCtx *)ctx_ptr;
    const LogisticObjCtx *ctx = w->ctx;
    double b = w->b;
    const double *z = ctx->scores;
    double *diff = ctx->probs;
    const int64_t *y = ctx->y_idx;
    const double *sw = ctx->sample_weight;
    double loss = 0.0, gb = 0.0;
    for (size_t i = start; i < end; ++i) {
        double wi = sw ? sw[i] : 1.0;
        double zi = z[i] + b;
        double yi = y[i] == 1 ? 1.0 : -1.0;
        loss += wi * log1pexp(-yi * zi);
        double pi = sigmoid_stable(zi);
        double di = wi * (pi - (y[i] == 1 ? 1.0 : 0.0));
        diff[i] = di;
        gb += di;
    }
    ctx->t_loss[worker_id] += loss;
    ctx->t_gb[worker_id] += gb;
}

static double eval_binary_obj(const LogisticObjCtx *ctx, const double *theta,
                              double *grad) {
    size_t n = ctx->X->n_rows;
    size_t p = ctx->X->n_cols;
    const double *w = theta;
    double b = ctx->fit_intercept ? theta[p] : 0.0;

    crater_dgemv(false, n, p, 1.0, ctx->X->data, ctx->X->stride, w, 0.0,
                 ctx->scores);
    memset(ctx->t_loss, 0, ctx->n_threads * sizeof(double));
    memset(ctx->t_gb, 0, ctx->n_threads * sizeof(double));
    BinLossWorkerCtx wctx = {ctx, b};
    if (n >= 32768u && ctx->n_threads > 1u) {
        crater_pool_parallel_for(crater_global_pool(), n, 4096u, bin_loss_worker,
                                 &wctx);
    } else {
        bin_loss_worker(0u, n, 0u, &wctx);
    }
    double loss = 0.0, grad_b = 0.0;
    for (size_t t = 0u; t < ctx->n_threads; ++t) {
        loss += ctx->t_loss[t];
        grad_b += ctx->t_gb[t];
    }

    loss += 0.5 * ctx->l2_reg * crater_dnrm2_sq(p, w);
    crater_dgemv(true, n, p, 1.0, ctx->X->data, ctx->X->stride, ctx->probs, 0.0,
                 grad);
    crater_daxpy(p, ctx->l2_reg, w, grad);
    if (ctx->fit_intercept) {
        grad[p] = grad_b;
    }
    return loss;
}

typedef struct MultiLossWorkerCtx {
    const LogisticObjCtx *ctx;
    const double *theta;
    size_t stride_w;
} MultiLossWorkerCtx;

static void multi_loss_worker(size_t start, size_t end, size_t worker_id,
                              void *ctx_ptr) {
    const MultiLossWorkerCtx *w = (const MultiLossWorkerCtx *)ctx_ptr;
    const LogisticObjCtx *ctx = w->ctx;
    size_t p = ctx->X->n_cols;
    size_t k = ctx->n_classes;
    size_t sw = w->stride_w;
    double *my_gb = ctx->t_gb + worker_id * k;
    double loss = 0.0;

    const double *sweights = ctx->sample_weight;
    for (size_t i = start; i < end; ++i) {
        double wi = sweights ? sweights[i] : 1.0;
        double *row = ctx->scores + i * k;
        double *prow = ctx->probs + i * k;
        double max_z = -1e300;
        for (size_t c = 0u; c < k; ++c) {
            double z =
                row[c] + (ctx->fit_intercept ? w->theta[c * sw + p] : 0.0);
            row[c] = z;
            if (z > max_z) {
                max_z = z;
            }
        }
        double sum_exp = 0.0;
        for (size_t c = 0u; c < k; ++c) {
            double e = exp(row[c] - max_z);
            prow[c] = e;
            sum_exp += e;
        }
        double inv_s = 1.0 / sum_exp;
        int64_t yi = ctx->y_idx[i];
        loss += wi * ((max_z + log(sum_exp)) - row[yi]);
        for (size_t c = 0u; c < k; ++c) {
            double d = wi * (prow[c] * inv_s - ((int64_t)c == yi ? 1.0 : 0.0));
            prow[c] = d;
            if (ctx->fit_intercept) {
                my_gb[c] += d;
            }
        }
    }
    ctx->t_loss[worker_id] += loss;
}

static double eval_multinomial_obj(const LogisticObjCtx *ctx,
                                   const double *theta, double *grad) {
    size_t n = ctx->X->n_rows;
    size_t p = ctx->X->n_cols;
    size_t k = ctx->n_classes;
    size_t stride_w = p + (ctx->fit_intercept ? 1u : 0u);
    double *W = ctx->W_buf;
    double *Gw = ctx->Gw_buf;
    for (size_t c = 0u; c < k; ++c) {
        memcpy(W + c * p, theta + c * stride_w, p * sizeof(double));
    }

    /* scores (n x k) = X * W^T */
    crater_dgemm(false, true, n, k, p, 1.0, ctx->X->data, ctx->X->stride, W, p,
                 0.0, ctx->scores, k);

    memset(ctx->t_loss, 0, ctx->n_threads * sizeof(double));
    memset(ctx->t_gb, 0, ctx->n_threads * k * sizeof(double));
    MultiLossWorkerCtx wctx = {ctx, theta, stride_w};
    if (n >= 1024u && ctx->n_threads > 1u) {
        crater_pool_parallel_for(crater_global_pool(), n, 256u,
                                 multi_loss_worker, &wctx);
    } else {
        multi_loss_worker(0u, n, 0u, &wctx);
    }
    double loss = 0.0;
    for (size_t t = 0u; t < ctx->n_threads; ++t) {
        loss += ctx->t_loss[t];
    }

    /* L2 regularization on W */
    loss += 0.5 * ctx->l2_reg * crater_dnrm2_sq(k * p, W);

    /* Gw (k x p) = probs^T * X + l2_reg * W */
    crater_dgemm(true, false, k, p, n, 1.0, ctx->probs, k, ctx->X->data,
                 ctx->X->stride, 0.0, Gw, p);
    crater_daxpy(k * p, ctx->l2_reg, W, Gw);

    for (size_t c = 0u; c < k; ++c) {
        memcpy(grad + c * stride_w, Gw + c * p, p * sizeof(double));
        if (ctx->fit_intercept) {
            double gb = 0.0;
            for (size_t t = 0u; t < ctx->n_threads; ++t) {
                gb += ctx->t_gb[t * k + c];
            }
            grad[c * stride_w + p] = gb;
        }
    }
    return loss;
}

static double eval_logistic_obj(const LogisticObjCtx *ctx, const double *theta,
                                double *grad) {
    if (ctx->n_classes == 2u) {
        return eval_binary_obj(ctx, theta, grad);
    }
    return eval_multinomial_obj(ctx, theta, grad);
}

/* Standard L-BFGS (m = 10) with backtracking Armijo + curvature guard */
static CraterStatus lbfgs_minimize(const LogisticObjCtx *ctx, size_t dim,
                                   size_t max_iter, double tol, double *x,
                                   size_t *n_iter_out) {
    const size_t M = 10u;
    double *g = (double *)crater_aligned_alloc(CRATER_SIMD_ALIGN, dim * sizeof(double));
    double *g_new =
        (double *)crater_aligned_alloc(CRATER_SIMD_ALIGN, dim * sizeof(double));
    double *x_new =
        (double *)crater_aligned_alloc(CRATER_SIMD_ALIGN, dim * sizeof(double));
    double *q = (double *)crater_aligned_alloc(CRATER_SIMD_ALIGN, dim * sizeof(double));
    double *d = (double *)crater_aligned_alloc(CRATER_SIMD_ALIGN, dim * sizeof(double));
    double *S = (double *)crater_aligned_calloc(CRATER_SIMD_ALIGN, M * dim,
                                                sizeof(double));
    double *Y = (double *)crater_aligned_calloc(CRATER_SIMD_ALIGN, M * dim,
                                                sizeof(double));
    double rho[10];
    double alpha_hist[10];
    if (!g || !g_new || !x_new || !q || !d || !S || !Y) {
        crater_aligned_free(g);
        crater_aligned_free(g_new);
        crater_aligned_free(x_new);
        crater_aligned_free(q);
        crater_aligned_free(d);
        crater_aligned_free(S);
        crater_aligned_free(Y);
        return CRATER_ERR_OOM;
    }

    double f = eval_logistic_obj(ctx, x, g);
    size_t hist_cnt = 0u;
    size_t hist_head = 0u;
    size_t iter = 0u;

    for (iter = 0u; iter < max_iter; ++iter) {
        double g_inf = 0.0;
        for (size_t i = 0u; i < dim; ++i) {
            double ag = fabs(g[i]);
            if (ag > g_inf) {
                g_inf = ag;
            }
        }
        if (g_inf <= tol) {
            break;
        }

        /* Two-loop L-BFGS recursion */
        memcpy(q, g, dim * sizeof(double));
        for (size_t k = 0u; k < hist_cnt; ++k) {
            size_t idx = (hist_head + M - 1u - k) % M;
            double a = rho[idx] * crater_ddot(dim, S + idx * dim, q);
            alpha_hist[idx] = a;
            crater_daxpy(dim, -a, Y + idx * dim, q);
        }
        double gamma = 1.0;
        if (hist_cnt > 0u) {
            size_t last = (hist_head + M - 1u) % M;
            double yy = crater_dnrm2_sq(dim, Y + last * dim);
            double sy = crater_ddot(dim, S + last * dim, Y + last * dim);
            if (yy > 1e-20 && sy > 0.0) {
                gamma = sy / yy;
            }
        }
        for (size_t i = 0u; i < dim; ++i) {
            d[i] = gamma * q[i];
        }
        for (size_t k = hist_cnt; k > 0u; --k) {
            size_t idx = (hist_head + M - k) % M;
            double b = rho[idx] * crater_ddot(dim, Y + idx * dim, d);
            crater_daxpy(dim, alpha_hist[idx] - b, S + idx * dim, d);
        }
        /* Descent direction = -d */
        crater_dscal(dim, -1.0, d);

        double dg = crater_ddot(dim, d, g);
        if (dg >= 0.0) {
            /* Reset to steepest descent */
            for (size_t i = 0u; i < dim; ++i) {
                d[i] = -g[i];
            }
            dg = -crater_dnrm2_sq(dim, g);
            hist_cnt = 0u;
        }

        /* Backtracking Armijo line search */
        double step = (iter == 0u) ? (1.0 / (sqrt(-dg) + 1.0)) : 1.0;
        double f_new = f;
        bool ls_ok = false;
        for (int ls = 0; ls < 30; ++ls) {
            memcpy(x_new, x, dim * sizeof(double));
            crater_daxpy(dim, step, d, x_new);
            f_new = eval_logistic_obj(ctx, x_new, g_new);
            if (isfinite(f_new) && f_new <= f + 1e-4 * step * dg) {
                ls_ok = true;
                break;
            }
            step *= 0.5;
        }
        if (!ls_ok) {
            break;
        }

        double *sk = S + hist_head * dim;
        double *yk = Y + hist_head * dim;
        for (size_t i = 0u; i < dim; ++i) {
            sk[i] = x_new[i] - x[i];
            yk[i] = g_new[i] - g[i];
        }
        double sy = crater_ddot(dim, sk, yk);
        if (sy > 1e-14) {
            rho[hist_head] = 1.0 / sy;
            hist_head = (hist_head + 1u) % M;
            if (hist_cnt < M) {
                hist_cnt++;
            }
        }

        double rel_df = fabs(f - f_new) / (fabs(f) > 1.0 ? fabs(f) : 1.0);
        memcpy(x, x_new, dim * sizeof(double));
        memcpy(g, g_new, dim * sizeof(double));
        f = f_new;
        if (rel_df <= 1e-12 && g_inf <= tol * 10.0) {
            iter++;
            break;
        }
    }

    if (n_iter_out) {
        *n_iter_out = iter;
    }
    crater_aligned_free(g);
    crater_aligned_free(g_new);
    crater_aligned_free(x_new);
    crater_aligned_free(q);
    crater_aligned_free(d);
    crater_aligned_free(S);
    crater_aligned_free(Y);
    return CRATER_OK;
}

void crater_logistic_init(CraterLogisticRegression *m, double C,
                          bool fit_intercept, size_t max_iter, double tol) {
    memset(m, 0, sizeof(*m));
    m->C = C > 0.0 ? C : 1.0;
    m->fit_intercept = fit_intercept;
    m->max_iter = max_iter > 0u ? max_iter : 200u;
    m->tol = tol > 0.0 ? tol : 1e-4;
}

void crater_logistic_set_balanced(CraterLogisticRegression *m, bool balanced) {
    if (m) {
        m->class_weight_balanced = balanced;
    }
}

void crater_logistic_destroy(CraterLogisticRegression *m) {
    if (!m) {
        return;
    }
    crater_aligned_free(m->classes);
    crater_aligned_free(m->coef);
    crater_aligned_free(m->intercept);
    memset(m, 0, sizeof(*m));
}

CraterStatus crater_logistic_fit(CraterLogisticRegression *m,
                                 const CraterMatrixView *X, const int64_t *y,
                                 const double *sample_weight) {
    if (!m || !X || !X->data || !y || X->n_rows == 0u || X->n_cols == 0u ||
        !(m->C > 0.0)) {
        return crater_set_last_error(CRATER_ERR_INVALID_ARG,
                                     "crater_logistic_fit: invalid arg");
    }
    double C = m->C, tol = m->tol;
    bool fi = m->fit_intercept, balanced = m->class_weight_balanced;
    size_t max_iter = m->max_iter;
    crater_logistic_destroy(m);
    m->C = C;
    m->fit_intercept = fi;
    m->max_iter = max_iter;
    m->tol = tol;
    m->class_weight_balanced = balanced;

    CraterLabelEncoder le;
    crater_label_encoder_init(&le);
    CraterStatus st = crater_label_encoder_fit(&le, y, X->n_rows);
    if (st != CRATER_OK) {
        return st;
    }
    if (le.n_classes < 2u) {
        crater_label_encoder_destroy(&le);
        return crater_set_last_error(
            CRATER_ERR_INVALID_ARG,
            "crater_logistic_fit: requires at least 2 classes");
    }
    int64_t *y_idx = (int64_t *)malloc(X->n_rows * sizeof(int64_t));
    if (!y_idx) {
        crater_label_encoder_destroy(&le);
        return CRATER_ERR_OOM;
    }
    crater_label_encoder_transform(&le, y, X->n_rows, y_idx);

    double *eff_w = NULL;
    st = crater_compute_clf_weights(y_idx, X->n_rows, le.n_classes,
                                    sample_weight, balanced, &eff_w);
    if (st != CRATER_OK) {
        free(y_idx);
        crater_label_encoder_destroy(&le);
        return st;
    }

    size_t n = X->n_rows, p = X->n_cols, k = le.n_classes;
    size_t n_rows_coef = (k == 2u) ? 1u : k;
    size_t stride_w = p + (fi ? 1u : 0u);
    size_t dim = n_rows_coef * stride_w;

    size_t nt = crater_get_num_threads();
    double *theta =
        (double *)crater_aligned_calloc(CRATER_SIMD_ALIGN, dim, sizeof(double));
    double *scores = (double *)crater_aligned_alloc(
        CRATER_SIMD_ALIGN, n * (k == 2u ? 1u : k) * sizeof(double));
    double *probs = (double *)crater_aligned_alloc(
        CRATER_SIMD_ALIGN, n * (k == 2u ? 1u : k) * sizeof(double));
    double *W_buf = (double *)crater_aligned_alloc(
        CRATER_SIMD_ALIGN, n_rows_coef * p * sizeof(double));
    double *Gw_buf = (double *)crater_aligned_alloc(
        CRATER_SIMD_ALIGN, n_rows_coef * p * sizeof(double));
    double *t_loss = (double *)calloc(nt, sizeof(double));
    double *t_gb = (double *)calloc(nt * n_rows_coef, sizeof(double));
    if (!theta || !scores || !probs || !W_buf || !Gw_buf || !t_loss || !t_gb) {
        crater_aligned_free(eff_w);
        crater_aligned_free(theta);
        crater_aligned_free(scores);
        crater_aligned_free(probs);
        crater_aligned_free(W_buf);
        crater_aligned_free(Gw_buf);
        free(t_loss);
        free(t_gb);
        free(y_idx);
        crater_label_encoder_destroy(&le);
        return CRATER_ERR_OOM;
    }

    LogisticObjCtx ctx = {X,     y_idx, eff_w,  k,      fi,   1.0 / C, scores,
                          probs, W_buf, Gw_buf, t_loss, t_gb, nt};
    st = lbfgs_minimize(&ctx, dim, max_iter, tol, theta, &m->n_iter);

    if (st == CRATER_OK) {
        m->n_features = p;
        m->n_classes = k;
        m->classes = (int64_t *)crater_aligned_alloc(CRATER_SIMD_ALIGN,
                                                     k * sizeof(int64_t));
        m->coef = (double *)crater_aligned_alloc(
            CRATER_SIMD_ALIGN, n_rows_coef * p * sizeof(double));
        m->intercept = (double *)crater_aligned_calloc(
            CRATER_SIMD_ALIGN, n_rows_coef, sizeof(double));
        if (!m->classes || !m->coef || !m->intercept) {
            crater_logistic_destroy(m);
            st = CRATER_ERR_OOM;
        } else {
            memcpy(m->classes, le.classes, k * sizeof(int64_t));
            for (size_t r = 0u; r < n_rows_coef; ++r) {
                memcpy(m->coef + r * p, theta + r * stride_w, p * sizeof(double));
                m->intercept[r] = fi ? theta[r * stride_w + p] : 0.0;
            }
            m->fitted = true;
        }
    }

    crater_aligned_free(eff_w);

    crater_aligned_free(theta);
    crater_aligned_free(scores);
    crater_aligned_free(probs);
    crater_aligned_free(W_buf);
    crater_aligned_free(Gw_buf);
    free(t_loss);
    free(t_gb);
    free(y_idx);
    crater_label_encoder_destroy(&le);
    return st;
}

CraterStatus crater_logistic_predict_proba(const CraterLogisticRegression *m,
                                           const CraterMatrixView *X,
                                           double *proba_out) {
    if (!m || !X || !X->data || !proba_out) {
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
        double *z = (double *)crater_aligned_alloc(CRATER_SIMD_ALIGN,
                                                   n * sizeof(double));
        if (!z) {
            return CRATER_ERR_OOM;
        }
        crater_dgemv(false, n, p, 1.0, X->data, X->stride, m->coef, 0.0, z);
        for (size_t i = 0u; i < n; ++i) {
            double p1 = sigmoid_stable(z[i] + m->intercept[0]);
            proba_out[i * 2u + 0u] = 1.0 - p1;
            proba_out[i * 2u + 1u] = p1;
        }
        crater_aligned_free(z);
        return CRATER_OK;
    }

    crater_dgemm(false, true, n, k, p, 1.0, X->data, X->stride, m->coef, p, 0.0,
                 proba_out, k);
    for (size_t i = 0u; i < n; ++i) {
        double *row = proba_out + i * k;
        double max_z = -1e300;
        for (size_t c = 0u; c < k; ++c) {
            row[c] += m->intercept[c];
            if (row[c] > max_z) {
                max_z = row[c];
            }
        }
        double sum = 0.0;
        for (size_t c = 0u; c < k; ++c) {
            row[c] = exp(row[c] - max_z);
            sum += row[c];
        }
        double inv = 1.0 / sum;
        for (size_t c = 0u; c < k; ++c) {
            row[c] *= inv;
        }
    }
    return CRATER_OK;
}

CraterStatus crater_logistic_predict(const CraterLogisticRegression *m,
                                     const CraterMatrixView *X,
                                     int64_t *y_out) {
    if (!m || !X || !y_out) {
        return CRATER_ERR_INVALID_ARG;
    }
    if (!m->fitted) {
        return CRATER_ERR_NOT_FITTED;
    }
    double *proba = (double *)crater_aligned_alloc(
        CRATER_SIMD_ALIGN, X->n_rows * m->n_classes * sizeof(double));
    if (!proba) {
        return CRATER_ERR_OOM;
    }
    CraterStatus st = crater_logistic_predict_proba(m, X, proba);
    if (st == CRATER_OK) {
        for (size_t i = 0u; i < X->n_rows; ++i) {
            const double *row = proba + i * m->n_classes;
            size_t best = 0u;
            double best_p = row[0];
            for (size_t c = 1u; c < m->n_classes; ++c) {
                if (row[c] > best_p) {
                    best_p = row[c];
                    best = c;
                }
            }
            y_out[i] = m->classes[best];
        }
    }
    crater_aligned_free(proba);
    return st;
}

CraterStatus crater_logistic_save(const CraterLogisticRegression *m,
                                  CraterWriter *w) {
    if (!m || !w || !m->fitted) {
        return CRATER_ERR_INVALID_ARG;
    }
    size_t n_rows_coef = (m->n_classes == 2u) ? 1u : m->n_classes;
    crater_writer_begin_model(w, CRATER_MODEL_LOGISTIC_REG);
    crater_write_f64(w, m->C);
    crater_write_u8(w, m->fit_intercept ? 1u : 0u);
    crater_write_u64(w, (uint64_t)m->n_features);
    crater_write_i64_array(w, m->classes, m->n_classes);
    crater_write_f64_array(w, m->coef, n_rows_coef * m->n_features);
    crater_write_f64_array(w, m->intercept, n_rows_coef);
    return crater_writer_finish_model(w);
}

CraterStatus crater_logistic_load(CraterLogisticRegression *m, CraterReader *r) {
    if (!m || !r) {
        return CRATER_ERR_INVALID_ARG;
    }
    CraterStatus st =
        crater_reader_verify_model(r, CRATER_MODEL_LOGISTIC_REG, NULL);
    if (st != CRATER_OK) {
        return st;
    }
    crater_logistic_destroy(m);
    m->C = crater_read_f64(r);
    m->fit_intercept = crater_read_u8(r) != 0u;
    m->n_features = (size_t)crater_read_u64(r);
    m->max_iter = 200u;
    m->tol = 1e-4;
    size_t nc = 0u, ni = 0u;
    st = crater_read_i64_array_alloc(r, &m->classes, &m->n_classes);
    if (st == CRATER_OK) {
        st = crater_read_f64_array_alloc(r, &m->coef, &nc);
    }
    if (st == CRATER_OK) {
        st = crater_read_f64_array_alloc(r, &m->intercept, &ni);
    }
    if (st != CRATER_OK) {
        crater_logistic_destroy(m);
        return st;
    }
    m->fitted = true;
    return CRATER_OK;
}
