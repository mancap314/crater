#include "crater/preprocess.h"
#include "crater/thread_pool.h"
#include "crater/tree.h"

#include <math.h>
#include <stdatomic.h>
#include <stdlib.h>
#include <string.h>

/* =========================================================================
 * Random Forest Classifier (Parallel Tree Construction + MDI + OOB Score)
 * ========================================================================= */
void crater_rf_clf_init(CraterRandomForestClassifier *m, CraterRFParams params) {
    memset(m, 0, sizeof(*m));
    m->params = params;
    if (m->params.n_estimators == 0u) {
        m->params.n_estimators = 100u;
    }
    if (m->params.min_samples_split < 2u) {
        m->params.min_samples_split = 2u;
    }
    if (m->params.min_samples_leaf < 1u) {
        m->params.min_samples_leaf = 1u;
    }
}

void crater_rf_clf_destroy(CraterRandomForestClassifier *m) {
    if (!m) {
        return;
    }
    if (m->trees) {
        for (size_t i = 0u; i < m->params.n_estimators; ++i) {
            crater_dt_clf_destroy(&m->trees[i]);
        }
        free(m->trees);
    }
    crater_aligned_free(m->classes);
    crater_aligned_free(m->feature_importances);
    memset(m, 0, sizeof(*m));
}

typedef struct RfClfFitCtx {
    CraterRandomForestClassifier *m;
    const double *const *cols;
    const uint32_t *presorted;
    const double *sample_weight;
    size_t n_rows;
    size_t n_cols;
    const int64_t *y_idx;
    size_t max_features;
    double *t_oob_proba;   /* n_threads x n_rows x n_classes (optional) */
    uint32_t *t_oob_count; /* n_threads x n_rows (optional) */
    atomic_int err;
} RfClfFitCtx;

static void rf_clf_worker(size_t start, size_t end, size_t worker_id,
                          void *ctx_ptr) {
    RfClfFitCtx *ctx = (RfClfFitCtx *)ctx_ptr;
    CraterRandomForestClassifier *m = ctx->m;
    size_t n = ctx->n_rows, K = m->n_classes;
    uint32_t *boot = NULL;
    uint8_t *in_bag = NULL;
    if (m->params.bootstrap) {
        boot = (uint32_t *)malloc(n * sizeof(uint32_t));
        if (ctx->t_oob_proba) {
            in_bag = (uint8_t *)malloc(n * sizeof(uint8_t));
        }
        if (!boot || (ctx->t_oob_proba && !in_bag)) {
            free(boot);
            free(in_bag);
            atomic_store(&ctx->err, (int)CRATER_ERR_OOM);
            return;
        }
    }

    double *my_oob =
        ctx->t_oob_proba ? (ctx->t_oob_proba + worker_id * n * K) : NULL;
    uint32_t *my_cnt =
        ctx->t_oob_count ? (ctx->t_oob_count + worker_id * n) : NULL;

    for (size_t t = start; t < end; ++t) {
        if (atomic_load(&ctx->err) != (int)CRATER_OK) {
            break;
        }
        uint64_t tseed = m->params.seed + (uint64_t)t * 0x9e3779b97f4a7c15ull;
        CraterRng rng;
        crater_rng_seed(&rng, tseed ^ 0x517cc1b727220a95ull);
        if (m->params.bootstrap) {
            if (in_bag) {
                memset(in_bag, 0, n);
            }
            for (size_t i = 0u; i < n; ++i) {
                uint32_t idx = (uint32_t)crater_rng_range(&rng, n);
                boot[i] = idx;
                if (in_bag) {
                    in_bag[idx] = 1u;
                }
            }
        }
        CraterTreeParams tp = {.criterion = m->params.criterion,
                               .max_depth = m->params.max_depth,
                               .min_samples_split = m->params.min_samples_split,
                               .min_samples_leaf = m->params.min_samples_leaf,
                               .max_features = ctx->max_features,
                               .seed = tseed};
        crater_dt_clf_init(&m->trees[t], tp);
        CraterStatus st = crater_dt_clf_fit_columns(
            &m->trees[t], ctx->cols, n, ctx->n_cols, ctx->y_idx, K, m->classes,
            m->params.bootstrap ? boot : NULL, n, ctx->presorted,
            ctx->sample_weight);
        if (st != CRATER_OK) {
            atomic_store(&ctx->err, (int)st);
            break;
        }
        if (in_bag && my_oob && my_cnt) {
            const CraterDecisionTreeClassifier *tree = &m->trees[t];
            for (size_t i = 0u; i < n; ++i) {
                if (in_bag[i]) {
                    continue;
                }
                int32_t cur = 0;
                while (tree->nodes[cur].feature >= 0) {
                    cur = (ctx->cols[tree->nodes[cur].feature][i] <=
                           tree->nodes[cur].threshold)
                              ? tree->nodes[cur].left
                              : tree->nodes[cur].right;
                }
                const double *lp =
                    tree->leaf_probas + tree->nodes[cur].proba_offset;
                double *dst = my_oob + i * K;
                for (size_t c = 0u; c < K; ++c) {
                    dst[c] += lp[c];
                }
                my_cnt[i]++;
            }
        }
    }
    free(boot);
    free(in_bag);
}

CraterStatus crater_rf_clf_fit_columnar(CraterRandomForestClassifier *m,
                                        const CraterColumnarView *X,
                                        const int64_t *y,
                                        const double *sample_weight) {
    if (!m || !X || !X->cols || !y || X->n_rows == 0u || X->n_cols == 0u) {
        return crater_set_last_error(CRATER_ERR_INVALID_ARG,
                                     "crater_rf_clf_fit_columnar: invalid arg");
    }
    CraterRFParams params = m->params;
    crater_rf_clf_destroy(m);
    m->params = params;
    if (m->params.n_estimators == 0u) {
        m->params.n_estimators = 100u;
    }

    CraterLabelEncoder le;
    crater_label_encoder_init(&le);
    CraterStatus st = crater_label_encoder_fit(&le, y, X->n_rows);
    if (st != CRATER_OK) {
        return st;
    }
    int64_t *y_idx = (int64_t *)malloc(X->n_rows * sizeof(int64_t));
    if (!y_idx) {
        crater_label_encoder_destroy(&le);
        return CRATER_ERR_OOM;
    }
    crater_label_encoder_transform(&le, y, X->n_rows, y_idx);

    double *eff_w = NULL;
    st = crater_compute_clf_weights(y_idx, X->n_rows, le.n_classes,
                                    sample_weight,
                                    m->params.class_weight_balanced, &eff_w);
    if (st != CRATER_OK) {
        free(y_idx);
        crater_label_encoder_destroy(&le);
        return st;
    }

    size_t n = X->n_rows, p = X->n_cols, K = le.n_classes;
    m->n_features = p;
    m->n_classes = K;
    m->classes = (int64_t *)crater_aligned_alloc(CRATER_SIMD_ALIGN,
                                                 K * sizeof(int64_t));
    m->feature_importances =
        (double *)crater_aligned_calloc(CRATER_SIMD_ALIGN, p, sizeof(double));
    m->trees = (CraterDecisionTreeClassifier *)calloc(
        m->params.n_estimators, sizeof(CraterDecisionTreeClassifier));
    if (!m->classes || !m->feature_importances || !m->trees) {
        crater_aligned_free(eff_w);
        free(y_idx);
        crater_label_encoder_destroy(&le);
        crater_rf_clf_destroy(m);
        return CRATER_ERR_OOM;
    }
    memcpy(m->classes, le.classes, K * sizeof(int64_t));
    crater_label_encoder_destroy(&le);

    size_t max_feat = m->params.max_features;
    if (max_feat == 0u) {
        max_feat = (size_t)floor(sqrt((double)p));
        if (max_feat < 1u) {
            max_feat = 1u;
        }
    }

    size_t nt = crater_get_num_threads();
    bool do_oob = m->params.compute_oob_score && m->params.bootstrap;
    double *t_oob_proba = NULL;
    uint32_t *t_oob_count = NULL;
    if (do_oob) {
        t_oob_proba = (double *)calloc(nt * n * K, sizeof(double));
        t_oob_count = (uint32_t *)calloc(nt * n, sizeof(uint32_t));
        if (!t_oob_proba || !t_oob_count) {
            crater_aligned_free(eff_w);
            free(t_oob_proba);
            free(t_oob_count);
            free(y_idx);
            crater_rf_clf_destroy(m);
            return CRATER_ERR_OOM;
        }
    }

    uint32_t *presorted = NULL;
    if (n >= 256u) {
        crater_tree_presort_columns(X->cols, n, p, &presorted);
    }
    RfClfFitCtx ctx = {m,        X->cols,     presorted, eff_w,       n, p,
                       y_idx,    max_feat,    t_oob_proba, t_oob_count, 0};
    atomic_init(&ctx.err, (int)CRATER_OK);
    crater_pool_parallel_for(crater_global_pool(), m->params.n_estimators, 1u,
                             rf_clf_worker, &ctx);

    st = (CraterStatus)atomic_load(&ctx.err);
    crater_aligned_free(eff_w);
    free(presorted);

    if (st == CRATER_OK) {
        /* Aggregate MDI feature importances across trees */
        double imp_sum = 0.0;
        for (size_t t = 0u; t < m->params.n_estimators; ++t) {
            if (m->trees[t].feature_importances) {
                for (size_t f = 0u; f < p; ++f) {
                    m->feature_importances[f] +=
                        m->trees[t].feature_importances[f];
                }
            }
        }
        for (size_t f = 0u; f < p; ++f) {
            imp_sum += m->feature_importances[f];
        }
        if (imp_sum > 0.0) {
            double inv = 1.0 / imp_sum;
            for (size_t f = 0u; f < p; ++f) {
                m->feature_importances[f] *= inv;
            }
        }

        if (do_oob) {
            size_t evaluated = 0u, correct = 0u;
            for (size_t i = 0u; i < n; ++i) {
                uint32_t cnt = 0u;
                for (size_t w = 0u; w < nt; ++w) {
                    cnt += t_oob_count[w * n + i];
                }
                if (cnt == 0u) {
                    continue;
                }
                size_t best_c = 0u;
                double best_v = -1.0;
                for (size_t c = 0u; c < K; ++c) {
                    double s = 0.0;
                    for (size_t w = 0u; w < nt; ++w) {
                        s += t_oob_proba[(w * n + i) * K + c];
                    }
                    if (s > best_v) {
                        best_v = s;
                        best_c = c;
                    }
                }
                if ((int64_t)best_c == y_idx[i]) {
                    correct++;
                }
                evaluated++;
            }
            m->oob_score =
                evaluated > 0u ? ((double)correct / (double)evaluated) : 0.0;
        }
        m->fitted = true;
    } else {
        crater_rf_clf_destroy(m);
    }

    free(t_oob_proba);
    free(t_oob_count);
    free(y_idx);
    return st;
}

CraterStatus crater_rf_clf_fit(CraterRandomForestClassifier *m,
                               const CraterMatrixView *X, const int64_t *y,
                               const double *sample_weight) {
    if (!m || !X || !X->data || !y || X->n_rows == 0u || X->n_cols == 0u) {
        return crater_set_last_error(CRATER_ERR_INVALID_ARG,
                                     "crater_rf_clf_fit: invalid arg");
    }
    CraterMatrix Xt;
    CraterStatus st = crater_matrix_transpose(X, &Xt);
    if (st != CRATER_OK) {
        return st;
    }
    const double **cols = (const double **)malloc(X->n_cols * sizeof(double *));
    if (!cols) {
        crater_matrix_destroy(&Xt);
        return CRATER_ERR_OOM;
    }
    for (size_t f = 0u; f < X->n_cols; ++f) {
        cols[f] = Xt.data + f * X->n_rows;
    }
    CraterColumnarView view = {.n_rows = X->n_rows,
                               .n_cols = X->n_cols,
                               .cols = cols,
                               .validities = NULL};
    st = crater_rf_clf_fit_columnar(m, &view, y, sample_weight);
    free(cols);
    crater_matrix_destroy(&Xt);
    return st;
}

typedef struct RfClfPredCtx {
    const CraterRandomForestClassifier *m;
    const CraterMatrixView *X;
    double *proba_out;
} RfClfPredCtx;

static void rf_clf_pred_worker(size_t start, size_t end, size_t worker_id,
                               void *ctx_ptr) {
    (void)worker_id;
    const RfClfPredCtx *ctx = (const RfClfPredCtx *)ctx_ptr;
    const CraterRandomForestClassifier *m = ctx->m;
    size_t K = m->n_classes;
    size_t T = m->params.n_estimators;
    double inv_t = 1.0 / (double)T;

    for (size_t i = start; i < end; ++i) {
        const double *row = ctx->X->data + i * ctx->X->stride;
        double *out = ctx->proba_out + i * K;
        memset(out, 0, K * sizeof(double));
        for (size_t t = 0u; t < T; ++t) {
            const CraterDecisionTreeClassifier *tree = &m->trees[t];
            int32_t cur = 0;
            while (tree->nodes[cur].feature >= 0) {
                cur = (row[tree->nodes[cur].feature] <= tree->nodes[cur].threshold)
                          ? tree->nodes[cur].left
                          : tree->nodes[cur].right;
            }
            const double *lp = tree->leaf_probas + tree->nodes[cur].proba_offset;
            for (size_t c = 0u; c < K; ++c) {
                out[c] += lp[c];
            }
        }
        for (size_t c = 0u; c < K; ++c) {
            out[c] *= inv_t;
        }
    }
}

CraterStatus crater_rf_clf_predict_proba(const CraterRandomForestClassifier *m,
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
    RfClfPredCtx ctx = {m, X, proba_out};
    if (X->n_rows >= 256u) {
        crater_pool_parallel_for(crater_global_pool(), X->n_rows, 64u,
                                 rf_clf_pred_worker, &ctx);
    } else {
        rf_clf_pred_worker(0u, X->n_rows, 0u, &ctx);
    }
    return CRATER_OK;
}

CraterStatus crater_rf_clf_predict(const CraterRandomForestClassifier *m,
                                   const CraterMatrixView *X, int64_t *y_out) {
    if (!m || !X || !y_out) {
        return CRATER_ERR_INVALID_ARG;
    }
    if (!m->fitted) {
        return CRATER_ERR_NOT_FITTED;
    }
    double *proba = (double *)malloc(X->n_rows * m->n_classes * sizeof(double));
    if (!proba) {
        return CRATER_ERR_OOM;
    }
    CraterStatus st = crater_rf_clf_predict_proba(m, X, proba);
    if (st == CRATER_OK) {
        for (size_t i = 0u; i < X->n_rows; ++i) {
            const double *p = proba + i * m->n_classes;
            size_t best = 0u;
            for (size_t c = 1u; c < m->n_classes; ++c) {
                if (p[c] > p[best]) {
                    best = c;
                }
            }
            y_out[i] = m->classes[best];
        }
    }
    free(proba);
    return st;
}

CraterStatus crater_rf_clf_save(const CraterRandomForestClassifier *m,
                                CraterWriter *w) {
    if (!m || !w || !m->fitted) {
        return CRATER_ERR_INVALID_ARG;
    }
    crater_writer_begin_model(w, CRATER_MODEL_RF_CLF);
    crater_write_u64(w, (uint64_t)m->params.n_estimators);
    crater_write_u64(w, (uint64_t)m->n_features);
    crater_write_f64(w, m->oob_score);
    crater_write_i64_array(w, m->classes, m->n_classes);
    crater_write_f64_array(w, m->feature_importances, m->n_features);
    for (size_t t = 0u; t < m->params.n_estimators; ++t) {
        CraterWriter tw;
        crater_writer_init(&tw);
        CraterStatus st = crater_dt_clf_save(&m->trees[t], &tw);
        if (st != CRATER_OK) {
            crater_writer_destroy(&tw);
            return st;
        }
        crater_write_u64(w, (uint64_t)tw.len);
        crater_write_bytes(w, tw.data, tw.len);
        crater_writer_destroy(&tw);
    }
    return crater_writer_finish_model(w);
}

CraterStatus crater_rf_clf_load(CraterRandomForestClassifier *m,
                                CraterReader *r) {
    if (!m || !r) {
        return CRATER_ERR_INVALID_ARG;
    }
    CraterStatus st = crater_reader_verify_model(r, CRATER_MODEL_RF_CLF, NULL);
    if (st != CRATER_OK) {
        return st;
    }
    crater_rf_clf_destroy(m);
    m->params.n_estimators = (size_t)crater_read_u64(r);
    m->n_features = (size_t)crater_read_u64(r);
    m->oob_score = crater_read_f64(r);
    st = crater_read_i64_array_alloc(r, &m->classes, &m->n_classes);
    if (st == CRATER_OK) {
        size_t n_imp = 0u;
        st = crater_read_f64_array_alloc(r, &m->feature_importances, &n_imp);
        if (st == CRATER_OK && n_imp != m->n_features) {
            st = CRATER_ERR_FORMAT;
        }
    }
    if (st != CRATER_OK || m->params.n_estimators > 100000u ||
        m->params.n_estimators > (r->len - r->pos) / 24u) {
        crater_rf_clf_destroy(m);
        return st != CRATER_OK ? st : CRATER_ERR_FORMAT;
    }
    m->trees = (CraterDecisionTreeClassifier *)calloc(
        m->params.n_estimators > 0u ? m->params.n_estimators : 1u,
        sizeof(CraterDecisionTreeClassifier));
    if (!m->trees) {
        crater_rf_clf_destroy(m);
        return CRATER_ERR_OOM;
    }
    for (size_t t = 0u; t < m->params.n_estimators; ++t) {
        size_t tlen = (size_t)crater_read_u64(r);
        if (r->status != CRATER_OK || tlen > r->len - r->pos) {
            crater_rf_clf_destroy(m);
            return CRATER_ERR_FORMAT;
        }
        CraterReader tr;
        crater_reader_init(&tr, r->data + r->pos, tlen);
        r->pos += tlen;
        st = crater_dt_clf_load(&m->trees[t], &tr);
        if (st != CRATER_OK) {
            crater_rf_clf_destroy(m);
            return st;
        }
    }
    m->fitted = true;
    return CRATER_OK;
}

/* =========================================================================
 * Random Forest Regressor (Parallel Tree Construction + MDI + OOB Score)
 * ========================================================================= */
void crater_rf_reg_init(CraterRandomForestRegressor *m, CraterRFParams params) {
    memset(m, 0, sizeof(*m));
    m->params = params;
    m->params.criterion = CRATER_CRITERION_MSE;
    if (m->params.n_estimators == 0u) {
        m->params.n_estimators = 100u;
    }
    if (m->params.min_samples_split < 2u) {
        m->params.min_samples_split = 2u;
    }
    if (m->params.min_samples_leaf < 1u) {
        m->params.min_samples_leaf = 1u;
    }
}

void crater_rf_reg_destroy(CraterRandomForestRegressor *m) {
    if (!m) {
        return;
    }
    if (m->trees) {
        for (size_t i = 0u; i < m->params.n_estimators; ++i) {
            crater_dt_reg_destroy(&m->trees[i]);
        }
        free(m->trees);
    }
    crater_aligned_free(m->feature_importances);
    memset(m, 0, sizeof(*m));
}

typedef struct RfRegFitCtx {
    CraterRandomForestRegressor *m;
    const double *const *cols;
    const uint32_t *presorted;
    const double *sample_weight;
    size_t n_rows;
    size_t n_cols;
    const double *y;
    size_t max_features;
    double *t_oob_sum;     /* n_threads x n_rows (optional) */
    uint32_t *t_oob_count; /* n_threads x n_rows (optional) */
    atomic_int err;
} RfRegFitCtx;

static void rf_reg_worker(size_t start, size_t end, size_t worker_id,
                          void *ctx_ptr) {
    RfRegFitCtx *ctx = (RfRegFitCtx *)ctx_ptr;
    CraterRandomForestRegressor *m = ctx->m;
    size_t n = ctx->n_rows;
    uint32_t *boot = NULL;
    uint8_t *in_bag = NULL;
    if (m->params.bootstrap) {
        boot = (uint32_t *)malloc(n * sizeof(uint32_t));
        if (ctx->t_oob_sum) {
            in_bag = (uint8_t *)malloc(n * sizeof(uint8_t));
        }
        if (!boot || (ctx->t_oob_sum && !in_bag)) {
            free(boot);
            free(in_bag);
            atomic_store(&ctx->err, (int)CRATER_ERR_OOM);
            return;
        }
    }
    double *my_sum = ctx->t_oob_sum ? (ctx->t_oob_sum + worker_id * n) : NULL;
    uint32_t *my_cnt =
        ctx->t_oob_count ? (ctx->t_oob_count + worker_id * n) : NULL;

    for (size_t t = start; t < end; ++t) {
        if (atomic_load(&ctx->err) != (int)CRATER_OK) {
            break;
        }
        uint64_t tseed = m->params.seed + (uint64_t)t * 0x9e3779b97f4a7c15ull;
        CraterRng rng;
        crater_rng_seed(&rng, tseed ^ 0x517cc1b727220a95ull);
        if (m->params.bootstrap) {
            if (in_bag) {
                memset(in_bag, 0, n);
            }
            for (size_t i = 0u; i < n; ++i) {
                uint32_t idx = (uint32_t)crater_rng_range(&rng, n);
                boot[i] = idx;
                if (in_bag) {
                    in_bag[idx] = 1u;
                }
            }
        }
        CraterTreeParams tp = {.criterion = CRATER_CRITERION_MSE,
                               .max_depth = m->params.max_depth,
                               .min_samples_split = m->params.min_samples_split,
                               .min_samples_leaf = m->params.min_samples_leaf,
                               .max_features = ctx->max_features,
                               .seed = tseed};
        crater_dt_reg_init(&m->trees[t], tp);
        CraterStatus st = crater_dt_reg_fit_columns(
            &m->trees[t], ctx->cols, n, ctx->n_cols, ctx->y,
            m->params.bootstrap ? boot : NULL, n, ctx->presorted,
            ctx->sample_weight);
        if (st != CRATER_OK) {
            atomic_store(&ctx->err, (int)st);
            break;
        }
        if (in_bag && my_sum && my_cnt) {
            const CraterDecisionTreeRegressor *tree = &m->trees[t];
            for (size_t i = 0u; i < n; ++i) {
                if (in_bag[i]) {
                    continue;
                }
                int32_t cur = 0;
                while (tree->nodes[cur].feature >= 0) {
                    cur = (ctx->cols[tree->nodes[cur].feature][i] <=
                           tree->nodes[cur].threshold)
                              ? tree->nodes[cur].left
                              : tree->nodes[cur].right;
                }
                my_sum[i] += tree->nodes[cur].value;
                my_cnt[i]++;
            }
        }
    }
    free(boot);
    free(in_bag);
}

CraterStatus crater_rf_reg_fit_columnar(CraterRandomForestRegressor *m,
                                        const CraterColumnarView *X,
                                        const double *y,
                                        const double *sample_weight) {
    if (!m || !X || !X->cols || !y || X->n_rows == 0u || X->n_cols == 0u) {
        return crater_set_last_error(CRATER_ERR_INVALID_ARG,
                                     "crater_rf_reg_fit_columnar: invalid arg");
    }
    CraterStatus wst =
        crater_validate_sample_weight(sample_weight, X->n_rows, NULL);
    if (wst != CRATER_OK) {
        return wst;
    }
    CraterRFParams params = m->params;
    crater_rf_reg_destroy(m);
    m->params = params;
    if (m->params.n_estimators == 0u) {
        m->params.n_estimators = 100u;
    }

    size_t n = X->n_rows, p = X->n_cols;
    m->n_features = p;
    m->feature_importances =
        (double *)crater_aligned_calloc(CRATER_SIMD_ALIGN, p, sizeof(double));
    m->trees = (CraterDecisionTreeRegressor *)calloc(
        m->params.n_estimators, sizeof(CraterDecisionTreeRegressor));
    if (!m->feature_importances || !m->trees) {
        crater_rf_reg_destroy(m);
        return CRATER_ERR_OOM;
    }

    size_t max_feat = m->params.max_features > 0u ? m->params.max_features : p;
    size_t nt = crater_get_num_threads();
    bool do_oob = m->params.compute_oob_score && m->params.bootstrap;
    double *t_oob_sum = NULL;
    uint32_t *t_oob_count = NULL;
    if (do_oob) {
        t_oob_sum = (double *)calloc(nt * n, sizeof(double));
        t_oob_count = (uint32_t *)calloc(nt * n, sizeof(uint32_t));
        if (!t_oob_sum || !t_oob_count) {
            free(t_oob_sum);
            free(t_oob_count);
            crater_rf_reg_destroy(m);
            return CRATER_ERR_OOM;
        }
    }

    uint32_t *presorted = NULL;
    if (n >= 256u) {
        crater_tree_presort_columns(X->cols, n, p, &presorted);
    }
    RfRegFitCtx ctx = {m,        X->cols,   presorted, sample_weight, n, p, y,
                       max_feat, t_oob_sum, t_oob_count, 0};
    atomic_init(&ctx.err, (int)CRATER_OK);
    crater_pool_parallel_for(crater_global_pool(), m->params.n_estimators, 1u,
                             rf_reg_worker, &ctx);

    CraterStatus st = (CraterStatus)atomic_load(&ctx.err);
    free(presorted);

    if (st == CRATER_OK) {
        double imp_sum = 0.0;
        for (size_t t = 0u; t < m->params.n_estimators; ++t) {
            if (m->trees[t].feature_importances) {
                for (size_t f = 0u; f < p; ++f) {
                    m->feature_importances[f] +=
                        m->trees[t].feature_importances[f];
                }
            }
        }
        for (size_t f = 0u; f < p; ++f) {
            imp_sum += m->feature_importances[f];
        }
        if (imp_sum > 0.0) {
            double inv = 1.0 / imp_sum;
            for (size_t f = 0u; f < p; ++f) {
                m->feature_importances[f] *= inv;
            }
        }

        if (do_oob) {
            double mean_y = 0.0;
            size_t eval_n = 0u;
            for (size_t i = 0u; i < n; ++i) {
                uint32_t cnt = 0u;
                for (size_t w = 0u; w < nt; ++w) {
                    cnt += t_oob_count[w * n + i];
                }
                if (cnt > 0u) {
                    mean_y += y[i];
                    eval_n++;
                }
            }
            if (eval_n > 0u) {
                mean_y /= (double)eval_n;
                double ss_res = 0.0, ss_tot = 0.0;
                for (size_t i = 0u; i < n; ++i) {
                    uint32_t cnt = 0u;
                    double s = 0.0;
                    for (size_t w = 0u; w < nt; ++w) {
                        cnt += t_oob_count[w * n + i];
                        s += t_oob_sum[w * n + i];
                    }
                    if (cnt > 0u) {
                        double pred = s / (double)cnt;
                        double e = y[i] - pred;
                        double d = y[i] - mean_y;
                        ss_res += e * e;
                        ss_tot += d * d;
                    }
                }
                m->oob_score =
                    (ss_tot > 0.0) ? (1.0 - ss_res / ss_tot) : 0.0;
            }
        }
        m->fitted = true;
    } else {
        crater_rf_reg_destroy(m);
    }

    free(t_oob_sum);
    free(t_oob_count);
    return st;
}

CraterStatus crater_rf_reg_fit(CraterRandomForestRegressor *m,
                               const CraterMatrixView *X, const double *y,
                               const double *sample_weight) {
    if (!m || !X || !X->data || !y || X->n_rows == 0u || X->n_cols == 0u) {
        return crater_set_last_error(CRATER_ERR_INVALID_ARG,
                                     "crater_rf_reg_fit: invalid arg");
    }
    CraterMatrix Xt;
    CraterStatus st = crater_matrix_transpose(X, &Xt);
    if (st != CRATER_OK) {
        return st;
    }
    const double **cols = (const double **)malloc(X->n_cols * sizeof(double *));
    if (!cols) {
        crater_matrix_destroy(&Xt);
        return CRATER_ERR_OOM;
    }
    for (size_t f = 0u; f < X->n_cols; ++f) {
        cols[f] = Xt.data + f * X->n_rows;
    }
    CraterColumnarView view = {.n_rows = X->n_rows,
                               .n_cols = X->n_cols,
                               .cols = cols,
                               .validities = NULL};
    st = crater_rf_reg_fit_columnar(m, &view, y, sample_weight);
    free(cols);
    crater_matrix_destroy(&Xt);
    return st;
}

typedef struct RfRegPredCtx {
    const CraterRandomForestRegressor *m;
    const CraterMatrixView *X;
    double *y_out;
} RfRegPredCtx;

static void rf_reg_pred_worker(size_t start, size_t end, size_t worker_id,
                               void *ctx_ptr) {
    (void)worker_id;
    const RfRegPredCtx *ctx = (const RfRegPredCtx *)ctx_ptr;
    const CraterRandomForestRegressor *m = ctx->m;
    size_t T = m->params.n_estimators;
    double inv_t = 1.0 / (double)T;

    for (size_t i = start; i < end; ++i) {
        const double *row = ctx->X->data + i * ctx->X->stride;
        double sum = 0.0;
        for (size_t t = 0u; t < T; ++t) {
            const CraterDecisionTreeRegressor *tree = &m->trees[t];
            int32_t cur = 0;
            while (tree->nodes[cur].feature >= 0) {
                cur = (row[tree->nodes[cur].feature] <= tree->nodes[cur].threshold)
                          ? tree->nodes[cur].left
                          : tree->nodes[cur].right;
            }
            sum += tree->nodes[cur].value;
        }
        ctx->y_out[i] = sum * inv_t;
    }
}

CraterStatus crater_rf_reg_predict(const CraterRandomForestRegressor *m,
                                   const CraterMatrixView *X, double *y_out) {
    if (!m || !X || !X->data || !y_out) {
        return CRATER_ERR_INVALID_ARG;
    }
    if (!m->fitted) {
        return CRATER_ERR_NOT_FITTED;
    }
    if (X->n_cols != m->n_features) {
        return CRATER_ERR_SHAPE;
    }
    RfRegPredCtx ctx = {m, X, y_out};
    if (X->n_rows >= 256u) {
        crater_pool_parallel_for(crater_global_pool(), X->n_rows, 64u,
                                 rf_reg_pred_worker, &ctx);
    } else {
        rf_reg_pred_worker(0u, X->n_rows, 0u, &ctx);
    }
    return CRATER_OK;
}

CraterStatus crater_rf_reg_save(const CraterRandomForestRegressor *m,
                                CraterWriter *w) {
    if (!m || !w || !m->fitted) {
        return CRATER_ERR_INVALID_ARG;
    }
    crater_writer_begin_model(w, CRATER_MODEL_RF_REG);
    crater_write_u64(w, (uint64_t)m->params.n_estimators);
    crater_write_u64(w, (uint64_t)m->n_features);
    crater_write_f64(w, m->oob_score);
    crater_write_f64_array(w, m->feature_importances, m->n_features);
    for (size_t t = 0u; t < m->params.n_estimators; ++t) {
        CraterWriter tw;
        crater_writer_init(&tw);
        CraterStatus st = crater_dt_reg_save(&m->trees[t], &tw);
        if (st != CRATER_OK) {
            crater_writer_destroy(&tw);
            return st;
        }
        crater_write_u64(w, (uint64_t)tw.len);
        crater_write_bytes(w, tw.data, tw.len);
        crater_writer_destroy(&tw);
    }
    return crater_writer_finish_model(w);
}

CraterStatus crater_rf_reg_load(CraterRandomForestRegressor *m,
                                CraterReader *r) {
    if (!m || !r) {
        return CRATER_ERR_INVALID_ARG;
    }
    CraterStatus st = crater_reader_verify_model(r, CRATER_MODEL_RF_REG, NULL);
    if (st != CRATER_OK) {
        return st;
    }
    crater_rf_reg_destroy(m);
    m->params.n_estimators = (size_t)crater_read_u64(r);
    m->n_features = (size_t)crater_read_u64(r);
    m->oob_score = crater_read_f64(r);
    size_t n_imp = 0u;
    st = crater_read_f64_array_alloc(r, &m->feature_importances, &n_imp);
    if (st != CRATER_OK || n_imp != m->n_features ||
        m->params.n_estimators > 100000u ||
        m->params.n_estimators > (r->len - r->pos) / 24u) {
        crater_rf_reg_destroy(m);
        return st != CRATER_OK ? st : CRATER_ERR_FORMAT;
    }
    m->trees = (CraterDecisionTreeRegressor *)calloc(
        m->params.n_estimators > 0u ? m->params.n_estimators : 1u,
        sizeof(CraterDecisionTreeRegressor));
    if (!m->trees) {
        crater_rf_reg_destroy(m);
        return CRATER_ERR_OOM;
    }
    for (size_t t = 0u; t < m->params.n_estimators; ++t) {
        size_t tlen = (size_t)crater_read_u64(r);
        if (r->status != CRATER_OK || tlen > r->len - r->pos) {
            crater_rf_reg_destroy(m);
            return CRATER_ERR_FORMAT;
        }
        CraterReader tr;
        crater_reader_init(&tr, r->data + r->pos, tlen);
        r->pos += tlen;
        st = crater_dt_reg_load(&m->trees[t], &tr);
        if (st != CRATER_OK) {
            crater_rf_reg_destroy(m);
            return st;
        }
    }
    m->fitted = true;
    return CRATER_OK;
}
