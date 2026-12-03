#include "crater/preprocess.h"
#include "crater/thread_pool.h"
#include "crater/tree.h"

#include <math.h>
#include <stdatomic.h>
#include <stdlib.h>
#include <string.h>

/* =========================================================================
 * Random Forest Classifier (Parallel Tree Construction)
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
    memset(m, 0, sizeof(*m));
}

typedef struct RfClfFitCtx {
    CraterRandomForestClassifier *m;
    const double *X_col;
    const uint32_t *presorted;
    size_t n_rows;
    size_t n_cols;
    const int64_t *y_idx;
    size_t max_features;
    atomic_int err;
} RfClfFitCtx;

static void rf_clf_worker(size_t start, size_t end, size_t worker_id,
                          void *ctx_ptr) {
    (void)worker_id;
    RfClfFitCtx *ctx = (RfClfFitCtx *)ctx_ptr;
    CraterRandomForestClassifier *m = ctx->m;
    uint32_t *boot = NULL;
    if (m->params.bootstrap) {
        boot = (uint32_t *)malloc(ctx->n_rows * sizeof(uint32_t));
        if (!boot) {
            atomic_store(&ctx->err, (int)CRATER_ERR_OOM);
            return;
        }
    }

    for (size_t t = start; t < end; ++t) {
        if (atomic_load(&ctx->err) != (int)CRATER_OK) {
            break;
        }
        uint64_t tseed = m->params.seed + (uint64_t)t * 0x9e3779b97f4a7c15ull;
        CraterRng rng;
        crater_rng_seed(&rng, tseed ^ 0x517cc1b727220a95ull);
        if (m->params.bootstrap) {
            for (size_t i = 0u; i < ctx->n_rows; ++i) {
                boot[i] = (uint32_t)crater_rng_range(&rng, ctx->n_rows);
            }
        }
        CraterTreeParams tp = {.criterion = m->params.criterion,
                               .max_depth = m->params.max_depth,
                               .min_samples_split = m->params.min_samples_split,
                               .min_samples_leaf = m->params.min_samples_leaf,
                               .max_features = ctx->max_features,
                               .seed = tseed};
        crater_dt_clf_init(&m->trees[t], tp);
        CraterStatus st = crater_dt_clf_fit_colmajor(
            &m->trees[t], ctx->X_col, ctx->n_rows, ctx->n_cols, ctx->y_idx,
            m->n_classes, m->classes, m->params.bootstrap ? boot : NULL,
            ctx->n_rows, ctx->presorted);
        if (st != CRATER_OK) {
            atomic_store(&ctx->err, (int)st);
            break;
        }
    }
    free(boot);
}

CraterStatus crater_rf_clf_fit(CraterRandomForestClassifier *m,
                               const CraterMatrixView *X, const int64_t *y) {
    if (!m || !X || !X->data || !y || X->n_rows == 0u || X->n_cols == 0u) {
        return CRATER_ERR_INVALID_ARG;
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
    CraterMatrix Xt;
    if (!y_idx) {
        crater_label_encoder_destroy(&le);
        return CRATER_ERR_OOM;
    }
    crater_label_encoder_transform(&le, y, X->n_rows, y_idx);
    st = crater_matrix_transpose(X, &Xt);
    if (st != CRATER_OK) {
        free(y_idx);
        crater_label_encoder_destroy(&le);
        return st;
    }

    m->n_features = X->n_cols;
    m->n_classes = le.n_classes;
    m->classes = (int64_t *)crater_aligned_alloc(CRATER_SIMD_ALIGN,
                                                 le.n_classes * sizeof(int64_t));
    m->trees = (CraterDecisionTreeClassifier *)calloc(
        m->params.n_estimators, sizeof(CraterDecisionTreeClassifier));
    if (!m->classes || !m->trees) {
        crater_matrix_destroy(&Xt);
        free(y_idx);
        crater_label_encoder_destroy(&le);
        crater_rf_clf_destroy(m);
        return CRATER_ERR_OOM;
    }
    memcpy(m->classes, le.classes, le.n_classes * sizeof(int64_t));
    crater_label_encoder_destroy(&le);

    size_t max_feat = m->params.max_features;
    if (max_feat == 0u) {
        max_feat = (size_t)floor(sqrt((double)X->n_cols));
        if (max_feat < 1u) {
            max_feat = 1u;
        }
    }

    uint32_t *presorted = NULL;
    if (X->n_rows >= 256u) {
        crater_tree_presort_features(Xt.data, X->n_rows, X->n_cols, &presorted);
    }
    RfClfFitCtx ctx = {
        m, Xt.data, presorted, X->n_rows, X->n_cols, y_idx, max_feat, 0};
    atomic_init(&ctx.err, (int)CRATER_OK);
    crater_pool_parallel_for(crater_global_pool(), m->params.n_estimators, 1u,
                             rf_clf_worker, &ctx);

    st = (CraterStatus)atomic_load(&ctx.err);
    free(presorted);
    crater_matrix_destroy(&Xt);
    free(y_idx);
    if (st == CRATER_OK) {
        m->fitted = true;
    } else {
        crater_rf_clf_destroy(m);
    }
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
    crater_write_i64_array(w, m->classes, m->n_classes);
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
    st = crater_read_i64_array_alloc(r, &m->classes, &m->n_classes);
    if (st != CRATER_OK) {
        crater_rf_clf_destroy(m);
        return st;
    }
    m->trees = (CraterDecisionTreeClassifier *)calloc(
        m->params.n_estimators, sizeof(CraterDecisionTreeClassifier));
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
 * Random Forest Regressor (Parallel Tree Construction)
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
    memset(m, 0, sizeof(*m));
}

typedef struct RfRegFitCtx {
    CraterRandomForestRegressor *m;
    const double *X_col;
    const uint32_t *presorted;
    size_t n_rows;
    size_t n_cols;
    const double *y;
    size_t max_features;
    atomic_int err;
} RfRegFitCtx;

static void rf_reg_worker(size_t start, size_t end, size_t worker_id,
                          void *ctx_ptr) {
    (void)worker_id;
    RfRegFitCtx *ctx = (RfRegFitCtx *)ctx_ptr;
    CraterRandomForestRegressor *m = ctx->m;
    uint32_t *boot = NULL;
    if (m->params.bootstrap) {
        boot = (uint32_t *)malloc(ctx->n_rows * sizeof(uint32_t));
        if (!boot) {
            atomic_store(&ctx->err, (int)CRATER_ERR_OOM);
            return;
        }
    }
    for (size_t t = start; t < end; ++t) {
        if (atomic_load(&ctx->err) != (int)CRATER_OK) {
            break;
        }
        uint64_t tseed = m->params.seed + (uint64_t)t * 0x9e3779b97f4a7c15ull;
        CraterRng rng;
        crater_rng_seed(&rng, tseed ^ 0x517cc1b727220a95ull);
        if (m->params.bootstrap) {
            for (size_t i = 0u; i < ctx->n_rows; ++i) {
                boot[i] = (uint32_t)crater_rng_range(&rng, ctx->n_rows);
            }
        }
        CraterTreeParams tp = {.criterion = CRATER_CRITERION_MSE,
                               .max_depth = m->params.max_depth,
                               .min_samples_split = m->params.min_samples_split,
                               .min_samples_leaf = m->params.min_samples_leaf,
                               .max_features = ctx->max_features,
                               .seed = tseed};
        crater_dt_reg_init(&m->trees[t], tp);
        CraterStatus st = crater_dt_reg_fit_colmajor(
            &m->trees[t], ctx->X_col, ctx->n_rows, ctx->n_cols, ctx->y,
            m->params.bootstrap ? boot : NULL, ctx->n_rows, ctx->presorted);
        if (st != CRATER_OK) {
            atomic_store(&ctx->err, (int)st);
            break;
        }
    }
    free(boot);
}

CraterStatus crater_rf_reg_fit(CraterRandomForestRegressor *m,
                               const CraterMatrixView *X, const double *y) {
    if (!m || !X || !X->data || !y || X->n_rows == 0u || X->n_cols == 0u) {
        return CRATER_ERR_INVALID_ARG;
    }
    CraterRFParams params = m->params;
    crater_rf_reg_destroy(m);
    m->params = params;
    if (m->params.n_estimators == 0u) {
        m->params.n_estimators = 100u;
    }

    CraterMatrix Xt;
    CraterStatus st = crater_matrix_transpose(X, &Xt);
    if (st != CRATER_OK) {
        return st;
    }
    m->n_features = X->n_cols;
    m->trees = (CraterDecisionTreeRegressor *)calloc(
        m->params.n_estimators, sizeof(CraterDecisionTreeRegressor));
    if (!m->trees) {
        crater_matrix_destroy(&Xt);
        return CRATER_ERR_OOM;
    }

    size_t max_feat =
        m->params.max_features > 0u ? m->params.max_features : X->n_cols;
    uint32_t *presorted = NULL;
    if (X->n_rows >= 256u) {
        crater_tree_presort_features(Xt.data, X->n_rows, X->n_cols, &presorted);
    }
    RfRegFitCtx ctx = {
        m, Xt.data, presorted, X->n_rows, X->n_cols, y, max_feat, 0};
    atomic_init(&ctx.err, (int)CRATER_OK);
    crater_pool_parallel_for(crater_global_pool(), m->params.n_estimators, 1u,
                             rf_reg_worker, &ctx);

    st = (CraterStatus)atomic_load(&ctx.err);
    free(presorted);
    crater_matrix_destroy(&Xt);
    if (st == CRATER_OK) {
        m->fitted = true;
    } else {
        crater_rf_reg_destroy(m);
    }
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
    m->trees = (CraterDecisionTreeRegressor *)calloc(
        m->params.n_estimators, sizeof(CraterDecisionTreeRegressor));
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
