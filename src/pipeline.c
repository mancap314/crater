#include "crater/pipeline.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

/* =========================================================================
 * Helper: write/read a length-prefixed sub-blob for nested CRTR models
 * ========================================================================= */
static CraterStatus write_sub_writer(CraterWriter *dst, const CraterWriter *sub) {
    if (sub->status != CRATER_OK) {
        return sub->status;
    }
    crater_write_u64(dst, (uint64_t)sub->len);
    crater_write_bytes(dst, sub->data, sub->len);
    return dst->status;
}

static CraterStatus read_sub_reader(CraterReader *src, CraterReader *sub_out) {
    size_t len = (size_t)crater_read_u64(src);
    if (src->status != CRATER_OK || len > src->len - src->pos) {
        src->status = CRATER_ERR_FORMAT;
        return crater_set_last_error(CRATER_ERR_FORMAT,
                                     "pipeline/ct: truncated nested model blob");
    }
    crater_reader_init(sub_out, src->data + src->pos, len);
    src->pos += len;
    return CRATER_OK;
}

/* =========================================================================
 * ColumnTransformer
 * ========================================================================= */
static void destroy_ct_transformer(CraterColTransformKind kind, void *t) {
    if (!t) {
        return;
    }
    switch (kind) {
    case CRATER_CT_STANDARD_SCALER:
        crater_standard_scaler_destroy((CraterStandardScaler *)t);
        break;
    case CRATER_CT_MINMAX_SCALER:
        crater_minmax_scaler_destroy((CraterMinMaxScaler *)t);
        break;
    case CRATER_CT_ROBUST_SCALER:
        crater_robust_scaler_destroy((CraterRobustScaler *)t);
        break;
    case CRATER_CT_MAXABS_SCALER:
        crater_maxabs_scaler_destroy((CraterMaxAbsScaler *)t);
        break;
    case CRATER_CT_SIMPLE_IMPUTER:
        crater_simple_imputer_destroy((CraterSimpleImputer *)t);
        break;
    case CRATER_CT_PCA:
        crater_pca_destroy((CraterPCA *)t);
        break;
    case CRATER_CT_ONEHOT_ENCODER:
        crater_onehot_encoder_destroy((CraterOneHotEncoder *)t);
        break;
    case CRATER_CT_POLY_FEATURES:
    case CRATER_CT_PASSTHROUGH:
    case CRATER_CT_NORMALIZER:
    default:
        break;
    }
    free(t);
}

void crater_col_transformer_init(CraterColumnTransformer *ct) {
    memset(ct, 0, sizeof(*ct));
}

void crater_col_transformer_destroy(CraterColumnTransformer *ct) {
    if (!ct) {
        return;
    }
    for (size_t i = 0u; i < ct->n_entries; ++i) {
        free(ct->entries[i].col_indices);
        if (ct->entries[i].owns_transformer) {
            destroy_ct_transformer(ct->entries[i].kind,
                                   ct->entries[i].transformer);
        }
    }
    free(ct->entries);
    memset(ct, 0, sizeof(*ct));
}

static CraterStatus ct_ensure_cap(CraterColumnTransformer *ct) {
    if (ct->n_entries < ct->cap_entries) {
        return CRATER_OK;
    }
    size_t nc = ct->cap_entries ? ct->cap_entries * 2u : 4u;
    CraterColTransformEntry *ne = (CraterColTransformEntry *)realloc(
        ct->entries, nc * sizeof(CraterColTransformEntry));
    if (!ne) {
        return CRATER_ERR_OOM;
    }
    ct->entries = ne;
    ct->cap_entries = nc;
    return CRATER_OK;
}

static CraterStatus ct_add_internal(CraterColumnTransformer *ct,
                                    CraterColTransformKind kind,
                                    void *transformer, CraterNormKind norm,
                                    const size_t *col_indices, size_t n_cols,
                                    bool owns) {
    if (!ct || !col_indices || n_cols == 0u) {
        return crater_set_last_error(CRATER_ERR_INVALID_ARG,
                                     "crater_col_transformer_add: invalid arg");
    }
    if (kind != CRATER_CT_PASSTHROUGH && kind != CRATER_CT_NORMALIZER &&
        !transformer) {
        return crater_set_last_error(
            CRATER_ERR_INVALID_ARG,
            "crater_col_transformer_add: null transformer");
    }
    CraterStatus st = ct_ensure_cap(ct);
    if (st != CRATER_OK) {
        return st;
    }
    size_t *idx_copy = (size_t *)malloc(n_cols * sizeof(size_t));
    if (!idx_copy) {
        return CRATER_ERR_OOM;
    }
    memcpy(idx_copy, col_indices, n_cols * sizeof(size_t));
    CraterColTransformEntry *e = &ct->entries[ct->n_entries++];
    e->kind = kind;
    e->transformer = transformer;
    e->norm_kind = norm;
    e->col_indices = idx_copy;
    e->n_cols = n_cols;
    e->owns_transformer = owns;
    return CRATER_OK;
}

CraterStatus crater_col_transformer_add(CraterColumnTransformer *ct,
                                        CraterColTransformKind kind,
                                        void *transformer,
                                        const size_t *col_indices,
                                        size_t n_cols) {
    return ct_add_internal(ct, kind, transformer, CRATER_NORM_L2, col_indices,
                           n_cols, false);
}

CraterStatus crater_col_transformer_add_passthrough(CraterColumnTransformer *ct,
                                                    const size_t *col_indices,
                                                    size_t n_cols) {
    return ct_add_internal(ct, CRATER_CT_PASSTHROUGH, NULL, CRATER_NORM_L2,
                           col_indices, n_cols, false);
}

CraterStatus crater_col_transformer_add_normalizer(CraterColumnTransformer *ct,
                                                   CraterNormKind norm,
                                                   const size_t *col_indices,
                                                   size_t n_cols) {
    return ct_add_internal(ct, CRATER_CT_NORMALIZER, NULL, norm, col_indices,
                           n_cols, false);
}

static CraterStatus slice_columns(const CraterMatrixView *X,
                                  const size_t *col_indices, size_t n_cols,
                                  CraterMatrix *out) {
    for (size_t j = 0u; j < n_cols; ++j) {
        if (col_indices[j] >= X->n_cols) {
            return crater_set_last_error(
                CRATER_ERR_SHAPE,
                "ColumnTransformer: column index %zu out of bounds (n_cols=%zu)",
                col_indices[j], X->n_cols);
        }
    }
    CraterStatus st = crater_matrix_init(out, X->n_rows, n_cols);
    if (st != CRATER_OK) {
        return st;
    }
    for (size_t i = 0u; i < X->n_rows; ++i) {
        const double *src = X->data + i * X->stride;
        double *dst = out->data + i * out->stride;
        for (size_t j = 0u; j < n_cols; ++j) {
            dst[j] = src[col_indices[j]];
        }
    }
    return CRATER_OK;
}

static CraterStatus apply_ct_entry(const CraterColTransformEntry *e,
                                   bool do_fit, const CraterMatrixView *X,
                                   CraterMatrix *block_out) {
    CraterMatrix sub;
    CraterStatus st = slice_columns(X, e->col_indices, e->n_cols, &sub);
    if (st != CRATER_OK) {
        return st;
    }
    CraterMatrixView sv = crater_matrix_as_view(&sub);
    switch (e->kind) {
    case CRATER_CT_PASSTHROUGH:
        *block_out = sub;
        return CRATER_OK;
    case CRATER_CT_STANDARD_SCALER: {
        CraterStandardScaler *s = (CraterStandardScaler *)e->transformer;
        st = do_fit ? crater_standard_scaler_fit_transform(s, &sv, block_out)
                    : crater_standard_scaler_transform(s, &sv, block_out);
        break;
    }
    case CRATER_CT_MINMAX_SCALER: {
        CraterMinMaxScaler *s = (CraterMinMaxScaler *)e->transformer;
        if (do_fit) {
            st = crater_minmax_scaler_fit(s, &sv);
        }
        if (st == CRATER_OK) {
            st = crater_minmax_scaler_transform(s, &sv, block_out);
        }
        break;
    }
    case CRATER_CT_ROBUST_SCALER: {
        CraterRobustScaler *s = (CraterRobustScaler *)e->transformer;
        if (do_fit) {
            st = crater_robust_scaler_fit(s, &sv);
        }
        if (st == CRATER_OK) {
            st = crater_robust_scaler_transform(s, &sv, block_out);
        }
        break;
    }
    case CRATER_CT_MAXABS_SCALER: {
        CraterMaxAbsScaler *s = (CraterMaxAbsScaler *)e->transformer;
        if (do_fit) {
            st = crater_maxabs_scaler_fit(s, &sv);
        }
        if (st == CRATER_OK) {
            st = crater_maxabs_scaler_transform(s, &sv, block_out);
        }
        break;
    }
    case CRATER_CT_NORMALIZER:
        st = crater_normalize(&sv, e->norm_kind, block_out);
        break;
    case CRATER_CT_SIMPLE_IMPUTER: {
        CraterSimpleImputer *s = (CraterSimpleImputer *)e->transformer;
        if (do_fit) {
            st = crater_simple_imputer_fit(s, &sv);
        }
        if (st == CRATER_OK) {
            st = crater_simple_imputer_transform(s, &sv, block_out);
        }
        break;
    }
    case CRATER_CT_POLY_FEATURES: {
        const CraterPolynomialFeatures *pf =
            (const CraterPolynomialFeatures *)e->transformer;
        st = crater_poly_transform(pf, &sv, block_out);
        break;
    }
    case CRATER_CT_PCA: {
        CraterPCA *pca = (CraterPCA *)e->transformer;
        st = do_fit ? crater_pca_fit_transform(pca, &sv, block_out)
                    : crater_pca_transform(pca, &sv, block_out);
        break;
    }
    case CRATER_CT_ONEHOT_ENCODER: {
        CraterOneHotEncoder *ohe = (CraterOneHotEncoder *)e->transformer;
        size_t total = sv.n_rows * sv.n_cols;
        int64_t *cats = (int64_t *)malloc(total * sizeof(int64_t));
        if (!cats) {
            st = CRATER_ERR_OOM;
        } else {
            for (size_t i = 0u; i < sv.n_rows; ++i) {
                for (size_t j = 0u; j < sv.n_cols; ++j) {
                    cats[i * sv.n_cols + j] =
                        (int64_t)llround(sv.data[i * sv.stride + j]);
                }
            }
            if (do_fit) {
                st = crater_onehot_encoder_fit(ohe, cats, sv.n_rows, sv.n_cols);
            }
            if (st == CRATER_OK) {
                st = crater_onehot_encoder_transform(ohe, cats, sv.n_rows,
                                                     sv.n_cols, block_out);
            }
            free(cats);
        }
        break;
    }
    default:
        st = CRATER_ERR_UNSUPPORTED;
        break;
    }
    crater_matrix_destroy(&sub);
    return st;
}

static CraterStatus run_col_transformer(const CraterColumnTransformer *ct,
                                        bool do_fit, const CraterMatrixView *X,
                                        CraterMatrix *X_out,
                                        size_t *out_n_cols) {
    if (!ct || !X || !X->data || !X_out || ct->n_entries == 0u) {
        return crater_set_last_error(CRATER_ERR_INVALID_ARG,
                                     "ColumnTransformer: invalid arguments");
    }
    if (!do_fit && !ct->fitted) {
        return CRATER_ERR_NOT_FITTED;
    }
    if (!do_fit && X->n_cols != ct->n_input_features) {
        return CRATER_ERR_SHAPE;
    }

    CraterMatrix *blocks =
        (CraterMatrix *)calloc(ct->n_entries, sizeof(CraterMatrix));
    if (!blocks) {
        return CRATER_ERR_OOM;
    }
    size_t total_cols = 0u;
    CraterStatus st = CRATER_OK;
    for (size_t e = 0u; e < ct->n_entries; ++e) {
        st = apply_ct_entry(&ct->entries[e], do_fit, X, &blocks[e]);
        if (st != CRATER_OK) {
            break;
        }
        total_cols += blocks[e].n_cols;
    }
    if (st == CRATER_OK) {
        st = crater_matrix_init(X_out, X->n_rows, total_cols);
    }
    if (st == CRATER_OK) {
        size_t col_off = 0u;
        for (size_t e = 0u; e < ct->n_entries; ++e) {
            size_t bc = blocks[e].n_cols;
            for (size_t i = 0u; i < X->n_rows; ++i) {
                memcpy(X_out->data + i * X_out->stride + col_off,
                       blocks[e].data + i * blocks[e].stride,
                       bc * sizeof(double));
            }
            col_off += bc;
        }
        if (out_n_cols) {
            *out_n_cols = total_cols;
        }
    }
    for (size_t e = 0u; e < ct->n_entries; ++e) {
        crater_matrix_destroy(&blocks[e]);
    }
    free(blocks);
    return st;
}

CraterStatus crater_col_transformer_fit_transform(CraterColumnTransformer *ct,
                                                  const CraterMatrixView *X,
                                                  CraterMatrix *X_out) {
    size_t out_cols = 0u;
    CraterStatus st = run_col_transformer(ct, true, X, X_out, &out_cols);
    if (st == CRATER_OK) {
        ct->fitted = true;
        ct->n_input_features = X->n_cols;
        ct->n_output_features = out_cols;
    }
    return st;
}

CraterStatus crater_col_transformer_transform(const CraterColumnTransformer *ct,
                                              const CraterMatrixView *X,
                                              CraterMatrix *X_out) {
    return run_col_transformer(ct, false, X, X_out, NULL);
}

CraterStatus crater_col_transformer_save(const CraterColumnTransformer *ct,
                                         CraterWriter *w) {
    if (!ct || !w || !ct->fitted) {
        return CRATER_ERR_INVALID_ARG;
    }
    crater_writer_begin_model(w, CRATER_MODEL_COLUMN_TRANSFORMER);
    crater_write_u64(w, (uint64_t)ct->n_input_features);
    crater_write_u64(w, (uint64_t)ct->n_output_features);
    crater_write_u64(w, (uint64_t)ct->n_entries);
    for (size_t i = 0u; i < ct->n_entries; ++i) {
        const CraterColTransformEntry *e = &ct->entries[i];
        crater_write_u32(w, (uint32_t)e->kind);
        crater_write_u64(w, (uint64_t)e->n_cols);
        for (size_t j = 0u; j < e->n_cols; ++j) {
            crater_write_u64(w, (uint64_t)e->col_indices[j]);
        }
        if (e->kind == CRATER_CT_PASSTHROUGH) {
            continue;
        }
        if (e->kind == CRATER_CT_NORMALIZER) {
            crater_write_u32(w, (uint32_t)e->norm_kind);
            continue;
        }
        if (e->kind == CRATER_CT_POLY_FEATURES) {
            const CraterPolynomialFeatures *pf =
                (const CraterPolynomialFeatures *)e->transformer;
            crater_write_u64(w, (uint64_t)pf->degree);
            crater_write_u8(w, pf->interaction_only ? 1u : 0u);
            crater_write_u8(w, pf->include_bias ? 1u : 0u);
            continue;
        }
        CraterWriter sw;
        crater_writer_init(&sw);
        CraterStatus st = CRATER_OK;
        switch (e->kind) {
        case CRATER_CT_STANDARD_SCALER:
            st = crater_standard_scaler_save(
                (const CraterStandardScaler *)e->transformer, &sw);
            break;
        case CRATER_CT_MINMAX_SCALER:
            st = crater_minmax_scaler_save(
                (const CraterMinMaxScaler *)e->transformer, &sw);
            break;
        case CRATER_CT_ROBUST_SCALER:
            st = crater_robust_scaler_save(
                (const CraterRobustScaler *)e->transformer, &sw);
            break;
        case CRATER_CT_MAXABS_SCALER:
            st = crater_maxabs_scaler_save(
                (const CraterMaxAbsScaler *)e->transformer, &sw);
            break;
        case CRATER_CT_SIMPLE_IMPUTER:
            st = crater_simple_imputer_save(
                (const CraterSimpleImputer *)e->transformer, &sw);
            break;
        case CRATER_CT_PCA:
            st = crater_pca_save((const CraterPCA *)e->transformer, &sw);
            break;
        case CRATER_CT_ONEHOT_ENCODER:
            st = crater_onehot_encoder_save(
                (const CraterOneHotEncoder *)e->transformer, &sw);
            break;
        default:
            st = CRATER_ERR_UNSUPPORTED;
            break;
        }
        if (st == CRATER_OK) {
            st = write_sub_writer(w, &sw);
        }
        crater_writer_destroy(&sw);
        if (st != CRATER_OK) {
            return st;
        }
    }
    return crater_writer_finish_model(w);
}

CraterStatus crater_col_transformer_load(CraterColumnTransformer *ct,
                                         CraterReader *r) {
    if (!ct || !r) {
        return CRATER_ERR_INVALID_ARG;
    }
    CraterStatus st =
        crater_reader_verify_model(r, CRATER_MODEL_COLUMN_TRANSFORMER, NULL);
    if (st != CRATER_OK) {
        return st;
    }
    crater_col_transformer_destroy(ct);
    ct->n_input_features = (size_t)crater_read_u64(r);
    ct->n_output_features = (size_t)crater_read_u64(r);
    size_t n_ent = (size_t)crater_read_u64(r);
    if (r->status != CRATER_OK || n_ent > 10000u ||
        n_ent > (r->len - r->pos) / 12u) {
        crater_col_transformer_destroy(ct);
        return CRATER_ERR_FORMAT;
    }
    for (size_t i = 0u; i < n_ent; ++i) {
        CraterColTransformKind kind =
            (CraterColTransformKind)crater_read_u32(r);
        size_t nc = (size_t)crater_read_u64(r);
        if (r->status != CRATER_OK || nc == 0u || nc > (r->len - r->pos) / 8u) {
            crater_col_transformer_destroy(ct);
            return CRATER_ERR_FORMAT;
        }
        size_t *cols = (size_t *)malloc(nc * sizeof(size_t));
        if (!cols) {
            crater_col_transformer_destroy(ct);
            return CRATER_ERR_OOM;
        }
        for (size_t j = 0u; j < nc; ++j) {
            cols[j] = (size_t)crater_read_u64(r);
        }
        if (r->status != CRATER_OK) {
            free(cols);
            crater_col_transformer_destroy(ct);
            return CRATER_ERR_FORMAT;
        }
        void *t = NULL;
        CraterNormKind nk = CRATER_NORM_L2;
        if (kind == CRATER_CT_PASSTHROUGH) {
            st = ct_add_internal(ct, kind, NULL, nk, cols, nc, false);
            free(cols);
            if (st != CRATER_OK) {
                crater_col_transformer_destroy(ct);
                return st;
            }
            continue;
        }
        if (kind == CRATER_CT_NORMALIZER) {
            nk = (CraterNormKind)crater_read_u32(r);
            st = (r->status == CRATER_OK)
                     ? ct_add_internal(ct, kind, NULL, nk, cols, nc, false)
                     : CRATER_ERR_FORMAT;
            free(cols);
            if (st != CRATER_OK) {
                crater_col_transformer_destroy(ct);
                return st;
            }
            continue;
        }
        if (kind == CRATER_CT_POLY_FEATURES) {
            CraterPolynomialFeatures *pf = (CraterPolynomialFeatures *)calloc(
                1u, sizeof(CraterPolynomialFeatures));
            if (!pf) {
                free(cols);
                crater_col_transformer_destroy(ct);
                return CRATER_ERR_OOM;
            }
            pf->degree = (size_t)crater_read_u64(r);
            pf->interaction_only = crater_read_u8(r) != 0u;
            pf->include_bias = crater_read_u8(r) != 0u;
            st = (r->status == CRATER_OK)
                     ? ct_add_internal(ct, kind, pf, nk, cols, nc, true)
                     : CRATER_ERR_FORMAT;
            free(cols);
            if (st != CRATER_OK) {
                if (r->status != CRATER_OK) {
                    free(pf);
                }
                crater_col_transformer_destroy(ct);
                return st;
            }
            continue;
        }

        CraterReader sr;
        st = read_sub_reader(r, &sr);
        if (st != CRATER_OK) {
            free(cols);
            crater_col_transformer_destroy(ct);
            return st;
        }
        switch (kind) {
        case CRATER_CT_STANDARD_SCALER:
            t = calloc(1u, sizeof(CraterStandardScaler));
            st = t ? crater_standard_scaler_load((CraterStandardScaler *)t, &sr)
                   : CRATER_ERR_OOM;
            break;
        case CRATER_CT_MINMAX_SCALER:
            t = calloc(1u, sizeof(CraterMinMaxScaler));
            st = t ? crater_minmax_scaler_load((CraterMinMaxScaler *)t, &sr)
                   : CRATER_ERR_OOM;
            break;
        case CRATER_CT_ROBUST_SCALER:
            t = calloc(1u, sizeof(CraterRobustScaler));
            st = t ? crater_robust_scaler_load((CraterRobustScaler *)t, &sr)
                   : CRATER_ERR_OOM;
            break;
        case CRATER_CT_MAXABS_SCALER:
            t = calloc(1u, sizeof(CraterMaxAbsScaler));
            st = t ? crater_maxabs_scaler_load((CraterMaxAbsScaler *)t, &sr)
                   : CRATER_ERR_OOM;
            break;
        case CRATER_CT_SIMPLE_IMPUTER:
            t = calloc(1u, sizeof(CraterSimpleImputer));
            st = t ? crater_simple_imputer_load((CraterSimpleImputer *)t, &sr)
                   : CRATER_ERR_OOM;
            break;
        case CRATER_CT_PCA:
            t = calloc(1u, sizeof(CraterPCA));
            st = t ? crater_pca_load((CraterPCA *)t, &sr) : CRATER_ERR_OOM;
            break;
        case CRATER_CT_ONEHOT_ENCODER:
            t = calloc(1u, sizeof(CraterOneHotEncoder));
            st = t ? crater_onehot_encoder_load((CraterOneHotEncoder *)t, &sr)
                   : CRATER_ERR_OOM;
            break;
        default:
            st = CRATER_ERR_FORMAT;
            break;
        }
        if (st == CRATER_OK) {
            st = ct_add_internal(ct, kind, t, nk, cols, nc, true);
            if (st != CRATER_OK) {
                destroy_ct_transformer(kind, t);
            }
        } else {
            destroy_ct_transformer(kind, t);
        }
        free(cols);
        if (st != CRATER_OK) {
            crater_col_transformer_destroy(ct);
            return st;
        }
    }
    ct->fitted = true;
    return CRATER_OK;
}

/* =========================================================================
 * Full Serializable Pipeline (Steps + Final Estimator)
 * ========================================================================= */
static void destroy_step_transformer(CraterStepKind kind, void *t) {
    if (!t) {
        return;
    }
    switch (kind) {
    case CRATER_STEP_STANDARD_SCALER:
        crater_standard_scaler_destroy((CraterStandardScaler *)t);
        break;
    case CRATER_STEP_MINMAX_SCALER:
        crater_minmax_scaler_destroy((CraterMinMaxScaler *)t);
        break;
    case CRATER_STEP_ROBUST_SCALER:
        crater_robust_scaler_destroy((CraterRobustScaler *)t);
        break;
    case CRATER_STEP_MAXABS_SCALER:
        crater_maxabs_scaler_destroy((CraterMaxAbsScaler *)t);
        break;
    case CRATER_STEP_SIMPLE_IMPUTER:
        crater_simple_imputer_destroy((CraterSimpleImputer *)t);
        break;
    case CRATER_STEP_PCA:
        crater_pca_destroy((CraterPCA *)t);
        break;
    case CRATER_STEP_COLUMN_TRANSFORMER:
        crater_col_transformer_destroy((CraterColumnTransformer *)t);
        break;
    case CRATER_STEP_POLY_FEATURES:
    case CRATER_STEP_NORMALIZER:
    default:
        break;
    }
    free(t);
}

static void destroy_pipeline_estimator(CraterEstimatorKind kind, void *e) {
    if (!e) {
        return;
    }
    switch (kind) {
    case CRATER_EST_LINEAR_REG:
        crater_linear_reg_destroy((CraterLinearRegression *)e);
        break;
    case CRATER_EST_RIDGE:
        crater_ridge_destroy((CraterRidge *)e);
        break;
    case CRATER_EST_LASSO:
        crater_lasso_destroy((CraterLasso *)e);
        break;
    case CRATER_EST_ELASTICNET:
        crater_elasticnet_destroy((CraterElasticNet *)e);
        break;
    case CRATER_EST_LOGISTIC_REG:
        crater_logistic_destroy((CraterLogisticRegression *)e);
        break;
    case CRATER_EST_LINEAR_SVC:
        crater_linear_svc_destroy((CraterLinearSVC *)e);
        break;
    case CRATER_EST_LINEAR_SVR:
        crater_linear_svr_destroy((CraterLinearSVR *)e);
        break;
    case CRATER_EST_SVC:
        crater_svc_destroy((CraterSVC *)e);
        break;
    case CRATER_EST_SVR:
        crater_svr_destroy((CraterSVR *)e);
        break;
    case CRATER_EST_DT_CLF:
        crater_dt_clf_destroy((CraterDecisionTreeClassifier *)e);
        break;
    case CRATER_EST_DT_REG:
        crater_dt_reg_destroy((CraterDecisionTreeRegressor *)e);
        break;
    case CRATER_EST_RF_CLF:
        crater_rf_clf_destroy((CraterRandomForestClassifier *)e);
        break;
    case CRATER_EST_RF_REG:
        crater_rf_reg_destroy((CraterRandomForestRegressor *)e);
        break;
    case CRATER_EST_HIST_GBDT_CLF:
        crater_hist_gbdt_clf_destroy((CraterHistGBDTClassifier *)e);
        break;
    case CRATER_EST_HIST_GBDT_REG:
        crater_hist_gbdt_reg_destroy((CraterHistGBDTRegressor *)e);
        break;
    case CRATER_EST_KNN_CLF:
        crater_knn_clf_destroy((CraterKNNClassifier *)e);
        break;
    case CRATER_EST_KNN_REG:
        crater_knn_reg_destroy((CraterKNNRegressor *)e);
        break;
    case CRATER_EST_NONE:
    default:
        break;
    }
    free(e);
}

void crater_pipeline_init(CraterPipeline *p) {
    memset(p, 0, sizeof(*p));
}

void crater_pipeline_destroy(CraterPipeline *p) {
    if (!p) {
        return;
    }
    for (size_t i = 0u; i < p->n_steps; ++i) {
        if (p->steps[i].owns_transformer) {
            destroy_step_transformer(p->steps[i].kind, p->steps[i].transformer);
        }
    }
    if (p->owns_estimator && p->estimator) {
        destroy_pipeline_estimator(p->estimator_kind, p->estimator);
    }
    free(p->steps);
    memset(p, 0, sizeof(*p));
}

static CraterStatus ensure_step_cap(CraterPipeline *p) {
    if (p->n_steps < p->cap_steps) {
        return CRATER_OK;
    }
    size_t nc = p->cap_steps ? p->cap_steps * 2u : 4u;
    CraterPipelineStep *ns = (CraterPipelineStep *)realloc(
        p->steps, nc * sizeof(CraterPipelineStep));
    if (!ns) {
        return CRATER_ERR_OOM;
    }
    p->steps = ns;
    p->cap_steps = nc;
    return CRATER_OK;
}

static CraterStatus add_step_internal(CraterPipeline *p, CraterStepKind kind,
                                      void *transformer, CraterNormKind norm,
                                      bool owns) {
    if (!p || (kind != CRATER_STEP_NORMALIZER && !transformer)) {
        return CRATER_ERR_INVALID_ARG;
    }
    CraterStatus st = ensure_step_cap(p);
    if (st != CRATER_OK) {
        return st;
    }
    p->steps[p->n_steps].kind = kind;
    p->steps[p->n_steps].transformer = transformer;
    p->steps[p->n_steps].norm_kind = norm;
    p->steps[p->n_steps].owns_transformer = owns;
    p->n_steps++;
    return CRATER_OK;
}

CraterStatus crater_pipeline_add_step(CraterPipeline *p, CraterStepKind kind,
                                      void *transformer) {
    return add_step_internal(p, kind, transformer, CRATER_NORM_L2, false);
}

CraterStatus crater_pipeline_add_normalizer(CraterPipeline *p,
                                            CraterNormKind norm) {
    return add_step_internal(p, CRATER_STEP_NORMALIZER, NULL, norm, false);
}

CraterStatus crater_pipeline_set_estimator(CraterPipeline *p,
                                           CraterEstimatorKind kind,
                                           void *estimator) {
    if (!p || (kind != CRATER_EST_NONE && !estimator)) {
        return CRATER_ERR_INVALID_ARG;
    }
    if (p->owns_estimator && p->estimator) {
        destroy_pipeline_estimator(p->estimator_kind, p->estimator);
    }
    p->estimator_kind = kind;
    p->estimator = estimator;
    p->owns_estimator = false;
    return CRATER_OK;
}

static CraterStatus apply_step(const CraterPipelineStep *step, bool do_fit,
                               const CraterMatrixView *in, CraterMatrix *out) {
    switch (step->kind) {
    case CRATER_STEP_STANDARD_SCALER: {
        CraterStandardScaler *s = (CraterStandardScaler *)step->transformer;
        return do_fit ? crater_standard_scaler_fit_transform(s, in, out)
                      : crater_standard_scaler_transform(s, in, out);
    }
    case CRATER_STEP_MINMAX_SCALER: {
        CraterMinMaxScaler *s = (CraterMinMaxScaler *)step->transformer;
        if (do_fit) {
            CraterStatus st = crater_minmax_scaler_fit(s, in);
            if (st != CRATER_OK) {
                return st;
            }
        }
        return crater_minmax_scaler_transform(s, in, out);
    }
    case CRATER_STEP_ROBUST_SCALER: {
        CraterRobustScaler *s = (CraterRobustScaler *)step->transformer;
        if (do_fit) {
            CraterStatus st = crater_robust_scaler_fit(s, in);
            if (st != CRATER_OK) {
                return st;
            }
        }
        return crater_robust_scaler_transform(s, in, out);
    }
    case CRATER_STEP_MAXABS_SCALER: {
        CraterMaxAbsScaler *s = (CraterMaxAbsScaler *)step->transformer;
        if (do_fit) {
            CraterStatus st = crater_maxabs_scaler_fit(s, in);
            if (st != CRATER_OK) {
                return st;
            }
        }
        return crater_maxabs_scaler_transform(s, in, out);
    }
    case CRATER_STEP_NORMALIZER:
        return crater_normalize(in, step->norm_kind, out);
    case CRATER_STEP_SIMPLE_IMPUTER: {
        CraterSimpleImputer *s = (CraterSimpleImputer *)step->transformer;
        if (do_fit) {
            CraterStatus st = crater_simple_imputer_fit(s, in);
            if (st != CRATER_OK) {
                return st;
            }
        }
        return crater_simple_imputer_transform(s, in, out);
    }
    case CRATER_STEP_POLY_FEATURES: {
        const CraterPolynomialFeatures *pf =
            (const CraterPolynomialFeatures *)step->transformer;
        return crater_poly_transform(pf, in, out);
    }
    case CRATER_STEP_PCA: {
        CraterPCA *pca = (CraterPCA *)step->transformer;
        return do_fit ? crater_pca_fit_transform(pca, in, out)
                      : crater_pca_transform(pca, in, out);
    }
    case CRATER_STEP_COLUMN_TRANSFORMER: {
        CraterColumnTransformer *ct =
            (CraterColumnTransformer *)step->transformer;
        return do_fit ? crater_col_transformer_fit_transform(ct, in, out)
                      : crater_col_transformer_transform(ct, in, out);
    }
    default:
        return CRATER_ERR_UNSUPPORTED;
    }
}

static CraterStatus run_pipeline(const CraterPipeline *p, bool do_fit,
                                 const CraterMatrixView *X,
                                 CraterMatrix *X_out) {
    if (!p || !X || !X->data || !X_out) {
        return CRATER_ERR_INVALID_ARG;
    }
    if (p->n_steps == 0u) {
        return crater_matrix_clone(X, X_out);
    }
    CraterMatrix cur, next;
    memset(&cur, 0, sizeof(cur));
    memset(&next, 0, sizeof(next));
    CraterMatrixView cur_v = *X;
    bool cur_owned = false;

    for (size_t i = 0u; i < p->n_steps; ++i) {
        CraterStatus st = apply_step(&p->steps[i], do_fit, &cur_v, &next);
        if (cur_owned) {
            crater_matrix_destroy(&cur);
        }
        if (st != CRATER_OK) {
            return st;
        }
        cur = next;
        memset(&next, 0, sizeof(next));
        cur_v = crater_matrix_as_view(&cur);
        cur_owned = true;
    }
    *X_out = cur;
    return CRATER_OK;
}

CraterStatus crater_pipeline_fit_transform(CraterPipeline *p,
                                           const CraterMatrixView *X,
                                           CraterMatrix *X_out) {
    return run_pipeline(p, true, X, X_out);
}

CraterStatus crater_pipeline_transform(const CraterPipeline *p,
                                       const CraterMatrixView *X,
                                       CraterMatrix *X_out) {
    return run_pipeline(p, false, X, X_out);
}

CraterStatus crater_pipeline_fit_reg(CraterPipeline *p,
                                     const CraterMatrixView *X, const double *y,
                                     const double *sample_weight) {
    if (!p || !X || !y || p->estimator_kind == CRATER_EST_NONE ||
        !p->estimator) {
        return crater_set_last_error(CRATER_ERR_INVALID_ARG,
                                     "crater_pipeline_fit_reg: invalid arg");
    }
    CraterMatrix Xt;
    CraterStatus st = crater_pipeline_fit_transform(p, X, &Xt);
    if (st != CRATER_OK) {
        return st;
    }
    CraterMatrixView Xtv = crater_matrix_as_view(&Xt);
    switch (p->estimator_kind) {
    case CRATER_EST_LINEAR_REG:
        st = crater_linear_reg_fit((CraterLinearRegression *)p->estimator, &Xtv,
                                   y, sample_weight);
        break;
    case CRATER_EST_RIDGE:
        st = crater_ridge_fit((CraterRidge *)p->estimator, &Xtv, y,
                              sample_weight);
        break;
    case CRATER_EST_LASSO:
        st = crater_lasso_fit((CraterLasso *)p->estimator, &Xtv, y,
                              sample_weight);
        break;
    case CRATER_EST_ELASTICNET:
        st = crater_elasticnet_fit((CraterElasticNet *)p->estimator, &Xtv, y,
                                   sample_weight);
        break;
    case CRATER_EST_LINEAR_SVR:
        st = crater_linear_svr_fit((CraterLinearSVR *)p->estimator, &Xtv, y,
                                   sample_weight);
        break;
    case CRATER_EST_SVR:
        st = crater_svr_fit((CraterSVR *)p->estimator, &Xtv, y, sample_weight);
        break;
    case CRATER_EST_DT_REG:
        st = crater_dt_reg_fit((CraterDecisionTreeRegressor *)p->estimator,
                               &Xtv, y, sample_weight);
        break;
    case CRATER_EST_RF_REG:
        st = crater_rf_reg_fit((CraterRandomForestRegressor *)p->estimator,
                               &Xtv, y, sample_weight);
        break;
    case CRATER_EST_HIST_GBDT_REG:
        st = crater_hist_gbdt_reg_fit((CraterHistGBDTRegressor *)p->estimator,
                                      &Xtv, y, sample_weight);
        break;
    case CRATER_EST_KNN_REG:
        st = crater_knn_reg_fit((CraterKNNRegressor *)p->estimator, &Xtv,
                                y);
        break;
    default:
        st = crater_set_last_error(
            CRATER_ERR_UNSUPPORTED,
            "crater_pipeline_fit_reg: attached estimator is not a regressor");
        break;
    }
    crater_matrix_destroy(&Xt);
    return st;
}

CraterStatus crater_pipeline_fit_clf(CraterPipeline *p,
                                     const CraterMatrixView *X,
                                     const int64_t *y,
                                     const double *sample_weight) {
    if (!p || !X || !y || p->estimator_kind == CRATER_EST_NONE ||
        !p->estimator) {
        return crater_set_last_error(CRATER_ERR_INVALID_ARG,
                                     "crater_pipeline_fit_clf: invalid arg");
    }
    CraterMatrix Xt;
    CraterStatus st = crater_pipeline_fit_transform(p, X, &Xt);
    if (st != CRATER_OK) {
        return st;
    }
    CraterMatrixView Xtv = crater_matrix_as_view(&Xt);
    switch (p->estimator_kind) {
    case CRATER_EST_LOGISTIC_REG:
        st = crater_logistic_fit((CraterLogisticRegression *)p->estimator, &Xtv,
                                 y, sample_weight);
        break;
    case CRATER_EST_LINEAR_SVC:
        st = crater_linear_svc_fit((CraterLinearSVC *)p->estimator, &Xtv, y,
                                   sample_weight);
        break;
    case CRATER_EST_SVC:
        st = crater_svc_fit((CraterSVC *)p->estimator, &Xtv, y, sample_weight);
        break;
    case CRATER_EST_DT_CLF:
        st = crater_dt_clf_fit((CraterDecisionTreeClassifier *)p->estimator,
                               &Xtv, y, sample_weight);
        break;
    case CRATER_EST_RF_CLF:
        st = crater_rf_clf_fit((CraterRandomForestClassifier *)p->estimator,
                               &Xtv, y, sample_weight);
        break;
    case CRATER_EST_HIST_GBDT_CLF:
        st = crater_hist_gbdt_clf_fit((CraterHistGBDTClassifier *)p->estimator,
                                      &Xtv, y, sample_weight);
        break;
    case CRATER_EST_KNN_CLF:
        st = crater_knn_clf_fit((CraterKNNClassifier *)p->estimator,
                                &Xtv, y);
        break;
    default:
        st = crater_set_last_error(
            CRATER_ERR_UNSUPPORTED,
            "crater_pipeline_fit_clf: attached estimator is not a classifier");
        break;
    }
    crater_matrix_destroy(&Xt);
    return st;
}

CraterStatus crater_pipeline_predict_reg(const CraterPipeline *p,
                                         const CraterMatrixView *X,
                                         double *y_out) {
    if (!p || !X || !y_out || p->estimator_kind == CRATER_EST_NONE ||
        !p->estimator) {
        return CRATER_ERR_INVALID_ARG;
    }
    CraterMatrix Xt;
    CraterStatus st = crater_pipeline_transform(p, X, &Xt);
    if (st != CRATER_OK) {
        return st;
    }
    CraterMatrixView Xtv = crater_matrix_as_view(&Xt);
    switch (p->estimator_kind) {
    case CRATER_EST_LINEAR_REG:
        st = crater_linear_reg_predict(
            (const CraterLinearRegression *)p->estimator, &Xtv, y_out);
        break;
    case CRATER_EST_RIDGE:
        st = crater_ridge_predict((const CraterRidge *)p->estimator, &Xtv,
                                  y_out);
        break;
    case CRATER_EST_LASSO:
        st = crater_lasso_predict((const CraterLasso *)p->estimator, &Xtv,
                                  y_out);
        break;
    case CRATER_EST_ELASTICNET:
        st = crater_elasticnet_predict((const CraterElasticNet *)p->estimator,
                                       &Xtv, y_out);
        break;
    case CRATER_EST_LINEAR_SVR:
        st = crater_linear_svr_predict((const CraterLinearSVR *)p->estimator,
                                       &Xtv, y_out);
        break;
    case CRATER_EST_SVR:
        st = crater_svr_predict((const CraterSVR *)p->estimator, &Xtv, y_out);
        break;
    case CRATER_EST_DT_REG:
        st = crater_dt_reg_predict(
            (const CraterDecisionTreeRegressor *)p->estimator, &Xtv, y_out);
        break;
    case CRATER_EST_RF_REG:
        st = crater_rf_reg_predict(
            (const CraterRandomForestRegressor *)p->estimator, &Xtv, y_out);
        break;
    case CRATER_EST_HIST_GBDT_REG:
        st = crater_hist_gbdt_reg_predict(
            (const CraterHistGBDTRegressor *)p->estimator, &Xtv, y_out);
        break;
    case CRATER_EST_KNN_REG:
        st = crater_knn_reg_predict(
            (const CraterKNNRegressor *)p->estimator, &Xtv, y_out);
        break;
    default:
        st = CRATER_ERR_UNSUPPORTED;
        break;
    }
    crater_matrix_destroy(&Xt);
    return st;
}

CraterStatus crater_pipeline_predict_clf(const CraterPipeline *p,
                                         const CraterMatrixView *X,
                                         int64_t *y_out) {
    if (!p || !X || !y_out || p->estimator_kind == CRATER_EST_NONE ||
        !p->estimator) {
        return CRATER_ERR_INVALID_ARG;
    }
    CraterMatrix Xt;
    CraterStatus st = crater_pipeline_transform(p, X, &Xt);
    if (st != CRATER_OK) {
        return st;
    }
    CraterMatrixView Xtv = crater_matrix_as_view(&Xt);
    switch (p->estimator_kind) {
    case CRATER_EST_LOGISTIC_REG:
        st = crater_logistic_predict(
            (const CraterLogisticRegression *)p->estimator, &Xtv, y_out);
        break;
    case CRATER_EST_LINEAR_SVC:
        st = crater_linear_svc_predict((const CraterLinearSVC *)p->estimator,
                                       &Xtv, y_out);
        break;
    case CRATER_EST_SVC:
        st = crater_svc_predict((const CraterSVC *)p->estimator, &Xtv, y_out);
        break;
    case CRATER_EST_DT_CLF:
        st = crater_dt_clf_predict(
            (const CraterDecisionTreeClassifier *)p->estimator, &Xtv, y_out);
        break;
    case CRATER_EST_RF_CLF:
        st = crater_rf_clf_predict(
            (const CraterRandomForestClassifier *)p->estimator, &Xtv, y_out);
        break;
    case CRATER_EST_HIST_GBDT_CLF:
        st = crater_hist_gbdt_clf_predict(
            (const CraterHistGBDTClassifier *)p->estimator, &Xtv, y_out);
        break;
    case CRATER_EST_KNN_CLF:
        st = crater_knn_clf_predict(
            (const CraterKNNClassifier *)p->estimator, &Xtv, y_out);
        break;
    default:
        st = CRATER_ERR_UNSUPPORTED;
        break;
    }
    crater_matrix_destroy(&Xt);
    return st;
}

CraterStatus crater_pipeline_predict_proba(const CraterPipeline *p,
                                           const CraterMatrixView *X,
                                           double *proba_out) {
    if (!p || !X || !proba_out || p->estimator_kind == CRATER_EST_NONE ||
        !p->estimator) {
        return CRATER_ERR_INVALID_ARG;
    }
    CraterMatrix Xt;
    CraterStatus st = crater_pipeline_transform(p, X, &Xt);
    if (st != CRATER_OK) {
        return st;
    }
    CraterMatrixView Xtv = crater_matrix_as_view(&Xt);
    switch (p->estimator_kind) {
    case CRATER_EST_LOGISTIC_REG:
        st = crater_logistic_predict_proba(
            (const CraterLogisticRegression *)p->estimator, &Xtv, proba_out);
        break;
    case CRATER_EST_SVC:
        st = crater_svc_predict_proba((const CraterSVC *)p->estimator, &Xtv,
                                      proba_out);
        break;
    case CRATER_EST_DT_CLF:
        st = crater_dt_clf_predict_proba(
            (const CraterDecisionTreeClassifier *)p->estimator, &Xtv,
            proba_out);
        break;
    case CRATER_EST_RF_CLF:
        st = crater_rf_clf_predict_proba(
            (const CraterRandomForestClassifier *)p->estimator, &Xtv,
            proba_out);
        break;
    case CRATER_EST_HIST_GBDT_CLF:
        st = crater_hist_gbdt_clf_predict_proba(
            (const CraterHistGBDTClassifier *)p->estimator, &Xtv, proba_out);
        break;
    case CRATER_EST_KNN_CLF:
        st = crater_knn_clf_predict_proba(
            (const CraterKNNClassifier *)p->estimator, &Xtv, proba_out);
        break;
    default:
        st = CRATER_ERR_UNSUPPORTED;
        break;
    }
    crater_matrix_destroy(&Xt);
    return st;
}

CraterStatus crater_pipeline_save(const CraterPipeline *p, CraterWriter *w) {
    if (!p || !w) {
        return CRATER_ERR_INVALID_ARG;
    }
    crater_writer_begin_model(w, CRATER_MODEL_PIPELINE);
    crater_write_u64(w, (uint64_t)p->n_steps);
    for (size_t i = 0u; i < p->n_steps; ++i) {
        const CraterPipelineStep *s = &p->steps[i];
        crater_write_u32(w, (uint32_t)s->kind);
        if (s->kind == CRATER_STEP_NORMALIZER) {
            crater_write_u32(w, (uint32_t)s->norm_kind);
            continue;
        }
        if (s->kind == CRATER_STEP_POLY_FEATURES) {
            const CraterPolynomialFeatures *pf =
                (const CraterPolynomialFeatures *)s->transformer;
            crater_write_u64(w, (uint64_t)pf->degree);
            crater_write_u8(w, pf->interaction_only ? 1u : 0u);
            crater_write_u8(w, pf->include_bias ? 1u : 0u);
            continue;
        }
        CraterWriter sw;
        crater_writer_init(&sw);
        CraterStatus st = CRATER_OK;
        switch (s->kind) {
        case CRATER_STEP_STANDARD_SCALER:
            st = crater_standard_scaler_save(
                (const CraterStandardScaler *)s->transformer, &sw);
            break;
        case CRATER_STEP_MINMAX_SCALER:
            st = crater_minmax_scaler_save(
                (const CraterMinMaxScaler *)s->transformer, &sw);
            break;
        case CRATER_STEP_ROBUST_SCALER:
            st = crater_robust_scaler_save(
                (const CraterRobustScaler *)s->transformer, &sw);
            break;
        case CRATER_STEP_MAXABS_SCALER:
            st = crater_maxabs_scaler_save(
                (const CraterMaxAbsScaler *)s->transformer, &sw);
            break;
        case CRATER_STEP_SIMPLE_IMPUTER:
            st = crater_simple_imputer_save(
                (const CraterSimpleImputer *)s->transformer, &sw);
            break;
        case CRATER_STEP_PCA:
            st = crater_pca_save((const CraterPCA *)s->transformer, &sw);
            break;
        case CRATER_STEP_COLUMN_TRANSFORMER:
            st = crater_col_transformer_save(
                (const CraterColumnTransformer *)s->transformer, &sw);
            break;
        default:
            st = CRATER_ERR_UNSUPPORTED;
            break;
        }
        if (st == CRATER_OK) {
            st = write_sub_writer(w, &sw);
        }
        crater_writer_destroy(&sw);
        if (st != CRATER_OK) {
            return st;
        }
    }

    crater_write_u32(w, (uint32_t)p->estimator_kind);
    if (p->estimator_kind != CRATER_EST_NONE && p->estimator) {
        CraterWriter ew;
        crater_writer_init(&ew);
        CraterStatus st = CRATER_OK;
        switch (p->estimator_kind) {
        case CRATER_EST_LINEAR_REG:
            st = crater_linear_reg_save(
                (const CraterLinearRegression *)p->estimator, &ew);
            break;
        case CRATER_EST_RIDGE:
            st = crater_ridge_save((const CraterRidge *)p->estimator, &ew);
            break;
        case CRATER_EST_LASSO:
            st = crater_lasso_save((const CraterLasso *)p->estimator, &ew);
            break;
        case CRATER_EST_ELASTICNET:
            st = crater_elasticnet_save((const CraterElasticNet *)p->estimator,
                                        &ew);
            break;
        case CRATER_EST_LOGISTIC_REG:
            st = crater_logistic_save(
                (const CraterLogisticRegression *)p->estimator, &ew);
            break;
        case CRATER_EST_LINEAR_SVC:
            st = crater_linear_svc_save((const CraterLinearSVC *)p->estimator,
                                        &ew);
            break;
        case CRATER_EST_LINEAR_SVR:
            st = crater_linear_svr_save((const CraterLinearSVR *)p->estimator,
                                        &ew);
            break;
        case CRATER_EST_SVC:
            st = crater_svc_save((const CraterSVC *)p->estimator, &ew);
            break;
        case CRATER_EST_SVR:
            st = crater_svr_save((const CraterSVR *)p->estimator, &ew);
            break;
        case CRATER_EST_DT_CLF:
            st = crater_dt_clf_save(
                (const CraterDecisionTreeClassifier *)p->estimator, &ew);
            break;
        case CRATER_EST_DT_REG:
            st = crater_dt_reg_save(
                (const CraterDecisionTreeRegressor *)p->estimator, &ew);
            break;
        case CRATER_EST_RF_CLF:
            st = crater_rf_clf_save(
                (const CraterRandomForestClassifier *)p->estimator, &ew);
            break;
        case CRATER_EST_RF_REG:
            st = crater_rf_reg_save(
                (const CraterRandomForestRegressor *)p->estimator, &ew);
            break;
        case CRATER_EST_HIST_GBDT_CLF:
            st = crater_hist_gbdt_clf_save(
                (const CraterHistGBDTClassifier *)p->estimator, &ew);
            break;
        case CRATER_EST_HIST_GBDT_REG:
            st = crater_hist_gbdt_reg_save(
                (const CraterHistGBDTRegressor *)p->estimator, &ew);
            break;
        case CRATER_EST_KNN_CLF:
            st = crater_knn_clf_save(
                (const CraterKNNClassifier *)p->estimator, &ew);
            break;
        case CRATER_EST_KNN_REG:
            st = crater_knn_reg_save(
                (const CraterKNNRegressor *)p->estimator, &ew);
            break;
        default:
            st = CRATER_ERR_UNSUPPORTED;
            break;
        }
        if (st == CRATER_OK) {
            st = write_sub_writer(w, &ew);
        }
        crater_writer_destroy(&ew);
        if (st != CRATER_OK) {
            return st;
        }
    }
    return crater_writer_finish_model(w);
}

CraterStatus crater_pipeline_load(CraterPipeline *p, CraterReader *r) {
    if (!p || !r) {
        return CRATER_ERR_INVALID_ARG;
    }
    CraterStatus st =
        crater_reader_verify_model(r, CRATER_MODEL_PIPELINE, NULL);
    if (st != CRATER_OK) {
        return st;
    }
    crater_pipeline_destroy(p);
    size_t n_steps = (size_t)crater_read_u64(r);
    if (r->status != CRATER_OK || n_steps > 1000u ||
        n_steps > (r->len - r->pos) / 4u) {
        return CRATER_ERR_FORMAT;
    }
    for (size_t i = 0u; i < n_steps; ++i) {
        CraterStepKind kind = (CraterStepKind)crater_read_u32(r);
        if (r->status != CRATER_OK) {
            crater_pipeline_destroy(p);
            return CRATER_ERR_FORMAT;
        }
        if (kind == CRATER_STEP_NORMALIZER) {
            CraterNormKind nk = (CraterNormKind)crater_read_u32(r);
            st = (r->status == CRATER_OK)
                     ? add_step_internal(p, kind, NULL, nk, false)
                     : CRATER_ERR_FORMAT;
            if (st != CRATER_OK) {
                crater_pipeline_destroy(p);
                return st;
            }
            continue;
        }
        if (kind == CRATER_STEP_POLY_FEATURES) {
            CraterPolynomialFeatures *pf = (CraterPolynomialFeatures *)calloc(
                1u, sizeof(CraterPolynomialFeatures));
            if (!pf) {
                crater_pipeline_destroy(p);
                return CRATER_ERR_OOM;
            }
            pf->degree = (size_t)crater_read_u64(r);
            pf->interaction_only = crater_read_u8(r) != 0u;
            pf->include_bias = crater_read_u8(r) != 0u;
            st = (r->status == CRATER_OK)
                     ? add_step_internal(p, kind, pf, CRATER_NORM_L2, true)
                     : CRATER_ERR_FORMAT;
            if (st != CRATER_OK) {
                if (r->status != CRATER_OK) {
                    free(pf);
                }
                crater_pipeline_destroy(p);
                return st;
            }
            continue;
        }
        CraterReader sr;
        st = read_sub_reader(r, &sr);
        if (st != CRATER_OK) {
            crater_pipeline_destroy(p);
            return st;
        }
        void *t = NULL;
        switch (kind) {
        case CRATER_STEP_STANDARD_SCALER:
            t = calloc(1u, sizeof(CraterStandardScaler));
            st = t ? crater_standard_scaler_load((CraterStandardScaler *)t, &sr)
                   : CRATER_ERR_OOM;
            break;
        case CRATER_STEP_MINMAX_SCALER:
            t = calloc(1u, sizeof(CraterMinMaxScaler));
            st = t ? crater_minmax_scaler_load((CraterMinMaxScaler *)t, &sr)
                   : CRATER_ERR_OOM;
            break;
        case CRATER_STEP_ROBUST_SCALER:
            t = calloc(1u, sizeof(CraterRobustScaler));
            st = t ? crater_robust_scaler_load((CraterRobustScaler *)t, &sr)
                   : CRATER_ERR_OOM;
            break;
        case CRATER_STEP_MAXABS_SCALER:
            t = calloc(1u, sizeof(CraterMaxAbsScaler));
            st = t ? crater_maxabs_scaler_load((CraterMaxAbsScaler *)t, &sr)
                   : CRATER_ERR_OOM;
            break;
        case CRATER_STEP_SIMPLE_IMPUTER:
            t = calloc(1u, sizeof(CraterSimpleImputer));
            st = t ? crater_simple_imputer_load((CraterSimpleImputer *)t, &sr)
                   : CRATER_ERR_OOM;
            break;
        case CRATER_STEP_PCA:
            t = calloc(1u, sizeof(CraterPCA));
            st = t ? crater_pca_load((CraterPCA *)t, &sr) : CRATER_ERR_OOM;
            break;
        case CRATER_STEP_COLUMN_TRANSFORMER:
            t = calloc(1u, sizeof(CraterColumnTransformer));
            st = t ? crater_col_transformer_load((CraterColumnTransformer *)t,
                                                 &sr)
                   : CRATER_ERR_OOM;
            break;
        default:
            st = CRATER_ERR_FORMAT;
            break;
        }
        if (st == CRATER_OK) {
            st = add_step_internal(p, kind, t, CRATER_NORM_L2, true);
            if (st != CRATER_OK) {
                destroy_step_transformer(kind, t);
            }
        } else {
            destroy_step_transformer(kind, t);
        }
        if (st != CRATER_OK) {
            crater_pipeline_destroy(p);
            return st;
        }
    }

    CraterEstimatorKind ekind = (CraterEstimatorKind)crater_read_u32(r);
    if (r->status != CRATER_OK) {
        crater_pipeline_destroy(p);
        return CRATER_ERR_FORMAT;
    }
    if (ekind != CRATER_EST_NONE) {
        CraterReader er;
        st = read_sub_reader(r, &er);
        if (st != CRATER_OK) {
            crater_pipeline_destroy(p);
            return st;
        }
        void *e = NULL;
        switch (ekind) {
        case CRATER_EST_LINEAR_REG:
            e = calloc(1u, sizeof(CraterLinearRegression));
            st = e ? crater_linear_reg_load((CraterLinearRegression *)e, &er)
                   : CRATER_ERR_OOM;
            break;
        case CRATER_EST_RIDGE:
            e = calloc(1u, sizeof(CraterRidge));
            st = e ? crater_ridge_load((CraterRidge *)e, &er) : CRATER_ERR_OOM;
            break;
        case CRATER_EST_LASSO:
            e = calloc(1u, sizeof(CraterLasso));
            st = e ? crater_lasso_load((CraterLasso *)e, &er) : CRATER_ERR_OOM;
            break;
        case CRATER_EST_ELASTICNET:
            e = calloc(1u, sizeof(CraterElasticNet));
            st = e ? crater_elasticnet_load((CraterElasticNet *)e, &er)
                   : CRATER_ERR_OOM;
            break;
        case CRATER_EST_LOGISTIC_REG:
            e = calloc(1u, sizeof(CraterLogisticRegression));
            st = e ? crater_logistic_load((CraterLogisticRegression *)e, &er)
                   : CRATER_ERR_OOM;
            break;
        case CRATER_EST_LINEAR_SVC:
            e = calloc(1u, sizeof(CraterLinearSVC));
            st = e ? crater_linear_svc_load((CraterLinearSVC *)e, &er)
                   : CRATER_ERR_OOM;
            break;
        case CRATER_EST_LINEAR_SVR:
            e = calloc(1u, sizeof(CraterLinearSVR));
            st = e ? crater_linear_svr_load((CraterLinearSVR *)e, &er)
                   : CRATER_ERR_OOM;
            break;
        case CRATER_EST_SVC:
            e = calloc(1u, sizeof(CraterSVC));
            st = e ? crater_svc_load((CraterSVC *)e, &er) : CRATER_ERR_OOM;
            break;
        case CRATER_EST_SVR:
            e = calloc(1u, sizeof(CraterSVR));
            st = e ? crater_svr_load((CraterSVR *)e, &er) : CRATER_ERR_OOM;
            break;
        case CRATER_EST_DT_CLF:
            e = calloc(1u, sizeof(CraterDecisionTreeClassifier));
            st = e ? crater_dt_clf_load((CraterDecisionTreeClassifier *)e, &er)
                   : CRATER_ERR_OOM;
            break;
        case CRATER_EST_DT_REG:
            e = calloc(1u, sizeof(CraterDecisionTreeRegressor));
            st = e ? crater_dt_reg_load((CraterDecisionTreeRegressor *)e, &er)
                   : CRATER_ERR_OOM;
            break;
        case CRATER_EST_RF_CLF:
            e = calloc(1u, sizeof(CraterRandomForestClassifier));
            st = e ? crater_rf_clf_load((CraterRandomForestClassifier *)e, &er)
                   : CRATER_ERR_OOM;
            break;
        case CRATER_EST_RF_REG:
            e = calloc(1u, sizeof(CraterRandomForestRegressor));
            st = e ? crater_rf_reg_load((CraterRandomForestRegressor *)e, &er)
                   : CRATER_ERR_OOM;
            break;
        case CRATER_EST_HIST_GBDT_CLF:
            e = calloc(1u, sizeof(CraterHistGBDTClassifier));
            st = e ? crater_hist_gbdt_clf_load((CraterHistGBDTClassifier *)e,
                                               &er)
                   : CRATER_ERR_OOM;
            break;
        case CRATER_EST_HIST_GBDT_REG:
            e = calloc(1u, sizeof(CraterHistGBDTRegressor));
            st = e ? crater_hist_gbdt_reg_load((CraterHistGBDTRegressor *)e,
                                               &er)
                   : CRATER_ERR_OOM;
            break;
        case CRATER_EST_KNN_CLF:
            e = calloc(1u, sizeof(CraterKNNClassifier));
            st = e ? crater_knn_clf_load((CraterKNNClassifier *)e, &er)
                   : CRATER_ERR_OOM;
            break;
        case CRATER_EST_KNN_REG:
            e = calloc(1u, sizeof(CraterKNNRegressor));
            st = e ? crater_knn_reg_load((CraterKNNRegressor *)e, &er)
                   : CRATER_ERR_OOM;
            break;
        default:
            st = CRATER_ERR_FORMAT;
            break;
        }
        if (st != CRATER_OK) {
            destroy_pipeline_estimator(ekind, e);
            crater_pipeline_destroy(p);
            return st;
        }
        p->estimator_kind = ekind;
        p->estimator = e;
        p->owns_estimator = true;
    }
    return CRATER_OK;
}
