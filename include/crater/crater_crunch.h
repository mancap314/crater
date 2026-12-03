#ifndef CRATER_CRUNCH_H
#define CRATER_CRUNCH_H

/*
 * Optional zero-copy bridge between `crunch` (CrTable / CrColumn) and `crater`.
 *
 * Include `"crunch/column.h"` (or `"crunch/crunch.h"`) BEFORE this header, OR
 * compile with `-I/path/to/crunch/include` so `#include "crunch/column.h"`
 * resolves automatically.
 *
 * Supported crunch column dtypes:
 *   - CR_TYPE_F64  : Zero-copy double* borrowing into CraterColumnarView or
 *                    direct cache-blocked packing into CraterMatrix.
 *   - CR_TYPE_I64  : Zero-copy int64_t* target view, or numeric feature cast.
 *   - CR_TYPE_DICT : Zero-copy int32_t* dictionary code view + vocabulary lookup,
 *                    categorical label extraction, and dense one-hot expansion.
 */

#include "crater/core.h"

#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#ifndef CRUNCH_COLUMN_H
#include "crunch/column.h"
#endif

#ifdef __cplusplus
extern "C" {
#endif

/* Find a column by name inside a CrTable without requiring libcrater to link libcrunch. */
static inline const CrColumn *crater_crunch_find_col(const CrTable *tbl,
                                                     const char *name) {
    if (!tbl || !name) {
        return NULL;
    }
    for (size_t c = 0u; c < tbl->n_cols; ++c) {
        if (tbl->cols[c].name && strcmp(tbl->cols[c].name, name) == 0) {
            return &tbl->cols[c];
        }
    }
    return NULL;
}

/* =========================================================================
 * Zero-Copy Column Views
 * ========================================================================= */

/* Zero-copy borrow of a CR_TYPE_F64 column's contiguous double buffer. */
static inline CraterStatus crater_crunch_f64_view(const CrTable *tbl,
                                                  const char *col_name,
                                                  const double **out_ptr,
                                                  const uint64_t **out_validity,
                                                  size_t *out_len) {
    const CrColumn *col = crater_crunch_find_col(tbl, col_name);
    if (!col || col->dtype != CR_TYPE_F64 || !out_ptr) {
        return CRATER_ERR_INVALID_ARG;
    }
    *out_ptr = (const double *)col->data;
    if (out_validity) {
        *out_validity = col->validity;
    }
    if (out_len) {
        *out_len = col->len;
    }
    return CRATER_OK;
}

/* Zero-copy borrow of a CR_TYPE_I64 column (e.g., classification targets y). */
static inline CraterStatus crater_crunch_i64_view(const CrTable *tbl,
                                                  const char *col_name,
                                                  const int64_t **out_ptr,
                                                  const uint64_t **out_validity,
                                                  size_t *out_len) {
    const CrColumn *col = crater_crunch_find_col(tbl, col_name);
    if (!col || col->dtype != CR_TYPE_I64 || !out_ptr) {
        return CRATER_ERR_INVALID_ARG;
    }
    *out_ptr = (const int64_t *)col->data;
    if (out_validity) {
        *out_validity = col->validity;
    }
    if (out_len) {
        *out_len = col->len;
    }
    return CRATER_OK;
}

/*
 * Zero-copy borrow of a CR_TYPE_DICT column's int32_t dictionary codes.
 * out_n_categories receives the dictionary vocabulary size (if non-NULL).
 */
static inline CraterStatus crater_crunch_dict_view(
    const CrTable *tbl, const char *col_name, const int32_t **out_codes,
    const uint64_t **out_validity, size_t *out_len, size_t *out_n_categories) {
    const CrColumn *col = crater_crunch_find_col(tbl, col_name);
    if (!col || col->dtype != CR_TYPE_DICT || !out_codes) {
        return CRATER_ERR_INVALID_ARG;
    }
    *out_codes = (const int32_t *)col->data;
    if (out_validity) {
        *out_validity = col->validity;
    }
    if (out_len) {
        *out_len = col->len;
    }
    if (out_n_categories) {
        *out_n_categories =
            (col->storage && col->storage->dict_values)
                ? col->storage->dict_values->len
                : 0u;
    }
    return CRATER_OK;
}

/* Look up dictionary string view for a given dictionary code (zero-copy). */
static inline bool crater_crunch_dict_lookup(const CrColumn *col, int32_t code,
                                             const char **out_str,
                                             size_t *out_len) {
    if (!col || col->dtype != CR_TYPE_DICT || !col->storage ||
        !col->storage->dict_values || code < 0) {
        return false;
    }
    const CrColumnStorage *dv = col->storage->dict_values;
    if ((size_t)code >= dv->len || dv->dtype != CR_TYPE_STR) {
        return false;
    }
    const CrStringView *sv = &((const CrStringView *)dv->data)[code];
    if (out_str) {
        *out_str = cr_sv_ptr(sv);
    }
    if (out_len) {
        *out_len = (size_t)sv->len;
    }
    return true;
}

/*
 * Zero-copy multi-column f64 view: borrows raw double* pointers directly from
 * a CrTable into a CraterColumnarView. Caller owns only the pointer arrays
 * inside `CraterCrunchView` (free via crater_crunch_columnar_view_destroy).
 */
typedef struct CraterCrunchColumnar {
    CraterColumnarView view;
    const double **col_ptrs;
    const uint64_t **val_ptrs;
} CraterCrunchColumnar;

static inline CraterStatus crater_crunch_columnar_f64_init(
    CraterCrunchColumnar *out, const CrTable *tbl, const char *const *col_names,
    size_t n_cols) {
    if (!out || !tbl || !col_names || n_cols == 0u) {
        return CRATER_ERR_INVALID_ARG;
    }
    memset(out, 0, sizeof(*out));
    out->col_ptrs = (const double **)malloc(n_cols * sizeof(const double *));
    out->val_ptrs = (const uint64_t **)malloc(n_cols * sizeof(const uint64_t *));
    if (!out->col_ptrs || !out->val_ptrs) {
        free(out->col_ptrs);
        free(out->val_ptrs);
        memset(out, 0, sizeof(*out));
        return CRATER_ERR_OOM;
    }
    for (size_t j = 0u; j < n_cols; ++j) {
        const CrColumn *col = crater_crunch_find_col(tbl, col_names[j]);
        if (!col || col->dtype != CR_TYPE_F64 || col->len != tbl->n_rows) {
            free(out->col_ptrs);
            free(out->val_ptrs);
            memset(out, 0, sizeof(*out));
            return CRATER_ERR_INVALID_ARG;
        }
        out->col_ptrs[j] = (const double *)col->data;
        out->val_ptrs[j] = col->validity;
    }
    out->view.n_rows = tbl->n_rows;
    out->view.n_cols = n_cols;
    out->view.cols = out->col_ptrs;
    out->view.validities = out->val_ptrs;
    return CRATER_OK;
}

static inline void crater_crunch_columnar_f64_destroy(
    CraterCrunchColumnar *v) {
    if (!v) {
        return;
    }
    free(v->col_ptrs);
    free(v->val_ptrs);
    memset(v, 0, sizeof(*v));
}

/* =========================================================================
 * Mixed-Type Feature Matrix Materialization (CR_TYPE_F64, CR_TYPE_I64, CR_TYPE_DICT)
 *   - CR_TYPE_F64  -> 1 double column (null -> NAN)
 *   - CR_TYPE_I64  -> 1 double column (null -> NAN)
 *   - CR_TYPE_DICT -> if onehot_dict == true: expands to K binary columns;
 *                     else: 1 double column with dictionary integer code (null -> NAN)
 * ========================================================================= */
static inline CraterStatus crater_crunch_table_to_matrix(
    const CrTable *tbl, const char *const *feature_cols, size_t n_feature_cols,
    bool onehot_dict, CraterMatrix *X_out) {
    if (!tbl || !feature_cols || n_feature_cols == 0u || !X_out) {
        return CRATER_ERR_INVALID_ARG;
    }
    size_t n_rows = tbl->n_rows;
    const CrColumn **cols =
        (const CrColumn **)malloc(n_feature_cols * sizeof(const CrColumn *));
    if (!cols) {
        return CRATER_ERR_OOM;
    }
    size_t out_cols = 0u;
    for (size_t j = 0u; j < n_feature_cols; ++j) {
        const CrColumn *c = crater_crunch_find_col(tbl, feature_cols[j]);
        if (!c || c->len != n_rows) {
            free(cols);
            return CRATER_ERR_INVALID_ARG;
        }
        if (c->dtype == CR_TYPE_F64 || c->dtype == CR_TYPE_I64) {
            out_cols += 1u;
        } else if (c->dtype == CR_TYPE_DICT) {
            if (onehot_dict) {
                size_t k = (c->storage && c->storage->dict_values)
                               ? c->storage->dict_values->len
                               : 0u;
                if (k == 0u) {
                    /* Infer max code + 1 */
                    const int32_t *codes = (const int32_t *)c->data;
                    for (size_t r = 0u; r < n_rows; ++r) {
                        if (crater_bitmap_is_valid(c->validity, r) &&
                            codes[r] >= 0 && (size_t)(codes[r] + 1) > k) {
                            k = (size_t)(codes[r] + 1);
                        }
                    }
                }
                out_cols += k;
            } else {
                out_cols += 1u;
            }
        } else {
            free(cols);
            return CRATER_ERR_UNSUPPORTED;
        }
        cols[j] = c;
    }

    CraterStatus st = crater_matrix_zeros(X_out, n_rows, out_cols);
    if (st != CRATER_OK) {
        free(cols);
        return st;
    }

    const size_t RBLK = 64u;
    for (size_t r0 = 0u; r0 < n_rows; r0 += RBLK) {
        size_t r1 = (r0 + RBLK <= n_rows) ? (r0 + RBLK) : n_rows;
        size_t dst_c = 0u;
        for (size_t j = 0u; j < n_feature_cols; ++j) {
            const CrColumn *c = cols[j];
            const uint64_t *val = c->validity;
            if (c->dtype == CR_TYPE_F64) {
                const double *src = (const double *)c->data;
                if (!val) {
                    for (size_t r = r0; r < r1; ++r) {
                        X_out->data[r * out_cols + dst_c] = src[r];
                    }
                } else {
                    for (size_t r = r0; r < r1; ++r) {
                        X_out->data[r * out_cols + dst_c] =
                            crater_bitmap_is_valid(val, r) ? src[r]
                                                           : (double)NAN;
                    }
                }
                dst_c += 1u;
            } else if (c->dtype == CR_TYPE_I64) {
                const int64_t *src = (const int64_t *)c->data;
                if (!val) {
                    for (size_t r = r0; r < r1; ++r) {
                        X_out->data[r * out_cols + dst_c] = (double)src[r];
                    }
                } else {
                    for (size_t r = r0; r < r1; ++r) {
                        X_out->data[r * out_cols + dst_c] =
                            crater_bitmap_is_valid(val, r) ? (double)src[r]
                                                           : (double)NAN;
                    }
                }
                dst_c += 1u;
            } else { /* CR_TYPE_DICT */
                const int32_t *codes = (const int32_t *)c->data;
                if (onehot_dict) {
                    size_t k = (c->storage && c->storage->dict_values)
                                   ? c->storage->dict_values->len
                                   : 0u;
                    if (k == 0u) {
                        for (size_t r = 0u; r < n_rows; ++r) {
                            if (crater_bitmap_is_valid(val, r) &&
                                codes[r] >= 0 && (size_t)(codes[r] + 1) > k) {
                                k = (size_t)(codes[r] + 1);
                            }
                        }
                    }
                    for (size_t r = r0; r < r1; ++r) {
                        if (crater_bitmap_is_valid(val, r) && codes[r] >= 0 &&
                            (size_t)codes[r] < k) {
                            X_out->data[r * out_cols + dst_c + (size_t)codes[r]] =
                                1.0;
                        }
                    }
                    dst_c += k;
                } else {
                    for (size_t r = r0; r < r1; ++r) {
                        X_out->data[r * out_cols + dst_c] =
                            crater_bitmap_is_valid(val, r) ? (double)codes[r]
                                                           : (double)NAN;
                    }
                    dst_c += 1u;
                }
            }
        }
    }

    free(cols);
    return CRATER_OK;
}

/* Extract classification target vector (int64_t) from CR_TYPE_I64 or CR_TYPE_DICT. */
static inline CraterStatus crater_crunch_extract_target_i64(
    const CrTable *tbl, const char *target_col, int64_t *y_out) {
    const CrColumn *col = crater_crunch_find_col(tbl, target_col);
    if (!col || !y_out) {
        return CRATER_ERR_INVALID_ARG;
    }
    if (col->dtype == CR_TYPE_I64) {
        memcpy(y_out, col->data, col->len * sizeof(int64_t));
        return CRATER_OK;
    }
    if (col->dtype == CR_TYPE_DICT) {
        const int32_t *codes = (const int32_t *)col->data;
        for (size_t i = 0u; i < col->len; ++i) {
            y_out[i] = (int64_t)codes[i];
        }
        return CRATER_OK;
    }
    return CRATER_ERR_UNSUPPORTED;
}

/* Extract regression target vector (double) from CR_TYPE_F64 or CR_TYPE_I64. */
static inline CraterStatus crater_crunch_extract_target_f64(
    const CrTable *tbl, const char *target_col, double *y_out) {
    const CrColumn *col = crater_crunch_find_col(tbl, target_col);
    if (!col || !y_out) {
        return CRATER_ERR_INVALID_ARG;
    }
    if (col->dtype == CR_TYPE_F64) {
        memcpy(y_out, col->data, col->len * sizeof(double));
        return CRATER_OK;
    }
    if (col->dtype == CR_TYPE_I64) {
        const int64_t *vals = (const int64_t *)col->data;
        for (size_t i = 0u; i < col->len; ++i) {
            y_out[i] = (double)vals[i];
        }
        return CRATER_OK;
    }
    return CRATER_ERR_UNSUPPORTED;
}

/* =========================================================================
 * Zero-Copy Direct Fit Wrappers for Trees, Forests, HistGBDT & Scalers
 *   Available automatically whenever the corresponding crater header is included.
 * ========================================================================= */
#ifdef CRATER_GBDT_H
static inline CraterStatus crater_crunch_hist_gbdt_clf_fit(
    CraterHistGBDTClassifier *m, const CrTable *tbl,
    const char *const *feature_cols, size_t n_features,
    const char *target_col) {
    CraterCrunchColumnar cv;
    CraterStatus st =
        crater_crunch_columnar_f64_init(&cv, tbl, feature_cols, n_features);
    if (st != CRATER_OK) {
        return st;
    }
    const int64_t *y_ptr = NULL;
    size_t y_len = 0u;
    st = crater_crunch_i64_view(tbl, target_col, &y_ptr, NULL, &y_len);
    if (st == CRATER_OK && y_len == tbl->n_rows) {
        st = crater_hist_gbdt_clf_fit_columnar(m, &cv.view, y_ptr, NULL);
    } else {
        int64_t *y_tmp = (int64_t *)malloc(tbl->n_rows * sizeof(int64_t));
        if (!y_tmp) {
            st = CRATER_ERR_OOM;
        } else {
            st = crater_crunch_extract_target_i64(tbl, target_col, y_tmp);
            if (st == CRATER_OK) {
                st = crater_hist_gbdt_clf_fit_columnar(m, &cv.view, y_tmp, NULL);
            }
            free(y_tmp);
        }
    }
    crater_crunch_columnar_f64_destroy(&cv);
    return st;
}

static inline CraterStatus crater_crunch_hist_gbdt_reg_fit(
    CraterHistGBDTRegressor *m, const CrTable *tbl,
    const char *const *feature_cols, size_t n_features,
    const char *target_col) {
    CraterCrunchColumnar cv;
    CraterStatus st =
        crater_crunch_columnar_f64_init(&cv, tbl, feature_cols, n_features);
    if (st != CRATER_OK) {
        return st;
    }
    const double *y_ptr = NULL;
    size_t y_len = 0u;
    st = crater_crunch_f64_view(tbl, target_col, &y_ptr, NULL, &y_len);
    if (st == CRATER_OK && y_len == tbl->n_rows) {
        st = crater_hist_gbdt_reg_fit_columnar(m, &cv.view, y_ptr, NULL);
    } else {
        double *y_tmp = (double *)malloc(tbl->n_rows * sizeof(double));
        if (!y_tmp) {
            st = CRATER_ERR_OOM;
        } else {
            st = crater_crunch_extract_target_f64(tbl, target_col, y_tmp);
            if (st == CRATER_OK) {
                st = crater_hist_gbdt_reg_fit_columnar(m, &cv.view, y_tmp, NULL);
            }
            free(y_tmp);
        }
    }
    crater_crunch_columnar_f64_destroy(&cv);
    return st;
}
#endif

#ifdef CRATER_TREE_H
static inline CraterStatus crater_crunch_rf_clf_fit(
    CraterRandomForestClassifier *m, const CrTable *tbl,
    const char *const *feature_cols, size_t n_features,
    const char *target_col) {
    CraterCrunchColumnar cv;
    CraterStatus st =
        crater_crunch_columnar_f64_init(&cv, tbl, feature_cols, n_features);
    if (st != CRATER_OK) {
        return st;
    }
    const int64_t *y_ptr = NULL;
    size_t y_len = 0u;
    st = crater_crunch_i64_view(tbl, target_col, &y_ptr, NULL, &y_len);
    if (st == CRATER_OK && y_len == tbl->n_rows) {
        st = crater_rf_clf_fit_columnar(m, &cv.view, y_ptr, NULL);
    } else {
        int64_t *y_tmp = (int64_t *)malloc(tbl->n_rows * sizeof(int64_t));
        if (!y_tmp) {
            st = CRATER_ERR_OOM;
        } else {
            st = crater_crunch_extract_target_i64(tbl, target_col, y_tmp);
            if (st == CRATER_OK) {
                st = crater_rf_clf_fit_columnar(m, &cv.view, y_tmp, NULL);
            }
            free(y_tmp);
        }
    }
    crater_crunch_columnar_f64_destroy(&cv);
    return st;
}

static inline CraterStatus crater_crunch_rf_reg_fit(
    CraterRandomForestRegressor *m, const CrTable *tbl,
    const char *const *feature_cols, size_t n_features,
    const char *target_col) {
    CraterCrunchColumnar cv;
    CraterStatus st =
        crater_crunch_columnar_f64_init(&cv, tbl, feature_cols, n_features);
    if (st != CRATER_OK) {
        return st;
    }
    const double *y_ptr = NULL;
    size_t y_len = 0u;
    st = crater_crunch_f64_view(tbl, target_col, &y_ptr, NULL, &y_len);
    if (st == CRATER_OK && y_len == tbl->n_rows) {
        st = crater_rf_reg_fit_columnar(m, &cv.view, y_ptr, NULL);
    } else {
        double *y_tmp = (double *)malloc(tbl->n_rows * sizeof(double));
        if (!y_tmp) {
            st = CRATER_ERR_OOM;
        } else {
            st = crater_crunch_extract_target_f64(tbl, target_col, y_tmp);
            if (st == CRATER_OK) {
                st = crater_rf_reg_fit_columnar(m, &cv.view, y_tmp, NULL);
            }
            free(y_tmp);
        }
    }
    crater_crunch_columnar_f64_destroy(&cv);
    return st;
}
#endif

#ifdef CRATER_PREPROCESS_H
static inline CraterStatus crater_crunch_standard_scaler_fit(
    CraterStandardScaler *s, const CrTable *tbl,
    const char *const *feature_cols, size_t n_features) {
    CraterCrunchColumnar cv;
    CraterStatus st =
        crater_crunch_columnar_f64_init(&cv, tbl, feature_cols, n_features);
    if (st != CRATER_OK) {
        return st;
    }
    st = crater_standard_scaler_fit_columnar(s, &cv.view);
    crater_crunch_columnar_f64_destroy(&cv);
    return st;
}
#endif

#ifdef __cplusplus
}
#endif

#endif /* CRATER_CRUNCH_H */
