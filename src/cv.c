#include "crater/cv.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

static int cmp_i64_cv(const void *a, const void *b) {
    int64_t ia = *(const int64_t *)a;
    int64_t ib = *(const int64_t *)b;
    return (ia > ib) - (ia < ib);
}

CraterStatus crater_train_test_split_indices(
    size_t n_samples, double test_size, bool shuffle, uint64_t seed,
    const int64_t *y_stratify, size_t *out_n_train, size_t *out_n_test,
    size_t *train_idx, size_t *test_idx) {
    if (n_samples < 2u || !(test_size > 0.0 && test_size < 1.0)) {
        return CRATER_ERR_INVALID_ARG;
    }
    size_t n_test = (size_t)ceil((double)n_samples * test_size);
    if (n_test == 0u) {
        n_test = 1u;
    }
    if (n_test >= n_samples) {
        n_test = n_samples - 1u;
    }
    size_t n_train = n_samples - n_test;

    if (!y_stratify) {
        if (out_n_train) {
            *out_n_train = n_train;
        }
        if (out_n_test) {
            *out_n_test = n_test;
        }
        if (!train_idx && !test_idx) {
            return CRATER_OK;
        }
        size_t *perm = (size_t *)malloc(n_samples * sizeof(size_t));
        if (!perm) {
            return CRATER_ERR_OOM;
        }
        for (size_t i = 0u; i < n_samples; ++i) {
            perm[i] = i;
        }
        if (shuffle) {
            CraterRng rng;
            crater_rng_seed(&rng, seed);
            crater_rng_shuffle_size(&rng, perm, n_samples);
        }
        if (train_idx) {
            memcpy(train_idx, perm, n_train * sizeof(size_t));
        }
        if (test_idx) {
            memcpy(test_idx, perm + n_train, n_test * sizeof(size_t));
        }
        free(perm);
        return CRATER_OK;
    }

    /* Stratified split */
    int64_t *classes = (int64_t *)malloc(n_samples * sizeof(int64_t));
    if (!classes) {
        return CRATER_ERR_OOM;
    }
    memcpy(classes, y_stratify, n_samples * sizeof(int64_t));
    qsort(classes, n_samples, sizeof(int64_t), cmp_i64_cv);
    size_t n_cls = 1u;
    for (size_t i = 1u; i < n_samples; ++i) {
        if (classes[i] != classes[n_cls - 1u]) {
            classes[n_cls++] = classes[i];
        }
    }

    size_t *tmp_train = (size_t *)malloc(n_samples * sizeof(size_t));
    size_t *tmp_test = (size_t *)malloc(n_samples * sizeof(size_t));
    size_t *cls_idx = (size_t *)malloc(n_samples * sizeof(size_t));
    if (!tmp_train || !tmp_test || !cls_idx) {
        free(classes);
        free(tmp_train);
        free(tmp_test);
        free(cls_idx);
        return CRATER_ERR_OOM;
    }

    CraterRng rng;
    crater_rng_seed(&rng, seed);
    size_t tr_cnt = 0u, te_cnt = 0u;
    for (size_t c = 0u; c < n_cls; ++c) {
        size_t cnt = 0u;
        for (size_t i = 0u; i < n_samples; ++i) {
            if (y_stratify[i] == classes[c]) {
                cls_idx[cnt++] = i;
            }
        }
        if (shuffle) {
            crater_rng_shuffle_size(&rng, cls_idx, cnt);
        }
        size_t c_test = (size_t)llround((double)cnt * test_size);
        if (c_test == 0u && cnt > 1u) {
            c_test = 1u;
        }
        if (c_test >= cnt && cnt > 1u) {
            c_test = cnt - 1u;
        }
        size_t c_train = cnt - c_test;
        for (size_t i = 0u; i < c_train; ++i) {
            tmp_train[tr_cnt++] = cls_idx[i];
        }
        for (size_t i = c_train; i < cnt; ++i) {
            tmp_test[te_cnt++] = cls_idx[i];
        }
    }
    if (shuffle) {
        crater_rng_shuffle_size(&rng, tmp_train, tr_cnt);
        crater_rng_shuffle_size(&rng, tmp_test, te_cnt);
    }
    if (out_n_train) {
        *out_n_train = tr_cnt;
    }
    if (out_n_test) {
        *out_n_test = te_cnt;
    }
    if (train_idx) {
        memcpy(train_idx, tmp_train, tr_cnt * sizeof(size_t));
    }
    if (test_idx) {
        memcpy(test_idx, tmp_test, te_cnt * sizeof(size_t));
    }
    free(classes);
    free(tmp_train);
    free(tmp_test);
    free(cls_idx);
    return CRATER_OK;
}

CraterStatus crater_matrix_gather_rows(const CraterMatrixView *X,
                                       const size_t *indices, size_t n_indices,
                                       CraterMatrix *X_out) {
    if (!X || !X->data || (!indices && n_indices > 0u) || !X_out) {
        return CRATER_ERR_INVALID_ARG;
    }
    CraterStatus st = crater_matrix_init(X_out, n_indices, X->n_cols);
    if (st != CRATER_OK) {
        return st;
    }
    for (size_t i = 0u; i < n_indices; ++i) {
        if (indices[i] >= X->n_rows) {
            crater_matrix_destroy(X_out);
            return CRATER_ERR_INVALID_ARG;
        }
        memcpy(X_out->data + i * X_out->stride,
               X->data + indices[i] * X->stride, X->n_cols * sizeof(double));
    }
    return CRATER_OK;
}

CraterStatus crater_kfold_init(CraterKFold *kf, size_t n_samples,
                               size_t n_splits, bool shuffle, uint64_t seed) {
    if (!kf || n_splits < 2u || n_samples < n_splits) {
        return CRATER_ERR_INVALID_ARG;
    }
    memset(kf, 0, sizeof(*kf));
    kf->n_splits = n_splits;
    kf->n_samples = n_samples;
    kf->shuffle = shuffle;
    kf->seed = seed;
    kf->fold_ids = (size_t *)malloc(n_samples * sizeof(size_t));
    size_t *order = (size_t *)malloc(n_samples * sizeof(size_t));
    if (!kf->fold_ids || !order) {
        free(order);
        crater_kfold_destroy(kf);
        return CRATER_ERR_OOM;
    }
    for (size_t i = 0u; i < n_samples; ++i) {
        order[i] = i;
    }
    if (shuffle) {
        CraterRng rng;
        crater_rng_seed(&rng, seed);
        crater_rng_shuffle_size(&rng, order, n_samples);
    }
    size_t base = n_samples / n_splits;
    size_t rem = n_samples % n_splits;
    size_t pos = 0u;
    for (size_t f = 0u; f < n_splits; ++f) {
        size_t sz = base + (f < rem ? 1u : 0u);
        for (size_t k = 0u; k < sz; ++k) {
            kf->fold_ids[order[pos++]] = f;
        }
    }
    free(order);
    return CRATER_OK;
}

CraterStatus crater_stratified_kfold_init(CraterKFold *kf, const int64_t *y,
                                          size_t n_samples, size_t n_splits,
                                          bool shuffle, uint64_t seed) {
    if (!kf || !y || n_splits < 2u || n_samples < n_splits) {
        return CRATER_ERR_INVALID_ARG;
    }
    memset(kf, 0, sizeof(*kf));
    kf->n_splits = n_splits;
    kf->n_samples = n_samples;
    kf->shuffle = shuffle;
    kf->seed = seed;
    kf->fold_ids = (size_t *)malloc(n_samples * sizeof(size_t));
    int64_t *classes = (int64_t *)malloc(n_samples * sizeof(int64_t));
    size_t *cls_idx = (size_t *)malloc(n_samples * sizeof(size_t));
    if (!kf->fold_ids || !classes || !cls_idx) {
        free(classes);
        free(cls_idx);
        crater_kfold_destroy(kf);
        return CRATER_ERR_OOM;
    }
    memcpy(classes, y, n_samples * sizeof(int64_t));
    qsort(classes, n_samples, sizeof(int64_t), cmp_i64_cv);
    size_t n_cls = 1u;
    for (size_t i = 1u; i < n_samples; ++i) {
        if (classes[i] != classes[n_cls - 1u]) {
            classes[n_cls++] = classes[i];
        }
    }
    CraterRng rng;
    crater_rng_seed(&rng, seed);
    size_t fold_cursor = 0u;
    for (size_t c = 0u; c < n_cls; ++c) {
        size_t cnt = 0u;
        for (size_t i = 0u; i < n_samples; ++i) {
            if (y[i] == classes[c]) {
                cls_idx[cnt++] = i;
            }
        }
        if (shuffle) {
            crater_rng_shuffle_size(&rng, cls_idx, cnt);
        }
        for (size_t i = 0u; i < cnt; ++i) {
            kf->fold_ids[cls_idx[i]] = fold_cursor % n_splits;
            fold_cursor++;
        }
    }
    free(classes);
    free(cls_idx);
    return CRATER_OK;
}

void crater_kfold_destroy(CraterKFold *kf) {
    if (!kf) {
        return;
    }
    free(kf->fold_ids);
    memset(kf, 0, sizeof(*kf));
}

CraterStatus crater_kfold_get_split(const CraterKFold *kf, size_t fold,
                                    size_t *train_idx, size_t *out_n_train,
                                    size_t *val_idx, size_t *out_n_val) {
    if (!kf || !kf->fold_ids || fold >= kf->n_splits) {
        return CRATER_ERR_INVALID_ARG;
    }
    size_t nt = 0u, nv = 0u;
    for (size_t i = 0u; i < kf->n_samples; ++i) {
        if (kf->fold_ids[i] == fold) {
            if (val_idx) {
                val_idx[nv] = i;
            }
            nv++;
        } else {
            if (train_idx) {
                train_idx[nt] = i;
            }
            nt++;
        }
    }
    if (out_n_train) {
        *out_n_train = nt;
    }
    if (out_n_val) {
        *out_n_val = nv;
    }
    return CRATER_OK;
}

CraterStatus crater_cross_val_score(const CraterMatrixView *X,
                                    const CraterKFold *kf,
                                    CraterCVFoldEvalFn eval_fn, void *user_ctx,
                                    double *out_scores) {
    if (!X || !kf || !eval_fn || !out_scores || X->n_rows != kf->n_samples) {
        return CRATER_ERR_INVALID_ARG;
    }
    size_t *tr_idx = (size_t *)malloc(kf->n_samples * sizeof(size_t));
    size_t *va_idx = (size_t *)malloc(kf->n_samples * sizeof(size_t));
    if (!tr_idx || !va_idx) {
        free(tr_idx);
        free(va_idx);
        return CRATER_ERR_OOM;
    }
    CraterStatus st = CRATER_OK;
    for (size_t f = 0u; f < kf->n_splits; ++f) {
        size_t nt = 0u, nv = 0u;
        crater_kfold_get_split(kf, f, tr_idx, &nt, va_idx, &nv);
        CraterMatrix X_tr, X_va;
        st = crater_matrix_gather_rows(X, tr_idx, nt, &X_tr);
        if (st != CRATER_OK) {
            break;
        }
        st = crater_matrix_gather_rows(X, va_idx, nv, &X_va);
        if (st != CRATER_OK) {
            crater_matrix_destroy(&X_tr);
            break;
        }
        CraterMatrixView v_tr = crater_matrix_as_view(&X_tr);
        CraterMatrixView v_va = crater_matrix_as_view(&X_va);
        st = eval_fn(&v_tr, tr_idx, nt, &v_va, va_idx, nv, user_ctx,
                     &out_scores[f]);
        crater_matrix_destroy(&X_tr);
        crater_matrix_destroy(&X_va);
        if (st != CRATER_OK) {
            break;
        }
    }
    free(tr_idx);
    free(va_idx);
    return st;
}
