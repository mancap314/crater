#include "crater/search.h"
#include "crater/cv.h"
#include "crater/thread_pool.h"

#include <float.h>
#include <math.h>
#include <stdatomic.h>
#include <stdlib.h>
#include <string.h>

void crater_search_result_destroy(CraterSearchResult *res) {
    if (!res) {
        return;
    }
    free(res->mean_scores);
    free(res->std_scores);
    free(res->chosen_indices);
    memset(res, 0, sizeof(*res));
}

typedef struct FoldData {
    CraterMatrix X_tr;
    CraterMatrix X_va;
    void *y_tr;
    void *y_va;
} FoldData;

typedef struct SearchParCtx {
    const uint8_t *param_grid;
    const size_t *chosen;
    size_t param_stride;
    size_t n_folds;
    const FoldData *folds;
    CraterCvEvalFn eval_fn;
    void *user_ctx;
    double *scores; /* n_candidates x n_folds */
    atomic_int err;
} SearchParCtx;

static void search_worker(size_t start, size_t end, size_t worker_id,
                          void *ctx_ptr) {
    (void)worker_id;
    SearchParCtx *ctx = (SearchParCtx *)ctx_ptr;
    size_t K = ctx->n_folds;
    for (size_t task = start; task < end; ++task) {
        if (atomic_load_explicit(&ctx->err, memory_order_relaxed) !=
            (int)CRATER_OK) {
            break;
        }
        size_t ci = task / K;
        size_t fold = task % K;
        size_t grid_idx = ctx->chosen[ci];
        const void *param = ctx->param_grid + grid_idx * ctx->param_stride;
        CraterMatrixView Xtr = crater_matrix_as_view(&ctx->folds[fold].X_tr);
        CraterMatrixView Xva = crater_matrix_as_view(&ctx->folds[fold].X_va);
        double sc = 0.0;
        CraterStatus st = ctx->eval_fn(param, &Xtr, ctx->folds[fold].y_tr, &Xva,
                                       ctx->folds[fold].y_va, ctx->user_ctx,
                                       &sc);
        if (st != CRATER_OK) {
            atomic_store_explicit(&ctx->err, (int)st, memory_order_relaxed);
            break;
        }
        ctx->scores[task] = sc;
    }
}

static CraterStatus run_search_common(
    const CraterMatrixView *X, const void *y, bool y_is_clf_i64,
    const void *param_grid, const size_t *chosen, size_t n_candidates,
    size_t param_stride, size_t n_folds, bool stratified, uint64_t seed,
    CraterCvEvalFn eval_fn, void *user_ctx, CraterSearchResult *result_out) {
    if (!X || !X->data || !y || !param_grid || !chosen || n_candidates == 0u ||
        param_stride == 0u || n_folds < 2u || n_folds > X->n_rows || !eval_fn ||
        !result_out) {
        return crater_set_last_error(CRATER_ERR_INVALID_ARG,
                                     "search_cv: invalid arguments");
    }
    memset(result_out, 0, sizeof(*result_out));

    CraterKFold kf;
    CraterStatus st = (stratified && y_is_clf_i64)
                          ? crater_stratified_kfold_init(
                                &kf, (const int64_t *)y, X->n_rows, n_folds,
                                true, seed)
                          : crater_kfold_init(&kf, X->n_rows, n_folds, true,
                                              seed);
    if (st != CRATER_OK) {
        return st;
    }

    FoldData *folds = (FoldData *)calloc(n_folds, sizeof(FoldData));
    size_t *tr_idx = (size_t *)malloc(X->n_rows * sizeof(size_t));
    size_t *va_idx = (size_t *)malloc(X->n_rows * sizeof(size_t));
    if (!folds || !tr_idx || !va_idx) {
        free(folds);
        free(tr_idx);
        free(va_idx);
        crater_kfold_destroy(&kf);
        return CRATER_ERR_OOM;
    }

    size_t elem_sz = y_is_clf_i64 ? sizeof(int64_t) : sizeof(double);
    size_t d = X->n_cols;
    for (size_t f = 0u; f < n_folds && st == CRATER_OK; ++f) {
        size_t n_tr = 0u, n_va = 0u;
        st = crater_kfold_get_split(&kf, f, tr_idx, &n_tr, va_idx, &n_va);
        if (st != CRATER_OK) {
            break;
        }
        st = crater_matrix_init(&folds[f].X_tr, n_tr, d);
        if (st == CRATER_OK) {
            st = crater_matrix_init(&folds[f].X_va, n_va, d);
        }
        folds[f].y_tr = malloc(n_tr * elem_sz);
        folds[f].y_va = malloc(n_va * elem_sz);
        if (st != CRATER_OK || !folds[f].y_tr || !folds[f].y_va) {
            st = CRATER_ERR_OOM;
            break;
        }
        for (size_t i = 0u; i < n_tr; ++i) {
            memcpy(folds[f].X_tr.data + i * d,
                   X->data + tr_idx[i] * X->stride, d * sizeof(double));
            memcpy((uint8_t *)folds[f].y_tr + i * elem_sz,
                   (const uint8_t *)y + tr_idx[i] * elem_sz, elem_sz);
        }
        for (size_t i = 0u; i < n_va; ++i) {
            memcpy(folds[f].X_va.data + i * d,
                   X->data + va_idx[i] * X->stride, d * sizeof(double));
            memcpy((uint8_t *)folds[f].y_va + i * elem_sz,
                   (const uint8_t *)y + va_idx[i] * elem_sz, elem_sz);
        }
    }
    free(tr_idx);
    free(va_idx);
    crater_kfold_destroy(&kf);

    size_t n_tasks = n_candidates * n_folds;
    double *scores = (double *)calloc(n_tasks, sizeof(double));
    if (st == CRATER_OK && !scores) {
        st = CRATER_ERR_OOM;
    }

    if (st == CRATER_OK) {
        SearchParCtx pctx = {(const uint8_t *)param_grid,
                             chosen,
                             param_stride,
                             n_folds,
                             folds,
                             eval_fn,
                             user_ctx,
                             scores,
                             0};
        atomic_init(&pctx.err, (int)CRATER_OK);
        crater_pool_parallel_for(crater_global_pool(), n_tasks, 1u,
                                 search_worker, &pctx);
        st = (CraterStatus)atomic_load(&pctx.err);
    }

    if (st == CRATER_OK) {
        result_out->n_candidates = n_candidates;
        result_out->mean_scores =
            (double *)calloc(n_candidates, sizeof(double));
        result_out->std_scores = (double *)calloc(n_candidates, sizeof(double));
        result_out->chosen_indices =
            (size_t *)malloc(n_candidates * sizeof(size_t));
        if (!result_out->mean_scores || !result_out->std_scores ||
            !result_out->chosen_indices) {
            crater_search_result_destroy(result_out);
            st = CRATER_ERR_OOM;
        } else {
            memcpy(result_out->chosen_indices, chosen,
                   n_candidates * sizeof(size_t));
            size_t best_i = 0u;
            double best_sc = -DBL_MAX;
            for (size_t c = 0u; c < n_candidates; ++c) {
                double sum = 0.0;
                for (size_t f = 0u; f < n_folds; ++f) {
                    sum += scores[c * n_folds + f];
                }
                double mean = sum / (double)n_folds;
                double v = 0.0;
                for (size_t f = 0u; f < n_folds; ++f) {
                    double diff = scores[c * n_folds + f] - mean;
                    v += diff * diff;
                }
                result_out->mean_scores[c] = mean;
                result_out->std_scores[c] = sqrt(v / (double)n_folds);
                if (mean > best_sc) {
                    best_sc = mean;
                    best_i = c;
                }
            }
            result_out->best_index = best_i;
            result_out->best_grid_index = chosen[best_i];
            result_out->best_score = best_sc;
        }
    }

    free(scores);
    for (size_t f = 0u; f < n_folds; ++f) {
        crater_matrix_destroy(&folds[f].X_tr);
        crater_matrix_destroy(&folds[f].X_va);
        free(folds[f].y_tr);
        free(folds[f].y_va);
    }
    free(folds);
    return st;
}

CraterStatus crater_grid_search_cv(
    const CraterMatrixView *X, const void *y, bool y_is_clf_i64,
    const void *param_grid, size_t n_candidates, size_t param_stride,
    size_t n_folds, bool stratified, uint64_t seed, CraterCvEvalFn eval_fn,
    void *user_ctx, CraterSearchResult *result_out) {
    if (n_candidates == 0u) {
        return CRATER_ERR_INVALID_ARG;
    }
    size_t *chosen = (size_t *)malloc(n_candidates * sizeof(size_t));
    if (!chosen) {
        return CRATER_ERR_OOM;
    }
    for (size_t i = 0u; i < n_candidates; ++i) {
        chosen[i] = i;
    }
    CraterStatus st =
        run_search_common(X, y, y_is_clf_i64, param_grid, chosen, n_candidates,
                          param_stride, n_folds, stratified, seed, eval_fn,
                          user_ctx, result_out);
    free(chosen);
    return st;
}

CraterStatus crater_randomized_search_cv(
    const CraterMatrixView *X, const void *y, bool y_is_clf_i64,
    const void *param_grid, size_t n_grid_total, size_t n_iter,
    size_t param_stride, size_t n_folds, bool stratified, uint64_t seed,
    CraterCvEvalFn eval_fn, void *user_ctx, CraterSearchResult *result_out) {
    if (n_grid_total == 0u || n_iter == 0u) {
        return CRATER_ERR_INVALID_ARG;
    }
    size_t k = n_iter < n_grid_total ? n_iter : n_grid_total;
    size_t *perm = (size_t *)malloc(n_grid_total * sizeof(size_t));
    if (!perm) {
        return CRATER_ERR_OOM;
    }
    for (size_t i = 0u; i < n_grid_total; ++i) {
        perm[i] = i;
    }
    CraterRng rng;
    crater_rng_seed(&rng, seed ^ 0x517cc1b727220a95ull);
    crater_rng_shuffle_size(&rng, perm, n_grid_total);
    CraterStatus st =
        run_search_common(X, y, y_is_clf_i64, param_grid, perm, k, param_stride,
                          n_folds, stratified, seed, eval_fn, user_ctx,
                          result_out);
    free(perm);
    return st;
}
