#ifndef CRATER_SEARCH_H
#define CRATER_SEARCH_H

#include "crater/core.h"

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/*
 * User evaluation callback invoked for each (candidate, fold) pair.
 * Must be thread-safe (do not mutate shared mutable state in user_ctx).
 * Higher *score_out values indicate better models.
 */
typedef CraterStatus (*CraterCvEvalFn)(const void *param,
                                       const CraterMatrixView *X_train,
                                       const void *y_train,
                                       const CraterMatrixView *X_val,
                                       const void *y_val, void *user_ctx,
                                       double *score_out);

typedef struct CraterSearchResult {
    size_t n_candidates;
    size_t best_index;      /* index into evaluated candidates (0..n_candidates-1) */
    size_t best_grid_index; /* original index in param_grid */
    double best_score;
    double *mean_scores;    /* length n_candidates */
    double *std_scores;     /* length n_candidates */
    size_t *chosen_indices; /* length n_candidates (maps eval idx -> grid idx) */
} CraterSearchResult;

CRATER_API void crater_search_result_destroy(CraterSearchResult *res);

/*
 * Exhaustive parallel k-fold GridSearchCV across `n_candidates` parameter
 * structs laid out contiguously in `param_grid` (stride `param_stride` bytes).
 *
 * When `y_is_clf_i64` is true, `y` is treated as `const int64_t *` (and
 * `stratified` enables StratifiedKFold). Otherwise `y` is `const double *`.
 */
CRATER_API CraterStatus crater_grid_search_cv(
    const CraterMatrixView *X, const void *y, bool y_is_clf_i64,
    const void *param_grid, size_t n_candidates, size_t param_stride,
    size_t n_folds, bool stratified, uint64_t seed, CraterCvEvalFn eval_fn,
    void *user_ctx, CraterSearchResult *result_out);

/*
 * Parallel k-fold RandomizedSearchCV: samples up to `n_iter` distinct
 * candidates uniformly without replacement from `param_grid[0..n_grid_total-1]`.
 */
CRATER_API CraterStatus crater_randomized_search_cv(
    const CraterMatrixView *X, const void *y, bool y_is_clf_i64,
    const void *param_grid, size_t n_grid_total, size_t n_iter,
    size_t param_stride, size_t n_folds, bool stratified, uint64_t seed,
    CraterCvEvalFn eval_fn, void *user_ctx, CraterSearchResult *result_out);

#ifdef __cplusplus
}
#endif

#endif /* CRATER_SEARCH_H */
