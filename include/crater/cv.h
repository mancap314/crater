#ifndef CRATER_CV_H
#define CRATER_CV_H

#include "crater/core.h"

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/*
 * Computes train/test index split for n_samples.
 * If y_stratify != NULL, performs stratified split preserving class proportions.
 * Caller provides train_idx (size >= n_train) and test_idx (size >= n_test),
 * or passes NULL to query n_train/n_test first.
 */
CRATER_API CraterStatus crater_train_test_split_indices(
    size_t n_samples, double test_size, bool shuffle, uint64_t seed,
    const int64_t *y_stratify, size_t *out_n_train, size_t *out_n_test,
    size_t *train_idx, size_t *test_idx);

/* Helper to gather rows of X according to an index array. */
CRATER_API CraterStatus crater_matrix_gather_rows(const CraterMatrixView *X,
                                       const size_t *indices, size_t n_indices,
                                       CraterMatrix *X_out);

typedef struct CraterKFold {
    size_t n_splits;
    size_t n_samples;
    bool shuffle;
    uint64_t seed;
    size_t *fold_ids; /* length n_samples, values in [0, n_splits) */
} CraterKFold;

CRATER_API CraterStatus crater_kfold_init(CraterKFold *kf, size_t n_samples,
                               size_t n_splits, bool shuffle, uint64_t seed);
CRATER_API CraterStatus crater_stratified_kfold_init(CraterKFold *kf, const int64_t *y,
                                          size_t n_samples, size_t n_splits,
                                          bool shuffle, uint64_t seed);
CRATER_API void crater_kfold_destroy(CraterKFold *kf);

/* Extract train/val index arrays for fold k in [0, n_splits). */
CRATER_API CraterStatus crater_kfold_get_split(const CraterKFold *kf, size_t fold,
                                    size_t *train_idx, size_t *out_n_train,
                                    size_t *val_idx, size_t *out_n_val);

/* Generic cross-validation callback */
typedef CraterStatus (*CraterCVFoldEvalFn)(
    const CraterMatrixView *X_train, const size_t *train_idx, size_t n_train,
    const CraterMatrixView *X_val, const size_t *val_idx, size_t n_val,
    void *user_ctx, double *out_score);

CRATER_API CraterStatus crater_cross_val_score(const CraterMatrixView *X,
                                    const CraterKFold *kf,
                                    CraterCVFoldEvalFn eval_fn, void *user_ctx,
                                    double *out_scores);

#ifdef __cplusplus
}
#endif

#endif /* CRATER_CV_H */
