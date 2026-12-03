#ifndef CRATER_METRICS_H
#define CRATER_METRICS_H

#include "crater/core.h"

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef enum CraterAverage {
    CRATER_AVG_BINARY = 0,
    CRATER_AVG_MACRO = 1,
    CRATER_AVG_MICRO = 2,
    CRATER_AVG_WEIGHTED = 3
} CraterAverage;

/* --- Classification Metrics --- */
CRATER_API double crater_accuracy_score(const int64_t *y_true, const int64_t *y_pred,
                             size_t n);
CRATER_API double crater_accuracy_score_weighted(const int64_t *y_true,
                                      const int64_t *y_pred,
                                      const double *sample_weight, size_t n);
CRATER_API double crater_precision_score(const int64_t *y_true, const int64_t *y_pred,
                              size_t n, CraterAverage avg, int64_t pos_label);
CRATER_API double crater_recall_score(const int64_t *y_true, const int64_t *y_pred,
                           size_t n, CraterAverage avg, int64_t pos_label);
CRATER_API double crater_f1_score(const int64_t *y_true, const int64_t *y_pred, size_t n,
                       CraterAverage avg, int64_t pos_label);

/*
 * Log loss (cross-entropy).
 * y_prob is n x n_classes row-major probabilities.
 * y_true contains class indices in [0, n_classes).
 */
CRATER_API double crater_log_loss(const int64_t *y_true, const double *y_prob, size_t n,
                       size_t n_classes);

/* Binary ROC-AUC score (y_true in {0, 1}, y_score = positive-class score/prob). */
CRATER_API double crater_roc_auc_score(const int64_t *y_true, const double *y_score,
                            size_t n);

/*
 * Confusion matrix of size n_classes x n_classes (row = true, col = pred).
 * y_true and y_pred contain class indices in [0, n_classes).
 */
CRATER_API CraterStatus crater_confusion_matrix(const int64_t *y_true,
                                     const int64_t *y_pred, size_t n,
                                     size_t n_classes, size_t *out_cm);

/* --- Regression Metrics --- */
CRATER_API double crater_mse(const double *y_true, const double *y_pred, size_t n);
CRATER_API double crater_mse_weighted(const double *y_true, const double *y_pred,
                           const double *sample_weight, size_t n);
CRATER_API double crater_rmse(const double *y_true, const double *y_pred, size_t n);
CRATER_API double crater_mae(const double *y_true, const double *y_pred, size_t n);
CRATER_API double crater_r2_score(const double *y_true, const double *y_pred, size_t n);
CRATER_API double crater_r2_score_weighted(const double *y_true, const double *y_pred,
                                const double *sample_weight, size_t n);
CRATER_API double crater_explained_variance_score(const double *y_true,
                                       const double *y_pred, size_t n);

/* --- Clustering Metrics --- */
CRATER_API double crater_silhouette_score(const CraterMatrixView *X, const int64_t *labels);
CRATER_API double crater_adjusted_rand_score(const int64_t *labels_true,
                                  const int64_t *labels_pred, size_t n);

/* --- Model-Agnostic Permutation Feature Importance ---
 * Evaluates baseline_score - mean(permuted_score) across n_repeats shuffles
 * of each column of X. Higher score_fn values must mean better performance.
 */
typedef double (*CraterScoreFn)(const void *model, const CraterMatrixView *X,
                                const void *y, void *user_ctx);

CRATER_API CraterStatus crater_permutation_importance(
    const void *model, const CraterMatrixView *X, const void *y,
    CraterScoreFn score_fn, void *user_ctx, size_t n_repeats, uint64_t seed,
    double *importances_mean_out, double *importances_std_out);

#ifdef __cplusplus
}
#endif

#endif /* CRATER_METRICS_H */
