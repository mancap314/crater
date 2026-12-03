#ifndef CRATER_GBDT_H
#define CRATER_GBDT_H

#include "crater/core.h"
#include "crater/serialize.h"

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef enum CraterGbdtRegLoss {
    CRATER_GBDT_LOSS_MSE = 0,
    CRATER_GBDT_LOSS_HUBER = 1,
    CRATER_GBDT_LOSS_MAE = 2,
    CRATER_GBDT_LOSS_QUANTILE = 3
} CraterGbdtRegLoss;

typedef struct CraterHistGBDTParams {
    size_t max_iter;          /* number of boosting rounds (default 100) */
    double learning_rate;     /* shrinkage (default 0.1) */
    size_t max_leaf_nodes;    /* leaf-wise limit (default 31) */
    size_t max_depth;         /* 0 = unlimited */
    size_t min_samples_leaf;  /* default 20 */
    double l2_regularization; /* lambda (default 0.0) */
    double l1_regularization; /* alpha soft-thresholding (default 0.0) */
    size_t max_bins;          /* up to 255; bin 255 reserved for NaN (default 255) */
    double min_gain_to_split; /* default 0.0 */
    double subsample;         /* row subsampling in (0, 1] (default 1.0) */
    double colsample_bytree;  /* feature subsampling in (0, 1] (default 1.0) */
    CraterGbdtRegLoss reg_loss;
    double huber_delta;       /* default 1.0 */
    double quantile_alpha;    /* quantile in (0, 1) for QUANTILE loss (default 0.5) */
    double validation_fraction; /* holdout fraction in (0, 0.5) for early stopping (default 0.0 = off) */
    size_t n_iter_no_change;  /* patience rounds for early stopping (default 0 = off) */
    double early_stopping_tol;/* minimum loss improvement (default 1e-7) */
    const uint8_t *is_categorical; /* optional borrowed mask [n_features]: non-zero => categorical */
    bool class_weight_balanced;
    uint64_t seed;
} CraterHistGBDTParams;

typedef struct CraterHistNode {
    int32_t feature;    /* -1 for leaf */
    int32_t left;
    int32_t right;
    uint8_t bin_thresh; /* numeric: go left if bin <= bin_thresh */
    uint8_t default_left; /* non-zero => route NaN/missing to left child */
    uint8_t is_categorical; /* non-zero => use cat_bitset instead of threshold */
    double threshold;   /* exact double threshold for raw prediction */
    double value;       /* leaf contribution (already scaled by learning_rate) */
    uint64_t cat_bitset[4]; /* categorical: bit c set => category c goes left */
} CraterHistNode;

typedef struct CraterHistTree {
    size_t n_nodes;
    CraterHistNode *nodes;
} CraterHistTree;

/* =========================================================================
 * Histogram Gradient Boosted Decision Tree Classifier (Binary & Multiclass)
 * ========================================================================= */
typedef struct CraterHistGBDTClassifier {
    CraterHistGBDTParams params;
    bool fitted;
    size_t n_features;
    size_t n_classes;
    size_t n_trees_per_iter; /* 1 for binary, n_classes for multiclass */
    size_t best_iteration;   /* number of boosting rounds kept */
    int64_t *classes;
    double *init_scores;     /* length n_trees_per_iter */
    double *feature_importances; /* normalized MDI gain [n_features] */
    size_t n_trees;          /* best_iteration * n_trees_per_iter */
    CraterHistTree *trees;
} CraterHistGBDTClassifier;

CRATER_API CraterHistGBDTParams crater_hist_gbdt_default_params(void);

CRATER_API void crater_hist_gbdt_clf_init(CraterHistGBDTClassifier *m,
                               CraterHistGBDTParams params);
CRATER_API void crater_hist_gbdt_clf_destroy(CraterHistGBDTClassifier *m);
CRATER_API CraterStatus crater_hist_gbdt_clf_fit(CraterHistGBDTClassifier *m,
                                      const CraterMatrixView *X,
                                      const int64_t *y,
                                      const double *sample_weight);
/* Zero-copy columnar fit reading directly from CraterColumnarView (null bitmap -> NaN bin). */
CRATER_API CraterStatus crater_hist_gbdt_clf_fit_columnar(CraterHistGBDTClassifier *m,
                                               const CraterColumnarView *X,
                                               const int64_t *y,
                                               const double *sample_weight);
CRATER_API CraterStatus crater_hist_gbdt_clf_predict_proba(
    const CraterHistGBDTClassifier *m, const CraterMatrixView *X,
    double *proba_out);
CRATER_API CraterStatus crater_hist_gbdt_clf_predict(const CraterHistGBDTClassifier *m,
                                          const CraterMatrixView *X,
                                          int64_t *y_out);
CRATER_API CraterStatus crater_hist_gbdt_clf_save(const CraterHistGBDTClassifier *m,
                                       CraterWriter *w);
CRATER_API CraterStatus crater_hist_gbdt_clf_load(CraterHistGBDTClassifier *m,
                                       CraterReader *r);

/* =========================================================================
 * Histogram Gradient Boosted Decision Tree Regressor
 * ========================================================================= */
typedef struct CraterHistGBDTRegressor {
    CraterHistGBDTParams params;
    bool fitted;
    size_t n_features;
    size_t best_iteration;
    double init_score;
    double *feature_importances; /* normalized MDI gain [n_features] */
    size_t n_trees;
    CraterHistTree *trees;
} CraterHistGBDTRegressor;

CRATER_API void crater_hist_gbdt_reg_init(CraterHistGBDTRegressor *m,
                               CraterHistGBDTParams params);
CRATER_API void crater_hist_gbdt_reg_destroy(CraterHistGBDTRegressor *m);
CRATER_API CraterStatus crater_hist_gbdt_reg_fit(CraterHistGBDTRegressor *m,
                                      const CraterMatrixView *X,
                                      const double *y,
                                      const double *sample_weight);
CRATER_API CraterStatus crater_hist_gbdt_reg_fit_columnar(CraterHistGBDTRegressor *m,
                                               const CraterColumnarView *X,
                                               const double *y,
                                               const double *sample_weight);
CRATER_API CraterStatus crater_hist_gbdt_reg_predict(const CraterHistGBDTRegressor *m,
                                          const CraterMatrixView *X,
                                          double *y_out);
CRATER_API CraterStatus crater_hist_gbdt_reg_save(const CraterHistGBDTRegressor *m,
                                       CraterWriter *w);
CRATER_API CraterStatus crater_hist_gbdt_reg_load(CraterHistGBDTRegressor *m,
                                       CraterReader *r);

#ifdef __cplusplus
}
#endif

#endif /* CRATER_GBDT_H */
