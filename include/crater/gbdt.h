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
    CRATER_GBDT_LOSS_HUBER = 1
} CraterGbdtRegLoss;

typedef struct CraterHistGBDTParams {
    size_t max_iter;          /* number of boosting rounds (default 100) */
    double learning_rate;     /* shrinkage (default 0.1) */
    size_t max_leaf_nodes;    /* leaf-wise limit (default 31) */
    size_t max_depth;         /* 0 = unlimited */
    size_t min_samples_leaf;  /* default 20 */
    double l2_regularization; /* lambda (default 0.0) */
    size_t max_bins;          /* up to 255 (default 255) */
    double min_gain_to_split; /* default 0.0 */
    CraterGbdtRegLoss reg_loss;
    double huber_delta;       /* default 1.0 */
    uint64_t seed;
} CraterHistGBDTParams;

typedef struct CraterHistNode {
    int32_t feature;    /* -1 for leaf */
    int32_t left;
    int32_t right;
    uint8_t bin_thresh; /* go left if bin <= bin_thresh */
    uint8_t default_left;
    double threshold;   /* exact double threshold for raw prediction */
    double value;       /* leaf contribution (already scaled by learning_rate) */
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
    int64_t *classes;
    double *init_scores;     /* length n_trees_per_iter */
    size_t n_trees;          /* n_rounds * n_trees_per_iter */
    CraterHistTree *trees;
} CraterHistGBDTClassifier;

CraterHistGBDTParams crater_hist_gbdt_default_params(void);

void crater_hist_gbdt_clf_init(CraterHistGBDTClassifier *m,
                               CraterHistGBDTParams params);
void crater_hist_gbdt_clf_destroy(CraterHistGBDTClassifier *m);
CraterStatus crater_hist_gbdt_clf_fit(CraterHistGBDTClassifier *m,
                                      const CraterMatrixView *X,
                                      const int64_t *y);
CraterStatus crater_hist_gbdt_clf_predict_proba(
    const CraterHistGBDTClassifier *m, const CraterMatrixView *X,
    double *proba_out);
CraterStatus crater_hist_gbdt_clf_predict(const CraterHistGBDTClassifier *m,
                                          const CraterMatrixView *X,
                                          int64_t *y_out);
CraterStatus crater_hist_gbdt_clf_save(const CraterHistGBDTClassifier *m,
                                       CraterWriter *w);
CraterStatus crater_hist_gbdt_clf_load(CraterHistGBDTClassifier *m,
                                       CraterReader *r);

/* =========================================================================
 * Histogram Gradient Boosted Decision Tree Regressor
 * ========================================================================= */
typedef struct CraterHistGBDTRegressor {
    CraterHistGBDTParams params;
    bool fitted;
    size_t n_features;
    double init_score;
    size_t n_trees;
    CraterHistTree *trees;
} CraterHistGBDTRegressor;

void crater_hist_gbdt_reg_init(CraterHistGBDTRegressor *m,
                               CraterHistGBDTParams params);
void crater_hist_gbdt_reg_destroy(CraterHistGBDTRegressor *m);
CraterStatus crater_hist_gbdt_reg_fit(CraterHistGBDTRegressor *m,
                                      const CraterMatrixView *X,
                                      const double *y);
CraterStatus crater_hist_gbdt_reg_predict(const CraterHistGBDTRegressor *m,
                                          const CraterMatrixView *X,
                                          double *y_out);
CraterStatus crater_hist_gbdt_reg_save(const CraterHistGBDTRegressor *m,
                                       CraterWriter *w);
CraterStatus crater_hist_gbdt_reg_load(CraterHistGBDTRegressor *m,
                                       CraterReader *r);

#ifdef __cplusplus
}
#endif

#endif /* CRATER_GBDT_H */
