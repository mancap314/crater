#ifndef CRATER_TREE_H
#define CRATER_TREE_H

#include "crater/core.h"
#include "crater/serialize.h"

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef enum CraterTreeCriterion {
    CRATER_CRITERION_GINI = 0,
    CRATER_CRITERION_ENTROPY = 1,
    CRATER_CRITERION_MSE = 2
} CraterTreeCriterion;

typedef struct CraterTreeNode {
    int32_t feature;     /* -1 for leaf */
    int32_t left;        /* index of left child, -1 for leaf */
    int32_t right;       /* index of right child, -1 for leaf */
    uint32_t n_samples;
    double threshold;
    double value;        /* regression prediction or majority class index */
    size_t proba_offset; /* offset into tree->leaf_probas (classifier only) */
} CraterTreeNode;

typedef struct CraterTreeParams {
    CraterTreeCriterion criterion;
    size_t max_depth;         /* 0 = unlimited */
    size_t min_samples_split; /* default 2 */
    size_t min_samples_leaf;  /* default 1 */
    size_t max_features;      /* 0 = all features */
    bool class_weight_balanced;
    uint64_t seed;
} CraterTreeParams;

/* =========================================================================
 * CART Decision Tree Classifier
 * ========================================================================= */
typedef struct CraterDecisionTreeClassifier {
    CraterTreeParams params;
    bool fitted;
    size_t n_features;
    size_t n_classes;
    int64_t *classes;
    double *feature_importances; /* normalized MDI [n_features] */
    size_t n_nodes;
    size_t cap_nodes;
    CraterTreeNode *nodes;
    size_t n_proba_entries;
    size_t cap_proba_entries;
    double *leaf_probas; /* flattened [n_leaves * n_classes] */
} CraterDecisionTreeClassifier;

CRATER_API void crater_dt_clf_init(CraterDecisionTreeClassifier *m,
                        CraterTreeParams params);
CRATER_API void crater_dt_clf_destroy(CraterDecisionTreeClassifier *m);
CRATER_API CraterStatus crater_dt_clf_fit(CraterDecisionTreeClassifier *m,
                               const CraterMatrixView *X, const int64_t *y,
                               const double *sample_weight);
/* Zero-copy columnar fit directly over CraterColumnarView (no transpose). */
CRATER_API CraterStatus crater_dt_clf_fit_columnar(CraterDecisionTreeClassifier *m,
                                        const CraterColumnarView *X,
                                        const int64_t *y,
                                        const double *sample_weight);
CRATER_API CraterStatus crater_dt_clf_predict_proba(const CraterDecisionTreeClassifier *m,
                                         const CraterMatrixView *X,
                                         double *proba_out);
CRATER_API CraterStatus crater_dt_clf_predict(const CraterDecisionTreeClassifier *m,
                                   const CraterMatrixView *X, int64_t *y_out);
CRATER_API CraterStatus crater_dt_clf_save(const CraterDecisionTreeClassifier *m,
                                CraterWriter *w);
CRATER_API CraterStatus crater_dt_clf_load(CraterDecisionTreeClassifier *m,
                                CraterReader *r);

/* =========================================================================
 * CART Decision Tree Regressor
 * ========================================================================= */
typedef struct CraterDecisionTreeRegressor {
    CraterTreeParams params;
    bool fitted;
    size_t n_features;
    double *feature_importances; /* normalized MDI [n_features] */
    size_t n_nodes;
    size_t cap_nodes;
    CraterTreeNode *nodes;
} CraterDecisionTreeRegressor;

CRATER_API void crater_dt_reg_init(CraterDecisionTreeRegressor *m,
                        CraterTreeParams params);
CRATER_API void crater_dt_reg_destroy(CraterDecisionTreeRegressor *m);
CRATER_API CraterStatus crater_dt_reg_fit(CraterDecisionTreeRegressor *m,
                               const CraterMatrixView *X, const double *y,
                               const double *sample_weight);
CRATER_API CraterStatus crater_dt_reg_fit_columnar(CraterDecisionTreeRegressor *m,
                                        const CraterColumnarView *X,
                                        const double *y,
                                        const double *sample_weight);
CRATER_API CraterStatus crater_dt_reg_predict(const CraterDecisionTreeRegressor *m,
                                   const CraterMatrixView *X, double *y_out);
CRATER_API CraterStatus crater_dt_reg_save(const CraterDecisionTreeRegressor *m,
                                CraterWriter *w);
CRATER_API CraterStatus crater_dt_reg_load(CraterDecisionTreeRegressor *m,
                                CraterReader *r);

/* =========================================================================
 * Random Forest Classifier (Parallel tree building via pthread pool)
 * ========================================================================= */
typedef struct CraterRFParams {
    size_t n_estimators;      /* default 100 */
    CraterTreeCriterion criterion;
    size_t max_depth;         /* 0 = unlimited */
    size_t min_samples_split; /* default 2 */
    size_t min_samples_leaf;  /* default 1 */
    size_t max_features;      /* 0 = auto (sqrt(p) clf, p reg) */
    bool bootstrap;           /* default true */
    bool compute_oob_score;   /* compute out-of-bag accuracy/R^2 (requires bootstrap) */
    bool class_weight_balanced;
    uint64_t seed;
} CraterRFParams;

typedef struct CraterRandomForestClassifier {
    CraterRFParams params;
    bool fitted;
    size_t n_features;
    size_t n_classes;
    int64_t *classes;
    double *feature_importances; /* normalized MDI [n_features] */
    double oob_score;            /* OOB accuracy if compute_oob_score && bootstrap */
    CraterDecisionTreeClassifier *trees;
} CraterRandomForestClassifier;

CRATER_API void crater_rf_clf_init(CraterRandomForestClassifier *m, CraterRFParams params);
CRATER_API void crater_rf_clf_destroy(CraterRandomForestClassifier *m);
CRATER_API CraterStatus crater_rf_clf_fit(CraterRandomForestClassifier *m,
                               const CraterMatrixView *X, const int64_t *y,
                               const double *sample_weight);
CRATER_API CraterStatus crater_rf_clf_fit_columnar(CraterRandomForestClassifier *m,
                                        const CraterColumnarView *X,
                                        const int64_t *y,
                                        const double *sample_weight);
CRATER_API CraterStatus crater_rf_clf_predict_proba(const CraterRandomForestClassifier *m,
                                         const CraterMatrixView *X,
                                         double *proba_out);
CRATER_API CraterStatus crater_rf_clf_predict(const CraterRandomForestClassifier *m,
                                   const CraterMatrixView *X, int64_t *y_out);
CRATER_API CraterStatus crater_rf_clf_save(const CraterRandomForestClassifier *m,
                                CraterWriter *w);
CRATER_API CraterStatus crater_rf_clf_load(CraterRandomForestClassifier *m,
                                CraterReader *r);

/* =========================================================================
 * Random Forest Regressor (Parallel tree building via pthread pool)
 * ========================================================================= */
typedef struct CraterRandomForestRegressor {
    CraterRFParams params;
    bool fitted;
    size_t n_features;
    double *feature_importances; /* normalized MDI [n_features] */
    double oob_score;            /* OOB R^2 if compute_oob_score && bootstrap */
    CraterDecisionTreeRegressor *trees;
} CraterRandomForestRegressor;

CRATER_API void crater_rf_reg_init(CraterRandomForestRegressor *m, CraterRFParams params);
CRATER_API void crater_rf_reg_destroy(CraterRandomForestRegressor *m);
CRATER_API CraterStatus crater_rf_reg_fit(CraterRandomForestRegressor *m,
                               const CraterMatrixView *X, const double *y,
                               const double *sample_weight);
CRATER_API CraterStatus crater_rf_reg_fit_columnar(CraterRandomForestRegressor *m,
                                        const CraterColumnarView *X,
                                        const double *y,
                                        const double *sample_weight);
CRATER_API CraterStatus crater_rf_reg_predict(const CraterRandomForestRegressor *m,
                                   const CraterMatrixView *X, double *y_out);
CRATER_API CraterStatus crater_rf_reg_save(const CraterRandomForestRegressor *m,
                                CraterWriter *w);
CRATER_API CraterStatus crater_rf_reg_load(CraterRandomForestRegressor *m,
                                CraterReader *r);

/* Internal shared helpers accepting zero-copy column pointer arrays cols[n_cols] */
CRATER_API CraterStatus crater_tree_presort_columns(const double *const *cols,
                                         size_t n_rows, size_t n_cols,
                                         uint32_t **out_sorted_idx);

CRATER_API CraterStatus crater_dt_clf_fit_columns(
    CraterDecisionTreeClassifier *m, const double *const *cols, size_t n_rows,
    size_t n_cols, const int64_t *y_idx, size_t n_classes,
    const int64_t *classes, const uint32_t *sample_indices, size_t n_sub,
    const uint32_t *presorted_idx, const double *sample_weight);

CRATER_API CraterStatus crater_dt_reg_fit_columns(
    CraterDecisionTreeRegressor *m, const double *const *cols, size_t n_rows,
    size_t n_cols, const double *y, const uint32_t *sample_indices,
    size_t n_sub, const uint32_t *presorted_idx, const double *sample_weight);

#ifdef __cplusplus
}
#endif

#endif /* CRATER_TREE_H */
