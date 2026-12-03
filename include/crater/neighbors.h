#ifndef CRATER_NEIGHBORS_H
#define CRATER_NEIGHBORS_H

#include "crater/core.h"
#include "crater/serialize.h"

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef enum CraterDistanceMetric {
    CRATER_DIST_EUCLIDEAN = 0,
    CRATER_DIST_MANHATTAN = 1,
    CRATER_DIST_COSINE = 2
} CraterDistanceMetric;

typedef enum CraterKNNWeights {
    CRATER_KNN_UNIFORM = 0,
    CRATER_KNN_DISTANCE = 1
} CraterKNNWeights;

typedef enum CraterKNNAlgorithm {
    CRATER_KNN_AUTO = 0,
    CRATER_KNN_BRUTE = 1,
    CRATER_KNN_KDTREE = 2
} CraterKNNAlgorithm;

typedef struct CraterKDNode CraterKDNode;

typedef struct CraterKDTree {
    size_t n_samples;
    size_t n_features;
    size_t leaf_size;
    size_t n_nodes;
    CraterKDNode *nodes;
    uint32_t *idx_perm;
} CraterKDTree;

/* =========================================================================
 * k-Nearest Neighbors Classifier
 * ========================================================================= */
typedef struct CraterKNNClassifier {
    size_t n_neighbors;
    CraterDistanceMetric metric;
    CraterKNNWeights weights;
    CraterKNNAlgorithm algorithm;
    bool fitted;
    size_t n_samples;
    size_t n_features;
    size_t n_classes;
    int64_t *classes;
    double *X_train; /* n_samples x n_features (unit-normalized if cosine) */
    int64_t *y_train_idx;
    bool use_kdtree;
    CraterKDTree kdtree;
} CraterKNNClassifier;

CRATER_API void crater_knn_clf_init(CraterKNNClassifier *m, size_t n_neighbors,
                         CraterDistanceMetric metric, CraterKNNWeights weights,
                         CraterKNNAlgorithm algorithm);
CRATER_API void crater_knn_clf_destroy(CraterKNNClassifier *m);
CRATER_API CraterStatus crater_knn_clf_fit(CraterKNNClassifier *m,
                                const CraterMatrixView *X, const int64_t *y);
CRATER_API CraterStatus crater_knn_clf_predict_proba(const CraterKNNClassifier *m,
                                          const CraterMatrixView *X,
                                          double *proba_out);
CRATER_API CraterStatus crater_knn_clf_predict(const CraterKNNClassifier *m,
                                    const CraterMatrixView *X, int64_t *y_out);
CRATER_API CraterStatus crater_knn_clf_save(const CraterKNNClassifier *m, CraterWriter *w);
CRATER_API CraterStatus crater_knn_clf_load(CraterKNNClassifier *m, CraterReader *r);

/* =========================================================================
 * k-Nearest Neighbors Regressor
 * ========================================================================= */
typedef struct CraterKNNRegressor {
    size_t n_neighbors;
    CraterDistanceMetric metric;
    CraterKNNWeights weights;
    CraterKNNAlgorithm algorithm;
    bool fitted;
    size_t n_samples;
    size_t n_features;
    double *X_train;
    double *y_train;
    bool use_kdtree;
    CraterKDTree kdtree;
} CraterKNNRegressor;

CRATER_API void crater_knn_reg_init(CraterKNNRegressor *m, size_t n_neighbors,
                         CraterDistanceMetric metric, CraterKNNWeights weights,
                         CraterKNNAlgorithm algorithm);
CRATER_API void crater_knn_reg_destroy(CraterKNNRegressor *m);
CRATER_API CraterStatus crater_knn_reg_fit(CraterKNNRegressor *m,
                                const CraterMatrixView *X, const double *y);
CRATER_API CraterStatus crater_knn_reg_predict(const CraterKNNRegressor *m,
                                    const CraterMatrixView *X, double *y_out);
CRATER_API CraterStatus crater_knn_reg_save(const CraterKNNRegressor *m, CraterWriter *w);
CRATER_API CraterStatus crater_knn_reg_load(CraterKNNRegressor *m, CraterReader *r);

#ifdef __cplusplus
}
#endif

#endif /* CRATER_NEIGHBORS_H */
