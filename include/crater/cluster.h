#ifndef CRATER_CLUSTER_H
#define CRATER_CLUSTER_H

#include "crater/core.h"
#include "crater/serialize.h"

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct CraterKMeans {
    size_t n_clusters;
    size_t n_init;    /* number of k-means++ restarts (default 10) */
    size_t max_iter;  /* default 300 */
    double tol;       /* relative Frobenius tolerance (default 1e-4) */
    uint64_t seed;
    bool fitted;
    size_t n_features;
    size_t n_iter;
    double inertia;
    double *centers;  /* n_clusters x n_features row-major */
} CraterKMeans;

void crater_kmeans_init(CraterKMeans *m, size_t n_clusters, size_t n_init,
                        size_t max_iter, double tol, uint64_t seed);
void crater_kmeans_destroy(CraterKMeans *m);
CraterStatus crater_kmeans_fit(CraterKMeans *m, const CraterMatrixView *X,
                               const double *sample_weight,
                               int64_t *labels_out);
CraterStatus crater_kmeans_predict(const CraterKMeans *m,
                                   const CraterMatrixView *X,
                                   int64_t *labels_out);
/* Computes Euclidean distances from each sample to each cluster center (n x k). */
CraterStatus crater_kmeans_transform(const CraterKMeans *m,
                                     const CraterMatrixView *X,
                                     CraterMatrix *dist_out);
CraterStatus crater_kmeans_save(const CraterKMeans *m, CraterWriter *w);
CraterStatus crater_kmeans_load(CraterKMeans *m, CraterReader *r);

#ifdef __cplusplus
}
#endif

#endif /* CRATER_CLUSTER_H */
