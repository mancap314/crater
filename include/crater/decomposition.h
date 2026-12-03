#ifndef CRATER_DECOMPOSITION_H
#define CRATER_DECOMPOSITION_H

#include "crater/core.h"
#include "crater/serialize.h"
#include "crater/sparse.h"

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef enum CraterPCASolver {
    CRATER_PCA_AUTO = 0,
    CRATER_PCA_FULL = 1,
    CRATER_PCA_RANDOMIZED = 2
} CraterPCASolver;

typedef struct CraterPCA {
    size_t n_components_req; /* 0 = min(n_samples, n_features) */
    bool whiten;
    CraterPCASolver solver;
    uint64_t seed;
    bool fitted;
    size_t n_samples;
    size_t n_features;
    size_t n_components;
    double *mean;                     /* length n_features */
    double *components;               /* n_components x n_features */
    double *singular_values;          /* length n_components */
    double *explained_variance;       /* length n_components */
    double *explained_variance_ratio; /* length n_components */
    double total_variance;
} CraterPCA;

CRATER_API void crater_pca_init(CraterPCA *m, size_t n_components, bool whiten,
                     CraterPCASolver solver, uint64_t seed);
CRATER_API void crater_pca_destroy(CraterPCA *m);
CRATER_API CraterStatus crater_pca_fit(CraterPCA *m, const CraterMatrixView *X);
CRATER_API CraterStatus crater_pca_transform(const CraterPCA *m, const CraterMatrixView *X,
                                  CraterMatrix *X_out);
CRATER_API CraterStatus crater_pca_fit_transform(CraterPCA *m, const CraterMatrixView *X,
                                      CraterMatrix *X_out);
CRATER_API CraterStatus crater_pca_inverse_transform(const CraterPCA *m,
                                          const CraterMatrixView *X_reduced,
                                          CraterMatrix *X_out);
CRATER_API CraterStatus crater_pca_save(const CraterPCA *m, CraterWriter *w);
CRATER_API CraterStatus crater_pca_load(CraterPCA *m, CraterReader *r);

/* =========================================================================
 * TruncatedSVD (Randomized SVD without centering; Dense & Sparse CSR)
 * ========================================================================= */
typedef struct CraterTruncatedSVD {
    size_t n_components_req;
    size_t n_iter; /* power iterations (default 5) */
    uint64_t seed;
    bool fitted;
    size_t n_samples;
    size_t n_features;
    size_t n_components;
    double *components;               /* n_components x n_features */
    double *singular_values;          /* length n_components */
    double *explained_variance;       /* length n_components */
    double *explained_variance_ratio; /* length n_components */
} CraterTruncatedSVD;

CRATER_API void crater_truncated_svd_init(CraterTruncatedSVD *m, size_t n_components,
                               size_t n_iter, uint64_t seed);
CRATER_API void crater_truncated_svd_destroy(CraterTruncatedSVD *m);
CRATER_API CraterStatus crater_truncated_svd_fit(CraterTruncatedSVD *m,
                                      const CraterMatrixView *X);
CRATER_API CraterStatus crater_truncated_svd_fit_csr(CraterTruncatedSVD *m,
                                          const CraterCsrMatrix *X);
CRATER_API CraterStatus crater_truncated_svd_transform(const CraterTruncatedSVD *m,
                                            const CraterMatrixView *X,
                                            CraterMatrix *X_out);
CRATER_API CraterStatus crater_truncated_svd_transform_csr(const CraterTruncatedSVD *m,
                                                const CraterCsrMatrix *X,
                                                CraterMatrix *X_out);
CRATER_API CraterStatus crater_truncated_svd_fit_transform(CraterTruncatedSVD *m,
                                                const CraterMatrixView *X,
                                                CraterMatrix *X_out);
CRATER_API CraterStatus crater_truncated_svd_fit_transform_csr(CraterTruncatedSVD *m,
                                                    const CraterCsrMatrix *X,
                                                    CraterMatrix *X_out);
CRATER_API CraterStatus crater_truncated_svd_inverse_transform(
    const CraterTruncatedSVD *m, const CraterMatrixView *X_reduced,
    CraterMatrix *X_out);
CRATER_API CraterStatus crater_truncated_svd_save(const CraterTruncatedSVD *m,
                                       CraterWriter *w);
CRATER_API CraterStatus crater_truncated_svd_load(CraterTruncatedSVD *m, CraterReader *r);

#ifdef __cplusplus
}
#endif

#endif /* CRATER_DECOMPOSITION_H */
