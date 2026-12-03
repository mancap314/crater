#ifndef CRATER_MULTIOUTPUT_H
#define CRATER_MULTIOUTPUT_H

#include "crater/core.h"
#include "crater/pipeline.h"
#include "crater/serialize.h"

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* =========================================================================
 * Multi-Output Linear / Ridge Regression (shared Cholesky / QR solve)
 *   Fits Y (n x m) = X W^T + b with optional L2 regularization alpha >= 0.
 * ========================================================================= */
typedef struct CraterMultiOutputLinear {
    double alpha; /* 0.0 for OLS, > 0.0 for Ridge */
    bool fit_intercept;
    bool fitted;
    size_t n_features;
    size_t n_targets;
    double *coef;      /* n_targets x n_features row-major */
    double *intercept; /* length n_targets */
} CraterMultiOutputLinear;

CRATER_API void crater_multi_linear_init(CraterMultiOutputLinear *m, double alpha,
                              bool fit_intercept);
CRATER_API void crater_multi_linear_destroy(CraterMultiOutputLinear *m);
CRATER_API CraterStatus crater_multi_linear_fit(CraterMultiOutputLinear *m,
                                     const CraterMatrixView *X,
                                     const CraterMatrixView *Y,
                                     const double *sample_weight);
CRATER_API CraterStatus crater_multi_linear_predict(const CraterMultiOutputLinear *m,
                                         const CraterMatrixView *X,
                                         CraterMatrix *Y_out);
CRATER_API CraterStatus crater_multi_linear_save(const CraterMultiOutputLinear *m,
                                      CraterWriter *w);
CRATER_API CraterStatus crater_multi_linear_load(CraterMultiOutputLinear *m,
                                      CraterReader *r);

/* =========================================================================
 * Generic Parallel Multi-Output Regressor Wrapper
 *   Clones a template regressor across m target columns and fits in parallel.
 * ========================================================================= */
typedef struct CraterMultiOutputRegressor {
    CraterEstimatorKind base_kind;
    void *base_template; /* non-owning pointer to initialized template model */
    bool fitted;
    size_t n_features;
    size_t n_targets;
    void **estimators; /* length n_targets, owned heap-allocated estimators */
} CraterMultiOutputRegressor;

CRATER_API void crater_multi_reg_init(CraterMultiOutputRegressor *m,
                           CraterEstimatorKind base_kind, void *base_template);
CRATER_API void crater_multi_reg_destroy(CraterMultiOutputRegressor *m);
CRATER_API CraterStatus crater_multi_reg_fit(CraterMultiOutputRegressor *m,
                                  const CraterMatrixView *X,
                                  const CraterMatrixView *Y,
                                  const double *sample_weight);
CRATER_API CraterStatus crater_multi_reg_predict(const CraterMultiOutputRegressor *m,
                                      const CraterMatrixView *X,
                                      CraterMatrix *Y_out);

#ifdef __cplusplus
}
#endif

#endif /* CRATER_MULTIOUTPUT_H */
