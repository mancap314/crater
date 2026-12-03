#ifndef CRATER_SPARSE_H
#define CRATER_SPARSE_H

#include "crater/core.h"
#include "crater/linear.h"
#include "crater/preprocess.h"
#include "crater/svm.h"

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* =========================================================================
 * Compressed Sparse Row (CSR) Matrix
 * ========================================================================= */
typedef struct CraterCsrMatrix {
    size_t n_rows;
    size_t n_cols;
    size_t nnz;
    size_t *indptr;    /* length n_rows + 1, monotonic non-decreasing */
    uint32_t *indices; /* length nnz, column indices in [0, n_cols) */
    double *data;      /* length nnz, non-zero values */
} CraterCsrMatrix;

CRATER_API CraterStatus crater_csr_init(CraterCsrMatrix *m, size_t n_rows, size_t n_cols,
                             size_t nnz);
CRATER_API void crater_csr_destroy(CraterCsrMatrix *m);
CRATER_API CraterStatus crater_csr_validate(const CraterCsrMatrix *m);

/* Dense <-> CSR conversion and CSR transpose (returns CSC of X as CSR of X^T) */
CRATER_API CraterStatus crater_csr_from_dense(const CraterMatrixView *X, double tol,
                                   CraterCsrMatrix *out);
CRATER_API CraterStatus crater_csr_to_dense(const CraterCsrMatrix *X, CraterMatrix *out);
CRATER_API CraterStatus crater_csr_transpose(const CraterCsrMatrix *X,
                                  CraterCsrMatrix *out);

/* =========================================================================
 * Sparse-Dense BLAS Primitives
 * ========================================================================= */
/* y = alpha * A * x + beta * y (A: n x p CSR, x: p, y: n) */
CRATER_API CraterStatus crater_csr_dgemv(double alpha, const CraterCsrMatrix *A,
                              const double *x, double beta, double *y);

/* y = alpha * A^T * x + beta * y (A: n x p CSR, x: n, y: p) */
CRATER_API CraterStatus crater_csr_dgemv_t(double alpha, const CraterCsrMatrix *A,
                                const double *x, double beta, double *y);

/* C = A * B (A: n x p CSR, B: p x k dense row-major, C: n x k dense row-major) */
CRATER_API CraterStatus crater_csr_dgemm_dense(const CraterCsrMatrix *A, const double *B,
                                    size_t k, double *C);

/* C = A^T * B (A: n x p CSR, B: n x k dense row-major, C: p x k dense row-major) */
CRATER_API CraterStatus crater_csr_dgemm_t_dense(const CraterCsrMatrix *A, const double *B,
                                      size_t k, double *C);

/* Column statistics (nullable sample_weight) */
CRATER_API CraterStatus crater_csr_col_sums(const CraterCsrMatrix *A,
                                 const double *sample_weight, double *out);
CRATER_API CraterStatus crater_csr_col_norms_sq(const CraterCsrMatrix *A,
                                     const double *sample_weight, double *out);

/* =========================================================================
 * Sparse OneHotEncoder Transform
 * ========================================================================= */
CRATER_API CraterStatus crater_onehot_encoder_transform_csr(
    const CraterOneHotEncoder *enc, const int64_t *X_cat, size_t n_rows,
    size_t n_cols, CraterCsrMatrix *out);

/* =========================================================================
 * Sparse Linear & SVM Estimators (zero densification)
 * ========================================================================= */
CRATER_API CraterStatus crater_ridge_fit_csr(CraterRidge *m, const CraterCsrMatrix *X,
                                  const double *y, const double *sample_weight);
CRATER_API CraterStatus crater_ridge_predict_csr(const CraterRidge *m,
                                      const CraterCsrMatrix *X, double *y_out);

CRATER_API CraterStatus crater_lasso_fit_csr(CraterLasso *m, const CraterCsrMatrix *X,
                                  const double *y, const double *sample_weight);
CRATER_API CraterStatus crater_lasso_predict_csr(const CraterLasso *m,
                                      const CraterCsrMatrix *X, double *y_out);

CRATER_API CraterStatus crater_elasticnet_fit_csr(CraterElasticNet *m,
                                       const CraterCsrMatrix *X,
                                       const double *y,
                                       const double *sample_weight);
CRATER_API CraterStatus crater_elasticnet_predict_csr(const CraterElasticNet *m,
                                           const CraterCsrMatrix *X,
                                           double *y_out);

CRATER_API CraterStatus crater_logistic_fit_csr(CraterLogisticRegression *m,
                                     const CraterCsrMatrix *X,
                                     const int64_t *y,
                                     const double *sample_weight);
CRATER_API CraterStatus crater_logistic_predict_proba_csr(
    const CraterLogisticRegression *m, const CraterCsrMatrix *X,
    double *proba_out);
CRATER_API CraterStatus crater_logistic_predict_csr(const CraterLogisticRegression *m,
                                         const CraterCsrMatrix *X,
                                         int64_t *y_out);

CRATER_API CraterStatus crater_linear_svc_fit_csr(CraterLinearSVC *m,
                                       const CraterCsrMatrix *X,
                                       const int64_t *y,
                                       const double *sample_weight);
CRATER_API CraterStatus crater_linear_svc_decision_function_csr(
    const CraterLinearSVC *m, const CraterCsrMatrix *X, double *scores_out);
CRATER_API CraterStatus crater_linear_svc_predict_csr(const CraterLinearSVC *m,
                                           const CraterCsrMatrix *X,
                                           int64_t *y_out);

CRATER_API CraterStatus crater_linear_svr_fit_csr(CraterLinearSVR *m,
                                       const CraterCsrMatrix *X,
                                       const double *y,
                                       const double *sample_weight);
CRATER_API CraterStatus crater_linear_svr_predict_csr(const CraterLinearSVR *m,
                                           const CraterCsrMatrix *X,
                                           double *y_out);

#ifdef __cplusplus
}
#endif

#endif /* CRATER_SPARSE_H */
