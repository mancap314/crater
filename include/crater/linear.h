#ifndef CRATER_LINEAR_H
#define CRATER_LINEAR_H

#include "crater/core.h"
#include "crater/serialize.h"

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* =========================================================================
 * Ordinary Least Squares Linear Regression
 * ========================================================================= */
typedef struct CraterLinearRegression {
    bool fit_intercept;
    bool fitted;
    size_t n_features;
    double *coef;
    double intercept;
} CraterLinearRegression;

CRATER_API void crater_linear_reg_init(CraterLinearRegression *m, bool fit_intercept);
CRATER_API void crater_linear_reg_destroy(CraterLinearRegression *m);
CRATER_API CraterStatus crater_linear_reg_fit(CraterLinearRegression *m,
                                   const CraterMatrixView *X, const double *y,
                                   const double *sample_weight);
CRATER_API CraterStatus crater_linear_reg_predict(const CraterLinearRegression *m,
                                       const CraterMatrixView *X,
                                       double *y_out);
CRATER_API CraterStatus crater_linear_reg_save(const CraterLinearRegression *m,
                                    CraterWriter *w);
CRATER_API CraterStatus crater_linear_reg_load(CraterLinearRegression *m, CraterReader *r);

/* =========================================================================
 * Ridge Regression (L2): min ||y - Xw - b||_2^2 + alpha * ||w||_2^2
 * ========================================================================= */
typedef struct CraterRidge {
    double alpha;
    bool fit_intercept;
    bool fitted;
    size_t n_features;
    double *coef;
    double intercept;
} CraterRidge;

CRATER_API void crater_ridge_init(CraterRidge *m, double alpha, bool fit_intercept);
CRATER_API void crater_ridge_destroy(CraterRidge *m);
CRATER_API CraterStatus crater_ridge_fit(CraterRidge *m, const CraterMatrixView *X,
                              const double *y, const double *sample_weight);
CRATER_API CraterStatus crater_ridge_predict(const CraterRidge *m,
                                  const CraterMatrixView *X, double *y_out);
CRATER_API CraterStatus crater_ridge_save(const CraterRidge *m, CraterWriter *w);
CRATER_API CraterStatus crater_ridge_load(CraterRidge *m, CraterReader *r);

/* =========================================================================
 * Lasso Regression (L1): min (1/(2n))||y - Xw - b||_2^2 + alpha * ||w||_1
 * ========================================================================= */
typedef struct CraterLasso {
    double alpha;
    bool fit_intercept;
    size_t max_iter;
    double tol;
    bool fitted;
    size_t n_features;
    size_t n_iter;
    double *coef;
    double intercept;
} CraterLasso;

CRATER_API void crater_lasso_init(CraterLasso *m, double alpha, bool fit_intercept,
                       size_t max_iter, double tol);
CRATER_API void crater_lasso_destroy(CraterLasso *m);
CRATER_API CraterStatus crater_lasso_fit(CraterLasso *m, const CraterMatrixView *X,
                              const double *y, const double *sample_weight);
CRATER_API CraterStatus crater_lasso_predict(const CraterLasso *m,
                                  const CraterMatrixView *X, double *y_out);
CRATER_API CraterStatus crater_lasso_save(const CraterLasso *m, CraterWriter *w);
CRATER_API CraterStatus crater_lasso_load(CraterLasso *m, CraterReader *r);

/* =========================================================================
 * ElasticNet Regression (L1 + L2):
 *   min (1/(2n))||y - Xw - b||_2^2
 *       + alpha * l1_ratio * ||w||_1
 *       + 0.5 * alpha * (1 - l1_ratio) * ||w||_2^2
 * ========================================================================= */
typedef struct CraterElasticNet {
    double alpha;
    double l1_ratio;
    bool fit_intercept;
    size_t max_iter;
    double tol;
    bool fitted;
    size_t n_features;
    size_t n_iter;
    double *coef;
    double intercept;
} CraterElasticNet;

CRATER_API void crater_elasticnet_init(CraterElasticNet *m, double alpha, double l1_ratio,
                            bool fit_intercept, size_t max_iter, double tol);
CRATER_API void crater_elasticnet_destroy(CraterElasticNet *m);
CRATER_API CraterStatus crater_elasticnet_fit(CraterElasticNet *m,
                                   const CraterMatrixView *X, const double *y,
                                   const double *sample_weight);
CRATER_API CraterStatus crater_elasticnet_predict(const CraterElasticNet *m,
                                       const CraterMatrixView *X,
                                       double *y_out);
CRATER_API CraterStatus crater_elasticnet_save(const CraterElasticNet *m, CraterWriter *w);
CRATER_API CraterStatus crater_elasticnet_load(CraterElasticNet *m, CraterReader *r);

/* =========================================================================
 * Logistic Regression (Binary & Multinomial Softmax, L2 via L-BFGS)
 *   Binary:      sum log(1 + exp(-y_i (w^T x_i + b))) + 0.5 / C * ||w||_2^2
 *   Multinomial: sum -log softmax(X W^T + b)_{i, y_i} + 0.5 / C * ||W||_F^2
 * ========================================================================= */
typedef struct CraterLogisticRegression {
    double C;
    bool fit_intercept;
    size_t max_iter;
    double tol;
    bool class_weight_balanced;
    bool fitted;
    size_t n_features;
    size_t n_classes;
    size_t n_iter;
    int64_t *classes;
    /* Binary: 1 x n_features; Multiclass: n_classes x n_features */
    double *coef;
    /* Binary: length 1; Multiclass: length n_classes */
    double *intercept;
} CraterLogisticRegression;

CRATER_API void crater_logistic_init(CraterLogisticRegression *m, double C,
                          bool fit_intercept, size_t max_iter, double tol);
CRATER_API void crater_logistic_set_balanced(CraterLogisticRegression *m, bool balanced);
CRATER_API void crater_logistic_destroy(CraterLogisticRegression *m);
CRATER_API CraterStatus crater_logistic_fit(CraterLogisticRegression *m,
                                 const CraterMatrixView *X, const int64_t *y,
                                 const double *sample_weight);
CRATER_API CraterStatus crater_logistic_predict_proba(const CraterLogisticRegression *m,
                                           const CraterMatrixView *X,
                                           double *proba_out);
CRATER_API CraterStatus crater_logistic_predict(const CraterLogisticRegression *m,
                                     const CraterMatrixView *X, int64_t *y_out);
CRATER_API CraterStatus crater_logistic_save(const CraterLogisticRegression *m,
                                  CraterWriter *w);
CRATER_API CraterStatus crater_logistic_load(CraterLogisticRegression *m, CraterReader *r);

#ifdef __cplusplus
}
#endif

#endif /* CRATER_LINEAR_H */
