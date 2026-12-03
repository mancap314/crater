#ifndef CRATER_SVM_H
#define CRATER_SVM_H

#include "crater/core.h"
#include "crater/serialize.h"

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef enum CraterSvmLoss {
    CRATER_SVM_LOSS_L2 = 0, /* Squared hinge / L2 epsilon-insensitive (default) */
    CRATER_SVM_LOSS_L1 = 1  /* Hinge / L1 epsilon-insensitive */
} CraterSvmLoss;

typedef enum CraterKernelType {
    CRATER_KERNEL_LINEAR = 0,
    CRATER_KERNEL_RBF = 1,
    CRATER_KERNEL_POLY = 2,
    CRATER_KERNEL_SIGMOID = 3
} CraterKernelType;

/* =========================================================================
 * LinearSVC (Dual Coordinate Descent, Binary & OvR Multiclass)
 * ========================================================================= */
typedef struct CraterLinearSVC {
    double C;
    CraterSvmLoss loss;
    bool fit_intercept;
    double tol;
    size_t max_iter;
    uint64_t seed;
    bool class_weight_balanced;
    bool fitted;
    size_t n_features;
    size_t n_classes;
    int64_t *classes;
    /* Binary: 1 x n_features; Multiclass: n_classes x n_features */
    double *coef;
    double *intercept;
} CraterLinearSVC;

CRATER_API void crater_linear_svc_init(CraterLinearSVC *m, double C, CraterSvmLoss loss,
                            bool fit_intercept, double tol, size_t max_iter,
                            uint64_t seed);
CRATER_API void crater_linear_svc_set_balanced(CraterLinearSVC *m, bool balanced);
CRATER_API void crater_linear_svc_destroy(CraterLinearSVC *m);
CRATER_API CraterStatus crater_linear_svc_fit(CraterLinearSVC *m,
                                   const CraterMatrixView *X, const int64_t *y,
                                   const double *sample_weight);
CRATER_API CraterStatus crater_linear_svc_decision_function(const CraterLinearSVC *m,
                                                 const CraterMatrixView *X,
                                                 double *scores_out);
CRATER_API CraterStatus crater_linear_svc_predict(const CraterLinearSVC *m,
                                       const CraterMatrixView *X,
                                       int64_t *y_out);
CRATER_API CraterStatus crater_linear_svc_save(const CraterLinearSVC *m, CraterWriter *w);
CRATER_API CraterStatus crater_linear_svc_load(CraterLinearSVC *m, CraterReader *r);

/* =========================================================================
 * LinearSVR (Dual Coordinate Descent)
 * ========================================================================= */
typedef struct CraterLinearSVR {
    double C;
    double epsilon;
    CraterSvmLoss loss;
    bool fit_intercept;
    double tol;
    size_t max_iter;
    uint64_t seed;
    bool fitted;
    size_t n_features;
    double *coef;
    double intercept;
} CraterLinearSVR;

CRATER_API void crater_linear_svr_init(CraterLinearSVR *m, double C, double epsilon,
                            CraterSvmLoss loss, bool fit_intercept, double tol,
                            size_t max_iter, uint64_t seed);
CRATER_API void crater_linear_svr_destroy(CraterLinearSVR *m);
CRATER_API CraterStatus crater_linear_svr_fit(CraterLinearSVR *m,
                                   const CraterMatrixView *X, const double *y,
                                   const double *sample_weight);
CRATER_API CraterStatus crater_linear_svr_predict(const CraterLinearSVR *m,
                                       const CraterMatrixView *X,
                                       double *y_out);
CRATER_API CraterStatus crater_linear_svr_save(const CraterLinearSVR *m, CraterWriter *w);
CRATER_API CraterStatus crater_linear_svr_load(CraterLinearSVR *m, CraterReader *r);

/* =========================================================================
 * Kernel SVC (SMO + WSS3 + LRU Kernel Cache, Binary & OvO Multiclass)
 *   gamma <= 0.0 => auto-scale: 1.0 / (n_features * Var(X))
 * ========================================================================= */
typedef struct CraterBinarySvmModel {
    size_t n_sv;
    double *sv;        /* n_sv x n_features */
    double *dual_coef; /* length n_sv (y_i * alpha_i) */
    double intercept;
} CraterBinarySvmModel;

typedef struct CraterSVC {
    double C;
    CraterKernelType kernel;
    double gamma; /* <= 0 => 'scale' */
    double coef0;
    int degree;
    double tol;
    size_t max_iter;
    size_t cache_mb;
    bool probability; /* enable Platt scaling (3-fold internal CV) */
    bool class_weight_balanced;
    bool fitted;
    size_t n_features;
    size_t n_classes;
    double gamma_eff;
    int64_t *classes;
    size_t n_models; /* 1 for binary, n_classes*(n_classes-1)/2 for OvO */
    CraterBinarySvmModel *models;
    double *platt_a; /* length n_models when probability == true */
    double *platt_b; /* length n_models when probability == true */
} CraterSVC;

CRATER_API void crater_svc_init(CraterSVC *m, double C, CraterKernelType kernel,
                     double gamma, double coef0, int degree, double tol,
                     size_t max_iter);
CRATER_API void crater_svc_set_probability(CraterSVC *m, bool enable);
CRATER_API void crater_svc_set_balanced(CraterSVC *m, bool balanced);
CRATER_API void crater_svc_destroy(CraterSVC *m);
CRATER_API CraterStatus crater_svc_fit(CraterSVC *m, const CraterMatrixView *X,
                            const int64_t *y, const double *sample_weight);
CRATER_API CraterStatus crater_svc_decision_function(const CraterSVC *m,
                                          const CraterMatrixView *X,
                                          double *scores_out);
CRATER_API CraterStatus crater_svc_predict_proba(const CraterSVC *m,
                                      const CraterMatrixView *X,
                                      double *proba_out);
CRATER_API CraterStatus crater_svc_predict(const CraterSVC *m, const CraterMatrixView *X,
                                int64_t *y_out);
CRATER_API CraterStatus crater_svc_save(const CraterSVC *m, CraterWriter *w);
CRATER_API CraterStatus crater_svc_load(CraterSVC *m, CraterReader *r);

/* =========================================================================
 * Kernel SVR (Epsilon-SVR via SMO + WSS3 + LRU Kernel Cache)
 * ========================================================================= */
typedef struct CraterSVR {
    double C;
    double epsilon;
    CraterKernelType kernel;
    double gamma; /* <= 0 => 'scale' */
    double coef0;
    int degree;
    double tol;
    size_t max_iter;
    size_t cache_mb;
    bool fitted;
    size_t n_features;
    double gamma_eff;
    size_t n_sv;
    double *sv;
    double *dual_coef; /* alpha_i - alpha_i^* */
    double intercept;
} CraterSVR;

CRATER_API void crater_svr_init(CraterSVR *m, double C, double epsilon,
                     CraterKernelType kernel, double gamma, double coef0,
                     int degree, double tol, size_t max_iter);
CRATER_API void crater_svr_destroy(CraterSVR *m);
CRATER_API CraterStatus crater_svr_fit(CraterSVR *m, const CraterMatrixView *X,
                            const double *y, const double *sample_weight);
CRATER_API CraterStatus crater_svr_predict(const CraterSVR *m, const CraterMatrixView *X,
                                double *y_out);
CRATER_API CraterStatus crater_svr_save(const CraterSVR *m, CraterWriter *w);
CRATER_API CraterStatus crater_svr_load(CraterSVR *m, CraterReader *r);

#ifdef __cplusplus
}
#endif

#endif /* CRATER_SVM_H */
