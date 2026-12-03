#ifndef CRATER_NAIVE_BAYES_H
#define CRATER_NAIVE_BAYES_H

#include "crater/core.h"
#include "crater/serialize.h"
#include "crater/sparse.h"

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* =========================================================================
 * Gaussian Naive Bayes
 * ========================================================================= */
typedef struct CraterGaussianNB {
    double var_smoothing; /* default 1e-9 */
    bool fitted;
    size_t n_features;
    size_t n_classes;
    double epsilon;
    int64_t *classes;     /* length n_classes */
    double *class_count;  /* length n_classes */
    double *class_prior;  /* length n_classes */
    double *theta;        /* n_classes x n_features (means) */
    double *var;          /* n_classes x n_features (variances + epsilon) */
} CraterGaussianNB;

CRATER_API void crater_gaussian_nb_init(CraterGaussianNB *m, double var_smoothing);
CRATER_API void crater_gaussian_nb_destroy(CraterGaussianNB *m);
CRATER_API CraterStatus crater_gaussian_nb_fit(CraterGaussianNB *m,
                                    const CraterMatrixView *X,
                                    const int64_t *y,
                                    const double *sample_weight);
CRATER_API CraterStatus crater_gaussian_nb_predict_log_proba(const CraterGaussianNB *m,
                                                  const CraterMatrixView *X,
                                                  double *log_proba_out);
CRATER_API CraterStatus crater_gaussian_nb_predict_proba(const CraterGaussianNB *m,
                                              const CraterMatrixView *X,
                                              double *proba_out);
CRATER_API CraterStatus crater_gaussian_nb_predict(const CraterGaussianNB *m,
                                        const CraterMatrixView *X,
                                        int64_t *y_out);
CRATER_API CraterStatus crater_gaussian_nb_save(const CraterGaussianNB *m,
                                     CraterWriter *w);
CRATER_API CraterStatus crater_gaussian_nb_load(CraterGaussianNB *m, CraterReader *r);

/* =========================================================================
 * Multinomial Naive Bayes (Dense & Sparse CSR)
 * ========================================================================= */
typedef struct CraterMultinomialNB {
    double alpha;   /* additive smoothing (Laplace/Lidstone), default 1.0 */
    bool fit_prior; /* whether to learn class priors, default true */
    bool fitted;
    size_t n_features;
    size_t n_classes;
    int64_t *classes;          /* length n_classes */
    double *class_count;       /* length n_classes */
    double *feature_count;     /* n_classes x n_features */
    double *class_log_prior;   /* length n_classes */
    double *feature_log_prob;  /* n_classes x n_features */
} CraterMultinomialNB;

CRATER_API void crater_multinomial_nb_init(CraterMultinomialNB *m, double alpha,
                                bool fit_prior);
CRATER_API void crater_multinomial_nb_destroy(CraterMultinomialNB *m);
CRATER_API CraterStatus crater_multinomial_nb_fit(CraterMultinomialNB *m,
                                       const CraterMatrixView *X,
                                       const int64_t *y,
                                       const double *sample_weight);
CRATER_API CraterStatus crater_multinomial_nb_fit_csr(CraterMultinomialNB *m,
                                           const CraterCsrMatrix *X,
                                           const int64_t *y,
                                           const double *sample_weight);
CRATER_API CraterStatus crater_multinomial_nb_predict_log_proba(
    const CraterMultinomialNB *m, const CraterMatrixView *X,
    double *log_proba_out);
CRATER_API CraterStatus crater_multinomial_nb_predict_proba(const CraterMultinomialNB *m,
                                                 const CraterMatrixView *X,
                                                 double *proba_out);
CRATER_API CraterStatus crater_multinomial_nb_predict(const CraterMultinomialNB *m,
                                           const CraterMatrixView *X,
                                           int64_t *y_out);
CRATER_API CraterStatus crater_multinomial_nb_predict_log_proba_csr(
    const CraterMultinomialNB *m, const CraterCsrMatrix *X,
    double *log_proba_out);
CRATER_API CraterStatus crater_multinomial_nb_predict_proba_csr(
    const CraterMultinomialNB *m, const CraterCsrMatrix *X, double *proba_out);
CRATER_API CraterStatus crater_multinomial_nb_predict_csr(const CraterMultinomialNB *m,
                                               const CraterCsrMatrix *X,
                                               int64_t *y_out);
CRATER_API CraterStatus crater_multinomial_nb_save(const CraterMultinomialNB *m,
                                        CraterWriter *w);
CRATER_API CraterStatus crater_multinomial_nb_load(CraterMultinomialNB *m,
                                        CraterReader *r);

#ifdef __cplusplus
}
#endif

#endif /* CRATER_NAIVE_BAYES_H */
