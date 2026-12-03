#ifndef CRATER_PIPELINE_H
#define CRATER_PIPELINE_H

#include "crater/core.h"
#include "crater/decomposition.h"
#include "crater/gbdt.h"
#include "crater/linear.h"
#include "crater/neighbors.h"
#include "crater/preprocess.h"
#include "crater/serialize.h"
#include "crater/svm.h"
#include "crater/tree.h"

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* =========================================================================
 * ColumnTransformer: apply different transformers to column index subsets
 * and horizontally concatenate outputs.
 * ========================================================================= */
typedef enum CraterColTransformKind {
    CRATER_CT_PASSTHROUGH = 0,
    CRATER_CT_STANDARD_SCALER = 1,
    CRATER_CT_MINMAX_SCALER = 2,
    CRATER_CT_ROBUST_SCALER = 3,
    CRATER_CT_MAXABS_SCALER = 4,
    CRATER_CT_NORMALIZER = 5,
    CRATER_CT_SIMPLE_IMPUTER = 6,
    CRATER_CT_POLY_FEATURES = 7,
    CRATER_CT_PCA = 8,
    CRATER_CT_ONEHOT_ENCODER = 9
} CraterColTransformKind;

typedef struct CraterColTransformEntry {
    CraterColTransformKind kind;
    void *transformer;
    CraterNormKind norm_kind; /* only for CRATER_CT_NORMALIZER */
    size_t *col_indices;
    size_t n_cols;
    bool owns_transformer;
} CraterColTransformEntry;

typedef struct CraterColumnTransformer {
    CraterColTransformEntry *entries;
    size_t n_entries;
    size_t cap_entries;
    bool fitted;
    size_t n_input_features;
    size_t n_output_features;
} CraterColumnTransformer;

CRATER_API void crater_col_transformer_init(CraterColumnTransformer *ct);
CRATER_API void crater_col_transformer_destroy(CraterColumnTransformer *ct);
CRATER_API CraterStatus crater_col_transformer_add(CraterColumnTransformer *ct,
                                        CraterColTransformKind kind,
                                        void *transformer,
                                        const size_t *col_indices,
                                        size_t n_cols);
CRATER_API CraterStatus crater_col_transformer_add_passthrough(CraterColumnTransformer *ct,
                                                    const size_t *col_indices,
                                                    size_t n_cols);
CRATER_API CraterStatus crater_col_transformer_add_normalizer(CraterColumnTransformer *ct,
                                                   CraterNormKind norm,
                                                   const size_t *col_indices,
                                                   size_t n_cols);
CRATER_API CraterStatus crater_col_transformer_fit_transform(CraterColumnTransformer *ct,
                                                  const CraterMatrixView *X,
                                                  CraterMatrix *X_out);
CRATER_API CraterStatus crater_col_transformer_transform(const CraterColumnTransformer *ct,
                                              const CraterMatrixView *X,
                                              CraterMatrix *X_out);
CRATER_API CraterStatus crater_col_transformer_save(const CraterColumnTransformer *ct,
                                         CraterWriter *w);
CRATER_API CraterStatus crater_col_transformer_load(CraterColumnTransformer *ct,
                                         CraterReader *r);

/* =========================================================================
 * Pipeline: sequential transformers + optional final estimator + single-blob save/load
 * ========================================================================= */
typedef enum CraterStepKind {
    CRATER_STEP_STANDARD_SCALER = 0,
    CRATER_STEP_MINMAX_SCALER = 1,
    CRATER_STEP_ROBUST_SCALER = 2,
    CRATER_STEP_MAXABS_SCALER = 3,
    CRATER_STEP_NORMALIZER = 4,
    CRATER_STEP_SIMPLE_IMPUTER = 5,
    CRATER_STEP_POLY_FEATURES = 6,
    CRATER_STEP_PCA = 7,
    CRATER_STEP_COLUMN_TRANSFORMER = 8
} CraterStepKind;

typedef enum CraterEstimatorKind {
    CRATER_EST_NONE = 0,
    CRATER_EST_LINEAR_REG = 1,
    CRATER_EST_RIDGE = 2,
    CRATER_EST_LASSO = 3,
    CRATER_EST_ELASTICNET = 4,
    CRATER_EST_LOGISTIC_REG = 5,
    CRATER_EST_LINEAR_SVC = 6,
    CRATER_EST_LINEAR_SVR = 7,
    CRATER_EST_SVC = 8,
    CRATER_EST_SVR = 9,
    CRATER_EST_DT_CLF = 10,
    CRATER_EST_DT_REG = 11,
    CRATER_EST_RF_CLF = 12,
    CRATER_EST_RF_REG = 13,
    CRATER_EST_HIST_GBDT_CLF = 14,
    CRATER_EST_HIST_GBDT_REG = 15,
    CRATER_EST_KNN_CLF = 16,
    CRATER_EST_KNN_REG = 17
} CraterEstimatorKind;

typedef struct CraterPipelineStep {
    CraterStepKind kind;
    void *transformer;
    CraterNormKind norm_kind; /* only for CRATER_STEP_NORMALIZER */
    bool owns_transformer;
} CraterPipelineStep;

typedef struct CraterPipeline {
    CraterPipelineStep *steps;
    size_t n_steps;
    size_t cap_steps;
    CraterEstimatorKind estimator_kind;
    void *estimator;
    bool owns_estimator;
} CraterPipeline;

CRATER_API void crater_pipeline_init(CraterPipeline *p);
CRATER_API void crater_pipeline_destroy(CraterPipeline *p);
CRATER_API CraterStatus crater_pipeline_add_step(CraterPipeline *p, CraterStepKind kind,
                                      void *transformer);
CRATER_API CraterStatus crater_pipeline_add_normalizer(CraterPipeline *p,
                                            CraterNormKind norm);
CRATER_API CraterStatus crater_pipeline_set_estimator(CraterPipeline *p,
                                           CraterEstimatorKind kind,
                                           void *estimator);

/* Fit all transformer steps sequentially and produce transformed matrix X_out. */
CRATER_API CraterStatus crater_pipeline_fit_transform(CraterPipeline *p,
                                           const CraterMatrixView *X,
                                           CraterMatrix *X_out);

/* Apply all fitted transformer steps sequentially to X -> X_out. */
CRATER_API CraterStatus crater_pipeline_transform(const CraterPipeline *p,
                                       const CraterMatrixView *X,
                                       CraterMatrix *X_out);

/* End-to-end fit & predict when an estimator is attached. */
CRATER_API CraterStatus crater_pipeline_fit_reg(CraterPipeline *p,
                                     const CraterMatrixView *X, const double *y,
                                     const double *sample_weight);
CRATER_API CraterStatus crater_pipeline_fit_clf(CraterPipeline *p,
                                     const CraterMatrixView *X,
                                     const int64_t *y,
                                     const double *sample_weight);
CRATER_API CraterStatus crater_pipeline_predict_reg(const CraterPipeline *p,
                                         const CraterMatrixView *X,
                                         double *y_out);
CRATER_API CraterStatus crater_pipeline_predict_clf(const CraterPipeline *p,
                                         const CraterMatrixView *X,
                                         int64_t *y_out);
CRATER_API CraterStatus crater_pipeline_predict_proba(const CraterPipeline *p,
                                           const CraterMatrixView *X,
                                           double *proba_out);

/* Single-artifact binary serialization for the entire pipeline + estimator. */
CRATER_API CraterStatus crater_pipeline_save(const CraterPipeline *p, CraterWriter *w);
CRATER_API CraterStatus crater_pipeline_load(CraterPipeline *p, CraterReader *r);

#ifdef __cplusplus
}
#endif

#endif /* CRATER_PIPELINE_H */
