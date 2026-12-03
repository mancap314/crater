#ifndef CRATER_PIPELINE_H
#define CRATER_PIPELINE_H

#include "crater/core.h"
#include "crater/decomposition.h"
#include "crater/gbdt.h"
#include "crater/linear.h"
#include "crater/neighbors.h"
#include "crater/preprocess.h"
#include "crater/svm.h"
#include "crater/tree.h"

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef enum CraterStepKind {
    CRATER_STEP_STANDARD_SCALER = 0,
    CRATER_STEP_MINMAX_SCALER = 1,
    CRATER_STEP_ROBUST_SCALER = 2,
    CRATER_STEP_MAXABS_SCALER = 3,
    CRATER_STEP_NORMALIZER = 4,
    CRATER_STEP_SIMPLE_IMPUTER = 5,
    CRATER_STEP_POLY_FEATURES = 6,
    CRATER_STEP_PCA = 7
} CraterStepKind;

typedef struct CraterPipelineStep {
    CraterStepKind kind;
    void *transformer;
    CraterNormKind norm_kind; /* only for CRATER_STEP_NORMALIZER */
} CraterPipelineStep;

typedef struct CraterPipeline {
    CraterPipelineStep *steps;
    size_t n_steps;
    size_t cap_steps;
} CraterPipeline;

void crater_pipeline_init(CraterPipeline *p);
void crater_pipeline_destroy(CraterPipeline *p);
CraterStatus crater_pipeline_add_step(CraterPipeline *p, CraterStepKind kind,
                                      void *transformer);
CraterStatus crater_pipeline_add_normalizer(CraterPipeline *p,
                                            CraterNormKind norm);

/* Fit all transformer steps sequentially and produce transformed matrix X_out. */
CraterStatus crater_pipeline_fit_transform(CraterPipeline *p,
                                           const CraterMatrixView *X,
                                           CraterMatrix *X_out);

/* Apply all fitted transformer steps sequentially to X -> X_out. */
CraterStatus crater_pipeline_transform(const CraterPipeline *p,
                                       const CraterMatrixView *X,
                                       CraterMatrix *X_out);

#ifdef __cplusplus
}
#endif

#endif /* CRATER_PIPELINE_H */
