#include "crater/pipeline.h"

#include <stdlib.h>
#include <string.h>

void crater_pipeline_init(CraterPipeline *p) {
    memset(p, 0, sizeof(*p));
}

void crater_pipeline_destroy(CraterPipeline *p) {
    if (!p) {
        return;
    }
    free(p->steps);
    memset(p, 0, sizeof(*p));
}

static CraterStatus ensure_step_cap(CraterPipeline *p) {
    if (p->n_steps < p->cap_steps) {
        return CRATER_OK;
    }
    size_t nc = p->cap_steps ? p->cap_steps * 2u : 4u;
    CraterPipelineStep *ns = (CraterPipelineStep *)realloc(
        p->steps, nc * sizeof(CraterPipelineStep));
    if (!ns) {
        return CRATER_ERR_OOM;
    }
    p->steps = ns;
    p->cap_steps = nc;
    return CRATER_OK;
}

CraterStatus crater_pipeline_add_step(CraterPipeline *p, CraterStepKind kind,
                                      void *transformer) {
    if (!p || (kind != CRATER_STEP_NORMALIZER && !transformer)) {
        return CRATER_ERR_INVALID_ARG;
    }
    CraterStatus st = ensure_step_cap(p);
    if (st != CRATER_OK) {
        return st;
    }
    p->steps[p->n_steps].kind = kind;
    p->steps[p->n_steps].transformer = transformer;
    p->steps[p->n_steps].norm_kind = CRATER_NORM_L2;
    p->n_steps++;
    return CRATER_OK;
}

CraterStatus crater_pipeline_add_normalizer(CraterPipeline *p,
                                            CraterNormKind norm) {
    if (!p) {
        return CRATER_ERR_INVALID_ARG;
    }
    CraterStatus st = ensure_step_cap(p);
    if (st != CRATER_OK) {
        return st;
    }
    p->steps[p->n_steps].kind = CRATER_STEP_NORMALIZER;
    p->steps[p->n_steps].transformer = NULL;
    p->steps[p->n_steps].norm_kind = norm;
    p->n_steps++;
    return CRATER_OK;
}

static CraterStatus apply_step(const CraterPipelineStep *step, bool do_fit,
                               const CraterMatrixView *in, CraterMatrix *out) {
    switch (step->kind) {
    case CRATER_STEP_STANDARD_SCALER: {
        CraterStandardScaler *s = (CraterStandardScaler *)step->transformer;
        return do_fit ? crater_standard_scaler_fit_transform(s, in, out)
                      : crater_standard_scaler_transform(s, in, out);
    }
    case CRATER_STEP_MINMAX_SCALER: {
        CraterMinMaxScaler *s = (CraterMinMaxScaler *)step->transformer;
        if (do_fit) {
            CraterStatus st = crater_minmax_scaler_fit(s, in);
            if (st != CRATER_OK) {
                return st;
            }
        }
        return crater_minmax_scaler_transform(s, in, out);
    }
    case CRATER_STEP_ROBUST_SCALER: {
        CraterRobustScaler *s = (CraterRobustScaler *)step->transformer;
        if (do_fit) {
            CraterStatus st = crater_robust_scaler_fit(s, in);
            if (st != CRATER_OK) {
                return st;
            }
        }
        return crater_robust_scaler_transform(s, in, out);
    }
    case CRATER_STEP_MAXABS_SCALER: {
        CraterMaxAbsScaler *s = (CraterMaxAbsScaler *)step->transformer;
        if (do_fit) {
            CraterStatus st = crater_maxabs_scaler_fit(s, in);
            if (st != CRATER_OK) {
                return st;
            }
        }
        return crater_maxabs_scaler_transform(s, in, out);
    }
    case CRATER_STEP_NORMALIZER:
        return crater_normalize(in, step->norm_kind, out);
    case CRATER_STEP_SIMPLE_IMPUTER: {
        CraterSimpleImputer *s = (CraterSimpleImputer *)step->transformer;
        if (do_fit) {
            CraterStatus st = crater_simple_imputer_fit(s, in);
            if (st != CRATER_OK) {
                return st;
            }
        }
        return crater_simple_imputer_transform(s, in, out);
    }
    case CRATER_STEP_POLY_FEATURES: {
        const CraterPolynomialFeatures *pf =
            (const CraterPolynomialFeatures *)step->transformer;
        return crater_poly_transform(pf, in, out);
    }
    case CRATER_STEP_PCA: {
        CraterPCA *pca = (CraterPCA *)step->transformer;
        return do_fit ? crater_pca_fit_transform(pca, in, out)
                      : crater_pca_transform(pca, in, out);
    }
    default:
        return CRATER_ERR_UNSUPPORTED;
    }
}

static CraterStatus run_pipeline(const CraterPipeline *p, bool do_fit,
                                 const CraterMatrixView *X,
                                 CraterMatrix *X_out) {
    if (!p || !X || !X->data || !X_out) {
        return CRATER_ERR_INVALID_ARG;
    }
    if (p->n_steps == 0u) {
        return crater_matrix_clone(X, X_out);
    }
    CraterMatrix cur, next;
    memset(&cur, 0, sizeof(cur));
    memset(&next, 0, sizeof(next));
    CraterMatrixView cur_v = *X;
    bool cur_owned = false;

    for (size_t i = 0u; i < p->n_steps; ++i) {
        CraterStatus st = apply_step(&p->steps[i], do_fit, &cur_v, &next);
        if (cur_owned) {
            crater_matrix_destroy(&cur);
        }
        if (st != CRATER_OK) {
            return st;
        }
        cur = next;
        memset(&next, 0, sizeof(next));
        cur_v = crater_matrix_as_view(&cur);
        cur_owned = true;
    }
    *X_out = cur;
    return CRATER_OK;
}

CraterStatus crater_pipeline_fit_transform(CraterPipeline *p,
                                           const CraterMatrixView *X,
                                           CraterMatrix *X_out) {
    return run_pipeline(p, true, X, X_out);
}

CraterStatus crater_pipeline_transform(const CraterPipeline *p,
                                       const CraterMatrixView *X,
                                       CraterMatrix *X_out) {
    return run_pipeline(p, false, X, X_out);
}
