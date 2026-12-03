#ifndef CRATER_PREPROCESS_H
#define CRATER_PREPROCESS_H

#include "crater/core.h"
#include "crater/serialize.h"

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* =========================================================================
 * StandardScaler: z = (x - mean) / scale
 * ========================================================================= */
typedef struct CraterStandardScaler {
    bool with_mean;
    bool with_std;
    bool fitted;
    size_t n_features;
    double *mean;
    double *scale;
    double *var;
} CraterStandardScaler;

void crater_standard_scaler_init(CraterStandardScaler *s, bool with_mean,
                                 bool with_std);
void crater_standard_scaler_destroy(CraterStandardScaler *s);
CraterStatus crater_standard_scaler_fit(CraterStandardScaler *s,
                                        const CraterMatrixView *X);
CraterStatus crater_standard_scaler_fit_columnar(CraterStandardScaler *s,
                                                 const CraterColumnarView *X);
CraterStatus crater_standard_scaler_transform(const CraterStandardScaler *s,
                                              const CraterMatrixView *X,
                                              CraterMatrix *X_out);
CraterStatus crater_standard_scaler_fit_transform(CraterStandardScaler *s,
                                                  const CraterMatrixView *X,
                                                  CraterMatrix *X_out);
CraterStatus crater_standard_scaler_inverse_transform(
    const CraterStandardScaler *s, const CraterMatrixView *X,
    CraterMatrix *X_out);
CraterStatus crater_standard_scaler_save(const CraterStandardScaler *s,
                                         CraterWriter *w);
CraterStatus crater_standard_scaler_load(CraterStandardScaler *s,
                                         CraterReader *r);

/* =========================================================================
 * MinMaxScaler: maps each feature to [feature_min, feature_max]
 * ========================================================================= */
typedef struct CraterMinMaxScaler {
    double feature_min;
    double feature_max;
    bool fitted;
    size_t n_features;
    double *data_min;
    double *data_max;
    double *scale;
    double *min_offset;
} CraterMinMaxScaler;

void crater_minmax_scaler_init(CraterMinMaxScaler *s, double feature_min,
                               double feature_max);
void crater_minmax_scaler_destroy(CraterMinMaxScaler *s);
CraterStatus crater_minmax_scaler_fit(CraterMinMaxScaler *s,
                                      const CraterMatrixView *X);
CraterStatus crater_minmax_scaler_fit_columnar(CraterMinMaxScaler *s,
                                               const CraterColumnarView *X);
CraterStatus crater_minmax_scaler_transform(const CraterMinMaxScaler *s,
                                            const CraterMatrixView *X,
                                            CraterMatrix *X_out);
CraterStatus crater_minmax_scaler_inverse_transform(const CraterMinMaxScaler *s,
                                                    const CraterMatrixView *X,
                                                    CraterMatrix *X_out);
CraterStatus crater_minmax_scaler_save(const CraterMinMaxScaler *s,
                                       CraterWriter *w);
CraterStatus crater_minmax_scaler_load(CraterMinMaxScaler *s, CraterReader *r);

/* =========================================================================
 * RobustScaler: centers on median and scales by interquartile range (q_hi - q_lo)
 * ========================================================================= */
typedef struct CraterRobustScaler {
    bool with_centering;
    bool with_scaling;
    double q_low;  /* default 25.0 */
    double q_high; /* default 75.0 */
    bool fitted;
    size_t n_features;
    double *center;
    double *scale;
} CraterRobustScaler;

void crater_robust_scaler_init(CraterRobustScaler *s, bool with_centering,
                               bool with_scaling, double q_low, double q_high);
void crater_robust_scaler_destroy(CraterRobustScaler *s);
CraterStatus crater_robust_scaler_fit(CraterRobustScaler *s,
                                      const CraterMatrixView *X);
CraterStatus crater_robust_scaler_transform(const CraterRobustScaler *s,
                                            const CraterMatrixView *X,
                                            CraterMatrix *X_out);
CraterStatus crater_robust_scaler_inverse_transform(const CraterRobustScaler *s,
                                                    const CraterMatrixView *X,
                                                    CraterMatrix *X_out);
CraterStatus crater_robust_scaler_save(const CraterRobustScaler *s,
                                       CraterWriter *w);
CraterStatus crater_robust_scaler_load(CraterRobustScaler *s, CraterReader *r);

/* =========================================================================
 * MaxAbsScaler: scales each feature by its maximum absolute value
 * ========================================================================= */
typedef struct CraterMaxAbsScaler {
    bool fitted;
    size_t n_features;
    double *max_abs;
    double *scale;
} CraterMaxAbsScaler;

void crater_maxabs_scaler_init(CraterMaxAbsScaler *s);
void crater_maxabs_scaler_destroy(CraterMaxAbsScaler *s);
CraterStatus crater_maxabs_scaler_fit(CraterMaxAbsScaler *s,
                                      const CraterMatrixView *X);
CraterStatus crater_maxabs_scaler_transform(const CraterMaxAbsScaler *s,
                                            const CraterMatrixView *X,
                                            CraterMatrix *X_out);
CraterStatus crater_maxabs_scaler_inverse_transform(const CraterMaxAbsScaler *s,
                                                    const CraterMatrixView *X,
                                                    CraterMatrix *X_out);
CraterStatus crater_maxabs_scaler_save(const CraterMaxAbsScaler *s,
                                       CraterWriter *w);
CraterStatus crater_maxabs_scaler_load(CraterMaxAbsScaler *s, CraterReader *r);

/* =========================================================================
 * Normalizer: scales individual samples (rows) to unit norm (L1, L2, Max)
 * ========================================================================= */
typedef enum CraterNormKind {
    CRATER_NORM_L2 = 0,
    CRATER_NORM_L1 = 1,
    CRATER_NORM_MAX = 2
} CraterNormKind;

CraterStatus crater_normalize(const CraterMatrixView *X, CraterNormKind norm,
                              CraterMatrix *X_out);

/* =========================================================================
 * SimpleImputer: replaces NaN values with column statistics or constant
 * ========================================================================= */
typedef enum CraterImputeStrategy {
    CRATER_IMPUTE_MEAN = 0,
    CRATER_IMPUTE_MEDIAN = 1,
    CRATER_IMPUTE_MOST_FREQUENT = 2,
    CRATER_IMPUTE_CONSTANT = 3
} CraterImputeStrategy;

typedef struct CraterSimpleImputer {
    CraterImputeStrategy strategy;
    double fill_value;
    bool fitted;
    size_t n_features;
    double *statistics;
} CraterSimpleImputer;

void crater_simple_imputer_init(CraterSimpleImputer *imp,
                                CraterImputeStrategy strategy,
                                double fill_value);
void crater_simple_imputer_destroy(CraterSimpleImputer *imp);
CraterStatus crater_simple_imputer_fit(CraterSimpleImputer *imp,
                                       const CraterMatrixView *X);
CraterStatus crater_simple_imputer_transform(const CraterSimpleImputer *imp,
                                             const CraterMatrixView *X,
                                             CraterMatrix *X_out);
CraterStatus crater_simple_imputer_save(const CraterSimpleImputer *imp,
                                        CraterWriter *w);
CraterStatus crater_simple_imputer_load(CraterSimpleImputer *imp,
                                        CraterReader *r);

/* =========================================================================
 * LabelEncoder: maps arbitrary sorted int64 labels <-> compact [0, n_classes)
 * ========================================================================= */
typedef struct CraterLabelEncoder {
    bool fitted;
    size_t n_classes;
    int64_t *classes;
} CraterLabelEncoder;

void crater_label_encoder_init(CraterLabelEncoder *enc);
void crater_label_encoder_destroy(CraterLabelEncoder *enc);
CraterStatus crater_label_encoder_fit(CraterLabelEncoder *enc,
                                      const int64_t *y, size_t n);
CraterStatus crater_label_encoder_transform(const CraterLabelEncoder *enc,
                                            const int64_t *y, size_t n,
                                            int64_t *y_out);
CraterStatus crater_label_encoder_inverse_transform(
    const CraterLabelEncoder *enc, const int64_t *y_enc, size_t n,
    int64_t *y_out);
CraterStatus crater_label_encoder_save(const CraterLabelEncoder *enc,
                                       CraterWriter *w);
CraterStatus crater_label_encoder_load(CraterLabelEncoder *enc,
                                       CraterReader *r);

/* =========================================================================
 * OrdinalEncoder: encodes integer categorical columns to [0, n_cats_j)
 * ========================================================================= */
typedef struct CraterOrdinalEncoder {
    bool fitted;
    bool handle_unknown;
    double unknown_value;
    size_t n_features;
    size_t *n_categories;
    int64_t **categories;
} CraterOrdinalEncoder;

void crater_ordinal_encoder_init(CraterOrdinalEncoder *enc, bool handle_unknown,
                                 double unknown_value);
void crater_ordinal_encoder_destroy(CraterOrdinalEncoder *enc);
CraterStatus crater_ordinal_encoder_fit(CraterOrdinalEncoder *enc,
                                        const int64_t *X_cat, size_t n_rows,
                                        size_t n_cols);
CraterStatus crater_ordinal_encoder_transform(const CraterOrdinalEncoder *enc,
                                              const int64_t *X_cat,
                                              size_t n_rows, size_t n_cols,
                                              CraterMatrix *X_out);

/* =========================================================================
 * OneHotEncoder: encodes integer categorical columns to dense binary matrix
 * ========================================================================= */
typedef struct CraterOneHotEncoder {
    bool fitted;
    bool drop_first;
    bool handle_unknown_ignore;
    size_t n_features;
    size_t n_output_features;
    size_t *n_categories;
    int64_t **categories;
} CraterOneHotEncoder;

void crater_onehot_encoder_init(CraterOneHotEncoder *enc, bool drop_first,
                                bool handle_unknown_ignore);
void crater_onehot_encoder_destroy(CraterOneHotEncoder *enc);
CraterStatus crater_onehot_encoder_fit(CraterOneHotEncoder *enc,
                                       const int64_t *X_cat, size_t n_rows,
                                       size_t n_cols);
CraterStatus crater_onehot_encoder_transform(const CraterOneHotEncoder *enc,
                                             const int64_t *X_cat,
                                             size_t n_rows, size_t n_cols,
                                             CraterMatrix *X_out);
CraterStatus crater_onehot_encoder_save(const CraterOneHotEncoder *enc,
                                        CraterWriter *w);
CraterStatus crater_onehot_encoder_load(CraterOneHotEncoder *enc,
                                        CraterReader *r);

/* =========================================================================
 * PolynomialFeatures: generates polynomial & interaction terms up to degree d
 * ========================================================================= */
typedef struct CraterPolynomialFeatures {
    size_t degree;
    bool interaction_only;
    bool include_bias;
} CraterPolynomialFeatures;

size_t crater_poly_n_output_features(size_t n_features, size_t degree,
                                     bool interaction_only, bool include_bias);
CraterStatus crater_poly_transform(const CraterPolynomialFeatures *pf,
                                   const CraterMatrixView *X,
                                   CraterMatrix *X_out);

#ifdef __cplusplus
}
#endif

#endif /* CRATER_PREPROCESS_H */
