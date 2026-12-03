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

CRATER_API void crater_standard_scaler_init(CraterStandardScaler *s, bool with_mean,
                                 bool with_std);
CRATER_API void crater_standard_scaler_destroy(CraterStandardScaler *s);
CRATER_API CraterStatus crater_standard_scaler_fit(CraterStandardScaler *s,
                                        const CraterMatrixView *X);
CRATER_API CraterStatus crater_standard_scaler_fit_columnar(CraterStandardScaler *s,
                                                 const CraterColumnarView *X);
CRATER_API CraterStatus crater_standard_scaler_transform(const CraterStandardScaler *s,
                                              const CraterMatrixView *X,
                                              CraterMatrix *X_out);
CRATER_API CraterStatus crater_standard_scaler_fit_transform(CraterStandardScaler *s,
                                                  const CraterMatrixView *X,
                                                  CraterMatrix *X_out);
CRATER_API CraterStatus crater_standard_scaler_inverse_transform(
    const CraterStandardScaler *s, const CraterMatrixView *X,
    CraterMatrix *X_out);
CRATER_API CraterStatus crater_standard_scaler_save(const CraterStandardScaler *s,
                                         CraterWriter *w);
CRATER_API CraterStatus crater_standard_scaler_load(CraterStandardScaler *s,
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

CRATER_API void crater_minmax_scaler_init(CraterMinMaxScaler *s, double feature_min,
                               double feature_max);
CRATER_API void crater_minmax_scaler_destroy(CraterMinMaxScaler *s);
CRATER_API CraterStatus crater_minmax_scaler_fit(CraterMinMaxScaler *s,
                                      const CraterMatrixView *X);
CRATER_API CraterStatus crater_minmax_scaler_fit_columnar(CraterMinMaxScaler *s,
                                               const CraterColumnarView *X);
CRATER_API CraterStatus crater_minmax_scaler_transform(const CraterMinMaxScaler *s,
                                            const CraterMatrixView *X,
                                            CraterMatrix *X_out);
CRATER_API CraterStatus crater_minmax_scaler_inverse_transform(const CraterMinMaxScaler *s,
                                                    const CraterMatrixView *X,
                                                    CraterMatrix *X_out);
CRATER_API CraterStatus crater_minmax_scaler_save(const CraterMinMaxScaler *s,
                                       CraterWriter *w);
CRATER_API CraterStatus crater_minmax_scaler_load(CraterMinMaxScaler *s, CraterReader *r);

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

CRATER_API void crater_robust_scaler_init(CraterRobustScaler *s, bool with_centering,
                               bool with_scaling, double q_low, double q_high);
CRATER_API void crater_robust_scaler_destroy(CraterRobustScaler *s);
CRATER_API CraterStatus crater_robust_scaler_fit(CraterRobustScaler *s,
                                      const CraterMatrixView *X);
CRATER_API CraterStatus crater_robust_scaler_transform(const CraterRobustScaler *s,
                                            const CraterMatrixView *X,
                                            CraterMatrix *X_out);
CRATER_API CraterStatus crater_robust_scaler_inverse_transform(const CraterRobustScaler *s,
                                                    const CraterMatrixView *X,
                                                    CraterMatrix *X_out);
CRATER_API CraterStatus crater_robust_scaler_save(const CraterRobustScaler *s,
                                       CraterWriter *w);
CRATER_API CraterStatus crater_robust_scaler_load(CraterRobustScaler *s, CraterReader *r);

/* =========================================================================
 * MaxAbsScaler: scales each feature by its maximum absolute value
 * ========================================================================= */
typedef struct CraterMaxAbsScaler {
    bool fitted;
    size_t n_features;
    double *max_abs;
    double *scale;
} CraterMaxAbsScaler;

CRATER_API void crater_maxabs_scaler_init(CraterMaxAbsScaler *s);
CRATER_API void crater_maxabs_scaler_destroy(CraterMaxAbsScaler *s);
CRATER_API CraterStatus crater_maxabs_scaler_fit(CraterMaxAbsScaler *s,
                                      const CraterMatrixView *X);
CRATER_API CraterStatus crater_maxabs_scaler_transform(const CraterMaxAbsScaler *s,
                                            const CraterMatrixView *X,
                                            CraterMatrix *X_out);
CRATER_API CraterStatus crater_maxabs_scaler_inverse_transform(const CraterMaxAbsScaler *s,
                                                    const CraterMatrixView *X,
                                                    CraterMatrix *X_out);
CRATER_API CraterStatus crater_maxabs_scaler_save(const CraterMaxAbsScaler *s,
                                       CraterWriter *w);
CRATER_API CraterStatus crater_maxabs_scaler_load(CraterMaxAbsScaler *s, CraterReader *r);

/* =========================================================================
 * Normalizer: scales individual samples (rows) to unit norm (L1, L2, Max)
 * ========================================================================= */
typedef enum CraterNormKind {
    CRATER_NORM_L2 = 0,
    CRATER_NORM_L1 = 1,
    CRATER_NORM_MAX = 2
} CraterNormKind;

CRATER_API CraterStatus crater_normalize(const CraterMatrixView *X, CraterNormKind norm,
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

CRATER_API void crater_simple_imputer_init(CraterSimpleImputer *imp,
                                CraterImputeStrategy strategy,
                                double fill_value);
CRATER_API void crater_simple_imputer_destroy(CraterSimpleImputer *imp);
CRATER_API CraterStatus crater_simple_imputer_fit(CraterSimpleImputer *imp,
                                       const CraterMatrixView *X);
CRATER_API CraterStatus crater_simple_imputer_transform(const CraterSimpleImputer *imp,
                                             const CraterMatrixView *X,
                                             CraterMatrix *X_out);
CRATER_API CraterStatus crater_simple_imputer_save(const CraterSimpleImputer *imp,
                                        CraterWriter *w);
CRATER_API CraterStatus crater_simple_imputer_load(CraterSimpleImputer *imp,
                                        CraterReader *r);

/* =========================================================================
 * LabelEncoder: maps arbitrary sorted int64 labels <-> compact [0, n_classes)
 * ========================================================================= */
typedef struct CraterLabelEncoder {
    bool fitted;
    size_t n_classes;
    int64_t *classes;
} CraterLabelEncoder;

CRATER_API void crater_label_encoder_init(CraterLabelEncoder *enc);
CRATER_API void crater_label_encoder_destroy(CraterLabelEncoder *enc);
CRATER_API CraterStatus crater_label_encoder_fit(CraterLabelEncoder *enc,
                                      const int64_t *y, size_t n);
CRATER_API CraterStatus crater_label_encoder_transform(const CraterLabelEncoder *enc,
                                            const int64_t *y, size_t n,
                                            int64_t *y_out);
CRATER_API CraterStatus crater_label_encoder_inverse_transform(
    const CraterLabelEncoder *enc, const int64_t *y_enc, size_t n,
    int64_t *y_out);
CRATER_API CraterStatus crater_label_encoder_save(const CraterLabelEncoder *enc,
                                       CraterWriter *w);
CRATER_API CraterStatus crater_label_encoder_load(CraterLabelEncoder *enc,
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

CRATER_API void crater_ordinal_encoder_init(CraterOrdinalEncoder *enc, bool handle_unknown,
                                 double unknown_value);
CRATER_API void crater_ordinal_encoder_destroy(CraterOrdinalEncoder *enc);
CRATER_API CraterStatus crater_ordinal_encoder_fit(CraterOrdinalEncoder *enc,
                                        const int64_t *X_cat, size_t n_rows,
                                        size_t n_cols);
CRATER_API CraterStatus crater_ordinal_encoder_transform(const CraterOrdinalEncoder *enc,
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

CRATER_API void crater_onehot_encoder_init(CraterOneHotEncoder *enc, bool drop_first,
                                bool handle_unknown_ignore);
CRATER_API void crater_onehot_encoder_destroy(CraterOneHotEncoder *enc);
CRATER_API CraterStatus crater_onehot_encoder_fit(CraterOneHotEncoder *enc,
                                       const int64_t *X_cat, size_t n_rows,
                                       size_t n_cols);
CRATER_API CraterStatus crater_onehot_encoder_transform(const CraterOneHotEncoder *enc,
                                             const int64_t *X_cat,
                                             size_t n_rows, size_t n_cols,
                                             CraterMatrix *X_out);
CRATER_API CraterStatus crater_onehot_encoder_save(const CraterOneHotEncoder *enc,
                                        CraterWriter *w);
CRATER_API CraterStatus crater_onehot_encoder_load(CraterOneHotEncoder *enc,
                                        CraterReader *r);

/* =========================================================================
 * PolynomialFeatures: generates polynomial & interaction terms up to degree d
 * ========================================================================= */
typedef struct CraterPolynomialFeatures {
    size_t degree;
    bool interaction_only;
    bool include_bias;
} CraterPolynomialFeatures;

CRATER_API size_t crater_poly_n_output_features(size_t n_features, size_t degree,
                                     bool interaction_only, bool include_bias);
CRATER_API CraterStatus crater_poly_transform(const CraterPolynomialFeatures *pf,
                                   const CraterMatrixView *X,
                                   CraterMatrix *X_out);

#ifdef __cplusplus
}
#endif

#endif /* CRATER_PREPROCESS_H */
