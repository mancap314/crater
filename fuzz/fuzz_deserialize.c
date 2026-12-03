#include "crater/crater.h"

#include <stdint.h>
#include <stdlib.h>
#include <string.h>

static void put_u32_le(uint8_t *dst, uint32_t v) {
    dst[0] = (uint8_t)(v & 0xFFu);
    dst[1] = (uint8_t)((v >> 8u) & 0xFFu);
    dst[2] = (uint8_t)((v >> 16u) & 0xFFu);
    dst[3] = (uint8_t)((v >> 24u) & 0xFFu);
}

static void fuzz_one_kind(uint32_t kind, const uint8_t *payload,
                          size_t payload_len) {
    /* Wrap payload in a valid CRTR v1 header with matching CRC32 so libFuzzer
     * reaches deep into every model's deserializer body! */
    size_t total = 16u + payload_len;
    uint8_t *buf = (uint8_t *)malloc(total);
    if (!buf) {
        return;
    }
    put_u32_le(buf + 0u, CRATER_SER_MAGIC);
    put_u32_le(buf + 4u, CRATER_SER_VERSION);
    put_u32_le(buf + 8u, kind);
    if (payload_len > 0u) {
        memcpy(buf + 16u, payload, payload_len);
    }
    uint32_t crc = crater_crc32(buf + 16u, payload_len);
    put_u32_le(buf + 12u, crc);

    CraterReader r;
    crater_reader_init(&r, buf, total);

    switch ((CraterModelKind)kind) {
    case CRATER_MODEL_STANDARD_SCALER: {
        CraterStandardScaler m;
        memset(&m, 0, sizeof(m));
        (void)crater_standard_scaler_load(&m, &r);
        crater_standard_scaler_destroy(&m);
        break;
    }
    case CRATER_MODEL_MINMAX_SCALER: {
        CraterMinMaxScaler m;
        memset(&m, 0, sizeof(m));
        (void)crater_minmax_scaler_load(&m, &r);
        crater_minmax_scaler_destroy(&m);
        break;
    }
    case CRATER_MODEL_ROBUST_SCALER: {
        CraterRobustScaler m;
        memset(&m, 0, sizeof(m));
        (void)crater_robust_scaler_load(&m, &r);
        crater_robust_scaler_destroy(&m);
        break;
    }
    case CRATER_MODEL_MAXABS_SCALER: {
        CraterMaxAbsScaler m;
        memset(&m, 0, sizeof(m));
        (void)crater_maxabs_scaler_load(&m, &r);
        crater_maxabs_scaler_destroy(&m);
        break;
    }
    case CRATER_MODEL_SIMPLE_IMPUTER: {
        CraterSimpleImputer m;
        memset(&m, 0, sizeof(m));
        (void)crater_simple_imputer_load(&m, &r);
        crater_simple_imputer_destroy(&m);
        break;
    }
    case CRATER_MODEL_LABEL_ENCODER: {
        CraterLabelEncoder m;
        memset(&m, 0, sizeof(m));
        (void)crater_label_encoder_load(&m, &r);
        crater_label_encoder_destroy(&m);
        break;
    }
    case CRATER_MODEL_ONEHOT_ENCODER: {
        CraterOneHotEncoder m;
        memset(&m, 0, sizeof(m));
        (void)crater_onehot_encoder_load(&m, &r);
        crater_onehot_encoder_destroy(&m);
        break;
    }
    case CRATER_MODEL_LINEAR_REG: {
        CraterLinearRegression m;
        memset(&m, 0, sizeof(m));
        (void)crater_linear_reg_load(&m, &r);
        crater_linear_reg_destroy(&m);
        break;
    }
    case CRATER_MODEL_RIDGE: {
        CraterRidge m;
        memset(&m, 0, sizeof(m));
        (void)crater_ridge_load(&m, &r);
        crater_ridge_destroy(&m);
        break;
    }
    case CRATER_MODEL_LASSO: {
        CraterLasso m;
        memset(&m, 0, sizeof(m));
        (void)crater_lasso_load(&m, &r);
        crater_lasso_destroy(&m);
        break;
    }
    case CRATER_MODEL_ELASTICNET: {
        CraterElasticNet m;
        memset(&m, 0, sizeof(m));
        (void)crater_elasticnet_load(&m, &r);
        crater_elasticnet_destroy(&m);
        break;
    }
    case CRATER_MODEL_LOGISTIC_REG: {
        CraterLogisticRegression m;
        memset(&m, 0, sizeof(m));
        (void)crater_logistic_load(&m, &r);
        crater_logistic_destroy(&m);
        break;
    }
    case CRATER_MODEL_LINEAR_SVC: {
        CraterLinearSVC m;
        memset(&m, 0, sizeof(m));
        (void)crater_linear_svc_load(&m, &r);
        crater_linear_svc_destroy(&m);
        break;
    }
    case CRATER_MODEL_LINEAR_SVR: {
        CraterLinearSVR m;
        memset(&m, 0, sizeof(m));
        (void)crater_linear_svr_load(&m, &r);
        crater_linear_svr_destroy(&m);
        break;
    }
    case CRATER_MODEL_SVC: {
        CraterSVC m;
        memset(&m, 0, sizeof(m));
        (void)crater_svc_load(&m, &r);
        crater_svc_destroy(&m);
        break;
    }
    case CRATER_MODEL_SVR: {
        CraterSVR m;
        memset(&m, 0, sizeof(m));
        (void)crater_svr_load(&m, &r);
        crater_svr_destroy(&m);
        break;
    }
    case CRATER_MODEL_DT_CLF: {
        CraterDecisionTreeClassifier m;
        memset(&m, 0, sizeof(m));
        (void)crater_dt_clf_load(&m, &r);
        crater_dt_clf_destroy(&m);
        break;
    }
    case CRATER_MODEL_DT_REG: {
        CraterDecisionTreeRegressor m;
        memset(&m, 0, sizeof(m));
        (void)crater_dt_reg_load(&m, &r);
        crater_dt_reg_destroy(&m);
        break;
    }
    case CRATER_MODEL_RF_CLF: {
        CraterRandomForestClassifier m;
        memset(&m, 0, sizeof(m));
        (void)crater_rf_clf_load(&m, &r);
        crater_rf_clf_destroy(&m);
        break;
    }
    case CRATER_MODEL_RF_REG: {
        CraterRandomForestRegressor m;
        memset(&m, 0, sizeof(m));
        (void)crater_rf_reg_load(&m, &r);
        crater_rf_reg_destroy(&m);
        break;
    }
    case CRATER_MODEL_HIST_GBDT_CLF: {
        CraterHistGBDTClassifier m;
        memset(&m, 0, sizeof(m));
        (void)crater_hist_gbdt_clf_load(&m, &r);
        crater_hist_gbdt_clf_destroy(&m);
        break;
    }
    case CRATER_MODEL_HIST_GBDT_REG: {
        CraterHistGBDTRegressor m;
        memset(&m, 0, sizeof(m));
        (void)crater_hist_gbdt_reg_load(&m, &r);
        crater_hist_gbdt_reg_destroy(&m);
        break;
    }
    case CRATER_MODEL_KMEANS: {
        CraterKMeans m;
        memset(&m, 0, sizeof(m));
        (void)crater_kmeans_load(&m, &r);
        crater_kmeans_destroy(&m);
        break;
    }
    case CRATER_MODEL_KNN_CLF: {
        CraterKNNClassifier m;
        memset(&m, 0, sizeof(m));
        (void)crater_knn_clf_load(&m, &r);
        crater_knn_clf_destroy(&m);
        break;
    }
    case CRATER_MODEL_KNN_REG: {
        CraterKNNRegressor m;
        memset(&m, 0, sizeof(m));
        (void)crater_knn_reg_load(&m, &r);
        crater_knn_reg_destroy(&m);
        break;
    }
    case CRATER_MODEL_PCA: {
        CraterPCA m;
        memset(&m, 0, sizeof(m));
        (void)crater_pca_load(&m, &r);
        crater_pca_destroy(&m);
        break;
    }
    case CRATER_MODEL_PIPELINE: {
        CraterPipeline m;
        memset(&m, 0, sizeof(m));
        (void)crater_pipeline_load(&m, &r);
        crater_pipeline_destroy(&m);
        break;
    }
    case CRATER_MODEL_COLUMN_TRANSFORMER: {
        CraterColumnTransformer m;
        memset(&m, 0, sizeof(m));
        (void)crater_col_transformer_load(&m, &r);
        crater_col_transformer_destroy(&m);
        break;
    }
    case CRATER_MODEL_GAUSSIAN_NB: {
        CraterGaussianNB m;
        memset(&m, 0, sizeof(m));
        (void)crater_gaussian_nb_load(&m, &r);
        crater_gaussian_nb_destroy(&m);
        break;
    }
    case CRATER_MODEL_MULTINOMIAL_NB: {
        CraterMultinomialNB m;
        memset(&m, 0, sizeof(m));
        (void)crater_multinomial_nb_load(&m, &r);
        crater_multinomial_nb_destroy(&m);
        break;
    }
    case CRATER_MODEL_TRUNCATED_SVD: {
        CraterTruncatedSVD m;
        memset(&m, 0, sizeof(m));
        (void)crater_truncated_svd_load(&m, &r);
        crater_truncated_svd_destroy(&m);
        break;
    }
    case CRATER_MODEL_MULTIOUTPUT_LINEAR: {
        CraterMultiOutputLinear m;
        memset(&m, 0, sizeof(m));
        (void)crater_multi_linear_load(&m, &r);
        crater_multi_linear_destroy(&m);
        break;
    }
    default:
        break;
    }
    free(buf);
}

int LLVMFuzzerTestOneInput(const uint8_t *data, size_t size) {
    if (size < 2u) {
        return 0;
    }
    /* First test raw header validation */
    CraterReader raw;
    crater_reader_init(&raw, data, size);
    CraterModelKind k = CRATER_MODEL_UNKNOWN;
    (void)crater_reader_verify_model(&raw, CRATER_MODEL_UNKNOWN, &k);

    /* Then dispatch into model body with valid header + CRC */
    uint32_t target_kind = 1u + ((uint32_t)data[0] % 34u);
    fuzz_one_kind(target_kind, data + 1u, size - 1u);
    return 0;
}
