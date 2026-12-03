#include "crater/crater.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifndef CRATER_FIXTURES_DIR
#define CRATER_FIXTURES_DIR "tests/fixtures"
#endif

#define ASSERT_TRUE(cond)                                                      \
    do {                                                                       \
        if (!(cond)) {                                                         \
            fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);    \
            exit(1);                                                           \
        }                                                                      \
    } while (0)

#define ASSERT_NEAR(a, b, tol)                                                 \
    do {                                                                       \
        double _va = (a), _vb = (b);                                           \
        if (!isfinite(_va) || !isfinite(_vb) || fabs(_va - _vb) > (tol)) {     \
            fprintf(stderr, "FAIL %s:%d: %.12g vs %.12g (tol=%.3e)\n",         \
                    __FILE__, __LINE__, _va, _vb, (double)(tol));              \
            exit(1);                                                           \
        }                                                                      \
    } while (0)

static void build_fixture_data(CraterMatrix *X, double *y_reg, int64_t *y_clf,
                               CraterMatrix *X_probe) {
    ASSERT_TRUE(crater_matrix_init(X, 60u, 4u) == CRATER_OK);
    ASSERT_TRUE(crater_matrix_init(X_probe, 5u, 4u) == CRATER_OK);
    CraterRng rng;
    crater_rng_seed(&rng, 20260101u);
    for (size_t i = 0u; i < 60u; ++i) {
        double *row = X->data + i * X->stride;
        for (size_t j = 0u; j < 4u; ++j) {
            row[j] = crater_rng_normal(&rng);
        }
        y_reg[i] = 1.5 * row[0] - 0.8 * row[1] + 0.4 * row[2] + 0.25;
        y_clf[i] = (y_reg[i] > 0.25) ? 1 : 0;
    }
    for (size_t i = 0u; i < 5u; ++i) {
        double *row = X_probe->data + i * X_probe->stride;
        for (size_t j = 0u; j < 4u; ++j) {
            row[j] = crater_rng_normal(&rng);
        }
    }
}

static void fixture_path(char *buf, size_t sz, const char *name) {
    snprintf(buf, sz, "%s/%s", CRATER_FIXTURES_DIR, name);
}

static void save_or_verify_blob(const char *name, const CraterWriter *w,
                                bool generate, uint8_t **loaded_buf,
                                size_t *loaded_len) {
    char path[512];
    fixture_path(path, sizeof(path), name);
    if (generate) {
        ASSERT_TRUE(crater_writer_save_file(w, path) == CRATER_OK);
    }
    ASSERT_TRUE(crater_reader_load_file(path, loaded_buf, loaded_len) ==
                CRATER_OK);
    ASSERT_TRUE(*loaded_len >= 16u);
    /* Verify tampering any payload byte triggers CRC32 failure */
    if (*loaded_len > 16u) {
        (*loaded_buf)[*loaded_len - 1u] ^= 0x01u;
        CraterReader bad;
        crater_reader_init(&bad, *loaded_buf, *loaded_len);
        ASSERT_TRUE(crater_reader_verify_model(&bad, CRATER_MODEL_UNKNOWN,
                                               NULL) == CRATER_ERR_FORMAT);
        (*loaded_buf)[*loaded_len - 1u] ^= 0x01u;
    }
}

int main(int argc, char **argv) {
    bool generate = (argc > 1 && strcmp(argv[1], "--generate") == 0);
    printf("=== Phase 13 (M5): Frozen v1.0 .crtr Format Compatibility %s ===\n",
           generate ? "(GENERATE)" : "(VERIFY)");

    CraterMatrix X, Xp;
    double y_reg[60];
    int64_t y_clf[60];
    build_fixture_data(&X, y_reg, y_clf, &Xp);
    CraterMatrixView Xv = crater_matrix_as_view(&X);
    CraterMatrixView Xpv = crater_matrix_as_view(&Xp);

    /* 1. Ridge */
    {
        CraterRidge m, m2;
        memset(&m2, 0, sizeof(m2));
        crater_ridge_init(&m, 1.0, true);
        ASSERT_TRUE(crater_ridge_fit(&m, &Xv, y_reg, NULL) == CRATER_OK);
        CraterWriter w;
        crater_writer_init(&w);
        ASSERT_TRUE(crater_ridge_save(&m, &w) == CRATER_OK);
        uint8_t *buf = NULL;
        size_t len = 0u;
        save_or_verify_blob("ridge_v1.crtr", &w, generate, &buf, &len);
        CraterReader r;
        crater_reader_init(&r, buf, len);
        ASSERT_TRUE(crater_ridge_load(&m2, &r) == CRATER_OK);
        double p1[5], p2[5];
        ASSERT_TRUE(crater_ridge_predict(&m, &Xpv, p1) == CRATER_OK);
        ASSERT_TRUE(crater_ridge_predict(&m2, &Xpv, p2) == CRATER_OK);
        for (size_t i = 0u; i < 5u; ++i) {
            ASSERT_NEAR(p1[i], p2[i], 1e-12);
        }
        free(buf);
        crater_writer_destroy(&w);
        crater_ridge_destroy(&m);
        crater_ridge_destroy(&m2);
        printf("  [PASS] ridge_v1.crtr\n");
    }

    /* 2. Logistic Regression */
    {
        CraterLogisticRegression m, m2;
        memset(&m2, 0, sizeof(m2));
        crater_logistic_init(&m, 1.0, true, 200u, 1e-6);
        ASSERT_TRUE(crater_logistic_fit(&m, &Xv, y_clf, NULL) == CRATER_OK);
        CraterWriter w;
        crater_writer_init(&w);
        ASSERT_TRUE(crater_logistic_save(&m, &w) == CRATER_OK);
        uint8_t *buf = NULL;
        size_t len = 0u;
        save_or_verify_blob("logistic_v1.crtr", &w, generate, &buf, &len);
        CraterReader r;
        crater_reader_init(&r, buf, len);
        ASSERT_TRUE(crater_logistic_load(&m2, &r) == CRATER_OK);
        double p1[10], p2[10];
        ASSERT_TRUE(crater_logistic_predict_proba(&m, &Xpv, p1) == CRATER_OK);
        ASSERT_TRUE(crater_logistic_predict_proba(&m2, &Xpv, p2) == CRATER_OK);
        for (size_t i = 0u; i < 10u; ++i) {
            ASSERT_NEAR(p1[i], p2[i], 1e-12);
        }
        free(buf);
        crater_writer_destroy(&w);
        crater_logistic_destroy(&m);
        crater_logistic_destroy(&m2);
        printf("  [PASS] logistic_v1.crtr\n");
    }

    /* 3. Kernel SVC with Platt scaling */
    {
        CraterSVC m, m2;
        memset(&m2, 0, sizeof(m2));
        crater_svc_init(&m, 1.0, CRATER_KERNEL_RBF, -1.0, 0.0, 3, 1e-3, 500u);
        crater_svc_set_probability(&m, true);
        ASSERT_TRUE(crater_svc_fit(&m, &Xv, y_clf, NULL) == CRATER_OK);
        CraterWriter w;
        crater_writer_init(&w);
        ASSERT_TRUE(crater_svc_save(&m, &w) == CRATER_OK);
        uint8_t *buf = NULL;
        size_t len = 0u;
        save_or_verify_blob("svc_platt_v1.crtr", &w, generate, &buf, &len);
        CraterReader r;
        crater_reader_init(&r, buf, len);
        ASSERT_TRUE(crater_svc_load(&m2, &r) == CRATER_OK);
        double p1[10], p2[10];
        ASSERT_TRUE(crater_svc_predict_proba(&m, &Xpv, p1) == CRATER_OK);
        ASSERT_TRUE(crater_svc_predict_proba(&m2, &Xpv, p2) == CRATER_OK);
        for (size_t i = 0u; i < 10u; ++i) {
            ASSERT_NEAR(p1[i], p2[i], 1e-12);
        }
        free(buf);
        crater_writer_destroy(&w);
        crater_svc_destroy(&m);
        crater_svc_destroy(&m2);
        printf("  [PASS] svc_platt_v1.crtr\n");
    }

    /* 4. HistGBDT Regressor */
    {
        CraterHistGBDTRegressor m, m2;
        memset(&m2, 0, sizeof(m2));
        CraterHistGBDTParams gp = crater_hist_gbdt_default_params();
        gp.max_iter = 15u;
        gp.max_leaf_nodes = 8u;
        gp.min_samples_leaf = 4u;
        gp.seed = 42u;
        crater_hist_gbdt_reg_init(&m, gp);
        ASSERT_TRUE(crater_hist_gbdt_reg_fit(&m, &Xv, y_reg, NULL) == CRATER_OK);
        CraterWriter w;
        crater_writer_init(&w);
        ASSERT_TRUE(crater_hist_gbdt_reg_save(&m, &w) == CRATER_OK);
        uint8_t *buf = NULL;
        size_t len = 0u;
        save_or_verify_blob("hist_gbdt_reg_v1.crtr", &w, generate, &buf, &len);
        CraterReader r;
        crater_reader_init(&r, buf, len);
        ASSERT_TRUE(crater_hist_gbdt_reg_load(&m2, &r) == CRATER_OK);
        double p1[5], p2[5];
        ASSERT_TRUE(crater_hist_gbdt_reg_predict(&m, &Xpv, p1) == CRATER_OK);
        ASSERT_TRUE(crater_hist_gbdt_reg_predict(&m2, &Xpv, p2) == CRATER_OK);
        for (size_t i = 0u; i < 5u; ++i) {
            ASSERT_NEAR(p1[i], p2[i], 1e-12);
        }
        free(buf);
        crater_writer_destroy(&w);
        crater_hist_gbdt_reg_destroy(&m);
        crater_hist_gbdt_reg_destroy(&m2);
        printf("  [PASS] hist_gbdt_reg_v1.crtr\n");
    }

    /* 5. Full Pipeline (StandardScaler -> LogisticRegression) */
    {
        CraterStandardScaler sc;
        crater_standard_scaler_init(&sc, true, true);
        CraterLogisticRegression lr;
        crater_logistic_init(&lr, 1.0, true, 200u, 1e-6);
        CraterPipeline pipe, pipe2;
        crater_pipeline_init(&pipe);
        crater_pipeline_init(&pipe2);
        ASSERT_TRUE(crater_pipeline_add_step(&pipe, CRATER_STEP_STANDARD_SCALER,
                                             &sc) == CRATER_OK);
        ASSERT_TRUE(crater_pipeline_set_estimator(&pipe, CRATER_EST_LOGISTIC_REG,
                                                  &lr) == CRATER_OK);
        ASSERT_TRUE(crater_pipeline_fit_clf(&pipe, &Xv, y_clf, NULL) ==
                    CRATER_OK);
        CraterWriter w;
        crater_writer_init(&w);
        ASSERT_TRUE(crater_pipeline_save(&pipe, &w) == CRATER_OK);
        uint8_t *buf = NULL;
        size_t len = 0u;
        save_or_verify_blob("pipeline_v1.crtr", &w, generate, &buf, &len);
        CraterReader r;
        crater_reader_init(&r, buf, len);
        ASSERT_TRUE(crater_pipeline_load(&pipe2, &r) == CRATER_OK);
        double p1[10], p2[10];
        ASSERT_TRUE(crater_pipeline_predict_proba(&pipe, &Xpv, p1) == CRATER_OK);
        ASSERT_TRUE(crater_pipeline_predict_proba(&pipe2, &Xpv, p2) ==
                    CRATER_OK);
        for (size_t i = 0u; i < 10u; ++i) {
            ASSERT_NEAR(p1[i], p2[i], 1e-12);
        }
        free(buf);
        crater_writer_destroy(&w);
        crater_pipeline_destroy(&pipe);
        crater_pipeline_destroy(&pipe2);
        crater_standard_scaler_destroy(&sc);
        crater_logistic_destroy(&lr);
        printf("  [PASS] pipeline_v1.crtr\n");
    }

    /* 6. GaussianNB */
    {
        CraterGaussianNB m, m2;
        memset(&m2, 0, sizeof(m2));
        crater_gaussian_nb_init(&m, 1e-9);
        ASSERT_TRUE(crater_gaussian_nb_fit(&m, &Xv, y_clf, NULL) == CRATER_OK);
        CraterWriter w;
        crater_writer_init(&w);
        ASSERT_TRUE(crater_gaussian_nb_save(&m, &w) == CRATER_OK);
        uint8_t *buf = NULL;
        size_t len = 0u;
        save_or_verify_blob("gaussian_nb_v1.crtr", &w, generate, &buf, &len);
        CraterReader r;
        crater_reader_init(&r, buf, len);
        ASSERT_TRUE(crater_gaussian_nb_load(&m2, &r) == CRATER_OK);
        double p1[10], p2[10];
        ASSERT_TRUE(crater_gaussian_nb_predict_proba(&m, &Xpv, p1) == CRATER_OK);
        ASSERT_TRUE(crater_gaussian_nb_predict_proba(&m2, &Xpv, p2) ==
                    CRATER_OK);
        for (size_t i = 0u; i < 10u; ++i) {
            ASSERT_NEAR(p1[i], p2[i], 1e-12);
        }
        free(buf);
        crater_writer_destroy(&w);
        crater_gaussian_nb_destroy(&m);
        crater_gaussian_nb_destroy(&m2);
        printf("  [PASS] gaussian_nb_v1.crtr\n");
    }

    /* 7. TruncatedSVD */
    {
        CraterTruncatedSVD m, m2;
        memset(&m2, 0, sizeof(m2));
        crater_truncated_svd_init(&m, 2u, 5u, 42u);
        ASSERT_TRUE(crater_truncated_svd_fit(&m, &Xv) == CRATER_OK);
        CraterWriter w;
        crater_writer_init(&w);
        ASSERT_TRUE(crater_truncated_svd_save(&m, &w) == CRATER_OK);
        uint8_t *buf = NULL;
        size_t len = 0u;
        save_or_verify_blob("truncated_svd_v1.crtr", &w, generate, &buf, &len);
        CraterReader r;
        crater_reader_init(&r, buf, len);
        ASSERT_TRUE(crater_truncated_svd_load(&m2, &r) == CRATER_OK);
        CraterMatrix Z1, Z2;
        ASSERT_TRUE(crater_truncated_svd_transform(&m, &Xpv, &Z1) == CRATER_OK);
        ASSERT_TRUE(crater_truncated_svd_transform(&m2, &Xpv, &Z2) ==
                    CRATER_OK);
        for (size_t i = 0u; i < 5u; ++i) {
            for (size_t c = 0u; c < 2u; ++c) {
                ASSERT_NEAR(Z1.data[i * Z1.stride + c],
                            Z2.data[i * Z2.stride + c], 1e-12);
            }
        }
        free(buf);
        crater_writer_destroy(&w);
        crater_matrix_destroy(&Z1);
        crater_matrix_destroy(&Z2);
        crater_truncated_svd_destroy(&m);
        crater_truncated_svd_destroy(&m2);
        printf("  [PASS] truncated_svd_v1.crtr\n");
    }

    crater_matrix_destroy(&X);
    crater_matrix_destroy(&Xp);
    printf("All 7 frozen v1.0 .crtr compatibility fixtures PASSED!\n");
    return 0;
}
