#include "crater/gbdt.h"
#include "crater/metrics.h"
#include "crater/tree.h"
#include "test_common.h"

#include <math.h>
#include <string.h>

static void test_cart_clf_and_reg(void) {
    CraterRng rng;
    crater_rng_seed(&rng, 404u);
    const size_t N = 300u, P = 4u;
    CraterMatrix X;
    TEST_ASSERT(crater_matrix_init(&X, N, P) == CRATER_OK);
    int64_t yc[300], predc[300];
    double yr[300], predr[300];
    for (size_t i = 0u; i < N; ++i) {
        for (size_t j = 0u; j < P; ++j) {
            X.data[i * P + j] = crater_rng_normal(&rng);
        }
        double x0 = X.data[i * P + 0u];
        double x1 = X.data[i * P + 1u];
        yc[i] = (x0 * x1 > 0.0) ? 1 : 0; /* XOR quadrant */
        yr[i] = sin(x0) + 0.5 * x1 * x1;
    }
    CraterMatrixView Xv = crater_matrix_as_view(&X);

    CraterTreeParams tp = {.criterion = CRATER_CRITERION_GINI,
                           .max_depth = 6u,
                           .min_samples_split = 2u,
                           .min_samples_leaf = 1u,
                           .max_features = 0u,
                           .seed = 42u};
    CraterDecisionTreeClassifier dt;
    crater_dt_clf_init(&dt, tp);
    TEST_ASSERT(crater_dt_clf_fit(&dt, &Xv, yc, NULL) == CRATER_OK);
    TEST_ASSERT(crater_dt_clf_predict(&dt, &Xv, predc) == CRATER_OK);
    TEST_ASSERT(crater_accuracy_score(yc, predc, N) > 0.96);

    /* Save/load DT */
    CraterWriter w;
    crater_writer_init(&w);
    TEST_ASSERT(crater_dt_clf_save(&dt, &w) == CRATER_OK);
    CraterReader rd;
    crater_reader_init(&rd, w.data, w.len);
    CraterDecisionTreeClassifier dt2;
    crater_dt_clf_init(&dt2, tp);
    TEST_ASSERT(crater_dt_clf_load(&dt2, &rd) == CRATER_OK);
    TEST_ASSERT(crater_dt_clf_predict(&dt2, &Xv, predc) == CRATER_OK);
    TEST_ASSERT(crater_accuracy_score(yc, predc, N) > 0.96);
    crater_writer_destroy(&w);
    crater_dt_clf_destroy(&dt);
    crater_dt_clf_destroy(&dt2);

    /* CART Regressor */
    CraterDecisionTreeRegressor dtr;
    crater_dt_reg_init(&dtr, tp);
    TEST_ASSERT(crater_dt_reg_fit(&dtr, &Xv, yr, NULL) == CRATER_OK);
    TEST_ASSERT(crater_dt_reg_predict(&dtr, &Xv, predr) == CRATER_OK);
    TEST_ASSERT(crater_r2_score(yr, predr, N) > 0.90);
    crater_dt_reg_destroy(&dtr);

    crater_matrix_destroy(&X);
}

static void test_random_forest(void) {
    CraterRng rng;
    crater_rng_seed(&rng, 505u);
    const size_t N = 400u, P = 6u;
    CraterMatrix X;
    TEST_ASSERT(crater_matrix_init(&X, N, P) == CRATER_OK);
    int64_t yc[400], predc[400];
    double yr[400], predr[400];
    for (size_t i = 0u; i < N; ++i) {
        for (size_t j = 0u; j < P; ++j) {
            X.data[i * P + j] = crater_rng_normal(&rng);
        }
        double s = X.data[i * P] + X.data[i * P + 1u] - X.data[i * P + 2u];
        yc[i] = (s < -0.5) ? 0 : (s > 0.5 ? 2 : 1);
        yr[i] = 2.0 * sin(X.data[i * P]) + X.data[i * P + 1u] * X.data[i * P + 2u];
    }
    CraterMatrixView Xv = crater_matrix_as_view(&X);

    CraterRFParams rp = {.n_estimators = 40u,
                         .criterion = CRATER_CRITERION_GINI,
                         .max_depth = 8u,
                         .min_samples_split = 2u,
                         .min_samples_leaf = 1u,
                         .max_features = 0u,
                         .bootstrap = true,
                         .seed = 123u};
    CraterRandomForestClassifier rfc;
    crater_rf_clf_init(&rfc, rp);
    TEST_ASSERT(crater_rf_clf_fit(&rfc, &Xv, yc, NULL) == CRATER_OK);
    TEST_ASSERT(crater_rf_clf_predict(&rfc, &Xv, predc) == CRATER_OK);
    TEST_ASSERT(crater_accuracy_score(yc, predc, N) > 0.95);

    CraterWriter w;
    crater_writer_init(&w);
    TEST_ASSERT(crater_rf_clf_save(&rfc, &w) == CRATER_OK);
    CraterReader rd;
    crater_reader_init(&rd, w.data, w.len);
    CraterRandomForestClassifier rfc2;
    crater_rf_clf_init(&rfc2, rp);
    TEST_ASSERT(crater_rf_clf_load(&rfc2, &rd) == CRATER_OK);
    TEST_ASSERT(crater_rf_clf_predict(&rfc2, &Xv, predc) == CRATER_OK);
    TEST_ASSERT(crater_accuracy_score(yc, predc, N) > 0.95);
    crater_writer_destroy(&w);
    crater_rf_clf_destroy(&rfc);
    crater_rf_clf_destroy(&rfc2);

    rp.max_depth = 0u;
    CraterRandomForestRegressor rfr;
    crater_rf_reg_init(&rfr, rp);
    TEST_ASSERT(crater_rf_reg_fit(&rfr, &Xv, yr, NULL) == CRATER_OK);
    TEST_ASSERT(crater_rf_reg_predict(&rfr, &Xv, predr) == CRATER_OK);
    double rf_r2 = crater_r2_score(yr, predr, N);
    TEST_ASSERT(rf_r2 > 0.90);
    crater_rf_reg_destroy(&rfr);

    crater_matrix_destroy(&X);
}

static void test_hist_gbdt(void) {
    CraterRng rng;
    crater_rng_seed(&rng, 606u);
    const size_t N = 500u, P = 6u;
    CraterMatrix X;
    TEST_ASSERT(crater_matrix_init(&X, N, P) == CRATER_OK);
    int64_t yb[500], ym[500], predc[500];
    double yr[500], predr[500];
    for (size_t i = 0u; i < N; ++i) {
        for (size_t j = 0u; j < P; ++j) {
            X.data[i * P + j] = crater_rng_normal(&rng);
        }
        double x0 = X.data[i * P + 0u];
        double x1 = X.data[i * P + 1u];
        double x2 = X.data[i * P + 2u];
        yb[i] = (x0 * x0 + x1 * x1 > 1.5) ? 1 : 0;
        ym[i] = (x0 + x1 < -0.6) ? 0 : (x0 + x1 > 0.6 ? 2 : 1);
        yr[i] = 3.0 * x0 - 2.0 * x1 * x1 + sin(2.0 * x2);
    }
    CraterMatrixView Xv = crater_matrix_as_view(&X);

    CraterHistGBDTParams gp = crater_hist_gbdt_default_params();
    gp.max_iter = 60u;
    gp.learning_rate = 0.1;
    gp.max_leaf_nodes = 15u;
    gp.min_samples_leaf = 10u;

    /* Binary classifier */
    CraterHistGBDTClassifier gbc;
    crater_hist_gbdt_clf_init(&gbc, gp);
    TEST_ASSERT(crater_hist_gbdt_clf_fit(&gbc, &Xv, yb, NULL) == CRATER_OK);
    TEST_ASSERT(crater_hist_gbdt_clf_predict(&gbc, &Xv, predc) == CRATER_OK);
    TEST_ASSERT(crater_accuracy_score(yb, predc, N) > 0.96);

    /* Save/load */
    CraterWriter w;
    crater_writer_init(&w);
    TEST_ASSERT(crater_hist_gbdt_clf_save(&gbc, &w) == CRATER_OK);
    CraterReader rd;
    crater_reader_init(&rd, w.data, w.len);
    CraterHistGBDTClassifier gbc2;
    crater_hist_gbdt_clf_init(&gbc2, gp);
    TEST_ASSERT(crater_hist_gbdt_clf_load(&gbc2, &rd) == CRATER_OK);
    TEST_ASSERT(crater_hist_gbdt_clf_predict(&gbc2, &Xv, predc) == CRATER_OK);
    TEST_ASSERT(crater_accuracy_score(yb, predc, N) > 0.96);
    crater_writer_destroy(&w);
    crater_hist_gbdt_clf_destroy(&gbc);
    crater_hist_gbdt_clf_destroy(&gbc2);

    /* 3-class classifier */
    crater_hist_gbdt_clf_init(&gbc, gp);
    TEST_ASSERT(crater_hist_gbdt_clf_fit(&gbc, &Xv, ym, NULL) == CRATER_OK);
    TEST_ASSERT(crater_hist_gbdt_clf_predict(&gbc, &Xv, predc) == CRATER_OK);
    TEST_ASSERT(crater_accuracy_score(ym, predc, N) > 0.95);
    crater_hist_gbdt_clf_destroy(&gbc);

    /* Regressor */
    CraterHistGBDTRegressor gbr;
    crater_hist_gbdt_reg_init(&gbr, gp);
    TEST_ASSERT(crater_hist_gbdt_reg_fit(&gbr, &Xv, yr, NULL) == CRATER_OK);
    TEST_ASSERT(crater_hist_gbdt_reg_predict(&gbr, &Xv, predr) == CRATER_OK);
    TEST_ASSERT(crater_r2_score(yr, predr, N) > 0.96);
    crater_hist_gbdt_reg_destroy(&gbr);

    crater_matrix_destroy(&X);
}

int main(void) {
    printf("Running Phase 3 tests...\n");
    RUN_TEST(test_cart_clf_and_reg);
    RUN_TEST(test_random_forest);
    RUN_TEST(test_hist_gbdt);
    TEST_SUMMARY();
}
