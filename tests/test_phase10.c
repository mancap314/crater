#include "crater/crater.h"
#include "test_common.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

static void test_hist_gbdt_nan_routing(void) {
    /* Feature 0 is informative; NaN in feature 0 strongly predicts class 1 */
    const size_t n = 400u, p = 3u;
    CraterMatrix X;
    TEST_ASSERT(crater_matrix_init(&X, n, p) == CRATER_OK);
    int64_t *y = (int64_t *)malloc(n * sizeof(int64_t));
    CraterRng rng;
    crater_rng_seed(&rng, 101u);

    for (size_t i = 0u; i < n; ++i) {
        double u = crater_rng_uniform(&rng);
        X.data[i * p + 1u] = crater_rng_normal(&rng);
        X.data[i * p + 2u] = crater_rng_normal(&rng);
        if (u < 0.25) {
            X.data[i * p + 0u] = (double)NAN;
            y[i] = 1;
        } else {
            double v = crater_rng_normal(&rng);
            X.data[i * p + 0u] = v;
            y[i] = (v > 0.3) ? 1 : 0;
        }
    }

    CraterHistGBDTParams params = crater_hist_gbdt_default_params();
    params.max_iter = 40u;
    params.min_samples_leaf = 5u;
    CraterHistGBDTClassifier clf;
    crater_hist_gbdt_clf_init(&clf, params);
    CraterMatrixView Xv = crater_matrix_as_view(&X);
    TEST_ASSERT(crater_hist_gbdt_clf_fit(&clf, &Xv, y, NULL) == CRATER_OK);

    int64_t *pred = (int64_t *)malloc(n * sizeof(int64_t));
    TEST_ASSERT(crater_hist_gbdt_clf_predict(&clf, &Xv, pred) == CRATER_OK);
    double acc = crater_accuracy_score(y, pred, n);
    TEST_ASSERT(acc > 0.96);

    /* Verify NaN samples specifically get class 1 */
    size_t nan_ok = 0u, nan_tot = 0u;
    for (size_t i = 0u; i < n; ++i) {
        if (isnan(X.data[i * p + 0u])) {
            nan_tot++;
            if (pred[i] == 1) {
                nan_ok++;
            }
        }
    }
    TEST_ASSERT(nan_tot > 50u && (double)nan_ok / (double)nan_tot > 0.95);

    /* Save/load preserves NaN routing and feature_importances */
    CraterWriter w;
    crater_writer_init(&w);
    TEST_ASSERT(crater_hist_gbdt_clf_save(&clf, &w) == CRATER_OK);
    CraterHistGBDTClassifier loaded;
    memset(&loaded, 0, sizeof(loaded));
    CraterReader rd;
    crater_reader_init(&rd, w.data, w.len);
    TEST_ASSERT(crater_hist_gbdt_clf_load(&loaded, &rd) == CRATER_OK);
    int64_t *pred2 = (int64_t *)malloc(n * sizeof(int64_t));
    TEST_ASSERT(crater_hist_gbdt_clf_predict(&loaded, &Xv, pred2) == CRATER_OK);
    for (size_t i = 0u; i < n; ++i) {
        TEST_ASSERT(pred[i] == pred2[i]);
    }
    TEST_ASSERT(loaded.feature_importances[0] > loaded.feature_importances[1]);
    TEST_ASSERT_NEAR(loaded.feature_importances[0] +
                         loaded.feature_importances[1] +
                         loaded.feature_importances[2],
                     1.0, 1e-9);

    crater_writer_destroy(&w);
    crater_hist_gbdt_clf_destroy(&loaded);
    crater_hist_gbdt_clf_destroy(&clf);
    free(pred);
    free(pred2);
    free(y);
    crater_matrix_destroy(&X);
}

static void test_hist_gbdt_categorical_and_early_stopping(void) {
    /* Non-monotonic categorical mapping: categories {0, 3, 5, 7} -> class 1, {1, 2, 4, 6} -> class 0 */
    const size_t n = 600u, p = 3u;
    CraterMatrix X;
    TEST_ASSERT(crater_matrix_init(&X, n, p) == CRATER_OK);
    int64_t *y = (int64_t *)malloc(n * sizeof(int64_t));
    CraterRng rng;
    crater_rng_seed(&rng, 202u);

    for (size_t i = 0u; i < n; ++i) {
        size_t cat = crater_rng_range(&rng, 8u);
        X.data[i * p + 0u] = (double)cat;
        X.data[i * p + 1u] = crater_rng_normal(&rng);
        X.data[i * p + 2u] = crater_rng_normal(&rng);
        y[i] = (cat == 0u || cat == 3u || cat == 5u || cat == 7u) ? 1 : 0;
    }

    uint8_t is_cat[3] = {1u, 0u, 0u};
    CraterHistGBDTParams params = crater_hist_gbdt_default_params();
    params.max_iter = 200u;
    params.max_depth = 2u;
    params.min_samples_leaf = 5u;
    params.l1_regularization = 0.05;
    params.subsample = 0.85;
    params.colsample_bytree = 1.0;
    params.validation_fraction = 0.2;
    params.n_iter_no_change = 6u;
    params.is_categorical = is_cat;

    CraterHistGBDTClassifier clf;
    crater_hist_gbdt_clf_init(&clf, params);
    CraterMatrixView Xv = crater_matrix_as_view(&X);
    TEST_ASSERT(crater_hist_gbdt_clf_fit(&clf, &Xv, y, NULL) == CRATER_OK);
    TEST_ASSERT(clf.best_iteration > 0u && clf.best_iteration < 200u);

    int64_t *pred = (int64_t *)malloc(n * sizeof(int64_t));
    TEST_ASSERT(crater_hist_gbdt_clf_predict(&clf, &Xv, pred) == CRATER_OK);
    double acc = crater_accuracy_score(y, pred, n);
    TEST_ASSERT(acc > 0.99);

    /* Save/load preserves categorical bitsets */
    CraterWriter w;
    crater_writer_init(&w);
    TEST_ASSERT(crater_hist_gbdt_clf_save(&clf, &w) == CRATER_OK);
    CraterHistGBDTClassifier loaded;
    memset(&loaded, 0, sizeof(loaded));
    CraterReader rd;
    crater_reader_init(&rd, w.data, w.len);
    TEST_ASSERT(crater_hist_gbdt_clf_load(&loaded, &rd) == CRATER_OK);
    int64_t *pred2 = (int64_t *)malloc(n * sizeof(int64_t));
    TEST_ASSERT(crater_hist_gbdt_clf_predict(&loaded, &Xv, pred2) == CRATER_OK);
    for (size_t i = 0u; i < n; ++i) {
        TEST_ASSERT(pred[i] == pred2[i]);
    }
    TEST_ASSERT(loaded.feature_importances[0] > 0.8);

    crater_writer_destroy(&w);
    crater_hist_gbdt_clf_destroy(&loaded);
    crater_hist_gbdt_clf_destroy(&clf);
    free(pred);
    free(pred2);
    free(y);
    crater_matrix_destroy(&X);
}

static void test_hist_gbdt_mae_and_quantile(void) {
    const size_t n = 400u, p = 2u;
    CraterMatrix X;
    TEST_ASSERT(crater_matrix_init(&X, n, p) == CRATER_OK);
    double *y = (double *)malloc(n * sizeof(double));
    CraterRng rng;
    crater_rng_seed(&rng, 303u);

    for (size_t i = 0u; i < n; ++i) {
        double x0 = crater_rng_normal(&rng);
        double x1 = crater_rng_normal(&rng);
        X.data[i * p + 0u] = x0;
        X.data[i * p + 1u] = x1;
        y[i] = 3.0 * x0 - 1.5 * x1 + 0.5 * crater_rng_normal(&rng);
    }

    CraterMatrixView Xv = crater_matrix_as_view(&X);
    CraterHistGBDTParams pm = crater_hist_gbdt_default_params();
    pm.max_iter = 60u;
    pm.min_samples_leaf = 10u;
    pm.reg_loss = CRATER_GBDT_LOSS_MAE;
    pm.colsample_bytree = 0.8;

    CraterHistGBDTRegressor r_mae;
    crater_hist_gbdt_reg_init(&r_mae, pm);
    TEST_ASSERT(crater_hist_gbdt_reg_fit(&r_mae, &Xv, y, NULL) == CRATER_OK);
    double *p_mae = (double *)malloc(n * sizeof(double));
    TEST_ASSERT(crater_hist_gbdt_reg_predict(&r_mae, &Xv, p_mae) == CRATER_OK);
    TEST_ASSERT(crater_r2_score(y, p_mae, n) > 0.85);

    /* Quantile 0.1 vs 0.9 */
    CraterHistGBDTParams pq10 = crater_hist_gbdt_default_params();
    pq10.max_iter = 50u;
    pq10.min_samples_leaf = 10u;
    pq10.reg_loss = CRATER_GBDT_LOSS_QUANTILE;
    pq10.quantile_alpha = 0.1;

    CraterHistGBDTParams pq90 = pq10;
    pq90.quantile_alpha = 0.9;

    CraterHistGBDTRegressor rq10, rq90;
    crater_hist_gbdt_reg_init(&rq10, pq10);
    crater_hist_gbdt_reg_init(&rq90, pq90);
    TEST_ASSERT(crater_hist_gbdt_reg_fit(&rq10, &Xv, y, NULL) == CRATER_OK);
    TEST_ASSERT(crater_hist_gbdt_reg_fit(&rq90, &Xv, y, NULL) == CRATER_OK);

    double *p10 = (double *)malloc(n * sizeof(double));
    double *p90 = (double *)malloc(n * sizeof(double));
    TEST_ASSERT(crater_hist_gbdt_reg_predict(&rq10, &Xv, p10) == CRATER_OK);
    TEST_ASSERT(crater_hist_gbdt_reg_predict(&rq90, &Xv, p90) == CRATER_OK);

    size_t ordered = 0u, inside = 0u;
    for (size_t i = 0u; i < n; ++i) {
        if (p10[i] < p90[i]) {
            ordered++;
        }
        if (y[i] >= p10[i] && y[i] <= p90[i]) {
            inside++;
        }
    }
    TEST_ASSERT((double)ordered / (double)n > 0.95);
    double cov = (double)inside / (double)n;
    TEST_ASSERT(cov > 0.65 && cov < 0.96);

    crater_hist_gbdt_reg_destroy(&r_mae);
    crater_hist_gbdt_reg_destroy(&rq10);
    crater_hist_gbdt_reg_destroy(&rq90);
    free(p_mae);
    free(p10);
    free(p90);
    free(y);
    crater_matrix_destroy(&X);
}

static double rf_reg_r2_scorer(const void *model, const CraterMatrixView *X,
                               const void *y, void *user_ctx) {
    (void)user_ctx;
    const CraterRandomForestRegressor *rf =
        (const CraterRandomForestRegressor *)model;
    double *pred = (double *)malloc(X->n_rows * sizeof(double));
    if (!pred) {
        return 0.0;
    }
    crater_rf_reg_predict(rf, X, pred);
    double r2 = crater_r2_score((const double *)y, pred, X->n_rows);
    free(pred);
    return r2;
}

static void test_columnar_ingest_oob_and_importances(void) {
    const size_t n = 350u, p = 4u;
    double *c0 = (double *)malloc(n * sizeof(double));
    double *c1 = (double *)malloc(n * sizeof(double));
    double *c2 = (double *)malloc(n * sizeof(double));
    double *c3 = (double *)malloc(n * sizeof(double));
    double *y_reg = (double *)malloc(n * sizeof(double));
    int64_t *y_clf = (int64_t *)malloc(n * sizeof(int64_t));
    CraterRng rng;
    crater_rng_seed(&rng, 404u);

    for (size_t i = 0u; i < n; ++i) {
        c0[i] = crater_rng_normal(&rng);
        c1[i] = crater_rng_normal(&rng);
        c2[i] = crater_rng_normal(&rng); /* pure noise */
        c3[i] = crater_rng_normal(&rng); /* pure noise */
        y_reg[i] = 4.0 * c0[i] - 1.5 * c1[i] + 0.1 * crater_rng_normal(&rng);
        y_clf[i] = (c0[i] + 0.5 * c1[i] > 0.0) ? 1 : 0;
    }

    const double *cols[4] = {c0, c1, c2, c3};
    CraterColumnarView colv = {.n_rows = n, .n_cols = p, .cols = cols, .validities = NULL};
    CraterMatrix X;
    TEST_ASSERT(crater_matrix_from_columnar(&colv, &X) == CRATER_OK);
    CraterMatrixView Xv = crater_matrix_as_view(&X);

    /* Columnar vs dense StandardScaler & MinMaxScaler */
    CraterStandardScaler sc_col, sc_den;
    crater_standard_scaler_init(&sc_col, true, true);
    crater_standard_scaler_init(&sc_den, true, true);
    TEST_ASSERT(crater_standard_scaler_fit_columnar(&sc_col, &colv) == CRATER_OK);
    TEST_ASSERT(crater_standard_scaler_fit(&sc_den, &Xv) == CRATER_OK);
    for (size_t f = 0u; f < p; ++f) {
        TEST_ASSERT_NEAR(sc_col.mean[f], sc_den.mean[f], 1e-12);
        TEST_ASSERT_NEAR(sc_col.scale[f], sc_den.scale[f], 1e-12);
    }

    CraterMinMaxScaler mm_col, mm_den;
    crater_minmax_scaler_init(&mm_col, 0.0, 1.0);
    crater_minmax_scaler_init(&mm_den, 0.0, 1.0);
    TEST_ASSERT(crater_minmax_scaler_fit_columnar(&mm_col, &colv) == CRATER_OK);
    TEST_ASSERT(crater_minmax_scaler_fit(&mm_den, &Xv) == CRATER_OK);
    for (size_t f = 0u; f < p; ++f) {
        TEST_ASSERT_NEAR(mm_col.scale[f], mm_den.scale[f], 1e-12);
    }

    /* Columnar CART & RF with OOB score + MDI feature importances */
    CraterRFParams rfp = {.n_estimators = 40u,
                          .criterion = CRATER_CRITERION_GINI,
                          .max_depth = 8u,
                          .min_samples_split = 2u,
                          .min_samples_leaf = 2u,
                          .max_features = 0u,
                          .bootstrap = true,
                          .compute_oob_score = true,
                          .seed = 77u};
    CraterRandomForestClassifier rf_col, rf_den;
    crater_rf_clf_init(&rf_col, rfp);
    crater_rf_clf_init(&rf_den, rfp);
    TEST_ASSERT(crater_rf_clf_fit_columnar(&rf_col, &colv, y_clf, NULL) == CRATER_OK);
    TEST_ASSERT(crater_rf_clf_fit(&rf_den, &Xv, y_clf, NULL) == CRATER_OK);
    TEST_ASSERT(rf_col.oob_score > 0.85);
    TEST_ASSERT_NEAR(rf_col.oob_score, rf_den.oob_score, 1e-12);
    TEST_ASSERT(rf_col.feature_importances[0] > rf_col.feature_importances[2]);
    TEST_ASSERT(rf_col.feature_importances[0] > rf_col.feature_importances[3]);

    CraterRandomForestRegressor rfr;
    crater_rf_reg_init(&rfr, rfp);
    TEST_ASSERT(crater_rf_reg_fit_columnar(&rfr, &colv, y_reg, NULL) == CRATER_OK);
    TEST_ASSERT(rfr.oob_score > 0.80);
    TEST_ASSERT(rfr.feature_importances[0] > rfr.feature_importances[1]);
    TEST_ASSERT(rfr.feature_importances[1] > rfr.feature_importances[2]);

    /* Model-agnostic permutation importance */
    double perm_mean[4], perm_std[4];
    TEST_ASSERT(crater_permutation_importance(&rfr, &Xv, y_reg, rf_reg_r2_scorer,
                                              NULL, 5u, 99u, perm_mean,
                                              perm_std) == CRATER_OK);
    TEST_ASSERT(perm_mean[0] > perm_mean[1]);
    TEST_ASSERT(perm_mean[1] > perm_mean[2] + 0.05);
    TEST_ASSERT(perm_mean[1] > perm_mean[3] + 0.05);

    /* HistGBDT columnar fit with validity bitmap (nulls -> NaN bin) */
    size_t n_words = (n + 63u) / 64u;
    uint64_t *bm0 = (uint64_t *)malloc(n_words * sizeof(uint64_t));
    memset(bm0, 0xFF, n_words * sizeof(uint64_t));
    for (size_t i = 0u; i < n; i += 10u) {
        bm0[i >> 6u] &= ~(1ull << (i & 63u)); /* mark every 10th entry NULL */
    }
    const uint64_t *vals[4] = {bm0, NULL, NULL, NULL};
    CraterColumnarView colv_null = {.n_rows = n, .n_cols = p, .cols = cols, .validities = vals};
    CraterHistGBDTRegressor gb_col;
    CraterHistGBDTParams gp = crater_hist_gbdt_default_params();
    gp.max_iter = 40u;
    gp.min_samples_leaf = 5u;
    crater_hist_gbdt_reg_init(&gb_col, gp);
    TEST_ASSERT(crater_hist_gbdt_reg_fit_columnar(&gb_col, &colv_null, y_reg, NULL) ==
                CRATER_OK);
    double *gp_out = (double *)malloc(n * sizeof(double));
    TEST_ASSERT(crater_hist_gbdt_reg_predict(&gb_col, &Xv, gp_out) == CRATER_OK);
    TEST_ASSERT(crater_r2_score(y_reg, gp_out, n) > 0.75);

    free(gp_out);
    free(bm0);
    crater_hist_gbdt_reg_destroy(&gb_col);
    crater_rf_reg_destroy(&rfr);
    crater_rf_clf_destroy(&rf_col);
    crater_rf_clf_destroy(&rf_den);
    crater_standard_scaler_destroy(&sc_col);
    crater_standard_scaler_destroy(&sc_den);
    crater_minmax_scaler_destroy(&mm_col);
    crater_minmax_scaler_destroy(&mm_den);
    crater_matrix_destroy(&X);
    free(c0);
    free(c1);
    free(c2);
    free(c3);
    free(y_reg);
    free(y_clf);
}

static void test_svc_platt_predict_proba(void) {
    /* 3-class linearly/RBF-separable dataset */
    const size_t n = 180u, p = 2u;
    CraterMatrix X;
    TEST_ASSERT(crater_matrix_init(&X, n, p) == CRATER_OK);
    int64_t *y_bin = (int64_t *)malloc(n * sizeof(int64_t));
    int64_t *y_mc = (int64_t *)malloc(n * sizeof(int64_t));
    CraterRng rng;
    crater_rng_seed(&rng, 505u);

    const double cx[3] = {-2.5, 2.5, 0.0};
    const double cy[3] = {-1.5, -1.5, 2.5};
    for (size_t i = 0u; i < n; ++i) {
        size_t cls = i % 3u;
        X.data[i * p + 0u] = cx[cls] + 0.6 * crater_rng_normal(&rng);
        X.data[i * p + 1u] = cy[cls] + 0.6 * crater_rng_normal(&rng);
        y_mc[i] = (int64_t)(cls * 10u);
        y_bin[i] = (cls == 0u) ? 0 : 1;
    }

    CraterMatrixView Xv = crater_matrix_as_view(&X);

    /* Binary Platt SVC */
    CraterSVC svc_bin;
    crater_svc_init(&svc_bin, 1.0, CRATER_KERNEL_RBF, 0.0, 0.0, 3, 1e-3, 10000u);
    crater_svc_set_probability(&svc_bin, true);
    TEST_ASSERT(crater_svc_fit(&svc_bin, &Xv, y_bin, NULL) == CRATER_OK);
    double *pb = (double *)malloc(n * 2u * sizeof(double));
    TEST_ASSERT(crater_svc_predict_proba(&svc_bin, &Xv, pb) == CRATER_OK);
    size_t ok_b = 0u;
    for (size_t i = 0u; i < n; ++i) {
        TEST_ASSERT(pb[i * 2u] >= 0.0 && pb[i * 2u] <= 1.0);
        TEST_ASSERT_NEAR(pb[i * 2u] + pb[i * 2u + 1u], 1.0, 1e-9);
        int64_t pr = (pb[i * 2u + 1u] >= 0.5) ? 1 : 0;
        if (pr == y_bin[i]) {
            ok_b++;
        }
    }
    TEST_ASSERT((double)ok_b / (double)n > 0.95);

    /* Multiclass OvO Platt SVC + Wu-Lin-Weng coupling + save/load */
    CraterSVC svc_mc;
    crater_svc_init(&svc_mc, 2.0, CRATER_KERNEL_RBF, 0.0, 0.0, 3, 1e-3, 10000u);
    crater_svc_set_probability(&svc_mc, true);
    TEST_ASSERT(crater_svc_fit(&svc_mc, &Xv, y_mc, NULL) == CRATER_OK);
    double *pm = (double *)malloc(n * 3u * sizeof(double));
    TEST_ASSERT(crater_svc_predict_proba(&svc_mc, &Xv, pm) == CRATER_OK);
    size_t ok_m = 0u;
    for (size_t i = 0u; i < n; ++i) {
        double s = pm[i * 3u] + pm[i * 3u + 1u] + pm[i * 3u + 2u];
        TEST_ASSERT_NEAR(s, 1.0, 1e-6);
        size_t best = 0u;
        for (size_t c = 1u; c < 3u; ++c) {
            if (pm[i * 3u + c] > pm[i * 3u + best]) {
                best = c;
            }
        }
        if (svc_mc.classes[best] == y_mc[i]) {
            ok_m++;
        }
    }
    TEST_ASSERT((double)ok_m / (double)n > 0.95);

    /* Save/load preserves Platt probabilities */
    CraterWriter w;
    crater_writer_init(&w);
    TEST_ASSERT(crater_svc_save(&svc_mc, &w) == CRATER_OK);
    CraterSVC loaded;
    memset(&loaded, 0, sizeof(loaded));
    CraterReader rd;
    crater_reader_init(&rd, w.data, w.len);
    TEST_ASSERT(crater_svc_load(&loaded, &rd) == CRATER_OK);
    double *pm2 = (double *)malloc(n * 3u * sizeof(double));
    TEST_ASSERT(crater_svc_predict_proba(&loaded, &Xv, pm2) == CRATER_OK);
    for (size_t i = 0u; i < n * 3u; ++i) {
        TEST_ASSERT_NEAR(pm[i], pm2[i], 1e-12);
    }

    crater_writer_destroy(&w);
    crater_svc_destroy(&loaded);
    crater_svc_destroy(&svc_bin);
    crater_svc_destroy(&svc_mc);
    free(pb);
    free(pm);
    free(pm2);
    free(y_bin);
    free(y_mc);
    crater_matrix_destroy(&X);
}

int main(void) {
    printf("Running Phase 10 tests (HistGBDT v2, Columnar Ingest, Inspection, Platt SVC)...\n");
    RUN_TEST(test_hist_gbdt_nan_routing);
    RUN_TEST(test_hist_gbdt_categorical_and_early_stopping);
    RUN_TEST(test_hist_gbdt_mae_and_quantile);
    RUN_TEST(test_columnar_ingest_oob_and_importances);
    RUN_TEST(test_svc_platt_predict_proba);
    TEST_SUMMARY();
}
