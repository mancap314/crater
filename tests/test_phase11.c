#include "crater/crater.h"
#include "test_common.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

static void test_sample_weight_equivalence_regression(void) {
    /* Compare fitting with integer sample_weight[i] vs explicitly duplicating rows */
    const size_t n = 40u, p = 3u;
    const int mults[40] = {1, 2, 3, 1, 2, 4, 1, 1, 3, 2, 1, 2, 1, 3, 2, 1, 2, 1,
                           4, 1, 2, 3, 1, 2, 1, 1, 3, 2, 1, 2, 4, 1, 2, 1, 3, 2,
                           1, 2, 1, 3};
    size_t n_rep = 0u;
    for (size_t i = 0u; i < n; ++i) {
        n_rep += (size_t)mults[i];
    }

    CraterMatrix X, Xrep;
    TEST_ASSERT(crater_matrix_init(&X, n, p) == CRATER_OK);
    TEST_ASSERT(crater_matrix_init(&Xrep, n_rep, p) == CRATER_OK);
    double *y = (double *)malloc(n * sizeof(double));
    double *w = (double *)malloc(n * sizeof(double));
    double *yrep = (double *)malloc(n_rep * sizeof(double));
    CraterRng rng;
    crater_rng_seed(&rng, 1101u);

    size_t rpos = 0u;
    for (size_t i = 0u; i < n; ++i) {
        double x0 = crater_rng_normal(&rng);
        double x1 = crater_rng_normal(&rng);
        double x2 = crater_rng_normal(&rng);
        X.data[i * p + 0u] = x0;
        X.data[i * p + 1u] = x1;
        X.data[i * p + 2u] = x2;
        y[i] = 2.5 * x0 - 1.2 * x1 + 0.4 * x2 + 0.7 + 0.25 * crater_rng_normal(&rng);
        w[i] = (double)mults[i];
        for (int k = 0; k < mults[i]; ++k) {
            memcpy(Xrep.data + rpos * p, X.data + i * p, p * sizeof(double));
            yrep[rpos++] = y[i];
        }
    }
    CraterMatrixView Xv = crater_matrix_as_view(&X);
    CraterMatrixView Xrv = crater_matrix_as_view(&Xrep);

    /* Reject invalid weights */
    double bad_w[40];
    memcpy(bad_w, w, sizeof(bad_w));
    bad_w[3] = -1.0;
    CraterLinearRegression ols_bad;
    crater_linear_reg_init(&ols_bad, true);
    TEST_ASSERT(crater_linear_reg_fit(&ols_bad, &Xv, y, bad_w) ==
                CRATER_ERR_INVALID_ARG);
    crater_linear_reg_destroy(&ols_bad);

    /* OLS */
    CraterLinearRegression ols_w, ols_r;
    crater_linear_reg_init(&ols_w, true);
    crater_linear_reg_init(&ols_r, true);
    TEST_ASSERT(crater_linear_reg_fit(&ols_w, &Xv, y, w) == CRATER_OK);
    TEST_ASSERT(crater_linear_reg_fit(&ols_r, &Xrv, yrep, NULL) == CRATER_OK);
    TEST_ASSERT_NEAR(ols_w.intercept, ols_r.intercept, 1e-10);
    for (size_t j = 0u; j < p; ++j) {
        TEST_ASSERT_NEAR(ols_w.coef[j], ols_r.coef[j], 1e-10);
    }

    /* Ridge */
    CraterRidge rd_w, rd_r;
    crater_ridge_init(&rd_w, 2.0, true);
    crater_ridge_init(&rd_r, 2.0, true);
    TEST_ASSERT(crater_ridge_fit(&rd_w, &Xv, y, w) == CRATER_OK);
    TEST_ASSERT(crater_ridge_fit(&rd_r, &Xrv, yrep, NULL) == CRATER_OK);
    TEST_ASSERT_NEAR(rd_w.intercept, rd_r.intercept, 1e-10);
    for (size_t j = 0u; j < p; ++j) {
        TEST_ASSERT_NEAR(rd_w.coef[j], rd_r.coef[j], 1e-10);
    }

    /* Lasso & ElasticNet */
    CraterLasso la_w, la_r;
    crater_lasso_init(&la_w, 0.1, true, 2000u, 1e-8);
    crater_lasso_init(&la_r, 0.1, true, 2000u, 1e-8);
    TEST_ASSERT(crater_lasso_fit(&la_w, &Xv, y, w) == CRATER_OK);
    TEST_ASSERT(crater_lasso_fit(&la_r, &Xrv, yrep, NULL) == CRATER_OK);
    TEST_ASSERT_NEAR(la_w.intercept, la_r.intercept, 1e-6);
    for (size_t j = 0u; j < p; ++j) {
        TEST_ASSERT_NEAR(la_w.coef[j], la_r.coef[j], 1e-6);
    }

    CraterElasticNet en_w, en_r;
    crater_elasticnet_init(&en_w, 0.1, 0.5, true, 2000u, 1e-8);
    crater_elasticnet_init(&en_r, 0.1, 0.5, true, 2000u, 1e-8);
    TEST_ASSERT(crater_elasticnet_fit(&en_w, &Xv, y, w) == CRATER_OK);
    TEST_ASSERT(crater_elasticnet_fit(&en_r, &Xrv, yrep, NULL) == CRATER_OK);
    TEST_ASSERT_NEAR(en_w.intercept, en_r.intercept, 1e-6);

    /* DecisionTreeRegressor weighted */
    CraterTreeParams tp = {.criterion = CRATER_CRITERION_MSE,
                           .max_depth = 3u,
                           .min_samples_split = 2u,
                           .min_samples_leaf = 1u,
                           .max_features = 0u,
                           .seed = 1u};
    CraterDecisionTreeRegressor dt_w, dt_r;
    crater_dt_reg_init(&dt_w, tp);
    crater_dt_reg_init(&dt_r, tp);
    TEST_ASSERT(crater_dt_reg_fit(&dt_w, &Xv, y, w) == CRATER_OK);
    TEST_ASSERT(crater_dt_reg_fit(&dt_r, &Xrv, yrep, NULL) == CRATER_OK);
    double p_w[40], p_r[40];
    TEST_ASSERT(crater_dt_reg_predict(&dt_w, &Xv, p_w) == CRATER_OK);
    TEST_ASSERT(crater_dt_reg_predict(&dt_r, &Xv, p_r) == CRATER_OK);
    for (size_t i = 0u; i < n; ++i) {
        TEST_ASSERT_NEAR(p_w[i], p_r[i], 1e-9);
    }

    /* Weighted HistGBDTRegressor, LinearSVR, SVR, KMeans */
    CraterHistGBDTParams gp = crater_hist_gbdt_default_params();
    gp.max_iter = 25u;
    gp.min_samples_leaf = 3u;
    CraterHistGBDTRegressor gbr;
    crater_hist_gbdt_reg_init(&gbr, gp);
    TEST_ASSERT(crater_hist_gbdt_reg_fit(&gbr, &Xv, y, w) == CRATER_OK);
    TEST_ASSERT(crater_hist_gbdt_reg_predict(&gbr, &Xv, p_w) == CRATER_OK);
    TEST_ASSERT(crater_r2_score_weighted(y, p_w, w, n) > 0.85);
    TEST_ASSERT(crater_mse_weighted(y, p_w, w, n) < 1.5);

    CraterLinearSVR lsvr;
    crater_linear_svr_init(&lsvr, 1.0, 0.1, CRATER_SVM_LOSS_L2, true, 1e-4,
                           2000u, 7u);
    TEST_ASSERT(crater_linear_svr_fit(&lsvr, &Xv, y, w) == CRATER_OK);
    TEST_ASSERT(crater_linear_svr_predict(&lsvr, &Xv, p_w) == CRATER_OK);
    TEST_ASSERT(crater_r2_score_weighted(y, p_w, w, n) > 0.85);

    CraterSVR svr;
    crater_svr_init(&svr, 5.0, 0.1, CRATER_KERNEL_RBF, 0.0, 0.0, 3, 1e-3, 10000u);
    TEST_ASSERT(crater_svr_fit(&svr, &Xv, y, w) == CRATER_OK);
    TEST_ASSERT(crater_svr_predict(&svr, &Xv, p_w) == CRATER_OK);
    TEST_ASSERT(crater_r2_score_weighted(y, p_w, w, n) > 0.85);

    /* Weighted KMeans: heavy point pulls centroid close to it */
    double km_data[6] = {0.0, 0.0, 10.0, 0.0, 100.0, 0.0};
    double km_w[3] = {100.0, 1.0, 1.0};
    CraterMatrixView kmv = crater_matrix_view_make(km_data, 3u, 2u, 2u);
    CraterKMeans km;
    crater_kmeans_init(&km, 2u, 5u, 100u, 1e-6, 42u);
    int64_t klbl[3];
    TEST_ASSERT(crater_kmeans_fit(&km, &kmv, km_w, klbl) == CRATER_OK);
    TEST_ASSERT(klbl[0] == klbl[1] && klbl[0] != klbl[2]);
    double c0x = km.centers[klbl[0] * 2];
    /* Weighted mean of 0 (w=100) and 10 (w=1) is 10/101 = 0.099 */
    TEST_ASSERT_NEAR(c0x, 10.0 / 101.0, 1e-6);

    crater_kmeans_destroy(&km);
    crater_svr_destroy(&svr);
    crater_linear_svr_destroy(&lsvr);
    crater_hist_gbdt_reg_destroy(&gbr);
    crater_dt_reg_destroy(&dt_w);
    crater_dt_reg_destroy(&dt_r);
    crater_elasticnet_destroy(&en_w);
    crater_elasticnet_destroy(&en_r);
    crater_lasso_destroy(&la_w);
    crater_lasso_destroy(&la_r);
    crater_ridge_destroy(&rd_w);
    crater_ridge_destroy(&rd_r);
    crater_linear_reg_destroy(&ols_w);
    crater_linear_reg_destroy(&ols_r);
    free(y);
    free(w);
    free(yrep);
    crater_matrix_destroy(&X);
    crater_matrix_destroy(&Xrep);
}

static void test_balanced_class_weight_imbalanced(void) {
    /* 92% class 0, 8% class 1 with slight overlap */
    const size_t n = 300u, p = 2u;
    CraterMatrix X;
    TEST_ASSERT(crater_matrix_init(&X, n, p) == CRATER_OK);
    int64_t *y = (int64_t *)malloc(n * sizeof(int64_t));
    CraterRng rng;
    crater_rng_seed(&rng, 1102u);

    for (size_t i = 0u; i < n; ++i) {
        if (i < 276u) {
            y[i] = 0;
            X.data[i * p + 0u] = -0.8 + crater_rng_normal(&rng);
            X.data[i * p + 1u] = crater_rng_normal(&rng);
        } else {
            y[i] = 1;
            X.data[i * p + 0u] = 1.4 + crater_rng_normal(&rng);
            X.data[i * p + 1u] = crater_rng_normal(&rng);
        }
    }
    CraterMatrixView Xv = crater_matrix_as_view(&X);
    int64_t *pred_u = (int64_t *)malloc(n * sizeof(int64_t));
    int64_t *pred_b = (int64_t *)malloc(n * sizeof(int64_t));

    /* LogisticRegression unweighted vs balanced */
    CraterLogisticRegression lr_u, lr_b;
    crater_logistic_init(&lr_u, 1.0, true, 200u, 1e-5);
    crater_logistic_init(&lr_b, 1.0, true, 200u, 1e-5);
    crater_logistic_set_balanced(&lr_b, true);
    TEST_ASSERT(crater_logistic_fit(&lr_u, &Xv, y, NULL) == CRATER_OK);
    TEST_ASSERT(crater_logistic_fit(&lr_b, &Xv, y, NULL) == CRATER_OK);
    TEST_ASSERT(crater_logistic_predict(&lr_u, &Xv, pred_u) == CRATER_OK);
    TEST_ASSERT(crater_logistic_predict(&lr_b, &Xv, pred_b) == CRATER_OK);
    double rec_u = crater_recall_score(y, pred_u, n, CRATER_AVG_BINARY, 1);
    double rec_b = crater_recall_score(y, pred_b, n, CRATER_AVG_BINARY, 1);
    TEST_ASSERT(rec_b > rec_u + 0.15);
    TEST_ASSERT(rec_b > 0.75);

    /* Balanced LinearSVC, SVC, RF, HistGBDT */
    CraterLinearSVC lsvc;
    crater_linear_svc_init(&lsvc, 1.0, CRATER_SVM_LOSS_L2, true, 1e-4, 2000u, 5u);
    crater_linear_svc_set_balanced(&lsvc, true);
    TEST_ASSERT(crater_linear_svc_fit(&lsvc, &Xv, y, NULL) == CRATER_OK);
    TEST_ASSERT(crater_linear_svc_predict(&lsvc, &Xv, pred_b) == CRATER_OK);
    TEST_ASSERT(crater_recall_score(y, pred_b, n, CRATER_AVG_BINARY, 1) > 0.75);

    CraterSVC svc;
    crater_svc_init(&svc, 1.0, CRATER_KERNEL_RBF, 0.0, 0.0, 3, 1e-3, 10000u);
    crater_svc_set_balanced(&svc, true);
    TEST_ASSERT(crater_svc_fit(&svc, &Xv, y, NULL) == CRATER_OK);
    TEST_ASSERT(crater_svc_predict(&svc, &Xv, pred_b) == CRATER_OK);
    TEST_ASSERT(crater_recall_score(y, pred_b, n, CRATER_AVG_BINARY, 1) > 0.75);

    CraterHistGBDTParams gp = crater_hist_gbdt_default_params();
    gp.max_iter = 30u;
    gp.min_samples_leaf = 5u;
    gp.class_weight_balanced = true;
    CraterHistGBDTClassifier gbc;
    crater_hist_gbdt_clf_init(&gbc, gp);
    TEST_ASSERT(crater_hist_gbdt_clf_fit(&gbc, &Xv, y, NULL) == CRATER_OK);
    TEST_ASSERT(crater_hist_gbdt_clf_predict(&gbc, &Xv, pred_b) == CRATER_OK);
    TEST_ASSERT(crater_recall_score(y, pred_b, n, CRATER_AVG_BINARY, 1) > 0.85);

    /* Weighted accuracy check */
    double sw[300];
    for (size_t i = 0u; i < n; ++i) {
        sw[i] = (y[i] == 1) ? 10.0 : 1.0;
    }
    double wacc = crater_accuracy_score_weighted(y, pred_b, sw, n);
    TEST_ASSERT(wacc > 0.80);

    crater_hist_gbdt_clf_destroy(&gbc);
    crater_svc_destroy(&svc);
    crater_linear_svc_destroy(&lsvc);
    crater_logistic_destroy(&lr_u);
    crater_logistic_destroy(&lr_b);
    free(pred_u);
    free(pred_b);
    free(y);
    crater_matrix_destroy(&X);
}

static void test_column_transformer_and_serializable_pipeline(void) {
    /* Cols 0,1 = numeric (StandardScaler), Col 2 = categorical {0,1,2} (OneHot), Col 3 = passthrough */
    const size_t n = 200u, p = 4u;
    CraterMatrix X;
    TEST_ASSERT(crater_matrix_init(&X, n, p) == CRATER_OK);
    int64_t *y = (int64_t *)malloc(n * sizeof(int64_t));
    CraterRng rng;
    crater_rng_seed(&rng, 1103u);

    for (size_t i = 0u; i < n; ++i) {
        double x0 = 50.0 + 10.0 * crater_rng_normal(&rng);
        double x1 = -20.0 + 5.0 * crater_rng_normal(&rng);
        int cat = (int)(i % 3u);
        double x3 = crater_rng_normal(&rng);
        X.data[i * p + 0u] = x0;
        X.data[i * p + 1u] = x1;
        X.data[i * p + 2u] = (double)cat;
        X.data[i * p + 3u] = x3;
        double score =
            0.15 * (x0 - 50.0) - 0.2 * (x1 + 20.0) + (cat == 2 ? 2.5 : -1.0) +
            0.5 * x3;
        y[i] = (score > 0.0) ? 1 : 0;
    }
    CraterMatrixView Xv = crater_matrix_as_view(&X);

    CraterColumnTransformer ct;
    crater_col_transformer_init(&ct);
    CraterStandardScaler num_sc;
    crater_standard_scaler_init(&num_sc, true, true);
    CraterOneHotEncoder cat_ohe;
    crater_onehot_encoder_init(&cat_ohe, false, true);
    const size_t num_cols[2] = {0u, 1u};
    const size_t cat_cols[1] = {2u};
    const size_t pass_cols[1] = {3u};
    TEST_ASSERT(crater_col_transformer_add(&ct, CRATER_CT_STANDARD_SCALER,
                                           &num_sc, num_cols, 2u) == CRATER_OK);
    TEST_ASSERT(crater_col_transformer_add(&ct, CRATER_CT_ONEHOT_ENCODER,
                                           &cat_ohe, cat_cols, 1u) == CRATER_OK);
    TEST_ASSERT(crater_col_transformer_add_passthrough(&ct, pass_cols, 1u) ==
                CRATER_OK);

    CraterLogisticRegression lr;
    crater_logistic_init(&lr, 2.0, true, 200u, 1e-5);

    CraterPipeline pipe;
    crater_pipeline_init(&pipe);
    TEST_ASSERT(crater_pipeline_add_step(&pipe, CRATER_STEP_COLUMN_TRANSFORMER,
                                         &ct) == CRATER_OK);
    TEST_ASSERT(crater_pipeline_set_estimator(&pipe, CRATER_EST_LOGISTIC_REG,
                                              &lr) == CRATER_OK);
    TEST_ASSERT(crater_pipeline_fit_clf(&pipe, &Xv, y, NULL) == CRATER_OK);
    TEST_ASSERT(ct.n_output_features == 6u); /* 2 scaled + 3 one-hot + 1 pass */

    int64_t *pred1 = (int64_t *)malloc(n * sizeof(int64_t));
    double *prob1 = (double *)malloc(n * 2u * sizeof(double));
    TEST_ASSERT(crater_pipeline_predict_clf(&pipe, &Xv, pred1) == CRATER_OK);
    TEST_ASSERT(crater_pipeline_predict_proba(&pipe, &Xv, prob1) == CRATER_OK);
    TEST_ASSERT(crater_accuracy_score(y, pred1, n) > 0.94);

    /* Single-artifact save, destroy ALL original objects, reload & verify exact predictions! */
    CraterWriter w;
    crater_writer_init(&w);
    TEST_ASSERT(crater_pipeline_save(&pipe, &w) == CRATER_OK);

    crater_pipeline_destroy(&pipe);
    crater_col_transformer_destroy(&ct);
    crater_standard_scaler_destroy(&num_sc);
    crater_onehot_encoder_destroy(&cat_ohe);
    crater_logistic_destroy(&lr);

    CraterPipeline loaded;
    crater_pipeline_init(&loaded);
    CraterReader rd;
    crater_reader_init(&rd, w.data, w.len);
    TEST_ASSERT(crater_pipeline_load(&loaded, &rd) == CRATER_OK);

    int64_t *pred2 = (int64_t *)malloc(n * sizeof(int64_t));
    double *prob2 = (double *)malloc(n * 2u * sizeof(double));
    TEST_ASSERT(crater_pipeline_predict_clf(&loaded, &Xv, pred2) == CRATER_OK);
    TEST_ASSERT(crater_pipeline_predict_proba(&loaded, &Xv, prob2) == CRATER_OK);
    for (size_t i = 0u; i < n; ++i) {
        TEST_ASSERT(pred1[i] == pred2[i]);
        TEST_ASSERT_NEAR(prob1[i * 2u], prob2[i * 2u], 1e-12);
        TEST_ASSERT_NEAR(prob1[i * 2u + 1u], prob2[i * 2u + 1u], 1e-12);
    }

    crater_writer_destroy(&w);
    crater_pipeline_destroy(&loaded);
    free(pred1);
    free(pred2);
    free(prob1);
    free(prob2);
    free(y);
    crater_matrix_destroy(&X);
}

typedef struct RidgeParam {
    double alpha;
} RidgeParam;

static CraterStatus eval_ridge_cv(const void *param_ptr,
                                  const CraterMatrixView *X_tr,
                                  const void *y_tr,
                                  const CraterMatrixView *X_va,
                                  const void *y_va, void *user_ctx,
                                  double *score_out) {
    (void)user_ctx;
    const RidgeParam *rp = (const RidgeParam *)param_ptr;
    CraterRidge m;
    crater_ridge_init(&m, rp->alpha, true);
    CraterStatus st = crater_ridge_fit(&m, X_tr, (const double *)y_tr, NULL);
    if (st != CRATER_OK) {
        return st;
    }
    double *pred = (double *)malloc(X_va->n_rows * sizeof(double));
    if (!pred) {
        crater_ridge_destroy(&m);
        return CRATER_ERR_OOM;
    }
    st = crater_ridge_predict(&m, X_va, pred);
    if (st == CRATER_OK) {
        *score_out = crater_r2_score((const double *)y_va, pred, X_va->n_rows);
    }
    free(pred);
    crater_ridge_destroy(&m);
    return st;
}

static void test_grid_and_randomized_search_cv(void) {
    /* Collinear noisy dataset where moderate Ridge alpha beats tiny or huge alpha */
    const size_t n = 150u, p = 20u;
    CraterMatrix X;
    TEST_ASSERT(crater_matrix_init(&X, n, p) == CRATER_OK);
    double *y = (double *)malloc(n * sizeof(double));
    CraterRng rng;
    crater_rng_seed(&rng, 1104u);

    for (size_t i = 0u; i < n; ++i) {
        double latent = crater_rng_normal(&rng);
        for (size_t j = 0u; j < p; ++j) {
            X.data[i * p + j] = latent + 0.15 * crater_rng_normal(&rng);
        }
        y[i] = 3.0 * latent + 1.5 * crater_rng_normal(&rng);
    }
    CraterMatrixView Xv = crater_matrix_as_view(&X);

    RidgeParam grid[6] = {{1e-6}, {0.1}, {1.0}, {20.0}, {100.0}, {1e6}};
    CraterSearchResult gs;
    TEST_ASSERT(crater_grid_search_cv(&Xv, y, false, grid, 6u,
                                      sizeof(RidgeParam), 5u, false, 42u,
                                      eval_ridge_cv, NULL, &gs) == CRATER_OK);
    TEST_ASSERT(gs.n_candidates == 6u);
    TEST_ASSERT(gs.best_score > 0.70);
    /* Best alpha should be moderate (not 1e-6 or 1e6) */
    TEST_ASSERT(gs.best_grid_index >= 1u && gs.best_grid_index <= 4u);
    TEST_ASSERT(gs.mean_scores[gs.best_index] > gs.mean_scores[5] + 0.3);

    CraterSearchResult rs;
    TEST_ASSERT(crater_randomized_search_cv(&Xv, y, false, grid, 6u, 4u,
                                            sizeof(RidgeParam), 4u, false, 99u,
                                            eval_ridge_cv, NULL, &rs) ==
                CRATER_OK);
    TEST_ASSERT(rs.n_candidates == 4u);
    TEST_ASSERT(rs.best_score > 0.65);

    crater_search_result_destroy(&gs);
    crater_search_result_destroy(&rs);
    free(y);
    crater_matrix_destroy(&X);
}

int main(void) {
    printf("Running Phase 11 tests (sample_weight, class_weight, ColumnTransformer, Pipeline, GridSearchCV)...\n");
    RUN_TEST(test_sample_weight_equivalence_regression);
    RUN_TEST(test_balanced_class_weight_imbalanced);
    RUN_TEST(test_column_transformer_and_serializable_pipeline);
    RUN_TEST(test_grid_and_randomized_search_cv);
    TEST_SUMMARY();
}
