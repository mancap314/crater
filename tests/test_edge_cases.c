#include "crater/crater.h"

#include <float.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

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
            fprintf(stderr, "FAIL %s:%d: %.10g vs %.10g (tol=%.3e)\n",         \
                    __FILE__, __LINE__, _va, _vb, (double)(tol));              \
            exit(1);                                                           \
        }                                                                      \
    } while (0)

static void test_n1_p1_and_underdetermined(void) {
    /* n=1, p=1 */
    double x1[1] = {3.0};
    double y1[1] = {7.0};
    CraterMatrixView V1 = {x1, 1u, 1u, 1u};

    CraterLinearRegression ols;
    crater_linear_reg_init(&ols, true);
    ASSERT_TRUE(crater_linear_reg_fit(&ols, &V1, y1, NULL) == CRATER_OK);
    double pred = 0.0;
    ASSERT_TRUE(crater_linear_reg_predict(&ols, &V1, &pred) == CRATER_OK);
    ASSERT_NEAR(pred, 7.0, 1e-9);
    crater_linear_reg_destroy(&ols);

    CraterRidge ridge;
    crater_ridge_init(&ridge, 1.0, true);
    ASSERT_TRUE(crater_ridge_fit(&ridge, &V1, y1, NULL) == CRATER_OK);
    ASSERT_TRUE(crater_ridge_predict(&ridge, &V1, &pred) == CRATER_OK);
    ASSERT_NEAR(pred, 7.0, 1e-9);
    crater_ridge_destroy(&ridge);

    /* n < p (5 rows x 20 cols) underdetermined OLS, Ridge, Lasso, PCA, TSVD */
    CraterMatrix X;
    ASSERT_TRUE(crater_matrix_init(&X, 5u, 20u) == CRATER_OK);
    CraterRng rng;
    crater_rng_seed(&rng, 11u);
    double y5[5];
    for (size_t i = 0u; i < 5u; ++i) {
        for (size_t j = 0u; j < 20u; ++j) {
            X.data[i * X.stride + j] = crater_rng_normal(&rng);
        }
        y5[i] = (double)(i + 1u);
    }
    CraterMatrixView V5 = crater_matrix_as_view(&X);

    crater_linear_reg_init(&ols, true);
    ASSERT_TRUE(crater_linear_reg_fit(&ols, &V5, y5, NULL) == CRATER_OK);
    double p5[5];
    ASSERT_TRUE(crater_linear_reg_predict(&ols, &V5, p5) == CRATER_OK);
    for (size_t i = 0u; i < 5u; ++i) {
        ASSERT_NEAR(p5[i], y5[i], 1e-6);
    }
    crater_linear_reg_destroy(&ols);

    crater_ridge_init(&ridge, 1.0, true);
    ASSERT_TRUE(crater_ridge_fit(&ridge, &V5, y5, NULL) == CRATER_OK);
    ASSERT_TRUE(crater_ridge_predict(&ridge, &V5, p5) == CRATER_OK);
    for (size_t i = 0u; i < 5u; ++i) {
        ASSERT_TRUE(isfinite(p5[i]));
    }
    crater_ridge_destroy(&ridge);

    CraterLasso lasso;
    crater_lasso_init(&lasso, 0.1, true, 1000u, 1e-5);
    ASSERT_TRUE(crater_lasso_fit(&lasso, &V5, y5, NULL) == CRATER_OK);
    ASSERT_TRUE(crater_lasso_predict(&lasso, &V5, p5) == CRATER_OK);
    for (size_t i = 0u; i < 5u; ++i) {
        ASSERT_TRUE(isfinite(p5[i]));
    }
    crater_lasso_destroy(&lasso);

    CraterPCA pca;
    crater_pca_init(&pca, 3u, false, CRATER_PCA_FULL, 42u);
    CraterMatrix Z;
    ASSERT_TRUE(crater_pca_fit_transform(&pca, &V5, &Z) == CRATER_OK);
    ASSERT_TRUE(Z.n_rows == 5u && Z.n_cols == 3u);
    crater_matrix_destroy(&Z);
    crater_pca_destroy(&pca);

    CraterTruncatedSVD tsvd;
    crater_truncated_svd_init(&tsvd, 3u, 5u, 42u);
    ASSERT_TRUE(crater_truncated_svd_fit_transform(&tsvd, &V5, &Z) == CRATER_OK);
    ASSERT_TRUE(Z.n_rows == 5u && Z.n_cols == 3u);
    crater_matrix_destroy(&Z);
    crater_truncated_svd_destroy(&tsvd);

    crater_matrix_destroy(&X);
    printf("  [PASS] test_n1_p1_and_underdetermined\n");
}

static void test_constant_and_collinear_columns(void) {
    /* 30 rows x 4 cols: col 0 constant=5.0, col 1=col 2 (exact collinear), col 3=0 */
    size_t n = 30u, p = 4u;
    CraterMatrix X;
    ASSERT_TRUE(crater_matrix_init(&X, n, p) == CRATER_OK);
    double y[30];
    int64_t yc[30];
    for (size_t i = 0u; i < n; ++i) {
        double v = (double)i * 0.25 - 3.5;
        X.data[i * X.stride + 0u] = 5.0;
        X.data[i * X.stride + 1u] = v;
        X.data[i * X.stride + 2u] = v;
        X.data[i * X.stride + 3u] = 0.0;
        y[i] = 2.0 * v + 1.0;
        yc[i] = (v > 0.0) ? 1 : 0;
    }
    CraterMatrixView V = crater_matrix_as_view(&X);

    /* Scalers must handle zero-variance columns without NaN/Inf */
    CraterMatrix Out;
    CraterStandardScaler ss;
    crater_standard_scaler_init(&ss, true, true);
    ASSERT_TRUE(crater_standard_scaler_fit_transform(&ss, &V, &Out) == CRATER_OK);
    for (size_t i = 0u; i < n * p; ++i) {
        ASSERT_TRUE(isfinite(Out.data[i]));
    }
    crater_matrix_destroy(&Out);
    crater_standard_scaler_destroy(&ss);

    CraterMinMaxScaler mm;
    crater_minmax_scaler_init(&mm, 0.0, 1.0);
    ASSERT_TRUE(crater_minmax_scaler_fit(&mm, &V) == CRATER_OK);
    ASSERT_TRUE(crater_minmax_scaler_transform(&mm, &V, &Out) == CRATER_OK);
    for (size_t i = 0u; i < n * p; ++i) {
        ASSERT_TRUE(isfinite(Out.data[i]));
    }
    crater_matrix_destroy(&Out);
    crater_minmax_scaler_destroy(&mm);

    CraterRobustScaler rs;
    crater_robust_scaler_init(&rs, true, true, 25.0, 75.0);
    ASSERT_TRUE(crater_robust_scaler_fit(&rs, &V) == CRATER_OK);
    ASSERT_TRUE(crater_robust_scaler_transform(&rs, &V, &Out) == CRATER_OK);
    for (size_t i = 0u; i < n * p; ++i) {
        ASSERT_TRUE(isfinite(Out.data[i]));
    }
    crater_matrix_destroy(&Out);
    crater_robust_scaler_destroy(&rs);

    /* Rank-deficient OLS must fall back cleanly to SVD and predict accurately */
    CraterLinearRegression ols;
    crater_linear_reg_init(&ols, true);
    ASSERT_TRUE(crater_linear_reg_fit(&ols, &V, y, NULL) == CRATER_OK);
    double pred[30];
    ASSERT_TRUE(crater_linear_reg_predict(&ols, &V, pred) == CRATER_OK);
    for (size_t i = 0u; i < n; ++i) {
        ASSERT_NEAR(pred[i], y[i], 1e-6);
    }
    crater_linear_reg_destroy(&ols);

    /* GaussianNB with zero-variance feature */
    CraterGaussianNB gnb;
    crater_gaussian_nb_init(&gnb, 1e-9);
    ASSERT_TRUE(crater_gaussian_nb_fit(&gnb, &V, yc, NULL) == CRATER_OK);
    double proba[60];
    ASSERT_TRUE(crater_gaussian_nb_predict_proba(&gnb, &V, proba) == CRATER_OK);
    for (size_t i = 0u; i < 60u; ++i) {
        ASSERT_TRUE(isfinite(proba[i]));
    }
    crater_gaussian_nb_destroy(&gnb);

    crater_matrix_destroy(&X);
    printf("  [PASS] test_constant_and_collinear_columns\n");
}

static void test_nan_inf_and_invalid_args(void) {
    double bad_x[6] = {1.0, 2.0, NAN, 4.0, 5.0, 6.0};
    double good_x[6] = {1.0, 2.0, 3.0, 4.0, 5.0, 6.0};
    double y[3] = {1.0, 2.0, 3.0};
    int64_t yc_one[3] = {1, 1, 1};
    int64_t yc_two[3] = {0, 1, 0};
    CraterMatrixView Vbad = {bad_x, 3u, 2u, 2u};
    CraterMatrixView Vgood = {good_x, 3u, 2u, 2u};

    crater_clear_last_error();
    ASSERT_TRUE(crater_last_error()->code == CRATER_OK);

    /* NaN rejection on non-NaN-tolerant estimators */
    CraterGaussianNB gnb;
    crater_gaussian_nb_init(&gnb, 1e-9);
    ASSERT_TRUE(crater_gaussian_nb_fit(&gnb, &Vbad, yc_two, NULL) != CRATER_OK);
    ASSERT_TRUE(crater_last_error()->code != CRATER_OK);
    ASSERT_TRUE(crater_last_error()->message[0] != '\0');
    crater_gaussian_nb_destroy(&gnb);

    CraterDBSCAN db;
    crater_dbscan_init(&db, 1.0, 2.0, CRATER_DIST_EUCLIDEAN);
    ASSERT_TRUE(crater_dbscan_fit_predict(&db, &Vbad, NULL, NULL) != CRATER_OK);
    crater_dbscan_destroy(&db);

    CraterTruncatedSVD tsvd;
    crater_truncated_svd_init(&tsvd, 1u, 3u, 42u);
    ASSERT_TRUE(crater_truncated_svd_fit(&tsvd, &Vbad) != CRATER_OK);
    crater_truncated_svd_destroy(&tsvd);

    CraterCsrMatrix csr;
    ASSERT_TRUE(crater_csr_from_dense(&Vbad, 0.0, &csr) != CRATER_OK);

    /* Single-class rejection on Logistic, LinearSVC, SVC */
    CraterLogisticRegression lr;
    crater_logistic_init(&lr, 1.0, true, 100u, 1e-4);
    ASSERT_TRUE(crater_logistic_fit(&lr, &Vgood, yc_one, NULL) != CRATER_OK);
    crater_logistic_destroy(&lr);

    CraterLinearSVC lsvc;
    crater_linear_svc_init(&lsvc, 1.0, CRATER_SVM_LOSS_L2, true, 1e-4, 100u,
                           42u);
    ASSERT_TRUE(crater_linear_svc_fit(&lsvc, &Vgood, yc_one, NULL) != CRATER_OK);
    crater_linear_svc_destroy(&lsvc);

    CraterSVC svc;
    crater_svc_init(&svc, 1.0, CRATER_KERNEL_RBF, -1.0, 0.0, 3, 1e-3, 100u);
    ASSERT_TRUE(crater_svc_fit(&svc, &Vgood, yc_one, NULL) != CRATER_OK);
    crater_svc_destroy(&svc);

    /* Negative, NaN, and all-zero sample_weight rejection */
    double w_neg[3] = {1.0, -0.5, 1.0};
    double w_zero[3] = {0.0, 0.0, 0.0};
    double w_nan[3] = {1.0, NAN, 1.0};
    CraterRidge ridge;
    crater_ridge_init(&ridge, 1.0, true);
    ASSERT_TRUE(crater_ridge_fit(&ridge, &Vgood, y, w_neg) != CRATER_OK);
    ASSERT_TRUE(crater_ridge_fit(&ridge, &Vgood, y, w_zero) != CRATER_OK);
    ASSERT_TRUE(crater_ridge_fit(&ridge, &Vgood, y, w_nan) != CRATER_OK);
    crater_ridge_destroy(&ridge);

    /* Invalid CSR matrices: OOB col index & non-monotonic indptr */
    ASSERT_TRUE(crater_csr_init(&csr, 2u, 3u, 1u) == CRATER_OK);
    csr.indptr[0] = 0u;
    csr.indptr[1] = 1u;
    csr.indptr[2] = 1u;
    csr.indices[0] = 5u; /* OOB >= 3 */
    csr.data[0] = 1.0;
    ASSERT_TRUE(crater_csr_validate(&csr) != CRATER_OK);
    csr.indices[0] = 1u;
    csr.indptr[1] = 2u; /* > indptr[2] */
    ASSERT_TRUE(crater_csr_validate(&csr) != CRATER_OK);
    crater_csr_destroy(&csr);

    /* Valid 0-nnz CSR matrix must work cleanly */
    ASSERT_TRUE(crater_csr_init(&csr, 4u, 3u, 0u) == CRATER_OK);
    ASSERT_TRUE(crater_csr_validate(&csr) == CRATER_OK);
    double y4[4] = {1.0, 2.0, 3.0, 4.0};
    double p4[4];
    crater_ridge_init(&ridge, 1.0, true);
    ASSERT_TRUE(crater_ridge_fit_csr(&ridge, &csr, y4, NULL) == CRATER_OK);
    ASSERT_TRUE(crater_ridge_predict_csr(&ridge, &csr, p4) == CRATER_OK);
    for (size_t i = 0u; i < 4u; ++i) {
        ASSERT_NEAR(p4[i], 2.5, 1e-9);
    }
    crater_ridge_destroy(&ridge);
    crater_csr_destroy(&csr);

    printf("  [PASS] test_nan_inf_and_invalid_args\n");
}

static void test_non_contiguous_strided_views(void) {
    /* Allocate n x 7 matrix, fill columns 3..6 with NAN, pass view of first 3 cols
     * with stride = 7! Any algorithm touching padding will produce NaN or fail! */
    size_t n = 40u, stride = 7u, p = 3u;
    double *buf = (double *)malloc(n * stride * sizeof(double));
    double y[40];
    int64_t yc[40];
    CraterRng rng;
    crater_rng_seed(&rng, 77u);
    for (size_t i = 0u; i < n; ++i) {
        for (size_t j = 0u; j < p; ++j) {
            buf[i * stride + j] = crater_rng_normal(&rng);
        }
        for (size_t j = p; j < stride; ++j) {
            buf[i * stride + j] = NAN;
        }
        y[i] = 2.0 * buf[i * stride + 0u] - buf[i * stride + 1u] + 0.5;
        yc[i] = (y[i] > 0.5) ? 1 : 0;
    }
    CraterMatrixView V = {buf, n, p, stride};

    /* Test multiple estimator families on strided view */
    CraterRidge ridge;
    crater_ridge_init(&ridge, 0.5, true);
    ASSERT_TRUE(crater_ridge_fit(&ridge, &V, y, NULL) == CRATER_OK);
    double pr[40];
    ASSERT_TRUE(crater_ridge_predict(&ridge, &V, pr) == CRATER_OK);
    ASSERT_TRUE(crater_r2_score(y, pr, n) > 0.99);
    crater_ridge_destroy(&ridge);

    CraterLogisticRegression lr;
    crater_logistic_init(&lr, 1.0, true, 200u, 1e-4);
    ASSERT_TRUE(crater_logistic_fit(&lr, &V, yc, NULL) == CRATER_OK);
    int64_t yp[40];
    ASSERT_TRUE(crater_logistic_predict(&lr, &V, yp) == CRATER_OK);
    ASSERT_TRUE(crater_accuracy_score(yc, yp, n) > 0.9);
    crater_logistic_destroy(&lr);

    CraterHistGBDTRegressor gbdt;
    CraterHistGBDTParams gp = crater_hist_gbdt_default_params();
    gp.max_iter = 20u;
    gp.min_samples_leaf = 2u;
    crater_hist_gbdt_reg_init(&gbdt, gp);
    ASSERT_TRUE(crater_hist_gbdt_reg_fit(&gbdt, &V, y, NULL) == CRATER_OK);
    ASSERT_TRUE(crater_hist_gbdt_reg_predict(&gbdt, &V, pr) == CRATER_OK);
    ASSERT_TRUE(crater_r2_score(y, pr, n) > 0.8);
    crater_hist_gbdt_reg_destroy(&gbdt);

    CraterKMeans km;
    crater_kmeans_init(&km, 3u, 3u, 50u, 1e-4, 42u);
    ASSERT_TRUE(crater_kmeans_fit(&km, &V, NULL, yp) == CRATER_OK);
    ASSERT_TRUE(isfinite(km.inertia));
    crater_kmeans_destroy(&km);

    CraterGaussianNB gnb;
    crater_gaussian_nb_init(&gnb, 1e-9);
    ASSERT_TRUE(crater_gaussian_nb_fit(&gnb, &V, yc, NULL) == CRATER_OK);
    ASSERT_TRUE(crater_gaussian_nb_predict(&gnb, &V, yp) == CRATER_OK);
    crater_gaussian_nb_destroy(&gnb);

    CraterDBSCAN db;
    crater_dbscan_init(&db, 1.5, 3.0, CRATER_DIST_EUCLIDEAN);
    ASSERT_TRUE(crater_dbscan_fit_predict(&db, &V, NULL, yp) == CRATER_OK);
    crater_dbscan_destroy(&db);

    free(buf);
    printf("  [PASS] test_non_contiguous_strided_views\n");
}

static void test_extreme_scales_and_empty_clusters(void) {
    /* Extreme feature scales: 1e-9 and 1e9 */
    size_t n = 30u, p = 2u;
    CraterMatrix X;
    ASSERT_TRUE(crater_matrix_init(&X, n, p) == CRATER_OK);
    double y[30];
    for (size_t i = 0u; i < n; ++i) {
        double t = (double)i - 15.0;
        X.data[i * X.stride + 0u] = t * 1e-9;
        X.data[i * X.stride + 1u] = (t * t) * 1e9;
        y[i] = 3.0 * t + 2.0;
    }
    CraterMatrixView V = crater_matrix_as_view(&X);
    CraterStandardScaler ss;
    crater_standard_scaler_init(&ss, true, true);
    CraterMatrix Xs;
    ASSERT_TRUE(crater_standard_scaler_fit_transform(&ss, &V, &Xs) == CRATER_OK);
    CraterMatrixView Vs = crater_matrix_as_view(&Xs);
    CraterRidge ridge;
    crater_ridge_init(&ridge, 1e-3, true);
    ASSERT_TRUE(crater_ridge_fit(&ridge, &Vs, y, NULL) == CRATER_OK);
    double pr[30];
    ASSERT_TRUE(crater_ridge_predict(&ridge, &Vs, pr) == CRATER_OK);
    ASSERT_TRUE(crater_r2_score(y, pr, n) > 0.999);
    crater_ridge_destroy(&ridge);
    crater_matrix_destroy(&Xs);
    crater_standard_scaler_destroy(&ss);

    /* Identical points for k-Means (forces empty-cluster recovery!) */
    for (size_t i = 0u; i < n; ++i) {
        X.data[i * X.stride + 0u] = 42.0;
        X.data[i * X.stride + 1u] = -7.0;
    }
    CraterKMeans km;
    crater_kmeans_init(&km, 4u, 3u, 50u, 1e-4, 42u);
    int64_t labels[30];
    ASSERT_TRUE(crater_kmeans_fit(&km, &V, NULL, labels) == CRATER_OK);
    ASSERT_NEAR(km.inertia, 0.0, 1e-12);
    for (size_t c = 0u; c < 4u * p; ++c) {
        ASSERT_TRUE(isfinite(km.centers[c]));
    }
    crater_kmeans_destroy(&km);
    crater_matrix_destroy(&X);
    printf("  [PASS] test_extreme_scales_and_empty_clusters\n");
}

int main(void) {
    printf("=== Phase 13 (M5): Edge-Case & Numerical Torture Suite ===\n");
    test_n1_p1_and_underdetermined();
    test_constant_and_collinear_columns();
    test_nan_inf_and_invalid_args();
    test_non_contiguous_strided_views();
    test_extreme_scales_and_empty_clusters();
    printf("All edge-case torture tests PASSED!\n");
    return 0;
}
