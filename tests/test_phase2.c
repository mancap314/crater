#include "crater/linear.h"
#include "crater/metrics.h"
#include "crater/svm.h"
#include "test_common.h"

#include <math.h>
#include <string.h>

static void test_ols_ridge_lasso_enet(void) {
    CraterRng rng;
    crater_rng_seed(&rng, 1001u);
    const size_t N = 200u, P = 5u;
    CraterMatrix X;
    TEST_ASSERT(crater_matrix_init(&X, N, P) == CRATER_OK);
    double y[200], pred[200];
    const double true_w[5] = {3.0, -2.0, 0.0, 1.5, 0.0};
    const double true_b = 4.25;
    for (size_t i = 0u; i < N; ++i) {
        double val = true_b;
        for (size_t j = 0u; j < P; ++j) {
            double v = crater_rng_normal(&rng);
            X.data[i * P + j] = v;
            val += v * true_w[j];
        }
        y[i] = val + 0.05 * crater_rng_normal(&rng);
    }
    CraterMatrixView Xv = crater_matrix_as_view(&X);

    /* OLS */
    CraterLinearRegression ols;
    crater_linear_reg_init(&ols, true);
    TEST_ASSERT(crater_linear_reg_fit(&ols, &Xv, y, NULL) == CRATER_OK);
    TEST_ASSERT_NEAR(ols.intercept, true_b, 0.05);
    for (size_t j = 0u; j < P; ++j) {
        TEST_ASSERT_NEAR(ols.coef[j], true_w[j], 0.05);
    }
    TEST_ASSERT(crater_linear_reg_predict(&ols, &Xv, pred) == CRATER_OK);
    TEST_ASSERT(crater_r2_score(y, pred, N) > 0.999);
    crater_linear_reg_destroy(&ols);

    /* Ridge + save/load */
    CraterRidge ridge;
    crater_ridge_init(&ridge, 1.0, true);
    TEST_ASSERT(crater_ridge_fit(&ridge, &Xv, y, NULL) == CRATER_OK);
    TEST_ASSERT(crater_ridge_predict(&ridge, &Xv, pred) == CRATER_OK);
    TEST_ASSERT(crater_r2_score(y, pred, N) > 0.998);
    CraterWriter w;
    crater_writer_init(&w);
    TEST_ASSERT(crater_ridge_save(&ridge, &w) == CRATER_OK);
    CraterReader r;
    crater_reader_init(&r, w.data, w.len);
    CraterRidge ridge2;
    crater_ridge_init(&ridge2, 0.0, false);
    TEST_ASSERT(crater_ridge_load(&ridge2, &r) == CRATER_OK);
    TEST_ASSERT_NEAR(ridge2.intercept, ridge.intercept, 1e-12);
    crater_writer_destroy(&w);
    crater_ridge_destroy(&ridge);
    crater_ridge_destroy(&ridge2);

    /* Lasso recovers sparsity */
    CraterLasso lasso;
    crater_lasso_init(&lasso, 0.2, true, 1000u, 1e-6);
    TEST_ASSERT(crater_lasso_fit(&lasso, &Xv, y, NULL) == CRATER_OK);
    TEST_ASSERT(fabs(lasso.coef[2]) < 1e-4);
    TEST_ASSERT(fabs(lasso.coef[4]) < 1e-4);
    TEST_ASSERT(lasso.coef[0] > 2.5);
    TEST_ASSERT(lasso.coef[1] < -1.5);
    crater_lasso_destroy(&lasso);

    /* ElasticNet */
    CraterElasticNet enet;
    crater_elasticnet_init(&enet, 0.1, 0.5, true, 1000u, 1e-6);
    TEST_ASSERT(crater_elasticnet_fit(&enet, &Xv, y, NULL) == CRATER_OK);
    TEST_ASSERT(crater_elasticnet_predict(&enet, &Xv, pred) == CRATER_OK);
    TEST_ASSERT(crater_r2_score(y, pred, N) > 0.99);
    crater_elasticnet_destroy(&enet);

    crater_matrix_destroy(&X);
}

static void test_logistic_binary_and_multiclass(void) {
    CraterRng rng;
    crater_rng_seed(&rng, 2026u);
    const size_t N = 240u, P = 4u;
    CraterMatrix X;
    TEST_ASSERT(crater_matrix_init(&X, N, P) == CRATER_OK);
    int64_t yb[240], ym[240], pred[240];
    double proba[240 * 3];

    /* Binary linearly separable with slight noise */
    for (size_t i = 0u; i < N; ++i) {
        int64_t cls = (i < N / 2u) ? 0 : 1;
        yb[i] = cls;
        for (size_t j = 0u; j < P; ++j) {
            X.data[i * P + j] = (cls == 1 ? 1.5 : -1.5) + 0.6 * crater_rng_normal(&rng);
        }
    }
    CraterMatrixView Xv = crater_matrix_as_view(&X);
    CraterLogisticRegression lr;
    crater_logistic_init(&lr, 1.0, true, 200u, 1e-5);
    TEST_ASSERT(crater_logistic_fit(&lr, &Xv, yb, NULL) == CRATER_OK);
    TEST_ASSERT(crater_logistic_predict(&lr, &Xv, pred) == CRATER_OK);
    TEST_ASSERT(crater_accuracy_score(yb, pred, N) > 0.98);
    TEST_ASSERT(crater_logistic_predict_proba(&lr, &Xv, proba) == CRATER_OK);
    TEST_ASSERT_NEAR(proba[0] + proba[1], 1.0, 1e-12);
    crater_logistic_destroy(&lr);

    /* 3-class softmax */
    const double centers[3][4] = {
        {3.0, 0.0, 0.0, 0.0},
        {-2.0, 3.0, 0.0, 0.0},
        {0.0, -2.0, 3.0, 0.0}
    };
    for (size_t i = 0u; i < N; ++i) {
        size_t c = i % 3u;
        ym[i] = (int64_t)(c * 10u);
        for (size_t j = 0u; j < P; ++j) {
            X.data[i * P + j] = centers[c][j] + 0.5 * crater_rng_normal(&rng);
        }
    }
    crater_logistic_init(&lr, 1.0, true, 200u, 1e-5);
    TEST_ASSERT(crater_logistic_fit(&lr, &Xv, ym, NULL) == CRATER_OK);
    TEST_ASSERT(crater_logistic_predict(&lr, &Xv, pred) == CRATER_OK);
    TEST_ASSERT(crater_accuracy_score(ym, pred, N) > 0.98);
    crater_logistic_destroy(&lr);
    crater_matrix_destroy(&X);
}

static void test_svms_linear_and_kernel(void) {
    CraterRng rng;
    crater_rng_seed(&rng, 3030u);
    const size_t N = 180u, P = 2u;
    CraterMatrix X;
    TEST_ASSERT(crater_matrix_init(&X, N, P) == CRATER_OK);
    int64_t y_lin[180], y_xor[180], pred[180];
    double y_reg[180], pred_reg[180];

    /* Linearly separable + LinearSVR target */
    for (size_t i = 0u; i < N; ++i) {
        double x0 = crater_rng_normal(&rng);
        double x1 = crater_rng_normal(&rng);
        X.data[i * 2u + 0u] = x0;
        X.data[i * 2u + 1u] = x1;
        y_lin[i] = (x0 + x1 > 0.0) ? 1 : -1;
        y_reg[i] = 2.0 * x0 - 1.5 * x1 + 0.5;
    }
    CraterMatrixView Xv = crater_matrix_as_view(&X);

    CraterLinearSVC lsvc;
    crater_linear_svc_init(&lsvc, 1.0, CRATER_SVM_LOSS_L2, true, 1e-4, 1000u, 42u);
    TEST_ASSERT(crater_linear_svc_fit(&lsvc, &Xv, y_lin, NULL) == CRATER_OK);
    TEST_ASSERT(crater_linear_svc_predict(&lsvc, &Xv, pred) == CRATER_OK);
    TEST_ASSERT(crater_accuracy_score(y_lin, pred, N) > 0.96);
    crater_linear_svc_destroy(&lsvc);

    CraterLinearSVR lsvr;
    crater_linear_svr_init(&lsvr, 10.0, 0.05, CRATER_SVM_LOSS_L2, true, 1e-4, 2000u, 42u);
    TEST_ASSERT(crater_linear_svr_fit(&lsvr, &Xv, y_reg, NULL) == CRATER_OK);
    TEST_ASSERT(crater_linear_svr_predict(&lsvr, &Xv, pred_reg) == CRATER_OK);
    TEST_ASSERT(crater_r2_score(y_reg, pred_reg, N) > 0.99);
    crater_linear_svr_destroy(&lsvr);

    /* Non-linear concentric circles for RBF Kernel SVC */
    for (size_t i = 0u; i < N; ++i) {
        double angle = 6.283185307179586 * crater_rng_uniform(&rng);
        double r = (i < N / 2u) ? (0.6 + 0.1 * crater_rng_normal(&rng))
                                : (2.2 + 0.15 * crater_rng_normal(&rng));
        X.data[i * 2u + 0u] = r * cos(angle);
        X.data[i * 2u + 1u] = r * sin(angle);
        y_xor[i] = (i < N / 2u) ? 0 : 1;
        y_reg[i] = sin(X.data[i * 2u + 0u]) + cos(X.data[i * 2u + 1u]);
    }
    CraterSVC svc;
    crater_svc_init(&svc, 2.0, CRATER_KERNEL_RBF, -1.0, 0.0, 3, 1e-3, 0u);
    TEST_ASSERT(crater_svc_fit(&svc, &Xv, y_xor, NULL) == CRATER_OK);
    TEST_ASSERT(crater_svc_predict(&svc, &Xv, pred) == CRATER_OK);
    TEST_ASSERT(crater_accuracy_score(y_xor, pred, N) > 0.98);
    /* Save/load SVC */
    CraterWriter w;
    crater_writer_init(&w);
    TEST_ASSERT(crater_svc_save(&svc, &w) == CRATER_OK);
    CraterReader rd;
    crater_reader_init(&rd, w.data, w.len);
    CraterSVC svc2;
    crater_svc_init(&svc2, 1.0, CRATER_KERNEL_LINEAR, 1.0, 0.0, 3, 1e-3, 0u);
    TEST_ASSERT(crater_svc_load(&svc2, &rd) == CRATER_OK);
    TEST_ASSERT(crater_svc_predict(&svc2, &Xv, pred) == CRATER_OK);
    TEST_ASSERT(crater_accuracy_score(y_xor, pred, N) > 0.98);
    crater_writer_destroy(&w);
    crater_svc_destroy(&svc);
    crater_svc_destroy(&svc2);

    /* Kernel SVR */
    CraterSVR svr;
    crater_svr_init(&svr, 5.0, 0.05, CRATER_KERNEL_RBF, -1.0, 0.0, 3, 1e-3, 0u);
    TEST_ASSERT(crater_svr_fit(&svr, &Xv, y_reg, NULL) == CRATER_OK);
    TEST_ASSERT(crater_svr_predict(&svr, &Xv, pred_reg) == CRATER_OK);
    TEST_ASSERT(crater_r2_score(y_reg, pred_reg, N) > 0.97);
    crater_svr_destroy(&svr);

    crater_matrix_destroy(&X);
}

int main(void) {
    printf("Running Phase 2 tests...\n");
    RUN_TEST(test_ols_ridge_lasso_enet);
    RUN_TEST(test_logistic_binary_and_multiclass);
    RUN_TEST(test_svms_linear_and_kernel);
    TEST_SUMMARY();
}
