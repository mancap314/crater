#include "crater/cv.h"
#include "crater/metrics.h"
#include "crater/preprocess.h"
#include "test_common.h"

#include <math.h>
#include <string.h>

static void test_scalers_and_normalizer(void) {
    const double raw[12] = {
        1.0, 10.0, 100.0,
        2.0, 20.0, 200.0,
        3.0, 30.0, 300.0,
        4.0, 40.0, 400.0
    };
    CraterMatrixView X = crater_matrix_view_make(raw, 4u, 3u, 3u);

    /* StandardScaler + inverse + save/load */
    CraterStandardScaler ss;
    crater_standard_scaler_init(&ss, true, true);
    CraterMatrix Xs, Xinv;
    TEST_ASSERT(crater_standard_scaler_fit_transform(&ss, &X, &Xs) == CRATER_OK);
    for (size_t j = 0u; j < 3u; ++j) {
        double mean = 0.0, var = 0.0;
        for (size_t i = 0u; i < 4u; ++i) {
            mean += Xs.data[i * 3u + j];
        }
        mean /= 4.0;
        for (size_t i = 0u; i < 4u; ++i) {
            double d = Xs.data[i * 3u + j] - mean;
            var += d * d;
        }
        var /= 4.0;
        TEST_ASSERT_NEAR(mean, 0.0, 1e-12);
        TEST_ASSERT_NEAR(var, 1.0, 1e-12);
    }
    CraterMatrixView Xsv = crater_matrix_as_view(&Xs);
    TEST_ASSERT(crater_standard_scaler_inverse_transform(&ss, &Xsv, &Xinv) ==
                CRATER_OK);
    for (size_t i = 0u; i < 12u; ++i) {
        TEST_ASSERT_NEAR(Xinv.data[i], raw[i], 1e-11);
    }

    CraterWriter w;
    crater_writer_init(&w);
    TEST_ASSERT(crater_standard_scaler_save(&ss, &w) == CRATER_OK);
    CraterReader r;
    crater_reader_init(&r, w.data, w.len);
    CraterStandardScaler ss2;
    crater_standard_scaler_init(&ss2, false, false);
    TEST_ASSERT(crater_standard_scaler_load(&ss2, &r) == CRATER_OK);
    CraterMatrix Xs2;
    TEST_ASSERT(crater_standard_scaler_transform(&ss2, &X, &Xs2) == CRATER_OK);
    for (size_t i = 0u; i < 12u; ++i) {
        TEST_ASSERT_NEAR(Xs2.data[i], Xs.data[i], 1e-12);
    }
    crater_writer_destroy(&w);
    crater_standard_scaler_destroy(&ss);
    crater_standard_scaler_destroy(&ss2);
    crater_matrix_destroy(&Xs);
    crater_matrix_destroy(&Xs2);
    crater_matrix_destroy(&Xinv);

    /* MinMaxScaler [-1, 1] */
    CraterMinMaxScaler mm;
    crater_minmax_scaler_init(&mm, -1.0, 1.0);
    CraterMatrix Xm;
    TEST_ASSERT(crater_minmax_scaler_fit(&mm, &X) == CRATER_OK);
    TEST_ASSERT(crater_minmax_scaler_transform(&mm, &X, &Xm) == CRATER_OK);
    for (size_t j = 0u; j < 3u; ++j) {
        TEST_ASSERT_NEAR(Xm.data[0u * 3u + j], -1.0, 1e-12);
        TEST_ASSERT_NEAR(Xm.data[3u * 3u + j], 1.0, 1e-12);
    }
    CraterMatrixView Xmv = crater_matrix_as_view(&Xm);
    TEST_ASSERT(crater_minmax_scaler_inverse_transform(&mm, &Xmv, &Xinv) ==
                CRATER_OK);
    for (size_t i = 0u; i < 12u; ++i) {
        TEST_ASSERT_NEAR(Xinv.data[i], raw[i], 1e-11);
    }
    crater_minmax_scaler_destroy(&mm);
    crater_matrix_destroy(&Xm);
    crater_matrix_destroy(&Xinv);

    /* RobustScaler */
    CraterRobustScaler rs;
    crater_robust_scaler_init(&rs, true, true, 25.0, 75.0);
    CraterMatrix Xr;
    TEST_ASSERT(crater_robust_scaler_fit(&rs, &X) == CRATER_OK);
    TEST_ASSERT(crater_robust_scaler_transform(&rs, &X, &Xr) == CRATER_OK);
    TEST_ASSERT_NEAR(rs.center[0], 2.5, 1e-12);
    TEST_ASSERT_NEAR(rs.scale[0], 1.5, 1e-12);
    crater_robust_scaler_destroy(&rs);
    crater_matrix_destroy(&Xr);

    /* MaxAbsScaler */
    CraterMaxAbsScaler ma;
    crater_maxabs_scaler_init(&ma);
    CraterMatrix Xma;
    TEST_ASSERT(crater_maxabs_scaler_fit(&ma, &X) == CRATER_OK);
    TEST_ASSERT(crater_maxabs_scaler_transform(&ma, &X, &Xma) == CRATER_OK);
    TEST_ASSERT_NEAR(Xma.data[3u * 3u + 2u], 1.0, 1e-12);
    TEST_ASSERT_NEAR(Xma.data[0u * 3u + 0u], 0.25, 1e-12);
    crater_maxabs_scaler_destroy(&ma);
    crater_matrix_destroy(&Xma);

    /* Normalizer L2 */
    CraterMatrix Xn;
    TEST_ASSERT(crater_normalize(&X, CRATER_NORM_L2, &Xn) == CRATER_OK);
    for (size_t i = 0u; i < 4u; ++i) {
        double n2 = 0.0;
        for (size_t j = 0u; j < 3u; ++j) {
            n2 += Xn.data[i * 3u + j] * Xn.data[i * 3u + j];
        }
        TEST_ASSERT_NEAR(n2, 1.0, 1e-12);
    }
    crater_matrix_destroy(&Xn);
}

static void test_imputer_encoders_poly(void) {
    double raw[6] = {1.0, (double)NAN, 3.0, 2.0, (double)NAN, 6.0};
    CraterMatrixView X = crater_matrix_view_make(raw, 3u, 2u, 2u);
    CraterSimpleImputer imp;
    crater_simple_imputer_init(&imp, CRATER_IMPUTE_MEAN, 0.0);
    CraterMatrix Xi;
    TEST_ASSERT(crater_simple_imputer_fit(&imp, &X) == CRATER_OK);
    TEST_ASSERT(crater_simple_imputer_transform(&imp, &X, &Xi) == CRATER_OK);
    TEST_ASSERT_NEAR(Xi.data[0u * 2u + 1u], 4.0, 1e-12);
    TEST_ASSERT_NEAR(Xi.data[2u * 2u + 0u], 2.0, 1e-12);
    crater_simple_imputer_destroy(&imp);
    crater_matrix_destroy(&Xi);

    /* LabelEncoder */
    const int64_t y[5] = {10, 30, 20, 10, 30};
    int64_t ye[5], yi[5];
    CraterLabelEncoder le;
    crater_label_encoder_init(&le);
    TEST_ASSERT(crater_label_encoder_fit(&le, y, 5u) == CRATER_OK);
    TEST_ASSERT(le.n_classes == 3u);
    TEST_ASSERT(crater_label_encoder_transform(&le, y, 5u, ye) == CRATER_OK);
    TEST_ASSERT(ye[0] == 0 && ye[1] == 2 && ye[2] == 1);
    TEST_ASSERT(crater_label_encoder_inverse_transform(&le, ye, 5u, yi) ==
                CRATER_OK);
    for (size_t i = 0u; i < 5u; ++i) {
        TEST_ASSERT(yi[i] == y[i]);
    }
    crater_label_encoder_destroy(&le);

    /* OneHotEncoder */
    const int64_t cats[6] = {0, 10, 1, 20, 0, 20};
    CraterOneHotEncoder ohe;
    crater_onehot_encoder_init(&ohe, false, true);
    CraterMatrix Xoh;
    TEST_ASSERT(crater_onehot_encoder_fit(&ohe, cats, 3u, 2u) == CRATER_OK);
    TEST_ASSERT(ohe.n_output_features == 4u);
    TEST_ASSERT(crater_onehot_encoder_transform(&ohe, cats, 3u, 2u, &Xoh) ==
                CRATER_OK);
    TEST_ASSERT_NEAR(Xoh.data[0], 1.0, 1e-12);
    TEST_ASSERT_NEAR(Xoh.data[2], 1.0, 1e-12);
    TEST_ASSERT_NEAR(Xoh.data[5], 1.0, 1e-12);
    TEST_ASSERT_NEAR(Xoh.data[7], 1.0, 1e-12);
    crater_onehot_encoder_destroy(&ohe);
    crater_matrix_destroy(&Xoh);

    /* PolynomialFeatures degree 2 on 2 features -> [1, x0, x1, x0^2, x0*x1, x1^2] */
    const double px[4] = {2.0, 3.0, 4.0, 5.0};
    CraterMatrixView pv = crater_matrix_view_make(px, 2u, 2u, 2u);
    CraterPolynomialFeatures pf = {.degree = 2u,
                                   .interaction_only = false,
                                   .include_bias = true};
    CraterMatrix Xpoly;
    TEST_ASSERT(crater_poly_transform(&pf, &pv, &Xpoly) == CRATER_OK);
    TEST_ASSERT(Xpoly.n_cols == 6u);
    TEST_ASSERT_NEAR(Xpoly.data[0], 1.0, 1e-12);
    TEST_ASSERT_NEAR(Xpoly.data[1], 2.0, 1e-12);
    TEST_ASSERT_NEAR(Xpoly.data[2], 3.0, 1e-12);
    TEST_ASSERT_NEAR(Xpoly.data[3], 4.0, 1e-12);
    TEST_ASSERT_NEAR(Xpoly.data[4], 6.0, 1e-12);
    TEST_ASSERT_NEAR(Xpoly.data[5], 9.0, 1e-12);
    crater_matrix_destroy(&Xpoly);
}

static void test_metrics_and_cv(void) {
    const int64_t yt[6] = {0, 0, 1, 1, 1, 0};
    const int64_t yp[6] = {0, 1, 1, 1, 0, 0};
    TEST_ASSERT_NEAR(crater_accuracy_score(yt, yp, 6u), 4.0 / 6.0, 1e-12);
    TEST_ASSERT_NEAR(crater_precision_score(yt, yp, 6u, CRATER_AVG_BINARY, 1),
                     2.0 / 3.0, 1e-12);
    TEST_ASSERT_NEAR(crater_recall_score(yt, yp, 6u, CRATER_AVG_BINARY, 1),
                     2.0 / 3.0, 1e-12);
    TEST_ASSERT_NEAR(crater_f1_score(yt, yp, 6u, CRATER_AVG_BINARY, 1),
                     2.0 / 3.0, 1e-12);

    const double scores[6] = {0.1, 0.4, 0.9, 0.8, 0.3, 0.2};
    TEST_ASSERT_NEAR(crater_roc_auc_score(yt, scores, 6u), 8.0 / 9.0, 1e-12);

    const double yr[4] = {1.0, 2.0, 3.0, 4.0};
    const double ypr[4] = {1.0, 2.5, 2.5, 4.0};
    TEST_ASSERT_NEAR(crater_mse(yr, ypr, 4u), 0.125, 1e-12);
    TEST_ASSERT_NEAR(crater_mae(yr, ypr, 4u), 0.25, 1e-12);
    TEST_ASSERT_NEAR(crater_r2_score(yr, ypr, 4u), 1.0 - 0.5 / 5.0, 1e-12);

    /* Stratified KFold */
    int64_t y_strat[30];
    for (size_t i = 0u; i < 30u; ++i) {
        y_strat[i] = (int64_t)(i % 3u);
    }
    CraterKFold kf;
    TEST_ASSERT(crater_stratified_kfold_init(&kf, y_strat, 30u, 5u, true, 42u) ==
                CRATER_OK);
    size_t tr[30], va[30], nt = 0u, nv = 0u;
    for (size_t f = 0u; f < 5u; ++f) {
        TEST_ASSERT(crater_kfold_get_split(&kf, f, tr, &nt, va, &nv) == CRATER_OK);
        TEST_ASSERT(nt == 24u && nv == 6u);
        size_t cls_cnt[3] = {0u, 0u, 0u};
        for (size_t i = 0u; i < nv; ++i) {
            cls_cnt[y_strat[va[i]]]++;
        }
        TEST_ASSERT(cls_cnt[0] == 2u && cls_cnt[1] == 2u && cls_cnt[2] == 2u);
    }
    crater_kfold_destroy(&kf);
}

int main(void) {
    printf("Running Phase 1 tests...\n");
    RUN_TEST(test_scalers_and_normalizer);
    RUN_TEST(test_imputer_encoders_poly);
    RUN_TEST(test_metrics_and_cv);
    TEST_SUMMARY();
}
