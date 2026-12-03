#include "crater/crater.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>

int main(void) {
    printf("=== Crater Example 01: Preprocessing Pipeline + Ridge & Logistic ===\n");
    printf("Math backend: %s (%zu threads)\n\n", crater_math_backend_name(),
           crater_get_num_threads());

    CraterRng rng;
    crater_rng_seed(&rng, 42u);
    const size_t N = 500u, P = 6u;
    CraterMatrix X;
    crater_matrix_init(&X, N, P);
    double y_reg[500];
    int64_t y_cls[500];
    for (size_t i = 0u; i < N; ++i) {
        for (size_t j = 0u; j < P; ++j) {
            X.data[i * P + j] = 10.0 + 3.0 * crater_rng_normal(&rng);
        }
        double signal = 2.5 * (X.data[i * P] - 10.0) -
                        1.5 * (X.data[i * P + 1u] - 10.0) +
                        0.8 * (X.data[i * P + 2u] - 10.0);
        y_reg[i] = signal + 0.5 * crater_rng_normal(&rng);
        y_cls[i] = signal > 0.0 ? 1 : 0;
    }
    /* Inject missing values */
    X.data[5u * P + 1u] = (double)NAN;
    X.data[42u * P + 3u] = (double)NAN;

    /* Stratified 80/20 split */
    size_t n_tr = 0u, n_te = 0u, tr_idx[500], te_idx[500];
    crater_train_test_split_indices(N, 0.2, true, 42u, y_cls, &n_tr, &n_te,
                                    tr_idx, te_idx);
    CraterMatrixView Xv = crater_matrix_as_view(&X);
    CraterMatrix X_tr, X_te;
    crater_matrix_gather_rows(&Xv, tr_idx, n_tr, &X_tr);
    crater_matrix_gather_rows(&Xv, te_idx, n_te, &X_te);

    double y_reg_tr[500], y_reg_te[500], pred_reg[500];
    int64_t y_cls_tr[500], y_cls_te[500], pred_cls[500];
    for (size_t i = 0u; i < n_tr; ++i) {
        y_reg_tr[i] = y_reg[tr_idx[i]];
        y_cls_tr[i] = y_cls[tr_idx[i]];
    }
    for (size_t i = 0u; i < n_te; ++i) {
        y_reg_te[i] = y_reg[te_idx[i]];
        y_cls_te[i] = y_cls[te_idx[i]];
    }

    /* Pipeline: SimpleImputer(mean) -> StandardScaler */
    CraterSimpleImputer imp;
    crater_simple_imputer_init(&imp, CRATER_IMPUTE_MEAN, 0.0);
    CraterStandardScaler sc;
    crater_standard_scaler_init(&sc, true, true);
    CraterPipeline pipe;
    crater_pipeline_init(&pipe);
    crater_pipeline_add_step(&pipe, CRATER_STEP_SIMPLE_IMPUTER, &imp);
    crater_pipeline_add_step(&pipe, CRATER_STEP_STANDARD_SCALER, &sc);

    CraterMatrixView Vtr = crater_matrix_as_view(&X_tr);
    CraterMatrixView Vte = crater_matrix_as_view(&X_te);
    CraterMatrix X_tr_s, X_te_s;
    crater_pipeline_fit_transform(&pipe, &Vtr, &X_tr_s);
    crater_pipeline_transform(&pipe, &Vte, &X_te_s);

    CraterMatrixView Vtr_s = crater_matrix_as_view(&X_tr_s);
    CraterMatrixView Vte_s = crater_matrix_as_view(&X_te_s);

    /* Ridge Regression + binary serialization round-trip */
    CraterRidge ridge;
    crater_ridge_init(&ridge, 1.0, true);
    crater_ridge_fit(&ridge, &Vtr_s, y_reg_tr, NULL);

    CraterWriter w;
    crater_writer_init(&w);
    crater_ridge_save(&ridge, &w);
    CraterReader r;
    crater_reader_init(&r, w.data, w.len);
    CraterRidge ridge_loaded;
    crater_ridge_init(&ridge_loaded, 0.0, false);
    crater_ridge_load(&ridge_loaded, &r);
    crater_ridge_predict(&ridge_loaded, &Vte_s, pred_reg);
    printf("Ridge (reloaded from %zu bytes, CRC32 verified): R2 = %.4f, RMSE = %.4f\n",
           w.len, crater_r2_score(y_reg_te, pred_reg, n_te),
           crater_rmse(y_reg_te, pred_reg, n_te));

    /* Logistic Regression */
    CraterLogisticRegression lr;
    crater_logistic_init(&lr, 1.0, true, 200u, 1e-5);
    crater_logistic_fit(&lr, &Vtr_s, y_cls_tr, NULL);
    crater_logistic_predict(&lr, &Vte_s, pred_cls);
    printf("LogisticRegression: Accuracy = %.4f, F1 = %.4f\n",
           crater_accuracy_score(y_cls_te, pred_cls, n_te),
           crater_f1_score(y_cls_te, pred_cls, n_te, CRATER_AVG_BINARY, 1));

    crater_writer_destroy(&w);
    crater_ridge_destroy(&ridge);
    crater_ridge_destroy(&ridge_loaded);
    crater_logistic_destroy(&lr);
    crater_pipeline_destroy(&pipe);
    crater_simple_imputer_destroy(&imp);
    crater_standard_scaler_destroy(&sc);
    crater_matrix_destroy(&X);
    crater_matrix_destroy(&X_tr);
    crater_matrix_destroy(&X_te);
    crater_matrix_destroy(&X_tr_s);
    crater_matrix_destroy(&X_te_s);
    return 0;
}
