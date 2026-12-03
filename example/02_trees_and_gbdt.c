#include "crater/crater.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>

int main(void) {
    printf("=== Crater Example 02: Decision Tree, Random Forest & HistGBDT ===\n\n");
    CraterRng rng;
    crater_rng_seed(&rng, 77u);
    const size_t N = 1000u, P = 8u;
    CraterMatrix X;
    crater_matrix_init(&X, N, P);
    int64_t y[1000], pred[1000];
    for (size_t i = 0u; i < N; ++i) {
        for (size_t j = 0u; j < P; ++j) {
            X.data[i * P + j] = crater_rng_normal(&rng);
        }
        double score = sin(1.5 * X.data[i * P]) +
                       X.data[i * P + 1u] * X.data[i * P + 2u] -
                       0.5 * X.data[i * P + 3u];
        y[i] = score < -0.4 ? 0 : (score > 0.4 ? 2 : 1);
    }

    CraterMatrixView Vtr = crater_matrix_view_make(X.data, 800u, P, P);
    CraterMatrixView Vte = crater_matrix_view_make(X.data + 800u * P, 200u, P, P);

    /* CART Decision Tree */
    CraterTreeParams tp = {.criterion = CRATER_CRITERION_GINI,
                           .max_depth = 8u,
                           .min_samples_split = 2u,
                           .min_samples_leaf = 2u,
                           .max_features = 0u,
                           .seed = 42u};
    CraterDecisionTreeClassifier dt;
    crater_dt_clf_init(&dt, tp);
    crater_dt_clf_fit(&dt, &Vtr, y, NULL);
    crater_dt_clf_predict(&dt, &Vte, pred);
    printf("DecisionTree (depth=8):      Test Accuracy = %.4f\n",
           crater_accuracy_score(y + 800u, pred, 200u));
    crater_dt_clf_destroy(&dt);

    /* Parallel Random Forest */
    CraterRFParams rp = {.n_estimators = 80u,
                         .criterion = CRATER_CRITERION_GINI,
                         .max_depth = 10u,
                         .min_samples_split = 2u,
                         .min_samples_leaf = 1u,
                         .max_features = 0u,
                         .bootstrap = true,
                         .seed = 42u};
    CraterRandomForestClassifier rf;
    crater_rf_clf_init(&rf, rp);
    crater_rf_clf_fit(&rf, &Vtr, y, NULL);
    crater_rf_clf_predict(&rf, &Vte, pred);
    printf("RandomForest (80 trees):     Test Accuracy = %.4f\n",
           crater_accuracy_score(y + 800u, pred, 200u));
    crater_rf_clf_destroy(&rf);

    /* Histogram GBDT (3-class softmax) */
    CraterHistGBDTParams gp = crater_hist_gbdt_default_params();
    gp.max_iter = 80u;
    gp.max_leaf_nodes = 20u;
    gp.min_samples_leaf = 10u;
    CraterHistGBDTClassifier gbdt;
    crater_hist_gbdt_clf_init(&gbdt, gp);
    crater_hist_gbdt_clf_fit(&gbdt, &Vtr, y, NULL);
    crater_hist_gbdt_clf_predict(&gbdt, &Vte, pred);
    printf("HistGBDT (80 iters, 3-cls):  Test Accuracy = %.4f (Macro F1 = %.4f)\n",
           crater_accuracy_score(y + 800u, pred, 200u),
           crater_f1_score(y + 800u, pred, 200u, CRATER_AVG_MACRO, 0));
    crater_hist_gbdt_clf_destroy(&gbdt);

    crater_matrix_destroy(&X);
    return 0;
}
