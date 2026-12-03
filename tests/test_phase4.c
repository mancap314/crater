#include "crater/cluster.h"
#include "crater/decomposition.h"
#include "crater/metrics.h"
#include "crater/neighbors.h"
#include "test_common.h"

#include <math.h>
#include <string.h>

static void test_kmeans(void) {
    CraterRng rng;
    crater_rng_seed(&rng, 707u);
    const size_t N = 300u, D = 4u, K = 3u;
    const double true_c[3][4] = {
        {0.0, 0.0, 0.0, 0.0},
        {8.0, 0.0, 0.0, 0.0},
        {0.0, 8.0, 0.0, 0.0}
    };
    CraterMatrix X;
    TEST_ASSERT(crater_matrix_init(&X, N, D) == CRATER_OK);
    int64_t y_true[300], labels[300], pred[300];
    for (size_t i = 0u; i < N; ++i) {
        size_t c = i % K;
        y_true[i] = (int64_t)c;
        for (size_t j = 0u; j < D; ++j) {
            X.data[i * D + j] = true_c[c][j] + 0.5 * crater_rng_normal(&rng);
        }
    }
    CraterMatrixView Xv = crater_matrix_as_view(&X);

    CraterKMeans km;
    crater_kmeans_init(&km, K, 5u, 200u, 1e-4, 42u);
    TEST_ASSERT(crater_kmeans_fit(&km, &Xv, NULL, labels) == CRATER_OK);
    TEST_ASSERT_NEAR(crater_adjusted_rand_score(y_true, labels, N), 1.0, 1e-12);
    TEST_ASSERT(crater_silhouette_score(&Xv, labels) > 0.75);
    TEST_ASSERT(crater_kmeans_predict(&km, &Xv, pred) == CRATER_OK);
    for (size_t i = 0u; i < N; ++i) {
        TEST_ASSERT(pred[i] == labels[i]);
    }

    CraterWriter w;
    crater_writer_init(&w);
    TEST_ASSERT(crater_kmeans_save(&km, &w) == CRATER_OK);
    CraterReader rd;
    crater_reader_init(&rd, w.data, w.len);
    CraterKMeans km2;
    crater_kmeans_init(&km2, 1u, 1u, 10u, 1e-4, 0u);
    TEST_ASSERT(crater_kmeans_load(&km2, &rd) == CRATER_OK);
    TEST_ASSERT_NEAR(km2.inertia, km.inertia, 1e-12);
    crater_writer_destroy(&w);
    crater_kmeans_destroy(&km);
    crater_kmeans_destroy(&km2);
    crater_matrix_destroy(&X);
}

static void test_knn_brute_and_kdtree(void) {
    CraterRng rng;
    crater_rng_seed(&rng, 808u);
    const size_t N = 400u, D = 5u;
    CraterMatrix X;
    TEST_ASSERT(crater_matrix_init(&X, N, D) == CRATER_OK);
    int64_t yc[400], pb[400], pk[400];
    double yr[400], prb[400], prk[400];
    for (size_t i = 0u; i < N; ++i) {
        for (size_t j = 0u; j < D; ++j) {
            X.data[i * D + j] = crater_rng_normal(&rng);
        }
        yc[i] = (X.data[i * D] + X.data[i * D + 1u] > 0.0) ? 1 : 0;
        yr[i] = 2.0 * X.data[i * D] - X.data[i * D + 1u];
    }
    CraterMatrixView Xv = crater_matrix_as_view(&X);

    CraterKNNClassifier kb, kk;
    crater_knn_clf_init(&kb, 5u, CRATER_DIST_EUCLIDEAN, CRATER_KNN_DISTANCE,
                        CRATER_KNN_BRUTE);
    crater_knn_clf_init(&kk, 5u, CRATER_DIST_EUCLIDEAN, CRATER_KNN_DISTANCE,
                        CRATER_KNN_KDTREE);
    TEST_ASSERT(crater_knn_clf_fit(&kb, &Xv, yc) == CRATER_OK);
    TEST_ASSERT(crater_knn_clf_fit(&kk, &Xv, yc) == CRATER_OK);
    TEST_ASSERT(crater_knn_clf_predict(&kb, &Xv, pb) == CRATER_OK);
    TEST_ASSERT(crater_knn_clf_predict(&kk, &Xv, pk) == CRATER_OK);
    for (size_t i = 0u; i < N; ++i) {
        TEST_ASSERT(pb[i] == pk[i]);
    }
    crater_knn_clf_destroy(&kb);
    crater_knn_clf_destroy(&kk);

    CraterKNNRegressor rb, rk;
    crater_knn_reg_init(&rb, 5u, CRATER_DIST_EUCLIDEAN, CRATER_KNN_UNIFORM,
                        CRATER_KNN_BRUTE);
    crater_knn_reg_init(&rk, 5u, CRATER_DIST_EUCLIDEAN, CRATER_KNN_UNIFORM,
                        CRATER_KNN_KDTREE);
    TEST_ASSERT(crater_knn_reg_fit(&rb, &Xv, yr) == CRATER_OK);
    TEST_ASSERT(crater_knn_reg_fit(&rk, &Xv, yr) == CRATER_OK);
    TEST_ASSERT(crater_knn_reg_predict(&rb, &Xv, prb) == CRATER_OK);
    TEST_ASSERT(crater_knn_reg_predict(&rk, &Xv, prk) == CRATER_OK);
    for (size_t i = 0u; i < N; ++i) {
        TEST_ASSERT_NEAR(prb[i], prk[i], 1e-12);
    }
    TEST_ASSERT(crater_r2_score(yr, prb, N) > 0.85);
    crater_knn_reg_destroy(&rb);
    crater_knn_reg_destroy(&rk);
    crater_matrix_destroy(&X);
}

static void test_pca_exact_and_randomized(void) {
    CraterRng rng;
    crater_rng_seed(&rng, 909u);
    const size_t N = 200u, D = 10u;
    CraterMatrix X;
    TEST_ASSERT(crater_matrix_init(&X, N, D) == CRATER_OK);
    for (size_t i = 0u; i < N; ++i) {
        double z0 = 5.0 * crater_rng_normal(&rng);
        double z1 = 2.5 * crater_rng_normal(&rng);
        for (size_t j = 0u; j < D; ++j) {
            X.data[i * D + j] = (double)(j + 1u) * 0.2 * z0 +
                                (j % 2u == 0u ? 1.0 : -1.0) * 0.5 * z1 +
                                0.05 * crater_rng_normal(&rng);
        }
    }
    CraterMatrixView Xv = crater_matrix_as_view(&X);

    CraterPCA pca;
    crater_pca_init(&pca, 2u, false, CRATER_PCA_FULL, 42u);
    CraterMatrix Z, Xrec;
    TEST_ASSERT(crater_pca_fit_transform(&pca, &Xv, &Z) == CRATER_OK);
    TEST_ASSERT(pca.explained_variance_ratio[0] + pca.explained_variance_ratio[1] >
                0.995);
    CraterMatrixView Zv = crater_matrix_as_view(&Z);
    TEST_ASSERT(crater_pca_inverse_transform(&pca, &Zv, &Xrec) == CRATER_OK);
    TEST_ASSERT(crater_mse(X.data, Xrec.data, N * D) < 0.01);

    /* Randomized PCA matches exact singular values */
    CraterPCA pca_r;
    crater_pca_init(&pca_r, 2u, false, CRATER_PCA_RANDOMIZED, 42u);
    TEST_ASSERT(crater_pca_fit(&pca_r, &Xv) == CRATER_OK);
    TEST_ASSERT_NEAR(pca_r.singular_values[0], pca.singular_values[0], 1e-4);
    TEST_ASSERT_NEAR(pca_r.singular_values[1], pca.singular_values[1], 1e-4);

    /* Save/load */
    CraterWriter w;
    crater_writer_init(&w);
    TEST_ASSERT(crater_pca_save(&pca, &w) == CRATER_OK);
    CraterReader rd;
    crater_reader_init(&rd, w.data, w.len);
    CraterPCA pca2;
    crater_pca_init(&pca2, 0u, false, CRATER_PCA_FULL, 0u);
    TEST_ASSERT(crater_pca_load(&pca2, &rd) == CRATER_OK);
    TEST_ASSERT_NEAR(pca2.singular_values[0], pca.singular_values[0], 1e-12);

    crater_writer_destroy(&w);
    crater_pca_destroy(&pca);
    crater_pca_destroy(&pca_r);
    crater_pca_destroy(&pca2);
    crater_matrix_destroy(&Z);
    crater_matrix_destroy(&Xrec);
    crater_matrix_destroy(&X);
}

int main(void) {
    printf("Running Phase 4 tests...\n");
    RUN_TEST(test_kmeans);
    RUN_TEST(test_knn_brute_and_kdtree);
    RUN_TEST(test_pca_exact_and_randomized);
    TEST_SUMMARY();
}
