#include "crater/crater.h"

#include <stdio.h>
#include <stdlib.h>

int main(void) {
    printf("=== Crater Example 03: PCA, k-Means (Elkan) & k-NN (KD-Tree) ===\n\n");
    CraterRng rng;
    crater_rng_seed(&rng, 99u);
    const size_t N = 450u, D = 10u, K = 3u;
    CraterMatrix X;
    crater_matrix_init(&X, N, D);
    int64_t y_true[450], km_labels[450], knn_pred[450];
    for (size_t i = 0u; i < N; ++i) {
        size_t c = i % K;
        y_true[i] = (int64_t)c;
        for (size_t j = 0u; j < D; ++j) {
            double shift = (j == c) ? 5.0 : 0.0;
            X.data[i * D + j] = shift + 0.6 * crater_rng_normal(&rng);
        }
    }
    CraterMatrixView Xv = crater_matrix_as_view(&X);

    /* PCA -> 3 components */
    CraterPCA pca;
    crater_pca_init(&pca, 3u, false, CRATER_PCA_FULL, 42u);
    CraterMatrix Z;
    crater_pca_fit_transform(&pca, &Xv, &Z);
    printf("PCA explained variance ratios: [%.4f, %.4f, %.4f] (sum = %.4f)\n",
           pca.explained_variance_ratio[0], pca.explained_variance_ratio[1],
           pca.explained_variance_ratio[2],
           pca.explained_variance_ratio[0] + pca.explained_variance_ratio[1] +
               pca.explained_variance_ratio[2]);

    /* k-Means on PCA projection */
    CraterMatrixView Zv = crater_matrix_as_view(&Z);
    CraterKMeans km;
    crater_kmeans_init(&km, K, 10u, 200u, 1e-4, 42u);
    crater_kmeans_fit(&km, &Zv, NULL, km_labels);
    printf("KMeans (Elkan, k=3): Inertia = %.2f, ARI = %.4f, Silhouette = %.4f\n",
           km.inertia, crater_adjusted_rand_score(y_true, km_labels, N),
           crater_silhouette_score(&Zv, km_labels));

    /* k-NN (KD-Tree) */
    CraterMatrixView Ztr = crater_matrix_view_make(Z.data, 350u, 3u, 3u);
    CraterMatrixView Zte = crater_matrix_view_make(Z.data + 350u * 3u, 100u, 3u, 3u);
    CraterKNNClassifier knn;
    crater_knn_clf_init(&knn, 5u, CRATER_DIST_EUCLIDEAN, CRATER_KNN_DISTANCE,
                        CRATER_KNN_KDTREE);
    crater_knn_clf_fit(&knn, &Ztr, y_true);
    crater_knn_clf_predict(&knn, &Zte, knn_pred);
    printf("KNN (KD-Tree, k=5):  Test Accuracy = %.4f\n",
           crater_accuracy_score(y_true + 350u, knn_pred, 100u));

    crater_knn_clf_destroy(&knn);
    crater_kmeans_destroy(&km);
    crater_pca_destroy(&pca);
    crater_matrix_destroy(&Z);
    crater_matrix_destroy(&X);
    return 0;
}
