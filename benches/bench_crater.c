#include "crater/crater.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static double *read_f64(const char *path, size_t *out_n) {
    FILE *fp = fopen(path, "rb");
    if (!fp) {
        fprintf(stderr, "Cannot open %s\n", path);
        return NULL;
    }
    fseek(fp, 0, SEEK_END);
    long sz = ftell(fp);
    fseek(fp, 0, SEEK_SET);
    size_t n = (size_t)sz / sizeof(double);
    double *buf = (double *)crater_aligned_alloc(CRATER_SIMD_ALIGN,
                                                 n * sizeof(double) + 64u);
    if (!buf || (n > 0u && fread(buf, sizeof(double), n, fp) != n)) {
        crater_aligned_free(buf);
        fclose(fp);
        return NULL;
    }
    fclose(fp);
    *out_n = n;
    return buf;
}

static int64_t *read_i64(const char *path, size_t *out_n) {
    FILE *fp = fopen(path, "rb");
    if (!fp) {
        fprintf(stderr, "Cannot open %s\n", path);
        return NULL;
    }
    fseek(fp, 0, SEEK_END);
    long sz = ftell(fp);
    fseek(fp, 0, SEEK_SET);
    size_t n = (size_t)sz / sizeof(int64_t);
    int64_t *buf = (int64_t *)crater_aligned_alloc(CRATER_SIMD_ALIGN,
                                                   n * sizeof(int64_t) + 64u);
    if (!buf || (n > 0u && fread(buf, sizeof(int64_t), n, fp) != n)) {
        crater_aligned_free(buf);
        fclose(fp);
        return NULL;
    }
    fclose(fp);
    *out_n = n;
    return buf;
}

static int cmp_dbl(const void *a, const void *b) {
    double da = *(const double *)a;
    double db = *(const double *)b;
    return (da > db) - (da < db);
}

#define BENCH_RUN(N_RUNS, ...)                                                  \
    do {                                                                        \
        double _times[16];                                                      \
        int _nr = (N_RUNS);                                                     \
        if (_nr > 16)                                                           \
            _nr = 16;                                                           \
        /* Warmup */                                                            \
        { __VA_ARGS__; }                                                        \
        for (int _r = 0; _r < _nr; ++_r) {                                      \
            double _t0 = crater_wall_time_sec();                                \
            { __VA_ARGS__; }                                                    \
            _times[_r] = (crater_wall_time_sec() - _t0) * 1000.0;               \
        }                                                                       \
        qsort(_times, (size_t)_nr, sizeof(double), cmp_dbl);                    \
        printf("%.3f %.3f\n", _times[0], _times[_nr / 2]);                      \
    } while (0)

int main(int argc, char **argv) {
    if (argc < 3) {
        fprintf(stderr, "Usage: bench_crater <bench_name> <data_dir> [runs]\n");
        return 1;
    }
    const char *name = argv[1];
    const char *dir = argv[2];
    int runs = argc > 3 ? atoi(argv[3]) : 5;
    char p1[512], p2[512], p3[512];
    size_t tmp = 0u;

    if (strcmp(name, "standard_scaler") == 0) {
        snprintf(p1, sizeof(p1), "%s/scaler_X.bin", dir);
        double *X = read_f64(p1, &tmp);
        CraterMatrixView V = crater_matrix_view_make(X, 50000u, 64u, 64u);
        BENCH_RUN(runs, {
            CraterStandardScaler s;
            CraterMatrix out;
            crater_standard_scaler_init(&s, true, true);
            crater_standard_scaler_fit_transform(&s, &V, &out);
            crater_matrix_destroy(&out);
            crater_standard_scaler_destroy(&s);
        });
        crater_aligned_free(X);
        return 0;
    }

    if (strcmp(name, "ols") == 0 || strcmp(name, "ridge") == 0) {
        snprintf(p1, sizeof(p1), "%s/lin_X.bin", dir);
        snprintf(p2, sizeof(p2), "%s/lin_y.bin", dir);
        double *X = read_f64(p1, &tmp);
        double *y = read_f64(p2, &tmp);
        CraterMatrixView V = crater_matrix_view_make(X, 20000u, 64u, 64u);
        double *pred = (double *)malloc(20000u * sizeof(double));
        if (strcmp(name, "ols") == 0) {
            BENCH_RUN(runs, {
                CraterLinearRegression m;
                crater_linear_reg_init(&m, true);
                crater_linear_reg_fit(&m, &V, y, NULL);
                crater_linear_reg_predict(&m, &V, pred);
                crater_linear_reg_destroy(&m);
            });
        } else {
            BENCH_RUN(runs, {
                CraterRidge m;
                crater_ridge_init(&m, 1.0, true);
                crater_ridge_fit(&m, &V, y, NULL);
                crater_ridge_predict(&m, &V, pred);
                crater_ridge_destroy(&m);
            });
        }
        free(pred);
        crater_aligned_free(X);
        crater_aligned_free(y);
        return 0;
    }

    if (strcmp(name, "lasso") == 0 || strcmp(name, "elasticnet") == 0) {
        snprintf(p1, sizeof(p1), "%s/sparse_X.bin", dir);
        snprintf(p2, sizeof(p2), "%s/sparse_y.bin", dir);
        double *X = read_f64(p1, &tmp);
        double *y = read_f64(p2, &tmp);
        CraterMatrixView V = crater_matrix_view_make(X, 10000u, 64u, 64u);
        double *pred = (double *)malloc(10000u * sizeof(double));
        if (strcmp(name, "lasso") == 0) {
            BENCH_RUN(runs, {
                CraterLasso m;
                crater_lasso_init(&m, 0.05, true, 1000u, 1e-4);
                crater_lasso_fit(&m, &V, y, NULL);
                crater_lasso_predict(&m, &V, pred);
                crater_lasso_destroy(&m);
            });
        } else {
            BENCH_RUN(runs, {
                CraterElasticNet m;
                crater_elasticnet_init(&m, 0.05, 0.5, true, 1000u, 1e-4);
                crater_elasticnet_fit(&m, &V, y, NULL);
                crater_elasticnet_predict(&m, &V, pred);
                crater_elasticnet_destroy(&m);
            });
        }
        free(pred);
        crater_aligned_free(X);
        crater_aligned_free(y);
        return 0;
    }

    if (strcmp(name, "logistic_bin") == 0 || strcmp(name, "linear_svc") == 0) {
        snprintf(p1, sizeof(p1), "%s/clf_bin_X.bin", dir);
        snprintf(p2, sizeof(p2), "%s/clf_bin_y.bin", dir);
        double *X = read_f64(p1, &tmp);
        int64_t *y = read_i64(p2, &tmp);
        CraterMatrixView V = crater_matrix_view_make(X, 20000u, 32u, 32u);
        int64_t *pred = (int64_t *)malloc(20000u * sizeof(int64_t));
        if (strcmp(name, "logistic_bin") == 0) {
            BENCH_RUN(runs, {
                CraterLogisticRegression m;
                crater_logistic_init(&m, 1.0, true, 200u, 1e-4);
                crater_logistic_fit(&m, &V, y, NULL);
                crater_logistic_predict(&m, &V, pred);
                crater_logistic_destroy(&m);
            });
        } else {
            BENCH_RUN(runs, {
                CraterLinearSVC m;
                crater_linear_svc_init(&m, 1.0, CRATER_SVM_LOSS_L2, true, 1e-4,
                                       1000u, 42u);
                crater_linear_svc_fit(&m, &V, y, NULL);
                crater_linear_svc_predict(&m, &V, pred);
                crater_linear_svc_destroy(&m);
            });
        }
        free(pred);
        crater_aligned_free(X);
        crater_aligned_free(y);
        return 0;
    }

    if (strcmp(name, "logistic_multi") == 0) {
        snprintf(p1, sizeof(p1), "%s/clf_m5_X.bin", dir);
        snprintf(p2, sizeof(p2), "%s/clf_m5_y.bin", dir);
        double *X = read_f64(p1, &tmp);
        int64_t *y = read_i64(p2, &tmp);
        CraterMatrixView V = crater_matrix_view_make(X, 15000u, 32u, 32u);
        int64_t *pred = (int64_t *)malloc(15000u * sizeof(int64_t));
        BENCH_RUN(runs, {
            CraterLogisticRegression m;
            crater_logistic_init(&m, 1.0, true, 200u, 1e-4);
            crater_logistic_fit(&m, &V, y, NULL);
            crater_logistic_predict(&m, &V, pred);
            crater_logistic_destroy(&m);
        });
        free(pred);
        crater_aligned_free(X);
        crater_aligned_free(y);
        return 0;
    }

    if (strcmp(name, "svc_rbf") == 0) {
        snprintf(p1, sizeof(p1), "%s/svm_X.bin", dir);
        snprintf(p2, sizeof(p2), "%s/svm_y.bin", dir);
        double *X = read_f64(p1, &tmp);
        int64_t *y = read_i64(p2, &tmp);
        CraterMatrixView V = crater_matrix_view_make(X, 2000u, 20u, 20u);
        int64_t *pred = (int64_t *)malloc(2000u * sizeof(int64_t));
        BENCH_RUN(runs, {
            CraterSVC m;
            crater_svc_init(&m, 1.0, CRATER_KERNEL_RBF, -1.0, 0.0, 3, 1e-3, 0u);
            crater_svc_fit(&m, &V, y, NULL);
            crater_svc_predict(&m, &V, pred);
            crater_svc_destroy(&m);
        });
        free(pred);
        crater_aligned_free(X);
        crater_aligned_free(y);
        return 0;
    }

    if (strcmp(name, "dt_clf") == 0 || strcmp(name, "gbdt_clf") == 0) {
        snprintf(p1, sizeof(p1), "%s/tree_X.bin", dir);
        snprintf(p2, sizeof(p2), "%s/tree_y.bin", dir);
        double *X = read_f64(p1, &tmp);
        int64_t *y = read_i64(p2, &tmp);
        CraterMatrixView V = crater_matrix_view_make(X, 20000u, 20u, 20u);
        int64_t *pred = (int64_t *)malloc(20000u * sizeof(int64_t));
        if (strcmp(name, "dt_clf") == 0) {
            BENCH_RUN(runs, {
                CraterTreeParams tp = {.criterion = CRATER_CRITERION_GINI,
                                       .max_depth = 10u,
                                       .min_samples_split = 2u,
                                       .min_samples_leaf = 1u,
                                       .max_features = 0u,
                                       .seed = 42u};
                CraterDecisionTreeClassifier m;
                crater_dt_clf_init(&m, tp);
                crater_dt_clf_fit(&m, &V, y, NULL);
                crater_dt_clf_predict(&m, &V, pred);
                crater_dt_clf_destroy(&m);
            });
        } else {
            BENCH_RUN(runs, {
                CraterHistGBDTParams gp = crater_hist_gbdt_default_params();
                gp.max_iter = 100u;
                gp.max_leaf_nodes = 31u;
                gp.min_samples_leaf = 20u;
                CraterHistGBDTClassifier m;
                crater_hist_gbdt_clf_init(&m, gp);
                crater_hist_gbdt_clf_fit(&m, &V, y, NULL);
                crater_hist_gbdt_clf_predict(&m, &V, pred);
                crater_hist_gbdt_clf_destroy(&m);
            });
        }
        free(pred);
        crater_aligned_free(X);
        crater_aligned_free(y);
        return 0;
    }

    if (strcmp(name, "rf_clf") == 0) {
        snprintf(p1, sizeof(p1), "%s/rf_X.bin", dir);
        snprintf(p2, sizeof(p2), "%s/rf_y.bin", dir);
        double *X = read_f64(p1, &tmp);
        int64_t *y = read_i64(p2, &tmp);
        CraterMatrixView V = crater_matrix_view_make(X, 10000u, 20u, 20u);
        int64_t *pred = (int64_t *)malloc(10000u * sizeof(int64_t));
        BENCH_RUN(runs, {
            CraterRFParams rp = {.n_estimators = 50u,
                                 .criterion = CRATER_CRITERION_GINI,
                                 .max_depth = 10u,
                                 .min_samples_split = 2u,
                                 .min_samples_leaf = 1u,
                                 .max_features = 0u,
                                 .bootstrap = true,
                                 .seed = 42u};
            CraterRandomForestClassifier m;
            crater_rf_clf_init(&m, rp);
            crater_rf_clf_fit(&m, &V, y, NULL);
            crater_rf_clf_predict(&m, &V, pred);
            crater_rf_clf_destroy(&m);
        });
        free(pred);
        crater_aligned_free(X);
        crater_aligned_free(y);
        return 0;
    }

    if (strcmp(name, "gbdt_reg") == 0) {
        snprintf(p1, sizeof(p1), "%s/tree_X.bin", dir);
        snprintf(p2, sizeof(p2), "%s/tree_yr.bin", dir);
        double *X = read_f64(p1, &tmp);
        double *y = read_f64(p2, &tmp);
        CraterMatrixView V = crater_matrix_view_make(X, 20000u, 20u, 20u);
        double *pred = (double *)malloc(20000u * sizeof(double));
        BENCH_RUN(runs, {
            CraterHistGBDTParams gp = crater_hist_gbdt_default_params();
            gp.max_iter = 100u;
            gp.max_leaf_nodes = 31u;
            gp.min_samples_leaf = 20u;
            CraterHistGBDTRegressor m;
            crater_hist_gbdt_reg_init(&m, gp);
            crater_hist_gbdt_reg_fit(&m, &V, y, NULL);
            crater_hist_gbdt_reg_predict(&m, &V, pred);
            crater_hist_gbdt_reg_destroy(&m);
        });
        free(pred);
        crater_aligned_free(X);
        crater_aligned_free(y);
        return 0;
    }

    if (strcmp(name, "kmeans") == 0) {
        snprintf(p1, sizeof(p1), "%s/km_X.bin", dir);
        double *X = read_f64(p1, &tmp);
        CraterMatrixView V = crater_matrix_view_make(X, 20000u, 32u, 32u);
        int64_t *lbl = (int64_t *)malloc(20000u * sizeof(int64_t));
        BENCH_RUN(runs, {
            CraterKMeans m;
            crater_kmeans_init(&m, 8u, 5u, 100u, 1e-4, 42u);
            crater_kmeans_fit(&m, &V, NULL, lbl);
            crater_kmeans_destroy(&m);
        });
        free(lbl);
        crater_aligned_free(X);
        return 0;
    }

    if (strcmp(name, "knn_clf") == 0) {
        snprintf(p1, sizeof(p1), "%s/knn_Xtr.bin", dir);
        snprintf(p2, sizeof(p2), "%s/knn_ytr.bin", dir);
        snprintf(p3, sizeof(p3), "%s/knn_Xte.bin", dir);
        double *Xtr = read_f64(p1, &tmp);
        int64_t *ytr = read_i64(p2, &tmp);
        double *Xte = read_f64(p3, &tmp);
        CraterMatrixView Vtr = crater_matrix_view_make(Xtr, 5000u, 20u, 20u);
        CraterMatrixView Vte = crater_matrix_view_make(Xte, 1000u, 20u, 20u);
        int64_t *pred = (int64_t *)malloc(1000u * sizeof(int64_t));
        BENCH_RUN(runs, {
            CraterKNNClassifier m;
            crater_knn_clf_init(&m, 5u, CRATER_DIST_EUCLIDEAN,
                                CRATER_KNN_UNIFORM, CRATER_KNN_BRUTE);
            crater_knn_clf_fit(&m, &Vtr, ytr);
            crater_knn_clf_predict(&m, &Vte, pred);
            crater_knn_clf_destroy(&m);
        });
        free(pred);
        crater_aligned_free(Xtr);
        crater_aligned_free(ytr);
        crater_aligned_free(Xte);
        return 0;
    }

    if (strcmp(name, "pca") == 0) {
        snprintf(p1, sizeof(p1), "%s/lin_X.bin", dir);
        double *X = read_f64(p1, &tmp);
        CraterMatrixView V = crater_matrix_view_make(X, 20000u, 64u, 64u);
        BENCH_RUN(runs, {
            CraterPCA m;
            CraterMatrix Z;
            crater_pca_init(&m, 10u, false, CRATER_PCA_FULL, 42u);
            crater_pca_fit_transform(&m, &V, &Z);
            crater_matrix_destroy(&Z);
            crater_pca_destroy(&m);
        });
        crater_aligned_free(X);
        return 0;
    }

    if (strcmp(name, "gaussian_nb") == 0) {
        snprintf(p1, sizeof(p1), "%s/clf_m5_X.bin", dir);
        snprintf(p2, sizeof(p2), "%s/clf_m5_y.bin", dir);
        double *X = read_f64(p1, &tmp);
        int64_t *y = read_i64(p2, &tmp);
        CraterMatrixView V = crater_matrix_view_make(X, 15000u, 32u, 32u);
        int64_t *pred = (int64_t *)malloc(15000u * sizeof(int64_t));
        BENCH_RUN(runs, {
            CraterGaussianNB m;
            crater_gaussian_nb_init(&m, 1e-9);
            crater_gaussian_nb_fit(&m, &V, y, NULL);
            crater_gaussian_nb_predict(&m, &V, pred);
            crater_gaussian_nb_destroy(&m);
        });
        free(pred);
        crater_aligned_free(X);
        crater_aligned_free(y);
        return 0;
    }

    if (strcmp(name, "dbscan") == 0) {
        snprintf(p1, sizeof(p1), "%s/db_X.bin", dir);
        double *X = read_f64(p1, &tmp);
        CraterMatrixView V = crater_matrix_view_make(X, 5000u, 8u, 8u);
        int64_t *lbl = (int64_t *)malloc(5000u * sizeof(int64_t));
        BENCH_RUN(runs, {
            CraterDBSCAN m;
            crater_dbscan_init(&m, 1.8, 10.0, CRATER_DIST_EUCLIDEAN);
            crater_dbscan_fit_predict(&m, &V, NULL, lbl);
            crater_dbscan_destroy(&m);
        });
        free(lbl);
        crater_aligned_free(X);
        return 0;
    }

    if (strcmp(name, "ridge_csr") == 0 || strcmp(name, "logistic_csr") == 0 ||
        strcmp(name, "mnb_csr") == 0 || strcmp(name, "tsvd_csr") == 0) {
        snprintf(p1, sizeof(p1), "%s/csr_indptr.bin", dir);
        snprintf(p2, sizeof(p2), "%s/csr_indices.bin", dir);
        snprintf(p3, sizeof(p3), "%s/csr_data.bin", dir);
        size_t n_indptr = 0u, nnz_i = 0u, nnz_d = 0u;
        int64_t *ip64 = read_i64(p1, &n_indptr);
        int64_t *idx64 = read_i64(p2, &nnz_i);
        double *dat = read_f64(p3, &nnz_d);
        size_t n = n_indptr - 1u;
        size_t p = 500u;
        CraterCsrMatrix S;
        crater_csr_init(&S, n, p, nnz_d);
        for (size_t i = 0u; i <= n; ++i) S.indptr[i] = (size_t)ip64[i];
        for (size_t k = 0u; k < nnz_d; ++k) {
            S.indices[k] = (uint32_t)idx64[k];
            S.data[k] = dat[k];
        }
        crater_aligned_free(ip64);
        crater_aligned_free(idx64);
        crater_aligned_free(dat);

        if (strcmp(name, "ridge_csr") == 0) {
            snprintf(p1, sizeof(p1), "%s/csr_yreg.bin", dir);
            double *y = read_f64(p1, &tmp);
            double *pred = (double *)malloc(n * sizeof(double));
            BENCH_RUN(runs, {
                CraterRidge m;
                crater_ridge_init(&m, 1.0, true);
                crater_ridge_fit_csr(&m, &S, y, NULL);
                crater_ridge_predict_csr(&m, &S, pred);
                crater_ridge_destroy(&m);
            });
            free(pred);
            crater_aligned_free(y);
        } else if (strcmp(name, "logistic_csr") == 0) {
            snprintf(p1, sizeof(p1), "%s/csr_ybin.bin", dir);
            int64_t *y = read_i64(p1, &tmp);
            int64_t *pred = (int64_t *)malloc(n * sizeof(int64_t));
            BENCH_RUN(runs, {
                CraterLogisticRegression m;
                crater_logistic_init(&m, 1.0, true, 100u, 1e-4);
                crater_logistic_fit_csr(&m, &S, y, NULL);
                crater_logistic_predict_csr(&m, &S, pred);
                crater_logistic_destroy(&m);
            });
            free(pred);
            crater_aligned_free(y);
        } else if (strcmp(name, "mnb_csr") == 0) {
            snprintf(p1, sizeof(p1), "%s/csr_ybin.bin", dir);
            int64_t *y = read_i64(p1, &tmp);
            int64_t *pred = (int64_t *)malloc(n * sizeof(int64_t));
            for (size_t k = 0u; k < S.nnz; ++k) S.data[k] = fabs(S.data[k]);
            BENCH_RUN(runs, {
                CraterMultinomialNB m;
                crater_multinomial_nb_init(&m, 1.0, true);
                crater_multinomial_nb_fit_csr(&m, &S, y, NULL);
                crater_multinomial_nb_predict_csr(&m, &S, pred);
                crater_multinomial_nb_destroy(&m);
            });
            free(pred);
            crater_aligned_free(y);
        } else {
            BENCH_RUN(runs, {
                CraterTruncatedSVD m;
                CraterMatrix Z;
                crater_truncated_svd_init(&m, 16u, 5u, 42u);
                crater_truncated_svd_fit_transform_csr(&m, &S, &Z);
                crater_matrix_destroy(&Z);
                crater_truncated_svd_destroy(&m);
            });
        }
        crater_csr_destroy(&S);
        return 0;
    }

    fprintf(stderr, "Unknown benchmark: %s\n", name);
    return 1;
}
