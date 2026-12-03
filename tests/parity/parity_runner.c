#include "crater/crater.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static double *read_f64_bin(const char *path, size_t *out_n) {
    FILE *fp = fopen(path, "rb");
    if (!fp) {
        fprintf(stderr, "Cannot open %s\n", path);
        return NULL;
    }
    fseek(fp, 0, SEEK_END);
    long sz = ftell(fp);
    fseek(fp, 0, SEEK_SET);
    size_t n = (size_t)sz / sizeof(double);
    double *buf = (double *)malloc(n * sizeof(double) + 8u);
    if (!buf || (n > 0u && fread(buf, sizeof(double), n, fp) != n)) {
        free(buf);
        fclose(fp);
        return NULL;
    }
    fclose(fp);
    *out_n = n;
    return buf;
}

static int64_t *read_i64_bin(const char *path, size_t *out_n) {
    FILE *fp = fopen(path, "rb");
    if (!fp) {
        fprintf(stderr, "Cannot open %s\n", path);
        return NULL;
    }
    fseek(fp, 0, SEEK_END);
    long sz = ftell(fp);
    fseek(fp, 0, SEEK_SET);
    size_t n = (size_t)sz / sizeof(int64_t);
    int64_t *buf = (int64_t *)malloc(n * sizeof(int64_t) + 8u);
    if (!buf || (n > 0u && fread(buf, sizeof(int64_t), n, fp) != n)) {
        free(buf);
        fclose(fp);
        return NULL;
    }
    fclose(fp);
    *out_n = n;
    return buf;
}

static int write_f64_bin(const char *path, const double *buf, size_t n) {
    FILE *fp = fopen(path, "wb");
    if (!fp) {
        return 1;
    }
    if (n > 0u && fwrite(buf, sizeof(double), n, fp) != n) {
        fclose(fp);
        return 1;
    }
    fclose(fp);
    return 0;
}

static int write_i64_bin(const char *path, const int64_t *buf, size_t n) {
    FILE *fp = fopen(path, "wb");
    if (!fp) {
        return 1;
    }
    if (n > 0u && fwrite(buf, sizeof(int64_t), n, fp) != n) {
        fclose(fp);
        return 1;
    }
    fclose(fp);
    return 0;
}

int main(int argc, char **argv) {
    if (argc < 2) {
        fprintf(stderr, "Usage: parity_runner <op> [args...]\n");
        return 1;
    }
    const char *op = argv[1];

    /* Usage: parity_runner <scaler> <X_tr> <n_tr> <d> <X_te> <n_te> <out> */
    if (strcmp(op, "standard_scaler") == 0 || strcmp(op, "minmax_scaler") == 0 ||
        strcmp(op, "robust_scaler") == 0 || strcmp(op, "maxabs_scaler") == 0 ||
        strcmp(op, "normalizer_l2") == 0 || strcmp(op, "imputer_mean") == 0 ||
        strcmp(op, "poly2") == 0) {
        size_t nt = 0u, nte = 0u;
        double *Xtr_d = read_f64_bin(argv[2], &nt);
        size_t n_tr = (size_t)strtoull(argv[3], NULL, 10);
        size_t d = (size_t)strtoull(argv[4], NULL, 10);
        double *Xte_d = read_f64_bin(argv[5], &nte);
        size_t n_te = (size_t)strtoull(argv[6], NULL, 10);
        const char *out_p = argv[7];
        CraterMatrixView Vtr = crater_matrix_view_make(Xtr_d, n_tr, d, d);
        CraterMatrixView Vte = crater_matrix_view_make(Xte_d, n_te, d, d);
        CraterMatrix Out;
        CraterStatus st = CRATER_OK;
        if (strcmp(op, "standard_scaler") == 0) {
            CraterStandardScaler s;
            crater_standard_scaler_init(&s, true, true);
            st = crater_standard_scaler_fit(&s, &Vtr);
            if (st == CRATER_OK) {
                st = crater_standard_scaler_transform(&s, &Vte, &Out);
            }
            crater_standard_scaler_destroy(&s);
        } else if (strcmp(op, "minmax_scaler") == 0) {
            CraterMinMaxScaler s;
            crater_minmax_scaler_init(&s, 0.0, 1.0);
            st = crater_minmax_scaler_fit(&s, &Vtr);
            if (st == CRATER_OK) {
                st = crater_minmax_scaler_transform(&s, &Vte, &Out);
            }
            crater_minmax_scaler_destroy(&s);
        } else if (strcmp(op, "robust_scaler") == 0) {
            CraterRobustScaler s;
            crater_robust_scaler_init(&s, true, true, 25.0, 75.0);
            st = crater_robust_scaler_fit(&s, &Vtr);
            if (st == CRATER_OK) {
                st = crater_robust_scaler_transform(&s, &Vte, &Out);
            }
            crater_robust_scaler_destroy(&s);
        } else if (strcmp(op, "maxabs_scaler") == 0) {
            CraterMaxAbsScaler s;
            crater_maxabs_scaler_init(&s);
            st = crater_maxabs_scaler_fit(&s, &Vtr);
            if (st == CRATER_OK) {
                st = crater_maxabs_scaler_transform(&s, &Vte, &Out);
            }
            crater_maxabs_scaler_destroy(&s);
        } else if (strcmp(op, "normalizer_l2") == 0) {
            st = crater_normalize(&Vte, CRATER_NORM_L2, &Out);
        } else if (strcmp(op, "imputer_mean") == 0) {
            CraterSimpleImputer s;
            crater_simple_imputer_init(&s, CRATER_IMPUTE_MEAN, 0.0);
            st = crater_simple_imputer_fit(&s, &Vtr);
            if (st == CRATER_OK) {
                st = crater_simple_imputer_transform(&s, &Vte, &Out);
            }
            crater_simple_imputer_destroy(&s);
        } else {
            CraterPolynomialFeatures pf = {2u, false, true};
            st = crater_poly_transform(&pf, &Vte, &Out);
        }
        int rc = (st == CRATER_OK)
                     ? write_f64_bin(out_p, Out.data, Out.n_rows * Out.n_cols)
                     : 2;
        if (st == CRATER_OK) {
            crater_matrix_destroy(&Out);
        }
        free(Xtr_d);
        free(Xte_d);
        return rc;
    }

    /* Regressors: <op> <Xtr> <ytr> <ntr> <d> <Xte> <nte> <out_pred> [out_coef] */
    if (strcmp(op, "ols") == 0 || strcmp(op, "ridge") == 0 ||
        strcmp(op, "lasso") == 0 || strcmp(op, "elasticnet") == 0 ||
        strcmp(op, "linear_svr") == 0 || strcmp(op, "svr_rbf") == 0 ||
        strcmp(op, "dt_reg") == 0 || strcmp(op, "rf_reg") == 0 ||
        strcmp(op, "gbdt_reg") == 0 || strcmp(op, "knn_reg") == 0) {
        size_t tmp = 0u;
        double *Xtr = read_f64_bin(argv[2], &tmp);
        double *ytr = read_f64_bin(argv[3], &tmp);
        size_t n_tr = (size_t)strtoull(argv[4], NULL, 10);
        size_t d = (size_t)strtoull(argv[5], NULL, 10);
        double *Xte = read_f64_bin(argv[6], &tmp);
        size_t n_te = (size_t)strtoull(argv[7], NULL, 10);
        const char *out_p = argv[8];
        CraterMatrixView Vtr = crater_matrix_view_make(Xtr, n_tr, d, d);
        CraterMatrixView Vte = crater_matrix_view_make(Xte, n_te, d, d);
        double *pred = (double *)calloc(n_te, sizeof(double));
        CraterStatus st = CRATER_OK;

        if (strcmp(op, "ols") == 0) {
            CraterLinearRegression m;
            crater_linear_reg_init(&m, true);
            st = crater_linear_reg_fit(&m, &Vtr, ytr, NULL);
            if (st == CRATER_OK) {
                st = crater_linear_reg_predict(&m, &Vte, pred);
            }
            crater_linear_reg_destroy(&m);
        } else if (strcmp(op, "ridge") == 0) {
            CraterRidge m;
            crater_ridge_init(&m, 1.5, true);
            st = crater_ridge_fit(&m, &Vtr, ytr, NULL);
            if (st == CRATER_OK) {
                st = crater_ridge_predict(&m, &Vte, pred);
            }
            crater_ridge_destroy(&m);
        } else if (strcmp(op, "lasso") == 0) {
            CraterLasso m;
            crater_lasso_init(&m, 0.1, true, 2000u, 1e-6);
            st = crater_lasso_fit(&m, &Vtr, ytr, NULL);
            if (st == CRATER_OK) {
                st = crater_lasso_predict(&m, &Vte, pred);
            }
            crater_lasso_destroy(&m);
        } else if (strcmp(op, "elasticnet") == 0) {
            CraterElasticNet m;
            crater_elasticnet_init(&m, 0.1, 0.5, true, 2000u, 1e-6);
            st = crater_elasticnet_fit(&m, &Vtr, ytr, NULL);
            if (st == CRATER_OK) {
                st = crater_elasticnet_predict(&m, &Vte, pred);
            }
            crater_elasticnet_destroy(&m);
        } else if (strcmp(op, "linear_svr") == 0) {
            CraterLinearSVR m;
            crater_linear_svr_init(&m, 1.0, 0.1, CRATER_SVM_LOSS_L2, true, 1e-5,
                                   3000u, 42u);
            st = crater_linear_svr_fit(&m, &Vtr, ytr, NULL);
            if (st == CRATER_OK) {
                st = crater_linear_svr_predict(&m, &Vte, pred);
            }
            crater_linear_svr_destroy(&m);
        } else if (strcmp(op, "svr_rbf") == 0) {
            CraterSVR m;
            crater_svr_init(&m, 2.0, 0.1, CRATER_KERNEL_RBF, -1.0, 0.0, 3, 1e-4,
                            0u);
            st = crater_svr_fit(&m, &Vtr, ytr, NULL);
            if (st == CRATER_OK) {
                st = crater_svr_predict(&m, &Vte, pred);
            }
            crater_svr_destroy(&m);
        } else if (strcmp(op, "dt_reg") == 0) {
            CraterTreeParams tp = {.criterion = CRATER_CRITERION_MSE,
                                   .max_depth = 6u,
                                   .min_samples_split = 2u,
                                   .min_samples_leaf = 5u,
                                   .max_features = 0u,
                                   .seed = 42u};
            CraterDecisionTreeRegressor m;
            crater_dt_reg_init(&m, tp);
            st = crater_dt_reg_fit(&m, &Vtr, ytr, NULL);
            if (st == CRATER_OK) {
                st = crater_dt_reg_predict(&m, &Vte, pred);
            }
            crater_dt_reg_destroy(&m);
        } else if (strcmp(op, "rf_reg") == 0) {
            CraterRFParams rp = {.n_estimators = 50u,
                                 .criterion = CRATER_CRITERION_MSE,
                                 .max_depth = 0u,
                                 .min_samples_split = 2u,
                                 .min_samples_leaf = 1u,
                                 .max_features = 0u,
                                 .bootstrap = true,
                                 .seed = 42u};
            CraterRandomForestRegressor m;
            crater_rf_reg_init(&m, rp);
            st = crater_rf_reg_fit(&m, &Vtr, ytr, NULL);
            if (st == CRATER_OK) {
                st = crater_rf_reg_predict(&m, &Vte, pred);
            }
            crater_rf_reg_destroy(&m);
        } else if (strcmp(op, "gbdt_reg") == 0) {
            CraterHistGBDTParams gp = crater_hist_gbdt_default_params();
            gp.max_iter = 80u;
            gp.max_leaf_nodes = 31u;
            gp.min_samples_leaf = 10u;
            CraterHistGBDTRegressor m;
            crater_hist_gbdt_reg_init(&m, gp);
            st = crater_hist_gbdt_reg_fit(&m, &Vtr, ytr, NULL);
            if (st == CRATER_OK) {
                st = crater_hist_gbdt_reg_predict(&m, &Vte, pred);
            }
            crater_hist_gbdt_reg_destroy(&m);
        } else {
            CraterKNNRegressor m;
            crater_knn_reg_init(&m, 5u, CRATER_DIST_EUCLIDEAN,
                                CRATER_KNN_UNIFORM, CRATER_KNN_AUTO);
            st = crater_knn_reg_fit(&m, &Vtr, ytr);
            if (st == CRATER_OK) {
                st = crater_knn_reg_predict(&m, &Vte, pred);
            }
            crater_knn_reg_destroy(&m);
        }
        int rc = (st == CRATER_OK) ? write_f64_bin(out_p, pred, n_te) : 2;
        free(Xtr);
        free(ytr);
        free(Xte);
        free(pred);
        return rc;
    }

    /* Classifiers: <op> <Xtr> <ytr> <ntr> <d> <Xte> <nte> <out_pred> [out_proba] */
    if (strcmp(op, "logistic") == 0 || strcmp(op, "linear_svc") == 0 ||
        strcmp(op, "svc_rbf") == 0 || strcmp(op, "dt_clf") == 0 ||
        strcmp(op, "rf_clf") == 0 || strcmp(op, "gbdt_clf") == 0 ||
        strcmp(op, "knn_clf") == 0) {
        size_t tmp = 0u;
        double *Xtr = read_f64_bin(argv[2], &tmp);
        int64_t *ytr = read_i64_bin(argv[3], &tmp);
        size_t n_tr = (size_t)strtoull(argv[4], NULL, 10);
        size_t d = (size_t)strtoull(argv[5], NULL, 10);
        double *Xte = read_f64_bin(argv[6], &tmp);
        size_t n_te = (size_t)strtoull(argv[7], NULL, 10);
        const char *out_p = argv[8];
        const char *out_prob = (argc > 9) ? argv[9] : NULL;
        CraterMatrixView Vtr = crater_matrix_view_make(Xtr, n_tr, d, d);
        CraterMatrixView Vte = crater_matrix_view_make(Xte, n_te, d, d);
        int64_t *pred = (int64_t *)calloc(n_te, sizeof(int64_t));
        CraterStatus st = CRATER_OK;

        if (strcmp(op, "logistic") == 0) {
            CraterLogisticRegression m;
            crater_logistic_init(&m, 1.0, true, 300u, 1e-6);
            st = crater_logistic_fit(&m, &Vtr, ytr, NULL);
            if (st == CRATER_OK) {
                st = crater_logistic_predict(&m, &Vte, pred);
            }
            if (st == CRATER_OK && out_prob) {
                double *pr = (double *)malloc(n_te * m.n_classes * sizeof(double));
                st = crater_logistic_predict_proba(&m, &Vte, pr);
                if (st == CRATER_OK) {
                    write_f64_bin(out_prob, pr, n_te * m.n_classes);
                }
                free(pr);
            }
            crater_logistic_destroy(&m);
        } else if (strcmp(op, "linear_svc") == 0) {
            CraterLinearSVC m;
            crater_linear_svc_init(&m, 1.0, CRATER_SVM_LOSS_L2, true, 1e-5,
                                   2000u, 42u);
            st = crater_linear_svc_fit(&m, &Vtr, ytr, NULL);
            if (st == CRATER_OK) {
                st = crater_linear_svc_predict(&m, &Vte, pred);
            }
            crater_linear_svc_destroy(&m);
        } else if (strcmp(op, "svc_rbf") == 0) {
            CraterSVC m;
            crater_svc_init(&m, 1.0, CRATER_KERNEL_RBF, -1.0, 0.0, 3, 1e-4, 0u);
            st = crater_svc_fit(&m, &Vtr, ytr, NULL);
            if (st == CRATER_OK) {
                st = crater_svc_predict(&m, &Vte, pred);
            }
            if (st == CRATER_OK && out_prob && m.n_classes == 2u) {
                double *sc = (double *)malloc(n_te * sizeof(double));
                st = crater_svc_decision_function(&m, &Vte, sc);
                if (st == CRATER_OK) {
                    write_f64_bin(out_prob, sc, n_te);
                }
                free(sc);
            }
            crater_svc_destroy(&m);
        } else if (strcmp(op, "dt_clf") == 0) {
            CraterTreeParams tp = {.criterion = CRATER_CRITERION_GINI,
                                   .max_depth = 6u,
                                   .min_samples_split = 2u,
                                   .min_samples_leaf = 1u,
                                   .max_features = 0u,
                                   .seed = 42u};
            CraterDecisionTreeClassifier m;
            crater_dt_clf_init(&m, tp);
            st = crater_dt_clf_fit(&m, &Vtr, ytr, NULL);
            if (st == CRATER_OK) {
                st = crater_dt_clf_predict(&m, &Vte, pred);
            }
            crater_dt_clf_destroy(&m);
        } else if (strcmp(op, "rf_clf") == 0) {
            CraterRFParams rp = {.n_estimators = 50u,
                                 .criterion = CRATER_CRITERION_GINI,
                                 .max_depth = 0u,
                                 .min_samples_split = 2u,
                                 .min_samples_leaf = 1u,
                                 .max_features = 0u,
                                 .bootstrap = true,
                                 .seed = 42u};
            CraterRandomForestClassifier m;
            crater_rf_clf_init(&m, rp);
            st = crater_rf_clf_fit(&m, &Vtr, ytr, NULL);
            if (st == CRATER_OK) {
                st = crater_rf_clf_predict(&m, &Vte, pred);
            }
            crater_rf_clf_destroy(&m);
        } else if (strcmp(op, "gbdt_clf") == 0) {
            CraterHistGBDTParams gp = crater_hist_gbdt_default_params();
            gp.max_iter = 80u;
            gp.max_leaf_nodes = 31u;
            gp.min_samples_leaf = 10u;
            CraterHistGBDTClassifier m;
            crater_hist_gbdt_clf_init(&m, gp);
            st = crater_hist_gbdt_clf_fit(&m, &Vtr, ytr, NULL);
            if (st == CRATER_OK) {
                st = crater_hist_gbdt_clf_predict(&m, &Vte, pred);
            }
            crater_hist_gbdt_clf_destroy(&m);
        } else {
            CraterKNNClassifier m;
            crater_knn_clf_init(&m, 5u, CRATER_DIST_EUCLIDEAN,
                                CRATER_KNN_UNIFORM, CRATER_KNN_AUTO);
            st = crater_knn_clf_fit(&m, &Vtr, ytr);
            if (st == CRATER_OK) {
                st = crater_knn_clf_predict(&m, &Vte, pred);
            }
            crater_knn_clf_destroy(&m);
        }
        int rc = (st == CRATER_OK) ? write_i64_bin(out_p, pred, n_te) : 2;
        free(Xtr);
        free(ytr);
        free(Xte);
        free(pred);
        return rc;
    }

    /* KMeans: kmeans <X> <n> <d> <k> <out_labels> <out_inertia> */
    if (strcmp(op, "kmeans") == 0) {
        size_t tmp = 0u;
        double *X = read_f64_bin(argv[2], &tmp);
        size_t n = (size_t)strtoull(argv[3], NULL, 10);
        size_t d = (size_t)strtoull(argv[4], NULL, 10);
        size_t k = (size_t)strtoull(argv[5], NULL, 10);
        CraterMatrixView V = crater_matrix_view_make(X, n, d, d);
        int64_t *labels = (int64_t *)calloc(n, sizeof(int64_t));
        CraterKMeans m;
        crater_kmeans_init(&m, k, 10u, 300u, 1e-4, 42u);
        CraterStatus st = crater_kmeans_fit(&m, &V, NULL, labels);
        int rc = 2;
        if (st == CRATER_OK) {
            rc = write_i64_bin(argv[6], labels, n) |
                 write_f64_bin(argv[7], &m.inertia, 1u);
        }
        crater_kmeans_destroy(&m);
        free(X);
        free(labels);
        return rc;
    }

    /* PCA: pca <X> <n> <d> <k> <out_sv> <out_evr> <out_proj> */
    if (strcmp(op, "pca") == 0) {
        size_t tmp = 0u;
        double *X = read_f64_bin(argv[2], &tmp);
        size_t n = (size_t)strtoull(argv[3], NULL, 10);
        size_t d = (size_t)strtoull(argv[4], NULL, 10);
        size_t k = (size_t)strtoull(argv[5], NULL, 10);
        CraterMatrixView V = crater_matrix_view_make(X, n, d, d);
        CraterPCA m;
        crater_pca_init(&m, k, false, CRATER_PCA_FULL, 42u);
        CraterMatrix Z;
        CraterStatus st = crater_pca_fit_transform(&m, &V, &Z);
        int rc = 2;
        if (st == CRATER_OK) {
            rc = write_f64_bin(argv[6], m.singular_values, k) |
                 write_f64_bin(argv[7], m.explained_variance_ratio, k) |
                 write_f64_bin(argv[8], Z.data, n * k);
            crater_matrix_destroy(&Z);
        }
        crater_pca_destroy(&m);
        free(X);
        return rc;
    }

    /* Metrics: metrics <yt_cls> <yp_cls> <yscore> <n> <yt_reg> <yp_reg> <nr> <out> */
    if (strcmp(op, "metrics") == 0) {
        size_t tmp = 0u;
        int64_t *ytc = read_i64_bin(argv[2], &tmp);
        int64_t *ypc = read_i64_bin(argv[3], &tmp);
        double *ysc = read_f64_bin(argv[4], &tmp);
        size_t nc = (size_t)strtoull(argv[5], NULL, 10);
        double *ytr = read_f64_bin(argv[6], &tmp);
        double *ypr = read_f64_bin(argv[7], &tmp);
        size_t nr = (size_t)strtoull(argv[8], NULL, 10);
        double out[9];
        out[0] = crater_accuracy_score(ytc, ypc, nc);
        out[1] = crater_precision_score(ytc, ypc, nc, CRATER_AVG_BINARY, 1);
        out[2] = crater_recall_score(ytc, ypc, nc, CRATER_AVG_BINARY, 1);
        out[3] = crater_f1_score(ytc, ypc, nc, CRATER_AVG_BINARY, 1);
        out[4] = crater_roc_auc_score(ytc, ysc, nc);
        out[5] = crater_mse(ytr, ypr, nr);
        out[6] = crater_mae(ytr, ypr, nr);
        out[7] = crater_r2_score(ytr, ypr, nr);
        out[8] = crater_adjusted_rand_score(ytc, ypc, nc);
        int rc = write_f64_bin(argv[9], out, 9u);
        free(ytc);
        free(ypc);
        free(ysc);
        free(ytr);
        free(ypr);
        return rc;
    }

    fprintf(stderr, "Unknown op: %s\n", op);
    return 1;
}
