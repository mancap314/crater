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

    /* Weighted Metrics: metrics_w <ytc> <ypc> <wc> <nc> <ytr> <ypr> <wr> <nr> <out> */
    if (strcmp(op, "metrics_w") == 0) {
        size_t tmp = 0u;
        int64_t *ytc = read_i64_bin(argv[2], &tmp);
        int64_t *ypc = read_i64_bin(argv[3], &tmp);
        double *wc = read_f64_bin(argv[4], &tmp);
        size_t nc = (size_t)strtoull(argv[5], NULL, 10);
        double *ytr = read_f64_bin(argv[6], &tmp);
        double *ypr = read_f64_bin(argv[7], &tmp);
        double *wr = read_f64_bin(argv[8], &tmp);
        size_t nr = (size_t)strtoull(argv[9], NULL, 10);
        double out[3];
        out[0] = crater_accuracy_score_weighted(ytc, ypc, wc, nc);
        out[1] = crater_mse_weighted(ytr, ypr, wr, nr);
        out[2] = crater_r2_score_weighted(ytr, ypr, wr, nr);
        int rc = write_f64_bin(argv[10], out, 3u);
        free(ytc);
        free(ypc);
        free(wc);
        free(ytr);
        free(ypr);
        free(wr);
        return rc;
    }

    /* Weighted regression family: reg_w <algo> <Xtr> <ytr> <w> <n> <d> <Xte> <nte> <out> */
    if (strcmp(op, "reg_w") == 0) {
        const char *algo = argv[2];
        size_t tmp = 0u;
        double *Xtr = read_f64_bin(argv[3], &tmp);
        double *ytr = read_f64_bin(argv[4], &tmp);
        double *sw = read_f64_bin(argv[5], &tmp);
        size_t n = (size_t)strtoull(argv[6], NULL, 10);
        size_t d = (size_t)strtoull(argv[7], NULL, 10);
        double *Xte = read_f64_bin(argv[8], &tmp);
        size_t nte = (size_t)strtoull(argv[9], NULL, 10);
        CraterMatrixView Vtr = crater_matrix_view_make(Xtr, n, d, d);
        CraterMatrixView Vte = crater_matrix_view_make(Xte, nte, d, d);
        double *pred = (double *)calloc(nte, sizeof(double));
        CraterStatus st = CRATER_ERR_INVALID_ARG;
        if (strcmp(algo, "ols") == 0) {
            CraterLinearRegression m;
            crater_linear_reg_init(&m, true);
            st = crater_linear_reg_fit(&m, &Vtr, ytr, sw);
            if (st == CRATER_OK) st = crater_linear_reg_predict(&m, &Vte, pred);
            crater_linear_reg_destroy(&m);
        } else if (strcmp(algo, "ridge") == 0) {
            CraterRidge m;
            crater_ridge_init(&m, 1.5, true);
            st = crater_ridge_fit(&m, &Vtr, ytr, sw);
            if (st == CRATER_OK) st = crater_ridge_predict(&m, &Vte, pred);
            crater_ridge_destroy(&m);
        } else if (strcmp(algo, "lasso") == 0) {
            CraterLasso m;
            crater_lasso_init(&m, 0.1, true, 2000u, 1e-6);
            st = crater_lasso_fit(&m, &Vtr, ytr, sw);
            if (st == CRATER_OK) st = crater_lasso_predict(&m, &Vte, pred);
            crater_lasso_destroy(&m);
        } else if (strcmp(algo, "enet") == 0) {
            CraterElasticNet m;
            crater_elasticnet_init(&m, 0.15, 0.5, true, 2000u, 1e-6);
            st = crater_elasticnet_fit(&m, &Vtr, ytr, sw);
            if (st == CRATER_OK) st = crater_elasticnet_predict(&m, &Vte, pred);
            crater_elasticnet_destroy(&m);
        } else if (strcmp(algo, "dt_reg") == 0) {
            CraterTreeParams tp = {.max_depth = 6u,
                                   .min_samples_split = 2u,
                                   .min_samples_leaf = 1u,
                                   .max_features = 0u,
                                   .criterion = CRATER_CRITERION_MSE,
                                   .seed = 42u,
                                   .class_weight_balanced = false};
            CraterDecisionTreeRegressor m;
            crater_dt_reg_init(&m, tp);
            st = crater_dt_reg_fit(&m, &Vtr, ytr, sw);
            if (st == CRATER_OK) st = crater_dt_reg_predict(&m, &Vte, pred);
            crater_dt_reg_destroy(&m);
        } else if (strcmp(algo, "gbdt_reg") == 0) {
            CraterHistGBDTParams gp = crater_hist_gbdt_default_params();
            gp.max_iter = 60u;
            gp.max_leaf_nodes = 15u;
            gp.min_samples_leaf = 10u;
            gp.seed = 42u;
            CraterHistGBDTRegressor m;
            crater_hist_gbdt_reg_init(&m, gp);
            st = crater_hist_gbdt_reg_fit(&m, &Vtr, ytr, sw);
            if (st == CRATER_OK) st = crater_hist_gbdt_reg_predict(&m, &Vte, pred);
            crater_hist_gbdt_reg_destroy(&m);
        } else if (strcmp(algo, "gbdt_mae") == 0 ||
                   strcmp(algo, "gbdt_q80") == 0 ||
                   strcmp(algo, "gbdt_nan") == 0) {
            CraterHistGBDTParams gp = crater_hist_gbdt_default_params();
            gp.max_iter = 80u;
            gp.max_leaf_nodes = 15u;
            gp.min_samples_leaf = 10u;
            gp.seed = 42u;
            if (strcmp(algo, "gbdt_mae") == 0) {
                gp.reg_loss = CRATER_GBDT_LOSS_MAE;
            } else if (strcmp(algo, "gbdt_q80") == 0) {
                gp.reg_loss = CRATER_GBDT_LOSS_QUANTILE;
                gp.quantile_alpha = 0.8;
            }
            CraterHistGBDTRegressor m;
            crater_hist_gbdt_reg_init(&m, gp);
            st = crater_hist_gbdt_reg_fit(&m, &Vtr, ytr, NULL);
            if (st == CRATER_OK) st = crater_hist_gbdt_reg_predict(&m, &Vte, pred);
            crater_hist_gbdt_reg_destroy(&m);
        }
        int rc = (st == CRATER_OK) ? write_f64_bin(argv[10], pred, nte) : 2;
        free(Xtr);
        free(ytr);
        free(sw);
        free(Xte);
        free(pred);
        return rc;
    }

    /* Weighted / Balanced / Platt / NaN / NB classifiers:
     * clf_v1 <algo> <Xtr> <ytr> <w_or_none> <n> <d> <Xte> <nte> <out_y> [out_proba] */
    if (strcmp(op, "clf_v1") == 0) {
        const char *algo = argv[2];
        size_t tmp = 0u;
        double *Xtr = read_f64_bin(argv[3], &tmp);
        int64_t *ytr = read_i64_bin(argv[4], &tmp);
        double *sw =
            (strcmp(argv[5], "none") == 0) ? NULL : read_f64_bin(argv[5], &tmp);
        size_t n = (size_t)strtoull(argv[6], NULL, 10);
        size_t d = (size_t)strtoull(argv[7], NULL, 10);
        double *Xte = read_f64_bin(argv[8], &tmp);
        size_t nte = (size_t)strtoull(argv[9], NULL, 10);
        CraterMatrixView Vtr = crater_matrix_view_make(Xtr, n, d, d);
        CraterMatrixView Vte = crater_matrix_view_make(Xte, nte, d, d);
        int64_t *yp = (int64_t *)calloc(nte, sizeof(int64_t));
        double *proba = NULL;
        size_t n_cls = 0u;
        CraterStatus st = CRATER_ERR_INVALID_ARG;
        if (strcmp(algo, "logistic_w") == 0 ||
            strcmp(algo, "logistic_bal") == 0) {
            CraterLogisticRegression m;
            crater_logistic_init(&m, 1.0, true, 300u, 1e-6);
            if (strcmp(algo, "logistic_bal") == 0) {
                crater_logistic_set_balanced(&m, true);
            }
            st = crater_logistic_fit(&m, &Vtr, ytr, sw);
            if (st == CRATER_OK) {
                n_cls = m.n_classes;
                st = crater_logistic_predict(&m, &Vte, yp);
                if (st == CRATER_OK && argc > 11) {
                    proba = (double *)calloc(nte * n_cls, sizeof(double));
                    st = crater_logistic_predict_proba(&m, &Vte, proba);
                }
            }
            crater_logistic_destroy(&m);
        } else if (strcmp(algo, "linear_svc_w") == 0 ||
                   strcmp(algo, "linear_svc_bal") == 0) {
            CraterLinearSVC m;
            crater_linear_svc_init(&m, 1.0, CRATER_SVM_LOSS_L2, true, 1e-5,
                                   2000u, 42u);
            if (strcmp(algo, "linear_svc_bal") == 0) {
                crater_linear_svc_set_balanced(&m, true);
            }
            st = crater_linear_svc_fit(&m, &Vtr, ytr, sw);
            if (st == CRATER_OK) st = crater_linear_svc_predict(&m, &Vte, yp);
            crater_linear_svc_destroy(&m);
        } else if (strcmp(algo, "svc_rbf_w") == 0 ||
                   strcmp(algo, "svc_platt") == 0) {
            CraterSVC m;
            crater_svc_init(&m, 1.0, CRATER_KERNEL_RBF, -1.0, 0.0, 3, 1e-4,
                            2000u);
            if (strcmp(algo, "svc_platt") == 0) {
                crater_svc_set_probability(&m, true);
            }
            st = crater_svc_fit(&m, &Vtr, ytr, sw);
            if (st == CRATER_OK) {
                n_cls = m.n_classes;
                st = crater_svc_predict(&m, &Vte, yp);
                if (st == CRATER_OK && argc > 11 &&
                    strcmp(algo, "svc_platt") == 0) {
                    proba = (double *)calloc(nte * n_cls, sizeof(double));
                    st = crater_svc_predict_proba(&m, &Vte, proba);
                }
            }
            crater_svc_destroy(&m);
        } else if (strcmp(algo, "dt_clf_w") == 0) {
            CraterTreeParams tp = {.max_depth = 6u,
                                   .min_samples_split = 2u,
                                   .min_samples_leaf = 1u,
                                   .max_features = 0u,
                                   .criterion = CRATER_CRITERION_GINI,
                                   .seed = 42u,
                                   .class_weight_balanced = false};
            CraterDecisionTreeClassifier m;
            crater_dt_clf_init(&m, tp);
            st = crater_dt_clf_fit(&m, &Vtr, ytr, sw);
            if (st == CRATER_OK) st = crater_dt_clf_predict(&m, &Vte, yp);
            crater_dt_clf_destroy(&m);
        } else if (strcmp(algo, "gbdt_clf_nan") == 0) {
            CraterHistGBDTParams gp = crater_hist_gbdt_default_params();
            gp.max_iter = 60u;
            gp.max_leaf_nodes = 15u;
            gp.min_samples_leaf = 10u;
            gp.seed = 42u;
            CraterHistGBDTClassifier m;
            crater_hist_gbdt_clf_init(&m, gp);
            st = crater_hist_gbdt_clf_fit(&m, &Vtr, ytr, NULL);
            if (st == CRATER_OK) st = crater_hist_gbdt_clf_predict(&m, &Vte, yp);
            crater_hist_gbdt_clf_destroy(&m);
        } else if (strcmp(algo, "gaussian_nb") == 0) {
            CraterGaussianNB m;
            crater_gaussian_nb_init(&m, 1e-9);
            st = crater_gaussian_nb_fit(&m, &Vtr, ytr, sw);
            if (st == CRATER_OK) {
                n_cls = m.n_classes;
                st = crater_gaussian_nb_predict(&m, &Vte, yp);
                if (st == CRATER_OK && argc > 11) {
                    proba = (double *)calloc(nte * n_cls, sizeof(double));
                    st = crater_gaussian_nb_predict_proba(&m, &Vte, proba);
                }
            }
            crater_gaussian_nb_destroy(&m);
        } else if (strcmp(algo, "multinomial_nb") == 0 ||
                   strcmp(algo, "multinomial_nb_csr") == 0) {
            CraterMultinomialNB m;
            crater_multinomial_nb_init(&m, 1.0, true);
            if (strcmp(algo, "multinomial_nb_csr") == 0) {
                CraterCsrMatrix Str, Ste;
                st = crater_csr_from_dense(&Vtr, 0.0, &Str);
                if (st == CRATER_OK) st = crater_csr_from_dense(&Vte, 0.0, &Ste);
                if (st == CRATER_OK) {
                    st = crater_multinomial_nb_fit_csr(&m, &Str, ytr, sw);
                    if (st == CRATER_OK) {
                        n_cls = m.n_classes;
                        st = crater_multinomial_nb_predict_csr(&m, &Ste, yp);
                        if (st == CRATER_OK && argc > 11) {
                            proba = (double *)calloc(nte * n_cls, sizeof(double));
                            st = crater_multinomial_nb_predict_proba_csr(
                                &m, &Ste, proba);
                        }
                    }
                }
                crater_csr_destroy(&Str);
                crater_csr_destroy(&Ste);
            } else {
                st = crater_multinomial_nb_fit(&m, &Vtr, ytr, sw);
                if (st == CRATER_OK) {
                    n_cls = m.n_classes;
                    st = crater_multinomial_nb_predict(&m, &Vte, yp);
                    if (st == CRATER_OK && argc > 11) {
                        proba = (double *)calloc(nte * n_cls, sizeof(double));
                        st = crater_multinomial_nb_predict_proba(&m, &Vte, proba);
                    }
                }
            }
            crater_multinomial_nb_destroy(&m);
        } else if (strcmp(algo, "pipeline_ss_log") == 0) {
            CraterStandardScaler sc;
            crater_standard_scaler_init(&sc, true, true);
            CraterLogisticRegression lr;
            crater_logistic_init(&lr, 1.0, true, 300u, 1e-6);
            CraterPipeline pipe;
            crater_pipeline_init(&pipe);
            crater_pipeline_add_step(&pipe, CRATER_STEP_STANDARD_SCALER, &sc);
            crater_pipeline_set_estimator(&pipe, CRATER_EST_LOGISTIC_REG, &lr);
            st = crater_pipeline_fit_clf(&pipe, &Vtr, ytr, NULL);
            if (st == CRATER_OK) {
                n_cls = lr.n_classes;
                st = crater_pipeline_predict_clf(&pipe, &Vte, yp);
                if (st == CRATER_OK && argc > 11) {
                    proba = (double *)calloc(nte * n_cls, sizeof(double));
                    st = crater_pipeline_predict_proba(&pipe, &Vte, proba);
                }
            }
            crater_pipeline_destroy(&pipe);
            crater_standard_scaler_destroy(&sc);
            crater_logistic_destroy(&lr);
        }
        int rc = 2;
        if (st == CRATER_OK) {
            rc = write_i64_bin(argv[10], yp, nte);
            if (proba && argc > 11) {
                rc |= write_f64_bin(argv[11], proba, nte * n_cls);
            }
        }
        free(Xtr);
        free(ytr);
        free(sw);
        free(Xte);
        free(yp);
        free(proba);
        return rc;
    }

    /* Sparse CSR regression & classification:
     * csr_reg <algo> <Xtr> <ytr> <n> <d> <Xte> <nte> <out> */
    if (strcmp(op, "csr_reg") == 0) {
        const char *algo = argv[2];
        size_t tmp = 0u;
        double *Xtr = read_f64_bin(argv[3], &tmp);
        double *ytr = read_f64_bin(argv[4], &tmp);
        size_t n = (size_t)strtoull(argv[5], NULL, 10);
        size_t d = (size_t)strtoull(argv[6], NULL, 10);
        double *Xte = read_f64_bin(argv[7], &tmp);
        size_t nte = (size_t)strtoull(argv[8], NULL, 10);
        CraterMatrixView Vtr = crater_matrix_view_make(Xtr, n, d, d);
        CraterMatrixView Vte = crater_matrix_view_make(Xte, nte, d, d);
        CraterCsrMatrix Str, Ste;
        crater_csr_from_dense(&Vtr, 0.0, &Str);
        crater_csr_from_dense(&Vte, 0.0, &Ste);
        double *pred = (double *)calloc(nte, sizeof(double));
        CraterStatus st = CRATER_ERR_INVALID_ARG;
        if (strcmp(algo, "ridge") == 0) {
            CraterRidge m;
            crater_ridge_init(&m, 1.5, true);
            st = crater_ridge_fit_csr(&m, &Str, ytr, NULL);
            if (st == CRATER_OK) st = crater_ridge_predict_csr(&m, &Ste, pred);
            crater_ridge_destroy(&m);
        } else if (strcmp(algo, "lasso") == 0) {
            CraterLasso m;
            crater_lasso_init(&m, 0.1, true, 2000u, 1e-6);
            st = crater_lasso_fit_csr(&m, &Str, ytr, NULL);
            if (st == CRATER_OK) st = crater_lasso_predict_csr(&m, &Ste, pred);
            crater_lasso_destroy(&m);
        } else if (strcmp(algo, "enet") == 0) {
            CraterElasticNet m;
            crater_elasticnet_init(&m, 0.15, 0.5, true, 2000u, 1e-6);
            st = crater_elasticnet_fit_csr(&m, &Str, ytr, NULL);
            if (st == CRATER_OK)
                st = crater_elasticnet_predict_csr(&m, &Ste, pred);
            crater_elasticnet_destroy(&m);
        } else if (strcmp(algo, "linear_svr") == 0) {
            CraterLinearSVR m;
            crater_linear_svr_init(&m, 1.0, 0.1, CRATER_SVM_LOSS_L2, true, 1e-5,
                                   2000u, 42u);
            st = crater_linear_svr_fit_csr(&m, &Str, ytr, NULL);
            if (st == CRATER_OK)
                st = crater_linear_svr_predict_csr(&m, &Ste, pred);
            crater_linear_svr_destroy(&m);
        }
        int rc = (st == CRATER_OK) ? write_f64_bin(argv[9], pred, nte) : 2;
        crater_csr_destroy(&Str);
        crater_csr_destroy(&Ste);
        free(Xtr);
        free(ytr);
        free(Xte);
        free(pred);
        return rc;
    }

    /* csr_clf <algo> <Xtr> <ytr> <n> <d> <Xte> <nte> <out_y> [out_proba] */
    if (strcmp(op, "csr_clf") == 0) {
        const char *algo = argv[2];
        size_t tmp = 0u;
        double *Xtr = read_f64_bin(argv[3], &tmp);
        int64_t *ytr = read_i64_bin(argv[4], &tmp);
        size_t n = (size_t)strtoull(argv[5], NULL, 10);
        size_t d = (size_t)strtoull(argv[6], NULL, 10);
        double *Xte = read_f64_bin(argv[7], &tmp);
        size_t nte = (size_t)strtoull(argv[8], NULL, 10);
        CraterMatrixView Vtr = crater_matrix_view_make(Xtr, n, d, d);
        CraterMatrixView Vte = crater_matrix_view_make(Xte, nte, d, d);
        CraterCsrMatrix Str, Ste;
        crater_csr_from_dense(&Vtr, 0.0, &Str);
        crater_csr_from_dense(&Vte, 0.0, &Ste);
        int64_t *yp = (int64_t *)calloc(nte, sizeof(int64_t));
        double *proba = NULL;
        size_t n_cls = 0u;
        CraterStatus st = CRATER_ERR_INVALID_ARG;
        if (strcmp(algo, "logistic") == 0) {
            CraterLogisticRegression m;
            crater_logistic_init(&m, 1.0, true, 300u, 1e-6);
            st = crater_logistic_fit_csr(&m, &Str, ytr, NULL);
            if (st == CRATER_OK) {
                n_cls = m.n_classes;
                st = crater_logistic_predict_csr(&m, &Ste, yp);
                if (st == CRATER_OK && argc > 10) {
                    proba = (double *)calloc(nte * n_cls, sizeof(double));
                    st = crater_logistic_predict_proba_csr(&m, &Ste, proba);
                }
            }
            crater_logistic_destroy(&m);
        } else if (strcmp(algo, "linear_svc") == 0) {
            CraterLinearSVC m;
            crater_linear_svc_init(&m, 1.0, CRATER_SVM_LOSS_L2, true, 1e-5,
                                   2000u, 42u);
            st = crater_linear_svc_fit_csr(&m, &Str, ytr, NULL);
            if (st == CRATER_OK)
                st = crater_linear_svc_predict_csr(&m, &Ste, yp);
            crater_linear_svc_destroy(&m);
        }
        int rc = 2;
        if (st == CRATER_OK) {
            rc = write_i64_bin(argv[9], yp, nte);
            if (proba && argc > 10) {
                rc |= write_f64_bin(argv[10], proba, nte * n_cls);
            }
        }
        crater_csr_destroy(&Str);
        crater_csr_destroy(&Ste);
        free(Xtr);
        free(ytr);
        free(Xte);
        free(yp);
        free(proba);
        return rc;
    }

    /* Weighted KMeans: kmeans_w <X> <w> <n> <d> <k> <out_labels> <out_inertia> */
    if (strcmp(op, "kmeans_w") == 0) {
        size_t tmp = 0u;
        double *X = read_f64_bin(argv[2], &tmp);
        double *sw = read_f64_bin(argv[3], &tmp);
        size_t n = (size_t)strtoull(argv[4], NULL, 10);
        size_t d = (size_t)strtoull(argv[5], NULL, 10);
        size_t k = (size_t)strtoull(argv[6], NULL, 10);
        CraterMatrixView V = crater_matrix_view_make(X, n, d, d);
        int64_t *labels = (int64_t *)calloc(n, sizeof(int64_t));
        CraterKMeans m;
        crater_kmeans_init(&m, k, 10u, 300u, 1e-4, 42u);
        CraterStatus st = crater_kmeans_fit(&m, &V, sw, labels);
        int rc = 2;
        if (st == CRATER_OK) {
            rc = write_i64_bin(argv[7], labels, n) |
                 write_f64_bin(argv[8], &m.inertia, 1u);
        }
        crater_kmeans_destroy(&m);
        free(X);
        free(sw);
        free(labels);
        return rc;
    }

    /* DBSCAN: dbscan <metric> <X> <n> <d> <eps> <min_s> <out_labels> */
    if (strcmp(op, "dbscan") == 0) {
        CraterDistanceMetric metric =
            (strcmp(argv[2], "l1") == 0) ? CRATER_DIST_MANHATTAN
                                         : CRATER_DIST_EUCLIDEAN;
        size_t tmp = 0u;
        double *X = read_f64_bin(argv[3], &tmp);
        size_t n = (size_t)strtoull(argv[4], NULL, 10);
        size_t d = (size_t)strtoull(argv[5], NULL, 10);
        double eps = strtod(argv[6], NULL);
        double min_s = strtod(argv[7], NULL);
        CraterMatrixView V = crater_matrix_view_make(X, n, d, d);
        int64_t *labels = (int64_t *)calloc(n, sizeof(int64_t));
        CraterDBSCAN m;
        crater_dbscan_init(&m, eps, min_s, metric);
        CraterStatus st = crater_dbscan_fit_predict(&m, &V, NULL, labels);
        int rc = (st == CRATER_OK) ? write_i64_bin(argv[8], labels, n) : 2;
        crater_dbscan_destroy(&m);
        free(X);
        free(labels);
        return rc;
    }

    /* TruncatedSVD: tsvd <mode> <X> <n> <d> <k> <out_sv> <out_evr> */
    if (strcmp(op, "tsvd") == 0) {
        bool sparse = (strcmp(argv[2], "csr") == 0);
        size_t tmp = 0u;
        double *X = read_f64_bin(argv[3], &tmp);
        size_t n = (size_t)strtoull(argv[4], NULL, 10);
        size_t d = (size_t)strtoull(argv[5], NULL, 10);
        size_t k = (size_t)strtoull(argv[6], NULL, 10);
        CraterMatrixView V = crater_matrix_view_make(X, n, d, d);
        CraterTruncatedSVD m;
        crater_truncated_svd_init(&m, k, 7u, 42u);
        CraterStatus st;
        if (sparse) {
            CraterCsrMatrix S;
            crater_csr_from_dense(&V, 0.0, &S);
            st = crater_truncated_svd_fit_csr(&m, &S);
            crater_csr_destroy(&S);
        } else {
            st = crater_truncated_svd_fit(&m, &V);
        }
        int rc = 2;
        if (st == CRATER_OK) {
            rc = write_f64_bin(argv[7], m.singular_values, k) |
                 write_f64_bin(argv[8], m.explained_variance_ratio, k);
        }
        crater_truncated_svd_destroy(&m);
        free(X);
        return rc;
    }

    /* Multi-Output Ridge: multi_ridge <Xtr> <Ytr> <n> <d> <t> <Xte> <nte> <out> */
    if (strcmp(op, "multi_ridge") == 0) {
        size_t tmp = 0u;
        double *Xtr = read_f64_bin(argv[2], &tmp);
        double *Ytr = read_f64_bin(argv[3], &tmp);
        size_t n = (size_t)strtoull(argv[4], NULL, 10);
        size_t d = (size_t)strtoull(argv[5], NULL, 10);
        size_t T = (size_t)strtoull(argv[6], NULL, 10);
        double *Xte = read_f64_bin(argv[7], &tmp);
        size_t nte = (size_t)strtoull(argv[8], NULL, 10);
        CraterMatrixView Vx = crater_matrix_view_make(Xtr, n, d, d);
        CraterMatrixView Vy = crater_matrix_view_make(Ytr, n, T, T);
        CraterMatrixView Vte = crater_matrix_view_make(Xte, nte, d, d);
        CraterMultiOutputLinear m;
        crater_multi_linear_init(&m, 1.5, true);
        CraterMatrix Yp;
        memset(&Yp, 0, sizeof(Yp));
        CraterStatus st = crater_multi_linear_fit(&m, &Vx, &Vy, NULL);
        if (st == CRATER_OK) st = crater_multi_linear_predict(&m, &Vte, &Yp);
        int rc = 2;
        if (st == CRATER_OK) {
            double *flat = (double *)malloc(nte * T * sizeof(double));
            for (size_t i = 0u; i < nte; ++i) {
                memcpy(flat + i * T, Yp.data + i * Yp.stride, T * sizeof(double));
            }
            rc = write_f64_bin(argv[9], flat, nte * T);
            free(flat);
            crater_matrix_destroy(&Yp);
        }
        crater_multi_linear_destroy(&m);
        free(Xtr);
        free(Ytr);
        free(Xte);
        return rc;
    }

    /* ColumnTransformer: col_transformer <X> <n> <d> <out> (cols 0,1 Std, cols 2,3 MinMax, col 4 pass) */
    if (strcmp(op, "col_transformer") == 0) {
        size_t tmp = 0u;
        double *X = read_f64_bin(argv[2], &tmp);
        size_t n = (size_t)strtoull(argv[3], NULL, 10);
        size_t d = (size_t)strtoull(argv[4], NULL, 10);
        CraterMatrixView V = crater_matrix_view_make(X, n, d, d);
        CraterStandardScaler ss;
        crater_standard_scaler_init(&ss, true, true);
        CraterMinMaxScaler mm;
        crater_minmax_scaler_init(&mm, 0.0, 1.0);
        CraterColumnTransformer ct;
        crater_col_transformer_init(&ct);
        size_t c0[2] = {0u, 1u}, c1[2] = {2u, 3u}, c2[1] = {4u};
        crater_col_transformer_add(&ct, CRATER_CT_STANDARD_SCALER, &ss, c0, 2u);
        crater_col_transformer_add(&ct, CRATER_CT_MINMAX_SCALER, &mm, c1, 2u);
        crater_col_transformer_add_passthrough(&ct, c2, 1u);
        CraterMatrix Out;
        memset(&Out, 0, sizeof(Out));
        CraterStatus st = crater_col_transformer_fit_transform(&ct, &V, &Out);
        int rc = 2;
        if (st == CRATER_OK) {
            double *flat = (double *)malloc(n * d * sizeof(double));
            for (size_t i = 0u; i < n; ++i) {
                memcpy(flat + i * d, Out.data + i * Out.stride,
                       d * sizeof(double));
            }
            rc = write_f64_bin(argv[5], flat, n * d);
            free(flat);
            crater_matrix_destroy(&Out);
        }
        crater_col_transformer_destroy(&ct);
        crater_standard_scaler_destroy(&ss);
        crater_minmax_scaler_destroy(&mm);
        free(X);
        return rc;
    }

    fprintf(stderr, "Unknown op: %s\n", op);
    return 1;
}
