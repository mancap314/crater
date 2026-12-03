#include "crater/crater.h"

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
        if (fabs(_va - _vb) > (tol)) {                                         \
            fprintf(stderr, "FAIL %s:%d: %.10g vs %.10g (diff=%.3e > %.3e)\n", \
                    __FILE__, __LINE__, _va, _vb, fabs(_va - _vb),             \
                    (double)(tol));                                            \
            exit(1);                                                           \
        }                                                                      \
    } while (0)

static void make_sparse_matrix(size_t n, size_t p, double density,
                               uint64_t seed, CraterMatrix *dense_out,
                               CraterCsrMatrix *csr_out) {
    ASSERT_TRUE(crater_matrix_zeros(dense_out, n, p) == CRATER_OK);
    CraterRng rng;
    crater_rng_seed(&rng, seed);
    for (size_t i = 0u; i < n; ++i) {
        for (size_t j = 0u; j < p; ++j) {
            if (crater_rng_uniform(&rng) < density) {
                dense_out->data[i * dense_out->stride + j] =
                    crater_rng_normal(&rng);
            }
        }
    }
    CraterMatrixView V = crater_matrix_as_view(dense_out);
    ASSERT_TRUE(crater_csr_from_dense(&V, 0.0, csr_out) == CRATER_OK);
}

static void test_csr_blas_and_conversions(void) {
    CraterMatrix D, D2;
    CraterCsrMatrix A, AT;
    make_sparse_matrix(300u, 120u, 0.2, 101u, &D, &A);
    ASSERT_TRUE(crater_csr_validate(&A) == CRATER_OK);

    /* Round-trip to dense */
    ASSERT_TRUE(crater_csr_to_dense(&A, &D2) == CRATER_OK);
    for (size_t i = 0u; i < D.n_rows; ++i) {
        for (size_t j = 0u; j < D.n_cols; ++j) {
            ASSERT_NEAR(D.data[i * D.stride + j], D2.data[i * D2.stride + j],
                        1e-12);
        }
    }

    /* Transpose */
    ASSERT_TRUE(crater_csr_transpose(&A, &AT) == CRATER_OK);
    ASSERT_TRUE(AT.n_rows == D.n_cols && AT.n_cols == D.n_rows &&
                AT.nnz == A.nnz);

    /* dgemv & dgemv_t parity (also hits parallel + AVX2 path with nnz ~ 7200,
     * plus test a bigger one for >16384 nnz) */
    CraterRng rng;
    crater_rng_seed(&rng, 202u);
    double x[120], y_csr[300], y_dense[300];
    double v[300], z_csr[120], z_dense[120];
    for (size_t j = 0u; j < 120u; ++j) {
        x[j] = crater_rng_normal(&rng);
    }
    for (size_t i = 0u; i < 300u; ++i) {
        v[i] = crater_rng_normal(&rng);
    }
    ASSERT_TRUE(crater_csr_dgemv(1.5, &A, x, 0.0, y_csr) == CRATER_OK);
    crater_dgemv(false, 300u, 120u, 1.5, D.data, D.stride, x, 0.0, y_dense);
    for (size_t i = 0u; i < 300u; ++i) {
        ASSERT_NEAR(y_csr[i], y_dense[i], 1e-10);
    }

    ASSERT_TRUE(crater_csr_dgemv_t(2.0, &A, v, 0.0, z_csr) == CRATER_OK);
    crater_dgemv(true, 300u, 120u, 2.0, D.data, D.stride, v, 0.0, z_dense);
    for (size_t j = 0u; j < 120u; ++j) {
        ASSERT_NEAR(z_csr[j], z_dense[j], 1e-10);
    }

    /* dgemm_dense & dgemm_t_dense */
    size_t k = 12u;
    double *B = (double *)malloc(120u * k * sizeof(double));
    double *C_csr = (double *)malloc(300u * k * sizeof(double));
    double *C_dense = (double *)malloc(300u * k * sizeof(double));
    double *Bt = (double *)malloc(300u * k * sizeof(double));
    double *Ct_csr = (double *)malloc(120u * k * sizeof(double));
    double *Ct_dense = (double *)malloc(120u * k * sizeof(double));
    for (size_t i = 0u; i < 120u * k; ++i) {
        B[i] = crater_rng_normal(&rng);
    }
    for (size_t i = 0u; i < 300u * k; ++i) {
        Bt[i] = crater_rng_normal(&rng);
    }
    ASSERT_TRUE(crater_csr_dgemm_dense(&A, B, k, C_csr) == CRATER_OK);
    crater_dgemm(false, false, 300u, k, 120u, 1.0, D.data, D.stride, B, k, 0.0,
                 C_dense, k);
    for (size_t i = 0u; i < 300u * k; ++i) {
        ASSERT_NEAR(C_csr[i], C_dense[i], 1e-10);
    }

    ASSERT_TRUE(crater_csr_dgemm_t_dense(&A, Bt, k, Ct_csr) == CRATER_OK);
    crater_dgemm(true, false, 120u, k, 300u, 1.0, D.data, D.stride, Bt, k, 0.0,
                 Ct_dense, k);
    for (size_t i = 0u; i < 120u * k; ++i) {
        ASSERT_NEAR(Ct_csr[i], Ct_dense[i], 1e-10);
    }

    free(B);
    free(C_csr);
    free(C_dense);
    free(Bt);
    free(Ct_csr);
    free(Ct_dense);
    crater_matrix_destroy(&D);
    crater_matrix_destroy(&D2);
    crater_csr_destroy(&A);
    crater_csr_destroy(&AT);

    /* Large matrix to exercise parallel CSR dgemv & dgemm */
    CraterMatrix DL;
    CraterCsrMatrix AL;
    make_sparse_matrix(500u, 200u, 0.25, 303u, &DL, &AL);
    double xL[200], yL1[500], yL2[500];
    for (size_t j = 0u; j < 200u; ++j) {
        xL[j] = (double)(j % 7u) - 3.0;
    }
    ASSERT_TRUE(crater_csr_dgemv(1.0, &AL, xL, 0.0, yL1) == CRATER_OK);
    crater_dgemv(false, 500u, 200u, 1.0, DL.data, DL.stride, xL, 0.0, yL2);
    for (size_t i = 0u; i < 500u; ++i) {
        ASSERT_NEAR(yL1[i], yL2[i], 1e-9);
    }
    crater_matrix_destroy(&DL);
    crater_csr_destroy(&AL);
    printf("  [PASS] test_csr_blas_and_conversions\n");
}

static void test_sparse_onehot(void) {
    int64_t X_cat[12] = {10, 1, 20, 2, 10, 3, 30, 1, 20, 2, 30, 3};
    CraterOneHotEncoder enc;
    crater_onehot_encoder_init(&enc, false, true);
    ASSERT_TRUE(crater_onehot_encoder_fit(&enc, X_cat, 6u, 2u) == CRATER_OK);

    CraterMatrix D;
    CraterCsrMatrix S;
    ASSERT_TRUE(crater_onehot_encoder_transform(&enc, X_cat, 6u, 2u, &D) ==
                CRATER_OK);
    ASSERT_TRUE(crater_onehot_encoder_transform_csr(&enc, X_cat, 6u, 2u, &S) ==
                CRATER_OK);
    ASSERT_TRUE(S.nnz == 12u);

    CraterMatrix S_dense;
    ASSERT_TRUE(crater_csr_to_dense(&S, &S_dense) == CRATER_OK);
    for (size_t i = 0u; i < 6u; ++i) {
        for (size_t j = 0u; j < D.n_cols; ++j) {
            ASSERT_NEAR(D.data[i * D.stride + j],
                        S_dense.data[i * S_dense.stride + j], 1e-12);
        }
    }
    crater_matrix_destroy(&D);
    crater_matrix_destroy(&S_dense);
    crater_csr_destroy(&S);
    crater_onehot_encoder_destroy(&enc);
    printf("  [PASS] test_sparse_onehot\n");
}

static void test_sparse_linear_and_svm(void) {
    size_t n = 250u, p = 30u;
    CraterMatrix Xd;
    CraterCsrMatrix Xs;
    make_sparse_matrix(n, p, 0.25, 404u, &Xd, &Xs);
    CraterMatrixView Xv = crater_matrix_as_view(&Xd);

    CraterRng rng;
    crater_rng_seed(&rng, 505u);
    double true_w[30];
    for (size_t j = 0u; j < p; ++j) {
        true_w[j] = (j < 6u) ? (double)((int)j - 2) * 1.5 : 0.0;
    }
    double *y = (double *)malloc(n * sizeof(double));
    double *sw = (double *)malloc(n * sizeof(double));
    int64_t *y_bin = (int64_t *)malloc(n * sizeof(int64_t));
    int64_t *y_mc = (int64_t *)malloc(n * sizeof(int64_t));
    for (size_t i = 0u; i < n; ++i) {
        double s = 1.25;
        for (size_t j = 0u; j < p; ++j) {
            s += Xd.data[i * Xd.stride + j] * true_w[j];
        }
        y[i] = s + 0.2 * crater_rng_normal(&rng);
        sw[i] = 0.5 + 1.5 * crater_rng_uniform(&rng);
        y_bin[i] = (s > 1.25) ? 1 : 0;
        y_mc[i] = (s < 0.0) ? 0 : (s < 2.5 ? 1 : 2);
    }

    /* 1. Ridge dense vs sparse (weighted + intercept) */
    CraterRidge rd, rs;
    crater_ridge_init(&rd, 2.5, true);
    crater_ridge_init(&rs, 2.5, true);
    ASSERT_TRUE(crater_ridge_fit(&rd, &Xv, y, sw) == CRATER_OK);
    ASSERT_TRUE(crater_ridge_fit_csr(&rs, &Xs, y, sw) == CRATER_OK);
    ASSERT_NEAR(rd.intercept, rs.intercept, 1e-6);
    for (size_t j = 0u; j < p; ++j) {
        ASSERT_NEAR(rd.coef[j], rs.coef[j], 1e-6);
    }
    double *pd = (double *)malloc(n * sizeof(double));
    double *ps = (double *)malloc(n * sizeof(double));
    ASSERT_TRUE(crater_ridge_predict(&rd, &Xv, pd) == CRATER_OK);
    ASSERT_TRUE(crater_ridge_predict_csr(&rs, &Xs, ps) == CRATER_OK);
    for (size_t i = 0u; i < n; ++i) {
        ASSERT_NEAR(pd[i], ps[i], 1e-6);
    }
    crater_ridge_destroy(&rd);
    crater_ridge_destroy(&rs);

    /* 2. Lasso dense vs sparse (weighted) */
    CraterLasso ld, ls;
    crater_lasso_init(&ld, 0.1, true, 2000u, 1e-7);
    crater_lasso_init(&ls, 0.1, true, 2000u, 1e-7);
    ASSERT_TRUE(crater_lasso_fit(&ld, &Xv, y, sw) == CRATER_OK);
    ASSERT_TRUE(crater_lasso_fit_csr(&ls, &Xs, y, sw) == CRATER_OK);
    ASSERT_NEAR(ld.intercept, ls.intercept, 1e-4);
    for (size_t j = 0u; j < p; ++j) {
        ASSERT_NEAR(ld.coef[j], ls.coef[j], 1e-4);
    }
    crater_lasso_destroy(&ld);
    crater_lasso_destroy(&ls);

    /* 3. ElasticNet dense vs sparse */
    CraterElasticNet ed, es;
    crater_elasticnet_init(&ed, 0.15, 0.5, true, 2000u, 1e-7);
    crater_elasticnet_init(&es, 0.15, 0.5, true, 2000u, 1e-7);
    ASSERT_TRUE(crater_elasticnet_fit(&ed, &Xv, y, sw) == CRATER_OK);
    ASSERT_TRUE(crater_elasticnet_fit_csr(&es, &Xs, y, sw) == CRATER_OK);
    ASSERT_NEAR(ed.intercept, es.intercept, 1e-4);
    for (size_t j = 0u; j < p; ++j) {
        ASSERT_NEAR(ed.coef[j], es.coef[j], 1e-4);
    }
    crater_elasticnet_destroy(&ed);
    crater_elasticnet_destroy(&es);

    /* 4. Logistic Regression binary & multiclass dense vs sparse */
    CraterLogisticRegression logd, logs;
    crater_logistic_init(&logd, 1.0, true, 300u, 1e-6);
    crater_logistic_init(&logs, 1.0, true, 300u, 1e-6);
    crater_logistic_set_balanced(&logd, true);
    crater_logistic_set_balanced(&logs, true);
    ASSERT_TRUE(crater_logistic_fit(&logd, &Xv, y_bin, sw) == CRATER_OK);
    ASSERT_TRUE(crater_logistic_fit_csr(&logs, &Xs, y_bin, sw) == CRATER_OK);
    ASSERT_NEAR(logd.intercept[0], logs.intercept[0], 1e-4);
    for (size_t j = 0u; j < p; ++j) {
        ASSERT_NEAR(logd.coef[j], logs.coef[j], 1e-4);
    }
    crater_logistic_destroy(&logd);
    crater_logistic_destroy(&logs);

    crater_logistic_init(&logd, 1.0, true, 300u, 1e-6);
    crater_logistic_init(&logs, 1.0, true, 300u, 1e-6);
    ASSERT_TRUE(crater_logistic_fit(&logd, &Xv, y_mc, NULL) == CRATER_OK);
    ASSERT_TRUE(crater_logistic_fit_csr(&logs, &Xs, y_mc, NULL) == CRATER_OK);
    double *pr_d = (double *)malloc(n * 3u * sizeof(double));
    double *pr_s = (double *)malloc(n * 3u * sizeof(double));
    ASSERT_TRUE(crater_logistic_predict_proba(&logd, &Xv, pr_d) == CRATER_OK);
    ASSERT_TRUE(crater_logistic_predict_proba_csr(&logs, &Xs, pr_s) ==
                CRATER_OK);
    for (size_t i = 0u; i < n * 3u; ++i) {
        ASSERT_NEAR(pr_d[i], pr_s[i], 1e-4);
    }
    crater_logistic_destroy(&logd);
    crater_logistic_destroy(&logs);

    /* 5. LinearSVC & LinearSVR dense vs sparse */
    CraterLinearSVC svcd, svcs;
    crater_linear_svc_init(&svcd, 1.0, CRATER_SVM_LOSS_L2, true, 1e-5, 2000u,
                           42u);
    crater_linear_svc_init(&svcs, 1.0, CRATER_SVM_LOSS_L2, true, 1e-5, 2000u,
                           42u);
    ASSERT_TRUE(crater_linear_svc_fit(&svcd, &Xv, y_mc, NULL) == CRATER_OK);
    ASSERT_TRUE(crater_linear_svc_fit_csr(&svcs, &Xs, y_mc, NULL) == CRATER_OK);
    int64_t *ypd = (int64_t *)malloc(n * sizeof(int64_t));
    int64_t *yps = (int64_t *)malloc(n * sizeof(int64_t));
    ASSERT_TRUE(crater_linear_svc_predict(&svcd, &Xv, ypd) == CRATER_OK);
    ASSERT_TRUE(crater_linear_svc_predict_csr(&svcs, &Xs, yps) == CRATER_OK);
    double agree = crater_accuracy_score(yps, ypd, n);
    ASSERT_TRUE(agree >= 0.98);
    crater_linear_svc_destroy(&svcd);
    crater_linear_svc_destroy(&svcs);

    CraterLinearSVR svrd, svrs;
    crater_linear_svr_init(&svrd, 1.0, 0.1, CRATER_SVM_LOSS_L2, true, 1e-5,
                           2000u, 42u);
    crater_linear_svr_init(&svrs, 1.0, 0.1, CRATER_SVM_LOSS_L2, true, 1e-5,
                           2000u, 42u);
    ASSERT_TRUE(crater_linear_svr_fit(&svrd, &Xv, y, NULL) == CRATER_OK);
    ASSERT_TRUE(crater_linear_svr_fit_csr(&svrs, &Xs, y, NULL) == CRATER_OK);
    ASSERT_TRUE(crater_linear_svr_predict(&svrd, &Xv, pd) == CRATER_OK);
    ASSERT_TRUE(crater_linear_svr_predict_csr(&svrs, &Xs, ps) == CRATER_OK);
    ASSERT_TRUE(crater_r2_score(y, ps, n) > 0.85);
    for (size_t i = 0u; i < n; ++i) {
        ASSERT_NEAR(pd[i], ps[i], 1e-2);
    }
    crater_linear_svr_destroy(&svrd);
    crater_linear_svr_destroy(&svrs);

    free(y);
    free(sw);
    free(y_bin);
    free(y_mc);
    free(pd);
    free(ps);
    free(pr_d);
    free(pr_s);
    free(ypd);
    free(yps);
    crater_matrix_destroy(&Xd);
    crater_csr_destroy(&Xs);
    printf("  [PASS] test_sparse_linear_and_svm\n");
}

static void test_naive_bayes(void) {
    /* GaussianNB on 3 well-separated Gaussian blobs */
    size_t n = 180u, p = 4u;
    CraterMatrix X;
    ASSERT_TRUE(crater_matrix_init(&X, n, p) == CRATER_OK);
    int64_t y[180];
    CraterRng rng;
    crater_rng_seed(&rng, 707u);
    for (size_t i = 0u; i < n; ++i) {
        int64_t cls = (int64_t)(i % 3u);
        y[i] = cls * 10;
        double center = (double)cls * 5.0;
        for (size_t j = 0u; j < p; ++j) {
            X.data[i * X.stride + j] = center + 0.5 * crater_rng_normal(&rng);
        }
    }
    CraterMatrixView Xv = crater_matrix_as_view(&X);
    CraterGaussianNB gnb;
    crater_gaussian_nb_init(&gnb, 1e-9);
    ASSERT_TRUE(crater_gaussian_nb_fit(&gnb, &Xv, y, NULL) == CRATER_OK);
    int64_t yp[180];
    double proba[180 * 3];
    ASSERT_TRUE(crater_gaussian_nb_predict(&gnb, &Xv, yp) == CRATER_OK);
    ASSERT_TRUE(crater_gaussian_nb_predict_proba(&gnb, &Xv, proba) == CRATER_OK);
    ASSERT_TRUE(crater_accuracy_score(y, yp, n) >= 0.99);
    for (size_t i = 0u; i < n; ++i) {
        ASSERT_NEAR(proba[3u * i] + proba[3u * i + 1u] + proba[3u * i + 2u],
                    1.0, 1e-12);
    }

    /* Save/load GaussianNB */
    CraterWriter w;
    crater_writer_init(&w);
    ASSERT_TRUE(crater_gaussian_nb_save(&gnb, &w) == CRATER_OK);
    CraterReader r;
    crater_reader_init(&r, w.data, w.len);
    CraterGaussianNB gnb2;
    memset(&gnb2, 0, sizeof(gnb2));
    ASSERT_TRUE(crater_gaussian_nb_load(&gnb2, &r) == CRATER_OK);
    double proba2[180 * 3];
    ASSERT_TRUE(crater_gaussian_nb_predict_proba(&gnb2, &Xv, proba2) ==
                CRATER_OK);
    for (size_t i = 0u; i < n * 3u; ++i) {
        ASSERT_NEAR(proba[i], proba2[i], 1e-12);
    }
    crater_writer_destroy(&w);
    crater_gaussian_nb_destroy(&gnb);
    crater_gaussian_nb_destroy(&gnb2);
    crater_matrix_destroy(&X);

    /* MultinomialNB dense vs sparse CSR on word-count matrix */
    size_t nc = 150u, vocab = 20u;
    CraterMatrix Xc;
    ASSERT_TRUE(crater_matrix_zeros(&Xc, nc, vocab) == CRATER_OK);
    int64_t yc[150];
    for (size_t i = 0u; i < nc; ++i) {
        size_t cls = i % 3u;
        yc[i] = (int64_t)cls;
        for (size_t j = 0u; j < vocab; ++j) {
            bool preferred = (j / 7u == cls);
            if (crater_rng_uniform(&rng) < (preferred ? 0.6 : 0.08)) {
                Xc.data[i * Xc.stride + j] =
                    (double)(1u + (crater_rng_u64(&rng) % 4u));
            }
        }
    }
    CraterMatrixView Xcv = crater_matrix_as_view(&Xc);
    CraterCsrMatrix Xcs;
    ASSERT_TRUE(crater_csr_from_dense(&Xcv, 0.0, &Xcs) == CRATER_OK);

    CraterMultinomialNB mnb_d, mnb_s;
    crater_multinomial_nb_init(&mnb_d, 1.0, true);
    crater_multinomial_nb_init(&mnb_s, 1.0, true);
    ASSERT_TRUE(crater_multinomial_nb_fit(&mnb_d, &Xcv, yc, NULL) == CRATER_OK);
    ASSERT_TRUE(crater_multinomial_nb_fit_csr(&mnb_s, &Xcs, yc, NULL) ==
                CRATER_OK);

    double pm_d[150 * 3], pm_s[150 * 3];
    int64_t ym_d[150], ym_s[150];
    ASSERT_TRUE(crater_multinomial_nb_predict_proba(&mnb_d, &Xcv, pm_d) ==
                CRATER_OK);
    ASSERT_TRUE(crater_multinomial_nb_predict_proba_csr(&mnb_s, &Xcs, pm_s) ==
                CRATER_OK);
    ASSERT_TRUE(crater_multinomial_nb_predict(&mnb_d, &Xcv, ym_d) == CRATER_OK);
    ASSERT_TRUE(crater_multinomial_nb_predict_csr(&mnb_s, &Xcs, ym_s) ==
                CRATER_OK);
    ASSERT_TRUE(crater_accuracy_score(yc, ym_d, nc) >= 0.90);
    for (size_t i = 0u; i < nc * 3u; ++i) {
        ASSERT_NEAR(pm_d[i], pm_s[i], 1e-12);
    }

    /* Reject negative feature values */
    Xc.data[0] = -1.0;
    ASSERT_TRUE(crater_multinomial_nb_fit(&mnb_d, &Xcv, yc, NULL) ==
                CRATER_ERR_INVALID_ARG);
    Xc.data[0] = 0.0;

    /* Save/load MultinomialNB */
    crater_writer_init(&w);
    ASSERT_TRUE(crater_multinomial_nb_save(&mnb_s, &w) == CRATER_OK);
    crater_reader_init(&r, w.data, w.len);
    CraterMultinomialNB mnb2;
    memset(&mnb2, 0, sizeof(mnb2));
    ASSERT_TRUE(crater_multinomial_nb_load(&mnb2, &r) == CRATER_OK);
    ASSERT_TRUE(crater_multinomial_nb_predict_proba_csr(&mnb2, &Xcs, pm_d) ==
                CRATER_OK);
    for (size_t i = 0u; i < nc * 3u; ++i) {
        ASSERT_NEAR(pm_d[i], pm_s[i], 1e-12);
    }

    crater_writer_destroy(&w);
    crater_multinomial_nb_destroy(&mnb_d);
    crater_multinomial_nb_destroy(&mnb_s);
    crater_multinomial_nb_destroy(&mnb2);
    crater_matrix_destroy(&Xc);
    crater_csr_destroy(&Xcs);
    printf("  [PASS] test_naive_bayes\n");
}

static void test_dbscan(void) {
    /* 3 dense clusters of 40 points each + 5 far noise points = 125 points */
    size_t n = 125u, p = 3u;
    CraterMatrix X;
    ASSERT_TRUE(crater_matrix_init(&X, n, p) == CRATER_OK);
    CraterRng rng;
    crater_rng_seed(&rng, 808u);
    double centers[3][3] = {{0.0, 0.0, 0.0}, {10.0, 0.0, 0.0}, {0.0, 10.0, 0.0}};
    for (size_t c = 0u; c < 3u; ++c) {
        for (size_t i = 0u; i < 40u; ++i) {
            size_t idx = c * 40u + i;
            for (size_t j = 0u; j < p; ++j) {
                X.data[idx * X.stride + j] =
                    centers[c][j] + 0.15 * crater_rng_normal(&rng);
            }
        }
    }
    for (size_t i = 120u; i < 125u; ++i) {
        X.data[i * X.stride + 0u] = 50.0 + (double)(i - 120u) * 10.0;
        X.data[i * X.stride + 1u] = 50.0;
        X.data[i * X.stride + 2u] = 50.0;
    }

    CraterMatrixView Xv = crater_matrix_as_view(&X);
    CraterDBSCAN db;
    crater_dbscan_init(&db, 1.0, 5.0, CRATER_DIST_EUCLIDEAN);
    int64_t labels[125];
    ASSERT_TRUE(crater_dbscan_fit_predict(&db, &Xv, NULL, labels) == CRATER_OK);
    ASSERT_TRUE(db.n_clusters == 3u);
    for (size_t i = 0u; i < 40u; ++i) {
        ASSERT_TRUE(labels[i] == 0);
        ASSERT_TRUE(labels[40u + i] == 1);
        ASSERT_TRUE(labels[80u + i] == 2);
    }
    for (size_t i = 120u; i < 125u; ++i) {
        ASSERT_TRUE(labels[i] == -1);
    }
    crater_dbscan_destroy(&db);

    /* Manhattan metric */
    crater_dbscan_init(&db, 1.5, 5.0, CRATER_DIST_MANHATTAN);
    ASSERT_TRUE(crater_dbscan_fit_predict(&db, &Xv, NULL, labels) == CRATER_OK);
    ASSERT_TRUE(db.n_clusters == 3u);
    for (size_t i = 120u; i < 125u; ++i) {
        ASSERT_TRUE(labels[i] == -1);
    }
    crater_dbscan_destroy(&db);

    /* Weighted DBSCAN: high weight on noise point turns it into its own cluster */
    double sw[125];
    for (size_t i = 0u; i < 125u; ++i) {
        sw[i] = 1.0;
    }
    sw[120] = 6.0;
    crater_dbscan_init(&db, 1.0, 5.0, CRATER_DIST_EUCLIDEAN);
    ASSERT_TRUE(crater_dbscan_fit_predict(&db, &Xv, sw, labels) == CRATER_OK);
    ASSERT_TRUE(db.n_clusters == 4u);
    ASSERT_TRUE(labels[120] == 3);
    ASSERT_TRUE(labels[121] == -1);
    crater_dbscan_destroy(&db);
    crater_matrix_destroy(&X);
    printf("  [PASS] test_dbscan\n");
}

static void test_truncated_svd(void) {
    size_t n = 150u, p = 40u, k = 5u;
    CraterMatrix Xd;
    CraterCsrMatrix Xs;
    make_sparse_matrix(n, p, 0.3, 909u, &Xd, &Xs);
    CraterMatrixView Xv = crater_matrix_as_view(&Xd);

    CraterTruncatedSVD td, ts;
    crater_truncated_svd_init(&td, k, 7u, 42u);
    crater_truncated_svd_init(&ts, k, 7u, 42u);

    CraterMatrix Z_d, Z_s, Rec;
    ASSERT_TRUE(crater_truncated_svd_fit_transform(&td, &Xv, &Z_d) == CRATER_OK);
    ASSERT_TRUE(crater_truncated_svd_fit_transform_csr(&ts, &Xs, &Z_s) ==
                CRATER_OK);

    for (size_t c = 0u; c < k; ++c) {
        ASSERT_NEAR(td.singular_values[c], ts.singular_values[c], 1e-4);
        ASSERT_NEAR(td.explained_variance[c], ts.explained_variance[c], 1e-4);
        ASSERT_NEAR(td.explained_variance_ratio[c],
                    ts.explained_variance_ratio[c], 1e-4);
    }
    for (size_t i = 0u; i < n; ++i) {
        for (size_t c = 0u; c < k; ++c) {
            ASSERT_NEAR(Z_d.data[i * Z_d.stride + c],
                        Z_s.data[i * Z_s.stride + c], 1e-3);
        }
    }

    CraterMatrixView Zv = crater_matrix_as_view(&Z_d);
    ASSERT_TRUE(crater_truncated_svd_inverse_transform(&td, &Zv, &Rec) ==
                CRATER_OK);
    ASSERT_TRUE(Rec.n_rows == n && Rec.n_cols == p);

    /* Save/load round-trip */
    CraterWriter w;
    crater_writer_init(&w);
    ASSERT_TRUE(crater_truncated_svd_save(&ts, &w) == CRATER_OK);
    CraterReader r;
    crater_reader_init(&r, w.data, w.len);
    CraterTruncatedSVD ts2;
    memset(&ts2, 0, sizeof(ts2));
    ASSERT_TRUE(crater_truncated_svd_load(&ts2, &r) == CRATER_OK);
    CraterMatrix Z_s2;
    ASSERT_TRUE(crater_truncated_svd_transform_csr(&ts2, &Xs, &Z_s2) ==
                CRATER_OK);
    for (size_t i = 0u; i < n; ++i) {
        for (size_t c = 0u; c < k; ++c) {
            ASSERT_NEAR(Z_s.data[i * Z_s.stride + c],
                        Z_s2.data[i * Z_s2.stride + c], 1e-12);
        }
    }

    crater_writer_destroy(&w);
    crater_truncated_svd_destroy(&td);
    crater_truncated_svd_destroy(&ts);
    crater_truncated_svd_destroy(&ts2);
    crater_matrix_destroy(&Z_d);
    crater_matrix_destroy(&Z_s);
    crater_matrix_destroy(&Z_s2);
    crater_matrix_destroy(&Rec);
    crater_matrix_destroy(&Xd);
    crater_csr_destroy(&Xs);
    printf("  [PASS] test_truncated_svd\n");
}

static void test_multioutput(void) {
    size_t n = 160u, p = 8u, T = 4u;
    CraterMatrix X, Y;
    ASSERT_TRUE(crater_matrix_init(&X, n, p) == CRATER_OK);
    ASSERT_TRUE(crater_matrix_init(&Y, n, T) == CRATER_OK);
    CraterRng rng;
    crater_rng_seed(&rng, 1010u);
    double W_true[4][8];
    for (size_t t = 0u; t < T; ++t) {
        for (size_t j = 0u; j < p; ++j) {
            W_true[t][j] = crater_rng_normal(&rng);
        }
    }
    double sw[160];
    for (size_t i = 0u; i < n; ++i) {
        sw[i] = 0.5 + crater_rng_uniform(&rng);
        for (size_t j = 0u; j < p; ++j) {
            X.data[i * X.stride + j] = crater_rng_normal(&rng);
        }
        for (size_t t = 0u; t < T; ++t) {
            double v = (double)(t + 1u) * 0.5;
            for (size_t j = 0u; j < p; ++j) {
                v += X.data[i * X.stride + j] * W_true[t][j];
            }
            Y.data[i * Y.stride + t] = v + 0.05 * crater_rng_normal(&rng);
        }
    }

    CraterMatrixView Xv = crater_matrix_as_view(&X);
    CraterMatrixView Yv = crater_matrix_as_view(&Y);

    /* MultiOutputLinear (Ridge alpha=1.5) exact parity with per-target Ridge */
    CraterMultiOutputLinear ml;
    crater_multi_linear_init(&ml, 1.5, true);
    ASSERT_TRUE(crater_multi_linear_fit(&ml, &Xv, &Yv, sw) == CRATER_OK);
    CraterMatrix Yhat;
    ASSERT_TRUE(crater_multi_linear_predict(&ml, &Xv, &Yhat) == CRATER_OK);

    for (size_t t = 0u; t < T; ++t) {
        double yt[160], pt[160];
        for (size_t i = 0u; i < n; ++i) {
            yt[i] = Y.data[i * Y.stride + t];
        }
        CraterRidge r1;
        crater_ridge_init(&r1, 1.5, true);
        ASSERT_TRUE(crater_ridge_fit(&r1, &Xv, yt, sw) == CRATER_OK);
        ASSERT_TRUE(crater_ridge_predict(&r1, &Xv, pt) == CRATER_OK);
        ASSERT_NEAR(ml.intercept[t], r1.intercept, 1e-10);
        for (size_t i = 0u; i < n; ++i) {
            ASSERT_NEAR(Yhat.data[i * Yhat.stride + t], pt[i], 1e-10);
        }
        crater_ridge_destroy(&r1);
    }

    /* Save/load MultiOutputLinear */
    CraterWriter w;
    crater_writer_init(&w);
    ASSERT_TRUE(crater_multi_linear_save(&ml, &w) == CRATER_OK);
    CraterReader rd;
    crater_reader_init(&rd, w.data, w.len);
    CraterMultiOutputLinear ml2;
    memset(&ml2, 0, sizeof(ml2));
    ASSERT_TRUE(crater_multi_linear_load(&ml2, &rd) == CRATER_OK);
    CraterMatrix Yhat2;
    ASSERT_TRUE(crater_multi_linear_predict(&ml2, &Xv, &Yhat2) == CRATER_OK);
    for (size_t i = 0u; i < n; ++i) {
        for (size_t t = 0u; t < T; ++t) {
            ASSERT_NEAR(Yhat.data[i * Yhat.stride + t],
                        Yhat2.data[i * Yhat2.stride + t], 1e-12);
        }
    }
    crater_writer_destroy(&w);
    crater_matrix_destroy(&Yhat);
    crater_matrix_destroy(&Yhat2);
    crater_multi_linear_destroy(&ml);
    crater_multi_linear_destroy(&ml2);

    /* Generic parallel CraterMultiOutputRegressor wrapping DecisionTreeRegressor */
    CraterTreeParams tp = {.max_depth = 6u,
                           .min_samples_split = 2u,
                           .min_samples_leaf = 1u,
                           .max_features = 0u,
                           .criterion = CRATER_CRITERION_MSE,
                           .seed = 42u,
                           .class_weight_balanced = false};
    CraterDecisionTreeRegressor dt_tpl;
    crater_dt_reg_init(&dt_tpl, tp);
    CraterMultiOutputRegressor mr;
    crater_multi_reg_init(&mr, CRATER_EST_DT_REG, &dt_tpl);
    ASSERT_TRUE(crater_multi_reg_fit(&mr, &Xv, &Yv, sw) == CRATER_OK);
    ASSERT_TRUE(crater_multi_reg_predict(&mr, &Xv, &Yhat) == CRATER_OK);
    for (size_t t = 0u; t < T; ++t) {
        double yt[160], pt[160];
        for (size_t i = 0u; i < n; ++i) {
            yt[i] = Y.data[i * Y.stride + t];
            pt[i] = Yhat.data[i * Yhat.stride + t];
        }
        ASSERT_TRUE(crater_r2_score(yt, pt, n) > 0.85);
    }

    crater_matrix_destroy(&Yhat);
    crater_multi_reg_destroy(&mr);
    crater_dt_reg_destroy(&dt_tpl);
    crater_matrix_destroy(&X);
    crater_matrix_destroy(&Y);
    printf("  [PASS] test_multioutput\n");
}

int main(void) {
    printf("=== Phase 12 (M4): Sparse CSR, Naive Bayes, DBSCAN, TruncatedSVD, Multi-Output ===\n");
    test_csr_blas_and_conversions();
    test_sparse_onehot();
    test_sparse_linear_and_svm();
    test_naive_bayes();
    test_dbscan();
    test_truncated_svd();
    test_multioutput();
    printf("All Phase 12 tests PASSED!\n");
    return 0;
}
