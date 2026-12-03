#include "crater/decomposition.h"
#include "crater/math.h"
#include "crater/thread_pool.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

void crater_pca_init(CraterPCA *m, size_t n_components, bool whiten,
                     CraterPCASolver solver, uint64_t seed) {
    memset(m, 0, sizeof(*m));
    m->n_components_req = n_components;
    m->whiten = whiten;
    m->solver = solver;
    m->seed = seed;
}

void crater_pca_destroy(CraterPCA *m) {
    if (!m) {
        return;
    }
    crater_aligned_free(m->mean);
    crater_aligned_free(m->components);
    crater_aligned_free(m->singular_values);
    crater_aligned_free(m->explained_variance);
    crater_aligned_free(m->explained_variance_ratio);
    memset(m, 0, sizeof(*m));
}

/* Deterministic sign convention: largest magnitude element in each component is positive */
static void svd_flip_components(double *components, size_t k, size_t d) {
    for (size_t c = 0u; c < k; ++c) {
        double *row = components + c * d;
        size_t max_j = 0u;
        double max_abs = fabs(row[0]);
        for (size_t j = 1u; j < d; ++j) {
            double av = fabs(row[j]);
            if (av > max_abs) {
                max_abs = av;
                max_j = j;
            }
        }
        if (row[max_j] < 0.0) {
            crater_dscal(d, -1.0, row);
        }
    }
}

CraterStatus crater_pca_fit(CraterPCA *m, const CraterMatrixView *X) {
    if (!m || !X || !X->data || X->n_rows < 2u || X->n_cols == 0u) {
        return crater_set_last_error(
            CRATER_ERR_INVALID_ARG,
            "crater_pca_fit: requires non-null X with n_rows >= 2 and n_cols >= 1");
    }
    size_t req = m->n_components_req;
    bool whiten = m->whiten;
    CraterPCASolver solver = m->solver;
    uint64_t seed = m->seed;
    crater_pca_destroy(m);
    crater_pca_init(m, req, whiten, solver, seed);

    size_t n = X->n_rows, d = X->n_cols;
    size_t min_nd = n < d ? n : d;
    size_t k = (req == 0u || req > min_nd) ? min_nd : req;

    m->n_samples = n;
    m->n_features = d;
    m->n_components = k;
    m->mean = (double *)crater_aligned_calloc(CRATER_SIMD_ALIGN, d, sizeof(double));
    m->components =
        (double *)crater_aligned_alloc(CRATER_SIMD_ALIGN, k * d * sizeof(double));
    m->singular_values =
        (double *)crater_aligned_alloc(CRATER_SIMD_ALIGN, k * sizeof(double));
    m->explained_variance =
        (double *)crater_aligned_alloc(CRATER_SIMD_ALIGN, k * sizeof(double));
    m->explained_variance_ratio =
        (double *)crater_aligned_alloc(CRATER_SIMD_ALIGN, k * sizeof(double));
    if (!m->mean || !m->components || !m->singular_values ||
        !m->explained_variance || !m->explained_variance_ratio) {
        crater_pca_destroy(m);
        return CRATER_ERR_OOM;
    }

    for (size_t i = 0u; i < n; ++i) {
        crater_daxpy(d, 1.0, X->data + i * X->stride, m->mean);
    }
    crater_dscal(d, 1.0 / (double)n, m->mean);

    CraterPCASolver eff_solver = solver;
    if (eff_solver == CRATER_PCA_AUTO) {
        if ((n > 500u || d > 500u) && (double)k < 0.8 * (double)min_nd &&
            d > 128u) {
            eff_solver = CRATER_PCA_RANDOMIZED;
        } else {
            eff_solver = CRATER_PCA_FULL;
        }
    }

    CraterStatus st = CRATER_OK;
    bool done_nocopy = false;
    if (eff_solver == CRATER_PCA_FULL && n >= d && d <= 512u) {
        /* Zero-copy Gram fast path: Xc^T Xc = X^T X - n * mean * mean^T */
        double *G =
            (double *)crater_aligned_alloc(CRATER_SIMD_ALIGN, d * d * sizeof(double));
        double *V =
            (double *)crater_aligned_alloc(CRATER_SIMD_ALIGN, d * d * sizeof(double));
        double *eig =
            (double *)crater_aligned_alloc(CRATER_SIMD_ALIGN, d * sizeof(double));
        if (G && V && eig) {
            crater_dsyrk(true, d, n, 1.0, X->data, X->stride, 0.0, G, d);
            bool safe = true;
            double dn = (double)n;
            for (size_t j = 0u; j < d; ++j) {
                double shift = dn * m->mean[j] * m->mean[j];
                if (G[j * d + j] > 0.0 && shift > 0.99 * G[j * d + j]) {
                    safe = false;
                    break;
                }
            }
            if (safe) {
                double frob_sq = 0.0;
                for (size_t i = 0u; i < d; ++i) {
                    crater_daxpy(d, -dn * m->mean[i], m->mean, G + i * d);
                    frob_sq += G[i * d + i];
                }
                m->total_variance =
                    frob_sq > 0.0 ? (frob_sq / (double)(n - 1u)) : 0.0;
                st = crater_dsyev_desc(d, G, d, eig, V);
                if (st == CRATER_OK) {
                    for (size_t c = 0u; c < k; ++c) {
                        m->singular_values[c] = eig[c] > 0.0 ? sqrt(eig[c]) : 0.0;
                        for (size_t j = 0u; j < d; ++j) {
                            m->components[c * d + j] = V[j * d + c];
                        }
                    }
                    done_nocopy = true;
                }
            }
        }
        crater_aligned_free(G);
        crater_aligned_free(V);
        crater_aligned_free(eig);
    }

    if (!done_nocopy && st == CRATER_OK) {
        CraterMatrix Xc;
        if (crater_matrix_init(&Xc, n, d) != CRATER_OK) {
            crater_pca_destroy(m);
            return CRATER_ERR_OOM;
        }
        double frob_sq = 0.0;
        for (size_t i = 0u; i < n; ++i) {
            const double *src = X->data + i * X->stride;
            double *dst = Xc.data + i * d;
            for (size_t j = 0u; j < d; ++j) {
                double v = src[j] - m->mean[j];
                dst[j] = v;
                frob_sq += v * v;
            }
        }
        m->total_variance = frob_sq / (double)(n - 1u);

        if (eff_solver == CRATER_PCA_RANDOMIZED) {
            st = crater_rsvd(n, d, Xc.data, d, k, 10u, 4u, seed, NULL,
                             m->singular_values, m->components);
        } else if (n >= d && d <= 512u) {
            double *G = (double *)crater_aligned_alloc(CRATER_SIMD_ALIGN,
                                                       d * d * sizeof(double));
            double *V = (double *)crater_aligned_alloc(CRATER_SIMD_ALIGN,
                                                       d * d * sizeof(double));
            double *eig = (double *)crater_aligned_alloc(CRATER_SIMD_ALIGN,
                                                         d * sizeof(double));
            if (!G || !V || !eig) {
                crater_aligned_free(G);
                crater_aligned_free(V);
                crater_aligned_free(eig);
                crater_matrix_destroy(&Xc);
                crater_pca_destroy(m);
                return CRATER_ERR_OOM;
            }
            crater_dsyrk(true, d, n, 1.0, Xc.data, d, 0.0, G, d);
            st = crater_dsyev_desc(d, G, d, eig, V);
            if (st == CRATER_OK) {
                for (size_t c = 0u; c < k; ++c) {
                    m->singular_values[c] = eig[c] > 0.0 ? sqrt(eig[c]) : 0.0;
                    for (size_t j = 0u; j < d; ++j) {
                        m->components[c * d + j] = V[j * d + c];
                    }
                }
            }
            crater_aligned_free(G);
            crater_aligned_free(V);
            crater_aligned_free(eig);
        } else {
            double *S_full = (double *)crater_aligned_alloc(
                CRATER_SIMD_ALIGN, min_nd * sizeof(double));
            double *Vt_full = (double *)crater_aligned_alloc(
                CRATER_SIMD_ALIGN, min_nd * d * sizeof(double));
            if (!S_full || !Vt_full) {
                crater_aligned_free(S_full);
                crater_aligned_free(Vt_full);
                crater_matrix_destroy(&Xc);
                crater_pca_destroy(m);
                return CRATER_ERR_OOM;
            }
            st = crater_dgesvd_thin(n, d, Xc.data, d, NULL, S_full, Vt_full);
            if (st == CRATER_OK) {
                memcpy(m->singular_values, S_full, k * sizeof(double));
                memcpy(m->components, Vt_full, k * d * sizeof(double));
            }
            crater_aligned_free(S_full);
            crater_aligned_free(Vt_full);
        }
        crater_matrix_destroy(&Xc);
    }

    if (st != CRATER_OK) {
        crater_pca_destroy(m);
        return st;
    }

    svd_flip_components(m->components, k, d);
    for (size_t c = 0u; c < k; ++c) {
        double ev = (m->singular_values[c] * m->singular_values[c]) /
                    (double)(n - 1u);
        m->explained_variance[c] = ev;
        m->explained_variance_ratio[c] =
            m->total_variance > 0.0 ? (ev / m->total_variance) : 0.0;
    }
    m->fitted = true;
    return CRATER_OK;
}

CraterStatus crater_pca_transform(const CraterPCA *m, const CraterMatrixView *X,
                                  CraterMatrix *X_out) {
    if (!m || !X || !X->data || !X_out) {
        return CRATER_ERR_INVALID_ARG;
    }
    if (!m->fitted) {
        return CRATER_ERR_NOT_FITTED;
    }
    if (X->n_cols != m->n_features) {
        return CRATER_ERR_SHAPE;
    }
    size_t n = X->n_rows, d = m->n_features, k = m->n_components;
    CraterStatus st = crater_matrix_init(X_out, n, k);
    if (st != CRATER_OK) {
        return st;
    }
    /* X_out = (X - mean) * components^T = X * components^T - (mean * components^T) */
    crater_dgemm(false, true, n, k, d, 1.0, X->data, X->stride, m->components,
                 d, 0.0, X_out->data, X_out->stride);
    double *mean_proj = (double *)malloc(k * sizeof(double));
    if (!mean_proj) {
        crater_matrix_destroy(X_out);
        return CRATER_ERR_OOM;
    }
    crater_dgemv(false, k, d, 1.0, m->components, d, m->mean, 0.0, mean_proj);
    for (size_t i = 0u; i < n; ++i) {
        double *row = X_out->data + i * X_out->stride;
        for (size_t c = 0u; c < k; ++c) {
            row[c] -= mean_proj[c];
        }
        if (m->whiten) {
            for (size_t c = 0u; c < k; ++c) {
                double s = sqrt(m->explained_variance[c]);
                if (s > 1e-15) {
                    row[c] /= s;
                }
            }
        }
    }
    free(mean_proj);
    return CRATER_OK;
}

CraterStatus crater_pca_fit_transform(CraterPCA *m, const CraterMatrixView *X,
                                      CraterMatrix *X_out) {
    CraterStatus st = crater_pca_fit(m, X);
    if (st != CRATER_OK) {
        return st;
    }
    return crater_pca_transform(m, X, X_out);
}

CraterStatus crater_pca_inverse_transform(const CraterPCA *m,
                                          const CraterMatrixView *X_reduced,
                                          CraterMatrix *X_out) {
    if (!m || !X_reduced || !X_reduced->data || !X_out) {
        return CRATER_ERR_INVALID_ARG;
    }
    if (!m->fitted) {
        return CRATER_ERR_NOT_FITTED;
    }
    if (X_reduced->n_cols != m->n_components) {
        return CRATER_ERR_SHAPE;
    }
    size_t n = X_reduced->n_rows, k = m->n_components, d = m->n_features;
    CraterStatus st = crater_matrix_init(X_out, n, d);
    if (st != CRATER_OK) {
        return st;
    }
    if (m->whiten) {
        CraterMatrix scaled;
        st = crater_matrix_init(&scaled, n, k);
        if (st != CRATER_OK) {
            crater_matrix_destroy(X_out);
            return st;
        }
        for (size_t i = 0u; i < n; ++i) {
            const double *src = X_reduced->data + i * X_reduced->stride;
            double *dst = scaled.data + i * k;
            for (size_t c = 0u; c < k; ++c) {
                dst[c] = src[c] * sqrt(m->explained_variance[c]);
            }
        }
        crater_dgemm(false, false, n, d, k, 1.0, scaled.data, k, m->components,
                     d, 0.0, X_out->data, X_out->stride);
        crater_matrix_destroy(&scaled);
    } else {
        crater_dgemm(false, false, n, d, k, 1.0, X_reduced->data,
                     X_reduced->stride, m->components, d, 0.0, X_out->data,
                     X_out->stride);
    }
    for (size_t i = 0u; i < n; ++i) {
        crater_daxpy(d, 1.0, m->mean, X_out->data + i * X_out->stride);
    }
    return CRATER_OK;
}

CraterStatus crater_pca_save(const CraterPCA *m, CraterWriter *w) {
    if (!m || !w || !m->fitted) {
        return CRATER_ERR_INVALID_ARG;
    }
    crater_writer_begin_model(w, CRATER_MODEL_PCA);
    crater_write_u8(w, m->whiten ? 1u : 0u);
    crater_write_u64(w, (uint64_t)m->n_samples);
    crater_write_u64(w, (uint64_t)m->n_features);
    crater_write_u64(w, (uint64_t)m->n_components);
    crater_write_f64(w, m->total_variance);
    crater_write_f64_array(w, m->mean, m->n_features);
    crater_write_f64_array(w, m->components, m->n_components * m->n_features);
    crater_write_f64_array(w, m->singular_values, m->n_components);
    crater_write_f64_array(w, m->explained_variance, m->n_components);
    crater_write_f64_array(w, m->explained_variance_ratio, m->n_components);
    return crater_writer_finish_model(w);
}

CraterStatus crater_pca_load(CraterPCA *m, CraterReader *r) {
    if (!m || !r) {
        return CRATER_ERR_INVALID_ARG;
    }
    CraterStatus st = crater_reader_verify_model(r, CRATER_MODEL_PCA, NULL);
    if (st != CRATER_OK) {
        return st;
    }
    crater_pca_destroy(m);
    m->whiten = crater_read_u8(r) != 0u;
    m->n_samples = (size_t)crater_read_u64(r);
    m->n_features = (size_t)crater_read_u64(r);
    m->n_components = (size_t)crater_read_u64(r);
    m->n_components_req = m->n_components;
    m->total_variance = crater_read_f64(r);
    size_t n1 = 0u, n2 = 0u, n3 = 0u, n4 = 0u, n5 = 0u;
    st = crater_read_f64_array_alloc(r, &m->mean, &n1);
    if (st == CRATER_OK) {
        st = crater_read_f64_array_alloc(r, &m->components, &n2);
    }
    if (st == CRATER_OK) {
        st = crater_read_f64_array_alloc(r, &m->singular_values, &n3);
    }
    if (st == CRATER_OK) {
        st = crater_read_f64_array_alloc(r, &m->explained_variance, &n4);
    }
    if (st == CRATER_OK) {
        st = crater_read_f64_array_alloc(r, &m->explained_variance_ratio, &n5);
    }
    if (st != CRATER_OK || n1 != m->n_features ||
        n2 != m->n_components * m->n_features || n3 != m->n_components ||
        n4 != m->n_components || n5 != m->n_components) {
        crater_pca_destroy(m);
        return st != CRATER_OK ? st : CRATER_ERR_FORMAT;
    }
    m->fitted = true;
    return CRATER_OK;
}

/* =========================================================================
 * TruncatedSVD (Randomized SVD without centering; Dense & Sparse CSR)
 * ========================================================================= */
void crater_truncated_svd_init(CraterTruncatedSVD *m, size_t n_components,
                               size_t n_iter, uint64_t seed) {
    memset(m, 0, sizeof(*m));
    m->n_components_req = n_components > 0u ? n_components : 2u;
    m->n_iter = n_iter > 0u ? n_iter : 5u;
    m->seed = seed;
}

void crater_truncated_svd_destroy(CraterTruncatedSVD *m) {
    if (!m) {
        return;
    }
    crater_aligned_free(m->components);
    crater_aligned_free(m->singular_values);
    crater_aligned_free(m->explained_variance);
    crater_aligned_free(m->explained_variance_ratio);
    memset(m, 0, sizeof(*m));
}

/* Fast parallel Cholesky-QR orthonormalization of Q (m x l) with MGS fallback */
static void tsvd_orthonormalize_mgs(double *Q, size_t m, size_t l) {
    for (size_t c = 0u; c < l; ++c) {
        for (int pass = 0; pass < 2; ++pass) {
            for (size_t prev = 0u; prev < c; ++prev) {
                double dot = 0.0;
                for (size_t i = 0u; i < m; ++i) {
                    dot += Q[i * l + prev] * Q[i * l + c];
                }
                for (size_t i = 0u; i < m; ++i) {
                    Q[i * l + c] -= dot * Q[i * l + prev];
                }
            }
        }
        double norm2 = 0.0;
        for (size_t i = 0u; i < m; ++i) {
            double v = Q[i * l + c];
            norm2 += v * v;
        }
        if (norm2 > 1e-30) {
            double inv = 1.0 / sqrt(norm2);
            for (size_t i = 0u; i < m; ++i) {
                Q[i * l + c] *= inv;
            }
        } else {
            for (size_t i = 0u; i < m; ++i) {
                Q[i * l + c] = 0.0;
            }
        }
    }
}

static void tsvd_orthonormalize(double *Q, size_t m, size_t l) {
    if (m <= l || l <= 1u) {
        tsvd_orthonormalize_mgs(Q, m, l);
        return;
    }
    double *G = (double *)crater_aligned_alloc(CRATER_SIMD_ALIGN,
                                               l * l * sizeof(double));
    double *Linv = (double *)crater_aligned_calloc(CRATER_SIMD_ALIGN, l * l,
                                                   sizeof(double));
    double *Qnew = (double *)crater_aligned_alloc(CRATER_SIMD_ALIGN,
                                                  m * l * sizeof(double));
    if (!G || !Linv || !Qnew) {
        crater_aligned_free(G);
        crater_aligned_free(Linv);
        crater_aligned_free(Qnew);
        tsvd_orthonormalize_mgs(Q, m, l);
        return;
    }
    /* G = Q^T Q = L L^T => Q_orth = Q * (L^{-1})^T */
    crater_dsyrk(true, l, m, 1.0, Q, l, 0.0, G, l);
    if (crater_dpotrf(l, G, l) == CRATER_OK) {
        bool ok = true;
        /* Compute Linv = L^{-1} (lower triangular) */
        for (size_t i = 0u; i < l; ++i) {
            double diag = G[i * l + i];
            if (!(diag > 1e-12)) {
                ok = false;
                break;
            }
            Linv[i * l + i] = 1.0 / diag;
            for (size_t j = 0u; j < i; ++j) {
                double s = 0.0;
                for (size_t k = j; k < i; ++k) {
                    s += G[i * l + k] * Linv[k * l + j];
                }
                Linv[i * l + j] = -s / diag;
            }
        }
        if (ok) {
            crater_dgemm(false, true, m, l, l, 1.0, Q, l, Linv, l, 0.0, Qnew,
                         l);
            memcpy(Q, Qnew, m * l * sizeof(double));
            crater_aligned_free(G);
            crater_aligned_free(Linv);
            crater_aligned_free(Qnew);
            return;
        }
    }
    crater_aligned_free(G);
    crater_aligned_free(Linv);
    crater_aligned_free(Qnew);
    tsvd_orthonormalize_mgs(Q, m, l);
}

static void tsvd_compute_explained_var(CraterTruncatedSVD *m, const double *U,
                                       double total_var) {
    size_t n = m->n_samples;
    size_t k = m->n_components;
    double inv_n = 1.0 / (double)n;
    for (size_t c = 0u; c < k; ++c) {
        double s = m->singular_values[c];
        double sum = 0.0;
        double sum2 = 0.0;
        for (size_t i = 0u; i < n; ++i) {
            double v = U[i * k + c] * s;
            sum += v;
            sum2 += v * v;
        }
        double mean = sum * inv_n;
        double var = sum2 * inv_n - mean * mean;
        if (var < 0.0) {
            var = 0.0;
        }
        m->explained_variance[c] = var;
        m->explained_variance_ratio[c] =
            total_var > 0.0 ? (var / total_var) : 0.0;
    }
}

CraterStatus crater_truncated_svd_fit(CraterTruncatedSVD *m,
                                      const CraterMatrixView *X) {
    if (!m || !X || !X->data || X->n_rows == 0u || X->n_cols == 0u) {
        return crater_set_last_error(
            CRATER_ERR_INVALID_ARG,
            "crater_truncated_svd_fit: invalid X");
    }
    size_t n = X->n_rows;
    size_t d = X->n_cols;
    size_t min_nd = n < d ? n : d;
    size_t req = m->n_components_req;
    size_t n_iter = m->n_iter > 0u ? m->n_iter : 5u;
    uint64_t seed = m->seed;
    if (req == 0u || req > min_nd) {
        return crater_set_last_error(
            CRATER_ERR_INVALID_ARG,
            "crater_truncated_svd_fit: n_components must be in [1, min(n, d)]");
    }

    for (size_t i = 0u; i < n; ++i) {
        const double *row = X->data + i * X->stride;
        for (size_t j = 0u; j < d; ++j) {
            if (!isfinite(row[j])) {
                return crater_set_last_error(
                    CRATER_ERR_INVALID_ARG,
                    "crater_truncated_svd_fit: non-finite X");
            }
        }
    }

    crater_truncated_svd_destroy(m);
    crater_truncated_svd_init(m, req, n_iter, seed);
    m->n_samples = n;
    m->n_features = d;
    m->n_components = req;
    m->components = (double *)crater_aligned_alloc(CRATER_SIMD_ALIGN,
                                                   req * d * sizeof(double));
    m->singular_values =
        (double *)crater_aligned_alloc(CRATER_SIMD_ALIGN, req * sizeof(double));
    m->explained_variance =
        (double *)crater_aligned_alloc(CRATER_SIMD_ALIGN, req * sizeof(double));
    m->explained_variance_ratio =
        (double *)crater_aligned_alloc(CRATER_SIMD_ALIGN, req * sizeof(double));
    double *U = (double *)crater_aligned_alloc(CRATER_SIMD_ALIGN,
                                               n * req * sizeof(double));
    if (!m->components || !m->singular_values || !m->explained_variance ||
        !m->explained_variance_ratio || !U) {
        crater_aligned_free(U);
        crater_truncated_svd_destroy(m);
        return CRATER_ERR_OOM;
    }

    CraterStatus st = crater_rsvd(n, d, X->data, X->stride, req, 10u, n_iter,
                                  seed, U, m->singular_values, m->components);
    if (st != CRATER_OK) {
        crater_aligned_free(U);
        crater_truncated_svd_destroy(m);
        return st;
    }

    for (size_t c = 0u; c < req; ++c) {
        double *row = m->components + c * d;
        size_t max_j = 0u;
        double max_abs = fabs(row[0]);
        for (size_t j = 1u; j < d; ++j) {
            double av = fabs(row[j]);
            if (av > max_abs) {
                max_abs = av;
                max_j = j;
            }
        }
        if (row[max_j] < 0.0) {
            crater_dscal(d, -1.0, row);
            for (size_t i = 0u; i < n; ++i) {
                U[i * req + c] = -U[i * req + c];
            }
        }
    }

    double total_var = 0.0;
    double inv_n = 1.0 / (double)n;
    for (size_t j = 0u; j < d; ++j) {
        double s1 = 0.0, s2 = 0.0;
        for (size_t i = 0u; i < n; ++i) {
            double v = X->data[i * X->stride + j];
            s1 += v;
            s2 += v * v;
        }
        double mu = s1 * inv_n;
        double vj = s2 * inv_n - mu * mu;
        if (vj > 0.0) {
            total_var += vj;
        }
    }

    tsvd_compute_explained_var(m, U, total_var);
    crater_aligned_free(U);
    m->fitted = true;
    return CRATER_OK;
}

CraterStatus crater_truncated_svd_fit_csr(CraterTruncatedSVD *m,
                                          const CraterCsrMatrix *X) {
    if (!m || !X) {
        return crater_set_last_error(CRATER_ERR_INVALID_ARG,
                                     "crater_truncated_svd_fit_csr: NULL arg");
    }
    CraterStatus st = crater_csr_validate(X);
    if (st != CRATER_OK) {
        return st;
    }
    size_t n = X->n_rows;
    size_t d = X->n_cols;
    size_t min_nd = n < d ? n : d;
    size_t req = m->n_components_req;
    size_t n_iter = m->n_iter > 0u ? m->n_iter : 5u;
    uint64_t seed = m->seed;
    if (req == 0u || req > min_nd) {
        return crater_set_last_error(
            CRATER_ERR_INVALID_ARG,
            "crater_truncated_svd_fit_csr: n_components out of range");
    }

    crater_truncated_svd_destroy(m);
    crater_truncated_svd_init(m, req, n_iter, seed);
    m->n_samples = n;
    m->n_features = d;
    m->n_components = req;
    m->components = (double *)crater_aligned_alloc(CRATER_SIMD_ALIGN,
                                                   req * d * sizeof(double));
    m->singular_values =
        (double *)crater_aligned_alloc(CRATER_SIMD_ALIGN, req * sizeof(double));
    m->explained_variance =
        (double *)crater_aligned_alloc(CRATER_SIMD_ALIGN, req * sizeof(double));
    m->explained_variance_ratio =
        (double *)crater_aligned_alloc(CRATER_SIMD_ALIGN, req * sizeof(double));

    size_t l = req + 10u;
    if (l > min_nd) {
        l = min_nd;
    }
    double *Omega = (double *)crater_aligned_alloc(CRATER_SIMD_ALIGN,
                                                   d * l * sizeof(double));
    double *Q = (double *)crater_aligned_alloc(CRATER_SIMD_ALIGN,
                                               n * l * sizeof(double));
    double *Z = (double *)crater_aligned_alloc(CRATER_SIMD_ALIGN,
                                               d * l * sizeof(double));
    double *B = (double *)crater_aligned_alloc(CRATER_SIMD_ALIGN,
                                               l * d * sizeof(double));
    double *U_b = (double *)crater_aligned_alloc(CRATER_SIMD_ALIGN,
                                                 l * l * sizeof(double));
    double *S_b = (double *)crater_aligned_alloc(CRATER_SIMD_ALIGN,
                                                 l * sizeof(double));
    double *Vt_b = (double *)crater_aligned_alloc(CRATER_SIMD_ALIGN,
                                                  l * d * sizeof(double));
    double *U = (double *)crater_aligned_alloc(CRATER_SIMD_ALIGN,
                                               n * req * sizeof(double));
    if (!m->components || !m->singular_values || !m->explained_variance ||
        !m->explained_variance_ratio || !Omega || !Q || !Z || !B || !U_b ||
        !S_b || !Vt_b || !U) {
        crater_aligned_free(Omega);
        crater_aligned_free(Q);
        crater_aligned_free(Z);
        crater_aligned_free(B);
        crater_aligned_free(U_b);
        crater_aligned_free(S_b);
        crater_aligned_free(Vt_b);
        crater_aligned_free(U);
        crater_truncated_svd_destroy(m);
        return CRATER_ERR_OOM;
    }

    CraterCsrMatrix X_csc;
    memset(&X_csc, 0, sizeof(X_csc));
    bool has_csc = (crater_csr_transpose(X, &X_csc) == CRATER_OK);

    CraterRng rng;
    crater_rng_seed(&rng, seed ? seed : 42u);
    for (size_t i = 0u; i < d * l; ++i) {
        Omega[i] = crater_rng_normal(&rng);
    }
    crater_csr_dgemm_dense(X, Omega, l, Q);
    tsvd_orthonormalize(Q, n, l);

    for (size_t it = 0u; it < n_iter; ++it) {
        if (has_csc) {
            crater_csr_dgemm_dense(&X_csc, Q, l, Z);
        } else {
            crater_csr_dgemm_t_dense(X, Q, l, Z);
        }
        tsvd_orthonormalize(Z, d, l);
        crater_csr_dgemm_dense(X, Z, l, Q);
        tsvd_orthonormalize(Q, n, l);
    }

    if (has_csc) {
        crater_csr_dgemm_dense(&X_csc, Q, l, Z);
        crater_csr_destroy(&X_csc);
    } else {
        crater_csr_dgemm_t_dense(X, Q, l, Z);
    }
    for (size_t j = 0u; j < d; ++j) {
        for (size_t c = 0u; c < l; ++c) {
            B[c * d + j] = Z[j * l + c];
        }
    }

    st = crater_dgesvd_thin(l, d, B, d, U_b, S_b, Vt_b);
    if (st != CRATER_OK) {
        crater_aligned_free(Omega);
        crater_aligned_free(Q);
        crater_aligned_free(Z);
        crater_aligned_free(B);
        crater_aligned_free(U_b);
        crater_aligned_free(S_b);
        crater_aligned_free(Vt_b);
        crater_aligned_free(U);
        crater_truncated_svd_destroy(m);
        return st;
    }

    memcpy(m->singular_values, S_b, req * sizeof(double));
    memcpy(m->components, Vt_b, req * d * sizeof(double));
    crater_dgemm(false, false, n, req, l, 1.0, Q, l, U_b, l, 0.0, U, req);

    for (size_t c = 0u; c < req; ++c) {
        double *row = m->components + c * d;
        size_t max_j = 0u;
        double max_abs = fabs(row[0]);
        for (size_t j = 1u; j < d; ++j) {
            double av = fabs(row[j]);
            if (av > max_abs) {
                max_abs = av;
                max_j = j;
            }
        }
        if (row[max_j] < 0.0) {
            crater_dscal(d, -1.0, row);
            for (size_t i = 0u; i < n; ++i) {
                U[i * req + c] = -U[i * req + c];
            }
        }
    }

    double *col_s1 = (double *)calloc(d, sizeof(double));
    double *col_s2 = (double *)calloc(d, sizeof(double));
    double total_var = 0.0;
    if (col_s1 && col_s2) {
        crater_csr_col_sums(X, NULL, col_s1);
        crater_csr_col_norms_sq(X, NULL, col_s2);
        double inv_n = 1.0 / (double)n;
        for (size_t j = 0u; j < d; ++j) {
            double mu = col_s1[j] * inv_n;
            double vj = col_s2[j] * inv_n - mu * mu;
            if (vj > 0.0) {
                total_var += vj;
            }
        }
    }
    free(col_s1);
    free(col_s2);

    tsvd_compute_explained_var(m, U, total_var);

    crater_aligned_free(Omega);
    crater_aligned_free(Q);
    crater_aligned_free(Z);
    crater_aligned_free(B);
    crater_aligned_free(U_b);
    crater_aligned_free(S_b);
    crater_aligned_free(Vt_b);
    crater_aligned_free(U);
    m->fitted = true;
    return CRATER_OK;
}

CraterStatus crater_truncated_svd_transform(const CraterTruncatedSVD *m,
                                            const CraterMatrixView *X,
                                            CraterMatrix *X_out) {
    if (!m || !X || !X->data || !X_out) {
        return CRATER_ERR_INVALID_ARG;
    }
    if (!m->fitted) {
        return CRATER_ERR_NOT_FITTED;
    }
    if (X->n_cols != m->n_features) {
        return CRATER_ERR_SHAPE;
    }
    CraterStatus st = crater_matrix_init(X_out, X->n_rows, m->n_components);
    if (st != CRATER_OK) {
        return st;
    }
    crater_dgemm(false, true, X->n_rows, m->n_components, m->n_features, 1.0,
                 X->data, X->stride, m->components, m->n_features, 0.0,
                 X_out->data, X_out->stride);
    return CRATER_OK;
}

CraterStatus crater_truncated_svd_transform_csr(const CraterTruncatedSVD *m,
                                                const CraterCsrMatrix *X,
                                                CraterMatrix *X_out) {
    if (!m || !X || !X_out) {
        return CRATER_ERR_INVALID_ARG;
    }
    if (!m->fitted) {
        return CRATER_ERR_NOT_FITTED;
    }
    CraterStatus st = crater_csr_validate(X);
    if (st != CRATER_OK) {
        return st;
    }
    if (X->n_cols != m->n_features) {
        return CRATER_ERR_SHAPE;
    }
    size_t d = m->n_features;
    size_t k = m->n_components;
    double *Vt_T = (double *)malloc(d * k * sizeof(double));
    if (!Vt_T) {
        return CRATER_ERR_OOM;
    }
    for (size_t c = 0u; c < k; ++c) {
        for (size_t j = 0u; j < d; ++j) {
            Vt_T[j * k + c] = m->components[c * d + j];
        }
    }
    st = crater_matrix_init(X_out, X->n_rows, k);
    if (st != CRATER_OK) {
        free(Vt_T);
        return st;
    }
    if (X_out->stride == k) {
        crater_csr_dgemm_dense(X, Vt_T, k, X_out->data);
    } else {
        double *tmp = (double *)malloc(X->n_rows * k * sizeof(double));
        if (!tmp) {
            free(Vt_T);
            crater_matrix_destroy(X_out);
            return CRATER_ERR_OOM;
        }
        crater_csr_dgemm_dense(X, Vt_T, k, tmp);
        for (size_t i = 0u; i < X->n_rows; ++i) {
            memcpy(X_out->data + i * X_out->stride, tmp + i * k,
                   k * sizeof(double));
        }
        free(tmp);
    }
    free(Vt_T);
    return CRATER_OK;
}

CraterStatus crater_truncated_svd_fit_transform(CraterTruncatedSVD *m,
                                                const CraterMatrixView *X,
                                                CraterMatrix *X_out) {
    CraterStatus st = crater_truncated_svd_fit(m, X);
    if (st != CRATER_OK) {
        return st;
    }
    return crater_truncated_svd_transform(m, X, X_out);
}

CraterStatus crater_truncated_svd_fit_transform_csr(CraterTruncatedSVD *m,
                                                    const CraterCsrMatrix *X,
                                                    CraterMatrix *X_out) {
    CraterStatus st = crater_truncated_svd_fit_csr(m, X);
    if (st != CRATER_OK) {
        return st;
    }
    return crater_truncated_svd_transform_csr(m, X, X_out);
}

CraterStatus crater_truncated_svd_inverse_transform(
    const CraterTruncatedSVD *m, const CraterMatrixView *X_reduced,
    CraterMatrix *X_out) {
    if (!m || !X_reduced || !X_reduced->data || !X_out) {
        return CRATER_ERR_INVALID_ARG;
    }
    if (!m->fitted) {
        return CRATER_ERR_NOT_FITTED;
    }
    if (X_reduced->n_cols != m->n_components) {
        return CRATER_ERR_SHAPE;
    }
    CraterStatus st =
        crater_matrix_init(X_out, X_reduced->n_rows, m->n_features);
    if (st != CRATER_OK) {
        return st;
    }
    crater_dgemm(false, false, X_reduced->n_rows, m->n_features,
                 m->n_components, 1.0, X_reduced->data, X_reduced->stride,
                 m->components, m->n_features, 0.0, X_out->data, X_out->stride);
    return CRATER_OK;
}

CraterStatus crater_truncated_svd_save(const CraterTruncatedSVD *m,
                                       CraterWriter *w) {
    if (!m || !w || !m->fitted) {
        return CRATER_ERR_INVALID_ARG;
    }
    crater_writer_begin_model(w, CRATER_MODEL_TRUNCATED_SVD);
    crater_write_u64(w, (uint64_t)m->n_iter);
    crater_write_u64(w, (uint64_t)m->n_samples);
    crater_write_u64(w, (uint64_t)m->n_features);
    crater_write_u64(w, (uint64_t)m->n_components);
    crater_write_f64_array(w, m->components, m->n_components * m->n_features);
    crater_write_f64_array(w, m->singular_values, m->n_components);
    crater_write_f64_array(w, m->explained_variance, m->n_components);
    crater_write_f64_array(w, m->explained_variance_ratio, m->n_components);
    return crater_writer_finish_model(w);
}

CraterStatus crater_truncated_svd_load(CraterTruncatedSVD *m, CraterReader *r) {
    if (!m || !r) {
        return CRATER_ERR_INVALID_ARG;
    }
    CraterStatus st =
        crater_reader_verify_model(r, CRATER_MODEL_TRUNCATED_SVD, NULL);
    if (st != CRATER_OK) {
        return st;
    }
    crater_truncated_svd_destroy(m);
    m->n_iter = (size_t)crater_read_u64(r);
    m->n_samples = (size_t)crater_read_u64(r);
    m->n_features = (size_t)crater_read_u64(r);
    m->n_components = (size_t)crater_read_u64(r);
    m->n_components_req = m->n_components;
    size_t n1 = 0u, n2 = 0u, n3 = 0u, n4 = 0u;
    st = crater_read_f64_array_alloc(r, &m->components, &n1);
    if (st == CRATER_OK) {
        st = crater_read_f64_array_alloc(r, &m->singular_values, &n2);
    }
    if (st == CRATER_OK) {
        st = crater_read_f64_array_alloc(r, &m->explained_variance, &n3);
    }
    if (st == CRATER_OK) {
        st = crater_read_f64_array_alloc(r, &m->explained_variance_ratio, &n4);
    }
    if (st != CRATER_OK || m->n_features == 0u || m->n_components == 0u ||
        n1 != m->n_components * m->n_features || n2 != m->n_components ||
        n3 != m->n_components || n4 != m->n_components) {
        crater_truncated_svd_destroy(m);
        return st != CRATER_OK ? st : CRATER_ERR_FORMAT;
    }
    m->fitted = true;
    return CRATER_OK;
}
