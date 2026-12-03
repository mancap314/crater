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
