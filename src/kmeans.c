#include "crater/cluster.h"
#include "crater/math.h"
#include "crater/thread_pool.h"

#include <float.h>
#include <math.h>
#include <stdatomic.h>
#include <stdlib.h>
#include <string.h>

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
#include <immintrin.h>
#define CRATER_KM_CAN_AVX2 1
static inline bool km_has_avx2_fma(void) {
#if defined(__AVX2__) && defined(__FMA__)
    return true;
#else
    static atomic_int cached = -1;
    int v = atomic_load_explicit(&cached, memory_order_relaxed);
    if (CRATER_UNLIKELY(v < 0)) {
        CraterCpuFeatures f = crater_cpu_features();
        v = (f.avx2 && f.fma) ? 1 : 0;
        atomic_store_explicit(&cached, v, memory_order_relaxed);
    }
    return v != 0;
#endif
}

__attribute__((target("avx2,fma")))
static double km_dist_sq_avx2(size_t n, const double *CRATER_RESTRICT a,
                              const double *CRATER_RESTRICT b) {
    size_t i = 0u;
    __m256d s0 = _mm256_setzero_pd();
    __m256d s1 = _mm256_setzero_pd();
    for (; i + 8u <= n; i += 8u) {
        __m256d d0 = _mm256_sub_pd(_mm256_loadu_pd(a + i), _mm256_loadu_pd(b + i));
        __m256d d1 = _mm256_sub_pd(_mm256_loadu_pd(a + i + 4u),
                                   _mm256_loadu_pd(b + i + 4u));
        s0 = _mm256_fmadd_pd(d0, d0, s0);
        s1 = _mm256_fmadd_pd(d1, d1, s1);
    }
    s0 = _mm256_add_pd(s0, s1);
    for (; i + 4u <= n; i += 4u) {
        __m256d d0 = _mm256_sub_pd(_mm256_loadu_pd(a + i), _mm256_loadu_pd(b + i));
        s0 = _mm256_fmadd_pd(d0, d0, s0);
    }
    __m128d lo = _mm256_castpd256_pd128(s0);
    __m128d hi = _mm256_extractf128_pd(s0, 1);
    lo = _mm_add_pd(lo, hi);
    double sum = _mm_cvtsd_f64(_mm_add_sd(lo, _mm_unpackhi_pd(lo, lo)));
    for (; i < n; ++i) {
        double d = a[i] - b[i];
        sum += d * d;
    }
    return sum;
}
#else
#define CRATER_KM_CAN_AVX2 0
#endif

static inline double km_dist_sq(size_t n, const double *a, const double *b) {
#if CRATER_KM_CAN_AVX2
    if (km_has_avx2_fma()) {
        return km_dist_sq_avx2(n, a, b);
    }
#endif
    return crater_dist_sq(n, a, b);
}

typedef struct KppDistCtx {
    const CraterMatrixView *X;
    const double *cands;
    size_t n_trials;
    const double *closest_sq;
    double *t_pots; /* n_threads x n_trials */
} KppDistCtx;

static void kpp_eval_worker(size_t start, size_t end, size_t worker_id,
                            void *ctx_ptr) {
    const KppDistCtx *ctx = (const KppDistCtx *)ctx_ptr;
    size_t d = ctx->X->n_cols, nt = ctx->n_trials;
    double *my_p = ctx->t_pots + worker_id * nt;
    for (size_t i = start; i < end; ++i) {
        const double *xi = ctx->X->data + i * ctx->X->stride;
        double cur = ctx->closest_sq[i];
        for (size_t tr = 0u; tr < nt; ++tr) {
            double ds = km_dist_sq(d, xi, ctx->cands + tr * d);
            my_p[tr] += ds < cur ? ds : cur;
        }
    }
}

typedef struct KppUpdateCtx {
    const CraterMatrixView *X;
    const double *xc;
    double *closest_sq;
    double *t_pot;
} KppUpdateCtx;

static void kpp_update_worker(size_t start, size_t end, size_t worker_id,
                              void *ctx_ptr) {
    const KppUpdateCtx *ctx = (const KppUpdateCtx *)ctx_ptr;
    size_t d = ctx->X->n_cols;
    double pot = 0.0;
    for (size_t i = start; i < end; ++i) {
        double ds = km_dist_sq(d, ctx->X->data + i * ctx->X->stride, ctx->xc);
        if (ds < ctx->closest_sq[i]) {
            ctx->closest_sq[i] = ds;
        }
        pot += ctx->closest_sq[i];
    }
    ctx->t_pot[worker_id] += pot;
}

void crater_kmeans_init(CraterKMeans *m, size_t n_clusters, size_t n_init,
                        size_t max_iter, double tol, uint64_t seed) {
    memset(m, 0, sizeof(*m));
    m->n_clusters = n_clusters;
    m->n_init = n_init > 0u ? n_init : 10u;
    m->max_iter = max_iter > 0u ? max_iter : 300u;
    m->tol = tol >= 0.0 ? tol : 1e-4;
    m->seed = seed;
}

void crater_kmeans_destroy(CraterKMeans *m) {
    if (!m) {
        return;
    }
    crater_aligned_free(m->centers);
    memset(m, 0, sizeof(*m));
}

static void kmeans_plus_plus(const CraterMatrixView *X, size_t k,
                             CraterRng *rng, double *centers) {
    size_t n = X->n_rows, d = X->n_cols;
    size_t n_threads = crater_get_num_threads();
    size_t n_local_trials = 2u + (size_t)log((double)k);
    double *closest_sq =
        (double *)crater_aligned_alloc(CRATER_SIMD_ALIGN, n * sizeof(double));
    double *cand_buf = (double *)crater_aligned_alloc(
        CRATER_SIMD_ALIGN, n_local_trials * d * sizeof(double));
    double *t_pots = (double *)calloc(n_threads * n_local_trials, sizeof(double));
    size_t *cand_idx = (size_t *)malloc(n_local_trials * sizeof(size_t));
    if (!closest_sq || !cand_buf || !t_pots || !cand_idx) {
        crater_aligned_free(closest_sq);
        crater_aligned_free(cand_buf);
        free(t_pots);
        free(cand_idx);
        for (size_t c = 0u; c < k; ++c) {
            memcpy(centers + c * d, X->data + (c % n) * X->stride,
                   d * sizeof(double));
        }
        return;
    }

    size_t first = crater_rng_range(rng, n);
    memcpy(centers, X->data + first * X->stride, d * sizeof(double));
    for (size_t i = 0u; i < n; ++i) {
        closest_sq[i] = DBL_MAX;
    }
    memset(t_pots, 0, n_threads * sizeof(double));
    KppUpdateCtx uctx = {X, centers, closest_sq, t_pots};
    if (n >= 1024u && n_threads > 1u) {
        crater_pool_parallel_for(crater_global_pool(), n, 256u,
                                 kpp_update_worker, &uctx);
    } else {
        kpp_update_worker(0u, n, 0u, &uctx);
    }
    double pot = 0.0;
    for (size_t t = 0u; t < n_threads; ++t) {
        pot += t_pots[t];
    }

    for (size_t c = 1u; c < k; ++c) {
        for (size_t tr = 0u; tr < n_local_trials; ++tr) {
            double target = crater_rng_uniform(rng) * pot;
            double acc = 0.0;
            size_t chosen = n - 1u;
            for (size_t i = 0u; i < n; ++i) {
                acc += closest_sq[i];
                if (acc >= target) {
                    chosen = i;
                    break;
                }
            }
            cand_idx[tr] = chosen;
            memcpy(cand_buf + tr * d, X->data + chosen * X->stride,
                   d * sizeof(double));
        }

        memset(t_pots, 0, n_threads * n_local_trials * sizeof(double));
        KppDistCtx dctx = {X, cand_buf, n_local_trials, closest_sq, t_pots};
        if (n >= 1024u && n_threads > 1u) {
            crater_pool_parallel_for(crater_global_pool(), n, 256u,
                                     kpp_eval_worker, &dctx);
        } else {
            kpp_eval_worker(0u, n, 0u, &dctx);
        }

        size_t best_tr = 0u;
        double best_pot = DBL_MAX;
        for (size_t tr = 0u; tr < n_local_trials; ++tr) {
            double p = 0.0;
            for (size_t t = 0u; t < n_threads; ++t) {
                p += t_pots[t * n_local_trials + tr];
            }
            if (p < best_pot) {
                best_pot = p;
                best_tr = tr;
            }
        }

        const double *xc = X->data + cand_idx[best_tr] * X->stride;
        memcpy(centers + c * d, xc, d * sizeof(double));
        memset(t_pots, 0, n_threads * sizeof(double));
        uctx.xc = xc;
        if (n >= 1024u && n_threads > 1u) {
            crater_pool_parallel_for(crater_global_pool(), n, 256u,
                                     kpp_update_worker, &uctx);
        } else {
            kpp_update_worker(0u, n, 0u, &uctx);
        }
        pot = 0.0;
        for (size_t t = 0u; t < n_threads; ++t) {
            pot += t_pots[t];
        }
    }

    crater_aligned_free(closest_sq);
    crater_aligned_free(cand_buf);
    free(t_pots);
    free(cand_idx);
}

typedef struct ElkanStepCtx {
    const CraterMatrixView *X;
    const double *sample_weight;
    const double *centers;
    const double *half_cc;
    const double *s_min;
    size_t k;
    int64_t *labels;
    double *upper;
    double *lower;
    double *t_sums;    /* n_threads x k x d */
    double *t_weights; /* n_threads x k */
} ElkanStepCtx;

static void elkan_assign_worker(size_t start, size_t end, size_t worker_id,
                                void *ctx_ptr) {
    ElkanStepCtx *ctx = (ElkanStepCtx *)ctx_ptr;
    const CraterMatrixView *X = ctx->X;
    size_t d = X->n_cols, k = ctx->k;
    const double *centers = ctx->centers;
    const double *half_cc = ctx->half_cc;
    const double *s_min = ctx->s_min;
    const double *sw = ctx->sample_weight;
    double *my_sums = ctx->t_sums + worker_id * k * d;
    double *my_weights = ctx->t_weights + worker_id * k;

    for (size_t i = start; i < end; ++i) {
        const double *xi = X->data + i * X->stride;
        size_t c = (size_t)ctx->labels[i];
        double u = ctx->upper[i];
        double *li = ctx->lower + i * k;

        if (u > s_min[c]) {
            bool r_stale = true;
            for (size_t j = 0u; j < k; ++j) {
                if (j == c) {
                    continue;
                }
                double bound = li[j] > half_cc[c * k + j] ? li[j]
                                                          : half_cc[c * k + j];
                if (u > bound) {
                    if (r_stale) {
                        u = sqrt(km_dist_sq(d, xi, centers + c * d));
                        li[c] = u;
                        r_stale = false;
                        if (u <= bound) {
                            continue;
                        }
                    }
                    double dj = sqrt(km_dist_sq(d, xi, centers + j * d));
                    li[j] = dj;
                    if (dj < u) {
                        c = j;
                        u = dj;
                    }
                }
            }
            ctx->labels[i] = (int64_t)c;
            ctx->upper[i] = u;
        }
        double wi = sw ? sw[i] : 1.0;
        my_weights[c] += wi;
        if (wi > 0.0) {
            crater_daxpy(d, wi, xi, my_sums + c * d);
        }
    }
}

static CraterStatus kmeans_single_run(const CraterMatrixView *X,
                                      const double *sample_weight, size_t k,
                                      size_t max_iter, double tol,
                                      CraterRng *rng, double *centers,
                                      int64_t *labels, double *out_inertia,
                                      size_t *out_n_iter) {
    size_t n = X->n_rows, d = X->n_cols;
    size_t n_threads = crater_get_num_threads();

    kmeans_plus_plus(X, k, rng, centers);

    double *upper =
        (double *)crater_aligned_alloc(CRATER_SIMD_ALIGN, n * sizeof(double));
    double *lower =
        (double *)crater_aligned_calloc(CRATER_SIMD_ALIGN, n * k, sizeof(double));
    double *half_cc =
        (double *)crater_aligned_alloc(CRATER_SIMD_ALIGN, k * k * sizeof(double));
    double *s_min =
        (double *)crater_aligned_alloc(CRATER_SIMD_ALIGN, k * sizeof(double));
    double *new_centers =
        (double *)crater_aligned_alloc(CRATER_SIMD_ALIGN, k * d * sizeof(double));
    double *shift =
        (double *)crater_aligned_alloc(CRATER_SIMD_ALIGN, k * sizeof(double));
    double *t_sums = (double *)crater_aligned_alloc(
        CRATER_SIMD_ALIGN, n_threads * k * d * sizeof(double));
    double *t_weights = (double *)calloc(n_threads * k, sizeof(double));
    double *weights = (double *)calloc(k, sizeof(double));

    if (!upper || !lower || !half_cc || !s_min || !new_centers || !shift ||
        !t_sums || !t_weights || !weights) {
        crater_aligned_free(upper);
        crater_aligned_free(lower);
        crater_aligned_free(half_cc);
        crater_aligned_free(s_min);
        crater_aligned_free(new_centers);
        crater_aligned_free(shift);
        crater_aligned_free(t_sums);
        free(t_weights);
        free(weights);
        return CRATER_ERR_OOM;
    }

    /* Initial assignment via pairwise GEMM distances -> exact lower & upper bounds */
    crater_pairwise_sq_dists(X->data, n, X->stride, centers, k, d, d, lower, k);
    for (size_t i = 0u; i < n; ++i) {
        double *li = lower + i * k;
        size_t best_c = 0u;
        double best_d = sqrt(li[0]);
        li[0] = best_d;
        for (size_t c = 1u; c < k; ++c) {
            double dc = sqrt(li[c]);
            li[c] = dc;
            if (dc < best_d) {
                best_d = dc;
                best_c = c;
            }
        }
        labels[i] = (int64_t)best_c;
        upper[i] = best_d;
    }

    /* Compute data variance scale for tol matching scikit-learn */
    double tol_sq = tol;
    if (tol > 0.0) {
        double *mean = (double *)calloc(d, sizeof(double));
        if (mean) {
            for (size_t i = 0u; i < n; ++i) {
                const double *row = X->data + i * X->stride;
                for (size_t j = 0u; j < d; ++j) {
                    mean[j] += row[j];
                }
            }
            for (size_t j = 0u; j < d; ++j) {
                mean[j] /= (double)n;
            }
            double var_sum = 0.0;
            for (size_t i = 0u; i < n; ++i) {
                var_sum += crater_dist_sq(d, X->data + i * X->stride, mean);
            }
            free(mean);
            tol_sq = tol * (var_sum / (double)(n * d));
        }
    }

    size_t iter = 0u;
    for (iter = 0u; iter < max_iter; ++iter) {
        /* Update pairwise inter-centroid half-distances */
        for (size_t c1 = 0u; c1 < k; ++c1) {
            double s_c1 = DBL_MAX;
            half_cc[c1 * k + c1] = 0.0;
            for (size_t c2 = 0u; c2 < k; ++c2) {
                if (c1 == c2) {
                    continue;
                }
                double hd =
                    0.5 * sqrt(crater_dist_sq(d, centers + c1 * d, centers + c2 * d));
                half_cc[c1 * k + c2] = hd;
                if (hd < s_c1) {
                    s_c1 = hd;
                }
            }
            s_min[c1] = s_c1;
        }

        memset(t_sums, 0, n_threads * k * d * sizeof(double));
        memset(t_weights, 0, n_threads * k * sizeof(double));

        ElkanStepCtx ctx = {X,     sample_weight, centers, half_cc,   s_min, k,
                            labels, upper,        lower,   t_sums, t_weights};
        if (n * k >= 4096u && n >= 128u) {
            crater_pool_parallel_for(crater_global_pool(), n, 64u,
                                     elkan_assign_worker, &ctx);
        } else {
            elkan_assign_worker(0u, n, 0u, &ctx);
        }

        /* Reduce per-thread sums & weights into new_centers */
        memset(new_centers, 0, k * d * sizeof(double));
        memset(weights, 0, k * sizeof(double));
        for (size_t t = 0u; t < n_threads; ++t) {
            for (size_t c = 0u; c < k; ++c) {
                weights[c] += t_weights[t * k + c];
                if (t_weights[t * k + c] > 0.0) {
                    crater_daxpy(d, 1.0, t_sums + (t * k + c) * d,
                                 new_centers + c * d);
                }
            }
        }

        double center_shift_sq = 0.0;
        for (size_t c = 0u; c < k; ++c) {
            if (weights[c] > 0.0) {
                crater_dscal(d, 1.0 / weights[c], new_centers + c * d);
            } else {
                /* Empty cluster: pick farthest sample */
                size_t far_i = 0u;
                double far_u = -1.0;
                for (size_t i = 0u; i < n; ++i) {
                    if (upper[i] > far_u) {
                        far_u = upper[i];
                        far_i = i;
                    }
                }
                memcpy(new_centers + c * d, X->data + far_i * X->stride,
                       d * sizeof(double));
                upper[far_i] = 0.0;
            }
            double sh2 = crater_dist_sq(d, centers + c * d, new_centers + c * d);
            shift[c] = sqrt(sh2);
            center_shift_sq += sh2;
        }
        memcpy(centers, new_centers, k * d * sizeof(double));

        if (center_shift_sq <= tol_sq) {
            iter++;
            break;
        }

        /* Update Elkan bounds */
        for (size_t i = 0u; i < n; ++i) {
            upper[i] += shift[labels[i]];
            double *li = lower + i * k;
            for (size_t c = 0u; c < k; ++c) {
                double v = li[c] - shift[c];
                li[c] = v > 0.0 ? v : 0.0;
            }
        }
    }

    /* Final exact assignment & inertia */
    double inertia = 0.0;
    for (size_t i = 0u; i < n; ++i) {
        const double *xi = X->data + i * X->stride;
        size_t best_c = 0u;
        double best_d2 = crater_dist_sq(d, xi, centers);
        for (size_t c = 1u; c < k; ++c) {
            double d2 = crater_dist_sq(d, xi, centers + c * d);
            if (d2 < best_d2) {
                best_d2 = d2;
                best_c = c;
            }
        }
        labels[i] = (int64_t)best_c;
        double wi = sample_weight ? sample_weight[i] : 1.0;
        inertia += wi * best_d2;
    }

    *out_inertia = inertia;
    *out_n_iter = iter;

    crater_aligned_free(upper);
    crater_aligned_free(lower);
    crater_aligned_free(half_cc);
    crater_aligned_free(s_min);
    crater_aligned_free(new_centers);
    crater_aligned_free(shift);
    crater_aligned_free(t_sums);
    free(t_weights);
    free(weights);
    return CRATER_OK;
}

CraterStatus crater_kmeans_fit(CraterKMeans *m, const CraterMatrixView *X,
                               const double *sample_weight,
                               int64_t *labels_out) {
    if (!m || !X || !X->data || X->n_rows == 0u || X->n_cols == 0u ||
        m->n_clusters == 0u || m->n_clusters > X->n_rows) {
        return CRATER_ERR_INVALID_ARG;
    }
    CraterStatus wst =
        crater_validate_sample_weight(sample_weight, X->n_rows, NULL);
    if (wst != CRATER_OK) {
        return wst;
    }
    size_t k = m->n_clusters, n_init = m->n_init, max_iter = m->max_iter;
    double tol = m->tol;
    uint64_t seed = m->seed;
    crater_kmeans_destroy(m);
    crater_kmeans_init(m, k, n_init, max_iter, tol, seed);
    m->n_features = X->n_cols;

    size_t n = X->n_rows, d = X->n_cols;
    m->centers =
        (double *)crater_aligned_alloc(CRATER_SIMD_ALIGN, k * d * sizeof(double));
    double *cur_centers =
        (double *)crater_aligned_alloc(CRATER_SIMD_ALIGN, k * d * sizeof(double));
    int64_t *cur_labels = (int64_t *)malloc(n * sizeof(int64_t));
    int64_t *best_labels = (int64_t *)malloc(n * sizeof(int64_t));
    if (!m->centers || !cur_centers || !cur_labels || !best_labels) {
        crater_aligned_free(cur_centers);
        free(cur_labels);
        free(best_labels);
        crater_kmeans_destroy(m);
        return CRATER_ERR_OOM;
    }

    CraterRng rng;
    crater_rng_seed(&rng, seed);
    double best_inertia = DBL_MAX;
    size_t best_iter = 0u;
    CraterStatus st = CRATER_OK;

    for (size_t run = 0u; run < n_init; ++run) {
        double cur_inertia = 0.0;
        size_t cur_iter = 0u;
        st = kmeans_single_run(X, sample_weight, k, max_iter, tol, &rng,
                               cur_centers, cur_labels, &cur_inertia,
                               &cur_iter);
        if (st != CRATER_OK) {
            break;
        }
        if (cur_inertia < best_inertia) {
            best_inertia = cur_inertia;
            best_iter = cur_iter;
            memcpy(m->centers, cur_centers, k * d * sizeof(double));
            memcpy(best_labels, cur_labels, n * sizeof(int64_t));
        }
    }

    if (st == CRATER_OK) {
        m->inertia = best_inertia;
        m->n_iter = best_iter;
        m->fitted = true;
        if (labels_out) {
            memcpy(labels_out, best_labels, n * sizeof(int64_t));
        }
    } else {
        crater_kmeans_destroy(m);
    }
    crater_aligned_free(cur_centers);
    free(cur_labels);
    free(best_labels);
    return st;
}

CraterStatus crater_kmeans_predict(const CraterKMeans *m,
                                   const CraterMatrixView *X,
                                   int64_t *labels_out) {
    if (!m || !X || !X->data || !labels_out) {
        return CRATER_ERR_INVALID_ARG;
    }
    if (!m->fitted) {
        return CRATER_ERR_NOT_FITTED;
    }
    if (X->n_cols != m->n_features) {
        return CRATER_ERR_SHAPE;
    }
    size_t n = X->n_rows, d = m->n_features, k = m->n_clusters;
    double *D =
        (double *)crater_aligned_alloc(CRATER_SIMD_ALIGN, n * k * sizeof(double));
    if (!D) {
        return CRATER_ERR_OOM;
    }
    crater_pairwise_sq_dists(X->data, n, X->stride, m->centers, k, d, d, D, k);
    for (size_t i = 0u; i < n; ++i) {
        const double *row = D + i * k;
        size_t best = 0u;
        for (size_t c = 1u; c < k; ++c) {
            if (row[c] < row[best]) {
                best = c;
            }
        }
        labels_out[i] = (int64_t)best;
    }
    crater_aligned_free(D);
    return CRATER_OK;
}

CraterStatus crater_kmeans_transform(const CraterKMeans *m,
                                     const CraterMatrixView *X,
                                     CraterMatrix *dist_out) {
    if (!m || !X || !X->data || !dist_out) {
        return CRATER_ERR_INVALID_ARG;
    }
    if (!m->fitted) {
        return CRATER_ERR_NOT_FITTED;
    }
    if (X->n_cols != m->n_features) {
        return CRATER_ERR_SHAPE;
    }
    CraterStatus st = crater_matrix_init(dist_out, X->n_rows, m->n_clusters);
    if (st != CRATER_OK) {
        return st;
    }
    crater_pairwise_sq_dists(X->data, X->n_rows, X->stride, m->centers,
                             m->n_clusters, m->n_features, m->n_features,
                             dist_out->data, dist_out->stride);
    for (size_t i = 0u; i < X->n_rows * m->n_clusters; ++i) {
        dist_out->data[i] = sqrt(dist_out->data[i]);
    }
    return CRATER_OK;
}

CraterStatus crater_kmeans_save(const CraterKMeans *m, CraterWriter *w) {
    if (!m || !w || !m->fitted) {
        return CRATER_ERR_INVALID_ARG;
    }
    crater_writer_begin_model(w, CRATER_MODEL_KMEANS);
    crater_write_u64(w, (uint64_t)m->n_clusters);
    crater_write_u64(w, (uint64_t)m->n_features);
    crater_write_f64(w, m->inertia);
    crater_write_f64_array(w, m->centers, m->n_clusters * m->n_features);
    return crater_writer_finish_model(w);
}

CraterStatus crater_kmeans_load(CraterKMeans *m, CraterReader *r) {
    if (!m || !r) {
        return CRATER_ERR_INVALID_ARG;
    }
    CraterStatus st = crater_reader_verify_model(r, CRATER_MODEL_KMEANS, NULL);
    if (st != CRATER_OK) {
        return st;
    }
    crater_kmeans_destroy(m);
    m->n_clusters = (size_t)crater_read_u64(r);
    m->n_features = (size_t)crater_read_u64(r);
    m->inertia = crater_read_f64(r);
    m->n_init = 10u;
    m->max_iter = 300u;
    m->tol = 1e-4;
    size_t nc = 0u;
    st = crater_read_f64_array_alloc(r, &m->centers, &nc);
    if (st != CRATER_OK || nc != m->n_clusters * m->n_features) {
        crater_kmeans_destroy(m);
        return st != CRATER_OK ? st : CRATER_ERR_FORMAT;
    }
    m->fitted = true;
    return CRATER_OK;
}
