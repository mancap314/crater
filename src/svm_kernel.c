#include "crater/svm.h"
#include "crater/math.h"
#include "crater/preprocess.h"

#include <float.h>
#include <math.h>
#include <stdatomic.h>
#include <stdlib.h>
#include <string.h>

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
#include <immintrin.h>
#define CRATER_KSVM_CAN_AVX2 1
static inline bool ksvm_has_avx2_fma(void) {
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
static void smo_update_grad_avx2(size_t l, double d_ai, double d_aj,
                                 const double *Ki, const double *Kj,
                                 const double *y_sgn, double *G) {
    size_t t = 0u;
    __m256d vdi = _mm256_set1_pd(d_ai);
    __m256d vdj = _mm256_set1_pd(d_aj);
    for (; t + 8u <= l; t += 8u) {
        __m256d s0 = _mm256_fmadd_pd(
            vdi, _mm256_loadu_pd(Ki + t),
            _mm256_mul_pd(vdj, _mm256_loadu_pd(Kj + t)));
        __m256d s1 = _mm256_fmadd_pd(
            vdi, _mm256_loadu_pd(Ki + t + 4u),
            _mm256_mul_pd(vdj, _mm256_loadu_pd(Kj + t + 4u)));
        _mm256_storeu_pd(
            G + t, _mm256_fmadd_pd(_mm256_loadu_pd(y_sgn + t), s0,
                                   _mm256_loadu_pd(G + t)));
        _mm256_storeu_pd(
            G + t + 4u,
            _mm256_fmadd_pd(_mm256_loadu_pd(y_sgn + t + 4u), s1,
                            _mm256_loadu_pd(G + t + 4u)));
    }
    for (; t + 4u <= l; t += 4u) {
        __m256d s0 = _mm256_fmadd_pd(
            vdi, _mm256_loadu_pd(Ki + t),
            _mm256_mul_pd(vdj, _mm256_loadu_pd(Kj + t)));
        _mm256_storeu_pd(
            G + t, _mm256_fmadd_pd(_mm256_loadu_pd(y_sgn + t), s0,
                                   _mm256_loadu_pd(G + t)));
    }
    for (; t < l; ++t) {
        G[t] += y_sgn[t] * (d_ai * Ki[t] + d_aj * Kj[t]);
    }
}
#else
#define CRATER_KSVM_CAN_AVX2 0
#endif

/* =========================================================================
 * Kernel Evaluation & LRU Kernel Row Cache
 * ========================================================================= */
static double compute_gamma_scale(const CraterMatrixView *X) {
    size_t n = X->n_rows, d = X->n_cols;
    size_t total = n * d;
    if (total == 0u) {
        return 1.0;
    }
    double mean = 0.0;
    for (size_t i = 0u; i < n; ++i) {
        const double *row = X->data + i * X->stride;
        for (size_t j = 0u; j < d; ++j) {
            mean += row[j];
        }
    }
    mean /= (double)total;
    double var = 0.0;
    for (size_t i = 0u; i < n; ++i) {
        const double *row = X->data + i * X->stride;
        for (size_t j = 0u; j < d; ++j) {
            double diff = row[j] - mean;
            var += diff * diff;
        }
    }
    var /= (double)total;
    if (var <= 1e-15) {
        return 1.0 / (double)d;
    }
    return 1.0 / ((double)d * var);
}

static inline double eval_kernel_pair(CraterKernelType kt, double gamma,
                                      double coef0, int degree, size_t d,
                                      const double *a, double norm_a,
                                      const double *b, double norm_b) {
    if (kt == CRATER_KERNEL_RBF) {
        double d2 = norm_a + norm_b - 2.0 * crater_ddot(d, a, b);
        if (d2 < 0.0) {
            d2 = 0.0;
        }
        return exp(-gamma * d2);
    }
    double dot = crater_ddot(d, a, b);
    if (kt == CRATER_KERNEL_LINEAR) {
        return dot;
    }
    if (kt == CRATER_KERNEL_POLY) {
        return pow(gamma * dot + coef0, (double)degree);
    }
    return tanh(gamma * dot + coef0);
}

typedef struct KernelCacheNode {
    int prev;
    int next;
    double *row; /* length n_samples */
} KernelCacheNode;

typedef struct KernelCache {
    size_t n_samples;
    size_t d;
    size_t stride;
    const double *X;
    double *x_norms;
    CraterKernelType kt;
    double gamma;
    double coef0;
    int degree;

    size_t max_rows;
    size_t used_rows;
    int lru_head; /* most recently used */
    int lru_tail; /* least recently used */
    KernelCacheNode *nodes;
} KernelCache;

static CraterStatus kcache_init(KernelCache *kc, const double *X, size_t n,
                                size_t d, size_t stride, CraterKernelType kt,
                                double gamma, double coef0, int degree,
                                size_t cache_mb) {
    memset(kc, 0, sizeof(*kc));
    kc->n_samples = n;
    kc->d = d;
    kc->stride = stride;
    kc->X = X;
    kc->kt = kt;
    kc->gamma = gamma;
    kc->coef0 = coef0;
    kc->degree = degree;
    kc->lru_head = -1;
    kc->lru_tail = -1;

    size_t bytes = (cache_mb > 0u ? cache_mb : 64u) * 1024u * 1024u;
    size_t row_bytes = n * sizeof(double);
    kc->max_rows = row_bytes > 0u ? (bytes / row_bytes) : n;
    if (kc->max_rows < 4u) {
        kc->max_rows = 4u;
    }
    if (kc->max_rows > n) {
        kc->max_rows = n;
    }

    kc->x_norms =
        (double *)crater_aligned_alloc(CRATER_SIMD_ALIGN, n * sizeof(double));
    kc->nodes = (KernelCacheNode *)calloc(n, sizeof(KernelCacheNode));
    if (!kc->x_norms || !kc->nodes) {
        crater_aligned_free(kc->x_norms);
        free(kc->nodes);
        return CRATER_ERR_OOM;
    }
    for (size_t i = 0u; i < n; ++i) {
        kc->x_norms[i] = crater_dnrm2_sq(d, X + i * stride);
        kc->nodes[i].prev = -1;
        kc->nodes[i].next = -1;
    }
    return CRATER_OK;
}

static void kcache_destroy(KernelCache *kc) {
    if (!kc) {
        return;
    }
    if (kc->nodes) {
        for (size_t i = 0u; i < kc->n_samples; ++i) {
            crater_aligned_free(kc->nodes[i].row);
        }
        free(kc->nodes);
    }
    crater_aligned_free(kc->x_norms);
    memset(kc, 0, sizeof(*kc));
}

static void kcache_move_to_front(KernelCache *kc, int idx) {
    if (kc->lru_head == idx) {
        return;
    }
    KernelCacheNode *nd = &kc->nodes[idx];
    if (nd->prev >= 0) {
        kc->nodes[nd->prev].next = nd->next;
    }
    if (nd->next >= 0) {
        kc->nodes[nd->next].prev = nd->prev;
    }
    if (kc->lru_tail == idx) {
        kc->lru_tail = nd->prev;
    }
    nd->prev = -1;
    nd->next = kc->lru_head;
    if (kc->lru_head >= 0) {
        kc->nodes[kc->lru_head].prev = idx;
    }
    kc->lru_head = idx;
    if (kc->lru_tail < 0) {
        kc->lru_tail = idx;
    }
}

static const double *kcache_get_row(KernelCache *kc, size_t i) {
    int idx = (int)i;
    if (kc->nodes[idx].row) {
        kcache_move_to_front(kc, idx);
        return kc->nodes[idx].row;
    }
    double *buf = NULL;
    if (kc->used_rows < kc->max_rows) {
        buf = (double *)crater_aligned_alloc(CRATER_SIMD_ALIGN,
                                             kc->n_samples * sizeof(double));
        if (!buf) {
            return NULL;
        }
        kc->used_rows++;
    } else {
        /* Evict LRU tail */
        int victim = kc->lru_tail;
        buf = kc->nodes[victim].row;
        kc->nodes[victim].row = NULL;
        int prev = kc->nodes[victim].prev;
        if (prev >= 0) {
            kc->nodes[prev].next = -1;
        } else {
            kc->lru_head = -1;
        }
        kc->lru_tail = prev;
        kc->nodes[victim].prev = -1;
        kc->nodes[victim].next = -1;
    }

    /* Compute row i via GEMV for dot products + kernel nonlinearity */
    const double *xi = kc->X + i * kc->stride;
    size_t n = kc->n_samples;
    crater_dgemv(false, n, kc->d, 1.0, kc->X, kc->stride, xi, 0.0, buf);
    if (kc->kt == CRATER_KERNEL_RBF) {
        double ni = kc->x_norms[i];
        double mg = -kc->gamma;
        for (size_t j = 0u; j < n; ++j) {
            double d2 = ni + kc->x_norms[j] - 2.0 * buf[j];
            buf[j] = d2 > 0.0 ? exp(mg * d2) : 1.0;
        }
    } else if (kc->kt == CRATER_KERNEL_POLY) {
        for (size_t j = 0u; j < n; ++j) {
            buf[j] = pow(kc->gamma * buf[j] + kc->coef0, (double)kc->degree);
        }
    } else if (kc->kt == CRATER_KERNEL_SIGMOID) {
        for (size_t j = 0u; j < n; ++j) {
            buf[j] = tanh(kc->gamma * buf[j] + kc->coef0);
        }
    }

    kc->nodes[idx].row = buf;
    kc->nodes[idx].prev = -1;
    kc->nodes[idx].next = kc->lru_head;
    if (kc->lru_head >= 0) {
        kc->nodes[kc->lru_head].prev = idx;
    }
    kc->lru_head = idx;
    if (kc->lru_tail < 0) {
        kc->lru_tail = idx;
    }
    return buf;
}

/* =========================================================================
 * General LIBSVM SMO Solver with WSS3 (Second-Order Working Set Selection)
 * Solves: min 0.5 * alpha^T Q alpha + p^T alpha
 *         s.t. 0 <= alpha_t <= C,  y^T alpha = 0
 * where Q_{st} = y_s * y_t * K(idx[s], idx[t]), y_t in {-1, +1}.
 * Supports both SVC (l = n, idx[t] = t) and SVR (l = 2n, idx[t] = t % n).
 * ========================================================================= */
static CraterStatus smo_solve(KernelCache *kc, size_t l, const size_t *sample_idx,
                              const double *y_sgn, const double *p_lin,
                              const double *C_vec, double C, double tol,
                              size_t max_iter, double *alpha_out,
                              double *rho_out) {
    double *alpha =
        (double *)crater_aligned_calloc(CRATER_SIMD_ALIGN, l, sizeof(double));
    double *G =
        (double *)crater_aligned_alloc(CRATER_SIMD_ALIGN, l * sizeof(double));
    double *QD =
        (double *)crater_aligned_alloc(CRATER_SIMD_ALIGN, l * sizeof(double));
    if (!alpha || !G || !QD) {
        crater_aligned_free(alpha);
        crater_aligned_free(G);
        crater_aligned_free(QD);
        return CRATER_ERR_OOM;
    }

    for (size_t t = 0u; t < l; ++t) {
        G[t] = p_lin[t];
        size_t si = sample_idx[t];
        const double *xi = kc->X + si * kc->stride;
        QD[t] = eval_kernel_pair(kc->kt, kc->gamma, kc->coef0, kc->degree, kc->d,
                                 xi, kc->x_norms[si], xi, kc->x_norms[si]);
    }

    const double tau = 1e-12;
    size_t max_it = max_iter > 0u ? max_iter : (l * 100u > 10000u ? l * 100u : 10000u);

    for (size_t iter = 0u; iter < max_it; ++iter) {
        /* Step 1: select i maximizing -y_t * G_t over I_up */
        double Gmax = -DBL_MAX;
        double Gmax2 = -DBL_MAX;
        size_t i_best = l;
        for (size_t t = 0u; t < l; ++t) {
            double Ct = C_vec ? C_vec[t] : C;
            if (y_sgn[t] > 0.0) {
                if (alpha[t] < Ct) {
                    double v = -G[t];
                    if (v >= Gmax) {
                        Gmax = v;
                        i_best = t;
                    }
                }
            } else {
                if (alpha[t] > 0.0) {
                    double v = G[t];
                    if (v >= Gmax) {
                        Gmax = v;
                        i_best = t;
                    }
                }
            }
        }
        if (i_best == l) {
            break;
        }

        const double *Ki = kcache_get_row(kc, sample_idx[i_best]);
        if (!Ki) {
            crater_aligned_free(alpha);
            crater_aligned_free(G);
            crater_aligned_free(QD);
            return CRATER_ERR_OOM;
        }

        /* Step 2: select j minimizing -b^2/a over I_low (WSS3) */
        double obj_diff_min = DBL_MAX;
        size_t j_best = l;
        double qd_i = QD[i_best];
        for (size_t t = 0u; t < l; ++t) {
            double Ct = C_vec ? C_vec[t] : C;
            if (y_sgn[t] > 0.0) {
                if (alpha[t] > 0.0) {
                    double grad_diff = Gmax + G[t];
                    if (G[t] >= Gmax2) {
                        Gmax2 = G[t];
                    }
                    if (grad_diff > 0.0) {
                        double quad_coef = qd_i + QD[t] - 2.0 * Ki[sample_idx[t]];
                        if (quad_coef <= 0.0) {
                            quad_coef = tau;
                        }
                        double obj_diff = -(grad_diff * grad_diff) / quad_coef;
                        if (obj_diff <= obj_diff_min) {
                            obj_diff_min = obj_diff;
                            j_best = t;
                        }
                    }
                }
            } else {
                if (alpha[t] < Ct) {
                    double grad_diff = Gmax - G[t];
                    if (-G[t] >= Gmax2) {
                        Gmax2 = -G[t];
                    }
                    if (grad_diff > 0.0) {
                        double quad_coef = qd_i + QD[t] - 2.0 * Ki[sample_idx[t]];
                        if (quad_coef <= 0.0) {
                            quad_coef = tau;
                        }
                        double obj_diff = -(grad_diff * grad_diff) / quad_coef;
                        if (obj_diff <= obj_diff_min) {
                            obj_diff_min = obj_diff;
                            j_best = t;
                        }
                    }
                }
            }
        }

        if (Gmax + Gmax2 < tol || j_best == l) {
            break;
        }

        /* Fetch row j (re-fetch i if cache evicted it — max_rows >= 4 prevents eviction) */
        const double *Kj = kcache_get_row(kc, sample_idx[j_best]);
        Ki = kcache_get_row(kc, sample_idx[i_best]);
        if (!Ki || !Kj) {
            crater_aligned_free(alpha);
            crater_aligned_free(G);
            crater_aligned_free(QD);
            return CRATER_ERR_OOM;
        }

        double old_ai = alpha[i_best];
        double old_aj = alpha[j_best];
        double yi = y_sgn[i_best];
        double yj = y_sgn[j_best];
        double Ci = C_vec ? C_vec[i_best] : C;
        double Cj = C_vec ? C_vec[j_best] : C;
        double quad_coef = QD[i_best] + QD[j_best] - 2.0 * Ki[sample_idx[j_best]];
        if (quad_coef <= 0.0) {
            quad_coef = tau;
        }

        if (yi != yj) {
            double delta = (-G[i_best] - G[j_best]) / quad_coef;
            double diff = old_ai - old_aj;
            double new_ai = old_ai + delta;
            double new_aj = old_aj + delta;
            if (diff > 0.0) {
                if (new_aj < 0.0) {
                    new_aj = 0.0;
                    new_ai = diff;
                }
            } else {
                if (new_ai < 0.0) {
                    new_ai = 0.0;
                    new_aj = -diff;
                }
            }
            if (diff > Ci - Cj) {
                if (new_ai > Ci) {
                    new_ai = Ci;
                    new_aj = Ci - diff;
                }
            } else {
                if (new_aj > Cj) {
                    new_aj = Cj;
                    new_ai = Cj + diff;
                }
            }
            alpha[i_best] = new_ai;
            alpha[j_best] = new_aj;
        } else {
            double delta = (G[i_best] - G[j_best]) / quad_coef;
            double sum = old_ai + old_aj;
            double new_ai = old_ai - delta;
            double new_aj = old_aj + delta;
            if (sum > Ci) {
                if (new_ai > Ci) {
                    new_ai = Ci;
                    new_aj = sum - Ci;
                }
            } else {
                if (new_aj < 0.0) {
                    new_aj = 0.0;
                    new_ai = sum;
                }
            }
            if (sum > Cj) {
                if (new_aj > Cj) {
                    new_aj = Cj;
                    new_ai = sum - Cj;
                }
            } else {
                if (new_ai < 0.0) {
                    new_ai = 0.0;
                    new_aj = sum;
                }
            }
            alpha[i_best] = new_ai;
            alpha[j_best] = new_aj;
        }

        double d_ai = (alpha[i_best] - old_ai) * yi;
        double d_aj = (alpha[j_best] - old_aj) * yj;
        if (sample_idx[l - 1u] == l - 1u) {
            /* Direct SVC case: runtime-dispatched AVX2/FMA gradient update */
#if CRATER_KSVM_CAN_AVX2
            if (ksvm_has_avx2_fma()) {
                smo_update_grad_avx2(l, d_ai, d_aj, Ki, Kj, y_sgn, G);
            } else
#endif
            {
                for (size_t t = 0u; t < l; ++t) {
                    G[t] += y_sgn[t] * (d_ai * Ki[t] + d_aj * Kj[t]);
                }
            }
        } else {
            for (size_t t = 0u; t < l; ++t) {
                size_t st = sample_idx[t];
                G[t] += y_sgn[t] * (d_ai * Ki[st] + d_aj * Kj[st]);
            }
        }
    }

    /* Compute rho (exact LIBSVM calculate_rho) */
    size_t nr_free = 0u;
    double sum_free = 0.0;
    double ub = DBL_MAX, lb = -DBL_MAX;
    for (size_t t = 0u; t < l; ++t) {
        double Ct = C_vec ? C_vec[t] : C;
        if (Ct <= 0.0) {
            continue;
        }
        double yG = y_sgn[t] * G[t];
        if (alpha[t] >= Ct) {
            if (y_sgn[t] < 0.0) {
                if (yG < ub) {
                    ub = yG;
                }
            } else {
                if (yG > lb) {
                    lb = yG;
                }
            }
        } else if (alpha[t] <= 0.0) {
            if (y_sgn[t] > 0.0) {
                if (yG < ub) {
                    ub = yG;
                }
            } else {
                if (yG > lb) {
                    lb = yG;
                }
            }
        } else {
            nr_free++;
            sum_free += yG;
        }
    }
    *rho_out = nr_free > 0u ? (sum_free / (double)nr_free) : (0.5 * (ub + lb));

    memcpy(alpha_out, alpha, l * sizeof(double));
    crater_aligned_free(alpha);
    crater_aligned_free(G);
    crater_aligned_free(QD);
    return CRATER_OK;
}

/* Batch kernel evaluation between X_eval (n_eval x d) and SV (n_sv x d), weighted by dual_coef */
static CraterStatus svm_eval_scores(const CraterMatrixView *X,
                                    const double *sv, const double *dual_coef,
                                    size_t n_sv, double intercept,
                                    CraterKernelType kt, double gamma,
                                    double coef0, int degree,
                                    double *scores_out) {
    size_t n = X->n_rows, d = X->n_cols;
    if (n_sv == 0u) {
        for (size_t i = 0u; i < n; ++i) {
            scores_out[i] = intercept;
        }
        return CRATER_OK;
    }

    /* Process in blocks of 256 rows to bound scratch memory while leveraging GEMM */
    const size_t BLK = 256u;
    double *Kbuf = (double *)crater_aligned_alloc(CRATER_SIMD_ALIGN,
                                                  BLK * n_sv * sizeof(double));
    double *sv_norms =
        (double *)crater_aligned_alloc(CRATER_SIMD_ALIGN, n_sv * sizeof(double));
    if (!Kbuf || !sv_norms) {
        crater_aligned_free(Kbuf);
        crater_aligned_free(sv_norms);
        return CRATER_ERR_OOM;
    }
    if (kt == CRATER_KERNEL_RBF) {
        for (size_t j = 0u; j < n_sv; ++j) {
            sv_norms[j] = crater_dnrm2_sq(d, sv + j * d);
        }
    }

    for (size_t r0 = 0u; r0 < n; r0 += BLK) {
        size_t nb = (r0 + BLK <= n) ? BLK : (n - r0);
        const double *Xb = X->data + r0 * X->stride;
        crater_dgemm(false, true, nb, n_sv, d, 1.0, Xb, X->stride, sv, d, 0.0,
                     Kbuf, n_sv);
        if (kt == CRATER_KERNEL_RBF) {
            double mg = -gamma;
            for (size_t i = 0u; i < nb; ++i) {
                double xn = crater_dnrm2_sq(d, Xb + i * X->stride);
                double *krow = Kbuf + i * n_sv;
                for (size_t j = 0u; j < n_sv; ++j) {
                    double d2 = xn + sv_norms[j] - 2.0 * krow[j];
                    krow[j] = d2 > 0.0 ? exp(mg * d2) : 1.0;
                }
            }
        } else if (kt == CRATER_KERNEL_POLY) {
            for (size_t idx = 0u; idx < nb * n_sv; ++idx) {
                Kbuf[idx] = pow(gamma * Kbuf[idx] + coef0, (double)degree);
            }
        } else if (kt == CRATER_KERNEL_SIGMOID) {
            for (size_t idx = 0u; idx < nb * n_sv; ++idx) {
                Kbuf[idx] = tanh(gamma * Kbuf[idx] + coef0);
            }
        }
        crater_dgemv(false, nb, n_sv, 1.0, Kbuf, n_sv, dual_coef, 0.0,
                     scores_out + r0);
        for (size_t i = 0u; i < nb; ++i) {
            scores_out[r0 + i] += intercept;
        }
    }

    crater_aligned_free(Kbuf);
    crater_aligned_free(sv_norms);
    return CRATER_OK;
}

/* =========================================================================
 * Kernel SVC (Binary & One-vs-One Multiclass)
 * ========================================================================= */
void crater_svc_init(CraterSVC *m, double C, CraterKernelType kernel,
                     double gamma, double coef0, int degree, double tol,
                     size_t max_iter) {
    memset(m, 0, sizeof(*m));
    m->C = C > 0.0 ? C : 1.0;
    m->kernel = kernel;
    m->gamma = gamma;
    m->coef0 = coef0;
    m->degree = degree > 0 ? degree : 3;
    m->tol = tol > 0.0 ? tol : 1e-3;
    m->max_iter = max_iter;
    m->cache_mb = 64u;
}

void crater_svc_set_probability(CraterSVC *m, bool enable) {
    if (m) {
        m->probability = enable;
    }
}

void crater_svc_set_balanced(CraterSVC *m, bool balanced) {
    if (m) {
        m->class_weight_balanced = balanced;
    }
}

void crater_svc_destroy(CraterSVC *m) {
    if (!m) {
        return;
    }
    if (m->models) {
        for (size_t i = 0u; i < m->n_models; ++i) {
            crater_aligned_free(m->models[i].sv);
            crater_aligned_free(m->models[i].dual_coef);
        }
        free(m->models);
    }
    crater_aligned_free(m->classes);
    crater_aligned_free(m->platt_a);
    crater_aligned_free(m->platt_b);
    memset(m, 0, sizeof(*m));
}

/*
 * Lin, Lin & Weng (2007) improved Platt sigmoid calibration:
 *   P(y = +1 | f) = 1 / (1 + exp(A * f + B))
 */
static void platt_sigmoid_train(size_t n, const double *dec_values,
                                const double *y_pm1, double *A_out,
                                double *B_out) {
    double prior1 = 0.0, prior0 = 0.0;
    for (size_t i = 0u; i < n; ++i) {
        if (y_pm1[i] > 0.0) {
            prior1 += 1.0;
        } else {
            prior0 += 1.0;
        }
    }
    double hi_target = (prior1 + 1.0) / (prior1 + 2.0);
    double lo_target = 1.0 / (prior0 + 2.0);
    double A = 0.0;
    double B = log((prior0 + 1.0) / (prior1 + 1.0));
    double fval = 0.0;
    for (size_t i = 0u; i < n; ++i) {
        double ti = (y_pm1[i] > 0.0) ? hi_target : lo_target;
        double fApB = dec_values[i] * A + B;
        if (fApB >= 0.0) {
            fval += ti * fApB + log1p(exp(-fApB));
        } else {
            fval += (ti - 1.0) * fApB + log1p(exp(fApB));
        }
    }
    const double sigma = 1e-12;
    const double min_step = 1e-10;
    for (int iter = 0; iter < 100; ++iter) {
        double h11 = sigma, h22 = sigma, h21 = 0.0;
        double g1 = 0.0, g2 = 0.0;
        for (size_t i = 0u; i < n; ++i) {
            double ti = (y_pm1[i] > 0.0) ? hi_target : lo_target;
            double fApB = dec_values[i] * A + B;
            double p, q;
            if (fApB >= 0.0) {
                double e = exp(-fApB);
                p = e / (1.0 + e);
                q = 1.0 / (1.0 + e);
            } else {
                double e = exp(fApB);
                p = 1.0 / (1.0 + e);
                q = e / (1.0 + e);
            }
            double d2 = p * q;
            h11 += dec_values[i] * dec_values[i] * d2;
            h22 += d2;
            h21 += dec_values[i] * d2;
            double d1 = ti - p;
            g1 += dec_values[i] * d1;
            g2 += d1;
        }
        if (fabs(g1) < 1e-5 && fabs(g2) < 1e-5) {
            break;
        }
        double det = h11 * h22 - h21 * h21;
        if (fabs(det) < 1e-30) {
            break;
        }
        double dA = -(h22 * g1 - h21 * g2) / det;
        double dB = -(-h21 * g1 + h11 * g2) / det;
        double gd = g1 * dA + g2 * dB;
        double stepsize = 1.0;
        while (stepsize >= min_step) {
            double newA = A + stepsize * dA;
            double newB = B + stepsize * dB;
            double newf = 0.0;
            for (size_t i = 0u; i < n; ++i) {
                double ti = (y_pm1[i] > 0.0) ? hi_target : lo_target;
                double fApB = dec_values[i] * newA + newB;
                if (fApB >= 0.0) {
                    newf += ti * fApB + log1p(exp(-fApB));
                } else {
                    newf += (ti - 1.0) * fApB + log1p(exp(fApB));
                }
            }
            if (newf < fval + 1e-4 * stepsize * gd) {
                A = newA;
                B = newB;
                fval = newf;
                break;
            }
            stepsize *= 0.5;
        }
        if (stepsize < min_step) {
            break;
        }
    }
    *A_out = A;
    *B_out = B;
}

static inline double platt_sigmoid_predict(double f, double A, double B) {
    double fApB = f * A + B;
    if (fApB >= 0.0) {
        double e = exp(-fApB);
        return e / (1.0 + e);
    }
    return 1.0 / (1.0 + exp(fApB));
}

static CraterStatus fit_binary_svc_subproblem(
    const CraterMatrixView *X_sub, const double *y_pm1, const double *sw_sub,
    double C, CraterKernelType kt, double gamma, double coef0, int degree,
    double tol, size_t max_iter, size_t cache_mb,
    CraterBinarySvmModel *out_model);

static CraterStatus fit_binary_platt_cv(
    const CraterMatrixView *X_sub, const double *y_pm1, const double *sw_sub,
    double C, CraterKernelType kt, double gamma, double coef0, int degree,
    double tol, size_t max_iter, size_t cache_mb, double *A_out,
    double *B_out) {
    size_t n = X_sub->n_rows, d = X_sub->n_cols;
    size_t n_folds = n >= 6u ? 3u : 2u;
    if (n < 4u) {
        *A_out = -1.0;
        *B_out = 0.0;
        return CRATER_OK;
    }
    double *oof = (double *)calloc(n, sizeof(double));
    size_t *fold_id = (size_t *)malloc(n * sizeof(size_t));
    if (!oof || !fold_id) {
        free(oof);
        free(fold_id);
        return CRATER_ERR_OOM;
    }
    /* Stratified round-robin fold assignment */
    size_t p_cnt = 0u, n_cnt = 0u;
    for (size_t i = 0u; i < n; ++i) {
        if (y_pm1[i] > 0.0) {
            fold_id[i] = (p_cnt++) % n_folds;
        } else {
            fold_id[i] = (n_cnt++) % n_folds;
        }
    }

    CraterStatus st = CRATER_OK;
    for (size_t fold = 0u; fold < n_folds && st == CRATER_OK; ++fold) {
        size_t n_tr = 0u, n_va = 0u;
        for (size_t i = 0u; i < n; ++i) {
            if (fold_id[i] == fold) {
                n_va++;
            } else {
                n_tr++;
            }
        }
        if (n_tr < 2u || n_va == 0u) {
            continue;
        }
        CraterMatrix X_tr, X_va;
        st = crater_matrix_init(&X_tr, n_tr, d);
        if (st == CRATER_OK) {
            st = crater_matrix_init(&X_va, n_va, d);
        }
        double *y_tr = (double *)malloc(n_tr * sizeof(double));
        double *w_tr = sw_sub ? (double *)malloc(n_tr * sizeof(double)) : NULL;
        double *va_scores = (double *)malloc(n_va * sizeof(double));
        if (st != CRATER_OK || !y_tr || (sw_sub && !w_tr) || !va_scores) {
            free(y_tr);
            free(w_tr);
            free(va_scores);
            crater_matrix_destroy(&X_tr);
            crater_matrix_destroy(&X_va);
            st = CRATER_ERR_OOM;
            break;
        }
        size_t pt = 0u, pv = 0u;
        for (size_t i = 0u; i < n; ++i) {
            if (fold_id[i] == fold) {
                memcpy(X_va.data + pv * d, X_sub->data + i * X_sub->stride,
                       d * sizeof(double));
                pv++;
            } else {
                memcpy(X_tr.data + pt * d, X_sub->data + i * X_sub->stride,
                       d * sizeof(double));
                y_tr[pt] = y_pm1[i];
                if (w_tr) {
                    w_tr[pt] = sw_sub[i];
                }
                pt++;
            }
        }
        CraterBinarySvmModel fm;
        memset(&fm, 0, sizeof(fm));
        CraterMatrixView trv = crater_matrix_as_view(&X_tr);
        CraterMatrixView vav = crater_matrix_as_view(&X_va);
        st = fit_binary_svc_subproblem(&trv, y_tr, w_tr, C, kt, gamma, coef0,
                                       degree, tol, max_iter, cache_mb, &fm);
        if (st == CRATER_OK) {
            st = svm_eval_scores(&vav, fm.sv, fm.dual_coef, fm.n_sv,
                                 fm.intercept, kt, gamma, coef0, degree,
                                 va_scores);
            if (st == CRATER_OK) {
                pv = 0u;
                for (size_t i = 0u; i < n; ++i) {
                    if (fold_id[i] == fold) {
                        oof[i] = va_scores[pv++];
                    }
                }
            }
        }
        crater_aligned_free(fm.sv);
        crater_aligned_free(fm.dual_coef);
        free(y_tr);
        free(w_tr);
        free(va_scores);
        crater_matrix_destroy(&X_tr);
        crater_matrix_destroy(&X_va);
    }

    if (st == CRATER_OK) {
        platt_sigmoid_train(n, oof, y_pm1, A_out, B_out);
    }
    free(oof);
    free(fold_id);
    return st;
}

static CraterStatus fit_binary_svc_subproblem(
    const CraterMatrixView *X_sub, const double *y_pm1, const double *sw_sub,
    double C, CraterKernelType kt, double gamma, double coef0, int degree,
    double tol, size_t max_iter, size_t cache_mb,
    CraterBinarySvmModel *out_model) {
    size_t n = X_sub->n_rows, d = X_sub->n_cols;
    KernelCache kc;
    CraterStatus st = kcache_init(&kc, X_sub->data, n, d, X_sub->stride, kt,
                                  gamma, coef0, degree, cache_mb);
    if (st != CRATER_OK) {
        return st;
    }
    size_t *sidx = (size_t *)calloc(n, sizeof(size_t));
    double *p_lin = (double *)calloc(n, sizeof(double));
    double *alpha = (double *)calloc(n, sizeof(double));
    double *C_vec = sw_sub ? (double *)calloc(n, sizeof(double)) : NULL;
    if (!sidx || !p_lin || !alpha || (sw_sub && !C_vec)) {
        free(sidx);
        free(p_lin);
        free(alpha);
        free(C_vec);
        kcache_destroy(&kc);
        return CRATER_ERR_OOM;
    }
    for (size_t i = 0u; i < n; ++i) {
        sidx[i] = i;
        p_lin[i] = -1.0;
        if (C_vec) {
            C_vec[i] = C * sw_sub[i];
        }
    }
    double rho = 0.0;
    st = smo_solve(&kc, n, sidx, y_pm1, p_lin, C_vec, C, tol, max_iter, alpha,
                   &rho);
    free(C_vec);
    if (st == CRATER_OK) {
        size_t n_sv = 0u;
        for (size_t i = 0u; i < n; ++i) {
            if (alpha[i] > 1e-12) {
                n_sv++;
            }
        }
        out_model->n_sv = n_sv;
        out_model->intercept = -rho;
        if (n_sv > 0u) {
            out_model->sv = (double *)crater_aligned_alloc(
                CRATER_SIMD_ALIGN, n_sv * d * sizeof(double));
            out_model->dual_coef = (double *)crater_aligned_alloc(
                CRATER_SIMD_ALIGN, n_sv * sizeof(double));
            if (!out_model->sv || !out_model->dual_coef) {
                crater_aligned_free(out_model->sv);
                crater_aligned_free(out_model->dual_coef);
                out_model->sv = NULL;
                out_model->dual_coef = NULL;
                st = CRATER_ERR_OOM;
            } else {
                size_t k = 0u;
                for (size_t i = 0u; i < n; ++i) {
                    if (alpha[i] > 1e-12) {
                        memcpy(out_model->sv + k * d,
                               X_sub->data + i * X_sub->stride,
                               d * sizeof(double));
                        out_model->dual_coef[k] = y_pm1[i] * alpha[i];
                        k++;
                    }
                }
            }
        }
    }
    free(sidx);
    free(p_lin);
    free(alpha);
    kcache_destroy(&kc);
    return st;
}

CraterStatus crater_svc_fit(CraterSVC *m, const CraterMatrixView *X,
                            const int64_t *y, const double *sample_weight) {
    if (!m || !X || !X->data || !y || X->n_rows == 0u || X->n_cols == 0u ||
        !(m->C > 0.0)) {
        return CRATER_ERR_INVALID_ARG;
    }
    double C = m->C, gamma = m->gamma, coef0 = m->coef0, tol = m->tol;
    CraterKernelType kt = m->kernel;
    int degree = m->degree;
    size_t max_iter = m->max_iter, cache_mb = m->cache_mb;
    bool prob = m->probability, balanced = m->class_weight_balanced;
    crater_svc_destroy(m);
    m->C = C;
    m->kernel = kt;
    m->gamma = gamma;
    m->coef0 = coef0;
    m->degree = degree;
    m->tol = tol;
    m->max_iter = max_iter;
    m->cache_mb = cache_mb > 0u ? cache_mb : 64u;
    m->probability = prob;
    m->class_weight_balanced = balanced;
    m->gamma_eff = gamma > 0.0 ? gamma : compute_gamma_scale(X);

    CraterLabelEncoder le;
    crater_label_encoder_init(&le);
    CraterStatus st = crater_label_encoder_fit(&le, y, X->n_rows);
    if (st != CRATER_OK || le.n_classes < 2u) {
        crater_label_encoder_destroy(&le);
        return st != CRATER_OK ? st : CRATER_ERR_INVALID_ARG;
    }
    size_t n = X->n_rows, d = X->n_cols, k = le.n_classes;
    int64_t *y_idx = (int64_t *)malloc(n * sizeof(int64_t));
    if (!y_idx) {
        crater_label_encoder_destroy(&le);
        return CRATER_ERR_OOM;
    }
    crater_label_encoder_transform(&le, y, n, y_idx);
    double *eff_w = NULL;
    st = crater_compute_clf_weights(y_idx, n, k, sample_weight, balanced, &eff_w);
    free(y_idx);
    if (st != CRATER_OK) {
        crater_label_encoder_destroy(&le);
        return st;
    }

    size_t n_models = (k * (k - 1u)) / 2u;
    m->n_features = d;
    m->n_classes = k;
    m->n_models = n_models;
    m->classes = (int64_t *)crater_aligned_alloc(CRATER_SIMD_ALIGN,
                                                 k * sizeof(int64_t));
    m->models = (CraterBinarySvmModel *)calloc(n_models,
                                               sizeof(CraterBinarySvmModel));
    if (prob) {
        m->platt_a = (double *)crater_aligned_calloc(CRATER_SIMD_ALIGN,
                                                     n_models, sizeof(double));
        m->platt_b = (double *)crater_aligned_calloc(CRATER_SIMD_ALIGN,
                                                     n_models, sizeof(double));
    }
    if (!m->classes || !m->models || (prob && (!m->platt_a || !m->platt_b))) {
        crater_aligned_free(eff_w);
        crater_label_encoder_destroy(&le);
        crater_svc_destroy(m);
        return CRATER_ERR_OOM;
    }
    memcpy(m->classes, le.classes, k * sizeof(int64_t));
    crater_label_encoder_destroy(&le);

    if (k == 2u) {
        double *y_pm1 = (double *)malloc(n * sizeof(double));
        if (!y_pm1) {
            crater_aligned_free(eff_w);
            crater_svc_destroy(m);
            return CRATER_ERR_OOM;
        }
        /* Match sklearn convention: classes[1] -> +1, classes[0] -> -1 */
        for (size_t i = 0u; i < n; ++i) {
            y_pm1[i] = (y[i] == m->classes[1]) ? 1.0 : -1.0;
        }
        st = fit_binary_svc_subproblem(X, y_pm1, eff_w, C, kt, m->gamma_eff,
                                       coef0, degree, tol, max_iter,
                                       m->cache_mb, &m->models[0]);
        if (st == CRATER_OK && prob) {
            st = fit_binary_platt_cv(X, y_pm1, eff_w, C, kt, m->gamma_eff,
                                     coef0, degree, tol, max_iter, m->cache_mb,
                                     &m->platt_a[0], &m->platt_b[0]);
        }
        free(y_pm1);
    } else {
        /* One-vs-One pairs (a < b): class a -> +1, class b -> -1 */
        size_t m_idx = 0u;
        for (size_t a = 0u; a < k && st == CRATER_OK; ++a) {
            for (size_t b = a + 1u; b < k && st == CRATER_OK; ++b) {
                size_t cnt = 0u;
                for (size_t i = 0u; i < n; ++i) {
                    if (y[i] == m->classes[a] || y[i] == m->classes[b]) {
                        cnt++;
                    }
                }
                CraterMatrix X_sub;
                st = crater_matrix_init(&X_sub, cnt, d);
                double *y_pm1 = (double *)malloc(cnt * sizeof(double));
                double *w_sub =
                    eff_w ? (double *)malloc(cnt * sizeof(double)) : NULL;
                if (st != CRATER_OK || !y_pm1 || (eff_w && !w_sub)) {
                    free(y_pm1);
                    free(w_sub);
                    crater_matrix_destroy(&X_sub);
                    st = CRATER_ERR_OOM;
                    break;
                }
                size_t pos = 0u;
                for (size_t i = 0u; i < n; ++i) {
                    if (y[i] == m->classes[a] || y[i] == m->classes[b]) {
                        memcpy(X_sub.data + pos * d, X->data + i * X->stride,
                               d * sizeof(double));
                        y_pm1[pos] = (y[i] == m->classes[a]) ? 1.0 : -1.0;
                        if (w_sub) {
                            w_sub[pos] = eff_w[i];
                        }
                        pos++;
                    }
                }
                CraterMatrixView Xsv = crater_matrix_as_view(&X_sub);
                st = fit_binary_svc_subproblem(
                    &Xsv, y_pm1, w_sub, C, kt, m->gamma_eff, coef0, degree, tol,
                    max_iter, m->cache_mb, &m->models[m_idx]);
                if (st == CRATER_OK && prob) {
                    st = fit_binary_platt_cv(
                        &Xsv, y_pm1, w_sub, C, kt, m->gamma_eff, coef0, degree,
                        tol, max_iter, m->cache_mb, &m->platt_a[m_idx],
                        &m->platt_b[m_idx]);
                }
                m_idx++;
                free(y_pm1);
                free(w_sub);
                crater_matrix_destroy(&X_sub);
            }
        }
    }

    crater_aligned_free(eff_w);

    if (st == CRATER_OK) {
        m->fitted = true;
    } else {
        crater_svc_destroy(m);
    }
    return st;
}

CraterStatus crater_svc_decision_function(const CraterSVC *m,
                                          const CraterMatrixView *X,
                                          double *scores_out) {
    if (!m || !X || !X->data || !scores_out) {
        return CRATER_ERR_INVALID_ARG;
    }
    if (!m->fitted) {
        return CRATER_ERR_NOT_FITTED;
    }
    if (X->n_cols != m->n_features) {
        return CRATER_ERR_SHAPE;
    }
    if (m->n_classes == 2u) {
        return svm_eval_scores(X, m->models[0].sv, m->models[0].dual_coef,
                               m->models[0].n_sv, m->models[0].intercept,
                               m->kernel, m->gamma_eff, m->coef0, m->degree,
                               scores_out);
    }
    /* OvO raw pair scores: n x n_models */
    size_t n = X->n_rows;
    double *tmp = (double *)malloc(n * sizeof(double));
    if (!tmp) {
        return CRATER_ERR_OOM;
    }
    for (size_t mi = 0u; mi < m->n_models; ++mi) {
        CraterStatus st = svm_eval_scores(
            X, m->models[mi].sv, m->models[mi].dual_coef, m->models[mi].n_sv,
            m->models[mi].intercept, m->kernel, m->gamma_eff, m->coef0,
            m->degree, tmp);
        if (st != CRATER_OK) {
            free(tmp);
            return st;
        }
        for (size_t i = 0u; i < n; ++i) {
            scores_out[i * m->n_models + mi] = tmp[i];
        }
    }
    free(tmp);
    return CRATER_OK;
}

/* Wu, Lin & Weng (2004) multiclass pairwise probability coupling */
static void multiclass_probability(size_t k, const double *r, double *p) {
    double *Q = (double *)calloc(k * k, sizeof(double));
    double *Qp = (double *)calloc(k, sizeof(double));
    if (!Q || !Qp) {
        free(Q);
        free(Qp);
        for (size_t i = 0u; i < k; ++i) {
            p[i] = 1.0 / (double)k;
        }
        return;
    }
    for (size_t t = 0u; t < k; ++t) {
        p[t] = 1.0 / (double)k;
        Q[t * k + t] = 0.0;
        for (size_t j = 0u; j < t; ++j) {
            Q[t * k + t] += r[j * k + t] * r[j * k + t];
            Q[t * k + j] = Q[j * k + t];
        }
        for (size_t j = t + 1u; j < k; ++j) {
            Q[t * k + t] += r[j * k + t] * r[j * k + t];
            Q[t * k + j] = -r[j * k + t] * r[t * k + j];
        }
    }
    double eps = 0.005 / (double)k;
    for (int iter = 0; iter < 100; ++iter) {
        double pQp = 0.0;
        for (size_t t = 0u; t < k; ++t) {
            Qp[t] = 0.0;
            for (size_t j = 0u; j < k; ++j) {
                Qp[t] += Q[t * k + j] * p[j];
            }
            pQp += p[t] * Qp[t];
        }
        double max_error = 0.0;
        for (size_t t = 0u; t < k; ++t) {
            double err = fabs(Qp[t] - pQp);
            if (err > max_error) {
                max_error = err;
            }
        }
        if (max_error < eps) {
            break;
        }
        for (size_t t = 0u; t < k; ++t) {
            double diff = (-Qp[t] + pQp) / (Q[t * k + t] + 1e-15);
            p[t] += diff;
            pQp = (pQp + diff * (diff * Q[t * k + t] + 2.0 * Qp[t])) /
                  ((1.0 + diff) * (1.0 + diff));
            for (size_t j = 0u; j < k; ++j) {
                Qp[j] = (Qp[j] + diff * Q[t * k + j]) / (1.0 + diff);
                p[j] /= (1.0 + diff);
            }
        }
    }
    free(Q);
    free(Qp);
}

CraterStatus crater_svc_predict_proba(const CraterSVC *m,
                                      const CraterMatrixView *X,
                                      double *proba_out) {
    if (!m || !X || !X->data || !proba_out) {
        return crater_set_last_error(CRATER_ERR_INVALID_ARG,
                                     "crater_svc_predict_proba: invalid arg");
    }
    if (!m->fitted) {
        return crater_set_last_error(CRATER_ERR_NOT_FITTED,
                                     "crater_svc_predict_proba: not fitted");
    }
    if (!m->probability || !m->platt_a || !m->platt_b) {
        return crater_set_last_error(
            CRATER_ERR_UNSUPPORTED,
            "crater_svc_predict_proba: call crater_svc_set_probability(m, true) before fit");
    }
    if (X->n_cols != m->n_features) {
        return CRATER_ERR_SHAPE;
    }
    size_t n = X->n_rows, k = m->n_classes;
    double *scores = (double *)malloc(n * m->n_models * sizeof(double));
    if (!scores) {
        return CRATER_ERR_OOM;
    }
    CraterStatus st = crater_svc_decision_function(m, X, scores);
    if (st == CRATER_OK) {
        if (k == 2u) {
            double A = m->platt_a[0], B = m->platt_b[0];
            for (size_t i = 0u; i < n; ++i) {
                double p1 = platt_sigmoid_predict(scores[i], A, B);
                proba_out[i * 2u + 0u] = 1.0 - p1;
                proba_out[i * 2u + 1u] = p1;
            }
        } else {
            double *r = (double *)calloc(k * k, sizeof(double));
            if (!r) {
                free(scores);
                return CRATER_ERR_OOM;
            }
            for (size_t i = 0u; i < n; ++i) {
                size_t mi = 0u;
                for (size_t a = 0u; a < k; ++a) {
                    r[a * k + a] = 0.0;
                    for (size_t b = a + 1u; b < k; ++b) {
                        double p = platt_sigmoid_predict(
                            scores[i * m->n_models + mi], m->platt_a[mi],
                            m->platt_b[mi]);
                        if (p < 1e-7) {
                            p = 1e-7;
                        }
                        if (p > 1.0 - 1e-7) {
                            p = 1.0 - 1e-7;
                        }
                        r[a * k + b] = p;
                        r[b * k + a] = 1.0 - p;
                        mi++;
                    }
                }
                multiclass_probability(k, r, proba_out + i * k);
            }
            free(r);
        }
    }
    free(scores);
    return st;
}

CraterStatus crater_svc_predict(const CraterSVC *m, const CraterMatrixView *X,
                                int64_t *y_out) {
    if (!m || !X || !y_out) {
        return CRATER_ERR_INVALID_ARG;
    }
    if (!m->fitted) {
        return CRATER_ERR_NOT_FITTED;
    }
    size_t n = X->n_rows, k = m->n_classes;
    double *scores = (double *)malloc(n * m->n_models * sizeof(double));
    if (!scores) {
        return CRATER_ERR_OOM;
    }
    CraterStatus st = crater_svc_decision_function(m, X, scores);
    if (st == CRATER_OK) {
        if (k == 2u) {
            for (size_t i = 0u; i < n; ++i) {
                y_out[i] = scores[i] >= 0.0 ? m->classes[1] : m->classes[0];
            }
        } else {
            size_t *votes = (size_t *)malloc(k * sizeof(size_t));
            if (!votes) {
                free(scores);
                return CRATER_ERR_OOM;
            }
            for (size_t i = 0u; i < n; ++i) {
                memset(votes, 0, k * sizeof(size_t));
                size_t mi = 0u;
                for (size_t a = 0u; a < k; ++a) {
                    for (size_t b = a + 1u; b < k; ++b) {
                        if (scores[i * m->n_models + mi] > 0.0) {
                            votes[a]++;
                        } else {
                            votes[b]++;
                        }
                        mi++;
                    }
                }
                size_t best = 0u;
                for (size_t c = 1u; c < k; ++c) {
                    if (votes[c] > votes[best]) {
                        best = c;
                    }
                }
                y_out[i] = m->classes[best];
            }
            free(votes);
        }
    }
    free(scores);
    return st;
}

CraterStatus crater_svc_save(const CraterSVC *m, CraterWriter *w) {
    if (!m || !w || !m->fitted) {
        return CRATER_ERR_INVALID_ARG;
    }
    crater_writer_begin_model(w, CRATER_MODEL_SVC);
    crater_write_f64(w, m->C);
    crater_write_u32(w, (uint32_t)m->kernel);
    crater_write_f64(w, m->gamma);
    crater_write_f64(w, m->gamma_eff);
    crater_write_f64(w, m->coef0);
    crater_write_i32(w, (int32_t)m->degree);
    crater_write_u64(w, (uint64_t)m->n_features);
    crater_write_i64_array(w, m->classes, m->n_classes);
    crater_write_u64(w, (uint64_t)m->n_models);
    crater_write_u8(w, m->probability ? 1u : 0u);
    if (m->probability) {
        crater_write_f64_array(w, m->platt_a, m->n_models);
        crater_write_f64_array(w, m->platt_b, m->n_models);
    }
    for (size_t i = 0u; i < m->n_models; ++i) {
        crater_write_f64(w, m->models[i].intercept);
        crater_write_f64_array(w, m->models[i].dual_coef, m->models[i].n_sv);
        crater_write_f64_array(w, m->models[i].sv,
                               m->models[i].n_sv * m->n_features);
    }
    return crater_writer_finish_model(w);
}

CraterStatus crater_svc_load(CraterSVC *m, CraterReader *r) {
    if (!m || !r) {
        return CRATER_ERR_INVALID_ARG;
    }
    CraterStatus st = crater_reader_verify_model(r, CRATER_MODEL_SVC, NULL);
    if (st != CRATER_OK) {
        return st;
    }
    crater_svc_destroy(m);
    m->C = crater_read_f64(r);
    m->kernel = (CraterKernelType)crater_read_u32(r);
    m->gamma = crater_read_f64(r);
    m->gamma_eff = crater_read_f64(r);
    m->coef0 = crater_read_f64(r);
    m->degree = (int)crater_read_i32(r);
    m->n_features = (size_t)crater_read_u64(r);
    m->tol = 1e-3;
    m->cache_mb = 64u;
    st = crater_read_i64_array_alloc(r, &m->classes, &m->n_classes);
    if (st != CRATER_OK) {
        crater_svc_destroy(m);
        return st;
    }
    m->n_models = (size_t)crater_read_u64(r);
    m->probability = crater_read_u8(r) != 0u;
    if (r->status != CRATER_OK || m->n_models == 0u || m->n_features == 0u ||
        m->n_models > (r->len - r->pos) / 24u) {
        crater_svc_destroy(m);
        return CRATER_ERR_FORMAT;
    }
    if (m->probability) {
        size_t na = 0u, nb = 0u;
        st = crater_read_f64_array_alloc(r, &m->platt_a, &na);
        if (st == CRATER_OK) {
            st = crater_read_f64_array_alloc(r, &m->platt_b, &nb);
        }
        if (st != CRATER_OK || na != m->n_models || nb != m->n_models) {
            crater_svc_destroy(m);
            return st != CRATER_OK ? st : CRATER_ERR_FORMAT;
        }
    }
    m->models = (CraterBinarySvmModel *)calloc(m->n_models,
                                               sizeof(CraterBinarySvmModel));
    if (!m->models) {
        crater_svc_destroy(m);
        return CRATER_ERR_OOM;
    }
    for (size_t i = 0u; i < m->n_models; ++i) {
        m->models[i].intercept = crater_read_f64(r);
        size_t n_dc = 0u, n_sv_vals = 0u;
        st = crater_read_f64_array_alloc(r, &m->models[i].dual_coef, &n_dc);
        if (st == CRATER_OK) {
            st = crater_read_f64_array_alloc(r, &m->models[i].sv, &n_sv_vals);
        }
        if (st != CRATER_OK || n_sv_vals != n_dc * m->n_features) {
            crater_svc_destroy(m);
            return st != CRATER_OK ? st : CRATER_ERR_FORMAT;
        }
        m->models[i].n_sv = n_dc;
    }
    m->fitted = true;
    return CRATER_OK;
}

/* =========================================================================
 * Kernel SVR (Epsilon-SVR via 2n-variable SMO)
 * ========================================================================= */
void crater_svr_init(CraterSVR *m, double C, double epsilon,
                     CraterKernelType kernel, double gamma, double coef0,
                     int degree, double tol, size_t max_iter) {
    memset(m, 0, sizeof(*m));
    m->C = C > 0.0 ? C : 1.0;
    m->epsilon = epsilon >= 0.0 ? epsilon : 0.1;
    m->kernel = kernel;
    m->gamma = gamma;
    m->coef0 = coef0;
    m->degree = degree > 0 ? degree : 3;
    m->tol = tol > 0.0 ? tol : 1e-3;
    m->max_iter = max_iter;
    m->cache_mb = 64u;
}

void crater_svr_destroy(CraterSVR *m) {
    if (!m) {
        return;
    }
    crater_aligned_free(m->sv);
    crater_aligned_free(m->dual_coef);
    memset(m, 0, sizeof(*m));
}

CraterStatus crater_svr_fit(CraterSVR *m, const CraterMatrixView *X,
                            const double *y, const double *sample_weight) {
    if (!m || !X || !X->data || !y || X->n_rows == 0u || X->n_cols == 0u ||
        !(m->C > 0.0) || m->epsilon < 0.0) {
        return CRATER_ERR_INVALID_ARG;
    }
    CraterStatus wst =
        crater_validate_sample_weight(sample_weight, X->n_rows, NULL);
    if (wst != CRATER_OK) {
        return wst;
    }
    double C = m->C, eps = m->epsilon, gamma = m->gamma, coef0 = m->coef0,
           tol = m->tol;
    CraterKernelType kt = m->kernel;
    int degree = m->degree;
    size_t max_iter = m->max_iter, cache_mb = m->cache_mb;
    crater_svr_destroy(m);
    m->C = C;
    m->epsilon = eps;
    m->kernel = kt;
    m->gamma = gamma;
    m->coef0 = coef0;
    m->degree = degree;
    m->tol = tol;
    m->max_iter = max_iter;
    m->cache_mb = cache_mb > 0u ? cache_mb : 64u;
    m->gamma_eff = gamma > 0.0 ? gamma : compute_gamma_scale(X);
    m->n_features = X->n_cols;

    size_t n = X->n_rows, d = X->n_cols, l = 2u * n;
    KernelCache kc;
    CraterStatus st = kcache_init(&kc, X->data, n, d, X->stride, kt,
                                  m->gamma_eff, coef0, degree, m->cache_mb);
    if (st != CRATER_OK) {
        return st;
    }

    size_t *sidx = (size_t *)calloc(l, sizeof(size_t));
    double *y_sgn = (double *)calloc(l, sizeof(double));
    double *p_lin = (double *)calloc(l, sizeof(double));
    double *alpha = (double *)calloc(l, sizeof(double));
    double *C_vec = sample_weight ? (double *)calloc(l, sizeof(double)) : NULL;
    if (!sidx || !y_sgn || !p_lin || !alpha || (sample_weight && !C_vec)) {
        free(sidx);
        free(y_sgn);
        free(p_lin);
        free(alpha);
        free(C_vec);
        kcache_destroy(&kc);
        return CRATER_ERR_OOM;
    }

    for (size_t i = 0u; i < n; ++i) {
        sidx[i] = i;
        y_sgn[i] = 1.0;
        p_lin[i] = eps - y[i];

        sidx[i + n] = i;
        y_sgn[i + n] = -1.0;
        p_lin[i + n] = eps + y[i];
        if (C_vec) {
            C_vec[i] = C * sample_weight[i];
            C_vec[i + n] = C * sample_weight[i];
        }
    }

    double rho = 0.0;
    st = smo_solve(&kc, l, sidx, y_sgn, p_lin, C_vec, C, tol, max_iter, alpha,
                   &rho);
    free(C_vec);
    if (st == CRATER_OK) {
        size_t n_sv = 0u;
        for (size_t i = 0u; i < n; ++i) {
            if (fabs(alpha[i] - alpha[i + n]) > 1e-12) {
                n_sv++;
            }
        }
        m->n_sv = n_sv;
        m->intercept = -rho;
        if (n_sv > 0u) {
            m->sv = (double *)crater_aligned_alloc(CRATER_SIMD_ALIGN,
                                                   n_sv * d * sizeof(double));
            m->dual_coef = (double *)crater_aligned_alloc(
                CRATER_SIMD_ALIGN, n_sv * sizeof(double));
            if (!m->sv || !m->dual_coef) {
                crater_svr_destroy(m);
                st = CRATER_ERR_OOM;
            } else {
                size_t k = 0u;
                for (size_t i = 0u; i < n; ++i) {
                    double dc = alpha[i] - alpha[i + n];
                    if (fabs(dc) > 1e-12) {
                        memcpy(m->sv + k * d, X->data + i * X->stride,
                               d * sizeof(double));
                        m->dual_coef[k] = dc;
                        k++;
                    }
                }
            }
        }
        if (st == CRATER_OK) {
            m->fitted = true;
        }
    }

    free(sidx);
    free(y_sgn);
    free(p_lin);
    free(alpha);
    kcache_destroy(&kc);
    return st;
}

CraterStatus crater_svr_predict(const CraterSVR *m, const CraterMatrixView *X,
                                double *y_out) {
    if (!m || !X || !X->data || !y_out) {
        return CRATER_ERR_INVALID_ARG;
    }
    if (!m->fitted) {
        return CRATER_ERR_NOT_FITTED;
    }
    if (X->n_cols != m->n_features) {
        return CRATER_ERR_SHAPE;
    }
    return svm_eval_scores(X, m->sv, m->dual_coef, m->n_sv, m->intercept,
                           m->kernel, m->gamma_eff, m->coef0, m->degree, y_out);
}

CraterStatus crater_svr_save(const CraterSVR *m, CraterWriter *w) {
    if (!m || !w || !m->fitted) {
        return CRATER_ERR_INVALID_ARG;
    }
    crater_writer_begin_model(w, CRATER_MODEL_SVR);
    crater_write_f64(w, m->C);
    crater_write_f64(w, m->epsilon);
    crater_write_u32(w, (uint32_t)m->kernel);
    crater_write_f64(w, m->gamma);
    crater_write_f64(w, m->gamma_eff);
    crater_write_f64(w, m->coef0);
    crater_write_i32(w, (int32_t)m->degree);
    crater_write_u64(w, (uint64_t)m->n_features);
    crater_write_f64(w, m->intercept);
    crater_write_f64_array(w, m->dual_coef, m->n_sv);
    crater_write_f64_array(w, m->sv, m->n_sv * m->n_features);
    return crater_writer_finish_model(w);
}

CraterStatus crater_svr_load(CraterSVR *m, CraterReader *r) {
    if (!m || !r) {
        return CRATER_ERR_INVALID_ARG;
    }
    CraterStatus st = crater_reader_verify_model(r, CRATER_MODEL_SVR, NULL);
    if (st != CRATER_OK) {
        return st;
    }
    crater_svr_destroy(m);
    m->C = crater_read_f64(r);
    m->epsilon = crater_read_f64(r);
    m->kernel = (CraterKernelType)crater_read_u32(r);
    m->gamma = crater_read_f64(r);
    m->gamma_eff = crater_read_f64(r);
    m->coef0 = crater_read_f64(r);
    m->degree = (int)crater_read_i32(r);
    m->n_features = (size_t)crater_read_u64(r);
    m->intercept = crater_read_f64(r);
    m->tol = 1e-3;
    m->cache_mb = 64u;
    size_t n_dc = 0u, n_sv_vals = 0u;
    st = crater_read_f64_array_alloc(r, &m->dual_coef, &n_dc);
    if (st == CRATER_OK) {
        st = crater_read_f64_array_alloc(r, &m->sv, &n_sv_vals);
    }
    if (st != CRATER_OK || n_sv_vals != n_dc * m->n_features) {
        crater_svr_destroy(m);
        return st != CRATER_OK ? st : CRATER_ERR_FORMAT;
    }
    m->n_sv = n_dc;
    m->fitted = true;
    return CRATER_OK;
}
