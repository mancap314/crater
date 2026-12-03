#include "crater/neighbors.h"
#include "crater/math.h"
#include "crater/preprocess.h"
#include "crater/thread_pool.h"

#include <float.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>

/* =========================================================================
 * KD-Tree Spatial Index (Axis-Aligned Median Split)
 * ========================================================================= */
struct CraterKDNode {
    int32_t split_dim; /* -1 for leaf */
    double split_val;
    int32_t left;
    int32_t right;
    size_t idx_start;
    size_t idx_end;
};

static void kdtree_destroy(CraterKDTree *kd) {
    if (!kd) {
        return;
    }
    free(kd->nodes);
    free(kd->idx_perm);
    memset(kd, 0, sizeof(*kd));
}

typedef struct KDBuildCtx {
    const double *X;
    size_t n_features;
    size_t leaf_size;
    CraterKDTree *kd;
    size_t cap_nodes;
    CraterStatus status;
} KDBuildCtx;

static void nth_element_dim(const double *X, size_t d, size_t dim,
                            uint32_t *idx, size_t lo, size_t hi, size_t nth) {
    while (hi - lo > 1u) {
        size_t mid = lo + (hi - lo) / 2u;
        double pivot = X[(size_t)idx[mid] * d + dim];
        /* Move pivot to hi - 1 */
        uint32_t tmp = idx[mid];
        idx[mid] = idx[hi - 1u];
        idx[hi - 1u] = tmp;
        size_t store = lo;
        for (size_t i = lo; i + 1u < hi; ++i) {
            if (X[(size_t)idx[i] * d + dim] < pivot) {
                uint32_t t = idx[i];
                idx[i] = idx[store];
                idx[store] = t;
                store++;
            }
        }
        tmp = idx[store];
        idx[store] = idx[hi - 1u];
        idx[hi - 1u] = tmp;
        if (store == nth) {
            return;
        }
        if (nth < store) {
            hi = store;
        } else {
            lo = store + 1u;
        }
    }
}

static int32_t kd_build_rec(KDBuildCtx *ctx, size_t start, size_t end) {
    if (ctx->status != CRATER_OK) {
        return -1;
    }
    if (ctx->kd->n_nodes >= ctx->cap_nodes) {
        size_t nc = ctx->cap_nodes ? ctx->cap_nodes * 2u : 64u;
        CraterKDNode *nb =
            (CraterKDNode *)realloc(ctx->kd->nodes, nc * sizeof(CraterKDNode));
        if (!nb) {
            ctx->status = CRATER_ERR_OOM;
            return -1;
        }
        ctx->kd->nodes = nb;
        ctx->cap_nodes = nc;
    }
    int32_t nid = (int32_t)(ctx->kd->n_nodes++);
    CraterKDNode *nd = &ctx->kd->nodes[nid];
    nd->split_dim = -1;
    nd->split_val = 0.0;
    nd->left = -1;
    nd->right = -1;
    nd->idx_start = start;
    nd->idx_end = end;

    if (end - start <= ctx->leaf_size) {
        return nid;
    }

    /* Choose dimension with widest spread */
    size_t d = ctx->n_features;
    size_t best_dim = 0u;
    double best_spread = -1.0;
    for (size_t j = 0u; j < d; ++j) {
        double mn = DBL_MAX, mx = -DBL_MAX;
        for (size_t i = start; i < end; ++i) {
            double v = ctx->X[(size_t)ctx->kd->idx_perm[i] * d + j];
            if (v < mn) {
                mn = v;
            }
            if (v > mx) {
                mx = v;
            }
        }
        if (mx - mn > best_spread) {
            best_spread = mx - mn;
            best_dim = j;
        }
    }
    if (best_spread <= 0.0) {
        return nid;
    }

    size_t mid = start + (end - start) / 2u;
    nth_element_dim(ctx->X, d, best_dim, ctx->kd->idx_perm, start, end, mid);
    double sval = ctx->X[(size_t)ctx->kd->idx_perm[mid] * d + best_dim];

    int32_t lid = kd_build_rec(ctx, start, mid);
    int32_t rid = kd_build_rec(ctx, mid, end);
    if (ctx->status != CRATER_OK) {
        return -1;
    }
    nd = &ctx->kd->nodes[nid];
    nd->split_dim = (int32_t)best_dim;
    nd->split_val = sval;
    nd->left = lid;
    nd->right = rid;
    return nid;
}

static CraterStatus kdtree_build(CraterKDTree *kd, const double *X,
                                 size_t n_samples, size_t n_features,
                                 size_t leaf_size) {
    memset(kd, 0, sizeof(*kd));
    kd->n_samples = n_samples;
    kd->n_features = n_features;
    kd->leaf_size = leaf_size > 0u ? leaf_size : 32u;
    kd->idx_perm = (uint32_t *)malloc(n_samples * sizeof(uint32_t));
    if (!kd->idx_perm) {
        return CRATER_ERR_OOM;
    }
    for (size_t i = 0u; i < n_samples; ++i) {
        kd->idx_perm[i] = (uint32_t)i;
    }
    KDBuildCtx ctx = {X, n_features, kd->leaf_size, kd, 0u, CRATER_OK};
    kd_build_rec(&ctx, 0u, n_samples);
    if (ctx.status != CRATER_OK) {
        kdtree_destroy(kd);
    }
    return ctx.status;
}

/* =========================================================================
 * Top-K Max-Heap (stores k smallest distances)
 * ========================================================================= */
typedef struct Neighbor {
    double dist;
    uint32_t idx;
} Neighbor;

static inline void heap_push_topk(Neighbor *heap, size_t *size, size_t k,
                                  double dist, uint32_t idx) {
    if (*size < k) {
        size_t pos = (*size)++;
        heap[pos].dist = dist;
        heap[pos].idx = idx;
        while (pos > 0u) {
            size_t parent = (pos - 1u) >> 1u;
            if (heap[parent].dist >= heap[pos].dist) {
                break;
            }
            Neighbor t = heap[parent];
            heap[parent] = heap[pos];
            heap[pos] = t;
            pos = parent;
        }
    } else if (dist < heap[0].dist) {
        heap[0].dist = dist;
        heap[0].idx = idx;
        size_t pos = 0u;
        for (;;) {
            size_t l = (pos << 1u) + 1u;
            size_t r = l + 1u;
            size_t largest = pos;
            if (l < k && heap[l].dist > heap[largest].dist) {
                largest = l;
            }
            if (r < k && heap[r].dist > heap[largest].dist) {
                largest = r;
            }
            if (largest == pos) {
                break;
            }
            Neighbor t = heap[pos];
            heap[pos] = heap[largest];
            heap[largest] = t;
            pos = largest;
        }
    }
}

static void kd_query_rec(const CraterKDTree *kd, const double *X_train,
                         const double *q, CraterDistanceMetric metric,
                         int32_t nid, size_t k, Neighbor *heap,
                         size_t *heap_sz) {
    const CraterKDNode *nd = &kd->nodes[nid];
    size_t d = kd->n_features;
    if (nd->split_dim < 0) {
        for (size_t i = nd->idx_start; i < nd->idx_end; ++i) {
            uint32_t row = kd->idx_perm[i];
            const double *xr = X_train + (size_t)row * d;
            double dist = (metric == CRATER_DIST_EUCLIDEAN)
                              ? crater_dist_sq(d, q, xr)
                              : crater_dist_l1(d, q, xr);
            heap_push_topk(heap, heap_sz, k, dist, row);
        }
        return;
    }
    double diff = q[nd->split_dim] - nd->split_val;
    int32_t near_id = (diff <= 0.0) ? nd->left : nd->right;
    int32_t far_id = (diff <= 0.0) ? nd->right : nd->left;
    kd_query_rec(kd, X_train, q, metric, near_id, k, heap, heap_sz);

    double plane_dist =
        (metric == CRATER_DIST_EUCLIDEAN) ? (diff * diff) : fabs(diff);
    if (*heap_sz < k || plane_dist < heap[0].dist) {
        kd_query_rec(kd, X_train, q, metric, far_id, k, heap, heap_sz);
    }
}

/* Batch k-nearest-neighbor search returning distances (actual L2/L1/Cosine) & indices */
typedef struct KnnQueryCtx {
    const double *X_train;
    size_t n_train;
    size_t d;
    const CraterMatrixView *X_q;
    size_t k;
    CraterDistanceMetric metric;
    bool use_kdtree;
    const CraterKDTree *kd;
    double *out_dists;
    uint32_t *out_idx;
} KnnQueryCtx;

static void knn_query_worker(size_t start, size_t end, size_t worker_id,
                             void *ctx_ptr) {
    (void)worker_id;
    const KnnQueryCtx *ctx = (const KnnQueryCtx *)ctx_ptr;
    size_t k = ctx->k, d = ctx->d, n_tr = ctx->n_train;
    Neighbor *heap = (Neighbor *)malloc(k * sizeof(Neighbor));
    if (!heap) {
        return;
    }

    if (ctx->use_kdtree) {
        for (size_t i = start; i < end; ++i) {
            const double *q = ctx->X_q->data + i * ctx->X_q->stride;
            size_t hsz = 0u;
            kd_query_rec(ctx->kd, ctx->X_train, q, ctx->metric, 0, k, heap, &hsz);
            for (size_t j = 0u; j < hsz; ++j) {
                ctx->out_dists[i * k + j] =
                    (ctx->metric == CRATER_DIST_EUCLIDEAN) ? sqrt(heap[j].dist)
                                                           : heap[j].dist;
                ctx->out_idx[i * k + j] = heap[j].idx;
            }
        }
        free(heap);
        return;
    }

    /* Brute force: GEMM-batched for Euclidean with precomputed train norms */
    const size_t BLK = 128u;
    if (ctx->metric == CRATER_DIST_EUCLIDEAN) {
        double *D = (double *)crater_aligned_alloc(CRATER_SIMD_ALIGN,
                                                   BLK * n_tr * sizeof(double));
        double *tr_norms = (double *)crater_aligned_alloc(
            CRATER_SIMD_ALIGN, n_tr * sizeof(double));
        if (D && tr_norms) {
            for (size_t j = 0u; j < n_tr; ++j) {
                tr_norms[j] = crater_dnrm2_sq(d, ctx->X_train + j * d);
            }
            for (size_t r0 = start; r0 < end; r0 += BLK) {
                size_t nb = (r0 + BLK <= end) ? BLK : (end - r0);
                const double *Xq_blk = ctx->X_q->data + r0 * ctx->X_q->stride;
                crater_dgemm(false, true, nb, n_tr, d, -2.0, Xq_blk,
                             ctx->X_q->stride, ctx->X_train, d, 0.0, D, n_tr);
                for (size_t b = 0u; b < nb; ++b) {
                    double qn = crater_dnrm2_sq(d, Xq_blk + b * ctx->X_q->stride);
                    const double *drow = D + b * n_tr;
                    size_t hsz = 0u;
                    for (size_t j = 0u; j < n_tr; ++j) {
                        double dist2 = drow[j] + qn + tr_norms[j];
                        if (dist2 < 0.0) {
                            dist2 = 0.0;
                        }
                        heap_push_topk(heap, &hsz, k, dist2, (uint32_t)j);
                    }
                    for (size_t j = 0u; j < hsz; ++j) {
                        ctx->out_dists[(r0 + b) * k + j] = sqrt(heap[j].dist);
                        ctx->out_idx[(r0 + b) * k + j] = heap[j].idx;
                    }
                }
            }
            crater_aligned_free(D);
            crater_aligned_free(tr_norms);
            free(heap);
            return;
        }
        crater_aligned_free(D);
        crater_aligned_free(tr_norms);
    }

    for (size_t i = start; i < end; ++i) {
        const double *q = ctx->X_q->data + i * ctx->X_q->stride;
        double qn = (ctx->metric == CRATER_DIST_COSINE)
                        ? sqrt(crater_dnrm2_sq(d, q))
                        : 1.0;
        double inv_qn = qn > 0.0 ? (1.0 / qn) : 0.0;
        size_t hsz = 0u;
        for (size_t j = 0u; j < n_tr; ++j) {
            const double *xj = ctx->X_train + j * d;
            double dist = 0.0;
            if (ctx->metric == CRATER_DIST_EUCLIDEAN) {
                dist = crater_dist_sq(d, q, xj);
            } else if (ctx->metric == CRATER_DIST_MANHATTAN) {
                dist = crater_dist_l1(d, q, xj);
            } else {
                double sim = crater_ddot(d, q, xj) * inv_qn;
                dist = 1.0 - sim;
                if (dist < 0.0) {
                    dist = 0.0;
                }
            }
            heap_push_topk(heap, &hsz, k, dist, (uint32_t)j);
        }
        for (size_t j = 0u; j < hsz; ++j) {
            ctx->out_dists[i * k + j] =
                (ctx->metric == CRATER_DIST_EUCLIDEAN) ? sqrt(heap[j].dist)
                                                       : heap[j].dist;
            ctx->out_idx[i * k + j] = heap[j].idx;
        }
    }
    free(heap);
}

static CraterStatus knn_search_batch(const double *X_train, size_t n_train,
                                     size_t d, const CraterMatrixView *X_q,
                                     size_t k, CraterDistanceMetric metric,
                                     bool use_kdtree, const CraterKDTree *kd,
                                     double *out_dists, uint32_t *out_idx) {
    KnnQueryCtx ctx = {X_train, n_train, d,          X_q,       k,
                       metric,  use_kdtree, kd, out_dists, out_idx};
    if (X_q->n_rows >= 64u && (use_kdtree || X_q->n_rows * n_train >= 16384u)) {
        crater_pool_parallel_for(crater_global_pool(), X_q->n_rows, 32u,
                                 knn_query_worker, &ctx);
    } else {
        knn_query_worker(0u, X_q->n_rows, 0u, &ctx);
    }
    return CRATER_OK;
}

static bool should_use_kdtree(CraterKNNAlgorithm alg, CraterDistanceMetric metric,
                              size_t n_samples, size_t n_features) {
    if (metric == CRATER_DIST_COSINE) {
        return false;
    }
    if (alg == CRATER_KNN_KDTREE) {
        return true;
    }
    if (alg == CRATER_KNN_BRUTE) {
        return false;
    }
    return (n_features <= 15u && n_samples >= 256u);
}

static CraterStatus copy_and_prepare_x(const CraterMatrixView *X,
                                       CraterDistanceMetric metric,
                                       double **out_x) {
    size_t n = X->n_rows, d = X->n_cols;
    double *buf =
        (double *)crater_aligned_alloc(CRATER_SIMD_ALIGN, n * d * sizeof(double));
    if (!buf) {
        return CRATER_ERR_OOM;
    }
    for (size_t i = 0u; i < n; ++i) {
        memcpy(buf + i * d, X->data + i * X->stride, d * sizeof(double));
        if (metric == CRATER_DIST_COSINE) {
            double nrm = sqrt(crater_dnrm2_sq(d, buf + i * d));
            if (nrm > 0.0) {
                crater_dscal(d, 1.0 / nrm, buf + i * d);
            }
        }
    }
    *out_x = buf;
    return CRATER_OK;
}

/* =========================================================================
 * KNN Classifier
 * ========================================================================= */
void crater_knn_clf_init(CraterKNNClassifier *m, size_t n_neighbors,
                         CraterDistanceMetric metric, CraterKNNWeights weights,
                         CraterKNNAlgorithm algorithm) {
    memset(m, 0, sizeof(*m));
    m->n_neighbors = n_neighbors > 0u ? n_neighbors : 5u;
    m->metric = metric;
    m->weights = weights;
    m->algorithm = algorithm;
}

void crater_knn_clf_destroy(CraterKNNClassifier *m) {
    if (!m) {
        return;
    }
    crater_aligned_free(m->classes);
    crater_aligned_free(m->X_train);
    crater_aligned_free(m->y_train_idx);
    kdtree_destroy(&m->kdtree);
    memset(m, 0, sizeof(*m));
}

CraterStatus crater_knn_clf_fit(CraterKNNClassifier *m,
                                const CraterMatrixView *X, const int64_t *y) {
    if (!m || !X || !X->data || !y || X->n_rows == 0u || X->n_cols == 0u ||
        m->n_neighbors > X->n_rows) {
        return CRATER_ERR_INVALID_ARG;
    }
    size_t k = m->n_neighbors;
    CraterDistanceMetric metric = m->metric;
    CraterKNNWeights weights = m->weights;
    CraterKNNAlgorithm alg = m->algorithm;
    crater_knn_clf_destroy(m);
    crater_knn_clf_init(m, k, metric, weights, alg);

    CraterLabelEncoder le;
    crater_label_encoder_init(&le);
    CraterStatus st = crater_label_encoder_fit(&le, y, X->n_rows);
    if (st != CRATER_OK) {
        return st;
    }
    m->n_samples = X->n_rows;
    m->n_features = X->n_cols;
    m->n_classes = le.n_classes;
    m->classes = (int64_t *)crater_aligned_alloc(CRATER_SIMD_ALIGN,
                                                 le.n_classes * sizeof(int64_t));
    m->y_train_idx = (int64_t *)crater_aligned_alloc(CRATER_SIMD_ALIGN,
                                                     X->n_rows * sizeof(int64_t));
    if (!m->classes || !m->y_train_idx) {
        crater_label_encoder_destroy(&le);
        crater_knn_clf_destroy(m);
        return CRATER_ERR_OOM;
    }
    memcpy(m->classes, le.classes, le.n_classes * sizeof(int64_t));
    crater_label_encoder_transform(&le, y, X->n_rows, m->y_train_idx);
    crater_label_encoder_destroy(&le);

    st = copy_and_prepare_x(X, metric, &m->X_train);
    if (st != CRATER_OK) {
        crater_knn_clf_destroy(m);
        return st;
    }

    m->use_kdtree = should_use_kdtree(alg, metric, m->n_samples, m->n_features);
    if (m->use_kdtree) {
        st = kdtree_build(&m->kdtree, m->X_train, m->n_samples, m->n_features,
                          32u);
        if (st != CRATER_OK) {
            crater_knn_clf_destroy(m);
            return st;
        }
    }
    m->fitted = true;
    return CRATER_OK;
}

CraterStatus crater_knn_clf_predict_proba(const CraterKNNClassifier *m,
                                          const CraterMatrixView *X,
                                          double *proba_out) {
    if (!m || !X || !X->data || !proba_out) {
        return CRATER_ERR_INVALID_ARG;
    }
    if (!m->fitted) {
        return CRATER_ERR_NOT_FITTED;
    }
    if (X->n_cols != m->n_features) {
        return CRATER_ERR_SHAPE;
    }
    size_t n = X->n_rows, k = m->n_neighbors, K = m->n_classes;
    double *dists = (double *)malloc(n * k * sizeof(double));
    uint32_t *idx = (uint32_t *)malloc(n * k * sizeof(uint32_t));
    if (!dists || !idx) {
        free(dists);
        free(idx);
        return CRATER_ERR_OOM;
    }
    knn_search_batch(m->X_train, m->n_samples, m->n_features, X, k, m->metric,
                     m->use_kdtree, &m->kdtree, dists, idx);

    for (size_t i = 0u; i < n; ++i) {
        double *prow = proba_out + i * K;
        memset(prow, 0, K * sizeof(double));
        if (m->weights == CRATER_KNN_UNIFORM) {
            double inv_k = 1.0 / (double)k;
            for (size_t j = 0u; j < k; ++j) {
                prow[m->y_train_idx[idx[i * k + j]]] += inv_k;
            }
        } else {
            bool has_zero = false;
            for (size_t j = 0u; j < k; ++j) {
                if (dists[i * k + j] <= 1e-15) {
                    has_zero = true;
                    break;
                }
            }
            double wsum = 0.0;
            for (size_t j = 0u; j < k; ++j) {
                double w = 0.0;
                if (has_zero) {
                    w = (dists[i * k + j] <= 1e-15) ? 1.0 : 0.0;
                } else {
                    w = 1.0 / dists[i * k + j];
                }
                prow[m->y_train_idx[idx[i * k + j]]] += w;
                wsum += w;
            }
            if (wsum > 0.0) {
                double inv = 1.0 / wsum;
                for (size_t c = 0u; c < K; ++c) {
                    prow[c] *= inv;
                }
            }
        }
    }
    free(dists);
    free(idx);
    return CRATER_OK;
}

CraterStatus crater_knn_clf_predict(const CraterKNNClassifier *m,
                                    const CraterMatrixView *X, int64_t *y_out) {
    if (!m || !X || !y_out) {
        return CRATER_ERR_INVALID_ARG;
    }
    if (!m->fitted) {
        return CRATER_ERR_NOT_FITTED;
    }
    double *proba = (double *)malloc(X->n_rows * m->n_classes * sizeof(double));
    if (!proba) {
        return CRATER_ERR_OOM;
    }
    CraterStatus st = crater_knn_clf_predict_proba(m, X, proba);
    if (st == CRATER_OK) {
        for (size_t i = 0u; i < X->n_rows; ++i) {
            const double *p = proba + i * m->n_classes;
            size_t best = 0u;
            for (size_t c = 1u; c < m->n_classes; ++c) {
                if (p[c] > p[best]) {
                    best = c;
                }
            }
            y_out[i] = m->classes[best];
        }
    }
    free(proba);
    return st;
}

CraterStatus crater_knn_clf_save(const CraterKNNClassifier *m, CraterWriter *w) {
    if (!m || !w || !m->fitted) {
        return CRATER_ERR_INVALID_ARG;
    }
    crater_writer_begin_model(w, CRATER_MODEL_KNN_CLF);
    crater_write_u64(w, (uint64_t)m->n_neighbors);
    crater_write_u32(w, (uint32_t)m->metric);
    crater_write_u32(w, (uint32_t)m->weights);
    crater_write_u32(w, (uint32_t)m->algorithm);
    crater_write_u64(w, (uint64_t)m->n_samples);
    crater_write_u64(w, (uint64_t)m->n_features);
    crater_write_i64_array(w, m->classes, m->n_classes);
    crater_write_i64_array(w, m->y_train_idx, m->n_samples);
    crater_write_f64_array(w, m->X_train, m->n_samples * m->n_features);
    return crater_writer_finish_model(w);
}

CraterStatus crater_knn_clf_load(CraterKNNClassifier *m, CraterReader *r) {
    if (!m || !r) {
        return CRATER_ERR_INVALID_ARG;
    }
    CraterStatus st = crater_reader_verify_model(r, CRATER_MODEL_KNN_CLF, NULL);
    if (st != CRATER_OK) {
        return st;
    }
    crater_knn_clf_destroy(m);
    m->n_neighbors = (size_t)crater_read_u64(r);
    m->metric = (CraterDistanceMetric)crater_read_u32(r);
    m->weights = (CraterKNNWeights)crater_read_u32(r);
    m->algorithm = (CraterKNNAlgorithm)crater_read_u32(r);
    m->n_samples = (size_t)crater_read_u64(r);
    m->n_features = (size_t)crater_read_u64(r);
    size_t ny = 0u, nx = 0u;
    st = crater_read_i64_array_alloc(r, &m->classes, &m->n_classes);
    if (st == CRATER_OK) {
        st = crater_read_i64_array_alloc(r, &m->y_train_idx, &ny);
    }
    if (st == CRATER_OK) {
        st = crater_read_f64_array_alloc(r, &m->X_train, &nx);
    }
    if (st != CRATER_OK || ny != m->n_samples ||
        nx != m->n_samples * m->n_features) {
        crater_knn_clf_destroy(m);
        return st != CRATER_OK ? st : CRATER_ERR_FORMAT;
    }
    m->use_kdtree =
        should_use_kdtree(m->algorithm, m->metric, m->n_samples, m->n_features);
    if (m->use_kdtree) {
        st = kdtree_build(&m->kdtree, m->X_train, m->n_samples, m->n_features,
                          32u);
        if (st != CRATER_OK) {
            crater_knn_clf_destroy(m);
            return st;
        }
    }
    m->fitted = true;
    return CRATER_OK;
}

/* =========================================================================
 * KNN Regressor
 * ========================================================================= */
void crater_knn_reg_init(CraterKNNRegressor *m, size_t n_neighbors,
                         CraterDistanceMetric metric, CraterKNNWeights weights,
                         CraterKNNAlgorithm algorithm) {
    memset(m, 0, sizeof(*m));
    m->n_neighbors = n_neighbors > 0u ? n_neighbors : 5u;
    m->metric = metric;
    m->weights = weights;
    m->algorithm = algorithm;
}

void crater_knn_reg_destroy(CraterKNNRegressor *m) {
    if (!m) {
        return;
    }
    crater_aligned_free(m->X_train);
    crater_aligned_free(m->y_train);
    kdtree_destroy(&m->kdtree);
    memset(m, 0, sizeof(*m));
}

CraterStatus crater_knn_reg_fit(CraterKNNRegressor *m,
                                const CraterMatrixView *X, const double *y) {
    if (!m || !X || !X->data || !y || X->n_rows == 0u || X->n_cols == 0u ||
        m->n_neighbors > X->n_rows) {
        return CRATER_ERR_INVALID_ARG;
    }
    size_t k = m->n_neighbors;
    CraterDistanceMetric metric = m->metric;
    CraterKNNWeights weights = m->weights;
    CraterKNNAlgorithm alg = m->algorithm;
    crater_knn_reg_destroy(m);
    crater_knn_reg_init(m, k, metric, weights, alg);

    m->n_samples = X->n_rows;
    m->n_features = X->n_cols;
    m->y_train = (double *)crater_aligned_alloc(CRATER_SIMD_ALIGN,
                                                X->n_rows * sizeof(double));
    if (!m->y_train) {
        return CRATER_ERR_OOM;
    }
    memcpy(m->y_train, y, X->n_rows * sizeof(double));
    CraterStatus st = copy_and_prepare_x(X, metric, &m->X_train);
    if (st != CRATER_OK) {
        crater_knn_reg_destroy(m);
        return st;
    }
    m->use_kdtree = should_use_kdtree(alg, metric, m->n_samples, m->n_features);
    if (m->use_kdtree) {
        st = kdtree_build(&m->kdtree, m->X_train, m->n_samples, m->n_features,
                          32u);
        if (st != CRATER_OK) {
            crater_knn_reg_destroy(m);
            return st;
        }
    }
    m->fitted = true;
    return CRATER_OK;
}

CraterStatus crater_knn_reg_predict(const CraterKNNRegressor *m,
                                    const CraterMatrixView *X, double *y_out) {
    if (!m || !X || !X->data || !y_out) {
        return CRATER_ERR_INVALID_ARG;
    }
    if (!m->fitted) {
        return CRATER_ERR_NOT_FITTED;
    }
    if (X->n_cols != m->n_features) {
        return CRATER_ERR_SHAPE;
    }
    size_t n = X->n_rows, k = m->n_neighbors;
    double *dists = (double *)malloc(n * k * sizeof(double));
    uint32_t *idx = (uint32_t *)malloc(n * k * sizeof(uint32_t));
    if (!dists || !idx) {
        free(dists);
        free(idx);
        return CRATER_ERR_OOM;
    }
    knn_search_batch(m->X_train, m->n_samples, m->n_features, X, k, m->metric,
                     m->use_kdtree, &m->kdtree, dists, idx);

    for (size_t i = 0u; i < n; ++i) {
        if (m->weights == CRATER_KNN_UNIFORM) {
            double s = 0.0;
            for (size_t j = 0u; j < k; ++j) {
                s += m->y_train[idx[i * k + j]];
            }
            y_out[i] = s / (double)k;
        } else {
            bool has_zero = false;
            for (size_t j = 0u; j < k; ++j) {
                if (dists[i * k + j] <= 1e-15) {
                    has_zero = true;
                    break;
                }
            }
            double s = 0.0, wsum = 0.0;
            for (size_t j = 0u; j < k; ++j) {
                double w = has_zero ? (dists[i * k + j] <= 1e-15 ? 1.0 : 0.0)
                                    : (1.0 / dists[i * k + j]);
                s += w * m->y_train[idx[i * k + j]];
                wsum += w;
            }
            y_out[i] = wsum > 0.0 ? (s / wsum) : 0.0;
        }
    }
    free(dists);
    free(idx);
    return CRATER_OK;
}

CraterStatus crater_knn_reg_save(const CraterKNNRegressor *m, CraterWriter *w) {
    if (!m || !w || !m->fitted) {
        return CRATER_ERR_INVALID_ARG;
    }
    crater_writer_begin_model(w, CRATER_MODEL_KNN_REG);
    crater_write_u64(w, (uint64_t)m->n_neighbors);
    crater_write_u32(w, (uint32_t)m->metric);
    crater_write_u32(w, (uint32_t)m->weights);
    crater_write_u32(w, (uint32_t)m->algorithm);
    crater_write_u64(w, (uint64_t)m->n_samples);
    crater_write_u64(w, (uint64_t)m->n_features);
    crater_write_f64_array(w, m->y_train, m->n_samples);
    crater_write_f64_array(w, m->X_train, m->n_samples * m->n_features);
    return crater_writer_finish_model(w);
}

CraterStatus crater_knn_reg_load(CraterKNNRegressor *m, CraterReader *r) {
    if (!m || !r) {
        return CRATER_ERR_INVALID_ARG;
    }
    CraterStatus st = crater_reader_verify_model(r, CRATER_MODEL_KNN_REG, NULL);
    if (st != CRATER_OK) {
        return st;
    }
    crater_knn_reg_destroy(m);
    m->n_neighbors = (size_t)crater_read_u64(r);
    m->metric = (CraterDistanceMetric)crater_read_u32(r);
    m->weights = (CraterKNNWeights)crater_read_u32(r);
    m->algorithm = (CraterKNNAlgorithm)crater_read_u32(r);
    m->n_samples = (size_t)crater_read_u64(r);
    m->n_features = (size_t)crater_read_u64(r);
    size_t ny = 0u, nx = 0u;
    st = crater_read_f64_array_alloc(r, &m->y_train, &ny);
    if (st == CRATER_OK) {
        st = crater_read_f64_array_alloc(r, &m->X_train, &nx);
    }
    if (st != CRATER_OK || ny != m->n_samples ||
        nx != m->n_samples * m->n_features) {
        crater_knn_reg_destroy(m);
        return st != CRATER_OK ? st : CRATER_ERR_FORMAT;
    }
    m->use_kdtree =
        should_use_kdtree(m->algorithm, m->metric, m->n_samples, m->n_features);
    if (m->use_kdtree) {
        st = kdtree_build(&m->kdtree, m->X_train, m->n_samples, m->n_features,
                          32u);
        if (st != CRATER_OK) {
            crater_knn_reg_destroy(m);
            return st;
        }
    }
    m->fitted = true;
    return CRATER_OK;
}
