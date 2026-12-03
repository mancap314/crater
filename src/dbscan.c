#include "crater/cluster.h"

#include "crater/math.h"
#include "crater/thread_pool.h"

#include <float.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>

/* =========================================================================
 * Lightweight KD-Tree with Axis-Aligned Bounding Boxes for Radius Queries
 * ========================================================================= */
typedef struct DbscanKDNode {
    int32_t left;
    int32_t right;
    size_t start;
    size_t end;
    double *bbox_min;
    double *bbox_max;
} DbscanKDNode;

typedef struct DbscanKDTree {
    const double *X;
    size_t n;
    size_t p;
    size_t leaf_size;
    uint32_t *perm;
    DbscanKDNode *nodes;
    size_t n_nodes;
    size_t cap_nodes;
    double *bbox_pool; /* cap_nodes * 2 * p */
} DbscanKDTree;

static double point_distance(const double *a, const double *b, size_t p,
                             CraterDistanceMetric metric) {
    if (metric == CRATER_DIST_EUCLIDEAN) {
        double s = 0.0;
        for (size_t j = 0u; j < p; ++j) {
            double d = a[j] - b[j];
            s += d * d;
        }
        return sqrt(s);
    }
    if (metric == CRATER_DIST_MANHATTAN) {
        double s = 0.0;
        for (size_t j = 0u; j < p; ++j) {
            s += fabs(a[j] - b[j]);
        }
        return s;
    }
    /* Cosine distance: 1 - dot / (||a|| * ||b||) */
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t j = 0u; j < p; ++j) {
        dot += a[j] * b[j];
        na += a[j] * a[j];
        nb += b[j] * b[j];
    }
    double denom = sqrt(na * nb);
    if (denom <= 1e-30) {
        return (na <= 1e-30 && nb <= 1e-30) ? 0.0 : 1.0;
    }
    double d = 1.0 - dot / denom;
    return d < 0.0 ? 0.0 : d;
}

static void nth_partition(const double *X, size_t p, uint32_t *perm,
                          size_t start, size_t end, size_t nth, size_t dim) {
    size_t lo = start;
    size_t hi = end;
    while (lo + 1u < hi) {
        size_t mid = lo + (hi - lo) / 2u;
        double pivot = X[(size_t)perm[mid] * p + dim];
        uint32_t tmp = perm[mid];
        perm[mid] = perm[hi - 1u];
        perm[hi - 1u] = tmp;
        size_t store = lo;
        for (size_t i = lo; i + 1u < hi; ++i) {
            if (X[(size_t)perm[i] * p + dim] < pivot) {
                tmp = perm[store];
                perm[store] = perm[i];
                perm[i] = tmp;
                ++store;
            }
        }
        tmp = perm[store];
        perm[store] = perm[hi - 1u];
        perm[hi - 1u] = tmp;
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

static int32_t kdtree_build_rec(DbscanKDTree *tree, size_t start, size_t end) {
    int32_t id = (int32_t)(tree->n_nodes++);
    DbscanKDNode *nd = &tree->nodes[id];
    nd->start = start;
    nd->end = end;
    nd->left = -1;
    nd->right = -1;
    nd->bbox_min = tree->bbox_pool + (size_t)id * 2u * tree->p;
    nd->bbox_max = nd->bbox_min + tree->p;

    const double *first = tree->X + (size_t)tree->perm[start] * tree->p;
    memcpy(nd->bbox_min, first, tree->p * sizeof(double));
    memcpy(nd->bbox_max, first, tree->p * sizeof(double));
    for (size_t i = start + 1u; i < end; ++i) {
        const double *row = tree->X + (size_t)tree->perm[i] * tree->p;
        for (size_t j = 0u; j < tree->p; ++j) {
            if (row[j] < nd->bbox_min[j]) {
                nd->bbox_min[j] = row[j];
            }
            if (row[j] > nd->bbox_max[j]) {
                nd->bbox_max[j] = row[j];
            }
        }
    }

    size_t count = end - start;
    if (count <= tree->leaf_size) {
        return id;
    }

    size_t best_dim = 0u;
    double best_spread = -1.0;
    for (size_t j = 0u; j < tree->p; ++j) {
        double sp = nd->bbox_max[j] - nd->bbox_min[j];
        if (sp > best_spread) {
            best_spread = sp;
            best_dim = j;
        }
    }
    if (best_spread <= 0.0) {
        return id;
    }

    size_t mid = start + count / 2u;
    nth_partition(tree->X, tree->p, tree->perm, start, end, mid, best_dim);
    nd->left = kdtree_build_rec(tree, start, mid);
    nd->right = kdtree_build_rec(tree, mid, end);
    return id;
}

static bool kdtree_init(DbscanKDTree *tree, const double *X, size_t n, size_t p,
                        size_t leaf_size) {
    memset(tree, 0, sizeof(*tree));
    tree->X = X;
    tree->n = n;
    tree->p = p;
    tree->leaf_size = leaf_size > 0u ? leaf_size : 30u;
    tree->cap_nodes = 2u * (n / (tree->leaf_size > 1u ? tree->leaf_size / 2u : 1u) + 4u);
    if (tree->cap_nodes < 2u * n + 2u) {
        tree->cap_nodes = 2u * n + 2u;
    }
    tree->perm = (uint32_t *)malloc(n * sizeof(uint32_t));
    tree->nodes = (DbscanKDNode *)malloc(tree->cap_nodes * sizeof(DbscanKDNode));
    tree->bbox_pool =
        (double *)malloc(tree->cap_nodes * 2u * p * sizeof(double));
    if (!tree->perm || !tree->nodes || !tree->bbox_pool) {
        free(tree->perm);
        free(tree->nodes);
        free(tree->bbox_pool);
        memset(tree, 0, sizeof(*tree));
        return false;
    }
    for (size_t i = 0u; i < n; ++i) {
        tree->perm[i] = (uint32_t)i;
    }
    kdtree_build_rec(tree, 0u, n);
    return true;
}

static void kdtree_destroy(DbscanKDTree *tree) {
    free(tree->perm);
    free(tree->nodes);
    free(tree->bbox_pool);
    memset(tree, 0, sizeof(*tree));
}

typedef struct NeighborList {
    uint32_t *ids;
    size_t len;
    size_t cap;
} NeighborList;

static bool nlist_push(NeighborList *nl, uint32_t idx) {
    if (nl->len == nl->cap) {
        size_t ncap = nl->cap ? nl->cap * 2u : 16u;
        uint32_t *nb = (uint32_t *)realloc(nl->ids, ncap * sizeof(uint32_t));
        if (!nb) {
            return false;
        }
        nl->ids = nb;
        nl->cap = ncap;
    }
    nl->ids[nl->len++] = idx;
    return true;
}

static double bbox_min_dist(const DbscanKDNode *nd, const double *q, size_t p,
                            CraterDistanceMetric metric) {
    if (metric == CRATER_DIST_EUCLIDEAN) {
        double s = 0.0;
        for (size_t j = 0u; j < p; ++j) {
            double d = 0.0;
            if (q[j] < nd->bbox_min[j]) {
                d = nd->bbox_min[j] - q[j];
            } else if (q[j] > nd->bbox_max[j]) {
                d = q[j] - nd->bbox_max[j];
            }
            s += d * d;
        }
        return sqrt(s);
    }
    /* Manhattan */
    double s = 0.0;
    for (size_t j = 0u; j < p; ++j) {
        if (q[j] < nd->bbox_min[j]) {
            s += nd->bbox_min[j] - q[j];
        } else if (q[j] > nd->bbox_max[j]) {
            s += q[j] - nd->bbox_max[j];
        }
    }
    return s;
}

static void kdtree_radius_query(const DbscanKDTree *tree, int32_t node_id,
                                const double *q, double eps,
                                CraterDistanceMetric metric,
                                NeighborList *out) {
    if (node_id < 0) {
        return;
    }
    const DbscanKDNode *nd = &tree->nodes[node_id];
    if (bbox_min_dist(nd, q, tree->p, metric) > eps) {
        return;
    }
    if (nd->left < 0 && nd->right < 0) {
        for (size_t i = nd->start; i < nd->end; ++i) {
            uint32_t idx = tree->perm[i];
            const double *row = tree->X + (size_t)idx * tree->p;
            if (point_distance(q, row, tree->p, metric) <= eps) {
                nlist_push(out, idx);
            }
        }
        return;
    }
    kdtree_radius_query(tree, nd->left, q, eps, metric, out);
    kdtree_radius_query(tree, nd->right, q, eps, metric, out);
}

typedef struct DbscanNeighborCtx {
    const double *X;
    size_t n;
    size_t p;
    double eps;
    CraterDistanceMetric metric;
    const DbscanKDTree *tree;
    NeighborList *lists;
} DbscanNeighborCtx;

static void dbscan_neighbors_worker(size_t start, size_t end, size_t tid,
                                    void *arg) {
    (void)tid;
    DbscanNeighborCtx *c = (DbscanNeighborCtx *)arg;
    for (size_t i = start; i < end; ++i) {
        const double *q = c->X + i * c->p;
        if (c->tree) {
            kdtree_radius_query(c->tree, 0, q, c->eps, c->metric, &c->lists[i]);
        } else {
            for (size_t j = 0u; j < c->n; ++j) {
                if (point_distance(q, c->X + j * c->p, c->p, c->metric) <=
                    c->eps) {
                    nlist_push(&c->lists[i], (uint32_t)j);
                }
            }
        }
    }
}

/* =========================================================================
 * Public API
 * ========================================================================= */
void crater_dbscan_init(CraterDBSCAN *m, double eps, double min_samples,
                        CraterDistanceMetric metric) {
    memset(m, 0, sizeof(*m));
    m->eps = eps > 0.0 ? eps : 0.5;
    m->min_samples = min_samples >= 1.0 ? min_samples : 5.0;
    m->metric = metric;
    m->leaf_size = 30u;
}

void crater_dbscan_destroy(CraterDBSCAN *m) {
    if (!m) {
        return;
    }
    free(m->labels);
    free(m->core_indices);
    memset(m, 0, sizeof(*m));
}

CraterStatus crater_dbscan_fit_predict(CraterDBSCAN *m,
                                       const CraterMatrixView *X,
                                       const double *sample_weight,
                                       int64_t *labels_out) {
    if (!m || !X || !X->data || X->n_rows == 0u || X->n_cols == 0u ||
        m->eps <= 0.0 || !isfinite(m->eps) || m->min_samples < 1.0) {
        return crater_set_last_error(CRATER_ERR_INVALID_ARG,
                                     "crater_dbscan_fit_predict: invalid arg");
    }
    size_t n = X->n_rows;
    size_t p = X->n_cols;
    CraterStatus st = crater_validate_sample_weight(sample_weight, n, NULL);
    if (st != CRATER_OK) {
        return st;
    }

    double *X_pack = (double *)crater_aligned_alloc(CRATER_SIMD_ALIGN,
                                                    n * p * sizeof(double));
    if (!X_pack) {
        return CRATER_ERR_OOM;
    }
    for (size_t i = 0u; i < n; ++i) {
        const double *row = X->data + i * X->stride;
        double *dst = X_pack + i * p;
        for (size_t j = 0u; j < p; ++j) {
            if (!isfinite(row[j])) {
                crater_aligned_free(X_pack);
                return crater_set_last_error(
                    CRATER_ERR_INVALID_ARG,
                    "crater_dbscan_fit_predict: non-finite X");
            }
            dst[j] = row[j];
        }
    }

    double eps = m->eps;
    double min_samples = m->min_samples;
    CraterDistanceMetric metric = m->metric;
    size_t leaf_size = m->leaf_size > 0u ? m->leaf_size : 30u;

    /* For Cosine, check if all rows are non-zero; if so, unit-normalize and
     * map cosine eps to Euclidean radius sqrt(2 * eps) for KD-Tree queries! */
    CraterDistanceMetric search_metric = metric;
    double search_eps = eps;
    bool use_kdtree = false;
    if (metric == CRATER_DIST_COSINE && eps < 2.0 && p <= 20u && n >= 64u) {
        bool all_nonzero = true;
        for (size_t i = 0u; i < n; ++i) {
            double n2 = crater_dnrm2_sq(p, X_pack + i * p);
            if (n2 <= 1e-30) {
                all_nonzero = false;
                break;
            }
        }
        if (all_nonzero) {
            for (size_t i = 0u; i < n; ++i) {
                double inv = 1.0 / sqrt(crater_dnrm2_sq(p, X_pack + i * p));
                for (size_t j = 0u; j < p; ++j) {
                    X_pack[i * p + j] *= inv;
                }
            }
            search_metric = CRATER_DIST_EUCLIDEAN;
            search_eps = sqrt(2.0 * eps) + 1e-12;
            use_kdtree = true;
        }
    } else if ((metric == CRATER_DIST_EUCLIDEAN ||
                metric == CRATER_DIST_MANHATTAN) &&
               p <= 20u && n >= 64u) {
        use_kdtree = true;
    }

    DbscanKDTree tree;
    memset(&tree, 0, sizeof(tree));
    if (use_kdtree) {
        if (!kdtree_init(&tree, X_pack, n, p, leaf_size)) {
            use_kdtree = false;
        }
    }

    NeighborList *lists = (NeighborList *)calloc(n, sizeof(NeighborList));
    uint8_t *is_core = (uint8_t *)calloc(n, sizeof(uint8_t));
    int64_t *labels = (int64_t *)malloc(n * sizeof(int64_t));
    uint32_t *stack = (uint32_t *)malloc(n * sizeof(uint32_t));
    if (!lists || !is_core || !labels || !stack) {
        if (use_kdtree) {
            kdtree_destroy(&tree);
        }
        free(lists);
        free(is_core);
        free(labels);
        free(stack);
        crater_aligned_free(X_pack);
        return CRATER_ERR_OOM;
    }

    DbscanNeighborCtx ctx = {X_pack, n, p, search_eps, search_metric,
                             use_kdtree ? &tree : NULL, lists};
    if (n >= 128u) {
        crater_pool_parallel_for(crater_global_pool(), n, 32u,
                                 dbscan_neighbors_worker, &ctx);
    } else {
        dbscan_neighbors_worker(0u, n, 0u, &ctx);
    }

    size_t n_core = 0u;
    for (size_t i = 0u; i < n; ++i) {
        double wsum = 0.0;
        if (sample_weight) {
            for (size_t k = 0u; k < lists[i].len; ++k) {
                wsum += sample_weight[lists[i].ids[k]];
            }
        } else {
            wsum = (double)lists[i].len;
        }
        if (wsum >= min_samples) {
            is_core[i] = 1u;
            ++n_core;
        }
        labels[i] = -1;
    }

    /* Deterministic cluster expansion matching scikit-learn DBSCAN */
    int64_t cluster_id = 0;
    for (size_t i = 0u; i < n; ++i) {
        if (labels[i] != -1 || !is_core[i]) {
            continue;
        }
        size_t sp = 0u;
        stack[sp++] = (uint32_t)i;
        labels[i] = cluster_id;
        while (sp > 0u) {
            uint32_t cur = stack[--sp];
            if (!is_core[cur]) {
                continue;
            }
            const NeighborList *nl = &lists[cur];
            for (size_t k = 0u; k < nl->len; ++k) {
                uint32_t nb = nl->ids[k];
                if (labels[nb] == -1) {
                    labels[nb] = cluster_id;
                    if (is_core[nb]) {
                        stack[sp++] = nb;
                    }
                }
            }
        }
        ++cluster_id;
    }

    uint32_t *core_indices = NULL;
    if (n_core > 0u) {
        core_indices = (uint32_t *)malloc(n_core * sizeof(uint32_t));
        if (!core_indices) {
            for (size_t i = 0u; i < n; ++i) {
                free(lists[i].ids);
            }
            if (use_kdtree) {
                kdtree_destroy(&tree);
            }
            free(lists);
            free(is_core);
            free(labels);
            free(stack);
            crater_aligned_free(X_pack);
            return CRATER_ERR_OOM;
        }
        size_t cpos = 0u;
        for (size_t i = 0u; i < n; ++i) {
            if (is_core[i]) {
                core_indices[cpos++] = (uint32_t)i;
            }
        }
    }

    for (size_t i = 0u; i < n; ++i) {
        free(lists[i].ids);
    }
    if (use_kdtree) {
        kdtree_destroy(&tree);
    }
    free(lists);
    free(is_core);
    free(stack);
    crater_aligned_free(X_pack);

    crater_dbscan_destroy(m);
    m->eps = eps;
    m->min_samples = min_samples;
    m->metric = metric;
    m->leaf_size = leaf_size;
    m->fitted = true;
    m->n_samples = n;
    m->n_features = p;
    m->n_clusters = (size_t)cluster_id;
    m->n_core_samples = n_core;
    m->labels = labels;
    m->core_indices = core_indices;

    if (labels_out) {
        memcpy(labels_out, labels, n * sizeof(int64_t));
    }
    return CRATER_OK;
}
