#include "crater/tree.h"
#include "crater/preprocess.h"
#include "crater/thread_pool.h"

#include <float.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>

typedef struct ValIdx {
    double val;
    uint32_t idx;
} ValIdx;

static void insertion_sort_vi(ValIdx *a, size_t n) {
    for (size_t i = 1u; i < n; ++i) {
        ValIdx key = a[i];
        size_t j = i;
        while (j > 0u && a[j - 1u].val > key.val) {
            a[j] = a[j - 1u];
            j--;
        }
        a[j] = key;
    }
}

static void sort_vi(ValIdx *a, size_t n) {
    size_t lo_stack[64], hi_stack[64];
    int top = 0;
    if (n <= 1u) {
        return;
    }
    lo_stack[top] = 0u;
    hi_stack[top] = n;
    top++;
    while (top > 0) {
        top--;
        size_t lo = lo_stack[top];
        size_t hi = hi_stack[top];
        while (hi - lo > 24u) {
            size_t mid = lo + (hi - lo) / 2u;
            if (a[mid].val < a[lo].val) {
                ValIdx t = a[lo];
                a[lo] = a[mid];
                a[mid] = t;
            }
            if (a[hi - 1u].val < a[lo].val) {
                ValIdx t = a[lo];
                a[lo] = a[hi - 1u];
                a[hi - 1u] = t;
            }
            if (a[hi - 1u].val < a[mid].val) {
                ValIdx t = a[mid];
                a[mid] = a[hi - 1u];
                a[hi - 1u] = t;
            }
            double pivot = a[mid].val;
            size_t i = lo, j = hi - 1u;
            for (;;) {
                while (a[i].val < pivot) {
                    i++;
                }
                while (a[j].val > pivot) {
                    j--;
                }
                if (i >= j) {
                    break;
                }
                ValIdx t = a[i];
                a[i] = a[j];
                a[j] = t;
                i++;
                j--;
            }
            size_t split = j + 1u;
            if (split - lo < hi - split) {
                lo_stack[top] = split;
                hi_stack[top] = hi;
                top++;
                hi = split;
            } else {
                lo_stack[top] = lo;
                hi_stack[top] = split;
                top++;
                lo = split;
            }
        }
        insertion_sort_vi(a + lo, hi - lo);
    }
}

/* =========================================================================
 * Parallel Global Feature Presorter (used by DecisionTree & RandomForest)
 * ========================================================================= */
typedef struct PresortCtx {
    const double *const *cols;
    size_t n_rows;
    uint32_t *sorted_idx;
} PresortCtx;

static void presort_worker(size_t f_start, size_t f_end, size_t worker_id,
                           void *ctx_ptr) {
    (void)worker_id;
    const PresortCtx *ctx = (const PresortCtx *)ctx_ptr;
    size_t n = ctx->n_rows;
    ValIdx *buf = (ValIdx *)malloc(n * sizeof(ValIdx));
    if (!buf) {
        return;
    }
    for (size_t f = f_start; f < f_end; ++f) {
        const double *col = ctx->cols[f];
        for (size_t i = 0u; i < n; ++i) {
            buf[i].val = col[i];
            buf[i].idx = (uint32_t)i;
        }
        sort_vi(buf, n);
        uint32_t *out = ctx->sorted_idx + f * n;
        for (size_t i = 0u; i < n; ++i) {
            out[i] = buf[i].idx;
        }
    }
    free(buf);
}

CraterStatus crater_tree_presort_columns(const double *const *cols,
                                         size_t n_rows, size_t n_cols,
                                         uint32_t **out_sorted_idx) {
    uint32_t *sidx = (uint32_t *)malloc(n_rows * n_cols * sizeof(uint32_t));
    if (!sidx) {
        return CRATER_ERR_OOM;
    }
    PresortCtx ctx = {cols, n_rows, sidx};
    if (n_cols >= 2u && n_rows >= 256u) {
        crater_pool_parallel_for(crater_global_pool(), n_cols, 1u,
                                 presort_worker, &ctx);
    } else {
        presort_worker(0u, n_cols, 0u, &ctx);
    }
    *out_sorted_idx = sidx;
    return CRATER_OK;
}

static void normalize_tree_imp(double *imp, size_t p) {
    double s = 0.0;
    for (size_t f = 0u; f < p; ++f) {
        s += imp[f];
    }
    if (s > 0.0) {
        double inv = 1.0 / s;
        for (size_t f = 0u; f < p; ++f) {
            imp[f] *= inv;
        }
    }
}

static inline double impurity_clf(const double *counts, size_t n_classes,
                                  double w_total, CraterTreeCriterion crit) {
    if (!(w_total > 0.0)) {
        return 0.0;
    }
    double inv_n = 1.0 / w_total;
    if (crit == CRATER_CRITERION_GINI) {
        double sum_sq = 0.0;
        for (size_t c = 0u; c < n_classes; ++c) {
            double p = counts[c] * inv_n;
            sum_sq += p * p;
        }
        return 1.0 - sum_sq;
    }
    double ent = 0.0;
    for (size_t c = 0u; c < n_classes; ++c) {
        if (counts[c] > 0.0) {
            double p = counts[c] * inv_n;
            ent -= p * log2(p);
        }
    }
    return ent;
}

static CraterStatus ensure_node_cap_clf(CraterDecisionTreeClassifier *m) {
    if (m->n_nodes < m->cap_nodes) {
        return CRATER_OK;
    }
    size_t nc = m->cap_nodes ? m->cap_nodes * 2u : 64u;
    CraterTreeNode *nb =
        (CraterTreeNode *)realloc(m->nodes, nc * sizeof(CraterTreeNode));
    if (!nb) {
        return CRATER_ERR_OOM;
    }
    m->nodes = nb;
    m->cap_nodes = nc;
    return CRATER_OK;
}

static CraterStatus ensure_proba_cap_clf(CraterDecisionTreeClassifier *m,
                                         size_t extra) {
    if (m->n_proba_entries + extra <= m->cap_proba_entries) {
        return CRATER_OK;
    }
    size_t nc = m->cap_proba_entries ? m->cap_proba_entries * 2u : 128u;
    while (nc < m->n_proba_entries + extra) {
        nc *= 2u;
    }
    double *nb = (double *)realloc(m->leaf_probas, nc * sizeof(double));
    if (!nb) {
        return CRATER_ERR_OOM;
    }
    m->leaf_probas = nb;
    m->cap_proba_entries = nc;
    return CRATER_OK;
}

static CraterStatus ensure_node_cap_reg(CraterDecisionTreeRegressor *m) {
    if (m->n_nodes < m->cap_nodes) {
        return CRATER_OK;
    }
    size_t nc = m->cap_nodes ? m->cap_nodes * 2u : 64u;
    CraterTreeNode *nb =
        (CraterTreeNode *)realloc(m->nodes, nc * sizeof(CraterTreeNode));
    if (!nb) {
        return CRATER_ERR_OOM;
    }
    m->nodes = nb;
    m->cap_nodes = nc;
    return CRATER_OK;
}

/* =========================================================================
 * CART Decision Tree Classifier (Presorted Linear Scan + Parallel Features)
 * ========================================================================= */
typedef struct ClfBuildCtx {
    CraterDecisionTreeClassifier *m;
    const double *const *cols;
    const uint32_t *presorted_idx; /* optional n_cols x n_rows */
    const double *sample_weight;   /* optional length n_rows */
    size_t n_rows;
    size_t n_cols;
    const int64_t *y_idx;
    size_t n_classes;
    size_t max_features;
    CraterRng rng;
    ValIdx *vi_buf;
    uint32_t *part_buf;
    uint16_t *weight_map; /* length n_rows: multiplicity in active node */
    size_t *feat_perm;
    double *tot_counts;
    double *left_counts;
    double *right_counts;
    CraterStatus status;
} ClfBuildCtx;

static void eval_clf_feature_presorted(
    const ClfBuildCtx *ctx, size_t f, size_t n_sub, double w_total,
    size_t min_leaf, double parent_imp, const double *tot, double *lc,
    double *rc, int32_t *best_feat, double *best_thresh, double *best_gain) {
    size_t n = ctx->n_rows, K = ctx->n_classes;
    const double *col = ctx->cols[f];
    const uint32_t *ord = ctx->presorted_idx + f * n;
    const uint16_t *wmap = ctx->weight_map;
    const double *sw = ctx->sample_weight;

    memset(lc, 0, K * sizeof(double));
    memcpy(rc, tot, K * sizeof(double));

    double sum_l_sq = 0.0, sum_r_sq = 0.0;
    bool is_gini = (ctx->m->params.criterion == CRATER_CRITERION_GINI);
    if (is_gini) {
        for (size_t c = 0u; c < K; ++c) {
            sum_r_sq += rc[c] * rc[c];
        }
    }

    size_t nl = 0u;
    double wl = 0.0;
    double prev_val = 0.0;
    bool have_prev = false;

    for (size_t i = 0u; i < n; ++i) {
        uint32_t s = ord[i];
        uint16_t mult = wmap[s];
        if (mult == 0u) {
            continue;
        }
        double val = col[s];
        double wr = w_total - wl;
        if (have_prev && val > prev_val && nl >= min_leaf &&
            (n_sub - nl) >= min_leaf && wl > 0.0 && wr > 0.0) {
            double imp_l, imp_r;
            if (is_gini) {
                imp_l = 1.0 - sum_l_sq / (wl * wl);
                imp_r = 1.0 - sum_r_sq / (wr * wr);
            } else {
                imp_l = impurity_clf(lc, K, wl, CRATER_CRITERION_ENTROPY);
                imp_r = impurity_clf(rc, K, wr, CRATER_CRITERION_ENTROPY);
            }
            double gain = parent_imp - (wl * imp_l + wr * imp_r) / w_total;
            if (gain > *best_gain) {
                *best_gain = gain;
                *best_feat = (int32_t)f;
                *best_thresh = 0.5 * (prev_val + val);
            }
        }
        size_t c = (size_t)ctx->y_idx[s];
        double dw = (double)mult * (sw ? sw[s] : 1.0);
        if (is_gini) {
            double old_l = lc[c];
            double old_r = rc[c];
            sum_l_sq += 2.0 * old_l * dw + dw * dw;
            sum_r_sq += -2.0 * old_r * dw + dw * dw;
        }
        lc[c] += dw;
        rc[c] -= dw;
        wl += dw;
        nl += mult;
        prev_val = val;
        have_prev = true;
        if (nl >= n_sub) {
            break;
        }
    }
}

typedef struct ClfParSplitCtx {
    const ClfBuildCtx *ctx;
    const uint32_t *samples;
    size_t n_sub;
    double w_total;
    size_t min_leaf;
    double parent_imp;
    const double *tot;
    bool use_presort;
    int32_t *t_feat;
    double *t_thresh;
    double *t_gain;
} ClfParSplitCtx;

static void clf_par_split_worker(size_t f0, size_t f1, size_t worker_id,
                                 void *ctx_ptr) {
    ClfParSplitCtx *pctx = (ClfParSplitCtx *)ctx_ptr;
    const ClfBuildCtx *ctx = pctx->ctx;
    size_t K = ctx->n_classes;
    double *lc = (double *)malloc(K * sizeof(double));
    double *rc = (double *)malloc(K * sizeof(double));
    ValIdx *vi = pctx->use_presort
                     ? NULL
                     : (ValIdx *)malloc(pctx->n_sub * sizeof(ValIdx));
    if (!lc || !rc || (!pctx->use_presort && !vi)) {
        free(lc);
        free(rc);
        free(vi);
        return;
    }

    int32_t bf = pctx->t_feat[worker_id];
    double bt = pctx->t_thresh[worker_id];
    double bg = pctx->t_gain[worker_id];
    const double *sw = ctx->sample_weight;

    for (size_t fi = f0; fi < f1; ++fi) {
        size_t f = ctx->feat_perm[fi];
        if (pctx->use_presort) {
            eval_clf_feature_presorted(ctx, f, pctx->n_sub, pctx->w_total,
                                       pctx->min_leaf, pctx->parent_imp,
                                       pctx->tot, lc, rc, &bf, &bt, &bg);
        } else {
            const double *col = ctx->cols[f];
            for (size_t i = 0u; i < pctx->n_sub; ++i) {
                uint32_t s = pctx->samples[i];
                vi[i].val = col[s];
                vi[i].idx = s;
            }
            sort_vi(vi, pctx->n_sub);
            if (vi[0].val == vi[pctx->n_sub - 1u].val) {
                continue;
            }
            memset(lc, 0, K * sizeof(double));
            memcpy(rc, pctx->tot, K * sizeof(double));
            bool is_gini = (ctx->m->params.criterion == CRATER_CRITERION_GINI);
            double sum_l_sq = 0.0, sum_r_sq = 0.0;
            if (is_gini) {
                for (size_t c = 0u; c < K; ++c) {
                    sum_r_sq += rc[c] * rc[c];
                }
            }
            double wl = 0.0;
            for (size_t i = 0u; i + 1u < pctx->n_sub; ++i) {
                uint32_t s = vi[i].idx;
                size_t c = (size_t)ctx->y_idx[s];
                double dw = sw ? sw[s] : 1.0;
                if (is_gini) {
                    sum_l_sq += 2.0 * lc[c] * dw + dw * dw;
                    sum_r_sq += -2.0 * rc[c] * dw + dw * dw;
                }
                lc[c] += dw;
                rc[c] -= dw;
                wl += dw;
                size_t nl = i + 1u, nr = pctx->n_sub - nl;
                double wr = pctx->w_total - wl;
                if (nl < pctx->min_leaf || nr < pctx->min_leaf ||
                    !(wl > 0.0) || !(wr > 0.0) ||
                    vi[i].val == vi[i + 1u].val) {
                    continue;
                }
                double imp_l = is_gini
                                   ? (1.0 - sum_l_sq / (wl * wl))
                                   : impurity_clf(lc, K, wl,
                                                  CRATER_CRITERION_ENTROPY);
                double imp_r = is_gini
                                   ? (1.0 - sum_r_sq / (wr * wr))
                                   : impurity_clf(rc, K, wr,
                                                  CRATER_CRITERION_ENTROPY);
                double gain = pctx->parent_imp -
                              (wl * imp_l + wr * imp_r) / pctx->w_total;
                if (gain > bg) {
                    bg = gain;
                    bf = (int32_t)f;
                    bt = 0.5 * (vi[i].val + vi[i + 1u].val);
                }
            }
        }
    }

    pctx->t_feat[worker_id] = bf;
    pctx->t_thresh[worker_id] = bt;
    pctx->t_gain[worker_id] = bg;
    free(lc);
    free(rc);
    free(vi);
}

static int32_t build_clf_node(ClfBuildCtx *ctx, uint32_t *samples, size_t n_sub,
                              size_t depth) {
    if (ctx->status != CRATER_OK) {
        return -1;
    }
    if (ensure_node_cap_clf(ctx->m) != CRATER_OK) {
        ctx->status = CRATER_ERR_OOM;
        return -1;
    }
    int32_t node_id = (int32_t)(ctx->m->n_nodes++);
    CraterTreeNode *nd = &ctx->m->nodes[node_id];
    nd->feature = -1;
    nd->left = -1;
    nd->right = -1;
    nd->n_samples = (uint32_t)n_sub;
    nd->threshold = 0.0;
    nd->proba_offset = 0u;

    size_t K = ctx->n_classes;
    const double *sw = ctx->sample_weight;
    double *tot = ctx->tot_counts;
    memset(tot, 0, K * sizeof(double));
    double w_total = 0.0;
    for (size_t i = 0u; i < n_sub; ++i) {
        uint32_t s = samples[i];
        double wi = sw ? sw[s] : 1.0;
        tot[ctx->y_idx[s]] += wi;
        w_total += wi;
    }
    size_t best_cls = 0u;
    for (size_t c = 1u; c < K; ++c) {
        if (tot[c] > tot[best_cls]) {
            best_cls = c;
        }
    }
    nd->value = (double)best_cls;

    double parent_imp =
        impurity_clf(tot, K, w_total, ctx->m->params.criterion);
    size_t min_split = ctx->m->params.min_samples_split >= 2u
                           ? ctx->m->params.min_samples_split
                           : 2u;
    size_t min_leaf =
        ctx->m->params.min_samples_leaf >= 1u ? ctx->m->params.min_samples_leaf : 1u;
    bool is_leaf = !(w_total > 0.0) || (parent_imp <= 1e-12) ||
                   (n_sub < min_split) || (n_sub < 2u * min_leaf) ||
                   (ctx->m->params.max_depth > 0u &&
                    depth >= ctx->m->params.max_depth);

    if (is_leaf) {
        if (ensure_proba_cap_clf(ctx->m, K) != CRATER_OK) {
            ctx->status = CRATER_ERR_OOM;
            return -1;
        }
        nd = &ctx->m->nodes[node_id];
        nd->proba_offset = ctx->m->n_proba_entries;
        double inv_w = w_total > 0.0 ? (1.0 / w_total) : (1.0 / (double)K);
        for (size_t c = 0u; c < K; ++c) {
            ctx->m->leaf_probas[ctx->m->n_proba_entries++] =
                w_total > 0.0 ? (tot[c] * inv_w) : inv_w;
        }
        return node_id;
    }

    size_t n_try = ctx->max_features;
    if (n_try < ctx->n_cols) {
        for (size_t i = 0u; i < n_try; ++i) {
            size_t j = i + crater_rng_range(&ctx->rng, ctx->n_cols - i);
            size_t tmp = ctx->feat_perm[i];
            ctx->feat_perm[i] = ctx->feat_perm[j];
            ctx->feat_perm[j] = tmp;
        }
    }

    /* Use presorted linear scan whenever node has >= 1/12 of samples (zero sorting!) */
    bool use_presort =
        (ctx->presorted_idx != NULL) && (n_sub * 12u >= ctx->n_rows) && (n_sub >= 128u);
    if (use_presort) {
        memset(ctx->weight_map, 0, ctx->n_rows * sizeof(uint16_t));
        for (size_t i = 0u; i < n_sub; ++i) {
            ctx->weight_map[samples[i]]++;
        }
    }

    int32_t best_feat = -1;
    double best_thresh = 0.0;
    double best_gain = 1e-12;

    size_t nt = crater_get_num_threads();
    if (nt > 1u && n_try >= 4u && n_sub >= 512u) {
        int32_t *tf = (int32_t *)malloc(nt * sizeof(int32_t));
        double *tt = (double *)malloc(nt * sizeof(double));
        double *tg = (double *)malloc(nt * sizeof(double));
        if (tf && tt && tg) {
            for (size_t t = 0u; t < nt; ++t) {
                tf[t] = -1;
                tt[t] = 0.0;
                tg[t] = 1e-12;
            }
            ClfParSplitCtx pctx = {ctx, samples, n_sub,       w_total, min_leaf,
                                   parent_imp,   tot,         use_presort,
                                   tf,  tt,      tg};
            crater_pool_parallel_for(crater_global_pool(), n_try, 1u,
                                     clf_par_split_worker, &pctx);
            for (size_t t = 0u; t < nt; ++t) {
                if (tf[t] >= 0 && (tg[t] > best_gain ||
                                   (tg[t] == best_gain && tf[t] < best_feat))) {
                    best_gain = tg[t];
                    best_feat = tf[t];
                    best_thresh = tt[t];
                }
            }
            free(tf);
            free(tt);
            free(tg);
            goto split_found;
        }
        free(tf);
        free(tt);
        free(tg);
    }

    {
        double *lc = ctx->left_counts;
        double *rc = ctx->right_counts;
        for (size_t fi = 0u; fi < n_try; ++fi) {
            size_t f = ctx->feat_perm[fi];
            if (use_presort) {
                eval_clf_feature_presorted(ctx, f, n_sub, w_total, min_leaf,
                                           parent_imp, tot, lc, rc, &best_feat,
                                           &best_thresh, &best_gain);
                continue;
            }
            const double *col = ctx->cols[f];
            for (size_t i = 0u; i < n_sub; ++i) {
                uint32_t s = samples[i];
                ctx->vi_buf[i].val = col[s];
                ctx->vi_buf[i].idx = s;
            }
            sort_vi(ctx->vi_buf, n_sub);
            if (ctx->vi_buf[0].val == ctx->vi_buf[n_sub - 1u].val) {
                continue;
            }
            memset(lc, 0, K * sizeof(double));
            memcpy(rc, tot, K * sizeof(double));
            bool is_gini = (ctx->m->params.criterion == CRATER_CRITERION_GINI);
            double sum_l_sq = 0.0, sum_r_sq = 0.0;
            if (is_gini) {
                for (size_t c = 0u; c < K; ++c) {
                    sum_r_sq += rc[c] * rc[c];
                }
            }
            double wl = 0.0;
            for (size_t i = 0u; i + 1u < n_sub; ++i) {
                uint32_t s = ctx->vi_buf[i].idx;
                size_t c = (size_t)ctx->y_idx[s];
                double dw = sw ? sw[s] : 1.0;
                if (is_gini) {
                    sum_l_sq += 2.0 * lc[c] * dw + dw * dw;
                    sum_r_sq += -2.0 * rc[c] * dw + dw * dw;
                }
                lc[c] += dw;
                rc[c] -= dw;
                wl += dw;
                size_t nl = i + 1u, nr = n_sub - nl;
                double wr = w_total - wl;
                if (nl < min_leaf || nr < min_leaf || !(wl > 0.0) ||
                    !(wr > 0.0) ||
                    ctx->vi_buf[i].val == ctx->vi_buf[i + 1u].val) {
                    continue;
                }
                double imp_l = is_gini
                                   ? (1.0 - sum_l_sq / (wl * wl))
                                   : impurity_clf(lc, K, wl,
                                                  CRATER_CRITERION_ENTROPY);
                double imp_r = is_gini
                                   ? (1.0 - sum_r_sq / (wr * wr))
                                   : impurity_clf(rc, K, wr,
                                                  CRATER_CRITERION_ENTROPY);
                double gain =
                    parent_imp - (wl * imp_l + wr * imp_r) / w_total;
                if (gain > best_gain) {
                    best_gain = gain;
                    best_feat = (int32_t)f;
                    best_thresh =
                        0.5 * (ctx->vi_buf[i].val + ctx->vi_buf[i + 1u].val);
                }
            }
        }
    }

split_found:
    if (best_feat < 0) {
        if (ensure_proba_cap_clf(ctx->m, K) != CRATER_OK) {
            ctx->status = CRATER_ERR_OOM;
            return -1;
        }
        nd = &ctx->m->nodes[node_id];
        nd->proba_offset = ctx->m->n_proba_entries;
        double inv_w = w_total > 0.0 ? (1.0 / w_total) : (1.0 / (double)K);
        for (size_t c = 0u; c < K; ++c) {
            ctx->m->leaf_probas[ctx->m->n_proba_entries++] =
                w_total > 0.0 ? (tot[c] * inv_w) : inv_w;
        }
        return node_id;
    }

    const double *bcol = ctx->cols[best_feat];
    size_t nl = 0u, nr = 0u;
    for (size_t i = 0u; i < n_sub; ++i) {
        uint32_t s = samples[i];
        if (bcol[s] <= best_thresh) {
            samples[nl++] = s;
        } else {
            ctx->part_buf[nr++] = s;
        }
    }
    memcpy(samples + nl, ctx->part_buf, nr * sizeof(uint32_t));

    if (nl < min_leaf || nr < min_leaf) {
        if (ensure_proba_cap_clf(ctx->m, K) != CRATER_OK) {
            ctx->status = CRATER_ERR_OOM;
            return -1;
        }
        nd = &ctx->m->nodes[node_id];
        nd->proba_offset = ctx->m->n_proba_entries;
        double inv_w = w_total > 0.0 ? (1.0 / w_total) : (1.0 / (double)K);
        for (size_t c = 0u; c < K; ++c) {
            ctx->m->leaf_probas[ctx->m->n_proba_entries++] =
                w_total > 0.0 ? (tot[c] * inv_w) : inv_w;
        }
        return node_id;
    }

    if (ctx->m->feature_importances) {
        ctx->m->feature_importances[best_feat] += w_total * best_gain;
    }

    int32_t left_id = build_clf_node(ctx, samples, nl, depth + 1u);
    int32_t right_id = build_clf_node(ctx, samples + nl, nr, depth + 1u);
    if (ctx->status != CRATER_OK) {
        return -1;
    }
    nd = &ctx->m->nodes[node_id];
    nd->feature = best_feat;
    nd->threshold = best_thresh;
    nd->left = left_id;
    nd->right = right_id;
    return node_id;
}

void crater_dt_clf_init(CraterDecisionTreeClassifier *m,
                        CraterTreeParams params) {
    memset(m, 0, sizeof(*m));
    m->params = params;
    if (m->params.min_samples_split < 2u) {
        m->params.min_samples_split = 2u;
    }
    if (m->params.min_samples_leaf < 1u) {
        m->params.min_samples_leaf = 1u;
    }
}

void crater_dt_clf_destroy(CraterDecisionTreeClassifier *m) {
    if (!m) {
        return;
    }
    crater_aligned_free(m->classes);
    crater_aligned_free(m->feature_importances);
    free(m->nodes);
    free(m->leaf_probas);
    memset(m, 0, sizeof(*m));
}

CraterStatus crater_dt_clf_fit_columns(
    CraterDecisionTreeClassifier *m, const double *const *cols, size_t n_rows,
    size_t n_cols, const int64_t *y_idx, size_t n_classes,
    const int64_t *classes, const uint32_t *sample_indices, size_t n_sub,
    const uint32_t *presorted_idx, const double *sample_weight) {
    if (!m || !cols || !y_idx || !classes || n_rows == 0u || n_cols == 0u ||
        n_classes == 0u || n_sub == 0u) {
        return CRATER_ERR_INVALID_ARG;
    }
    CraterTreeParams params = m->params;
    crater_dt_clf_destroy(m);
    m->params = params;
    m->n_features = n_cols;
    m->n_classes = n_classes;
    m->classes = (int64_t *)crater_aligned_alloc(CRATER_SIMD_ALIGN,
                                                 n_classes * sizeof(int64_t));
    m->feature_importances = (double *)crater_aligned_calloc(
        CRATER_SIMD_ALIGN, n_cols, sizeof(double));
    uint32_t *samples = (uint32_t *)malloc(n_sub * sizeof(uint32_t));
    ValIdx *vi_buf = (ValIdx *)malloc(n_sub * sizeof(ValIdx));
    uint32_t *part_buf = (uint32_t *)malloc(n_sub * sizeof(uint32_t));
    uint16_t *wmap =
        presorted_idx ? (uint16_t *)malloc(n_rows * sizeof(uint16_t)) : NULL;
    size_t *feat_perm = (size_t *)malloc(n_cols * sizeof(size_t));
    double *tot_c = (double *)malloc(n_classes * sizeof(double));
    double *left_c = (double *)malloc(n_classes * sizeof(double));
    double *right_c = (double *)malloc(n_classes * sizeof(double));
    if (!m->classes || !m->feature_importances || !samples || !vi_buf ||
        !part_buf || (presorted_idx && !wmap) || !feat_perm || !tot_c ||
        !left_c || !right_c) {
        free(samples);
        free(vi_buf);
        free(part_buf);
        free(wmap);
        free(feat_perm);
        free(tot_c);
        free(left_c);
        free(right_c);
        crater_dt_clf_destroy(m);
        return CRATER_ERR_OOM;
    }
    memcpy(m->classes, classes, n_classes * sizeof(int64_t));
    if (sample_indices) {
        memcpy(samples, sample_indices, n_sub * sizeof(uint32_t));
    } else {
        for (size_t i = 0u; i < n_sub; ++i) {
            samples[i] = (uint32_t)i;
        }
    }
    for (size_t f = 0u; f < n_cols; ++f) {
        feat_perm[f] = f;
    }

    size_t max_feat = params.max_features;
    if (max_feat == 0u || max_feat > n_cols) {
        max_feat = n_cols;
    }
    ClfBuildCtx ctx;
    memset(&ctx, 0, sizeof(ctx));
    ctx.m = m;
    ctx.cols = cols;
    ctx.presorted_idx = presorted_idx;
    ctx.sample_weight = sample_weight;
    ctx.n_rows = n_rows;
    ctx.n_cols = n_cols;
    ctx.y_idx = y_idx;
    ctx.n_classes = n_classes;
    ctx.max_features = max_feat;
    crater_rng_seed(&ctx.rng, params.seed);
    ctx.vi_buf = vi_buf;
    ctx.part_buf = part_buf;
    ctx.weight_map = wmap;
    ctx.feat_perm = feat_perm;
    ctx.tot_counts = tot_c;
    ctx.left_counts = left_c;
    ctx.right_counts = right_c;
    ctx.status = CRATER_OK;

    build_clf_node(&ctx, samples, n_sub, 0u);

    free(samples);
    free(vi_buf);
    free(part_buf);
    free(wmap);
    free(feat_perm);
    free(tot_c);
    free(left_c);
    free(right_c);

    if (ctx.status == CRATER_OK) {
        normalize_tree_imp(m->feature_importances, n_cols);
        m->fitted = true;
    } else {
        crater_dt_clf_destroy(m);
    }
    return ctx.status;
}

CraterStatus crater_dt_clf_fit_columnar(CraterDecisionTreeClassifier *m,
                                        const CraterColumnarView *X,
                                        const int64_t *y,
                                        const double *sample_weight) {
    if (!m || !X || !X->cols || !y || X->n_rows == 0u || X->n_cols == 0u) {
        return crater_set_last_error(CRATER_ERR_INVALID_ARG,
                                     "crater_dt_clf_fit_columnar: invalid arg");
    }
    CraterLabelEncoder le;
    crater_label_encoder_init(&le);
    CraterStatus st = crater_label_encoder_fit(&le, y, X->n_rows);
    if (st != CRATER_OK) {
        return st;
    }
    int64_t *y_idx = (int64_t *)malloc(X->n_rows * sizeof(int64_t));
    if (!y_idx) {
        crater_label_encoder_destroy(&le);
        return CRATER_ERR_OOM;
    }
    crater_label_encoder_transform(&le, y, X->n_rows, y_idx);
    double *eff_w = NULL;
    st = crater_compute_clf_weights(y_idx, X->n_rows, le.n_classes,
                                    sample_weight,
                                    m->params.class_weight_balanced, &eff_w);
    if (st != CRATER_OK) {
        free(y_idx);
        crater_label_encoder_destroy(&le);
        return st;
    }
    uint32_t *presorted = NULL;
    if (X->n_rows >= 256u) {
        crater_tree_presort_columns(X->cols, X->n_rows, X->n_cols, &presorted);
    }
    st = crater_dt_clf_fit_columns(m, X->cols, X->n_rows, X->n_cols, y_idx,
                                   le.n_classes, le.classes, NULL, X->n_rows,
                                   presorted, eff_w);
    crater_aligned_free(eff_w);
    free(presorted);
    free(y_idx);
    crater_label_encoder_destroy(&le);
    return st;
}

CraterStatus crater_dt_clf_fit(CraterDecisionTreeClassifier *m,
                               const CraterMatrixView *X, const int64_t *y,
                               const double *sample_weight) {
    if (!m || !X || !X->data || !y || X->n_rows == 0u || X->n_cols == 0u) {
        return crater_set_last_error(CRATER_ERR_INVALID_ARG,
                                     "crater_dt_clf_fit: invalid arg");
    }
    CraterMatrix Xt;
    CraterStatus st = crater_matrix_transpose(X, &Xt);
    if (st != CRATER_OK) {
        return st;
    }
    const double **cols = (const double **)malloc(X->n_cols * sizeof(double *));
    if (!cols) {
        crater_matrix_destroy(&Xt);
        return CRATER_ERR_OOM;
    }
    for (size_t f = 0u; f < X->n_cols; ++f) {
        cols[f] = Xt.data + f * X->n_rows;
    }
    CraterColumnarView view = {.n_rows = X->n_rows,
                               .n_cols = X->n_cols,
                               .cols = cols,
                               .validities = NULL};
    st = crater_dt_clf_fit_columnar(m, &view, y, sample_weight);
    free(cols);
    crater_matrix_destroy(&Xt);
    return st;
}

CraterStatus crater_dt_clf_predict_proba(const CraterDecisionTreeClassifier *m,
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
    size_t K = m->n_classes;
    for (size_t i = 0u; i < X->n_rows; ++i) {
        const double *row = X->data + i * X->stride;
        int32_t cur = 0;
        while (m->nodes[cur].feature >= 0) {
            cur = (row[m->nodes[cur].feature] <= m->nodes[cur].threshold)
                      ? m->nodes[cur].left
                      : m->nodes[cur].right;
        }
        memcpy(proba_out + i * K, m->leaf_probas + m->nodes[cur].proba_offset,
               K * sizeof(double));
    }
    return CRATER_OK;
}

CraterStatus crater_dt_clf_predict(const CraterDecisionTreeClassifier *m,
                                   const CraterMatrixView *X, int64_t *y_out) {
    if (!m || !X || !X->data || !y_out) {
        return CRATER_ERR_INVALID_ARG;
    }
    if (!m->fitted) {
        return CRATER_ERR_NOT_FITTED;
    }
    if (X->n_cols != m->n_features) {
        return CRATER_ERR_SHAPE;
    }
    for (size_t i = 0u; i < X->n_rows; ++i) {
        const double *row = X->data + i * X->stride;
        int32_t cur = 0;
        while (m->nodes[cur].feature >= 0) {
            cur = (row[m->nodes[cur].feature] <= m->nodes[cur].threshold)
                      ? m->nodes[cur].left
                      : m->nodes[cur].right;
        }
        y_out[i] = m->classes[(size_t)m->nodes[cur].value];
    }
    return CRATER_OK;
}

static void write_tree_nodes(CraterWriter *w, const CraterTreeNode *nodes,
                             size_t n_nodes) {
    crater_write_u64(w, (uint64_t)n_nodes);
    for (size_t i = 0u; i < n_nodes; ++i) {
        crater_write_i32(w, nodes[i].feature);
        crater_write_i32(w, nodes[i].left);
        crater_write_i32(w, nodes[i].right);
        crater_write_u32(w, nodes[i].n_samples);
        crater_write_f64(w, nodes[i].threshold);
        crater_write_f64(w, nodes[i].value);
        crater_write_u64(w, (uint64_t)nodes[i].proba_offset);
    }
}

static CraterStatus read_tree_nodes(CraterReader *r, CraterTreeNode **out_nodes,
                                    size_t *out_n) {
    size_t n = (size_t)crater_read_u64(r);
    if (r->status != CRATER_OK) {
        return r->status;
    }
    if (n > (r->len - r->pos) / 40u) {
        return CRATER_ERR_FORMAT;
    }
    CraterTreeNode *nodes =
        (CraterTreeNode *)calloc(n > 0u ? n : 1u, sizeof(CraterTreeNode));
    if (!nodes) {
        return CRATER_ERR_OOM;
    }
    for (size_t i = 0u; i < n; ++i) {
        nodes[i].feature = crater_read_i32(r);
        nodes[i].left = crater_read_i32(r);
        nodes[i].right = crater_read_i32(r);
        nodes[i].n_samples = crater_read_u32(r);
        nodes[i].threshold = crater_read_f64(r);
        nodes[i].value = crater_read_f64(r);
        nodes[i].proba_offset = (size_t)crater_read_u64(r);
    }
    if (r->status != CRATER_OK) {
        free(nodes);
        return r->status;
    }
    *out_nodes = nodes;
    *out_n = n;
    return CRATER_OK;
}

CraterStatus crater_dt_clf_save(const CraterDecisionTreeClassifier *m,
                                CraterWriter *w) {
    if (!m || !w || !m->fitted) {
        return CRATER_ERR_INVALID_ARG;
    }
    crater_writer_begin_model(w, CRATER_MODEL_DT_CLF);
    crater_write_u32(w, (uint32_t)m->params.criterion);
    crater_write_u64(w, (uint64_t)m->n_features);
    crater_write_i64_array(w, m->classes, m->n_classes);
    crater_write_f64_array(w, m->feature_importances, m->n_features);
    write_tree_nodes(w, m->nodes, m->n_nodes);
    crater_write_f64_array(w, m->leaf_probas, m->n_proba_entries);
    return crater_writer_finish_model(w);
}

CraterStatus crater_dt_clf_load(CraterDecisionTreeClassifier *m,
                                CraterReader *r) {
    if (!m || !r) {
        return CRATER_ERR_INVALID_ARG;
    }
    CraterStatus st = crater_reader_verify_model(r, CRATER_MODEL_DT_CLF, NULL);
    if (st != CRATER_OK) {
        return st;
    }
    crater_dt_clf_destroy(m);
    m->params.criterion = (CraterTreeCriterion)crater_read_u32(r);
    m->n_features = (size_t)crater_read_u64(r);
    st = crater_read_i64_array_alloc(r, &m->classes, &m->n_classes);
    if (st == CRATER_OK) {
        size_t n_imp = 0u;
        st = crater_read_f64_array_alloc(r, &m->feature_importances, &n_imp);
        if (st == CRATER_OK && n_imp != m->n_features) {
            st = CRATER_ERR_FORMAT;
        }
    }
    if (st == CRATER_OK) {
        st = read_tree_nodes(r, &m->nodes, &m->n_nodes);
        m->cap_nodes = m->n_nodes;
    }
    if (st == CRATER_OK) {
        double *lp = NULL;
        st = crater_read_f64_array_alloc(r, &lp, &m->n_proba_entries);
        if (st == CRATER_OK && lp) {
            m->leaf_probas =
                (double *)malloc(m->n_proba_entries * sizeof(double));
            if (!m->leaf_probas) {
                crater_aligned_free(lp);
                st = CRATER_ERR_OOM;
            } else {
                memcpy(m->leaf_probas, lp, m->n_proba_entries * sizeof(double));
                crater_aligned_free(lp);
                m->cap_proba_entries = m->n_proba_entries;
            }
        }
    }
    if (st != CRATER_OK) {
        crater_dt_clf_destroy(m);
        return st;
    }
    m->fitted = true;
    return CRATER_OK;
}

/* =========================================================================
 * CART Decision Tree Regressor (MSE, Presorted Linear Scan + Parallel Features)
 * ========================================================================= */
typedef struct RegBuildCtx {
    CraterDecisionTreeRegressor *m;
    const double *const *cols;
    const uint32_t *presorted_idx;
    const double *sample_weight;
    size_t n_rows;
    size_t n_cols;
    const double *y;
    size_t max_features;
    CraterRng rng;
    ValIdx *vi_buf;
    uint32_t *part_buf;
    uint16_t *weight_map;
    size_t *feat_perm;
    CraterStatus status;
} RegBuildCtx;

static void eval_reg_feature_presorted(const RegBuildCtx *ctx, size_t f,
                                       size_t n_sub, double w_total,
                                       size_t min_leaf, double mean_y,
                                       int32_t *best_feat, double *best_thresh,
                                       double *best_proxy) {
    size_t n = ctx->n_rows;
    const double *col = ctx->cols[f];
    const uint32_t *ord = ctx->presorted_idx + f * n;
    const uint16_t *wmap = ctx->weight_map;
    const double *sw = ctx->sample_weight;

    size_t nl = 0u;
    double wl = 0.0;
    double sum_l = 0.0;
    double prev_val = 0.0;
    bool have_prev = false;

    for (size_t i = 0u; i < n; ++i) {
        uint32_t s = ord[i];
        uint16_t mult = wmap[s];
        if (mult == 0u) {
            continue;
        }
        double val = col[s];
        double wr = w_total - wl;
        if (have_prev && val > prev_val && nl >= min_leaf &&
            (n_sub - nl) >= min_leaf && wl > 0.0 && wr > 0.0) {
            double proxy = (sum_l * sum_l) * w_total / (wl * wr);
            if (proxy > *best_proxy) {
                *best_proxy = proxy;
                *best_feat = (int32_t)f;
                *best_thresh = 0.5 * (prev_val + val);
            }
        }
        double dw = (double)mult * (sw ? sw[s] : 1.0);
        sum_l += dw * (ctx->y[s] - mean_y);
        wl += dw;
        nl += mult;
        prev_val = val;
        have_prev = true;
        if (nl >= n_sub) {
            break;
        }
    }
}

static int32_t build_reg_node(RegBuildCtx *ctx, uint32_t *samples, size_t n_sub,
                              size_t depth) {
    if (ctx->status != CRATER_OK) {
        return -1;
    }
    if (ensure_node_cap_reg(ctx->m) != CRATER_OK) {
        ctx->status = CRATER_ERR_OOM;
        return -1;
    }
    int32_t node_id = (int32_t)(ctx->m->n_nodes++);
    CraterTreeNode *nd = &ctx->m->nodes[node_id];
    nd->feature = -1;
    nd->left = -1;
    nd->right = -1;
    nd->n_samples = (uint32_t)n_sub;
    nd->threshold = 0.0;
    nd->proba_offset = 0u;

    const double *sw = ctx->sample_weight;
    double sum_y = 0.0, w_total = 0.0;
    for (size_t i = 0u; i < n_sub; ++i) {
        uint32_t s = samples[i];
        double wi = sw ? sw[s] : 1.0;
        sum_y += wi * ctx->y[s];
        w_total += wi;
    }
    double mean_y = w_total > 0.0 ? (sum_y / w_total) : 0.0;
    nd->value = mean_y;

    double sum_sq_centered = 0.0;
    for (size_t i = 0u; i < n_sub; ++i) {
        uint32_t s = samples[i];
        double wi = sw ? sw[s] : 1.0;
        double d = ctx->y[s] - mean_y;
        sum_sq_centered += wi * d * d;
    }

    size_t min_split = ctx->m->params.min_samples_split >= 2u
                           ? ctx->m->params.min_samples_split
                           : 2u;
    size_t min_leaf =
        ctx->m->params.min_samples_leaf >= 1u ? ctx->m->params.min_samples_leaf : 1u;
    if (!(w_total > 0.0) || sum_sq_centered <= 1e-12 * w_total ||
        n_sub < min_split || n_sub < 2u * min_leaf ||
        (ctx->m->params.max_depth > 0u && depth >= ctx->m->params.max_depth)) {
        return node_id;
    }

    size_t n_try = ctx->max_features;
    if (n_try < ctx->n_cols) {
        for (size_t i = 0u; i < n_try; ++i) {
            size_t j = i + crater_rng_range(&ctx->rng, ctx->n_cols - i);
            size_t tmp = ctx->feat_perm[i];
            ctx->feat_perm[i] = ctx->feat_perm[j];
            ctx->feat_perm[j] = tmp;
        }
    }

    bool use_presort =
        (ctx->presorted_idx != NULL) && (n_sub * 12u >= ctx->n_rows) && (n_sub >= 128u);
    if (use_presort) {
        memset(ctx->weight_map, 0, ctx->n_rows * sizeof(uint16_t));
        for (size_t i = 0u; i < n_sub; ++i) {
            ctx->weight_map[samples[i]]++;
        }
    }

    int32_t best_feat = -1;
    double best_thresh = 0.0;
    double best_proxy = 1e-12;

    for (size_t fi = 0u; fi < n_try; ++fi) {
        size_t f = ctx->feat_perm[fi];
        if (use_presort) {
            eval_reg_feature_presorted(ctx, f, n_sub, w_total, min_leaf, mean_y,
                                       &best_feat, &best_thresh, &best_proxy);
            continue;
        }
        const double *col = ctx->cols[f];
        for (size_t i = 0u; i < n_sub; ++i) {
            uint32_t s = samples[i];
            ctx->vi_buf[i].val = col[s];
            ctx->vi_buf[i].idx = s;
        }
        sort_vi(ctx->vi_buf, n_sub);
        if (ctx->vi_buf[0].val == ctx->vi_buf[n_sub - 1u].val) {
            continue;
        }
        double sum_l = 0.0, wl = 0.0;
        for (size_t i = 0u; i + 1u < n_sub; ++i) {
            uint32_t s = ctx->vi_buf[i].idx;
            double wi = sw ? sw[s] : 1.0;
            sum_l += wi * (ctx->y[s] - mean_y);
            wl += wi;
            size_t nl = i + 1u, nr = n_sub - nl;
            double wr = w_total - wl;
            if (nl < min_leaf || nr < min_leaf || !(wl > 0.0) || !(wr > 0.0) ||
                ctx->vi_buf[i].val == ctx->vi_buf[i + 1u].val) {
                continue;
            }
            double proxy = (sum_l * sum_l) * w_total / (wl * wr);
            if (proxy > best_proxy) {
                best_proxy = proxy;
                best_feat = (int32_t)f;
                best_thresh =
                    0.5 * (ctx->vi_buf[i].val + ctx->vi_buf[i + 1u].val);
            }
        }
    }

    if (best_feat < 0) {
        return node_id;
    }

    const double *bcol = ctx->cols[best_feat];
    size_t nl = 0u, nr = 0u;
    for (size_t i = 0u; i < n_sub; ++i) {
        uint32_t s = samples[i];
        if (bcol[s] <= best_thresh) {
            samples[nl++] = s;
        } else {
            ctx->part_buf[nr++] = s;
        }
    }
    memcpy(samples + nl, ctx->part_buf, nr * sizeof(uint32_t));
    if (nl < min_leaf || nr < min_leaf) {
        return node_id;
    }

    if (ctx->m->feature_importances) {
        ctx->m->feature_importances[best_feat] += best_proxy;
    }

    int32_t left_id = build_reg_node(ctx, samples, nl, depth + 1u);
    int32_t right_id = build_reg_node(ctx, samples + nl, nr, depth + 1u);
    if (ctx->status != CRATER_OK) {
        return -1;
    }
    nd = &ctx->m->nodes[node_id];
    nd->feature = best_feat;
    nd->threshold = best_thresh;
    nd->left = left_id;
    nd->right = right_id;
    return node_id;
}

void crater_dt_reg_init(CraterDecisionTreeRegressor *m,
                        CraterTreeParams params) {
    memset(m, 0, sizeof(*m));
    m->params = params;
    m->params.criterion = CRATER_CRITERION_MSE;
    if (m->params.min_samples_split < 2u) {
        m->params.min_samples_split = 2u;
    }
    if (m->params.min_samples_leaf < 1u) {
        m->params.min_samples_leaf = 1u;
    }
}

void crater_dt_reg_destroy(CraterDecisionTreeRegressor *m) {
    if (!m) {
        return;
    }
    crater_aligned_free(m->feature_importances);
    free(m->nodes);
    memset(m, 0, sizeof(*m));
}

CraterStatus crater_dt_reg_fit_columns(
    CraterDecisionTreeRegressor *m, const double *const *cols, size_t n_rows,
    size_t n_cols, const double *y, const uint32_t *sample_indices,
    size_t n_sub, const uint32_t *presorted_idx, const double *sample_weight) {
    if (!m || !cols || !y || n_rows == 0u || n_cols == 0u || n_sub == 0u) {
        return CRATER_ERR_INVALID_ARG;
    }
    CraterTreeParams params = m->params;
    crater_dt_reg_destroy(m);
    m->params = params;
    m->n_features = n_cols;
    m->feature_importances = (double *)crater_aligned_calloc(
        CRATER_SIMD_ALIGN, n_cols, sizeof(double));

    uint32_t *samples = (uint32_t *)malloc(n_sub * sizeof(uint32_t));
    ValIdx *vi_buf = (ValIdx *)malloc(n_sub * sizeof(ValIdx));
    uint32_t *part_buf = (uint32_t *)malloc(n_sub * sizeof(uint32_t));
    uint16_t *wmap =
        presorted_idx ? (uint16_t *)malloc(n_rows * sizeof(uint16_t)) : NULL;
    size_t *feat_perm = (size_t *)malloc(n_cols * sizeof(size_t));
    if (!m->feature_importances || !samples || !vi_buf || !part_buf ||
        (presorted_idx && !wmap) || !feat_perm) {
        free(samples);
        free(vi_buf);
        free(part_buf);
        free(wmap);
        free(feat_perm);
        crater_dt_reg_destroy(m);
        return CRATER_ERR_OOM;
    }
    if (sample_indices) {
        memcpy(samples, sample_indices, n_sub * sizeof(uint32_t));
    } else {
        for (size_t i = 0u; i < n_sub; ++i) {
            samples[i] = (uint32_t)i;
        }
    }
    for (size_t f = 0u; f < n_cols; ++f) {
        feat_perm[f] = f;
    }

    size_t max_feat = params.max_features;
    if (max_feat == 0u || max_feat > n_cols) {
        max_feat = n_cols;
    }
    RegBuildCtx ctx;
    memset(&ctx, 0, sizeof(ctx));
    ctx.m = m;
    ctx.cols = cols;
    ctx.presorted_idx = presorted_idx;
    ctx.sample_weight = sample_weight;
    ctx.n_rows = n_rows;
    ctx.n_cols = n_cols;
    ctx.y = y;
    ctx.max_features = max_feat;
    crater_rng_seed(&ctx.rng, params.seed);
    ctx.vi_buf = vi_buf;
    ctx.part_buf = part_buf;
    ctx.weight_map = wmap;
    ctx.feat_perm = feat_perm;
    ctx.status = CRATER_OK;

    build_reg_node(&ctx, samples, n_sub, 0u);

    free(samples);
    free(vi_buf);
    free(part_buf);
    free(wmap);
    free(feat_perm);

    if (ctx.status == CRATER_OK) {
        normalize_tree_imp(m->feature_importances, n_cols);
        m->fitted = true;
    } else {
        crater_dt_reg_destroy(m);
    }
    return ctx.status;
}

CraterStatus crater_dt_reg_fit_columnar(CraterDecisionTreeRegressor *m,
                                        const CraterColumnarView *X,
                                        const double *y,
                                        const double *sample_weight) {
    if (!m || !X || !X->cols || !y || X->n_rows == 0u || X->n_cols == 0u) {
        return crater_set_last_error(CRATER_ERR_INVALID_ARG,
                                     "crater_dt_reg_fit_columnar: invalid arg");
    }
    CraterStatus wst =
        crater_validate_sample_weight(sample_weight, X->n_rows, NULL);
    if (wst != CRATER_OK) {
        return wst;
    }
    uint32_t *presorted = NULL;
    if (X->n_rows >= 256u) {
        crater_tree_presort_columns(X->cols, X->n_rows, X->n_cols, &presorted);
    }
    CraterStatus st = crater_dt_reg_fit_columns(m, X->cols, X->n_rows,
                                                X->n_cols, y, NULL, X->n_rows,
                                                presorted, sample_weight);
    free(presorted);
    return st;
}

CraterStatus crater_dt_reg_fit(CraterDecisionTreeRegressor *m,
                               const CraterMatrixView *X, const double *y,
                               const double *sample_weight) {
    if (!m || !X || !X->data || !y || X->n_rows == 0u || X->n_cols == 0u) {
        return crater_set_last_error(CRATER_ERR_INVALID_ARG,
                                     "crater_dt_reg_fit: invalid arg");
    }
    CraterMatrix Xt;
    CraterStatus st = crater_matrix_transpose(X, &Xt);
    if (st != CRATER_OK) {
        return st;
    }
    const double **cols = (const double **)malloc(X->n_cols * sizeof(double *));
    if (!cols) {
        crater_matrix_destroy(&Xt);
        return CRATER_ERR_OOM;
    }
    for (size_t f = 0u; f < X->n_cols; ++f) {
        cols[f] = Xt.data + f * X->n_rows;
    }
    CraterColumnarView view = {.n_rows = X->n_rows,
                               .n_cols = X->n_cols,
                               .cols = cols,
                               .validities = NULL};
    st = crater_dt_reg_fit_columnar(m, &view, y, sample_weight);
    free(cols);
    crater_matrix_destroy(&Xt);
    return st;
}

CraterStatus crater_dt_reg_predict(const CraterDecisionTreeRegressor *m,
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
    for (size_t i = 0u; i < X->n_rows; ++i) {
        const double *row = X->data + i * X->stride;
        int32_t cur = 0;
        while (m->nodes[cur].feature >= 0) {
            cur = (row[m->nodes[cur].feature] <= m->nodes[cur].threshold)
                      ? m->nodes[cur].left
                      : m->nodes[cur].right;
        }
        y_out[i] = m->nodes[cur].value;
    }
    return CRATER_OK;
}

CraterStatus crater_dt_reg_save(const CraterDecisionTreeRegressor *m,
                                CraterWriter *w) {
    if (!m || !w || !m->fitted) {
        return CRATER_ERR_INVALID_ARG;
    }
    crater_writer_begin_model(w, CRATER_MODEL_DT_REG);
    crater_write_u64(w, (uint64_t)m->n_features);
    crater_write_f64_array(w, m->feature_importances, m->n_features);
    write_tree_nodes(w, m->nodes, m->n_nodes);
    return crater_writer_finish_model(w);
}

CraterStatus crater_dt_reg_load(CraterDecisionTreeRegressor *m,
                                CraterReader *r) {
    if (!m || !r) {
        return CRATER_ERR_INVALID_ARG;
    }
    CraterStatus st = crater_reader_verify_model(r, CRATER_MODEL_DT_REG, NULL);
    if (st != CRATER_OK) {
        return st;
    }
    crater_dt_reg_destroy(m);
    m->n_features = (size_t)crater_read_u64(r);
    size_t n_imp = 0u;
    st = crater_read_f64_array_alloc(r, &m->feature_importances, &n_imp);
    if (st == CRATER_OK && n_imp != m->n_features) {
        st = CRATER_ERR_FORMAT;
    }
    if (st == CRATER_OK) {
        st = read_tree_nodes(r, &m->nodes, &m->n_nodes);
    }
    if (st != CRATER_OK) {
        crater_dt_reg_destroy(m);
        return st;
    }
    m->cap_nodes = m->n_nodes;
    m->fitted = true;
    return CRATER_OK;
}
