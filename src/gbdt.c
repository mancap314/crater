#include "crater/gbdt.h"
#include "crater/preprocess.h"
#include "crater/thread_pool.h"

#include <float.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>

#define HIST_MAX_BINS 256u

CraterHistGBDTParams crater_hist_gbdt_default_params(void) {
    CraterHistGBDTParams p;
    p.max_iter = 100u;
    p.learning_rate = 0.1;
    p.max_leaf_nodes = 31u;
    p.max_depth = 0u;
    p.min_samples_leaf = 20u;
    p.l2_regularization = 0.0;
    p.max_bins = 255u;
    p.min_gain_to_split = 0.0;
    p.reg_loss = CRATER_GBDT_LOSS_MSE;
    p.huber_delta = 1.0;
    p.seed = 42u;
    return p;
}

static void insertion_sort_f64(double *a, size_t n) {
    for (size_t i = 1u; i < n; ++i) {
        double key = a[i];
        size_t j = i;
        while (j > 0u && a[j - 1u] > key) {
            a[j] = a[j - 1u];
            j--;
        }
        a[j] = key;
    }
}

static void sort_f64_fast(double *a, size_t n) {
    size_t lo_s[64], hi_s[64];
    int top = 0;
    if (n <= 1u) {
        return;
    }
    lo_s[top] = 0u;
    hi_s[top] = n;
    top++;
    while (top > 0) {
        top--;
        size_t lo = lo_s[top], hi = hi_s[top];
        while (hi - lo > 24u) {
            size_t mid = lo + (hi - lo) / 2u;
            if (a[mid] < a[lo]) {
                double t = a[lo];
                a[lo] = a[mid];
                a[mid] = t;
            }
            if (a[hi - 1u] < a[lo]) {
                double t = a[lo];
                a[lo] = a[hi - 1u];
                a[hi - 1u] = t;
            }
            if (a[hi - 1u] < a[mid]) {
                double t = a[mid];
                a[mid] = a[hi - 1u];
                a[hi - 1u] = t;
            }
            double piv = a[mid];
            size_t i = lo, j = hi - 1u;
            for (;;) {
                while (a[i] < piv) {
                    i++;
                }
                while (a[j] > piv) {
                    j--;
                }
                if (i >= j) {
                    break;
                }
                double t = a[i];
                a[i] = a[j];
                a[j] = t;
                i++;
                j--;
            }
            size_t split = j + 1u;
            if (split - lo < hi - split) {
                lo_s[top] = split;
                hi_s[top] = hi;
                top++;
                hi = split;
            } else {
                lo_s[top] = lo;
                hi_s[top] = split;
                top++;
                lo = split;
            }
        }
        insertion_sort_f64(a + lo, hi - lo);
    }
}

/* =========================================================================
 * Quantile Binner: maps X (n x p) -> column-major uint8_t X_bin (p x n)
 * ========================================================================= */
typedef struct BinnedDataset {
    size_t n_rows;
    size_t n_cols;
    uint8_t *X_bin;           /* p x n_rows column-major */
    uint16_t *n_bins;         /* number of bins per feature (<= max_bins) */
    double *thresholds;       /* p x HIST_MAX_BINS split thresholds */
} BinnedDataset;

static void binned_destroy(BinnedDataset *bd) {
    if (!bd) {
        return;
    }
    crater_aligned_free(bd->X_bin);
    free(bd->n_bins);
    free(bd->thresholds);
    memset(bd, 0, sizeof(*bd));
}

typedef struct BinWorkerCtx {
    const CraterMatrixView *X;
    BinnedDataset *bd;
    size_t max_bins;
} BinWorkerCtx;

static void bin_feature_worker(size_t start, size_t end, size_t worker_id,
                               void *ctx_ptr) {
    (void)worker_id;
    BinWorkerCtx *ctx = (BinWorkerCtx *)ctx_ptr;
    const CraterMatrixView *X = ctx->X;
    BinnedDataset *bd = ctx->bd;
    size_t n = X->n_rows;
    size_t max_bins = ctx->max_bins;
    if (max_bins < 2u) {
        max_bins = 2u;
    }
    if (max_bins > 255u) {
        max_bins = 255u;
    }

    double *col_vals = (double *)malloc(n * sizeof(double));
    if (!col_vals) {
        return;
    }

    for (size_t f = start; f < end; ++f) {
        size_t valid_n = 0u;
        for (size_t i = 0u; i < n; ++i) {
            double v = X->data[i * X->stride + f];
            if (!isnan(v)) {
                col_vals[valid_n++] = v;
            }
        }
        double *thr = bd->thresholds + f * HIST_MAX_BINS;
        uint8_t *xbin_f = bd->X_bin + f * n;
        if (valid_n == 0u) {
            bd->n_bins[f] = 1u;
            thr[0] = 0.0;
            memset(xbin_f, 0, n);
            continue;
        }
        sort_f64_fast(col_vals, valid_n);

        /* Collect unique quantile midpoints (up to max_bins - 1 thresholds) */
        size_t n_thr = 0u;
        size_t max_thr = max_bins - 1u;
        /* Count distinct values quickly */
        size_t uniq = 1u;
        for (size_t i = 1u; i < valid_n; ++i) {
            if (col_vals[i] != col_vals[i - 1u]) {
                uniq++;
            }
        }
        if (uniq <= max_bins) {
            double prev = col_vals[0];
            for (size_t i = 1u; i < valid_n; ++i) {
                if (col_vals[i] != prev) {
                    thr[n_thr++] = 0.5 * (prev + col_vals[i]);
                    prev = col_vals[i];
                }
            }
        } else {
            double last_t = -DBL_MAX;
            for (size_t b = 1u; b <= max_thr; ++b) {
                size_t idx = (b * valid_n) / max_bins;
                if (idx >= valid_n) {
                    idx = valid_n - 1u;
                }
                double v = col_vals[idx];
                if (n_thr == 0u || v > last_t) {
                    thr[n_thr++] = v;
                    last_t = v;
                }
            }
        }
        bd->n_bins[f] = (uint16_t)(n_thr + 1u);

        /* Binary-search bin assignment for every sample */
        for (size_t i = 0u; i < n; ++i) {
            double v = X->data[i * X->stride + f];
            if (isnan(v)) {
                xbin_f[i] = 255u;
                continue;
            }
            size_t lo = 0u, hi = n_thr;
            while (lo < hi) {
                size_t mid = (lo + hi) >> 1u;
                if (v <= thr[mid]) {
                    hi = mid;
                } else {
                    lo = mid + 1u;
                }
            }
            xbin_f[i] = (uint8_t)lo;
        }
    }
    free(col_vals);
}

static CraterStatus binned_build(BinnedDataset *bd, const CraterMatrixView *X,
                                 size_t max_bins) {
    memset(bd, 0, sizeof(*bd));
    bd->n_rows = X->n_rows;
    bd->n_cols = X->n_cols;
    bd->X_bin = (uint8_t *)crater_aligned_alloc(CRATER_SIMD_ALIGN,
                                                X->n_rows * X->n_cols);
    bd->n_bins = (uint16_t *)calloc(X->n_cols, sizeof(uint16_t));
    bd->thresholds =
        (double *)calloc(X->n_cols * HIST_MAX_BINS, sizeof(double));
    if (!bd->X_bin || !bd->n_bins || !bd->thresholds) {
        binned_destroy(bd);
        return CRATER_ERR_OOM;
    }
    BinWorkerCtx ctx = {X, bd, max_bins};
    if (X->n_cols >= 4u && X->n_rows >= 256u) {
        crater_pool_parallel_for(crater_global_pool(), X->n_cols, 1u,
                                 bin_feature_worker, &ctx);
    } else {
        bin_feature_worker(0u, X->n_cols, 0u, &ctx);
    }
    return CRATER_OK;
}

/* =========================================================================
 * Histogram Tree Grower (Leaf-wise Best-First + Histogram Subtraction Trick)
 * ========================================================================= */
typedef struct HistBin {
    double g;
    double h;
    uint32_t cnt;
} HistBin;

typedef struct SplitCandidate {
    int32_t node_id;
    int32_t feature;
    uint8_t bin_thresh;
    double threshold;
    double gain;
    double left_g, left_h;
    uint32_t left_cnt;
    double right_g, right_h;
    uint32_t right_cnt;
    size_t sample_start;
    size_t sample_end;
    size_t depth;
    int32_t hist_slot;
} SplitCandidate;

typedef struct HistBuildCtx {
    const BinnedDataset *bd;
    const uint32_t *sample_idx;
    size_t start;
    size_t n_sub;
    const double *ord_g;
    const double *ord_h;
    bool is_root;
    bool unit_hess;
    HistBin *hist; /* p x HIST_MAX_BINS */
} HistBuildCtx;

static void hist_build_worker(size_t f_start, size_t f_end, size_t worker_id,
                              void *ctx_ptr) {
    (void)worker_id;
    const HistBuildCtx *ctx = (const HistBuildCtx *)ctx_ptr;
    const BinnedDataset *bd = ctx->bd;
    size_t n = bd->n_rows;
    size_t n_sub = ctx->n_sub;
    const uint32_t *sidx = ctx->sample_idx + ctx->start;
    const double *og = ctx->ord_g;
    const double *oh = ctx->ord_h;
    bool is_root = ctx->is_root;
    bool unit_hess = ctx->unit_hess;

    for (size_t f = f_start; f < f_end; ++f) {
        HistBin *hf = ctx->hist + f * HIST_MAX_BINS;
        memset(hf, 0, HIST_MAX_BINS * sizeof(HistBin));
        const uint8_t *xf = bd->X_bin + f * n;
        if (is_root) {
            if (unit_hess) {
                size_t i = 0u;
                for (; i + 4u <= n_sub; i += 4u) {
                    uint8_t b0 = xf[i], b1 = xf[i + 1u], b2 = xf[i + 2u],
                            b3 = xf[i + 3u];
                    hf[b0].g += og[i];
                    hf[b0].cnt++;
                    hf[b1].g += og[i + 1u];
                    hf[b1].cnt++;
                    hf[b2].g += og[i + 2u];
                    hf[b2].cnt++;
                    hf[b3].g += og[i + 3u];
                    hf[b3].cnt++;
                }
                for (; i < n_sub; ++i) {
                    uint8_t b = xf[i];
                    hf[b].g += og[i];
                    hf[b].cnt++;
                }
                size_t nb = bd->n_bins[f];
                for (size_t b = 0u; b < nb; ++b) {
                    hf[b].h = (double)hf[b].cnt;
                }
            } else {
                size_t i = 0u;
                for (; i + 4u <= n_sub; i += 4u) {
                    uint8_t b0 = xf[i], b1 = xf[i + 1u], b2 = xf[i + 2u],
                            b3 = xf[i + 3u];
                    hf[b0].g += og[i];
                    hf[b0].h += oh[i];
                    hf[b0].cnt++;
                    hf[b1].g += og[i + 1u];
                    hf[b1].h += oh[i + 1u];
                    hf[b1].cnt++;
                    hf[b2].g += og[i + 2u];
                    hf[b2].h += oh[i + 2u];
                    hf[b2].cnt++;
                    hf[b3].g += og[i + 3u];
                    hf[b3].h += oh[i + 3u];
                    hf[b3].cnt++;
                }
                for (; i < n_sub; ++i) {
                    uint8_t b = xf[i];
                    hf[b].g += og[i];
                    hf[b].h += oh[i];
                    hf[b].cnt++;
                }
            }
        } else {
            if (unit_hess) {
                size_t i = 0u;
                for (; i + 4u <= n_sub; i += 4u) {
                    uint8_t b0 = xf[sidx[i]];
                    uint8_t b1 = xf[sidx[i + 1u]];
                    uint8_t b2 = xf[sidx[i + 2u]];
                    uint8_t b3 = xf[sidx[i + 3u]];
                    hf[b0].g += og[i];
                    hf[b0].cnt++;
                    hf[b1].g += og[i + 1u];
                    hf[b1].cnt++;
                    hf[b2].g += og[i + 2u];
                    hf[b2].cnt++;
                    hf[b3].g += og[i + 3u];
                    hf[b3].cnt++;
                }
                for (; i < n_sub; ++i) {
                    uint8_t b = xf[sidx[i]];
                    hf[b].g += og[i];
                    hf[b].cnt++;
                }
                size_t nb = bd->n_bins[f];
                for (size_t b = 0u; b < nb; ++b) {
                    hf[b].h = (double)hf[b].cnt;
                }
            } else {
                size_t i = 0u;
                for (; i + 4u <= n_sub; i += 4u) {
                    uint8_t b0 = xf[sidx[i]];
                    uint8_t b1 = xf[sidx[i + 1u]];
                    uint8_t b2 = xf[sidx[i + 2u]];
                    uint8_t b3 = xf[sidx[i + 3u]];
                    hf[b0].g += og[i];
                    hf[b0].h += oh[i];
                    hf[b0].cnt++;
                    hf[b1].g += og[i + 1u];
                    hf[b1].h += oh[i + 1u];
                    hf[b1].cnt++;
                    hf[b2].g += og[i + 2u];
                    hf[b2].h += oh[i + 2u];
                    hf[b2].cnt++;
                    hf[b3].g += og[i + 3u];
                    hf[b3].h += oh[i + 3u];
                    hf[b3].cnt++;
                }
                for (; i < n_sub; ++i) {
                    uint8_t b = xf[sidx[i]];
                    hf[b].g += og[i];
                    hf[b].h += oh[i];
                    hf[b].cnt++;
                }
            }
        }
    }
}

static void build_histogram(const BinnedDataset *bd, const uint32_t *sample_idx,
                            size_t start, size_t end, const double *grad,
                            const double *hess, double *ord_g, double *ord_h,
                            bool is_root, bool unit_hess, HistBin *hist) {
    size_t n_sub = end - start;
    const double *og = grad;
    const double *oh = hess;
    if (!is_root) {
        const uint32_t *sidx = sample_idx + start;
        if (unit_hess) {
            for (size_t i = 0u; i < n_sub; ++i) {
                ord_g[i] = grad[sidx[i]];
            }
        } else {
            for (size_t i = 0u; i < n_sub; ++i) {
                uint32_t r = sidx[i];
                ord_g[i] = grad[r];
                ord_h[i] = hess[r];
            }
        }
        og = ord_g;
        oh = ord_h;
    }
    HistBuildCtx ctx = {bd, sample_idx, start,     n_sub, og,
                        oh, is_root,    unit_hess, hist};
    if (bd->n_cols >= 4u && n_sub * bd->n_cols >= 131072u) {
        crater_pool_parallel_for(crater_global_pool(), bd->n_cols, 2u,
                                 hist_build_worker, &ctx);
    } else {
        hist_build_worker(0u, bd->n_cols, 0u, &ctx);
    }
}

static void scan_feature_split(const BinnedDataset *bd, size_t f,
                               const HistBin *hf, double sum_g, double sum_h,
                               uint32_t total_cnt, double l2_eps,
                               size_t min_leaf, double parent_score,
                               double *best_score, SplitCandidate *cand) {
    size_t nb = bd->n_bins[f];
    if (nb <= 1u || total_cnt < 2u * min_leaf) {
        return;
    }
    uint32_t max_cl = total_cnt - (uint32_t)min_leaf;
    double gl = 0.0, hl = 0.0;
    uint32_t cl = 0u;
    for (size_t b = 0u; b + 1u < nb; ++b) {
        uint32_t bc = hf[b].cnt;
        if (bc == 0u) {
            continue;
        }
        gl += hf[b].g;
        hl += hf[b].h;
        cl += bc;
        if (cl < min_leaf) {
            continue;
        }
        if (cl > max_cl) {
            break;
        }
        double gr = sum_g - gl;
        double hr = sum_h - hl;
        double dl = hl + l2_eps;
        double dr = hr + l2_eps;
        double score = (gl * gl * dr + gr * gr * dl) / (dl * dr);
        if (score > *best_score) {
            *best_score = score;
            cand->gain = 0.5 * (score - parent_score);
            cand->feature = (int32_t)f;
            cand->bin_thresh = (uint8_t)b;
            cand->threshold = bd->thresholds[f * HIST_MAX_BINS + b];
            cand->left_g = gl;
            cand->left_h = hl;
            cand->left_cnt = cl;
            cand->right_g = gr;
            cand->right_h = hr;
            cand->right_cnt = total_cnt - cl;
        }
    }
}

typedef struct FusedChildSplitCtx {
    const BinnedDataset *bd;
    const uint32_t *sidx_small;
    size_t n_small;
    const double *ord_g;
    const double *ord_h;
    bool unit_hess;
    HistBin *h_parent;
    HistBin *h_small;
    double small_g, small_h;
    uint32_t small_cnt;
    double large_g, large_h;
    uint32_t large_cnt;
    double l2_eps;
    size_t min_leaf;
    double min_gain;
    double small_parent_score;
    double large_parent_score;
    SplitCandidate *t_small_cand;
    SplitCandidate *t_large_cand;
    double *t_small_score;
    double *t_large_score;
} FusedChildSplitCtx;

static void fused_child_split_worker(size_t f0, size_t f1, size_t worker_id,
                                     void *ctx_ptr) {
    FusedChildSplitCtx *ctx = (FusedChildSplitCtx *)ctx_ptr;
    const BinnedDataset *bd = ctx->bd;
    size_t n = bd->n_rows;
    size_t ns = ctx->n_small;
    const uint32_t *sidx = ctx->sidx_small;
    const double *og = ctx->ord_g;
    const double *oh = ctx->ord_h;
    bool uh = ctx->unit_hess;

    SplitCandidate *sc_best = &ctx->t_small_cand[worker_id];
    SplitCandidate *lc_best = &ctx->t_large_cand[worker_id];
    double *s_best = &ctx->t_small_score[worker_id];
    double *l_best = &ctx->t_large_score[worker_id];

    for (size_t f = f0; f < f1; ++f) {
        size_t nb = bd->n_bins[f];
        HistBin *hs = ctx->h_small + f * HIST_MAX_BINS;
        HistBin *hl = ctx->h_parent + f * HIST_MAX_BINS; /* overwritten in-place! */
        memset(hs, 0, HIST_MAX_BINS * sizeof(HistBin));
        const uint8_t *xf = bd->X_bin + f * n;

        if (uh) {
            size_t i = 0u;
            for (; i + 4u <= ns; i += 4u) {
                uint8_t b0 = xf[sidx[i]], b1 = xf[sidx[i + 1u]],
                        b2 = xf[sidx[i + 2u]], b3 = xf[sidx[i + 3u]];
                hs[b0].g += og[i];
                hs[b0].cnt++;
                hs[b1].g += og[i + 1u];
                hs[b1].cnt++;
                hs[b2].g += og[i + 2u];
                hs[b2].cnt++;
                hs[b3].g += og[i + 3u];
                hs[b3].cnt++;
            }
            for (; i < ns; ++i) {
                uint8_t b = xf[sidx[i]];
                hs[b].g += og[i];
                hs[b].cnt++;
            }
            for (size_t b = 0u; b < nb; ++b) {
                hs[b].h = (double)hs[b].cnt;
                hl[b].g -= hs[b].g;
                hl[b].h -= hs[b].h;
                hl[b].cnt -= hs[b].cnt;
            }
        } else {
            size_t i = 0u;
            for (; i + 4u <= ns; i += 4u) {
                uint8_t b0 = xf[sidx[i]], b1 = xf[sidx[i + 1u]],
                        b2 = xf[sidx[i + 2u]], b3 = xf[sidx[i + 3u]];
                hs[b0].g += og[i];
                hs[b0].h += oh[i];
                hs[b0].cnt++;
                hs[b1].g += og[i + 1u];
                hs[b1].h += oh[i + 1u];
                hs[b1].cnt++;
                hs[b2].g += og[i + 2u];
                hs[b2].h += oh[i + 2u];
                hs[b2].cnt++;
                hs[b3].g += og[i + 3u];
                hs[b3].h += oh[i + 3u];
                hs[b3].cnt++;
            }
            for (; i < ns; ++i) {
                uint8_t b = xf[sidx[i]];
                hs[b].g += og[i];
                hs[b].h += oh[i];
                hs[b].cnt++;
            }
            for (size_t b = 0u; b < nb; ++b) {
                hl[b].g -= hs[b].g;
                hl[b].h -= hs[b].h;
                hl[b].cnt -= hs[b].cnt;
            }
        }

        /* Both hs and hl are HOT in L1 cache right now! Scan both immediately. */
        scan_feature_split(bd, f, hs, ctx->small_g, ctx->small_h,
                           ctx->small_cnt, ctx->l2_eps, ctx->min_leaf,
                           ctx->small_parent_score, s_best, sc_best);
        scan_feature_split(bd, f, hl, ctx->large_g, ctx->large_h,
                           ctx->large_cnt, ctx->l2_eps, ctx->min_leaf,
                           ctx->large_parent_score, l_best, lc_best);
    }
}

static void find_best_split_from_hist(const BinnedDataset *bd,
                                      const HistBin *hist, double sum_g,
                                      double sum_h, uint32_t total_cnt,
                                      double l2, size_t min_leaf,
                                      double min_gain, SplitCandidate *cand) {
    cand->feature = -1;
    cand->gain = min_gain;
    if (total_cnt < 2u * min_leaf) {
        return;
    }
    double l2_eps = l2 + 1e-16;
    double parent_score = (sum_g * sum_g) / (sum_h + l2_eps);
    double best_score = parent_score + 2.0 * min_gain;
    for (size_t f = 0u; f < bd->n_cols; ++f) {
        scan_feature_split(bd, f, hist + f * HIST_MAX_BINS, sum_g, sum_h,
                           total_cnt, l2_eps, min_leaf, parent_score,
                           &best_score, cand);
    }
}

typedef struct GbdtWorkspace {
    uint32_t *sample_idx;
    uint32_t *part_buf;
    double *ord_g;
    double *ord_h;
    HistBin *hist_pool; /* max_leaves x p x HIST_MAX_BINS */
    size_t max_leaves;
    size_t n_cols;
} GbdtWorkspace;

static CraterStatus gbdt_ws_init(GbdtWorkspace *ws, size_t n_rows, size_t n_cols,
                                 size_t max_leaves) {
    memset(ws, 0, sizeof(*ws));
    ws->max_leaves = max_leaves;
    ws->n_cols = n_cols;
    ws->sample_idx = (uint32_t *)malloc(n_rows * sizeof(uint32_t));
    ws->part_buf = (uint32_t *)malloc(n_rows * sizeof(uint32_t));
    ws->ord_g = (double *)crater_aligned_alloc(CRATER_SIMD_ALIGN,
                                               n_rows * sizeof(double));
    ws->ord_h = (double *)crater_aligned_alloc(CRATER_SIMD_ALIGN,
                                               n_rows * sizeof(double));
    ws->hist_pool = (HistBin *)crater_aligned_alloc(
        CRATER_SIMD_ALIGN, max_leaves * n_cols * HIST_MAX_BINS * sizeof(HistBin));
    if (!ws->sample_idx || !ws->part_buf || !ws->ord_g || !ws->ord_h ||
        !ws->hist_pool) {
        free(ws->sample_idx);
        free(ws->part_buf);
        crater_aligned_free(ws->ord_g);
        crater_aligned_free(ws->ord_h);
        crater_aligned_free(ws->hist_pool);
        return CRATER_ERR_OOM;
    }
    return CRATER_OK;
}

static void gbdt_ws_destroy(GbdtWorkspace *ws) {
    free(ws->sample_idx);
    free(ws->part_buf);
    crater_aligned_free(ws->ord_g);
    crater_aligned_free(ws->ord_h);
    crater_aligned_free(ws->hist_pool);
    memset(ws, 0, sizeof(*ws));
}

static CraterStatus fit_hist_tree(const BinnedDataset *bd, const double *grad,
                                  const double *hess, bool unit_hess,
                                  const CraterHistGBDTParams *params,
                                  GbdtWorkspace *ws, CraterHistTree *out_tree,
                                  double *pred_accum) {
    size_t n = bd->n_rows, p = bd->n_cols;
    size_t max_leaves = params->max_leaf_nodes >= 2u ? params->max_leaf_nodes : 31u;
    size_t max_nodes = 2u * max_leaves;
    CraterHistNode *nodes =
        (CraterHistNode *)calloc(max_nodes, sizeof(CraterHistNode));
    SplitCandidate *cands =
        (SplitCandidate *)calloc(max_leaves, sizeof(SplitCandidate));
    if (!nodes || !cands) {
        free(nodes);
        free(cands);
        return CRATER_ERR_OOM;
    }

    for (size_t i = 0u; i < n; ++i) {
        ws->sample_idx[i] = (uint32_t)i;
    }

    double sum_g = 0.0, sum_h = 0.0;
    for (size_t i = 0u; i < n; ++i) {
        sum_g += grad[i];
        sum_h += hess[i];
    }

    double lr = params->learning_rate;
    double l2 = params->l2_regularization;
    size_t min_leaf = params->min_samples_leaf >= 1u ? params->min_samples_leaf : 1u;
    size_t hist_stride = p * HIST_MAX_BINS;

    /* Root node */
    size_t n_nodes = 1u;
    nodes[0].feature = -1;
    nodes[0].left = -1;
    nodes[0].right = -1;
    nodes[0].value = -lr * sum_g / (sum_h + l2 + 1e-16);

    build_histogram(bd, ws->sample_idx, 0u, n, grad, hess, ws->ord_g, ws->ord_h,
                    true, unit_hess, ws->hist_pool);

    size_t n_cands = 0u;
    size_t next_hist_slot = 1u;
    {
        SplitCandidate root_c;
        memset(&root_c, 0, sizeof(root_c));
        root_c.node_id = 0;
        root_c.sample_start = 0u;
        root_c.sample_end = n;
        root_c.depth = 0u;
        root_c.hist_slot = 0;
        find_best_split_from_hist(bd, ws->hist_pool, sum_g, sum_h, (uint32_t)n,
                                  l2, min_leaf, params->min_gain_to_split,
                                  &root_c);
        if (root_c.feature >= 0) {
            cands[n_cands++] = root_c;
        }
    }

    /* Track leaf sample spans so we can update pred_accum in O(n) at the end */
    size_t *leaf_starts = (size_t *)malloc(max_nodes * sizeof(size_t));
    size_t *leaf_ends = (size_t *)malloc(max_nodes * sizeof(size_t));
    if (!leaf_starts || !leaf_ends) {
        free(leaf_starts);
        free(leaf_ends);
        free(nodes);
        free(cands);
        return CRATER_ERR_OOM;
    }
    leaf_starts[0] = 0u;
    leaf_ends[0] = n;

    size_t n_leaves = 1u;
    while (n_leaves < max_leaves && n_cands > 0u) {
        /* Pick candidate with highest gain (leaf-wise best-first) */
        size_t best_ci = 0u;
        for (size_t c = 1u; c < n_cands; ++c) {
            if (cands[c].gain > cands[best_ci].gain) {
                best_ci = c;
            }
        }
        SplitCandidate sc = cands[best_ci];
        cands[best_ci] = cands[--n_cands];

        /* Partition sample indices in-place for this node */
        const uint8_t *xf = bd->X_bin + (size_t)sc.feature * n;
        size_t nl = 0u, nr = 0u;
        for (size_t i = sc.sample_start; i < sc.sample_end; ++i) {
            uint32_t row = ws->sample_idx[i];
            if (xf[row] <= sc.bin_thresh) {
                ws->sample_idx[sc.sample_start + nl++] = row;
            } else {
                ws->part_buf[nr++] = row;
            }
        }
        memcpy(ws->sample_idx + sc.sample_start + nl, ws->part_buf,
               nr * sizeof(uint32_t));
        if (nl < min_leaf || nr < min_leaf) {
            continue;
        }

        int32_t left_id = (int32_t)(n_nodes++);
        int32_t right_id = (int32_t)(n_nodes++);
        nodes[sc.node_id].feature = sc.feature;
        nodes[sc.node_id].bin_thresh = sc.bin_thresh;
        nodes[sc.node_id].threshold = sc.threshold;
        nodes[sc.node_id].left = left_id;
        nodes[sc.node_id].right = right_id;

        nodes[left_id].feature = -1;
        nodes[left_id].left = -1;
        nodes[left_id].right = -1;
        nodes[left_id].value = -lr * sc.left_g / (sc.left_h + l2 + 1e-16);
        leaf_starts[left_id] = sc.sample_start;
        leaf_ends[left_id] = sc.sample_start + nl;

        nodes[right_id].feature = -1;
        nodes[right_id].left = -1;
        nodes[right_id].right = -1;
        nodes[right_id].value = -lr * sc.right_g / (sc.right_h + l2 + 1e-16);
        leaf_starts[right_id] = sc.sample_start + nl;
        leaf_ends[right_id] = sc.sample_end;

        n_leaves++;
        if (n_leaves >= max_leaves) {
            break;
        }
        if (params->max_depth > 0u && sc.depth + 1u >= params->max_depth) {
            continue;
        }

        /* Fused L1-resident histogram build (smaller child) + in-place subtract (larger) + both split scans! */
        int32_t parent_slot = sc.hist_slot;
        int32_t new_slot = (int32_t)(next_hist_slot++);
        bool left_is_small = (nl <= nr);
        int32_t left_slot = left_is_small ? new_slot : parent_slot;
        int32_t right_slot = left_is_small ? parent_slot : new_slot;

        size_t s_start = left_is_small ? sc.sample_start : (sc.sample_start + nl);
        size_t n_small = left_is_small ? nl : nr;
        const uint32_t *sidx_sm = ws->sample_idx + s_start;
        if (unit_hess) {
            for (size_t i = 0u; i < n_small; ++i) {
                ws->ord_g[i] = grad[sidx_sm[i]];
            }
        } else {
            for (size_t i = 0u; i < n_small; ++i) {
                uint32_t r = sidx_sm[i];
                ws->ord_g[i] = grad[r];
                ws->ord_h[i] = hess[r];
            }
        }

        double l2_eps = l2 + 1e-16;
        double sm_g = left_is_small ? sc.left_g : sc.right_g;
        double sm_h = left_is_small ? sc.left_h : sc.right_h;
        uint32_t sm_cnt = (uint32_t)n_small;
        double lg_g = left_is_small ? sc.right_g : sc.left_g;
        double lg_h = left_is_small ? sc.right_h : sc.left_h;
        uint32_t lg_cnt = (uint32_t)(left_is_small ? nr : nl);

        double sm_ps = (sm_g * sm_g) / (sm_h + l2_eps);
        double lg_ps = (lg_g * lg_g) / (lg_h + l2_eps);

        size_t nt = crater_get_num_threads();
        if (nt > 16u) {
            nt = 16u;
        }
        SplitCandidate t_sc[16], t_lc[16];
        double t_ss[16], t_ls[16];
        for (size_t t = 0u; t < nt; ++t) {
            memset(&t_sc[t], 0, sizeof(SplitCandidate));
            memset(&t_lc[t], 0, sizeof(SplitCandidate));
            t_sc[t].feature = -1;
            t_lc[t].feature = -1;
            t_sc[t].gain = params->min_gain_to_split;
            t_lc[t].gain = params->min_gain_to_split;
            t_ss[t] = sm_ps + 2.0 * params->min_gain_to_split;
            t_ls[t] = lg_ps + 2.0 * params->min_gain_to_split;
        }

        FusedChildSplitCtx fctx = {
            bd,
            sidx_sm,
            n_small,
            ws->ord_g,
            ws->ord_h,
            unit_hess,
            ws->hist_pool + (size_t)parent_slot * hist_stride,
            ws->hist_pool + (size_t)new_slot * hist_stride,
            sm_g,
            sm_h,
            sm_cnt,
            lg_g,
            lg_h,
            lg_cnt,
            l2_eps,
            min_leaf,
            params->min_gain_to_split,
            sm_ps,
            lg_ps,
            t_sc,
            t_lc,
            t_ss,
            t_ls};

        if (nt > 1u && p >= 4u && (n_small + 512u) * p >= 65536u) {
            crater_pool_parallel_for(crater_global_pool(), p, 2u,
                                     fused_child_split_worker, &fctx);
        } else {
            fused_child_split_worker(0u, p, 0u, &fctx);
            nt = 1u;
        }

        SplitCandidate best_sm = t_sc[0], best_lg = t_lc[0];
        double best_sm_s = t_ss[0], best_lg_s = t_ls[0];
        for (size_t t = 1u; t < nt; ++t) {
            if (t_sc[t].feature >= 0 &&
                (t_ss[t] > best_sm_s ||
                 (t_ss[t] == best_sm_s && t_sc[t].feature < best_sm.feature))) {
                best_sm_s = t_ss[t];
                best_sm = t_sc[t];
            }
            if (t_lc[t].feature >= 0 &&
                (t_ls[t] > best_lg_s ||
                 (t_ls[t] == best_lg_s && t_lc[t].feature < best_lg.feature))) {
                best_lg_s = t_ls[t];
                best_lg = t_lc[t];
            }
        }

        SplitCandidate lc_cand = left_is_small ? best_sm : best_lg;
        SplitCandidate rc_cand = left_is_small ? best_lg : best_sm;

        if (lc_cand.feature >= 0) {
            lc_cand.node_id = left_id;
            lc_cand.sample_start = sc.sample_start;
            lc_cand.sample_end = sc.sample_start + nl;
            lc_cand.depth = sc.depth + 1u;
            lc_cand.hist_slot = left_slot;
            cands[n_cands++] = lc_cand;
        }
        if (rc_cand.feature >= 0) {
            rc_cand.node_id = right_id;
            rc_cand.sample_start = sc.sample_start + nl;
            rc_cand.sample_end = sc.sample_end;
            rc_cand.depth = sc.depth + 1u;
            rc_cand.hist_slot = right_slot;
            cands[n_cands++] = rc_cand;
        }
    }

    /* Update raw predictions directly from leaf partitions (O(n), no tree walk!) */
    for (size_t nid = 0u; nid < n_nodes; ++nid) {
        if (nodes[nid].feature < 0) {
            double val = nodes[nid].value;
            for (size_t i = leaf_starts[nid]; i < leaf_ends[nid]; ++i) {
                pred_accum[ws->sample_idx[i]] += val;
            }
        }
    }

    free(leaf_starts);
    free(leaf_ends);
    free(cands);

    out_tree->n_nodes = n_nodes;
    out_tree->nodes = (CraterHistNode *)malloc(n_nodes * sizeof(CraterHistNode));
    if (!out_tree->nodes) {
        free(nodes);
        return CRATER_ERR_OOM;
    }
    memcpy(out_tree->nodes, nodes, n_nodes * sizeof(CraterHistNode));
    free(nodes);
    return CRATER_OK;
}

static inline double eval_hist_tree_row(const CraterHistTree *tree,
                                        const double *row) {
    int32_t cur = 0;
    while (tree->nodes[cur].feature >= 0) {
        double v = row[tree->nodes[cur].feature];
        cur = (v <= tree->nodes[cur].threshold) ? tree->nodes[cur].left
                                                : tree->nodes[cur].right;
    }
    return tree->nodes[cur].value;
}

static void save_hist_tree(const CraterHistTree *t, CraterWriter *w) {
    crater_write_u64(w, (uint64_t)t->n_nodes);
    for (size_t i = 0u; i < t->n_nodes; ++i) {
        crater_write_i32(w, t->nodes[i].feature);
        crater_write_i32(w, t->nodes[i].left);
        crater_write_i32(w, t->nodes[i].right);
        crater_write_u8(w, t->nodes[i].bin_thresh);
        crater_write_u8(w, t->nodes[i].default_left);
        crater_write_f64(w, t->nodes[i].threshold);
        crater_write_f64(w, t->nodes[i].value);
    }
}

static CraterStatus load_hist_tree(CraterHistTree *t, CraterReader *r) {
    t->n_nodes = (size_t)crater_read_u64(r);
    if (r->status != CRATER_OK) {
        return r->status;
    }
    t->nodes =
        (CraterHistNode *)calloc(t->n_nodes > 0u ? t->n_nodes : 1u,
                                 sizeof(CraterHistNode));
    if (!t->nodes) {
        return CRATER_ERR_OOM;
    }
    for (size_t i = 0u; i < t->n_nodes; ++i) {
        t->nodes[i].feature = crater_read_i32(r);
        t->nodes[i].left = crater_read_i32(r);
        t->nodes[i].right = crater_read_i32(r);
        t->nodes[i].bin_thresh = crater_read_u8(r);
        t->nodes[i].default_left = crater_read_u8(r);
        t->nodes[i].threshold = crater_read_f64(r);
        t->nodes[i].value = crater_read_f64(r);
    }
    if (r->status != CRATER_OK) {
        free(t->nodes);
        t->nodes = NULL;
        return r->status;
    }
    return CRATER_OK;
}

/* =========================================================================
 * Histogram GBDT Classifier
 * ========================================================================= */
void crater_hist_gbdt_clf_init(CraterHistGBDTClassifier *m,
                               CraterHistGBDTParams params) {
    memset(m, 0, sizeof(*m));
    m->params = params;
    if (m->params.max_iter == 0u) {
        m->params.max_iter = 100u;
    }
    if (!(m->params.learning_rate > 0.0)) {
        m->params.learning_rate = 0.1;
    }
    if (m->params.max_leaf_nodes < 2u) {
        m->params.max_leaf_nodes = 31u;
    }
    if (m->params.max_bins < 2u || m->params.max_bins > 255u) {
        m->params.max_bins = 255u;
    }
}

void crater_hist_gbdt_clf_destroy(CraterHistGBDTClassifier *m) {
    if (!m) {
        return;
    }
    if (m->trees) {
        for (size_t i = 0u; i < m->n_trees; ++i) {
            free(m->trees[i].nodes);
        }
        free(m->trees);
    }
    crater_aligned_free(m->classes);
    crater_aligned_free(m->init_scores);
    memset(m, 0, sizeof(*m));
}

CraterStatus crater_hist_gbdt_clf_fit(CraterHistGBDTClassifier *m,
                                      const CraterMatrixView *X,
                                      const int64_t *y) {
    if (!m || !X || !X->data || !y || X->n_rows == 0u || X->n_cols == 0u) {
        return CRATER_ERR_INVALID_ARG;
    }
    CraterHistGBDTParams params = m->params;
    crater_hist_gbdt_clf_destroy(m);
    crater_hist_gbdt_clf_init(m, params);

    CraterLabelEncoder le;
    crater_label_encoder_init(&le);
    CraterStatus st = crater_label_encoder_fit(&le, y, X->n_rows);
    if (st != CRATER_OK || le.n_classes < 2u) {
        crater_label_encoder_destroy(&le);
        return st != CRATER_OK ? st : CRATER_ERR_INVALID_ARG;
    }

    size_t n = X->n_rows, p = X->n_cols, K = le.n_classes;
    size_t n_tpi = (K == 2u) ? 1u : K;
    int64_t *y_idx = (int64_t *)malloc(n * sizeof(int64_t));
    if (!y_idx) {
        crater_label_encoder_destroy(&le);
        return CRATER_ERR_OOM;
    }
    crater_label_encoder_transform(&le, y, n, y_idx);

    BinnedDataset bd;
    st = binned_build(&bd, X, m->params.max_bins);
    if (st != CRATER_OK) {
        free(y_idx);
        crater_label_encoder_destroy(&le);
        return st;
    }

    GbdtWorkspace ws;
    st = gbdt_ws_init(&ws, n, p, m->params.max_leaf_nodes);
    if (st != CRATER_OK) {
        binned_destroy(&bd);
        free(y_idx);
        crater_label_encoder_destroy(&le);
        return st;
    }

    m->n_features = p;
    m->n_classes = K;
    m->n_trees_per_iter = n_tpi;
    m->n_trees = m->params.max_iter * n_tpi;
    m->classes = (int64_t *)crater_aligned_alloc(CRATER_SIMD_ALIGN,
                                                 K * sizeof(int64_t));
    m->init_scores = (double *)crater_aligned_calloc(CRATER_SIMD_ALIGN, n_tpi,
                                                     sizeof(double));
    m->trees = (CraterHistTree *)calloc(m->n_trees, sizeof(CraterHistTree));
    double *raw =
        (double *)crater_aligned_alloc(CRATER_SIMD_ALIGN, n * n_tpi * sizeof(double));
    double *grad =
        (double *)crater_aligned_alloc(CRATER_SIMD_ALIGN, n * sizeof(double));
    double *hess =
        (double *)crater_aligned_alloc(CRATER_SIMD_ALIGN, n * sizeof(double));
    if (!m->classes || !m->init_scores || !m->trees || !raw || !grad || !hess) {
        crater_aligned_free(raw);
        crater_aligned_free(grad);
        crater_aligned_free(hess);
        gbdt_ws_destroy(&ws);
        binned_destroy(&bd);
        free(y_idx);
        crater_label_encoder_destroy(&le);
        crater_hist_gbdt_clf_destroy(m);
        return CRATER_ERR_OOM;
    }
    memcpy(m->classes, le.classes, K * sizeof(int64_t));
    crater_label_encoder_destroy(&le);

    if (K == 2u) {
        size_t pos = 0u;
        for (size_t i = 0u; i < n; ++i) {
            if (y_idx[i] == 1) {
                pos++;
            }
        }
        double p1 = (double)pos / (double)n;
        if (p1 < 1e-12) {
            p1 = 1e-12;
        }
        if (p1 > 1.0 - 1e-12) {
            p1 = 1.0 - 1e-12;
        }
        m->init_scores[0] = log(p1 / (1.0 - p1));
        for (size_t i = 0u; i < n; ++i) {
            raw[i] = m->init_scores[0];
        }
        for (size_t iter = 0u; iter < m->params.max_iter; ++iter) {
            for (size_t i = 0u; i < n; ++i) {
                double z = raw[i];
                double prob = (z >= 0.0) ? (1.0 / (1.0 + exp(-z)))
                                         : (exp(z) / (1.0 + exp(z)));
                grad[i] = prob - (y_idx[i] == 1 ? 1.0 : 0.0);
                double hi = prob * (1.0 - prob);
                hess[i] = hi > 1e-12 ? hi : 1e-12;
            }
            st = fit_hist_tree(&bd, grad, hess, false, &m->params, &ws,
                               &m->trees[iter], raw);
            if (st != CRATER_OK) {
                break;
            }
        }
    } else {
        size_t *cnts = (size_t *)calloc(K, sizeof(size_t));
        for (size_t i = 0u; i < n; ++i) {
            cnts[y_idx[i]]++;
        }
        for (size_t c = 0u; c < K; ++c) {
            double pc = (double)cnts[c] / (double)n;
            if (pc < 1e-12) {
                pc = 1e-12;
            }
            m->init_scores[c] = log(pc);
            for (size_t i = 0u; i < n; ++i) {
                raw[c * n + i] = m->init_scores[c];
            }
        }
        free(cnts);

        double *probs = (double *)malloc(K * n * sizeof(double));
        if (!probs) {
            st = CRATER_ERR_OOM;
        }
        for (size_t iter = 0u; iter < m->params.max_iter && st == CRATER_OK;
             ++iter) {
            /* Compute softmax probabilities across K classes for every sample */
            for (size_t i = 0u; i < n; ++i) {
                double mx = -DBL_MAX;
                for (size_t c = 0u; c < K; ++c) {
                    if (raw[c * n + i] > mx) {
                        mx = raw[c * n + i];
                    }
                }
                double s = 0.0;
                for (size_t c = 0u; c < K; ++c) {
                    double e = exp(raw[c * n + i] - mx);
                    probs[c * n + i] = e;
                    s += e;
                }
                double inv = 1.0 / s;
                for (size_t c = 0u; c < K; ++c) {
                    probs[c * n + i] *= inv;
                }
            }
            for (size_t c = 0u; c < K; ++c) {
                for (size_t i = 0u; i < n; ++i) {
                    double pc = probs[c * n + i];
                    grad[i] = pc - ((int64_t)c == y_idx[i] ? 1.0 : 0.0);
                    double hi = pc * (1.0 - pc);
                    hess[i] = hi > 1e-12 ? hi : 1e-12;
                }
                st = fit_hist_tree(&bd, grad, hess, false, &m->params, &ws,
                                   &m->trees[iter * K + c], raw + c * n);
                if (st != CRATER_OK) {
                    break;
                }
            }
        }
        free(probs);
    }

    crater_aligned_free(raw);
    crater_aligned_free(grad);
    crater_aligned_free(hess);
    gbdt_ws_destroy(&ws);
    binned_destroy(&bd);
    free(y_idx);

    if (st == CRATER_OK) {
        m->fitted = true;
    } else {
        crater_hist_gbdt_clf_destroy(m);
    }
    return st;
}

typedef struct GbdtClfPredCtx {
    const CraterHistGBDTClassifier *m;
    const CraterMatrixView *X;
    double *proba_out;
} GbdtClfPredCtx;

static void gbdt_clf_pred_worker(size_t start, size_t end, size_t worker_id,
                                 void *ctx_ptr) {
    (void)worker_id;
    const GbdtClfPredCtx *ctx = (const GbdtClfPredCtx *)ctx_ptr;
    const CraterHistGBDTClassifier *m = ctx->m;
    size_t K = m->n_classes;
    size_t n_rounds = m->n_trees / m->n_trees_per_iter;

    if (K == 2u) {
        for (size_t i = start; i < end; ++i) {
            const double *row = ctx->X->data + i * ctx->X->stride;
            double z = m->init_scores[0];
            for (size_t t = 0u; t < n_rounds; ++t) {
                z += eval_hist_tree_row(&m->trees[t], row);
            }
            double p1 =
                (z >= 0.0) ? (1.0 / (1.0 + exp(-z))) : (exp(z) / (1.0 + exp(z)));
            ctx->proba_out[i * 2u + 0u] = 1.0 - p1;
            ctx->proba_out[i * 2u + 1u] = p1;
        }
    } else {
        double *scores = (double *)malloc(K * sizeof(double));
        if (!scores) {
            return;
        }
        for (size_t i = start; i < end; ++i) {
            const double *row = ctx->X->data + i * ctx->X->stride;
            for (size_t c = 0u; c < K; ++c) {
                scores[c] = m->init_scores[c];
            }
            for (size_t r = 0u; r < n_rounds; ++r) {
                for (size_t c = 0u; c < K; ++c) {
                    scores[c] += eval_hist_tree_row(&m->trees[r * K + c], row);
                }
            }
            double mx = scores[0];
            for (size_t c = 1u; c < K; ++c) {
                if (scores[c] > mx) {
                    mx = scores[c];
                }
            }
            double s = 0.0;
            for (size_t c = 0u; c < K; ++c) {
                scores[c] = exp(scores[c] - mx);
                s += scores[c];
            }
            double inv = 1.0 / s;
            for (size_t c = 0u; c < K; ++c) {
                ctx->proba_out[i * K + c] = scores[c] * inv;
            }
        }
        free(scores);
    }
}

CraterStatus crater_hist_gbdt_clf_predict_proba(
    const CraterHistGBDTClassifier *m, const CraterMatrixView *X,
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
    GbdtClfPredCtx ctx = {m, X, proba_out};
    if (X->n_rows >= 256u) {
        crater_pool_parallel_for(crater_global_pool(), X->n_rows, 64u,
                                 gbdt_clf_pred_worker, &ctx);
    } else {
        gbdt_clf_pred_worker(0u, X->n_rows, 0u, &ctx);
    }
    return CRATER_OK;
}

CraterStatus crater_hist_gbdt_clf_predict(const CraterHistGBDTClassifier *m,
                                          const CraterMatrixView *X,
                                          int64_t *y_out) {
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
    CraterStatus st = crater_hist_gbdt_clf_predict_proba(m, X, proba);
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

CraterStatus crater_hist_gbdt_clf_save(const CraterHistGBDTClassifier *m,
                                       CraterWriter *w) {
    if (!m || !w || !m->fitted) {
        return CRATER_ERR_INVALID_ARG;
    }
    crater_writer_begin_model(w, CRATER_MODEL_HIST_GBDT_CLF);
    crater_write_u64(w, (uint64_t)m->n_features);
    crater_write_u64(w, (uint64_t)m->n_trees_per_iter);
    crater_write_i64_array(w, m->classes, m->n_classes);
    crater_write_f64_array(w, m->init_scores, m->n_trees_per_iter);
    crater_write_u64(w, (uint64_t)m->n_trees);
    for (size_t t = 0u; t < m->n_trees; ++t) {
        save_hist_tree(&m->trees[t], w);
    }
    return crater_writer_finish_model(w);
}

CraterStatus crater_hist_gbdt_clf_load(CraterHistGBDTClassifier *m,
                                       CraterReader *r) {
    if (!m || !r) {
        return CRATER_ERR_INVALID_ARG;
    }
    CraterStatus st =
        crater_reader_verify_model(r, CRATER_MODEL_HIST_GBDT_CLF, NULL);
    if (st != CRATER_OK) {
        return st;
    }
    crater_hist_gbdt_clf_destroy(m);
    m->params = crater_hist_gbdt_default_params();
    m->n_features = (size_t)crater_read_u64(r);
    m->n_trees_per_iter = (size_t)crater_read_u64(r);
    size_t n_init = 0u;
    st = crater_read_i64_array_alloc(r, &m->classes, &m->n_classes);
    if (st == CRATER_OK) {
        st = crater_read_f64_array_alloc(r, &m->init_scores, &n_init);
    }
    if (st != CRATER_OK || n_init != m->n_trees_per_iter) {
        crater_hist_gbdt_clf_destroy(m);
        return st != CRATER_OK ? st : CRATER_ERR_FORMAT;
    }
    m->n_trees = (size_t)crater_read_u64(r);
    m->trees = (CraterHistTree *)calloc(m->n_trees, sizeof(CraterHistTree));
    if (!m->trees) {
        crater_hist_gbdt_clf_destroy(m);
        return CRATER_ERR_OOM;
    }
    for (size_t t = 0u; t < m->n_trees; ++t) {
        st = load_hist_tree(&m->trees[t], r);
        if (st != CRATER_OK) {
            crater_hist_gbdt_clf_destroy(m);
            return st;
        }
    }
    m->fitted = true;
    return CRATER_OK;
}

/* =========================================================================
 * Histogram GBDT Regressor (MSE & Huber)
 * ========================================================================= */
void crater_hist_gbdt_reg_init(CraterHistGBDTRegressor *m,
                               CraterHistGBDTParams params) {
    memset(m, 0, sizeof(*m));
    m->params = params;
    if (m->params.max_iter == 0u) {
        m->params.max_iter = 100u;
    }
    if (!(m->params.learning_rate > 0.0)) {
        m->params.learning_rate = 0.1;
    }
    if (m->params.max_leaf_nodes < 2u) {
        m->params.max_leaf_nodes = 31u;
    }
    if (m->params.max_bins < 2u || m->params.max_bins > 255u) {
        m->params.max_bins = 255u;
    }
    if (!(m->params.huber_delta > 0.0)) {
        m->params.huber_delta = 1.0;
    }
}

void crater_hist_gbdt_reg_destroy(CraterHistGBDTRegressor *m) {
    if (!m) {
        return;
    }
    if (m->trees) {
        for (size_t i = 0u; i < m->n_trees; ++i) {
            free(m->trees[i].nodes);
        }
        free(m->trees);
    }
    memset(m, 0, sizeof(*m));
}

CraterStatus crater_hist_gbdt_reg_fit(CraterHistGBDTRegressor *m,
                                      const CraterMatrixView *X,
                                      const double *y) {
    if (!m || !X || !X->data || !y || X->n_rows == 0u || X->n_cols == 0u) {
        return CRATER_ERR_INVALID_ARG;
    }
    CraterHistGBDTParams params = m->params;
    crater_hist_gbdt_reg_destroy(m);
    crater_hist_gbdt_reg_init(m, params);

    size_t n = X->n_rows, p = X->n_cols;
    BinnedDataset bd;
    CraterStatus st = binned_build(&bd, X, m->params.max_bins);
    if (st != CRATER_OK) {
        return st;
    }
    GbdtWorkspace ws;
    st = gbdt_ws_init(&ws, n, p, m->params.max_leaf_nodes);
    if (st != CRATER_OK) {
        binned_destroy(&bd);
        return st;
    }

    m->n_features = p;
    m->n_trees = m->params.max_iter;
    m->trees = (CraterHistTree *)calloc(m->n_trees, sizeof(CraterHistTree));
    double *pred =
        (double *)crater_aligned_alloc(CRATER_SIMD_ALIGN, n * sizeof(double));
    double *grad =
        (double *)crater_aligned_alloc(CRATER_SIMD_ALIGN, n * sizeof(double));
    double *hess =
        (double *)crater_aligned_alloc(CRATER_SIMD_ALIGN, n * sizeof(double));
    if (!m->trees || !pred || !grad || !hess) {
        crater_aligned_free(pred);
        crater_aligned_free(grad);
        crater_aligned_free(hess);
        gbdt_ws_destroy(&ws);
        binned_destroy(&bd);
        crater_hist_gbdt_reg_destroy(m);
        return CRATER_ERR_OOM;
    }

    double mean_y = 0.0;
    for (size_t i = 0u; i < n; ++i) {
        mean_y += y[i];
    }
    mean_y /= (double)n;
    m->init_score = mean_y;
    for (size_t i = 0u; i < n; ++i) {
        pred[i] = mean_y;
        hess[i] = 1.0;
    }

    double delta = m->params.huber_delta;
    for (size_t iter = 0u; iter < m->params.max_iter; ++iter) {
        if (m->params.reg_loss == CRATER_GBDT_LOSS_MSE) {
            for (size_t i = 0u; i < n; ++i) {
                grad[i] = pred[i] - y[i];
            }
        } else {
            for (size_t i = 0u; i < n; ++i) {
                double diff = pred[i] - y[i];
                if (fabs(diff) <= delta) {
                    grad[i] = diff;
                    hess[i] = 1.0;
                } else {
                    grad[i] = diff > 0.0 ? delta : -delta;
                    hess[i] = 1e-6;
                }
            }
        }
        st = fit_hist_tree(&bd, grad, hess,
                           m->params.reg_loss == CRATER_GBDT_LOSS_MSE,
                           &m->params, &ws, &m->trees[iter], pred);
        if (st != CRATER_OK) {
            break;
        }
    }

    crater_aligned_free(pred);
    crater_aligned_free(grad);
    crater_aligned_free(hess);
    gbdt_ws_destroy(&ws);
    binned_destroy(&bd);
    if (st == CRATER_OK) {
        m->fitted = true;
    } else {
        crater_hist_gbdt_reg_destroy(m);
    }
    return st;
}

typedef struct GbdtRegPredCtx {
    const CraterHistGBDTRegressor *m;
    const CraterMatrixView *X;
    double *y_out;
} GbdtRegPredCtx;

static void gbdt_reg_pred_worker(size_t start, size_t end, size_t worker_id,
                                 void *ctx_ptr) {
    (void)worker_id;
    const GbdtRegPredCtx *ctx = (const GbdtRegPredCtx *)ctx_ptr;
    const CraterHistGBDTRegressor *m = ctx->m;
    for (size_t i = start; i < end; ++i) {
        const double *row = ctx->X->data + i * ctx->X->stride;
        double s = m->init_score;
        for (size_t t = 0u; t < m->n_trees; ++t) {
            s += eval_hist_tree_row(&m->trees[t], row);
        }
        ctx->y_out[i] = s;
    }
}

CraterStatus crater_hist_gbdt_reg_predict(const CraterHistGBDTRegressor *m,
                                          const CraterMatrixView *X,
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
    GbdtRegPredCtx ctx = {m, X, y_out};
    if (X->n_rows >= 256u) {
        crater_pool_parallel_for(crater_global_pool(), X->n_rows, 64u,
                                 gbdt_reg_pred_worker, &ctx);
    } else {
        gbdt_reg_pred_worker(0u, X->n_rows, 0u, &ctx);
    }
    return CRATER_OK;
}

CraterStatus crater_hist_gbdt_reg_save(const CraterHistGBDTRegressor *m,
                                       CraterWriter *w) {
    if (!m || !w || !m->fitted) {
        return CRATER_ERR_INVALID_ARG;
    }
    crater_writer_begin_model(w, CRATER_MODEL_HIST_GBDT_REG);
    crater_write_u64(w, (uint64_t)m->n_features);
    crater_write_f64(w, m->init_score);
    crater_write_u64(w, (uint64_t)m->n_trees);
    for (size_t t = 0u; t < m->n_trees; ++t) {
        save_hist_tree(&m->trees[t], w);
    }
    return crater_writer_finish_model(w);
}

CraterStatus crater_hist_gbdt_reg_load(CraterHistGBDTRegressor *m,
                                       CraterReader *r) {
    if (!m || !r) {
        return CRATER_ERR_INVALID_ARG;
    }
    CraterStatus st =
        crater_reader_verify_model(r, CRATER_MODEL_HIST_GBDT_REG, NULL);
    if (st != CRATER_OK) {
        return st;
    }
    crater_hist_gbdt_reg_destroy(m);
    m->params = crater_hist_gbdt_default_params();
    m->n_features = (size_t)crater_read_u64(r);
    m->init_score = crater_read_f64(r);
    m->n_trees = (size_t)crater_read_u64(r);
    m->trees = (CraterHistTree *)calloc(m->n_trees, sizeof(CraterHistTree));
    if (!m->trees) {
        crater_hist_gbdt_reg_destroy(m);
        return CRATER_ERR_OOM;
    }
    for (size_t t = 0u; t < m->n_trees; ++t) {
        st = load_hist_tree(&m->trees[t], r);
        if (st != CRATER_OK) {
            crater_hist_gbdt_reg_destroy(m);
            return st;
        }
    }
    m->fitted = true;
    return CRATER_OK;
}
