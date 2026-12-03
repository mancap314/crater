#include "crater/gbdt.h"
#include "crater/preprocess.h"
#include "crater/thread_pool.h"

#include <float.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>

#define HIST_MAX_BINS 256u
#define HIST_MISSING_BIN 255u

CraterHistGBDTParams crater_hist_gbdt_default_params(void) {
    CraterHistGBDTParams p;
    memset(&p, 0, sizeof(p));
    p.max_iter = 100u;
    p.learning_rate = 0.1;
    p.max_leaf_nodes = 31u;
    p.max_depth = 0u;
    p.min_samples_leaf = 20u;
    p.l2_regularization = 0.0;
    p.l1_regularization = 0.0;
    p.max_bins = 255u;
    p.min_gain_to_split = 0.0;
    p.subsample = 1.0;
    p.colsample_bytree = 1.0;
    p.reg_loss = CRATER_GBDT_LOSS_MSE;
    p.huber_delta = 1.0;
    p.quantile_alpha = 0.5;
    p.validation_fraction = 0.0;
    p.n_iter_no_change = 0u;
    p.early_stopping_tol = 1e-7;
    p.is_categorical = NULL;
    p.seed = 42u;
    return p;
}

static void sanitize_gbdt_params(CraterHistGBDTParams *p) {
    if (p->max_iter == 0u) {
        p->max_iter = 100u;
    }
    if (!(p->learning_rate > 0.0)) {
        p->learning_rate = 0.1;
    }
    if (p->max_leaf_nodes < 2u) {
        p->max_leaf_nodes = 31u;
    }
    if (p->max_bins < 2u || p->max_bins > 255u) {
        p->max_bins = 255u;
    }
    if (p->l2_regularization < 0.0) {
        p->l2_regularization = 0.0;
    }
    if (p->l1_regularization < 0.0) {
        p->l1_regularization = 0.0;
    }
    if (!(p->subsample > 0.0 && p->subsample <= 1.0)) {
        p->subsample = 1.0;
    }
    if (!(p->colsample_bytree > 0.0 && p->colsample_bytree <= 1.0)) {
        p->colsample_bytree = 1.0;
    }
    if (!(p->huber_delta > 0.0)) {
        p->huber_delta = 1.0;
    }
    if (!(p->quantile_alpha > 0.0 && p->quantile_alpha < 1.0)) {
        p->quantile_alpha = 0.5;
    }
    if (p->early_stopping_tol < 0.0) {
        p->early_stopping_tol = 0.0;
    }
}

static inline double gbdt_soft_thresh(double g, double l1) {
    if (l1 <= 0.0) {
        return g;
    }
    if (g > l1) {
        return g - l1;
    }
    if (g < -l1) {
        return g + l1;
    }
    return 0.0;
}

static inline double gbdt_node_score(double g, double h, double l1,
                                     double l2_eps) {
    double sg = gbdt_soft_thresh(g, l1);
    return (sg * sg) / (h + l2_eps);
}

static inline double gbdt_leaf_value(double g, double h, double l1,
                                     double l2_eps, double lr) {
    double sg = gbdt_soft_thresh(g, l1);
    return -lr * sg / (h + l2_eps);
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

static double empirical_quantile(double *buf, size_t n, double q) {
    if (n == 0u) {
        return 0.0;
    }
    if (n == 1u) {
        return buf[0];
    }
    sort_f64_fast(buf, n);
    double pos = q * (double)(n - 1u);
    size_t lo = (size_t)floor(pos);
    size_t hi = (size_t)ceil(pos);
    if (hi >= n) {
        hi = n - 1u;
    }
    double frac = pos - (double)lo;
    return buf[lo] * (1.0 - frac) + buf[hi] * frac;
}

static inline bool cat_bitset_test(const uint64_t bs[4], uint8_t bin) {
    return ((bs[bin >> 6u] >> (bin & 63u)) & 1ull) != 0ull;
}

static inline void cat_bitset_set(uint64_t bs[4], uint8_t bin) {
    bs[bin >> 6u] |= (1ull << (bin & 63u));
}

/* =========================================================================
 * Quantile & Categorical Binner (Dense Row-Major & Zero-Copy Columnar)
 *   - Valid numeric bins: 0 .. n_bins[f]-1 (<= 254, max_bins <= 255)
 *   - Missing / NaN bin: HIST_MISSING_BIN (255)
 * ========================================================================= */
typedef struct BinnedDataset {
    size_t n_rows;
    size_t n_cols;
    uint8_t *X_bin;      /* p x n_rows column-major */
    uint16_t *n_bins;    /* number of valid bins per feature (<= 255) */
    uint8_t *is_cat;     /* 1 if categorical feature, 0 if numeric */
    double *thresholds;  /* p x HIST_MAX_BINS split thresholds */
} BinnedDataset;

static void binned_destroy(BinnedDataset *bd) {
    if (!bd) {
        return;
    }
    crater_aligned_free(bd->X_bin);
    free(bd->n_bins);
    free(bd->is_cat);
    free(bd->thresholds);
    memset(bd, 0, sizeof(*bd));
}

typedef struct BinWorkerCtx {
    const CraterMatrixView *X_dense;
    const CraterColumnarView *X_col;
    BinnedDataset *bd;
    size_t max_bins;
} BinWorkerCtx;

static void bin_feature_worker(size_t start, size_t end, size_t worker_id,
                               void *ctx_ptr) {
    (void)worker_id;
    BinWorkerCtx *ctx = (BinWorkerCtx *)ctx_ptr;
    const CraterMatrixView *Xd = ctx->X_dense;
    const CraterColumnarView *Xc = ctx->X_col;
    BinnedDataset *bd = ctx->bd;
    size_t n = bd->n_rows;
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
        double *thr = bd->thresholds + f * HIST_MAX_BINS;
        uint8_t *xbin_f = bd->X_bin + f * n;
        const double *cptr = Xc ? Xc->cols[f] : NULL;
        const uint64_t *vbm = (Xc && Xc->validities) ? Xc->validities[f] : NULL;

        if (bd->is_cat[f]) {
            /* Native categorical feature: integer codes in [0, 254], NaN/invalid -> 255 */
            size_t max_code = 0u;
            bool any_valid = false;
            for (size_t i = 0u; i < n; ++i) {
                bool valid = !vbm || crater_bitmap_is_valid(vbm, i);
                double v = valid ? (Xc ? cptr[i] : Xd->data[i * Xd->stride + f])
                                 : (double)NAN;
                if (isnan(v)) {
                    xbin_f[i] = HIST_MISSING_BIN;
                } else {
                    long long code = llround(v);
                    if (code < 0 || code >= (long long)HIST_MISSING_BIN) {
                        xbin_f[i] = HIST_MISSING_BIN;
                    } else {
                        xbin_f[i] = (uint8_t)code;
                        if (!any_valid || (size_t)code > max_code) {
                            max_code = (size_t)code;
                        }
                        any_valid = true;
                    }
                }
            }
            bd->n_bins[f] = any_valid ? (uint16_t)(max_code + 1u) : 1u;
            continue;
        }

        size_t valid_n = 0u;
        for (size_t i = 0u; i < n; ++i) {
            bool valid = !vbm || crater_bitmap_is_valid(vbm, i);
            double v = valid ? (Xc ? cptr[i] : Xd->data[i * Xd->stride + f])
                             : (double)NAN;
            if (!isnan(v)) {
                col_vals[valid_n++] = v;
            }
        }
        if (valid_n == 0u) {
            bd->n_bins[f] = 1u;
            thr[0] = 0.0;
            memset(xbin_f, HIST_MISSING_BIN, n);
            continue;
        }
        sort_f64_fast(col_vals, valid_n);

        size_t n_thr = 0u;
        size_t max_thr = max_bins - 1u;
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

        for (size_t i = 0u; i < n; ++i) {
            bool valid = !vbm || crater_bitmap_is_valid(vbm, i);
            double v = valid ? (Xc ? cptr[i] : Xd->data[i * Xd->stride + f])
                             : (double)NAN;
            if (isnan(v)) {
                xbin_f[i] = HIST_MISSING_BIN;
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

static CraterStatus binned_build_common(BinnedDataset *bd,
                                        const CraterMatrixView *Xd,
                                        const CraterColumnarView *Xc,
                                        size_t max_bins,
                                        const uint8_t *is_cat) {
    memset(bd, 0, sizeof(*bd));
    size_t n_rows = Xd ? Xd->n_rows : Xc->n_rows;
    size_t n_cols = Xd ? Xd->n_cols : Xc->n_cols;
    bd->n_rows = n_rows;
    bd->n_cols = n_cols;
    bd->X_bin =
        (uint8_t *)crater_aligned_alloc(CRATER_SIMD_ALIGN, n_rows * n_cols);
    bd->n_bins = (uint16_t *)calloc(n_cols, sizeof(uint16_t));
    bd->is_cat = (uint8_t *)calloc(n_cols, sizeof(uint8_t));
    bd->thresholds = (double *)calloc(n_cols * HIST_MAX_BINS, sizeof(double));
    if (!bd->X_bin || !bd->n_bins || !bd->is_cat || !bd->thresholds) {
        binned_destroy(bd);
        return crater_set_last_error(CRATER_ERR_OOM,
                                     "hist_gbdt: OOM allocating binned dataset");
    }
    if (is_cat) {
        for (size_t f = 0u; f < n_cols; ++f) {
            bd->is_cat[f] = is_cat[f] ? 1u : 0u;
        }
    }
    BinWorkerCtx ctx = {Xd, Xc, bd, max_bins};
    if (n_cols >= 4u && n_rows >= 256u) {
        crater_pool_parallel_for(crater_global_pool(), n_cols, 1u,
                                 bin_feature_worker, &ctx);
    } else {
        bin_feature_worker(0u, n_cols, 0u, &ctx);
    }
    return CRATER_OK;
}

/* =========================================================================
 * Histogram Tree Grower (Leaf-wise Best-First + Missing Routing + Fisher Cat)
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
    uint8_t default_left;
    uint8_t is_categorical;
    double threshold;
    uint64_t cat_bitset[4];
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
    const uint8_t *feat_mask;
    const uint32_t *sample_idx;
    size_t start;
    size_t n_sub;
    const double *ord_g;
    const double *ord_h;
    bool is_root_identity;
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
    bool is_root = ctx->is_root_identity;
    bool unit_hess = ctx->unit_hess;

    for (size_t f = f_start; f < f_end; ++f) {
        if (ctx->feat_mask && !ctx->feat_mask[f]) {
            continue;
        }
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
                hf[HIST_MISSING_BIN].h = (double)hf[HIST_MISSING_BIN].cnt;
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
                hf[HIST_MISSING_BIN].h = (double)hf[HIST_MISSING_BIN].cnt;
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

static void build_histogram(const BinnedDataset *bd, const uint8_t *feat_mask,
                            const uint32_t *sample_idx, size_t start,
                            size_t end, const double *grad, const double *hess,
                            double *ord_g, double *ord_h, bool is_root_identity,
                            bool unit_hess, HistBin *hist) {
    size_t n_sub = end - start;
    const double *og = grad;
    const double *oh = hess;
    if (!is_root_identity) {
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
    HistBuildCtx ctx = {bd,  feat_mask,        sample_idx, start, n_sub,
                        og,  oh,               is_root_identity,
                        unit_hess, hist};
    if (bd->n_cols >= 4u && n_sub * bd->n_cols >= 131072u) {
        crater_pool_parallel_for(crater_global_pool(), bd->n_cols, 2u,
                                 hist_build_worker, &ctx);
    } else {
        hist_build_worker(0u, bd->n_cols, 0u, &ctx);
    }
}

typedef struct CatBinSortItem {
    uint8_t bin;
    double key;
} CatBinSortItem;

static void sort_cat_items(CatBinSortItem *arr, size_t n) {
    for (size_t i = 1u; i < n; ++i) {
        CatBinSortItem key = arr[i];
        size_t j = i;
        while (j > 0u && arr[j - 1u].key > key.key) {
            arr[j] = arr[j - 1u];
            j--;
        }
        arr[j] = key;
    }
}

static void eval_split_candidate(size_t f, uint8_t bin_thresh,
                                 uint8_t default_left, uint8_t is_cat,
                                 double threshold, const uint64_t *cat_bs,
                                 double gl, double hl, uint32_t cl,
                                 double sum_g, double sum_h, uint32_t total_cnt,
                                 double l1, double l2_eps, size_t min_leaf,
                                 double parent_score, double *best_score,
                                 SplitCandidate *cand) {
    if (cl < min_leaf || total_cnt - cl < min_leaf) {
        return;
    }
    double gr = sum_g - gl;
    double hr = sum_h - hl;
    double score =
        gbdt_node_score(gl, hl, l1, l2_eps) + gbdt_node_score(gr, hr, l1, l2_eps);
    if (score > *best_score) {
        *best_score = score;
        cand->gain = 0.5 * (score - parent_score);
        cand->feature = (int32_t)f;
        cand->bin_thresh = bin_thresh;
        cand->default_left = default_left;
        cand->is_categorical = is_cat;
        cand->threshold = threshold;
        if (cat_bs) {
            memcpy(cand->cat_bitset, cat_bs, sizeof(cand->cat_bitset));
        } else {
            memset(cand->cat_bitset, 0, sizeof(cand->cat_bitset));
        }
        cand->left_g = gl;
        cand->left_h = hl;
        cand->left_cnt = cl;
        cand->right_g = gr;
        cand->right_h = hr;
        cand->right_cnt = total_cnt - cl;
    }
}

static void scan_feature_split(const BinnedDataset *bd, size_t f,
                               const HistBin *hf, double sum_g, double sum_h,
                               uint32_t total_cnt, double l1, double l2_eps,
                               size_t min_leaf, double parent_score,
                               double *best_score, SplitCandidate *cand) {
    size_t nb = bd->n_bins[f];
    uint32_t miss_cnt = hf[HIST_MISSING_BIN].cnt;
    double miss_g = hf[HIST_MISSING_BIN].g;
    double miss_h = hf[HIST_MISSING_BIN].h;

    if (total_cnt < 2u * min_leaf) {
        return;
    }

    if (bd->is_cat[f]) {
        /* Fisher optimal ordering: sort non-empty categories by g / (h + l2) */
        CatBinSortItem items[255];
        size_t n_act = 0u;
        for (size_t b = 0u; b < nb && b < HIST_MISSING_BIN; ++b) {
            if (hf[b].cnt > 0u) {
                items[n_act].bin = (uint8_t)b;
                items[n_act].key = hf[b].g / (hf[b].h + l2_eps);
                n_act++;
            }
        }
        if (n_act == 0u) {
            return;
        }
        if (n_act == 1u) {
            if (miss_cnt > 0u) {
                uint64_t bs[4] = {0, 0, 0, 0};
                cat_bitset_set(bs, items[0].bin);
                eval_split_candidate(f, 0u, 0u, 1u, 0.0, bs, hf[items[0].bin].g,
                                     hf[items[0].bin].h, hf[items[0].bin].cnt,
                                     sum_g, sum_h, total_cnt, l1, l2_eps,
                                     min_leaf, parent_score, best_score, cand);
            }
            return;
        }
        sort_cat_items(items, n_act);
        uint64_t bs[4] = {0, 0, 0, 0};
        double gl = 0.0, hl = 0.0;
        uint32_t cl = 0u;
        for (size_t k = 0u; k + 1u < n_act; ++k) {
            uint8_t b = items[k].bin;
            cat_bitset_set(bs, b);
            gl += hf[b].g;
            hl += hf[b].h;
            cl += hf[b].cnt;
            if (miss_cnt == 0u) {
                uint8_t def_l = (cl >= total_cnt - cl) ? 1u : 0u;
                eval_split_candidate(f, 0u, def_l, 1u, 0.0, bs, gl, hl, cl,
                                     sum_g, sum_h, total_cnt, l1, l2_eps,
                                     min_leaf, parent_score, best_score, cand);
            } else {
                /* Missing goes right */
                eval_split_candidate(f, 0u, 0u, 1u, 0.0, bs, gl, hl, cl, sum_g,
                                     sum_h, total_cnt, l1, l2_eps, min_leaf,
                                     parent_score, best_score, cand);
                /* Missing goes left */
                eval_split_candidate(f, 0u, 1u, 1u, 0.0, bs, gl + miss_g,
                                     hl + miss_h, cl + miss_cnt, sum_g, sum_h,
                                     total_cnt, l1, l2_eps, min_leaf,
                                     parent_score, best_score, cand);
            }
        }
        /* Also test all valid left vs missing right when missing present */
        if (miss_cnt > 0u) {
            uint8_t last_b = items[n_act - 1u].bin;
            cat_bitset_set(bs, last_b);
            gl += hf[last_b].g;
            hl += hf[last_b].h;
            cl += hf[last_b].cnt;
            eval_split_candidate(f, 0u, 0u, 1u, 0.0, bs, gl, hl, cl, sum_g,
                                 sum_h, total_cnt, l1, l2_eps, min_leaf,
                                 parent_score, best_score, cand);
        }
        return;
    }

    /* Numeric feature */
    if (nb <= 1u) {
        /* Only possible split is valid (bin 0) vs missing (bin 255) */
        if (miss_cnt > 0u && hf[0].cnt > 0u) {
            eval_split_candidate(f, 0u, 0u, 0u, DBL_MAX, NULL, hf[0].g, hf[0].h,
                                 hf[0].cnt, sum_g, sum_h, total_cnt, l1, l2_eps,
                                 min_leaf, parent_score, best_score, cand);
        }
        return;
    }

    if (miss_cnt == 0u && l1 <= 0.0) {
        /* Fast zero-NaN L2-only scan path */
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
                cand->default_left = (cl >= total_cnt - cl) ? 1u : 0u;
                cand->is_categorical = 0u;
                cand->threshold = bd->thresholds[f * HIST_MAX_BINS + b];
                cand->left_g = gl;
                cand->left_h = hl;
                cand->left_cnt = cl;
                cand->right_g = gr;
                cand->right_h = hr;
                cand->right_cnt = total_cnt - cl;
            }
        }
        return;
    }

    /* General numeric scan (with NaN optimal left/right routing and/or L1) */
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
        double thr = bd->thresholds[f * HIST_MAX_BINS + b];
        if (miss_cnt == 0u) {
            uint8_t def_l = (cl >= total_cnt - cl) ? 1u : 0u;
            eval_split_candidate(f, (uint8_t)b, def_l, 0u, thr, NULL, gl, hl,
                                 cl, sum_g, sum_h, total_cnt, l1, l2_eps,
                                 min_leaf, parent_score, best_score, cand);
        } else {
            /* Missing goes right */
            eval_split_candidate(f, (uint8_t)b, 0u, 0u, thr, NULL, gl, hl, cl,
                                 sum_g, sum_h, total_cnt, l1, l2_eps, min_leaf,
                                 parent_score, best_score, cand);
            /* Missing goes left */
            eval_split_candidate(f, (uint8_t)b, 1u, 0u, thr, NULL, gl + miss_g,
                                 hl + miss_h, cl + miss_cnt, sum_g, sum_h,
                                 total_cnt, l1, l2_eps, min_leaf, parent_score,
                                 best_score, cand);
        }
    }
    /* Also allow splitting all valid values (left) vs NaN (right) */
    if (miss_cnt > 0u) {
        gl += hf[nb - 1u].g;
        hl += hf[nb - 1u].h;
        cl += hf[nb - 1u].cnt;
        eval_split_candidate(f, (uint8_t)(nb - 1u), 0u, 0u, DBL_MAX, NULL, gl,
                             hl, cl, sum_g, sum_h, total_cnt, l1, l2_eps,
                             min_leaf, parent_score, best_score, cand);
    }
}

typedef struct FusedChildSplitCtx {
    const BinnedDataset *bd;
    const uint8_t *feat_mask;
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
    double l1;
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
        if (ctx->feat_mask && !ctx->feat_mask[f]) {
            continue;
        }
        size_t nb = bd->n_bins[f];
        HistBin *hs = ctx->h_small + f * HIST_MAX_BINS;
        HistBin *hl = ctx->h_parent + f * HIST_MAX_BINS;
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
            hs[HIST_MISSING_BIN].h = (double)hs[HIST_MISSING_BIN].cnt;
            hl[HIST_MISSING_BIN].g -= hs[HIST_MISSING_BIN].g;
            hl[HIST_MISSING_BIN].h -= hs[HIST_MISSING_BIN].h;
            hl[HIST_MISSING_BIN].cnt -= hs[HIST_MISSING_BIN].cnt;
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
            hl[HIST_MISSING_BIN].g -= hs[HIST_MISSING_BIN].g;
            hl[HIST_MISSING_BIN].h -= hs[HIST_MISSING_BIN].h;
            hl[HIST_MISSING_BIN].cnt -= hs[HIST_MISSING_BIN].cnt;
        }

        scan_feature_split(bd, f, hs, ctx->small_g, ctx->small_h,
                           ctx->small_cnt, ctx->l1, ctx->l2_eps, ctx->min_leaf,
                           ctx->small_parent_score, s_best, sc_best);
        scan_feature_split(bd, f, hl, ctx->large_g, ctx->large_h,
                           ctx->large_cnt, ctx->l1, ctx->l2_eps, ctx->min_leaf,
                           ctx->large_parent_score, l_best, lc_best);
    }
}

static void find_best_split_from_hist(const BinnedDataset *bd,
                                      const uint8_t *feat_mask,
                                      const HistBin *hist, double sum_g,
                                      double sum_h, uint32_t total_cnt,
                                      double l1, double l2, size_t min_leaf,
                                      double min_gain, SplitCandidate *cand) {
    cand->feature = -1;
    cand->gain = min_gain;
    if (total_cnt < 2u * min_leaf) {
        return;
    }
    double l2_eps = l2 + 1e-16;
    double parent_score = gbdt_node_score(sum_g, sum_h, l1, l2_eps);
    double best_score = parent_score + 2.0 * min_gain;
    for (size_t f = 0u; f < bd->n_cols; ++f) {
        if (feat_mask && !feat_mask[f]) {
            continue;
        }
        scan_feature_split(bd, f, hist + f * HIST_MAX_BINS, sum_g, sum_h,
                           total_cnt, l1, l2_eps, min_leaf, parent_score,
                           &best_score, cand);
    }
}

typedef struct GbdtWorkspace {
    uint32_t *sample_idx;
    uint32_t *part_buf;
    double *ord_g;
    double *ord_h;
    double *leaf_res_buf; /* scratch for MAE/Quantile exact leaf medians */
    uint8_t *feat_mask;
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
    ws->leaf_res_buf = (double *)malloc(n_rows * sizeof(double));
    ws->feat_mask = (uint8_t *)malloc(n_cols * sizeof(uint8_t));
    ws->hist_pool = (HistBin *)crater_aligned_alloc(
        CRATER_SIMD_ALIGN, max_leaves * n_cols * HIST_MAX_BINS * sizeof(HistBin));
    if (!ws->sample_idx || !ws->part_buf || !ws->ord_g || !ws->ord_h ||
        !ws->leaf_res_buf || !ws->feat_mask || !ws->hist_pool) {
        free(ws->sample_idx);
        free(ws->part_buf);
        crater_aligned_free(ws->ord_g);
        crater_aligned_free(ws->ord_h);
        free(ws->leaf_res_buf);
        free(ws->feat_mask);
        crater_aligned_free(ws->hist_pool);
        memset(ws, 0, sizeof(*ws));
        return CRATER_ERR_OOM;
    }
    return CRATER_OK;
}

static void gbdt_ws_destroy(GbdtWorkspace *ws) {
    free(ws->sample_idx);
    free(ws->part_buf);
    crater_aligned_free(ws->ord_g);
    crater_aligned_free(ws->ord_h);
    free(ws->leaf_res_buf);
    free(ws->feat_mask);
    crater_aligned_free(ws->hist_pool);
    memset(ws, 0, sizeof(*ws));
}

static inline double eval_hist_tree_binned(const CraterHistTree *tree,
                                           const BinnedDataset *bd,
                                           size_t row_idx) {
    int32_t cur = 0;
    size_t n = bd->n_rows;
    while (tree->nodes[cur].feature >= 0) {
        const CraterHistNode *nd = &tree->nodes[cur];
        uint8_t b = bd->X_bin[(size_t)nd->feature * n + row_idx];
        bool go_left;
        if (b == HIST_MISSING_BIN) {
            go_left = (nd->default_left != 0u);
        } else if (nd->is_categorical) {
            go_left = cat_bitset_test(nd->cat_bitset, b);
        } else {
            go_left = (b <= nd->bin_thresh);
        }
        cur = go_left ? nd->left : nd->right;
    }
    return tree->nodes[cur].value;
}

static CraterStatus fit_hist_tree(
    const BinnedDataset *bd, const uint32_t *train_idx, size_t n_train,
    const uint32_t *all_update_idx, size_t n_all_update, const double *grad,
    const double *hess, const double *y_reg_for_quantile, double quantile_q,
    bool use_quantile_leaf, bool unit_hess, const CraterHistGBDTParams *params,
    CraterRng *rng, GbdtWorkspace *ws, CraterHistTree *out_tree,
    double *pred_accum, double *feat_imp_accum) {
    size_t n = bd->n_rows, p = bd->n_cols;
    size_t max_leaves =
        params->max_leaf_nodes >= 2u ? params->max_leaf_nodes : 31u;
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

    /* Row subsampling if subsample < 1.0 */
    bool is_root_identity = false;
    size_t n_sub = n_train;
    if (params->subsample < 1.0 && n_train > 2u) {
        n_sub = (size_t)floor((double)n_train * params->subsample);
        if (n_sub < 2u) {
            n_sub = 2u;
        }
        if (n_sub > n_train) {
            n_sub = n_train;
        }
        /* Partial Fisher-Yates without replacement on train_idx */
        uint32_t *pool = ws->part_buf;
        if (train_idx) {
            memcpy(pool, train_idx, n_train * sizeof(uint32_t));
        } else {
            for (size_t i = 0u; i < n_train; ++i) {
                pool[i] = (uint32_t)i;
            }
        }
        for (size_t i = 0u; i < n_sub; ++i) {
            size_t j = i + crater_rng_range(rng, n_train - i);
            uint32_t tmp = pool[i];
            pool[i] = pool[j];
            pool[j] = tmp;
            ws->sample_idx[i] = pool[i];
        }
        is_root_identity = false;
    } else if (train_idx) {
        memcpy(ws->sample_idx, train_idx, n_train * sizeof(uint32_t));
        is_root_identity = false;
    } else {
        for (size_t i = 0u; i < n_train; ++i) {
            ws->sample_idx[i] = (uint32_t)i;
        }
        is_root_identity = (n_train == n);
    }

    /* Feature subsampling if colsample_bytree < 1.0 */
    const uint8_t *feat_mask = NULL;
    if (params->colsample_bytree < 1.0 && p > 1u) {
        size_t nf = (size_t)floor((double)p * params->colsample_bytree);
        if (nf < 1u) {
            nf = 1u;
        }
        if (nf < p) {
            memset(ws->feat_mask, 0, p);
            size_t *fperm = (size_t *)malloc(p * sizeof(size_t));
            if (fperm) {
                for (size_t f = 0u; f < p; ++f) {
                    fperm[f] = f;
                }
                for (size_t i = 0u; i < nf; ++i) {
                    size_t j = i + crater_rng_range(rng, p - i);
                    size_t tmp = fperm[i];
                    fperm[i] = fperm[j];
                    fperm[j] = tmp;
                    ws->feat_mask[fperm[i]] = 1u;
                }
                free(fperm);
                feat_mask = ws->feat_mask;
            }
        }
    }

    double sum_g = 0.0, sum_h = 0.0;
    if (is_root_identity) {
        for (size_t i = 0u; i < n_sub; ++i) {
            sum_g += grad[i];
            sum_h += hess[i];
        }
    } else {
        for (size_t i = 0u; i < n_sub; ++i) {
            uint32_t r = ws->sample_idx[i];
            sum_g += grad[r];
            sum_h += hess[r];
        }
    }

    double lr = params->learning_rate;
    double l1 = params->l1_regularization;
    double l2 = params->l2_regularization;
    double l2_eps = l2 + 1e-16;
    size_t min_leaf =
        params->min_samples_leaf >= 1u ? params->min_samples_leaf : 1u;
    size_t hist_stride = p * HIST_MAX_BINS;

    size_t n_nodes = 1u;
    nodes[0].feature = -1;
    nodes[0].left = -1;
    nodes[0].right = -1;
    nodes[0].value = gbdt_leaf_value(sum_g, sum_h, l1, l2_eps, lr);

    build_histogram(bd, feat_mask, ws->sample_idx, 0u, n_sub, grad, hess,
                    ws->ord_g, ws->ord_h, is_root_identity, unit_hess,
                    ws->hist_pool);

    size_t n_cands = 0u;
    size_t next_hist_slot = 1u;
    {
        SplitCandidate root_c;
        memset(&root_c, 0, sizeof(root_c));
        root_c.node_id = 0;
        root_c.sample_start = 0u;
        root_c.sample_end = n_sub;
        root_c.depth = 0u;
        root_c.hist_slot = 0;
        find_best_split_from_hist(bd, feat_mask, ws->hist_pool, sum_g, sum_h,
                                  (uint32_t)n_sub, l1, l2, min_leaf,
                                  params->min_gain_to_split, &root_c);
        if (root_c.feature >= 0) {
            cands[n_cands++] = root_c;
        }
    }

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
    leaf_ends[0] = n_sub;

    size_t n_leaves = 1u;
    while (n_leaves < max_leaves && n_cands > 0u) {
        size_t best_ci = 0u;
        for (size_t c = 1u; c < n_cands; ++c) {
            if (cands[c].gain > cands[best_ci].gain) {
                best_ci = c;
            }
        }
        SplitCandidate sc = cands[best_ci];
        cands[best_ci] = cands[--n_cands];

        const uint8_t *xf = bd->X_bin + (size_t)sc.feature * n;
        size_t nl = 0u, nr = 0u;
        if (sc.is_categorical) {
            for (size_t i = sc.sample_start; i < sc.sample_end; ++i) {
                uint32_t row = ws->sample_idx[i];
                uint8_t b = xf[row];
                bool go_left = (b == HIST_MISSING_BIN)
                                   ? (sc.default_left != 0u)
                                   : cat_bitset_test(sc.cat_bitset, b);
                if (go_left) {
                    ws->sample_idx[sc.sample_start + nl++] = row;
                } else {
                    ws->part_buf[nr++] = row;
                }
            }
        } else {
            for (size_t i = sc.sample_start; i < sc.sample_end; ++i) {
                uint32_t row = ws->sample_idx[i];
                uint8_t b = xf[row];
                bool go_left = (b == HIST_MISSING_BIN)
                                   ? (sc.default_left != 0u)
                                   : (b <= sc.bin_thresh);
                if (go_left) {
                    ws->sample_idx[sc.sample_start + nl++] = row;
                } else {
                    ws->part_buf[nr++] = row;
                }
            }
        }
        memcpy(ws->sample_idx + sc.sample_start + nl, ws->part_buf,
               nr * sizeof(uint32_t));
        if (nl < min_leaf || nr < min_leaf) {
            continue;
        }

        if (feat_imp_accum && sc.gain > 0.0) {
            feat_imp_accum[sc.feature] += sc.gain;
        }

        int32_t left_id = (int32_t)(n_nodes++);
        int32_t right_id = (int32_t)(n_nodes++);
        nodes[sc.node_id].feature = sc.feature;
        nodes[sc.node_id].bin_thresh = sc.bin_thresh;
        nodes[sc.node_id].default_left = sc.default_left;
        nodes[sc.node_id].is_categorical = sc.is_categorical;
        nodes[sc.node_id].threshold = sc.threshold;
        memcpy(nodes[sc.node_id].cat_bitset, sc.cat_bitset,
               sizeof(sc.cat_bitset));
        nodes[sc.node_id].left = left_id;
        nodes[sc.node_id].right = right_id;

        nodes[left_id].feature = -1;
        nodes[left_id].left = -1;
        nodes[left_id].right = -1;
        nodes[left_id].value =
            gbdt_leaf_value(sc.left_g, sc.left_h, l1, l2_eps, lr);
        leaf_starts[left_id] = sc.sample_start;
        leaf_ends[left_id] = sc.sample_start + nl;

        nodes[right_id].feature = -1;
        nodes[right_id].left = -1;
        nodes[right_id].right = -1;
        nodes[right_id].value =
            gbdt_leaf_value(sc.right_g, sc.right_h, l1, l2_eps, lr);
        leaf_starts[right_id] = sc.sample_start + nl;
        leaf_ends[right_id] = sc.sample_end;

        n_leaves++;
        if (n_leaves >= max_leaves) {
            break;
        }
        if (params->max_depth > 0u && sc.depth + 1u >= params->max_depth) {
            continue;
        }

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

        double sm_g = left_is_small ? sc.left_g : sc.right_g;
        double sm_h = left_is_small ? sc.left_h : sc.right_h;
        uint32_t sm_cnt = (uint32_t)n_small;
        double lg_g = left_is_small ? sc.right_g : sc.left_g;
        double lg_h = left_is_small ? sc.right_h : sc.left_h;
        uint32_t lg_cnt = (uint32_t)(left_is_small ? nr : nl);

        double sm_ps = gbdt_node_score(sm_g, sm_h, l1, l2_eps);
        double lg_ps = gbdt_node_score(lg_g, lg_h, l1, l2_eps);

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
            feat_mask,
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
            l1,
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

    /* Exact quantile/median leaf update for MAE and Quantile losses */
    if (use_quantile_leaf && y_reg_for_quantile) {
        for (size_t nid = 0u; nid < n_nodes; ++nid) {
            if (nodes[nid].feature < 0) {
                size_t cnt = leaf_ends[nid] - leaf_starts[nid];
                if (cnt > 0u) {
                    for (size_t k = 0u; k < cnt; ++k) {
                        uint32_t r = ws->sample_idx[leaf_starts[nid] + k];
                        ws->leaf_res_buf[k] = y_reg_for_quantile[r] - pred_accum[r];
                    }
                    nodes[nid].value =
                        lr * empirical_quantile(ws->leaf_res_buf, cnt, quantile_q);
                }
            }
        }
    }

    out_tree->n_nodes = n_nodes;
    out_tree->nodes = (CraterHistNode *)malloc(n_nodes * sizeof(CraterHistNode));
    if (!out_tree->nodes) {
        free(leaf_starts);
        free(leaf_ends);
        free(cands);
        free(nodes);
        return CRATER_ERR_OOM;
    }
    memcpy(out_tree->nodes, nodes, n_nodes * sizeof(CraterHistNode));

    /* Update raw predictions */
    if (!all_update_idx && params->subsample >= 1.0 && !train_idx) {
        /* Fast O(n) direct partition update */
        for (size_t nid = 0u; nid < n_nodes; ++nid) {
            if (nodes[nid].feature < 0) {
                double val = nodes[nid].value;
                for (size_t i = leaf_starts[nid]; i < leaf_ends[nid]; ++i) {
                    pred_accum[ws->sample_idx[i]] += val;
                }
            }
        }
    } else if (all_update_idx) {
        for (size_t i = 0u; i < n_all_update; ++i) {
            uint32_t r = all_update_idx[i];
            pred_accum[r] += eval_hist_tree_binned(out_tree, bd, r);
        }
    } else {
        for (size_t i = 0u; i < n; ++i) {
            pred_accum[i] += eval_hist_tree_binned(out_tree, bd, i);
        }
    }

    free(leaf_starts);
    free(leaf_ends);
    free(cands);
    free(nodes);
    return CRATER_OK;
}

static inline double eval_hist_tree_row(const CraterHistTree *tree,
                                        const double *row) {
    int32_t cur = 0;
    while (tree->nodes[cur].feature >= 0) {
        const CraterHistNode *nd = &tree->nodes[cur];
        double v = row[nd->feature];
        bool go_left;
        if (isnan(v)) {
            go_left = (nd->default_left != 0u);
        } else if (nd->is_categorical) {
            long long code = llround(v);
            if (code < 0 || code >= (long long)HIST_MISSING_BIN) {
                go_left = (nd->default_left != 0u);
            } else {
                go_left = cat_bitset_test(nd->cat_bitset, (uint8_t)code);
            }
        } else {
            go_left = (v <= nd->threshold);
        }
        cur = go_left ? nd->left : nd->right;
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
        crater_write_u8(w, t->nodes[i].is_categorical);
        crater_write_f64(w, t->nodes[i].threshold);
        crater_write_f64(w, t->nodes[i].value);
        if (t->nodes[i].is_categorical) {
            for (int k = 0; k < 4; ++k) {
                crater_write_u64(w, t->nodes[i].cat_bitset[k]);
            }
        }
    }
}

static CraterStatus load_hist_tree(CraterHistTree *t, CraterReader *r) {
    t->n_nodes = (size_t)crater_read_u64(r);
    if (r->status != CRATER_OK) {
        return r->status;
    }
    if (t->n_nodes > 1000000u || t->n_nodes > (r->len - r->pos) / 31u) {
        return crater_set_last_error(CRATER_ERR_FORMAT,
                                     "load_hist_tree: excessive node count %zu",
                                     t->n_nodes);
    }
    t->nodes = (CraterHistNode *)calloc(t->n_nodes > 0u ? t->n_nodes : 1u,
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
        t->nodes[i].is_categorical = crater_read_u8(r);
        t->nodes[i].threshold = crater_read_f64(r);
        t->nodes[i].value = crater_read_f64(r);
        if (t->nodes[i].is_categorical) {
            for (int k = 0; k < 4; ++k) {
                t->nodes[i].cat_bitset[k] = crater_read_u64(r);
            }
        }
    }
    if (r->status != CRATER_OK) {
        free(t->nodes);
        t->nodes = NULL;
        return r->status;
    }
    return CRATER_OK;
}

static void normalize_feature_importances(double *imp, size_t p) {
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

/* Split [0..n-1] into train_idx & val_idx for early stopping */
static CraterStatus make_early_stop_split(size_t n, double val_frac,
                                          uint64_t seed, uint32_t **tr_out,
                                          size_t *n_tr_out, uint32_t **va_out,
                                          size_t *n_va_out) {
    size_t n_val = (size_t)floor((double)n * val_frac);
    if (n_val < 2u) {
        n_val = 2u;
    }
    if (n_val >= n - 2u) {
        n_val = n / 5u;
    }
    size_t n_tr = n - n_val;
    size_t *perm = (size_t *)malloc(n * sizeof(size_t));
    uint32_t *tr = (uint32_t *)malloc(n_tr * sizeof(uint32_t));
    uint32_t *va = (uint32_t *)malloc(n_val * sizeof(uint32_t));
    if (!perm || !tr || !va) {
        free(perm);
        free(tr);
        free(va);
        return CRATER_ERR_OOM;
    }
    for (size_t i = 0u; i < n; ++i) {
        perm[i] = i;
    }
    CraterRng rng;
    crater_rng_seed(&rng, seed ^ 0x9e3779b97f4a7c15ull);
    crater_rng_shuffle_size(&rng, perm, n);
    for (size_t i = 0u; i < n_tr; ++i) {
        tr[i] = (uint32_t)perm[i];
    }
    for (size_t i = 0u; i < n_val; ++i) {
        va[i] = (uint32_t)perm[n_tr + i];
    }
    free(perm);
    *tr_out = tr;
    *n_tr_out = n_tr;
    *va_out = va;
    *n_va_out = n_val;
    return CRATER_OK;
}

/* =========================================================================
 * Histogram GBDT Classifier
 * ========================================================================= */
void crater_hist_gbdt_clf_init(CraterHistGBDTClassifier *m,
                               CraterHistGBDTParams params) {
    memset(m, 0, sizeof(*m));
    m->params = params;
    sanitize_gbdt_params(&m->params);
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
    crater_aligned_free(m->feature_importances);
    memset(m, 0, sizeof(*m));
}

static CraterStatus hist_gbdt_clf_fit_impl(CraterHistGBDTClassifier *m,
                                           const CraterMatrixView *Xd,
                                           const CraterColumnarView *Xc,
                                           const int64_t *y,
                                           const double *sample_weight) {
    size_t n = Xd ? Xd->n_rows : Xc->n_rows;
    size_t p = Xd ? Xd->n_cols : Xc->n_cols;
    if (!m || !y || n == 0u || p == 0u) {
        return crater_set_last_error(CRATER_ERR_INVALID_ARG,
                                     "hist_gbdt_clf_fit: invalid arguments");
    }
    CraterHistGBDTParams params = m->params;
    const uint8_t *is_cat = params.is_categorical;
    crater_hist_gbdt_clf_destroy(m);
    crater_hist_gbdt_clf_init(m, params);
    m->params.is_categorical = NULL; /* do not retain borrowed pointer */

    CraterLabelEncoder le;
    crater_label_encoder_init(&le);
    CraterStatus st = crater_label_encoder_fit(&le, y, n);
    if (st != CRATER_OK || le.n_classes < 2u) {
        crater_label_encoder_destroy(&le);
        return st != CRATER_OK
                   ? st
                   : crater_set_last_error(
                         CRATER_ERR_INVALID_ARG,
                         "hist_gbdt_clf_fit: requires at least 2 classes");
    }

    size_t K = le.n_classes;
    size_t n_tpi = (K == 2u) ? 1u : K;
    int64_t *y_idx = (int64_t *)malloc(n * sizeof(int64_t));
    if (!y_idx) {
        crater_label_encoder_destroy(&le);
        return CRATER_ERR_OOM;
    }
    crater_label_encoder_transform(&le, y, n, y_idx);

    double *eff_w = NULL;
    st = crater_compute_clf_weights(y_idx, n, K, sample_weight,
                                    m->params.class_weight_balanced, &eff_w);
    if (st != CRATER_OK) {
        free(y_idx);
        crater_label_encoder_destroy(&le);
        return st;
    }

    BinnedDataset bd;
    st = binned_build_common(&bd, Xd, Xc, m->params.max_bins, is_cat);
    if (st != CRATER_OK) {
        crater_aligned_free(eff_w);
        free(y_idx);
        crater_label_encoder_destroy(&le);
        return st;
    }

    GbdtWorkspace ws;
    st = gbdt_ws_init(&ws, n, p, m->params.max_leaf_nodes);
    if (st != CRATER_OK) {
        crater_aligned_free(eff_w);
        binned_destroy(&bd);
        free(y_idx);
        crater_label_encoder_destroy(&le);
        return st;
    }

    bool use_es = (m->params.validation_fraction > 0.0 &&
                   m->params.validation_fraction < 0.5 &&
                   m->params.n_iter_no_change > 0u && n >= 20u);
    uint32_t *tr_idx = NULL, *va_idx = NULL;
    size_t n_tr = n, n_va = 0u;
    if (use_es) {
        st = make_early_stop_split(n, m->params.validation_fraction,
                                   m->params.seed, &tr_idx, &n_tr, &va_idx,
                                   &n_va);
        if (st != CRATER_OK) {
            crater_aligned_free(eff_w);
            gbdt_ws_destroy(&ws);
            binned_destroy(&bd);
            free(y_idx);
            crater_label_encoder_destroy(&le);
            return st;
        }
    }

    m->n_features = p;
    m->n_classes = K;
    m->n_trees_per_iter = n_tpi;
    m->n_trees = m->params.max_iter * n_tpi;
    m->best_iteration = m->params.max_iter;
    m->classes = (int64_t *)crater_aligned_alloc(CRATER_SIMD_ALIGN,
                                                 K * sizeof(int64_t));
    m->init_scores = (double *)crater_aligned_calloc(CRATER_SIMD_ALIGN, n_tpi,
                                                     sizeof(double));
    m->feature_importances =
        (double *)crater_aligned_calloc(CRATER_SIMD_ALIGN, p, sizeof(double));
    m->trees = (CraterHistTree *)calloc(m->n_trees, sizeof(CraterHistTree));
    double *raw = (double *)crater_aligned_alloc(CRATER_SIMD_ALIGN,
                                                 n * n_tpi * sizeof(double));
    double *grad =
        (double *)crater_aligned_alloc(CRATER_SIMD_ALIGN, n * sizeof(double));
    double *hess =
        (double *)crater_aligned_alloc(CRATER_SIMD_ALIGN, n * sizeof(double));
    if (!m->classes || !m->init_scores || !m->feature_importances ||
        !m->trees || !raw || !grad || !hess) {
        crater_aligned_free(eff_w);
        free(tr_idx);
        free(va_idx);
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

    CraterRng rng;
    crater_rng_seed(&rng, m->params.seed ^ 0x517cc1b727220a95ull);

    double best_val_loss = DBL_MAX;
    size_t best_iter = 0u;
    size_t no_improve = 0u;
    size_t rounds_built = 0u;

    if (K == 2u) {
        double w_pos = 0.0, w_tot = 0.0;
        for (size_t i = 0u; i < n_tr; ++i) {
            size_t r = tr_idx ? tr_idx[i] : i;
            double wi = eff_w ? eff_w[r] : 1.0;
            w_tot += wi;
            if (y_idx[r] == 1) {
                w_pos += wi;
            }
        }
        double p1 = w_tot > 0.0 ? (w_pos / w_tot) : 0.5;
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
            for (size_t i = 0u; i < n_tr; ++i) {
                size_t r = tr_idx ? tr_idx[i] : i;
                double wi = eff_w ? eff_w[r] : 1.0;
                double z = raw[r];
                double prob = (z >= 0.0) ? (1.0 / (1.0 + exp(-z)))
                                         : (exp(z) / (1.0 + exp(z)));
                grad[r] = wi * (prob - (y_idx[r] == 1 ? 1.0 : 0.0));
                double hi = prob * (1.0 - prob);
                hess[r] = wi * (hi > 1e-12 ? hi : 1e-12);
            }
            st = fit_hist_tree(&bd, tr_idx, n_tr, NULL, 0u, grad, hess, NULL,
                               0.5, false, false, &m->params, &rng, &ws,
                               &m->trees[iter], raw, m->feature_importances);
            if (st != CRATER_OK) {
                break;
            }
            rounds_built = iter + 1u;
            if (use_es) {
                double vloss = 0.0, vw = 0.0;
                for (size_t i = 0u; i < n_va; ++i) {
                    size_t r = va_idx[i];
                    double wi = eff_w ? eff_w[r] : 1.0;
                    double z = raw[r];
                    double l = (z > 0.0) ? (z + log1p(exp(-z))) : log1p(exp(z));
                    vloss += wi * (l - (y_idx[r] == 1 ? z : 0.0));
                    vw += wi;
                }
                vloss = vw > 0.0 ? (vloss / vw) : 0.0;
                if (vloss < best_val_loss - m->params.early_stopping_tol) {
                    best_val_loss = vloss;
                    best_iter = iter + 1u;
                    no_improve = 0u;
                } else if (++no_improve >= m->params.n_iter_no_change) {
                    break;
                }
            }
        }
    } else {
        double *wcnts = (double *)calloc(K, sizeof(double));
        double w_tot = 0.0;
        for (size_t i = 0u; i < n_tr; ++i) {
            size_t r = tr_idx ? tr_idx[i] : i;
            double wi = eff_w ? eff_w[r] : 1.0;
            wcnts[y_idx[r]] += wi;
            w_tot += wi;
        }
        for (size_t c = 0u; c < K; ++c) {
            double pc = w_tot > 0.0 ? (wcnts[c] / w_tot) : (1.0 / (double)K);
            if (pc < 1e-12) {
                pc = 1e-12;
            }
            m->init_scores[c] = log(pc);
            for (size_t i = 0u; i < n; ++i) {
                raw[c * n + i] = m->init_scores[c];
            }
        }
        free(wcnts);

        double *probs = (double *)malloc(K * n * sizeof(double));
        if (!probs) {
            st = CRATER_ERR_OOM;
        }
        for (size_t iter = 0u; iter < m->params.max_iter && st == CRATER_OK;
             ++iter) {
            for (size_t i = 0u; i < n_tr; ++i) {
                size_t r = tr_idx ? tr_idx[i] : i;
                double mx = -DBL_MAX;
                for (size_t c = 0u; c < K; ++c) {
                    if (raw[c * n + r] > mx) {
                        mx = raw[c * n + r];
                    }
                }
                double s = 0.0;
                for (size_t c = 0u; c < K; ++c) {
                    double e = exp(raw[c * n + r] - mx);
                    probs[c * n + r] = e;
                    s += e;
                }
                double inv = 1.0 / s;
                for (size_t c = 0u; c < K; ++c) {
                    probs[c * n + r] *= inv;
                }
            }
            for (size_t c = 0u; c < K; ++c) {
                for (size_t i = 0u; i < n_tr; ++i) {
                    size_t r = tr_idx ? tr_idx[i] : i;
                    double wi = eff_w ? eff_w[r] : 1.0;
                    double pc = probs[c * n + r];
                    grad[r] = wi * (pc - ((int64_t)c == y_idx[r] ? 1.0 : 0.0));
                    double hi = pc * (1.0 - pc);
                    hess[r] = wi * (hi > 1e-12 ? hi : 1e-12);
                }
                st = fit_hist_tree(&bd, tr_idx, n_tr, NULL, 0u, grad, hess,
                                   NULL, 0.5, false, false, &m->params, &rng,
                                   &ws, &m->trees[iter * K + c], raw + c * n,
                                   m->feature_importances);
                if (st != CRATER_OK) {
                    break;
                }
            }
            if (st != CRATER_OK) {
                break;
            }
            rounds_built = iter + 1u;
            if (use_es) {
                double vloss = 0.0, vw = 0.0;
                for (size_t i = 0u; i < n_va; ++i) {
                    size_t r = va_idx[i];
                    double wi = eff_w ? eff_w[r] : 1.0;
                    double mx = -DBL_MAX;
                    for (size_t c = 0u; c < K; ++c) {
                        if (raw[c * n + r] > mx) {
                            mx = raw[c * n + r];
                        }
                    }
                    double s = 0.0;
                    for (size_t c = 0u; c < K; ++c) {
                        s += exp(raw[c * n + r] - mx);
                    }
                    vloss += wi * ((mx + log(s)) - raw[(size_t)y_idx[r] * n + r]);
                    vw += wi;
                }
                vloss = vw > 0.0 ? (vloss / vw) : 0.0;
                if (vloss < best_val_loss - m->params.early_stopping_tol) {
                    best_val_loss = vloss;
                    best_iter = iter + 1u;
                    no_improve = 0u;
                } else if (++no_improve >= m->params.n_iter_no_change) {
                    break;
                }
            }
        }
        free(probs);
    }

    if (st == CRATER_OK) {
        size_t keep_rounds = (use_es && best_iter > 0u) ? best_iter : rounds_built;
        size_t keep_trees = keep_rounds * n_tpi;
        for (size_t t = keep_trees; t < m->n_trees; ++t) {
            free(m->trees[t].nodes);
            m->trees[t].nodes = NULL;
            m->trees[t].n_nodes = 0u;
        }
        m->best_iteration = keep_rounds;
        m->n_trees = keep_trees;
        normalize_feature_importances(m->feature_importances, p);
        m->fitted = true;
    }

    crater_aligned_free(eff_w);
    free(tr_idx);
    free(va_idx);
    crater_aligned_free(raw);
    crater_aligned_free(grad);
    crater_aligned_free(hess);
    gbdt_ws_destroy(&ws);
    binned_destroy(&bd);
    free(y_idx);

    if (st != CRATER_OK) {
        crater_hist_gbdt_clf_destroy(m);
    }
    return st;
}

CraterStatus crater_hist_gbdt_clf_fit(CraterHistGBDTClassifier *m,
                                      const CraterMatrixView *X,
                                      const int64_t *y,
                                      const double *sample_weight) {
    if (!X || !X->data) {
        return crater_set_last_error(CRATER_ERR_INVALID_ARG,
                                     "crater_hist_gbdt_clf_fit: null X");
    }
    return hist_gbdt_clf_fit_impl(m, X, NULL, y, sample_weight);
}

CraterStatus crater_hist_gbdt_clf_fit_columnar(CraterHistGBDTClassifier *m,
                                               const CraterColumnarView *X,
                                               const int64_t *y,
                                               const double *sample_weight) {
    if (!X || !X->cols) {
        return crater_set_last_error(
            CRATER_ERR_INVALID_ARG,
            "crater_hist_gbdt_clf_fit_columnar: null X");
    }
    return hist_gbdt_clf_fit_impl(m, NULL, X, y, sample_weight);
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
    crater_write_f64_array(w, m->feature_importances, m->n_features);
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
    size_t n_init = 0u, n_imp = 0u;
    st = crater_read_i64_array_alloc(r, &m->classes, &m->n_classes);
    if (st == CRATER_OK) {
        st = crater_read_f64_array_alloc(r, &m->init_scores, &n_init);
    }
    if (st == CRATER_OK) {
        st = crater_read_f64_array_alloc(r, &m->feature_importances, &n_imp);
    }
    if (st != CRATER_OK || n_init != m->n_trees_per_iter ||
        n_imp != m->n_features || m->n_trees_per_iter == 0u) {
        crater_hist_gbdt_clf_destroy(m);
        return st != CRATER_OK ? st : CRATER_ERR_FORMAT;
    }
    m->n_trees = (size_t)crater_read_u64(r);
    if (r->status != CRATER_OK || m->n_trees > 1000000u ||
        m->n_trees > (r->len - r->pos) / 8u) {
        crater_hist_gbdt_clf_destroy(m);
        return CRATER_ERR_FORMAT;
    }
    m->best_iteration = m->n_trees / m->n_trees_per_iter;
    m->trees = (CraterHistTree *)calloc(m->n_trees > 0u ? m->n_trees : 1u,
                                        sizeof(CraterHistTree));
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
 * Histogram GBDT Regressor (MSE, Huber, MAE, Quantile)
 * ========================================================================= */
void crater_hist_gbdt_reg_init(CraterHistGBDTRegressor *m,
                               CraterHistGBDTParams params) {
    memset(m, 0, sizeof(*m));
    m->params = params;
    sanitize_gbdt_params(&m->params);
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
    crater_aligned_free(m->feature_importances);
    memset(m, 0, sizeof(*m));
}

static double reg_point_loss(CraterGbdtRegLoss loss, double y, double pred,
                             double delta, double q) {
    double r = y - pred;
    if (loss == CRATER_GBDT_LOSS_MSE) {
        return 0.5 * r * r;
    }
    if (loss == CRATER_GBDT_LOSS_HUBER) {
        double ar = fabs(r);
        return ar <= delta ? 0.5 * r * r : delta * (ar - 0.5 * delta);
    }
    if (loss == CRATER_GBDT_LOSS_MAE) {
        return fabs(r);
    }
    return r >= 0.0 ? (q * r) : ((q - 1.0) * r);
}

static CraterStatus hist_gbdt_reg_fit_impl(CraterHistGBDTRegressor *m,
                                           const CraterMatrixView *Xd,
                                           const CraterColumnarView *Xc,
                                           const double *y,
                                           const double *sample_weight) {
    size_t n = Xd ? Xd->n_rows : Xc->n_rows;
    size_t p = Xd ? Xd->n_cols : Xc->n_cols;
    if (!m || !y || n == 0u || p == 0u) {
        return crater_set_last_error(CRATER_ERR_INVALID_ARG,
                                     "hist_gbdt_reg_fit: invalid arguments");
    }
    CraterStatus wst = crater_validate_sample_weight(sample_weight, n, NULL);
    if (wst != CRATER_OK) {
        return wst;
    }
    CraterHistGBDTParams params = m->params;
    const uint8_t *is_cat = params.is_categorical;
    crater_hist_gbdt_reg_destroy(m);
    crater_hist_gbdt_reg_init(m, params);
    m->params.is_categorical = NULL;

    BinnedDataset bd;
    CraterStatus st = binned_build_common(&bd, Xd, Xc, m->params.max_bins, is_cat);
    if (st != CRATER_OK) {
        return st;
    }
    GbdtWorkspace ws;
    st = gbdt_ws_init(&ws, n, p, m->params.max_leaf_nodes);
    if (st != CRATER_OK) {
        binned_destroy(&bd);
        return st;
    }

    bool use_es = (m->params.validation_fraction > 0.0 &&
                   m->params.validation_fraction < 0.5 &&
                   m->params.n_iter_no_change > 0u && n >= 20u);
    uint32_t *tr_idx = NULL, *va_idx = NULL;
    size_t n_tr = n, n_va = 0u;
    if (use_es) {
        st = make_early_stop_split(n, m->params.validation_fraction,
                                   m->params.seed, &tr_idx, &n_tr, &va_idx,
                                   &n_va);
        if (st != CRATER_OK) {
            gbdt_ws_destroy(&ws);
            binned_destroy(&bd);
            return st;
        }
    }

    m->n_features = p;
    m->n_trees = m->params.max_iter;
    m->best_iteration = m->params.max_iter;
    m->feature_importances =
        (double *)crater_aligned_calloc(CRATER_SIMD_ALIGN, p, sizeof(double));
    m->trees = (CraterHistTree *)calloc(m->n_trees, sizeof(CraterHistTree));
    double *pred =
        (double *)crater_aligned_alloc(CRATER_SIMD_ALIGN, n * sizeof(double));
    double *grad =
        (double *)crater_aligned_alloc(CRATER_SIMD_ALIGN, n * sizeof(double));
    double *hess =
        (double *)crater_aligned_alloc(CRATER_SIMD_ALIGN, n * sizeof(double));
    if (!m->feature_importances || !m->trees || !pred || !grad || !hess) {
        free(tr_idx);
        free(va_idx);
        crater_aligned_free(pred);
        crater_aligned_free(grad);
        crater_aligned_free(hess);
        gbdt_ws_destroy(&ws);
        binned_destroy(&bd);
        crater_hist_gbdt_reg_destroy(m);
        return CRATER_ERR_OOM;
    }

    CraterGbdtRegLoss loss = m->params.reg_loss;
    double q_alpha =
        (loss == CRATER_GBDT_LOSS_MAE) ? 0.5 : m->params.quantile_alpha;
    bool use_q_leaf =
        (loss == CRATER_GBDT_LOSS_MAE || loss == CRATER_GBDT_LOSS_QUANTILE);

    if (use_q_leaf) {
        for (size_t i = 0u; i < n_tr; ++i) {
            ws.leaf_res_buf[i] = y[tr_idx ? tr_idx[i] : i];
        }
        m->init_score = empirical_quantile(ws.leaf_res_buf, n_tr, q_alpha);
    } else {
        double mean_y = 0.0, w_tot = 0.0;
        for (size_t i = 0u; i < n_tr; ++i) {
            size_t r = tr_idx ? tr_idx[i] : i;
            double wi = sample_weight ? sample_weight[r] : 1.0;
            mean_y += wi * y[r];
            w_tot += wi;
        }
        m->init_score = w_tot > 0.0 ? (mean_y / w_tot) : 0.0;
    }
    for (size_t i = 0u; i < n; ++i) {
        pred[i] = m->init_score;
        hess[i] = sample_weight ? sample_weight[i] : 1.0;
    }

    CraterRng rng;
    crater_rng_seed(&rng, m->params.seed ^ 0x517cc1b727220a95ull);
    double delta = m->params.huber_delta;
    double best_val_loss = DBL_MAX;
    size_t best_iter = 0u;
    size_t no_improve = 0u;
    size_t rounds_built = 0u;

    for (size_t iter = 0u; iter < m->params.max_iter; ++iter) {
        if (loss == CRATER_GBDT_LOSS_MSE) {
            for (size_t i = 0u; i < n_tr; ++i) {
                size_t r = tr_idx ? tr_idx[i] : i;
                double wi = sample_weight ? sample_weight[r] : 1.0;
                grad[r] = wi * (pred[r] - y[r]);
                hess[r] = wi;
            }
        } else if (loss == CRATER_GBDT_LOSS_HUBER) {
            for (size_t i = 0u; i < n_tr; ++i) {
                size_t r = tr_idx ? tr_idx[i] : i;
                double wi = sample_weight ? sample_weight[r] : 1.0;
                double diff = pred[r] - y[r];
                if (fabs(diff) <= delta) {
                    grad[r] = wi * diff;
                    hess[r] = wi;
                } else {
                    grad[r] = wi * (diff > 0.0 ? delta : -delta);
                    hess[r] = wi * 1e-6;
                }
            }
        } else if (loss == CRATER_GBDT_LOSS_MAE) {
            for (size_t i = 0u; i < n_tr; ++i) {
                size_t r = tr_idx ? tr_idx[i] : i;
                double wi = sample_weight ? sample_weight[r] : 1.0;
                double diff = pred[r] - y[r];
                grad[r] = wi * (diff > 0.0 ? 1.0 : (diff < 0.0 ? -1.0 : 0.0));
                hess[r] = wi;
            }
        } else {
            /* QUANTILE */
            for (size_t i = 0u; i < n_tr; ++i) {
                size_t r = tr_idx ? tr_idx[i] : i;
                double wi = sample_weight ? sample_weight[r] : 1.0;
                double diff = pred[r] - y[r];
                grad[r] = wi * (diff > 0.0 ? (1.0 - q_alpha)
                                           : (diff < 0.0 ? -q_alpha : 0.0));
                hess[r] = wi;
            }
        }

        bool unit_h = (loss != CRATER_GBDT_LOSS_HUBER) && (!sample_weight);
        st = fit_hist_tree(&bd, tr_idx, n_tr, NULL, 0u, grad, hess, y, q_alpha,
                           use_q_leaf, unit_h, &m->params, &rng, &ws,
                           &m->trees[iter], pred, m->feature_importances);
        if (st != CRATER_OK) {
            break;
        }
        rounds_built = iter + 1u;
        if (use_es) {
            double vloss = 0.0, vw = 0.0;
            for (size_t i = 0u; i < n_va; ++i) {
                size_t r = va_idx[i];
                double wi = sample_weight ? sample_weight[r] : 1.0;
                vloss += wi * reg_point_loss(loss, y[r], pred[r], delta, q_alpha);
                vw += wi;
            }
            vloss = vw > 0.0 ? (vloss / vw) : 0.0;
            if (vloss < best_val_loss - m->params.early_stopping_tol) {
                best_val_loss = vloss;
                best_iter = iter + 1u;
                no_improve = 0u;
            } else if (++no_improve >= m->params.n_iter_no_change) {
                break;
            }
        }
    }

    if (st == CRATER_OK) {
        size_t keep = (use_es && best_iter > 0u) ? best_iter : rounds_built;
        for (size_t t = keep; t < m->n_trees; ++t) {
            free(m->trees[t].nodes);
            m->trees[t].nodes = NULL;
            m->trees[t].n_nodes = 0u;
        }
        m->best_iteration = keep;
        m->n_trees = keep;
        normalize_feature_importances(m->feature_importances, p);
        m->fitted = true;
    }

    free(tr_idx);
    free(va_idx);
    crater_aligned_free(pred);
    crater_aligned_free(grad);
    crater_aligned_free(hess);
    gbdt_ws_destroy(&ws);
    binned_destroy(&bd);
    if (st != CRATER_OK) {
        crater_hist_gbdt_reg_destroy(m);
    }
    return st;
}

CraterStatus crater_hist_gbdt_reg_fit(CraterHistGBDTRegressor *m,
                                      const CraterMatrixView *X,
                                      const double *y,
                                      const double *sample_weight) {
    if (!X || !X->data) {
        return crater_set_last_error(CRATER_ERR_INVALID_ARG,
                                     "crater_hist_gbdt_reg_fit: null X");
    }
    return hist_gbdt_reg_fit_impl(m, X, NULL, y, sample_weight);
}

CraterStatus crater_hist_gbdt_reg_fit_columnar(CraterHistGBDTRegressor *m,
                                               const CraterColumnarView *X,
                                               const double *y,
                                               const double *sample_weight) {
    if (!X || !X->cols) {
        return crater_set_last_error(
            CRATER_ERR_INVALID_ARG,
            "crater_hist_gbdt_reg_fit_columnar: null X");
    }
    return hist_gbdt_reg_fit_impl(m, NULL, X, y, sample_weight);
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
    crater_write_f64_array(w, m->feature_importances, m->n_features);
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
    size_t n_imp = 0u;
    st = crater_read_f64_array_alloc(r, &m->feature_importances, &n_imp);
    if (st != CRATER_OK || n_imp != m->n_features) {
        crater_hist_gbdt_reg_destroy(m);
        return st != CRATER_OK ? st : CRATER_ERR_FORMAT;
    }
    m->n_trees = (size_t)crater_read_u64(r);
    if (r->status != CRATER_OK || m->n_trees > 1000000u ||
        m->n_trees > (r->len - r->pos) / 8u) {
        crater_hist_gbdt_reg_destroy(m);
        return CRATER_ERR_FORMAT;
    }
    m->best_iteration = m->n_trees;
    m->trees = (CraterHistTree *)calloc(m->n_trees > 0u ? m->n_trees : 1u,
                                        sizeof(CraterHistTree));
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
