#include "crater/metrics.h"
#include "crater/math.h"

#include <float.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>

static int cmp_i64_m(const void *a, const void *b) {
    int64_t ia = *(const int64_t *)a;
    int64_t ib = *(const int64_t *)b;
    return (ia > ib) - (ia < ib);
}

double crater_accuracy_score(const int64_t *y_true, const int64_t *y_pred,
                             size_t n) {
    return crater_accuracy_score_weighted(y_true, y_pred, NULL, n);
}

double crater_accuracy_score_weighted(const int64_t *y_true,
                                      const int64_t *y_pred,
                                      const double *sample_weight, size_t n) {
    if (!y_true || !y_pred || n == 0u) {
        return 0.0;
    }
    double correct = 0.0, tot = 0.0;
    for (size_t i = 0u; i < n; ++i) {
        double w = sample_weight ? sample_weight[i] : 1.0;
        tot += w;
        if (y_true[i] == y_pred[i]) {
            correct += w;
        }
    }
    return tot > 0.0 ? (correct / tot) : 0.0;
}

static size_t collect_unique_labels(const int64_t *a, const int64_t *b,
                                    size_t n, int64_t **out_labels) {
    int64_t *tmp = (int64_t *)malloc(2u * n * sizeof(int64_t));
    if (!tmp) {
        return 0u;
    }
    memcpy(tmp, a, n * sizeof(int64_t));
    memcpy(tmp + n, b, n * sizeof(int64_t));
    qsort(tmp, 2u * n, sizeof(int64_t), cmp_i64_m);
    size_t u = 1u;
    for (size_t i = 1u; i < 2u * n; ++i) {
        if (tmp[i] != tmp[u - 1u]) {
            tmp[u++] = tmp[i];
        }
    }
    *out_labels = tmp;
    return u;
}

static double prf_compute(const int64_t *y_true, const int64_t *y_pred,
                          size_t n, CraterAverage avg, int64_t pos_label,
                          int mode) {
    /* mode: 0 = precision, 1 = recall, 2 = f1 */
    if (!y_true || !y_pred || n == 0u) {
        return 0.0;
    }
    if (avg == CRATER_AVG_BINARY) {
        size_t tp = 0u, fp = 0u, fn = 0u;
        for (size_t i = 0u; i < n; ++i) {
            bool yt = (y_true[i] == pos_label);
            bool yp = (y_pred[i] == pos_label);
            if (yt && yp) {
                tp++;
            } else if (!yt && yp) {
                fp++;
            } else if (yt && !yp) {
                fn++;
            }
        }
        double p = (tp + fp > 0u) ? ((double)tp / (double)(tp + fp)) : 0.0;
        double r = (tp + fn > 0u) ? ((double)tp / (double)(tp + fn)) : 0.0;
        if (mode == 0) {
            return p;
        }
        if (mode == 1) {
            return r;
        }
        return (p + r > 0.0) ? (2.0 * p * r / (p + r)) : 0.0;
    }

    int64_t *labels = NULL;
    size_t n_cls = collect_unique_labels(y_true, y_pred, n, &labels);
    if (n_cls == 0u) {
        return 0.0;
    }

    size_t tot_tp = 0u, tot_fp = 0u, tot_fn = 0u;
    double weighted_sum = 0.0, macro_sum = 0.0;
    size_t total_support = 0u;

    for (size_t c = 0u; c < n_cls; ++c) {
        int64_t lbl = labels[c];
        size_t tp = 0u, fp = 0u, fn = 0u;
        for (size_t i = 0u; i < n; ++i) {
            bool yt = (y_true[i] == lbl);
            bool yp = (y_pred[i] == lbl);
            if (yt && yp) {
                tp++;
            } else if (!yt && yp) {
                fp++;
            } else if (yt && !yp) {
                fn++;
            }
        }
        tot_tp += tp;
        tot_fp += fp;
        tot_fn += fn;
        size_t sup = tp + fn;
        total_support += sup;
        double p = (tp + fp > 0u) ? ((double)tp / (double)(tp + fp)) : 0.0;
        double r = (tp + fn > 0u) ? ((double)tp / (double)(tp + fn)) : 0.0;
        double score =
            (mode == 0) ? p : (mode == 1 ? r : (p + r > 0.0 ? 2.0 * p * r / (p + r) : 0.0));
        macro_sum += score;
        weighted_sum += score * (double)sup;
    }
    free(labels);

    if (avg == CRATER_AVG_MICRO) {
        double p = (tot_tp + tot_fp > 0u) ? ((double)tot_tp / (double)(tot_tp + tot_fp)) : 0.0;
        double r = (tot_tp + tot_fn > 0u) ? ((double)tot_tp / (double)(tot_tp + tot_fn)) : 0.0;
        if (mode == 0) {
            return p;
        }
        if (mode == 1) {
            return r;
        }
        return (p + r > 0.0) ? (2.0 * p * r / (p + r)) : 0.0;
    }
    if (avg == CRATER_AVG_WEIGHTED) {
        return total_support > 0u ? (weighted_sum / (double)total_support) : 0.0;
    }
    return macro_sum / (double)n_cls;
}

double crater_precision_score(const int64_t *y_true, const int64_t *y_pred,
                              size_t n, CraterAverage avg, int64_t pos_label) {
    return prf_compute(y_true, y_pred, n, avg, pos_label, 0);
}

double crater_recall_score(const int64_t *y_true, const int64_t *y_pred,
                           size_t n, CraterAverage avg, int64_t pos_label) {
    return prf_compute(y_true, y_pred, n, avg, pos_label, 1);
}

double crater_f1_score(const int64_t *y_true, const int64_t *y_pred, size_t n,
                       CraterAverage avg, int64_t pos_label) {
    return prf_compute(y_true, y_pred, n, avg, pos_label, 2);
}

double crater_log_loss(const int64_t *y_true, const double *y_prob, size_t n,
                       size_t n_classes) {
    if (!y_true || !y_prob || n == 0u || n_classes < 2u) {
        return 0.0;
    }
    const double eps = 1e-15;
    double loss = 0.0;
    for (size_t i = 0u; i < n; ++i) {
        int64_t c = y_true[i];
        if (c < 0 || (size_t)c >= n_classes) {
            continue;
        }
        const double *row = y_prob + i * n_classes;
        double row_sum = 0.0;
        for (size_t k = 0u; k < n_classes; ++k) {
            double p = row[k];
            if (p < eps) {
                p = eps;
            } else if (p > 1.0 - eps) {
                p = 1.0 - eps;
            }
            row_sum += p;
        }
        double pc = row[c];
        if (pc < eps) {
            pc = eps;
        } else if (pc > 1.0 - eps) {
            pc = 1.0 - eps;
        }
        pc /= row_sum;
        loss -= log(pc);
    }
    return loss / (double)n;
}

typedef struct ScorePair {
    double score;
    int64_t label;
} ScorePair;

static int cmp_score_desc(const void *a, const void *b) {
    double sa = ((const ScorePair *)a)->score;
    double sb = ((const ScorePair *)b)->score;
    return (sb > sa) - (sb < sa);
}

double crater_roc_auc_score(const int64_t *y_true, const double *y_score,
                            size_t n) {
    if (!y_true || !y_score || n == 0u) {
        return 0.0;
    }
    ScorePair *pairs = (ScorePair *)malloc(n * sizeof(ScorePair));
    if (!pairs) {
        return 0.0;
    }
    size_t n_pos = 0u, n_neg = 0u;
    for (size_t i = 0u; i < n; ++i) {
        pairs[i].score = y_score[i];
        pairs[i].label = y_true[i];
        if (y_true[i] > 0) {
            n_pos++;
        } else {
            n_neg++;
        }
    }
    if (n_pos == 0u || n_neg == 0u) {
        free(pairs);
        return 0.0;
    }
    qsort(pairs, n, sizeof(ScorePair), cmp_score_desc);

    double auc = 0.0;
    double tp = 0.0, fp = 0.0;
    double prev_tp = 0.0, prev_fp = 0.0;
    size_t i = 0u;
    while (i < n) {
        size_t j = i;
        while (j < n && pairs[j].score == pairs[i].score) {
            if (pairs[j].label > 0) {
                tp += 1.0;
            } else {
                fp += 1.0;
            }
            j++;
        }
        auc += (fp - prev_fp) * (tp + prev_tp) * 0.5;
        prev_tp = tp;
        prev_fp = fp;
        i = j;
    }
    free(pairs);
    return auc / ((double)n_pos * (double)n_neg);
}

CraterStatus crater_confusion_matrix(const int64_t *y_true,
                                     const int64_t *y_pred, size_t n,
                                     size_t n_classes, size_t *out_cm) {
    if (!y_true || !y_pred || !out_cm || n_classes == 0u) {
        return CRATER_ERR_INVALID_ARG;
    }
    memset(out_cm, 0, n_classes * n_classes * sizeof(size_t));
    for (size_t i = 0u; i < n; ++i) {
        if (y_true[i] < 0 || (size_t)y_true[i] >= n_classes || y_pred[i] < 0 ||
            (size_t)y_pred[i] >= n_classes) {
            return CRATER_ERR_INVALID_ARG;
        }
        out_cm[(size_t)y_true[i] * n_classes + (size_t)y_pred[i]]++;
    }
    return CRATER_OK;
}

double crater_mse(const double *y_true, const double *y_pred, size_t n) {
    if (!y_true || !y_pred || n == 0u) {
        return 0.0;
    }
    return crater_dist_sq(n, y_true, y_pred) / (double)n;
}

double crater_mse_weighted(const double *y_true, const double *y_pred,
                           const double *sample_weight, size_t n) {
    if (!sample_weight) {
        return crater_mse(y_true, y_pred, n);
    }
    if (!y_true || !y_pred || n == 0u) {
        return 0.0;
    }
    double sum = 0.0, tot = 0.0;
    for (size_t i = 0u; i < n; ++i) {
        double w = sample_weight[i];
        double d = y_true[i] - y_pred[i];
        sum += w * d * d;
        tot += w;
    }
    return tot > 0.0 ? (sum / tot) : 0.0;
}

double crater_rmse(const double *y_true, const double *y_pred, size_t n) {
    return sqrt(crater_mse(y_true, y_pred, n));
}

double crater_mae(const double *y_true, const double *y_pred, size_t n) {
    if (!y_true || !y_pred || n == 0u) {
        return 0.0;
    }
    return crater_dist_l1(n, y_true, y_pred) / (double)n;
}

double crater_r2_score(const double *y_true, const double *y_pred, size_t n) {
    return crater_r2_score_weighted(y_true, y_pred, NULL, n);
}

double crater_r2_score_weighted(const double *y_true, const double *y_pred,
                                const double *sample_weight, size_t n) {
    if (!y_true || !y_pred || n == 0u) {
        return 0.0;
    }
    double mean = 0.0, tot = 0.0;
    for (size_t i = 0u; i < n; ++i) {
        double w = sample_weight ? sample_weight[i] : 1.0;
        mean += w * y_true[i];
        tot += w;
    }
    if (!(tot > 0.0)) {
        return 0.0;
    }
    mean /= tot;
    double ss_res = 0.0, ss_tot = 0.0;
    for (size_t i = 0u; i < n; ++i) {
        double w = sample_weight ? sample_weight[i] : 1.0;
        double r = y_true[i] - y_pred[i];
        double t = y_true[i] - mean;
        ss_res += w * r * r;
        ss_tot += w * t * t;
    }
    if (ss_tot == 0.0) {
        return ss_res == 0.0 ? 1.0 : 0.0;
    }
    return 1.0 - ss_res / ss_tot;
}

double crater_explained_variance_score(const double *y_true,
                                       const double *y_pred, size_t n) {
    if (!y_true || !y_pred || n == 0u) {
        return 0.0;
    }
    double mean_y = 0.0, mean_e = 0.0;
    for (size_t i = 0u; i < n; ++i) {
        mean_y += y_true[i];
        mean_e += (y_true[i] - y_pred[i]);
    }
    mean_y /= (double)n;
    mean_e /= (double)n;
    double var_y = 0.0, var_e = 0.0;
    for (size_t i = 0u; i < n; ++i) {
        double dy = y_true[i] - mean_y;
        double de = (y_true[i] - y_pred[i]) - mean_e;
        var_y += dy * dy;
        var_e += de * de;
    }
    if (var_y == 0.0) {
        return var_e == 0.0 ? 1.0 : 0.0;
    }
    return 1.0 - var_e / var_y;
}

double crater_silhouette_score(const CraterMatrixView *X,
                               const int64_t *labels) {
    if (!X || !X->data || !labels || X->n_rows < 2u) {
        return 0.0;
    }
    size_t n = X->n_rows;
    int64_t *uniq = (int64_t *)malloc(n * sizeof(int64_t));
    if (!uniq) {
        return 0.0;
    }
    memcpy(uniq, labels, n * sizeof(int64_t));
    qsort(uniq, n, sizeof(int64_t), cmp_i64_m);
    size_t k = 1u;
    for (size_t i = 1u; i < n; ++i) {
        if (uniq[i] != uniq[k - 1u]) {
            uniq[k++] = uniq[i];
        }
    }
    if (k < 2u || k >= n) {
        free(uniq);
        return 0.0;
    }

    size_t *cid = (size_t *)malloc(n * sizeof(size_t));
    size_t *counts = (size_t *)calloc(k, sizeof(size_t));
    double *D = (double *)crater_aligned_alloc(CRATER_SIMD_ALIGN,
                                               n * n * sizeof(double));
    double *cluster_sum = (double *)malloc(k * sizeof(double));
    if (!cid || !counts || !D || !cluster_sum) {
        free(uniq);
        free(cid);
        free(counts);
        crater_aligned_free(D);
        free(cluster_sum);
        return 0.0;
    }
    for (size_t i = 0u; i < n; ++i) {
        size_t lo = 0u, hi = k;
        while (lo < hi) {
            size_t mid = lo + (hi - lo) / 2u;
            if (uniq[mid] < labels[i]) {
                lo = mid + 1u;
            } else {
                hi = mid;
            }
        }
        cid[i] = lo;
        counts[lo]++;
    }
    crater_pairwise_sq_dists(X->data, n, X->stride, X->data, n, X->stride,
                             X->n_cols, D, n);
    double sil_sum = 0.0;
    for (size_t i = 0u; i < n; ++i) {
        if (counts[cid[i]] <= 1u) {
            continue;
        }
        memset(cluster_sum, 0, k * sizeof(double));
        const double *drow = D + i * n;
        for (size_t j = 0u; j < n; ++j) {
            if (i != j) {
                cluster_sum[cid[j]] += sqrt(drow[j]);
            }
        }
        double a = cluster_sum[cid[i]] / (double)(counts[cid[i]] - 1u);
        double b = DBL_MAX;
        for (size_t c = 0u; c < k; ++c) {
            if (c != cid[i] && counts[c] > 0u) {
                double mean_d = cluster_sum[c] / (double)counts[c];
                if (mean_d < b) {
                    b = mean_d;
                }
            }
        }
        double denom = a > b ? a : b;
        if (denom > 0.0) {
            sil_sum += (b - a) / denom;
        }
    }
    free(uniq);
    free(cid);
    free(counts);
    crater_aligned_free(D);
    free(cluster_sum);
    return sil_sum / (double)n;
}

static double comb2(double v) {
    return v * (v - 1.0) * 0.5;
}

double crater_adjusted_rand_score(const int64_t *labels_true,
                                  const int64_t *labels_pred, size_t n) {
    if (!labels_true || !labels_pred || n < 2u) {
        return 1.0;
    }
    int64_t *ut = (int64_t *)malloc(n * sizeof(int64_t));
    int64_t *up = (int64_t *)malloc(n * sizeof(int64_t));
    if (!ut || !up) {
        free(ut);
        free(up);
        return 0.0;
    }
    memcpy(ut, labels_true, n * sizeof(int64_t));
    memcpy(up, labels_pred, n * sizeof(int64_t));
    qsort(ut, n, sizeof(int64_t), cmp_i64_m);
    qsort(up, n, sizeof(int64_t), cmp_i64_m);
    size_t kt = 1u, kp = 1u;
    for (size_t i = 1u; i < n; ++i) {
        if (ut[i] != ut[kt - 1u]) {
            ut[kt++] = ut[i];
        }
        if (up[i] != up[kp - 1u]) {
            up[kp++] = up[i];
        }
    }
    size_t *cont = (size_t *)calloc(kt * kp, sizeof(size_t));
    size_t *a_sum = (size_t *)calloc(kt, sizeof(size_t));
    size_t *b_sum = (size_t *)calloc(kp, sizeof(size_t));
    if (!cont || !a_sum || !b_sum) {
        free(ut);
        free(up);
        free(cont);
        free(a_sum);
        free(b_sum);
        return 0.0;
    }
    for (size_t i = 0u; i < n; ++i) {
        size_t r = 0u, hi = kt;
        while (r < hi) {
            size_t mid = r + (hi - r) / 2u;
            if (ut[mid] < labels_true[i]) {
                r = mid + 1u;
            } else {
                hi = mid;
            }
        }
        size_t c = 0u;
        hi = kp;
        while (c < hi) {
            size_t mid = c + (hi - c) / 2u;
            if (up[mid] < labels_pred[i]) {
                c = mid + 1u;
            } else {
                hi = mid;
            }
        }
        cont[r * kp + c]++;
        a_sum[r]++;
        b_sum[c]++;
    }
    double sum_comb_c = 0.0, sum_comb_a = 0.0, sum_comb_b = 0.0;
    for (size_t i = 0u; i < kt * kp; ++i) {
        sum_comb_c += comb2((double)cont[i]);
    }
    for (size_t i = 0u; i < kt; ++i) {
        sum_comb_a += comb2((double)a_sum[i]);
    }
    for (size_t i = 0u; i < kp; ++i) {
        sum_comb_b += comb2((double)b_sum[i]);
    }
    free(ut);
    free(up);
    free(cont);
    free(a_sum);
    free(b_sum);

    double total_comb = comb2((double)n);
    double expected = (sum_comb_a * sum_comb_b) / total_comb;
    double max_idx = 0.5 * (sum_comb_a + sum_comb_b);
    double denom = max_idx - expected;
    if (denom == 0.0) {
        return 1.0;
    }
    return (sum_comb_c - expected) / denom;
}

CraterStatus crater_permutation_importance(
    const void *model, const CraterMatrixView *X, const void *y,
    CraterScoreFn score_fn, void *user_ctx, size_t n_repeats, uint64_t seed,
    double *importances_mean_out, double *importances_std_out) {
    if (!model || !X || !X->data || !score_fn || !importances_mean_out ||
        X->n_rows < 2u || X->n_cols == 0u) {
        return crater_set_last_error(
            CRATER_ERR_INVALID_ARG,
            "crater_permutation_importance: invalid arguments");
    }
    if (n_repeats == 0u) {
        n_repeats = 5u;
    }
    size_t n = X->n_rows, d = X->n_cols;
    CraterMatrix X_work;
    CraterStatus st = crater_matrix_clone(X, &X_work);
    if (st != CRATER_OK) {
        return st;
    }
    double *orig_col = (double *)malloc(n * sizeof(double));
    size_t *perm = (size_t *)malloc(n * sizeof(size_t));
    double *drops = (double *)malloc(n_repeats * sizeof(double));
    if (!orig_col || !perm || !drops) {
        free(orig_col);
        free(perm);
        free(drops);
        crater_matrix_destroy(&X_work);
        return CRATER_ERR_OOM;
    }

    CraterMatrixView wv = crater_matrix_as_view(&X_work);
    double baseline = score_fn(model, &wv, y, user_ctx);

    CraterRng rng;
    crater_rng_seed(&rng, seed);
    for (size_t f = 0u; f < d; ++f) {
        for (size_t i = 0u; i < n; ++i) {
            orig_col[i] = X_work.data[i * X_work.stride + f];
            perm[i] = i;
        }
        double sum = 0.0;
        for (size_t rep = 0u; rep < n_repeats; ++rep) {
            crater_rng_shuffle_size(&rng, perm, n);
            for (size_t i = 0u; i < n; ++i) {
                X_work.data[i * X_work.stride + f] = orig_col[perm[i]];
            }
            double sc = score_fn(model, &wv, y, user_ctx);
            drops[rep] = baseline - sc;
            sum += drops[rep];
        }
        /* Restore original column before moving to next feature */
        for (size_t i = 0u; i < n; ++i) {
            X_work.data[i * X_work.stride + f] = orig_col[i];
        }
        double mean = sum / (double)n_repeats;
        importances_mean_out[f] = mean;
        if (importances_std_out) {
            double v = 0.0;
            for (size_t rep = 0u; rep < n_repeats; ++rep) {
                double diff = drops[rep] - mean;
                v += diff * diff;
            }
            importances_std_out[f] = sqrt(v / (double)n_repeats);
        }
    }

    free(orig_col);
    free(perm);
    free(drops);
    crater_matrix_destroy(&X_work);
    return CRATER_OK;
}
