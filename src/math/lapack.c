#include "crater/math.h"

#include <float.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>

#if defined(CRATER_HAVE_LAPACKE)
#include <lapacke.h>
#endif

#if !defined(CRATER_HAVE_LAPACKE)
static inline double hypot_safe(double a, double b) {
    double aa = fabs(a);
    double bb = fabs(b);
    if (aa > bb) {
        double r = bb / aa;
        return aa * sqrt(1.0 + r * r);
    }
    if (bb == 0.0) {
        return 0.0;
    }
    double r = aa / bb;
    return bb * sqrt(1.0 + r * r);
}

static inline double copysign_nonzero(double mag, double sgn) {
    return sgn >= 0.0 ? fabs(mag) : -fabs(mag);
}

/* =========================================================================
 * Cholesky Factorization (Lower triangular L: A = L * L^T) & Triangular Solve
 * ========================================================================= */

static CraterStatus dpotrf_unblocked(size_t n, double *A, size_t lda) {
    for (size_t j = 0u; j < n; ++j) {
        double *row_j = A + j * lda;
        double sum = row_j[j] - crater_ddot(j, row_j, row_j);
        if (!(sum > 0.0) || isnan(sum)) {
            return CRATER_ERR_NUMERICAL;
        }
        double diag = sqrt(sum);
        row_j[j] = diag;
        double inv_diag = 1.0 / diag;
        for (size_t i = j + 1u; i < n; ++i) {
            double *row_i = A + i * lda;
            double s = row_i[j] - crater_ddot(j, row_i, row_j);
            row_i[j] = s * inv_diag;
        }
    }
    return CRATER_OK;
}
#endif

CraterStatus crater_dpotrf(size_t n, double *A, size_t lda) {
    if (n == 0u) {
        return CRATER_OK;
    }
    if (!A || lda < n) {
        return CRATER_ERR_INVALID_ARG;
    }
#if defined(CRATER_HAVE_LAPACKE)
    int info = LAPACKE_dpotrf(LAPACK_ROW_MAJOR, 'L', (lapack_int)n, A,
                              (lapack_int)lda);
    return info == 0 ? CRATER_OK : CRATER_ERR_NUMERICAL;
#else
    const size_t NB = 64u;
    if (n <= NB) {
        return dpotrf_unblocked(n, A, lda);
    }
    for (size_t j = 0u; j < n; j += NB) {
        size_t jb = (j + NB <= n) ? NB : (n - j);
        CraterStatus st = dpotrf_unblocked(jb, A + j * lda + j, lda);
        if (st != CRATER_OK) {
            return st;
        }
        size_t rem = n - (j + jb);
        if (rem > 0u) {
            /* Solve L21 * L11^T = A21 -> L21 = A21 * L11^{-T} */
            double *L11 = A + j * lda + j;
            double *A21 = A + (j + jb) * lda + j;
            for (size_t r = 0u; r < rem; ++r) {
                double *row = A21 + r * lda;
                for (size_t k = 0u; k < jb; ++k) {
                    double s = row[k] - crater_ddot(k, row, L11 + k * lda);
                    row[k] = s / L11[k * lda + k];
                }
            }
            /* Update trailing matrix A22 -= L21 * L21^T (only lower needed, dsyrk fills sym) */
            double *A22 = A + (j + jb) * lda + (j + jb);
            crater_dsyrk(false, rem, jb, -1.0, A21, lda, 1.0, A22, lda);
        }
    }
    return CRATER_OK;
#endif
}

CraterStatus crater_dpotrs(size_t n, size_t nrhs, const double *L, size_t ldl,
                           double *B, size_t ldb) {
    if (n == 0u || nrhs == 0u) {
        return CRATER_OK;
    }
    if (!L || !B || ldl < n || ldb < nrhs) {
        return CRATER_ERR_INVALID_ARG;
    }
#if defined(CRATER_HAVE_LAPACKE)
    int info = LAPACKE_dpotrs(LAPACK_ROW_MAJOR, 'L', (lapack_int)n,
                              (lapack_int)nrhs, L, (lapack_int)ldl, B,
                              (lapack_int)ldb);
    return info == 0 ? CRATER_OK : CRATER_ERR_NUMERICAL;
#else
    if (nrhs == 1u) {
        /* Fast vector path */
        for (size_t i = 0u; i < n; ++i) {
            double s = B[i * ldb] - crater_ddot(i, L + i * ldl, B);
            B[i * ldb] = s / L[i * ldl + i];
        }
        for (size_t idx = n; idx > 0u; --idx) {
            size_t i = idx - 1u;
            double sum = B[i * ldb];
            for (size_t k = i + 1u; k < n; ++k) {
                sum -= L[k * ldl + i] * B[k * ldb];
            }
            B[i * ldb] = sum / L[i * ldl + i];
        }
        return CRATER_OK;
    }

    /* Multi-RHS: forward solve L * Y = B */
    for (size_t i = 0u; i < n; ++i) {
        const double *row_l = L + i * ldl;
        double *row_b = B + i * ldb;
        for (size_t k = 0u; k < i; ++k) {
            double lik = row_l[k];
            if (lik != 0.0) {
                crater_daxpy(nrhs, -lik, B + k * ldb, row_b);
            }
        }
        crater_dscal(nrhs, 1.0 / row_l[i], row_b);
    }
    /* Backward solve L^T * X = Y */
    for (size_t idx = n; idx > 0u; --idx) {
        size_t i = idx - 1u;
        double *row_b = B + i * ldb;
        for (size_t k = i + 1u; k < n; ++k) {
            double lki = L[k * ldl + i];
            if (lki != 0.0) {
                crater_daxpy(nrhs, -lki, B + k * ldb, row_b);
            }
        }
        crater_dscal(nrhs, 1.0 / L[i * ldl + i], row_b);
    }
    return CRATER_OK;
#endif
}

CraterStatus crater_solve_spd(size_t n, const double *A, size_t lda,
                              const double *b, double *x) {
    if (n == 0u) {
        return CRATER_OK;
    }
    if (!A || !b || !x || lda < n) {
        return CRATER_ERR_INVALID_ARG;
    }
    double *L = (double *)crater_aligned_alloc(CRATER_SIMD_ALIGN,
                                               n * n * sizeof(double));
    if (!L) {
        return CRATER_ERR_OOM;
    }
    for (size_t i = 0u; i < n; ++i) {
        memcpy(L + i * n, A + i * lda, n * sizeof(double));
    }
    CraterStatus st = crater_dpotrf(n, L, n);
    if (st == CRATER_OK) {
        memcpy(x, b, n * sizeof(double));
        st = crater_dpotrs(n, 1u, L, n, x, 1u);
    }
    crater_aligned_free(L);
    return st;
}

/* =========================================================================
 * Symmetric Eigendecomposition (Householder tridiagonalization + QL shifts)
 * ========================================================================= */

#if !defined(CRATER_HAVE_LAPACKE)
static void sort_eigen_desc(size_t n, double *w, double *V) {
    for (size_t i = 0u; i < n; ++i) {
        size_t max_idx = i;
        double max_val = w[i];
        for (size_t j = i + 1u; j < n; ++j) {
            if (w[j] > max_val) {
                max_val = w[j];
                max_idx = j;
            }
        }
        if (max_idx != i) {
            w[max_idx] = w[i];
            w[i] = max_val;
            for (size_t r = 0u; r < n; ++r) {
                double tmp = V[r * n + i];
                V[r * n + i] = V[r * n + max_idx];
                V[r * n + max_idx] = tmp;
            }
        }
    }
}
#endif

CraterStatus crater_dsyev_desc(size_t n, const double *A, size_t lda,
                               double *w, double *V) {
    if (n == 0u) {
        return CRATER_OK;
    }
    if (!A || !w || !V || lda < n) {
        return CRATER_ERR_INVALID_ARG;
    }
    if (n == 1u) {
        w[0] = A[0];
        V[0] = 1.0;
        return CRATER_OK;
    }
#if defined(CRATER_HAVE_LAPACKE)
    for (size_t i = 0u; i < n; ++i) {
        memcpy(V + i * n, A + i * lda, n * sizeof(double));
    }
    int info = LAPACKE_dsyevd(LAPACK_ROW_MAJOR, 'V', 'L', (lapack_int)n, V,
                              (lapack_int)n, w);
    if (info != 0) {
        return CRATER_ERR_NUMERICAL;
    }
    /* LAPACKE returns ascending eigenvalues; reverse to descending */
    for (size_t i = 0u; i < n / 2u; ++i) {
        size_t j = n - 1u - i;
        double tw = w[i];
        w[i] = w[j];
        w[j] = tw;
        for (size_t r = 0u; r < n; ++r) {
            double tv = V[r * n + i];
            V[r * n + i] = V[r * n + j];
            V[r * n + j] = tv;
        }
    }
    return CRATER_OK;
#else
    double *e = (double *)calloc(n, sizeof(double));
    if (!e) {
        return CRATER_ERR_OOM;
    }
    /* Copy symmetric A into V (row-major n x n) */
    for (size_t i = 0u; i < n; ++i) {
        for (size_t j = 0u; j <= i; ++j) {
            double v = A[i * lda + j];
            V[i * n + j] = v;
            V[j * n + i] = v;
        }
    }

    /* Householder reduction to tridiagonal form (tred2) */
    for (size_t i = n - 1u; i >= 1u; --i) {
        size_t l = i - 1u;
        double h = 0.0;
        double scale = 0.0;
        if (l > 0u) {
            for (size_t k = 0u; k <= l; ++k) {
                scale += fabs(V[i * n + k]);
            }
            if (scale == 0.0) {
                e[i] = V[i * n + l];
            } else {
                double inv_scale = 1.0 / scale;
                for (size_t k = 0u; k <= l; ++k) {
                    V[i * n + k] *= inv_scale;
                    h += V[i * n + k] * V[i * n + k];
                }
                double f = V[i * n + l];
                double g = (f >= 0.0) ? -sqrt(h) : sqrt(h);
                e[i] = scale * g;
                h -= f * g;
                V[i * n + l] = f - g;
                f = 0.0;
                for (size_t j = 0u; j <= l; ++j) {
                    V[j * n + i] = V[i * n + j] / h;
                    g = 0.0;
                    for (size_t k = 0u; k <= j; ++k) {
                        g += V[j * n + k] * V[i * n + k];
                    }
                    for (size_t k = j + 1u; k <= l; ++k) {
                        g += V[k * n + j] * V[i * n + k];
                    }
                    e[j] = g / h;
                    f += e[j] * V[i * n + j];
                }
                double hh = f / (h + h);
                for (size_t j = 0u; j <= l; ++j) {
                    f = V[i * n + j];
                    g = e[j] - hh * f;
                    e[j] = g;
                    for (size_t k = 0u; k <= j; ++k) {
                        V[j * n + k] -= (f * e[k] + g * V[i * n + k]);
                    }
                }
            }
        } else {
            e[i] = V[i * n + l];
        }
        w[i] = h;
    }
    w[0] = 0.0;
    e[0] = 0.0;

    /* Accumulate orthogonal transformations */
    for (size_t i = 0u; i < n; ++i) {
        if (w[i] != 0.0) {
            for (size_t j = 0u; j < i; ++j) {
                double g = 0.0;
                for (size_t k = 0u; k < i; ++k) {
                    g += V[i * n + k] * V[k * n + j];
                }
                for (size_t k = 0u; k < i; ++k) {
                    V[k * n + j] -= g * V[k * n + i];
                }
            }
        }
        w[i] = V[i * n + i];
        V[i * n + i] = 1.0;
        for (size_t j = 0u; j < i; ++j) {
            V[j * n + i] = 0.0;
            V[i * n + j] = 0.0;
        }
    }

    /* Implicit QL algorithm with Wilkinson shifts (tql2) */
    for (size_t i = 1u; i < n; ++i) {
        e[i - 1u] = e[i];
    }
    e[n - 1u] = 0.0;

    CraterStatus status = CRATER_OK;
    for (size_t l = 0u; l < n; ++l) {
        int iter = 0;
        size_t m = l;
        do {
            for (m = l; m < n - 1u; ++m) {
                double dd = fabs(w[m]) + fabs(w[m + 1u]);
                if (fabs(e[m]) <= DBL_EPSILON * dd) {
                    break;
                }
            }
            if (m != l) {
                if (++iter > 100) {
                    status = CRATER_ERR_NUMERICAL;
                    break;
                }
                double g = (w[l + 1u] - w[l]) / (2.0 * e[l]);
                double r = hypot_safe(g, 1.0);
                g = w[m] - w[l] + e[l] / (g + copysign_nonzero(r, g));
                double s = 1.0;
                double c = 1.0;
                double p = 0.0;
                size_t i = m;
                while (i > l) {
                    --i;
                    double f = s * e[i];
                    double b = c * e[i];
                    r = hypot_safe(f, g);
                    e[i + 1u] = r;
                    if (r == 0.0) {
                        w[i + 1u] -= p;
                        e[m] = 0.0;
                        break;
                    }
                    s = f / r;
                    c = g / r;
                    g = w[i + 1u] - p;
                    r = (w[i] - g) * s + 2.0 * c * b;
                    p = s * r;
                    w[i + 1u] = g + p;
                    g = c * r - b;
                    for (size_t k = 0u; k < n; ++k) {
                        double fk = V[k * n + i + 1u];
                        double vk = V[k * n + i];
                        V[k * n + i + 1u] = s * vk + c * fk;
                        V[k * n + i] = c * vk - s * fk;
                    }
                }
                if (r == 0.0 && i >= l) {
                    continue;
                }
                w[l] -= p;
                e[l] = g;
                e[m] = 0.0;
            }
        } while (m != l);
        if (status != CRATER_OK) {
            break;
        }
    }

    free(e);
    if (status == CRATER_OK) {
        sort_eigen_desc(n, w, V);
    }
    return status;
#endif
}

/* =========================================================================
 * Thin SVD (Golub-Kahan Householder bidiagonalization + implicit QR SVD)
 * Handles m >= n natively; transposes internally when m < n.
 * ========================================================================= */

#if !defined(CRATER_HAVE_LAPACKE)
static CraterStatus svd_tall_or_square(size_t m, size_t n, const double *A,
                                       size_t lda, double *U_out, double *S_out,
                                       double *Vt_out) {
    /* m >= n guaranteed here */
    double *U = (double *)crater_aligned_alloc(CRATER_SIMD_ALIGN,
                                               m * n * sizeof(double));
    double *V = (double *)crater_aligned_alloc(CRATER_SIMD_ALIGN,
                                               n * n * sizeof(double));
    double *rv1 = (double *)calloc(n, sizeof(double));
    if (!U || !V || !rv1) {
        crater_aligned_free(U);
        crater_aligned_free(V);
        free(rv1);
        return CRATER_ERR_OOM;
    }
    for (size_t i = 0u; i < m; ++i) {
        memcpy(U + i * n, A + i * lda, n * sizeof(double));
    }

    double g = 0.0, scale = 0.0, anorm = 0.0;
    for (size_t i = 0u; i < n; ++i) {
        size_t l = i + 1u;
        rv1[i] = scale * g;
        g = 0.0;
        scale = 0.0;
        double s = 0.0;
        if (i < m) {
            for (size_t k = i; k < m; ++k) {
                scale += fabs(U[k * n + i]);
            }
            if (scale != 0.0) {
                double inv_s = 1.0 / scale;
                for (size_t k = i; k < m; ++k) {
                    U[k * n + i] *= inv_s;
                    s += U[k * n + i] * U[k * n + i];
                }
                double f = U[i * n + i];
                g = -copysign_nonzero(sqrt(s), f);
                double h = f * g - s;
                U[i * n + i] = f - g;
                for (size_t j = l; j < n; ++j) {
                    double dot = 0.0;
                    for (size_t k = i; k < m; ++k) {
                        dot += U[k * n + i] * U[k * n + j];
                    }
                    double fac = dot / h;
                    for (size_t k = i; k < m; ++k) {
                        U[k * n + j] += fac * U[k * n + i];
                    }
                }
                for (size_t k = i; k < m; ++k) {
                    U[k * n + i] *= scale;
                }
            }
        }
        S_out[i] = scale * g;
        g = 0.0;
        scale = 0.0;
        s = 0.0;
        if (i < m && i != n - 1u) {
            for (size_t k = l; k < n; ++k) {
                scale += fabs(U[i * n + k]);
            }
            if (scale != 0.0) {
                double inv_s = 1.0 / scale;
                for (size_t k = l; k < n; ++k) {
                    U[i * n + k] *= inv_s;
                    s += U[i * n + k] * U[i * n + k];
                }
                double f = U[i * n + l];
                g = -copysign_nonzero(sqrt(s), f);
                double h = f * g - s;
                U[i * n + l] = f - g;
                for (size_t k = l; k < n; ++k) {
                    rv1[k] = U[i * n + k] / h;
                }
                for (size_t j = l; j < m; ++j) {
                    double dot = 0.0;
                    for (size_t k = l; k < n; ++k) {
                        dot += U[j * n + k] * U[i * n + k];
                    }
                    for (size_t k = l; k < n; ++k) {
                        U[j * n + k] += dot * rv1[k];
                    }
                }
                for (size_t k = l; k < n; ++k) {
                    U[i * n + k] *= scale;
                }
            }
        }
        double cand = fabs(S_out[i]) + fabs(rv1[i]);
        if (cand > anorm) {
            anorm = cand;
        }
    }

    /* Accumulation of right-hand transformations into V */
    size_t l = n;
    for (size_t idx = n; idx > 0u; --idx) {
        size_t i = idx - 1u;
        if (i < n - 1u) {
            if (g != 0.0) {
                for (size_t j = l; j < n; ++j) {
                    V[j * n + i] = (U[i * n + j] / U[i * n + l]) / g;
                }
                for (size_t j = l; j < n; ++j) {
                    double s = 0.0;
                    for (size_t k = l; k < n; ++k) {
                        s += U[i * n + k] * V[k * n + j];
                    }
                    for (size_t k = l; k < n; ++k) {
                        V[k * n + j] += s * V[k * n + i];
                    }
                }
            }
            for (size_t j = l; j < n; ++j) {
                V[i * n + j] = 0.0;
                V[j * n + i] = 0.0;
            }
        }
        V[i * n + i] = 1.0;
        g = rv1[i];
        l = i;
    }

    /* Accumulation of left-hand transformations into U */
    for (size_t idx = n; idx > 0u; --idx) {
        size_t i = idx - 1u;
        size_t l2 = i + 1u;
        double gi = S_out[i];
        for (size_t j = l2; j < n; ++j) {
            U[i * n + j] = 0.0;
        }
        if (gi != 0.0) {
            double inv_g = 1.0 / gi;
            for (size_t j = l2; j < n; ++j) {
                double s = 0.0;
                for (size_t k = l2; k < m; ++k) {
                    s += U[k * n + i] * U[k * n + j];
                }
                double f = (s / U[i * n + i]) * inv_g;
                for (size_t k = i; k < m; ++k) {
                    U[k * n + j] += f * U[k * n + i];
                }
            }
            for (size_t j = i; j < m; ++j) {
                U[j * n + i] *= inv_g;
            }
        } else {
            for (size_t j = i; j < m; ++j) {
                U[j * n + i] = 0.0;
            }
        }
        U[i * n + i] += 1.0;
    }

    /* Diagonalization of the bidiagonal form (Golub-Kahan QR) */
    const double eps = DBL_EPSILON;
    CraterStatus status = CRATER_OK;
    for (size_t k_idx = n; k_idx > 0u; --k_idx) {
        size_t k = k_idx - 1u;
        bool converged = false;
        for (int its = 0; its < 100; ++its) {
            bool flag = true;
            size_t l_split = 0u;
            size_t nm = 0u;
            for (size_t ll = k + 1u; ll > 0u; --ll) {
                l_split = ll - 1u;
                nm = l_split > 0u ? (l_split - 1u) : 0u;
                if (l_split == 0u || fabs(rv1[l_split]) <= eps * anorm) {
                    rv1[l_split] = 0.0;
                    flag = false;
                    break;
                }
                if (fabs(S_out[nm]) <= eps * anorm) {
                    break;
                }
            }
            if (flag) {
                double c = 0.0;
                double s = 1.0;
                for (size_t i = l_split; i <= k; ++i) {
                    double f = s * rv1[i];
                    rv1[i] = c * rv1[i];
                    if (fabs(f) <= eps * anorm) {
                        break;
                    }
                    double gi = S_out[i];
                    double h = hypot_safe(f, gi);
                    S_out[i] = h;
                    h = 1.0 / h;
                    c = gi * h;
                    s = -f * h;
                    for (size_t j = 0u; j < m; ++j) {
                        double y = U[j * n + nm];
                        double z = U[j * n + i];
                        U[j * n + nm] = y * c + z * s;
                        U[j * n + i] = z * c - y * s;
                    }
                }
            }
            double z = S_out[k];
            if (l_split == k) {
                if (z < 0.0) {
                    S_out[k] = -z;
                    for (size_t j = 0u; j < n; ++j) {
                        V[j * n + k] = -V[j * n + k];
                    }
                }
                converged = true;
                break;
            }
            double x = S_out[l_split];
            nm = k - 1u;
            double y = S_out[nm];
            double gn = rv1[nm];
            double h = rv1[k];
            double f = ((y - z) * (y + z) + (gn - h) * (gn + h)) / (2.0 * h * y);
            double gg = hypot_safe(f, 1.0);
            f = ((x - z) * (x + z) + h * ((y / (f + copysign_nonzero(gg, f))) - h)) / x;
            double c = 1.0;
            double s = 1.0;
            for (size_t j = l_split; j <= nm; ++j) {
                size_t i = j + 1u;
                gn = rv1[i];
                y = S_out[i];
                h = s * gn;
                gn = c * gn;
                z = hypot_safe(f, h);
                rv1[j] = z;
                c = f / z;
                s = h / z;
                f = x * c + gn * s;
                gn = gn * c - x * s;
                h = y * s;
                y *= c;
                for (size_t jj = 0u; jj < n; ++jj) {
                    double vx = V[jj * n + j];
                    double vz = V[jj * n + i];
                    V[jj * n + j] = vx * c + vz * s;
                    V[jj * n + i] = vz * c - vx * s;
                }
                z = hypot_safe(f, h);
                S_out[j] = z;
                if (z != 0.0) {
                    double inv_z = 1.0 / z;
                    c = f * inv_z;
                    s = h * inv_z;
                }
                f = c * gn + s * y;
                x = c * y - s * gn;
                for (size_t jj = 0u; jj < m; ++jj) {
                    double uy = U[jj * n + j];
                    double uz = U[jj * n + i];
                    U[jj * n + j] = uy * c + uz * s;
                    U[jj * n + i] = uz * c - uy * s;
                }
            }
            rv1[l_split] = 0.0;
            rv1[k] = f;
            S_out[k] = x;
        }
        if (!converged) {
            status = CRATER_ERR_NUMERICAL;
            break;
        }
    }

    if (status == CRATER_OK) {
        /* Sort singular values descending and permute columns of U and V */
        for (size_t i = 0u; i < n; ++i) {
            size_t best = i;
            double best_v = S_out[i];
            for (size_t j = i + 1u; j < n; ++j) {
                if (S_out[j] > best_v) {
                    best_v = S_out[j];
                    best = j;
                }
            }
            if (best != i) {
                S_out[best] = S_out[i];
                S_out[i] = best_v;
                for (size_t r = 0u; r < m; ++r) {
                    double tmp = U[r * n + i];
                    U[r * n + i] = U[r * n + best];
                    U[r * n + best] = tmp;
                }
                for (size_t r = 0u; r < n; ++r) {
                    double tmp = V[r * n + i];
                    V[r * n + i] = V[r * n + best];
                    V[r * n + best] = tmp;
                }
            }
        }
        if (U_out) {
            memcpy(U_out, U, m * n * sizeof(double));
        }
        if (Vt_out) {
            for (size_t r = 0u; r < n; ++r) {
                for (size_t c = 0u; c < n; ++c) {
                    Vt_out[c * n + r] = V[r * n + c];
                }
            }
        }
    }

    crater_aligned_free(U);
    crater_aligned_free(V);
    free(rv1);
    return status;
}
#endif

CraterStatus crater_dgesvd_thin(size_t m, size_t n, const double *A, size_t lda,
                                double *U, double *S, double *Vt) {
    if (m == 0u || n == 0u) {
        return CRATER_OK;
    }
    if (!A || !S || lda < n) {
        return CRATER_ERR_INVALID_ARG;
    }
    size_t k = m < n ? m : n;
#if defined(CRATER_HAVE_LAPACKE)
    double *A_copy = (double *)crater_aligned_alloc(CRATER_SIMD_ALIGN,
                                                    m * n * sizeof(double));
    double *U_tmp = U ? U
                      : (double *)crater_aligned_alloc(CRATER_SIMD_ALIGN,
                                                       m * k * sizeof(double));
    double *Vt_tmp = Vt ? Vt
                        : (double *)crater_aligned_alloc(CRATER_SIMD_ALIGN,
                                                         k * n * sizeof(double));
    if (!A_copy || !U_tmp || !Vt_tmp) {
        crater_aligned_free(A_copy);
        if (!U) {
            crater_aligned_free(U_tmp);
        }
        if (!Vt) {
            crater_aligned_free(Vt_tmp);
        }
        return CRATER_ERR_OOM;
    }
    for (size_t i = 0u; i < m; ++i) {
        memcpy(A_copy + i * n, A + i * lda, n * sizeof(double));
    }
    int info = LAPACKE_dgesdd(LAPACK_ROW_MAJOR, 'S', (lapack_int)m,
                              (lapack_int)n, A_copy, (lapack_int)n, S, U_tmp,
                              (lapack_int)k, Vt_tmp, (lapack_int)n);
    crater_aligned_free(A_copy);
    if (!U) {
        crater_aligned_free(U_tmp);
    }
    if (!Vt) {
        crater_aligned_free(Vt_tmp);
    }
    return info == 0 ? CRATER_OK : CRATER_ERR_NUMERICAL;
#else
    if (m >= n) {
        return svd_tall_or_square(m, n, A, lda, U, S, Vt);
    }
    /* m < n: compute SVD of A^T (n x m) => A^T = U_t * diag(S) * Vt_t
     * Then A = (Vt_t)^T * diag(S) * (U_t)^T */
    double *At = (double *)crater_aligned_alloc(CRATER_SIMD_ALIGN,
                                                n * m * sizeof(double));
    double *Ut = Vt ? (double *)crater_aligned_alloc(CRATER_SIMD_ALIGN,
                                                     n * k * sizeof(double))
                    : NULL;
    double *Vtt = U ? (double *)crater_aligned_alloc(CRATER_SIMD_ALIGN,
                                                     k * m * sizeof(double))
                    : NULL;
    if (!At || (Vt && !Ut) || (U && !Vtt)) {
        crater_aligned_free(At);
        crater_aligned_free(Ut);
        crater_aligned_free(Vtt);
        return CRATER_ERR_OOM;
    }
    for (size_t i = 0u; i < m; ++i) {
        for (size_t j = 0u; j < n; ++j) {
            At[j * m + i] = A[i * lda + j];
        }
    }
    CraterStatus st = svd_tall_or_square(n, m, At, m, Ut, S, Vtt);
    if (st == CRATER_OK) {
        if (U) {
            for (size_t r = 0u; r < m; ++r) {
                for (size_t c = 0u; c < k; ++c) {
                    U[r * k + c] = Vtt[c * m + r];
                }
            }
        }
        if (Vt) {
            for (size_t r = 0u; r < k; ++r) {
                for (size_t c = 0u; c < n; ++c) {
                    Vt[r * n + c] = Ut[c * k + r];
                }
            }
        }
    }
    crater_aligned_free(At);
    crater_aligned_free(Ut);
    crater_aligned_free(Vtt);
    return st;
#endif
}

/* In-place modified Gram-Schmidt with re-orthogonalization (m x k, m >= k). */
static void orthonormalize_columns(size_t m, size_t k, double *Q) {
    /* Transpose to column-contiguous for fast AVX2 dot/axpy */
    double *Qt = (double *)crater_aligned_alloc(CRATER_SIMD_ALIGN,
                                                k * m * sizeof(double));
    if (!Qt) {
        /* Fallback un-transposed */
        for (size_t j = 0u; j < k; ++j) {
            for (int pass = 0; pass < 2; ++pass) {
                for (size_t i = 0u; i < j; ++i) {
                    double dot = 0.0;
                    for (size_t r = 0u; r < m; ++r) {
                        dot += Q[r * k + i] * Q[r * k + j];
                    }
                    for (size_t r = 0u; r < m; ++r) {
                        Q[r * k + j] -= dot * Q[r * k + i];
                    }
                }
            }
            double norm = 0.0;
            for (size_t r = 0u; r < m; ++r) {
                norm += Q[r * k + j] * Q[r * k + j];
            }
            norm = sqrt(norm);
            if (norm > 1e-15) {
                double inv = 1.0 / norm;
                for (size_t r = 0u; r < m; ++r) {
                    Q[r * k + j] *= inv;
                }
            }
        }
        return;
    }
    for (size_t r = 0u; r < m; ++r) {
        for (size_t c = 0u; c < k; ++c) {
            Qt[c * m + r] = Q[r * k + c];
        }
    }
    for (size_t j = 0u; j < k; ++j) {
        double *qj = Qt + j * m;
        for (int pass = 0; pass < 2; ++pass) {
            for (size_t i = 0u; i < j; ++i) {
                const double *qi = Qt + i * m;
                double dot = crater_ddot(m, qi, qj);
                crater_daxpy(m, -dot, qi, qj);
            }
        }
        double norm = sqrt(crater_dnrm2_sq(m, qj));
        if (norm > 1e-15) {
            crater_dscal(m, 1.0 / norm, qj);
        } else {
            memset(qj, 0, m * sizeof(double));
        }
    }
    for (size_t r = 0u; r < m; ++r) {
        for (size_t c = 0u; c < k; ++c) {
            Q[r * k + c] = Qt[c * m + r];
        }
    }
    crater_aligned_free(Qt);
}

CraterStatus crater_rsvd(size_t m, size_t n, const double *A, size_t lda,
                         size_t rank, size_t n_oversamples, size_t n_power_iter,
                         uint64_t seed, double *U, double *S, double *Vt) {
    if (m == 0u || n == 0u || rank == 0u) {
        return CRATER_ERR_INVALID_ARG;
    }
    size_t min_mn = m < n ? m : n;
    if (rank > min_mn) {
        rank = min_mn;
    }
    size_t l = rank + n_oversamples;
    if (l > min_mn) {
        l = min_mn;
    }
    /* If l is close to min_mn, exact SVD is just as fast and more accurate */
    if (l * 4u >= min_mn * 3u && min_mn <= 128u) {
        double *U_full = U ? (double *)crater_aligned_alloc(
                                 CRATER_SIMD_ALIGN, m * min_mn * sizeof(double))
                           : NULL;
        double *S_full = (double *)crater_aligned_alloc(
            CRATER_SIMD_ALIGN, min_mn * sizeof(double));
        double *Vt_full = Vt ? (double *)crater_aligned_alloc(
                                   CRATER_SIMD_ALIGN, min_mn * n * sizeof(double))
                             : NULL;
        if (!S_full || (U && !U_full) || (Vt && !Vt_full)) {
            crater_aligned_free(U_full);
            crater_aligned_free(S_full);
            crater_aligned_free(Vt_full);
            return CRATER_ERR_OOM;
        }
        CraterStatus st = crater_dgesvd_thin(m, n, A, lda, U_full, S_full, Vt_full);
        if (st == CRATER_OK) {
            memcpy(S, S_full, rank * sizeof(double));
            if (U) {
                for (size_t r = 0u; r < m; ++r) {
                    memcpy(U + r * rank, U_full + r * min_mn, rank * sizeof(double));
                }
            }
            if (Vt) {
                memcpy(Vt, Vt_full, rank * n * sizeof(double));
            }
        }
        crater_aligned_free(U_full);
        crater_aligned_free(S_full);
        crater_aligned_free(Vt_full);
        return st;
    }

    double *Omega =
        (double *)crater_aligned_alloc(CRATER_SIMD_ALIGN, n * l * sizeof(double));
    double *Q =
        (double *)crater_aligned_alloc(CRATER_SIMD_ALIGN, m * l * sizeof(double));
    double *Z =
        (double *)crater_aligned_alloc(CRATER_SIMD_ALIGN, n * l * sizeof(double));
    double *B =
        (double *)crater_aligned_alloc(CRATER_SIMD_ALIGN, l * n * sizeof(double));
    double *Ub =
        (double *)crater_aligned_alloc(CRATER_SIMD_ALIGN, l * l * sizeof(double));
    double *Sb =
        (double *)crater_aligned_alloc(CRATER_SIMD_ALIGN, l * sizeof(double));
    double *Vtb =
        (double *)crater_aligned_alloc(CRATER_SIMD_ALIGN, l * n * sizeof(double));
    if (!Omega || !Q || !Z || !B || !Ub || !Sb || !Vtb) {
        crater_aligned_free(Omega);
        crater_aligned_free(Q);
        crater_aligned_free(Z);
        crater_aligned_free(B);
        crater_aligned_free(Ub);
        crater_aligned_free(Sb);
        crater_aligned_free(Vtb);
        return CRATER_ERR_OOM;
    }

    CraterRng rng;
    crater_rng_seed(&rng, seed);
    for (size_t i = 0u; i < n * l; ++i) {
        Omega[i] = crater_rng_normal(&rng);
    }

    /* Q = orth(A * Omega) */
    crater_dgemm(false, false, m, l, n, 1.0, A, lda, Omega, l, 0.0, Q, l);
    orthonormalize_columns(m, l, Q);

    /* Power iterations for spectral decay accuracy */
    for (size_t it = 0u; it < n_power_iter; ++it) {
        crater_dgemm(true, false, n, l, m, 1.0, A, lda, Q, l, 0.0, Z, l);
        orthonormalize_columns(n, l, Z);
        crater_dgemm(false, false, m, l, n, 1.0, A, lda, Z, l, 0.0, Q, l);
        orthonormalize_columns(m, l, Q);
    }

    /* B = Q^T * A (l x n) */
    crater_dgemm(true, false, l, n, m, 1.0, Q, l, A, lda, 0.0, B, n);
    CraterStatus st = crater_dgesvd_thin(l, n, B, n, Ub, Sb, Vtb);
    if (st == CRATER_OK) {
        memcpy(S, Sb, rank * sizeof(double));
        if (U) {
            /* U = Q (m x l) * Ub[:, 0..rank) */
            crater_dgemm(false, false, m, rank, l, 1.0, Q, l, Ub, l, 0.0, U, rank);
        }
        if (Vt) {
            memcpy(Vt, Vtb, rank * n * sizeof(double));
        }
    }

    crater_aligned_free(Omega);
    crater_aligned_free(Q);
    crater_aligned_free(Z);
    crater_aligned_free(B);
    crater_aligned_free(Ub);
    crater_aligned_free(Sb);
    crater_aligned_free(Vtb);
    return st;
}

CraterStatus crater_lstsq_svd(size_t m, size_t n, const double *A, size_t lda,
                              const double *b, double rcond, double *x) {
    if (m == 0u || n == 0u) {
        return CRATER_OK;
    }
    if (!A || !b || !x || lda < n) {
        return CRATER_ERR_INVALID_ARG;
    }
    size_t k = m < n ? m : n;
    double *U =
        (double *)crater_aligned_alloc(CRATER_SIMD_ALIGN, m * k * sizeof(double));
    double *S =
        (double *)crater_aligned_alloc(CRATER_SIMD_ALIGN, k * sizeof(double));
    double *Vt =
        (double *)crater_aligned_alloc(CRATER_SIMD_ALIGN, k * n * sizeof(double));
    double *utb =
        (double *)crater_aligned_alloc(CRATER_SIMD_ALIGN, k * sizeof(double));
    if (!U || !S || !Vt || !utb) {
        crater_aligned_free(U);
        crater_aligned_free(S);
        crater_aligned_free(Vt);
        crater_aligned_free(utb);
        return CRATER_ERR_OOM;
    }
    CraterStatus st = crater_dgesvd_thin(m, n, A, lda, U, S, Vt);
    if (st == CRATER_OK) {
        crater_dgemv(true, m, k, 1.0, U, k, b, 0.0, utb);
        double tol = (rcond > 0.0 ? rcond : (double)(m > n ? m : n) * DBL_EPSILON) *
                     (k > 0u ? S[0] : 0.0);
        for (size_t i = 0u; i < k; ++i) {
            utb[i] = (S[i] > tol) ? (utb[i] / S[i]) : 0.0;
        }
        crater_dgemv(true, k, n, 1.0, Vt, n, utb, 0.0, x);
    }
    crater_aligned_free(U);
    crater_aligned_free(S);
    crater_aligned_free(Vt);
    crater_aligned_free(utb);
    return st;
}
