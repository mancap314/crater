#ifndef CRATER_MATH_H
#define CRATER_MATH_H

#include "crater/core.h"

#include <stdbool.h>
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

/*
 * Dual Math Backend:
 *   - Default: Zero-dependency pure C11 + AVX2/FMA SIMD micro-kernels + pthread parallelism
 *   - Optional (CRATER_ENABLE_OPENBLAS): Dispatches BLAS/LAPACK routines to CBLAS/LAPACKE
 */

/* --- Level 1 BLAS --- */
CRATER_API double crater_ddot(size_t n, const double *x, const double *y);
CRATER_API double crater_dnrm2_sq(size_t n, const double *x);
CRATER_API void crater_daxpy(size_t n, double alpha, const double *x, double *y);
CRATER_API void crater_dscal(size_t n, double alpha, double *x);
CRATER_API double crater_dist_sq(size_t n, const double *x, const double *y);
CRATER_API double crater_dist_l1(size_t n, const double *x, const double *y);

/* --- Level 2 BLAS --- */
/*
 * Row-major GEMV:
 *   trans_a == false: y = alpha * A(m x n) * x(n) + beta * y(m)
 *   trans_a == true:  y = alpha * A(m x n)^T * x(m) + beta * y(n)
 */
CRATER_API void crater_dgemv(bool trans_a, size_t m, size_t n, double alpha,
                  const double *A, size_t lda, const double *x, double beta,
                  double *y);

/* --- Level 3 BLAS --- */
/*
 * Row-major GEMM:
 *   C(m x n) = alpha * op(A) * op(B) + beta * C(m x n)
 *   where op(A) is (m x k) and op(B) is (k x n).
 */
CRATER_API void crater_dgemm(bool trans_a, bool trans_b, size_t m, size_t n, size_t k,
                  double alpha, const double *A, size_t lda, const double *B,
                  size_t ldb, double beta, double *C, size_t ldc);

/*
 * Symmetric rank-k update (populates full symmetric C of size n x n):
 *   trans == true:  C = alpha * A^T * A + beta * C, where A is (k x n)
 *   trans == false: C = alpha * A * A^T + beta * C, where A is (n x k)
 */
CRATER_API void crater_dsyrk(bool trans, size_t n, size_t k, double alpha,
                  const double *A, size_t lda, double beta, double *C,
                  size_t ldc);

/*
 * Pairwise squared Euclidean distance matrix D(n_a x n_b):
 *   D[i, j] = ||A[i] - B[j]||_2^2  (clamped >= 0.0)
 */
CRATER_API void crater_pairwise_sq_dists(const double *A, size_t n_a, size_t lda,
                              const double *B, size_t n_b, size_t ldb,
                              size_t d, double *D, size_t ldd);

/* --- LAPACK Routines --- */

/*
 * Cholesky factorization in-place (lower triangular L such that A = L * L^T).
 * A is n x n row-major with stride lda.
 * Returns CRATER_ERR_NUMERICAL if A is not positive definite.
 */
CRATER_API CraterStatus crater_dpotrf(size_t n, double *A, size_t lda);

/*
 * Solve A * X = B given lower Cholesky factor L from crater_dpotrf.
 * B is n x nrhs row-major (stride ldb), overwritten in-place with X.
 */
CRATER_API CraterStatus crater_dpotrs(size_t n, size_t nrhs, const double *L, size_t ldl,
                           double *B, size_t ldb);

/*
 * Solve symmetric positive-definite linear system A * x = b in one call.
 * Does NOT overwrite A or b; writes solution into x (length n).
 */
CRATER_API CraterStatus crater_solve_spd(size_t n, const double *A, size_t lda,
                              const double *b, double *x);

/*
 * Symmetric eigendecomposition of symmetric n x n matrix A:
 *   A = V * diag(w) * V^T
 * Eigenvalues w[0..n-1] are returned in DESCENDING order.
 * Columns of V (row-major n x n, V[r * n + c] is row r of eigenvector c)
 * are the corresponding unit eigenvectors.
 */
CRATER_API CraterStatus crater_dsyev_desc(size_t n, const double *A, size_t lda,
                               double *w, double *V);

/*
 * Thin Singular Value Decomposition of A (m x n, row-major):
 *   A = U * diag(S) * Vt
 * Let k = min(m, n).
 *   U  (optional if NULL): m x k row-major
 *   S  (required):         length k, descending singular values
 *   Vt (optional if NULL): k x n row-major (rows are right singular vectors)
 */
CRATER_API CraterStatus crater_dgesvd_thin(size_t m, size_t n, const double *A, size_t lda,
                                double *U, double *S, double *Vt);

/*
 * Randomized truncated SVD (Halko-Martinsson-Tropp) for large matrices:
 * Computes top `rank` singular triplets (U: m x rank, S: rank, Vt: rank x n)
 * using `n_oversamples` and `n_power_iter` power iterations.
 */
CRATER_API CraterStatus crater_rsvd(size_t m, size_t n, const double *A, size_t lda,
                         size_t rank, size_t n_oversamples, size_t n_power_iter,
                         uint64_t seed, double *U, double *S, double *Vt);

/*
 * Least squares min ||A * x - b||_2 via SVD (handles rank-deficient A).
 * A is m x n, b is length m, writes solution x (length n).
 */
CRATER_API CraterStatus crater_lstsq_svd(size_t m, size_t n, const double *A, size_t lda,
                              const double *b, double rcond, double *x);

#ifdef __cplusplus
}
#endif

#endif /* CRATER_MATH_H */
