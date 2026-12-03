# Crater Architecture & Performance Engineering

## 1. Dual Math Backend

Crater abstracts all dense linear algebra behind `include/crater/math.h` with two interchangeable backends selected at CMake configure time:

1. **Zero-Dependency Native Backend (default, `CRATER_ENABLE_OPENBLAS=OFF`):**
   - **SIMD Level-1/2 BLAS (`src/math/blas.c`):** 4-way unrolled AVX2/FMA loops (`ddot`, `daxpy`, `dscal`, `dist_sq`, `dist_l1`, 4-row-unrolled `dgemv`) with clean portable C11 scalar fallbacks when compiled without `-march=native`.
   - **GotoBLAS/BLIS-Style GEMM (`crater_dgemm`):** Cache-blocked (`MC=96, KC=256, NC=256`) panel packing feeding a `6×8` AVX2/FMA register-blocked micro-kernel (12 YMM accumulators + 2 B loads + 2 A broadcasts = exact 16-register x86_64 fit with zero register spills), parallelized over row panels of `C`.
   - **Tall-Skinny `k`-Parallel SYRK (`crater_dsyrk`):** For $A^T A$ where $k \gg n$ (typical ML datasets: $n_{\text{samples}} \gg n_{\text{features}}$), partitions rows across threads so each worker accumulates a private L1/L2-resident $p \times p$ upper-triangle Gram tile with zero locking, then reduces once at the end.
   - **Pure C11 LAPACK (`src/math/lapack.c`):** Right-looking blocked Cholesky (`dpotrf`/`dpotrs`), Householder tridiagonalization + implicit QL with Wilkinson shifts (`dsyev_desc`), Golub-Kahan bidiagonal QR SVD (`dgesvd_thin`), and Halko-Martinsson-Tropp randomized SVD (`rsvd`).
2. **OpenBLAS / LAPACKE Backend (`-DCRATER_ENABLE_OPENBLAS=ON`):**
   - Dispatches directly to `cblas_ddot`, `cblas_daxpy`, `cblas_dscal`, `cblas_dgemv`, `cblas_dgemm`, `cblas_dsyrk`, `LAPACKE_dpotrf`, `LAPACKE_dpotrs`, `LAPACKE_dsyevd`, and `LAPACKE_dgesdd`.

---

## 2. Per-Algorithm Optimization Passes

Each algorithm was profiled against `scikit-learn` and optimized in dedicated passes:

| Algorithm | Key Bottleneck Found | Optimization Implemented | Measured Gain |
| :--- | :--- | :--- | :---: |
| **OLS / Ridge / PCA** | Allocating & copying centered $X_c$ ($O(np)$ memory traffic) + single-threaded `dsyrk` | Zero-copy Gram identity $X_c^T X_c = X^T X - n\bar{x}\bar{x}^T$ (with cancellation guard) + `k`-parallel `dsyrk` | **2.6×–4.1×** faster vs baseline |
| **Lasso / ElasticNet** | $O(np)$ residual updates per sweep | Zero-copy Gram precomputation ($O(p)$ per coordinate update) + dual-gap stopping criterion | **1.6×–4.3×** faster vs baseline |
| **Logistic Regression** | Per-evaluation heap allocs + fine-grained thread barrier overhead | Pre-allocated L-BFGS workspace buffers + tuned parallel threshold (`n >= 32k` / `m*n >= 1M`) | **19×–24×** vs `scikit-learn` |
| **LinearSVC / LinearSVR** | Cross-TU `ddot`/`daxpy` calls + 64-bit `%` modulo in Fisher-Yates shuffle | Inlined AVX2/FMA `dot`/`axpy` + Lemire division-free multiply-high shuffle | **1.5×** faster vs baseline (**2.7×** vs sklearn) |
| **Kernel SVC / SVR** | Scalar SMO gradient updates & redundant kernel evaluations | LRU doubly-linked kernel row cache + GEMV dot kernel rows + AVX2/FMA vectorized SMO gradient update | **2.3×** vs `scikit-learn` |
| **Decision Trees & Random Forests** | $O(n \log n)$ sorting at every internal node & feature | Parallel global feature presorting (`crater_tree_presort_features`) shared across all RF trees + multiplicity weight map for linear top-level scans + parallel feature split search | **1.8×–2.4×** faster vs baseline |
| **Histogram GBDT** | `qsort` binning overhead, 2 FP divisions per bin (including empty bins), 4 separate passes per split | Inlined quicksort binning, branchless 4-way unrolled histograms, unit-Hessian MSE fast path, single-division skip-empty-bin split scan, and fused L1-resident build+subtract+scan worker | **8.6×–12.5×** vs `scikit-learn` |
| **k-Means** | Single-threaded k-means++ distance trials & cross-TU distance calls | Parallel greedy k-means++ candidate evaluation + inlined AVX2 `dist_sq` + Elkan triangle-inequality bounds | **16.7×** vs `scikit-learn` |
| **k-NN** | Redundant training-set norm recomputation per query block | Precomputed training norms + GEMM-batched Euclidean + median-split KD-Tree for low-D | **13.5×** vs `scikit-learn` |
| **StandardScaler** | Single-threaded two-pass statistics | Parallel thread-local AVX2 mean & variance reduction + parallel AVX2 affine transform | **3.3×** vs `scikit-learn` |

---

## 3. Zero-Copy `crunch` Interoperability

`include/crater/crater_crunch.h` directly reads `crunch`'s `CrTable`, `CrColumn`, `CrColumnStorage`, `CrStringView`, and 1-bit-per-row LSB-first `validity` bitmaps:
- `CR_TYPE_F64` columns are borrowed directly as `const double *` (64-byte aligned) into `CraterColumnarView` without copying.
- `CR_TYPE_I64` target columns are borrowed directly as `const int64_t *`.
- `CR_TYPE_DICT` columns expose their `const int32_t *` dictionary codes and `CrStringView` vocabulary (`storage->dict_values`) with zero string allocation, or expand cleanly into one-hot columns via `crater_crunch_table_to_matrix`.
