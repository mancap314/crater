# Crater Architecture & Performance Engineering (`v1.0.0`)

## 1. Dual Math Backend & Runtime SIMD Dispatch

Crater abstracts dense linear algebra behind `include/crater/math.h` with two interchangeable backends selected at configure time:

1. **Zero-Dependency Native Backend (default, `CRATER_ENABLE_OPENBLAS=OFF`):**
   - **Runtime SIMD Multi-Versioning (`crater_cpu_features()`):** Hot kernels in `src/math/blas.c`, `src/preprocess.c`, `src/svm_linear.c`, `src/svm_kernel.c`, `src/kmeans.c`, and `src/sparse.c` use `__attribute__((target("avx2,fma")))` on x86-64 and native NEON on ARM64, allowing portable binaries compiled without `-march=native` to still achieve full AVX2/FMA throughput on modern CPUs while falling back cleanly to portable C11 on older hardware.
   - **GotoBLAS/BLIS-Style GEMM (`crater_dgemm`):** Cache-blocked (`MC=96, KC=256, NC=256`) panel packing feeding a `6×8` AVX2/FMA register-blocked micro-kernel (12 YMM accumulators + 2 B loads + 2 A broadcasts = exact 16-register x86-64 fit with zero spills), parallelized over row panels of `C`.
   - **Tall-Skinny `k`-Parallel SYRK (`crater_dsyrk`):** Partitions sample rows across threads so each worker accumulates a private L1/L2-resident $p \times p$ upper-triangle Gram tile with zero locking, reducing once at the end.
   - **Pure C11 LAPACK (`src/math/lapack.c`):** Right-looking blocked Cholesky (`dpotrf`/`dpotrs`), Householder tridiagonalization + implicit QL with Wilkinson shifts (`dsyev_desc`), Golub-Kahan bidiagonal QR SVD (`dgesvd_thin`), and Halko-Martinsson-Tropp randomized SVD (`rsvd`).
2. **OpenBLAS / LAPACKE Backend (`-DCRATER_ENABLE_OPENBLAS=ON`):**
   - Dispatches directly to `cblas_*` and `LAPACKE_*`.

---

## 2. Re-entrant Thread Pool & Parallel Composition

`src/thread_pool.c` provides a persistent worker pool (`crater_global_pool()`) with dynamic work-stealing chunks. `crater_pool_parallel_for()` detects nested parallel calls via `pthread_mutex_trylock` and executes inner loops inline on the calling worker thread. This guarantees deadlock-free, zero-oversubscription execution when composing outer parallelism (`GridSearchCV`, `RandomizedSearchCV`, `MultiOutputRegressor`) over inner parallel estimators (`RandomForest`, `HistGBDT`, `dgemm`).

---

## 3. Sparse CSR Architecture (`src/sparse.c`)

`CraterCsrMatrix` stores `indptr` ($n+1$), `indices` ($\text{nnz}$ `uint32_t`), and `data` ($\text{nnz}$ `double`) in 64-byte aligned buffers:
- **Sparse-Dense BLAS:** Runtime-dispatched AVX2/FMA row dot (`csr_dgemv`) and row AXPY (`csr_dgemm_dense`), parallelized across rows above threshold.
- **Zero-Densification Solvers:**
  - **Sparse Ridge:** Implicit-centering Conjugate Gradient evaluating $(X^T W X - W \mu\mu^T + \alpha I)v$ in $O(\text{nnz})$ per iteration.
  - **Sparse Lasso / ElasticNet:** Exact $O(\text{nnz})$ centered CSC coordinate descent tracking scalar residual sum $S_r = \sum_i w_i r_i$ to avoid $O(n)$ dense vector updates per coordinate step.
  - **Sparse Logistic:** Weight-normalized L-BFGS precomputing $X^T$ (`X_csc`) once so both forward $X w$ and backward $X^T d$ execute as parallel AVX2 `csr_dgemv`.
  - **Sparse LinearSVC / LinearSVR:** LIBLINEAR sparse dual coordinate descent with active shrinking.
  - **Sparse TruncatedSVD:** Halko-Martinsson-Tropp power iterations using precomputed `X_csc` + parallel AVX2 Cholesky-QR orthonormalization (`dsyrk` + `dpotrf` + `dgemm`, with MGS fallback for rank-deficient subspaces) — achieving a **12.8× speedup** over scalar MGS (**6.21×** faster than `scikit-learn`).

---

## 4. Production HistGBDT v2 & Direct Columnar Ingest

- **HistGBDT v2 (`src/gbdt.c`):** 256-bin quantile discretization (`bin 255` reserved for missing `NaN` / null-bitmap entries), optimal missing-value direction routing (`default_left`), sibling histogram subtraction, L1+L2 regularized Newton/median/quantile leaf updates (MSE, Huber, MAE, Quantile), validation-split early stopping, row/column subsampling, and Fisher-ordered categorical splits stored in 256-bit `cat_bitset[4]` masks.
- **Zero-Copy Columnar Ingest (`CraterColumnarView`, `include/crater/crater_crunch.h`):** CART, Random Forest, HistGBDT, StandardScaler, and MinMaxScaler expose `*_fit_columnar` entry points that consume Structure-of-Arrays `const double *const *cols` and 1-bit LSB-first `validities` bitmaps directly from `crunch` `CrTable`/`CrColumn` buffers without materializing a row-major dense copy.

---

## 5. Per-Algorithm Optimization Summary

| Algorithm | Key Optimization | Speedup vs `scikit-learn 1.9.1` |
| :--- | :--- | :---: |
| **OLS / Ridge / PCA** | Zero-copy Gram $X_c^T X_c = X^T X - n\bar{x}\bar{x}^T$ + `k`-parallel `dsyrk` | **1.98× – 42.1×** |
| **Lasso / ElasticNet** | Zero-copy Gram CD ($O(p)$ per update) + dual-gap stopping | **26.4× – 27.5×** |
| **Logistic Regression** | Pre-allocated L-BFGS workspace + weight-normalized step scaling | **11.4× – 20.9×** |
| **LinearSVC / Kernel SVC** | AVX2 DCD with Lemire shuffle / LRU kernel cache + GEMV rows + AVX2 SMO | **2.36× – 2.57×** |
| **CART & Random Forest** | Parallel global feature presorting shared across RF trees | **2.92× – 7.06×** |
| **Histogram GBDT** | Branchless 4-way unrolled histograms + sibling subtraction + fused L1 worker | **1.15× – 1.54×** |
| **k-Means / DBSCAN** | Parallel greedy k-means++ & Elkan bounds / Parallel AABB KD-Tree radius search | **9.91× – 11.3×** |
| **GaussianNB / MultinomialNB** | Parallel variance/likelihood kernel + GEMM / sparse-GEMM log-prob evaluation | **2.56× – 4.76×** |
| **Sparse CSR Ridge / Logistic / TSVD** | Precomputed `X_csc` parallel AVX2 SpMV/SpMM + Cholesky-QR | **1.33× – 6.21×** |

---

## 6. ABI, Symbol Visibility & Serialization Safety

- Compiled with `-fvisibility=hidden` when building `libcrater.so.1.0.0` (`SOVERSION 1`), exporting strictly the **407 `CRATER_API` symbols** prefixed `crater_*` with zero internal symbol leakage.
- Thread-local `crater_last_error()` provides structured error codes + contextual messages across all threads without shared locks.
- Binary serialization (`docs/FORMAT.md`) enforces magic, format version, IEEE 802.3 CRC32, and pre-allocation length bounds checks, hardened with ~1M Clang `libFuzzer` + ASan/UBSan executions.
