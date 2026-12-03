# crater `v1.0.0`

[![CI](https://github.com/mancap314/crater/actions/workflows/ci.yml/badge.svg)](https://github.com/mancap314/crater/actions/workflows/ci.yml)
[![Release](https://img.shields.io/github/v/release/mancap314/crater?color=blue)](https://github.com/mancap314/crater/releases)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Standard: C11](https://img.shields.io/badge/C-11-informational.svg)](https://en.cppreference.com/w/c/11)
[![Dependencies: Zero](https://img.shields.io/badge/dependencies-zero-brightgreen.svg)](#building-installing--consuming)
[![SIMD](https://img.shields.io/badge/SIMD-AVX2%2FFMA%20%7C%20ARM64%20NEON-orange.svg)](#highlights-in-v100)
[![scikit-learn parity](https://img.shields.io/badge/sklearn%20parity-75%2F75%20passing-success.svg)](#verification--hardening)

A fast, **100% pure C11 classical machine learning library** featuring a **dual math backend** (zero-dependency C11 + runtime-dispatched AVX2/FMA and ARM64 NEON by default, plus optional `CRATER_ENABLE_OPENBLAS` for CBLAS/LAPACKE), sparse CSR solvers, production Histogram GBDT, `sample_weight` & `class_weight` support, serializable `CraterPipeline` / `CraterColumnTransformer`, parallel `GridSearchCV` / `RandomizedSearchCV`, a zero-copy [`crunch`](https://github.com/mancap314/crunch) columnar bridge (`crater_crunch.h`), **75/75 `scikit-learn` numerical parity checks**, and **22/22 head-to-head benchmark wins (1.15×–42.1× faster than `scikit-learn 1.9.1`)**.

---

## Highlights in `v1.0.0`

- **Dual Math Backend & Portable Runtime SIMD Dispatch:**
  - **Default (Zero-Dependency):** Pure C11 with 64-byte aligned buffers, GotoBLAS/BLIS-style `6×8` AVX2/FMA register-blocked GEMM, `k`-parallel tall-skinny `dsyrk`, parallel `dgemv`, blocked Cholesky (`dpotrf`/`dpotrs`), Householder + implicit QL symmetric eigensolver (`dsyev`), Golub-Kahan bidiagonal SVD (`dgesvd`), and Halko-Martinsson-Tropp randomized SVD (`rsvd`). Compiles with only `-lpthread -lm`.
  - **Runtime SIMD Multi-Versioning:** Portable `x86-64` builds (`-DCRATER_ENABLE_NATIVE_SIMD=OFF`) detect AVX2/FMA at runtime via `crater_cpu_features()` and dispatch to `__attribute__((target("avx2,fma")))` kernels automatically; ARM64 builds dispatch to native NEON kernels.
  - **Optional OpenBLAS / LAPACKE (`-DCRATER_ENABLE_OPENBLAS=ON`):** Cleanly dispatches BLAS and LAPACK to `cblas_*` and `LAPACKE_*`.
- **Full Classical ML Algorithm Suite:**
  - **Linear Models (`linear.h`, `multioutput.h`):** `CraterLinearRegression` (OLS), `CraterRidge` (L2 primal/dual), `CraterLasso` (L1), `CraterElasticNet` (L1+L2), `CraterLogisticRegression` (binary & multinomial softmax L-BFGS), `CraterMultiOutputLinear` (shared Cholesky multi-target OLS/Ridge), and generic parallel `CraterMultiOutputRegressor`.
  - **Support Vector Machines (`svm.h`):** `CraterLinearSVC` & `CraterLinearSVR` (L1/L2 dual coordinate descent, binary & OvR), `CraterSVC` & `CraterSVR` (Linear/RBF/Poly/Sigmoid SMO + WSS3 + LRU kernel cache, binary & OvO, plus **Platt-scaling `crater_svc_predict_proba`** with Wu-Lin-Weng multiclass coupling).
  - **Trees & Ensembles (`tree.h`, `gbdt.h`):** `CraterDecisionTree{Classifier,Regressor}` (global feature presorting, MDI `feature_importances`), `CraterRandomForest{Classifier,Regressor}` (parallel tree build, MDI `feature_importances`, OOB `oob_score`), and **HistGBDT v2** (`CraterHistGBDT{Classifier,Regressor}`: native `NaN` optimal split routing, validation early stopping, L1+L2 regularization, `subsample`, `colsample_bytree`, MSE/Huber/MAE/Quantile losses, native Fisher categorical splits, and MDI `feature_importances`).
  - **Naive Bayes (`naive_bayes.h`):** `CraterGaussianNB` and `CraterMultinomialNB` (dense & sparse CSR).
  - **Clustering, Neighbors & Decomposition (`cluster.h`, `neighbors.h`, `decomposition.h`):** `CraterKMeans` (greedy k-means++ & Elkan bounds), `CraterDBSCAN` (parallel KD-Tree radius search; Euclidean/Manhattan/Cosine), `CraterKNN{Classifier,Regressor}` (GEMM brute-force & KD-Tree), `CraterPCA` (full & randomized), and `CraterTruncatedSVD` (dense & sparse CSR with parallel Cholesky-QR).
  - **Sparse CSR (`sparse.h`):** `CraterCsrMatrix` with AVX2 sparse-dense BLAS (`dgemv`, `dgemv_t`, `dgemm_dense`, `dgemm_t_dense`), sparse `OneHotEncoder`, and zero-densification `*_fit_csr` / `*_predict_csr` solvers for Ridge, Lasso, ElasticNet, Logistic, LinearSVC/SVR, MultinomialNB, and TruncatedSVD.
- **Sample Weights, Pipelines, Model Inspection & Hyperparameter Search:**
  - Nullable `const double *sample_weight` across linear models, SVMs, trees, forests, HistGBDT, Naive Bayes, k-Means, DBSCAN, and weighted metrics, plus `class_weight_balanced` on classifiers.
  - `CraterColumnTransformer` & full single-artifact serializable `CraterPipeline` (transformers + final estimator).
  - Parallel `crater_grid_search_cv` & `crater_randomized_search_cv` (`search.h`).
  - Model-agnostic `crater_permutation_importance` (`metrics.h`) and thread-local structured diagnostics `crater_last_error()` (`core.h`).
- **Zero-Copy `crunch` Columnar Bridge (`crater/crater_crunch.h`):**
  - Direct `*_fit_columnar` zero-copy ingestion of `CrTable` / `CrColumn` (`CR_TYPE_F64`, `CR_TYPE_I64`, `CR_TYPE_DICT`) + 1-bit validity bitmaps into CART, Random Forest, HistGBDT (nulls routed directly to missing bin 255), StandardScaler, and MinMaxScaler with zero symbol collisions (`Crater*` vs `Cr*`).
- **Frozen `CRTR` v1 Binary Serialization (`docs/FORMAT.md`):**
  - Compact little-endian format with IEEE 802.3 CRC32 verification across all 34 model kinds, fuzzed over ~1M Clang `libFuzzer` + ASan/UBSan runs with zero crashes or leaks.

---

## Quick Start

```c
#include <crater/crater.h>
#include <stdio.h>

int main(void) {
    const double X_raw[] = {1.0, 2.0,  2.0, 3.0,  3.0, 5.0,  4.0, 7.0};
    const double y[]     = {5.0,       8.0,       13.0,      18.0};
    CraterMatrixView X   = crater_matrix_view_make(X_raw, 4u, 2u, 2u);

    CraterStandardScaler scaler;
    crater_standard_scaler_init(&scaler, true, true);
    CraterRidge ridge;
    crater_ridge_init(&ridge, 0.1, true);

    CraterPipeline pipe;
    crater_pipeline_init(&pipe);
    crater_pipeline_add_step(&pipe, CRATER_STEP_STANDARD_SCALER, &scaler);
    crater_pipeline_set_estimator(&pipe, CRATER_EST_RIDGE, &ridge);

    /* Fit end-to-end (nullable sample_weight = NULL) */
    crater_pipeline_fit_reg(&pipe, &X, y, NULL);

    double pred[4];
    crater_pipeline_predict_reg(&pipe, &X, pred);
    printf("crater v%s (%s) R2 = %.4f\n",
           CRATER_VERSION_STRING, crater_math_backend_name(),
           crater_r2_score(y, pred, 4u));

    /* Single-artifact binary serialization */
    CraterWriter w;
    crater_writer_init(&w);
    crater_pipeline_save(&pipe, &w);
    crater_writer_save_file(&w, "model.crtr");

    crater_writer_destroy(&w);
    crater_pipeline_destroy(&pipe);
    crater_ridge_destroy(&ridge);
    crater_standard_scaler_destroy(&scaler);
    return 0;
}
```

### Zero-Copy `crunch` Columnar Integration

```c
#include "crunch/crunch.h"
#include "crater/crater.h"
#include "crater/crater_crunch.h"

/* Train HistGBDT directly on CrTable F64 columns + null bitmaps (zero row copy) */
const char *cols[] = {"age", "income", "tenure"};
CraterHistGBDTRegressor gbdt;
crater_hist_gbdt_reg_init(&gbdt, crater_hist_gbdt_default_params());
crater_crunch_hist_gbdt_reg_fit(&gbdt, tbl, cols, 3u, "target", NULL);
```

---

## Building, Installing & Consuming

### Build Presets
- **Requirements:** C11 compiler (`gcc` or `clang`), `cmake >= 3.20`, `ninja`. **Zero external library dependencies** by default (`-lpthread -lm`).

```bash
# Default zero-dependency Release (-O3 -march=native, AVX2/FMA)
cmake --preset release && cmake --build --preset release && ctest --preset release --output-on-failure

# Portable x86-64 binary with runtime AVX2/FMA dispatch
cmake --preset portable && cmake --build --preset portable && ctest --preset portable --output-on-failure

# Shared library (libcrater.so.1.0.0, SOVERSION 1, hidden internal visibility)
cmake -B build/shared -G Ninja -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=ON -DCRATER_ENABLE_NATIVE_SIMD=OFF
cmake --build build/shared && ctest --test-dir build/shared --output-on-failure

# Optional OpenBLAS + LAPACKE backend
cmake --preset openblas && cmake --build --preset openblas && ctest --preset openblas --output-on-failure

# Sanitizers (ASan+UBSan and Clang TSAN)
cmake --preset asan && cmake --build --preset asan && ctest --preset asan --output-on-failure
cmake --preset tsan && cmake --build --preset tsan && ctest --preset tsan --output-on-failure
```

### System Install & Downstream Consumption

```bash
cmake -B build/install -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX=/usr/local -DCRATER_ENABLE_NATIVE_SIMD=OFF
cmake --build build/install && sudo cmake --install build/install
```

**CMake (`find_package`):**
```cmake
find_package(crater 1.0 REQUIRED)
add_executable(my_app main.c)
target_link_libraries(my_app PRIVATE crater::crater)
```

**`pkg-config`:**
```bash
cc main.c $(pkg-config --cflags --libs crater) -o my_app
```

---

## Head-to-Head Benchmarks vs. `scikit-learn 1.9.1`

Measured back-to-back on an 8-thread laptop (`Intel Core i5-10300H`, 4 cores / 8 threads, `gcc 12.2.0` Release `-O3 -march=native`, **zero-dependency AVX2/FMA backend**; 1 warmup + 3–5 timed runs, `min / median` in ms) against **`scikit-learn 1.9.1`** (`numpy 2.4.6`, `scipy 1.17.1`) on identical shared binary datasets:

| Benchmark | `crater` v1.0.0 (min / med ms) | `scikit-learn 1.9.1` (min / med ms) | Speedup (med) |
| :--- | :---: | :---: | :---: |
| `StandardScaler` (50k × 64) | **4.67 / 5.09** | 51.00 / 51.14 | **10.05×** |
| `LinearRegression` OLS (20k × 64) | **2.99 / 3.51** | 145.93 / 147.99 | **42.14×** |
| `Ridge` L2 (20k × 64) | **4.83 / 6.14** | 12.14 / 12.19 | **1.98×** |
| `Lasso` L1 (10k × 64) | **3.01 / 3.71** | 83.84 / 101.98 | **27.51×** |
| `ElasticNet` (10k × 64) | **3.13 / 3.64** | 76.00 / 96.00 | **26.40×** |
| `LogisticRegression` binary (20k × 32) | **51.70 / 52.17** | 576.17 / 592.00 | **11.35×** |
| `LogisticRegression` 5-class (15k × 32) | **81.25 / 82.54** | 1616.16 / 1723.87 | **20.89×** |
| `LinearSVC` L2-dual (20k × 32) | **2003.32 / 2032.08** | 4765.42 / 4792.08 | **2.36×** |
| `Kernel SVC` RBF (2k × 20) | **96.06 / 96.52** | 246.77 / 247.66 | **2.57×** |
| `DecisionTreeClassifier` depth=10 (20k × 20) | **92.68 / 92.90** | 655.50 / 655.69 | **7.06×** |
| `RandomForestClassifier` 50t d=10 (10k × 20) | **169.66 / 173.46** | 481.85 / 505.96 | **2.92×** |
| `HistGBDTClassifier` 100 iters (20k × 20) | **552.37 / 553.62** | 632.75 / 634.28 | **1.15×** |
| `HistGBDTRegressor` 100 iters (20k × 20) | **316.70 / 318.07** | 482.08 / 491.27 | **1.54×** |
| `KMeans` k=8, n_init=5 (20k × 32) | **51.30 / 51.60** | 376.24 / 582.82 | **11.30×** |
| `KNNClassifier` k=5 brute (5k × 1k × 20) | **8.35 / 8.59** | 15.61 / 15.68 | **1.83×** |
| `PCA` k=10 full (20k × 64) | **4.88 / 4.91** | 57.37 / 59.28 | **12.07×** |
| `GaussianNB` 5-class (15k × 32) | **6.82 / 6.91** | 32.05 / 32.88 | **4.76×** |
| `DBSCAN` KD-Tree (5k × 8) | **25.67 / 27.71** | 274.50 / 274.58 | **9.91×** |
| `Sparse Ridge` CSR (10k × 500, 5%) | **12.15 / 12.33** | 16.22 / 16.35 | **1.33×** |
| `Sparse Logistic` CSR (10k × 500, 5%) | **15.84 / 16.31** | 25.78 / 25.91 | **1.59×** |
| `Sparse MultinomialNB` CSR (10k × 500, 5%) | **3.76 / 3.85** | 9.01 / 9.85 | **2.56×** |
| `TruncatedSVD` CSR k=16 (10k × 500) | **31.44 / 32.21** | 198.13 / 199.98 | **6.21×** |

Reproduce benchmarks and parity verification:
```bash
python3 tests/parity/test_sklearn_parity.py build/release/parity_runner
python3 benches/bench_compare_sklearn.py build/release/bench_crater
```

---

## Verification & Hardening

- **75 / 75 `scikit-learn` Numerical Parity Checks Pass:** Covers preprocessors, weighted & unweighted OLS/Ridge/Lasso/ElasticNet, balanced & weighted Logistic/LinearSVC/SVC, Platt-calibrated SVC `predict_proba`, HistGBDT v2 (`NaN`s, MAE, Quantile, weighted), Sparse CSR Ridge (`4.4e-15`), Sparse Lasso/ElasticNet (`8.9e-16`), Sparse Logistic/LinearSVC/LinearSVR, GaussianNB (`2.6e-15`), MultinomialNB dense & sparse (`0`–`5.1e-19`), DBSCAN Euclidean/Manhattan (`exact=True`, `ARI=1.0000`), TruncatedSVD dense & sparse (`sv_err=1.8e-5`), Multi-Output Ridge (`2.0e-13`), `ColumnTransformer` (`8.9e-16`), `Pipeline`, and weighted/unweighted metrics.
- **11 / 11 CTest Suites Pass** across **Release**, **Portable runtime-SIMD**, **Shared (`libcrater.so.1.0.0`, 407 clean `crater_*` symbols)**, **ASan + UBSan**, and **Clang ThreadSanitizer** with `-std=c11 -Wall -Wextra -Werror -Wshadow -Wstrict-prototypes -Wmissing-prototypes`.
- **Deserializer Fuzzing:** ~1,000,000 Clang `libFuzzer` + ASan/UBSan executions across all 32 binary model loaders (`fuzz/fuzz_deserialize.c`) — zero crashes, zero leaks, zero OOMs.
- **Frozen v1.0 `.crtr` Format Compatibility:** Verified in `tests/test_format_compat.c` against 7 committed v1.0 binary fixtures in `tests/fixtures/`.

---

## Examples & Documentation

- [`example/01_linear_and_pipeline.c`](example/01_linear_and_pipeline.c) — Missing-value imputation, scaling pipeline, stratified split, Ridge serialization, LogisticRegression
- [`example/02_trees_and_gbdt.c`](example/02_trees_and_gbdt.c) — CART, parallel Random Forest, and 3-class Histogram GBDT
- [`example/03_unsupervised_pca_kmeans.c`](example/03_unsupervised_pca_kmeans.c) — PCA, Elkan k-Means, and KD-Tree k-NN
- [`example/04_crunch_zero_copy.c`](example/04_crunch_zero_copy.c) — Zero-copy `crunch` `CrTable` → `crater` workflow
- **[`docs/API.md`](docs/API.md)** — Complete public API reference
- **[`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md)** — Dual math backend, runtime SIMD dispatch, sparse CSR, columnar ingest & optimizations
- **[`docs/FORMAT.md`](docs/FORMAT.md)** — Frozen `CRTR` v1 binary serialization format specification
- **[`ROADMAP.md`](ROADMAP.md)** — Full v0.1 → v1.0.0 milestone checklist

---

## License

MIT License — see [`LICENSE`](LICENSE).
