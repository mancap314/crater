# crater

A fast, **100% pure C11 classical machine learning library** featuring a **dual math backend** (zero-dependency C11 + AVX2/FMA micro-kernels by default, plus optional `CRATER_ENABLE_OPENBLAS` for CBLAS/LAPACKE), a full preprocessing/CV/metrics/serialization suite, an optional zero-copy [`crunch`](https://github.com/mancap314/crunch) dataframe bridge (`crater_crunch.h`), **34/34 `scikit-learn` numerical parity verification**, and **2.3×–201× speedups** over `scikit-learn`.

---

## Features

- **Dual Math Backend:**
  - **Default (Zero-Dependency):** Pure C11 with 64-byte aligned buffers, GotoBLAS/BLIS-style `6×8` AVX2/FMA register-blocked GEMM, `k`-parallel tall-skinny `dsyrk`, parallel `dgemv`, blocked Cholesky (`dpotrf`/`dpotrs`), Householder + implicit QL symmetric eigensolver (`dsyev`), Golub-Kahan bidiagonal SVD (`dgesvd`), and Halko-Martinsson-Tropp randomized SVD (`rsvd`). Compiles with only `-lpthread -lm`.
  - **Optional OpenBLAS / LAPACKE (`-DCRATER_ENABLE_OPENBLAS=ON`):** Cleanly dispatches Level-1/2/3 BLAS and LAPACK routines to `cblas_*` and `LAPACKE_*`.
- **Core Machine Learning Algorithms:**
  - **Linear Models:** `CraterLinearRegression` (OLS via zero-copy Gram Cholesky with SVD fallback), `CraterRidge` (L2 primal & dual $p > n$), `CraterLasso` (L1 Gram/column coordinate descent with dual-gap stopping), `CraterElasticNet` (L1 + L2 coordinate descent), `CraterLogisticRegression` (binary & multinomial softmax L2 via L-BFGS).
  - **Support Vector Machines:** `CraterLinearSVC` & `CraterLinearSVR` (L1/L2-loss dual coordinate descent with active shrinking and binary/OvR multiclass), `CraterSVC` & `CraterSVR` (Linear, RBF, Polynomial, Sigmoid kernels via LIBSVM SMO with WSS3 working-set selection, LRU kernel row cache, and binary/OvO multiclass).
  - **Trees & Ensembles:** `CraterDecisionTreeClassifier` (Gini/Entropy) & `CraterDecisionTreeRegressor` (MSE) with global feature presorting and parallel split search; `CraterRandomForestClassifier` & `CraterRandomForestRegressor` (parallel tree construction sharing presorted feature indices); `CraterHistGBDTClassifier` (binary & multiclass softmax) & `CraterHistGBDTRegressor` (MSE & Huber) with 256-bin quantile binning, leaf-wise best-first splitting, sibling histogram subtraction, and fused L1-cache-resident histogram kernels.
  - **Unsupervised & Neighbors:** `CraterKMeans` (greedy k-means++ initialization, Elkan's triangle-inequality acceleration, parallel assignment, multiple restarts), `CraterKNNClassifier` & `CraterKNNRegressor` (GEMM-batched Euclidean brute-force & KD-Tree spatial index; Euclidean/Manhattan/Cosine; uniform/distance weights), `CraterPCA` (exact zero-copy Gram eigensolver / thin SVD & randomized SVD, whitening, inverse transform).
- **Preprocessing, Pipelines, CV, Metrics & Serialization:**
  - **Preprocessing:** `CraterStandardScaler`, `CraterMinMaxScaler`, `CraterRobustScaler`, `CraterMaxAbsScaler`, `CraterNormalizer` (L1/L2/Max), `CraterSimpleImputer` (mean/median/most_frequent/constant `NaN` handling), `CraterLabelEncoder`, `CraterOrdinalEncoder`, `CraterOneHotEncoder`, `CraterPolynomialFeatures`, and `CraterPipeline`.
  - **Model Selection:** `crater_train_test_split_indices` (shuffled & stratified), `CraterKFold`, `CraterStratifiedKFold`, `crater_cross_val_score`.
  - **Metrics:** Accuracy, Precision, Recall, F1 (binary/macro/micro/weighted), Log Loss, ROC-AUC, Confusion Matrix, MSE, RMSE, MAE, $R^2$, Explained Variance, Silhouette Score, Adjusted Rand Index (ARI).
  - **Binary Model Serialization:** Versioned little-endian `CRTR` binary format with IEEE 802.3 CRC32 integrity verification (`save`/`load` on every model and preprocessor).
- **Zero-Copy `crunch` Bridge (`crater/crater_crunch.h`):**
  - Optional header-only bridge reading [`crunch`](https://github.com/mancap314/crunch) `CrTable` / `CrColumn` buffers directly (`CR_TYPE_F64`, `CR_TYPE_I64`, `CR_TYPE_DICT`) with zero-copy `f64`/`i64`/`dict` views, 1-bit validity bitmap handling, dictionary string lookup, and mixed-type one-hot feature extraction — with zero symbol collisions (`Crater*` vs `Cr*`).

---

## Quick Start

```c
#include "crater/crater.h"
#include <stdio.h>

int main(void) {
    const double X_raw[] = {1.0, 2.0,  2.0, 3.0,  3.0, 5.0,  4.0, 7.0};
    const double y[]     = {5.0,       8.0,       13.0,      18.0};

    CraterMatrixView X = crater_matrix_view_make(X_raw, 4u, 2u, 2u);

    CraterStandardScaler scaler;
    crater_standard_scaler_init(&scaler, true, true);
    CraterMatrix Xs;
    crater_standard_scaler_fit_transform(&scaler, &X, &Xs);

    CraterRidge ridge;
    crater_ridge_init(&ridge, 0.1, true);
    CraterMatrixView Xsv = crater_matrix_as_view(&Xs);
    crater_ridge_fit(&ridge, &Xsv, y);

    double pred[4];
    crater_ridge_predict(&ridge, &Xsv, pred);
    printf("R2 = %.4f (backend: %s)\n",
           crater_r2_score(y, pred, 4u), crater_math_backend_name());

    crater_ridge_destroy(&ridge);
    crater_standard_scaler_destroy(&scaler);
    crater_matrix_destroy(&Xs);
    return 0;
}
```

### Zero-Copy `crunch` Integration

```c
#include "crunch/crunch.h"
#include "crater/crater.h"
#include "crater/crater_crunch.h"

/* Borrow CR_TYPE_I64 labels with zero copy and materialize mixed F64/I64/DICT features */
const int64_t *y = NULL;
crater_crunch_i64_view(tbl, "label", &y, NULL, NULL);

const char *features[] = {"age", "income", "region"};
CraterMatrix X;
crater_crunch_table_to_matrix(tbl, features, 3u, /*onehot_dict=*/true, &X);
```

---

## Building & Presets

### Requirements
- C11 compiler (`gcc` or `clang`), `cmake >= 3.20`, `ninja`
- **Zero external library dependencies** by default (only `pthreads` and `libm`)
- Optional: `libopenblas-dev` + `liblapacke-dev` for `-DCRATER_ENABLE_OPENBLAS=ON`

```bash
# Default zero-dependency Release (-O3 -march=native, AVX2/FMA)
cmake --preset release && cmake --build --preset release && ctest --preset release -V

# Optional OpenBLAS + LAPACKE backend
cmake --preset openblas && cmake --build --preset openblas && ctest --preset openblas -V

# Debug + AddressSanitizer + UndefinedBehaviorSanitizer
cmake --preset asan && cmake --build --preset asan && ctest --preset asan -V

# Debug + Clang ThreadSanitizer
cmake --preset tsan && cmake --build --preset tsan && ctest --preset tsan -V
```

---

## Head-to-Head Benchmarks vs. `scikit-learn`

Measured back-to-back on an 8-thread laptop (`Intel Core i5-10300H`, 4 cores / 8 threads, `gcc 12.2.0` Release `-O3 -march=native`, **zero-dependency AVX2/FMA backend**; 1 warmup + 3–5 timed runs per engine, `min / median` in ms) against **`scikit-learn 1.9.1`** (`numpy 2.4.6`, `scipy 1.17.1`) on identical shared binary datasets:

| Benchmark | `crater` (C11, min / med ms) | `scikit-learn 1.9.1` (min / med ms) | Speedup (med) |
| :--- | :---: | :---: | :---: |
| `StandardScaler` (50k × 64) | **5.88 / 17.18** | 55.86 / 56.65 | **3.30×** |
| `LinearRegression` OLS (20k × 64) | **9.71 / 12.66** | 2332.86 / 2551.96 | **201.61×** |
| `Ridge` L2 (20k × 64) | **5.28 / 8.38** | 113.69 / 348.00 | **41.55×** |
| `Lasso` L1 (10k × 64) | **7.57 / 7.82** | 123.88 / 136.57 | **17.46×** |
| `ElasticNet` (10k × 64) | **8.23 / 8.77** | 91.99 / 128.10 | **14.61×** |
| `LogisticRegression` binary (20k × 32) | **52.99 / 53.77** | 1005.22 / 1035.97 | **19.27×** |
| `LogisticRegression` 5-class (15k × 32) | **162.32 / 189.25** | 2293.28 / 4640.85 | **24.52×** |
| `LinearSVC` L2-dual (20k × 32) | **2424.27 / 3184.88** | 6859.95 / 8595.93 | **2.70×** |
| `Kernel SVC` RBF (2k × 20) | **135.02 / 135.73** | 305.87 / 310.87 | **2.29×** |
| `DecisionTreeClassifier` depth=10 (20k × 20) | **304.02 / 349.66** | 787.05 / 839.49 | **2.40×** |
| `RandomForestClassifier` 50 trees d=10 (10k × 20) | **433.48 / 455.78** | 1165.99 / 1413.67 | **3.10×** |
| `HistGBDTClassifier` 100 iters (20k × 20) | **1274.36 / 1326.50** | 3392.24 / 11401.20 | **8.59×** |
| `HistGBDTRegressor` 100 iters (20k × 20) | **722.96 / 774.25** | 5378.11 / 9675.38 | **12.50×** |
| `KMeans` k=8, n_init=5 (20k × 32) | **138.08 / 142.28** | 2260.54 / 2380.15 | **16.73×** |
| `KNNClassifier` k=5 brute (5k × 1k × 20) | **14.31 / 30.02** | 240.97 / 404.16 | **13.46×** |
| `PCA` k=10 full (20k × 64) | **13.70 / 27.11** | 4668.96 / 5223.99 | **192.70×** |

Reproduce benchmarks and parity verification:
```bash
python3 tests/parity/test_sklearn_parity.py build/release/parity_runner
python3 benches/bench_compare_sklearn.py build/release/bench_crater
```

---

## Verification Status

- **34 / 34 `scikit-learn` Numerical Parity Tests Pass:** Preprocessors (`0`–`8.9e-16`), OLS/Ridge/Lasso/ElasticNet (`2.3e-13`–`5.1e-13`), SVR RBF (`1.2e-7`), DecisionTreeRegressor (`8.5e-14`), KNN (`2.8e-14`), Logistic binary/multiclass (`1.000` agreement, `3.4e-6`–`1.5e-5` proba err), LinearSVC & SVC RBF (`1.000` agreement), KMeans (`ARI=1.0000`, `2.0e-16` rel inertia diff), PCA (`sv_err=2.8e-14`, `evr_err=1.7e-16`), and all 9 metrics (`1.1e-16`).
- **Release**, **ASan + UBSan**, and **Clang ThreadSanitizer** test suites (`6/6`) all pass with `-Wall -Wextra -Werror -Wshadow -Wstrict-prototypes -Wmissing-prototypes`.
- **Valgrind Memcheck** passes with 0 errors and 0 leaked bytes.
- **`crunch` Bridge Interoperability:** Verified compiling `crater_crunch.h` directly alongside real `crunch/column.h` headers with zero warnings or symbol collisions.

---

## Examples & Documentation

- [`example/01_linear_and_pipeline.c`](example/01_linear_and_pipeline.c) — Missing-value imputation, scaling pipeline, stratified split, Ridge serialization, LogisticRegression
- [`example/02_trees_and_gbdt.c`](example/02_trees_and_gbdt.c) — CART, parallel Random Forest, and 3-class Histogram GBDT
- [`example/03_unsupervised_pca_kmeans.c`](example/03_unsupervised_pca_kmeans.c) — PCA, Elkan k-Means, and KD-Tree k-NN
- [`example/04_crunch_zero_copy.c`](example/04_crunch_zero_copy.c) — Zero-copy `crunch` `CrTable` → `crater` workflow
- **[`docs/API.md`](docs/API.md)** — Complete public API reference
- **[`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md)** — Dual math backend, memory layout, and per-algorithm optimization details
- **[`ROADMAP.md`](ROADMAP.md)** — Full implementation checklist

---

## License

MIT License — see [`LICENSE`](LICENSE).
