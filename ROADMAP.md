# Crater Implementation Roadmap

A pure C11 classical machine learning library with dual math backend (zero-dependency C11 + AVX2/FMA by default, optional `CRATER_ENABLE_OPENBLAS`), zero-copy `crunch` bridge, scikit-learn parity verification, and head-to-head benchmarks.

---

## Phase 0: Project Scaffolding & Core Infrastructure
- [x] Initialize repository layout (`include/crater/`, `src/`, `tests/`, `benches/`, `docs/`, `example/`), MIT `LICENSE`, `.gitignore`, `CMakeLists.txt`, and `CMakePresets.json` (`release`, `asan`, `tsan`, `openblas`).
- [x] Implement core runtime (`crater/core.h`, `src/core.c`): status/error codes (`CrStatus`, `CrError`), 64-byte aligned allocator, bump arena (`CrArena`), deterministic PRNG (`CrRng` xoshiro256**), CPU feature detection (AVX2/FMA), and `CrMatrix` / `CrMatrixView` (row-major & columnar views).
- [x] Implement persistent work-stealing / parallel-for pthread pool (`crater/thread_pool.h`, `src/thread_pool.c`).
- [x] Implement dual math backend (`crater/math.h`, `src/math/blas.c`, `src/math/lapack.c`):
  - [x] Zero-dependency C11 + AVX2/FMA BLAS kernels (dot, axpy, gemv, blocked cache-tiled AVX2/FMA gemm, syrk, pairwise squared Euclidean distances).
  - [x] Zero-dependency LAPACK routines (Cholesky `dpotrf`/`dpotrs`, QR, symmetric eigensolver `dsyevd`/Jacobi+Householder, SVD `dgesvd`, randomized SVD).
  - [x] Optional `CRATER_ENABLE_OPENBLAS` dispatch to `cblas_*` and `LAPACKE_*`.
- [x] Implement versioned binary model serialization framework (`crater/serialize.h`, `src/serialize.c`) with magic header, version, CRC32 integrity check, and file/buffer I/O.
- [x] Write Phase 0 unit tests (core, arena, thread pool, math/BLAS/LAPACK accuracy, serialization) and verify under Release + ASan/UBSan.

## Phase 1: Preprocessing, Model Selection & Metrics
- [x] Implement data preprocessing transformers (`crater/preprocess.h`, `src/preprocess/`):
  - [x] `CrStandardScaler` (`fit`, `transform`, `fit_transform`, `inverse_transform`, save/load)
  - [x] `CrMinMaxScaler` (`fit`, `transform`, `inverse_transform`, save/load)
  - [x] `CrRobustScaler` (median & IQR scaling, save/load)
  - [x] `CrMaxAbsScaler` (max-abs scaling, save/load)
  - [x] `CrNormalizer` (L1, L2, Max row normalization)
  - [x] `CrSimpleImputer` (mean, median, most_frequent, constant `NaN` imputation, save/load)
  - [x] `CrLabelEncoder` & `CrOrdinalEncoder` (save/load)
  - [x] `CrOneHotEncoder` (dense one-hot encoding, save/load)
  - [x] `CrPolynomialFeatures` (degree, interaction_only, include_bias)
- [x] Implement evaluation metrics (`crater/metrics.h`, `src/metrics.c`):
  - [x] Classification: accuracy, precision, recall, F1 (binary/macro/micro/weighted), log loss, ROC-AUC, confusion matrix.
  - [x] Regression: MSE, RMSE, MAE, R², explained variance.
  - [x] Clustering: silhouette score, adjusted Rand index (ARI).
- [x] Implement model selection & cross-validation (`crater/cv.h`, `src/cv.c`):
  - [x] `cr_train_test_split` (shuffled & stratified)
  - [x] `CrKFold` & `CrStratifiedKFold`
  - [x] `cr_cross_val_score`
- [x] Write Phase 1 unit tests and verify under Release + ASan/UBSan.

## Phase 2: Linear Models & Support Vector Machines
- [x] Implement Linear Regression (`CrLinearRegression`: OLS via Cholesky with SVD fallback for rank-deficient systems, `fit_intercept`, save/load).
- [x] Implement Ridge Regression (`CrRidge`: L2 closed-form Cholesky & dual formulation when $p > n$, save/load).
- [x] Implement Lasso Regression (`CrLasso`: cyclic coordinate descent with active-set working set & dual-gap stopping criterion, save/load).
- [x] Implement ElasticNet Regression (`CrElasticNet`: L1 + L2 cyclic coordinate descent with active set, save/load).
- [x] Implement Logistic Regression (`CrLogisticRegression`: binary & multinomial softmax with L2 regularization via L-BFGS, `predict`, `predict_proba`, save/load).
- [x] Implement Linear SVM (`CrLinearSVC` & `CrLinearSVR`: dual coordinate descent, L1/L2 loss, binary & OvR multiclass, save/load).
- [x] Implement Kernel SVM (`CrSVC` & `CrSVR`: Linear, RBF, Poly, Sigmoid kernels via SMO with WSS3 working-set selection, LRU kernel row cache, binary & OvO multiclass, save/load).
- [x] Write Phase 2 unit tests and verify under Release + ASan/UBSan.

## Phase 3: Tree-Based Models & Ensembles
- [x] Implement Decision Trees (`CrDecisionTreeClassifier` & `CrDecisionTreeRegressor`: CART with Gini, Entropy, MSE; `max_depth`, `min_samples_split`, `min_samples_leaf`, `max_features`, `predict_proba`, save/load).
- [x] Implement Random Forests (`CrRandomForestClassifier` & `CrRandomForestRegressor`: parallel tree building via pthread pool, bootstrap sampling, `max_features`, `predict_proba`, save/load).
- [x] Implement Histogram GBDT (`CrHistGBDTClassifier` binary/multiclass & `CrHistGBDTRegressor` MSE/Huber: 256-bin quantile binning, histogram subtraction trick, leaf-wise best-first splitting, L2 regularization, learning rate, parallel histogram construction, save/load).
- [x] Write Phase 3 unit tests and verify under Release + ASan/UBSan.

## Phase 4: Unsupervised & Instance-Based Models
- [x] Implement k-Means (`CrKMeans`: k-means++ initialization, Elkan's triangle-inequality acceleration + SIMD Lloyd's, `n_init`, inertia, `predict`, `transform`, save/load).
- [x] Implement k-NN (`CrKNNClassifier` & `CrKNNRegressor`: brute-force GEMM/SIMD & KD-Tree spatial index, Euclidean/Manhattan/Cosine metrics, uniform/distance weights, save/load).
- [x] Implement PCA (`CrPCA`: centered exact SVD/eigen + randomized SVD, `explained_variance_`, `explained_variance_ratio_`, `whiten`, `transform`, `inverse_transform`, save/load).
- [x] Write Phase 4 unit tests and verify under Release + ASan/UBSan.

## Phase 5: Zero-Copy `crunch` Bridge & Pipeline Integration
- [x] Implement optional header-only `include/crater/crater_crunch.h` reading `CrTable` / `CrColumn` (`CR_TYPE_F64`, `CR_TYPE_I64`, `CR_TYPE_DICT`) directly with zero-copy `f64` columnar views, validity bitmap handling, dictionary label/categorical extraction, and prediction writeback.
- [x] Implement `CrPipeline` (`crater/pipeline.h`, `src/pipeline.c`) chaining preprocessing steps and an estimator.
- [x] Compile and test `crater_crunch.h` against real `crunch` table/column layouts (including ASan/UBSan).

## Phase 6: scikit-learn Numerical Parity Suite
- [x] Set up Python environment (`.venv` with `numpy`, `scipy`, `scikit-learn`) for parity tests and benchmarks.
- [x] Build automated C ↔ scikit-learn numerical parity test suite (`tests/parity/`) covering all 14+ estimators, all preprocessors, CV, and metrics, verifying close numerical agreement.
- [x] Verify 100% pass rate on parity suite and zero memory leaks (ASan/UBSan + Valgrind).

## Phase 7: Head-to-Head Benchmarks & Per-Algorithm Optimization Passes
- [x] Build head-to-head benchmark harness (`benches/`) comparing `crater` vs `scikit-learn` (identical datasets, 1 warmup + timed runs, min/median ms, speedup ratio) across every algorithm and preprocessor.
- [x] Run baseline benchmarks and identify bottlenecks per algorithm.
- [x] Perform per-algorithm optimization passes (SIMD micro-kernels, cache blocking, multi-threading, algorithmic fast paths, workspace reuse) across:
  - [x] GEMM / Linear Algebra & Linear/Ridge/PCA
  - [x] Lasso & ElasticNet (Gram precomputation / active set / SIMD residual updates)
  - [x] Logistic Regression (vectorized L-BFGS / multi-threaded gradient)
  - [x] Linear & Kernel SVM (AVX2 kernel evaluation, cache layout, shrinking)
  - [x] Decision Trees & Random Forests (feature binning / presorting, arena allocation, parallel trees)
  - [x] Histogram GBDT (cache-friendly 256-bin histogram build, parallel row/feature partitioning, sibling subtraction)
  - [x] k-Means (Elkan bounds + AVX2 distance + parallel assignment)
  - [x] k-NN (GEMM-based batched Euclidean + KD-Tree + top-k heap)
  - [x] Preprocessing scalers/encoders (AVX2 fused passes)
- [x] Re-run parity tests + ASan/UBSan + final benchmarks to verify correctness and record final speedups.

## Phase 8: Documentation, Examples & Public GitHub Release
- [x] Write thorough documentation: `README.md` (with benchmark tables & quickstart), `docs/API.md`, `docs/ARCHITECTURE.md`, and runnable examples in `example/`.
- [x] Verify OpenBLAS backend builds cleanly (and passes CMake configuration checks) alongside zero-dependency default backend.
- [x] Initialize git repository, create public GitHub repo `mancap314/crater` with MIT license, set repository description/summary and topics, and push clean history.
- [x] Present final summary: implemented algorithms, test & parity results, and head-to-head performance benchmarks.
