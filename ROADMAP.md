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

---

# v1.0.0 Milestone Roadmap

## Phase 9 (M1): Portability, Runtime SIMD Dispatch & CI
- [x] Implement runtime AVX2/FMA multi-versioning (`__attribute__((target("avx2,fma")))`) via `crater_cpu_features()` in `src/math/blas.c`, `src/preprocess.c`, `src/svm_linear.c`, `src/svm_kernel.c`, and `src/kmeans.c`, plus ARM64 NEON kernels.
- [x] Add thread-local structured error context (`crater_last_error()`, `crater_clear_last_error()`) populated across validation/numerical error paths.
- [x] Add GitHub Actions CI workflow (`.github/workflows/ci.yml`) covering GCC/Clang Release, ASan/UBSan, Clang TSAN, live OpenBLAS+LAPACKE, portable non-native `x86-64` runtime dispatch, macOS ARM64, and `scikit-learn` parity.
- [x] Verify portable non-native build (`CRATER_ENABLE_NATIVE_SIMD=OFF`) dispatches AVX2/FMA at runtime and passes all tests.

## Phase 10 (M2): Production HistGBDT, Direct Zero-Copy `crunch` Ingest & Model Inspection
- [x] Upgrade HistGBDT: native `NaN` missing-value optimal split routing (`default_left`), validation-based early stopping (`validation_fraction`, `n_iter_no_change`), `l1_regularization`, `colsample_bytree`, `subsample`, MAE/Quantile regression losses, and native Fisher categorical splits (`CR_TYPE_DICT`).
- [x] Add direct zero-copy `CraterColumnarView` fit entry points (`*_fit_columnar`) for CART, Random Forest, HistGBDT, and Scalers, wired into `crater_crunch.h`.
- [x] Add `feature_importances` (MDI) on CART/RF/HistGBDT, model-agnostic `crater_permutation_importance`, Random Forest `oob_score`, and Platt-scaling `crater_svc_predict_proba`.
- [x] Write Phase 10 unit & integration tests and verify under Release + ASan/UBSan.

## Phase 11 (M3): Sample/Class Weights, Full Serializable `CraterPipeline` & `GridSearchCV`
- [x] Add nullable `const double *sample_weight` parameter to `fit` functions across Linear/Ridge/Lasso/ElasticNet/Logistic, SVMs, CART, Random Forest, HistGBDT, k-Means, and weighted metrics, plus balanced `class_weight` support.
- [x] Upgrade `CraterPipeline` to attach a final estimator (`fit`, `predict`, `predict_proba`) with single-artifact `crater_pipeline_save`/`load`.
- [x] Implement `CraterColumnTransformer` for mixed numeric & categorical column transforms.
- [x] Implement parallel `CraterGridSearchCV` & `CraterRandomizedSearchCV` (`include/crater/search.h`, `src/search.c`).
- [x] Write Phase 11 unit tests and verify under Release + ASan/UBSan.

## Phase 12 (M4): Sparse CSR Support & Additional Classical Estimators
- [ ] Implement `CraterCsrMatrix` (`include/crater/sparse.h`, `src/sparse.c`) with AVX2 sparse-dense BLAS and sparse fit/predict paths (Ridge, Lasso, ElasticNet, Logistic, LinearSVC/SVR, TruncatedSVD, sparse OneHotEncoder).
- [ ] Implement `CraterGaussianNB` & `CraterMultinomialNB` (`include/crater/naive_bayes.h`, `src/naive_bayes.c`).
- [ ] Implement `CraterDBSCAN` (`src/dbscan.c`) backed by KD-Tree radius queries.
- [ ] Implement `CraterTruncatedSVD` (`include/crater/decomposition.h`, `src/pca.c`) and multi-output regression helpers.
- [ ] Write Phase 12 unit tests and verify under Release + ASan/UBSan.

## Phase 13 (M5): Hardening, Deserializer Fuzzing & Expanded Parity/Benchmarks
- [ ] Write comprehensive edge-case & numerical torture test suite (`tests/test_edge_cases.c`).
- [ ] Build & run Clang `libFuzzer` + ASan harnesses (`fuzz/fuzz_deserialize.c`) across all binary deserializers + add frozen v1.0 `.crtr` backward-compatibility test (`tests/test_format_compat.c`).
- [ ] Expand `scikit-learn` numerical parity suite to 60+ cases covering all new v1.0 estimators and features.
- [ ] Run updated head-to-head benchmarks vs `scikit-learn`.

## Phase 14 (M6): Packaging, ABI Freeze & v1.0.0 Release
- [ ] Add `CRATER_API` symbol visibility, `BUILD_SHARED_LIBS` (`SOVERSION 1`), CMake `install()` / `craterConfig.cmake` / `crater.pc`, and verify downstream `find_package(crater 1.0 REQUIRED)`.
- [ ] Bump version to `1.0.0`, write `docs/FORMAT.md`, update `README.md`, `docs/API.md`, `docs/ARCHITECTURE.md`, and publish `v1.0.0` GitHub Release.
