# Crater API Reference

Include the umbrella header `#include "crater/crater.h"` (or individual module headers) to access all types and functions. All public symbols are prefixed with `Crater` / `crater_` / `CRATER_` to ensure zero collisions with `crunch` (`Cr` / `cr_` / `CR_`).

---

## 1. Core Runtime & Matrix Types (`crater/core.h`)

### Status & Error Handling
- `CraterStatus`: `CRATER_OK`, `CRATER_ERR_OOM`, `CRATER_ERR_INVALID_ARG`, `CRATER_ERR_SHAPE`, `CRATER_ERR_NOT_FITTED`, `CRATER_ERR_NUMERICAL`, `CRATER_ERR_IO`, `CRATER_ERR_FORMAT`, `CRATER_ERR_UNSUPPORTED`, `CRATER_ERR_INTERNAL`.
- `const char *crater_status_str(CraterStatus status);`
- `void crater_error_clear(CraterError *err);`
- `void crater_error_set(CraterError *err, CraterStatus code, const char *fmt, ...);`
- `CraterCpuFeatures crater_cpu_features(void);` — thread-safe cached CPUID detection (`sse42`, `avx2`, `fma`, `avx512f`).
- `const char *crater_math_backend_name(void);` — returns active backend description.
- `double crater_wall_time_sec(void);` — high-resolution monotonic timer.

### Memory & PRNG
- `void *crater_aligned_alloc(size_t alignment, size_t size);`
- `void *crater_aligned_calloc(size_t alignment, size_t count, size_t elem_size);`
- `void crater_aligned_free(void *ptr);`
- `CraterArena`: `crater_arena_init`, `crater_arena_alloc`, `crater_arena_reset`, `crater_arena_destroy`.
- `CraterRng` (xoshiro256**): `crater_rng_seed`, `crater_rng_u64`, `crater_rng_uniform`, `crater_rng_normal`, `crater_rng_range`, `crater_rng_shuffle_size`.

### Dense & Columnar Matrix Views
- `CraterMatrix`: owning or wrapped dense row-major `double` matrix (`data`, `n_rows`, `n_cols`, `stride`, `owns_data`).
  - `crater_matrix_init`, `crater_matrix_zeros`, `crater_matrix_from_copy`, `crater_matrix_wrap`, `crater_matrix_clone`, `crater_matrix_transpose`, `crater_matrix_from_columnar`, `crater_matrix_destroy`.
- `CraterMatrixView`: non-owning read-only view (`crater_matrix_as_view`, `crater_matrix_view_make`).
- `CraterColumnarView`: zero-copy Structure-of-Arrays view (`n_rows`, `n_cols`, `cols`, `validities`).

---

## 2. Thread Pool (`crater/thread_pool.h`)
- `void crater_set_num_threads(size_t n_threads);` (`0` = auto-detect hardware threads)
- `size_t crater_get_num_threads(void);`
- `CraterThreadPool *crater_global_pool(void);`
- `void crater_pool_parallel_for(CraterThreadPool *pool, size_t total_items, size_t min_grain, CraterParallelFn fn, void *ctx);`

---

## 3. Dual-Backend Math (`crater/math.h`)
- **BLAS Level 1:** `crater_ddot`, `crater_dnrm2_sq`, `crater_daxpy`, `crater_dscal`, `crater_dist_sq`, `crater_dist_l1`.
- **BLAS Level 2 & 3:** `crater_dgemv`, `crater_dgemm`, `crater_dsyrk`, `crater_pairwise_sq_dists`.
- **LAPACK:** `crater_dpotrf`, `crater_dpotrs`, `crater_solve_spd`, `crater_dsyev_desc`, `crater_dgesvd_thin`, `crater_rsvd`, `crater_lstsq_svd`.

---

## 4. Binary Serialization (`crater/serialize.h`)
Every fitted model and preprocessor implements `*_save(model, CraterWriter*)` and `*_load(model, CraterReader*)` using a versioned little-endian `CRTR` header with IEEE 802.3 CRC32 verification.
- `crater_writer_init`, `crater_writer_save_file`, `crater_writer_destroy`
- `crater_reader_init`, `crater_reader_load_file`, `crater_reader_verify_model`

---

## 5. Preprocessing & Pipelines (`crater/preprocess.h`, `crater/pipeline.h`)
- **`CraterStandardScaler`**: `init(s, with_mean, with_std)`, `fit`, `transform`, `fit_transform`, `inverse_transform`, `save`, `load`, `destroy`.
- **`CraterMinMaxScaler`**: `init(s, feature_min, feature_max)`, `fit`, `transform`, `inverse_transform`, `save`, `load`, `destroy`.
- **`CraterRobustScaler`**: `init(s, with_centering, with_scaling, q_low, q_high)`, `fit`, `transform`, `inverse_transform`, `save`, `load`, `destroy`.
- **`CraterMaxAbsScaler`**: `init`, `fit`, `transform`, `inverse_transform`, `save`, `load`, `destroy`.
- **`crater_normalize(X, norm, X_out)`**: `CRATER_NORM_L2`, `CRATER_NORM_L1`, `CRATER_NORM_MAX`.
- **`CraterSimpleImputer`**: `init(imp, strategy, fill_value)` (`CRATER_IMPUTE_MEAN`, `MEDIAN`, `MOST_FREQUENT`, `CONSTANT`), `fit`, `transform`, `save`, `load`, `destroy`.
- **`CraterLabelEncoder`**: `init`, `fit`, `transform`, `inverse_transform`, `save`, `load`, `destroy`.
- **`CraterOrdinalEncoder`**: `init(enc, handle_unknown, unknown_value)`, `fit`, `transform`, `destroy`.
- **`CraterOneHotEncoder`**: `init(enc, drop_first, handle_unknown_ignore)`, `fit`, `transform`, `save`, `load`, `destroy`.
- **`CraterPolynomialFeatures`**: `crater_poly_n_output_features`, `crater_poly_transform`.
- **`CraterPipeline`**: `crater_pipeline_init`, `crater_pipeline_add_step`, `crater_pipeline_add_normalizer`, `crater_pipeline_fit_transform`, `crater_pipeline_transform`, `crater_pipeline_destroy`.

---

## 6. Metrics & Cross-Validation (`crater/metrics.h`, `crater/cv.h`)
- **Classification:** `crater_accuracy_score`, `crater_precision_score`, `crater_recall_score`, `crater_f1_score` (`CRATER_AVG_BINARY`, `MACRO`, `MICRO`, `WEIGHTED`), `crater_log_loss`, `crater_roc_auc_score`, `crater_confusion_matrix`.
- **Regression:** `crater_mse`, `crater_rmse`, `crater_mae`, `crater_r2_score`, `crater_explained_variance_score`.
- **Clustering:** `crater_silhouette_score`, `crater_adjusted_rand_score`.
- **Splitting & CV:** `crater_train_test_split_indices`, `crater_matrix_gather_rows`, `crater_kfold_init`, `crater_stratified_kfold_init`, `crater_kfold_get_split`, `crater_cross_val_score`, `crater_kfold_destroy`.

---

## 7. Linear Models (`crater/linear.h`)
- **`CraterLinearRegression`**: `init(m, fit_intercept)`, `fit`, `predict`, `save`, `load`, `destroy`.
- **`CraterRidge`**: `init(m, alpha, fit_intercept)`, `fit`, `predict`, `save`, `load`, `destroy`.
- **`CraterLasso`**: `init(m, alpha, fit_intercept, max_iter, tol)`, `fit`, `predict`, `save`, `load`, `destroy`.
- **`CraterElasticNet`**: `init(m, alpha, l1_ratio, fit_intercept, max_iter, tol)`, `fit`, `predict`, `save`, `load`, `destroy`.
- **`CraterLogisticRegression`**: `init(m, C, fit_intercept, max_iter, tol)`, `fit`, `predict_proba`, `predict`, `save`, `load`, `destroy`.

---

## 8. Support Vector Machines (`crater/svm.h`)
- **`CraterLinearSVC`**: `init(m, C, loss, fit_intercept, tol, max_iter, seed)`, `fit`, `decision_function`, `predict`, `save`, `load`, `destroy`.
- **`CraterLinearSVR`**: `init(m, C, epsilon, loss, fit_intercept, tol, max_iter, seed)`, `fit`, `predict`, `save`, `load`, `destroy`.
- **`CraterSVC`**: `init(m, C, kernel, gamma, coef0, degree, tol, max_iter)` (`gamma <= 0` uses `'scale'`), `fit`, `decision_function`, `predict`, `save`, `load`, `destroy`.
- **`CraterSVR`**: `init(m, C, epsilon, kernel, gamma, coef0, degree, tol, max_iter)`, `fit`, `predict`, `save`, `load`, `destroy`.

---

## 9. Trees, Random Forests & Histogram GBDT (`crater/tree.h`, `crater/gbdt.h`)
- **`CraterDecisionTreeClassifier`** / **`CraterDecisionTreeRegressor`**: `init`, `fit`, `predict_proba` (clf), `predict`, `save`, `load`, `destroy`.
- **`CraterRandomForestClassifier`** / **`CraterRandomForestRegressor`**: `init`, `fit`, `predict_proba` (clf), `predict`, `save`, `load`, `destroy`.
- **`CraterHistGBDTClassifier`** / **`CraterHistGBDTRegressor`**: `crater_hist_gbdt_default_params()`, `init`, `fit`, `predict_proba` (clf), `predict`, `save`, `load`, `destroy`.

---

## 10. Clustering, Neighbors & Decomposition (`crater/cluster.h`, `crater/neighbors.h`, `crater/decomposition.h`)
- **`CraterKMeans`**: `init(m, n_clusters, n_init, max_iter, tol, seed)`, `fit`, `predict`, `transform`, `save`, `load`, `destroy`.
- **`CraterKNNClassifier`** / **`CraterKNNRegressor`**: `init(m, n_neighbors, metric, weights, algorithm)`, `fit`, `predict_proba` (clf), `predict`, `save`, `load`, `destroy`.
- **`CraterPCA`**: `init(m, n_components, whiten, solver, seed)`, `fit`, `transform`, `fit_transform`, `inverse_transform`, `save`, `load`, `destroy`.

---

## 11. Optional Zero-Copy `crunch` Bridge (`crater/crater_crunch.h`)
- `crater_crunch_f64_view(tbl, col_name, &ptr, &validity, &len)` — zero-copy `CR_TYPE_F64` borrow.
- `crater_crunch_i64_view(tbl, col_name, &ptr, &validity, &len)` — zero-copy `CR_TYPE_I64` borrow.
- `crater_crunch_dict_view(tbl, col_name, &codes, &validity, &len, &n_cats)` — zero-copy `CR_TYPE_DICT` code borrow.
- `crater_crunch_dict_lookup(col, code, &str, &len)` — zero-copy `CrStringView` vocabulary lookup.
- `crater_crunch_columnar_f64_init(&view, tbl, col_names, n_cols)` — zero-copy multi-column `CraterColumnarView`.
- `crater_crunch_table_to_matrix(tbl, feature_cols, n_cols, onehot_dict, &X_out)` — mixed `CR_TYPE_F64` / `CR_TYPE_I64` / `CR_TYPE_DICT` matrix materialization with null→`NaN` conversion and optional one-hot dictionary expansion.
- `crater_crunch_extract_target_i64` / `crater_crunch_extract_target_f64`.
