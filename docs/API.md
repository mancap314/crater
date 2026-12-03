# Crater `v1.0.0` API Reference

Include the umbrella header `#include <crater/crater.h>` (or individual module headers) to access all types and functions. All 407 public symbols are exported via `CRATER_API` and prefixed with `Crater` / `crater_` / `CRATER_` for zero collisions with `crunch` (`Cr` / `cr_` / `CR_`).

---

## 1. Core Runtime, Diagnostics & Matrix Types (`crater/core.h`)

### Version & Status / Thread-Local Error Diagnostics
- `CRATER_VERSION_MAJOR` (`1`), `CRATER_VERSION_MINOR` (`0`), `CRATER_VERSION_PATCH` (`0`), `CRATER_VERSION_STRING` (`"1.0.0"`).
- `CraterStatus`: `CRATER_OK`, `CRATER_ERR_OOM`, `CRATER_ERR_INVALID_ARG`, `CRATER_ERR_SHAPE`, `CRATER_ERR_NOT_FITTED`, `CRATER_ERR_NUMERICAL`, `CRATER_ERR_IO`, `CRATER_ERR_FORMAT`, `CRATER_ERR_UNSUPPORTED`, `CRATER_ERR_INTERNAL`.
- `const char *crater_status_str(CraterStatus status);`
- `const CraterError *crater_last_error(void);` — thread-local structured diagnostic populated on API failures.
- `void crater_clear_last_error(void);`
- `CraterStatus crater_set_last_error(CraterStatus code, const char *fmt, ...);`
- `CraterStatus crater_validate_sample_weight(const double *sample_weight, size_t n, double *sum_out);`
- `CraterCpuFeatures crater_cpu_features(void);` — thread-safe cached detection (`sse42`, `avx2`, `fma`, `avx512f`, `neon`).
- `const char *crater_math_backend_name(void);`
- `double crater_wall_time_sec(void);`

### Memory, PRNG & Views
- Aligned heap: `crater_aligned_alloc`, `crater_aligned_calloc`, `crater_aligned_free`.
- Arena: `CraterArena` (`init`, `alloc`, `reset`, `destroy`).
- PRNG (`xoshiro256**`): `CraterRng` (`seed`, `u64`, `uniform`, `normal`, `range`, `shuffle_size`).
- `CraterMatrix`: `init`, `zeros`, `from_copy`, `wrap`, `clone`, `transpose`, `from_columnar`, `destroy`.
- `CraterMatrixView`: `crater_matrix_as_view`, `crater_matrix_view_make`.
- `CraterColumnarView`: zero-copy SoA view (`n_rows`, `n_cols`, `cols`, `validities`).

---

## 2. Thread Pool & Dual-Backend Math (`crater/thread_pool.h`, `crater/math.h`)
- `crater_set_num_threads`, `crater_get_num_threads`, `crater_global_pool`, `crater_pool_parallel_for` (re-entrant, deadlock-free).
- BLAS L1/L2/L3: `crater_ddot`, `crater_dnrm2_sq`, `crater_daxpy`, `crater_dscal`, `crater_dist_sq`, `crater_dist_l1`, `crater_dgemv`, `crater_dgemm`, `crater_dsyrk`, `crater_pairwise_sq_dists`.
- LAPACK: `crater_dpotrf`, `crater_dpotrs`, `crater_solve_spd`, `crater_dsyev_desc`, `crater_dgesvd_thin`, `crater_rsvd`, `crater_lstsq_svd`.

---

## 3. Binary Serialization (`crater/serialize.h`, `docs/FORMAT.md`)
- Versioned little-endian `CRTR` v1 container with IEEE 802.3 CRC32 verification across 34 `CraterModelKind` values.
- `crater_writer_init`, `crater_writer_save_file`, `crater_writer_destroy`.
- `crater_reader_init`, `crater_reader_load_file`, `crater_reader_verify_model`.

---

## 4. Preprocessing, ColumnTransformer & Full Pipeline (`crater/preprocess.h`, `crater/pipeline.h`)
- **`CraterStandardScaler`**: `init`, `fit`, `fit_columnar`, `transform`, `fit_transform`, `inverse_transform`, `save`, `load`, `destroy`.
- **`CraterMinMaxScaler`**: `init`, `fit`, `fit_columnar`, `transform`, `inverse_transform`, `save`, `load`, `destroy`.
- **`CraterRobustScaler`**, **`CraterMaxAbsScaler`**, **`crater_normalize`**, **`CraterSimpleImputer`**, **`CraterLabelEncoder`**, **`CraterOrdinalEncoder`**, **`CraterOneHotEncoder`** (+ `crater_onehot_encoder_transform_csr`), **`CraterPolynomialFeatures`**.
- **`CraterColumnTransformer`**: `init`, `add`, `add_passthrough`, `add_normalizer`, `fit_transform`, `transform`, `save`, `load`, `destroy`.
- **`CraterPipeline`**: sequential transformers + optional final estimator (`CRATER_EST_*`) with single-artifact binary serialization:
  - `init`, `add_step`, `add_normalizer`, `set_estimator`, `fit_transform`, `transform`, `fit_reg`, `fit_clf`, `predict_reg`, `predict_clf`, `predict_proba`, `save`, `load`, `destroy`.

---

## 5. Metrics, Inspection, CV & Hyperparameter Search (`crater/metrics.h`, `crater/cv.h`, `crater/search.h`)
- **Classification:** `crater_accuracy_score`, `crater_accuracy_score_weighted`, `crater_precision_score`, `crater_recall_score`, `crater_f1_score`, `crater_log_loss`, `crater_roc_auc_score`, `crater_confusion_matrix`.
- **Regression:** `crater_mse`, `crater_mse_weighted`, `crater_rmse`, `crater_mae`, `crater_r2_score`, `crater_r2_score_weighted`, `crater_explained_variance_score`.
- **Clustering:** `crater_silhouette_score`, `crater_adjusted_rand_score`.
- **Model Inspection:** `crater_permutation_importance` (model-agnostic parallel feature permutation importance with mean & std drop).
- **CV & Splitting:** `crater_train_test_split_indices`, `crater_matrix_gather_rows`, `crater_kfold_init`, `crater_stratified_kfold_init`, `crater_kfold_get_split`, `crater_cross_val_score`.
- **Hyperparameter Search:** `crater_grid_search_cv`, `crater_randomized_search_cv`, `crater_search_result_destroy`.

---

## 6. Linear Models & Multi-Output Regression (`crater/linear.h`, `crater/multioutput.h`)
All `fit` functions accept a nullable `const double *sample_weight` parameter:
- **`CraterLinearRegression`**, **`CraterRidge`**, **`CraterLasso`**, **`CraterElasticNet`**.
- **`CraterLogisticRegression`**: adds `crater_logistic_set_balanced(m, bool)`.
- **`CraterMultiOutputLinear`**: multi-target OLS / Ridge (`alpha >= 0`) sharing a single Cholesky factorization (`init`, `fit`, `predict`, `save`, `load`, `destroy`).
- **`CraterMultiOutputRegressor`**: generic parallel wrapper fitting any regressor template across $m$ targets (`init`, `fit`, `predict`, `destroy`).

---

## 7. Support Vector Machines (`crater/svm.h`)
- **`CraterLinearSVC`**: `init`, `set_balanced`, `fit(m, X, y, sample_weight)`, `decision_function`, `predict`, `save`, `load`, `destroy`.
- **`CraterLinearSVR`**: `init`, `fit(m, X, y, sample_weight)`, `predict`, `save`, `load`, `destroy`.
- **`CraterSVC`**: `init`, `set_probability(m, bool)` (Platt scaling via internal 3-fold CV + Wu-Lin-Weng multiclass coupling), `set_balanced`, `fit(m, X, y, sample_weight)`, `decision_function`, `predict_proba`, `predict`, `save`, `load`, `destroy`.
- **`CraterSVR`**: `init`, `fit(m, X, y, sample_weight)`, `predict`, `save`, `load`, `destroy`.

---

## 8. Trees, Random Forests & HistGBDT v2 (`crater/tree.h`, `crater/gbdt.h`)
- **`CraterDecisionTree{Classifier,Regressor}`**: `init`, `fit(m, X, y, sw)`, `fit_columnar(m, X_col, y, sw)`, `predict_proba`, `predict`, `feature_importances` (MDI), `save`, `load`, `destroy`.
- **`CraterRandomForest{Classifier,Regressor}`**: `init`, `fit`, `fit_columnar`, `predict_proba`, `predict`, `feature_importances`, `oob_score` (when `compute_oob_score = true`), `save`, `load`, `destroy`.
- **`CraterHistGBDT{Classifier,Regressor}`**: `crater_hist_gbdt_default_params()` supporting `l1_regularization`, `l2_regularization`, `subsample`, `colsample_bytree`, `validation_fraction`, `n_iter_no_change`, `early_stopping_tol`, `reg_loss` (`MSE`, `HUBER`, `MAE`, `QUANTILE`), `quantile_alpha`, `is_categorical`, `class_weight_balanced`, native `NaN` optimal routing (`default_left`), `fit`, `fit_columnar`, `predict_proba`, `predict`, `feature_importances`, `best_iteration`, `save`, `load`, `destroy`.

---

## 9. Naive Bayes (`crater/naive_bayes.h`)
- **`CraterGaussianNB`**: `init(m, var_smoothing)`, `fit(m, X, y, sw)`, `predict_log_proba`, `predict_proba`, `predict`, `save`, `load`, `destroy`.
- **`CraterMultinomialNB`**: `init(m, alpha, fit_prior)`, dense `fit`/`predict*` AND sparse CSR `fit_csr`/`predict*_csr`, `save`, `load`, `destroy`.

---

## 10. Clustering, Neighbors & Decomposition (`crater/cluster.h`, `crater/neighbors.h`, `crater/decomposition.h`)
- **`CraterKMeans`**: `init`, `fit(m, X, sample_weight, labels_out)`, `predict`, `transform`, `save`, `load`, `destroy`.
- **`CraterDBSCAN`**: `init(m, eps, min_samples, metric)`, `fit_predict(m, X, sample_weight, labels_out)`, `destroy` (`labels`, `core_indices`, `n_clusters`).
- **`CraterKNN{Classifier,Regressor}`**: `init`, `fit`, `predict_proba`, `predict`, `save`, `load`, `destroy`.
- **`CraterPCA`**: `init`, `fit`, `transform`, `fit_transform`, `inverse_transform`, `save`, `load`, `destroy`.
- **`CraterTruncatedSVD`**: `init(m, n_components, n_iter, seed)`, dense `fit`/`transform`/`fit_transform`, sparse CSR `fit_csr`/`transform_csr`/`fit_transform_csr`, `inverse_transform`, `save`, `load`, `destroy`.

---

## 11. Sparse CSR Matrix & Solvers (`crater/sparse.h`)
- **`CraterCsrMatrix`**: `crater_csr_init`, `destroy`, `validate`, `from_dense`, `to_dense`, `transpose`.
- **Sparse-Dense BLAS**: `crater_csr_dgemv`, `crater_csr_dgemv_t`, `crater_csr_dgemm_dense`, `crater_csr_dgemm_t_dense`, `crater_csr_col_sums`, `crater_csr_col_norms_sq`.
- **Sparse Solvers**: `crater_onehot_encoder_transform_csr`, `crater_ridge_{fit,predict}_csr`, `crater_lasso_{fit,predict}_csr`, `crater_elasticnet_{fit,predict}_csr`, `crater_logistic_{fit,predict_proba,predict}_csr`, `crater_linear_svc_{fit,decision_function,predict}_csr`, `crater_linear_svr_{fit,predict}_csr`.

---

## 12. Optional Zero-Copy `crunch` Columnar Bridge (`crater/crater_crunch.h`)
- Zero-copy views: `crater_crunch_f64_view`, `crater_crunch_i64_view`, `crater_crunch_dict_view`, `crater_crunch_dict_lookup`, `crater_crunch_columnar_f64_init`.
- Direct zero-copy columnar fit wrappers: `crater_crunch_standard_scaler_fit`, `crater_crunch_minmax_scaler_fit`, `crater_crunch_dt_{clf,reg}_fit`, `crater_crunch_rf_{clf,reg}_fit`, `crater_crunch_hist_gbdt_{clf,reg}_fit`.
- Mixed-type matrix extraction: `crater_crunch_table_to_matrix`, `crater_crunch_extract_target_{i64,f64}`.
