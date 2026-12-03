#!/usr/bin/env python3
"""
Head-to-head benchmark suite: crater (C11) vs scikit-learn.
Generates shared binary datasets, runs 1 warmup + N timed runs for both engines,
and reports min / median runtime in ms plus speedup factor.
"""

import os
import statistics
import subprocess
import sys
import tempfile
import time
import warnings
import numpy as np

warnings.filterwarnings("ignore")

from scipy import sparse as scsp
from sklearn.cluster import DBSCAN, KMeans
from sklearn.datasets import make_blobs, make_classification, make_regression
from sklearn.decomposition import PCA, TruncatedSVD
from sklearn.naive_bayes import GaussianNB, MultinomialNB
from sklearn.ensemble import (
    HistGradientBoostingClassifier,
    HistGradientBoostingRegressor,
    RandomForestClassifier,
)
from sklearn.linear_model import (
    ElasticNet,
    Lasso,
    LinearRegression,
    LogisticRegression,
    Ridge,
)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC, SVC
from sklearn.tree import DecisionTreeClassifier


BENCH_BIN = os.path.abspath(
    sys.argv[1] if len(sys.argv) > 1 else "build/release/bench_crater"
)


def save_f64(path, arr):
    np.ascontiguousarray(arr, dtype=np.float64).tofile(path)


def save_i64(path, arr):
    np.ascontiguousarray(arr, dtype=np.int64).tofile(path)


def bench_py(fn, runs=5):
    fn()  # warmup
    times = []
    for _ in range(runs):
        t0 = time.perf_counter()
        fn()
        times.append((time.perf_counter() - t0) * 1000.0)
    times.sort()
    return times[0], statistics.median(times)


def bench_c(name, data_dir, runs=5):
    out = subprocess.check_output(
        [BENCH_BIN, name, data_dir, str(runs)], text=True
    ).strip()
    parts = out.split()
    return float(parts[0]), float(parts[1])


def main():
    import sklearn

    print(f"Crater vs scikit-learn {sklearn.__version__} Head-to-Head Benchmark")
    print(f"Binary: {BENCH_BIN}\n")

    with tempfile.TemporaryDirectory() as d:
        rng = np.random.default_rng(42)

        # Generate shared datasets
        X_sc = rng.normal(size=(50000, 64))
        save_f64(os.path.join(d, "scaler_X.bin"), X_sc)

        X_lin, y_lin = make_regression(
            n_samples=20000, n_features=64, n_informative=40, noise=1.0, random_state=42
        )
        X_lin = StandardScaler().fit_transform(X_lin)
        save_f64(os.path.join(d, "lin_X.bin"), X_lin)
        save_f64(os.path.join(d, "lin_y.bin"), y_lin)

        X_sp, y_sp = make_regression(
            n_samples=10000, n_features=64, n_informative=15, noise=1.0, random_state=42
        )
        X_sp = StandardScaler().fit_transform(X_sp)
        save_f64(os.path.join(d, "sparse_X.bin"), X_sp)
        save_f64(os.path.join(d, "sparse_y.bin"), y_sp)

        X_cb, y_cb = make_classification(
            n_samples=20000, n_features=32, n_informative=20, random_state=42
        )
        X_cb = StandardScaler().fit_transform(X_cb)
        save_f64(os.path.join(d, "clf_bin_X.bin"), X_cb)
        save_i64(os.path.join(d, "clf_bin_y.bin"), y_cb)

        X_cm, y_cm = make_classification(
            n_samples=15000,
            n_features=32,
            n_informative=20,
            n_classes=5,
            n_clusters_per_class=1,
            random_state=42,
        )
        X_cm = StandardScaler().fit_transform(X_cm)
        save_f64(os.path.join(d, "clf_m5_X.bin"), X_cm)
        save_i64(os.path.join(d, "clf_m5_y.bin"), y_cm)

        X_svm, y_svm = make_classification(
            n_samples=2000, n_features=20, n_informative=12, random_state=42
        )
        X_svm = StandardScaler().fit_transform(X_svm)
        save_f64(os.path.join(d, "svm_X.bin"), X_svm)
        save_i64(os.path.join(d, "svm_y.bin"), y_svm)

        X_tr, y_tr = make_classification(
            n_samples=20000, n_features=20, n_informative=12, random_state=42
        )
        _, y_tr_reg = make_regression(
            n_samples=20000, n_features=20, n_informative=12, noise=1.0, random_state=42
        )
        save_f64(os.path.join(d, "tree_X.bin"), X_tr)
        save_i64(os.path.join(d, "tree_y.bin"), y_tr)
        save_f64(os.path.join(d, "tree_yr.bin"), y_tr_reg)

        X_rf, y_rf = X_tr[:10000], y_tr[:10000]
        save_f64(os.path.join(d, "rf_X.bin"), X_rf)
        save_i64(os.path.join(d, "rf_y.bin"), y_rf)

        X_km, _ = make_blobs(
            n_samples=20000, n_features=32, centers=8, cluster_std=1.5, random_state=42
        )
        save_f64(os.path.join(d, "km_X.bin"), X_km)

        X_knn_tr = rng.normal(size=(5000, 20))
        y_knn_tr = rng.integers(0, 4, size=5000, dtype=np.int64)
        X_knn_te = rng.normal(size=(1000, 20))
        save_f64(os.path.join(d, "knn_Xtr.bin"), X_knn_tr)
        save_i64(os.path.join(d, "knn_ytr.bin"), y_knn_tr)
        save_f64(os.path.join(d, "knn_Xte.bin"), X_knn_te)

        X_db, _ = make_blobs(
            n_samples=5000, n_features=8, centers=6, cluster_std=0.7, random_state=42
        )
        save_f64(os.path.join(d, "db_X.bin"), X_db)

        # Sparse CSR matrix (10k x 500, 5% density = 250k nnz)
        X_csr = scsp.random(10000, 500, density=0.05, format="csr", random_state=42, data_rvs=lambda s: rng.normal(size=s))
        w_csr = rng.normal(size=500)
        y_csr_reg = X_csr @ w_csr + rng.normal(scale=0.5, size=10000)
        y_csr_bin = (y_csr_reg > 0.0).astype(np.int64)
        X_csr_pos = X_csr.copy()
        X_csr_pos.data = np.abs(X_csr_pos.data)
        save_i64(os.path.join(d, "csr_indptr.bin"), X_csr.indptr)
        save_i64(os.path.join(d, "csr_indices.bin"), X_csr.indices)
        save_f64(os.path.join(d, "csr_data.bin"), X_csr.data)
        save_f64(os.path.join(d, "csr_yreg.bin"), y_csr_reg)
        save_i64(os.path.join(d, "csr_ybin.bin"), y_csr_bin)

        cases = [
            ("standard_scaler", "StandardScaler (50k x 64)", 5, lambda: StandardScaler().fit_transform(X_sc)),
            ("ols", "LinearRegression OLS (20k x 64)", 5, lambda: LinearRegression().fit(X_lin, y_lin).predict(X_lin)),
            ("ridge", "Ridge L2 (20k x 64)", 5, lambda: Ridge(alpha=1.0).fit(X_lin, y_lin).predict(X_lin)),
            ("lasso", "Lasso L1 (10k x 64)", 5, lambda: Lasso(alpha=0.05, tol=1e-4, max_iter=1000).fit(X_sp, y_sp).predict(X_sp)),
            ("elasticnet", "ElasticNet (10k x 64)", 5, lambda: ElasticNet(alpha=0.05, l1_ratio=0.5, tol=1e-4, max_iter=1000).fit(X_sp, y_sp).predict(X_sp)),
            ("logistic_bin", "LogisticRegression bin (20k x 32)", 5, lambda: LogisticRegression(C=1.0, max_iter=200, tol=1e-4).fit(X_cb, y_cb).predict(X_cb)),
            ("logistic_multi", "LogisticRegression 5-cls (15k x 32)", 3, lambda: LogisticRegression(C=1.0, max_iter=200, tol=1e-4).fit(X_cm, y_cm).predict(X_cm)),
            ("linear_svc", "LinearSVC L2-dual (20k x 32)", 5, lambda: LinearSVC(C=1.0, loss="squared_hinge", dual=True, tol=1e-4, max_iter=1000, random_state=42).fit(X_cb, y_cb).predict(X_cb)),
            ("svc_rbf", "Kernel SVC RBF (2k x 20)", 3, lambda: SVC(C=1.0, kernel="rbf", gamma="scale", tol=1e-3).fit(X_svm, y_svm).predict(X_svm)),
            ("dt_clf", "DecisionTree Clf d=10 (20k x 20)", 3, lambda: DecisionTreeClassifier(max_depth=10, random_state=42).fit(X_tr, y_tr).predict(X_tr)),
            ("rf_clf", "RandomForest 50t d=10 (10k x 20)", 3, lambda: RandomForestClassifier(n_estimators=50, max_depth=10, n_jobs=-1, random_state=42).fit(X_rf, y_rf).predict(X_rf)),
            ("gbdt_clf", "HistGBDT Clf 100it (20k x 20)", 3, lambda: HistGradientBoostingClassifier(max_iter=100, max_leaf_nodes=31, min_samples_leaf=20, early_stopping=False, random_state=42).fit(X_tr, y_tr).predict(X_tr)),
            ("gbdt_reg", "HistGBDT Reg 100it (20k x 20)", 3, lambda: HistGradientBoostingRegressor(max_iter=100, max_leaf_nodes=31, min_samples_leaf=20, early_stopping=False, random_state=42).fit(X_tr, y_tr_reg).predict(X_tr)),
            ("kmeans", "KMeans k=8 n_init=5 (20k x 32)", 3, lambda: KMeans(n_clusters=8, n_init=5, max_iter=100, tol=1e-4, random_state=42).fit(X_km)),
            ("knn_clf", "KNN Clf k=5 brute (5k x 1k x 20)", 5, lambda: KNeighborsClassifier(n_neighbors=5, algorithm="brute", n_jobs=-1).fit(X_knn_tr, y_knn_tr).predict(X_knn_te)),
            ("pca", "PCA k=10 full (20k x 64)", 5, lambda: PCA(n_components=10, svd_solver="full").fit_transform(X_lin)),
            ("gaussian_nb", "GaussianNB 5-cls (15k x 32)", 5, lambda: GaussianNB().fit(X_cm, y_cm).predict(X_cm)),
            ("dbscan", "DBSCAN KD-Tree (5k x 8)", 3, lambda: DBSCAN(eps=1.8, min_samples=10).fit(X_db)),
            ("ridge_csr", "Sparse Ridge CSR (10k x 500, 5%)", 5, lambda: Ridge(alpha=1.0).fit(X_csr, y_csr_reg).predict(X_csr)),
            ("logistic_csr", "Sparse Logistic CSR (10k x 500, 5%)", 3, lambda: LogisticRegression(C=1.0, max_iter=100, tol=1e-4).fit(X_csr, y_csr_bin).predict(X_csr)),
            ("mnb_csr", "Sparse MultinomialNB (10k x 500, 5%)", 5, lambda: MultinomialNB(alpha=1.0).fit(X_csr_pos, y_csr_bin).predict(X_csr_pos)),
            ("tsvd_csr", "TruncatedSVD CSR k=16 (10k x 500)", 3, lambda: TruncatedSVD(n_components=16, n_iter=5, random_state=42).fit_transform(X_csr)),
        ]

        print(f"{'Benchmark':<38} | {'crater (min/med ms)':>20} | {'sklearn (min/med ms)':>20} | {'Speedup':>8}")
        print("-" * 96)
        for key, label, runs, py_fn in cases:
            c_min, c_med = bench_c(key, d, runs)
            p_min, p_med = bench_py(py_fn, runs)
            sp = p_med / c_med if c_med > 0 else 0.0
            print(f"{label:<38} | {c_min:8.2f} / {c_med:8.2f} | {p_min:8.2f} / {p_med:8.2f} | {sp:7.2f}x")


if __name__ == "__main__":
    main()
