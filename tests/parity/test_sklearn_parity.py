#!/usr/bin/env python3
"""
Numerical parity test suite: verifies crater (C11) against scikit-learn
across all preprocessors, linear models, SVMs, trees, ensembles, clustering,
neighbors, PCA, and evaluation metrics.
"""

import os
import subprocess
import sys
import tempfile
import numpy as np

from sklearn.cluster import KMeans
from sklearn.datasets import make_blobs, make_classification, make_regression
from sklearn.decomposition import PCA
from sklearn.ensemble import (
    HistGradientBoostingClassifier,
    HistGradientBoostingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import (
    ElasticNet,
    Lasso,
    LinearRegression,
    LogisticRegression,
    Ridge,
)
from sklearn.metrics import (
    accuracy_score,
    adjusted_rand_score,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.preprocessing import (
    MaxAbsScaler,
    MinMaxScaler,
    Normalizer,
    PolynomialFeatures,
    RobustScaler,
    StandardScaler,
)
from sklearn.svm import LinearSVC, LinearSVR, SVC, SVR
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor


RUNNER = os.path.abspath(
    sys.argv[1] if len(sys.argv) > 1 else "build/release/parity_runner"
)


def run_crater(*args):
    cmd = [RUNNER] + [str(a) for a in args]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(
            f"crater failed ({res.returncode}): {' '.join(cmd)}\n{res.stderr}"
        )


def save_f64(path, arr):
    np.ascontiguousarray(arr, dtype=np.float64).tofile(path)


def save_i64(path, arr):
    np.ascontiguousarray(arr, dtype=np.int64).tofile(path)


def load_f64(path):
    return np.fromfile(path, dtype=np.float64)


def load_i64(path):
    return np.fromfile(path, dtype=np.int64)


def main():
    passed = 0
    failed = 0

    def check(name, cond, detail=""):
        nonlocal passed, failed
        if cond:
            print(f"  [PASS] {name:<36} {detail}")
            passed += 1
        else:
            print(f"  [FAIL] {name:<36} {detail}")
            failed += 1

    print(f"Running Crater vs scikit-learn parity suite ({RUNNER})...\n")

    with tempfile.TemporaryDirectory() as tmp:
        p = lambda fn: os.path.join(tmp, fn)

        # ---- 1. Preprocessors ----
        rng = np.random.default_rng(42)
        X_tr = rng.normal(loc=5.0, scale=3.0, size=(300, 8))
        X_te = rng.normal(loc=5.0, scale=3.0, size=(100, 8))
        save_f64(p("pp_tr.bin"), X_tr)
        save_f64(p("pp_te.bin"), X_te)

        for op, sk in [
            ("standard_scaler", StandardScaler()),
            ("minmax_scaler", MinMaxScaler()),
            ("robust_scaler", RobustScaler()),
            ("maxabs_scaler", MaxAbsScaler()),
            ("normalizer_l2", Normalizer(norm="l2")),
            ("poly2", PolynomialFeatures(degree=2, include_bias=True)),
        ]:
            sk.fit(X_tr)
            ref = sk.transform(X_te)
            run_crater(op, p("pp_tr.bin"), 300, 8, p("pp_te.bin"), 100, p("pp_out.bin"))
            got = load_f64(p("pp_out.bin")).reshape(ref.shape)
            err = float(np.max(np.abs(got - ref)))
            check(f"Preprocess: {op}", err < 1e-11, f"max_abs_err={err:.2e}")

        # SimpleImputer with NaNs
        X_tr_nan = X_tr.copy()
        X_te_nan = X_te.copy()
        X_tr_nan[rng.random(X_tr_nan.shape) < 0.1] = np.nan
        X_te_nan[rng.random(X_te_nan.shape) < 0.1] = np.nan
        save_f64(p("imp_tr.bin"), X_tr_nan)
        save_f64(p("imp_te.bin"), X_te_nan)
        sk_imp = SimpleImputer(strategy="mean").fit(X_tr_nan)
        ref_imp = sk_imp.transform(X_te_nan)
        run_crater("imputer_mean", p("imp_tr.bin"), 300, 8, p("imp_te.bin"), 100, p("imp_out.bin"))
        got_imp = load_f64(p("imp_out.bin")).reshape(ref_imp.shape)
        err = float(np.max(np.abs(got_imp - ref_imp)))
        check("Preprocess: imputer_mean", err < 1e-11, f"max_abs_err={err:.2e}")

        # ---- 2. Regression Models ----
        Xr, yr = make_regression(n_samples=600, n_features=12, n_informative=8, noise=5.0, random_state=42)
        Xr = StandardScaler().fit_transform(Xr)
        Xr_tr, Xr_te, yr_tr, yr_te = train_test_split(Xr, yr, test_size=0.25, random_state=42)
        save_f64(p("xr_tr.bin"), Xr_tr)
        save_f64(p("yr_tr.bin"), yr_tr)
        save_f64(p("xr_te.bin"), Xr_te)

        reg_specs = [
            ("ols", LinearRegression(), 1e-10, 1e-10),
            ("ridge", Ridge(alpha=1.5), 1e-10, 1e-10),
            ("lasso", Lasso(alpha=0.1, tol=1e-6, max_iter=2000), 1e-3, 1e-4),
            ("elasticnet", ElasticNet(alpha=0.1, l1_ratio=0.5, tol=1e-6, max_iter=2000), 1e-3, 1e-4),
            ("linear_svr", LinearSVR(C=1.0, epsilon=0.1, loss="squared_epsilon_insensitive", dual=True, tol=1e-5, max_iter=3000, random_state=42), 5e-2, 5e-3),
            ("svr_rbf", SVR(C=2.0, epsilon=0.1, kernel="rbf", gamma="scale", tol=1e-4), 2e-2, 5e-3),
            ("dt_reg", DecisionTreeRegressor(max_depth=6, min_samples_leaf=5, random_state=42), 1e-10, 1e-10),
            ("rf_reg", RandomForestRegressor(n_estimators=50, random_state=42), None, 0.03),
            ("gbdt_reg", HistGradientBoostingRegressor(max_iter=80, max_leaf_nodes=31, min_samples_leaf=10, random_state=42), None, 0.03),
            ("knn_reg", KNeighborsRegressor(n_neighbors=5), 1e-11, 1e-11),
        ]
        for op, sk, max_diff_tol, r2_tol in reg_specs:
            sk.fit(Xr_tr, yr_tr)
            ref = sk.predict(Xr_te)
            run_crater(op, p("xr_tr.bin"), p("yr_tr.bin"), len(Xr_tr), Xr_tr.shape[1], p("xr_te.bin"), len(Xr_te), p("r_out.bin"))
            got = load_f64(p("r_out.bin"))
            diff = float(np.max(np.abs(got - ref)))
            r2_sk = r2_score(yr_te, ref)
            r2_cr = r2_score(yr_te, got)
            ok = (diff < max_diff_tol if max_diff_tol is not None else True) and (abs(r2_sk - r2_cr) < r2_tol)
            check(f"Reg: {op}", ok, f"max_diff={diff:.2e} r2_cr={r2_cr:.4f} r2_sk={r2_sk:.4f}")

        # ---- 3. Classification Models (Binary + 3-Class) ----
        for tag, n_cls in [("bin", 2), ("multi3", 3)]:
            Xc, yc = make_classification(
                n_samples=600,
                n_features=10,
                n_informative=7,
                n_redundant=1,
                n_classes=n_cls,
                n_clusters_per_class=1,
                random_state=42 + n_cls,
            )
            Xc = StandardScaler().fit_transform(Xc)
            Xc_tr, Xc_te, yc_tr, yc_te = train_test_split(Xc, yc, test_size=0.25, random_state=42)
            save_f64(p("xc_tr.bin"), Xc_tr)
            save_i64(p("yc_tr.bin"), yc_tr)
            save_f64(p("xc_te.bin"), Xc_te)

            clf_specs = [
                ("logistic", LogisticRegression(C=1.0, max_iter=300, tol=1e-6), 0.99),
                ("linear_svc", LinearSVC(C=1.0, loss="squared_hinge", dual=True, tol=1e-5, max_iter=2000, random_state=42), 0.98),
                ("svc_rbf", SVC(C=1.0, kernel="rbf", gamma="scale", tol=1e-4), 0.99),
                ("dt_clf", DecisionTreeClassifier(max_depth=6, random_state=42), 0.94),
                ("rf_clf", RandomForestClassifier(n_estimators=50, random_state=42), 0.92),
                ("gbdt_clf", HistGradientBoostingClassifier(max_iter=80, max_leaf_nodes=31, min_samples_leaf=10, random_state=42), 0.92),
                ("knn_clf", KNeighborsClassifier(n_neighbors=5), 0.99),
            ]
            for op, sk, min_agree in clf_specs:
                sk.fit(Xc_tr, yc_tr)
                ref = sk.predict(Xc_te)
                prob_file = p("prob.bin") if op in ("logistic", "svc_rbf") else ""
                if prob_file:
                    run_crater(op, p("xc_tr.bin"), p("yc_tr.bin"), len(Xc_tr), Xc_tr.shape[1], p("xc_te.bin"), len(Xc_te), p("c_out.bin"), prob_file)
                else:
                    run_crater(op, p("xc_tr.bin"), p("yc_tr.bin"), len(Xc_tr), Xc_tr.shape[1], p("xc_te.bin"), len(Xc_te), p("c_out.bin"))
                got = load_i64(p("c_out.bin"))
                agree = float(np.mean(got == ref))
                acc_cr = accuracy_score(yc_te, got)
                acc_sk = accuracy_score(yc_te, ref)
                extra = f"agree={agree:.3f} acc_cr={acc_cr:.3f} acc_sk={acc_sk:.3f}"
                ok = agree >= min_agree or abs(acc_cr - acc_sk) < 0.03
                if op == "logistic":
                    pr_got = load_f64(prob_file).reshape(-1, n_cls)
                    pr_ref = sk.predict_proba(Xc_te)
                    pe = float(np.max(np.abs(pr_got - pr_ref)))
                    ok = ok and pe < 2e-3
                    extra += f" prob_err={pe:.2e}"
                elif op == "svc_rbf" and n_cls == 2:
                    sc_got = load_f64(prob_file)
                    sc_ref = sk.decision_function(Xc_te)
                    se = float(np.max(np.abs(sc_got - sc_ref)))
                    ok = ok and se < 1e-2
                    extra += f" dec_err={se:.2e}"
                check(f"Clf({tag}): {op}", ok, extra)

        # ---- 4. KMeans ----
        Xb, _ = make_blobs(n_samples=600, n_features=6, centers=4, cluster_std=0.8, random_state=42)
        save_f64(p("xb.bin"), Xb)
        sk_km = KMeans(n_clusters=4, n_init=10, random_state=42).fit(Xb)
        run_crater("kmeans", p("xb.bin"), 600, 6, 4, p("km_lbl.bin"), p("km_inert.bin"))
        lbl_cr = load_i64(p("km_lbl.bin"))
        inert_cr = float(load_f64(p("km_inert.bin"))[0])
        ari = adjusted_rand_score(sk_km.labels_, lbl_cr)
        rel_inert = abs(inert_cr - sk_km.inertia_) / sk_km.inertia_
        check("Cluster: kmeans", ari > 0.99 and rel_inert < 1e-4, f"ARI={ari:.4f} rel_inertia_diff={rel_inert:.2e}")

        # ---- 5. PCA ----
        Xp = rng.normal(size=(400, 15))
        Xp[:, 0] *= 5.0
        Xp[:, 1] *= 3.0
        Xp[:, 2] *= 2.0
        save_f64(p("xp.bin"), Xp)
        sk_pca = PCA(n_components=5, svd_solver="full").fit(Xp)
        Z_ref = sk_pca.transform(Xp)
        run_crater("pca", p("xp.bin"), 400, 15, 5, p("pca_sv.bin"), p("pca_evr.bin"), p("pca_z.bin"))
        sv_got = load_f64(p("pca_sv.bin"))
        evr_got = load_f64(p("pca_evr.bin"))
        z_got = load_f64(p("pca_z.bin")).reshape(400, 5)
        sv_err = float(np.max(np.abs(sv_got - sk_pca.singular_values_)))
        evr_err = float(np.max(np.abs(evr_got - sk_pca.explained_variance_ratio_)))
        # Compare projections up to component sign
        z_err = float(max(min(np.max(np.abs(z_got[:, c] - Z_ref[:, c])), np.max(np.abs(z_got[:, c] + Z_ref[:, c]))) for c in range(5)))
        check("Decomp: pca", sv_err < 1e-8 and evr_err < 1e-8 and z_err < 1e-8, f"sv_err={sv_err:.2e} evr_err={evr_err:.2e} proj_err={z_err:.2e}")

        # ---- 6. Metrics ----
        ytc = rng.integers(0, 2, size=200, dtype=np.int64)
        ypc = rng.integers(0, 2, size=200, dtype=np.int64)
        ysc = rng.random(200)
        ytr = rng.normal(size=200)
        ypr = ytr + rng.normal(scale=0.3, size=200)
        save_i64(p("m_ytc.bin"), ytc)
        save_i64(p("m_ypc.bin"), ypc)
        save_f64(p("m_ysc.bin"), ysc)
        save_f64(p("m_ytr.bin"), ytr)
        save_f64(p("m_ypr.bin"), ypr)
        run_crater("metrics", p("m_ytc.bin"), p("m_ypc.bin"), p("m_ysc.bin"), 200, p("m_ytr.bin"), p("m_ypr.bin"), 200, p("m_out.bin"))
        got_m = load_f64(p("m_out.bin"))
        ref_m = np.array([
            accuracy_score(ytc, ypc),
            precision_score(ytc, ypc),
            recall_score(ytc, ypc),
            f1_score(ytc, ypc),
            roc_auc_score(ytc, ysc),
            mean_squared_error(ytr, ypr),
            mean_absolute_error(ytr, ypr),
            r2_score(ytr, ypr),
            adjusted_rand_score(ytc, ypc),
        ])
        m_err = float(np.max(np.abs(got_m - ref_m)))
        check("Metrics: all 9 scores", m_err < 1e-11, f"max_err={m_err:.2e}")

    print(f"\nParity summary: {passed} passed, {failed} failed")
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
