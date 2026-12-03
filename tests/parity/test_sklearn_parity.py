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

from scipy import sparse as sp
from sklearn.cluster import DBSCAN, KMeans
from sklearn.compose import ColumnTransformer
from sklearn.datasets import make_blobs, make_classification, make_regression
from sklearn.decomposition import PCA, TruncatedSVD
from sklearn.naive_bayes import GaussianNB, MultinomialNB
from sklearn.pipeline import Pipeline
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

        # ---- 7. Weighted Metrics ----
        wc = rng.uniform(0.2, 3.0, size=200)
        wr = rng.uniform(0.2, 3.0, size=200)
        save_f64(p("m_wc.bin"), wc)
        save_f64(p("m_wr.bin"), wr)
        run_crater("metrics_w", p("m_ytc.bin"), p("m_ypc.bin"), p("m_wc.bin"), 200, p("m_ytr.bin"), p("m_ypr.bin"), p("m_wr.bin"), 200, p("mw_out.bin"))
        got_mw = load_f64(p("mw_out.bin"))
        ref_mw = np.array([
            accuracy_score(ytc, ypc, sample_weight=wc),
            mean_squared_error(ytr, ypr, sample_weight=wr),
            r2_score(ytr, ypr, sample_weight=wr),
        ])
        mw_err = float(np.max(np.abs(got_mw - ref_mw)))
        check("Metrics: weighted acc/mse/r2", mw_err < 1e-11, f"max_err={mw_err:.2e}")

        # ---- 8. Weighted Regression & HistGBDT v2 (NaN, MAE, Quantile) ----
        sw_tr = rng.uniform(0.3, 3.0, size=len(Xr_tr))
        save_f64(p("sw_tr.bin"), sw_tr)
        for algo, sk, tol in [
            ("ols", LinearRegression(), 1e-7),
            ("ridge", Ridge(alpha=1.5), 1e-7),
            ("lasso", Lasso(alpha=0.1, max_iter=2000, tol=1e-6), 5e-3),
            ("enet", ElasticNet(alpha=0.15, l1_ratio=0.5, max_iter=2000, tol=1e-6), 5e-3),
            ("dt_reg", DecisionTreeRegressor(max_depth=6, random_state=42), 0.15),
            ("gbdt_reg", HistGradientBoostingRegressor(max_iter=60, max_leaf_nodes=15, min_samples_leaf=10, random_state=42), 0.15),
        ]:
            sk.fit(Xr_tr, yr_tr, sample_weight=sw_tr)
            ref = sk.predict(Xr_te)
            run_crater("reg_w", algo, p("xr_tr.bin"), p("yr_tr.bin"), p("sw_tr.bin"), len(Xr_tr), Xr_tr.shape[1], p("xr_te.bin"), len(Xr_te), p("rw_out.bin"))
            got = load_f64(p("rw_out.bin"))
            if algo in ("dt_reg", "gbdt_reg"):
                r2_cr = r2_score(yr_te, got)
                r2_sk = r2_score(yr_te, ref)
                check(f"Weighted Reg: {algo}", abs(r2_cr - r2_sk) < 0.05, f"r2_cr={r2_cr:.4f} r2_sk={r2_sk:.4f}")
            else:
                err = float(np.max(np.abs(got - ref)))
                check(f"Weighted Reg: {algo}", err < tol, f"max_err={err:.2e}")

        # HistGBDT MAE & Quantile(0.8)
        for algo, sk_loss, sk_kw in [
            ("gbdt_mae", "absolute_error", {}),
            ("gbdt_q80", "quantile", {"quantile": 0.8}),
        ]:
            sk = HistGradientBoostingRegressor(loss=sk_loss, max_iter=80, max_leaf_nodes=15, min_samples_leaf=10, random_state=42, **sk_kw)
            sk.fit(Xr_tr, yr_tr)
            ref = sk.predict(Xr_te)
            run_crater("reg_w", algo, p("xr_tr.bin"), p("yr_tr.bin"), p("sw_tr.bin"), len(Xr_tr), Xr_tr.shape[1], p("xr_te.bin"), len(Xr_te), p("g2_out.bin"))
            got = load_f64(p("g2_out.bin"))
            if algo == "gbdt_mae":
                mae_cr = mean_absolute_error(yr_te, got)
                mae_sk = mean_absolute_error(yr_te, ref)
                check("HistGBDT v2: MAE loss", mae_cr < mae_sk * 1.35 and r2_score(yr_te, got) > 0.70, f"mae_cr={mae_cr:.2f} mae_sk={mae_sk:.2f}")
            else:
                cov_cr = float(np.mean(yr_te <= got))
                cov_sk = float(np.mean(yr_te <= ref))
                check("HistGBDT v2: Quantile(0.8)", abs(cov_cr - 0.8) < 0.12, f"cov_cr={cov_cr:.3f} cov_sk={cov_sk:.3f}")

        # HistGBDT with native NaNs (Reg)
        Xr_tr_nan = Xr_tr.copy()
        Xr_te_nan = Xr_te.copy()
        Xr_tr_nan[rng.random(Xr_tr_nan.shape) < 0.12] = np.nan
        Xr_te_nan[rng.random(Xr_te_nan.shape) < 0.12] = np.nan
        save_f64(p("xr_tr_nan.bin"), Xr_tr_nan)
        save_f64(p("xr_te_nan.bin"), Xr_te_nan)
        sk_gn = HistGradientBoostingRegressor(max_iter=80, max_leaf_nodes=15, min_samples_leaf=10, random_state=42).fit(Xr_tr_nan, yr_tr)
        run_crater("reg_w", "gbdt_nan", p("xr_tr_nan.bin"), p("yr_tr.bin"), p("sw_tr.bin"), len(Xr_tr_nan), Xr_tr_nan.shape[1], p("xr_te_nan.bin"), len(Xr_te_nan), p("gn_out.bin"))
        got_gn = load_f64(p("gn_out.bin"))
        r2_gn_cr = r2_score(yr_te, got_gn)
        r2_gn_sk = r2_score(yr_te, sk_gn.predict(Xr_te_nan))
        check("HistGBDT v2: Reg with NaNs", r2_gn_cr > 0.65 and abs(r2_gn_cr - r2_gn_sk) < 0.08, f"r2_cr={r2_gn_cr:.4f} r2_sk={r2_gn_sk:.4f}")

        # ---- 9. Weighted, Balanced, Platt SVC, NaN GBDT, Pipeline, GaussianNB ----
        for n_cls, tag in [(2, "binary"), (3, "multiclass")]:
            Xc, yc = make_classification(
                n_samples=480, n_features=10, n_informative=7, n_redundant=1,
                n_classes=n_cls, n_clusters_per_class=1,
                weights=[0.75, 0.25] if n_cls == 2 else [0.6, 0.25, 0.15],
                random_state=100 + n_cls,
            )
            Xc = StandardScaler().fit_transform(Xc)
            Xc_tr, Xc_te, yc_tr, yc_te = train_test_split(Xc, yc, test_size=0.25, random_state=42)
            swc = rng.uniform(0.3, 3.0, size=len(Xc_tr))
            save_f64(p("xc_tr.bin"), Xc_tr)
            save_i64(p("yc_tr.bin"), yc_tr)
            save_f64(p("swc.bin"), swc)
            save_f64(p("xc_te.bin"), Xc_te)

            sk = LogisticRegression(C=1.0, max_iter=300, tol=1e-6).fit(Xc_tr, yc_tr, sample_weight=swc)
            run_crater("clf_v1", "logistic_w", p("xc_tr.bin"), p("yc_tr.bin"), p("swc.bin"), len(Xc_tr), Xc_tr.shape[1], p("xc_te.bin"), len(Xc_te), p("cy.bin"), p("cp.bin"))
            pe = float(np.max(np.abs(load_f64(p("cp.bin")).reshape(-1, n_cls) - sk.predict_proba(Xc_te))))
            check(f"Weighted Clf({tag}): logistic", pe < 3e-3, f"prob_err={pe:.2e}")

            sk = LogisticRegression(C=1.0, max_iter=300, tol=1e-6, class_weight="balanced").fit(Xc_tr, yc_tr)
            run_crater("clf_v1", "logistic_bal", p("xc_tr.bin"), p("yc_tr.bin"), "none", len(Xc_tr), Xc_tr.shape[1], p("xc_te.bin"), len(Xc_te), p("cy.bin"), p("cp.bin"))
            pe = float(np.max(np.abs(load_f64(p("cp.bin")).reshape(-1, n_cls) - sk.predict_proba(Xc_te))))
            check(f"Balanced Clf({tag}): logistic", pe < 3e-3, f"prob_err={pe:.2e}")

            sk = SVC(C=1.0, kernel="rbf", gamma="scale", probability=True, random_state=42).fit(Xc_tr, yc_tr)
            run_crater("clf_v1", "svc_platt", p("xc_tr.bin"), p("yc_tr.bin"), "none", len(Xc_tr), Xc_tr.shape[1], p("xc_te.bin"), len(Xc_te), p("cy.bin"), p("cp.bin"))
            pr_cr = load_f64(p("cp.bin")).reshape(-1, n_cls)
            acc_cr = accuracy_score(yc_te, np.argmax(pr_cr, axis=1))
            acc_sk = accuracy_score(yc_te, sk.predict(Xc_te))
            row_sum_err = float(np.max(np.abs(pr_cr.sum(axis=1) - 1.0)))
            check(f"Platt SVC({tag}): predict_proba", abs(acc_cr - acc_sk) < 0.05 and row_sum_err < 1e-9, f"acc_cr={acc_cr:.3f} acc_sk={acc_sk:.3f}")

            sk = GaussianNB(var_smoothing=1e-9).fit(Xc_tr, yc_tr)
            run_crater("clf_v1", "gaussian_nb", p("xc_tr.bin"), p("yc_tr.bin"), "none", len(Xc_tr), Xc_tr.shape[1], p("xc_te.bin"), len(Xc_te), p("cy.bin"), p("cp.bin"))
            pe = float(np.max(np.abs(load_f64(p("cp.bin")).reshape(-1, n_cls) - sk.predict_proba(Xc_te))))
            check(f"NaiveBayes({tag}): GaussianNB", pe < 1e-10, f"prob_err={pe:.2e}")

            if n_cls == 2:
                sk = GaussianNB(var_smoothing=1e-9).fit(Xc_tr, yc_tr, sample_weight=swc)
                run_crater("clf_v1", "gaussian_nb", p("xc_tr.bin"), p("yc_tr.bin"), p("swc.bin"), len(Xc_tr), Xc_tr.shape[1], p("xc_te.bin"), len(Xc_te), p("cy.bin"), p("cp.bin"))
                pe = float(np.max(np.abs(load_f64(p("cp.bin")).reshape(-1, n_cls) - sk.predict_proba(Xc_te))))
                check("NaiveBayes(binary): GaussianNB weighted", pe < 1e-10, f"prob_err={pe:.2e}")

                for algo, sk_est in [
                    ("linear_svc_w", LinearSVC(C=1.0, loss="squared_hinge", dual=True, tol=1e-5, max_iter=2000, random_state=42)),
                    ("linear_svc_bal", LinearSVC(C=1.0, loss="squared_hinge", dual=True, class_weight="balanced", tol=1e-5, max_iter=2000, random_state=42)),
                    ("svc_rbf_w", SVC(C=1.0, kernel="rbf", gamma="scale", tol=1e-4)),
                    ("dt_clf_w", DecisionTreeClassifier(max_depth=6, random_state=42)),
                ]:
                    use_w = algo.endswith("_w")
                    if use_w:
                        sk_est.fit(Xc_tr, yc_tr, sample_weight=swc)
                    else:
                        sk_est.fit(Xc_tr, yc_tr)
                    run_crater("clf_v1", algo, p("xc_tr.bin"), p("yc_tr.bin"), p("swc.bin") if use_w else "none", len(Xc_tr), Xc_tr.shape[1], p("xc_te.bin"), len(Xc_te), p("cy.bin"))
                    got = load_i64(p("cy.bin"))
                    agree = float(np.mean(got == sk_est.predict(Xc_te)))
                    check(f"Weighted/Bal Clf(binary): {algo}", agree >= 0.92, f"agree={agree:.3f}")

                Xc_tr_nan = Xc_tr.copy()
                Xc_te_nan = Xc_te.copy()
                Xc_tr_nan[rng.random(Xc_tr_nan.shape) < 0.12] = np.nan
                Xc_te_nan[rng.random(Xc_te_nan.shape) < 0.12] = np.nan
                save_f64(p("xc_tr_nan.bin"), Xc_tr_nan)
                save_f64(p("xc_te_nan.bin"), Xc_te_nan)
                sk_gcn = HistGradientBoostingClassifier(max_iter=60, max_leaf_nodes=15, min_samples_leaf=10, random_state=42).fit(Xc_tr_nan, yc_tr)
                run_crater("clf_v1", "gbdt_clf_nan", p("xc_tr_nan.bin"), p("yc_tr.bin"), "none", len(Xc_tr_nan), Xc_tr_nan.shape[1], p("xc_te_nan.bin"), len(Xc_te_nan), p("cy.bin"))
                acc_cr = accuracy_score(yc_te, load_i64(p("cy.bin")))
                acc_sk = accuracy_score(yc_te, sk_gcn.predict(Xc_te_nan))
                check("HistGBDT v2: Clf with NaNs", abs(acc_cr - acc_sk) < 0.06 and acc_cr > 0.80, f"acc_cr={acc_cr:.3f} acc_sk={acc_sk:.3f}")

                X_raw = Xc * 10.0 + 5.0
                Xr_p_tr, Xr_p_te, yr_p_tr, yr_p_te = train_test_split(X_raw, yc, test_size=0.25, random_state=42)
                save_f64(p("xp_tr.bin"), Xr_p_tr)
                save_i64(p("yp_tr.bin"), yr_p_tr)
                save_f64(p("xp_te.bin"), Xr_p_te)
                sk_pipe = Pipeline([("ss", StandardScaler()), ("lr", LogisticRegression(C=1.0, max_iter=300, tol=1e-6))]).fit(Xr_p_tr, yr_p_tr)
                run_crater("clf_v1", "pipeline_ss_log", p("xp_tr.bin"), p("yp_tr.bin"), "none", len(Xr_p_tr), Xr_p_tr.shape[1], p("xp_te.bin"), len(Xr_p_te), p("cy.bin"), p("cp.bin"))
                pe = float(np.max(np.abs(load_f64(p("cp.bin")).reshape(-1, 2) - sk_pipe.predict_proba(Xr_p_te))))
                check("Pipeline: StandardScaler -> Logistic", pe < 2e-3, f"prob_err={pe:.2e}")

        # ---- 10. Sparse CSR Solvers ----
        Xs_full = rng.normal(size=(400, 30))
        Xs_full[rng.random(Xs_full.shape) < 0.75] = 0.0
        w_sp = np.zeros(30)
        w_sp[:6] = [2.0, -1.5, 1.0, -2.5, 0.8, 1.2]
        ys_reg = Xs_full @ w_sp + 0.7 + rng.normal(scale=0.3, size=400)
        ys_bin = (ys_reg > 0.7).astype(np.int64)
        ys_mc = np.digitize(ys_reg, [-0.5, 1.8]).astype(np.int64)
        Xs_tr, Xs_te, ys_tr, ys_te, yb_tr, yb_te, ym_tr, ym_te = train_test_split(
            Xs_full, ys_reg, ys_bin, ys_mc, test_size=0.25, random_state=42
        )
        save_f64(p("xs_tr.bin"), Xs_tr)
        save_f64(p("xs_te.bin"), Xs_te)
        save_f64(p("ys_tr.bin"), ys_tr)
        save_i64(p("yb_tr.bin"), yb_tr)
        save_i64(p("ym_tr.bin"), ym_tr)
        Sp_tr = sp.csr_matrix(Xs_tr)
        Sp_te = sp.csr_matrix(Xs_te)

        for algo, sk, tol in [
            ("ridge", Ridge(alpha=1.5, tol=1e-10), 1e-6),
            ("lasso", Lasso(alpha=0.1, max_iter=2000, tol=1e-6), 5e-3),
            ("enet", ElasticNet(alpha=0.15, l1_ratio=0.5, max_iter=2000, tol=1e-6), 5e-3),
            ("linear_svr", LinearSVR(C=1.0, epsilon=0.1, loss="squared_epsilon_insensitive", dual=True, tol=1e-5, max_iter=2000, random_state=42), 5e-2),
        ]:
            sk.fit(Sp_tr, ys_tr)
            ref = sk.predict(Sp_te)
            run_crater("csr_reg", algo, p("xs_tr.bin"), p("ys_tr.bin"), len(Xs_tr), Xs_tr.shape[1], p("xs_te.bin"), len(Xs_te), p("sr_out.bin"))
            got = load_f64(p("sr_out.bin"))
            err = float(np.max(np.abs(got - ref)))
            check(f"Sparse CSR Reg: {algo}", err < tol, f"max_err={err:.2e}")

        for tag, yfile, yref, n_c in [("binary", p("yb_tr.bin"), yb_tr, 2), ("multiclass", p("ym_tr.bin"), ym_tr, 3)]:
            sk = LogisticRegression(C=1.0, max_iter=300, tol=1e-6).fit(Sp_tr, yref)
            run_crater("csr_clf", "logistic", p("xs_tr.bin"), yfile, len(Xs_tr), Xs_tr.shape[1], p("xs_te.bin"), len(Xs_te), p("sy.bin"), p("sp.bin"))
            pe = float(np.max(np.abs(load_f64(p("sp.bin")).reshape(-1, n_c) - sk.predict_proba(Sp_te))))
            check(f"Sparse CSR Clf({tag}): logistic", pe < 3e-3, f"prob_err={pe:.2e}")

        sk_lsvc = LinearSVC(C=1.0, loss="squared_hinge", dual=True, tol=1e-5, max_iter=2000, random_state=42).fit(Sp_tr, yb_tr)
        run_crater("csr_clf", "linear_svc", p("xs_tr.bin"), p("yb_tr.bin"), len(Xs_tr), Xs_tr.shape[1], p("xs_te.bin"), len(Xs_te), p("sy.bin"))
        agree = float(np.mean(load_i64(p("sy.bin")) == sk_lsvc.predict(Sp_te)))
        check("Sparse CSR Clf(binary): linear_svc", agree >= 0.98, f"agree={agree:.3f}")

        # ---- 11. MultinomialNB (Dense & Sparse CSR) ----
        X_cnt = rng.poisson(lam=1.2, size=(300, 20)).astype(np.float64)
        y_cnt = np.arange(300, dtype=np.int64) % 3
        for c in range(3):
            X_cnt[y_cnt == c, c * 6 : (c + 1) * 6] += 3.0
        Xcnt_tr, Xcnt_te, ycnt_tr, ycnt_te = train_test_split(X_cnt, y_cnt, test_size=0.25, random_state=42)
        save_f64(p("xcnt_tr.bin"), Xcnt_tr)
        save_i64(p("ycnt_tr.bin"), ycnt_tr)
        save_f64(p("xcnt_te.bin"), Xcnt_te)
        sk_mnb = MultinomialNB(alpha=1.0, fit_prior=True).fit(Xcnt_tr, ycnt_tr)
        ref_mnb = sk_mnb.predict_proba(Xcnt_te)
        for algo in ("multinomial_nb", "multinomial_nb_csr"):
            run_crater("clf_v1", algo, p("xcnt_tr.bin"), p("ycnt_tr.bin"), "none", len(Xcnt_tr), Xcnt_tr.shape[1], p("xcnt_te.bin"), len(Xcnt_te), p("cy.bin"), p("cp.bin"))
            pe = float(np.max(np.abs(load_f64(p("cp.bin")).reshape(-1, 3) - ref_mnb)))
            check(f"NaiveBayes: {algo}", pe < 1e-11, f"prob_err={pe:.2e}")

        # ---- 12. Weighted KMeans & DBSCAN (Euclidean + Manhattan) ----
        sw_km = rng.uniform(0.5, 3.0, size=600)
        save_f64(p("sw_km.bin"), sw_km)
        sk_kmw = KMeans(n_clusters=4, n_init=10, random_state=42).fit(Xb, sample_weight=sw_km)
        run_crater("kmeans_w", p("xb.bin"), p("sw_km.bin"), 600, 6, 4, p("kmw_lbl.bin"), p("kmw_inert.bin"))
        ari_w = adjusted_rand_score(sk_kmw.labels_, load_i64(p("kmw_lbl.bin")))
        rel_iw = abs(float(load_f64(p("kmw_inert.bin"))[0]) - sk_kmw.inertia_) / sk_kmw.inertia_
        check("Cluster: kmeans weighted", ari_w > 0.99 and rel_iw < 1e-3, f"ARI={ari_w:.4f} rel_diff={rel_iw:.2e}")

        Xdb, _ = make_blobs(n_samples=240, n_features=4, centers=3, cluster_std=0.45, random_state=42)
        Xdb = np.vstack([Xdb, np.array([[25.0, 25.0, 25.0, 25.0], [-25.0, -25.0, -25.0, -25.0]])])
        save_f64(p("xdb.bin"), Xdb)
        for mname, sk_m, eps in [("euc", "euclidean", 1.5), ("l1", "manhattan", 2.5)]:
            sk_db = DBSCAN(eps=eps, min_samples=5, metric=sk_m).fit(Xdb)
            run_crater("dbscan", mname, p("xdb.bin"), len(Xdb), 4, eps, 5, p("db_lbl.bin"))
            got_db = load_i64(p("db_lbl.bin"))
            exact = bool(np.array_equal(got_db, sk_db.labels_))
            ari_db = adjusted_rand_score(sk_db.labels_, got_db)
            check(f"Cluster: DBSCAN({sk_m})", exact or ari_db > 0.999, f"exact={exact} ARI={ari_db:.4f}")

        # ---- 13. TruncatedSVD (Dense & Sparse CSR on spiked sparse matrix) ----
        X_tsvd = Xs_tr.copy()
        for c in range(5):
            X_tsvd[:, c * 6 : (c + 1) * 6] *= (6.0 - c)
        save_f64(p("x_tsvd.bin"), X_tsvd)
        sk_tsvd = TruncatedSVD(n_components=5, n_iter=7, random_state=42).fit(sp.csr_matrix(X_tsvd))
        for mode in ("dense", "csr"):
            run_crater("tsvd", mode, p("x_tsvd.bin"), len(X_tsvd), X_tsvd.shape[1], 5, p("ts_sv.bin"), p("ts_evr.bin"))
            sv_e = float(np.max(np.abs(load_f64(p("ts_sv.bin")) - sk_tsvd.singular_values_)))
            evr_e = float(np.max(np.abs(load_f64(p("ts_evr.bin")) - sk_tsvd.explained_variance_ratio_)))
            check(f"Decomp: TruncatedSVD({mode})", sv_e < 1e-3 and evr_e < 1e-4, f"sv_err={sv_e:.2e} evr_err={evr_e:.2e}")

        # ---- 14. Multi-Output Ridge & ColumnTransformer ----
        Y_multi = np.column_stack([yr_tr, yr_tr * 0.5 - 2.0, -yr_tr + 3.0 * Xr_tr[:, 0]])
        save_f64(p("ymulti.bin"), Y_multi)
        sk_mr = Ridge(alpha=1.5).fit(Xr_tr, Y_multi)
        ref_mr = sk_mr.predict(Xr_te)
        run_crater("multi_ridge", p("xr_tr.bin"), p("ymulti.bin"), len(Xr_tr), Xr_tr.shape[1], 3, p("xr_te.bin"), len(Xr_te), p("mr_out.bin"))
        err_mr = float(np.max(np.abs(load_f64(p("mr_out.bin")).reshape(-1, 3) - ref_mr)))
        check("MultiOutput: Ridge (3 targets)", err_mr < 1e-7, f"max_err={err_mr:.2e}")

        Xct = rng.normal(loc=3.0, scale=2.0, size=(120, 5))
        save_f64(p("xct.bin"), Xct)
        sk_ct = ColumnTransformer([
            ("ss", StandardScaler(), [0, 1]),
            ("mm", MinMaxScaler(), [2, 3]),
            ("pt", "passthrough", [4]),
        ]).fit_transform(Xct)
        run_crater("col_transformer", p("xct.bin"), 120, 5, p("ct_out.bin"))
        err_ct = float(np.max(np.abs(load_f64(p("ct_out.bin")).reshape(120, 5) - sk_ct)))
        check("ColumnTransformer: Std+MinMax+Pass", err_ct < 1e-11, f"max_err={err_ct:.2e}")

    print(f"\nParity summary: {passed} passed, {failed} failed")
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
