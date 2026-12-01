"""DM-001 v2 model development (developer role: dev.quant).

Changes versus v1 (each answers a v1 validation finding or the v2 brief):
  * Logistic baseline on a de-duplicated feature set (eq_tl dropped: eq_tl = 1/tl_ta - 1, Spearman -0.98) and C
    tuned by expanding-window yearly CV.
  * XGBoost challenger tuned by the same CV; a MONOTONE-CONSTRAINED variant is evaluated (v1 finding: lower cash
    lowered risk).
  * Additional benchmarks: v1 random forest and the unfitted Altman Z'' (book) score.
  * Class-weighting experiment (weighted vs unweighted).
  * Calibration: point-in-time Platt (fit on 2019-20) versus THROUGH-THE-CYCLE (Platt slope, intercept shifted so
    the mean predicted rate on the 2010-2020 development sample equals its long-run observed rate). Chosen on
    development data only (v1 High finding: 1.94x OOT over-prediction).
  * Pre-declared champion rule (written before results): XGBoost becomes champion only if
      test PR-AUC >= logistic + 0.01  AND  OOT AUC >= logistic OOT AUC - 0.01;
    otherwise the more interpretable logistic model is champion. RF and Altman are benchmarks only.
Data provenance: features from REAL SEC XBRL filings; target is a DERIVED PROXY label (not observed default).
Run: python -m finintel.quant.develop  -> artifacts/quant/v2/{metrics.json, *.joblib}, docs/models/figures/*.png
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.special import expit, logit
from sklearn.calibration import calibration_curve
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, brier_score_loss, confusion_matrix, precision_recall_curve,
                             roc_auc_score, roc_curve)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from finintel.mlops.versioning import file_sha256
from finintel.quant.analysis import SPLITS, split
from finintel.quant.features import FEATURES, Winsorizer, build_model_frame

ROOT = Path(__file__).resolve().parents[2]
PANEL = ROOT / "data" / "processed" / "fundamentals_panel.csv"
OUT = ROOT / "artifacts" / "quant" / "v2"
FIG = ROOT / "docs" / "models" / "figures"
SEED = 42
LR_FEATURES = [f for f in FEATURES if f != "eq_tl"]
# Monotone directions (+1 raises risk as the feature increases), from credit theory; 0 = unconstrained.
MONOTONE = {"wc_ta": -1, "re_ta": -1, "ebit_ta": -1, "eq_tl": -1, "sales_ta": 0, "tl_ta": 1, "ltd_ta": 1, "cash_ta": -1,
            "cfo_tl": -1, "roa": -1, "current_ratio": -1, "log_icr": -1, "log_assets": -1, "rev_growth": 0, "d_tl_ta": 1,
            "d_roa": -1, "miss_interest": 0, "miss_ltd": 0}


from finintel.quant.calibration import AltmanZ, Calibrated  # noqa: E402  (importable so pickles load anywhere)


# ------------------------------------------------------------------------------------------ metrics
def ks(y, p):
    f, t, _ = roc_curve(y, p)
    return float(np.max(t - f))


def brier_decomposition(y, p, bins: int = 10) -> dict:
    """Murphy (1973): Brier = reliability - resolution + uncertainty (exact for binned forecasts)."""
    df = pd.DataFrame({"y": y, "p": p})
    df["b"] = pd.qcut(df.p.rank(method="first"), bins, labels=False)
    g = df.groupby("b").agg(n=("y", "size"), o=("y", "mean"), f=("p", "mean"))
    ybar, n = df.y.mean(), len(df)
    rel = float((g.n * (g.f - g.o) ** 2).sum() / n)
    res = float((g.n * (g.o - ybar) ** 2).sum() / n)
    unc = float(ybar * (1 - ybar))
    ece = float((g.n * (g.f - g.o).abs()).sum() / n)
    return {"brier": float(brier_score_loss(y, p)), "reliability": rel, "resolution": res, "uncertainty": unc,
            "brier_skill_score": float(1 - brier_score_loss(y, p) / unc), "ece": ece}


def bootstrap_auc(y, p, n=300, seed=0) -> list[float]:
    rng = np.random.default_rng(seed)
    a = []
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        if y[i].min() != y[i].max():
            a.append(roc_auc_score(y[i], p[i]))
    return [float(np.quantile(a, 0.025)), float(np.quantile(a, 0.975))]


def evaluate(y, p, thr: float) -> dict:
    pred = (p >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    fo, mp = calibration_curve(y, p, n_bins=10, strategy="quantile")
    return {"n": int(len(y)), "event_rate": float(y.mean()), "roc_auc": float(roc_auc_score(y, p)), "roc_auc_ci95": bootstrap_auc(y, p),
            "pr_auc": float(average_precision_score(y, p)), "ks": ks(y, p), "mean_predicted": float(p.mean()),
            "pred_to_obs": float(p.mean() / y.mean()), **brier_decomposition(y, p),
            "threshold": thr, "confusion": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
            "precision": float(tp / max(tp + fp, 1)), "recall": float(tp / max(tp + fn, 1)),
            "calibration_curve": {"mean_predicted": mp.round(5).tolist(), "observed": fo.round(5).tolist()}}


def threshold_table(y, p):
    rows = []
    for q in (0.5, 0.7, 0.8, 0.9, 0.95, 0.98):
        t = float(np.quantile(p, q))
        pr = p >= t
        tp, fp, fn = int((pr & (y == 1)).sum()), int((pr & (y == 0)).sum()), int((~pr & (y == 1)).sum())
        rows.append({"flag_top_pct": round(100 * (1 - q), 1), "threshold": t, "flagged": int(pr.sum()),
                     "precision": tp / max(tp + fp, 1), "recall": tp / max(tp + fn, 1), "tp": tp, "fp": fp, "fn": fn})
    return rows


def curves(y, p, n=60):
    f, t, _ = roc_curve(y, p)
    pr, rc, _ = precision_recall_curve(y, p)
    i = np.linspace(0, len(f) - 1, n).astype(int)
    j = np.linspace(0, len(pr) - 1, n).astype(int)
    return {"roc": {"fpr": f[i].round(4).tolist(), "tpr": t[i].round(4).tolist()},
            "pr": {"recall": rc[j].round(4).tolist(), "precision": pr[j].round(4).tolist()}}


# ------------------------------------------------------------------------------------------ models
def year_folds(years: pd.Series, min_train_years: int = 5):
    u = sorted(years.unique())
    for i in range(min_train_years, len(u)):
        yield np.where(years < u[i])[0], np.where(years == u[i])[0]


def tune(make, grid: list[dict], X, y, years) -> tuple[dict, list[dict]]:
    res = []
    for g in grid:
        s = []
        for tr, va in year_folds(years):
            m = make(**g).fit(X.iloc[tr], y[tr])
            s.append(average_precision_score(y[va], m.predict_proba(X.iloc[va])[:, 1]))
        res.append({**g, "cv_pr_auc_mean": float(np.mean(s)), "cv_pr_auc_std": float(np.std(s))})
    best = max(res, key=lambda r: r["cv_pr_auc_mean"])
    return {k: best[k] for k in grid[0]}, res


def make_lr(C=0.1, weighted=True):
    return Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler()),
                     ("clf", LogisticRegression(C=C, max_iter=3000, class_weight="balanced" if weighted else None))])


def make_xgb(pos_weight=1.0, monotone=False, **p):
    kw = dict(n_estimators=400, learning_rate=0.03, max_depth=4, min_child_weight=10, subsample=0.8, colsample_bytree=0.8,
              reg_lambda=1.0, eval_metric="aucpr", n_jobs=4, random_state=SEED, tree_method="hist", scale_pos_weight=pos_weight)
    kw.update(p)
    if monotone:
        kw["monotone_constraints"] = "(" + ",".join(str(MONOTONE[f]) for f in FEATURES) + ")"
    return XGBClassifier(**kw)


# ------------------------------------------------------------------------------------------ analyses
def shap_analysis(xgb, X: pd.DataFrame) -> dict:
    import shap
    sv = shap.TreeExplainer(xgb).shap_values(X)
    imp = sorted([{"feature": f, "mean_abs_shap": float(np.abs(sv[:, i]).mean())} for i, f in enumerate(FEATURES)],
                 key=lambda r: -r["mean_abs_shap"])
    dep = {}
    for r in imp[:4]:
        f = r["feature"]
        i = FEATURES.index(f)
        d = pd.DataFrame({"x": X[f], "s": sv[:, i]}).dropna()
        d["bin"] = pd.qcut(d.x.rank(method="first"), 10, labels=False)
        g = d.groupby("bin").agg(x=("x", "median"), shap=("s", "mean"))
        dep[f] = g.round(4).to_dict(orient="records")
    return {"global": imp, "dependence_deciles": dep}


def rolling_lr_coefficients(frame: pd.DataFrame, C: float) -> dict:
    """Refit the logistic model on rolling 5-year windows; sign flips indicate unstable relationships."""
    out = {}
    for end in range(2014, 2019):
        d = frame[frame.fiscal_year.between(end - 4, end)]
        w = Winsorizer().fit(d[LR_FEATURES])
        m = make_lr(C).fit(w.transform(d[LR_FEATURES]), d.target)
        out[f"{end - 4}-{end}"] = dict(zip(LR_FEATURES, m.named_steps["clf"].coef_[0].round(4).tolist()))
    signs = {f: sorted({np.sign(v[f]) for v in out.values()}) for f in LR_FEATURES}
    return {"windows": out, "sign_flips": [f for f, s in signs.items() if len(s) > 1]}


def sensitivity(model, X: pd.DataFrame) -> list[dict]:
    base = model.predict_proba(X)[:, 1].mean()
    rows = []
    for f in [x for x in FEATURES if not x.startswith("miss_")]:
        for k in (-1.0, -0.5, 0.5, 1.0):
            Xs = X.copy()
            Xs[f] = Xs[f] + k * X[f].std()
            rows.append({"feature": f, "shock_sd": k, "mean_delta": float(model.predict_proba(Xs)[:, 1].mean() - base)})
    return rows


def scenario(model, X: pd.DataFrame) -> dict:
    """Macro-style stress on fundamentals: ROA and EBIT/assets -2pp, CFO/liabilities -2pp, liabilities/assets +5pp."""
    base = model.predict_proba(X)[:, 1]
    Xs = X.copy()
    for f, d in (("roa", -0.02), ("ebit_ta", -0.02), ("cfo_tl", -0.02), ("tl_ta", 0.05)):
        Xs[f] = Xs[f] + d
    if "eq_tl" in Xs:
        Xs["eq_tl"] = (1 - Xs["tl_ta"]) / Xs["tl_ta"]
    s = model.predict_proba(Xs)[:, 1]
    return {"mean_base": float(base.mean()), "mean_stressed": float(s.mean()), "multiplier": float(s.mean() / base.mean()),
            "share_crossing_policy_threshold": None}


def figures(results: dict, y_test: np.ndarray, preds: dict[str, np.ndarray], shap_imp: list[dict]) -> list[str]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    FIG.mkdir(parents=True, exist_ok=True)
    paths = []
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.5))
    for name, p in preds.items():
        f, t, _ = roc_curve(y_test, p)
        ax[0].plot(f, t, label=f"{name} (AUC {roc_auc_score(y_test, p):.3f})")
        pr, rc, _ = precision_recall_curve(y_test, p)
        ax[1].plot(rc, pr, label=f"{name} (AP {average_precision_score(y_test, p):.3f})")
        fo, mp = calibration_curve(y_test, p, n_bins=10, strategy="quantile")
        ax[2].plot(mp, fo, marker="o", label=name)
    ax[0].plot([0, 1], [0, 1], "k--", lw=0.8); ax[0].set(title="ROC (test 2021-22)", xlabel="FPR", ylabel="TPR")
    ax[1].axhline(y_test.mean(), color="k", ls="--", lw=0.8); ax[1].set(title="Precision-recall (test)", xlabel="Recall", ylabel="Precision")
    m = max(max(v.max() for v in preds.values()), 0.3)
    ax[2].plot([0, m], [0, m], "k--", lw=0.8); ax[2].set(title="Calibration (test, deciles)", xlabel="Mean predicted", ylabel="Observed")
    for a in ax:
        a.legend(fontsize=7)
    fig.tight_layout(); p = FIG / "dm001_v2_roc_pr_calibration.png"; fig.savefig(p, dpi=110); plt.close(fig); paths.append(str(p.relative_to(ROOT)))
    fig, a = plt.subplots(figsize=(7, 5))
    top = shap_imp[:12][::-1]
    a.barh([r["feature"] for r in top], [r["mean_abs_shap"] for r in top]); a.set(title="XGBoost mean |SHAP| (test)", xlabel="mean |SHAP| (log-odds)")
    fig.tight_layout(); p = FIG / "dm001_v2_shap.png"; fig.savefig(p, dpi=110); plt.close(fig); paths.append(str(p.relative_to(ROOT)))
    return paths


# ------------------------------------------------------------------------------------------ main
def main() -> dict:
    import mlflow
    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    panel = pd.read_csv(PANEL)
    frame = build_model_frame(panel)
    sp = split(frame)
    y = {k: v.target.to_numpy() for k, v in sp.items()}
    win = Winsorizer().fit(sp["train"][FEATURES])
    Xw = {k: win.transform(v[FEATURES]) for k, v in sp.items()}
    years = sp["train"].fiscal_year
    pos_w = float((y["train"] == 0).sum() / (y["train"] == 1).sum())

    lr_best, lr_grid = tune(lambda C: make_lr(C), [{"C": c} for c in (0.001, 0.01, 0.1, 1.0, 10.0)], Xw["train"][LR_FEATURES], y["train"], years)
    xgb_grid_def = [dict(max_depth=d, learning_rate=lr, n_estimators=n, min_child_weight=m)
                    for d in (3, 4, 6) for lr, n in ((0.03, 400), (0.1, 150)) for m in (5, 20)]
    xgb_best, xgb_grid = tune(lambda **g: make_xgb(pos_w, **g), xgb_grid_def, Xw["train"], y["train"], years)

    raw = {
        "logistic_baseline": (make_lr(**lr_best).fit(Xw["train"][LR_FEATURES], y["train"]), LR_FEATURES),
        "logistic_unweighted": (make_lr(lr_best["C"], weighted=False).fit(Xw["train"][LR_FEATURES], y["train"]), LR_FEATURES),
        "xgboost_challenger": (make_xgb(pos_w, **xgb_best).fit(Xw["train"], y["train"]), FEATURES),
        "xgboost_unweighted": (make_xgb(1.0, **xgb_best).fit(Xw["train"], y["train"]), FEATURES),
        "xgboost_monotone": (make_xgb(pos_w, monotone=True, **xgb_best).fit(Xw["train"], y["train"]), FEATURES),
        "random_forest_benchmark": (Pipeline([("impute", SimpleImputer(strategy="median")),
                                              ("clf", RandomForestClassifier(n_estimators=300, max_depth=8, min_samples_leaf=25, class_weight="balanced_subsample",
                                                                             n_jobs=-1, random_state=SEED))]).fit(Xw["train"], y["train"]), FEATURES),
    }
    dev_X = pd.concat([sp["train"][FEATURES], sp["validation"][FEATURES]])
    long_run = float(np.concatenate([y["train"], y["validation"]]).mean())
    models: dict = {}
    for name, (m, feats) in raw.items():
        pit = Calibrated(m, feats, win).fit_platt(sp["validation"][FEATURES], y["validation"])
        ttc = Calibrated(m, feats, win).fit_platt(sp["validation"][FEATURES], y["validation"]).fit_ttc(dev_X, long_run)
        models[f"{name}|pit"], models[f"{name}|ttc"] = pit, ttc
    models["altman_zpp|uncalibrated"] = AltmanZ()

    # Calibration choice on DEVELOPMENT data only: Brier on validation years is identical by construction for
    # PIT; the TTC choice is conceptual (long-run anchor) and checked for cost on the development sample.
    res: dict = {"provenance": "features REAL (SEC XBRL); target DERIVED PROXY; no synthetic data in model development",
                 "splits": {k: {"years": SPLITS[k], "n": int(len(v)), "event_rate": float(v.target.mean())} for k, v in sp.items()},
                 "dataset_sha256": file_sha256(PANEL), "long_run_dev_event_rate": long_run, "pos_weight": pos_w,
                 "tuning": {"logistic": {"best": lr_best, "grid": lr_grid}, "xgboost": {"best": xgb_best, "grid": xgb_grid}},
                 "lr_features": LR_FEATURES, "models": {}}
    for key, m in models.items():
        p_val = m.predict_proba(sp["validation"][FEATURES])[:, 1]
        thr = float(np.quantile(p_val, 0.90))
        r = {s: evaluate(y[s], m.predict_proba(sp[s][FEATURES])[:, 1], thr) for s in ("train", "validation", "test", "oot")}
        r["threshold_table_test"] = threshold_table(y["test"], m.predict_proba(sp["test"][FEATURES])[:, 1])
        r["by_year"] = [{"fiscal_year": int(yr), "n": int(mk.sum()), "observed": float(y[s][mk].mean()),
                         "predicted": float(m.predict_proba(sp[s][FEATURES][mk])[:, 1].mean()),
                         "auc": float(roc_auc_score(y[s][mk], m.predict_proba(sp[s][FEATURES][mk])[:, 1]))}
                        for s in ("validation", "test", "oot") for yr in sorted(sp[s].fiscal_year.unique())
                        for mk in [sp[s].fiscal_year.to_numpy() == yr]]
        res["models"][key] = r
        print(f"{key:34s} test AUC {r['test']['roc_auc']:.3f} PR {r['test']['pr_auc']:.3f} KS {r['test']['ks']:.3f} "
              f"Brier {r['test']['brier']:.4f} | OOT AUC {r['oot']['roc_auc']:.3f} pred/obs {r['oot']['pred_to_obs']:.2f}", flush=True)

    # Pre-declared champion rule (TTC calibration for both candidates).
    L, X = res["models"]["logistic_baseline|ttc"], res["models"]["xgboost_challenger|ttc"]
    xgb_wins = (X["test"]["pr_auc"] >= L["test"]["pr_auc"] + 0.01) and (X["oot"]["roc_auc"] >= L["oot"]["roc_auc"] - 0.01)
    champion = "xgboost_challenger|ttc" if xgb_wins else "logistic_baseline|ttc"
    res["champion_rule"] = {"rule": "XGBoost champion iff test PR-AUC >= logistic + 0.01 AND OOT AUC >= logistic OOT - 0.01",
                            "xgb_test_pr_auc": X["test"]["pr_auc"], "lr_test_pr_auc": L["test"]["pr_auc"],
                            "xgb_oot_auc": X["oot"]["roc_auc"], "lr_oot_auc": L["oot"]["roc_auc"], "champion": champion}
    xgb_raw = raw["xgboost_challenger"][0]
    res["shap"] = shap_analysis(xgb_raw, Xw["test"])
    res["logistic_coefficients"] = dict(zip(LR_FEATURES, raw["logistic_baseline"][0].named_steps["clf"].coef_[0].round(4).tolist()))
    res["logistic_coefficient_stability"] = rolling_lr_coefficients(pd.concat([sp["train"]]), lr_best["C"])
    res["sensitivity"] = {"xgboost": sensitivity(models["xgboost_challenger|ttc"], sp["test"][FEATURES]),
                          "logistic": sensitivity(models["logistic_baseline|ttc"], sp["test"][FEATURES]),
                          "xgboost_monotone": sensitivity(models["xgboost_monotone|ttc"], sp["test"][FEATURES])}
    res["scenario_stress"] = {k: scenario(models[k], sp["test"][FEATURES]) for k in ("logistic_baseline|ttc", "xgboost_challenger|ttc")}
    preds = {k.split("|")[0]: models[k].predict_proba(sp["test"][FEATURES])[:, 1]
             for k in ("logistic_baseline|ttc", "xgboost_challenger|ttc", "random_forest_benchmark|ttc", "altman_zpp|uncalibrated")}
    res["curves_test"] = {k: curves(y["test"], p) for k, p in preds.items()}
    res["figures"] = figures(res, y["test"], preds, res["shap"]["global"])
    for key in ("logistic_baseline|ttc", "xgboost_challenger|ttc", "xgboost_monotone|ttc", "random_forest_benchmark|ttc", "logistic_baseline|pit", "xgboost_challenger|pit"):
        joblib.dump({"model": models[key], "winsorizer": win, "features": FEATURES, "threshold": res["models"][key]["test"]["threshold"],
                     "version": "2.0.0", "calibration": key.split("|")[1]}, OUT / f"{key.replace('|', '_')}.joblib")
    mlflow.set_tracking_uri(f"sqlite:///{ROOT / 'artifacts' / 'mlflow.db'}")
    mlflow.set_experiment("distress_proxy_models_v2")
    for key in ("logistic_baseline|ttc", "xgboost_challenger|ttc"):
        with mlflow.start_run(run_name=key):
            mlflow.log_params({"dataset_sha256": res["dataset_sha256"], "seed": SEED, "calibration": "platt+ttc",
                               **({f"xgb_{k}": v for k, v in xgb_best.items()} if "xgb" in key else {"C": lr_best["C"]})})
            for s in ("test", "oot"):
                for mname in ("roc_auc", "pr_auc", "ks", "brier", "ece", "pred_to_obs"):
                    mlflow.log_metric(f"{s}_{mname}", res["models"][key][s][mname])
    res["runtime_s"] = round(time.time() - t0, 1)
    (OUT / "metrics.json").write_text(json.dumps(res, indent=2, default=float))
    print("champion:", champion, "| runtime", res["runtime_s"], "s")
    return res


if __name__ == "__main__":
    main()
