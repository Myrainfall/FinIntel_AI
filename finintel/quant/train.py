"""Train baseline / benchmark / challenger distress models (Module B).

Time-based design (no random shuffling across years):
    TRAIN       fiscal years 2010-2018   (fit + expanding-window CV for tuning)
    VALIDATION  fiscal years 2019-2020   (calibration fit, threshold choice)
    TEST        fiscal years 2021-2022   (held-out performance, reported once)
    OOT         fiscal years 2023-2024   (out-of-time back-test / monitoring window)

Run:  python -m finintel.quant.train
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.frozen import FrozenEstimator
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, brier_score_loss, confusion_matrix,
                             roc_auc_score, roc_curve)
from sklearn.calibration import calibration_curve
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from finintel.mlops.versioning import file_sha256
from finintel.quant.features import FEATURES, Winsorizer, build_model_frame

ROOT = Path(__file__).resolve().parents[2]
PANEL = ROOT / "data" / "processed" / "fundamentals_panel.csv"
OUT = ROOT / "artifacts" / "quant"
SEED = 42
SPLITS = {"train": (2010, 2018), "validation": (2019, 2020), "test": (2021, 2022), "oot": (2023, 2024)}


def split_frame(df: pd.DataFrame) -> dict[str, pd.DataFrame]:
    return {k: df[df.fiscal_year.between(a, b)].reset_index(drop=True) for k, (a, b) in SPLITS.items()}


def expanding_year_folds(years: pd.Series, min_train_years: int = 5):
    """Expanding-window CV: train on years < Y, validate on Y. Never trains on the future."""
    uniq = sorted(years.unique())
    for i in range(min_train_years, len(uniq)):
        tr = np.where(years < uniq[i])[0]
        va = np.where(years == uniq[i])[0]
        yield tr, va


def ks_stat(y, p) -> float:
    fpr, tpr, _ = roc_curve(y, p)
    return float(np.max(tpr - fpr))


def evaluate(y: np.ndarray, p: np.ndarray, threshold: float) -> dict:
    pred = (p >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    frac_pos, mean_pred = calibration_curve(y, p, n_bins=10, strategy="quantile")
    return {
        "n": int(len(y)), "event_rate": float(y.mean()),
        "roc_auc": float(roc_auc_score(y, p)), "pr_auc": float(average_precision_score(y, p)),
        "brier": float(brier_score_loss(y, p)),
        "brier_reference_climatology": float(brier_score_loss(y, np.full_like(p, y.mean()))),
        "ks": ks_stat(y, p), "mean_predicted": float(p.mean()),
        "threshold": float(threshold),
        "confusion": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
        "precision": float(tp / (tp + fp)) if tp + fp else 0.0,
        "recall": float(tp / (tp + fn)) if tp + fn else 0.0,
        "calibration_curve": {"mean_predicted": mean_pred.round(5).tolist(), "observed": frac_pos.round(5).tolist()},
    }


def threshold_table(y, p) -> list[dict]:
    rows = []
    for q in [0.50, 0.70, 0.80, 0.90, 0.95, 0.98]:
        t = float(np.quantile(p, q))
        pred = p >= t
        tp = int((pred & (y == 1)).sum()); fp = int((pred & (y == 0)).sum()); fn = int((~pred & (y == 1)).sum())
        rows.append({"flag_top_pct": round(100 * (1 - q), 1), "threshold": t, "flagged": int(pred.sum()),
                     "precision": tp / max(tp + fp, 1), "recall": tp / max(tp + fn, 1)})
    return rows


def make_models(pos_weight: float) -> dict:
    lr = Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler()),
                   ("clf", LogisticRegression(max_iter=2000, class_weight="balanced", C=0.1))])
    rf = Pipeline([("impute", SimpleImputer(strategy="median")),
                   ("clf", RandomForestClassifier(n_estimators=300, max_depth=8, min_samples_leaf=25,
                                                  class_weight="balanced_subsample", n_jobs=-1, random_state=SEED))])
    xgb = XGBClassifier(n_estimators=400, learning_rate=0.03, max_depth=4, subsample=0.8, colsample_bytree=0.8,
                        min_child_weight=10, reg_lambda=1.0, scale_pos_weight=pos_weight, eval_metric="aucpr",
                        n_jobs=4, random_state=SEED, tree_method="hist")
    return {"logistic_baseline": lr, "random_forest_benchmark": rf, "xgboost_challenger": xgb}


def tune_xgb(X: pd.DataFrame, y: np.ndarray, years: pd.Series, pos_weight: float) -> tuple[dict, list[dict]]:
    """Small grid with expanding-window year CV, scored by PR-AUC (the rare-event metric)."""
    grid = [dict(max_depth=d, learning_rate=lr, n_estimators=n, min_child_weight=m)
            for d in (3, 4, 6) for lr, n in ((0.03, 400), (0.1, 150)) for m in (5, 20)]
    results = []
    for params in grid:
        scores = []
        for tr, va in expanding_year_folds(years):
            m = XGBClassifier(subsample=0.8, colsample_bytree=0.8, scale_pos_weight=pos_weight, n_jobs=4,
                              random_state=SEED, tree_method="hist", eval_metric="aucpr", **params)
            m.fit(X.iloc[tr], y[tr])
            scores.append(average_precision_score(y[va], m.predict_proba(X.iloc[va])[:, 1]))
        results.append({**params, "cv_pr_auc_mean": float(np.mean(scores)), "cv_pr_auc_std": float(np.std(scores))})
    best = max(results, key=lambda r: r["cv_pr_auc_mean"])
    return {k: best[k] for k in ("max_depth", "learning_rate", "n_estimators", "min_child_weight")}, results


def sensitivity_analysis(model, X: pd.DataFrame, shocks=(-0.2, -0.1, 0.1, 0.2)) -> list[dict]:
    """Average change in score when one feature is shocked by +/- x * its cross-sectional std."""
    base = model.predict_proba(X)[:, 1]
    rows = []
    for f in FEATURES:
        if f.startswith("miss_"):
            continue
        sd = X[f].std()
        for s in shocks:
            Xs = X.copy(); Xs[f] = Xs[f] + s * 5 * sd  # +/- 0.5 to 1.0 std moves
            rows.append({"feature": f, "shock_std": s * 5, "mean_delta_score": float((model.predict_proba(Xs)[:, 1] - base).mean())})
    return rows


def main() -> dict:
    import mlflow
    import shap

    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    panel = pd.read_csv(PANEL)
    frame = build_model_frame(panel)
    sp = split_frame(frame)
    win = Winsorizer().fit(sp["train"][FEATURES])
    X = {k: win.transform(v[FEATURES]) for k, v in sp.items()}
    y = {k: v["target"].to_numpy() for k, v in sp.items()}
    pos_weight = float((y["train"] == 0).sum() / max((y["train"] == 1).sum(), 1))

    best_params, grid_results = tune_xgb(X["train"], y["train"], sp["train"].fiscal_year, pos_weight)
    models = make_models(pos_weight)
    models["xgboost_challenger"].set_params(**best_params)

    mlflow.set_tracking_uri(f"sqlite:///{ROOT / 'artifacts' / 'mlflow.db'}")
    mlflow.set_experiment("distress_proxy_models")
    dataset_hash = file_sha256(PANEL)
    report: dict = {"splits": {k: {"years": SPLITS[k], "n": int(len(v)), "event_rate": float(v.target.mean())} for k, v in sp.items()},
                    "dataset_sha256": dataset_hash, "pos_weight": pos_weight, "xgb_tuning": {"best": best_params, "grid": grid_results},
                    "models": {}}
    for name, model in models.items():
        model.fit(X["train"], y["train"])
        # Class weighting distorts probabilities -> calibrate on VALIDATION years.
        # Sigmoid (Platt) is the production choice: it is strictly monotone, so it preserves the
        # ranking used for analyst triage. Isotonic is fitted only for comparison — its step
        # function creates tied scores (observed in development: many issuers collapsed to one value).
        iso = CalibratedClassifierCV(FrozenEstimator(model), method="isotonic").fit(X["validation"], y["validation"])
        calibrated = CalibratedClassifierCV(FrozenEstimator(model), method="sigmoid").fit(X["validation"], y["validation"])
        p_val = calibrated.predict_proba(X["validation"])[:, 1]
        threshold = float(np.quantile(p_val, 0.90))  # policy: flag top decile for analyst review
        p_iso = iso.predict_proba(X["test"])[:, 1]
        res = {"raw_test_auc": float(roc_auc_score(y["test"], model.predict_proba(X["test"])[:, 1])),
               "calibration_comparison_test": {
                   "uncalibrated_brier": float(brier_score_loss(y["test"], model.predict_proba(X["test"])[:, 1])),
                   "isotonic_brier": float(brier_score_loss(y["test"], p_iso)), "isotonic_auc": float(roc_auc_score(y["test"], p_iso)),
                   "isotonic_distinct_scores": int(len(np.unique(p_iso))),
                   "sigmoid_brier": float(brier_score_loss(y["test"], calibrated.predict_proba(X["test"])[:, 1]))}}
        for split in ("train", "validation", "test", "oot"):
            res[split] = evaluate(y[split], calibrated.predict_proba(X[split])[:, 1], threshold)
        res["threshold_tradeoffs_test"] = threshold_table(y["test"], calibrated.predict_proba(X["test"])[:, 1])
        res["backtest_by_year"] = [
            {"fiscal_year": int(yr), "n": int(m.sum()), "event_rate": float(frame_y.mean()),
             "roc_auc": float(roc_auc_score(frame_y, calibrated.predict_proba(X[s][m])[:, 1])),
             "mean_predicted": float(calibrated.predict_proba(X[s][m])[:, 1].mean())}
            for s in ("validation", "test", "oot")
            for yr in sorted(sp[s].fiscal_year.unique())
            for m in [sp[s].fiscal_year.to_numpy() == yr]
            for frame_y in [y[s][m]]
        ]
        report["models"][name] = res
        joblib.dump({"model": calibrated, "winsorizer": win, "features": FEATURES, "threshold": threshold}, OUT / f"{name}.joblib")
        with mlflow.start_run(run_name=name):
            mlflow.log_params({"model": name, "dataset_sha256": dataset_hash, "seed": SEED, "calibration": "sigmoid(validation)",
                               **({k: v for k, v in best_params.items()} if "xgb" in name else {})})
            for split in ("validation", "test", "oot"):
                for m in ("roc_auc", "pr_auc", "brier", "ks"):
                    mlflow.log_metric(f"{split}_{m}", res[split][m])
            mlflow.log_artifact(str(OUT / f"{name}.joblib"))

    # Explainability for the challenger (raw booster; sigmoid calibration is monotone so
    # SHAP rankings carry over to the calibrated score's ordering).
    xgb = models["xgboost_challenger"]
    explainer = shap.TreeExplainer(xgb)
    sv = explainer.shap_values(X["test"])
    report["shap_global_test"] = sorted(
        [{"feature": f, "mean_abs_shap": float(np.abs(sv[:, i]).mean())} for i, f in enumerate(FEATURES)],
        key=lambda r: -r["mean_abs_shap"])
    lr_coefs = models["logistic_baseline"].named_steps["clf"].coef_[0]
    report["logistic_coefficients_std"] = {f: float(c) for f, c in zip(FEATURES, lr_coefs)}
    report["sensitivity_xgb_test"] = sensitivity_analysis(joblib.load(OUT / "xgboost_challenger.joblib")["model"], X["test"])
    report["runtime_seconds"] = round(time.time() - t0, 1)
    (OUT / "metrics.json").write_text(json.dumps(report, indent=2))
    # PSI reference distribution for drift monitoring.
    X["train"].describe(percentiles=[i / 10 for i in range(1, 10)]).to_json(OUT / "train_feature_profile.json")
    for name, r in report["models"].items():
        print(f"{name:26s} test AUC={r['test']['roc_auc']:.3f} PR-AUC={r['test']['pr_auc']:.3f} "
              f"Brier={r['test']['brier']:.4f} | OOT AUC={r['oot']['roc_auc']:.3f}")
    return report


if __name__ == "__main__":
    main()
