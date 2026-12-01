"""Independent validation of the distress-proxy models (Module D).

Design principle: the validator does NOT trust the developer's metrics.json. It rebuilds the
modelling frame from the raw panel, reloads the serialized models and recomputes everything.

Tests (each maps to SR 26-2 §V components; see docs/SR_26_2_MAPPING.md):
  T1 reproducibility       developer-reported test AUC reproduced within 1e-6
  T2 discrimination        AUC / PR-AUC / KS on test and out-of-time (OOT) windows
  T3 benchmarking          champion vs logistic baseline and XGBoost challenger, bootstrap CI of AUC difference
  T4 calibration           decile table, Hosmer-Lemeshow statistic, predicted vs observed rate (OOT)
  T5 stability             PSI of scores and features, train vs OOT
  T6 back-testing          AUC and calibration by fiscal year
  T7 directional sanity    shocking leverage up / profitability down must not lower scores on average
  T8 data & population     missingness drift; censoring (firms that stop filing) by year
"""
from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import average_precision_score, roc_auc_score

from finintel.quant.features import FEATURES, build_model_frame
from finintel.quant.train import SPLITS, ks_stat, split_frame

ROOT = Path(__file__).resolve().parents[2]
QDIR = ROOT / "artifacts" / "quant"
OUT = ROOT / "artifacts" / "validation"


def psi(expected: np.ndarray, actual: np.ndarray, bins: int = 10) -> float:
    """Population Stability Index: sum (a - e) * ln(a / e) over expected-quantile bins.
    Conventional reading: < 0.10 stable, 0.10-0.25 moderate shift, > 0.25 significant shift."""
    expected, actual = expected[~np.isnan(expected)], actual[~np.isnan(actual)]
    if len(expected) == 0 or len(actual) == 0:
        return float("nan")
    edges = np.unique(np.quantile(expected, np.linspace(0, 1, bins + 1)))
    if len(edges) < 3:
        return 0.0
    e = np.histogram(np.clip(expected, edges[0], edges[-1]), edges)[0] / len(expected)
    a = np.histogram(np.clip(actual, edges[0], edges[-1]), edges)[0] / len(actual)
    e, a = np.clip(e, 1e-4, None), np.clip(a, 1e-4, None)
    return float(np.sum((a - e) * np.log(a / e)))


def hosmer_lemeshow(y: np.ndarray, p: np.ndarray, groups: int = 10) -> dict:
    df = pd.DataFrame({"y": y, "p": p})
    df["g"] = pd.qcut(df.p.rank(method="first"), groups, labels=False)
    t = df.groupby("g").agg(n=("y", "size"), observed=("y", "sum"), expected=("p", "sum"), mean_p=("p", "mean"))
    hl = float((((t.observed - t.expected) ** 2) / (t.expected * (1 - t.mean_p))).sum())
    return {"statistic": hl, "dof": groups - 2, "p_value": float(1 - stats.chi2.cdf(hl, groups - 2)),
            "deciles": t.reset_index().round(4).to_dict(orient="records")}


def bootstrap_auc_diff(y, p1, p2, n: int = 300, seed: int = 0) -> dict:
    rng = np.random.default_rng(seed)
    diffs = []
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        if y[i].min() == y[i].max():
            continue
        diffs.append(roc_auc_score(y[i], p1[i]) - roc_auc_score(y[i], p2[i]))
    d = np.array(diffs)
    return {"mean_diff": float(d.mean()), "ci95": [float(np.quantile(d, 0.025)), float(np.quantile(d, 0.975))], "resamples": len(d)}


def censoring_by_year(panel: pd.DataFrame) -> list[dict]:
    p = panel[panel.current_assets.notna() & panel.current_liabilities.notna()].sort_values(["cik", "fiscal_year"])
    nxt = p.groupby("cik").fiscal_year.shift(-1)
    p = p.assign(has_next=(nxt == p.fiscal_year + 1))
    t = p[p.fiscal_year < p.fiscal_year.max()].groupby("fiscal_year").has_next.mean()
    return [{"fiscal_year": int(k), "share_not_observed_next_year": float(1 - v)} for k, v in t.items()]


def validate(champion: str = "random_forest_benchmark") -> dict:
    OUT.mkdir(parents=True, exist_ok=True)
    panel = pd.read_csv(ROOT / "data" / "processed" / "fundamentals_panel.csv")
    sp = split_frame(build_model_frame(panel))
    bundles = {n: joblib.load(QDIR / f"{n}.joblib") for n in ("logistic_baseline", "random_forest_benchmark", "xgboost_challenger")}
    dev = json.loads((QDIR / "metrics.json").read_text())

    def scores(name, split):
        b = bundles[name]
        return b["model"].predict_proba(b["winsorizer"].transform(sp[split][FEATURES]))[:, 1]

    y = {s: sp[s].target.to_numpy() for s in sp}
    res: dict = {"champion": champion, "tests": {}}
    T = res["tests"]
    # T1 reproducibility
    rep = roc_auc_score(y["test"], scores(champion, "test"))
    T["T1_reproducibility"] = {"developer_test_auc": dev["models"][champion]["test"]["roc_auc"], "recomputed_test_auc": rep,
                               "pass": abs(rep - dev["models"][champion]["test"]["roc_auc"]) < 1e-6}
    # T2 discrimination
    T["T2_discrimination"] = {s: {"auc": float(roc_auc_score(y[s], scores(champion, s))),
                                  "pr_auc": float(average_precision_score(y[s], scores(champion, s))),
                                  "ks": ks_stat(y[s], scores(champion, s)), "event_rate": float(y[s].mean()), "n": int(len(y[s]))}
                              for s in ("test", "oot")}
    T["T2_discrimination"]["target_auc"] = 0.75
    T["T2_discrimination"]["pass"] = all(T["T2_discrimination"][s]["auc"] >= 0.75 for s in ("test", "oot"))
    # T3 benchmarking
    T["T3_benchmarking"] = {f"{champion}_minus_{other}": {s: bootstrap_auc_diff(y[s], scores(champion, s), scores(other, s)) for s in ("test", "oot")}
                            for other in ("logistic_baseline", "xgboost_challenger")}
    # T4 calibration
    cal = {}
    for s in ("test", "oot"):
        p = scores(champion, s)
        cal[s] = {"mean_predicted": float(p.mean()), "observed_rate": float(y[s].mean()),
                  "ratio_pred_to_obs": float(p.mean() / y[s].mean()), "hosmer_lemeshow": hosmer_lemeshow(y[s], p)}
    T["T4_calibration"] = cal
    T["T4_calibration"]["pass"] = all(0.75 <= cal[s]["ratio_pred_to_obs"] <= 1.33 for s in ("test", "oot"))
    # T5 stability
    s_tr, s_oot = scores(champion, "train"), scores(champion, "oot")
    fpsi = {f: psi(sp["train"][f].to_numpy(dtype=float), sp["oot"][f].to_numpy(dtype=float)) for f in FEATURES if not f.startswith("miss_")}
    T["T5_stability"] = {"score_psi_train_vs_oot": psi(s_tr, s_oot), "feature_psi_train_vs_oot": fpsi,
                         "features_psi_gt_0_25": [f for f, v in fpsi.items() if v > 0.25]}
    T["T5_stability"]["pass"] = T["T5_stability"]["score_psi_train_vs_oot"] < 0.25
    # T6 back-testing by year
    bt = []
    for s in ("validation", "test", "oot"):
        p = scores(champion, s)
        for yr in sorted(sp[s].fiscal_year.unique()):
            m = sp[s].fiscal_year.to_numpy() == yr
            bt.append({"fiscal_year": int(yr), "n": int(m.sum()), "observed": float(y[s][m].mean()),
                       "predicted": float(p[m].mean()), "auc": float(roc_auc_score(y[s][m], p[m]))})
    T["T6_backtest"] = bt
    # T7 directional sanity on test population
    b = bundles[champion]
    X = b["winsorizer"].transform(sp["test"][FEATURES])
    base = b["model"].predict_proba(X)[:, 1].mean()
    checks = {}
    for f, direction in (("tl_ta", +1), ("roa", -1), ("ebit_ta", -1), ("cash_ta", -1), ("cfo_tl", -1)):
        Xs = X.copy(); Xs[f] = Xs[f] + direction * X[f].std()
        delta = float(b["model"].predict_proba(Xs)[:, 1].mean() - base)
        checks[f"{f}_{'up' if direction > 0 else 'down'}_1sd"] = {"mean_score_change": delta, "pass": delta >= 0}
    T["T7_directional"] = checks
    # T8 data
    miss = {f: {"train": float(sp["train"][f].isna().mean()), "oot": float(sp["oot"][f].isna().mean())} for f in FEATURES if not f.startswith("miss_")}
    T["T8_data"] = {"missingness": miss, "censoring_by_year": censoring_by_year(panel)}
    (OUT / "validation_results.json").write_text(json.dumps(res, indent=2))
    return res


if __name__ == "__main__":
    r = validate()
    t = r["tests"]
    print("T1", t["T1_reproducibility"]["pass"], "| T2", {s: round(t["T2_discrimination"][s]["auc"], 3) for s in ("test", "oot")},
          "| T4 ratio", {s: round(t["T4_calibration"][s]["ratio_pred_to_obs"], 2) for s in ("test", "oot")},
          "HL p", {s: round(t["T4_calibration"][s]["hosmer_lemeshow"]["p_value"], 4) for s in ("test", "oot")},
          "| T5 score PSI", round(t["T5_stability"]["score_psi_train_vs_oot"], 3), t["T5_stability"]["features_psi_gt_0_25"],
          "| T7", {k: v["pass"] for k, v in t["T7_directional"].items()})
    print("T3", {k: {s: [round(x, 3) for x in v[s]["ci95"]] for s in v} for k, v in t["T3_benchmarking"].items()})
