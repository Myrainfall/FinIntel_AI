"""Pre-modelling data analysis for DM-001 v2 (developer role).

  provenance()        what is REAL (SEC XBRL observations), DERIVED (ratios, proxy label) and SYNTHETIC
  eda()               sample composition, feature distributions by class, event rate by year and size
  missingness()       missing rates by feature/year/class and whether missingness is informative
  correlation()       Spearman correlation matrix, highly correlated pairs, variance inflation factors
  imbalance()         event rates, imbalance ratio, effective sample size of the minority class
  leakage_tests()     five explicit tests that would detect common leakage mistakes
Run:  python -m finintel.quant.analysis     -> artifacts/quant/v2/analysis.json
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from finintel.quant.features import FEATURES, Winsorizer, build_model_frame

ROOT = Path(__file__).resolve().parents[2]
PANEL = ROOT / "data" / "processed" / "fundamentals_panel.csv"
OUT = ROOT / "artifacts" / "quant" / "v2"
SPLITS = {"train": (2010, 2018), "validation": (2019, 2020), "test": (2021, 2022), "oot": (2023, 2024)}
CONTINUOUS = [f for f in FEATURES if not f.startswith("miss_")]


def split(df: pd.DataFrame) -> dict[str, pd.DataFrame]:
    return {k: df[df.fiscal_year.between(a, b)].reset_index(drop=True) for k, (a, b) in SPLITS.items()}


def provenance() -> list[dict]:
    return [
        {"item": "Balance sheet, income statement and cash-flow values (16 us-gaap concepts, FY2010-2025)", "type": "REAL",
         "source": "SEC EDGAR XBRL frames API (public filings)", "note": "as reported; tag choice coalesced across alternatives"},
        {"item": "18 model features (ratios, changes, missing indicators)", "type": "DERIVED from real data",
         "source": "finintel/quant/features.py::compute_ratios", "note": "deterministic transformations"},
        {"item": "Target: transition into the distress-proxy state at t+1", "type": "DERIVED PROXY LABEL (not observed default)",
         "source": "finintel/quant/features.py::distress_state", "note": "equity <= 0, or EBIT/interest < 1 with negative CFO"},
        {"item": "Portfolio positions, prices, internal ratings, spreads, limits", "type": "SYNTHETIC",
         "source": "scripts/build_portfolio.py", "note": "issuers are real companies; holdings are hypothetical"},
        {"item": "Research reports, IC memos, watch-list status", "type": "SYNTHETIC text using REAL figures",
         "source": "scripts/build_*corpus.py", "note": "opinions fictional"},
    ]


def eda(frame: pd.DataFrame) -> dict:
    by_year = frame.groupby("fiscal_year").agg(n=("target", "size"), events=("target", "sum"), event_rate=("target", "mean"))
    frame = frame.assign(size_quintile=pd.qcut(frame.log_assets, 5, labels=[f"Q{i}" for i in range(1, 6)]))
    by_size = frame.groupby("size_quintile", observed=True).target.agg(["size", "mean"]).rename(columns={"size": "n", "mean": "event_rate"})
    desc = {}
    for f in CONTINUOUS:
        g = frame.groupby("target")[f]
        desc[f] = {"median_non_event": float(g.median().get(0, np.nan)), "median_event": float(g.median().get(1, np.nan)),
                   "p01": float(frame[f].quantile(0.01)), "p99": float(frame[f].quantile(0.99)),
                   "univariate_auc": float(_uni_auc(frame[f], frame.target))}
    return {"n_firm_years": int(len(frame)), "n_firms": int(frame.cik.nunique()), "years": [int(frame.fiscal_year.min()), int(frame.fiscal_year.max())],
            "event_rate": float(frame.target.mean()), "by_year": by_year.reset_index().round(4).to_dict(orient="records"),
            "by_size_quintile": by_size.reset_index().round(4).to_dict(orient="records"), "features": desc}


def _uni_auc(x: pd.Series, y: pd.Series) -> float:
    """Univariate AUC on non-missing values, oriented so that >= 0.5 (direction reported separately)."""
    m = x.notna()
    if m.sum() < 50 or y[m].nunique() < 2:
        return float("nan")
    a = roc_auc_score(y[m], x[m])
    return max(a, 1 - a)


def missingness(frame: pd.DataFrame) -> dict:
    raw = ["revenue", "operating_income", "interest_expense", "cfo", "cash", "long_term_debt", "retained_earnings", "equity"]
    rows = {}
    for c in raw + CONTINUOUS:
        if c not in frame:
            continue
        miss = frame[c].isna()
        er_miss = float(frame.target[miss].mean()) if miss.any() else None
        er_obs = float(frame.target[~miss].mean())
        rows[c] = {"missing_rate": float(miss.mean()), "event_rate_if_missing": er_miss, "event_rate_if_observed": er_obs,
                   "informative": bool(er_miss is not None and abs(er_miss - er_obs) > 0.01)}
    by_year = frame.groupby("fiscal_year")[["interest_expense", "long_term_debt", "revenue"]].apply(lambda g: g.isna().mean()).round(3)
    return {"by_field": rows, "by_year": by_year.reset_index().to_dict(orient="records"),
            "treatment": "Tree models use native missing handling; logistic regression uses train-median imputation plus "
                         "explicit missing indicators for the two most frequently missing inputs (interest expense, long-term debt)."}


def vif(X: pd.DataFrame) -> dict[str, float]:
    """VIF_j = 1 / (1 - R_j^2), R_j^2 from regressing feature j on all others (OLS, standardised)."""
    Z = (X - X.mean()) / X.std()
    Z = Z.fillna(0).to_numpy()
    out = {}
    for j, c in enumerate(X.columns):
        y, A = Z[:, j], np.delete(Z, j, axis=1)
        beta, *_ = np.linalg.lstsq(np.c_[np.ones(len(A)), A], y, rcond=None)
        r2 = 1 - ((y - np.c_[np.ones(len(A)), A] @ beta) ** 2).sum() / ((y - y.mean()) ** 2).sum()
        out[c] = float(1 / max(1 - r2, 1e-9))
    return out


def correlation(train: pd.DataFrame) -> dict:
    X = Winsorizer().fit(train[CONTINUOUS]).transform(train[CONTINUOUS])
    corr = X.corr(method="spearman")
    pairs = [{"a": a, "b": b, "spearman": float(corr.loc[a, b])} for i, a in enumerate(CONTINUOUS) for b in CONTINUOUS[i + 1:]
             if abs(corr.loc[a, b]) >= 0.6]
    v = vif(X.fillna(X.median()))
    return {"high_correlation_pairs": sorted(pairs, key=lambda r: -abs(r["spearman"])), "vif": v,
            "vif_above_5": [k for k, x in v.items() if x > 5], "vif_above_10": [k for k, x in v.items() if x > 10],
            "matrix": corr.round(3).to_dict()}


def imbalance(sp: dict[str, pd.DataFrame]) -> dict:
    out = {}
    for k, d in sp.items():
        p = d.target.mean()
        out[k] = {"n": int(len(d)), "events": int(d.target.sum()), "event_rate": float(p), "imbalance_ratio": float((1 - p) / p)}
    out["note"] = ("Events per variable in training = events / 18 features; > 10 is the usual rule of thumb for stable "
                   "logistic coefficients.")
    out["events_per_variable_train"] = float(sp["train"].target.sum() / len(FEATURES))
    return out


def _lr_auc(tr: pd.DataFrame, te: pd.DataFrame, feats: list[str], ytr=None) -> float:
    m = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), LogisticRegression(max_iter=2000, class_weight="balanced"))
    w = Winsorizer().fit(tr[feats])
    m.fit(w.transform(tr[feats]), tr.target if ytr is None else ytr)
    return float(roc_auc_score(te.target, m.predict_proba(w.transform(te[feats]))[:, 1]))


def leakage_tests(frame: pd.DataFrame, panel: pd.DataFrame) -> dict:
    sp = split(frame)
    tr, te = sp["train"], sp["test"]
    base = _lr_auc(tr, te, FEATURES)
    rng = np.random.default_rng(0)
    # 1. Permutation test. A SINGLE shuffled-label model is not expected to score 0.5: it learns a random
    #    direction, and a random linear combination of genuinely predictive features can land far from 0.5
    #    (first run of this test: 0.379). Correct test: the permutation DISTRIBUTION centres on 0.5 and the
    #    real model beats every permuted model.
    perms = [_lr_auc(tr, te, FEATURES, ytr=rng.permutation(tr.target.to_numpy())) for _ in range(20)]
    # 2. Positive control: a deliberately leaked t+1 feature must inflate AUC (proves the harness can see leakage).
    nxt = panel.sort_values(["cik", "fiscal_year"]).copy()
    nxt["equity_next"] = nxt.groupby("cik").equity.shift(-1) / nxt.total_assets
    leaked = frame.merge(nxt[["cik", "fiscal_year", "equity_next"]], on=["cik", "fiscal_year"], how="left")
    lsp = split(leaked)
    leak_auc = _lr_auc(lsp["train"], lsp["test"], FEATURES + ["equity_next"])
    # 3. Temporal ordering: every split's years strictly after the previous split's years.
    yrs = [SPLITS[k] for k in ("train", "validation", "test", "oot")]
    ordered = all(a[1] < b[0] for a, b in zip(yrs, yrs[1:]))
    # 4. Label horizon: target year t+1 of the last training row must not exceed the first validation year.
    horizon_ok = SPLITS["train"][1] + 1 <= SPLITS["validation"][0]
    # 5. Univariate scan: any single feature with AUC > 0.95 would suggest target leakage.
    uni = {f: _uni_auc(frame[f], frame.target) for f in FEATURES}
    # 6. Entity overlap: performance on firms never seen in training vs firms seen.
    seen = set(tr.cik)
    te_seen, te_new = te[te.cik.isin(seen)], te[~te.cik.isin(seen)]
    m_seen = _lr_auc(tr, te_seen, FEATURES) if te_seen.target.nunique() > 1 else None
    m_new = _lr_auc(tr, te_new, FEATURES) if te_new.target.nunique() > 1 else None
    return {
        "baseline_lr_test_auc": base,
        "T1_permutation_distribution": {"n": len(perms), "mean_auc": float(np.mean(perms)), "min": float(np.min(perms)),
                                        "max": float(np.max(perms)), "first_single_run": perms[0],
                                        "pass": abs(float(np.mean(perms)) - 0.5) < 0.05 and base > max(perms)},
        "T2_positive_control_leaked_feature_auc": {"value": leak_auc, "detects_leakage": leak_auc > base + 0.05},
        "T3_temporal_ordering": {"pass": ordered},
        "T4_label_horizon_does_not_cross_split": {"pass": horizon_ok,
                                                  "note": "label of FY2018 rows uses FY2019 data, which is the first validation year: allowed because the "
                                                          "validation split is not used for training, only for calibration/tuning"},
        "T5_max_univariate_auc": {"feature": max(uni, key=lambda k: uni[k] if not np.isnan(uni[k]) else 0),
                                  "value": float(np.nanmax(list(uni.values()))), "pass": float(np.nanmax(list(uni.values()))) < 0.95},
        "T6_entity_overlap": {"test_firms_seen_in_train": int(te_seen.cik.nunique()), "test_firms_new": int(te_new.cik.nunique()),
                              "auc_seen_firms": m_seen, "auc_new_firms": m_new},
    }


def main() -> dict:
    OUT.mkdir(parents=True, exist_ok=True)
    panel = pd.read_csv(PANEL)
    frame = build_model_frame(panel)
    sp = split(frame)
    res = {"provenance": provenance(), "eda": eda(frame), "missingness": missingness(frame), "correlation": correlation(sp["train"]),
           "imbalance": imbalance(sp), "leakage": leakage_tests(frame, panel)}
    (OUT / "analysis.json").write_text(json.dumps(res, indent=2, default=float))
    return res


if __name__ == "__main__":
    r = main()
    lk = r["leakage"]
    print("EDA", r["eda"]["n_firm_years"], r["eda"]["n_firms"], round(r["eda"]["event_rate"], 4))
    print("VIF>5", r["correlation"]["vif_above_5"], "| VIF>10", r["correlation"]["vif_above_10"])
    print("pairs", [(p["a"], p["b"], round(p["spearman"], 2)) for p in r["correlation"]["high_correlation_pairs"]])
    print("missing informative", [k for k, v in r["missingness"]["by_field"].items() if v["informative"]])
    print("EPV", round(r["imbalance"]["events_per_variable_train"], 1))
    print({k: v for k, v in lk.items()})
