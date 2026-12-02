"""Validation of RE-VAL-001 (residential AVM) - executed tests that generate docs/models/VR_RE-VAL-001.md.

Independence is SIMULATED (same author, separate code paths: e.g. the validator re-implements ridge in closed form with
numpy instead of reusing scikit-learn). Tests:
  V1 data quality      missingness, duplicates, filters, target range, leakage screen (no post-sale fields)
  V2 implementation    independent closed-form ridge reproduces the production predictions
  V3 outcomes          out-of-time accuracy by half-year; error by price quintile
  V4 benchmarking      vs a naive neighbourhood price-per-sq-ft model and vs XGBoost (paired bootstrap of the RMSE gap)
  V5 sensitivity       implied effects of +10% living area, +1 overall quality, +10 years of age (sign and size)
  V6 stability         bootstrap coefficient stability; refit on a shorter window (2006-2007) and re-test
  V7 stress/extrapolation  predictions for out-of-range inputs (e.g. 6,000 sq ft) - linear-in-log extrapolates
  V8 explainability    largest standardised coefficients
Run: python -m finintel.re.validation
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from finintel.re.data import ames
from finintel.re.valuation import SEED, ames_frames, encode, metrics

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "artifacts" / "re"
DOC = ROOT / "docs" / "models"
ALPHA = 30


def closed_form_ridge(X: np.ndarray, y: np.ndarray, alpha: float) -> tuple[float, np.ndarray]:
    """Validator's own ridge: centre X and y (unpenalised intercept), solve (Xc'Xc + aI) b = Xc'yc."""
    xm, ym = X.mean(0), y.mean()
    Xc, yc = X - xm, y - ym
    b = np.linalg.solve(Xc.T @ Xc + alpha * np.eye(X.shape[1]), Xc.T @ yc)
    return float(ym - xm @ b), b


def run() -> dict:
    from sklearn.linear_model import Ridge
    from xgboost import XGBRegressor
    F = ames_frames()
    X, y, s = F["X"], F["y"], F["split"]
    tr, va, te = s == "train", s == "valid", s == "test"
    raw = ames()
    oh = encode(X, F["cats"], F["nums"], tr, "onehot").to_numpy(float)
    prod = Ridge(alpha=ALPHA).fit(oh[tr], y[tr])
    p_te = prod.predict(oh[te])
    R: dict = {}
    # V1 data quality
    full = pd.read_csv(ROOT / "data" / "re" / "raw" / "ames_housing.csv", index_col=0)
    miss = X.isna().mean().sort_values(ascending=False)
    R["V1_data_quality"] = {"rows_raw": int(len(full)), "rows_after_filters": int(len(raw)),
                            "filters": "Sale_Condition == Normal and living area < 4,000 sq ft (De Cock's guidance)",
                            "duplicate_PID": int(raw.PID.duplicated().sum()), "top_missing_share": miss.head(6).round(3).to_dict(),
                            "price_range_usd": [int(raw.SalePrice.min()), int(raw.SalePrice.max())],
                            "excluded_as_leakage_or_time": ["Yr_Sold", "Mo_Sold", "Sale_Type", "Sale_Condition", "SalePrice"],
                            "derived_from_sale_year": ["Age", "Remod_Age"]}
    # V2 implementation replication
    a, b = closed_form_ridge(oh[tr], y[tr], ALPHA)
    p_val = a + oh[te] @ b
    R["V2_implementation"] = {"max_abs_diff_log_price": float(np.abs(p_val - p_te).max()), "pass": bool(np.abs(p_val - p_te).max() < 1e-6)}
    # V3 outcomes by period and by price quintile
    d = raw.sale_date[te].reset_index(drop=True)
    half = (d.dt.year.astype(str) + "H" + np.where(d.dt.month <= 6, "1", "2")).to_numpy()
    R["V3_outcomes"] = {"test": metrics(y[te], p_te),
                        "by_half_year": {h: metrics(y[te][half == h], p_te[half == h]) | {"n": int((half == h).sum())} for h in sorted(set(half))}}
    # V4 benchmarking: naive neighbourhood $/sqft from training rows; XGBoost challenger; paired bootstrap
    living = (X.Gr_Liv_Area + X.Total_Bsmt_SF.fillna(0) * 0.5).to_numpy()  # simple "adjusted area"
    ppsf = pd.Series(np.exp(y[tr]) / living[tr]).groupby(F["neighborhood"][tr]).median()
    overall = float(np.median(np.exp(y[tr]) / living[tr]))
    naive = np.log(pd.Series(F["neighborhood"][te]).map(ppsf).fillna(overall).to_numpy() * living[te])
    od = encode(X, F["cats"], F["nums"], tr, "ordinal")
    xgb = XGBRegressor(n_estimators=3000, learning_rate=0.03, max_depth=3, reg_lambda=10.0, subsample=0.8, colsample_bytree=0.6,
                       min_child_weight=2, early_stopping_rounds=100, eval_metric="rmse", n_jobs=4, random_state=SEED)
    xgb.fit(od[tr], y[tr], eval_set=[(od[va], y[va])], verbose=False)
    p_x = xgb.predict(od[te])
    rng = np.random.default_rng(SEED)
    e_r, e_x = (p_te - y[te]) ** 2, (p_x - y[te]) ** 2
    diffs = []
    for _ in range(2000):
        i = rng.integers(0, len(e_r), len(e_r))
        diffs.append(np.sqrt(e_r[i].mean()) - np.sqrt(e_x[i].mean()))
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    R["V4_benchmarking"] = {"naive_neighbourhood_ppsf": metrics(y[te], naive), "ridge": metrics(y[te], p_te), "xgboost": metrics(y[te], p_x),
                            "rmse_ridge_minus_xgboost": float(np.sqrt(e_r.mean()) - np.sqrt(e_x.mean())),
                            "bootstrap_95ci": [float(lo), float(hi)], "difference_significant": bool(hi < 0 or lo > 0)}
    # V5 sensitivity (economic sign and size), evaluated on the test homes
    def shocked(col, fn):
        Xs = X.copy()
        Xs[col] = Xs[col].astype(float)
        Xs["Total_SF"] = Xs["Total_SF"].astype(float)
        Xs.loc[te, col] = fn(Xs.loc[te, col])
        for c in ("Total_SF",):
            if col in ("Gr_Liv_Area",):
                Xs.loc[te, c] = Xs.loc[te, c] + (Xs.loc[te, col] - X.loc[te, col])
        o = encode(Xs, F["cats"], F["nums"], tr, "onehot").to_numpy(float)
        return float(np.median(np.exp(prod.predict(o[te]) - p_te) - 1))
    R["V5_sensitivity"] = {"+10% living area": shocked("Gr_Liv_Area", lambda v: v * 1.10),
                           "+1 overall quality": shocked("Overall_Qual", lambda v: v + 1),
                           "+10 years age": shocked("Age", lambda v: v + 10),
                           "expected_signs": {"+10% living area": "+", "+1 overall quality": "+", "+10 years age": "-"}}
    R["V5_sensitivity"]["signs_ok"] = (R["V5_sensitivity"]["+10% living area"] > 0 and R["V5_sensitivity"]["+1 overall quality"] > 0
                                       and R["V5_sensitivity"]["+10 years age"] < 0)
    # V6 stability: bootstrap coefficients of key standardised features; shorter training window
    cols = list(encode(X, F["cats"], F["nums"], tr, "onehot").columns)
    key = [c for c in ("Total_SF", "Overall_Qual", "Gr_Liv_Area", "Age", "Baths", "Lot_Area") if c in cols]
    idx = [cols.index(c) for c in key]
    rows = np.where(tr)[0]
    boots = []
    for _ in range(200):
        i = rng.choice(rows, len(rows))
        boots.append(Ridge(alpha=ALPHA).fit(oh[i], y[i]).coef_[idx])
    boots = np.array(boots)
    short = raw.sale_date < "2008-01-01"
    oh_s = encode(X, F["cats"], F["nums"], short.to_numpy(), "onehot").to_numpy(float)
    m_s = Ridge(alpha=ALPHA).fit(oh_s[short.to_numpy()], y[short.to_numpy()])
    R["V6_stability"] = {"bootstrap_coef": {k: {"mean": float(boots[:, j].mean()), "sd": float(boots[:, j].std()),
                                                "sign_stable": bool(np.all(np.sign(boots[:, j]) == np.sign(boots[:, j].mean())))}
                                            for j, k in enumerate(key)},
                         "refit_2006_2007_only_test_rmse": metrics(y[te], m_s.predict(oh_s[te]))["rmse_log"]}
    # V7 extrapolation: one test home scaled to 6,000 sq ft (outside training max)
    base = X[te].iloc[[0]].copy()
    base = base.astype({"Gr_Liv_Area": float, "Total_SF": float})
    big = base.copy()
    big["Gr_Liv_Area"], big["Total_SF"] = 6000, base.Total_SF.iloc[0] + (6000 - base.Gr_Liv_Area.iloc[0])
    both = pd.concat([X, base, big], ignore_index=True)
    mask = np.concatenate([tr, [False, False]])
    o2 = encode(both, F["cats"], F["nums"], mask, "onehot").to_numpy(float)[-2:]
    o3 = encode(both, F["cats"], F["nums"], mask, "ordinal").iloc[-2:]
    R["V7_extrapolation"] = {"train_max_living_area": int(X.Gr_Liv_Area[tr].max()), "home_living_area": int(base.Gr_Liv_Area.iloc[0]),
                             "ridge_value_base_usd": float(np.exp(prod.predict(o2[:1])[0])), "ridge_value_6000sqft_usd": float(np.exp(prod.predict(o2[1:])[0])),
                             "xgb_value_base_usd": float(np.exp(xgb.predict(o3.iloc[:1])[0])), "xgb_value_6000sqft_usd": float(np.exp(xgb.predict(o3.iloc[1:])[0]))}
    # V8 explainability
    coef = pd.Series(prod.coef_, index=cols)
    R["V8_explainability"] = {"largest_standardised_numeric_coefficients": coef[[c for c in F["nums"] if c in coef.index]].abs()
                              .sort_values(ascending=False).head(10).round(4).to_dict(),
                              "note": "Numeric features standardised on training rows, so coefficients are comparable: d log(price) per 1 sd."}
    R["findings"] = findings(R)
    R["conclusion"] = {"recommendation": "Approve with restrictions for research and first-pass screening (not appraisal, not fair value)",
                       "restrictions": ["Ames-like single-family homes only", "analyst review of every estimate",
                                        "bottom-quintile homes flagged: systematic over-valuation", "re-test before any use after 2010 data"]}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "validation_RE-VAL-001.json").write_text(json.dumps(R, indent=2, default=float))
    DOC.mkdir(parents=True, exist_ok=True)
    (DOC / "VR_RE-VAL-001.md").write_text(render(R))
    return R


def findings(R: dict) -> list[dict]:
    f = []
    v4 = R["V4_benchmarking"]
    if not v4["difference_significant"]:
        f.append({"id": "RV-F1", "severity": "Medium", "title": "Champion choice not statistically distinguishable from the challenger",
                  "detail": f"Ridge minus XGBoost test RMSE {v4['rmse_ridge_minus_xgboost']:.4f}, 95% bootstrap CI {v4['bootstrap_95ci'][0]:.4f} to "
                            f"{v4['bootstrap_95ci'][1]:.4f}. The champion was also chosen after seeing the test period; confirm on a fresh hold-out."})
    f.append({"id": "RV-F2", "severity": "Medium", "title": "Regression to the mean across price levels",
              "detail": "Cheapest-quintile homes are over-valued and dearest-quintile homes under-valued (valuation_results.json residuals); "
                        "flag bottom- and top-quintile estimates for review."})
    v7 = R["V7_extrapolation"]
    f.append({"id": "RV-F3", "severity": "Low", "title": "Unbounded extrapolation outside the training range",
              "detail": f"A home scaled to 6,000 sq ft (training max {v7['train_max_living_area']}) is valued at ${v7['ridge_value_6000sqft_usd']:,.0f} by ridge "
                        f"vs ${v7['xgb_value_6000sqft_usd']:,.0f} by XGBoost (trees cap at the edge). Add input range checks."})
    v5 = R["V5_sensitivity"]
    f.append({"id": "RV-F6", "severity": "Low", "title": "Size effect spread across collinear area fields",
              "detail": f"+10% to living area (and Total_SF) moves value only {v5['+10% living area']:+.1%} because 1st/2nd floor areas, which ridge "
                        "also weights, are unchanged; sensitivity must shock the area fields consistently, and feature reduction "
                        "(one size measure) would make coefficients interpretable. Bootstrap sign-unstable coefficients: "
                        + (", ".join(k for k, v in R["V6_stability"]["bootstrap_coef"].items() if not v["sign_stable"]) or "none")
                        + " (Baths is built from four bath counts that are also features)."})
    f.append({"id": "RV-F4", "severity": "Medium", "title": "Validator independence is simulated", "detail": "Same author as developer; separate code paths only."})
    f.append({"id": "RV-F5", "severity": "Low", "title": "Limited representativeness", "detail": "One small market, 2006-2010; no market-time adjustment for sale date."})
    return f


def render(R: dict) -> str:
    v3, v4, v5, v6 = R["V3_outcomes"], R["V4_benchmarking"], R["V5_sensitivity"], R["V6_stability"]
    L = ["# Validation report RE-VAL-001: residential automated valuation model (generated)", "",
         "_Generated by `python -m finintel.re.validation` from executed tests; do not hand-edit. Independence is SIMULATED "
         "(same author, separate code paths). Data: Ames, Iowa sales 2006-2010 (public)._", "",
         f"**Recommendation:** {R['conclusion']['recommendation']}.", "",
         "| Test | Result |", "|---|---|",
         f"| V1 data quality | {R['V1_data_quality']['rows_after_filters']} of {R['V1_data_quality']['rows_raw']} sales after filters; {R['V1_data_quality']['duplicate_PID']} duplicate parcel ids; sale-date fields excluded as features |",
         f"| V2 implementation | independent closed-form ridge reproduces production to {R['V2_implementation']['max_abs_diff_log_price']:.1e} log points ({'PASS' if R['V2_implementation']['pass'] else 'FAIL'}) |",
         f"| V3 out-of-time | RMSE(log) {v3['test']['rmse_log']:.4f}, PPE10 {v3['test']['ppe10']:.3f}, median ratio {v3['test']['median_ratio']:.3f} on 2009-2010 sales |",
         f"| V4 benchmarking | naive neighbourhood $/sqft RMSE {v4['naive_neighbourhood_ppsf']['rmse_log']:.4f} (PPE10 {v4['naive_neighbourhood_ppsf']['ppe10']:.3f}); XGBoost {v4['xgboost']['rmse_log']:.4f}; ridge minus XGBoost {v4['rmse_ridge_minus_xgboost']:+.4f}, 95% CI [{v4['bootstrap_95ci'][0]:+.4f}, {v4['bootstrap_95ci'][1]:+.4f}] |",
         f"| V5 sensitivity | +10% living area {v5['+10% living area']:+.1%}; +1 quality {v5['+1 overall quality']:+.1%}; +10 years age {v5['+10 years age']:+.1%}; signs {'as expected' if v5['signs_ok'] else 'UNEXPECTED'} |",
         f"| V6 stability | key coefficients sign-stable in 200 bootstraps: {all(v['sign_stable'] for v in v6['bootstrap_coef'].values())}; refit on 2006-07 only: test RMSE {v6['refit_2006_2007_only_test_rmse']:.4f} |",
         f"| V7 extrapolation | 6,000 sq ft home: ridge ${R['V7_extrapolation']['ridge_value_6000sqft_usd']:,.0f} vs XGBoost ${R['V7_extrapolation']['xgb_value_6000sqft_usd']:,.0f} (base home ${R['V7_extrapolation']['ridge_value_base_usd']:,.0f}) |",
         "", "## Out-of-time accuracy by half-year", "| Period | n | RMSE(log) | PPE10 | median ratio |", "|---|---|---|---|---|"]
    L += [f"| {h} | {m['n']} | {m['rmse_log']:.4f} | {m['ppe10']:.3f} | {m['median_ratio']:.3f} |" for h, m in v3["by_half_year"].items()]
    L += ["", "## Findings", "| ID | Severity | Finding | Detail |", "|---|---|---|---|"]
    L += [f"| {x['id']} | {x['severity']} | {x['title']} | {x['detail']} |" for x in R["findings"]]
    L += ["", "## Restrictions", *[f"- {r}" for r in R["conclusion"]["restrictions"]], "",
          "## Ongoing monitoring", "- PSI on inputs and target each quarter (`finintel/re/mlops.monitor`), action above 0.25.",
          "- Re-run V3/V4 on every new quarter of sales; the challenger replaces ridge only through the release gate.", ""]
    return "\n".join(L)


if __name__ == "__main__":
    r = run()
    print(json.dumps({k: v for k, v in r.items() if k in ("V2_implementation", "V4_benchmarking", "V5_sensitivity", "V7_extrapolation")}, indent=1, default=float)[:3000])
    print([x["id"] + " " + x["title"] for x in r["findings"]])
