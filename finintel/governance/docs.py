"""Generate model documentation from ACTUAL run artifacts (Module D).

Documents are regenerated from metrics files so they can never drift from the evidence.
  docs/models/MDD_DM-001.md  model development document (DM-001/002/003 family)
  docs/models/VR_DM-001.md   independent validation report
  docs/models/MDD_PA-001.md + VR_PA-001.md  bond analytics engine
"""
from __future__ import annotations

import json
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

from finintel.governance import store
from finintel.quant.features import FEATURE_DESCRIPTIONS

ROOT = Path(__file__).resolve().parents[2]
DOCS = ROOT / "docs" / "models"


def _f(x, n=3):
    return "n/a" if x is None else f"{x:.{n}f}"


def write_mdd() -> Path:
    m = json.loads((ROOT / "artifacts" / "quant" / "metrics.json").read_text())
    models = m["models"]
    lines = [
        "# Model Development Document — DM-001 Corporate Distress-Proxy Model (with DM-002 challenger, DM-003 baseline)",
        "", f"_Generated from `artifacts/quant/metrics.json` on {date.today()}. Do not edit by hand; run `python -m finintel.governance.seed`._", "",
        "## 1. Purpose and intended use",
        "Rank U.S.-listed **non-financial** corporate issuers by the relative risk that they enter a financial-distress *proxy* state in the next "
        "fiscal year, to prioritise credit research. **Scores are not probabilities of default** and must not be used for position sizing, "
        "pricing, capital, provisioning or automated decisions.", "",
        "## 2. Data",
        f"- Source: SEC XBRL `frames` API (public), all filers, calendar years 2010–2025. Dataset SHA-256: `{m['dataset_sha256']}`.",
        "- Fields coalesced across alternative us-gaap tags (`finintel/quant/sec_data.py`). Cleaning rules: total assets > 0 and ≥ $50m; "
        "liabilities derived from assets − equity when missing; classified balance sheet required (excludes banks/insurers).",
        "- Limitations: tag inconsistency (interest expense missing for ~40% of rows, captured by an indicator), fiscal years mapped to "
        "calendar frames, restatements not tracked.", "",
        "## 3. Target definition (proxy label)",
        "`D(t) = 1` if book equity ≤ 0, or (EBIT / interest expense < 1 **and** operating cash flow < 0). "
        "Target `y(t) = 1` if `D(t)=0` and `D(t+1)=1`. Population: firms not distressed at t that file again at t+1. "
        "Firms that stop filing are excluded (censoring; see validation T8).", "",
        "## 4. Sample design (time-based, no shuffling across years)", "",
        "| Split | Fiscal years | n | Event rate |", "|---|---|---|---|"]
    for k, s in m["splits"].items():
        lines.append(f"| {k} | {s['years'][0]}–{s['years'][1]} | {s['n']:,} | {100 * s['event_rate']:.2f}% |")
    lines += ["", "Leakage controls: features use t and t−1 only; label uses t+1; winsorisation bounds and median imputation fitted on "
              "train only; calibration fitted on validation years only; test and OOT used once for reporting.", "",
              "## 5. Features", "", "| Feature | Definition |", "|---|---|"]
    lines += [f"| `{k}` | {v} |" for k, v in FEATURE_DESCRIPTIONS.items()]
    lines += ["", "## 6. Methodology",
              "- **DM-003 baseline**: logistic regression, L2 (C=0.1), class-balanced, standardised inputs.",
              "- **DM-001 champion**: random forest, 300 trees, max depth 8, min leaf 25, balanced subsample weights.",
              f"- **DM-002 challenger**: XGBoost, `scale_pos_weight`={m['pos_weight']:.1f}; tuned by expanding-window yearly CV on PR-AUC; "
              f"selected {m['xgb_tuning']['best']}.",
              "- Class imbalance: class weights (not resampling) to keep the data distribution intact; probabilities then re-calibrated.",
              "- Calibration: Platt (sigmoid) on 2019–2020. Isotonic compared and rejected because it creates tied scores (see §8).", "",
              "## 7. Performance (calibrated scores)", "",
              "| Model | Test AUC | Test PR-AUC | Test Brier | Test KS | OOT AUC | OOT PR-AUC |", "|---|---|---|---|---|---|---|"]
    for name, r in models.items():
        lines.append(f"| {name} | {_f(r['test']['roc_auc'])} | {_f(r['test']['pr_auc'])} | {_f(r['test']['brier'], 4)} | "
                     f"{_f(r['test']['ks'])} | {_f(r['oot']['roc_auc'])} | {_f(r['oot']['pr_auc'])} |")
    champ = models["random_forest_benchmark"]
    lines += ["", f"Test event rate {100 * champ['test']['event_rate']:.2f}% (PR-AUC of a random model ≈ event rate). "
              f"Climatology Brier on test = {champ['test']['brier_reference_climatology']:.4f}.", "",
              "### Threshold trade-offs (champion, test)", "", "| Flag top % | Threshold | Flagged | Precision | Recall |", "|---|---|---|---|---|"]
    for t in champ["threshold_tradeoffs_test"]:
        lines.append(f"| {t['flag_top_pct']} | {t['threshold']:.3f} | {t['flagged']} | {t['precision']:.3f} | {t['recall']:.3f} |")
    c = champ["test"]["confusion"]
    lines += ["", f"Policy threshold = 90th percentile of validation scores ({champ['test']['threshold']:.3f}). Test confusion matrix: "
              f"TP {c['tp']}, FP {c['fp']}, FN {c['fn']}, TN {c['tn']} (precision {champ['test']['precision']:.3f}, recall {champ['test']['recall']:.3f}).", "",
              "### Calibration curve (champion, test; quantile bins)", "", "| Mean predicted | Observed |", "|---|---|"]
    cc = champ["test"]["calibration_curve"]
    lines += [f"| {a:.4f} | {b:.4f} |" for a, b in zip(cc["mean_predicted"], cc["observed"])]
    lines += ["", "## 8. Calibration method comparison (test)", "", "| Model | Uncalibrated Brier | Isotonic Brier | Isotonic distinct scores | Sigmoid Brier |", "|---|---|---|---|---|"]
    for name, r in models.items():
        cm = r["calibration_comparison_test"]
        lines.append(f"| {name} | {cm['uncalibrated_brier']:.4f} | {cm['isotonic_brier']:.4f} | {cm['isotonic_distinct_scores']} | {cm['sigmoid_brier']:.4f} |")
    lines += ["", "## 9. Explainability", "Global mean |SHAP| on test (XGBoost challenger, TreeSHAP):", "", "| Feature | Mean abs SHAP |", "|---|---|"]
    lines += [f"| {r['feature']} | {r['mean_abs_shap']:.3f} |" for r in m["shap_global_test"][:10]]
    lines += ["", "Logistic baseline standardised coefficients (sign = direction of effect on log-odds):", "", "| Feature | Coefficient |", "|---|---|"]
    lines += [f"| {k} | {v:+.3f} |" for k, v in sorted(m["logistic_coefficients_std"].items(), key=lambda kv: -abs(kv[1]))]
    lines += ["", "## 10. Sensitivity analysis (XGBoost, test; mean change in score for ±0.5/1.0 s.d. shocks)", "", "| Feature | −1.0sd | −0.5sd | +0.5sd | +1.0sd |", "|---|---|---|---|---|"]
    sens = pd.DataFrame(m["sensitivity_xgb_test"]).pivot(index="feature", columns="shock_std", values="mean_delta_score")
    for f, r in sens.iterrows():
        lines.append(f"| {f} | " + " | ".join(f"{v:+.4f}" for v in r.values) + " |")
    lines += ["", "## 11. Limitations",
              "1. Proxy label — not default; accounting-based and backward-looking.",
              "2. Survivorship/censoring — issuers that stop filing are excluded; many real defaults are therefore missing.",
              "3. No market data (equity volatility, spreads) — structural-model signals absent; book equity used in Altman X4.",
              "4. Calibration level depends on the macro regime of the calibration window (2019–2020).",
              "5. Fiscal-to-calendar alignment and tag inconsistency in XBRL.",
              "6. Explanations use the XGBoost challenger as surrogate for the RF champion.", "",
              "## 12. Reproducibility",
              "`python -m finintel.quant.sec_data` → `python -m finintel.quant.train` (seed 42). Runs logged to MLflow "
              "(`artifacts/mlflow.db`, experiment `distress_proxy_models`).", ""]
    p = DOCS / "MDD_DM-001.md"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text("\n".join(lines))
    return p


def write_validation_report(v: dict, finding_ids: list[int]) -> Path:
    t = v["tests"]
    f_rows = [r for r in store.rows("SELECT * FROM findings WHERE model_id='DM-001' ORDER BY finding_id")]
    ch = store.rows("SELECT * FROM challenges WHERE model_id='DM-001' ORDER BY challenge_id")
    L = ["# Independent Validation Report — DM-001 Corporate Distress-Proxy Model", "",
         f"_Generated from `artifacts/validation/validation_results.json` on {date.today()}. Validator: rita.risk (simulated independent function — see finding on independence)._", "",
         "## 1. Scope", "Initial validation covering conceptual soundness, data, outcomes analysis (back-testing), benchmarking, stability, sensitivity and "
         "use restrictions, following the components in SR 26-2 §V. The validator rebuilt the dataset and recomputed all metrics independently "
         "(`finintel/validation/validate.py`).", "",
         "## 2. Conclusion", "**Approve with restrictions** — research triage only; scores are not PDs; quarterly OOT monitoring; recalibration required before 2027-03-31.", "",
         "## 3. Test results", "", "| Test | Result | Pass |", "|---|---|---|",
         f"| T1 Reproducibility | developer AUC {t['T1_reproducibility']['developer_test_auc']:.6f} vs recomputed {t['T1_reproducibility']['recomputed_test_auc']:.6f} | {t['T1_reproducibility']['pass']} |",
         f"| T2 Discrimination (target AUC ≥ 0.75) | test AUC {t['T2_discrimination']['test']['auc']:.3f} / PR-AUC {t['T2_discrimination']['test']['pr_auc']:.3f}; OOT AUC {t['T2_discrimination']['oot']['auc']:.3f} / PR-AUC {t['T2_discrimination']['oot']['pr_auc']:.3f} | {t['T2_discrimination']['pass']} |",
         f"| T4 Calibration level (pred/obs within 0.75–1.33) | test {t['T4_calibration']['test']['ratio_pred_to_obs']:.2f}x; OOT {t['T4_calibration']['oot']['ratio_pred_to_obs']:.2f}x | {t['T4_calibration']['pass']} |",
         f"| T4 Hosmer-Lemeshow | test stat {t['T4_calibration']['test']['hosmer_lemeshow']['statistic']:.1f} (p={t['T4_calibration']['test']['hosmer_lemeshow']['p_value']:.4f}); OOT stat {t['T4_calibration']['oot']['hosmer_lemeshow']['statistic']:.1f} (p={t['T4_calibration']['oot']['hosmer_lemeshow']['p_value']:.4f}) | informational |",
         f"| T5 Score PSI train→OOT (< 0.25) | {t['T5_stability']['score_psi_train_vs_oot']:.3f}; features > 0.25: {t['T5_stability']['features_psi_gt_0_25'] or 'none'} | {t['T5_stability']['pass']} |"]
    for k, c in t["T7_directional"].items():
        L.append(f"| T7 Directional: {k} | mean score change {c['mean_score_change']:+.4f} | {c['pass']} |")
    L += ["", "### T3 Benchmarking — bootstrap 95% CI of AUC difference (300 resamples)", "", "| Comparison | Test CI | OOT CI |", "|---|---|---|"]
    for k, d in t["T3_benchmarking"].items():
        L.append(f"| {k} | [{d['test']['ci95'][0]:+.3f}, {d['test']['ci95'][1]:+.3f}] | [{d['oot']['ci95'][0]:+.3f}, {d['oot']['ci95'][1]:+.3f}] |")
    L += ["", "### T6 Back-testing by fiscal year (champion)", "", "| FY | n | Observed | Predicted | AUC |", "|---|---|---|---|---|"]
    L += [f"| {r['fiscal_year']} | {r['n']} | {r['observed']:.3f} | {r['predicted']:.3f} | {r['auc']:.3f} |" for r in t["T6_backtest"]]
    L += ["", "### T4 Calibration deciles (OOT)", "", "| Decile | n | Observed events | Expected events | Mean score |", "|---|---|---|---|---|"]
    L += [f"| {int(r['g']) + 1} | {r['n']} | {r['observed']:.0f} | {r['expected']:.1f} | {r['mean_p']:.4f} |" for r in t["T4_calibration"]["oot"]["hosmer_lemeshow"]["deciles"]]
    L += ["", "### T5 Feature PSI (train → OOT)", "", "| Feature | PSI |", "|---|---|"]
    L += [f"| {k} | {v:.3f} |" for k, v in t["T5_stability"]["feature_psi_train_vs_oot"].items()]
    L += ["", "### T8 Censoring — share of firm-years with no next-year filing", "", "| FY | Share |", "|---|---|"]
    L += [f"| {r['fiscal_year']} | {r['share_not_observed_next_year']:.3f} |" for r in t["T8_data"]["censoring_by_year"]]
    L += ["", "## 4. Conceptual soundness assessment",
          "- Ratio set follows established distress literature (Altman 1968 components with book equity; leverage, coverage, liquidity, cash-flow "
          "debt service). Appropriate for a ranking objective.",
          "- Time-based design, train-only preprocessing and single-use test sets are adequate leakage controls.",
          "- Weaknesses: proxy label, censoring, no market information, regime-dependent calibration (see findings).", "",
          "## 5. Findings", "", "| ID | Severity | Title | Owner | Due | Status |", "|---|---|---|---|---|---|"]
    L += [f"| F-{r['finding_id']} | {r['severity']} | {r['title']} | {r['owner']} | {r['due_date']} | {r['status']} |" for r in f_rows]
    L += [""] + [f"**F-{r['finding_id']} {r['title']}.** {r['description']}" for r in f_rows]
    L += ["", "## 6. Effective challenge log", "", "| Raised by | Topic | Challenge | Response | Outcome |", "|---|---|---|---|---|"]
    L += [f"| {c['raised_by']} | {c['topic']} | {c['challenge']} | {c['response']} | {c['outcome']} |" for c in ch]
    L += ["", "## 7. Ongoing monitoring plan",
          "- Quarterly: score PSI and feature PSI vs training (alert > 0.25), mean predicted vs realised rate once labels mature (alert outside 0.75–1.33x).",
          "- Annually: full back-test, benchmark refresh, recalibration review.",
          "- Triggers for revalidation: new features/data, methodology change, recalibration (see change log)."]
    p = DOCS / "VR_DM-001.md"
    p.write_text("\n".join(L) + "\n")
    return p


def validate_bond_engine() -> dict:
    """Independent checks of PA-001 against brute-force numerical methods."""
    from finintel.portfolio import analytics as pa
    h = pa.holdings()
    rows = []
    for r in h.itertuples():
        t, cf = pa.cashflows(r.coupon_pct, r.maturity)
        y = r.ytm
        p0 = pa.price_from_yield(y, t, cf)
        dy = 1e-4
        up, dn = pa.price_from_yield(y + dy, t, cf), pa.price_from_yield(y - dy, t, cf)
        fd_dur = (dn - up) / (2 * p0 * dy)
        fd_conv = (up + dn - 2 * p0) / (p0 * dy ** 2)
        shock = 0.02
        full = pa.price_from_yield(y + shock, t, cf) / p0 - 1
        approx = -r.modified_duration * shock + 0.5 * r.convexity * shock ** 2
        rows.append({"ticker": r.ticker, "price_roundtrip_err": abs(p0 - r.price), "dur_err": abs(fd_dur - r.modified_duration),
                     "conv_rel_err": abs(fd_conv - r.convexity) / r.convexity, "taylor_err_200bp_pct": 100 * abs(full - approx)})
    df = pd.DataFrame(rows)
    return {"max_price_roundtrip_err": float(df.price_roundtrip_err.max()), "max_duration_err": float(df.dur_err.max()),
            "max_convexity_rel_err": float(df.conv_rel_err.max()), "max_taylor_err_200bp_pct": float(df.taylor_err_200bp_pct.max()),
            "mean_taylor_err_200bp_pct": float(df.taylor_err_200bp_pct.mean()), "per_bond": df.round(6).to_dict(orient="records")}


def write_pa_docs() -> dict:
    r = validate_bond_engine()
    mdd = ["# Model Development Document — PA-001 Bond Analytics and Scenario Engine", "",
           f"_Generated {date.today()}._", "", "## Purpose", "Duration, convexity, DV01, limit utilisation inputs and hypothetical scenario P&L for the "
           "synthetic Harborview Credit Fund. Fixed-rate bullet bonds only.", "", "## Methodology",
           "Yield solved from clean price by Brent's method on semi-annual cash flows; Macaulay/modified duration and convexity in closed form; "
           "scenario P&L by second-order Taylor expansion `dP/P ≈ −D·Δy + ½·C·Δy²` with rate and rating-bucket spread shocks.", "",
           "## Assumptions and limitations", "- Settlement = as-of date; accrued interest ignored (clean-price MV).",
           "- Spread duration ≈ modified duration (bullets only). Callable/floating bonds out of scope.",
           "- Scenario shocks are hypothetical, not calibrated to history. Price history for volatility is synthetic.",
           "- Taylor approximation error grows with shock size (see VR).", ""]
    (DOCS / "MDD_PA-001.md").write_text("\n".join(mdd))
    vr = ["# Validation Report — PA-001 Bond Analytics and Scenario Engine", "", f"_Generated {date.today()} from `finintel/governance/docs.py::validate_bond_engine`._", "",
          "Independent numerical checks against brute-force repricing:", "", "| Check | Result | Tolerance | Pass |", "|---|---|---|---|",
          f"| Price ↔ yield round trip (max abs error, price points) | {r['max_price_roundtrip_err']:.2e} | 1e-6 | {r['max_price_roundtrip_err'] < 1e-6} |",
          f"| Modified duration vs central finite difference (max abs, years) | {r['max_duration_err']:.2e} | 1e-3 | {r['max_duration_err'] < 1e-3} |",
          f"| Convexity vs finite difference (max relative error) | {r['max_convexity_rel_err']:.2e} | 1e-2 | {r['max_convexity_rel_err'] < 1e-2} |",
          f"| Taylor P&L vs full repricing, +200bp (max abs, % of price) | {r['max_taylor_err_200bp_pct']:.3f}% | 0.25% | {r['max_taylor_err_200bp_pct'] < 0.25} |",
          "", f"Mean Taylor error at +200bp: {r['mean_taylor_err_200bp_pct']:.4f}% of price.", "",
          "## Finding and remediation",
          ("F-PA-1 (Medium): the second-order Taylor approximation exceeded the 0.25%-of-price tolerance at +200bp for long-dated bonds. "
           "Remediation implemented: `run_scenario` now reprices every bond exactly at the shocked yield; the Taylor estimate is retained "
           "only as an explanatory decomposition (`taylor_pnl_musd`). Status: closed by code change, verified by unit test "
           "`tests/test_portfolio.py::test_scenario_uses_full_repricing`."
           if r['max_taylor_err_200bp_pct'] >= 0.25 else "No findings."),
          "", "## Conclusion", "Approved with restrictions: fixed-rate bullet bonds only; scenario P&L by full repricing.", ""]
    (DOCS / "VR_PA-001.md").write_text("\n".join(vr))
    return r
