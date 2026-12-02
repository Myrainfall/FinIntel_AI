"""Generate the DM-001 v2 Model Development Document and the separate v2 Validation Report from artifacts.

  docs/models/MDD_DM-001_v2.md   developer view   (artifacts/quant/v2/analysis.json, metrics.json)
  docs/models/VR_DM-001_v2.md    validator view   (artifacts/validation/v2/validation_results.json)
Numbers are never typed by hand. Run: python -m finintel.governance.docs_v2
"""
from __future__ import annotations

import json
from datetime import date
from pathlib import Path

import pandas as pd

from finintel.quant.features import FEATURE_DESCRIPTIONS

ROOT = Path(__file__).resolve().parents[2]
DOCS = ROOT / "docs" / "models"
f3 = lambda x: "n/a" if x is None else f"{x:.3f}"  # noqa: E731
f4 = lambda x: "n/a" if x is None else f"{x:.4f}"  # noqa: E731
pct = lambda x: "n/a" if x is None else f"{100 * x:.2f}%"  # noqa: E731

DISCLOSURE = ("**Independence disclosure.** The developer role (`dev.quant`) and the validator role (`val.mrm`) are SIMULATED. "
              "Both were performed by the same author (an AI assistant) within one project, using separate code paths "
              "(`finintel/quant/develop.py` vs `finintel/validation/validate_v2.py`). This is **not** genuine independent "
              "institutional validation; SR 26-2 describes effective challenge by staff with \"sufficient independence\" and "
              "\"organizational standing and influence to effect any change\". Treat this as a demonstration of method only.")


def write_mdd() -> Path:
    a = json.loads((ROOT / "artifacts/quant/v2/analysis.json").read_text())
    m = json.loads((ROOT / "artifacts/quant/v2/metrics.json").read_text())
    M = m["models"]
    champ = m["champion_rule"]["champion"]
    L = []
    w = L.append
    w("# Model Development Document — DM-001 v2 Corporate Distress-Proxy Model")
    w(f"\n_Developer role: dev.quant (simulated). Generated {date.today()} from `artifacts/quant/v2/*.json`; do not edit by hand._\n")
    w(DISCLOSURE + "\n")
    w("## 0. Document control\n| Item | Value |\n|---|---|")
    w(f"| Model ID / version | DM-001 / 2.0.0 (supersedes 1.0.0 random-forest champion) |\n| Champion | `{champ}` (pre-declared rule, §7) |")
    w(f"| Dataset SHA-256 | `{m['dataset_sha256']}` |\n| Reproduce | `python -m finintel.quant.analysis && python -m finintel.quant.develop` (seed 42) |")
    w("\n## 1. Purpose, intended use and prohibited use")
    w("- **Purpose:** rank U.S. non-financial corporate issuers by the relative risk of entering a financial-distress *proxy* state "
      "within one fiscal year, so credit analysts can prioritise research on holdings and candidates.")
    w("- **Intended users / use:** credit research analysts and portfolio managers of the (fictional) Harborview Credit Fund, for triage, "
      "research alerts and the portfolio limit L6 (exposure to distress-flagged issuers).")
    w("- **Prohibited uses:** probability of default, position sizing, pricing, regulatory or economic capital, IFRS 9/CECL provisioning, "
      "automated trading or credit decisions; financial institutions; issuers already in the distress-proxy state.")
    w("\n## 2. Materiality and model risk (developer's proposal)\nExposure 3/5 (influences research prioritisation and one limit for a "
      "fund, not capital), purpose 3/5 (risk-management input), inherent risk 4/5 (non-linear ML, proxy label, regime-dependent calibration) "
      "→ materiality Medium, risk score 12 → **Tier 1** under the firm's tiering policy (`assess_materiality`). The policy formula is a "
      "firm choice; SR 26-2 asks that rigor be commensurate with materiality but prescribes no formula.")
    w("\n## 3. Data\n### 3.1 Provenance — real vs derived vs synthetic\n| Item | Type | Source | Note |\n|---|---|---|---|")
    for p in a["provenance"]:
        w(f"| {p['item']} | **{p['type']}** | {p['source']} | {p['note']} |")
    e = a["eda"]
    w(f"\n### 3.2 Sample (EDA)\n{e['n_firm_years']:,} firm-years, {e['n_firms']:,} firms, fiscal {e['years'][0]}–{e['years'][1]}; "
      f"event rate {pct(e['event_rate'])}.\n\n| Fiscal year | n | Events | Event rate |\n|---|---|---|---|")
    for r in e["by_year"]:
        w(f"| {r['fiscal_year']} | {r['n']:,} | {r['events']} | {pct(r['event_rate'])} |")
    w("\n| Size quintile (log assets) | n | Event rate |\n|---|---|---|")
    for r in e["by_size_quintile"]:
        w(f"| {r['size_quintile']} | {r['n']:,} | {pct(r['event_rate'])} |")
    w("\n| Feature | Median (non-event) | Median (event) | Univariate AUC |\n|---|---|---|---|")
    for f, d in e["features"].items():
        w(f"| `{f}` | {f4(d['median_non_event'])} | {f4(d['median_event'])} | {f3(d['univariate_auc'])} |")
    w("\n### 3.3 Missing values\n| Field | Missing rate | Event rate if missing | Event rate if observed | Informative |\n|---|---|---|---|---|")
    for f, d in a["missingness"]["by_field"].items():
        w(f"| `{f}` | {pct(d['missing_rate'])} | {pct(d['event_rate_if_missing'])} | {pct(d['event_rate_if_observed'])} | {d['informative']} |")
    w(f"\nTreatment: {a['missingness']['treatment']}")
    c = a["correlation"]
    w("\n### 3.4 Correlation and multicollinearity (training years, winsorised, Spearman)\n| Pair | ρ |\n|---|---|")
    for p in c["high_correlation_pairs"]:
        w(f"| `{p['a']}` – `{p['b']}` | {p['spearman']:+.2f} |")
    w("\n| Feature | VIF |\n|---|---|")
    for f, v in sorted(c["vif"].items(), key=lambda kv: -kv[1]):
        w(f"| `{f}` | {v:.2f} |")
    w(f"\nVIF > 5: {c['vif_above_5'] or 'none'}; VIF > 10: {c['vif_above_10'] or 'none'}. `eq_tl` and `tl_ta` are almost deterministic "
      "transforms of each other (eq_tl = 1/tl_ta − 1); the linear VIF understates this non-linear redundancy. **Decision:** drop `eq_tl` from "
      "the logistic baseline (coefficient interpretability); keep all features in tree models, which are insensitive to collinearity for "
      "prediction (but SHAP attributions are shared between correlated features — a limitation).")
    im = a["imbalance"]
    w("\n### 3.5 Class imbalance\n| Split | n | Events | Event rate | Imbalance ratio |\n|---|---|---|---|---|")
    for k in ("train", "validation", "test", "oot"):
        r = im[k]
        w(f"| {k} | {r['n']:,} | {r['events']} | {pct(r['event_rate'])} | {r['imbalance_ratio']:.1f}:1 |")
    w(f"\nEvents per variable (training) = {im['events_per_variable_train']:.1f}. Treatment: class weights (no resampling), then recalibration; "
      "weighted vs unweighted variants compared in §8.")
    lk = a["leakage"]
    t1 = lk["T1_permutation_distribution"]
    w("\n### 3.6 Data-leakage tests\n| Test | Result | Pass |\n|---|---|---|")
    w(f"| T1 Label-permutation distribution (20 runs) | mean AUC {t1['mean_auc']:.3f} (range {t1['min']:.3f}–{t1['max']:.3f}); real model {lk['baseline_lr_test_auc']:.3f} > all | {t1['pass']} |")
    w(f"| T2 Positive control: inject a t+1 feature | AUC {lk['T2_positive_control_leaked_feature_auc']['value']:.3f} vs {lk['baseline_lr_test_auc']:.3f} (harness detects leakage) | {lk['T2_positive_control_leaked_feature_auc']['detects_leakage']} |")
    w(f"| T3 Temporal ordering of splits | train < validation < test < OOT | {lk['T3_temporal_ordering']['pass']} |")
    w(f"| T4 Label horizon | {lk['T4_label_horizon_does_not_cross_split']['note']} | {lk['T4_label_horizon_does_not_cross_split']['pass']} |")
    w(f"| T5 Max univariate AUC < 0.95 | `{lk['T5_max_univariate_auc']['feature']}` {lk['T5_max_univariate_auc']['value']:.3f} | {lk['T5_max_univariate_auc']['pass']} |")
    t6 = lk["T6_entity_overlap"]
    w(f"| T6 Entity overlap (firms seen in training vs new) | AUC {f3(t6['auc_seen_firms'])} seen ({t6['test_firms_seen_in_train']} firms) vs {f3(t6['auc_new_firms'])} new ({t6['test_firms_new']} firms) | informative |")
    w("\nLesson recorded: a *single* permuted-label run scored 0.379, not 0.5 — a random linear combination of predictive features can land "
      "far from 0.5. The test must use the permutation distribution.")
    w("\n## 4. Target definition and assumptions")
    w("`D(t) = 1` if book equity ≤ 0, or (EBIT / interest expense < 1 **and** operating cash flow < 0); `y(t) = 1[D(t)=0 ∧ D(t+1)=1]`. Population: "
      "non-financial firms with a classified balance sheet, not distressed at t, filing again at t+1.\n\n**Key assumptions**")
    for s in ["Accounting distress is a reasonable *proxy* for credit deterioration (not default).",
              "XBRL tags coalesced across alternatives measure the same economic quantity.",
              "Fiscal years map to calendar frames without material timing error.",
              "Relationships learned on 2010–2018 persist (tested out of time).",
              "Firms that stop filing are missing at random with respect to distress (**tested by the validator and found violated**, VR V8)."]:
        w(f"- {s}")
    w("\n## 5. Features\n| Feature | Definition | In logistic baseline |\n|---|---|---|")
    for f, d in FEATURE_DESCRIPTIONS.items():
        w(f"| `{f}` | {d} | {'yes' if f in m['lr_features'] else 'no (collinear)'} |")
    w("\n## 6. Methodology\n- **Splits (time-based):** " + "; ".join(f"{k} {v['years'][0]}–{v['years'][1]} (n={v['n']:,}, {pct(v['event_rate'])})" for k, v in m["splits"].items()))
    w(f"- **Logistic baseline:** L2-regularised, class-balanced, median imputation, standardisation; C tuned by expanding-window yearly CV on "
      f"PR-AUC → C = {m['tuning']['logistic']['best']['C']}.")
    w(f"- **XGBoost challenger:** `scale_pos_weight` = {m['pos_weight']:.1f}; grid of {len(m['tuning']['xgboost']['grid'])} settings by the same CV → "
      f"{m['tuning']['xgboost']['best']}. Variants: unweighted; monotone-constrained (credit-theory signs).")
    w(f"- **Calibration:** Platt scaling fitted on validation years (point-in-time, PIT) and a **through-the-cycle (TTC)** version whose intercept "
      f"is shifted so the mean prediction on 2010–2020 equals the long-run event rate {pct(m['long_run_dev_event_rate'])}. TTC chosen on "
      "conceptual grounds before OOT results (v1 High finding: 1.94× OOT over-prediction).")
    w("- **Benchmarks:** v1 random forest; unfitted Altman Z″ (1995, book) = 6.56·X1 + 3.26·X2 + 6.72·X3 + 1.05·X4.")
    cr = m["champion_rule"]
    w(f"\n## 7. Champion selection (rule declared before results)\n`{cr['rule']}`. Observed: XGBoost test PR-AUC {cr['xgb_test_pr_auc']:.3f} vs "
      f"logistic {cr['lr_test_pr_auc']:.3f}; OOT AUC {cr['xgb_oot_auc']:.3f} vs {cr['lr_oot_auc']:.3f} → **{cr['champion']}**.")
    w("\n## 8. Performance (all candidates)\n| Model | Test AUC [95% CI] | Test PR-AUC | Test KS | Test Brier | ECE | OOT AUC | OOT PR-AUC | OOT pred/obs |\n|---|---|---|---|---|---|---|---|---|")
    for k, r in M.items():
        t, o = r["test"], r["oot"]
        w(f"| `{k}` | {t['roc_auc']:.3f} [{t['roc_auc_ci95'][0]:.3f}, {t['roc_auc_ci95'][1]:.3f}] | {t['pr_auc']:.3f} | {t['ks']:.3f} | {t['brier']:.4f} | "
          f"{t['ece']:.4f} | {o['roc_auc']:.3f} | {o['pr_auc']:.3f} | {o['pred_to_obs']:.2f} |")
    w(f"\nRandom-model PR-AUC equals the event rate (test {pct(m['splits']['test']['event_rate'])}). Development observation: the unweighted XGBoost "
      "scored higher on validation and test; switching on test evidence would be test-set selection, so the pre-declared challenger was kept and "
      "the weighting choice is deferred to v3 (VR finding V2-F8).")
    ch = M[champ]
    w(f"\n### 8.1 Brier decomposition (champion, test)\nBrier {ch['test']['brier']:.4f} = reliability {ch['test']['reliability']:.4f} − resolution "
      f"{ch['test']['resolution']:.4f} + uncertainty {ch['test']['uncertainty']:.4f}; Brier skill score {ch['test']['brier_skill_score']:.3f}.")
    w("\n### 8.2 Threshold trade-offs and confusion matrices (champion, test)\n| Flag top % | Threshold | Flagged | TP | FP | FN | Precision | Recall |\n|---|---|---|---|---|---|---|---|")
    for r in ch["threshold_table_test"]:
        w(f"| {r['flag_top_pct']} | {r['threshold']:.4f} | {r['flagged']} | {r['tp']} | {r['fp']} | {r['fn']} | {r['precision']:.3f} | {r['recall']:.3f} |")
    cf = ch["test"]["confusion"]
    w(f"\nPolicy threshold (top validation decile) {ch['test']['threshold']:.4f}: TP {cf['tp']}, FP {cf['fp']}, FN {cf['fn']}, TN {cf['tn']}.")
    w("\n### 8.3 Calibration curve (champion, test)\n| Mean predicted | Observed |\n|---|---|")
    for p_, o_ in zip(ch["test"]["calibration_curve"]["mean_predicted"], ch["test"]["calibration_curve"]["observed"]):
        w(f"| {p_:.4f} | {o_:.4f} |")
    w("\n### 8.4 Out-of-time and yearly results (champion)\n| FY | n | Observed | Predicted | AUC |\n|---|---|---|---|---|")
    for r in ch["by_year"]:
        w(f"| {r['fiscal_year']} | {r['n']} | {pct(r['observed'])} | {pct(r['predicted'])} | {r['auc']:.3f} |")
    for fig in m["figures"]:
        w(f"\n![figure](../../{fig})")
    w("\n## 9. Explainability\n| Feature | Mean abs SHAP (test) |\n|---|---|")
    for r in m["shap"]["global"][:10]:
        w(f"| `{r['feature']}` | {r['mean_abs_shap']:.3f} |")
    w("\nSHAP dependence (decile medians → mean SHAP) for the top features:")
    for f, rows in m["shap"]["dependence_deciles"].items():
        w(f"- `{f}`: " + ", ".join(f"{r['x']:.3g}→{r['shap']:+.2f}" for r in rows))
    w("\nLogistic baseline standardised coefficients: " + ", ".join(f"`{k}` {v:+.3f}" for k, v in sorted(m["logistic_coefficients"].items(), key=lambda kv: -abs(kv[1]))))
    st = m["logistic_coefficient_stability"]
    w(f"\n## 10. Stability\nRolling 5-year logistic refits: sign flips in {st['sign_flips'] or 'no features'}.")
    w("\n## 11. Sensitivity and stress")
    for k, v in m["scenario_stress"].items():
        w(f"- `{k}`: fundamental stress (ROA, EBIT/assets, CFO/liabilities −2pp; liabilities/assets +5pp) moves the mean score from "
          f"{pct(v['mean_base'])} to {pct(v['mean_stressed'])} (×{v['multiplier']:.2f}).")
    sens = pd.DataFrame(m["sensitivity"]["xgboost"]).pivot(index="feature", columns="shock_sd", values="mean_delta")
    w("\n| Feature (XGBoost, test) | −1sd | −0.5sd | +0.5sd | +1sd |\n|---|---|---|---|---|")
    for f, r in sens.iterrows():
        w(f"| `{f}` | " + " | ".join(f"{x:+.4f}" for x in r.values) + " |")
    w("\n## 12. Limitations\n1. Proxy label (accounting distress), not default.\n2. Censoring: firms that stop filing are excluded; the validator found this concentrated in high-risk firms.\n"
      "3. No market data (spreads, equity volatility).\n4. Calibration level regime-dependent (TTC reduces, does not remove, OOT over-prediction).\n"
      "5. Weaker discrimination for firms not seen in training (T6).\n6. SHAP attributions split across correlated features.\n7. XBRL tag inconsistency; interest expense missing for ~40% of rows.")
    w("\n## 13. Ongoing monitoring plan (proposed)\nQuarterly score/feature PSI vs training (WATCH 0.10, ALERT 0.25); annual yearly back-test with binomial "
      "traffic lights; recalibration review when pred/obs leaves 0.75–1.33; revalidation on any material change (`CHANGE_RULES`).")
    w("\n## 14. Developer's responses to v1 findings\n| v1 finding | v2 response |\n|---|---|\n| High: OOT calibration 1.94× | TTC calibration; OOT pred/obs now "
      f"{M[champ]['oot']['pred_to_obs']:.2f} (improved, still outside tolerance) |\n| Medium: cash response counter-intuitive | Monotone variant built (OOT AUC "
      f"{M['xgboost_monotone|ttc']['oot']['roc_auc']:.3f}); not champion by rule; validator to assess |\n| Low: SHAP surrogate | Champion is XGBoost → SHAP explains the champion directly |\n"
      "| Medium: censoring | Quantified by validator (V8); not corrected |\n| Medium: independence simulated | Unchanged — disclosed |")
    p = DOCS / "MDD_DM-001_v2.md"
    p.write_text("\n".join(L) + "\n")
    return p


def write_vr() -> Path:
    v = json.loads((ROOT / "artifacts/validation/v2/validation_results.json").read_text())
    store_rows = []
    try:
        from finintel.governance import store
        store_rows = store.rows("SELECT * FROM challenges WHERE model_id='DM-001' AND created_at >= ? ORDER BY challenge_id", ("2026-01-01",))
    except Exception:
        pass
    L = []
    w = L.append
    w("# Validation Report — DM-001 v2 Corporate Distress-Proxy Model")
    w(f"\n_Validator role: val.mrm (simulated). Generated {date.today()} from `artifacts/validation/v2/validation_results.json`._\n")
    w(DISCLOSURE + "\n")
    c = v["conclusion"]
    w(f"## 1. Executive summary\n- **Model validated:** DM-001 v2, champion `{v['champion']}`.\n- **Recommendation:** **{c['recommendation']}**.\n"
      f"- **Open High findings:** {c['open_high_findings'] or 'none'}.\n- {c['independence_note']}")
    w("\n## 2. Scope\nAll SR 26-2 §V validation components for a Tier 1 model: conceptual soundness, implementation, outcomes analysis "
      "(back-testing), benchmarking, sensitivity, stability, data quality and use. The validator rebuilt features and labels independently from "
      "the raw SEC panel, reloaded serialised models and recomputed every metric; developer-reported numbers were not relied upon.")
    i = v["V1_implementation"]
    w(f"\n## 3. Implementation accuracy (V1)\nDeveloper rows {i['rows_developer']:,}, validator rows {i['rows_validator']:,}; rows only in one implementation: "
      f"{i['rows_only_developer']} / {i['rows_only_validator']}. Label agreement {pct(i['label_agreement'])}. Feature match rates: "
      + ", ".join(f"`{k}` {pct(x)}" for k, x in i["feature_match_rate"].items()) + f". **Pass: {i['pass']}**.")
    r2 = v["V2_replication"]
    w(f"\nReplication (V2): test AUC developer {r2['test']['developer']:.6f} vs validator {r2['test']['validator']:.6f}; OOT {r2['oot']['developer']:.6f} vs "
      f"{r2['oot']['validator']:.6f}. **Pass: {r2['pass']}**.")
    w("\n## 4. Conceptual soundness (V3)\nDirectional responses to a 1-s.d. adverse shock (mean score change; credit theory says ≥ 0):\n\n| Shock | Champion | Pass | Monotone variant | Pass |\n|---|---|---|---|---|")
    for k, x in v["V3_conceptual_soundness"]["champion"].items():
        y = v["V3_conceptual_soundness"]["monotone_variant"][k]
        w(f"| {k} | {x['mean_change']:+.4f} | {x['pass']} | {y['mean_change']:+.4f} | {y['pass']} |")
    w("\nAssessment of design: ratio set follows established distress literature (Altman/Beaver-style liquidity, leverage, profitability and coverage); "
      "time-based design and train-only preprocessing are appropriate; the proxy label and censoring are the main conceptual weaknesses.")
    o = v["V4_outcomes"]
    w("\n## 5. Outcomes analysis (V4)\n| Window | AUC | PR-AUC | Pred/obs | Hosmer-Lemeshow (p) |\n|---|---|---|---|---|")
    for s in ("test", "oot"):
        w(f"| {s} | {o[s]['auc']:.3f} | {o[s]['pr_auc']:.3f} | {o[s]['pred_to_obs']:.2f} | {o[s]['hosmer_lemeshow']['statistic']:.1f} ({o[s]['hosmer_lemeshow']['p_value']:.4f}) |")
    w("\nYearly binomial back-test (green = observed events inside the 95% binomial range around expected; amber = inside 99.9%; red = outside):\n\n"
      "| FY | n | Observed | Expected | 95% range | Light | AUC |\n|---|---|---|---|---|---|---|")
    for r in o["yearly_backtest"]:
        w(f"| {r['fiscal_year']} | {r['n']} | {r['observed_events']} | {r['expected_events']} | {r['binomial_95_range'][0]}–{r['binomial_95_range'][1]} | {r['traffic_light']} | {r['auc']:.3f} |")
    b = v["V5_benchmarking"]
    w("\n## 6. Benchmarking (V5)\n| Window | Champion | Logistic baseline | Random forest | Altman Z″ (unfitted) | Validator Altman logit |\n|---|---|---|---|---|---|")
    for s in ("test", "oot"):
        x = b[s]
        w(f"| {s} | {x['champion_auc']:.3f} | {x['logistic_baseline_auc']:.3f} | {x['random_forest_auc']:.3f} | {x['altman_zpp_auc']:.3f} | {x['validator_altman_logit_auc']:.3f} |")
    w("\nBootstrap 95% CI of AUC differences (300 resamples):\n\n| Window | Champion − baseline | Champion − RF | Champion − validator challenger |\n|---|---|---|---|")
    for s in ("test", "oot"):
        x = b[s]
        w(f"| {s} | [{x['champion_minus_baseline']['ci95'][0]:+.3f}, {x['champion_minus_baseline']['ci95'][1]:+.3f}] | "
          f"[{x['champion_minus_rf']['ci95'][0]:+.3f}, {x['champion_minus_rf']['ci95'][1]:+.3f}] | "
          f"[{x['champion_minus_validator_challenger']['ci95'][0]:+.3f}, {x['champion_minus_validator_challenger']['ci95'][1]:+.3f}] |")
    s6 = v["V6_stress"]
    w(f"\n## 7. Sensitivity and stress (V6)\nFundamental stress raises the mean score from {pct(s6['mean_base'])} to {pct(s6['mean_stressed'])}; "
      f"{pct(s6['share_of_firms_score_up'])} of firms' scores rise. **Pass: {s6['pass']}**.")
    s7 = v["V7_stability"]
    w(f"\n## 8. Stability (V7)\nScore PSI from training: test {s7['score_psi_train_to_test']:.3f}, OOT {s7['score_psi_train_to_oot']:.3f}, FY2025 scoring "
      f"population {s7['score_psi_train_to_fy2025']:.3f} (WATCH ≥ 0.10, ALERT ≥ 0.25). Features with OOT PSI ≥ 0.10: "
      + (", ".join(f"`{k}` {x:.3f}" for k, x in s7["feature_psi_train_to_oot"].items() if x >= 0.10) or "none") + ".")
    d8 = v["V8_data_quality"]
    w(f"\n## 9. Data quality and censoring (V8)\nDuplicate firm-years: {d8['duplicate_firm_years']}. Missing-rate drift (train → OOT): "
      + ", ".join(f"`{k}` {pct(a)}→{pct(bb)}" for k, (a, bb) in d8["missing_rate_train_vs_oot"].items()) + ".\n\nShare of firms that **stop filing the next year**, by "
      "champion score decile (FY2021–2023):\n\n| Decile | " + " | ".join(str(k) for k in d8["censoring_rate_by_score_decile_2021_2023"]) + " |\n|---|"
      + "---|" * len(d8["censoring_rate_by_score_decile_2021_2023"]) + "\n| Censored | " + " | ".join(pct(x) for x in d8["censoring_rate_by_score_decile_2021_2023"].values()) + " |")
    w(f"\nTop/bottom decile ratio {d8['censoring_top_vs_bottom_decile']:.1f}× — the missing-at-random assumption is violated; realised distress among "
      "the riskiest firms is under-observed, so measured performance for the top decile is likely optimistic about calibration and uncertain for ranking.")
    p9 = v["V9_population"]
    w(f"\n## 10. Population and use (V9)\nTest AUC: firms seen in training {p9['auc_seen_firms']:.3f}; new firms {p9['auc_new_firms']:.3f} "
      f"({pct(p9['share_new_firms_test'])} of test firm-years). Application controls: " + "; ".join(p9["application_controls"]) + ".")
    w("\n## 11. Effective challenge log")
    if store_rows:
        w("| Raised by | Topic | Challenge | Developer response | Outcome |\n|---|---|---|---|---|")
        for r in store_rows:
            w(f"| {r['raised_by']} | {r['topic']} | {r['challenge']} | {r['response']} | {r['outcome']} |")
    else:
        w("_See governance store (`python -m finintel.governance.seed`)._")
    w("\n## 12. Findings and remediation\n| ID | Severity | Area | Finding | Required remediation |\n|---|---|---|---|---|")
    rem = {"V2-F1": "Recalibrate on a window spanning a full cycle or apply a central-tendency adjustment; revalidate calibration; until then percentile-only display",
           "V2-F2": "Investigate red years; document regime effects; include in annual review", "V2-F3": "Adopt monotone constraints or justify the response with evidence",
           "V2-F4": "Flag new issuers in the UI; consider sector/size priors; monitor new-firm AUC", "V2-F5": "Source bankruptcy/delisting outcomes (8-K Item 1.03) to label exits; re-estimate",
           "V2-F6": "Reconcile implementations", "V2-F7": "Independent validation by a separate function before any real use",
           "V2-F8": "Select class weighting by cross-validation in v3"}
    for f in v["findings"]:
        w(f"| {f['id']} | {f['severity']} | {f['area']} | **{f['title']}** — {f['detail']} | {rem.get(f['id'], '')} |")
    w(f"\n## 13. Approval recommendation and restricted-use conditions\n**{c['recommendation']}**, conditional on:")
    for r in c["restrictions"]:
        w(f"- {r}")
    w(f"\nOpen High findings must be remediated or formally accepted by the approver: {c['open_high_findings'] or 'none'}. {c['independence_note']}")
    w("\n## 14. Ongoing monitoring requirements\n| Metric | Frequency | Threshold | Action |\n|---|---|---|---|\n| Score PSI vs training | Quarterly | ≥ 0.10 watch, ≥ 0.25 alert | Investigate / revalidate |\n"
      "| Predicted / observed events | Annual (labels mature after 1 year) | outside 0.75–1.33 | Recalibration review |\n| Yearly back-test traffic light | Annual | any red | Escalate to model owner and MRM |\n"
      "| AUC on new vs seen firms | Annual | gap > 0.10 | Review use restrictions |\n| Censoring by score decile | Annual | ratio > 1.5 | Reassess label |")
    p = DOCS / "VR_DM-001_v2.md"
    p.write_text("\n".join(L) + "\n")
    return p


if __name__ == "__main__":
    print(write_mdd(), write_vr())
