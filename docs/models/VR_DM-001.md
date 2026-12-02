# Independent Validation Report — DM-001 Corporate Distress-Proxy Model

_Generated from `artifacts/validation/validation_results.json` on 2026-12-02. Validator: rita.risk (simulated independent function — see finding on independence)._

## 1. Scope
Initial validation covering conceptual soundness, data, outcomes analysis (back-testing), benchmarking, stability, sensitivity and use restrictions, following the components in SR 26-2 §V. The validator rebuilt the dataset and recomputed all metrics independently (`finintel/validation/validate.py`).

## 2. Conclusion
**Approve with restrictions** — research triage only; scores are not PDs; quarterly OOT monitoring; recalibration required before 2027-03-31.

## 3. Test results

| Test | Result | Pass |
|---|---|---|
| T1 Reproducibility | developer AUC 0.840180 vs recomputed 0.840180 | True |
| T2 Discrimination (target AUC ≥ 0.75) | test AUC 0.840 / PR-AUC 0.300; OOT AUC 0.848 / PR-AUC 0.255 | True |
| T4 Calibration level (pred/obs within 0.75–1.33) | test 1.01x; OOT 1.94x | False |
| T4 Hosmer-Lemeshow | test stat 31.7 (p=0.0001); OOT stat 102.3 (p=0.0000) | informational |
| T5 Score PSI train→OOT (< 0.25) | 0.038; features > 0.25: none | True |
| T7 Directional: tl_ta_up_1sd | mean score change +0.0096 | True |
| T7 Directional: roa_down_1sd | mean score change +0.0140 | True |
| T7 Directional: ebit_ta_down_1sd | mean score change +0.0158 | True |
| T7 Directional: cash_ta_down_1sd | mean score change -0.0020 | False |
| T7 Directional: cfo_tl_down_1sd | mean score change +0.0139 | True |

### T3 Benchmarking — bootstrap 95% CI of AUC difference (300 resamples)

| Comparison | Test CI | OOT CI |
|---|---|---|
| random_forest_benchmark_minus_logistic_baseline | [+0.042, +0.074] | [+0.026, +0.056] |
| random_forest_benchmark_minus_xgboost_challenger | [-0.009, +0.010] | [-0.005, +0.020] |

### T6 Back-testing by fiscal year (champion)

| FY | n | Observed | Predicted | AUC |
|---|---|---|---|---|
| 2019 | 2378 | 0.075 | 0.068 | 0.758 |
| 2020 | 2481 | 0.073 | 0.079 | 0.815 |
| 2021 | 2594 | 0.081 | 0.068 | 0.840 |
| 2022 | 2478 | 0.055 | 0.071 | 0.843 |
| 2023 | 2466 | 0.036 | 0.071 | 0.849 |
| 2024 | 2554 | 0.036 | 0.069 | 0.847 |

### T4 Calibration deciles (OOT)

| Decile | n | Observed events | Expected events | Mean score |
|---|---|---|---|---|
| 1 | 502 | 0 | 8.3 | 0.0166 |
| 2 | 502 | 2 | 9.0 | 0.0179 |
| 3 | 502 | 3 | 9.9 | 0.0197 |
| 4 | 502 | 5 | 11.8 | 0.0235 |
| 5 | 502 | 2 | 15.4 | 0.0308 |
| 6 | 502 | 8 | 20.4 | 0.0406 |
| 7 | 502 | 12 | 27.2 | 0.0543 |
| 8 | 502 | 22 | 40.2 | 0.0802 |
| 9 | 502 | 42 | 70.6 | 0.1406 |
| 10 | 502 | 84 | 136.8 | 0.2726 |

### T5 Feature PSI (train → OOT)

| Feature | PSI |
|---|---|
| wc_ta | 0.018 |
| re_ta | 0.075 |
| ebit_ta | 0.103 |
| eq_tl | 0.010 |
| sales_ta | 0.049 |
| tl_ta | 0.009 |
| ltd_ta | 0.015 |
| cash_ta | 0.020 |
| cfo_tl | 0.086 |
| roa | 0.077 |
| current_ratio | 0.024 |
| log_icr | 0.038 |
| log_assets | 0.043 |
| rev_growth | 0.061 |
| d_tl_ta | 0.024 |
| d_roa | 0.046 |

### T8 Censoring — share of firm-years with no next-year filing

| FY | Share |
|---|---|
| 2010 | 0.059 |
| 2011 | 0.102 |
| 2012 | 0.095 |
| 2013 | 0.083 |
| 2014 | 0.105 |
| 2015 | 0.099 |
| 2016 | 0.089 |
| 2017 | 0.084 |
| 2018 | 0.088 |
| 2019 | 0.077 |
| 2020 | 0.072 |
| 2021 | 0.159 |
| 2022 | 0.161 |
| 2023 | 0.102 |
| 2024 | 0.094 |

## 4. Conceptual soundness assessment
- Ratio set follows established distress literature (Altman 1968 components with book equity; leverage, coverage, liquidity, cash-flow debt service). Appropriate for a ranking objective.
- Time-based design, train-only preprocessing and single-use test sets are adequate leakage controls.
- Weaknesses: proxy label, censoring, no market information, regime-dependent calibration (see findings).

## 5. Findings

| ID | Severity | Title | Owner | Due | Status |
|---|---|---|---|---|---|
| F-1 | High | Calibration level drift out of time | dev.quant | 2027-01-31 | open |
| F-2 | Medium | Calibration shape rejected by Hosmer-Lemeshow on test | dev.quant | 2027-03-02 | open |
| F-3 | Medium | Counter-intuitive directional response | dev.quant | 2027-03-02 | open |
| F-4 | Medium | Proxy label and survivorship (censoring) bias | dev.quant | 2027-04-01 | open |
| F-5 | Low | Explanation surrogate mismatch | dev.genai | 2027-04-01 | open |
| F-6 | Medium | Validator independence is simulated | head.credit.research | 2027-05-31 | open |

**F-1 Calibration level drift out of time.** Mean predicted score is 1.94x the observed proxy-event rate on 2023-2024 (0.070 vs 0.036). Calibration was fitted on 2019-2020, a high-stress window. Scores must not be read as probabilities; ranking remains valid (OOT AUC above target).
**F-2 Calibration shape rejected by Hosmer-Lemeshow on test.** HL statistic 31.7 (p=0.0001) on 2021-2022 despite a mean ratio near 1. With n>5,000 the test has high power; deciles should be reviewed for economic significance.
**F-3 Counter-intuitive directional response.** Shocks ['cash_ta_down_1sd'] lowered the average score. Lower cash/assets reducing risk is counter-intuitive and may reflect distressed firms hoarding cash or interaction effects; developer to analyse partial dependence and justify or constrain.
**F-4 Proxy label and survivorship (censoring) bias.** The target is an accounting distress proxy, not default. Firm-years whose issuer stops filing (which includes real bankruptcies) are excluded; censoring averages ~10% per year (T8). Model likely understates risk for the most severe cases.
**F-5 Explanation surrogate mismatch.** Issuer-level SHAP explanations are computed on the XGBoost challenger (DM-002), not the RF champion. Rankings of drivers are similar but not identical; disclose in the UI and consider TreeSHAP on the RF.
**F-6 Validator independence is simulated.** In this demonstration project the developer and validator are the same individual using separate code paths. A real deployment requires organisationally independent validation (SR 26-2 §III effective challenge).

## 6. Effective challenge log

| Raised by | Topic | Challenge | Response | Outcome |
|---|---|---|---|---|
| rita.risk | Label definition | Why should an accounting proxy (negative equity or EBIT/interest < 1 with negative CFO) be accepted as a distress target? | Public default labels are not available in XBRL; the proxy captures solvency and debt-service failure. Use is restricted to triage and the UI states the score is not a PD. | Accepted with use restriction |
| rita.risk | Champion selection | The XGBoost challenger had a higher test PR-AUC; why is the RF the champion? | Pre-declared rule: challenger must beat benchmark by >= 0.01 PR-AUC. Difference was 0.001; bootstrap CI of the AUC difference [-0.009055462412059895, 0.01018396538539802] spans zero and RF OOT AUC is higher. | Accepted |
| pat.pm | Business use | Can the scores be used to cap position sizes? | No. Calibration drift (finding) and proxy label make scores unsuitable for sizing. | Use restriction confirmed |
| rita.risk | Calibration method | Isotonic calibration achieved a similar Brier score; why Platt scaling? | Isotonic produced tied scores (step function), degrading issuer ranking for triage; Platt is strictly monotone and preserves ranking. | Accepted |

## 7. Ongoing monitoring plan
- Quarterly: score PSI and feature PSI vs training (alert > 0.25), mean predicted vs realised rate once labels mature (alert outside 0.75–1.33x).
- Annually: full back-test, benchmark refresh, recalibration review.
- Triggers for revalidation: new features/data, methodology change, recalibration (see change log).
