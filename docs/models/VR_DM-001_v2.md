# Validation Report — DM-001 v2 Corporate Distress-Proxy Model

_Validator role: val.mrm (simulated). Generated 2026-12-02 from `artifacts/validation/v2/validation_results.json`._

**Independence disclosure.** The developer role (`dev.quant`) and the validator role (`val.mrm`) are SIMULATED. Both were performed by the same author (an AI assistant) within one project, using separate code paths (`finintel/quant/develop.py` vs `finintel/validation/validate_v2.py`). This is **not** genuine independent institutional validation; SR 26-2 describes effective challenge by staff with "sufficient independence" and "organizational standing and influence to effect any change". Treat this as a demonstration of method only.

## 1. Executive summary
- **Model validated:** DM-001 v2, champion `xgboost_challenger|ttc`.
- **Recommendation:** **Approve with restrictions**.
- **Open High findings:** none.
- Simulated validation; must be repeated by an organisationally independent function before real use.

## 2. Scope
All SR 26-2 §V validation components for a Tier 1 model: conceptual soundness, implementation, outcomes analysis (back-testing), benchmarking, sensitivity, stability, data quality and use. The validator rebuilt features and labels independently from the raw SEC panel, reloaded serialised models and recomputed every metric; developer-reported numbers were not relied upon.

## 3. Implementation accuracy (V1)
Developer rows 37,921, validator rows 37,921; rows only in one implementation: 0 / 0. Label agreement 100.00%. Feature match rates: `tl_ta` 100.00%, `roa` 100.00%, `ebit_ta` 100.00%, `cash_ta` 100.00%, `wc_ta` 100.00%. **Pass: True**.

Replication (V2): test AUC developer 0.839623 vs validator 0.839623; OOT 0.840158 vs 0.840158. **Pass: True**.

## 4. Conceptual soundness (V3)
Directional responses to a 1-s.d. adverse shock (mean score change; credit theory says ≥ 0):

| Shock | Champion | Pass | Monotone variant | Pass |
|---|---|---|---|---|
| tl_ta_up_1sd | +0.0032 | True | +0.0044 | True |
| roa_down_1sd | +0.0037 | True | +0.0090 | True |
| ebit_ta_down_1sd | +0.0161 | True | +0.0123 | True |
| cash_ta_down_1sd | -0.0097 | False | +0.0138 | True |
| cfo_tl_down_1sd | +0.0096 | True | +0.0209 | True |
| log_icr_down_1sd | +0.0024 | True | +0.0041 | True |
| current_ratio_down_1sd | +0.0017 | True | +0.0037 | True |

Assessment of design: ratio set follows established distress literature (Altman/Beaver-style liquidity, leverage, profitability and coverage); time-based design and train-only preprocessing are appropriate; the proxy label and censoring are the main conceptual weaknesses.

## 5. Outcomes analysis (V4)
| Window | AUC | PR-AUC | Pred/obs | Hosmer-Lemeshow (p) |
|---|---|---|---|---|
| test | 0.840 | 0.301 | 0.75 | 59.2 (0.0000) |
| oot | 0.840 | 0.231 | 1.46 | 36.4 (0.0000) |

Yearly binomial back-test (green = observed events inside the 95% binomial range around expected; amber = inside 99.9%; red = outside):

| FY | n | Observed | Expected | 95% range | Light | AUC |
|---|---|---|---|---|---|---|
| 2019 | 2378 | 179 | 125.5 | 105–147 | red | 0.765 |
| 2020 | 2481 | 180 | 155.5 | 132–180 | green | 0.818 |
| 2021 | 2594 | 210 | 132.5 | 111–155 | red | 0.844 |
| 2022 | 2478 | 137 | 129.2 | 108–151 | green | 0.836 |
| 2023 | 2466 | 88 | 132.4 | 111–155 | red | 0.843 |
| 2024 | 2554 | 92 | 130.1 | 109–152 | red | 0.838 |

## 6. Benchmarking (V5)
| Window | Champion | Logistic baseline | Random forest | Altman Z″ (unfitted) | Validator Altman logit |
|---|---|---|---|---|---|
| test | 0.840 | 0.782 | 0.840 | 0.609 | 0.690 |
| oot | 0.840 | 0.806 | 0.848 | 0.704 | 0.726 |

Bootstrap 95% CI of AUC differences (300 resamples):

| Window | Champion − baseline | Champion − RF | Champion − validator challenger |
|---|---|---|---|
| test | [+0.040, +0.076] | [-0.010, +0.010] | [+0.125, +0.176] |
| oot | [+0.013, +0.055] | [-0.020, +0.005] | [+0.082, +0.138] |

## 7. Sensitivity and stress (V6)
Fundamental stress raises the mean score from 5.16% to 5.92%; 73.54% of firms' scores rise. **Pass: True**.

## 8. Stability (V7)
Score PSI from training: test 0.028, OOT 0.018, FY2025 scoring population 0.046 (WATCH ≥ 0.10, ALERT ≥ 0.25). Features with OOT PSI ≥ 0.10: `ebit_ta` 0.103.

## 9. Data quality and censoring (V8)
Duplicate firm-years: 0. Missing-rate drift (train → OOT): `log_icr` 34.68%→58.41%, `ltd_ta` 39.30%→40.52%, `sales_ta` 14.81%→11.00%, `cfo_tl` 17.76%→1.99%.

Share of firms that **stop filing the next year**, by champion score decile (FY2021–2023):

| Decile | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 |
|---|---|---|---|---|---|---|---|---|---|---|
| Censored | 2.08% | 2.57% | 4.29% | 4.41% | 5.39% | 7.84% | 7.35% | 11.15% | 15.44% | 15.81% |

Top/bottom decile ratio 7.6× — the missing-at-random assumption is violated; realised distress among the riskiest firms is under-observed, so measured performance for the top decile is likely optimistic about calibration and uncertain for ranking.

## 10. Population and use (V9)
Test AUC: firms seen in training 0.856; new firms 0.751 (27.29% of test firm-years). Application controls: score_issuer() returns 'already_in_distress_state' instead of a score for out-of-population issuers; every score carries a 'not a probability of default' caveat.

## 11. Effective challenge log
| Raised by | Topic | Challenge | Developer response | Outcome |
|---|---|---|---|---|
| rita.risk | Label definition | Why should an accounting proxy (negative equity or EBIT/interest < 1 with negative CFO) be accepted as a distress target? | Public default labels are not available in XBRL; the proxy captures solvency and debt-service failure. Use is restricted to triage and the UI states the score is not a PD. | Accepted with use restriction |
| rita.risk | Champion selection | The XGBoost challenger had a higher test PR-AUC; why is the RF the champion? | Pre-declared rule: challenger must beat benchmark by >= 0.01 PR-AUC. Difference was 0.001; bootstrap CI of the AUC difference [-0.009055462412059895, 0.01018396538539802] spans zero and RF OOT AUC is higher. | Accepted |
| pat.pm | Business use | Can the scores be used to cap position sizes? | No. Calibration drift (finding) and proxy label make scores unsuitable for sizing. | Use restriction confirmed |
| rita.risk | Calibration method | Isotonic calibration achieved a similar Brier score; why Platt scaling? | Isotonic produced tied scores (step function), degrading issuer ranking for triage; Platt is strictly monotone and preserves ranking. | Accepted |
| val.mrm | v2 champion selection | Unweighted XGBoost beat the weighted challenger on validation and test. Why not use it? | Validation-period gain (PR-AUC +0.009) is below the pre-declared 0.01 materiality margin; switching on test evidence would be test-set selection. Deferred to v3. | Accepted; tracked as V2-F8 |
| val.mrm | Calibration approach | TTC calibration still over-predicts out of time (pred/obs 1.46). Is the remediation adequate? | TTC anchors to the 2010-2020 long-run rate; 2023-24 was an unusually benign period. Scores are displayed as percentiles only. | Partially accepted; V2-F1 remains open with percentile-only display as a compensating control |
| val.mrm | Benchmark value | Does the champion add value over a simple Altman logit? OOT AUC 0.840 vs 0.726. | Yes: bootstrap CI of the AUC difference excludes zero (see VR section 6). | Accepted |
| pat.pm | Use for new issuers | Can the score be used for new issues from companies we have never covered? | Discrimination is weaker for firms not in training (AUC 0.751); the UI flags this and analyst review is mandatory. | Accepted with restriction |

## 12. Findings and remediation
| ID | Severity | Area | Finding | Required remediation |
|---|---|---|---|---|
| V2-F1 | Medium | Outcomes analysis / calibration | **Calibration level outside tolerance out of time** — OOT predicted/observed = 1.46 (tolerance 0.75-1.33). TTC calibration reduced but did not remove the v1 drift. | Recalibrate on a window spanning a full cycle or apply a central-tendency adjustment; revalidate calibration; until then percentile-only display |
| V2-F2 | Medium | Back-testing | **Red back-test years** — Observed events outside the 99.9% binomial range in fiscal years [2019, 2021, 2023, 2024]. | Investigate red years; document regime effects; include in annual review |
| V2-F3 | Medium | Conceptual soundness | **Counter-intuitive directional responses in champion** — ['cash_ta_down_1sd'] move scores against credit theory. Monotone-constrained variant passes all checks. | Adopt monotone constraints or justify the response with evidence |
| V2-F4 | Medium | Use / population | **Weaker discrimination for firms not seen in training** — Test AUC 0.751 for new firms vs 0.856 for firms seen in training (27% of test firm-years are new). | Flag new issuers in the UI; consider sector/size priors; monitor new-firm AUC |
| V2-F5 | Medium | Data / label | **Censoring concentrated in high-risk firms** — Firms in the top score decile stop filing 7.6x as often as the bottom decile; excluding them likely understates realised distress for the riskiest names. | Source bankruptcy/delisting outcomes (8-K Item 1.03) to label exits; re-estimate |
| V2-F7 | Medium | Governance | **Validation independence is simulated** — Developer and validator code were produced by the same author. Organisationally independent validation is required before any real use. | Independent validation by a separate function before any real use |
| V2-F8 | Low | Development process | **Class-weighting choice not optimised** — Unweighted XGBoost scored higher on validation years (PR-AUC 0.258 vs 0.249) - below the 0.01 materiality margin, but should be revisited in the next version via cross-validation. | Select class weighting by cross-validation in v3 |

## 13. Approval recommendation and restricted-use conditions
**Approve with restrictions**, conditional on:
- Research triage and ranking only; scores are not probabilities of default and must not be used for sizing, pricing, capital, provisioning or automated decisions
- Non-financial corporates with a classified balance sheet only; issuers already in the distress-proxy state are routed to analyst review
- Display scores as percentiles with the 'not a PD' caveat; no absolute-probability thresholds in policy
- Quarterly monitoring of score PSI and annual back-test; recalibration review before 2027-06-30

Open High findings must be remediated or formally accepted by the approver: none. Simulated validation; must be repeated by an organisationally independent function before real use.

## 14. Ongoing monitoring requirements
| Metric | Frequency | Threshold | Action |
|---|---|---|---|
| Score PSI vs training | Quarterly | ≥ 0.10 watch, ≥ 0.25 alert | Investigate / revalidate |
| Predicted / observed events | Annual (labels mature after 1 year) | outside 0.75–1.33 | Recalibration review |
| Yearly back-test traffic light | Annual | any red | Escalate to model owner and MRM |
| AUC on new vs seen firms | Annual | gap > 0.10 | Review use restrictions |
| Censoring by score decile | Annual | ratio > 1.5 | Reassess label |
