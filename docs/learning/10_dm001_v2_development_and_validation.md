# Learning module 10 — DM-001 v2: full model development and (simulated) independent validation

Documents: [MDD v2](../models/MDD_DM-001_v2.md) · [Validation report v2](../models/VR_DM-001_v2.md) ·
[SR 26-2 mapping](../SR_26_2_MAPPING.md) · [Applicability boundary](../SR_26_2_APPLICABILITY.md) ·
[55-question interview guide](../INTERVIEW_QUANT_MRM.md).

## 1. What was implemented
A complete development cycle (EDA, missing values, correlation/VIF, imbalance, six leakage tests, tuning, two calibration
regimes, six candidate models, SHAP, stress, stability) and a separate validation exercise (independent re-implementation,
replication, directional tests, binomial back-test, validator challenger, censoring analysis), wired into governance
(change request → revalidation → findings → approval with restrictions → registry promotion) and into the application
(issuer scores, SHAP drivers, research alerts, limit L6).

## 2. Why
v1 left a High calibration finding and two Medium findings open. A credible MRM story shows how a second cycle *responds*
to findings — and where it does not fully succeed.

## 3. Key mathematics
- TTC shift: find δ with `mean_i σ(a·logit(s_i) + b + δ) = p̄_2010–2020` (bisection).
- Brier = reliability − resolution + uncertainty; ECE = Σ (n_b/N)|p̄_b − ȳ_b|.
- VIF_j = 1/(1 − R²_j); Spearman for monotone (non-linear) relationships.
- Binomial back-test: k ~ Bin(n, p̄) under independence; with asset correlation ρ the Vasicek default-rate distribution
  `Φ((Φ⁻¹(p) − √ρ·Z)/√(1−ρ))` is much wider.
- Bootstrap paired AUC difference for benchmarking.

## 4. Alternatives
Hazard models with competing risks (fixes censoring), market-implied PDs (Merton/KMV), Bayesian calibration with
central-tendency priors, monotone GBMs as champion, explainable boosting machines.

## 5. Evaluation (what was measured)
| | Logistic baseline | XGBoost champion | Monotone XGBoost | RF | Altman Z″ |
|---|---|---|---|---|---|
| Test AUC | 0.782 | 0.840 | 0.837 | 0.840 | 0.609 |
| Test PR-AUC | 0.247 | 0.301 | 0.304 | 0.300 | 0.134 |
| OOT AUC | 0.806 | 0.840 | 0.855 | 0.848 | 0.704 |
| OOT pred/obs (TTC) | 1.42 | 1.46 | 1.48 | 1.56 | — |

## 6. What can go wrong (and did)
- A single permutation test "failed" (AUC 0.379) — the test design was wrong, not the model.
- Pickled models referenced `__main__.Calibrated` and could not be loaded by the validator (fixed by moving the class).
- Back-test reds under an independence assumption that credit events violate.
- Censoring concentrated among the riskiest firms (7.6× top vs bottom decile).

## 7. What the exercise demonstrated
XGBoost adds significant discrimination over logistic regression out of time (CI +0.013 to +0.055) and large value over
Altman (≈ +0.11–0.13 AUC); it is not distinguishable from the random forest. TTC calibration improved but did not fix the
level. The monotone variant is the strongest candidate for v3 (fixes the cash anomaly *and* has the best OOT AUC). The
recommendation is approve-with-restrictions for ranking only, with the independence limitation disclosed.

## 8. Relevance
This mirrors bank wholesale PD model cycles: development document, validator replication, challenger, outcomes analysis,
findings tracking, and restricted approval — applied to an ML model within SR 26-2's scope.

## 9–10. Interview questions
See `docs/INTERVIEW_QUANT_MRM.md` (55 questions, sections A–F). Practise especially 2, 4, 8, 14, 16, 29, 32, 38, 51, 55.

## 11. Code to inspect
`finintel/quant/analysis.py` · `finintel/quant/develop.py` · `finintel/quant/calibration.py` ·
`finintel/validation/validate_v2.py` · `finintel/governance/seed.py::v2_lifecycle` · `finintel/governance/docs_v2.py` ·
`tests/test_quant.py`.

## 12. DIY experiment
Make the monotone variant the challenger in `develop.py` (key `xgboost_monotone|ttc` in the champion rule), rerun
`python -m finintel.quant.develop && python -m finintel.validation.validate_v2`, and decide — before looking — what result
would make you recommend it as v3 champion.
