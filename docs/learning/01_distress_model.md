# Learning module 01 — Corporate distress-proxy model (Module B)

## 1. What was implemented
A firm-year panel of 73,785 observations (10,447 SEC filers, 2010–2025) built from the public SEC XBRL
`frames` API; 18 engineered ratios; a forward-looking proxy label; three models (logistic baseline,
random-forest benchmark, XGBoost challenger) with time-based splits, expanding-window CV tuning, Platt
calibration, SHAP explanations and sensitivity analysis; MLflow tracking; serving via `score_issuer`.

## 2. Why these technologies
- **Logistic regression**: the industry-standard, interpretable scorecard baseline; coefficients are log-odds
  effects a validator can sanity-check.
- **Random forest**: robust non-linear benchmark, insensitive to monotone transformations and outliers.
- **XGBoost**: state-of-the-art gradient boosting for tabular data; native missing-value handling (useful given
  40% missing interest expense).
- **SHAP (TreeSHAP)**: exact, additive explanations for tree models — maps directly to "what drives this issuer's score".

## 3. How it works (mathematics)
- **Label:** `D(t) = 1[equity ≤ 0 ∨ (EBIT/interest < 1 ∧ CFO < 0)]`, `y(t) = 1[D(t)=0 ∧ D(t+1)=1]`.
- **Logistic:** `P(y=1|x) = σ(β₀ + βᵀx)`, fitted by minimising class-weighted log-loss + `‖β‖²/(2C)` (L2, C=0.1).
- **Random forest:** average of 300 trees, each grown on a bootstrap sample with random feature subsets; class
  weights `w_c = n / (2 n_c)` computed per bootstrap.
- **Gradient boosting:** additive trees `F_m = F_{m-1} + η f_m`, each `f_m` fitted to the gradient of the
  log-loss; `scale_pos_weight ≈ 20.8` up-weights rare positives; regularisation via depth, `min_child_weight`, λ.
- **Platt calibration:** `p = σ(a·s + b)` with `(a, b)` fitted by max-likelihood on 2019–2020 scores — monotone,
  so ranking (AUC) is unchanged.
- **AUC** = P(score of random positive > score of random negative). **PR-AUC** = area under precision-recall;
  baseline equals the event rate (6.8% on test). **Brier** = mean (p − y)². **KS** = max(TPR − FPR).
- **SHAP:** `f(x) = φ₀ + Σ φ_j`, with `φ_j` the Shapley value of feature j (average marginal contribution over all
  feature orderings); TreeSHAP computes it exactly in polynomial time.

## 4. Alternatives
Merton/KMV distance-to-default (needs equity prices/volatility); Altman Z-score (a fixed linear rule — we retired
it as DM-000); survival/hazard models (Shumway 2001) that model time-to-event and handle censoring explicitly;
neural nets (rarely better on small tabular data); monotonic-constrained GBMs (would address the cash finding).

## 5. How it is evaluated
Time-ordered train 2010–18 / validation 2019–20 / test 2021–22 / OOT 2023–24; discrimination (AUC, PR-AUC, KS),
calibration (Brier vs climatology, calibration curve, Hosmer-Lemeshow, pred/obs ratio), threshold trade-off table,
confusion matrix at the policy threshold (top validation decile), year-by-year back-test, bootstrap CI of AUC
differences, PSI stability, directional sanity tests.

## 6. What can go wrong
Look-ahead leakage (using t+1 data in features or fitting scalers on all years); survivorship (firms that vanish);
label noise (proxy ≠ default); regime shift (calibration fitted in COVID years over-predicts in calm years — this
**happened**: OOT pred/obs = 1.94×); spurious drivers (lower cash lowering risk); misuse of scores as PDs.

## 7. What the experiment actually showed
| Model | Test AUC | Test PR-AUC | OOT AUC |
|---|---|---|---|
| Logistic | 0.783 | 0.249 | 0.808 |
| Random forest (champion) | 0.840 | 0.300 | 0.848 |
| XGBoost | 0.840 | 0.301 | 0.840 |
- Non-linear models beat the baseline significantly (bootstrap CI of AUC gain +0.04 to +0.07 on test).
- XGBoost did **not** beat RF (CI spans zero). Tuning effort did not buy performance.
- Calibration is regime-dependent; ranking is stable (score PSI train→OOT 0.038).
- Top SHAP drivers: EBIT/assets, size, retained earnings/assets, interest coverage, equity/liabilities.

## 8. Relevance to financial institutions
This is a small-scale version of wholesale PD scorecard development: ratio engineering, rare-event handling,
calibration to a central tendency, and the distinction between rank-ordering power and calibration accuracy that
drives CECL/IFRS 9 and capital use. Your Barclays wholesale PD experience maps onto every step; the new pieces
here are open data engineering, ML challengers and SHAP explainability under model-risk constraints.

## 9–10. Interview questions with model answers
1. **Why time-based splits instead of random k-fold?** Firm-years within a year share macro shocks; random folds
   let the model learn 2020 conditions from other 2020 rows and inflate performance. Time splits mimic deployment.
2. **Your AUC is 0.84 but Hosmer-Lemeshow rejects. Is the model good?** Ranking is good; calibration is not exact.
   HL has huge power at n≈5,000, so small deviations are "significant". I judge economic significance by decile
   table and pred/obs ratio; for triage use, ranking matters; for PD use it would fail.
3. **Why does the OOT period over-predict by 1.94×?** Calibration was fitted on 2019–20 (event rate 7.4%);
   2023–24 realised 3.6%. Fix: recalibrate to a through-the-cycle central tendency or refit on recent years —
   logged as a change request requiring revalidation.
4. **Why class weights and not SMOTE?** SMOTE interpolates synthetic firms in ratio space (economically
   meaningless) and distorts probabilities; weights change the loss only, and we recalibrate afterwards.
5. **How did you prevent leakage?** t/t−1 features only; t+1 label; consecutive-year check; winsor bounds and
   imputation fitted on train only; calibration on validation only; test/OOT used once.
6. **Why did you keep the RF over XGBoost?** Pre-declared rule (≥0.01 PR-AUC improvement); observed 0.001 with a
   CI spanning zero; RF better OOT. Choosing the higher test number would be test-set overfitting.
7. **Explain SHAP to a credit committee.** Each feature's contribution moves the issuer's score from the
   portfolio average; contributions add up exactly to the score; "interest coverage added +0.4 log-odds".
8. **What is PR-AUC and why report it?** With a 6.8% event rate, ROC can look good while most flags are false;
   PR-AUC directly measures precision across recall levels. Our 0.30 vs a 0.068 random baseline is a 4.4× lift.
9. **The model says lower cash lowers risk. What do you do?** Investigate (partial dependence, interaction with
   leverage, cash hoarding by stressed firms); if unjustifiable, constrain monotonicity or remove; document as a
   validation finding (we did).
10. **How would you turn this into a PD model?** Real default labels (8-K bankruptcies, agency default studies),
    survival framework for censoring, market inputs (distance-to-default), calibration to long-run default rates
    by rating grade, and full SR 26-2-style validation of the calibration.

## 11. Code to inspect
`finintel/quant/sec_data.py::build_panel, clean_panel` · `finintel/quant/features.py::build_model_frame,
distress_state, Winsorizer` · `finintel/quant/train.py::tune_xgb, evaluate, main` ·
`finintel/quant/predict.py::score_issuer, explain_row` · `artifacts/quant/metrics.json` · `docs/models/MDD_DM-001.md`.

## 12. Do-it-yourself experiment
Change the calibration window: in `train.py`, fit the `CalibratedClassifierCV` on `X["test"]`-adjacent years
(e.g. move 2021 into calibration) and rerun `make train validate`. Record how the OOT pred/obs ratio changes and
whether AUC moves (it should not — explain why).
