# Model Development Document — DM-001 v2 Corporate Distress-Proxy Model

_Developer role: dev.quant (simulated). Generated 2026-12-01 from `artifacts/quant/v2/*.json`; do not edit by hand._

**Independence disclosure.** The developer role (`dev.quant`) and the validator role (`val.mrm`) are SIMULATED. Both were performed by the same author (an AI assistant) within one project, using separate code paths (`finintel/quant/develop.py` vs `finintel/validation/validate_v2.py`). This is **not** genuine independent institutional validation; SR 26-2 describes effective challenge by staff with "sufficient independence" and "organizational standing and influence to effect any change". Treat this as a demonstration of method only.

## 0. Document control
| Item | Value |
|---|---|
| Model ID / version | DM-001 / 2.0.0 (supersedes 1.0.0 random-forest champion) |
| Champion | `xgboost_challenger|ttc` (pre-declared rule, §7) |
| Dataset SHA-256 | `4e71529592d70dd031f63f374bcde462664e7d6d740eafa98ac6836a17ce77de` |
| Reproduce | `python -m finintel.quant.analysis && python -m finintel.quant.develop` (seed 42) |

## 1. Purpose, intended use and prohibited use
- **Purpose:** rank U.S. non-financial corporate issuers by the relative risk of entering a financial-distress *proxy* state within one fiscal year, so credit analysts can prioritise research on holdings and candidates.
- **Intended users / use:** credit research analysts and portfolio managers of the (fictional) Harborview Credit Fund, for triage, research alerts and the portfolio limit L6 (exposure to distress-flagged issuers).
- **Prohibited uses:** probability of default, position sizing, pricing, regulatory or economic capital, IFRS 9/CECL provisioning, automated trading or credit decisions; financial institutions; issuers already in the distress-proxy state.

## 2. Materiality and model risk (developer's proposal)
Exposure 3/5 (influences research prioritisation and one limit for a fund, not capital), purpose 3/5 (risk-management input), inherent risk 4/5 (non-linear ML, proxy label, regime-dependent calibration) → materiality Medium, risk score 12 → **Tier 1** under the firm's tiering policy (`assess_materiality`). The policy formula is a firm choice; SR 26-2 asks that rigor be commensurate with materiality but prescribes no formula.

## 3. Data
### 3.1 Provenance — real vs derived vs synthetic
| Item | Type | Source | Note |
|---|---|---|---|
| Balance sheet, income statement and cash-flow values (16 us-gaap concepts, FY2010-2025) | **REAL** | SEC EDGAR XBRL frames API (public filings) | as reported; tag choice coalesced across alternatives |
| 18 model features (ratios, changes, missing indicators) | **DERIVED from real data** | finintel/quant/features.py::compute_ratios | deterministic transformations |
| Target: transition into the distress-proxy state at t+1 | **DERIVED PROXY LABEL (not observed default)** | finintel/quant/features.py::distress_state | equity <= 0, or EBIT/interest < 1 with negative CFO |
| Portfolio positions, prices, internal ratings, spreads, limits | **SYNTHETIC** | scripts/build_portfolio.py | issuers are real companies; holdings are hypothetical |
| Research reports, IC memos, watch-list status | **SYNTHETIC text using REAL figures** | scripts/build_*corpus.py | opinions fictional |

### 3.2 Sample (EDA)
37,921 firm-years, 5,791 firms, fiscal 2010–2024; event rate 5.12%.

| Fiscal year | n | Events | Event rate |
|---|---|---|---|
| 2010 | 2,426 | 112 | 4.62% |
| 2011 | 2,706 | 99 | 3.66% |
| 2012 | 2,651 | 89 | 3.36% |
| 2013 | 2,702 | 97 | 3.59% |
| 2014 | 2,701 | 166 | 6.15% |
| 2015 | 2,554 | 137 | 5.36% |
| 2016 | 2,433 | 118 | 4.85% |
| 2017 | 2,414 | 120 | 4.97% |
| 2018 | 2,383 | 118 | 4.95% |
| 2019 | 2,378 | 179 | 7.53% |
| 2020 | 2,481 | 180 | 7.26% |
| 2021 | 2,594 | 210 | 8.10% |
| 2022 | 2,478 | 137 | 5.53% |
| 2023 | 2,466 | 88 | 3.57% |
| 2024 | 2,554 | 92 | 3.60% |

| Size quintile (log assets) | n | Event rate |
|---|---|---|
| Q1 | 7,585 | 9.33% |
| Q2 | 7,584 | 6.54% |
| Q3 | 7,584 | 4.63% |
| Q4 | 7,584 | 2.97% |
| Q5 | 7,584 | 2.14% |

| Feature | Median (non-event) | Median (event) | Univariate AUC |
|---|---|---|---|
| `wc_ta` | 0.1775 | 0.1964 | 0.515 |
| `re_ta` | 0.1151 | -0.2672 | 0.722 |
| `ebit_ta` | 0.0579 | -0.0272 | 0.725 |
| `eq_tl` | 0.9077 | 0.6529 | 0.583 |
| `sales_ta` | 0.6725 | 0.5687 | 0.553 |
| `tl_ta` | 0.5195 | 0.5902 | 0.573 |
| `ltd_ta` | 0.2471 | 0.2531 | 0.520 |
| `cash_ta` | 0.0847 | 0.1168 | 0.567 |
| `cfo_tl` | 0.1477 | 0.0534 | 0.679 |
| `roa` | 0.0353 | -0.0417 | 0.716 |
| `current_ratio` | 1.9236 | 1.8751 | 0.500 |
| `log_icr` | 1.8097 | -0.0891 | 0.732 |
| `log_assets` | 21.0177 | 19.9058 | 0.654 |
| `rev_growth` | 0.0679 | 0.0397 | 0.532 |
| `d_tl_ta` | 0.0001 | 0.0261 | 0.603 |
| `d_roa` | -0.0000 | -0.0096 | 0.536 |

### 3.3 Missing values
| Field | Missing rate | Event rate if missing | Event rate if observed | Informative |
|---|---|---|---|---|
| `revenue` | 13.50% | 5.78% | 5.02% | False |
| `operating_income` | 7.13% | 3.03% | 5.28% | True |
| `interest_expense` | 34.45% | 3.72% | 5.86% | True |
| `cfo` | 11.58% | 5.44% | 5.08% | False |
| `cash` | 3.44% | 6.13% | 5.09% | True |
| `long_term_debt` | 39.34% | 5.21% | 5.06% | False |
| `retained_earnings` | 4.52% | 3.56% | 5.20% | True |
| `equity` | 2.08% | 2.28% | 5.18% | True |
| `wc_ta` | 0.00% | n/a | 5.12% | False |
| `re_ta` | 4.52% | 3.56% | 5.20% | True |
| `ebit_ta` | 7.13% | 3.03% | 5.28% | True |
| `eq_tl` | 2.09% | 2.40% | 5.18% | True |
| `sales_ta` | 13.50% | 5.78% | 5.02% | False |
| `tl_ta` | 0.00% | n/a | 5.12% | False |
| `ltd_ta` | 39.34% | 5.21% | 5.06% | False |
| `cash_ta` | 3.44% | 6.13% | 5.09% | True |
| `cfo_tl` | 11.59% | 5.46% | 5.08% | False |
| `roa` | 2.83% | 5.58% | 5.11% | False |
| `current_ratio` | 0.00% | 0.00% | 5.12% | True |
| `log_icr` | 40.21% | 3.97% | 5.90% | True |
| `log_assets` | 0.00% | n/a | 5.12% | False |
| `rev_growth` | 26.37% | 6.39% | 4.67% | True |
| `d_tl_ta` | 13.06% | 7.25% | 4.80% | True |
| `d_roa` | 15.92% | 6.79% | 4.81% | True |

Treatment: Tree models use native missing handling; logistic regression uses train-median imputation plus explicit missing indicators for the two most frequently missing inputs (interest expense, long-term debt).

### 3.4 Correlation and multicollinearity (training years, winsorised, Spearman)
| Pair | ρ |
|---|---|
| `eq_tl` – `tl_ta` | -0.98 |
| `ebit_ta` – `roa` | +0.89 |
| `wc_ta` – `current_ratio` | +0.88 |
| `roa` – `log_icr` | +0.77 |
| `ebit_ta` – `log_icr` | +0.76 |
| `eq_tl` – `ltd_ta` | -0.64 |
| `tl_ta` – `ltd_ta` | +0.64 |
| `wc_ta` – `cash_ta` | +0.64 |
| `eq_tl` – `current_ratio` | +0.62 |
| `tl_ta` – `current_ratio` | -0.61 |

| Feature | VIF |
|---|---|
| `ebit_ta` | 5.59 |
| `roa` | 5.26 |
| `current_ratio` | 3.89 |
| `eq_tl` | 3.59 |
| `tl_ta` | 3.34 |
| `wc_ta` | 3.33 |
| `cash_ta` | 1.83 |
| `re_ta` | 1.76 |
| `cfo_tl` | 1.60 |
| `log_assets` | 1.56 |
| `log_icr` | 1.44 |
| `ltd_ta` | 1.43 |
| `d_roa` | 1.30 |
| `sales_ta` | 1.27 |
| `d_tl_ta` | 1.11 |
| `rev_growth` | 1.05 |

VIF > 5: ['ebit_ta', 'roa']; VIF > 10: none. `eq_tl` and `tl_ta` are almost deterministic transforms of each other (eq_tl = 1/tl_ta − 1); the linear VIF understates this non-linear redundancy. **Decision:** drop `eq_tl` from the logistic baseline (coefficient interpretability); keep all features in tree models, which are insensitive to collinearity for prediction (but SHAP attributions are shared between correlated features — a limitation).

### 3.5 Class imbalance
| Split | n | Events | Event rate | Imbalance ratio |
|---|---|---|---|---|
| train | 22,970 | 1056 | 4.60% | 20.8:1 |
| validation | 4,859 | 359 | 7.39% | 12.5:1 |
| test | 5,072 | 347 | 6.84% | 13.6:1 |
| oot | 5,020 | 180 | 3.59% | 26.9:1 |

Events per variable (training) = 58.7. Treatment: class weights (no resampling), then recalibration; weighted vs unweighted variants compared in §8.

### 3.6 Data-leakage tests
| Test | Result | Pass |
|---|---|---|
| T1 Label-permutation distribution (20 runs) | mean AUC 0.467 (range 0.347–0.652); real model 0.783 > all | True |
| T2 Positive control: inject a t+1 feature | AUC 0.836 vs 0.783 (harness detects leakage) | True |
| T3 Temporal ordering of splits | train < validation < test < OOT | True |
| T4 Label horizon | label of FY2018 rows uses FY2019 data, which is the first validation year: allowed because the validation split is not used for training, only for calibration/tuning | True |
| T5 Max univariate AUC < 0.95 | `log_icr` 0.732 | True |
| T6 Entity overlap (firms seen in training vs new) | AUC 0.804 seen (1984 firms) vs 0.698 new (864 firms) | informative |

Lesson recorded: a *single* permuted-label run scored 0.379, not 0.5 — a random linear combination of predictive features can land far from 0.5. The test must use the permutation distribution.

## 4. Target definition and assumptions
`D(t) = 1` if book equity ≤ 0, or (EBIT / interest expense < 1 **and** operating cash flow < 0); `y(t) = 1[D(t)=0 ∧ D(t+1)=1]`. Population: non-financial firms with a classified balance sheet, not distressed at t, filing again at t+1.

**Key assumptions**
- Accounting distress is a reasonable *proxy* for credit deterioration (not default).
- XBRL tags coalesced across alternatives measure the same economic quantity.
- Fiscal years map to calendar frames without material timing error.
- Relationships learned on 2010–2018 persist (tested out of time).
- Firms that stop filing are missing at random with respect to distress (**tested by the validator and found violated**, VR V8).

## 5. Features
| Feature | Definition | In logistic baseline |
|---|---|---|
| `wc_ta` | Working capital / total assets | yes |
| `re_ta` | Retained earnings / total assets | yes |
| `ebit_ta` | Operating income (EBIT) / total assets | yes |
| `eq_tl` | Book equity / total liabilities | no (collinear) |
| `sales_ta` | Revenue / total assets (asset turnover) | yes |
| `tl_ta` | Total liabilities / total assets | yes |
| `ltd_ta` | Long-term debt / total assets | yes |
| `cash_ta` | Cash / total assets | yes |
| `cfo_tl` | Operating cash flow / total liabilities | yes |
| `roa` | Net income / total assets | yes |
| `current_ratio` | Current assets / current liabilities | yes |
| `log_icr` | Signed log interest coverage (EBIT / interest expense) | yes |
| `log_assets` | Log total assets (size) | yes |
| `rev_growth` | Revenue growth, year over year | yes |
| `d_tl_ta` | Change in liabilities/assets, year over year | yes |
| `d_roa` | Change in ROA, year over year | yes |
| `miss_interest` | Interest expense not reported (indicator) | yes |
| `miss_ltd` | Long-term debt not reported (indicator) | yes |

## 6. Methodology
- **Splits (time-based):** train 2010–2018 (n=22,970, 4.60%); validation 2019–2020 (n=4,859, 7.39%); test 2021–2022 (n=5,072, 6.84%); oot 2023–2024 (n=5,020, 3.59%)
- **Logistic baseline:** L2-regularised, class-balanced, median imputation, standardisation; C tuned by expanding-window yearly CV on PR-AUC → C = 0.01.
- **XGBoost challenger:** `scale_pos_weight` = 20.8; grid of 12 settings by the same CV → {'max_depth': 6, 'learning_rate': 0.03, 'n_estimators': 400, 'min_child_weight': 5}. Variants: unweighted; monotone-constrained (credit-theory signs).
- **Calibration:** Platt scaling fitted on validation years (point-in-time, PIT) and a **through-the-cycle (TTC)** version whose intercept is shifted so the mean prediction on 2010–2020 equals the long-run event rate 5.08%. TTC chosen on conceptual grounds before OOT results (v1 High finding: 1.94× OOT over-prediction).
- **Benchmarks:** v1 random forest; unfitted Altman Z″ (1995, book) = 6.56·X1 + 3.26·X2 + 6.72·X3 + 1.05·X4.

## 7. Champion selection (rule declared before results)
`XGBoost champion iff test PR-AUC >= logistic + 0.01 AND OOT AUC >= logistic OOT - 0.01`. Observed: XGBoost test PR-AUC 0.301 vs logistic 0.247; OOT AUC 0.840 vs 0.806 → **xgboost_challenger|ttc**.

## 8. Performance (all candidates)
| Model | Test AUC [95% CI] | Test PR-AUC | Test KS | Test Brier | ECE | OOT AUC | OOT PR-AUC | OOT pred/obs |
|---|---|---|---|---|---|---|---|---|
| `logistic_baseline|pit` | 0.782 [0.761, 0.808] | 0.247 | 0.426 | 0.0577 | 0.0067 | 0.806 | 0.145 | 1.90 |
| `logistic_baseline|ttc` | 0.782 [0.761, 0.808] | 0.247 | 0.426 | 0.0585 | 0.0192 | 0.806 | 0.145 | 1.42 |
| `logistic_unweighted|pit` | 0.778 [0.756, 0.805] | 0.248 | 0.426 | 0.0577 | 0.0076 | 0.806 | 0.148 | 1.89 |
| `logistic_unweighted|ttc` | 0.778 [0.756, 0.805] | 0.248 | 0.426 | 0.0584 | 0.0174 | 0.806 | 0.148 | 1.43 |
| `xgboost_challenger|pit` | 0.840 [0.820, 0.862] | 0.301 | 0.547 | 0.0552 | 0.0144 | 0.840 | 0.231 | 1.86 |
| `xgboost_challenger|ttc` | 0.840 [0.820, 0.862] | 0.301 | 0.547 | 0.0562 | 0.0202 | 0.840 | 0.231 | 1.46 |
| `xgboost_unweighted|pit` | 0.856 [0.837, 0.878] | 0.328 | 0.582 | 0.0538 | 0.0168 | 0.857 | 0.225 | 1.91 |
| `xgboost_unweighted|ttc` | 0.856 [0.837, 0.878] | 0.328 | 0.582 | 0.0546 | 0.0207 | 0.857 | 0.225 | 1.57 |
| `xgboost_monotone|pit` | 0.837 [0.817, 0.858] | 0.304 | 0.533 | 0.0554 | 0.0146 | 0.855 | 0.262 | 1.83 |
| `xgboost_monotone|ttc` | 0.837 [0.817, 0.858] | 0.304 | 0.533 | 0.0563 | 0.0203 | 0.855 | 0.262 | 1.48 |
| `random_forest_benchmark|pit` | 0.840 [0.822, 0.861] | 0.300 | 0.553 | 0.0552 | 0.0147 | 0.848 | 0.255 | 1.95 |
| `random_forest_benchmark|ttc` | 0.840 [0.822, 0.861] | 0.300 | 0.553 | 0.0560 | 0.0224 | 0.848 | 0.255 | 1.56 |
| `altman_zpp|uncalibrated` | 0.609 [0.573, 0.644] | 0.134 | 0.237 | 0.1383 | 0.1663 | 0.704 | 0.092 | 6.66 |

Random-model PR-AUC equals the event rate (test 6.84%). Development observation: the unweighted XGBoost scored higher on validation and test; switching on test evidence would be test-set selection, so the pre-declared challenger was kept and the weighting choice is deferred to v3 (VR finding V2-F8).

### 8.1 Brier decomposition (champion, test)
Brier 0.0562 = reliability 0.0013 − resolution 0.0076 + uncertainty 0.0637; Brier skill score 0.118.

### 8.2 Threshold trade-offs and confusion matrices (champion, test)
| Flag top % | Threshold | Flagged | TP | FP | FN | Precision | Recall |
|---|---|---|---|---|---|---|---|
| 50.0 | 0.0273 | 2536 | 319 | 2217 | 28 | 0.126 | 0.919 |
| 30.0 | 0.0543 | 1522 | 279 | 1243 | 68 | 0.183 | 0.804 |
| 20.0 | 0.0792 | 1015 | 231 | 784 | 116 | 0.228 | 0.666 |
| 10.0 | 0.1353 | 508 | 143 | 365 | 204 | 0.281 | 0.412 |
| 5.0 | 0.1800 | 254 | 100 | 154 | 247 | 0.394 | 0.288 |
| 2.0 | 0.2398 | 102 | 50 | 52 | 297 | 0.490 | 0.144 |

Policy threshold (top validation decile) 0.1448: TP 132, FP 313, FN 215, TN 4412.

### 8.3 Calibration curve (champion, test)
| Mean predicted | Observed |
|---|---|
| 0.0063 | 0.0020 |
| 0.0096 | 0.0039 |
| 0.0128 | 0.0158 |
| 0.0168 | 0.0138 |
| 0.0230 | 0.0197 |
| 0.0328 | 0.0335 |
| 0.0461 | 0.0454 |
| 0.0654 | 0.0947 |
| 0.1045 | 0.1736 |
| 0.1984 | 0.2815 |

### 8.4 Out-of-time and yearly results (champion)
| FY | n | Observed | Predicted | AUC |
|---|---|---|---|---|
| 2019 | 2378 | 7.53% | 5.28% | 0.765 |
| 2020 | 2481 | 7.26% | 6.27% | 0.818 |
| 2021 | 2594 | 8.10% | 5.11% | 0.844 |
| 2022 | 2478 | 5.53% | 5.21% | 0.836 |
| 2023 | 2466 | 3.57% | 5.37% | 0.843 |
| 2024 | 2554 | 3.60% | 5.10% | 0.838 |

![figure](../../docs/models/figures/dm001_v2_roc_pr_calibration.png)

![figure](../../docs/models/figures/dm001_v2_shap.png)

## 9. Explainability
| Feature | Mean abs SHAP (test) |
|---|---|
| `ebit_ta` | 0.544 |
| `log_assets` | 0.428 |
| `re_ta` | 0.385 |
| `log_icr` | 0.373 |
| `eq_tl` | 0.333 |
| `cfo_tl` | 0.322 |
| `roa` | 0.266 |
| `rev_growth` | 0.238 |
| `miss_interest` | 0.230 |
| `d_roa` | 0.212 |

SHAP dependence (decile medians → mean SHAP) for the top features:
- `ebit_ta`: -0.42→+0.79, -0.158→+0.44, -0.0293→+0.30, 0.0134→-0.04, 0.0372→-0.34, 0.0572→-0.39, 0.0797→-0.57, 0.104→-0.92, 0.143→-0.94, 0.235→-0.65
- `log_assets`: 18.4→+0.14, 19.2→+0.18, 19.8→+0.12, 20.4→-0.03, 20.9→-0.11, 21.4→-0.19, 21.9→-0.42, 22.5→-0.75, 23.3→-0.98, 24.5→-1.25
- `re_ta`: -1.83→+0.37, -0.742→+0.30, -0.315→+0.24, -0.0901→+0.12, 0.0113→-0.20, 0.0986→-0.41, 0.202→-0.36, 0.312→-0.49, 0.459→-0.59, 0.709→-0.71
- `log_icr`: -2.55→+0.41, -0.337→+0.32, 0.989→+0.12, 1.38→-0.08, 1.74→-0.02, 2.11→-0.19, 2.41→-0.29, 2.86→-0.27, 3.54→-0.15, 4.62→-0.17

Logistic baseline standardised coefficients: `log_assets` -0.582, `tl_ta` +0.449, `log_icr` -0.351, `miss_interest` -0.289, `ebit_ta` -0.217, `re_ta` -0.204, `current_ratio` +0.157, `ltd_ta` +0.118, `wc_ta` -0.113, `roa` -0.107, `cash_ta` +0.088, `d_roa` +0.084, `cfo_tl` -0.049, `d_tl_ta` +0.031, `rev_growth` +0.028, `sales_ta` +0.018, `miss_ltd` -0.017

## 10. Stability
Rolling 5-year logistic refits: sign flips in ['sales_ta', 'cfo_tl', 'rev_growth', 'miss_ltd'].

## 11. Sensitivity and stress
- `logistic_baseline|ttc`: fundamental stress (ROA, EBIT/assets, CFO/liabilities −2pp; liabilities/assets +5pp) moves the mean score from 5.05% to 5.61% (×1.11).
- `xgboost_challenger|ttc`: fundamental stress (ROA, EBIT/assets, CFO/liabilities −2pp; liabilities/assets +5pp) moves the mean score from 5.16% to 5.92% (×1.15).

| Feature (XGBoost, test) | −1sd | −0.5sd | +0.5sd | +1sd |
|---|---|---|---|---|
| `cash_ta` | -0.0097 | -0.0097 | -0.0019 | -0.0019 |
| `cfo_tl` | +0.0096 | +0.0092 | -0.0118 | -0.0144 |
| `current_ratio` | +0.0017 | +0.0014 | -0.0027 | -0.0030 |
| `d_roa` | -0.0072 | -0.0072 | +0.0085 | +0.0085 |
| `d_tl_ta` | -0.0017 | -0.0004 | +0.0002 | +0.0006 |
| `ebit_ta` | +0.0161 | +0.0116 | -0.0101 | -0.0138 |
| `eq_tl` | +0.0423 | +0.0370 | -0.0060 | -0.0110 |
| `log_assets` | +0.0016 | +0.0014 | -0.0053 | -0.0125 |
| `log_icr` | +0.0024 | +0.0017 | -0.0015 | -0.0027 |
| `ltd_ta` | +0.0002 | +0.0001 | +0.0003 | +0.0004 |
| `re_ta` | +0.0090 | +0.0065 | -0.0070 | -0.0108 |
| `rev_growth` | +0.0083 | +0.0052 | -0.0020 | -0.0022 |
| `roa` | +0.0037 | +0.0037 | -0.0058 | -0.0058 |
| `sales_ta` | +0.0026 | +0.0018 | -0.0011 | -0.0022 |
| `tl_ta` | -0.0012 | -0.0009 | +0.0014 | +0.0032 |
| `wc_ta` | -0.0006 | +0.0002 | -0.0007 | -0.0015 |

## 12. Limitations
1. Proxy label (accounting distress), not default.
2. Censoring: firms that stop filing are excluded; the validator found this concentrated in high-risk firms.
3. No market data (spreads, equity volatility).
4. Calibration level regime-dependent (TTC reduces, does not remove, OOT over-prediction).
5. Weaker discrimination for firms not seen in training (T6).
6. SHAP attributions split across correlated features.
7. XBRL tag inconsistency; interest expense missing for ~40% of rows.

## 13. Ongoing monitoring plan (proposed)
Quarterly score/feature PSI vs training (WATCH 0.10, ALERT 0.25); annual yearly back-test with binomial traffic lights; recalibration review when pred/obs leaves 0.75–1.33; revalidation on any material change (`CHANGE_RULES`).

## 14. Developer's responses to v1 findings
| v1 finding | v2 response |
|---|---|
| High: OOT calibration 1.94× | TTC calibration; OOT pred/obs now 1.46 (improved, still outside tolerance) |
| Medium: cash response counter-intuitive | Monotone variant built (OOT AUC 0.855); not champion by rule; validator to assess |
| Low: SHAP surrogate | Champion is XGBoost → SHAP explains the champion directly |
| Medium: censoring | Quantified by validator (V8); not corrected |
| Medium: independence simulated | Unchanged — disclosed |
