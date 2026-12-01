# Model Development Document — DM-001 Corporate Distress-Proxy Model (with DM-002 challenger, DM-003 baseline)

_Generated from `artifacts/quant/metrics.json` on 2026-12-01. Do not edit by hand; run `python -m finintel.governance.seed`._

## 1. Purpose and intended use
Rank U.S.-listed **non-financial** corporate issuers by the relative risk that they enter a financial-distress *proxy* state in the next fiscal year, to prioritise credit research. **Scores are not probabilities of default** and must not be used for position sizing, pricing, capital, provisioning or automated decisions.

## 2. Data
- Source: SEC XBRL `frames` API (public), all filers, calendar years 2010–2025. Dataset SHA-256: `4e71529592d70dd031f63f374bcde462664e7d6d740eafa98ac6836a17ce77de`.
- Fields coalesced across alternative us-gaap tags (`finintel/quant/sec_data.py`). Cleaning rules: total assets > 0 and ≥ $50m; liabilities derived from assets − equity when missing; classified balance sheet required (excludes banks/insurers).
- Limitations: tag inconsistency (interest expense missing for ~40% of rows, captured by an indicator), fiscal years mapped to calendar frames, restatements not tracked.

## 3. Target definition (proxy label)
`D(t) = 1` if book equity ≤ 0, or (EBIT / interest expense < 1 **and** operating cash flow < 0). Target `y(t) = 1` if `D(t)=0` and `D(t+1)=1`. Population: firms not distressed at t that file again at t+1. Firms that stop filing are excluded (censoring; see validation T8).

## 4. Sample design (time-based, no shuffling across years)

| Split | Fiscal years | n | Event rate |
|---|---|---|---|
| train | 2010–2018 | 22,970 | 4.60% |
| validation | 2019–2020 | 4,859 | 7.39% |
| test | 2021–2022 | 5,072 | 6.84% |
| oot | 2023–2024 | 5,020 | 3.59% |

Leakage controls: features use t and t−1 only; label uses t+1; winsorisation bounds and median imputation fitted on train only; calibration fitted on validation years only; test and OOT used once for reporting.

## 5. Features

| Feature | Definition |
|---|---|
| `wc_ta` | Working capital / total assets |
| `re_ta` | Retained earnings / total assets |
| `ebit_ta` | Operating income (EBIT) / total assets |
| `eq_tl` | Book equity / total liabilities |
| `sales_ta` | Revenue / total assets (asset turnover) |
| `tl_ta` | Total liabilities / total assets |
| `ltd_ta` | Long-term debt / total assets |
| `cash_ta` | Cash / total assets |
| `cfo_tl` | Operating cash flow / total liabilities |
| `roa` | Net income / total assets |
| `current_ratio` | Current assets / current liabilities |
| `log_icr` | Signed log interest coverage (EBIT / interest expense) |
| `log_assets` | Log total assets (size) |
| `rev_growth` | Revenue growth, year over year |
| `d_tl_ta` | Change in liabilities/assets, year over year |
| `d_roa` | Change in ROA, year over year |
| `miss_interest` | Interest expense not reported (indicator) |
| `miss_ltd` | Long-term debt not reported (indicator) |

## 6. Methodology
- **DM-003 baseline**: logistic regression, L2 (C=0.1), class-balanced, standardised inputs.
- **DM-001 champion**: random forest, 300 trees, max depth 8, min leaf 25, balanced subsample weights.
- **DM-002 challenger**: XGBoost, `scale_pos_weight`=20.8; tuned by expanding-window yearly CV on PR-AUC; selected {'max_depth': 6, 'learning_rate': 0.03, 'n_estimators': 400, 'min_child_weight': 5}.
- Class imbalance: class weights (not resampling) to keep the data distribution intact; probabilities then re-calibrated.
- Calibration: Platt (sigmoid) on 2019–2020. Isotonic compared and rejected because it creates tied scores (see §8).

## 7. Performance (calibrated scores)

| Model | Test AUC | Test PR-AUC | Test Brier | Test KS | OOT AUC | OOT PR-AUC |
|---|---|---|---|---|---|---|
| logistic_baseline | 0.783 | 0.249 | 0.0577 | 0.426 | 0.808 | 0.150 |
| random_forest_benchmark | 0.840 | 0.300 | 0.0552 | 0.553 | 0.848 | 0.255 |
| xgboost_challenger | 0.840 | 0.301 | 0.0554 | 0.547 | 0.840 | 0.231 |

Test event rate 6.84% (PR-AUC of a random model ≈ event rate). Climatology Brier on test = 0.0637.

### Threshold trade-offs (champion, test)

| Flag top % | Threshold | Flagged | Precision | Recall |
|---|---|---|---|---|
| 50.0 | 0.037 | 2536 | 0.126 | 0.919 |
| 30.0 | 0.067 | 1522 | 0.181 | 0.795 |
| 20.0 | 0.105 | 1015 | 0.225 | 0.657 |
| 10.0 | 0.185 | 508 | 0.287 | 0.421 |
| 5.0 | 0.244 | 254 | 0.358 | 0.262 |
| 2.0 | 0.301 | 102 | 0.461 | 0.135 |

Policy threshold = 90th percentile of validation scores (0.199). Test confusion matrix: TP 129, FP 300, FN 218, TN 4425 (precision 0.301, recall 0.372).

### Calibration curve (champion, test; quantile bins)

| Mean predicted | Observed |
|---|---|
| 0.0168 | 0.0039 |
| 0.0180 | 0.0020 |
| 0.0200 | 0.0059 |
| 0.0242 | 0.0256 |
| 0.0316 | 0.0177 |
| 0.0431 | 0.0217 |
| 0.0589 | 0.0631 |
| 0.0827 | 0.0947 |
| 0.1405 | 0.1617 |
| 0.2583 | 0.2874 |

## 8. Calibration method comparison (test)

| Model | Uncalibrated Brier | Isotonic Brier | Isotonic distinct scores | Sigmoid Brier |
|---|---|---|---|---|
| logistic_baseline | 0.1805 | 0.0579 | 49 | 0.0577 |
| random_forest_benchmark | 0.1324 | 0.0553 | 66 | 0.0552 |
| xgboost_challenger | 0.0901 | 0.0557 | 72 | 0.0554 |

## 9. Explainability
Global mean |SHAP| on test (XGBoost challenger, TreeSHAP):

| Feature | Mean abs SHAP |
|---|---|
| ebit_ta | 0.544 |
| log_assets | 0.428 |
| re_ta | 0.385 |
| log_icr | 0.373 |
| eq_tl | 0.333 |
| cfo_tl | 0.322 |
| roa | 0.266 |
| rev_growth | 0.238 |
| miss_interest | 0.230 |
| d_roa | 0.212 |

Logistic baseline standardised coefficients (sign = direction of effect on log-odds):

| Feature | Coefficient |
|---|---|
| log_assets | -0.605 |
| tl_ta | +0.523 |
| log_icr | -0.355 |
| miss_interest | -0.302 |
| ebit_ta | -0.233 |
| re_ta | -0.203 |
| eq_tl | +0.121 |
| ltd_ta | +0.111 |
| wc_ta | -0.100 |
| current_ratio | +0.098 |
| cash_ta | +0.094 |
| roa | -0.088 |
| d_roa | +0.085 |
| cfo_tl | -0.044 |
| rev_growth | +0.033 |
| d_tl_ta | +0.032 |
| miss_ltd | -0.020 |
| sales_ta | +0.013 |

## 10. Sensitivity analysis (XGBoost, test; mean change in score for ±0.5/1.0 s.d. shocks)

| Feature | −1.0sd | −0.5sd | +0.5sd | +1.0sd |
|---|---|---|---|---|
| cash_ta | -0.0066 | -0.0043 | +0.0029 | +0.0030 |
| cfo_tl | +0.0089 | +0.0090 | -0.0112 | -0.0141 |
| current_ratio | +0.0020 | +0.0016 | -0.0029 | -0.0038 |
| d_roa | -0.0041 | -0.0014 | +0.0005 | +0.0026 |
| d_tl_ta | -0.0020 | -0.0005 | +0.0001 | +0.0002 |
| ebit_ta | +0.0137 | +0.0091 | -0.0102 | -0.0151 |
| eq_tl | +0.0375 | +0.0299 | -0.0063 | -0.0069 |
| log_assets | -0.0002 | +0.0005 | -0.0055 | -0.0136 |
| log_icr | +0.0017 | +0.0015 | -0.0016 | -0.0034 |
| ltd_ta | -0.0000 | -0.0000 | +0.0003 | +0.0001 |
| re_ta | +0.0064 | +0.0042 | -0.0050 | -0.0092 |
| rev_growth | +0.0065 | +0.0037 | -0.0018 | -0.0025 |
| roa | +0.0046 | +0.0034 | -0.0015 | -0.0022 |
| sales_ta | +0.0034 | +0.0022 | -0.0009 | -0.0022 |
| tl_ta | -0.0017 | -0.0011 | +0.0013 | +0.0027 |
| wc_ta | -0.0007 | +0.0005 | -0.0012 | -0.0024 |

## 11. Limitations
1. Proxy label — not default; accounting-based and backward-looking.
2. Survivorship/censoring — issuers that stop filing are excluded; many real defaults are therefore missing.
3. No market data (equity volatility, spreads) — structural-model signals absent; book equity used in Altman X4.
4. Calibration level depends on the macro regime of the calibration window (2019–2020).
5. Fiscal-to-calendar alignment and tag inconsistency in XBRL.
6. Explanations use the XGBoost challenger as surrogate for the RF champion.

## 12. Reproducibility
`python -m finintel.quant.sec_data` → `python -m finintel.quant.train` (seed 42). Runs logged to MLflow (`artifacts/mlflow.db`, experiment `distress_proxy_models`).
