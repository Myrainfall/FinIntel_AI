# Real estate data science: study plan to be productive on day one

Seven modules, each with the same 11 sections (business problem, theory, algorithm, code line by line, data, training,
evaluation, debugging, validation, how to explain it to a PhD colleague, exercise). Every number in them comes from an
experiment that actually ran in this repository. Budget roughly two weeks at 3-4 focused hours a day.

## How to work through a module
1. Read sections 1-3, then open the code it walks through and read sections 4-5 side by side with it.
2. Re-run the experiment yourself (commands below) and check you get the numbers in section 5.
3. Do the exercise **without looking at the FinIntel implementation**, then `python exercises/check.py NN`.
4. Say section 10 out loud in your own words, in under two minutes. If you cannot, re-read section 2.

## Order
| Day | Module | Run | Exercise | Results you should be able to quote |
|---|---|---|---|---|
| 1 | [RE-01 Real estate finance](01_real_estate_finance.md) | `python -m finintel.re.portfolio` | `check.py 01` (NOI, DSCR, IRR by bisection, breakeven occupancy) | cap rate = NOI / value = required return - growth; DCF = direct cap under zero growth; portfolio LTV 54.8%, recession stress -34% |
| 2 | [RE-02 Linear and ridge regression](02_linear_regression_ridge.md) | `python -m finintel.re.valuation` (~1 min) | `check.py 02` (closed-form ridge) | ridge test RMSE(log) 0.0955 on 2009-10 Ames sales; PPE10 76.1% |
| 3 | [RE-03 Trees and random forests](03_trees_random_forest.md) | same run | `check.py 03` (best split, bootstrap) | single tree 0.1669, forest 0.1121; why trees cannot extrapolate |
| 4-5 | [RE-04 Gradient boosting](04_gradient_boosting.md) | same run; then `python -m pytest tests/test_re_models.py` (from-scratch booster vs scikit-learn) | `check.py 04` (negative gradients, mini GBM, XGBoost gain) | XGBoost 0.0995, LightGBM 0.0997, CatBoost 0.0978 - not significantly different from ridge (bootstrap CI [-0.0081, +0.0002]); learning-rate trade-off; synthetic cap rates 42bp vs 54bp linear vs 35bp floor |
| 6 | Validation of the AVM: [VR_RE-VAL-001](../../models/VR_RE-VAL-001.md) | `python -m finintel.re.validation` | re-derive one finding yourself (e.g. the price-quintile bias) | 6 findings; why "approve with restrictions" |
| 7-8 | [RE-05 Time-series baselines](05_time_series_baselines.md) | `python -m finintel.re.forecast --fast` (~3 min; full run ~35 min) | `check.py 05` (AR(2) by OLS, iterated forecasts, Diebold-Mariano) | AR(2) 12-month RMSE 7.33% vs random walk 9.33% (DM p = 0.026); rolling origin; publication lag |
| 9-10 | [RE-06 LSTM](06_lstm.md) | same | `check.py 06` (LSTM cell forward pass vs PyTorch) | gates and cell state; LSTM 1-month RMSE 0.641% (worst of the non-naive models) |
| 11-12 | [RE-07 Transformer](07_transformer.md) | same | `check.py 07` (scaled dot-product attention, positional encoding) | QKV, multi-head; best in the 2020-22 boom (5.9%), worst after the 2022 rate shock (11.9%) |
| 13 | Validation of the forecasts: [VR_RE-FC-001](../../models/VR_RE-FC-001.md); governance: [RE_MODEL_GOVERNANCE](../../RE_MODEL_GOVERNANCE.md) | `python -m finintel.re.validation_fc` | write your own one-paragraph model-use recommendation | why deep models are challengers only; banking guidance vs asset-manager rules |
| 14 | MLOps and Azure: `finintel/re/mlops.py`, [AZURE_EQUIVALENCE](../../AZURE_EQUIVALENCE.md); RAG: `finintel/re/rag_eval.py` | `python -m finintel.re.mlops`; `python -m finintel.re.rag_eval` | promote a model, then roll it back, from a Python shell | release gate blocked the XGBoost challenger; PSI on the 10y yield = ACTION; RAG 10/10 with 0 leaks |

## The five lessons to carry into the job
1. **Baselines first, measured out of time.** Ridge matched the boosters on 2009-10 sales; AR(2) beat the LSTM and the
   Transformer at 12 months. Complexity has to earn its place on data it has not seen.
2. **Validation-set winners are not test winners.** LightGBM won validation, ridge won the test; small validation
   windows are noisy (module 04, section 7).
3. **Leakage hides in time.** Training targets that end after the refit date, scalers fitted on all rows, publication
   lags (module 05, section 8).
4. **Synthetic data proves mechanics, not markets.** The cap-rate model can only recover the rule that generated it.
5. **Every number is reproducible.** Seeds, data hashes, generated reports; if you cannot re-run it, do not present it.

## Reproduce everything
```bash
python -m finintel.re.data && python -m finintel.re.portfolio && python -m finintel.re.valuation
python -m finintel.re.validation && python -m finintel.re.mlops
python -m finintel.re.forecast            # ~35 minutes on 4 CPU cores
python -m finintel.re.validation_fc && python scripts/build_re_corpus.py && python -m finintel.re.rag_eval
python -m pytest -q -m "not slow"
```
