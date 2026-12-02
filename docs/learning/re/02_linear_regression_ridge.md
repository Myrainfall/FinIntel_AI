# Learning module RE-02: Linear regression and ridge, the hedonic valuation baseline

Code: `finintel/re/valuation.py` (`ames_frames`, `encode`, `metrics`, step 1 of `residential`) · Tests:
`tests/test_re_models.py` · Results: `artifacts/re/valuation_results.json` · Run: `python -m finintel.re.valuation`
· Exercise: `exercises/ex02_ridge.py` (check with `python exercises/check.py 02`)

## 1. The business problem
An automated valuation model (AVM) answers *what is this home worth today, without an appraiser?* An asset manager
needs it to mark a single-family-rental or residential-loan book to market, to screen acquisitions, to challenge
appraisals and to recompute LTV for every loan each month. In credit terms the AVM produces the **denominator of
LTV**: a 10% valuation error is a 10% LTV error, which flows straight into LGD and into the collateral haircut.

The economic model is **hedonic pricing** (Rosen 1974): a house is a bundle of characteristics (size, quality,
location, age) and its price is the sum of the implicit prices of those characteristics. In log form this is a
linear regression, which is why OLS and ridge are the industry baseline: they are fast, transparent, stable over
time and every coefficient has an economic reading that a valuer can challenge. Any machine-learning challenger
(modules RE-03 onwards) has to beat this benchmark out of time, not just in cross-validation.

The data are **real public data**: residential sales in Ames, Iowa (De Cock 2011), restricted to normal sales below
4,000 sq ft. The split is chronological and straddles the 2008-09 housing downturn: train on 2006-01..2008-06,
tune on 2008-07..2008-12, test on 2009-01..2010-07. This is a personal portfolio project, not a production AVM.

## 2. The mathematical theory
**Model.** With `y_i = log(SalePrice_i)` and a design matrix `X` (n x p, first column of ones):
`y = X beta + eps`, `E[eps | X] = 0`.

**OLS and the normal equations.** OLS minimises `S(beta) = ||y - X beta||^2`. Setting the gradient
`-2 X'(y - X beta)` to zero gives the **normal equations** `X'X beta = X'y`, so `beta_hat = (X'X)^-1 X'y` when `X` has
full column rank.

**Geometry.** The fitted values `y_hat = H y` with the hat matrix `H = X (X'X)^-1 X'`, a symmetric idempotent matrix:
the **orthogonal projection** of `y` onto the column space of `X`. The residual `e = (I - H) y` is orthogonal to every
column: `X'e = 0`. Two consequences you use every day:
* with an intercept, residuals sum to zero, so the mean of `log(predicted)` equals the mean of `log(actual)` on the
  training rows: the model is unbiased for the **geometric** mean price, not the arithmetic mean;
* `Var(beta_hat) = sigma^2 (X'X)^-1`. With the SVD `X = U D V'`, `beta_hat = sum_j (u_j'y / d_j) v_j` and
  `Var(beta_hat) = sigma^2 sum_j v_j v_j' / d_j^2`. A near-zero singular value `d_j` (near-collinearity, a rare dummy)
  blows up the variance along `v_j`. If some `d_j = 0` (perfect collinearity) `X'X` is singular and `beta` is not
  identified at all.

**Log target and coefficients as % effects.** Prices are multiplicative (a fireplace adds a share of value, not a
fixed dollar amount), right-skewed and heteroskedastic in levels. On the log scale:
* continuous `x_j`: `d log P / d x_j = beta_j`, so one unit of `x_j` changes price by `100 (e^beta_j - 1)%`
  (about `100 beta_j %` for small `beta_j`). In this project numerics are standardised, so "one unit" is one
  training-period standard deviation;
* dummy `x_j` (0/1): price ratio versus the baseline level is exactly `e^beta_j`, holding everything else fixed;
* `log(p/y) ~ (p - y)/y` for small errors, so RMSE on the log scale is approximately a relative (percent) error.

**Retransformation bias.** `exp(x'beta)` estimates the conditional **median** of price (if `eps` is symmetric), not the
mean: `E[P | x] = exp(x'beta) E[e^eps] = exp(x'beta + sigma^2/2)` under normality. With the ridge test RMSE of 0.0955,
`sigma^2/2 ~ 0.0955^2 / 2 ~ 0.0046`, i.e. `exp(prediction)` sits about 0.46% below the conditional mean. The project
back-transforms with plain `np.exp` and reports the **median ratio** (predicted/actual), which is the right check for a
median-targeting predictor. For mean-unbiased dollars use Duan's smearing factor `mean(exp(e_i))` from training
residuals.

**One-hot encoding and the dummy trap.** A categorical variable with K levels becomes K indicator columns. Their sum
is the intercept column, so with an intercept and all K dummies `X` has a zero singular value: the **dummy trap**.
Drop one level (the *baseline*); each remaining coefficient is the log-price difference versus that baseline.
The code drops the alphabetically first training level of every categorical.

**Standardisation.** OLS is equivariant to rescaling columns; ridge is not, because the penalty `alpha ||beta||^2` treats
all coefficients alike. A coefficient on square feet in sq ft units is tiny and would barely be penalised; the same
effect in thousands of sq ft would be penalised heavily. Standardising numerics with the **training** mean and standard
deviation puts them on a common scale. The 0/1 dummies are *not* standardised in the code, so a rare level (small
variance, small singular value) is shrunk hardest towards the baseline: a built-in credibility weighting.

**Ridge (L2 penalty).** Minimise `||y - b 1 - X beta||^2 + alpha ||beta||^2` with an unpenalised intercept `b` (this is
exactly sklearn's `Ridge` objective: squared loss summed, not averaged, plus `alpha` times the squared L2 norm). The
intercept is removed by centring `X` and `y`; the gradient condition `-2 X'(y - X beta) + 2 alpha beta = 0` gives
`beta_ridge = (X'X + alpha I)^-1 X'y`, `b = mean(y) - mean(X) beta_ridge`.
`X'X + alpha I` is positive definite for any `alpha > 0`, so ridge exists even with collinear columns or `p > n`.

**Shrinkage in the SVD basis.**
`beta_ridge = sum_j [d_j / (d_j^2 + alpha)] (u_j'y) v_j`, `y_hat = sum_j [d_j^2 / (d_j^2 + alpha)] u_j (u_j'y)`.
Each principal direction is shrunk by `d_j^2 / (d_j^2 + alpha)`: well-determined directions (large `d_j`) are almost
untouched, ill-determined ones (collinear combinations, rare dummies) are shrunk to zero. The **effective degrees of
freedom** are `df(alpha) = sum_j d_j^2 / (d_j^2 + alpha)`, falling from p (OLS) to 0 as `alpha -> infinity`.

**Bias-variance.** `E[beta_ridge] = (X'X + alpha I)^-1 X'X beta` (biased towards 0) and
`Var(beta_ridge) = sigma^2 (X'X + alpha I)^-1 X'X (X'X + alpha I)^-1`, which is smaller than the OLS variance in the
positive semi-definite order. Hoerl and Kennard (1970) showed there is always some `alpha > 0` with lower mean squared
error than OLS. Bayesian reading: ridge is the posterior mode under the prior `beta ~ N(0, (sigma^2 / alpha) I)`.

**Comparison with logistic regression in credit scoring.**
| | Hedonic ridge (this module) | Logistic PD scorecard |
|---|---|---|
| Link | identity on `log price` | logit on `P(default)` |
| Coefficient reading | `e^beta - 1` = % price effect | `e^beta` = odds ratio; points via points-to-double-odds |
| Estimation | closed form: one linear solve | MLE by IRLS: repeated weighted normal equations `X'WX beta = X'Wz` |
| L2 penalty | `(X'X + alpha I)^-1 X'y`, closed form | `X'WX + lambda I` in each IRLS step, no closed form |
| Categoricals | one-hot, K-1 dummies | WoE binning (a 1-D target encoding; must be fitted on the development sample only) |
| Continuous variables | standardised linear terms | usually coarse-classed into monotone bins (piecewise constant, i.e. a one-variable tree, see RE-03) |
| Discrimination / accuracy metric | RMSE of log price, PPE10 | Gini / AUC, KS |
| Calibration check | median ratio (pred/actual) | observed vs predicted default rate by grade |
The dummy trap, standardisation before penalisation, out-of-time testing and segment-level calibration carry over
one-for-one from your scorecard experience.

## 3. The algorithm step by step
1. Load Ames, keep normal sales below 4,000 sq ft, build a sale date from year and month.
2. Feature engineering: map quality grades (Ex..Po) to 5..1 with NA (no such feature) = 0; add `Total_SF`, `Age`,
   `Remod_Age`, `Baths`. Target `y = log(SalePrice)`.
3. Drop identifiers, the target and the sale timing/type columns (`DROP`).
4. Split chronologically by sale date: train < 2008-07-01 <= validation < 2009-01-01 <= test.
5. Encode (`kind="onehot"`): median-impute numerics, standardise them, one-hot categoricals with K-1 dummies. Every
   statistic (median, mean, sd, category list) is computed on the **training rows only**.
6. Fit OLS on train (benchmark).
7. For each `alpha` in (0.1, 1, 3, 10, 30, 100, 300): fit ridge on train, score RMSE of log price on validation; keep
   the `alpha` with the lowest validation RMSE.
8. Refit ridge with the chosen `alpha` on train; predict validation and test once.
9. Report RMSE (log), MAE, MAPE, PPE10/PPE20, median ratio, R^2 for validation and test.
10. Diagnose: residuals by price quintile and by year; random 5-fold CV on 2006-2008 for contrast with the
    out-of-time result.

## 4. The Python code, line by line (key parts)
**Feature preparation (`ames_frames`).**
```python
QUAL = {"Ex": 5, "Gd": 4, "TA": 3, "Fa": 2, "Po": 1}
DROP = ["Order", "PID", "SalePrice", "sale_date", "Sale_Condition", "Yr_Sold", "Mo_Sold", "Sale_Type"]
```
`QUAL` turns the Ames grade scale into an equally spaced ordinal (an assumption: one linear coefficient per grade
step). `DROP` removes identifiers, the target, and the sale timing and type: the model values a home from its
characteristics, and the test years lie outside the training range.
```python
    for c in QUAL_COLS:
        d[c] = d[c].map(QUAL).fillna(0)  # NA = no such feature (e.g. no basement) -> 0, an ordinal below "Poor"
    d["Total_SF"] = d.Total_Bsmt_SF.fillna(0) + d["1st_Flr_SF"] + d["2nd_Flr_SF"]
    d["Age"] = d.Yr_Sold - d.Year_Built
    d["Remod_Age"] = d.Yr_Sold - d.Year_Remod_Add
    d["Baths"] = d.Full_Bath + 0.5 * d.Half_Bath + d.Bsmt_Full_Bath.fillna(0) + 0.5 * d.Bsmt_Half_Bath.fillna(0)
    y = np.log(d.SalePrice.to_numpy())
```
Engineered features a valuer would use. Note that `Total_SF` and `Baths` are *linear combinations of columns that stay
in X* (see section 8: perfect collinearity). `y` is the log price.
```python
    cats = [c for c in X.columns if X[c].dtype == object or str(X[c].dtype).startswith("str")]
    nums = [c for c in X.columns if c not in cats]
    split = np.where(t < "2008-07-01", "train", np.where(t < "2009-01-01", "valid", "test"))
```
Columns are typed by dtype (so the numeric dwelling-class code `MS_SubClass` is treated as a number, see section 8);
the split is purely by sale date (`tests/test_re_models.py::test_ames_split_is_chronological` asserts it).

**Encoding (`encode`, one-hot branch).**
```python
    Xn = X[nums].copy()
    med = Xn[train_mask].median()          # medians from TRAINING rows only
    Xn = Xn.fillna(med)
    Xc = X[cats].fillna("None").astype(str)  # missing category = its own level "None" (e.g. no alley)
    if kind == "onehot":
        mu, sd = Xn[train_mask].mean(), Xn[train_mask].std().replace(0, 1)   # training mean/sd; guard sd = 0
        Xn = (Xn - mu) / sd                                                   # standardise every row with them
        levels = {c: sorted(Xc.loc[train_mask, c].unique()) for c in cats}   # category list from TRAINING rows
        dummies = pd.concat([pd.DataFrame({f"{c}={lv}": (Xc[c] == lv).astype(float) for lv in levels[c][1:]}) for c in cats], axis=1)
        return pd.concat([Xn.reset_index(drop=True), dummies.reset_index(drop=True)], axis=1)
```
`levels[c][1:]` is the dummy-trap fix: the first (alphabetical) training level is the baseline. A level that occurs
only in validation/test gets no column, so such a row has all zeros for that variable, i.e. it is priced as the
baseline level (section 8). The result has 217 columns (48 standardised numerics + 169 dummies).

**Metrics (`metrics`).**
```python
def metrics(y_log, p_log):
    y, p = np.exp(y_log), np.exp(p_log)                    # back to dollars (median-type back-transform)
    ape = np.abs(p - y) / y                                # absolute percentage error per sale
    return {"rmse_log": float(np.sqrt(np.mean((p_log - y_log) ** 2))), "mae_usd": float(np.mean(np.abs(p - y))),
            "mape": float(ape.mean()), "ppe10": float((ape <= 0.10).mean()), "ppe20": float((ape <= 0.20).mean()),
            "median_ratio": float(np.median(p / y)), "r2_log": float(1 - np.sum((y_log - p_log) ** 2) / np.sum((y_log - y_log.mean()) ** 2))}
```

**OLS benchmark and ridge tuning (`residential`, step 1).**
```python
    t0 = time.time(); m = LinearRegression().fit(oh[tr], y[tr])
    record("linear_ols", m, oh, m.predict(oh[va]), m.predict(oh[te]), time.time() - t0)
    grid = {a: metrics(y[va], Ridge(alpha=a).fit(oh[tr], y[tr]).predict(oh[va]))["rmse_log"] for a in (0.1, 1, 3, 10, 30, 100, 300)}
    a = min(grid, key=grid.get); tuning["ridge_alpha"] = {"grid_valid_rmse": grid, "chosen": a}
    t0 = time.time(); m = Ridge(alpha=a).fit(oh[tr], y[tr])
    record("ridge", m, oh, m.predict(oh[va]), m.predict(oh[te]), time.time() - t0, {"alpha": a})
```
`LinearRegression` solves least squares by `lstsq` (minimum-norm solution), so it does not crash on the rank-deficient
design but its individual coefficients on collinear columns are arbitrary. The grid is log-spaced over 3.5 decades;
each candidate is fitted on train only and scored on the 2008-H2 validation sales; `min(grid, key=grid.get)` takes the
`alpha` with the smallest validation RMSE. The test set is touched once, after the choice.

**Random CV and residual diagnostics.**
```python
    pre = tr | va
    cv = KFold(5, shuffle=True, random_state=SEED)
    rcv = {"ridge": float(-cross_val_score(Ridge(alpha=a), oh[pre], y[pre], cv=cv, scoring="neg_root_mean_squared_error").mean()), ...}
```
Random 5-fold CV on 2006-2008: what a practitioner who ignores time would report. (The encoding was fitted on the
training rows only, so this is a contrast experiment, not a separate validation.)
```python
    q = pd.qcut(price, 5, labels=["Q1 cheapest", "Q2", "Q3", "Q4", "Q5 dearest"]).astype(str).to_numpy()
    ...
        ratio = pd.Series(np.exp(p_te - y[te]))            # predicted / actual price for each test sale
        resid[name] = {"median_ratio_by_price_quintile": ratio.groupby(q).median().round(4).to_dict(),
                       "median_ratio_by_year": ratio.groupby(yrs).median().round(4).to_dict(),
                       "ppe10_by_price_quintile": (ratio.sub(1).abs() <= 0.10).groupby(q).mean().round(3).to_dict()}
```
Quintiles are formed on the **actual** test price, which matters for the interpretation (section 5).

## 5. Input data and expected output
**Input.** `data/re/raw/ames_housing.csv`: 2,930 sales, 2,412 after De Cock's filters (normal sales, < 4,000 sq ft).
48 numeric and 31 categorical features; 217 columns after one-hot encoding. Split sizes: **train 1,314**
(2006-01..2008-06), **validation 236** (2008-07..2008-12), **test 862** (2009-01..2010-07).

**Ridge tuning on validation (RMSE of log price):**
| alpha | 0.1 | 1 | 3 | 10 | **30** | 100 | 300 |
|---|---|---|---|---|---|---|---|
| valid RMSE | 0.1108 | 0.1085 | 0.1077 | 0.1069 | **0.1064** | 0.1073 | 0.1108 |
The curve is U-shaped (variance falls, then bias rises) and flat between 3 and 100: the choice is not knife-edge.

**All models on the same split** (`results` in the JSON; test = 2009-2010 sales):
| Model | valid RMSE | **test RMSE** | test MAE | test MAPE | test PPE10 | test PPE20 | test median ratio |
|---|---|---|---|---|---|---|---|
| OLS | 0.1120 | 0.0992 | $12,878 | 7.50% | 74.6% | 94.8% | 1.0014 |
| **Ridge (alpha 30)** | 0.1064 | **0.0955** | $12,421 | 7.34% | 76.1% | **95.6%** | 1.0022 |
| Decision tree | 0.1602 | 0.1669 | $22,495 | 12.90% | 51.0% | 79.7% | 0.9974 |
| Random forest | 0.1193 | 0.1121 | $14,013 | 8.23% | 71.7% | 92.0% | 0.9932 |
| sklearn GBM | 0.1022 | 0.0999 | $12,817 | 7.46% | 73.9% | 94.7% | 0.9998 |
| XGBoost | 0.0979 | 0.0995 | $12,627 | 7.39% | 74.4% | 94.8% | 0.9993 |
| LightGBM | **0.0975** | 0.0997 | $12,522 | 7.37% | 73.7% | 95.0% | 0.9988 |
| CatBoost | 0.0993 | 0.0978 | **$12,115** | **7.25%** | **76.5%** | 94.4% | 1.0034 |
Test R^2 on the log scale: ridge 0.9360, OLS 0.9310.

**Why ridge won the out-of-time test (and how much it won).** Read the table honestly:
* Ridge has the lowest test RMSE (0.0955 vs CatBoost 0.0978, OLS 0.0992, XGBoost 0.0995, LightGBM 0.0997,
  sklearn GBM 0.0999, random forest 0.1121, tree 0.1669) and the best PPE20, but CatBoost is better on MAE, MAPE and
  PPE10. "Ridge won" means *on the squared-error criterion it was tuned for*; on the AVM hit-rate criterion it is a tie
  with CatBoost.
* The validation ranking was different: LightGBM was the validation champion (`champion_by_validation: "lightgbm"`,
  0.0975) and ridge was only fifth (0.1064). In random 5-fold CV on 2006-2008 XGBoost also beat ridge
  (0.0906 vs 0.0919). Under an i.i.d. assumption boosting wins; across the downturn the simpler model wins.
* Mechanisms: (1) **regime shift** - the 2009-2010 market is not the 2006-2008 market; an additive log-linear model
  extrapolates smoothly and its few parameters are less tied to period-specific interactions than hundreds of
  early-stopped trees; (2) **selection noise** - boosting hyperparameters and tree counts were chosen on only 236
  validation sales, so part of their validation advantage is optimism that does not survive to test; (3) **structure** -
  log price is close to additive in size, quality and location, which a linear model captures with one coefficient
  each while trees approximate with steps; (4) **shrinkage** - ridge beat OLS on validation (0.1064 vs 0.1120) and on
  test (0.0955 vs 0.0992) because 217 columns on 1,314 rows, many of them rare dummies or exact linear combinations,
  give OLS high variance.
* The gaps are small (0.0955 vs 0.0978) and no significance test is in the results. Before promoting ridge over
  CatBoost you would run a paired test on the 862 test sales (stretch task, section 11).

**Residuals by price quintile (ridge, test period, median predicted/actual):**
| Quintile of actual price | Q1 cheapest | Q2 | Q3 | Q4 | Q5 dearest |
|---|---|---|---|---|---|
| Median ratio, ridge | 1.044 | 0.9989 | 1.0012 | 1.0057 | 0.9824 |
| PPE10, ridge | 0.644 | 0.801 | 0.766 | 0.841 | 0.757 |
| Median ratio, XGBoost | 1.0381 | 1.0043 | 0.9956 | 0.9922 | 0.9798 |
Cheap homes are overvalued (by 4.4% at the median), dear homes undervalued (by 1.8%). This is largely **regression to
the mean**, not a model defect: write `y = f(x) + eps` with a perfect predictor `y_hat = f(x)`. Binning on the
*actual* `y` selects on `eps`: the cheapest quintile is enriched with negative `eps`. With jointly normal `f` and `eps`,
`E[y_hat - y | y] = -(Var eps / Var y)(y - mu) = -(1 - R^2)(y - mu)`, positive for cheap homes and negative for dear
ones. Ridge shrinkage adds some genuine compression on top, but XGBoost shows the same pattern, so most of it is the
binning. To test for real bias, bin on the *prediction* (or on characteristics): for a calibrated model
`E[y - y_hat | y_hat] = 0`. By year the ridge median ratio is 1.0049 (2009) and 0.9989 (2010): no drift.

## 6. How to "train" it
Full experiment (all eight models, tuning, diagnostics, SHAP, figures; recorded runtime 53.7 s):
```bash
python -m finintel.re.valuation      # writes artifacts/re/valuation_results.json and artifacts/re/figures/*.png
```
Ridge alone, from the repository root in a Python session:
```python
from sklearn.linear_model import Ridge
from finintel.re.valuation import ames_frames, encode, metrics

F = ames_frames()
X, y, s = F["X"], F["y"], F["split"]
tr, va, te = s == "train", s == "valid", s == "test"
oh = encode(X, F["cats"], F["nums"], tr, "onehot")       # statistics from training rows only
m = Ridge(alpha=30).fit(oh[tr], y[tr])
print(metrics(y[te], m.predict(oh[te])))                  # rmse_log 0.0955..., ppe10 0.761...
coef = dict(zip(oh.columns, m.coef_))                     # % effect of a dummy: 100 * (exp(coef) - 1)
```
Training is one Cholesky solve of a 217 x 217 system (fit time 0.02 s in the JSON). The only hyperparameter is
`alpha`; for production you would refit on train + validation with the chosen `alpha` before scoring new sales.

## 7. How to evaluate it
* **RMSE of log price** (`rmse_log`): the training objective's metric; approximately the standard deviation of the
  percentage error. Squared, so dominated by large misses. Used for tuning and model selection here.
* **MAE ($)** (`mae_usd`): average dollar miss. Easy to communicate but scales with price level, so not comparable
  across markets or periods.
* **MAPE** (`mape`): mean absolute percentage error, scale-free. Asymmetric (over-prediction can exceed 100%,
  under-prediction cannot) and sensitive to a few cheap homes.
* **PPE10 / PPE20** (`ppe10`, `ppe20`): share of sales whose prediction is within +-10% / +-20% of the sale price. This
  is the **AVM industry metric**: lenders, AVM vendors and model testers report hit rates because the business
  question is binary ("is this valuation close enough to rely on instead of, or to check, an appraisal?"), it is
  robust to outliers and it is directly interpretable by a credit committee. Ridge: 76.1% of 2009-2010 sales within
  +-10%.
* **Median ratio** (`median_ratio`, predicted/actual): the central-tendency bias, the same statistic as an assessment
  ratio study (IAAO). 1.0022 for ridge means the median prediction is 0.22% above the sale price. Because
  `exp(prediction)` targets the median, this is the right bias check.
* **R^2 on log price** (`r2_log`): share of log-price variance explained; useful for comparison with the literature,
  weak for decision making.
Always report on the **out-of-time test**, by segment (price quintile, neighbourhood, year), and against the OLS
benchmark.

## 8. How to debug it
* **Leakage from fitting scalers (or imputers, category lists) on all rows.** Wrong:
  `Xn = (Xn - Xn.mean()) / Xn.std()` uses test-period information. Right: `mu, sd = Xn[train_mask].mean(), ...`
  as in `encode`. `tests/test_re_models.py::test_encode_uses_training_statistics_only` guards this. Symptom of
  leakage: validation/test metrics look better than a genuinely fresh period.
* **Unseen categories.** In this split, validation/test rows contain levels never seen in training for `Condition_2`,
  `Exterior_2nd` and `Heating`. The one-hot branch gives them all-zero dummies, i.e. silently prices them as the
  alphabetical baseline level. Monitor the count of unseen levels per scoring batch; map rare levels to an explicit
  "Other" level fitted in training.
* **The dummy trap.** If you write your own encoder and keep all K levels with an intercept, `X'X` is singular:
  `np.linalg.solve` raises `LinAlgError` or returns huge offsetting coefficients. With ridge it "works" but the
  penalty then spreads the effect symmetrically across levels; with K-1 dummies it shrinks towards the baseline.
  Either is fine; know which one you have when you read coefficients.
* **Log/exp bias.** Back-transforming with `exp` gives median-unbiased, mean-biased dollars (section 2). Symptom:
  portfolio totals of `exp(prediction)` fall slightly short of the sum of sale prices. Fix with a smearing factor if
  dollar totals matter; never fit on `log` and evaluate MAE as if predictions were means without saying so.
* **Perfect collinearity.** The design contains exact linear identities: `Total_SF = Total_Bsmt_SF + 1st_Flr_SF +
  2nd_Flr_SF`, `Gr_Liv_Area = 1st_Flr_SF + 2nd_Flr_SF + Low_Qual_Fin_SF`, `Total_Bsmt_SF = BsmtFin_SF_1 + BsmtFin_SF_2 +
  Bsmt_Unf_SF` (all exact in this data), and `Baths` is a linear combination of the bath counts. Standardisation is
  affine, so it does not remove them. Check: `np.linalg.matrix_rank(oh[tr].to_numpy())` is below 217. OLS
  (`lstsq`) returns the minimum-norm solution, so individual coefficients on these columns are not interpretable;
  ridge is well-posed and splits the effect across them. For an interpretable hedonic model drop one column of each
  identity.
* **Nominal codes treated as numbers.** `MS_SubClass` is a numeric *code* for dwelling type, so `encode` standardises
  it as a continuous variable and fits one slope on an arbitrary ordering. Convert it to a string to one-hot it.
* **Equal spacing of grades.** `QUAL` imposes equal log-price steps between Po, Fa, TA, Gd, Ex. Test it by one-hot
  encoding the grade and comparing coefficients.
* **Numerical symptoms.** Huge coefficients with opposite signs on related columns = collinearity; a validation
  error far below the training error, or a test period that scores better than random CV for every model, = look for
  a leak before celebrating.

## 9. How to validate it
* **Conceptual soundness.** Hedonic theory justifies a log-linear model. Check signs and magnitudes: positive effects
  for `Total_SF`, `Overall_Qual`, the quality grades and `Baths`; negative for `Age`; neighbourhood effects consistent
  with local knowledge. Document the assumptions (additivity in logs, equal-spaced grades, no time trend because sale
  timing is excluded) and the excluded variables with reasons (the comment above `DROP`).
* **Out-of-time test.** Tune on 2008-H2 only, test once on 2009-2010: ridge 0.0955 RMSE, PPE10 76.1%, median ratio
  1.0022. Report the random-CV figure (0.0919) next to it to show how in-period estimates differ from forward
  performance.
* **Benchmarking.** Against OLS (ridge better on test RMSE, MAE, MAPE, PPE10 and PPE20; both median ratios within
  0.25% of 1) and against the six tree-based
  challengers (section 5). The benchmark result is itself a validation finding: added complexity did not pay off out
  of time on this data.
* **Sensitivity.** The validation curve over `alpha` is flat from 3 to 100 (0.1077 to 0.1073, minimum 0.1064 at 30):
  the model is not fragile to the hyperparameter. Also perturb the feature set (drop the collinear identities,
  one-hot `MS_SubClass`) and the split dates, and check the test metrics move little.
* **Stability.** Median ratio by year 1.0049 (2009) and 0.9989 (2010): no drift through the test window.
  Segment performance is uneven: PPE10 is 0.644 in the cheapest quintile against 0.801-0.841 elsewhere, so a user
  must be told the model is least reliable for cheap homes. Monitor PSI of key inputs and the median ratio monthly.
* **Limitations.** One small city, five years, no market-level time adjustment; a real AVM adds a house-price index or
  time dummies and location (coordinates or neighbourhood-level effects).

## 10. Explaining it to a PhD-level colleague
"The baseline is a hedonic log-price regression on 217 one-hot and standardised features, estimated by ridge, i.e.
the posterior mode under an isotropic Gaussian prior, which shrinks each principal direction by
`d_j^2/(d_j^2 + alpha)` and so stabilises the rank-deficient, rare-dummy-heavy design that makes OLS high-variance.
`alpha` = 30 was chosen on a chronologically held-out half-year and the model was scored once on 2009-2010 sales:
RMSE 0.0955 in logs and 76.1% of sales within 10%, ahead of OLS and of tuned boosting on RMSE though level with
CatBoost on hit rate, which we read as a variance and regime-shift effect rather than a structural win, pending a paired
test. The apparent compression by price quintile is mostly regression to the mean from binning on the realised price;
calibration should be assessed conditional on the prediction. `exp` of the fit targets the conditional median, so
dollar aggregates need a smearing correction."

## 11. Hands-on exercise (do this yourself)
Open `exercises/ex02_ridge.py` and implement the three functions marked `TODO` with numpy only, **without looking at
sklearn's source**:
1. `ridge_closed_form(X, y, alpha)` - `(X'X + alpha I)^-1 X'y` via `np.linalg.solve`, no intercept
2. `ridge_with_intercept(X, y, alpha)` - centre `X` and `y`, solve, recover the unpenalised intercept
3. `rmse_log_price(actual_price, predicted_price)` - the project's headline metric from dollar prices

Then run `python exercises/check.py 02`. It compares your answers on 50 random cases with
`sklearn.linear_model.Ridge(fit_intercept=False)`, with `Ridge()` (intercept handled by centring) and with
`finintel.re.valuation.metrics`; every fifth case has more columns than rows, where OLS does not exist but ridge does.

Stretch: (a) implement ridge via the SVD and plot `df(alpha)` for the Ames one-hot training matrix over the project's
alpha grid; (b) run a paired bootstrap (resample the 862 test sales, 2,000 times) of the difference in squared log
errors between ridge and CatBoost and report a 95% interval: is "ridge won" statistically supported? (c) recompute the
residual table binned on the *predicted* price and compare it with the table in section 5.
