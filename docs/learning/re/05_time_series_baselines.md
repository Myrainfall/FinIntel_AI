# Learning module RE-05: Time-series baselines for house-price forecasting

Code: `finintel/re/forecast.py` (experiment), `finintel/re/validation_fc.py` (validation) · Tests: `tests/test_re_forecast.py`
· Run: `python -m finintel.re.forecast` · Results: `artifacts/re/forecast_results.json` · Validation: `docs/models/VR_RE-FC-001.md`
· Exercise: `exercises/ex05_ar_forecast.py` (check with `python exercises/check.py 05`)

This is a personal portfolio project, not production work. The data are the **S&P CoreLogic Case-Shiller 20-city
seasonally adjusted home price indices: REAL public data** (datahub.io mirror, ODC-PDDL-1.0; see `data/re/DATA_CARD.md`).
Every result number below is quoted from `artifacts/re/forecast_results.json` or `docs/models/VR_RE-FC-001.md`
(rounded for readability; the JSON holds full precision). A few illustrative numbers were obtained by running the
repository code for this module (counts from `artifacts/re/forecast_predictions.csv.gz`, fitted parameters for two
metros); they are labelled **[run]**. My own arithmetic on quoted numbers is labelled **[arith]**.

## 1. The business problem
An asset manager with residential or commercial real estate needs forecasts of house prices, rents, vacancy and cap
rates: to set scenario inputs for DCF valuations (module RE-01), to size hold/sell decisions, to stress portfolios and to
report expected returns. The first question is never "which deep network?" but **"how much better than doing nothing
can any model do, and is the improvement real?"** That requires (i) honest baselines, (ii) an evaluation design that
reproduces what a forecaster could have known at each date, and (iii) a statistical test of the difference.

The experiment in `finintel/re/forecast.py` forecasts the change in the log Case-Shiller index of 20 US metros over
h = 1 and h = 12 months, monthly from January 2008 to the end of 2025, with seven models: random walk, drift, AR(2) and
damped-trend exponential smoothing per metro, LightGBM on lag features, an LSTM and a small Transformer. The headline:

| 12-month horizon (4,259 forecasts) | RMSE % | Skill vs random walk | DM p-value vs random walk |
|---|---|---|---|
| Random walk | 9.33 | 0.000 | - |
| AR(2) | 7.33 | +0.215 | 0.026 |
| Damped-trend ETS | 7.41 | +0.206 | 0.069 |
| LightGBM | 8.55 | +0.084 | 0.421 |
| LSTM | 8.93 | +0.043 | 0.700 |
| Transformer | 8.95 | +0.041 | 0.852 |

A two-parameter autoregression per metro beat gradient boosting and both neural networks at 12 months, and was the
only model significantly better than the random walk at the 5% level. This module teaches why, and how to run such a
comparison yourself without fooling yourself.

**Credit-risk map.** You already do this. A macro "satellite" model that forecasts a portfolio default rate from GDP,
unemployment and rates for IFRS 9 / CCAR is a time-series forecast with exogenous drivers; the AR term on the logit
default rate is the same AR(p) as here. Point-in-time vs through-the-cycle PD is the distinction between a forecast
that follows recent momentum and one anchored on the long-run mean; an AR forecast moves from the former to the latter
as the horizon grows (section 2.3). Out-of-time backtesting of PD models is the rolling-origin design of section 2.5,
and the overlapping 12-month default windows of a monthly PD backtest create exactly the serial correlation that the
Newey-West correction of section 2.7 handles.

## 2. The mathematical theory

### 2.1 Target, random walk and drift
Let `I_{c,t}` be the seasonally adjusted index of metro c in month t and `L_{c,t} = log I_{c,t}`. The target is the
h-month log change `y_h(c,t) = L_{c,t+h} - L_{c,t}` (about the percentage change; RMSE is reported in log points x 100).
The one-month change is `r_{c,t} = L_{c,t} - L_{c,t-1}`, so `y_h(c,t) = r_{c,t+1} + ... + r_{c,t+h}`.

* **Random walk (RW)**: `L_t = L_{t-1} + e_t` with E[e] = 0, so the best forecast of the change is **0** at every horizon.
  It is the benchmark for asset prices: if prices were informationally efficient nothing would beat it.
* **Drift**: the change over the last 12 months, scaled: forecast `r_12m / 12` for h = 1 and `r_12m` for h = 12.
  This is momentum extrapolation (a random walk with a locally estimated drift).
* **Skill** of model m: `1 - RMSE_m / RMSE_RW`. Positive = better than doing nothing. Because the RW forecast is 0,
  `RMSE_RW = sqrt(mean(y^2))`, the root mean square of the realised change.

### 2.2 Stationarity, and why we model log changes
A process is (weakly) stationary if its mean, variance and autocovariances `gamma_k = Cov(x_t, x_{t-k})` do not depend
on t. Estimation theory for AR models (consistency, asymptotic normality of OLS, the forecast error variance) assumes
it. Price **levels** are not stationary: they trend and their variance grows with time (a unit root). Regressing one
trending level on another produces spurious regressions with high R^2 and meaningless t-statistics. Three transformations:
* **log** turns multiplicative growth into additive and stabilises the variance (a 1% move is the same size at index 100
  and at 300);
* **first difference** of the log removes the unit root: `r_t` is plausibly stationary, with mean = long-run growth;
* **seasonal adjustment** (the project uses the SA series, `case_shiller(sa=True)`) removes the spring/summer pattern;
  on the non-adjusted series you would need seasonal dummies, a seasonal lag or 12-month differences.

Stationary does not mean constant: house-price growth has long cycles (2008-2011 crash, 2020-2022 boom), so even the
log change is at best stationary over long samples. This is the root of the regime results in section 7.

### 2.3 AR(p): estimation, stationarity, multi-step forecasts, mean reversion
**Model.** `r_t = c + phi_1 r_{t-1} + ... + phi_p r_{t-p} + e_t`, e_t white noise with variance sigma^2. The project
uses p = 2 per metro: `AutoReg(r, lags=2, trend="c")`.

**Stationarity condition.** Write `Phi(z) = 1 - phi_1 z - ... - phi_p z^p`. The AR(p) is stationary iff all roots of
Phi(z) lie outside the unit circle (equivalently, all eigenvalues of the companion matrix below lie inside it). For
p = 2 this is the triangle `phi_1 + phi_2 < 1`, `phi_2 - phi_1 < 1`, `|phi_2| < 1`. Then the unconditional mean is
`mu = c / (1 - phi_1 - phi_2)`.

**Estimation.**
* *Conditional OLS* (what statsmodels `AutoReg` does): treat r_0, r_1 as fixed and regress r_t on [1, r_{t-1}, r_{t-2}]
  for t = 2..n-1. This is ordinary least squares, `beta_hat = (X'X)^{-1} X'y`, consistent and asymptotically normal under
  stationarity; it is the Gaussian MLE conditional on the first p observations. It can return a non-stationary estimate.
* *Yule-Walker*: multiply the model by r_{t-k} and take expectations to get `gamma_k = phi_1 gamma_{k-1} + phi_2 gamma_{k-2}`
  for k = 1, 2; replace gamma by sample autocovariances and solve the 2x2 Toeplitz system. It always yields a
  stationary estimate but is more biased in small samples and near a unit root. OLS and Yule-Walker are
  asymptotically equivalent; with ~400 monthly observations per metro the difference is second order, except for
  highly persistent series.

**Iterated multi-step forecast.** Let `x_hat_{t+k}` be the forecast of r_{t+k} made at t. Then
`x_hat_{t+1} = c + phi_1 r_t + phi_2 r_{t-1}`, `x_hat_{t+2} = c + phi_1 x_hat_{t+1} + phi_2 r_t`, ... (each forecast
replaces the unknown future value), and the forecast of the h-month change is the sum `x_hat_{t+1} + ... + x_hat_{t+h}`.
This is exactly the loop in `stat_forecasts` (section 4). It is optimal under squared loss *if the model is correct*.
The alternative, *direct* forecasting, regresses y_h directly on information at t (LightGBM and the neural nets here do
this); it is more robust to misspecification but uses fewer usable training targets (section 2.5).

**Why forecasts revert to the mean.** Put `z_t = (r_t - mu, r_{t-1} - mu)'` and companion matrix
`A = [[phi_1, phi_2], [1, 0]]`. Then `x_hat_{t+k} - mu = e_1' A^k z_t` and, with stationarity (spectral radius of A < 1),
`A^k -> 0` geometrically. So the monthly forecast decays to mu, and the cumulative forecast is
`sum_{k=1..h} x_hat_{t+k} = h mu + e_1' A (I - A^h)(I - A)^{-1} z_t`:
**h times long-run growth plus a bounded momentum correction**. At short horizons the momentum term dominates (point in
time); at long horizons the h mu term dominates (through the cycle). The speed is set by the largest root modulus of A.

**Forecast errors overlap.** With MA(infinity) weights psi_i of the AR model, the h-step cumulative error is
`sum_{j=1..h} (psi_0 + ... + psi_{h-j}) e_{t+j}`: a combination of h future shocks. Errors of forecasts made one month
apart share h - 1 shocks, so the series of h-step errors is serially correlated up to lag h - 1 even for a correct model.

**[run] What the fitted model looks like.** Running `AutoReg(lags=2, trend="c")` the way `stat_forecasts` does for the
2025 refit (data to December 2024) gives for NY-New York `c = 0.000371, phi_1 = 0.638, phi_2 = 0.256`, root moduli of
Phi(z) 3.58 and 1.09 (stationary but persistent), `mu = 0.00348` per month; for AZ-Phoenix `phi_1 = 0.954,
phi_2 = -0.0004`, smallest root modulus 1.048, very close to a unit root. **[arith]** For New York `phi_1 + phi_2 = 0.893`
and `12 mu = 0.0417`, i.e. about 4.2% long-run annual growth. Monthly house-price changes are strongly autocorrelated:
transactions are slow, prices are sticky, and the Case-Shiller index itself is a three-month moving average of
repeat-sales pairs, which adds mechanical autocorrelation. That persistence is what AR(2) exploits at h = 1.

### 2.4 Exponential smoothing and Holt's damped trend
Exponential smoothing models the log level L_t directly with unobserved components. Holt's **damped additive trend**
(ETS(A,Ad,N)) has a level l_t and a trend b_t with parameters alpha, beta in [0, 1] and damping phi in (0, 1]:

```
level   l_t = alpha y_t + (1 - alpha)(l_{t-1} + phi b_{t-1})
trend   b_t = beta (l_t - l_{t-1}) + (1 - beta) phi b_{t-1}
h-step  y_hat_{t+h|t} = l_t + (phi + phi^2 + ... + phi^h) b_t
```
With phi = 1 this is Holt's linear trend (forecasts grow linearly forever); with phi < 1 the trend contribution
converges to `l_t + phi b_t / (1 - phi)`: the forecast flattens, which empirically beats undamped trends in forecasting
competitions (Gardner and McKenzie). Parameters are estimated by minimising the in-sample one-step squared errors.
statsmodels restricts `beta <= alpha`. **[run]** For the 2025 refit, NY-New York gave `alpha = beta = 0.911, phi = 0.927`
and AZ-Phoenix `alpha = beta = 0.979, phi = 0.962`: beta sits on the `beta <= alpha` bound in both, a sign that the
data want the trend to follow the latest change almost one-for-one. **[arith]** With phi = 0.927 the 12-month trend
multiplier `phi + ... + phi^12` is 7.59, not 12.

**ARIMA relations.** Simple exponential smoothing is equivalent to ARIMA(0,1,1); Holt's linear trend to ARIMA(0,2,2);
the damped trend to ARIMA(1,1,2). The AR(2) on log changes with a constant is ARIMA(2,1,0) with drift on the log level.
So both statistical baselines are low-order ARIMA models of the log index: one parametrised through differences, the
other through smoothed states. Their results are close throughout (section 7), as you would expect.

### 2.5 Evaluation design: rolling origin, expanding window, annual refits
A forecast evaluation must reproduce what was knowable at the forecast origin. The design (fixed in the module docstring
before results were produced):
* **Origins**: each month-start from January 2008 to December 2025, for all 20 metros.
* **Refit**: every January, each model is re-estimated on all data up to December of the previous year (`fit_end`);
  the window is **expanding** (starts 1990). Within the year the parameters are frozen and only the states are updated
  with new observations, as a model frozen at its annual recalibration would behave in production.
* **Fixed hyperparameters** (no tuning on the test period); neural nets averaged over seeds (0, 1, 2).

**Why random K-fold is invalid.** K-fold assumes exchangeable observations. In a time series (i) a fold that trains on
2010 and tests on 2008 uses the future; (ii) neighbouring months are strongly correlated, so a random test month has its
twin in the training set and the error is optimistic; (iii) 12-month targets of adjacent origins overlap by 11 months,
so the training set literally contains most of the test target; (iv) the data-generating process drifts, and the only
question that matters is performance on a *later* period. K-fold answers none of this.

**Look-ahead leakage** comes in three forms here:
1. *Targets that end after the refit date.* A training row dated t with horizon h has target `L_{t+h} - L_t`. If
   `t <= fit_end < t + h` the target uses data after fit_end. The code keeps only rows with `date + h <= fit_end`,
   so for h = 12 the last usable training row is 12 months before the refit (tested in
   `test_training_rows_end_before_refit_date`).
2. *Release lags of features.* CPI for month t is published around mid-month t+1, so the panel uses
   `cpi_yoy.shift(1)`. Scalers are fitted on the training window only.
3. *Publication lag of the target series.* Case-Shiller is published with about a two-month lag; the design treats
   "origin t" as "data through t are known". This is **not** simulated (finding FC-F4): in real time the forecaster
   sits two months later and real-time accuracy will be lower.

### 2.6 Metrics
* **RMSE** in log points x 100 (penalises large misses; the loss behind the DM test), **MAE** in the JSON as well.
* **Skill vs random walk** `1 - RMSE/RMSE_RW` (section 2.1).
* **Directional accuracy**: share of forecasts whose sign matches the realised change (`np.sign(pred) == np.sign(y)`);
  undefined for the random walk, which predicts 0. With prices that rose in most months it must be read against the
  base rate of rises, not 50%.
* **Identical evaluation set**: rows where any model's forecast is missing are dropped for *all* models
  (`F.dropna(subset=[f"y{h}", *cols])`), so models are compared on the same forecasts.

### 2.7 Diebold-Mariano test with Newey-West variance
For two forecasts with errors e1_t, e2_t and squared loss, the loss differential is `d_t = e1_t^2 - e2_t^2`.
H0: E[d_t] = 0 (equal predictive accuracy). Under covariance-stationarity of d,
`DM = dbar / sqrt(LRV_hat / n) -> N(0, 1)`, where LRV = sum over all k of gamma_d(k) is the long-run variance
(2 pi times the spectral density of d at frequency 0). A negative DM means forecast 1 has the lower loss.

Because h-step errors are serially correlated up to lag h - 1 (section 2.3), the project estimates LRV with a
**Newey-West / Bartlett** estimator truncated at h - 1 lags:
`LRV_hat = gamma_0 + 2 sum_{k=1..h-1} (1 - k/h) gamma_k`. The Bartlett weights keep the estimator non-negative
(with the usual 1/n divisor) and downweight noisy high-order autocovariances. For h = 1 it reduces to the ordinary
variance of d.

**Why errors were averaged across the 20 metros per date.** On a given date the 20 metro errors share the national
shock (rates, credit, the pandemic), so they are strongly cross-correlated. Treating 4,259 forecasts as independent
would understate the variance by a large factor and make everything "significant". The code first averages the errors
across metros per date and runs the DM test on that single time series: **[run]** 214 dates at h = 1 and 213 at
h = 12 (one of them with 19 metros). Note what this tests: the squared error of the *cross-sectionally averaged*
forecast error, i.e. accuracy for the equal-weighted 20-metro average, not the average metro-level squared error
(metro errors of opposite sign cancel). Effective sample size is far below the forecast count (finding FC-F5):
**[arith]** 18 test years mean only about 18 non-overlapping 12-month outcomes per metro.

Refinements not implemented: the Harvey-Leybourne-Newbold small-sample correction (multiply DM by
`sqrt((n + 1 - 2h + h(h-1)/n)/n)` and use t_{n-1}); **[arith]** for AR(2) at h = 12 with n = 213 that would turn
DM = -2.233 into -2.11 with p about 0.036, still significant at 5%. And Giacomini-White, which tests forecasting
*methods* including estimation uncertainty from refitting; DM as used here compares the forecasts themselves.

### 2.8 Why AR(2) beat LightGBM, LSTM and Transformer at 12 months here
1. **Signal-to-noise and sample size.** The predictable part of a 12-month change is small relative to the shocks, and
   there are few independent 12-month outcomes (section 2.7). Flexible models fit noise and regime-specific patterns.
2. **Mean reversion is built in.** AR(2) cumulative forecasts are `h mu` plus a decaying momentum term (section 2.3): a
   structural shrinkage towards long-run growth. The global ML models learn the momentum mapping that worked in their
   training data, including boom-period momentum, and extrapolate it through turning points (FC-F2: the Transformer had
   the best 12-month RMSE in the pandemic boom, 5.91, and the worst in the rate shock, 11.89 against 4.18 for the
   random walk).
3. **Information gap of direct 12-month training.** The leakage rule removes the last 12 months before each refit from
   the 12-month training targets; the sequence models' joint head requires `date + 12 <= fit_end` even for their
   1-month output. AR(2) is estimated on one-step changes, so it uses data right up to fit_end and is iterated.
   In a fast-turning market the most recent year is the most informative one.
4. **Per-metro vs global.** AR(2) has 3 parameters per metro and cannot borrow spurious structure from other metros.
5. At **h = 1** the picture is different: AR(2) 0.517, LightGBM 0.518, ETS 0.520, Transformer 0.540 (RMSE %), all with
   DM p reported as 0.0 vs the random walk. Short-horizon momentum is easy to learn; the hard part is the 12-month
   turning point.

## 3. The algorithm step by step
1. **Panel**: load SA Case-Shiller, keep the 20 metros (drop composites), from 1990; `L = log index`, `r = diff(L)`;
   macro: 10-year yield, its 12-month change, CPI inflation lagged one month; equal-weighted market return.
2. **Tabular frame**: one row per (metro, month) with 12 lags of r, 3- and 12-month sums, 12-month volatility, market
   factors, macro, metro id, and targets `y1, y12 = L.shift(-h) - L`.
3. **For each test year** 2008..2025: `fit_end` = previous December; origins = the 12 month-starts of the year.
4. **Benchmarks**: RW = 0; drift = `r_12m/12` (h = 1), `r_12m` (h = 12).
5. **LightGBM** per horizon on rows with complete features and `date + h <= fit_end`.
6. **Per metro** (at least 60 observed months before fit_end): fit AR(2) on r and damped ETS on L up to fit_end; at each
   origin update the ETS states with the new observations, read the latest two r values, iterate the forecasts.
7. **Sequence models**: rows whose 24-month window is complete, targets fully observed by fit_end; 3 seeds averaged.
8. **Save** the year's forecasts (resumable cache), then concatenate all years.
9. **Evaluate** on the identical set: RMSE, MAE, skill, direction; DM vs RW on per-date cross-sectional mean errors; RMSE
   by period.
10. **Validate** (`python -m finintel.re.validation_fc`): per-metro win rates, regime table, findings.

## 4. The Python code, line by line (key parts)

### 4.1 The panel and the targets
```python
cs = case_shiller(sa=True).loc["1990-01-01":]
cs = cs[[c for c in cs.columns if not c.startswith(("Composite", "National"))]]  # the 20 metros only
L = np.log(cs)
r = L.diff()
m = macro().reindex(cs.index)
mkt = r.mean(axis=1)  # equal-weighted 20-city market return (cross-sectional factor)
return {"L": L, "r": r, "ust": m.ust10y, "dust12": m.ust10y.diff(12), "cpi": m.cpi_yoy.shift(1), "mkt": mkt, ...}
```
Seasonally adjusted, log, differenced (section 2.2). `cpi_yoy.shift(1)` is the CPI release lag. The market factor is
the same-month average of all 20 metros: fine at an origin t (all are known at t), but note it is a contemporaneous
cross-sectional feature, so it would leak if any metro's month-t value were published later than another's.
```python
for h in HORIZONS:
    f[f"y{h}"] = L.shift(-h) - L
```
`shift(-h)` looks **forward**: the row dated t holds `L_{t+h} - L_t`. Features use `r.shift(k)` with k >= 0, which looks
backward. `test_targets_are_future_changes_and_features_are_past` pins both directions for 2015-06.

### 4.2 The statistical baselines (`stat_forecasts`)
```python
r = P["r"][city].loc[:fit_end].dropna()
L = P["L"][city].loc[:fit_end].dropna()
ar = AutoReg(r.to_numpy(), lags=2, trend="c").fit()
ets = ExponentialSmoothing(L.to_numpy(), trend="add", damped_trend=True).fit()
```
Both models see data only up to `fit_end` (inclusive: one-step targets inside the window end by fit_end, so no
leakage). `AutoReg` is conditional OLS on [1, r_{t-1}, r_{t-2}]; the ETS is fitted to the **log level**, not to changes.
`.dropna()` removes leading NaN (Dallas starts in 2000) but would silently join the two sides of an internal gap:
check for gaps before fitting.
```python
c0, phi1, phi2 = ar.params
alpha, beta, phi = ets.params["smoothing_level"], ets.params["smoothing_trend"], ets.params["damping_trend"]
```
The parameters are extracted once per year and then **frozen**.
```python
lvl, tr = ets.level[-1], ets.trend[-1]
t_prev = L.index[-1]
for o in origins:
    for t in full_L.loc[t_prev:o].index[1:]:   # ETS state update with observations after the fit window
        y = full_L.loc[t]
        new_lvl = alpha * y + (1 - alpha) * (lvl + phi * tr)
        tr = beta * (new_lvl - lvl) + (1 - beta) * phi * tr
        lvl = new_lvl
    t_prev = o
```
This is the ETS filter of section 2.4, written out by hand so that the *states* follow the new data month by month
while the *parameters* stay at their January values. `index[1:]` skips `t_prev`, which was already absorbed. Note
the order: the trend update uses the old level `lvl` before it is overwritten.
```python
    for h in HORIZONS:
        damp = sum(phi ** k for k in range(1, h + 1))
        out["ets_damped"][(o, h)] = lvl + damp * tr - full_L.loc[o]
```
The damped h-step forecast `l + (phi + ... + phi^h) b`, converted to a change by subtracting the **observed** log
level at the origin. So the ETS change forecast includes `l_t - L_t`, the gap between the smoothed and observed level
(small here because alpha is close to 1).
```python
        x1, x2, s = full_r.loc[o], full_r.shift(1).loc[o], 0.0
        for _ in range(h):
            nxt = c0 + phi1 * x1 + phi2 * x2
            s += nxt
            x1, x2 = nxt, x1
        out["ar2"][(o, h)] = s
```
The iterated AR(2) forecast. `x1 = r_o` and `x2 = r_{o-1}` are the latest two observed changes at the origin (data
after fit_end are used as *inputs*, never to re-estimate). Each step's forecast becomes the newest lag; `s` accumulates
the h one-step forecasts into the h-month change. This is part (b) of the exercise.

### 4.3 The rolling-origin loop (`run`)
```python
complete = d[SEQ_FEATS].notna().all(axis=1).astype(int)
valid_seq = complete.groupby(d.city_name).transform(lambda x: x.rolling(WINDOW).sum()) == WINDOW
```
A row is usable by the sequence models only if all 24 rows of its window (same metro) have every sequence feature
observed: a rolling count of complete rows must equal WINDOW. This is the fix for the NaN-window bug (section 8).
```python
fit_end = pd.Timestamp(f"{yr - 1}-12-01")
origins = [o for o in pd.date_range(f"{yr}-01-01", f"{yr}-12-01", freq="MS") if o <= P["dates"][-1]]
...
base_tr = d[(d.date <= fit_end) & d[FEATS].notna().all(axis=1)]
...
part["drift_1"], part["drift_12"] = part.r_12m / 12, part.r_12m
...
tr = base_tr[base_tr.date + pd.DateOffset(months=h) <= fit_end].dropna(subset=[f"y{h}"])
```
Annual refit at the previous December; expanding window (no lower date bound). The last line is the target-leakage
guard of section 2.5: a training row's target must end on or before fit_end.
```python
if P["L"][c].loc[:fit_end].notna().sum() < 60:
    continue
```
Per-metro statistical models need at least five years of history; otherwise the metro gets NaN (and then drops out of
the identical evaluation set).
```python
tr_rows = d[(d.date + pd.DateOffset(months=12) <= fit_end) & valid_seq & d.y1.notna() & d.y12.notna()]
ok_seq = valid_seq.to_numpy()[te_all.row.to_numpy()]
```
Sequence-model training rows: complete window and **both** targets observed by fit_end (the joint two-output head,
section 2.8 point 3). At test time only rows with a complete window get a prediction; the rest stay NaN.

### 4.4 Evaluation and the DM test
```python
G = F.dropna(subset=[f"y{h}", *cols])           # identical evaluation set for every model
y = G[f"y{h}"].to_numpy()
rw_rmse = float(np.sqrt(np.mean(y ** 2)))
...
"skill_vs_rw": float(1 - np.sqrt(np.mean(e ** 2)) / rw_rmse),
"direction_acc": float(np.mean(np.sign(G[f"{m}_{h}"]) == np.sign(y))) if m != "rw" else None}
```
`rw_rmse` is computed from y alone because the random-walk forecast is zero.
```python
by_o = G.assign(e=e, e0=-y).groupby("date")[["e", "e0"]].mean()
out["vs_random_walk_dm"].setdefault(f"h{h}", {})[m] = _dm(by_o.e.to_numpy(), by_o.e0.to_numpy(), h)
```
`e0 = -y` is the random-walk error (0 - y). Errors are averaged over metros **per date** before the test (section 2.7).
```python
def _dm(e1: np.ndarray, e2: np.ndarray, h: int) -> dict:
    dlt = e1 ** 2 - e2 ** 2
    n = len(dlt)
    g = [np.mean((dlt[k:] - dlt.mean()) * (dlt[: n - k] - dlt.mean())) for k in range(h)]
    var = (g[0] + 2 * sum((1 - k / h) * g[k] for k in range(1, h))) / n
    stat = dlt.mean() / math.sqrt(max(var, 1e-18))
    from scipy.stats import norm
    return {"dm_stat": float(stat), "p_value": float(2 * (1 - norm.cdf(abs(stat))))}
```
Line by line: the squared-loss differential; autocovariances at lags 0..h-1 around the full-sample mean (note
`np.mean` divides by n - k, not the textbook n; the difference is negligible for n of about 213 and k <= 11, but your
exercise must replicate it); Bartlett weights `1 - k/h`; divide the long-run variance by n to get the variance of the
mean; floor at 1e-18 against a zero or negative estimate; two-sided normal p-value. `2 * (1 - norm.cdf(x))` underflows
to exactly 0 for |x| above about 8.3, which is why the JSON reports `p_value: 0.0` at h = 1 (DM between -8.7 and
-9.4). `2 * norm.sf(x)` would give the tiny positive number.

## 5. Input data and expected output
**Input.** `data/raw/case_shiller_20city_sa.csv` (20 metros, monthly, the data card gives 1987-01 to 2026-09), the
10-year Treasury yield and CPI (datahub mirrors of FRED/H.15 and BLS). Missing cells: mostly before 1991; **[run]** in
the 1990+ panel Detroit and Atlanta start in 1991, Dallas in 2000, and Detroit has no September 2026 value; the CPI
file has no October 2025 value (the month the US federal government shutdown interrupted statistical releases; check
the source before relying on that explanation).

**Output.** `artifacts/re/forecast_predictions.csv.gz` (one row per metro and origin, all model forecasts) and
`artifacts/re/forecast_results.json`: `overall` (n, RMSE, MAE, skill, direction per model and horizon), `by_period`,
`vs_random_walk_dm`, `design` and `runtime_seconds` (1991.7 for the full run).

**[run]** The predictions file has 4,320 rows (**[arith]** 216 origins x 20 metros). The evaluation sets are smaller:
* h = 1, n = 4,280: the neural nets have no forecast for November and December 2025 (40 rows), because the missing
  October 2025 CPI makes those 24-month windows incomplete; dates run January 2008 to October 2025.
* h = 12, n = 4,259: the 12-month target is unobserved for origins after September 2025 and for Detroit at
  September 2025 (61 missing targets).

Overall results (RMSE in %):

| Model | 1m RMSE | 1m skill | 1m direction | 12m RMSE | 12m skill | 12m direction | 12m DM stat (p) vs RW |
|---|---|---|---|---|---|---|---|
| Random walk | 1.016 | 0.000 | - | 9.33 | 0.000 | - | - |
| Drift | 0.772 | 0.240 | 0.790 | 9.15 | 0.019 | 0.823 | -0.42 (0.671) |
| AR(2) | 0.517 | 0.491 | 0.856 | 7.33 | 0.215 | 0.827 | -2.23 (0.026) |
| Damped ETS | 0.520 | 0.489 | 0.854 | 7.41 | 0.206 | 0.810 | -1.82 (0.069) |
| LightGBM | 0.518 | 0.491 | 0.865 | 8.55 | 0.084 | 0.807 | -0.81 (0.421) |
| LSTM | 0.641 | 0.369 | 0.851 | 8.93 | 0.043 | 0.730 | -0.39 (0.700) |
| Transformer | 0.540 | 0.468 | 0.862 | 8.95 | 0.041 | 0.760 | -0.19 (0.852) |

**[arith]** AR(2)'s 12-month skill of 0.215 means its RMSE is 21.5% below the random walk's. At h = 1 every model
beats the random walk with DM statistics between -4.36 (drift) and -9.44 (LSTM).

12-month RMSE (%) by period (from `by_period`):

| Period | n | RW | Drift | AR(2) | ETS | LightGBM | LSTM | Transformer |
|---|---|---|---|---|---|---|---|---|
| 2008-2011 crash | 960 | 10.68 | 12.90 | 10.75 | **10.14** | 13.79 | 14.05 | 11.81 |
| 2012-2019 recovery | 1920 | 7.62 | 5.74 | **4.15** | 4.66 | 5.60 | 6.51 | 6.28 |
| 2020-2022 pandemic boom | 600 | 15.06 | 13.26 | 10.77 | 11.14 | 7.97 | 8.20 | **5.91** |
| 2022-2025 rate shock | 779 | **4.18** | 6.01 | 4.38 | 4.94 | 6.26 | 6.00 | 11.89 |

Read it as a forecaster would:
* **Crash**: nothing beats the random walk convincingly; damped ETS is the only model below it. Drift and the
  ML models extrapolated the decline (or the preceding boom) and overshot.
* **Recovery**: a long, steady upswing; AR(2) is best (4.15 vs 7.62): persistence plus mean growth is exactly right.
* **Pandemic boom**: momentum regime; the global ML models win, the Transformer most (5.91 vs AR(2) 10.77).
* **Rate shock**: momentum reversed; the random walk is best, AR(2) is close (**[arith]** 4.8% higher RMSE), and the
  Transformer's RMSE is **[arith]** 2.8 times the random walk's.

No model wins every regime; AR(2) is never far from the best and never catastrophic, which is why it wins overall. At
1 month the by-period table is much flatter (e.g. rate shock: AR(2) 0.396, LightGBM 0.409, random walk 0.595).

## 6. How to train it
```bash
python -m finintel.re.forecast --fast   # last 3 test years, one seed: a smoke test of the pipeline
python -m finintel.re.forecast          # full run, 18 refits x 7 models (1991.7 s last time); writes the artifacts
python -m finintel.re.validation_fc     # regenerates docs/models/VR_RE-FC-001.md from the artifacts (no refitting)
pytest tests/test_re_forecast.py        # alignment, leakage and DM guards
```
"Training" a baseline is cheap: AR(2) is one least-squares regression per metro and year; ETS is a three-parameter
numerical optimisation. What matters is *when* you train: once per year on data to fit_end, never on test-year data.
Each finished year is cached in `artifacts/re/forecast_parts/<year>.csv.gz` so that an interrupted run resumes.
**Delete that folder after any code change**, otherwise stale years are silently reloaded and you evaluate old
forecasts with new code.

For your own work (rents, vacancy, cap rates) the recipe transfers: pick the transformation that makes the series
stationary (log changes for rents and prices; first differences or logit for vacancy rates, which live in [0, 1];
differences in basis points for cap rates), fit AR(p) and damped ETS, and use them as the bar any richer model must clear.

## 7. How to evaluate it
* **Out-of-sample, rolling origin only.** Never in-sample fit statistics; never K-fold.
* **Against the random walk and drift**, with skill scores, on an identical evaluation set.
* **With a test**: DM with Newey-West (h - 1 lags), on a series whose observations are not cross-sectionally duplicated
  (per-date averages here). Report the statistic, not just "better".
* **By regime**: a single overall RMSE hides that the ranking flips between boom and turning point (section 5 tables).
* **Across units**: the validation report's per-metro win rate vs the random walk at 12 months: AR(2) 95%,
  ETS 95%, LightGBM 70%, LSTM 70%, drift 65%, Transformer 65% (**[arith]** AR(2) beats the random walk in 19 of 20 metros).
* **Directional accuracy** as a secondary metric, interpreted against the base rate.

## 8. How to debug it
* **Look-ahead bugs.** Symptom: an implausibly good model, especially at long horizons. Checks: for every training row
  assert `date + h <= fit_end`; recompute one forecast by hand from data truncated at the origin; shift all features by
  one extra month and see whether accuracy collapses (if it does, you may have been using information dated t+1).
  Remember release lags: CPI one month, Case-Shiller about two.
* **Misaligned targets.** `L.shift(-h) - L` (forward) vs `L - L.shift(h)` (backward) differ by sign of time; using the
  backward one as target makes it a feature (`r_12m`) and gives a near-perfect "forecast". Unit-test one row against
  hand-computed values, as `test_targets_are_future_changes_and_features_are_past` does. Also check that rows are
  sorted by date within each metro before any `shift` or `rolling`.
* **NaN windows (a real bug in this project).** Initially the sequence-model training rows were not checked for complete
  24-month windows, and a few training windows contained NaN (a window that reaches back over any missing cell does).
  One NaN is enough to poison everything: `Xtr.reshape(-1, Xtr.shape[-1]).mean(0)` becomes NaN for that feature, so
  that feature is NaN in every standardised training and test row; and a NaN in any mini-batch propagates through the
  loss and the gradient step to every weight. Result: *all* LSTM and Transformer predictions were NaN. The fix is the rolling window-completeness flag of section
  4.3 (`valid_seq`), used both to select training rows and to decide which test rows get a prediction. You can see it
  working in the artifact: the 40 missing neural forecasts in November-December 2025 are exactly the windows that
  include the missing October 2025 CPI. General rule: `assert np.isfinite(X).all()` before every fit; count NaN
  predictions per model and per date after every run.
* **Silent gaps.** `.dropna()` before `AutoReg` concatenates the two sides of an internal gap, creating a fake jump in
  the lag structure. Use `asfreq("MS")` and inspect `isna()` inside the sample.
* **Non-stationary inputs.** Fitting AR to log levels gives `phi_1 + phi_2` near 1 and forecasts that never revert;
  level macro features (yields) in tree models create relationships that only hold within the training range (trees
  cannot extrapolate). Difference them or use changes (`dust12`). Check the AR roots: a modulus close to 1 (Phoenix:
  1.048 **[run]**) means slow reversion and fragile long-horizon forecasts.
* **Seasonality.** Run everything on the NSA series by mistake and the AR(2) will chase the spring/summer cycle;
  symptom: residual autocorrelation at lag 12 and errors that depend on the calendar month. Use the SA series or
  model seasonality explicitly.
* **Parameters at bounds.** ETS `beta = alpha` (section 2.4) or `phi` at its upper bound means the optimiser is
  constrained; forecasts may be fine but parameter interpretation is not.
* **DM sanity.** The test in `tests/test_re_forecast.py` builds a clearly better forecast and expects DM < 0 with
  p < 0.01. If your own DM gives a negative variance or absurd values, check the lag count (h - 1) and the divisor.

## 9. How to validate it
The validation report `docs/models/VR_RE-FC-001.md` (generated by `finintel/re/validation_fc.py`; independence
SIMULATED, same author) recommends: *"Approve AR(2) / damped ETS as the baseline forecast for scenario inputs with
interval bands to be added; LightGBM, LSTM and Transformer as challengers only (no use) until they beat AR(2) out of
sample across regimes."* Findings:

| ID | Severity | Finding |
|---|---|---|
| FC-F1 | High | Deep learning adds no reliable 12-month skill (LSTM and Transformer DM p = 0.70 and 0.85; AR(2) best, 7.33% RMSE, p = 0.026). |
| FC-F2 | High | Regime instability of the Transformer: 12-month RMSE 5.9% in the pandemic boom, 11.9% in the rate shock (random walk 4.2%). |
| FC-F3 | Medium | No uncertainty quantification: point forecasts only; scenario use needs prediction intervals (quantile loss or conformal). |
| FC-F4 | Medium | Publication lag not simulated: Case-Shiller is released about two months late; real-time accuracy will be lower. |
| FC-F5 | Low | Small cross-section, overlapping targets: effective sample size far below the 4,259 forecast count. |
| FC-F6 | Medium | Validator independence is simulated. |

Monitoring in the report: after each monthly release, append realised errors and recompute rolling 24-month RMSE vs
the random walk; review if the baseline's rolling skill turns negative or a challenger's regime error exceeds 1.5x the
random walk. This is the same structure as a PD model's annual backtest with traffic-light triggers.

What a challenger would still ask: rerun with a two-month publication lag (FC-F4); add intervals and check their
coverage by regime (FC-F3); report the HLN-corrected DM and a metro-level (not only averaged) comparison; test AR(p)
with p chosen by information criterion inside each refit; and test a combination (the average of AR(2) and ETS), which
often beats both.

## 10. Explaining it to a PhD-level colleague
"We forecast h-month log changes of 20 Case-Shiller SA indices in a pseudo-out-of-sample design: annual refits on an
expanding window, frozen parameters within the year, monthly origins 2008-2025, training targets truncated at the refit
date. Baselines are per-metro AR(2) by conditional OLS, iterated to h, and damped Holt on the log level, which is an
ARIMA(1,1,2). At one month everything sensible halves the random-walk RMSE because Case-Shiller changes are highly
persistent, partly by construction (three-month moving average). At twelve months AR(2) gives 7.33 vs 9.33 RMSE with a
DM statistic of -2.23 (p = 0.026), using Newey-West with h - 1 lags on per-date cross-sectional mean errors to deal with
both the MA(h-1) overlap and the cross-metro correlation; the global LightGBM, LSTM and Transformer do not
significantly beat the random walk. The mechanism is bias-variance under regime change: the AR forecast is h mu plus a
geometrically decaying momentum term, a built-in shrinkage to long-run growth, while the flexible models learn
momentum that pays in the 2020-22 boom and fails in the 2022-25 reversal; the direct 12-month learners also lose the
last year of targets to the leakage rule. Caveats: the DM is on the averaged forecast's loss, has about 213 dependent
observations, ignores estimation uncertainty in the Giacomini-White sense, and the experiment does not impose the
two-month publication lag."

## 11. Hands-on exercise (do this yourself)
Open `exercises/ex05_ar_forecast.py` and implement the three functions marked `TODO` **without looking at
`finintel/re/forecast.py` and without statsmodels**:
1. `fit_ar2(r)` -> `(c, phi1, phi2)`: conditional OLS with numpy only (section 2.3). Mind the alignment: the regression
   sample is t = 2..n-1 and the design matrix rows are `[1, r_{t-1}, r_{t-2}]`.
2. `forecast_sum(c, phi1, phi2, x1, x2, h)`: the iterated cumulative h-month forecast, `x1 = r_t`, `x2 = r_{t-1}`.
3. `dm_test(e1, e2, h)` -> `(stat, p_value)`: Diebold-Mariano with Newey-West variance, h - 1 lags, Bartlett weights,
   autocovariances as means over the n - k available pairs, variance divided by n, floored at 1e-18, two-sided normal
   p-value (you may use `scipy.stats.norm` or `math.erfc`).

Then run `python exercises/check.py 05`. It compares (1) with statsmodels `AutoReg(lags=2, trend="c")` on 50 simulated
stationary AR(2) series (tolerance 1e-8), (2) with a direct reference loop on 300 random cases (h from 1 to 36), and
(3) with `finintel.re.forecast._dm` on 200 random pairs of serially correlated error series. It runs in a few seconds.

Stretch:
* Implement Yule-Walker for AR(2) and compare with your OLS estimates on a simulated series with `phi_1 + phi_2 = 0.98`.
  Which one is more biased, and which one can return a non-stationary estimate?
* Verify the closed form `h mu + e_1' A (I - A^h)(I - A)^{-1} z_t` of section 2.3 against `forecast_sum`, then plot the
  12-month forecast as a function of the latest change r_t for the New York parameters quoted in section 2.3.
* Simulate 20 correlated AR(2) "metros" with a common shock and two forecasts of equal true accuracy. Run DM on the
  pooled 20 x n errors as if independent, and on the per-date averages. How often does each reject at 5%?
* Add the Harvey-Leybourne-Newbold correction to `dm_test` and reproduce the [arith] figure in section 2.7.
