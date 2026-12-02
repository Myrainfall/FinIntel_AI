"""Exercise RE-05 (docs/learning/re/05_time_series_baselines.md). Implement each TODO, then run:
    python exercises/check.py 05
Do not import finintel.re.forecast or statsmodels here - the point is to write the estimator, the forecast recursion
and the test yourself. numpy (and, for the p-value only, scipy.stats.norm or math.erfc) is all you need.
"""
import numpy as np


# (a) ------------------------------------------------------------------------------------------------ AR(2) by OLS
def fit_ar2(r: np.ndarray) -> tuple[float, float, float]:
    """Conditional least squares for r_t = c + phi1 r_{t-1} + phi2 r_{t-2} + e_t (section 2.3).

    r is a 1-D array of monthly log changes with no NaN. Use t = 2, ..., n-1 as the regression sample (the first two
    observations are conditioning values only), a design matrix [1, r_{t-1}, r_{t-2}] and numpy least squares.
    Return (c, phi1, phi2) as floats. Must match statsmodels AutoReg(r, lags=2, trend="c").fit().params to 1e-8.
    """
    raise NotImplementedError("TODO")


# (b) ---------------------------------------------------------------------------------------- iterated h-step forecast
def forecast_sum(c: float, phi1: float, phi2: float, x1: float, x2: float, h: int) -> float:
    """Forecast of the cumulative log change over the next h months (section 2.4).

    x1 is the latest observed monthly change r_t, x2 the one before it, r_{t-1}. Iterate the AR(2) recursion h times,
    feeding each forecast back in as the newest lag, and return the SUM of the h one-step forecasts
    (= forecast of log I_{t+h} - log I_t). This is what stat_forecasts() stores as out["ar2"][(origin, h)].
    """
    raise NotImplementedError("TODO")


# (c) ------------------------------------------------------------------------------------------- Diebold-Mariano test
def dm_test(e1: np.ndarray, e2: np.ndarray, h: int) -> tuple[float, float]:
    """Diebold-Mariano test of equal squared-error loss for forecast errors e1, e2 (same dates), horizon h (section 2.7).

    d_t = e1_t^2 - e2_t^2. Long-run variance of the mean of d by Newey-West with h-1 lags and Bartlett weights
    1 - k/h, where gamma_k is the MEAN (over the n-k available pairs) of (d_{t+k} - dbar)(d_t - dbar), exactly as in
    finintel.re.forecast._dm; divide the long-run variance by n; floor it at 1e-18. stat = dbar / sqrt(var).
    Two-sided p-value from the standard normal. Return (stat, p_value) as floats. Negative stat: e1 is better.
    """
    raise NotImplementedError("TODO")
