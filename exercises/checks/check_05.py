"""Checker for exercise 05 (AR(2) forecasting and the Diebold-Mariano test)."""
import importlib

import numpy as np


def _simulate_ar2(rng, n):
    """A stationary AR(2) with random coefficients (rejection-sampled inside the stationarity triangle)."""
    while True:
        p1, p2 = rng.uniform(-1.5, 1.5), rng.uniform(-0.9, 0.9)
        if p1 + p2 < 0.97 and p2 - p1 < 0.97:
            break
    c, s = rng.uniform(-0.01, 0.01), rng.uniform(0.001, 0.02)
    x = np.zeros(n + 100)
    e = rng.normal(0, s, n + 100)
    for t in range(2, n + 100):
        x[t] = c + p1 * x[t - 1] + p2 * x[t - 2] + e[t]
    return x[100:]  # drop the burn-in


def _ref_forecast_sum(c, p1, p2, x1, x2, h):
    s = 0.0
    for _ in range(h):
        nxt = c + p1 * x1 + p2 * x2
        s += nxt
        x1, x2 = nxt, x1
    return s


def check():
    from statsmodels.tsa.ar_model import AutoReg

    from finintel.re.forecast import _dm
    ex = importlib.import_module("ex05_ar_forecast")
    rng = np.random.default_rng(5)
    ok, n = {}, {}

    # (a) OLS AR(2) vs statsmodels AutoReg(lags=2, trend="c") on 50 simulated series
    key = "fit_ar2_vs_statsmodels"
    ok[key], n[key] = 0, 50
    worst = 0.0
    for _ in range(n[key]):
        r = _simulate_ar2(rng, int(rng.integers(60, 500)))
        ref = AutoReg(r, lags=2, trend="c").fit().params
        mine = np.asarray(ex.fit_ar2(r), float)
        d = float(np.abs(mine - ref).max()) if mine.shape == (3,) else np.inf
        worst = max(worst, d)
        ok[key] += bool(d < 1e-8)

    # (b) iterated cumulative forecast vs a direct reference loop
    key = "forecast_sum"
    ok[key], n[key] = 0, 300
    for _ in range(n[key]):
        c, p1, p2 = rng.uniform(-0.01, 0.01), rng.uniform(-1.2, 1.2), rng.uniform(-0.6, 0.6)
        x1, x2, h = rng.normal(0, 0.01), rng.normal(0, 0.01), int(rng.integers(1, 37))
        ok[key] += bool(np.isclose(ex.forecast_sum(c, p1, p2, x1, x2, h), _ref_forecast_sum(c, p1, p2, x1, x2, h),
                                   rtol=1e-10, atol=1e-14))

    # (c) Diebold-Mariano vs finintel.re.forecast._dm on random (serially correlated) errors
    key = "dm_test_vs_finintel"
    ok[key], n[key] = 0, 200
    for _ in range(n[key]):
        size, h = int(rng.integers(30, 300)), int(rng.choice([1, 2, 3, 6, 12, 24]))
        u = rng.normal(size=(size + h, 2))
        k = np.ones(h)                                  # MA(h-1) errors, like overlapping h-step forecast errors
        e1 = np.convolve(u[:, 0], k, "valid")[:size] * rng.uniform(0.5, 1.5)
        e2 = 0.6 * e1 + np.convolve(u[:, 1], k, "valid")[:size] * rng.uniform(0.5, 1.5)
        ref = _dm(e1, e2, h)
        stat, p = ex.dm_test(e1, e2, h)
        ok[key] += bool(np.isclose(stat, ref["dm_stat"], rtol=1e-9, atol=1e-12) and np.isclose(p, ref["p_value"], rtol=1e-7, atol=1e-12))

    for k, v in ok.items():
        extra = f"  (max abs parameter difference {worst:.2e}, tolerance 1e-8)" if k == "fit_ar2_vs_statsmodels" else ""
        print(f"{k:24s} {int(v)}/{n[k]} {'PASS' if v == n[k] else 'FAIL'}{extra}")
    return all(v == n[k] for k, v in ok.items())
