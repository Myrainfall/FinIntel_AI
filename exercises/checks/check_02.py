"""Checker for exercise 02 (ridge regression in closed form)."""
import importlib

import numpy as np


def check():
    from sklearn.linear_model import Ridge

    from finintel.re.valuation import metrics
    ex = importlib.import_module("ex02_ridge")
    rng = np.random.default_rng(2)
    ok = {"ridge_closed_form": 0, "ridge_with_intercept": 0, "rmse_log_price": 0}
    n_cases = 50
    for i in range(n_cases):
        n = int(rng.integers(15, 250))
        p = int(rng.integers(1, 40)) if i % 5 else int(n + rng.integers(1, 20))  # every 5th case: p > n (OLS impossible)
        alpha = float(10 ** rng.uniform(-3, 3))
        X = rng.normal(size=(n, p)) * rng.uniform(0.1, 10, p) + rng.normal(0, 5, p)   # unequal scales, non-zero means
        y = X @ rng.normal(size=p) + rng.uniform(-3, 3) + rng.normal(0, 1, n)

        w_ref = Ridge(alpha=alpha, fit_intercept=False).fit(X, y).coef_
        w = np.asarray(ex.ridge_closed_form(X, y, alpha), float)
        ok["ridge_closed_form"] += bool(w.shape == w_ref.shape and np.allclose(w, w_ref, rtol=1e-6, atol=1e-8))

        r = Ridge(alpha=alpha).fit(X, y)
        b, w2 = ex.ridge_with_intercept(X, y, alpha)
        w2 = np.asarray(w2, float)
        ok["ridge_with_intercept"] += bool(w2.shape == r.coef_.shape and np.allclose(w2, r.coef_, rtol=1e-6, atol=1e-8)
                                           and np.isclose(float(b), r.intercept_, rtol=1e-6, atol=1e-8))

        price = np.exp(rng.normal(12, 0.4, n))                     # Ames-like prices around $160k
        pred = price * np.exp(rng.normal(0, rng.uniform(0.02, 0.3), n))
        ref = metrics(np.log(price), np.log(pred))["rmse_log"]
        ok["rmse_log_price"] += bool(np.isclose(float(ex.rmse_log_price(price, pred)), ref, rtol=1e-10))
    for k, v in ok.items():
        print(f"{k:22s} {v}/{n_cases} {'PASS' if v == n_cases else 'FAIL'}")
    return all(v == n_cases for v in ok.values())
