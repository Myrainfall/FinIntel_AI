"""Checker for exercise 04 (gradient boosting)."""
import importlib

import numpy as np


def check():
    from sklearn.ensemble import GradientBoostingRegressor

    from finintel.re.boosting import _negative_gradient
    ex = importlib.import_module("ex04_boosting")
    rng = np.random.default_rng(0)
    ok, n = {}, {}

    # (a) pseudo-residuals vs the tested engine, 100 random cases per loss
    for loss in ("squared", "absolute", "huber"):
        key = f"negative_gradient_{loss}"
        ok[key], n[key] = 0, 100
        for _ in range(100):
            size = int(rng.integers(1, 200))
            y, f = rng.normal(0, 1, size), rng.normal(0, 1, size)
            delta = float(rng.uniform(0.05, 2.0))
            ok[key] += np.allclose(ex.negative_gradient(loss, y, f, delta), _negative_gradient(loss, y, f, delta), rtol=0, atol=1e-12)
    ok["negative_gradient_unknown_loss"], n["negative_gradient_unknown_loss"] = 0, 1
    try:
        ex.negative_gradient("quantile", np.zeros(3), np.zeros(3), 1.0)
    except ValueError:
        ok["negative_gradient_unknown_loss"] = 1

    # (b) MiniGBM vs sklearn GradientBoostingRegressor(max_depth=3, random_state=0), continuous data, train + new rows
    key = "mini_gbm_vs_sklearn"
    ok[key], n[key] = 0, 8
    worst = 0.0
    for _ in range(n[key]):
        rows, p = int(rng.integers(150, 500)), int(rng.integers(2, 7))
        X = rng.normal(size=(rows, p))
        y = np.sin(2 * X[:, 0]) + X[:, 1] ** 2 - X[:, 0] * X[:, -1] + 0.3 * rng.normal(size=rows)
        X_new = rng.normal(size=(300, p))
        m_trees, lr = int(rng.integers(10, 80)), float(rng.uniform(0.03, 0.5))
        ref = GradientBoostingRegressor(n_estimators=m_trees, learning_rate=lr, max_depth=3, random_state=0).fit(X, y)
        mine = ex.MiniGBM(n_estimators=m_trees, learning_rate=lr, max_depth=3).fit(X, y)
        d = max(np.abs(mine.predict(X) - ref.predict(X)).max(), np.abs(mine.predict(X_new) - ref.predict(X_new)).max())
        worst = max(worst, float(d))
        ok[key] += bool(d < 1e-8)

    # (c) XGBoost closed forms, 500 random cases each
    for key in ("xgb_leaf_weight", "xgb_split_gain"):
        ok[key], n[key] = 0, 500
    for _ in range(500):
        size = int(rng.integers(1, 100))
        g = rng.normal(0, 1, size)
        h = rng.uniform(0.01, 0.25, size) if rng.random() < 0.5 else np.ones(size)  # logistic-like or squared-loss hessians
        lam = 0.0 if rng.random() < 0.2 else float(rng.uniform(0, 20))
        ok["xgb_leaf_weight"] += np.isclose(ex.xgb_leaf_weight(g, h, lam), -g.sum() / (h.sum() + lam), rtol=1e-10, atol=1e-12)
        GL, GR = rng.normal(0, 10, 2)
        HL, HR = rng.uniform(0.1, 50, 2)
        gamma = float(rng.uniform(0, 5))
        lam = max(lam, 1e-3)
        gain = 0.5 * (GL ** 2 / (HL + lam) + GR ** 2 / (HR + lam) - (GL + GR) ** 2 / (HL + HR + lam)) - gamma
        ok["xgb_split_gain"] += np.isclose(ex.xgb_split_gain(GL, HL, GR, HR, lam, gamma), gain, rtol=1e-10, atol=1e-12)

    for k, v in ok.items():
        extra = f"  (max abs prediction difference {worst:.2e}, tolerance 1e-8)" if k == "mini_gbm_vs_sklearn" else ""
        print(f"{k:32s} {int(v)}/{n[k]} {'PASS' if v == n[k] else 'FAIL'}{extra}")
    return all(v == n[k] for k, v in ok.items())
