"""Checker for exercise 03 (regression stump split search and bootstrap sampling)."""
import importlib

import numpy as np


def _sklearn_stump(X, y):
    from sklearn.tree import DecisionTreeRegressor
    t = DecisionTreeRegressor(max_depth=1, random_state=0).fit(X, y).tree_
    left, right = t.children_left[0], t.children_right[0]
    sse = t.impurity[left] * t.n_node_samples[left] + t.impurity[right] * t.n_node_samples[right]
    return int(t.feature[0]), float(t.threshold[0]), float(sse)


def check():
    ex = importlib.import_module("ex03_tree")
    rng = np.random.default_rng(3)
    ok = {"best_split": 0, "bootstrap_sample": 0}
    n_cases = 50
    for i in range(n_cases):
        n, p = int(rng.integers(10, 300)), int(rng.integers(1, 8))
        X = rng.normal(size=(n, p))
        if i % 2:                                                   # half the cases: integer features with ties (rooms, baths)
            k = int(rng.integers(1, p + 1))
            X[:, :k] = rng.integers(0, 6, size=(n, k))
        X = X.astype(np.float32).astype(np.float64)                 # sklearn trees work in float32: keep values exact
        y = 2.0 * (X[:, 0] > 0.3) + np.sin(X[:, -1]) + rng.normal(0, 1, n)
        j_ref, t_ref, sse_ref = _sklearn_stump(X, y)
        j, t, sse = ex.best_split(X, y)
        same_partition = int(j) == j_ref and np.array_equal(X[:, j_ref] <= float(t), X[:, j_ref] <= t_ref)
        ok["best_split"] += bool(same_partition and np.isclose(float(sse), sse_ref, rtol=1e-7, atol=1e-9))

    oob, good = [], True
    for i in range(n_cases):
        n = 1000
        idx = np.asarray(ex.bootstrap_sample(n, np.random.default_rng(100 + i)))
        again = np.asarray(ex.bootstrap_sample(n, np.random.default_rng(100 + i)))
        good &= bool(idx.shape == (n,) and np.issubdtype(idx.dtype, np.integer) and idx.min() >= 0 and idx.max() < n
                     and np.array_equal(idx, again) and len(np.unique(idx)) < n)
        oob.append(1 - len(np.unique(idx)) / n)
    expected = (1 - 1 / 1000) ** 1000                               # 0.3677; e^-1 = 0.3679 in the limit
    good &= abs(np.mean(oob) - expected) < 0.01
    ok["bootstrap_sample"] = n_cases if good else 0

    for k, v in ok.items():
        print(f"{k:22s} {v}/{n_cases} {'PASS' if v == n_cases else 'FAIL'}")
    print(f"{'':22s} mean out-of-bag share {np.mean(oob):.4f} (expected {expected:.4f})")
    return all(v == n_cases for v in ok.values())
