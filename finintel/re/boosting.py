"""Gradient boosting from scratch (for teaching; the experiments use the library implementations).

Gradient boosting builds an additive model F_M(x) = F_0 + nu * sum_m h_m(x) by functional gradient descent:
  1. F_0 = argmin_c sum_i L(y_i, c)                      (mean for squared loss, median for absolute loss)
  2. for m = 1..M:
       r_im = -dL(y_i, F)/dF |_{F = F_{m-1}(x_i)}        pseudo-residuals = NEGATIVE GRADIENT of the loss
       fit a regression tree h_m to (x_i, r_im)          the tree approximates the gradient step in function space
       for each leaf j: gamma_jm = argmin_g sum_{i in leaf} L(y_i, F_{m-1}(x_i) + g)   (line search per leaf)
       F_m = F_{m-1} + nu * sum_j gamma_jm 1[x in leaf j]                               (nu = learning rate)
For squared loss L = (y-F)^2/2: -dL/dF = y - F, the ordinary residual, and the leaf optimum is the leaf mean.
For absolute loss L = |y-F|:    -dL/dF = sign(y - F), and the leaf optimum is the MEDIAN of residuals in the leaf.
For Huber loss: residual inside +-delta, delta*sign outside; robust to outlier sales.
XGBoost/LightGBM/CatBoost add a second-order (Newton) step, gamma_j = -G_j / (H_j + lambda), explicit L1/L2
penalties on leaf weights, histogram split finding and (CatBoost) ordered target statistics for categoricals.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from sklearn.tree import DecisionTreeRegressor


def _negative_gradient(loss: str, y: np.ndarray, f: np.ndarray, delta: float) -> np.ndarray:
    r = y - f
    if loss == "squared":
        return r
    if loss == "absolute":
        return np.sign(r)
    if loss == "huber":
        return np.where(np.abs(r) <= delta, r, delta * np.sign(r))
    raise ValueError(loss)


def _loss(loss: str, y: np.ndarray, f: np.ndarray, delta: float) -> float:
    r = y - f
    if loss == "squared":
        return float(np.mean(0.5 * r ** 2))
    if loss == "absolute":
        return float(np.mean(np.abs(r)))
    a = np.abs(r)
    return float(np.mean(np.where(a <= delta, 0.5 * r ** 2, delta * (a - 0.5 * delta))))


@dataclass
class ScratchGBM:
    n_estimators: int = 200
    learning_rate: float = 0.1
    max_depth: int = 3
    min_samples_leaf: int = 1
    subsample: float = 1.0            # < 1 gives stochastic gradient boosting (Friedman 2002)
    loss: str = "squared"             # squared | absolute | huber
    huber_delta: float = 0.1
    early_stopping_rounds: int | None = None
    random_state: int = 0
    trees_: list = field(default_factory=list, repr=False)
    leaf_values_: list = field(default_factory=list, repr=False)
    history_: dict = field(default_factory=dict, repr=False)

    def fit(self, X, y, X_val=None, y_val=None):
        X, y = np.asarray(X, float), np.asarray(y, float)
        rng = np.random.default_rng(self.random_state)
        # One RandomState shared by all trees, as scikit-learn does: it breaks ties between features that split the
        # training rows identically. Seeding each tree separately gives identical training fits but can route unseen
        # rows differently (measured on Ames: first in tree 31; see docs/learning/re/04_gradient_boosting.md 4.2).
        tree_rs = np.random.RandomState(self.random_state)
        self.f0_ = float(np.mean(y) if self.loss == "squared" else _median(y))
        f = np.full(len(y), self.f0_)
        fv = None if X_val is None else np.full(len(y_val), self.f0_)
        self.trees_, self.leaf_values_ = [], []
        self.history_ = {"train": [], "valid": []}
        best, best_m, since = np.inf, 0, 0
        for m in range(self.n_estimators):
            idx = np.arange(len(y)) if self.subsample >= 1 else rng.choice(len(y), int(self.subsample * len(y)), replace=False)
            r = _negative_gradient(self.loss, y[idx], f[idx], self.huber_delta)
            tree = DecisionTreeRegressor(criterion="friedman_mse", max_depth=self.max_depth, min_samples_leaf=self.min_samples_leaf,
                                         random_state=tree_rs).fit(X[idx], r)
            # Line search per leaf on the ORIGINAL loss (for squared loss this is the leaf mean of residuals = tree output).
            leaves = tree.apply(X[idx])
            vals = {}
            for leaf in np.unique(leaves):
                res = (y[idx] - f[idx])[leaves == leaf]
                vals[leaf] = (res.mean() if self.loss == "squared" else _median(res) if self.loss == "absolute"
                              else _huber_leaf(res, self.huber_delta))
            self.trees_.append(tree)
            self.leaf_values_.append(vals)
            f += self.learning_rate * self._tree_predict(m, X)
            self.history_["train"].append(_loss(self.loss, y, f, self.huber_delta))
            if fv is not None:
                fv += self.learning_rate * self._tree_predict(m, np.asarray(X_val, float))
                v = _loss(self.loss, np.asarray(y_val, float), fv, self.huber_delta)
                self.history_["valid"].append(v)
                if v < best - 1e-12:
                    best, best_m, since = v, m + 1, 0
                else:
                    since += 1
                if self.early_stopping_rounds and since >= self.early_stopping_rounds:
                    break
        self.best_iteration_ = best_m if fv is not None else len(self.trees_)
        if self.early_stopping_rounds and fv is not None:  # keep only the trees up to the best validation round
            self.trees_, self.leaf_values_ = self.trees_[:best_m], self.leaf_values_[:best_m]
        return self

    def _tree_predict(self, m: int, X) -> np.ndarray:
        leaves = self.trees_[m].apply(X)
        vals = self.leaf_values_[m]
        return np.array([vals.get(leaf, 0.0) for leaf in leaves])

    def predict(self, X, n_trees: int | None = None) -> np.ndarray:
        X = np.asarray(X, float)
        f = np.full(len(X), self.f0_)
        for m in range(len(self.trees_) if n_trees is None else min(n_trees, len(self.trees_))):
            f += self.learning_rate * self._tree_predict(m, X)
        return f


def _median(a: np.ndarray) -> float:
    """Median WITHOUT averaging the two middle values for even n (the convention scikit-learn's weighted percentile
    uses). np.median averages them; both minimise absolute loss, so either is a valid leaf value."""
    return float(np.percentile(a, 50, method="inverted_cdf"))


def _huber_leaf(res: np.ndarray, delta: float) -> float:
    """One Friedman (2001) step for the Huber M-estimate of location: median + mean of clipped deviations."""
    med = _median(res)
    d = res - med
    return float(med + np.mean(np.sign(d) * np.minimum(np.abs(d), delta)))
