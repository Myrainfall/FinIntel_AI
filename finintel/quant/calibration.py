"""Serialisable calibration wrapper and the unfitted Altman benchmark used by DM-001 v2.

Defined in an importable module (not in a script run as __main__) so serialised models can be loaded by the
validator and the application. Bug found 2026-12-01: pickles referenced __main__.Calibrated and could not load.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.special import expit, logit
from sklearn.linear_model import LogisticRegression

from finintel.quant.features import Winsorizer


class Calibrated:
    """Raw model + Platt scaling, optionally with a through-the-cycle intercept shift. Serialisable."""

    def __init__(self, model, feats: list[str], win: Winsorizer):
        self.model, self.feats, self.win = model, feats, win
        self.a = self.b = 0.0
        self.shift = 0.0

    def raw(self, X: pd.DataFrame) -> np.ndarray:
        return self.model.predict_proba(self.win.transform(X[list(self.win.bounds_)])[self.feats])[:, 1]

    def _z(self, X):
        r = np.clip(self.raw(X), 1e-6, 1 - 1e-6)
        return self.a * logit(r) + self.b

    def fit_platt(self, X, y):
        lr = LogisticRegression(C=1e6, max_iter=1000).fit(logit(np.clip(self.raw(X), 1e-6, 1 - 1e-6)).reshape(-1, 1), y)
        self.a, self.b = float(lr.coef_[0, 0]), float(lr.intercept_[0])
        return self

    def fit_ttc(self, X, long_run_rate: float):
        """Shift the intercept so the mean predicted probability on X equals the long-run rate (bisection)."""
        z = self._z(X)
        lo, hi = -5.0, 5.0
        for _ in range(60):
            mid = (lo + hi) / 2
            if expit(z + mid).mean() > long_run_rate:
                hi = mid
            else:
                lo = mid
        self.shift = (lo + hi) / 2
        return self

    def predict_proba(self, X) -> np.ndarray:
        p = expit(self._z(X) + self.shift)
        return np.c_[1 - p, p]


class AltmanZ:
    """Unfitted benchmark: Altman Z'' (1995, non-manufacturer, book equity) = 6.56 X1 + 3.26 X2 + 6.72 X3 + 1.05 X4.
    Lower Z = more distress, so the 'score' is -Z (missing inputs -> 0 contribution)."""

    def predict_proba(self, X):
        z = (6.56 * X["wc_ta"].fillna(0) + 3.26 * X["re_ta"].fillna(0) + 6.72 * X["ebit_ta"].fillna(0) + 1.05 * X["eq_tl"].fillna(0))
        s = expit(-z.to_numpy())
        return np.c_[1 - s, s]


