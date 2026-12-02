"""Gradient boosting from scratch, leakage-safe encoding and chronological splits."""
import numpy as np
import pandas as pd
import pytest
from sklearn.ensemble import GradientBoostingRegressor

from finintel.re.boosting import ScratchGBM, _negative_gradient
from finintel.re.valuation import ames_frames, encode, metrics


@pytest.fixture(scope="module")
def toy():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(600, 5))
    y = np.sin(X[:, 0]) * 2 + X[:, 1] ** 2 + 0.3 * rng.normal(size=600)
    return X, y


def test_negative_gradients():
    y, f = np.array([1.0, -2.0, 0.5]), np.array([0.0, 0.0, 0.0])
    assert np.allclose(_negative_gradient("squared", y, f, 1), y)                  # residual
    assert np.allclose(_negative_gradient("absolute", y, f, 1), np.sign(y))         # sign of residual
    assert np.allclose(_negative_gradient("huber", y, f, 0.6), [0.6, -0.6, 0.5])   # clipped residual


def test_scratch_equals_sklearn_squared_loss(toy):
    X, y = toy
    a = ScratchGBM(n_estimators=80, learning_rate=0.1, max_depth=3).fit(X, y)
    b = GradientBoostingRegressor(n_estimators=80, learning_rate=0.1, max_depth=3, random_state=0).fit(X, y)
    assert np.abs(a.predict(X) - b.predict(X)).max() < 1e-10


def test_training_loss_decreases_and_shrinkage_slows_it(toy):
    X, y = toy
    fast = ScratchGBM(n_estimators=50, learning_rate=0.5).fit(X, y).history_["train"]
    slow = ScratchGBM(n_estimators=50, learning_rate=0.05).fit(X, y).history_["train"]
    assert all(b <= a + 1e-12 for a, b in zip(fast, fast[1:], strict=False))  # squared loss: monotone on train
    assert slow[9] > fast[9]


def test_early_stopping_keeps_best_iteration(toy):
    X, y = toy
    m = ScratchGBM(n_estimators=2000, learning_rate=0.3, max_depth=4, early_stopping_rounds=20).fit(X[:400], y[:400], X[400:], y[400:])
    v = m.history_["valid"]
    assert len(m.trees_) == m.best_iteration_ == int(np.argmin(v)) + 1 and len(v) < 2000


def test_encode_uses_training_statistics_only():
    X = pd.DataFrame({"n": [1.0, np.nan, 3.0, 100.0], "c": ["a", "b", "a", "zzz"]})
    tr = np.array([True, True, True, False])
    od = encode(X, ["c"], ["n"], tr, "ordinal")
    assert od.loc[1, "n"] == 2.0                 # median of training rows, not influenced by the 100 in the test row
    assert od.loc[3, "c"] == -1                  # category unseen in training -> -1
    oh = encode(X, ["c"], ["n"], tr, "onehot")
    assert "c=zzz" not in oh.columns             # no column created from a test-only category


def test_ames_split_is_chronological():
    F = ames_frames()
    from finintel.re.data import ames
    d = ames()
    for a, b in (("train", "valid"), ("valid", "test")):
        assert d.sale_date[F["split"] == a].max() < d.sale_date[F["split"] == b].min()
    assert "Yr_Sold" not in F["X"].columns and "SalePrice" not in F["X"].columns


def test_metrics_perfect_and_ppe():
    y = np.log(np.array([100.0, 200.0, 300.0]))
    m = metrics(y, y)
    assert m["rmse_log"] == 0 and m["ppe10"] == 1 and m["median_ratio"] == 1
    m2 = metrics(y, np.log(np.array([105.0, 250.0, 300.0])))
    assert m2["ppe10"] == pytest.approx(2 / 3)
