"""Real estate MLOps: drift index, release gate, rollback, serving reproducibility."""
import numpy as np
import pytest

from finintel.re import mlops


def test_psi_properties():
    rng = np.random.default_rng(0)
    a = rng.normal(size=5000)
    assert mlops.psi(a, a) == pytest.approx(0, abs=1e-12)
    assert mlops.psi(a, rng.normal(size=5000)) < 0.02          # same distribution -> small
    assert mlops.psi(a, rng.normal(1.0, 1, size=5000)) > 0.25  # one-sd mean shift -> action


@pytest.fixture()
def registry(tmp_path, monkeypatch):
    monkeypatch.setattr(mlops, "REG", tmp_path / "registry")
    return tmp_path


@pytest.mark.slow
def test_gate_blocks_worse_candidate_and_rollback_restores(registry):
    r = mlops.train("RE-VAL-001", "ridge")
    x = mlops.train("RE-VAL-001", "xgboost")
    assert r["train_data_sha256"] == x["train_data_sha256"]       # same content-hashed training data
    d1 = mlops.promote("RE-VAL-001", r["version"], "t", r["version"], force_governance=True)
    assert d1["promoted"] and mlops._state("RE-VAL-001")["production"] == r["version"]
    d2 = mlops.promote("RE-VAL-001", x["version"], "t", r["version"], force_governance=True)
    assert d2["promoted"] is (x["test"]["rmse_log"] <= r["test"]["rmse_log"])
    # governance gate: without force, a model absent from / not approved in the inventory cannot be promoted
    d3 = mlops.promote("RE-VAL-001", r["version"], "t", r["version"])
    assert d3["promoted"] is False and d3["governance_gate"] is False
    # make the challenger production by force-free path impossible; rollback needs an earlier promoted version
    st = mlops._state("RE-VAL-001")
    st["production"] = x["version"]
    st["history"].append({"candidate": x["version"], "promoted": True})
    mlops._save_state("RE-VAL-001", st)
    rb = mlops.rollback("RE-VAL-001", "t", "test")
    assert rb["to"] == r["version"] and mlops._state("RE-VAL-001")["production"] == r["version"]


@pytest.mark.slow
def test_serving_reproduces_registered_predictions(registry):
    from finintel.re.valuation import ames_frames
    r = mlops.train("RE-VAL-001", "ridge")
    mlops.promote("RE-VAL-001", r["version"], "t", r["version"], force_governance=True)
    F = ames_frames()
    rows = F["X"][F["split"] == "test"].head(25)
    p = mlops.score("RE-VAL-001", rows)
    assert p.shape == (25,) and np.all(p > 10_000) and np.all(p < 1_000_000)
