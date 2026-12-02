import json
from pathlib import Path

import numpy as np
import pandas as pd

from finintel.quant.features import Winsorizer, build_model_frame, distress_state
from finintel.quant.train import SPLITS

ROOT = Path(__file__).resolve().parents[1]


def toy_panel():
    rows = []
    for cik in (1, 2):
        for yr, eq in zip(range(2015, 2019), (50, 40, -5, 10), strict=True):
            rows.append(dict(cik=cik, fiscal_year=yr, name=f"c{cik}", total_assets=100.0, total_liabilities=100 - eq, equity=eq,
                             current_assets=40.0, current_liabilities=30.0, revenue=80.0, net_income=2.0, operating_income=5.0,
                             interest_expense=1.0, cfo=4.0, cash=10.0, retained_earnings=5.0, long_term_debt=20.0))
    return pd.DataFrame(rows)


def test_label_uses_next_year_and_excludes_already_distressed():
    f = build_model_frame(toy_panel())
    # 2016 (eq 40) -> 2017 (eq -5): target 1; 2017 itself is distressed and excluded; 2018 has no t+1.
    assert set(f.fiscal_year) == {2015, 2016}
    assert f[f.fiscal_year == 2016].target.eq(1).all()
    assert f[f.fiscal_year == 2015].target.eq(0).all()


def test_label_requires_consecutive_year():
    p = toy_panel()
    p = p[~((p.cik == 1) & (p.fiscal_year == 2016))]  # gap for firm 1
    f = build_model_frame(p)
    assert not ((f.cik == 1) & (f.fiscal_year == 2015)).any()


def test_distress_state_rule():
    df = pd.DataFrame({"equity": [-1, 10, 10], "operating_income": [5, 0.5, 0.5], "interest_expense": [1, 1, 1], "cfo": [1, -1, 1]})
    assert distress_state(df).tolist() == [1, 1, 0]


def test_winsorizer_fit_on_train_only():
    tr = pd.DataFrame({"x": np.arange(100.0)})
    w = Winsorizer(0.05, 0.95).fit(tr)
    out = w.transform(pd.DataFrame({"x": [-1000.0, 1000.0]}))
    assert out.x.tolist() == [tr.x.quantile(0.05), tr.x.quantile(0.95)]


def test_time_splits_are_disjoint_and_ordered():
    yrs = [SPLITS[k] for k in ("train", "validation", "test", "oot")]
    for (_a0, a1), (b0, _b1) in zip(yrs, yrs[1:], strict=False):
        assert a1 < b0


def test_reported_metrics_meet_provisional_target_and_are_reproducible():
    m = json.loads((ROOT / "artifacts/quant/v2/metrics.json").read_text())
    champ = m["champion_rule"]["champion"]
    assert (ROOT / "artifacts/quant/CHAMPION").read_text().strip() == "v2/" + champ.replace("|", "_")
    assert m["models"][champ]["test"]["roc_auc"] >= 0.75 and m["models"][champ]["oot"]["roc_auc"] >= 0.75
    v = json.loads((ROOT / "artifacts/validation/v2/validation_results.json").read_text())
    assert v["V1_implementation"]["pass"] and v["V2_replication"]["pass"]
    assert "NOT genuine independent" in " ".join(v["independence_disclosure"].split())


def test_score_issuer_flags_out_of_population():
    from finintel.quant.predict import score_issuer
    amc = score_issuer(1411579)  # negative book equity in latest filing
    assert amc["status"] == "already_in_distress_state"
    f = score_issuer(37996)
    assert f["status"] == "scored" and 0 <= f["score"] <= 1 and "NOT a probability of default" in f["label_caveat"]


def test_vif_detects_collinearity():
    from finintel.quant.analysis import vif
    rng = np.random.default_rng(0)
    a = rng.normal(size=500)
    X = pd.DataFrame({"a": a, "b": a + rng.normal(scale=0.05, size=500), "c": rng.normal(size=500)})
    v = vif(X)
    assert v["a"] > 50 and v["b"] > 50 and v["c"] < 1.2


def test_brier_decomposition_identity():
    from finintel.quant.develop import brier_decomposition
    rng = np.random.default_rng(1)
    p = rng.uniform(0, 0.3, 4000)
    y = (rng.uniform(size=4000) < p).astype(int)
    d = brier_decomposition(y, p, bins=4000)  # one forecast per bin -> decomposition is exact
    assert abs(d["brier"] - (d["reliability"] - d["resolution"] + d["uncertainty"])) < 1e-9


def test_ttc_calibration_hits_long_run_rate():
    from sklearn.linear_model import LogisticRegression
    from finintel.quant.calibration import Calibrated
    from finintel.quant.features import Winsorizer
    rng = np.random.default_rng(2)
    X = pd.DataFrame({"x": rng.normal(size=3000)})
    y = (rng.uniform(size=3000) < 1 / (1 + np.exp(-(X.x - 2)))).astype(int)
    c = Calibrated(LogisticRegression().fit(X, y), ["x"], Winsorizer().fit(X)).fit_platt(X, y).fit_ttc(X, 0.05)
    assert abs(c.predict_proba(X)[:, 1].mean() - 0.05) < 1e-4


def test_leakage_harness_results_recorded():
    a = json.loads((ROOT / "artifacts/quant/v2/analysis.json").read_text())["leakage"]
    assert a["T1_permutation_distribution"]["pass"] and a["T2_positive_control_leaked_feature_auc"]["detects_leakage"]
    assert a["T3_temporal_ordering"]["pass"] and a["T5_max_univariate_auc"]["pass"]
