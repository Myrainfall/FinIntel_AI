import json
from pathlib import Path

import numpy as np
import pandas as pd

from finintel.quant.features import FEATURES, Winsorizer, build_model_frame, distress_state
from finintel.quant.train import SPLITS, split_frame

ROOT = Path(__file__).resolve().parents[1]


def toy_panel():
    rows = []
    for cik in (1, 2):
        for yr, eq in zip(range(2015, 2019), (50, 40, -5, 10)):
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
    for (a0, a1), (b0, b1) in zip(yrs, yrs[1:]):
        assert a1 < b0


def test_reported_metrics_meet_provisional_target_and_are_reproducible():
    m = json.loads((ROOT / "artifacts/quant/metrics.json").read_text())
    champ = (ROOT / "artifacts/quant/CHAMPION").read_text().strip()
    assert m["models"][champ]["test"]["roc_auc"] >= 0.75
    v = json.loads((ROOT / "artifacts/validation/validation_results.json").read_text())
    assert v["tests"]["T1_reproducibility"]["pass"]


def test_score_issuer_flags_out_of_population():
    from finintel.quant.predict import score_issuer
    amc = score_issuer(1411579)  # negative book equity in latest filing
    assert amc["status"] == "already_in_distress_state"
    f = score_issuer(37996)
    assert f["status"] == "scored" and 0 <= f["score"] <= 1 and "NOT a probability of default" in f["label_caveat"]
