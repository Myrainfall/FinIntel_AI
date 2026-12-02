"""Forecasting design guards: target alignment, no look-ahead in features or training targets, metrics."""
import numpy as np
import pandas as pd

from finintel.re import forecast as fc


def test_panel_is_twenty_metros():
    P = fc.panel()
    assert len(P["cities"]) == 20 and not any(c.startswith(("Composite", "National")) for c in P["cities"])


def test_targets_are_future_changes_and_features_are_past():
    P = fc.panel()
    d = fc.tabular(P)
    c = P["cities"][0]
    row = d[(d.city_name == c) & (d.date == pd.Timestamp("2015-06-01"))].iloc[0]
    L = P["L"][c]
    assert np.isclose(row.y12, L.loc["2016-06-01"] - L.loc["2015-06-01"])          # target looks forward
    assert np.isclose(row.r_lag0, L.loc["2015-06-01"] - L.loc["2015-05-01"])       # features look backward
    assert np.isclose(row.r_12m, L.loc["2015-06-01"] - L.loc["2014-06-01"])
    assert np.isclose(row.cpi_yoy, P["cpi"].loc["2015-06-01"])                      # CPI already lagged one month in panel()


def test_training_rows_end_before_refit_date():
    """The rule used in run(): a training row with horizon h needs date + h <= fit_end."""
    P = fc.panel()
    d = fc.tabular(P)
    fit_end = pd.Timestamp("2015-12-01")
    tr = d[(d.date <= fit_end) & (d.date + pd.DateOffset(months=12) <= fit_end)]
    assert (tr.date + pd.DateOffset(months=12)).max() <= fit_end
    assert tr.date.max() == pd.Timestamp("2014-12-01")


def test_sequences_window_is_the_last_24_months():
    P = fc.panel()
    d = fc.tabular(P)
    i = int(d[(d.city_name == P["cities"][3]) & (d.date == pd.Timestamp("2010-01-01"))].index[0])
    s = fc.sequences(d, np.array([i]))[0]
    assert s.shape == (fc.WINDOW, len(fc.SEQ_FEATS))
    assert np.isclose(s[-1, 0], d.loc[i, "r_lag0"]) and np.isclose(s[0, 0], d.loc[i - fc.WINDOW + 1, "r_lag0"])


def test_dm_statistic_detects_a_better_forecast():
    rng = np.random.default_rng(0)
    y = rng.normal(size=400)
    good, bad = y + rng.normal(0, 0.3, 400), y + rng.normal(0, 1.0, 400)
    r = fc._dm(good - y, bad - y, 1)
    assert r["dm_stat"] < 0 and r["p_value"] < 0.01
