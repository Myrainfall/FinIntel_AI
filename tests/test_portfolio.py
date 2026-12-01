import numpy as np

from finintel.portfolio import analytics as pa


def test_price_yield_roundtrip_and_duration():
    t, cf = pa.cashflows(5.0, "2031-11-30")
    m = pa.bond_metrics(5.0, "2031-11-30", 97.0)
    assert abs(pa.price_from_yield(m["ytm"], t, cf) - 97.0) < 1e-8
    dy = 1e-4
    up, dn = pa.price_from_yield(m["ytm"] + dy, t, cf), pa.price_from_yield(m["ytm"] - dy, t, cf)
    assert abs((dn - up) / (2 * 97.0 * dy) - m["modified_duration"]) < 1e-3


def test_par_bond_yield_equals_coupon():
    m = pa.bond_metrics(6.0, "2036-11-30", 100.0)
    assert abs(m["ytm"] - 0.06) < 1e-6


def test_weights_sum_to_one_and_limits_have_status():
    h = pa.holdings()
    assert abs(h.weight.sum() - 1) < 1e-12
    lim = pa.check_limits({"AMC"})
    assert {l["status"] for l in lim} <= {"OK", "WARNING", "BREACH"}
    assert any(l["limit_id"] == "L6" for l in lim)


def test_scenario_uses_full_repricing():
    r = pa.run_scenario("rates_up_200")
    h = pa.holdings()
    exact = 0.0
    for b in h.itertuples():
        t, cf = pa.cashflows(b.coupon_pct, b.maturity)
        exact += (pa.price_from_yield(b.ytm + 0.02, t, cf) / pa.price_from_yield(b.ytm, t, cf) - 1) * b.market_value_musd
    assert abs(r["pnl_musd"] - exact) < 1e-9
    assert r["pnl_musd"] < 0 and r["pnl_musd"] != r["taylor_pnl_musd"]


def test_rates_down_gains_and_convexity_asymmetry():
    up, dn = pa.run_scenario("rates_up_100")["pnl_musd"], pa.run_scenario("rates_down_100")["pnl_musd"]
    assert dn > 0 > up and dn > abs(up)  # positive convexity
