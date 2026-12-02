"""Real estate finance engine: every formula checked against a hand calculation or a closed form."""
import numpy as np
import pytest

from finintel.re import finance as f
from finintel.re.data import cap_rate_rule, synthetic_portfolio


def office():
    return f.Property("T", "office", pgi=1_000_000, vacancy=0.10, opex=350_000, value=8_000_000, loan=5_000_000, rate=0.065)


def test_noi_and_cap_rate_by_hand():
    # EGI = 1,000,000 x 0.90 = 900,000; NOI = 900,000 - 350,000 = 550,000; cap = 550,000 / 8,000,000 = 6.875%
    p = office()
    assert p.noi() == pytest.approx(550_000)
    assert p.metrics()["cap_rate"] == pytest.approx(0.06875)
    assert f.value_direct_cap(550_000, 0.06875) == pytest.approx(8_000_000)


def test_mortgage_textbook_values():
    assert f.mortgage_payment(300_000, 0.06, 30) == pytest.approx(1798.65, abs=0.01)
    assert f.mortgage_payment(300_000, 0.06, 30, io=True) == pytest.approx(1500.0)
    assert f.mortgage_payment(120_000, 0.0, 10) == pytest.approx(1000.0)
    # balance after the final payment is zero; after 0 payments equals the loan
    assert f.loan_balance(300_000, 0.06, 30, 360) == pytest.approx(0, abs=1e-6)
    assert f.loan_balance(300_000, 0.06, 30, 0) == pytest.approx(300_000)


def test_dscr_ltv_debt_yield():
    p = office()
    ds = 12 * f.mortgage_payment(5_000_000, 0.065, 30)
    m = p.metrics()
    assert m["ltv"] == pytest.approx(0.625) and m["dscr"] == pytest.approx(550_000 / ds) and m["debt_yield"] == pytest.approx(0.11)


def test_irr_npv_consistency():
    assert f.irr([-100, 10, 10, 110]) == pytest.approx(0.10)
    cf = [-1000, 300, 400, 500]
    r = f.irr(cf)
    assert f.npv(r, cf) == pytest.approx(0, abs=1e-8)
    with pytest.raises(ValueError):
        f.irr([100, 10])  # no sign change -> undefined


def test_dcf_with_no_growth_equals_direct_cap():
    """With flat NOI, discount rate = exit cap = going-in cap and no selling cost, DCF value = NOI / cap (a perpetuity)."""
    p = office()
    p.rent_growth = p.opex_growth = 0.0
    cap = p.metrics()["cap_rate"]
    d = f.dcf(p, 10, cap, cap, selling_cost=0.0)
    assert d["value_at_discount_rate"] == pytest.approx(p.value, rel=1e-9)
    assert d["irr"] == pytest.approx(cap, abs=1e-9)


def test_levered_irr_exceeds_unlevered_when_positive_leverage():
    p = office()
    p.rate = 0.04  # loan constant below the cap rate -> positive leverage
    assert f.dcf(p, 10, 0.08, 0.07, levered=True)["irr"] > f.dcf(p, 10, 0.08, 0.07)["irr"]


def test_max_loan_binding_constraint():
    m = f.max_loan(550_000, 8_000_000, 0.065, 30, max_ltv=0.65, min_dscr=1.25)
    assert m["loan"] == min(m["by_ltv"], m["by_dscr"]) and m["binding"] == "LTV"
    m2 = f.max_loan(300_000, 8_000_000, 0.065, 30)
    assert m2["binding"] == "DSCR"


def test_sensitivity_grid_monotone():
    g = f.cap_rate_rate_grid(office())["grid"]
    v = {(r["cap_shift_bp"], r["rate_shift_bp"]): r for r in g}
    assert v[(100, 0)]["value"] < v[(0, 0)]["value"] < v[(-100, 0)]["value"]      # higher cap -> lower value
    assert v[(0, 200)]["dscr"] < v[(0, 0)]["dscr"]                                  # higher rate -> lower DSCR
    assert v[(0, 0)]["value"] == pytest.approx(8_000_000)


def test_stress_scenarios():
    s = f.stress(office(), "office_downturn")
    assert s["applies"] and s["after"]["value_change"] < 0 and "DSCR" in s["covenant_breaches"]
    ind = f.Property("I", "industrial", 1e6, 0.05, 2e5, 1.2e7, 6e6, 0.06)
    assert f.stress(ind, "office_downturn")["applies"] is False
    assert f.stress(ind, "office_downturn")["after"]["value_change"] == pytest.approx(0)


def test_invalid_inputs():
    with pytest.raises(ValueError):
        f.noi(1e6, 1.2, 1e5)
    with pytest.raises(ValueError):
        f.value_direct_cap(1e5, 0)


def test_synthetic_cap_rule_directions():
    base = dict(ust10y_pct=4.0, kind="office", tier=2, age=20, occupancy=0.95, lease_term=5, quality=2, rate_change_12m_bp=0)
    c0 = cap_rate_rule(**base)
    assert cap_rate_rule(**{**base, "ust10y_pct": 5.0}) > c0          # higher rates -> higher caps
    assert cap_rate_rule(**{**base, "occupancy": 0.70}) > c0          # emptier -> higher
    assert cap_rate_rule(**{**base, "quality": 3}) < c0               # better quality -> lower
    assert cap_rate_rule(**{**base, "kind": "industrial"}) < c0


def test_synthetic_portfolio_priced_at_rule():
    pf = synthetic_portfolio()
    assert len(pf) == 40 and all(p.meta["synthetic"] for p in pf)
    assert all(0.03 < p.metrics()["cap_rate"] < 0.15 and p.metrics()["ltv"] <= 0.70 + 1e-9 for p in pf)
    assert min(p.metrics()["dscr"] for p in pf) >= 1.25 - 1e-9  # loans sized to DSCR >= 1.25 at origination
    assert np.isclose(sum(p.value for p in pf), sum(p.noi() / p.metrics()["cap_rate"] for p in pf))
