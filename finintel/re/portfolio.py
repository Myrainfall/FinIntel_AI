"""Portfolio-level real estate analytics over the SYNTHETIC 40-property portfolio (deterministic).

Run: python -m finintel.re.portfolio  -> artifacts/re/portfolio_analytics.json
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from finintel.re import finance as f
from finintel.re.data import macro, synthetic_portfolio

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "artifacts" / "re"
COVENANTS = {"max_ltv": 0.75, "min_dscr": 1.20}  # ILLUSTRATIVE loan covenants


def holdings() -> pd.DataFrame:
    rows = []
    for p in synthetic_portfolio():
        m = p.metrics()
        rows.append({**m, **p.meta, "value": p.value, "loan": p.loan, "rate": p.rate, "interest_only": p.interest_only,
                     "debt_service": p.debt_service()})
    return pd.DataFrame(rows)


def summary(h: pd.DataFrame) -> dict:
    w = h.value / h.value.sum()
    return {"properties": int(len(h)), "gross_value_musd": float(h.value.sum() / 1e6), "debt_musd": float(h.loan.sum() / 1e6),
            "portfolio_ltv": float(h.loan.sum() / h.value.sum()), "value_weighted_cap_rate": float((w * h.cap_rate).sum()),
            "portfolio_dscr": float(h.noi.sum() / h.debt_service.sum()), "min_dscr": float(h.dscr.min()),
            "by_kind_value_share": h.groupby("kind").value.sum().div(h.value.sum()).round(4).to_dict(),
            "by_kind_cap_rate": h.groupby("kind").cap_rate.mean().round(4).to_dict(),
            "as_of_ust10y_pct": float(macro().ust10y.dropna().iloc[-1]),
            "as_of_month": str(macro().ust10y.dropna().index[-1].date())}


def stress_all() -> dict:
    pf = synthetic_portfolio()
    base_v = sum(p.value for p in pf)
    out = {}
    for sc in f.STRESS_SCENARIOS:
        res = [f.stress(p, sc, COVENANTS) for p in pf]
        v_after = sum(r["after"]["value"] for r in res)
        out[sc] = {"value_change": v_after / base_v - 1, "shock": f.STRESS_SCENARIOS[sc],
                   "loans_breaching": sum(1 for r in res if r["covenant_breaches"]),
                   "breaches": [{"property": r["property"], "breaches": r["covenant_breaches"],
                                 "ltv": round(r["after"]["ltv"], 3), "dscr": None if r["after"]["dscr"] is None else round(r["after"]["dscr"], 3)}
                                for r in res if r["covenant_breaches"]][:15]}
    return out


def rate_sensitivity() -> list[dict]:
    """Portfolio value and DSCR as the market cap rate and loan rates move together (refinancing at shocked rates)."""
    pf = synthetic_portfolio()
    base = sum(p.value for p in pf)
    rows = []
    for dc in (-50, 0, 50, 100, 150, 200):
        for dr in (0, 100, 200, 300):
            v = ds = n = 0.0
            for p in pf:
                v += f.value_direct_cap(p.noi(), p.metrics()["cap_rate"] + dc / 1e4)
                ds += 12 * f.mortgage_payment(p.loan, p.rate + dr / 1e4, p.amort_years, p.interest_only)
                n += p.noi()
            rows.append({"cap_shift_bp": dc, "rate_shift_bp": dr, "value_change": v / base - 1, "portfolio_dscr": n / ds})
    return rows


def run() -> dict:
    h = holdings()
    res = {"label": "SYNTHETIC portfolio priced off the REAL latest 10y Treasury yield via a documented cap-rate rule",
           "summary": summary(h), "stress": stress_all(), "rate_sensitivity": rate_sensitivity(), "covenants": COVENANTS,
           "holdings": h.round(5).to_dict(orient="records")}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "portfolio_analytics.json").write_text(json.dumps(res, indent=2, default=str))
    return res


if __name__ == "__main__":
    r = run()
    print(json.dumps(r["summary"], indent=1))
    print({k: (round(v["value_change"], 4), v["loans_breaching"]) for k, v in r["stress"].items()})
