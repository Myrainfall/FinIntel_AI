"""Deterministic portfolio analytics (Module F). No LLM performs any calculation here.

Bond math (fixed-rate bullet, semi-annual coupons, clean price, settlement = as-of date):
  price(y)      = sum_t  c/2 / (1+y/2)^t  +  100 / (1+y/2)^n
  Macaulay D    = sum_t  t/2 * CF_t * v^t / price
  Modified D    = Macaulay D / (1 + y/2)
  Convexity     = sum_t  t(t+1)/4 * CF_t * v^(t+2) / price
  DV01          = ModD * MV * 0.0001
  dP/P ~ -ModD*dy + 0.5*Convexity*dy^2      (explanation; scenario P&L uses full repricing)
Spread duration is approximated by modified duration (valid for fixed-rate bullets).
"""
from __future__ import annotations

from datetime import date
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import brentq

ROOT = Path(__file__).resolve().parents[2]
PDIR = ROOT / "data" / "portfolio"
AS_OF = date(2026, 11, 30)
HY = {"BB+", "BB", "BB-", "B+", "B", "B-", "CCC+", "CCC", "CCC-", "CC", "C", "D"}
CCC = {"CCC+", "CCC", "CCC-", "CC", "C", "D"}
RATING_ORDER = ["AAA", "AA+", "AA", "AA-", "A+", "A", "A-", "BBB+", "BBB", "BBB-", "BB+", "BB", "BB-", "B+", "B", "B-",
                "CCC+", "CCC", "CCC-"]

SCENARIOS = {  # HYPOTHETICAL stress scenarios (bp). Not calibrated to any historical episode.
    "rates_up_100": {"rates": 100, "spreads": {}, "description": "Parallel +100bp rates"},
    "rates_up_200": {"rates": 200, "spreads": {}, "description": "Parallel +200bp rates"},
    "rates_down_100": {"rates": -100, "spreads": {}, "description": "Parallel -100bp rates"},
    "recession": {"rates": -100, "spreads": {"IG": 150, "HY": 400, "CCC": 900},
                  "description": "Recession: rates -100bp; IG +150bp, HY +400bp, CCC +900bp"},
    "stagflation": {"rates": 150, "spreads": {"IG": 75, "HY": 250, "CCC": 600},
                    "description": "Stagflation: rates +150bp; IG +75bp, HY +250bp, CCC +600bp"},
    "leisure_shock": {"rates": 0, "spreads": {}, "sector": {"Leisure & Travel": 600},
                      "description": "Leisure & Travel demand shock: sector spreads +600bp"},
}


def bucket(rating: str) -> str:
    return "CCC" if rating in CCC else "HY" if rating in HY else "IG"


def cashflows(coupon_pct: float, maturity: str, as_of: date = AS_OF) -> tuple[np.ndarray, np.ndarray]:
    """Semi-annual coupon schedule generated BACKWARDS from maturity in 6-month steps.

    Bug fix (2026-12-01, caught by tests/test_portfolio.py::test_par_bond_yield_equals_coupon):
    the first version used ceil(years * 2) with a 365.25-day year, which created a phantom extra
    coupon when maturity fell just past a whole number of periods (a 6% par bond showed 6.41%).
    """
    mat = pd.Timestamp(maturity)
    dates = []
    d = mat
    while d.date() > as_of:
        dates.append(d)
        d = d - pd.DateOffset(months=6)
    dates = dates[::-1]
    prev = d  # last coupon date on or before as_of
    period_days = (dates[0] - prev).days
    t = np.array([(x - prev).days / period_days for x in dates[:1]] + [0.0] * (len(dates) - 1))
    first = (dates[0].date() - as_of).days / period_days  # fraction of the current period remaining
    t = first + np.arange(len(dates))  # in half-years
    cf = np.full(len(dates), coupon_pct / 2)
    cf[-1] += 100
    return t, cf


def price_from_yield(y: float, t: np.ndarray, cf: np.ndarray) -> float:
    return float(np.sum(cf / (1 + y / 2) ** t))


def bond_metrics(coupon_pct: float, maturity: str, price: float) -> dict:
    t, cf = cashflows(coupon_pct, maturity)
    y = brentq(lambda r: price_from_yield(r, t, cf) - price, -0.05, 2.0)
    v = 1 / (1 + y / 2)
    pv = cf * v ** t
    p = pv.sum()
    mac = float(np.sum(t / 2 * pv) / p)
    mod = mac / (1 + y / 2)
    conv = float(np.sum(t * (t + 1) / 4 * cf * v ** (t + 2)) / p)
    return {"ytm": y, "macaulay_duration": mac, "modified_duration": mod, "convexity": conv,
            "years_to_maturity": float(t[-1] / 2)}


@lru_cache(maxsize=1)
def holdings() -> pd.DataFrame:
    h = pd.read_csv(PDIR / "holdings.csv")
    m = pd.DataFrame([bond_metrics(r.coupon_pct, r.maturity, r.price) for r in h.itertuples()])
    h = pd.concat([h, m], axis=1)
    h["market_value_musd"] = h.face_musd * h.price / 100
    h["weight"] = h.market_value_musd / h.market_value_musd.sum()
    h["dv01_usd"] = h.modified_duration * h.market_value_musd * 1e6 * 1e-4
    h["rating_bucket"] = h.internal_rating.map(bucket)
    return h


def limits() -> pd.DataFrame:
    return pd.read_csv(PDIR / "limits.csv")


def historical_vol() -> dict:
    px = pd.read_csv(PDIR / "price_history_synthetic.csv").set_index("date")
    rets = np.log(px).diff().dropna()
    h = holdings().set_index("ticker")
    w = h.loc[rets.columns, "weight"].to_numpy()
    cov = rets.cov().to_numpy() * 12
    return {"position_vol_annualised": (rets.std() * np.sqrt(12)).round(4).to_dict(),
            "portfolio_vol_annualised": float(np.sqrt(w @ cov @ w)),
            "observations_months": int(len(rets)), "note": "SYNTHETIC price history; illustrative only."}


def concentration() -> dict:
    h = holdings()
    sector = h.groupby("sector").weight.sum().sort_values(ascending=False)
    issuer = h.groupby("ticker").weight.sum().sort_values(ascending=False)
    rating = h.groupby("internal_rating").weight.sum()
    rating = rating.reindex([r for r in RATING_ORDER if r in rating.index])
    return {"sector": sector.round(4).to_dict(), "issuer_top10": issuer.head(10).round(4).to_dict(),
            "rating": rating.round(4).to_dict(), "rating_bucket": h.groupby("rating_bucket").weight.sum().round(4).to_dict(),
            "issuer_hhi": float((issuer ** 2).sum()), "effective_issuers": float(1 / (issuer ** 2).sum()),
            "sector_hhi": float((sector ** 2).sum())}


def summary() -> dict:
    h = holdings()
    return {"as_of": str(AS_OF), "positions": int(len(h)), "market_value_musd": float(h.market_value_musd.sum()),
            "modified_duration": float((h.weight * h.modified_duration).sum()),
            "convexity": float((h.weight * h.convexity).sum()), "ytm": float((h.weight * h.ytm).sum()),
            "dv01_usd": float(h.dv01_usd.sum()), "high_yield_weight": float(h[h.rating_bucket != "IG"].weight.sum()),
            "ccc_weight": float(h[h.rating_bucket == "CCC"].weight.sum()), "synthetic": True}


def check_limits(distress_tickers: set[str] | None = None) -> list[dict]:
    """Utilisation and status for every limit. distress_tickers comes from the distress model."""
    h, s, c = holdings(), summary(), concentration()
    out = []
    for lim in limits().itertuples():
        if lim.metric == "issuer_weight":
            name, val = max(c["issuer_top10"].items(), key=lambda kv: kv[1])
            subject = name
        elif lim.metric == "sector_weight":
            subject, val = max(c["sector"].items(), key=lambda kv: kv[1])
        elif lim.metric == "high_yield_weight":
            subject, val = "portfolio", s["high_yield_weight"]
        elif lim.metric == "ccc_weight":
            subject, val = "portfolio", s["ccc_weight"]
        elif lim.metric == "portfolio_duration":
            subject, val = "portfolio", s["modified_duration"]
        elif lim.metric == "distress_flag_weight":
            subject = ",".join(sorted(distress_tickers or []))
            val = float(h[h.ticker.isin(distress_tickers or set())].weight.sum())
        else:
            continue
        status = "BREACH" if val > lim.max_value else "WARNING" if val >= lim.warning_level else "OK"
        out.append({"limit_id": lim.limit_id, "description": lim.description, "subject": subject, "value": float(val),
                    "limit": float(lim.max_value), "warning_level": float(lim.warning_level),
                    "utilisation": float(val / lim.max_value), "status": status})
    return out


def run_scenario(name: str) -> dict:
    sc = SCENARIOS[name]
    h = holdings().copy()
    dy = sc["rates"] / 1e4 + h.rating_bucket.map(lambda b: sc["spreads"].get(b, 0)) / 1e4
    if "sector" in sc:
        dy = dy + h.sector.map(lambda s: sc["sector"].get(s, 0)) / 1e4
    h["dy_bp"] = dy * 1e4
    # Exact full repricing at the shocked yield (remediation of PA-001 validation finding: the
    # duration+convexity approximation erred by up to ~0.5% of price at +200bp on long bonds).
    full = []
    for r, d in zip(h.itertuples(), dy):
        t, cf = cashflows(r.coupon_pct, r.maturity)
        full.append(price_from_yield(r.ytm + d, t, cf) / price_from_yield(r.ytm, t, cf) - 1)
    h["price_change_pct"] = full
    h["taylor_approx_pct"] = -h.modified_duration * dy + 0.5 * h.convexity * dy ** 2
    h["pnl_musd"] = h.price_change_pct * h.market_value_musd
    worst = h.nsmallest(5, "pnl_musd")[["ticker", "issuer", "dy_bp", "price_change_pct", "pnl_musd"]]
    return {"scenario": name, "description": sc["description"], "pnl_musd": float(h.pnl_musd.sum()),
            "pnl_pct_nav": float(h.pnl_musd.sum() / h.market_value_musd.sum()),
            "by_sector_musd": h.groupby("sector").pnl_musd.sum().round(3).to_dict(),
            "worst_positions": worst.round(4).to_dict(orient="records"),
            "method": "full repricing at shocked yields (Taylor approximation reported for explanation); hypothetical shocks",
            "taylor_pnl_musd": float((h.taylor_approx_pct * h.market_value_musd).sum())}


def all_scenarios() -> list[dict]:
    return [run_scenario(n) for n in SCENARIOS]
