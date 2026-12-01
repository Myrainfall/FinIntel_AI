"""Create the HYPOTHETICAL institutional credit portfolio (Module F inputs).

Issuers are real public companies (so analytics can use their actual SEC financials), but
every position, price, coupon, internal rating and limit is SYNTHETIC. Internal ratings are
illustrative and are NOT agency ratings.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "portfolio"

# ticker, cik, issuer, sector, illustrative internal rating, coupon %, maturity, face $m, price
BONDS = [
    ("MSFT", 789019, "Microsoft Corp", "Technology", "AAA", 3.30, "2032-02-06", 10, 95.4),
    ("ORCL", 1341439, "Oracle Corp", "Technology", "BBB", 4.90, "2033-02-06", 10, 97.1),
    ("XRX", 1770450, "Xerox Holdings Corp", "Technology", "B+", 5.50, "2028-08-15", 4, 81.0),
    ("T", 732717, "AT&T Inc", "Telecom & Media", "BBB", 4.35, "2034-03-01", 10, 93.8),
    ("VZ", 732712, "Verizon Communications", "Telecom & Media", "BBB+", 4.02, "2031-12-03", 10, 96.2),
    ("CHTR", 1091667, "Charter Communications", "Telecom & Media", "BB", 4.75, "2032-02-01", 5, 90.5),
    ("LUMN", 18926, "Lumen Technologies", "Telecom & Media", "CCC+", 4.13, "2030-05-15", 3, 78.0),
    ("SIRI", 908937, "Sirius XM Holdings", "Telecom & Media", "BB", 4.00, "2028-07-15", 4, 95.0),
    ("F", 37996, "Ford Motor Co", "Autos", "BBB-", 6.10, "2032-08-19", 10.5, 101.2),
    ("GM", 1467858, "General Motors Co", "Autos", "BBB", 5.60, "2032-10-15", 10, 100.4),
    ("BA", 12927, "Boeing Co", "Aerospace & Defense", "BBB-", 5.15, "2030-05-01", 10, 99.0),
    ("CCL", 815097, "Carnival Corp", "Leisure & Travel", "BB", 6.00, "2029-05-01", 7, 100.8),
    ("NCLH", 1513761, "Norwegian Cruise Line", "Leisure & Travel", "B+", 5.88, "2030-03-15", 5, 98.6),
    ("CZR", 1590895, "Caesars Entertainment", "Leisure & Travel", "B", 6.50, "2032-02-15", 5, 99.5),
    ("AMC", 1411579, "AMC Entertainment", "Leisure & Travel", "CCC", 7.50, "2029-02-15", 3, 72.5),
    ("DAL", 27904, "Delta Air Lines", "Airlines", "BBB-", 4.38, "2028-04-19", 10, 98.7),
    ("UAL", 100517, "United Airlines Holdings", "Airlines", "BB", 4.63, "2029-04-15", 6, 96.9),
    ("AAL", 6201, "American Airlines Group", "Airlines", "B", 5.75, "2029-04-20", 4, 97.0),
    ("M", 794367, "Macy's Inc", "Retail", "BB+", 5.88, "2030-03-15", 5, 97.5),
    ("KSS", 885639, "Kohl's Corp", "Retail", "BB", 4.63, "2031-05-01", 5, 84.0),
    ("BBWI", 701985, "Bath & Body Works", "Retail", "BB", 6.63, "2030-10-01", 5, 101.5),
    ("CVS", 64803, "CVS Health Corp", "Healthcare", "BBB", 5.05, "2048-03-25", 10, 86.0),
    ("OXY", 797468, "Occidental Petroleum", "Energy", "BBB-", 6.45, "2036-09-15", 9, 104.0),
    ("NWL", 814453, "Newell Brands", "Consumer Products", "B+", 6.38, "2030-09-15", 4, 96.0),
]

LIMITS = [
    # limit_id, metric, scope, max_value, warning_level, description
    ("L1", "issuer_weight", "any issuer", 0.075, 0.065, "Single-issuer exposure <= 7.5% of NAV"),
    ("L2", "sector_weight", "any sector", 0.20, 0.18, "Single-sector exposure <= 20% of NAV"),
    ("L3", "high_yield_weight", "rating below BBB-", 0.40, 0.36, "Sub-investment-grade exposure <= 40% of NAV"),
    ("L4", "ccc_weight", "rating CCC+ and below", 0.05, 0.04, "CCC-and-below exposure <= 5% of NAV"),
    ("L5", "portfolio_duration", "portfolio", 7.0, 6.5, "Modified duration <= 7.0 years"),
    ("L6", "distress_flag_weight", "issuers flagged by distress model or in distress state", 0.10, 0.08,
     "Exposure to issuers flagged for distress review <= 10% of NAV"),
]


def price_history(seed: int, rating: str, months: int = 36) -> np.ndarray:
    """SYNTHETIC monthly price path; volatility scaled by rating bucket (illustrative)."""
    vol = {"AAA": 0.010, "BBB+": 0.015, "BBB": 0.017, "BBB-": 0.020, "BB+": 0.025, "BB": 0.028,
           "B+": 0.035, "B": 0.040, "CCC+": 0.060, "CCC": 0.070}[rating]
    rng = np.random.default_rng(seed)
    return 100 * np.exp(np.cumsum(rng.normal(0, vol, months)))


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    cols = ["ticker", "cik", "issuer", "sector", "internal_rating", "coupon_pct", "maturity", "face_musd", "price"]
    h = pd.DataFrame(BONDS, columns=cols)
    h.insert(0, "position_id", [f"P{i:03d}" for i in range(1, len(h) + 1)])
    h["as_of"] = "2026-11-30"
    h["synthetic"] = True
    h.to_csv(OUT / "holdings.csv", index=False)
    pd.DataFrame(LIMITS, columns=["limit_id", "metric", "scope", "max_value", "warning_level", "description"]).to_csv(
        OUT / "limits.csv", index=False)
    dates = pd.date_range(end="2026-11-30", periods=36, freq="ME").strftime("%Y-%m-%d")
    hist = {"date": dates}
    for i, b in h.iterrows():
        hist[b.ticker] = price_history(1000 + i, b.internal_rating).round(3)
    pd.DataFrame(hist).to_csv(OUT / "price_history_synthetic.csv", index=False)
    print(f"{len(h)} positions written to {OUT}")


if __name__ == "__main__":
    main()
