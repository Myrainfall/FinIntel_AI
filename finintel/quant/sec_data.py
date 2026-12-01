"""Public SEC XBRL data collection (Module B — data collection).

Uses the SEC "frames" API, which returns ONE us-gaap concept for ALL filers for ONE
calendar period. ~15 concepts x ~16 years is ~250 requests, well within SEC fair-access
limits (10 req/s). Raw JSON is cached under data/raw/sec_frames (git-ignored); the cleaned
panel is written to data/processed/fundamentals_panel.csv (committed, so the project is
reproducible without network access).

Source: https://www.sec.gov/edgar/sec-api-documentation
"""
from __future__ import annotations

import json
import os
import time
from pathlib import Path

import httpx
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = ROOT / "data" / "raw" / "sec_frames"
PANEL_PATH = ROOT / "data" / "processed" / "fundamentals_panel.csv"

# SEC asks automated clients to identify themselves. Override with SEC_USER_AGENT.
USER_AGENT = os.environ.get("SEC_USER_AGENT", "FinIntelAI-research-prototype admin@example.org")

# Each logical field -> ordered list of us-gaap tags (first non-null wins). Filers use
# different tags for the same economic quantity; coalescing reduces missingness.
DURATION_FIELDS: dict[str, list[str]] = {
    "revenue": ["Revenues", "RevenueFromContractWithCustomerExcludingAssessedTax", "SalesRevenueNet"],
    "net_income": ["NetIncomeLoss", "ProfitLoss"],
    "operating_income": ["OperatingIncomeLoss"],
    "interest_expense": ["InterestExpense", "InterestExpenseNonoperating", "InterestExpenseDebt"],
    "cfo": ["NetCashProvidedByUsedInOperatingActivities"],
}
INSTANT_FIELDS: dict[str, list[str]] = {
    "total_assets": ["Assets"],
    "total_liabilities": ["Liabilities"],
    "current_assets": ["AssetsCurrent"],
    "current_liabilities": ["LiabilitiesCurrent"],
    "equity": ["StockholdersEquity", "StockholdersEquityIncludingPortionAttributableToNoncontrollingInterest"],
    "cash": ["CashAndCashEquivalentsAtCarryingValue"],
    "retained_earnings": ["RetainedEarningsAccumulatedDeficit"],
    "long_term_debt": ["LongTermDebtNoncurrent", "LongTermDebt"],
}


def _fetch_frame(client: httpx.Client, tag: str, period: str) -> list[dict]:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    cache = RAW_DIR / f"{tag}_{period}.json"
    if cache.exists():
        return json.loads(cache.read_text())
    url = f"https://data.sec.gov/api/xbrl/frames/us-gaap/{tag}/USD/{period}.json"
    for attempt in range(4):
        r = client.get(url)
        if r.status_code == 404:  # concept not reported for that period
            cache.write_text("[]")
            return []
        if r.status_code == 200:
            rows = r.json().get("data", [])
            slim = [{"cik": d["cik"], "name": d["entityName"], "end": d["end"], "val": d["val"]} for d in rows]
            cache.write_text(json.dumps(slim))
            time.sleep(0.15)  # stay well under 10 req/s
            return slim
        time.sleep(2 ** attempt)
    raise RuntimeError(f"SEC request failed: {url} -> {r.status_code}")


def build_panel(years: range = range(2010, 2026)) -> pd.DataFrame:
    """Download (or load cached) frames and assemble a firm-year panel."""
    headers = {"User-Agent": USER_AGENT, "Accept-Encoding": "gzip, deflate"}
    frames: dict[tuple[int, int], dict] = {}
    names: dict[int, str] = {}
    with httpx.Client(headers=headers, timeout=60) as client:
        for year in years:
            for field, tags in {**DURATION_FIELDS, **INSTANT_FIELDS}.items():
                period = f"CY{year}" if field in DURATION_FIELDS else f"CY{year}Q4I"
                for tag in reversed(tags):  # later overwrite earlier -> first tag has priority
                    for d in _fetch_frame(client, tag, period):
                        key = (d["cik"], year)
                        frames.setdefault(key, {})[field] = d["val"]
                        names[d["cik"]] = d["name"]
    rows = [{"cik": cik, "fiscal_year": yr, "name": names[cik], **vals} for (cik, yr), vals in frames.items()]
    df = pd.DataFrame(rows).sort_values(["cik", "fiscal_year"]).reset_index(drop=True)
    return df


def clean_panel(df: pd.DataFrame) -> pd.DataFrame:
    """Basic data-quality rules. Every rule is documented because validators will ask."""
    out = df.copy()
    # Rule 1: need a balance sheet to be a usable observation.
    out = out[out["total_assets"].notna() & (out["total_assets"] > 0)]
    # Rule 2: exclude micro-caps / shells (< $50m assets) — distress dynamics differ and
    # data quality is poor. This is a scope limitation recorded in the MDD.
    out = out[out["total_assets"] >= 50e6]
    # Rule 3: derive liabilities when missing but equity present (accounting identity).
    miss = out["total_liabilities"].isna() & out["equity"].notna()
    out.loc[miss, "total_liabilities"] = out.loc[miss, "total_assets"] - out.loc[miss, "equity"]
    # Rule 4: require the minimum fields for the label definition.
    out = out[out["total_liabilities"].notna()]
    return out.reset_index(drop=True)


def main() -> None:
    df = clean_panel(build_panel())
    PANEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(PANEL_PATH, index=False)
    print(f"panel rows={len(df)} firms={df.cik.nunique()} years={df.fiscal_year.min()}-{df.fiscal_year.max()}")


if __name__ == "__main__":
    main()
