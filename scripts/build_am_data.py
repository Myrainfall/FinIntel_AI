"""Build the SYNTHETIC institutional asset-management layer (fourth development round).

Everything written here is fictional business data for the hypothetical "Harborview Credit Fund":
  data/corpus/synthetic/IPS-00*.docx  investment policies (ingested by the same RAG engine)
  data/am/fund.json                   mandate, benchmark sector weights, policy references
  data/am/research_notes.csv          annual analyst views for ALL 24 issuers, derived from REAL SEC
                                      fundamentals by the documented rule in build_synthetic_corpus.outlook()
  data/am/proposed_trades.csv         pre-trade compliance test cases with hand-authored expected outcomes
  data/am/workflow_events.csv         one week of operations activity (for workflow summarisation)
The workflows are generic industry patterns written for this demonstration. They are not based on, and do
not attempt to replicate, any firm's confidential systems or procedures.
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import build_synthetic_corpus as bsc  # noqa: E402

AM = ROOT / "data" / "am"
LABEL = "SYNTHETIC - fictional Harborview Credit Fund - not investment advice"

# Benchmark: a hypothetical multi-sector credit index (sector weights only; illustrative).
BENCHMARK_SECTOR_WEIGHTS = {
    "Technology": 0.12, "Telecom & Media": 0.16, "Autos": 0.09, "Aerospace & Defense": 0.06, "Leisure & Travel": 0.12,
    "Airlines": 0.08, "Retail": 0.08, "Healthcare": 0.11, "Energy": 0.12, "Consumer Products": 0.06,
}


def research_notes(panel: pd.DataFrame, holdings: pd.DataFrame) -> list[dict]:
    rows = []
    for h in holdings.itertuples():
        f = panel[panel.cik == h.cik].set_index("fiscal_year")
        for fy in (2022, 2023, 2024, 2025):
            if fy not in f.index or fy - 1 not in f.index:
                continue
            view, rec, reasons = bsc.outlook(f.loc[fy], f.loc[fy - 1])
            rows.append({"note_date": f"{fy + 1}-04-15", "ticker": h.ticker, "issuer": h.issuer, "sector": h.sector,
                         "based_on_fiscal_year": fy, "outlook": view, "recommendation": rec, "drivers": "; ".join(reasons),
                         "analyst": "Harborview credit team (fictional)", "synthetic": True})
    return rows


# Hand-authored pre-trade compliance test cases. expected_* columns are the answers a compliance officer
# would give by applying IPS-001 to the current book; the engine is scored against them.
TRADES = [
    # trade_id, side, ticker, face_musd, price, expected_status, expected_rule
    ("T01", "BUY", "MSFT", 1.0, 95.4, "PASS", ""),
    ("T02", "BUY", "XRX", 0.5, 81.0, "BLOCK", "restricted_list"),
    ("T03", "BUY", "AMC", 0.5, 72.5, "BLOCK", "enhanced_monitoring"),
    ("T04", "BUY", "LUMN", 0.5, 78.0, "BLOCK", "enhanced_monitoring"),
    ("T05", "BUY", "GM", 20.0, 100.4, "BLOCK", "issuer_weight"),
    ("T06", "BUY", "CVS", 3.0, 86.0, "PASS", ""),
    ("T07", "SELL", "AMC", 3.0, 72.5, "PASS", ""),
    ("T08", "BUY", "CCL", 15.0, 100.8, "BLOCK", "issuer_weight"),
    # T09 label corrected 2026-12-01: first authored as REVIEW/watch_list, ignoring IPS-001 §4. The book is already
    # below the BBB- average-rating floor, so a B+ purchase worsens an existing breach and must be blocked.
    ("T09", "BUY", "NWL", 0.5, 96.0, "BLOCK", "average_rating"),
    ("T10", "BUY", "VZ", 2.0, 96.2, "PASS", ""),
    ("T11", "SELL", "MSFT", 50.0, 95.4, "BLOCK", "position_oversold"),
    ("T12", "BUY", "AAPL", 1.0, 99.0, "BLOCK", "not_in_issuer_universe"),
    ("T13", "SELL", "NWL", 1.0, 96.0, "REVIEW", "watch_list"),
    # T14 by hand: HY $60.73m + 5 x 1.015 = $65.80m of NAV $162.45m = 40.5% > 40% (also worsens the rating breach).
    ("T14", "BUY", "BBWI", 5.0, 101.5, "BLOCK", "high_yield_weight"),
]


def workflow_events(seed: int = 7) -> list[dict]:
    """One week of operations activity. Types and owners are generic; timestamps are synthetic."""
    rng = np.random.default_rng(seed)
    kinds = [("settlement_exception_opened", "Operations"), ("settlement_exception_closed", "Operations"),
             ("pricing_challenge_raised", "Valuation"), ("pricing_challenge_resolved", "Valuation"),
             ("limit_warning", "Risk"), ("research_note_published", "Credit Research"),
             ("model_monitoring_alert", "Model Risk"), ("access_review_completed", "Information Security")]
    probs = np.array([0.26, 0.22, 0.1, 0.08, 0.1, 0.12, 0.06, 0.06])
    days = pd.bdate_range("2026-11-23", "2026-11-27")
    out = []
    for i in range(60):
        k, owner = kinds[rng.choice(len(kinds), p=probs)]
        d = days[rng.integers(0, len(days))]
        minute = int(rng.integers(8 * 60, 18 * 60))
        ticker = rng.choice(["F", "AMC", "LUMN", "KSS", "CCL", "XRX", "BA", "CVS"])
        detail = {"settlement_exception_opened": f"Trade {1000 + i} in {ticker} failed to settle (counterparty CP-{rng.integers(1, 6)})",
                  "settlement_exception_closed": f"Trade {1000 + i - int(rng.integers(1, 10))} in {ticker} settled after follow-up",
                  "pricing_challenge_raised": f"{ticker} vendor price differs from broker quote by {rng.uniform(1, 4):.1f} points",
                  "pricing_challenge_resolved": f"{ticker} price challenge closed; vendor price updated",
                  "limit_warning": f"Sector limit utilisation above warning level ({rng.choice(['Telecom & Media', 'Leisure & Travel'])})",
                  "research_note_published": f"Research update on {ticker} published after second-analyst review",
                  "model_monitoring_alert": f"DM-001 score PSI {rng.uniform(0.05, 0.3):.2f} on monthly monitoring run",
                  "access_review_completed": "Quarterly entitlement review of research document library completed"}[k]
        out.append({"timestamp": f"{d.date()}T{minute // 60:02d}:{minute % 60:02d}", "event_type": k, "owner_team": owner,
                    "ticker": ticker if "ticker" not in k else "", "detail": detail, "synthetic": True})
    return sorted(out, key=lambda r: r["timestamp"])


def main() -> None:
    AM.mkdir(parents=True, exist_ok=True)
    # 1. policies -> merge into the corpus metadata without regenerating the other documents
    meta_path = bsc.OUT / "metadata.json"
    existing = json.loads(meta_path.read_text())
    bsc.META.clear()
    bsc.policies()
    existing.update(bsc.META)
    meta_path.write_text(json.dumps(existing, indent=2))
    # 2. research notes (rule-derived from real SEC data)
    panel = pd.read_csv(bsc.PANEL)
    hold = pd.read_csv(ROOT / "data" / "portfolio" / "holdings.csv")
    notes = research_notes(panel, hold)
    pd.DataFrame(notes).to_csv(AM / "research_notes.csv", index=False)
    # 3. fund mandate
    mv = float((hold.face_musd * hold.price / 100).sum())
    fund = {"name": "Harborview Credit Fund (hypothetical)", "label": LABEL, "base_currency": "USD", "as_of": "2026-11-30",
            "net_asset_value_musd": round(mv, 3), "benchmark": "Hypothetical multi-sector credit index (sector weights only)",
            "benchmark_sector_weights": BENCHMARK_SECTOR_WEIGHTS,
            "policies": ["IPS-001", "IPS-002", "IPS-003", "OP-002", "OP-004"],
            "enhanced_monitoring": ["AMC", "LUMN"],  # IC memo 2026-02-11 (confidential, PM/IC/risk/compliance)
            "recession_loss_tolerance_pct_nav": 0.08, "recession_loss_escalation_pct_nav": 0.06,
            "min_average_rating": "BBB-", "default_recovery_rate": 0.40}
    (AM / "fund.json").write_text(json.dumps(fund, indent=2))
    # Compliance-only: mirrors compliance_restricted_list.docx. Read by the pre-trade engine; never returned by the API.
    (AM / "compliance_lists.json").write_text(json.dumps({"classification": "restricted", "allowed_roles": ["compliance"],
        "restricted_list": ["XRX"], "watch_list": ["NWL"], "source": "compliance_restricted_list.docx (2026-11-02)", "label": LABEL}, indent=2))
    with open(AM / "proposed_trades.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["trade_id", "side", "ticker", "face_musd", "price", "expected_status", "expected_rule", "synthetic"])
        for t in TRADES:
            w.writerow([*t, True])
    pd.DataFrame(workflow_events()).to_csv(AM / "workflow_events.csv", index=False)
    print(f"policies: {list(bsc.META)}; research notes: {len(notes)}; trades: {len(TRADES)}; NAV ${mv:.1f}m")


if __name__ == "__main__":
    main()
