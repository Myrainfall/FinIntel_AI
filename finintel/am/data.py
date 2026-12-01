"""Loaders for the synthetic asset-management data (built by scripts/build_am_data.py)."""
from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
AM = ROOT / "data" / "am"
ART = ROOT / "artifacts" / "am"
LABEL = "SYNTHETIC business data (fictional Harborview Credit Fund); issuer financials are public SEC XBRL data."


@lru_cache(maxsize=1)
def fund() -> dict:
    return json.loads((AM / "fund.json").read_text())


@lru_cache(maxsize=1)
def research_notes() -> pd.DataFrame:
    return pd.read_csv(AM / "research_notes.csv")


def proposed_trades() -> pd.DataFrame:
    return pd.read_csv(AM / "proposed_trades.csv", keep_default_na=False)


def workflow_events() -> pd.DataFrame:
    return pd.read_csv(AM / "workflow_events.csv", keep_default_na=False)


def compliance_lists() -> dict:
    """Compliance-only data. Callers must never return it to a user without the compliance role."""
    return json.loads((AM / "compliance_lists.json").read_text())
