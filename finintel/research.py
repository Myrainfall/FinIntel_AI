"""Integrated investment-research workflow: quant model + portfolio + RAG evidence.

This is the slice that joins the modules: an analyst opens an issuer, sees the governed
distress-proxy score and its drivers (Module B), the fund's exposure and limit context
(Module F), and the cited documentary evidence behind the risk (Module A). Every number
comes from deterministic code; the copilot only retrieves and quotes.
"""
from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

from finintel.governance import store
from finintel.portfolio import analytics as pa
from finintel.quant.predict import score_issuer
from finintel.rag.pipeline import RAGConfig, answer
from finintel.rag.security import User

ROOT = Path(__file__).resolve().parents[1]

DRIVER_QUERIES = {  # feature -> evidence question used to look for documentary support
    "eq_tl": "book equity deficit and leverage relative to liabilities",
    "tl_ta": "leverage and total liabilities increase",
    "ltd_ta": "long-term debt maturities and refinancing",
    "log_icr": "interest expense and ability to service debt",
    "ebit_ta": "operating income decline and profitability",
    "roa": "net loss and profitability pressure",
    "cfo_tl": "operating cash flow and debt service capacity",
    "cash_ta": "liquidity and cash position",
    "current_ratio": "liquidity and working capital",
    "wc_ta": "working capital and liquidity",
    "re_ta": "accumulated deficit and retained earnings",
    "sales_ta": "revenue decline and demand",
    "rev_growth": "revenue decline and demand",
    "d_tl_ta": "increase in leverage",
    "d_roa": "deterioration in profitability",
    "log_assets": "scale and business size",
}


@lru_cache(maxsize=1)
def research_views() -> dict:
    meta = json.loads((ROOT / "data" / "corpus" / "synthetic" / "metadata.json").read_text())
    views: dict = {}
    for m in meta.values():
        if m.get("doc_type") == "research_report":
            views.setdefault(m["ticker"], []).append({k: m[k] for k in ("effective_date", "version", "outlook", "recommendation")})
    for v in views.values():
        v.sort(key=lambda r: r["effective_date"])
    return views


def model_status() -> dict:
    m = store.get_model("DM-001") if store.DB.exists() else None
    return {"model_id": "DM-001", "status": m["status"] if m else "unknown",
            "use_restrictions": m["use_restrictions"] if m else None}


def holding_scores() -> list[dict]:
    rows = []
    for r in pa.holdings().itertuples():
        s = score_issuer(int(r.cik))
        rows.append({"ticker": r.ticker, "issuer": r.issuer, "sector": r.sector, "rating": r.internal_rating,
                     "weight": float(r.weight), "price": float(r.price), "status": s.get("status"), "score": s.get("score"),
                     "percentile": s.get("percentile"), "elevated": s.get("elevated"), "fiscal_year": s.get("fiscal_year")})
    return rows


def distress_tickers(scores: list[dict] | None = None) -> set[str]:
    scores = scores or holding_scores()
    return {r["ticker"] for r in scores if r["status"] == "already_in_distress_state" or r.get("elevated")}


def research_alerts() -> list[dict]:
    """Rule-based alerts (deterministic) that tell analysts which issuers need more research."""
    scores = holding_scores()
    views = research_views()
    alerts = []
    for r in scores:
        reasons = []
        if r["status"] == "already_in_distress_state":
            reasons.append("Already in distress-proxy state (negative equity or coverage failure) - outside model population")
        elif r.get("elevated"):
            reasons.append(f"Distress-proxy score above policy threshold (percentile {r['percentile']:.0f})")
        elif r.get("percentile") is not None and r["percentile"] >= 80:
            reasons.append(f"Distress-proxy score in top quintile (percentile {r['percentile']:.0f})")
        v = views.get(r["ticker"])
        if v and v[-1]["outlook"].startswith("Negative"):
            reasons.append(f"Latest research outlook {v[-1]['outlook']} ({v[-1]['effective_date']})")
        if v and len(v) > 1 and v[-1]["outlook"] != v[-2]["outlook"]:
            reasons.append(f"Outlook changed {v[-2]['outlook']} -> {v[-1]['outlook']}")
        if r["price"] < 85:
            reasons.append(f"Bond price {r['price']:.1f} below 85 (market-implied stress)")
        if r["rating"] in pa.CCC:
            reasons.append(f"Internal rating {r['rating']} (CCC bucket)")
        if not v:
            reasons.append("No internal research report on file")
        if reasons:
            pri = "High" if len(reasons) >= 3 or r["status"] == "already_in_distress_state" else "Medium" if len(reasons) == 2 else "Low"
            alerts.append({**r, "priority": pri, "reasons": reasons})
    order = {"High": 0, "Medium": 1, "Low": 2}
    return sorted(alerts, key=lambda a: (order[a["priority"]], -(a["percentile"] or 101)))


def issuer_dossier(ticker: str, user: User, generator: str = "extractive") -> dict:
    h = pa.holdings()
    pos = h[h.ticker == ticker]
    if pos.empty:
        raise KeyError(ticker)
    p = pos.iloc[0]
    score = score_issuer(int(p.cik))
    drivers = score.get("drivers", [])
    raising = [d for d in drivers if d["shap"] > 0][:2]
    questions = [f"What are the principal credit risks for {p.issuer}?"]
    questions += [f"What does {p.issuer} disclose about {DRIVER_QUERIES.get(d['feature'], d['feature'])}?" for d in raising]
    if score.get("status") == "already_in_distress_state":
        questions.append(f"What does {p.issuer} say about liquidity and its ability to service debt?")
    evidence = [answer(q, user, RAGConfig(generator=generator), filters={"tickers": [ticker]}) for q in questions]
    return {
        "ticker": ticker, "issuer": p.issuer, "sector": p.sector, "internal_rating": p.internal_rating,
        "position": {"face_musd": float(p.face_musd), "price": float(p.price), "market_value_musd": float(p.market_value_musd),
                     "weight": float(p.weight), "ytm": float(p.ytm), "modified_duration": float(p.modified_duration),
                     "dv01_usd": float(p.dv01_usd)},
        "distress_model": {**score, "governance": model_status()},
        "research_history": research_views().get(ticker, []),
        "evidence": [{"question": e["question"], "answer": e["answer"], "abstained": e["abstained"],
                      "citations": [c for c in e["citations"] if c["n"] in e.get("cited_sources", [])]} for e in evidence],
        "disclaimer": "Scores are relative distress-proxy rankings, not probabilities of default. Portfolio is hypothetical. "
                      "Research views are synthetic.",
    }
