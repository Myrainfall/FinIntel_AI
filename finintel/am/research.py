"""Investment research: comparisons, document Q&A, outlook history, risk extraction, distress alerts, IC memos.

Numbers come from deterministic code over public SEC data or the synthetic book; the RAG engine (GA-001)
only retrieves and quotes; the fine-tuned extractor (GA-004) is optional, experimental and grounded.
Every IC-memo statement carries either a document citation [n] or a "[calc: <function>]" tag.
"""
from __future__ import annotations

import re
import time
from datetime import date

import numpy as np
import pandas as pd

from finintel.am import data
from finintel.am import portfolio as pm
from finintel.rag.pipeline import RAGConfig, answer
from finintel.rag.security import User

PANEL = data.ROOT / "data" / "processed" / "fundamentals_panel.csv"
TOC = re.compile(r"\b\d{1,3}\s+Item\s+\d+[A-Z]?\.|\bItem\s+\d+[A-Z]?\.\s*$")
OUTLOOK_RANK = {"Positive": 3, "Stable": 2, "Negative": 1, "Negative - Watch": 0}
METRICS = {  # name: (function of a fundamentals row, higher_is_better, format)
    "liabilities_to_assets": (lambda r: r.total_liabilities / r.total_assets, False, "pct"),
    "debt_to_assets": (lambda r: r.long_term_debt / r.total_assets, False, "pct"),
    "interest_coverage": (lambda r: r.operating_income / r.interest_expense if r.interest_expense else np.nan, True, "x"),
    "operating_margin": (lambda r: r.operating_income / r.revenue, True, "pct"),
    "return_on_assets": (lambda r: r.net_income / r.total_assets, True, "pct"),
    "cfo_to_liabilities": (lambda r: r.cfo / r.total_liabilities, True, "pct"),
    "current_ratio": (lambda r: r.current_assets / r.current_liabilities, True, "x"),
    "cash_to_assets": (lambda r: r.cash / r.total_assets, True, "pct"),
}


def _panel() -> pd.DataFrame:
    return pd.read_csv(PANEL)


# ----------------------------------------------------------------------------- cross-company comparison
def compare_issuers(tickers: list[str], fiscal_year: int = 2025) -> dict:
    """Ratios from REAL SEC XBRL data for the selected issuers, with ranks and the prior-year change."""
    h = pm.book().set_index("ticker")
    p = _panel()
    rows = []
    for t in tickers:
        if t not in h.index:
            raise KeyError(t)
        f = p[p.cik == h.loc[t, "cik"]].set_index("fiscal_year")
        if fiscal_year not in f.index:
            continue
        cur, prev = f.loc[fiscal_year], f.loc[fiscal_year - 1] if fiscal_year - 1 in f.index else None
        r = {"ticker": t, "issuer": h.loc[t, "issuer"], "sector": h.loc[t, "sector"], "fiscal_year": fiscal_year,
             "revenue_growth": float(cur.revenue / prev.revenue - 1) if prev is not None and prev.revenue else None}
        for m, (fn, _, _) in METRICS.items():
            v = fn(cur)
            r[m] = None if pd.isna(v) else float(v)
            if prev is not None:
                pv = fn(prev)
                r[f"{m}_change"] = None if pd.isna(v) or pd.isna(pv) else float(v - pv)
        r["dm001_percentile"] = h.loc[t, "dm001_percentile"]
        r["weight"] = float(h.loc[t, "weight"])
        rows.append(r)
    df = pd.DataFrame(rows)
    ranks = {}
    for m, (_, hib, _) in METRICS.items():
        if m in df and df[m].notna().any():
            ranks[m] = df.set_index("ticker")[m].rank(ascending=not hib, method="min").to_dict()  # 1 = strongest
    return {"fiscal_year": fiscal_year, "issuers": rows, "ranks_1_is_strongest": ranks,
            "source": "SEC XBRL company facts (public), fundamentals_panel.csv; ratios computed in finintel.am.research"}


# ----------------------------------------------------------------------------- outlook history
def outlook_history(ticker: str) -> list[dict]:
    n = data.research_notes()
    return n[n.ticker == ticker].sort_values("note_date")[["note_date", "outlook", "recommendation", "drivers",
                                                           "based_on_fiscal_year"]].to_dict(orient="records")


def outlook_changes() -> dict:
    """Latest vs previous view for every issuer, plus the transition matrix over all consecutive notes."""
    n = data.research_notes().sort_values(["ticker", "note_date"])
    latest, trans = [], {}
    for t, g in n.groupby("ticker"):
        o = list(g.outlook)
        for a, b in zip(o, o[1:]):
            trans.setdefault(a, {}).setdefault(b, 0)
            trans[a][b] += 1
        if len(o) >= 2:
            d = OUTLOOK_RANK[o[-1]] - OUTLOOK_RANK[o[-2]]
            latest.append({"ticker": t, "previous": o[-2], "latest": o[-1], "change": "downgrade" if d < 0 else "upgrade" if d > 0 else "unchanged",
                           "notches": d, "latest_date": g.note_date.iloc[-1], "drivers": g.drivers.iloc[-1]})
    down = [x for x in latest if x["change"] == "downgrade"]
    pairs = sum(sum(v.values()) for v in trans.values())
    stay = sum(trans.get(k, {}).get(k, 0) for k in trans)
    return {"latest_changes": sorted(latest, key=lambda x: x["notches"]), "downgrades": down,
            "transition_matrix": trans, "persistence_rate": stay / pairs if pairs else None,
            "method": "Analyst views are SYNTHETIC, derived from real SEC fundamentals by the documented rule in "
                      "scripts/build_synthetic_corpus.outlook() (leverage, ROA, equity sign, operating cash flow). "
                      "The rule is mechanical, e.g. it turns Negative on any one-point ROA decline."}


# ----------------------------------------------------------------------------- distress alerts (IPS-002)
def distress_alerts() -> list[dict]:
    """IPS-002 §1 triggers for every holding; >= 2 triggers requires an IC memorandum (§2)."""
    h = pm.book()
    latest = {x["ticker"]: x for x in outlook_changes()["latest_changes"]}
    out = []
    for r in h.itertuples():
        trig = []
        if r.dm001_status == "already_in_distress_state":
            trig.append("DM-001: already in distress-proxy state (negative equity or coverage failure)")
        elif r.distress_flag:
            trig.append(f"DM-001: score above policy threshold (percentile {r.dm001_percentile:.0f})")
        elif r.dm001_percentile is not None and not pd.isna(r.dm001_percentile) and r.dm001_percentile >= 80:
            trig.append(f"DM-001: top quintile (percentile {r.dm001_percentile:.0f})")
        if r.price < 85:
            trig.append(f"Bond price {r.price:.1f} below 85")
        if r.rating_bucket == "CCC":
            trig.append(f"Internal rating {r.internal_rating} (CCC+ or below)")
        lc = latest.get(r.ticker)
        if lc and lc["change"] == "downgrade" and lc["latest"].startswith("Negative"):
            trig.append(f"Research outlook downgraded {lc['previous']} -> {lc['latest']} ({lc['latest_date']})")
        if trig:
            out.append({"ticker": r.ticker, "issuer": r.issuer, "sector": r.sector, "rating": r.internal_rating,
                        "weight": float(r.weight), "price": float(r.price), "dm001_percentile": r.dm001_percentile,
                        "triggers": trig, "n_triggers": len(trig), "ic_memo_required": len(trig) >= 2,
                        "research_update_due_business_days": 10})
    return sorted(out, key=lambda a: (-a["n_triggers"], -a["weight"]))


def deteriorating_issuers() -> list[str]:
    """Issuers that need an IC memorandum under IPS-002 (two or more triggers)."""
    return [a["ticker"] for a in distress_alerts() if a["ic_memo_required"]]


# ----------------------------------------------------------------------------- Q&A, risk extraction, evidence
def research_qa(question: str, user: User, tickers: list[str] | None = None) -> dict:
    return answer(question, user, RAGConfig(generator="extractive"), filters={"tickers": tickers} if tickers else None)


def risk_factors(ticker: str, user: User, use_extractor: bool = True) -> dict:
    """Retrieve the issuer's 10-K risk passages (entitlement-filtered), then extract structured risks.

    The fine-tuned extractor (GA-004) is experimental (not adopted as default: see FINETUNING_EXPERIMENT_REPORT);
    when it is unavailable the retrieved passages are returned with keyword-tagged categories instead.
    """
    from finintel.finetune import extractor
    from finintel.finetune.schema import CATEGORIES
    h = pm.book().set_index("ticker")
    q = f"What are the principal credit and financial risks disclosed by {h.loc[ticker, 'issuer']}?"
    a = answer(q, user, RAGConfig(generator="extractive"), filters={"tickers": [ticker], "doc_types": ["sec_filing"]})
    from finintel.rag.index import get_index
    text_of = {c.chunk_id: c.text.split("\n", 1)[-1] for c in get_index().chunks}
    passages = [{**c, "text": text_of.get(c["chunk_id"], c["snippet"])} for c in a["citations"]][:3]
    out = {"ticker": ticker, "question": q, "passages": passages, "method": None, "risks": [], "rejected": []}
    if use_extractor and extractor.available():
        out["method"] = "GA-004 fine-tuned extractor (experimental, grounded)"
        for c in passages:
            r = extractor.extract(c["text"])
            out["risks"] += [{**x, "citation": c["chunk_id"]} for x in r.get("risks", [])]
            out["rejected"] += r.get("rejected_ungrounded", [])
    else:
        out["method"] = "keyword tagging (extractor unavailable)"
        kw = {"liquidity": "liquidity", "leverage": "indebtedness|leverage", "refinancing": "refinanc|maturit",
              "interest_rate": "interest rate", "currency": "currency|exchange rate", "commodity": "fuel|commodit|oil",
              "demand": "demand|consumer spending", "operational": "operation|supply chain|cyber",
              "legal_regulatory": "regulat|litigation|legal", "profitability": "margin|profitab|loss"}
        for c in passages:
            for cat in CATEGORIES:
                if re.search(kw[cat], c["text"], re.I):
                    out["risks"].append({"category": cat, "evidence": c["text"][:200], "citation": c["chunk_id"]})
    return out


def evidence_summary(ticker: str, user: User) -> dict:
    """Evidence-backed summary: governed score, research history and cited answers (reuses issuer_dossier)."""
    from finintel.research import issuer_dossier
    d = issuer_dossier(ticker, user)
    d["research_notes"] = outlook_history(ticker)
    d["supported_statements"] = sum(1 for e in d["evidence"] if not e["abstained"] and e["citations"])
    d["unsupported_questions"] = [e["question"] for e in d["evidence"] if e["abstained"] or not e["citations"]]
    return d


# ----------------------------------------------------------------------------- IC memorandum
def _governance_rows(ids=("DM-001", "PA-001", "TL-001", "TL-002", "GA-001")) -> list[dict]:
    from finintel.governance import store
    out = []
    for mid in ids:
        m = store.get_model(mid) if store.DB.exists() else None
        if m:
            f = store.rows("SELECT severity, count(*) n FROM findings WHERE model_id=? AND status!='closed' GROUP BY severity", (mid,))
            out.append({"model_id": mid, "name": m["name"], "version": m["version"], "status": m["status"], "tier": m.get("tier"),
                        "last_validated": m.get("last_validated"), "open_findings": {x["severity"]: x["n"] for x in f},
                        "use_restrictions": m.get("use_restrictions")})
    return out


def ic_memo(tickers: list[str], user: User) -> dict:
    """Draft an evidence-backed distress-review memorandum (IPS-002 §2-§4). Returns markdown + an evidence audit."""
    t0 = time.time()
    alerts = {a["ticker"]: a for a in distress_alerts()}
    comp = compare_issuers(tickers)
    mig, dflt = pm.rating_migration_stress(tickers, 2), pm.default_stress(tickers)
    lim = pm.restriction_status()
    gov = _governance_rows()
    cites, sections, audit = [], [], {"statements": 0, "cited": 0, "calculated": 0, "unsupported_removed": 0}

    def add_cite(c) -> int:
        for i, x in enumerate(cites, 1):
            if x["chunk_id"] == c["chunk_id"]:
                return i
        cites.append(c)
        return len(cites)

    L = [f"# DRAFT Distress Review Memorandum - {', '.join(tickers)}",
         f"_Prepared {date.today().isoformat()} by FinIntel for {user.user_id}. {data.LABEL} "
         "AI-assisted draft under IPS-002: requires portfolio manager and Head of Credit Research sign-off; it does not trigger trades._", "",
         "## 1. Why these issuers are under review"]
    for t in tickers:
        a = alerts.get(t)
        if not a:
            continue
        L.append(f"- **{a['issuer']} ({t})** - weight {a['weight']:.2%}, internal rating {a['rating']}, price {a['price']:.1f}. "
                 f"Triggers: {'; '.join(a['triggers'])}. [calc: am.research.distress_alerts]")
        audit["statements"] += 1; audit["calculated"] += 1
    L += ["", "## 2. Financial comparison (FY%d, SEC XBRL)" % comp["fiscal_year"],
          "| Issuer | Liab./assets | Interest cover | Op. margin | CFO/liab. | Current ratio | Revenue growth |", "|---|---|---|---|---|---|---|"]
    fmt = lambda v, k: "n/a" if v is None else (f"{v:.1%}" if k == "pct" else f"{v:.2f}x")
    for r in comp["issuers"]:
        L.append(f"| {r['ticker']} | {fmt(r['liabilities_to_assets'], 'pct')} | {fmt(r['interest_coverage'], 'x')} | "
                 f"{fmt(r['operating_margin'], 'pct')} | {fmt(r['cfo_to_liabilities'], 'pct')} | {fmt(r['current_ratio'], 'x')} | "
                 f"{fmt(r['revenue_growth'], 'pct')} |")
    L.append("[calc: am.research.compare_issuers]")
    audit["statements"] += 1; audit["calculated"] += 1
    L += ["", "## 3. Research evidence (cited)"]
    for t in tickers:
        hist = outlook_history(t)
        if hist:
            L.append(f"**{t} outlook history:** " + " -> ".join(f"{x['outlook']} ({x['note_date'][:4]})" for x in hist) + " [calc: research_notes]")
            audit["statements"] += 1; audit["calculated"] += 1
        q = f"What does {alerts[t]['issuer'] if t in alerts else t} disclose about liquidity, leverage and refinancing?"
        a = answer(q, user, RAGConfig(generator="extractive"), filters={"tickers": [t]})
        used = [c for c in a["citations"] if c["n"] in a.get("cited_sources", [])]
        audit["statements"] += 1
        if a["abstained"] or not used:
            audit["unsupported_removed"] += 1
            L.append(f"- {t}: no sufficiently supported evidence was retrieved; statement omitted (IPS-002 §3).")
            continue
        by_n = {c["n"]: c for c in a["citations"]}
        for line in [x[2:] for x in a["answer"].split("\n") if x.startswith("- ")][:3]:
            local = [int(n) for n in re.findall(r"\[(\d+)\]", line)]
            text = re.sub(r"\s*\[\d+\]", "", line).strip()
            # Quality floor: drop fragments (table-of-contents lines, headings) - they are not evidence.
            if len(text.split()) < 8 or TOC.search(text):
                audit["unsupported_removed"] += 1
                continue
            refs = [add_cite(by_n[n]) for n in local if n in by_n]
            if not refs:
                audit["unsupported_removed"] += 1
                continue
            L.append(f"- {t}: {text} " + " ".join(f"[{n}]" for n in refs))
            audit["statements"] += 1; audit["cited"] += 1
        audit["statements"] -= 1  # the question itself is not a statement once its sentences are counted
    L += ["", "## 4. Stress impact on the fund (IPS-003 methods)",
          f"- Two-notch downgrade of {', '.join(tickers)}: P&L {mig['pnl_musd']:+.2f}m ({mig['pnl_pct_nav']:+.2%} of NAV); "
          f"passive limit changes: {mig['passive_breaches_after'] or 'none'}. [calc: am.portfolio.rating_migration_stress]",
          f"- Jump-to-default at {dflt['recovery_rate']:.0%} recovery: loss {dflt['loss_musd']:.2f}m ({dflt['loss_pct_nav']:.2%} of NAV). "
          "[calc: am.portfolio.default_stress]"]
    audit["statements"] += 2; audit["calculated"] += 2
    L += ["", "## 5. Current restriction status (IPS-001)"]
    for r in lim:
        if r["status"] in ("BREACH", "WARNING", "INFO"):
            L.append(f"- {r['rule']} ({r['subject']}): {r['value']:.4g} vs limit {r['limit']} -> **{r['status']}** ({r['source']}). [calc: am.portfolio.restriction_status]")
            audit["statements"] += 1; audit["calculated"] += 1
    L += ["", "## 6. Models used and their validation status", "| Model | Version | Status | Open findings | Use restriction |", "|---|---|---|---|---|"]
    for g in gov:
        L.append(f"| {g['model_id']} {g['name']} | {g['version']} | {g['status']} | {g['open_findings'] or 'none'} | {(g['use_restrictions'] or '-')[:120]} |")
    L += ["", "## 7. Decision options for the portfolio manager (not a recommendation)",
          "- Hold with enhanced monitoring; - Reduce to below the IPS-002 review threshold; - Exit.",
          "Record the decision and rationale; the system does not choose.", "",
          "## Sign-off", "- Portfolio manager: ____________  - Head of Credit Research: ____________  - Date: ________", "",
          "## Sources"]
    L += [f"[{i}] {c['title']} v{c['version']} ({c['effective_date']}), {c['locator']} - {c['file']}" for i, c in enumerate(cites, 1)]
    md = "\n".join(L) + "\n"
    audit["support_rate"] = (audit["cited"] + audit["calculated"]) / audit["statements"] if audit["statements"] else None
    return {"markdown": md, "tickers": tickers, "audit": audit, "citations": cites, "governance": gov,
            "seconds": round(time.time() - t0, 2)}
