"""Query understanding and rewriting (Module A).

Deterministic, auditable rewriting (no LLM call needed, so it is free and reproducible):
  * abbreviation expansion (IC -> investment committee, FCF -> free cash flow, ...)
  * issuer resolution: ticker / name alias -> metadata filter (ticker)
  * temporal intent: "as of March 2025", "in 2025", "changed over time" -> as_of / history
  * document-type intent: "procedure", "memo", "10-K" -> soft doc-type preference
An LLM-based rewriter (HyDE / multi-query) is a documented alternative; see TECHNICAL_DECISIONS.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

ABBREVIATIONS = {
    r"\bic\b": "investment committee", r"\bfcf\b": "free cash flow", r"\bmd&a\b": "management discussion and analysis",
    r"\bpd\b": "probability of default", r"\bhy\b": "high yield", r"\big\b": "investment grade",
    r"\bnav\b": "net asset value", r"\bops\b": "operations", r"\bmnpi\b": "material non-public information",
    r"\bt\+1\b": "T+1 settlement", r"\bcro\b": "chief risk officer",
}
ISSUER_ALIASES = {
    "F": ["ford"], "BA": ["boeing"], "CCL": ["carnival"], "AMC": ["amc"], "M": ["macy's", "macys", "macy"],
    "KSS": ["kohl's", "kohls", "kohl"], "LUMN": ["lumen"], "XRX": ["xerox"], "NWL": ["newell"],
    "NCLH": ["norwegian cruise"], "CZR": ["caesars"], "T": ["at&t"], "VZ": ["verizon"], "CHTR": ["charter communications"],
    "DAL": ["delta air"], "UAL": ["united airlines"], "AAL": ["american airlines"], "MSFT": ["microsoft"], "ORCL": ["oracle"],
    "GM": ["general motors"], "CVS": ["cvs"], "OXY": ["occidental"], "BBWI": ["bath & body", "bath and body"], "SIRI": ["sirius"],
}
MONTHS = {m: i for i, m in enumerate(["january", "february", "march", "april", "may", "june", "july", "august",
                                      "september", "october", "november", "december"], 1)}
HISTORY_CUES = r"\b(changed|change over time|evolv|over time|previous|prior view|history|historical|trend in (the )?outlook|compared with|versus last)"
DOC_TYPE_CUES = {
    "procedure": r"\b(procedure|process|escalat|workflow|steps?|how (do|should) (we|i))\b",
    "ic_memo": r"\b(investment committee|committee (decid|approv))",
    "sec_filing": r"\b(10-k|annual report|risk factors|filing)\b",
    "research_report": r"\b(research report|outlook|recommendation|overweight|underweight)\b",
}


@dataclass
class RewrittenQuery:
    original: str
    text: str
    tickers: list[str] = field(default_factory=list)
    as_of: str | None = None
    include_history: bool = False
    doc_type_hints: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)


def resolve_issuers(q: str) -> list[str]:
    ql = q.lower()
    found = [t for t, aliases in ISSUER_ALIASES.items() if any(re.search(rf"(?<![a-z]){re.escape(a)}(?![a-z])", ql) for a in aliases)]
    found += [t for t in re.findall(r"\b([A-Z]{2,5})\b", q) if t in ISSUER_ALIASES and t not in found and t not in ("IC", "HY", "IG")]
    return found


def parse_as_of(q: str) -> str | None:
    ql = q.lower()
    m = re.search(r"\bas of (\d{4}-\d{2}-\d{2})", ql)
    if m:
        return m.group(1)
    # Only explicit point-in-time phrasing sets an as-of date. "in January 2024" usually names
    # the date of an EVENT, not the date of the view wanted (bug found by eval case S03: the
    # Boeing 737-9 question filtered out the 2026 10-K that describes the January 2024 event).
    m = re.search(r"\b(?:as of|as at|at the time of) (" + "|".join(MONTHS) + r")\s+(\d{4})", ql)
    if m:
        month, year = MONTHS[m.group(1)], int(m.group(2))
        return f"{year}-{month:02d}-28"
    m = re.search(r"\bas of (\d{4})\b", ql)
    if m:
        return f"{m.group(1)}-12-31"
    return None


def rewrite(q: str) -> RewrittenQuery:
    text = q
    notes = []
    for pat, rep in ABBREVIATIONS.items():
        if re.search(pat, text, re.I):
            text = re.sub(pat, f"{rep}", text, flags=re.I)
            notes.append(f"expanded {pat.strip(chr(92) + 'b')} -> {rep}")
    rq = RewrittenQuery(original=q, text=text, tickers=resolve_issuers(q), as_of=parse_as_of(q),
                        include_history=bool(re.search(HISTORY_CUES, q, re.I)))
    rq.doc_type_hints = [t for t, pat in DOC_TYPE_CUES.items() if re.search(pat, q, re.I)]
    if rq.tickers:
        notes.append(f"issuer filter: {rq.tickers}")
    if rq.as_of:
        notes.append(f"as-of date: {rq.as_of}")
    if rq.include_history:
        notes.append("history mode: superseded versions included")
    rq.notes = notes
    return rq


# ---------------------------------------------------------------------------------- ambiguity
SECTOR_ALIASES = {
    "airline": ["DAL", "UAL", "AAL"], "carrier": ["DAL", "UAL", "AAL"],
    "cruise": ["CCL", "NCLH"], "cruise line": ["CCL", "NCLH"],
    "department store": ["M", "KSS"], "retailer": ["M", "KSS"],
}
ISSUER_ATTRIBUTES = r"\b(outlook|recommendation|rating|watch status|watch list status|revenue|cash|debt|liabilities|spread|risk factors?|operating income|net income|leverage|score|percentile)\b"
GENERIC_REFERENCE = r"\b(the company|this company|the issuer|this issuer|the borrower|the credit|this name|the bond|its|their|they)\b"
COMPARISON_CUES = r"\b(compare|comparison|versus|vs\.?|relative to|between|which of|higher|lower|more|less|than)\b"


def detect_ambiguity(rq: RewrittenQuery) -> dict | None:
    """Return a clarification request when an issuer-specific question names no issuer.

    Two narrow rules (tuned on DEV questions only):
      1. a generic reference ("the company", "the issuer", "its") with an issuer attribute and no resolved issuer;
      2. a singular sector noun ("the airline", "the cruise line") with an issuer attribute, which matches several
         covered issuers — unless the question is explicitly comparative ("which airline ...").
    """
    q = rq.original.lower()
    if rq.tickers or not re.search(ISSUER_ATTRIBUTES, q):
        return None
    if re.search(r"\bwhich\b", q) or re.search(COMPARISON_CUES, q) and re.search(r"\b(airlines|cruise lines|retailers|stores)\b", q):
        return None
    for noun, tickers in SECTOR_ALIASES.items():
        if re.search(rf"\b(the|this|that) {noun}\b", q):
            return {"reason": f"'{noun}' matches several covered issuers", "candidates": tickers}
    if re.search(GENERIC_REFERENCE, q):
        return {"reason": "the question refers to an issuer without naming it", "candidates": []}
    if re.search(r"^\s*(what|how)\b.{0,40}\b(outlook|recommendation|rating|watch status)\b\s*\??$", q):
        return {"reason": "no issuer or sector specified", "candidates": []}
    return None


def is_comparison(rq: RewrittenQuery) -> bool:
    return len(rq.tickers) >= 2 or (bool(re.search(COMPARISON_CUES, rq.original, re.I)) and len(rq.tickers) >= 2)
