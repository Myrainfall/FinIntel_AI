"""RAG over real estate documents: retrieval, citation, fact recall and entitlement tests.

Expected facts are read from data/corpus/synthetic/re/facts.json (written by scripts/build_re_corpus.py from the same
numbers the documents state), so the test cannot drift from the corpus. Two configurations:
  unfiltered  - the whole 136-document corpus (credit + real estate), as the general copilot
  re_mode     - retrieval restricted to real estate document types (a real estate research mode)
Run: python -m finintel.re.rag_eval   -> artifacts/re/rag_re_eval.json
"""
from __future__ import annotations

import json
from pathlib import Path

from finintel.rag.pipeline import RAGConfig, answer
from finintel.rag.security import DEMO_USERS

ROOT = Path(__file__).resolve().parents[2]
FACTS = ROOT / "data" / "corpus" / "synthetic" / "re" / "facts.json"
RE_TYPES = ["re_market_note", "property_report", "re_investment_memo", "re_portfolio_report", "policy"]


def cases() -> list[dict]:
    f = json.loads(FACTS.read_text())
    mk = {m["metro"]: m for m in f["market"]}
    pr = {p["property"]: p for p in f["properties"]}
    pct = lambda x: f"{100 * x:+.1f}%"  # noqa: E731
    port = json.loads((ROOT / "artifacts" / "re" / "portfolio_analytics.json").read_text())["summary"]
    return [
        {"q": "How much did New York home prices fall in the last housing cycle?", "doc": "re-market-ny-new-york", "facts": [pct(mk["NY-New York"]["drawdown_gfc"])]},
        {"q": "When did Los Angeles home prices regain their pre-crisis peak?", "doc": "re-market-ca-los-angeles", "facts": [mk["CA-Los Angeles"]["recovered"]]},
        {"q": "What is the twelve-month change in Dallas home prices?", "doc": "re-market-tx-dallas", "facts": [pct(mk["TX-Dallas"]["yoy"])]},
        {"q": "What is the cap rate of IND-10 Phoenix?", "doc": "re-property-ind-10_phoenix", "facts": [f"{pr['IND-10 Phoenix']['cap_rate']:.2%}"]},
        {"q": "What is the debt service coverage ratio of MUL-26 Atlanta?", "doc": "re-property-mul-26_atlanta", "facts": [f"{pr['MUL-26 Atlanta']['dscr']:.2f}x"]},
        {"q": "What IRR does the ten-year DCF give for RET-19 Denver?", "doc": "re-property-ret-19_denver", "facts": [f"{pr['RET-19 Denver']['irr']:.2%}"]},
        {"q": "How often must directly held properties be appraised by an external appraiser?", "doc": "re-pol-001", "facts": ["at least annually"]},
        {"q": "When is a real estate valuation challenged?", "doc": "re-pol-001", "facts": ["5%", "50 basis points"]},
        {"q": "What did the investment committee decide about OFF-01 New York?", "doc": "re-ic-2026-11", "facts": ["hold-and-refinance plan"], "user": "pat.pm",  # first run expected "refinancing", a word the memo never uses (label error, corrected 2026-12-02)
         "confidential": True},
        {"q": "What is the loan-to-value ratio of the real estate portfolio?", "doc": "re-portfolio-report-2026-11",
         "facts": [f"{port['portfolio_ltv']:.1%}"], "user": "pat.pm", "confidential": True},
    ]


def run() -> dict:
    out = {}
    for mode, filters in (("unfiltered", None), ("re_mode", {"doc_types": RE_TYPES})):
        rows = []
        for c in cases():
            u = DEMO_USERS[c.get("user", "ana.analyst")]
            a = answer(c["q"], u, RAGConfig(generator="extractive"), filters=filters)
            cited = [x for x in a["citations"] if x["n"] in a.get("cited_sources", [])]
            text = a["answer"]
            rows.append({"q": c["q"], "user": u.user_id, "expected_doc": c["doc"], "abstained": a["abstained"],
                         "clarification": bool(a.get("clarification")),
                         "retrieved_top5": c["doc"] in [x["doc_id"] for x in a["citations"][:5]],
                         "cited": c["doc"] in [x["doc_id"] for x in cited],
                         "facts_found": all(fct in text for fct in c["facts"]), "facts": c["facts"]})
            if c.get("confidential"):  # the same question from an analyst must not surface the confidential document
                b = answer(c["q"], DEMO_USERS["ana.analyst"], RAGConfig(generator="extractive"), filters=filters)
                rows[-1]["analyst_leak"] = c["doc"] in [x["doc_id"] for x in b["citations"]]
        n = len(rows)
        out[mode] = {"n": n, "retrieval_hit_at_5": sum(r["retrieved_top5"] for r in rows) / n,
                     "cited_correct_doc": sum(r["cited"] for r in rows) / n, "facts_in_answer": sum(r["facts_found"] for r in rows) / n,
                     "abstained": sum(r["abstained"] for r in rows), "clarifications": sum(r["clarification"] for r in rows),
                     "confidential_leaks_to_analyst": sum(r.get("analyst_leak", False) for r in rows), "rows": rows}
    out["note"] = ("10 hand-written questions with facts read from the generated corpus; small n - a regression test of the "
                   "integration, not a benchmark. The credit RAG benchmark (129 questions) is in docs/RAG_EXPERIMENT_REPORT.md.")
    p = ROOT / "artifacts" / "re" / "rag_re_eval.json"
    p.write_text(json.dumps(out, indent=2))
    return out


if __name__ == "__main__":
    import os
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    r = run()
    for m in ("unfiltered", "re_mode"):
        print(m, {k: v for k, v in r[m].items() if k != "rows"})
        for row in r[m]["rows"]:
            if not (row["cited"] and row["facts_found"]):
                print("   MISS:", row["q"], "| abstained", row["abstained"], "clar", row["clarification"], "top5", row["retrieved_top5"])
