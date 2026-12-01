"""One end-to-end demonstration scenario for a portfolio manager (docs/DEMO_PM_SCENARIO.md).

  Step 1  Identify deteriorating issuers   IPS-002 triggers over the whole book (DM-001 flags, prices, ratings, outlooks)
  Step 2  Investigate research evidence    cross-company comparison, outlook history, cited evidence (entitlement-filtered RAG)
  Step 3  Quantify portfolio impact        restriction status, rating-migration and default stress for those issuers
  Step 4  Generate the report              evidence-backed IC distress memorandum with an evidence audit
  Step 5  Review the models' status        inventory status, open findings, pending changes and use restrictions of every
                                           model the memo relied on - and whether that reliance is within approved use
Run: python -m finintel.am.demo   (writes artifacts/am/demo/)
"""
from __future__ import annotations

import json
import time

from finintel.am import data, portfolio as pm, research as rs
from finintel.rag.security import DEMO_USERS, User

USES = {  # model -> how the scenario used it, and whether that is within approved use
    "DM-001": "Distress triage flags and IPS-002 triggers (ranking only, not PDs)",
    "PA-001": "Bond pricing, weights and full-repricing stress",
    "TL-001": "Limit thresholds (limits.csv)",
    "TL-002": "Restriction status and pre-trade logic",
    "GA-001": "Cited evidence in the memorandum",
    "GA-004": "Not used by default (experimental extractor)",
}


def model_review(gov: list[dict]) -> list[dict]:
    from finintel.governance import store
    out = []
    for g in gov:
        ch = store.rows("SELECT change_type, description, status FROM changes WHERE model_id=? AND status='pending_revalidation'", (g["model_id"],))
        ok_status = g["status"] in ("approved", "approved_with_restrictions", "in_use")
        concern = []
        if not ok_status:
            concern.append(f"status '{g['status']}' is not an approved production status")
        if ch:
            concern.append(f"{len(ch)} change(s) pending revalidation: " + "; ".join(c["description"][:90] for c in ch))
        if g["open_findings"]:
            concern.append(f"open findings {g['open_findings']}")
        out.append({**g, "used_for": USES.get(g["model_id"], "-"), "pending_changes": len(ch),
                    "reliance": "OK within restrictions" if ok_status and not ch else "RELY WITH CAUTION - disclose in memo",
                    "concerns": concern})
    return out


def run(user: User | None = None, save: bool = True) -> dict:
    user = user or DEMO_USERS["pat.pm"]
    t0 = time.time()
    steps = []
    alerts = rs.distress_alerts()
    det = [a["ticker"] for a in alerts if a["ic_memo_required"]]
    steps.append({"step": 1, "title": "Identify deteriorating issuers", "result": {
        "holdings_with_triggers": len(alerts), "ic_memo_required": det,
        "top": [{k: a[k] for k in ("ticker", "issuer", "weight", "n_triggers", "triggers")} for a in alerts[:6]]}})
    comp = rs.compare_issuers(det)
    ev = rs.research_qa(f"What do the filings and research say about liquidity and refinancing for {det[0]}?", user, [det[0]])
    steps.append({"step": 2, "title": "Investigate research evidence", "result": {
        "comparison": comp, "outlook_history": {t: rs.outlook_history(t) for t in det},
        "example_question": ev["question"], "example_answer": ev["answer"], "abstained": ev["abstained"],
        "citations": [{k: c[k] for k in ("n", "title", "locator", "effective_date")} for c in ev["citations"] if c["n"] in ev.get("cited_sources", [])]}})
    steps.append({"step": 3, "title": "Quantify portfolio impact", "result": {
        "restrictions": [r for r in pm.restriction_status() if r["status"] != "OK"],
        "migration_2_notches": pm.rating_migration_stress(det, 2), "default": pm.default_stress(det),
        "weight_under_review": sum(a["weight"] for a in alerts if a["ic_memo_required"])}})
    memo = rs.ic_memo(det, user)
    steps.append({"step": 4, "title": "Generate the report", "result": {"audit": memo["audit"], "seconds": memo["seconds"],
                                                                       "citations": len(memo["citations"])}})
    review = model_review(memo["governance"])
    steps.append({"step": 5, "title": "Review the underlying models' validation status", "result": review})
    out = {"user": user.user_id, "label": data.LABEL, "deteriorating_issuers": det, "steps": steps, "memo_markdown": memo["markdown"],
           "models_needing_caution": [r["model_id"] for r in review if r["reliance"] != "OK within restrictions"],
           "seconds": round(time.time() - t0, 2),
           "human_decision_required": "The PM records hold / reduce / exit with rationale; the system does not decide (IPS-002 §4)."}
    if save:
        d = data.ART / "demo"
        d.mkdir(parents=True, exist_ok=True)
        (d / "pm_scenario.json").write_text(json.dumps({k: v for k, v in out.items() if k != "memo_markdown"}, indent=2, default=str))
        (d / "ic_distress_memo.md").write_text(memo["markdown"])
    return out


if __name__ == "__main__":
    import os
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    r = run()
    print("deteriorating:", r["deteriorating_issuers"], "| models needing caution:", r["models_needing_caution"], "|", r["seconds"], "s")
    for s in r["steps"][4]["result"]:
        print(s["model_id"], s["status"], s["reliance"], s["concerns"])
