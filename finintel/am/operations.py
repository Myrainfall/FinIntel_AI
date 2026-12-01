"""Operational efficiency: policy assistant, classification, extraction, exceptions, reports, workflow summaries.

  policy_assistant        GA-001 RAG engine restricted to policy/procedure documents (same ACL pre-filter)
  classify_documents      document-type classification, leave-one-document-out; TF-IDF+LR vs embedding centroid
  extract_policy_limits   deterministic extraction of numeric limits from IPS-001, scored against hand labels
  policy_reconciliation   policy (IPS-001) vs monitoring system (limits.csv): finds rules the system does not monitor
  exception_register      one prioritised register: settlements, limit breaches, policy gaps, distress reviews
  portfolio_report        automated monthly risk report (markdown) from deterministic analytics
  workflow_summary        weekly digest of the operations activity log
"""
from __future__ import annotations

import json
import re
import time
from datetime import date, timedelta

import numpy as np
import pandas as pd

from finintel.am import data
from finintel.am import portfolio as pm
from finintel.rag.documents import load_corpus
from finintel.rag.pipeline import RAGConfig, answer
from finintel.rag.security import User

POLICY_TYPES = ["policy", "procedure"]


# ----------------------------------------------------------------------------- policy assistant
def policy_assistant(question: str, user: User) -> dict:
    a = answer(question, user, RAGConfig(generator="extractive"), filters={"doc_types": POLICY_TYPES})
    a["scope"] = "Internal policies and procedures only (IPS-*, OP-*); answers quote the governing text with citations."
    return a


# ----------------------------------------------------------------------------- document classification
def _doc_text(d) -> str:
    return " ".join(t for _, t in d.sections)[:4000]


def classify_documents(min_class_docs: int = 3) -> dict:
    """Leave-one-document-out classification of every corpus document into its doc_type.

    Classes with fewer than `min_class_docs` documents are merged into 'other' (cannot be learned or tested
    from one example). The banner line "SYNTHETIC DOCUMENT ..." and the title are removed so the classifier
    cannot read the answer from boilerplate.
    """
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import f1_score
    from finintel.rag.index import get_index

    docs = load_corpus()
    y = pd.Series([d.doc_type for d in docs])
    counts = y.value_counts()
    y = y.where(y.map(counts) >= min_class_docs, "other").to_numpy()
    X = [re.sub(r"SYNTHETIC DOCUMENT[^.]*\.[^.]*\.|not investment advice\.?", " ", _doc_text(d)).replace(d.title, " ") for d in docs]
    n = len(docs)
    t0 = time.time()
    pred_lr = np.empty(n, dtype=object)
    for i in range(n):
        tr = [j for j in range(n) if j != i]
        vec = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, min_df=1)
        clf = LogisticRegression(max_iter=2000, class_weight="balanced")
        clf.fit(vec.fit_transform([X[j] for j in tr]), y[tr])
        pred_lr[i] = clf.predict(vec.transform([X[i]]))[0]
    t_lr = time.time() - t0
    t1 = time.time()  # includes embedding all documents (bge-small, CPU)
    emb = get_index().embedder.encode(X)
    emb = emb / np.linalg.norm(emb, axis=1, keepdims=True)
    pred_ce = np.empty(n, dtype=object)
    for i in range(n):
        mask = np.arange(n) != i
        cents = {c: emb[mask & (y == c)].mean(0) for c in set(y[mask])}
        pred_ce[i] = max(cents, key=lambda c: float(emb[i] @ cents[c]))
    t_ce = time.time() - t1

    def rep(pred, secs):
        errs = [{"doc_id": docs[i].doc_id, "true": y[i], "pred": pred[i]} for i in range(n) if pred[i] != y[i]]
        return {"accuracy": float((pred == y).mean()), "macro_f1": float(f1_score(y, pred, average="macro")),
                "errors": errs, "seconds_total": round(secs, 2)}
    res = {"n_documents": n, "classes": pd.Series(y).value_counts().to_dict(), "protocol": "leave-one-document-out",
           "majority_baseline_accuracy": float(pd.Series(y).value_counts(normalize=True).iloc[0]),
           "tfidf_logreg": rep(pred_lr, t_lr), "embedding_centroid_bge_small": rep(pred_ce, t_ce),
           "note": "Document-level (OPS-001 v1 classified 400-word chunks and reached macro-F1 0.28). Corpus is mostly synthetic and "
                   "template-generated, so these scores overstate accuracy on real, messier documents."}
    data.ART.mkdir(parents=True, exist_ok=True)
    (data.ART / "doc_classification.json").write_text(json.dumps(res, indent=2))
    return res


# ----------------------------------------------------------------------------- structured extraction + reconciliation
LIMIT_PATTERNS = {  # metric: (regex on IPS-001 text, converter)
    "issuer_weight": (r"single issuer must not exceed (\d+(?:\.\d+)?)% of net asset value", lambda v: float(v) / 100),
    "sector_weight": (r"single sector must not exceed (\d+(?:\.\d+)?)% of net asset value", lambda v: float(v) / 100),
    "high_yield_weight": (r"Sub-investment-grade exposure[^.]*?must not exceed (\d+(?:\.\d+)?)% of net asset value", lambda v: float(v) / 100),
    "ccc_weight": (r"CCC\+ or below must not exceed (\d+(?:\.\d+)?)% of net asset value", lambda v: float(v) / 100),
    "portfolio_duration": (r"modified duration must not exceed (\d+(?:\.\d+)?) years", float),
    "average_rating": (r"average internal rating of the portfolio must be ([A-C]{1,3}[+-]?) or better", str),
    "warning_level_pct_of_limit": (r"warning when utilisation reaches (\d+(?:\.\d+)?)% of a limit", lambda v: float(v) / 100),
}
# Hand labels: what a person reading IPS-001 records (used only to score the extractor).
IPS001_LABELS = {"issuer_weight": 0.075, "sector_weight": 0.20, "high_yield_weight": 0.40, "ccc_weight": 0.05,
                 "portfolio_duration": 7.0, "average_rating": "BBB-", "warning_level_pct_of_limit": 0.90}


def extract_policy_limits(doc_id: str = "ips-001") -> dict:
    d = max((x for x in load_corpus() if x.doc_id == doc_id), key=lambda x: x.version)
    found = {}
    for loc, text in d.sections:
        for k, (pat, conv) in LIMIT_PATTERNS.items():
            m = re.search(pat, text, re.I)
            if m and k not in found:
                found[k] = {"value": conv(m.group(1)), "section": loc, "quote": m.group(0)}
    correct = sum(1 for k, v in IPS001_LABELS.items() if k in found and found[k]["value"] == v)
    return {"doc_id": doc_id, "version": d.version, "extracted": found, "fields_expected": len(IPS001_LABELS),
            "fields_correct": correct, "field_accuracy": correct / len(IPS001_LABELS)}


def policy_reconciliation() -> list[dict]:
    """Compare each policy rule with the monitoring system (limits.csv, TL-001). Gaps are control findings."""
    pol = extract_policy_limits()["extracted"]
    sysl = {r.metric: r for r in pm.pa.limits().itertuples()}
    out = []
    for k, v in pol.items():
        if k == "warning_level_pct_of_limit":
            ratios = sorted({round(r.warning_level / r.max_value, 3) for r in sysl.values()})
            ok = all(abs(x - v["value"]) < 0.005 for x in ratios)
            out.append({"rule": k, "policy": v["value"], "system": ratios, "status": "MATCH" if ok else "MISMATCH",
                        "detail": "system warning levels as a fraction of each limit", "policy_ref": v["section"]})
        elif k in sysl:
            ok = abs(float(sysl[k].max_value) - float(v["value"])) < 1e-9
            out.append({"rule": k, "policy": v["value"], "system": float(sysl[k].max_value),
                        "status": "MATCH" if ok else "MISMATCH", "policy_ref": v["section"]})
        else:
            out.append({"rule": k, "policy": v["value"], "system": None, "status": "NOT_MONITORED",
                        "detail": "policy rule has no limit in the monitoring system", "policy_ref": v["section"]})
    for k in sysl:
        if k not in pol:
            out.append({"rule": k, "policy": None, "system": float(sysl[k].max_value), "status": "NO_POLICY_BASIS",
                        "detail": "system limit not stated in IPS-001", "policy_ref": None})
    return out


# ----------------------------------------------------------------------------- exception register
def exception_register(as_of: str = "2026-11-30") -> dict:
    from finintel.am.research import distress_alerts
    from finintel.ops.workflows import OPS, detect_exceptions, make_settlements
    d0 = date.fromisoformat(as_of)
    bday = lambda n: (pd.Timestamp(d0) + pd.offsets.BDay(n)).date().isoformat()
    items = []
    st = pd.read_csv(OPS / "settlements_synthetic.csv") if (OPS / "settlements_synthetic.csv").exists() else make_settlements()
    det = detect_exceptions(st, as_of="2026-11-15")
    exc = det[det.is_exception]
    items.append({"type": "settlement_exceptions", "count": int(len(exc)), "severity": "High" if exc.escalate_pm_same_day.any() else "Medium",
                  "owner": "Head of Operations", "due": bday(1), "rule": "OP-001 v2 §2-3",
                  "detail": f"{int(exc.escalate_pm_same_day.sum())} above $2m need same-day PM escalation; "
                            f"{int(det[det.report_to_risk_repeat_cp].counterparty.nunique())} counterparties with repeated failures go to Risk"})
    for r in pm.restriction_status():
        if r["status"] == "BREACH":
            items.append({"type": "limit_breach", "count": 1, "severity": "High", "owner": "Portfolio manager",
                          "due": bday(2), "rule": f"{r['source']} / OP-002 §3", "detail": f"{r['rule']} {r['subject']}: {r['value']:.4g} > {r['limit']} (cure plan in 2 business days)"})
        elif r["status"] == "WARNING":
            items.append({"type": "limit_warning", "count": 1, "severity": "Low", "owner": "Risk", "due": bday(1),
                          "rule": "OP-002 §2", "detail": f"{r['rule']} {r['subject']}: {r['value']:.4g} (warning {r['warning_level']})"})
    for g in policy_reconciliation():
        if g["status"] != "MATCH":
            items.append({"type": "policy_system_gap", "count": 1, "severity": "Medium", "owner": "Risk / Compliance",
                          "due": bday(10), "rule": "IPS-001 vs TL-001", "detail": f"{g['rule']}: {g['status']} (policy {g['policy']}, system {g['system']})"})
    for a in distress_alerts():
        if a["ic_memo_required"]:
            items.append({"type": "distress_review", "count": 1, "severity": "High", "owner": "Head of Credit Research",
                          "due": bday(10), "rule": "IPS-002 §2", "detail": f"{a['ticker']}: {a['n_triggers']} triggers - IC memorandum required"})
    order = {"High": 0, "Medium": 1, "Low": 2}
    items.sort(key=lambda x: (order[x["severity"]], x["due"]))
    return {"as_of": as_of, "items": items, "by_severity": pd.Series([i["severity"] for i in items]).value_counts().to_dict(),
            "label": data.LABEL}


# ----------------------------------------------------------------------------- automated report preparation
def portfolio_report(month: str = "2026-11") -> dict:
    t0 = time.time()
    ex, cq, ri = pm.exposures(), pm.credit_quality(), pm.risk_indicators()
    lim, sc = pm.restriction_status(), pm.standard_scenarios()
    rv = pm.reverse_stress()
    L = [f"# Harborview Credit Fund - Portfolio Risk Report {month} (DRAFT, auto-prepared)",
         f"_{data.LABEL} Prepared by FinIntel from deterministic analytics (PA-001, TL-001, TL-002, DM-001 triage flags). "
         "Risk must review before distribution._", "",
         "## Summary",
         f"- NAV ${ex['nav_musd']:.1f}m in {ex['positions']} positions; modified duration {ri['modified_duration']:.2f}; DV01 ${ri['dv01_usd']:,.0f}.",
         f"- Average internal rating {cq['average_rating']} (numeric {cq['average_rating_numeric']}); sub-IG {ri['high_yield_weight']:.1%}; CCC {ri['ccc_weight']:.1%}.",
         f"- Weighted spread {ri['weighted_spread_bp']:.0f}bp (vs illustrative 4.00% risk-free); DTS {ri['dts_bp_years']:.0f} bp-years.",
         f"- Illustrative 1-month 95% VaR ${ri['var95_1m_parametric_musd']:.2f}m (parametric, synthetic history).",
         f"- Issuers flagged by DM-001 for review: {', '.join(ri['distress_flagged'])} ({ri['distress_flag_weight']:.1%} of NAV).", "",
         "## Restrictions (IPS-001)", "| Rule | Subject | Value | Limit | Status |", "|---|---|---|---|---|"]
    L += [f"| {r['rule']} | {r['subject']} | {r['value']:.4g} | {r['limit']} | {r['status']} |" for r in lim]
    L += ["", "## Sector weights vs benchmark", "| Sector | Fund | Benchmark | Active |", "|---|---|---|---|"]
    for s, a in sorted(ex["active_sector_weights"].items(), key=lambda kv: -abs(kv[1])):
        L.append(f"| {s} | {ex['sector_weights'].get(s, 0):.1%} | {ex['benchmark_sector_weights'].get(s, 0):.1%} | {a:+.1%} |")
    L += ["", "## Scenarios (full repricing; hypothetical shocks)", "| Scenario | P&L $m | % NAV | IPS-003 |", "|---|---|---|---|"]
    L += [f"| {s['description']} | {s['pnl_musd']:+.2f} | {s['pnl_pct_nav']:+.2%} | {s.get('ips003_status', '-')} |" for s in sc]
    L += [f"", f"Reverse stress: a uniform {rv['uniform_spread_widening_bp']:.0f}bp spread widening produces a 10% NAV loss.", "",
          "## Concentration", f"- Top-5 issuers {ex['concentration']['top5_weight']:.1%}; effective number of issuers "
          f"{ex['concentration']['effective_number_of_issuers']:.1f}; sector active share {ex['sector_active_share']:.1%}."]
    md = "\n".join(L) + "\n"
    out = data.ART / "reports" / f"portfolio_risk_report_{month}.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(md)
    numbers = len(re.findall(r"-?\d+(?:\.\d+)?", md))
    return {"path": str(out.relative_to(data.ROOT)), "markdown": md, "seconds": round(time.time() - t0, 3), "figures_in_report": numbers}


# ----------------------------------------------------------------------------- workflow summarisation
def workflow_summary() -> dict:
    ev = data.workflow_events()
    by_team = ev.groupby("owner_team").size().to_dict()
    by_type = ev.groupby("event_type").size().to_dict()
    opened, closed = by_type.get("settlement_exception_opened", 0), by_type.get("settlement_exception_closed", 0)
    p_open, p_res = by_type.get("pricing_challenge_raised", 0), by_type.get("pricing_challenge_resolved", 0)
    psi = [float(x) for x in ev[ev.event_type == "model_monitoring_alert"].detail.str.extract(r"PSI (\d\.\d+)")[0].dropna()]
    days = ev.timestamp.str[:10]
    lines = [f"Week {days.min()} to {days.max()}: {len(ev)} logged events across {len(by_team)} teams.",
             f"Settlement exceptions: {opened} opened, {closed} closed (net {opened - closed:+d} on the register).",
             f"Pricing challenges: {p_open} raised, {p_res} resolved.",
             f"Limit warnings logged: {by_type.get('limit_warning', 0)}. Research notes published: {by_type.get('research_note_published', 0)}.",
             (f"Model monitoring: {len(psi)} DM-001 PSI alerts, max PSI {max(psi):.2f}"
              + (" - above the 0.25 action threshold; Model Risk to investigate." if psi and max(psi) > 0.25 else ".")) if psi else
             "Model monitoring: no alerts."]
    busiest = ev.groupby(days).size()
    return {"summary": lines, "events": int(len(ev)), "by_team": by_team, "by_type": by_type,
            "net_settlement_exceptions": int(opened - closed), "busiest_day": busiest.idxmax(), "max_psi": max(psi) if psi else None,
            "method": "Deterministic aggregation of the activity log (no language model); every sentence is a count over the log.",
            "label": data.LABEL}
