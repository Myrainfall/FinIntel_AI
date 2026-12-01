"""Operational intelligence (Module G).

  * natural-language procedure search      -> RAG restricted to doc_type=procedure
  * workflow summaries                     -> first sentence of each procedure section, cited
  * document classification (OPS-001)      -> TF-IDF + logistic regression, grouped CV by document
  * structured extraction                  -> deterministic regex extraction of thresholds/owners/deadlines
  * exception identification               -> OP-001 v2 rules over a synthetic settlement file
  * before/after evaluation                -> manual 10% sampling vs full-population rule engine
  * research report / IC memo drafting     -> templates filled ONLY with computed figures + cited evidence
"""
from __future__ import annotations

import json
import re
import time
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from finintel.rag.documents import chunk_documents, load_corpus
from finintel.rag.index import tokenize

ROOT = Path(__file__).resolve().parents[2]
OPS = ROOT / "data" / "ops"
OUT = ROOT / "artifacts" / "ops"


# ------------------------------------------------------------------ procedures
def procedure_summary(doc_id: str) -> dict:
    docs = [d for d in load_corpus() if d.doc_id == doc_id]
    d = max(docs, key=lambda x: x.version)
    steps = []
    for loc, text in d.sections:
        if loc == "§ Preamble" or loc.startswith("§ " + d.title):
            continue
        first = re.split(r"(?<=[.!?])\s+", text.strip())[0]
        steps.append({"section": loc, "summary": first, "citation": f"{d.title} v{d.version} {loc}"})
    return {"doc_id": doc_id, "title": d.title, "version": d.version, "effective_date": d.effective_date, "steps": steps}


EXTRACT_PATTERNS = {
    "deadlines": r"\b(T\+\d+ business days?|within (?:one|two|three|ten|\d+) business days?|within \d+ days|same day|by \d{1,2}:\d{2} ET|\d+ days)\b",
    "amounts": r"\$\d+(?:\.\d+)? (?:million|billion)",
    "percentages": r"\b\d+(?:\.\d+)?%",
    "roles": r"\b(Head of Operations|portfolio manager|Chief Risk Officer|Compliance|Risk|investment committee|Valuation Committee|Head of Credit Research)\b",
}


def extract_rules(doc_id: str) -> dict:
    docs = [d for d in load_corpus() if d.doc_id == doc_id]
    d = max(docs, key=lambda x: x.version)
    out = {"doc_id": doc_id, "version": d.version, "rules": []}
    for loc, text in d.sections:
        for sent in re.split(r"(?<=[.!?])\s+", text):
            found = {k: sorted(set(re.findall(p, sent, re.I))) for k, p in EXTRACT_PATTERNS.items()}
            if any(found[k] for k in ("deadlines", "amounts", "percentages")):
                out["rules"].append({"section": loc, "text": sent.strip(), **{k: v for k, v in found.items() if v}})
    return out


# ------------------------------------------------------------------ classification (OPS-001)
def train_classifier() -> dict:
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import classification_report, f1_score
    from sklearn.model_selection import GroupKFold
    from sklearn.pipeline import make_pipeline

    chunks = chunk_documents(load_corpus())
    X = [c.text.split("\n", 1)[-1] for c in chunks]  # drop the title header: classify on content only
    y = np.array([c.doc.doc_type for c in chunks])
    groups = np.array([c.doc.doc_id for c in chunks])  # all chunks of a document stay in one fold
    preds = np.empty(len(y), dtype=object)
    for tr, te in GroupKFold(n_splits=5).split(X, y, groups):
        clf = make_pipeline(TfidfVectorizer(tokenizer=tokenize, token_pattern=None, ngram_range=(1, 2), sublinear_tf=True),
                            LogisticRegression(max_iter=2000, class_weight="balanced"))
        clf.fit([X[i] for i in tr], y[tr])
        preds[te] = clf.predict([X[i] for i in te])
    rep = classification_report(y, preds, output_dict=True, zero_division=0)
    res = {"n_chunks": len(y), "n_documents": int(len(set(groups))), "cv": "GroupKFold(5) by document",
           "accuracy": float((preds == y).mean()), "macro_f1": float(f1_score(y, preds, average="macro")),
           "per_class": {k: {m: round(v[m], 3) for m in ("precision", "recall", "f1-score", "support")}
                         for k, v in rep.items() if isinstance(v, dict) and k not in ("macro avg", "weighted avg")},
           "majority_class_baseline": float(pd.Series(y).value_counts(normalize=True).iloc[0])}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "classifier_eval.json").write_text(json.dumps(res, indent=2))
    return res


# ------------------------------------------------------------------ settlement exceptions
def make_settlements(n: int = 2000, seed: int = 11) -> pd.DataFrame:
    """SYNTHETIC trade settlement file with seeded, labelled exceptions (ground truth)."""
    rng = np.random.default_rng(seed)
    cps = [f"CP{i:02d}" for i in range(1, 16)]
    start = date(2026, 10, 1)
    rows = []
    for i in range(n):
        td = start + timedelta(days=int(rng.integers(0, 40)))
        notional = float(np.round(rng.lognormal(14.2, 0.9), -3))
        qty = int(notional / 100)
        px = float(np.round(rng.uniform(70, 105), 3))
        r = {"trade_id": f"T{i:05d}", "trade_date": td.isoformat(), "contractual_settle": (td + timedelta(days=1)).isoformat(),
             "counterparty": rng.choice(cps, p=None), "notional_usd": notional, "oms_qty": qty, "custodian_qty": qty,
             "oms_price": px, "custodian_price": px, "settled_date": (td + timedelta(days=1)).isoformat(), "seeded_exception": ""}
        u = rng.random()
        if u < 0.03:   # failed / late settlement
            late = int(rng.integers(1, 5))
            r["settled_date"] = "" if rng.random() < 0.4 else (td + timedelta(days=1 + late)).isoformat()
            r["seeded_exception"] = "late_or_failed"
        elif u < 0.05:  # quantity mismatch
            r["custodian_qty"] = int(qty * (1 + rng.choice([-1, 1]) * rng.uniform(0.003, 0.05)))
            r["seeded_exception"] = "quantity_mismatch"
        elif u < 0.065:  # price mismatch
            r["custodian_price"] = round(px * (1 + rng.choice([-1, 1]) * rng.uniform(0.003, 0.02)), 3)
            r["seeded_exception"] = "price_mismatch"
        elif u < 0.08:  # benign tiny price rounding (NOT an exception under 0.25% tolerance)
            r["custodian_price"] = round(px * (1 + rng.uniform(-0.001, 0.001)), 3)
        rows.append(r)
    df = pd.DataFrame(rows)
    OPS.mkdir(parents=True, exist_ok=True)
    df.to_csv(OPS / "settlements_synthetic.csv", index=False)
    return df


def detect_exceptions(df: pd.DataFrame, as_of: str = "2026-11-15") -> pd.DataFrame:
    """OP-001 v2 rules, deterministic."""
    d = df.copy()
    settled = pd.to_datetime(d.settled_date, errors="coerce")
    contractual = pd.to_datetime(d.contractual_settle)
    d["late_or_failed"] = settled.isna() & (contractual <= pd.Timestamp(as_of)) | (settled > contractual)
    d["qty_break"] = (d.custodian_qty - d.oms_qty).abs() / d.oms_qty > 0.0025
    d["price_break"] = (d.custodian_price - d.oms_price).abs() / d.oms_price > 0.0025
    d["is_exception"] = d.late_or_failed | d.qty_break | d.price_break
    d["escalate_pm_same_day"] = d.is_exception & (d.notional_usd > 2_000_000)
    exc = d[d.is_exception].copy()
    exc["trade_date"] = pd.to_datetime(exc.trade_date)
    repeat = set()
    for cp, g in exc.sort_values("trade_date").groupby("counterparty"):
        t = g.trade_date.tolist()
        for i in range(len(t)):
            if sum(1 for x in t if t[i] - timedelta(days=30) < x <= t[i]) >= 3:
                repeat.add(cp)
    d["report_to_risk_repeat_cp"] = d.is_exception & d.counterparty.isin(repeat)
    return d


def before_after_evaluation(seeds: int = 50, minutes_per_manual_check: float = 3.0) -> dict:
    """BEFORE: legacy manual review of a random 10% sample. AFTER: rule engine on 100%.
    Recall/precision are MEASURED against seeded ground truth. Analyst time is an ASSUMPTION
    (minutes_per_manual_check), stated explicitly and not measured."""
    df = pd.read_csv(OPS / "settlements_synthetic.csv") if (OPS / "settlements_synthetic.csv").exists() else make_settlements()
    truth = df.seeded_exception.fillna("") != ""
    t0 = time.time()
    det = detect_exceptions(df)
    runtime = time.time() - t0
    flagged = det.is_exception.to_numpy()
    tp = int((flagged & truth).sum())
    after = {"recall": tp / int(truth.sum()), "precision": tp / max(int(flagged.sum()), 1), "items_flagged": int(flagged.sum()),
             "runtime_seconds": runtime, "analyst_reviews": int(flagged.sum()),
             "assumed_analyst_minutes": float(flagged.sum() * minutes_per_manual_check)}
    rng = np.random.default_rng(0)
    rec = []
    for _ in range(seeds):
        sample = rng.random(len(df)) < 0.10
        rec.append((sample & truth).sum() / truth.sum())
    before = {"recall_mean": float(np.mean(rec)), "recall_p5_p95": [float(np.quantile(rec, 0.05)), float(np.quantile(rec, 0.95))],
              "analyst_reviews": int(0.10 * len(df)), "assumed_analyst_minutes": float(0.10 * len(df) * minutes_per_manual_check)}
    res = {"population": int(len(df)), "true_exceptions": int(truth.sum()), "before_manual_10pct_sample": before,
           "after_rule_engine_full_population": after,
           "escalations": {"pm_same_day": int(det.escalate_pm_same_day.sum()), "repeat_counterparties_to_risk": int(det.report_to_risk_repeat_cp.any() and det[det.report_to_risk_repeat_cp].counterparty.nunique())},
           "assumption": f"{minutes_per_manual_check} analyst minutes per manual trade check (illustrative, not measured)",
           "data": "SYNTHETIC settlement file with seeded exceptions (finintel/ops/workflows.py::make_settlements)"}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "before_after.json").write_text(json.dumps(res, indent=2))
    return res


# ------------------------------------------------------------------ drafting
def research_report_markdown(dossier: dict) -> str:
    d, s, p = dossier, dossier["distress_model"], dossier["position"]
    L = [f"# DRAFT credit research note — {d['issuer']} ({d['ticker']})", "",
         "_AI-assisted draft. Figures computed by approved systems (PA-001, DM-001); text evidence quoted with citations. "
         "Analyst must verify before publication (OP-003 §3)._", "",
         "## Position (hypothetical fund)",
         f"- Market value ${p['market_value_musd']:.2f}m ({100 * p['weight']:.2f}% of NAV); YTM {100 * p['ytm']:.2f}%; "
         f"modified duration {p['modified_duration']:.2f}; DV01 ${p['dv01_usd']:,.0f}; internal rating {d['internal_rating']}.", "",
         "## Distress-proxy model (DM-001)"]
    if s.get("status") == "scored":
        L.append(f"- Score {s['score']:.3f} (percentile {s['percentile']:.0f} of FY{s['fiscal_year']} population); "
                 f"{'ABOVE' if s['elevated'] else 'below'} the review threshold {s['threshold']:.3f}.")
        L += [f"  - {x['description']}: {x['effect']} (SHAP {x['shap']:+.3f})" for x in s.get("drivers", [])[:4]]
    else:
        L.append(f"- {s.get('message', s.get('status'))}")
    L.append(f"- {s['label_caveat']} Model status: {s['governance']['status']}.")
    if d["research_history"]:
        L += ["", "## Research view history"] + [f"- {r['effective_date']} v{r['version']}: {r['outlook']} / {r['recommendation']}" for r in d["research_history"]]
    L += ["", "## Documentary evidence"]
    for e in d["evidence"]:
        L += [f"**Q: {e['question']}**", e["answer"]]
        L += [f"  [{c['n']}] {c['title']} — {c['locator']} (effective {c['effective_date']}, v{c['version']})" for c in e["citations"]]
        L.append("")
    return "\n".join(L)


def ic_memo_markdown(alerts: list[dict], limits: list[dict]) -> str:
    L = ["# DRAFT Investment Committee memorandum — research alerts and limit status", "",
         "_AI-assisted draft from deterministic analytics. For committee review; no decision is implied._", "",
         "## Limit utilisation", "", "| Limit | Subject | Value | Limit | Status |", "|---|---|---|---|---|"]
    for l in limits:
        fmt = (lambda v: f"{v:.2f}") if "duration" in l["description"].lower() else (lambda v: f"{100 * v:.1f}%")
        L.append(f"| {l['limit_id']} {l['description']} | {l['subject']} | {fmt(l['value'])} | {fmt(l['limit'])} | {l['status']} |")
    L += ["", "## Issuers requiring additional research", ""]
    for a in alerts:
        if a["priority"] in ("High", "Medium"):
            L.append(f"- **{a['issuer']} ({a['ticker']})** — {a['priority']} priority, {100 * a['weight']:.2f}% NAV: " + "; ".join(a["reasons"]))
    L += ["", "## Decisions requested", "1. Confirm research updates for High-priority issuers within 30 days (OP-003 §1).",
          "2. Review sectors in WARNING status against the 20% sector limit (OP-002 §2)."]
    return "\n".join(L)
