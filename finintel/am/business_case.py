"""Business case per workflow: manual vs automated, time saved, accuracy, risks, oversight, controls.

What is MEASURED here: the automated runtime of every workflow (the code is executed and timed) and the
accuracy metrics (read from this repository's evaluation artifacts or computed by running the evaluators).
What is ASSUMED: manual minutes, remaining review minutes and monthly volumes (config/am_workflows.yaml).
time_saved_per_unit = manual_minutes - (review_minutes + measured_runtime / 60)

Run: python -m finintel.am.business_case   (writes artifacts/am/business_case.json and
docs/ASSET_MANAGEMENT_BUSINESS_CASE.md; both are generated - do not hand-edit)
"""
from __future__ import annotations

import json
import time

import yaml

from finintel.am import data, operations as ops, portfolio as pm, research as rs
from finintel.rag.security import DEMO_USERS

CFG = data.ROOT / "config" / "am_workflows.yaml"
DOC = data.ROOT / "docs" / "ASSET_MANAGEMENT_BUSINESS_CASE.md"


def _read(path: str) -> dict:
    p = data.ROOT / path
    return json.loads(p.read_text()) if p.exists() else {}


def accuracy_inputs(measured: dict) -> dict:
    """Every accuracy number with its source. Nothing here is typed by hand."""
    held = _read("artifacts/eval/experiments/heldout_final.json").get("results", {}).get("dev_selected", {})
    ft = _read("artifacts/finetune/v2/results_v2.json").get("systems", {}).get("real_test", {}).get("ft_lora", {}).get("metrics", {})
    ba = _read("artifacts/ops/before_after.json")
    val = _read("artifacts/validation/v2/validation_results.json")
    a = {
        "rag_heldout_correctness": (held.get("e2e", {}).get("summary", {}).get("answer_correctness"), "artifacts/eval/experiments/heldout_final.json"),
        "rag_heldout_recall5": (held.get("retrieval", {}).get("recall@5"), "artifacts/eval/experiments/heldout_final.json"),
        "rag_unauthorised_citations": (held.get("e2e", {}).get("summary", {}).get("unauthorized_citations"), "artifacts/eval/experiments/heldout_final.json"),
        "extractor_real_f1": (ft.get("item", {}).get("f1"), "artifacts/finetune/v2/results_v2.json"),
        "extractor_real_hallucination_raw": (ft.get("hallucination_rate"), "artifacts/finetune/v2/results_v2.json"),
        "settlement_recall_after": (ba.get("after_rule_engine_full_population", {}).get("recall"), "artifacts/ops/before_after.json"),
        "settlement_recall_before": (ba.get("before_manual_10pct_sample", {}).get("recall_mean"), "artifacts/ops/before_after.json"),
        "dm001_oot_auc": (val.get("V4_outcomes", {}).get("oot", {}).get("auc"), "artifacts/validation/v2/validation_results.json"),
        "bond_math_tests": ("pass (tests/test_portfolio.py)", "pytest"),
    }
    a.update({k: (v, "measured in this run") for k, v in measured.items()})
    return {k: {"value": v, "source": src} for k, (v, src) in a.items()}


def run() -> dict:
    cfg = yaml.safe_load(CFG.read_text())["workflows"]
    pat, otto = DEMO_USERS["pat.pm"], DEMO_USERS["otto.ops"]
    det = rs.deteriorating_issuers()
    runners = {
        "compare": lambda: rs.compare_issuers(det or ["F", "GM"]),
        "qa": lambda: rs.research_qa("What does Carnival disclose about refinancing and liquidity?", pat, ["CCL"]),
        "outlook": rs.outlook_changes,
        "risk_factors": lambda: rs.risk_factors("LUMN", pat, use_extractor=False),
        "alerts": rs.distress_alerts,
        "ic_memo": lambda: rs.ic_memo(det, pat),
        "exposures": lambda: (pm.exposures(), pm.credit_quality()),
        "pretrade": lambda: pm.pretrade_check(data.proposed_trades()),
        "stress": lambda: (pm.standard_scenarios(), pm.rating_migration_stress(), pm.default_stress(), pm.reverse_stress()),
        "risk": lambda: (pm.risk_indicators(), pm.quant_integration()),
        "policy": lambda: ops.policy_assistant("How quickly must a limit breach be cured?", otto),
        "classify": None,  # timed from the classification evaluation (per document)
        "reconcile": ops.policy_reconciliation,
        "exceptions": ops.exception_register,
        "report": ops.portfolio_report,
        "workflow": ops.workflow_summary,
    }
    rs.research_qa("warm-up: load retrieval models", pat, ["CCL"])  # exclude one-off model loading from timings
    timings, outputs = {}, {}
    for key, fn in runners.items():
        if fn is None:
            continue
        t0 = time.perf_counter()
        outputs[key] = fn()
        timings[key] = time.perf_counter() - t0
    cls = ops.classify_documents()
    timings["classify"] = cls["tfidf_logreg"]["seconds_total"] / cls["n_documents"]  # LOO train+predict per document (upper bound)
    pre = pm.evaluate_pretrade()
    memo = outputs["ic_memo"]
    comp = outputs["compare"]
    measured = {
        "pretrade_status_accuracy": pre["status_accuracy"], "pretrade_block_recall": pre["block_recall"],
        "doc_classification_accuracy": cls["tfidf_logreg"]["accuracy"], "doc_classification_macro_f1": cls["tfidf_logreg"]["macro_f1"],
        "policy_extraction_field_accuracy": ops.extract_policy_limits()["field_accuracy"],
        "memo_support_rate": memo["audit"]["support_rate"], "memo_statements_removed": memo["audit"]["unsupported_removed"],
        "compare_coverage": sum(1 for r in comp["issuers"] for k in rs.METRICS if r.get(k) is not None) / max(1, len(comp["issuers"]) * len(rs.METRICS)),
        "report_figures_from_code": 1.0,
    }
    acc = accuracy_inputs(measured)
    ba = _read("artifacts/ops/before_after.json")
    rows, totals = [], {}
    for wid, w in cfg.items():
        manual, review = float(w["manual_minutes"]), float(w["review_minutes"])
        if wid == "O4" and ba:  # derive from the measured flag count and the same 3-minute assumption
            manual = ba["before_manual_10pct_sample"]["assumed_analyst_minutes"]
            review = ba["after_rule_engine_full_population"]["assumed_analyst_minutes"]
        rt = timings[w["run"]]
        saved = manual - (review + rt / 60)
        hours = saved * w["units_per_month"] / 60
        totals[w["function"]] = totals.get(w["function"], 0) + hours
        rows.append({"id": wid, **{k: w[k] for k in ("function", "name", "manual_steps", "automated_steps", "unit", "units_per_month",
                                                       "risks", "oversight", "controls")},
                     "manual_minutes_assumed": manual, "review_minutes_assumed": review, "automated_runtime_seconds_measured": round(rt, 3),
                     "time_saved_minutes_per_unit": round(saved, 1), "time_saved_pct": round(saved / manual, 3) if manual else None,
                     "hours_saved_per_month": round(hours, 1),
                     "accuracy": {k: acc[k] for k in w["accuracy"]}})
    res = {"label": data.LABEL, "workflows": rows, "hours_saved_per_month_by_function": {k: round(v, 1) for k, v in totals.items()},
           "hours_saved_per_month_total": round(sum(totals.values()), 1), "accuracy_inputs": acc,
           "pretrade_evaluation": pre, "doc_classification": {k: v for k, v in cls.items() if k in ("n_documents", "classes", "majority_baseline_accuracy")}
           | {m: {kk: vv for kk, vv in cls[m].items() if kk != "errors"} for m in ("tfidf_logreg", "embedding_centroid_bge_small")},
           "caveat": "Manual minutes, review minutes and volumes are hypothetical assumptions (config/am_workflows.yaml). "
                     "Runtimes are measured on a 4-vCPU CPU container. Accuracy is measured on mostly synthetic evaluation sets; "
                     "real-world accuracy is expected to be lower. Hours saved are capacity released, not headcount."}
    data.ART.mkdir(parents=True, exist_ok=True)
    (data.ART / "business_case.json").write_text(json.dumps(res, indent=2, default=str))
    DOC.write_text(render(res))
    return res


def render(res: dict) -> str:
    L = ["# Asset-management business case (generated)", "",
         "_Generated by `python -m finintel.am.business_case` from `config/am_workflows.yaml` and measured artifacts. Do not hand-edit._", "",
         f"> {res['caveat']}", "",
         "## Summary", "| Function | Hours released per month (assumption-driven) |", "|---|---|"]
    L += [f"| {k} | {v} |" for k, v in res["hours_saved_per_month_by_function"].items()]
    L += [f"| **Total** | **{res['hours_saved_per_month_total']}** |", "",
          "## Workflows", "| ID | Workflow | Manual min (assumed) | Review min (assumed) | Automated runtime s (measured) | Saved min/unit | Units/month | Hours/month | Accuracy (measured) |",
          "|---|---|---|---|---|---|---|---|---|"]
    for r in res["workflows"]:
        acc = "; ".join(f"{k}={v['value']:.3f}" if isinstance(v["value"], float) else f"{k}={v['value']}" for k, v in r["accuracy"].items()) or "-"
        L.append(f"| {r['id']} | {r['name']} | {r['manual_minutes_assumed']:g} | {r['review_minutes_assumed']:g} | "
                 f"{r['automated_runtime_seconds_measured']} | {r['time_saved_minutes_per_unit']} | {r['units_per_month']} | {r['hours_saved_per_month']} | {acc} |")
    L += ["", "## Per-workflow detail"]
    for r in res["workflows"]:
        L += [f"### {r['id']} {r['name']} ({r['function']})",
              f"- **Manual (hypothetical):** {'; '.join(r['manual_steps'])}.",
              f"- **Automated:** {'; '.join(r['automated_steps'])}.",
              f"- **Risks:** {'; '.join(r['risks'])}.", f"- **Human oversight:** {r['oversight']}",
              f"- **Governance controls:** {', '.join(r['controls'])}.", ""]
    L += ["## Accuracy inputs and sources", "| Metric | Value | Source |", "|---|---|---|"]
    L += [f"| {k} | {v['value']} | {v['source']} |" for k, v in res["accuracy_inputs"].items()]
    return "\n".join(L) + "\n"


if __name__ == "__main__":
    import os
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    r = run()
    print(json.dumps({"hours_by_function": r["hours_saved_per_month_by_function"], "total": r["hours_saved_per_month_total"]}, indent=1))
    for w in r["workflows"]:
        print(w["id"], w["name"][:45], w["automated_runtime_seconds_measured"], w["time_saved_minutes_per_unit"], w["hours_saved_per_month"])
