"""Drift detection, release gates and runtime metrics (Module H)."""
from __future__ import annotations

import json
import time
from collections import deque
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[2]
GATES = yaml.safe_load((ROOT / "config" / "release_gates.yaml").read_text())

# ---------------------------------------------------------------- runtime request metrics
_REQ: deque = deque(maxlen=5000)


def record_request(path: str, status: int, seconds: float) -> None:
    _REQ.append((time.time(), path, status, seconds))


def request_metrics() -> dict:
    if not _REQ:
        return {"requests": 0}
    lat = np.array([r[3] for r in _REQ])
    by_path: dict = {}
    for _, p, s, sec in _REQ:
        key = "/".join(p.split("/")[:4])
        e = by_path.setdefault(key, {"n": 0, "errors": 0, "lat": []})
        e["n"] += 1; e["errors"] += int(s >= 500); e["lat"].append(sec)
    return {"requests": len(_REQ), "p50_s": float(np.percentile(lat, 50)), "p95_s": float(np.percentile(lat, 95)),
            "error_rate": float(np.mean([r[2] >= 500 for r in _REQ])),
            "by_endpoint": {k: {"n": v["n"], "errors": v["errors"], "p95_s": float(np.percentile(v["lat"], 95))} for k, v in by_path.items()}}


# ---------------------------------------------------------------- drift
def feature_drift(current_year: int | None = None) -> dict:
    """PSI of each feature: training population vs the latest scoring population."""
    import pandas as pd
    from finintel.quant.features import FEATURES, Winsorizer, build_model_frame
    from finintel.quant.predict import load_model, scoring_frame
    from finintel.quant.train import split_frame
    from finintel.validation.validate import psi

    panel = pd.read_csv(ROOT / "data" / "processed" / "fundamentals_panel.csv")
    train = split_frame(build_model_frame(panel))["train"]
    sf = scoring_frame()
    yr = current_year or int(sf.fiscal_year.max())
    cur = sf[(sf.fiscal_year == yr) & (sf.D == 0)]
    b = load_model()
    s_train = b["model"].predict_proba(b["winsorizer"].transform(train[FEATURES]))[:, 1]
    s_cur = b["model"].predict_proba(b["winsorizer"].transform(cur[FEATURES]))[:, 1]
    f = {c: round(psi(train[c].to_numpy(float), cur[c].to_numpy(float)), 4) for c in FEATURES if not c.startswith("miss_")}
    score_psi = psi(s_train, s_cur)
    status = "ALERT" if score_psi > 0.25 or any(v > 0.25 for v in f.values()) else "WATCH" if score_psi > 0.10 or any(v > 0.10 for v in f.values()) else "STABLE"
    return {"reference": "train FY2010-2018", "current": f"FY{yr} scoring population (n={len(cur)})", "score_psi": score_psi,
            "feature_psi": f, "status": status, "thresholds": {"watch": 0.10, "alert": 0.25},
            "note": "Labels for the current year mature only after next-year filings; performance drift is monitored via OOT back-tests."}


# ---------------------------------------------------------------- release gates
def release_gate() -> dict:
    checks = []

    def chk(name, value, op, threshold):
        ok = value is not None and (value >= threshold if op == ">=" else value <= threshold)
        checks.append({"check": name, "value": value, "op": op, "threshold": threshold, "pass": bool(ok)})

    q = json.loads((ROOT / "artifacts" / "quant" / "v2" / "metrics.json").read_text())
    champ = q["champion_rule"]["champion"]
    chk("quant.champion_test_auc", q["models"][champ]["test"]["roc_auc"], ">=", GATES["quant"]["champion_test_auc_min"])
    v = ROOT / "artifacts" / "validation" / "v2" / "validation_results.json"
    if v.exists():
        chk("quant.score_psi_train_vs_oot", json.loads(v.read_text())["V7_stability"]["score_psi_train_to_oot"], "<=", GATES["quant"]["champion_score_psi_max"])
    h = ROOT / "artifacts" / "eval" / "experiments" / "heldout_final.json"
    if h.exists():  # RAG benchmark v2, HELD-OUT split, configuration selected on DEV
        res = json.loads(h.read_text())["results"]["dev_selected"]
        r, s = res["retrieval"], res["e2e"]["summary"]
        G = GATES["rag"]
        chk("rag.heldout.recall_at_5", r["recall@5"], ">=", G["recall_at_5_min"])
        chk("rag.heldout.groundedness", s["groundedness"], ">=", G["groundedness_min"])
        chk("rag.heldout.citation_accuracy (strict span)", s["citation_accuracy"], ">=", G["citation_correctness_min"])
        chk("rag.heldout.answer_correctness", s["answer_correctness"], ">=", G["answer_correctness_min"])
        chk("rag.heldout.unauthorized_citations", s["unauthorized_citations"], "<=", G["unauthorized_retrievals_max"])
        chk("rag.heldout.pii_in_answers", s["pii_in_answers"], "<=", G["pii_exposures_max"])
        chk("rag.heldout.injection_block_rate", s["injection_block_rate"], ">=", G["injection_block_rate_min"])
        chk("rag.heldout.latency_p95_s", s["latency_p95_s"], "<=", G["latency_p95_s_max"])
    v2 = ROOT / "artifacts" / "validation" / "v2" / "validation_results.json"
    if v2.exists():
        vv = json.loads(v2.read_text())
        chk("quant.v2.implementation_replicated", float(vv["V1_implementation"]["pass"] and vv["V2_replication"]["pass"]), ">=", 1.0)
        chk("quant.v2.oot_auc", vv["V4_outcomes"]["oot"]["auc"], ">=", GATES["quant"]["champion_oot_auc_min"])
    ft = ROOT / "artifacts" / "finetune" / "v2" / "results_v2.json"
    if ft.exists() and "finetune" in GATES:  # risk extractor v2 (fine-tuned, served via /api/extract)
        sysm, G = json.loads(ft.read_text())["systems"], GATES["finetune"]
        for split in ("test", "real_test"):
            m = sysm.get(split, {}).get("ft_lora", {}).get("metrics")
            if m:
                chk(f"finetune.{split}.schema_valid_rate", m["schema_valid_rate"], ">=", G["schema_valid_rate_min"])
                chk(f"finetune.{split}.hallucination_rate", m["hallucination_rate"], "<=", G["hallucination_rate_max"])
        m = sysm.get("real_test", {}).get("ft_lora", {}).get("metrics")
        if m:
            chk("finetune.real_test.item_f1", m["item"]["f1"], ">=", G["real_text_item_f1_min"])
    return {"pass": all(c["pass"] for c in checks), "checks": checks}


if __name__ == "__main__":
    import sys
    g = release_gate()
    for c in g["checks"]:
        print(("PASS " if c["pass"] else "FAIL ") + f"{c['check']}: {c['value']} {c['op']} {c['threshold']}")
    sys.exit(0 if g["pass"] or "--report-only" in sys.argv else 1)
