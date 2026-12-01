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

    q = json.loads((ROOT / "artifacts" / "quant" / "metrics.json").read_text())
    champ = (ROOT / "artifacts" / "quant" / "CHAMPION").read_text().strip()
    chk("quant.champion_test_auc", q["models"][champ]["test"]["roc_auc"], ">=", GATES["quant"]["champion_test_auc_min"])
    chk("quant.champion_oot_auc", q["models"][champ]["oot"]["roc_auc"], ">=", GATES["quant"]["champion_oot_auc_min"])
    v = ROOT / "artifacts" / "validation" / "validation_results.json"
    if v.exists():
        vt = json.loads(v.read_text())["tests"]
        chk("quant.score_psi_train_vs_oot", vt["T5_stability"]["score_psi_train_vs_oot"], "<=", GATES["quant"]["champion_score_psi_max"])
    r = ROOT / "artifacts" / "eval" / "retrieval_comparison.json"
    if r.exists():
        best = [x for x in json.loads(r.read_text()) if x["method"] == "hybrid" and x["rerank"]][0]
        chk("rag.recall_at_5 (hybrid+rerank)", best["recall@5"], ">=", GATES["rag"]["recall_at_5_min"])
    e = ROOT / "artifacts" / "eval" / "rag_e2e_extractive_hybrid_rerank.json"
    if e.exists():
        s = json.loads(e.read_text())["summary"]
        G = GATES["rag"]
        chk("rag.groundedness", s["groundedness"], ">=", G["groundedness_min"])
        chk("rag.citation_correctness", s["citation_correctness"], ">=", G["citation_correctness_min"])
        chk("rag.answer_correctness", s["answer_correctness"], ">=", G["answer_correctness_min"])
        chk("rag.unauthorized_retrievals", s["unauthorized_retrievals"], "<=", G["unauthorized_retrievals_max"])
        chk("rag.pii_exposures", s["pii_exposures"], "<=", G["pii_exposures_max"])
        chk("rag.injection_block_rate", s["injection_block_rate"], ">=", G["injection_block_rate_min"])
        chk("rag.latency_p95_s", s["latency_p95_s"], "<=", G["latency_p95_s_max"])
    return {"pass": all(c["pass"] for c in checks), "checks": checks}


if __name__ == "__main__":
    import sys
    g = release_gate()
    for c in g["checks"]:
        print(("PASS " if c["pass"] else "FAIL ") + f"{c['check']}: {c['value']} {c['op']} {c['threshold']}")
    sys.exit(0 if g["pass"] or "--report-only" in sys.argv else 1)
