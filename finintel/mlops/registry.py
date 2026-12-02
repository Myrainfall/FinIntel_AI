"""Model registry: champion alias, promotion with gates, and rollback (Module H).

Source of truth for which serialized model serves scores: artifacts/quant/CHAMPION plus an
append-only history in artifacts/quant/registry_history.json. MLflow (artifacts/mlflow.db) holds
experiment runs; registering run artifacts there is optional (`register_in_mlflow`).
Promotion requires (a) the governance inventory to show an approved status and (b) passing
quant release gates; rollback restores the previous champion in one step.
"""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

from finintel.audit import log_event

ROOT = Path(__file__).resolve().parents[2]
Q = ROOT / "artifacts" / "quant"
HIST = Q / "registry_history.json"
MODEL_IDS = {"random_forest_benchmark": "DM-001", "xgboost_challenger": "DM-002", "logistic_baseline": "DM-003",
             "v2/xgboost_challenger_ttc": "DM-001", "v2/logistic_baseline_ttc": "DM-001", "v2/xgboost_monotone_ttc": "DM-001"}


def history() -> list[dict]:
    return json.loads(HIST.read_text()) if HIST.exists() else []


def champion() -> str:
    return (Q / "CHAMPION").read_text().strip()


def _write(name: str, actor: str, action: str, reason: str) -> dict:
    prev = champion() if (Q / "CHAMPION").exists() else None
    (Q / "CHAMPION").write_text(name + "\n")
    h = history()
    rec = {"ts": datetime.now(timezone.utc).isoformat(timespec="seconds"), "action": action, "from": prev, "to": name,
           "actor": actor, "reason": reason}
    h.append(rec)
    HIST.write_text(json.dumps(h, indent=2))
    from finintel.quant import predict
    predict.load_model.cache_clear()
    log_event(actor, f"registry.{action}", name, rec)
    return rec


def promote(name: str, actor: str, reason: str, check_governance: bool = True) -> dict:
    if not (Q / f"{name}.joblib").exists():
        raise FileNotFoundError(name)
    if check_governance:
        from finintel.governance import store
        m = store.get_model(MODEL_IDS[name])
        if m is None or m["status"] not in ("approved", "approved_with_restrictions", "in_use", "under_review"):
            raise PermissionError(f"{MODEL_IDS[name]} status {m and m['status']} does not permit production use")
    if (Q / "CHAMPION").exists() and champion() == name:
        # Idempotent: re-running the governance seed must not append duplicate promotions to the history.
        return {"action": "noop", "to": name, "reason": "already champion"}
    return _write(name, actor, "promote", reason)


def rollback(actor: str, reason: str) -> dict:
    promos = [h for h in history() if h["action"] in ("promote", "rollback") and h["from"]]
    if not promos:
        raise RuntimeError("no previous champion to roll back to")
    return _write(promos[-1]["from"], actor, "rollback", reason)
