"""Model risk management system of record (Module D).

SQLite tables: models, validations, findings, challenges, changes, approvals.
Every write goes through functions here, which (a) enforce workflow rules and (b) write a
hash-chained audit event. The governance *policy* encoded here (tiering formula, workflow
states, independence rule) belongs to the fictional firm; SR 26-2 itself is principles-based
and "does not set forth enforceable standards or prescriptive requirements" (SR 26-2 §I).
"""
from __future__ import annotations

import json
import sqlite3
from datetime import date, datetime, timezone
from pathlib import Path

from finintel.audit import log_event

ROOT = Path(__file__).resolve().parents[2]
DB = ROOT / "artifacts" / "governance.db"

SCHEMA = """
CREATE TABLE IF NOT EXISTS models (
  model_id TEXT PRIMARY KEY, name TEXT, version TEXT, model_class TEXT, sr26_2_scope TEXT, scope_rationale TEXT,
  owner TEXT, developer TEXT, business_use TEXT, intended_use TEXT, prohibited_use TEXT, methodology TEXT,
  vendor TEXT, exposure INTEGER, purpose INTEGER, inherent_risk INTEGER, materiality TEXT, tier INTEGER,
  status TEXT, use_restrictions TEXT, dependencies TEXT, artifacts TEXT, last_validated TEXT, next_review TEXT,
  created_at TEXT, updated_at TEXT);
CREATE TABLE IF NOT EXISTS validations (
  validation_id INTEGER PRIMARY KEY AUTOINCREMENT, model_id TEXT, validator TEXT, scope TEXT, status TEXT,
  conclusion TEXT, report_path TEXT, started_at TEXT, completed_at TEXT);
CREATE TABLE IF NOT EXISTS findings (
  finding_id INTEGER PRIMARY KEY AUTOINCREMENT, model_id TEXT, validation_id INTEGER, severity TEXT, title TEXT,
  description TEXT, owner TEXT, due_date TEXT, status TEXT, remediation TEXT, created_at TEXT, closed_at TEXT);
CREATE TABLE IF NOT EXISTS challenges (
  challenge_id INTEGER PRIMARY KEY AUTOINCREMENT, model_id TEXT, raised_by TEXT, topic TEXT, challenge TEXT,
  response TEXT, outcome TEXT, created_at TEXT);
CREATE TABLE IF NOT EXISTS changes (
  change_id INTEGER PRIMARY KEY AUTOINCREMENT, model_id TEXT, from_version TEXT, to_version TEXT, change_type TEXT,
  description TEXT, materiality TEXT, revalidation_required INTEGER, requested_by TEXT, status TEXT, created_at TEXT);
CREATE TABLE IF NOT EXISTS approvals (
  approval_id INTEGER PRIMARY KEY AUTOINCREMENT, model_id TEXT, decision TEXT, restrictions TEXT, approver TEXT,
  rationale TEXT, created_at TEXT);
"""

STATUSES = ["proposed", "in_development", "pending_validation", "in_validation", "approved",
            "approved_with_restrictions", "rejected", "in_use", "under_review", "retired"]
TRANSITIONS = {
    "proposed": {"in_development", "retired"},
    "in_development": {"pending_validation", "retired"},
    "pending_validation": {"in_validation", "in_development"},
    "in_validation": {"approved", "approved_with_restrictions", "rejected", "in_development"},
    "approved": {"in_use", "under_review", "retired"},
    "approved_with_restrictions": {"in_use", "under_review", "retired"},
    "rejected": {"in_development", "retired"},
    "in_use": {"under_review", "retired"},
    "under_review": {"in_use", "in_development", "approved_with_restrictions", "retired"},
    "retired": set(),
}


MODEL_COLUMNS = {part.split()[0] for part in SCHEMA.split("CREATE TABLE IF NOT EXISTS models (")[1].split(");")[0].split(",")}


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def conn() -> sqlite3.Connection:
    DB.parent.mkdir(parents=True, exist_ok=True)
    c = sqlite3.connect(DB)
    c.row_factory = sqlite3.Row
    c.executescript(SCHEMA)
    return c


def rows(sql: str, args: tuple = ()) -> list[dict]:
    with conn() as c:
        return [dict(r) for r in c.execute(sql, args).fetchall()]


# --------------------------------------------------------------------- materiality & tiering
def assess_materiality(exposure: int, purpose: int, inherent_risk: int) -> tuple[str, int]:
    """Firm policy implementing SR 26-2 §III concepts:
       - "Model purpose, together with model exposure, determines model materiality."
       - "The overall magnitude of model risk reflects a model's inherent risk in the context
          of model materiality."
    Scores are 1 (low) .. 5 (high).
       materiality_score = max(exposure, purpose)          (either dimension can make it material)
       materiality: High >= 4, Medium = 3, Low <= 2
       risk_score = materiality_score * inherent_risk  (1..25)
       Tier 1 >= 12, Tier 2 >= 6, else Tier 3
    """
    m = max(exposure, purpose)
    materiality = "High" if m >= 4 else "Medium" if m == 3 else "Low"
    score = m * inherent_risk
    tier = 1 if score >= 12 else 2 if score >= 6 else 3
    return materiality, tier


# --------------------------------------------------------------------- inventory
def upsert_model(actor: str, **m) -> dict:
    m.setdefault("status", "proposed")
    m["materiality"], m["tier"] = assess_materiality(m["exposure"], m["purpose"], m["inherent_risk"])
    for k in ("artifacts", "dependencies"):
        if isinstance(m.get(k), (list, dict)):
            m[k] = json.dumps(m[k])
    m["updated_at"] = now()
    unknown = set(m) - MODEL_COLUMNS  # column names are interpolated into SQL below: allow-list them (bandit B608)
    if unknown:
        raise ValueError(f"unknown model fields: {sorted(unknown)}")
    existing = rows("SELECT model_id FROM models WHERE model_id=?", (m["model_id"],))
    with conn() as c:
        if existing:
            cols = ", ".join(f"{k}=?" for k in m if k != "model_id")
            c.execute(f"UPDATE models SET {cols} WHERE model_id=?", (*[v for k, v in m.items() if k != "model_id"], m["model_id"]))  # nosec B608: keys allow-listed (MODEL_COLUMNS)
        else:
            m["created_at"] = m["updated_at"]
            c.execute(f"INSERT INTO models ({', '.join(m)}) VALUES ({', '.join('?' * len(m))})", tuple(m.values()))  # nosec B608: keys allow-listed (MODEL_COLUMNS)
    log_event(actor, "mrm.model_upsert", m["model_id"], {"tier": m["tier"], "status": m["status"]})
    return get_model(m["model_id"])


def get_model(model_id: str) -> dict | None:
    r = rows("SELECT * FROM models WHERE model_id=?", (model_id,))
    if not r:
        return None
    d = r[0]
    for k in ("artifacts", "dependencies"):
        try:
            d[k] = json.loads(d[k]) if d[k] else []
        except (TypeError, json.JSONDecodeError):
            pass
    return d


def list_models() -> list[dict]:
    return [get_model(r["model_id"]) for r in rows("SELECT model_id FROM models ORDER BY tier, model_id")]


def transition(actor: str, model_id: str, new_status: str, note: str = "") -> dict:
    m = get_model(model_id)
    if m is None:
        raise KeyError(model_id)
    if new_status not in TRANSITIONS[m["status"]]:
        raise ValueError(f"illegal transition {m['status']} -> {new_status}")
    if new_status in ("approved", "approved_with_restrictions", "in_use"):
        open_high = rows("SELECT count(*) n FROM findings WHERE model_id=? AND severity='High' AND status!='closed'", (model_id,))[0]["n"]
        if open_high and new_status == "approved":
            raise ValueError("cannot grant unrestricted approval with open High findings")
    with conn() as c:
        c.execute("UPDATE models SET status=?, updated_at=? WHERE model_id=?", (new_status, now(), model_id))
    log_event(actor, "mrm.status_change", model_id, {"from": m["status"], "to": new_status, "note": note})
    return get_model(model_id)


# --------------------------------------------------------------------- validation workflow
def start_validation(validator: str, model_id: str, scope: str) -> int:
    m = get_model(model_id)
    # Independence rule (SR 26-2 §III effective challenge requires "sufficient independence").
    if validator == m["developer"] or validator == m["owner"]:
        raise PermissionError("validator must be independent of the model developer and owner")
    with conn() as c:
        cur = c.execute("INSERT INTO validations (model_id, validator, scope, status, started_at) VALUES (?,?,?,?,?)",
                        (model_id, validator, scope, "in_progress", now()))
        vid = cur.lastrowid
    if m["status"] == "pending_validation":
        transition(validator, model_id, "in_validation")
    log_event(validator, "mrm.validation_start", model_id, {"validation_id": vid, "scope": scope})
    return vid


def complete_validation(validator: str, validation_id: int, conclusion: str, report_path: str) -> None:
    with conn() as c:
        c.execute("UPDATE validations SET status='complete', conclusion=?, report_path=?, completed_at=? WHERE validation_id=?",
                  (conclusion, report_path, now(), validation_id))
        mid = c.execute("SELECT model_id FROM validations WHERE validation_id=?", (validation_id,)).fetchone()[0]
        c.execute("UPDATE models SET last_validated=? WHERE model_id=?", (date.today().isoformat(), mid))
    log_event(validator, "mrm.validation_complete", mid, {"validation_id": validation_id, "conclusion": conclusion})


def add_finding(actor: str, model_id: str, severity: str, title: str, description: str, owner: str, due_date: str,
                validation_id: int | None = None) -> int:
    if severity not in ("High", "Medium", "Low"):  # was an assert (stripped under python -O; bandit B101)
        raise ValueError(f"invalid severity {severity!r}")
    with conn() as c:
        fid = c.execute("INSERT INTO findings (model_id, validation_id, severity, title, description, owner, due_date, status, created_at)"
                        " VALUES (?,?,?,?,?,?,?,?,?)", (model_id, validation_id, severity, title, description, owner, due_date,
                                                        "open", now())).lastrowid
    log_event(actor, "mrm.finding_open", model_id, {"finding_id": fid, "severity": severity, "title": title})
    return fid


def close_finding(actor: str, finding_id: int, remediation: str) -> None:
    with conn() as c:
        c.execute("UPDATE findings SET status='closed', remediation=?, closed_at=? WHERE finding_id=?", (remediation, now(), finding_id))
    log_event(actor, "mrm.finding_close", str(finding_id), {"remediation": remediation})


def add_challenge(actor: str, model_id: str, topic: str, challenge: str, response: str, outcome: str) -> int:
    with conn() as c:
        cid = c.execute("INSERT INTO challenges (model_id, raised_by, topic, challenge, response, outcome, created_at) VALUES (?,?,?,?,?,?,?)",
                        (model_id, actor, topic, challenge, response, outcome, now())).lastrowid
    log_event(actor, "mrm.effective_challenge", model_id, {"challenge_id": cid, "topic": topic, "outcome": outcome})
    return cid


CHANGE_RULES = {  # change type -> (materiality, revalidation required)
    "recalibration": ("Medium", True), "new_features": ("High", True), "new_data_source": ("High", True),
    "methodology": ("High", True), "threshold_policy": ("Medium", True), "code_refactor_no_output_change": ("Low", False),
    "documentation": ("Low", False), "infrastructure": ("Low", False),
    "new_use": ("Medium", True),  # a new business use of an existing model needs (re)validation for that use
}


def request_change(actor: str, model_id: str, from_version: str, to_version: str, change_type: str, description: str) -> dict:
    materiality, reval = CHANGE_RULES[change_type]
    with conn() as c:
        cid = c.execute("INSERT INTO changes (model_id, from_version, to_version, change_type, description, materiality, "
                        "revalidation_required, requested_by, status, created_at) VALUES (?,?,?,?,?,?,?,?,?,?)",
                        (model_id, from_version, to_version, change_type, description, materiality, int(reval), actor,
                         "pending_revalidation" if reval else "implemented", now())).lastrowid
    log_event(actor, "mrm.change_request", model_id, {"change_id": cid, "type": change_type, "revalidation": reval})
    if reval and get_model(model_id)["status"] in ("in_use", "approved", "approved_with_restrictions"):
        transition(actor, model_id, "under_review", f"change {cid} requires revalidation")
    return {"change_id": cid, "materiality": materiality, "revalidation_required": reval}


def record_approval(approver: str, model_id: str, decision: str, restrictions: str, rationale: str) -> None:
    m = get_model(model_id)
    if approver in (m["developer"], m["owner"]):
        raise PermissionError("approver must not be the developer or owner")
    with conn() as c:
        c.execute("INSERT INTO approvals (model_id, decision, restrictions, approver, rationale, created_at) VALUES (?,?,?,?,?,?)",
                  (model_id, decision, restrictions, approver, rationale, now()))
        c.execute("UPDATE models SET use_restrictions=? WHERE model_id=?", (restrictions, model_id))
        if decision in ("approved", "approved_with_restrictions"):
            # An approval closes the change requests it covers: the change to the approved version is revalidated,
            # older pending changes are superseded (bug fix: they used to stay 'pending_revalidation' forever).
            c.execute("UPDATE changes SET status=CASE WHEN to_version=? THEN 'revalidated' ELSE 'superseded' END "
                      "WHERE model_id=? AND status='pending_revalidation'", (m["version"], model_id))
    transition(approver, model_id, decision, rationale)


def retire_model(actor: str, model_id: str, reason: str, replacement: str | None = None) -> dict:
    deps = [m["model_id"] for m in list_models() if model_id in (m.get("dependencies") or [])]
    if deps and not replacement:
        raise ValueError(f"cannot retire: models {deps} depend on {model_id}; name a replacement")
    out = transition(actor, model_id, "retired", f"{reason}; replacement={replacement}")
    log_event(actor, "mrm.retire", model_id, {"reason": reason, "replacement": replacement, "dependents": deps})
    return out


def dashboard() -> dict:
    models = list_models()
    f = rows("SELECT severity, status, count(*) n FROM findings GROUP BY severity, status")
    overdue = rows("SELECT * FROM findings WHERE status!='closed' AND due_date < ?", (date.today().isoformat(),))
    return {"models": len(models), "by_tier": {t: sum(1 for m in models if m["tier"] == t) for t in (1, 2, 3)},
            "by_scope": {s: sum(1 for m in models if m["sr26_2_scope"] == s) for s in {m["sr26_2_scope"] for m in models}},
            "by_status": {s: sum(1 for m in models if m["status"] == s) for s in {m["status"] for m in models}},
            "findings": f, "overdue_findings": overdue}
