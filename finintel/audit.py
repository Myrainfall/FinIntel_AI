"""Tamper-evident audit trail (Modules D / H).

Append-only JSONL where every record carries the SHA-256 of the previous record
(hash chain). Editing or deleting any historical line breaks verify_chain(). In Azure the
same events are also emitted to Application Insights / Log Analytics (see azure/clients.py);
an immutable (WORM) Blob container is the production store.
"""
from __future__ import annotations

import hashlib
import json
import os
import threading
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
_LOCK = threading.Lock()


def _path() -> Path:
    p = Path(os.environ.get("FININTEL_AUDIT_LOG", ROOT / "artifacts" / "audit" / "audit.jsonl"))
    p.parent.mkdir(parents=True, exist_ok=True)
    return p


def _last_hash(p: Path) -> str:
    if not p.exists() or p.stat().st_size == 0:
        return "GENESIS"
    with open(p, "rb") as f:
        f.seek(0, 2)
        size = f.tell()
        f.seek(max(0, size - 65536))
        last = f.read().splitlines()[-1]
    return json.loads(last)["hash"]


def log_event(actor: str, action: str, resource: str, details: dict | None = None) -> dict:
    with _LOCK:
        p = _path()
        rec = {"ts": datetime.now(timezone.utc).isoformat(timespec="milliseconds"), "actor": actor, "action": action,
               "resource": resource, "details": details or {}, "prev_hash": _last_hash(p)}
        rec["hash"] = hashlib.sha256(json.dumps(rec, sort_keys=True, default=str).encode()).hexdigest()
        with open(p, "a") as f:
            f.write(json.dumps(rec, default=str) + "\n")
        return rec


def read_events(limit: int = 200, action: str | None = None) -> list[dict]:
    p = _path()
    if not p.exists():
        return []
    rows = [json.loads(l) for l in p.read_text().splitlines() if l.strip()]
    if action:
        rows = [r for r in rows if r["action"].startswith(action)]
    return rows[-limit:][::-1]


def verify_chain() -> dict:
    p = _path()
    prev = "GENESIS"
    if not p.exists():
        return {"ok": True, "records": 0}
    lines = p.read_text().splitlines()
    for i, line in enumerate(lines):
        rec = json.loads(line)
        h = rec.pop("hash")
        if rec["prev_hash"] != prev or hashlib.sha256(json.dumps(rec, sort_keys=True, default=str).encode()).hexdigest() != h:
            return {"ok": False, "records": len(lines), "broken_at_line": i + 1}
        prev = h
    return {"ok": True, "records": len(lines)}
