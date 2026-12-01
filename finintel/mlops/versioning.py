"""Dataset / prompt / embedding versioning by content hash (Module H).

A lightweight, dependency-free alternative to DVC: every governed asset is identified by the
SHA-256 of its bytes, recorded in data/DATA_MANIFEST.json. Changing one byte of a dataset
changes its version — which is what a validator needs to tie a metric to an exact input.
"""
from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
MANIFEST = ROOT / "data" / "DATA_MANIFEST.json"


def file_sha256(path: Path | str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def text_sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def build_manifest(patterns: tuple[str, ...] = ("data/processed/*.csv", "data/corpus/**/*.*",
                                                "data/finetune/*.jsonl", "data/finetune_v2/*.jsonl", "data/eval/*.yaml", "data/ops/*.csv", "data/portfolio/*.csv",
                                                "data/am/*.*", "config/am_workflows.yaml", "data/re/**/*.*",
                                                "prompts/*.yaml")) -> dict:
    entries = {}
    for pat in patterns:
        for p in sorted(ROOT.glob(pat)):
            if p.is_file():
                entries[str(p.relative_to(ROOT))] = {"sha256": file_sha256(p), "bytes": p.stat().st_size}
    return {"generated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"), "files": entries}


def write_manifest() -> dict:
    m = build_manifest()
    MANIFEST.write_text(json.dumps(m, indent=2))
    return m


def verify_manifest() -> list[str]:
    """Return list of files whose content differs from the recorded manifest."""
    if not MANIFEST.exists():
        return ["<manifest missing>"]
    recorded = json.loads(MANIFEST.read_text())["files"]
    changed = []
    for rel, meta in recorded.items():
        p = ROOT / rel
        if not p.exists() or file_sha256(p) != meta["sha256"]:
            changed.append(rel)
    return changed


if __name__ == "__main__":
    m = write_manifest()
    print(f"manifest: {len(m['files'])} files")
