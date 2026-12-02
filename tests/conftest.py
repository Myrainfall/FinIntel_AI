import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("HF_HUB_OFFLINE", os.environ.get("HF_HUB_OFFLINE", "0"))
os.environ["MLFLOW_DISABLE_AGENT_HINT"] = "1"


import pytest  # noqa: E402


@pytest.fixture(autouse=True)
def isolated_audit(tmp_path, monkeypatch):
    monkeypatch.setenv("FININTEL_AUDIT_LOG", str(tmp_path / "audit.jsonl"))
