import pytest
from fastapi.testclient import TestClient

from finintel.api.main import app

import pytest as _pytest


@_pytest.fixture(scope="module", autouse=True)
def _client():
    global client
    with TestClient(app) as c:  # context manager runs the startup hook (seeds governance DB on a fresh checkout)
        client = c
        yield


client = None
H = lambda u: {"X-User": u}  # noqa: E731


def test_health_and_index():
    assert client.get("/api/health").json()["status"] == "ok"
    assert "FinIntel AI" in client.get("/").text


def test_rbac_denies_ops_user_portfolio():
    assert client.get("/api/portfolio/scenarios", headers=H("otto.ops")).status_code == 403
    assert client.get("/api/portfolio/scenarios", headers=H("pat.pm")).status_code == 200


def test_mrm_endpoints_and_path_traversal():
    models = client.get("/api/mrm/models", headers=H("rita.risk")).json()
    assert any(m["model_id"] == "DM-001" for m in models)
    assert client.get("/api/mrm/documents/..%2F..%2FREADME.md", headers=H("rita.risk")).status_code == 404
    assert client.post("/api/mrm/models/DM-001/transition", json={"new_status": "retired"}, headers=H("ana.analyst")).status_code == 403


def test_unknown_user_rejected():
    assert client.get("/api/me", headers=H("mallory")).status_code == 401


@pytest.mark.slow
def test_copilot_endpoint():
    r = client.post("/api/copilot/ask", json={"question": "What price difference triggers a pricing challenge for high-yield bonds?"},
                    headers=H("otto.ops")).json()
    assert "2 points" in r["answer"] and r["citations"]
