"""Asset-management layer: data coherence, portfolio maths, pre-trade rules, extraction, access control."""
import json

import pandas as pd
import pytest

from finintel.am import data, operations as ops, portfolio as pm, research as rs


def test_research_notes_match_published_reports():
    """The structured notes and the PDF research reports come from the same rule and data: they must agree."""
    meta = json.loads((data.ROOT / "data" / "corpus" / "synthetic" / "metadata.json").read_text())
    notes = data.research_notes().set_index(["ticker", "note_date"])
    checked = 0
    for m in meta.values():
        if m.get("doc_type") == "research_report" and (m["ticker"], m["effective_date"]) in notes.index:
            assert notes.loc[(m["ticker"], m["effective_date"]), "outlook"] == m["outlook"], m["ticker"]
            checked += 1
    assert checked >= 25


def test_rating_scale_does_not_round_away_a_breach():
    assert pm.num_to_rating(10.0) == "BBB-"
    assert pm.num_to_rating(10.31) == "BBB-/BB+"
    assert pm.notch("CCC", 5) == "CCC-"  # floors at the bottom of the scale


def test_average_rating_breach_and_risk_reducing_trade_allowed():
    st = {r["rule"]: r for r in pm.restriction_status()}
    assert st["average_rating"]["status"] == "BREACH" and st["average_rating"]["source"] == "IPS-001 §4"
    t = pd.DataFrame([{"trade_id": "A", "side": "BUY", "ticker": "MSFT", "face_musd": 1.0, "price": 95.4},   # improves average
                      {"trade_id": "B", "side": "BUY", "ticker": "NCLH", "face_musd": 1.0, "price": 98.6}])  # worsens it
    a, b = pm.pretrade_check(t)
    assert a["status"] == "PASS" and b["status"] == "BLOCK" and "average_rating" in b["rules"]


def test_pretrade_engine_matches_hand_labels():
    e = pm.evaluate_pretrade()
    assert e["n"] >= 14 and e["status_accuracy"] == 1.0 and e["rule_accuracy"] == 1.0


def test_compliance_list_reason_hidden_from_non_compliance():
    t = pd.DataFrame([{"trade_id": "X", "side": "BUY", "ticker": "XRX", "face_musd": 1.0, "price": 81.0}])
    assert pm.pretrade_check(t, role="portfolio_manager")[0]["rules"] == ["compliance_preclearance_required"]
    assert pm.pretrade_check(t, role="compliance")[0]["rules"] == ["restricted_list"]


def test_default_and_reverse_stress_maths():
    d = pm.default_stress(["AMC"], recovery=0.4)
    h = pm.book().set_index("ticker").loc["AMC"]
    assert d["loss_musd"] == pytest.approx(h.market_value_musd - 0.4 * h.face_musd)
    rv = pm.reverse_stress(0.10)
    bp = rv["uniform_spread_widening_bp"] / 1e4
    pnl = sum(pm._price_change(r, bp) * r.market_value_musd for r in pm.book().itertuples())
    assert pnl / pm.book().market_value_musd.sum() == pytest.approx(-0.10, abs=1e-3)


def test_migration_reports_passive_breach():
    m = pm.rating_migration_stress(["AMC", "LUMN", "AAL"], 2)
    assert m["pnl_musd"] < 0 and all(p["spread_change_bp"] > 0 for p in m["positions"])


def test_policy_extraction_and_reconciliation_find_unmonitored_rule():
    x = ops.extract_policy_limits()
    assert x["field_accuracy"] == 1.0
    rec = {r["rule"]: r["status"] for r in ops.policy_reconciliation()}
    assert rec["average_rating"] == "NOT_MONITORED" and rec["issuer_weight"] == "MATCH"
    assert rec["distress_flag_weight"] == "NO_POLICY_BASIS"


def test_workflow_summary_counts_are_exact():
    ev = data.workflow_events()
    s = ops.workflow_summary()
    assert s["events"] == len(ev) and s["by_type"] == ev.groupby("event_type").size().to_dict()
    opened = (ev.event_type == "settlement_exception_opened").sum() - (ev.event_type == "settlement_exception_closed").sum()
    assert s["net_settlement_exceptions"] == opened


def test_distress_alerts_follow_ips002():
    al = rs.distress_alerts()
    assert all(a["ic_memo_required"] == (a["n_triggers"] >= 2) for a in al)
    assert "AMC" in rs.deteriorating_issuers()


def test_compare_issuers_uses_sec_data():
    c = rs.compare_issuers(["F", "GM"])
    f = c["issuers"][0]
    p = pd.read_csv(rs.PANEL)
    row = p[(p.cik == 37996) & (p.fiscal_year == 2025)].iloc[0]
    assert f["liabilities_to_assets"] == pytest.approx(row.total_liabilities / row.total_assets)


def test_governance_approval_closes_covered_changes_and_promote_is_idempotent(tmp_path, monkeypatch):
    from finintel.governance import store
    from finintel.mlops import registry
    monkeypatch.setattr(store, "DB", tmp_path / "g.db")
    store.upsert_model("mrm.admin", model_id="X-1", name="x", version="2.0.0", model_class="ML", sr26_2_scope="In scope",
                       scope_rationale="-", owner="o", developer="d", business_use="-", vendor=None, exposure=1, purpose=1,
                       inherent_risk=1, status="in_validation", dependencies=[], artifacts=[])
    with store.conn() as c:
        for v in ("1.1.0", "2.0.0"):
            c.execute("INSERT INTO changes (model_id, from_version, to_version, change_type, status) VALUES ('X-1','1.0.0',?,'methodology','pending_revalidation')", (v,))
    store.record_approval("approver", "X-1", "approved_with_restrictions", "r", "why")
    assert {r["to_version"]: r["status"] for r in store.rows("SELECT * FROM changes")} == {"1.1.0": "superseded", "2.0.0": "revalidated"}
    n = len(registry.history())
    assert registry.promote(registry.champion(), "t", "again", check_governance=False)["action"] == "noop"
    assert len(registry.history()) == n


def test_api_access_rules():
    from fastapi.testclient import TestClient
    from finintel.api.main import app
    c = TestClient(app)
    assert c.get("/api/am/demo", headers={"X-User": "ana.analyst"}).status_code == 403
    assert c.get("/api/am/portfolio/pretrade/evaluation", headers={"X-User": "pat.pm"}).status_code == 403
    o = c.get("/api/am/overview", headers={"X-User": "ana.analyst"}).json()
    assert "enhanced_monitoring" not in o["fund"]
    assert [r["subject"] for r in o["restrictions"] if r["rule"] == "enhanced_monitoring_holdings"] == ["(restricted)"]
    if (data.ART / "doc_classification.json").exists():
        r = c.get("/api/am/ops/classification", headers={"X-User": "ana.analyst"}).json()
        assert isinstance(r["tfidf_logreg"]["errors"], str)  # per-document errors (restricted doc ids) withheld
    r = c.post("/api/am/portfolio/pretrade", headers={"X-User": "pat.pm"},
               json={"trades": [{"trade_id": "1", "side": "BUY", "ticker": "XRX", "face_musd": 1, "price": 81}]})
    assert r.json()[0]["rules"] == ["compliance_preclearance_required"] and "_rules_internal" not in r.json()[0]
    assert c.post("/api/am/portfolio/pretrade", headers={"X-User": "pat.pm"},
                  json={"trades": [{"trade_id": "1", "side": "HOLD", "ticker": "XRX", "face_musd": 1, "price": 81}]}).status_code == 422


@pytest.mark.slow
def test_ic_memo_every_statement_supported():
    from finintel.rag.security import DEMO_USERS
    m = rs.ic_memo(rs.deteriorating_issuers(), DEMO_USERS["pat.pm"])
    assert m["audit"]["support_rate"] == 1.0 and m["audit"]["cited"] >= 4
    assert "Sign-off" in m["markdown"] and "does not trigger trades" in m["markdown"]
    for i in range(1, len(m["citations"]) + 1):
        assert f"[{i}]" in m["markdown"]


def test_token_auth_mode_fails_closed_and_authenticates(tmp_path, monkeypatch):
    import hashlib
    import importlib
    import finintel.api.main as m
    monkeypatch.setenv("FININTEL_AUTH", "token")
    monkeypatch.delenv("FININTEL_TOKENS_FILE", raising=False)
    with pytest.raises(RuntimeError):
        importlib.reload(m)                       # no tokens file -> refuses to start
    f = tmp_path / "t.json"
    f.write_text(json.dumps({hashlib.sha256(b"s3cret").hexdigest(): "carl.compliance"}))
    monkeypatch.setenv("FININTEL_TOKENS_FILE", str(f))
    import sys
    sys.modules.pop("finintel.api.am_routes", None)  # routers must bind to the reloaded auth dependency
    importlib.reload(m)
    from fastapi.testclient import TestClient
    c = TestClient(m.app)
    assert c.get("/api/me", headers={"X-User": "carl.compliance"}).status_code == 401   # header alone is ignored
    assert c.get("/api/me", headers={"Authorization": "Bearer wrong"}).status_code == 401
    r = c.get("/api/me", headers={"Authorization": "Bearer s3cret"})
    assert r.status_code == 200 and r.json()["user_id"] == "carl.compliance" and list(r.json()["demo_users"]) == ["carl.compliance"]
    assert c.get("/api/am/overview", headers={"X-User": "pat.pm"}).status_code == 401              # router routes too
    monkeypatch.setenv("FININTEL_AUTH", "demo")
    sys.modules.pop("finintel.api.am_routes", None)
    importlib.reload(m)
