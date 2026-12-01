import json

import pytest

from finintel import audit
from finintel.governance import store


@pytest.fixture()
def db(tmp_path, monkeypatch):
    monkeypatch.setattr(store, "DB", tmp_path / "g.db")
    base = dict(model_id="T-1", name="t", version="1", model_class="ML", sr26_2_scope="In scope", scope_rationale="x",
                owner="own", developer="dev", business_use="b", intended_use="i", prohibited_use="p", methodology="m",
                vendor=None, exposure=4, purpose=2, inherent_risk=4, status="in_development", dependencies=[], artifacts=[])
    store.upsert_model("admin", **base)
    return base


def test_tiering_policy():
    assert store.assess_materiality(4, 2, 4) == ("High", 1)
    assert store.assess_materiality(3, 1, 2) == ("Medium", 2)
    assert store.assess_materiality(1, 2, 2) == ("Low", 3)


def test_illegal_transition_rejected(db):
    with pytest.raises(ValueError):
        store.transition("dev", "T-1", "in_use")


def test_validator_must_be_independent(db):
    store.transition("dev", "T-1", "pending_validation")
    with pytest.raises(PermissionError):
        store.start_validation("dev", "T-1", "scope")
    vid = store.start_validation("val", "T-1", "scope")
    assert store.get_model("T-1")["status"] == "in_validation" and vid


def test_open_high_finding_blocks_unrestricted_approval(db):
    store.transition("dev", "T-1", "pending_validation")
    vid = store.start_validation("val", "T-1", "s")
    store.add_finding("val", "T-1", "High", "t", "d", "dev", "2099-01-01", vid)
    with pytest.raises(ValueError):
        store.record_approval("chair", "T-1", "approved", "", "r")
    store.record_approval("chair", "T-1", "approved_with_restrictions", "limits", "r")
    assert store.get_model("T-1")["use_restrictions"] == "limits"


def test_material_change_triggers_review(db):
    store.transition("dev", "T-1", "pending_validation")
    store.start_validation("val", "T-1", "s")
    store.record_approval("chair", "T-1", "approved", "", "r")
    store.transition("chair", "T-1", "in_use")
    res = store.request_change("dev", "T-1", "1", "1.1", "new_features", "x")
    assert res["revalidation_required"] and store.get_model("T-1")["status"] == "under_review"
    assert not store.request_change("dev", "T-1", "1.1", "1.1.1", "documentation", "x")["revalidation_required"]


def test_retirement_blocked_by_dependants(db):
    store.upsert_model("admin", **{**db, "model_id": "T-2", "dependencies": ["T-1"]})
    store.transition("dev", "T-1", "retired") if False else None
    with pytest.raises(ValueError):
        store.retire_model("admin", "T-1", "old")


def test_audit_chain_detects_tampering(tmp_path, monkeypatch):
    p = tmp_path / "a.jsonl"
    monkeypatch.setenv("FININTEL_AUDIT_LOG", str(p))
    for i in range(3):
        audit.log_event("u", "x", str(i))
    assert audit.verify_chain()["ok"]
    lines = p.read_text().splitlines()
    rec = json.loads(lines[1]); rec["actor"] = "attacker"; lines[1] = json.dumps(rec)
    p.write_text("\n".join(lines) + "\n")
    assert not audit.verify_chain()["ok"]


def test_sr26_2_mapping_evidence_files_exist():
    import yaml
    from pathlib import Path
    root = Path(__file__).resolve().parents[1]
    m = yaml.safe_load((root / "finintel/governance/sr26_2_mapping.yaml").read_text())
    assert len(m["mappings"]) >= 15
    for row in m["mappings"]:
        assert row["section"] and row["quote"] and row["gaps"]
        for ev in row["evidence"]:
            path = ev.split("::")[0].split(" (")[0]
            assert (root / path).exists() or path.startswith(("GET ", "artifacts/", "docs/models")), path


def test_mapping_quotes_appear_in_official_text():
    """Every quoted guidance phrase must be traceable to the downloaded official text."""
    import re
    import yaml
    from pathlib import Path
    root = Path(__file__).resolve().parents[1]
    text = re.sub(r"\s+", " ", (root / "docs/reference/guidance.txt").read_text()).replace("’", "'").replace("“", "'").replace("”", "'")
    m = yaml.safe_load((root / "finintel/governance/sr26_2_mapping.yaml").read_text())
    for row in m["mappings"]:
        for frag in re.split(r"\s*\.\.\.\s*", row["quote"]):
            frag = frag.replace("'", "'").strip(" .'")
            if len(frag) > 25:
                assert frag[:60] in text, (row["id"], frag[:60])
