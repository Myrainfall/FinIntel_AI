"""v2 fine-tuning: data separation, real-set integrity, schema/scoring maths, grounding, API wiring."""
import json

import pytest

from finintel.finetune import data_v2, schema
from finintel.finetune.extractor import postprocess


@pytest.fixture(scope="module")
def built():
    return data_v2.build()


def test_splits_are_disjoint(built):
    splits, report = built
    iss = {k: {r["label"]["issuer"] for r in v} for k, v in splits.items()}
    assert not iss["train"] & iss["test"] and not iss["train"] & iss["validation"]
    assert report["issuer_overlap"] == {"train_test": 0, "train_validation": 0}
    # template families: every test evidence sentence comes from a test-only template
    train_text = " ".join(r["text"] for r in splits["train"])
    for cat, tpls in data_v2.CHANGE.items():
        test_tpl = tpls[5][4]
        stem = test_tpl.split("{")[0].strip() or test_tpl.split("}")[1].split("{")[0].strip()
        if len(stem) > 12:
            assert stem not in train_text, (cat, stem)
    # distractors are split too
    tr = {d for i, d in enumerate(data_v2.DISTRACTORS) if data_v2.DISTRACTOR_SPLIT[i] == "train"}
    te = {d for i, d in enumerate(data_v2.DISTRACTORS) if data_v2.DISTRACTOR_SPLIT[i] == "test"}
    assert not tr & te


def test_generated_labels_valid_and_verbatim(built):
    splits, _ = built
    for rows in splits.values():
        assert data_v2.validate_labels(rows) == []
    assert any(not r["label"]["risks"] for r in splits["test"])          # negatives present
    assert any(len(r["label"]["risks"]) >= 2 for r in splits["test"])    # multi-risk present


def test_dedup_removes_exact_duplicates():
    rows = [{"text": "A b c d e f g.", "label": {"issuer": "A"}}, {"text": "a  B c d e f g.", "label": {"issuer": "A"}}]
    splits = {"train": rows, "validation": [], "test": []}
    rep = data_v2.dedupe(splits)
    assert rep["train"]["exact_duplicates_removed"] == 1


def test_real_set_is_verbatim_and_valid():
    import scripts.build_real_extraction_set as b
    rows = b.build()
    on_disk = [json.loads(l) for l in open(b.OUT)]
    assert [r["text"] for r in rows] == [r["text"] for r in on_disk]      # file reproducible from sources
    assert data_v2.validate_labels(on_disk) == []
    assert sum(1 for r in on_disk if not r["label"]["risks"]) >= 5
    assert all(r["source"] == "public_sec_10k" and "pending human review" in r["annotation"] for r in on_disk)


def test_parse_json_handles_noise():
    assert schema.parse_json('Sure! ```json\n{"a": {"b": "}"}}\n``` done')["a"]["b"] == "}"
    assert schema.parse_json("no json here") is None
    assert schema.parse_json('{"a": 1} {"b": 2}') == {"a": 1}


def _row(text, risks, issuer="Acme Holdings"):
    return {"text": text, "label": {"issuer": issuer, "risks": risks}}


def _risk(ev, cat="leverage", direction="deteriorating", sev="high", vals=("4.9x",)):
    return {"category": cat, "driver": "net debt to EBITDA", "direction": direction, "severity": sev, "values": list(vals), "evidence": ev}


def test_score_perfect_and_empty():
    ev = "Net debt to EBITDA at Acme Holdings rose sharply to 4.9x."
    row = _row("Header. " + ev + " Other news.", [_risk(ev)])
    perfect = schema.target_json(row["label"])
    m = schema.score([perfect], [row])
    assert m["item"]["f1"] == 1.0 and m["exact_match"] == 1.0 and m["schema_valid_rate"] == 1.0
    assert m["groundedness"] == 1.0 and m["extraction_accuracy"] == 1.0
    m0 = schema.score(['{"issuer": "Acme Holdings", "risks": []}'], [row])
    assert m0["item"]["recall"] == 0.0 and m0["exact_match"] == 0.0


def test_score_detects_hallucination_and_false_risk():
    neg = _row("Acme Holdings opened 12 stores.", [])
    fake = json.dumps({"issuer": "Acme Holdings", "risks": [_risk("Acme Holdings defaulted on $900m of bonds.", vals=["$900m"])]})
    m = schema.score([fake], [neg])
    assert m["hallucination_rate"] == 1.0 and m["false_risk_rate_on_negative_docs"] == 1.0
    assert m["item"]["precision"] == 0.0


def test_score_wrong_severity_counts_as_item_but_not_full():
    ev = "Net debt to EBITDA at Acme Holdings rose sharply to 4.9x."
    row = _row(ev, [_risk(ev)])
    pred = json.dumps({"issuer": "Acme Holdings", "risks": [_risk(ev, sev="low")]})
    m = schema.score([pred], [row])
    assert m["item"]["f1"] == 1.0 and m["item_all_fields"]["f1"] == 0.0 and m["exact_match"] == 0.0


def test_schema_validation_rejects_bad_enum():
    bad = {"issuer": "x", "risks": [{**_risk("e"), "category": "weather"}]}
    assert schema.schema_errors(bad)
    assert not schema.schema_errors({"issuer": "x", "risks": [_risk("e")]})


def test_postprocess_rejects_ungrounded_numbers():
    text = "Net debt to EBITDA at Acme Holdings rose sharply to 4.9x in 2025."
    raw = json.dumps({"issuer": "Acme Holdings", "risks": [_risk(text, vals=["4.9x"]), _risk(text, vals=["7.1x"])]})
    out = postprocess(raw, text)
    assert len(out["risks"]) == 1 and len(out["rejected_ungrounded"]) == 1
    assert out["rejected_ungrounded"][0]["values_grounded"] is False


def test_postprocess_rejects_off_schema_category():
    text = "Net debt to EBITDA at Acme Holdings rose sharply to 4.9x in 2025."
    raw = json.dumps({"issuer": "Acme Holdings", "risks": [{**_risk(text), "category": "competition"}]})
    out = postprocess(raw, text)
    assert out["risks"] == [] and out["rejected_ungrounded"][0]["in_schema"] is False


def test_fewshot_prompt_contains_demonstrations():
    shots = [_row("Text one.", [])]
    msgs = schema.build_messages("Target.", "fewshot", shots)
    assert [m["role"] for m in msgs] == ["system", "user", "assistant", "user"]
    assert schema.build_messages("T.", "minimal")[0]["content"] == schema.SYSTEM_MINIMAL


@pytest.mark.slow
def test_tokenization_masks_prompt_tokens():
    from transformers import AutoTokenizer
    from finintel.finetune.train_v2 import BASE_MODEL, encode
    tok = AutoTokenizer.from_pretrained(BASE_MODEL)
    row = _row("Acme Holdings opened 12 stores.", [])
    e = encode(tok, row, 640)
    n_masked = sum(1 for x in e["labels"] if x == -100)
    assert n_masked == e["prompt_len"] and e["answer_len"] == len(e["labels"]) - n_masked
    answer = tok.decode([x for x in e["labels"] if x != -100])
    assert answer.startswith('{"issuer": "Acme Holdings"') and answer.endswith(tok.eos_token)


def test_api_v2_and_extract_without_model(monkeypatch):
    from fastapi.testclient import TestClient
    from finintel.api.main import app
    from finintel.finetune import extractor
    monkeypatch.setattr(extractor, "available", lambda: False)
    with TestClient(app) as c:
        h = {"X-User": "ana.analyst"}
        r = c.get("/api/finetune/v2", headers=h)
        assert r.status_code == 200 and "dataset_card" in r.json()
        assert c.post("/api/extract", json={}, headers=h).status_code == 422
        r = c.post("/api/extract", json={"text": "Acme Holdings revenue fell 30%."}, headers=h)
        assert r.status_code == 200 and r.json()["available"] is False
