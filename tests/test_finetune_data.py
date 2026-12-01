from finintel.finetune.dataset import TEMPLATE_SPLIT, build, jaccard, shingles
from finintel.finetune.lora import parse_json, score


def test_splits_are_template_and_issuer_disjoint():
    d = build()
    d.pop("_leakage_report")
    tpl = {k: {e["template_id"] for e in v} for k, v in d.items()}
    iss = {k: {e["label"]["issuer"] for e in v} for k, v in d.items()}
    assert not (tpl["train"] & tpl["test"]) and not (tpl["train"] & tpl["validation"])
    assert not (iss["train"] & iss["test"])
    train_sh = [shingles(e["text"]) for e in d["train"]]
    assert max(jaccard(shingles(e["text"]), t) for e in d["test"] for t in train_sh) < 0.6


def test_evidence_is_exact_substring():
    d = build()
    for e in d["train"][:50]:
        assert e["label"]["evidence"] in e["text"]


def test_scoring():
    gold = {"issuer": "A", "risk_category": "leverage", "risk_severity": "high", "financial_driver": "debt",
            "direction": "deteriorating", "evidence": "x y z"}
    assert score([gold], [gold])["all_fields_exact"] == 1.0
    assert score([None], [gold])["json_valid_rate"] == 0.0
    assert parse_json('blah {"a": 1} tail') == {"a": 1}
