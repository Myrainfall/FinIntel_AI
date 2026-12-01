"""Output schema, prompts, parsing, grounding and scoring for the v2 risk-extraction task.

Task (see docs/finetune/ANNOTATION_GUIDELINES.md): given a passage from a research note or a
financial disclosure, return

    {"issuer": str,
     "risks": [{"category": <enum>, "driver": str, "direction": <enum>, "severity": <enum>,
                "values": [str, ...], "evidence": str}, ...]}

`risks` may be empty (a passage with no specific, evidenced credit risk). This module has no
model dependency so it is unit-tested in CI and reused by the API.
"""
from __future__ import annotations

import json
import re

CATEGORIES = ["liquidity", "leverage", "refinancing", "interest_rate", "currency", "commodity",
              "profitability", "demand", "operational", "legal_regulatory"]
DIRECTIONS = ["deteriorating", "improving", "stable", "exposure"]
SEVERITIES = ["high", "medium", "low"]
RISK_KEYS = ["category", "driver", "direction", "severity", "values", "evidence"]

JSON_SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "required": ["issuer", "risks"],
    "properties": {
        "issuer": {"type": "string"},
        "risks": {"type": "array", "items": {
            "type": "object", "additionalProperties": False, "required": RISK_KEYS,
            "properties": {
                "category": {"enum": CATEGORIES}, "driver": {"type": "string", "minLength": 1},
                "direction": {"enum": DIRECTIONS}, "severity": {"enum": SEVERITIES},
                "values": {"type": "array", "items": {"type": "string"}},
                "evidence": {"type": "string", "minLength": 1}}}},
    },
}

SYSTEM_MINIMAL = "Extract the credit risks in the text as JSON."

SYSTEM_ENGINEERED = f"""You are a credit research analyst. Extract every SPECIFIC credit risk statement from the text.
Return ONLY one JSON object, no prose, with exactly these keys:
{{"issuer": "<company name as written>", "risks": [ ... ]}}
Each element of "risks" has exactly these keys:
- "category": one of {CATEGORIES}
- "driver": the metric or factor, 1-4 words (e.g. "interest coverage", "variable-rate debt")
- "direction": "deteriorating" or "improving" (credit point of view: higher debt is deteriorating, higher revenue is improving), "stable" if unchanged, "exposure" if the text states a risk exposure without a change over time
- "severity": "high", "medium" or "low". Deteriorating: high if the change is 20% or more or described as sharp/material/significant/substantial; medium for 5-20% or moderate/noticeable; low below 5%. Improving and stable are always low. Exposure: high for threats to solvency or liquidity (default, bankruptcy, going concern, covenant breach, no committed refinancing) or a share of 40% or more; medium for 20-40% or otherwise material exposures; low below 20%.
- "values": list of the numbers quoted in the evidence, copied exactly (e.g. ["$412.3m", "18.2%"]); [] if none
- "evidence": the ONE sentence from the text that supports the risk, copied exactly
Rules: copy evidence and values verbatim; never invent numbers; ignore boilerplate ("results could be affected by many factors"), governance and corporate news; if there is no specific risk return "risks": []."""


def build_messages(text: str, mode: str, shots: list[dict] | None = None) -> list[dict]:
    """mode: minimal | engineered | fewshot."""
    if mode == "minimal":
        return [{"role": "system", "content": SYSTEM_MINIMAL}, {"role": "user", "content": text}]
    msgs = [{"role": "system", "content": SYSTEM_ENGINEERED}]
    if mode == "fewshot":
        for s in shots or []:
            msgs += [{"role": "user", "content": s["text"]}, {"role": "assistant", "content": target_json(s["label"])}]
    msgs.append({"role": "user", "content": text})
    return msgs


def target_json(label: dict) -> str:
    """Canonical serialisation used as the SFT target (fixed key order, compact)."""
    risks = [{k: r[k] for k in RISK_KEYS} for r in label["risks"]]
    return json.dumps({"issuer": label["issuer"], "risks": risks}, ensure_ascii=False)


# ----------------------------------------------------------------------------- parsing
def parse_json(text: str) -> dict | None:
    """First balanced JSON object in the model output, else None."""
    start = text.find("{")
    while start != -1:
        depth, in_str, esc = 0, False, False
        for i in range(start, len(text)):
            c = text[i]
            if in_str:
                esc = (c == "\\") and not esc
                if c == '"' and not esc:
                    in_str = False
                continue
            if c == '"':
                in_str = True
            elif c == "{":
                depth += 1
            elif c == "}":
                depth -= 1
                if depth == 0:
                    try:
                        obj = json.loads(text[start:i + 1])
                        return obj if isinstance(obj, dict) else None
                    except json.JSONDecodeError:
                        break
        start = text.find("{", start + 1)
    return None


def schema_errors(obj) -> list[str]:
    import jsonschema
    v = jsonschema.Draft202012Validator(JSON_SCHEMA)
    return [e.message for e in v.iter_errors(obj)] if obj is not None else ["not valid JSON"]


def coerce(obj: dict | None) -> dict:
    """Lenient view of a (possibly schema-invalid) output used for scoring partial credit."""
    if not isinstance(obj, dict):
        return {"issuer": "", "risks": []}
    risks = obj.get("risks", [])
    if not isinstance(risks, list):
        risks = []
    out = []
    for r in risks:
        if isinstance(r, dict):
            vals = r.get("values", [])
            out.append({"category": str(r.get("category", "")), "driver": str(r.get("driver", "")),
                        "direction": str(r.get("direction", "")), "severity": str(r.get("severity", "")),
                        "values": [str(v) for v in vals] if isinstance(vals, list) else [],
                        "evidence": str(r.get("evidence", ""))})
    return {"issuer": str(obj.get("issuer", "")), "risks": out}


# ----------------------------------------------------------------------------- text utils
def norm(s: str) -> str:
    s = str(s).lower().replace("’", "'").replace("“", '"').replace("”", '"')
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9%$.,'x ]+", " ", s)).strip()


def tokens(s: str) -> list[str]:
    return [t.strip(".,") for t in norm(s).split() if t.strip(".,")]


def token_f1(a: str, b: str) -> float:
    ta, tb = tokens(a), tokens(b)
    if not ta or not tb:
        return 0.0
    common = sum(min(ta.count(t), tb.count(t)) for t in set(ta))
    if not common:
        return 0.0
    p, r = common / len(ta), common / len(tb)
    return 2 * p * r / (p + r)


def norm_value(v: str) -> str:
    return re.sub(r"[\s,]", "", str(v).lower())


def grounded_item(item: dict, text: str) -> dict:
    """Evidence must be (near-)verbatim in the source and every value must appear in the source."""
    nt = norm(text)
    ev = norm(item.get("evidence", ""))
    ev_ok = bool(ev) and (ev in nt or _containment(ev, nt) >= 0.9)
    src_vals = norm_value(text)
    vals_ok = all(norm_value(v) in src_vals for v in item.get("values", []) if str(v).strip())
    return {"evidence_grounded": ev_ok, "values_grounded": vals_ok, "grounded": ev_ok and vals_ok}


def _containment(ev: str, text: str) -> float:
    te = ev.split()
    tt = set(text.split())
    return sum(t in tt for t in te) / max(len(te), 1)


# ----------------------------------------------------------------------------- scoring
MATCH_F1 = 0.5   # evidence token-F1 needed for a predicted risk to match a gold risk


def match_items(pred: list[dict], gold: list[dict], require_category: bool = True) -> list[tuple[int, int, float]]:
    """Greedy one-to-one matching by evidence token-F1 (ties broken by order)."""
    cands = []
    for i, p in enumerate(pred):
        for j, g in enumerate(gold):
            if require_category and p["category"] != g["category"]:
                continue
            f = token_f1(p["evidence"], g["evidence"])
            if f >= MATCH_F1:
                cands.append((f, i, j))
    cands.sort(key=lambda x: -x[0])
    used_p, used_g, pairs = set(), set(), []
    for f, i, j in cands:
        if i not in used_p and j not in used_g:
            used_p.add(i); used_g.add(j); pairs.append((i, j, f))
    return pairs


def _prf(tp: int, n_pred: int, n_gold: int) -> dict:
    p = tp / n_pred if n_pred else (1.0 if n_gold == 0 else 0.0)
    r = tp / n_gold if n_gold else 1.0
    return {"precision": p, "recall": r, "f1": (2 * p * r / (p + r)) if (p + r) else 0.0}


def item_key(r: dict) -> tuple:
    return (r["category"], r["direction"], r["severity"], norm(r["evidence"]).rstrip("."))


def score(outputs: list[str], rows: list[dict]) -> dict:
    """Corpus-level metrics. `outputs` are raw model strings, `rows` have text + label."""
    n = len(rows)
    agg = {"tp": 0, "pred": 0, "gold": 0, "tp_span": 0, "tp_full": 0}
    field_hits = {"direction": 0, "severity": 0}
    driver_f1, value_p, value_r = [], [], []
    json_ok = schema_ok = exact = issuer_ok = 0
    grounded = ungrounded = 0
    neg_docs = neg_fp_docs = 0
    per_doc = []
    for raw, row in zip(outputs, rows):
        gold = row["label"]
        obj = parse_json(raw)
        json_ok += obj is not None
        errs = schema_errors(obj) if obj is not None else ["not valid JSON"]
        schema_ok += not errs
        pred = coerce(obj)
        issuer_ok += norm(pred["issuer"]) == norm(gold["issuer"])
        pr, gr = pred["risks"], gold["risks"]
        pairs = match_items(pr, gr)
        span_pairs = match_items(pr, gr, require_category=False)
        agg["tp"] += len(pairs); agg["pred"] += len(pr); agg["gold"] += len(gr); agg["tp_span"] += len(span_pairs)
        for i, j, _ in pairs:
            p, g = pr[i], gr[j]
            field_hits["direction"] += p["direction"] == g["direction"]
            field_hits["severity"] += p["severity"] == g["severity"]
            full = p["direction"] == g["direction"] and p["severity"] == g["severity"]
            agg["tp_full"] += full
            driver_f1.append(token_f1(p["driver"], g["driver"]))
            pv, gv = {norm_value(v) for v in p["values"]}, {norm_value(v) for v in g["values"]}
            inter = len(pv & gv)
            value_p.append(inter / len(pv) if pv else (1.0 if not gv else 0.0))
            value_r.append(inter / len(gv) if gv else 1.0)
        for p in pr:
            if grounded_item(p, row["text"])["grounded"]:
                grounded += 1
            else:
                ungrounded += 1
        if not gr:
            neg_docs += 1
            neg_fp_docs += bool(pr)
        ex = (obj is not None and not errs and norm(pred["issuer"]) == norm(gold["issuer"])
              and sorted(map(item_key, pr)) == sorted(map(item_key, gr)))
        exact += ex
        per_doc.append({"n_pred": len(pr), "n_gold": len(gr), "tp": len(pairs), "exact": bool(ex),
                        "schema_valid": not errs})
    m = len(driver_f1)
    res = {"n_docs": n, "n_gold_items": agg["gold"], "n_pred_items": agg["pred"],
           "json_valid_rate": json_ok / n, "schema_valid_rate": schema_ok / n,
           "issuer_accuracy": issuer_ok / n, "exact_match": exact / n,
           "item": _prf(agg["tp"], agg["pred"], agg["gold"]),
           "item_span_only": _prf(agg["tp_span"], agg["pred"], agg["gold"]),
           "item_all_fields": _prf(agg["tp_full"], agg["pred"], agg["gold"]),
           "matched_direction_accuracy": field_hits["direction"] / m if m else 0.0,
           "matched_severity_accuracy": field_hits["severity"] / m if m else 0.0,
           "matched_driver_token_f1": sum(driver_f1) / m if m else 0.0,
           "matched_values_precision": sum(value_p) / m if m else 0.0,
           "matched_values_recall": sum(value_r) / m if m else 0.0,
           "groundedness": grounded / (grounded + ungrounded) if (grounded + ungrounded) else 1.0,
           "hallucinated_items": ungrounded,
           "hallucination_rate": ungrounded / (grounded + ungrounded) if (grounded + ungrounded) else 0.0,
           "negative_docs": neg_docs,
           "false_risk_rate_on_negative_docs": neg_fp_docs / neg_docs if neg_docs else None}
    # Extraction accuracy: share of gold items recovered with category, direction AND severity right.
    res["extraction_accuracy"] = agg["tp_full"] / agg["gold"] if agg["gold"] else None
    res["per_doc"] = per_doc
    return res
