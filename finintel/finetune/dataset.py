"""Synthetic structured-risk-extraction dataset for the LoRA experiment (Module C).

Every example is SYNTHETIC (template-generated) and labelled as such. The task: given a short
analyst-style paragraph, return JSON with issuer, risk_category, risk_severity,
financial_driver, direction and an exact supporting-evidence quote.

Leakage prevention (the reason this file is longer than a naive generator):
  1. Template families are DISJOINT across splits (train templates never appear in test),
     so the test measures generalisation to new phrasings, not memorisation.
  2. Issuer names are DISJOINT across splits.
  3. A near-duplicate filter (Jaccard similarity of word 5-gram shingles >= 0.6) removes any
     validation/test example that is too close to a training example.
"""
from __future__ import annotations

import json
import random
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = ROOT / "data" / "finetune"

CATEGORIES = ["liquidity", "leverage", "profitability", "refinancing", "interest_rate", "regulatory", "operational", "demand"]
SEVERITY_WORDS = {
    "high": ["sharply", "materially", "severely", "significantly"],
    "medium": ["moderately", "noticeably", "meaningfully"],
    "low": ["slightly", "marginally", "modestly"],
}
DIRECTIONS = ["deteriorating", "improving", "stable"]

# (category, driver, template-with-slots). Slots: {issuer} {adv} {verb} {a} {b} {yr}
# {verb} comes from the direction: deteriorating -> negative verb, improving -> positive verb.
TEMPLATES: list[tuple[str, str, str]] = [
    ("liquidity", "cash balance", "{issuer}'s cash balance {verb} {adv} to ${b}m at year-end {yr} from ${a}m a year earlier."),
    ("liquidity", "current ratio", "The current ratio at {issuer} {verb} {adv}, moving from {a}x to {b}x over fiscal {yr}."),
    ("liquidity", "revolver availability", "Undrawn revolver capacity for {issuer} {verb} {adv} during {yr}, from ${a}m to ${b}m."),
    ("liquidity", "free cash flow", "{issuer} reported free cash flow that {verb} {adv} in {yr}, ${a}m versus ${b}m."),
    ("leverage", "net debt to EBITDA", "Net debt to EBITDA at {issuer} {verb} {adv} to {b}x in {yr}, compared with {a}x previously."),
    ("leverage", "debt to assets", "{issuer}'s total debt relative to assets {verb} {adv} from {a}% to {b}% in {yr}."),
    ("leverage", "total debt", "Gross debt outstanding at {issuer} {verb} {adv} over {yr}, reaching ${b}m from ${a}m."),
    ("leverage", "leverage ratio", "Management noted that leverage at {issuer} {verb} {adv} in {yr} ({a}x to {b}x)."),
    ("profitability", "operating margin", "Operating margin at {issuer} {verb} {adv} to {b}% in {yr} from {a}%."),
    ("profitability", "EBITDA", "{issuer} saw EBITDA that {verb} {adv} year over year in {yr}: ${a}m to ${b}m."),
    ("profitability", "gross margin", "Gross margin for {issuer} {verb} {adv}, landing at {b}% for {yr} against {a}% prior."),
    ("profitability", "return on assets", "Return on assets at {issuer} {verb} {adv} in {yr}, from {a}% to {b}%."),
    ("refinancing", "debt maturities", "Near-term maturities at {issuer} {verb} {adv}: ${b}m now falls due within two years, versus ${a}m at end-{yr}."),
    ("refinancing", "refinancing cost", "{issuer}'s cost of refinancing {verb} {adv} in {yr}, with new issuance priced at {b}% versus {a}% on the retired notes."),
    ("refinancing", "maturity wall", "The {yr} maturity wall facing {issuer} {verb} {adv}, from ${a}m to ${b}m of bonds due."),
    ("refinancing", "market access", "Bond market access for {issuer} {verb} {adv} during {yr}; order books covered {b}x versus {a}x a year ago."),
    ("interest_rate", "interest coverage", "Interest coverage at {issuer} {verb} {adv} to {b}x in {yr} from {a}x as floating-rate costs reset."),
    ("interest_rate", "floating-rate exposure", "{issuer}'s share of floating-rate debt {verb} {adv} in {yr}, from {a}% to {b}%."),
    ("interest_rate", "interest expense", "Interest expense at {issuer} {verb} {adv} in {yr} to ${b}m from ${a}m."),
    ("interest_rate", "hedge ratio", "The proportion of {issuer}'s debt hedged against rate moves {verb} {adv} in {yr} ({a}% to {b}%)."),
    ("regulatory", "capital requirement", "Regulatory capital headroom at {issuer} {verb} {adv} in {yr}, from {a}% to {b}% above the minimum."),
    ("regulatory", "litigation reserve", "{issuer}'s litigation reserve {verb} {adv} during {yr}, now ${b}m against ${a}m."),
    ("regulatory", "compliance cost", "Compliance spending at {issuer} {verb} {adv} in {yr}, ${a}m to ${b}m, following new rules."),
    ("regulatory", "fines", "Regulatory penalties paid by {issuer} {verb} {adv} in {yr} (${a}m to ${b}m)."),
    ("operational", "capacity utilisation", "Plant utilisation at {issuer} {verb} {adv} to {b}% in {yr} from {a}%."),
    ("operational", "supply chain costs", "{issuer}'s input and logistics costs {verb} {adv} in {yr}, ${a}m versus ${b}m."),
    ("operational", "inventory days", "Inventory days at {issuer} {verb} {adv} over {yr}, from {a} to {b} days."),
    ("operational", "outage losses", "Losses from operational outages at {issuer} {verb} {adv} in {yr} to ${b}m from ${a}m."),
    ("demand", "revenue", "Revenue at {issuer} {verb} {adv} in {yr} to ${b}m, against ${a}m the prior year."),
    ("demand", "order backlog", "{issuer}'s order backlog {verb} {adv} during {yr}, from ${a}m to ${b}m."),
    ("demand", "same-store sales", "Same-store sales at {issuer} {verb} {adv} in {yr}, {a}% versus {b}%."),
    ("demand", "market share", "{issuer}'s market share {verb} {adv} over {yr}, moving from {a}% to {b}%."),
]
# Templates are numbered; split by template index modulo 4 within each category so every
# category is represented in every split, but no phrasing is shared.
TEMPLATE_SPLIT = {i: ("test" if i % 4 == 3 else "validation" if i % 4 == 2 else "train") for i in range(len(TEMPLATES))}

VERBS = {"deteriorating": ["weakened", "worsened", "deteriorated"],
         "improving": ["strengthened", "improved", "recovered"],
         "stable": ["held steady", "was broadly unchanged", "remained flat"]}

DISTRACTORS = [
    "The company held its annual investor day in the second quarter.",
    "Management reiterated its long-standing dividend policy.",
    "The board appointed a new independent director during the year.",
    "Headquarters relocation was completed on schedule.",
    "The firm published its sustainability report in March.",
    "Segment reporting was reorganised to reflect the new structure.",
    "An updated code of conduct was rolled out to employees.",
]

PREFIXES = ["Northgate", "Bluewater", "Cedar", "Ironbridge", "Silverline", "Harbor", "Summit", "Redwood", "Falcon",
            "Granite", "Meridian", "Oakmont", "Pioneer", "Sterling", "Tidewater", "Vantage", "Westbrook", "Aurora",
            "Beacon", "Crescent", "Driftwood", "Evergreen", "Foxhall", "Glenmoor", "Highpoint", "Juniper", "Keystone",
            "Lakeshore", "Maplewood", "Newhaven", "Orchard", "Prairie", "Quarry", "Ridgeview", "Saltmarsh", "Thornbury"]
SUFFIXES = ["Holdings", "Industries", "Logistics", "Energy", "Retail Group", "Communications", "Health Systems",
            "Materials", "Foods", "Aerospace"]

SYSTEM_PROMPT_MINIMAL = "Extract the credit risk from the text as JSON."
SCHEMA_KEYS = ["issuer", "risk_category", "risk_severity", "financial_driver", "direction", "evidence"]


def _issuer_pool(rng: random.Random) -> dict[str, list[str]]:
    names = [f"{p} {s}" for p in PREFIXES for s in SUFFIXES]
    rng.shuffle(names)
    # Disjoint issuer pools per split.
    return {"train": names[:200], "validation": names[200:260], "test": names[260:340]}


def _numbers(direction: str, rng: random.Random) -> tuple[str, str]:
    a = round(rng.uniform(10, 900), 1)
    if direction == "stable":
        b = round(a * rng.uniform(0.98, 1.02), 1)
    else:
        b = round(a * rng.uniform(0.4, 0.85), 1) if rng.random() < 0.5 else round(a * rng.uniform(1.2, 2.2), 1)
    return str(a), str(b)


def make_example(tpl_idx: int, issuer: str, rng: random.Random) -> dict:
    cat, driver, tpl = TEMPLATES[tpl_idx]
    direction = rng.choice(DIRECTIONS)
    severity = "low" if direction == "stable" else rng.choice(["high", "medium", "low"])
    adv = "" if direction == "stable" else rng.choice(SEVERITY_WORDS[severity])
    a, b = _numbers(direction, rng)
    sentence = tpl.format(issuer=issuer, adv=adv, verb=rng.choice(VERBS[direction]), a=a, b=b, yr=rng.randint(2019, 2025))
    sentence = re.sub(r"\s+", " ", sentence).replace(" ,", ",").strip()
    ctx = rng.sample(DISTRACTORS, 2)
    pos = rng.randint(0, 2)
    parts = ctx[:pos] + [sentence] + ctx[pos:]
    return {
        "text": " ".join(parts),
        "label": {"issuer": issuer, "risk_category": cat, "risk_severity": severity, "financial_driver": driver,
                  "direction": direction, "evidence": sentence},
        "template_id": tpl_idx, "synthetic": True,
    }


def shingles(text: str, n: int = 5) -> set:
    w = re.findall(r"[a-z]+", text.lower())
    return {" ".join(w[i:i + n]) for i in range(max(len(w) - n + 1, 1))}


def jaccard(a: set, b: set) -> float:
    return len(a & b) / max(len(a | b), 1)


def build(n_train: int = 400, n_val: int = 60, n_test: int = 80, seed: int = 7) -> dict[str, list[dict]]:
    rng = random.Random(seed)
    issuers = _issuer_pool(rng)
    sizes = {"train": n_train, "validation": n_val, "test": n_test}
    splits: dict[str, list[dict]] = {}
    for split, n in sizes.items():
        tpls = [i for i, s in TEMPLATE_SPLIT.items() if s == split]
        splits[split] = [make_example(rng.choice(tpls), rng.choice(issuers[split]), rng) for _ in range(n)]
    train_sh = [shingles(e["text"]) for e in splits["train"]]
    report = {}
    for split in ("validation", "test"):
        kept, removed = [], 0
        for e in splits[split]:
            s = shingles(e["text"])
            if max(jaccard(s, t) for t in train_sh) >= 0.6:
                removed += 1
            else:
                kept.append(e)
        splits[split] = kept
        report[split] = {"near_duplicates_removed": removed}
    splits["_leakage_report"] = report  # type: ignore[assignment]
    return splits


def write() -> dict:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    data = build()
    report = data.pop("_leakage_report")
    for split, rows in data.items():
        with open(OUT_DIR / f"{split}.jsonl", "w") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")
    meta = {"counts": {k: len(v) for k, v in data.items()}, "leakage": report,
            "template_split": {s: sorted(i for i, x in TEMPLATE_SPLIT.items() if x == s) for s in ("train", "validation", "test")},
            "note": "SYNTHETIC data generated by finintel/finetune/dataset.py. Issuers are fictional."}
    (OUT_DIR / "dataset_card.json").write_text(json.dumps(meta, indent=2))
    return meta


if __name__ == "__main__":
    print(json.dumps(write(), indent=2))
