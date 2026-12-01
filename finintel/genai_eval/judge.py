"""LLM-as-a-judge reliability experiment (Module E).

Question: can an LLM judge be trusted to grade groundedness? We measure it instead of assuming.

Construction (labels known by construction, no human labelling needed):
  * SUPPORTED claims   = sentences copied from retrieved passages (label YES)
  * UNSUPPORTED claims = the same sentences with one fact perturbed (numbers scaled, T+1 -> T+3,
                         entity swapped, polarity flipped)  (label NO)
Each claim is judged twice: context-first and claim-first prompt order.

Metrics: accuracy, true-positive rate, true-negative rate, YES-rate (leniency bias),
order consistency (same verdict under both orders), and agreement with the deterministic
token-containment checker used in rag_eval.py.

Judge: Qwen2.5-0.5B-Instruct running locally (free). A 0.5B judge is deliberately weak; the
point is to demonstrate how judge validity is tested; a stronger judge can be plugged in via
llm/providers.py.
"""
from __future__ import annotations

import json
import random
import re
from pathlib import Path

from finintel.genai_eval.rag_eval import supported
from finintel.llm.providers import get_provider

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "artifacts" / "eval"


def perturb(s: str, rng: random.Random) -> str | None:
    swaps = [(r"T\+1\b", "T+3"), (r"T\+2\b", "T+5"), (r"\bOverweight\b", "Underweight"), (r"\bUnderweight\b", "Overweight"),
             (r"\bPositive\b", "Negative"), (r"\bNegative\b", "Positive"), (r"\bincreas", "decreas"), (r"\bcannot\b", "can"),
             (r"\bnot\b ", ""), (r"\bXerox\b", "Ford"), (r"\bNewell Brands\b", "Boeing")]
    rng.shuffle(swaps)
    for pat, rep in swaps:
        if re.search(pat, s):
            return re.sub(pat, rep, s, count=1)
    m = re.search(r"\d+(?:\.\d+)?", s)
    if m:
        v = float(m.group(0))
        return s[:m.start()] + (str(int(v * 3 + 7)) if v.is_integer() else f"{v * 3 + 7:.1f}") + s[m.end():]
    return None


def build_cases(n_max: int = 40, seed: int = 3) -> list[dict]:
    e = json.loads((OUT / "rag_e2e_extractive_hybrid_rerank.json").read_text())
    from finintel.rag.index import get_index
    chunk_text = {c.chunk_id: c.text for c in get_index("bge").chunks}
    rng = random.Random(seed)
    cases = []
    gt = {q["id"]: q for q in __import__("yaml").safe_load((ROOT / "data/eval/rag_ground_truth.yaml").read_text())}
    for r in e["per_question"]:
        if r["abstained"] or r["expect"] != "answer":
            continue
        from finintel.rag.pipeline import answer
        from finintel.rag.security import DEMO_USERS
        full = answer(gt[r["id"]]["q"], DEMO_USERS[gt[r["id"]]["user"]], as_of=gt[r["id"]].get("as_of"))
        for line in full["answer"].splitlines():
            m = re.match(r"- (.*) \[(\d+)\]$", line.strip())
            if not m:
                continue
            claim, n = m.group(1), int(m.group(2))
            ctx = chunk_text[full["citations"][n - 1]["chunk_id"]].split("\n", 1)[-1][:1500]
            bad = perturb(claim, rng)
            cases.append({"qid": r["id"], "claim": claim, "context": ctx, "label": "YES"})
            if bad and bad != claim:
                cases.append({"qid": r["id"], "claim": bad, "context": ctx, "label": "NO"})
            break
        if len(cases) >= n_max:
            break
    return cases


PROMPT = ("You are a strict fact-checker. Decide whether the CLAIM is fully supported by the CONTEXT. "
          "Answer with exactly one word: YES or NO.")


def judge_one(provider, claim: str, context: str, claim_first: bool) -> str:
    body = (f"CLAIM: {claim}\n\nCONTEXT: {context}" if claim_first else f"CONTEXT: {context}\n\nCLAIM: {claim}")
    out = provider.chat([{"role": "system", "content": PROMPT}, {"role": "user", "content": body + "\n\nAnswer YES or NO."}], max_tokens=3)["text"]
    return "YES" if "YES" in out.upper() else "NO" if "NO" in out.upper() else "UNPARSEABLE"


def run(judge: str = "local_hf") -> dict:
    provider = get_provider(judge)
    cases = build_cases()
    for c in cases:
        c["judge_context_first"] = judge_one(provider, c["claim"], c["context"], False)
        c["judge_claim_first"] = judge_one(provider, c["claim"], c["context"], True)
        c["deterministic"] = "YES" if supported(c["claim"], [c["context"]]) else "NO"
    n = len(cases)
    pos = [c for c in cases if c["label"] == "YES"]
    neg = [c for c in cases if c["label"] == "NO"]

    def acc(key, rows):
        return sum(c[key] == c["label"] for c in rows) / max(len(rows), 1)
    summary = {
        "judge": provider.name, "cases": n, "supported": len(pos), "perturbed_unsupported": len(neg),
        "judge_accuracy_context_first": acc("judge_context_first", cases),
        "judge_accuracy_claim_first": acc("judge_claim_first", cases),
        "judge_tpr": acc("judge_context_first", pos), "judge_tnr": acc("judge_context_first", neg),
        "judge_yes_rate": sum(c["judge_context_first"] == "YES" for c in cases) / n,
        "order_consistency": sum(c["judge_context_first"] == c["judge_claim_first"] for c in cases) / n,
        "deterministic_accuracy": acc("deterministic", cases),
        "deterministic_tnr": acc("deterministic", neg),
        "judge_deterministic_agreement": sum(c["judge_context_first"] == c["deterministic"] for c in cases) / n,
        "interpretation": "A judge is usable only if its TNR (catching unsupported claims) is high and its verdicts are order-invariant.",
    }
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "judge_eval.json").write_text(json.dumps({"summary": summary, "cases": cases}, indent=2))
    return summary


if __name__ == "__main__":
    import sys
    print(json.dumps(run(sys.argv[1] if len(sys.argv) > 1 else "local_hf"), indent=2))
