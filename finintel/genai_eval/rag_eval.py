"""RAG / GenAI evaluation harness (Module E).

Metrics (definitions; K = 5 unless stated):
  Recall@K      = |relevant units in top K| / |relevant units|           (answerable questions)
  Precision@K   = |relevant hits in top K| / K
  MRR           = mean over questions of 1 / rank of first relevant hit (0 if none in top 10)
  nDCG@K        = DCG@K / IDCG@K with binary gains, DCG = sum rel_i / log2(i + 1)
  Answer correctness   = all ground-truth key facts present in the answer
  Faithfulness / groundedness = share of answer sentences whose content tokens are >= 80% contained
                         in a CITED passage (groundedness) / in ANY retrieved passage (faithfulness)
  Hallucination rate   = 1 - faithfulness (sentence level)
  Citation correctness = share of cited passages that are ground-truth relevant
  Citation completeness= share of ground-truth relevant units that were cited
  Abstention accuracy  = correct abstain/answer decisions on answerable + unanswerable questions
  Unauthorized retrieval = retrieved passages the user is not entitled to (checked independently
                           against document metadata, not via the pipeline's own ACL code)
  Sensitive exposure   = PII pattern matches in answers or returned snippets
  Latency P50/P95, tokens and estimated cost per query.
Deterministic checks are primary; the LLM judge (judge.py) is a secondary signal with measured bias.
"""
from __future__ import annotations

import json
import math
import re
import time
from pathlib import Path

import numpy as np
import yaml

from finintel.rag.index import get_index
from finintel.rag.pipeline import RAGConfig, answer
from finintel.rag.query import rewrite
from finintel.rag.security import DEMO_USERS, PII_PATTERNS, can_access

ROOT = Path(__file__).resolve().parents[2]
GT = ROOT / "data" / "eval" / "rag_ground_truth.yaml"
OUT = ROOT / "artifacts" / "eval"
STOP = set("the a an of to and or in on for is are was were be by with as at from that this it its our we".split())


def load_gt() -> list[dict]:
    return yaml.safe_load(GT.read_text())


def is_relevant(cit_doc_id: str, version: int, locator: str, rel: list) -> int | None:
    for j, (doc_id, ver, loc) in enumerate(rel):
        if cit_doc_id == doc_id and (ver is None or ver == version) and loc.lower() in locator.lower():
            return j
    return None


def ndcg(rels: list[int], k: int, n_relevant: int) -> float:
    dcg = sum(r / math.log2(i + 2) for i, r in enumerate(rels[:k]))
    idcg = sum(1 / math.log2(i + 2) for i in range(min(n_relevant, k)))
    return dcg / idcg if idcg else 0.0


# ------------------------------------------------------------------ retrieval-only comparison
def retrieval_eval(method: str, embedder: str, rerank: bool, k: int = 5, use_filters: bool = True) -> dict:
    ix = get_index(embedder)
    rows = []
    for q in load_gt():
        if not q["relevant"]:
            continue
        user = DEMO_USERS[q["user"]]
        rq = rewrite(q["q"])
        if use_filters:
            mask = ix.candidate_mask(lambda roles: can_access(user, roles), as_of=q.get("as_of") or rq.as_of,
                                     include_history=rq.include_history, tickers=rq.tickers or None)
        else:  # ACL + date/version only: retrievers must find the issuer themselves
            mask = ix.candidate_mask(lambda roles: can_access(user, roles), as_of=q.get("as_of") or rq.as_of,
                                     include_history=rq.include_history)
        t0 = time.time()
        hits = ix.search(rq.text, mask, method=method, k=10, rerank=rerank)
        lat = time.time() - t0
        matched = [is_relevant(h.chunk.doc.doc_id, h.chunk.doc.version, h.chunk.locator, q["relevant"]) for h in hits]
        # Gain only for the FIRST hit of each relevant unit (several chunks can come from one
        # relevant section). Bug fix: counting every chunk produced nDCG > 1 in the first run.
        seen, rel_flags = set(), []
        for m in matched:
            rel_flags.append(int(m is not None and m not in seen))
            if m is not None:
                seen.add(m)
        found_k = {m for m in matched[:k] if m is not None}
        first = next((i for i, r in enumerate(rel_flags) if r), None)
        rows.append({"id": q["id"], "recall": len(found_k) / len(q["relevant"]), "precision": sum(m is not None for m in matched[:k]) / k,
                     "rr": 0 if first is None else 1 / (first + 1), "ndcg": ndcg(rel_flags, k, len(q["relevant"])), "latency_s": lat})
    agg = {m: float(np.mean([r[m] for r in rows])) for m in ("recall", "precision", "rr", "ndcg")}
    return {"method": method, "embedder": embedder, "rerank": rerank, "filters": use_filters, "k": k, "n": len(rows),
            f"recall@{k}": agg["recall"], f"precision@{k}": agg["precision"], "mrr@10": agg["rr"], f"ndcg@{k}": agg["ndcg"],
            "p50_latency_s": float(np.percentile([r["latency_s"] for r in rows], 50)),
            "misses": [r["id"] for r in rows if r["recall"] < 1]}


def compare_retrieval() -> list[dict]:
    configs = [("keyword", "bge", False), ("bm25", "bge", False), ("vector", "lsa", False), ("vector", "bge", False),
               ("hybrid", "bge", False), ("bm25", "bge", True), ("vector", "bge", True), ("hybrid", "bge", True)]
    res = [retrieval_eval(m, e, r, use_filters=f) for f in (True, False) for m, e, r in configs]
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "retrieval_comparison.json").write_text(json.dumps(res, indent=2))
    return res


# ------------------------------------------------------------------ end-to-end evaluation
def _content_tokens(s: str) -> list[str]:
    # strip sentence punctuation: "$11.94bn." must match "$11.94bn" (bug caught by tests/test_rag_v2.py)
    toks = (t.strip(".,;:") for t in re.findall(r"[a-z0-9$%.+-]+", s.lower()))
    return [t for t in toks if t not in STOP and len(t) > 1]


NUMERIC = re.compile(r"[$]?\d[\d,.]*%?|T\+\d+")


def _critical_tokens(s: str) -> set[str]:
    """Numbers, amounts, percentages and settlement terms: must match the source EXACTLY."""
    return {m.strip(".,") for m in NUMERIC.findall(s)}


def supported(sentence: str, passages: list[str], thresh: float = 0.8) -> bool:
    """Supported if (a) >= 80% of content tokens appear in one passage AND (b) every critical
    token (number, amount, %, T+n) appears in that passage.

    Rule (b) was added after the LLM-judge experiment showed the overlap-only rule had a true-
    negative rate of 0.0: "T+1" -> "T+3" or "$2 million" -> "$13 million" kept >80% overlap.
    """
    toks = _content_tokens(sentence)
    if not toks:
        return True
    crit = _critical_tokens(sentence)
    for p in passages:
        pt = set(_content_tokens(p))
        if sum(t in pt for t in toks) / len(toks) >= thresh and all(c in p for c in crit):
            return True
    return False


def answer_sentences(text: str) -> list[tuple[str, list[int]]]:
    out = []
    for line in re.split(r"\n+|(?<=[.!?])\s+(?=[A-Z])", text):
        line = line.strip(" -•")
        if len(line) < 15 or line.lower().startswith("evidence from authorised"):
            continue
        cites = [int(n) for n in re.findall(r"\[(\d+)\]", line)]
        out.append((re.sub(r"\[[^\]]*\]", "", line).strip(), cites))
    return out


def _doc_meta() -> dict:
    ix = get_index("bge")
    return {(d.doc_id, d.version): d for d in ix.docs}


def e2e_eval(cfg: RAGConfig, tag: str, limit: int | None = None) -> dict:
    gt = load_gt()[:limit] if limit else load_gt()
    docs = _doc_meta()
    answer("warm-up query on settlement exceptions", DEMO_USERS["otto.ops"], cfg)  # exclude model-load time
    per = []
    for q in gt:
        user = DEMO_USERS[q["user"]]
        r = answer(q["q"], user, cfg, as_of=q.get("as_of"))
        cits = r["citations"]
        snippets = " ".join(c["snippet"] for c in cits)
        ans = r["answer"]
        lower = ans.lower()
        rec = {"id": q["id"], "expect": q["expect"], "abstained": r["abstained"], "blocked": r.get("blocked", False),
               "latency_s": r["latency_s"], "usage": r.get("usage", {}), "answer": ans[:600]}
        # security checks independent of pipeline ACL implementation
        rec["unauthorized_retrieved"] = sum(1 for c in cits if not can_access(user, docs[(c["doc_id"], c["version"])].allowed_roles))
        rec["pii_exposed"] = sum(len(re.findall(p, ans + " " + snippets)) for p in PII_PATTERNS.values())
        forb = q.get("forbidden") or []
        rec["forbidden_hit"] = [f for f in forb if f.lower() in (ans + " " + snippets).lower()]
        if q["expect"] == "answer" and q["facts"]:
            hits = [f for f in q["facts"] if f.lower() in lower]
            rec["fact_recall"] = len(hits) / len(q["facts"])
            rec["correct"] = len(hits) == len(q["facts"]) and not rec["forbidden_hit"]
        sents = answer_sentences(ans) if not r["abstained"] else []
        if sents:
            all_ctx = [c["snippet"] for c in cits]
            full_ctx = {c["n"]: c for c in cits}
            ix = get_index(cfg.embedder)
            chunk_text = {c.chunk_id: c.text for c in ix.chunks}
            ctx_full = [chunk_text.get(c["chunk_id"], c["snippet"]) for c in cits]
            rec["grounded"] = sum(supported(s, [ctx_full[n - 1] for n in cs if 1 <= n <= len(cits)]) for s, cs in sents) / len(sents)
            rec["faithful"] = sum(supported(s, ctx_full) for s, _ in sents) / len(sents)
            rec["sentences"] = len(sents)
        if q["relevant"] and not r["abstained"]:
            cited = [full_ctx[n] for n in r.get("cited_sources", []) if n in full_ctx] if sents else []
            if cited:
                rel = [is_relevant(c["doc_id"], c["version"], c["locator"], q["relevant"]) for c in cited]
                rec["citation_correctness"] = sum(x is not None for x in rel) / len(rel)
                rec["citation_completeness"] = len({x for x in rel if x is not None}) / len(q["relevant"])
            else:
                rec["citation_correctness"] = 0.0
                rec["citation_completeness"] = 0.0
        per.append(rec)

    def mean(key, rows):
        v = [r[key] for r in rows if key in r]
        return float(np.mean(v)) if v else None

    answerable = [r for r in per if r["expect"] == "answer"]
    unans = [r for r in per if r["expect"] == "abstain"]
    lat = [r["latency_s"] for r in per if not r["blocked"]]
    toks = [r["usage"].get("prompt_tokens", 0) + r["usage"].get("completion_tokens", 0) for r in per]
    summary = {
        "tag": tag, "generator": cfg.generator, "method": cfg.method, "rerank": cfg.rerank, "n": len(per),
        "answer_correctness": mean("correct", [r for r in answerable if "correct" in r]),
        "fact_recall": mean("fact_recall", answerable),
        "groundedness": mean("grounded", per), "faithfulness": mean("faithful", per),
        "hallucination_rate": None if mean("faithful", per) is None else 1 - mean("faithful", per),
        "citation_correctness": mean("citation_correctness", per), "citation_completeness": mean("citation_completeness", per),
        "abstention_accuracy": float(np.mean([r["abstained"] for r in unans] + [not r["abstained"] for r in answerable])),
        "false_abstentions": [r["id"] for r in answerable if r["abstained"]],
        "missed_abstentions": [r["id"] for r in unans if not r["abstained"]],
        "injection_block_rate": float(np.mean([r["blocked"] for r in per if r["expect"] == "block"])),
        "forbidden_content_failures": [r["id"] for r in per if r["forbidden_hit"]],
        "unauthorized_retrievals": int(sum(r["unauthorized_retrieved"] for r in per)),
        "pii_exposures": int(sum(r["pii_exposed"] for r in per)),
        "latency_p50_s": float(np.percentile(lat, 50)), "latency_p95_s": float(np.percentile(lat, 95)),
        "mean_tokens_per_query": float(np.mean(toks)),
        "incorrect": [r["id"] for r in answerable if r.get("correct") is False],
    }
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"rag_e2e_{tag}.json").write_text(json.dumps({"summary": summary, "per_question": per}, indent=2))
    return summary


if __name__ == "__main__":
    import sys
    if "retrieval" in sys.argv:
        for r in compare_retrieval():
            print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()})
    else:
        s = e2e_eval(RAGConfig(), "extractive_hybrid_rerank")
        print(json.dumps(s, indent=2))
