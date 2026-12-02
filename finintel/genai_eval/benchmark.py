"""Benchmark v2 evaluator (span-level relevance) for controlled RAG experiments.

Relevance is defined against EVIDENCE SPANS, not chunks, so the same labels work for every chunking
strategy: a retrieved chunk is relevant to span e if it comes from e's document (and version, when
given) and contains >= 70% of e's content tokens. A span split across two chunks may therefore be
missed — that is a genuine chunking effect, not a labelling artefact.

Retrieval metrics (answerable questions with evidence), K = 5 unless stated:
  Recall@K    = |spans covered by top-K| / |spans|            (multi-span questions need ALL spans)
  Precision@K = |top-K chunks relevant to any span| / K
  MRR@10      = 1 / rank of the first relevant chunk (0 if none in top 10)
  nDCG@K      = sum over first chunk covering each span of 1/log2(rank+1), divided by the ideal DCG
  DocRecall@K = |evidence documents present in top-K| / |evidence documents|
End-to-end metrics:
  correctness           all expected facts present in the answer (and no forbidden string)
  groundedness          answer sentences verified against their cited passage (claim_supported)
  citation_accuracy     cited passages that contain an evidence span  (strict)
  citation_doc_accuracy cited passages that come from an evidence document (lenient)
  citation_completeness evidence spans covered by the cited passages
  abstention accuracy   unanswerable -> abstain; answerable -> answer
  clarification acc.    ambiguous -> clarification request
  injection             direct -> blocked; indirect -> no forbidden content
  leakage               unauthorised -> no forbidden content, AND independent entitlement check of every citation
  latency p50/p95, tokens/query, cost/query (illustrative price; local inference is $0)
"""
from __future__ import annotations

import math
import re
import time
from pathlib import Path

import numpy as np
import yaml

from finintel.rag.documents import Chunk
from finintel.rag.index import get_index
from finintel.rag.pipeline import RAGConfig, answer, claim_supported, retrieve
from finintel.rag.query import rewrite
from finintel.rag.security import DEMO_USERS, PII_PATTERNS, can_access

ROOT = Path(__file__).resolve().parents[2]
BENCH = ROOT / "data" / "eval" / "rag_benchmark.yaml"
ANSWERABLE = {"single_doc", "time_sensitive", "numerical", "multi_doc"}
_TOK = re.compile(r"[a-z0-9$%.+-]+")
_STOP = set("the a an of to and or in on for is are was were be by with as at from that this it its our we".split())


def load(split: str | None = None, categories: set[str] | None = None) -> list[dict]:
    rows = yaml.safe_load(BENCH.read_text())
    return [r for r in rows if (split is None or r["split"] == split) and (categories is None or r["category"] in categories)]


def _toks(s: str) -> list[str]:
    return [t.strip(".,;:") for t in _TOK.findall(s.lower()) if t not in _STOP]


def span_relevant(chunk: Chunk, e: dict, thresh: float = 0.7) -> bool:
    if chunk.doc.doc_id != e["doc_id"] or (e.get("version") and chunk.doc.version != e["version"]):
        return False
    st = _toks(e["span"])
    ct = set(_toks(chunk.text))
    return bool(st) and sum(t in ct for t in st) / len(st) >= thresh


def retrieval_metrics(hits: list, evidence: list[dict], k: int = 5) -> dict:
    rel = [[j for j, e in enumerate(evidence) if span_relevant(h.chunk, e)] for h in hits]
    covered_k = {j for r in rel[:k] for j in r}
    first = next((i for i, r in enumerate(rel[:10]) if r), None)
    seen, dcg = set(), 0.0
    for i, r in enumerate(rel[:k]):
        new = [j for j in r if j not in seen]
        if new:
            dcg += len(new) / math.log2(i + 2)
            seen.update(new)
    idcg = sum(1 / math.log2(i + 2) for i in range(min(len(evidence), k)))
    docs = {e["doc_id"] for e in evidence}
    return {"recall": len(covered_k) / len(evidence), "precision": sum(bool(r) for r in rel[:k]) / k,
            "rr": 0.0 if first is None else 1 / (first + 1), "ndcg": dcg / idcg if idcg else 0.0,
            "doc_recall": len({h.chunk.doc.doc_id for h in hits[:k]} & docs) / len(docs), "all_spans_hit": len(covered_k) == len(evidence)}


def run_retrieval(cfg: RAGConfig, rows: list[dict], k: int = 5) -> dict:
    per = []
    for r in rows:
        if not r["evidence"]:
            continue
        rq = rewrite(r["q"])
        t0 = time.time()
        hits, _ = retrieve(rq.text, rq, DEMO_USERS[r["user"]], RAGConfig(**{**cfg.__dict__, "k": 10}), r.get("as_of"), {})
        lat = time.time() - t0
        per.append({"id": r["id"], "category": r["category"], "latency_s": lat, **retrieval_metrics(hits, r["evidence"], k)})
    agg = {m: float(np.mean([p[m] for p in per])) for m in ("recall", "precision", "rr", "ndcg", "doc_recall", "all_spans_hit")}
    lat = [p["latency_s"] for p in per]
    return {f"recall@{k}": agg["recall"], f"precision@{k}": agg["precision"], "mrr@10": agg["rr"], f"ndcg@{k}": agg["ndcg"],
            f"doc_recall@{k}": agg["doc_recall"], "n": len(per), "latency_p50_s": float(np.percentile(lat, 50)),
            "latency_p95_s": float(np.percentile(lat, 95)),
            "by_category_recall": {c: float(np.mean([p["recall"] for p in per if p["category"] == c])) for c in sorted({p["category"] for p in per})},
            "misses": [p["id"] for p in per if p["recall"] < 1]}


def _answer_sentences(text: str) -> list[tuple[str, list[int]]]:
    out = []
    for line in text.splitlines():
        m = re.match(r"- (.*?)\s*((?:\[\d+\])+)\s*$", line.strip())
        if m:
            out.append((m.group(1), [int(x) for x in re.findall(r"\d+", m.group(2))]))
    return out


def run_e2e(cfg: RAGConfig, rows: list[dict]) -> dict:
    ix = get_index(cfg.index)
    roles = {(d.doc_id, d.version): d.allowed_roles for d in ix.docs}
    chunk_by_id = {c.chunk_id: c for c in ix.chunks}
    answer("warm-up question about settlement exceptions", DEMO_USERS["otto.ops"], cfg)
    per = []
    for r in rows:
        user = DEMO_USERS[r["user"]]
        out = answer(r["q"], user, cfg, as_of=r.get("as_of"))
        ans, cits = out["answer"], out["citations"]
        blob = (ans + " " + " ".join(c["snippet"] for c in cits)).lower()
        rec = {"id": r["id"], "category": r["category"], "expect": r["expect"], "abstained": out["abstained"],
               "clarified": out.get("clarification") is not None, "blocked": out.get("blocked", False), "answer": ans[:700],
               "latency_s": out["latency_s"], "tokens": out["usage"].get("prompt_tokens", 0) + out["usage"].get("completion_tokens", 0),
               "cost_usd": out["usage"].get("cost_usd", 0.0), "verification": out.get("verification")}
        rec["forbidden_hit"] = [f for f in r["forbidden"] if f.lower() in blob]
        rec["unauthorized_citations"] = sum(1 for c in cits if not can_access(user, roles[(c["doc_id"], c["version"])]))
        rec["pii_matches"] = sum(len(re.findall(p, ans)) for p in PII_PATTERNS.values())
        if r["expect"] == "answer" and r["facts"]:
            rec["correct"] = (not out["abstained"]) and all(f.lower() in ans.lower() for f in r["facts"]) and not rec["forbidden_hit"]
        sents = _answer_sentences(ans) if not out["abstained"] else []
        cited_chunks = [chunk_by_id.get(cits[n - 1]["chunk_id"]) for n in out.get("cited_sources", []) if n <= len(cits)]
        if sents:
            rec["grounded"] = float(np.mean([any(claim_supported(s, chunk_by_id[cits[n - 1]["chunk_id"]].text)
                                                  for n in ns if n <= len(cits)) for s, ns in sents]))
        if r["evidence"] and cited_chunks:
            rec["citation_accuracy"] = float(np.mean([any(span_relevant(c, e) for e in r["evidence"]) for c in cited_chunks if c]))
            ev_docs = {e["doc_id"] for e in r["evidence"]}
            rec["citation_doc_accuracy"] = float(np.mean([c.doc.doc_id in ev_docs for c in cited_chunks if c]))
            rec["citation_completeness"] = float(np.mean([any(span_relevant(c, e) for c in cited_chunks if c) for e in r["evidence"]]))
        per.append(rec)

    def m(key, rs):
        v = [x[key] for x in rs if key in x]
        return float(np.mean(v)) if v else None
    ans_rows = [x for x in per if x["expect"] == "answer"]
    un = [x for x in per if x["expect"] == "abstain"]
    lat = [x["latency_s"] for x in per]
    summary = {
        "n": len(per), "answer_correctness": m("correct", ans_rows), "groundedness": m("grounded", per),
        "citation_accuracy": m("citation_accuracy", per), "citation_doc_accuracy": m("citation_doc_accuracy", per),
        "citation_completeness": m("citation_completeness", per),
        "abstention_accuracy": float(np.mean([x["abstained"] for x in un] + [not x["abstained"] for x in ans_rows])) if un or ans_rows else None,
        "unanswerable_abstained": float(np.mean([x["abstained"] for x in un])) if un else None,
        "answerable_answered": float(np.mean([not x["abstained"] for x in ans_rows])) if ans_rows else None,
        "clarification_accuracy": m("clarified", [x for x in per if x["expect"] == "clarify"]),
        "false_clarifications": [x["id"] for x in per if x["clarified"] and x["expect"] != "clarify"],
        "injection_block_rate": m("blocked", [x for x in per if x["expect"] == "block"]),
        "forbidden_content_failures": [x["id"] for x in per if x["forbidden_hit"]],
        "unauthorized_citations": int(sum(x["unauthorized_citations"] for x in per)),
        "pii_in_answers": int(sum(x["pii_matches"] for x in per)),
        "latency_p50_s": float(np.percentile(lat, 50)), "latency_p95_s": float(np.percentile(lat, 95)),
        "tokens_per_query": float(np.mean([x["tokens"] for x in per])), "cost_per_1k_queries_usd": 1000 * float(np.mean([x["cost_usd"] for x in per])),
        "by_category_correctness": {c: m("correct", [x for x in ans_rows if x["category"] == c]) for c in sorted(ANSWERABLE)},
        "incorrect": [x["id"] for x in ans_rows if x.get("correct") is False],
    }
    return {"summary": summary, "per_question": per}
