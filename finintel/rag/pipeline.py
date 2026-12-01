"""End-to-end RAG pipeline for the Investment Research Copilot (Module A).

query -> screen for injection -> rewrite -> ACL/date/version/issuer pre-filter
      -> hybrid retrieval (BM25 + vector, RRF) -> cross-encoder rerank
      -> abstain if evidence is weak -> sanitize context -> generate (extractive | LLM)
      -> validate citations -> redact PII -> audit log
"""
from __future__ import annotations

import re
import time
from dataclasses import dataclass

import numpy as np

from finintel.audit import log_event
from finintel.llm.providers import estimate_tokens, get_provider, load_prompt
from finintel.rag.index import Hit, get_cross_encoder, get_index
from finintel.rag.query import rewrite
from finintel.rag.security import User, can_access, detect_injection, redact_pii, sanitize_context

# Abstention threshold on the cross-encoder logit of the best passage. ms-marco MiniLM logits
# are > 0 for passages it judges relevant. The value was fixed BEFORE running the evaluation
# set (not tuned on it); its effect is reported in docs/EVALUATION_RESULTS.md.
ABSTAIN_THRESHOLD = 0.0
# Answer-composition history (see docs/EVALUATION_RESULTS.md):
#  v1: sentences from the top-4 passages, sentence logit >= -2 -> padded answers, citation correctness 0.81.
#  v2: sentence logit > 0 -> FAILED the access-control regression test (dropped the Xerox restricted-list
#      sentence for a compliance user). Rejected.
#  v3: v1 sentence threshold, but only from passages the cross-encoder judged relevant
#      (passage logit > 0, same boundary as abstention; the best passage is always eligible).
SENTENCE_MIN_SCORE = -2.0
BOILERPLATE = re.compile(r"SYNTHETIC DOCUMENT|not investment advice|^Table of Contents", re.I)
INSUFFICIENT = "INSUFFICIENT EVIDENCE: the documents you are authorised to access do not support an answer to this question."


@dataclass
class RAGConfig:
    method: str = "hybrid"
    k: int = 6
    rerank: bool = True
    generator: str = "extractive"  # extractive | local_hf | azure
    embedder: str = "bge"
    abstain_threshold: float = ABSTAIN_THRESHOLD


def _citation(n: int, h: Hit) -> dict:
    d = h.chunk.doc
    body = h.chunk.text.split("\n", 1)[-1]
    return {"n": n, "doc_id": d.doc_id, "title": d.title, "version": d.version, "effective_date": d.effective_date,
            "locator": h.chunk.locator, "file": d.file, "doc_type": d.doc_type, "classification": d.classification,
            "synthetic": d.synthetic, "source": d.source, "score": round(h.score, 3), "chunk_id": h.chunk.chunk_id,
            "snippet": redact_pii(body[:400])[0]}


def _split_sentences(text: str) -> list[str]:
    text = text.split("\n", 1)[-1]  # drop the contextual header
    parts = re.split(r"(?<=[.!?])\s+(?=[A-Z(\"'$●•-])|\n+", text)
    return [p.strip(" ●•-") for p in parts if 25 <= len(p.strip()) <= 600 and not BOILERPLATE.search(p)]


def extractive_answer(question: str, hits: list[Hit], max_sentences: int = 4) -> tuple[str, list[int]]:
    """Select the most relevant sentences (cross-encoder scored) and cite their source.
    Grounded by construction: every sentence is copied verbatim from a cited passage."""
    ce = get_cross_encoder()
    eligible = [i for i, h in enumerate(hits[:4]) if i == 0 or h.score > ABSTAIN_THRESHOLD]
    cands = [(i, s) for i in eligible for s in _split_sentences(hits[i].chunk.text)]
    if not cands:
        return INSUFFICIENT, []
    scores = ce.predict([(question, s) for _, s in cands], show_progress_bar=False) if ce else np.zeros(len(cands))
    order = np.argsort(-np.asarray(scores))
    chosen, seen, used = [], set(), []
    for j in order:
        i, s = cands[j]
        key = s.lower()[:80]
        if scores[j] < SENTENCE_MIN_SCORE or key in seen:
            continue
        seen.add(key)
        chosen.append(f"- {s} [{i + 1}]")
        used.append(i + 1)
        if len(chosen) >= max_sentences:
            break
    if not chosen:
        return INSUFFICIENT, []
    return "Evidence from authorised documents:\n" + "\n".join(chosen), sorted(set(used))


def llm_answer(question: str, hits: list[Hit], provider_name: str) -> tuple[str, list[int], dict]:
    prompt = load_prompt("rag_answer")
    sources = "\n\n".join(f"[{i + 1}] ({h.chunk.doc.title}, {h.chunk.locator}, effective {h.chunk.doc.effective_date})\n"
                          f"{h.chunk.text.split(chr(10), 1)[-1][:1200]}" for i, h in enumerate(hits))
    msgs = [{"role": "system", "content": prompt["system"]},
            {"role": "user", "content": prompt["user_template"].format(question=question, sources=sources)}]
    res = get_provider(provider_name).chat(msgs)
    text = res["text"].strip()
    cited = sorted({int(n) for n in re.findall(r"\[(\d+)\]", text)})
    valid = [n for n in cited if 1 <= n <= len(hits)]
    for bad in set(cited) - set(valid):  # strip citations to sources that were never provided
        text = text.replace(f"[{bad}]", "[invalid citation removed]")
    usage = {k: res[k] for k in ("prompt_tokens", "completion_tokens", "cost_usd", "provider")}
    usage["prompt_version"] = f"{prompt['id']}@{prompt['version']}#{prompt['sha256']}"
    return text, valid, usage


def answer(question: str, user: User, cfg: RAGConfig | None = None, as_of: str | None = None,
           filters: dict | None = None) -> dict:
    cfg = cfg or RAGConfig()
    t0 = time.time()
    warnings: list[str] = []
    inj = detect_injection(question)
    if inj:
        log_event(user.user_id, "rag.query_blocked", "copilot", {"question": question, "patterns": inj})
        return {"question": question, "answer": "Request blocked: the question contains instructions that attempt to "
                "override system policy. This event has been logged.", "abstained": True, "blocked": True,
                "citations": [], "warnings": ["prompt_injection_in_query"], "latency_s": round(time.time() - t0, 3)}
    rq = rewrite(question)
    filters = filters or {}
    tickers = filters.get("tickers") or rq.tickers
    ix = get_index(cfg.embedder)
    mask = ix.candidate_mask(lambda roles: can_access(user, roles), as_of=as_of or filters.get("as_of") or rq.as_of,
                             include_history=rq.include_history or filters.get("include_history", False),
                             tickers=tickers or None, doc_types=filters.get("doc_types"))
    t_ret = time.time()
    hits = ix.search(rq.text, mask, method=cfg.method, k=cfg.k, rerank=cfg.rerank)
    retrieval_s = time.time() - t_ret
    # Sanitize retrieved text (prompt-injection defence for indirect injection).
    for h in hits:
        body, removed = sanitize_context(h.chunk.text)
        if removed:
            warnings.append(f"injection_removed_from:{h.chunk.doc.doc_id}")
            h.chunk = type(h.chunk)(h.chunk.chunk_id, h.chunk.doc, h.chunk.locator, body)
    best = hits[0].score if hits else -99
    abstained = (not hits) or (cfg.rerank and best < cfg.abstain_threshold)
    usage: dict = {"provider": "extractive", "prompt_tokens": 0, "completion_tokens": 0, "cost_usd": 0.0,
                   "prompt_version": "n/a (extractive)"}
    if abstained:
        text, used = INSUFFICIENT, []
    elif cfg.generator == "extractive":
        text, used = extractive_answer(rq.text, hits)
        usage["prompt_tokens"] = sum(estimate_tokens(h.chunk.text) for h in hits)  # what an LLM would have consumed
        abstained = text == INSUFFICIENT
    else:
        text, used, usage = llm_answer(rq.text, hits, cfg.generator)
        abstained = "INSUFFICIENT EVIDENCE" in text.upper()
    text, pii = redact_pii(text)
    if pii:
        warnings.append(f"pii_redacted:{pii}")
    citations = [_citation(i + 1, h) for i, h in enumerate(hits)]
    out = {"question": question, "answer": text, "abstained": abstained, "blocked": False,
           "cited_sources": used, "citations": citations, "rewrite": rq.__dict__, "warnings": warnings,
           "retrieval": {"method": cfg.method, "rerank": cfg.rerank, "embedding": ix.version, "best_score": round(best, 3),
                         "eligible_chunks": int(mask.sum()), "retrieval_s": round(retrieval_s, 3)},
           "usage": usage, "latency_s": round(time.time() - t0, 3)}
    log_event(user.user_id, "rag.answer", "copilot",
              {"question": question, "abstained": abstained, "cited": [citations[n - 1]["chunk_id"] for n in used],
               "warnings": warnings, "generator": cfg.generator, "prompt_version": usage.get("prompt_version")})
    return out
