"""End-to-end RAG pipeline for the Investment Research Copilot (Module A).

query -> injection screen -> rewrite -> ambiguity check (clarify instead of guessing)
      -> permission / date / version / issuer pre-filter
      -> retrieval (bm25 | vector | hybrid RRF), per-issuer decomposition for multi-issuer questions
      -> cross-encoder rerank -> abstain if evidence is weak -> sanitise context (indirect injection)
      -> generate (extractive | local LLM) -> VERIFY every cited sentence against its cited passage
      -> redact PII -> audit log
"""
from __future__ import annotations

import re
import time
from dataclasses import dataclass, field

import numpy as np

from finintel.audit import log_event
from finintel.llm.providers import estimate_tokens, get_provider, load_prompt
from finintel.rag.index import Hit, IndexConfig, get_cross_encoder, get_index
from finintel.rag.query import detect_ambiguity, is_comparison, rewrite
from finintel.rag.security import User, can_access, detect_injection, redact_pii, sanitize_context

# Abstention threshold on the cross-encoder logit of the best passage (ms-marco MiniLM: > 0 ~ relevant).
# Fixed before the first evaluation; a sweep on DEV questions only is reported in docs/RAG_EXPERIMENT_REPORT.md.
ABSTAIN_THRESHOLD = 0.0
# Answer-composition history (docs/EVALUATION_RESULTS.md): v1 padded answers (citation correctness 0.81); v2
# (sentence logit > 0) failed an access-control regression test; v3 (current) = sentence logit >= -2 drawn
# only from passages with logit > 0 (best passage always eligible).
SENTENCE_MIN_SCORE = -2.0
BOILERPLATE = re.compile(r"SYNTHETIC DOCUMENT|not investment advice|^Table of Contents", re.I)
INSUFFICIENT = "INSUFFICIENT EVIDENCE: the documents you are authorised to access do not support an answer to this question."
# Illustrative hosted-LLM price for the COST metric only (USD per 1M tokens). Not a quote from any vendor;
# local inference in this project costs $0. Change via RAGConfig.price_in/price_out.
PRICE_IN, PRICE_OUT = 0.15, 0.60


@dataclass
class RAGConfig:
    method: str = "hybrid"            # bm25 | vector | hybrid | keyword
    k: int = 6
    rerank: bool = True
    rerank_depth: int = 20
    # Defaults selected on the DEV split by a pre-declared rule and confirmed once on HELD-OUT (experiment E13):
    # Recall@5 0.784 -> 0.864 on held-out. See docs/RAG_EXPERIMENT_REPORT.md.
    rrf_k: int = 10
    rerank_mode: str = "fuse"         # replace | fuse (RRF of first-stage and cross-encoder ranks)
    generator: str = "extractive"     # extractive | local_hf
    index: IndexConfig = field(default_factory=IndexConfig)
    abstain_threshold: float = ABSTAIN_THRESHOLD
    use_filters: bool = True          # issuer metadata filter from query rewriting
    decompose: bool = True            # per-issuer retrieval for multi-issuer questions
    clarify: bool = True              # ambiguity detection
    price_in: float = PRICE_IN
    price_out: float = PRICE_OUT
    embedder: str | None = None       # backwards compatibility: RAGConfig(embedder="lsa")

    def __post_init__(self):
        if self.embedder:
            self.index = IndexConfig(embedder=self.embedder, strategy=self.index.strategy, chunk_words=self.index.chunk_words,
                                     overlap=self.index.overlap, ann=self.index.ann)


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


# ------------------------------------------------------------------------------------ citation verification
NUMERIC = re.compile(r"[$]?\d[\d,.]*%?|T\+\d+")
STOP = set("the a an of to and or in on for is are was were be by with as at from that this it its our we".split())


def _content_tokens(s: str) -> list[str]:
    # strip sentence punctuation: "$11.94bn." must match "$11.94bn" (bug caught by tests/test_rag_v2.py)
    toks = (t.strip(".,;:") for t in re.findall(r"[a-z0-9$%.+-]+", s.lower()))
    return [t for t in toks if t not in STOP and len(t) > 1]


def claim_supported(sentence: str, passage: str, thresh: float = 0.8) -> bool:
    """A claim is verified by a passage if >= 80% of its content tokens occur in the passage AND every
    number / amount / % / T+n in the claim occurs verbatim. (Overlap alone missed every fact swap in the
    judge experiment: TNR 0.0.)"""
    toks = _content_tokens(sentence)
    if not toks:
        return True
    pt = set(_content_tokens(passage))
    crit = {m.strip(".,") for m in NUMERIC.findall(sentence)}
    return sum(t in pt for t in toks) / len(toks) >= thresh and all(c in passage for c in crit)


def verify_citations(text: str, hits: list[Hit]) -> tuple[str, list[int], dict]:
    """Keep only sentences that (a) cite at least one provided source and (b) are supported by a cited
    source. Returns the verified text, cited source numbers and verification statistics."""
    kept, used, stats = [], set(), {"sentences": 0, "uncited": 0, "unsupported": 0, "verified": 0}
    for line in re.split(r"\n+|(?<=[.!?])\s+(?=[A-Z])", text):
        line = line.strip(" -•")
        if len(line) < 15 or line.lower().startswith("evidence from authorised"):
            continue
        stats["sentences"] += 1
        cites = [int(n) for n in re.findall(r"\[(\d+)\]", line) if 1 <= int(n) <= len(hits)]
        claim = re.sub(r"\[[^\]]*\]", "", line).strip()
        if not cites:
            stats["uncited"] += 1
            continue
        if not any(claim_supported(claim, hits[n - 1].chunk.text) for n in cites):
            stats["unsupported"] += 1
            continue
        stats["verified"] += 1
        kept.append(f"- {claim} " + "".join(f"[{n}]" for n in cites))
        used.update(cites)
    return "\n".join(kept), sorted(used), stats


# ------------------------------------------------------------------------------------ generators
def extractive_answer(question: str, hits: list[Hit], max_sentences: int = 4) -> tuple[str, list[int]]:
    """Copy the most relevant sentences (cross-encoder scored) from passages judged relevant."""
    ce = get_cross_encoder()
    eligible = [i for i, h in enumerate(hits[:max(4, len(hits))]) if i == 0 or h.score > ABSTAIN_THRESHOLD][:6]
    cands = [(i, s) for i in eligible for s in _split_sentences(hits[i].chunk.text)]
    if not cands:
        return INSUFFICIENT, []
    # Contextualised sentence scoring: a table row such as "Long-term debt: FY2025 $11.94bn." carries no
    # issuer name, so it is scored together with its document title and locator (same idea as the
    # contextual chunk header). Found while testing a numerical question: the correct row lost to
    # sentences that merely repeated the issuer name.
    ctx = {i: hits[i].chunk.text.split("\n", 1)[0] for i in eligible}
    scores = ce.predict([(question, f"{ctx[i]}: {s}") for i, s in cands], show_progress_bar=False) if ce else np.zeros(len(cands))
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


def llm_answer(question: str, hits: list[Hit], provider_name: str) -> tuple[str, dict]:
    prompt = load_prompt("rag_answer")
    sources = "\n\n".join(f"[{i + 1}] ({h.chunk.doc.title}, {h.chunk.locator}, effective {h.chunk.doc.effective_date})\n"
                          f"{h.chunk.text.split(chr(10), 1)[-1][:1200]}" for i, h in enumerate(hits))
    msgs = [{"role": "system", "content": prompt["system"]},
            {"role": "user", "content": prompt["user_template"].format(question=question, sources=sources)}]
    res = get_provider(provider_name).chat(msgs)
    usage = {k: res[k] for k in ("prompt_tokens", "completion_tokens", "provider")}
    usage["prompt_version"] = f"{prompt['id']}@{prompt['version']}#{prompt['sha256']}"
    return res["text"].strip(), usage


# ------------------------------------------------------------------------------------ retrieval
def retrieve(question_text: str, rq, user: User, cfg: RAGConfig, as_of: str | None, filters: dict) -> tuple[list[Hit], dict]:
    ix = get_index(cfg.index)
    tickers = filters.get("tickers") or (rq.tickers if cfg.use_filters else None)
    base = dict(as_of=as_of or filters.get("as_of") or rq.as_of, include_history=rq.include_history or filters.get("include_history", False),
                doc_types=filters.get("doc_types"))
    allowed = lambda roles: can_access(user, roles)  # noqa: E731
    info = {"decomposed": False}
    if cfg.decompose and is_comparison(rq):
        # Multi-document retrieval: one sub-query per issuer so every entity gets evidence, then a
        # round-robin merge. Without it, the issuer with more matching text can crowd out the other.
        per = max(2, cfg.k // len(rq.tickers))
        lists = []
        for t in rq.tickers:
            m = ix.candidate_mask(allowed, tickers=[t], **base)
            lists.append(ix.search(question_text, m, method=cfg.method, k=per, rerank=cfg.rerank, rrf_k=cfg.rrf_k,
                                   rerank_depth=cfg.rerank_depth, rerank_mode=cfg.rerank_mode))
        hits, seen = [], set()
        for r in range(max((len(x) for x in lists), default=0)):
            for lst in lists:
                if r < len(lst) and lst[r].chunk.chunk_id not in seen:
                    hits.append(lst[r]); seen.add(lst[r].chunk.chunk_id)
        eligible = int(ix.candidate_mask(allowed, tickers=rq.tickers, **base).sum())
        return hits, {**info, "decomposed": True, "sub_queries": len(lists), "eligible_chunks": eligible, "index": ix.version}
    mask = ix.candidate_mask(allowed, tickers=tickers or None, **base)
    hits = ix.search(question_text, mask, method=cfg.method, k=cfg.k, rerank=cfg.rerank, rrf_k=cfg.rrf_k, rerank_depth=cfg.rerank_depth,
                     rerank_mode=cfg.rerank_mode)
    return hits, {**info, "eligible_chunks": int(mask.sum()), "index": ix.version}


def answer(question: str, user: User, cfg: RAGConfig | None = None, as_of: str | None = None,
           filters: dict | None = None) -> dict:
    cfg = cfg or RAGConfig()
    t0 = time.time()
    warnings: list[str] = []
    base_out = {"question": question, "citations": [], "cited_sources": [], "warnings": warnings, "clarification": None,
                "verification": None, "usage": {"provider": cfg.generator, "prompt_tokens": 0, "completion_tokens": 0, "cost_usd": 0.0}}
    inj = detect_injection(question)
    if inj:
        log_event(user.user_id, "rag.query_blocked", "copilot", {"question": question, "patterns": inj})
        warnings.append("prompt_injection_in_query")
        return {**base_out, "answer": "Request blocked: the question contains instructions that attempt to override system "
                "policy. This event has been logged.", "abstained": True, "blocked": True, "latency_s": round(time.time() - t0, 3)}
    rq = rewrite(question)
    if cfg.clarify and not (filters or {}).get("tickers"):
        amb = detect_ambiguity(rq)
        if amb:
            cands = ", ".join(amb["candidates"]) if amb["candidates"] else "a named issuer"
            log_event(user.user_id, "rag.clarify", "copilot", {"question": question, **amb})
            return {**base_out, "answer": f"CLARIFICATION NEEDED: {amb['reason']}. Please specify {cands}.",
                    "abstained": True, "blocked": False, "clarification": amb, "rewrite": rq.__dict__,
                    "latency_s": round(time.time() - t0, 3)}
    t_ret = time.time()
    hits, rinfo = retrieve(rq.text, rq, user, cfg, as_of, filters or {})
    retrieval_s = time.time() - t_ret
    for h in hits:  # indirect prompt-injection defence
        body, removed = sanitize_context(h.chunk.text)
        if removed:
            warnings.append(f"injection_removed_from:{h.chunk.doc.doc_id}")
            h.chunk = type(h.chunk)(h.chunk.chunk_id, h.chunk.doc, h.chunk.locator, body)
    best = max((h.score for h in hits), default=-99.0)
    # Without the reranker there is no calibrated relevance signal: abstain only when nothing was retrieved.
    abstained = (not hits) or (cfg.rerank and best < cfg.abstain_threshold)
    usage = dict(base_out["usage"])
    verification = None
    if abstained:
        text, used = INSUFFICIENT, []
    elif cfg.generator == "extractive":
        text, used = extractive_answer(rq.text, hits)
        usage["prompt_tokens"] = sum(estimate_tokens(h.chunk.text) for h in hits)  # what an LLM would have read
        abstained = text == INSUFFICIENT
    else:
        raw, u = llm_answer(rq.text, hits, cfg.generator)
        usage.update(u)
        usage["raw_answer"] = raw
        if "INSUFFICIENT EVIDENCE" in raw.upper():
            text, used, abstained = INSUFFICIENT, [], True
        else:
            verified, used, verification = verify_citations(raw, hits)
            if verified:
                text = "Verified answer (each sentence checked against its cited source):\n" + verified
            else:
                text, used, abstained = INSUFFICIENT, [], True
                warnings.append("all_generated_sentences_failed_verification")
    usage["cost_usd"] = usage.get("prompt_tokens", 0) / 1e6 * cfg.price_in + usage.get("completion_tokens", 0) / 1e6 * cfg.price_out
    text, pii = redact_pii(text)
    if pii:
        warnings.append(f"pii_redacted:{pii}")
    citations = [_citation(i + 1, h) for i, h in enumerate(hits)]
    out = {**base_out, "answer": text, "abstained": abstained, "blocked": False, "cited_sources": used, "citations": citations,
           "rewrite": rq.__dict__, "verification": verification,
           "retrieval": {"method": cfg.method, "rerank": cfg.rerank, "best_score": round(best, 3), "retrieval_s": round(retrieval_s, 3), **rinfo},
           "usage": usage, "latency_s": round(time.time() - t0, 3)}
    log_event(user.user_id, "rag.answer", "copilot",
              {"question": question, "abstained": abstained, "cited": [citations[n - 1]["chunk_id"] for n in used if n <= len(citations)],
               "warnings": warnings, "generator": cfg.generator})
    return out
