"""Risk-extraction service used by the FinIntel API (Fine-tuning Lab and Research Copilot).

Serving design (from the v2 evaluation, docs/FINETUNING_EXPERIMENT_REPORT.md):
  * the LoRA adapter is merged into the base weights at load time (no adapter overhead per token);
  * output is parsed, validated against the JSON schema and GROUNDED: an item is shown only if its
    evidence sentence appears in the source text and every number it quotes appears there too;
    ungrounded items are returned separately as rejected, never silently shown;
  * RAG mode retrieves entitlement-filtered chunks first (the same ACL pre-filter as the copilot),
    then extracts per chunk, so a user can never extract from a document they cannot read.
The model loads lazily on first use (~10 s); if the adapter is missing the service reports
`available: false` instead of failing.
"""
from __future__ import annotations

import os
import threading
import time
from pathlib import Path

from finintel.finetune.schema import CATEGORIES, DIRECTIONS, SEVERITIES, coerce, grounded_item, parse_json, schema_errors

ROOT = Path(__file__).resolve().parents[2]
ADAPTER = ROOT / "artifacts" / "finetune" / "v2" / "lora_r16" / "adapter"
MAX_CHARS = 4000

_lock = threading.Lock()
_model = None


def available() -> bool:
    return (ADAPTER / "adapter_model.safetensors").exists()


def _load():
    global _model
    if _model is None:
        os.environ.setdefault("HF_HUB_OFFLINE", "1")
        from finintel.finetune.eval_v2 import load_model
        _model = load_model("lora")
    return _model


def _generate(texts: list[str]) -> list[dict]:
    from finintel.finetune.eval_v2 import generate
    tok, model = _load()
    rows = [{"id": str(i), "text": t} for i, t in enumerate(texts)]
    return generate(tok, model, rows, "minimal", batch=max(1, len(rows)))


def postprocess(raw: str, text: str) -> dict:
    """Parse, validate and ground one model output (pure function, unit-tested)."""
    obj = parse_json(raw)
    errs = schema_errors(obj) if obj is not None else ["not valid JSON"]
    view = coerce(obj)
    kept, rejected = [], []
    for it in view["risks"]:
        g = grounded_item(it, text)
        g["in_schema"] = (it["category"] in CATEGORIES and it["direction"] in DIRECTIONS
                          and it["severity"] in SEVERITIES)
        (kept if g["grounded"] and g["in_schema"] else rejected).append({**it, **g})
    return {"issuer": view["issuer"], "risks": kept, "rejected_ungrounded": rejected,
            "schema_valid": not errs, "schema_errors": errs[:5]}


def extract(text: str) -> dict:
    if not available():
        return {"available": False, "reason": "adapter not found; run `make finetune-v2`"}
    text = text.strip()[:MAX_CHARS]
    t0 = time.time()
    with _lock:
        g = _generate([text])[0]
    out = postprocess(g["raw"], text)
    return {"available": True, **out, "raw_output": g["raw"], "latency_s": round(time.time() - t0, 2),
            "output_tokens": g["output_tokens"], "model": "finintel-risk-extractor 2.0.0 (Qwen2.5-0.5B-Instruct + LoRA r=16)"}


def extract_rag(question: str, user, k: int = 3) -> dict:
    """Retrieve (entitlement-filtered) then extract from each chunk; items keep their chunk citation."""
    if not available():
        return {"available": False, "reason": "adapter not found; run `make finetune-v2`"}
    from finintel.audit import log_event
    from finintel.rag.pipeline import RAGConfig, retrieve
    from finintel.rag.query import rewrite
    from finintel.rag.security import detect_injection
    if detect_injection(question):
        log_event(user.user_id, "extract.query_blocked", "finetune", {"question": question})
        return {"available": True, "blocked": True, "risks": [], "sources": []}
    t0 = time.time()
    cfg = RAGConfig()
    cfg.k = k
    rq = rewrite(question)
    hits, info = retrieve(rq.text, rq, user, cfg, None, {})
    texts = [f"Excerpt from {h.chunk.doc.title}. {h.chunk.text}" for h in hits[:k]]
    with _lock:
        gens = _generate(texts) if texts else []
    risks, rejected, sources, seen = [], [], [], set()
    for n, (h, t, g) in enumerate(zip(hits, texts, gens), 1):
        sources.append({"n": n, "doc_id": h.chunk.doc.doc_id, "title": h.chunk.doc.title, "locator": h.chunk.locator,
                        "classification": h.chunk.doc.classification})
        p = postprocess(g["raw"], t)
        for it in p["risks"]:
            key = it["evidence"].lower()
            if key not in seen:
                seen.add(key); risks.append({**it, "source": n})
        rejected += [{**it, "source": n} for it in p["rejected_ungrounded"]]
    log_event(user.user_id, "extract.rag", "finetune", {"question": question, "sources": [s["doc_id"] for s in sources],
                                                          "items": len(risks)})
    return {"available": True, "blocked": False, "question": question, "risks": risks, "rejected_ungrounded": rejected,
            "sources": sources, "eligible_chunks": info.get("eligible_chunks"), "latency_s": round(time.time() - t0, 2)}
