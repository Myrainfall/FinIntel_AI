"""Controlled RAG experiments: change ONE variable at a time against a fixed baseline.

Protocol
  1. Every experiment runs on the DEV split. Choices (e.g. chunk size, abstention threshold) may only be
     made from DEV results.
  2. The baseline and the DEV-selected configuration are then run ONCE on the HELD-OUT split for reporting.
Baseline: hybrid (BM25 + bge, RRF k=60) -> cross-encoder rerank (depth 20) -> extractive answer,
fixed 140-word chunks with 30 overlap, exact vector search, metadata filters on, decomposition on.

Run:  python -m finintel.genai_eval.experiments            (all DEV experiments + held-out confirmation)
      python -m finintel.genai_eval.experiments ann        (HNSW vs exact, incl. 100k-vector scale test)
Outputs: artifacts/eval/experiments/<name>.json and artifacts/eval/experiments/summary.json
"""
from __future__ import annotations

import copy
import json
import sys
import time
from pathlib import Path

import numpy as np

from finintel.genai_eval.benchmark import ANSWERABLE, load, run_e2e, run_retrieval
from finintel.rag.index import IndexConfig, get_index
from finintel.rag.pipeline import RAGConfig

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "artifacts" / "eval" / "experiments"
BASE = RAGConfig()


def variant(**kw) -> RAGConfig:
    c = copy.deepcopy(BASE)
    idx = kw.pop("index", None)
    for k, v in kw.items():
        setattr(c, k, v)
    if idx:
        c.index = IndexConfig(**{**BASE.index.__dict__, **idx})
    return c


def _round(x):
    if isinstance(x, float):
        return round(x, 4)
    if isinstance(x, dict):
        return {k: _round(v) for k, v in x.items()}
    return x


def save(name: str, obj: dict) -> dict:
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{name}.json").write_text(json.dumps(_round(obj), indent=2))
    return obj


def retrieval_experiment(name: str, variable: str, configs: dict[str, RAGConfig], split: str = "dev") -> dict:
    rows = load(split)
    res = {}
    for label, cfg in configs.items():
        t0 = time.time()
        r = run_retrieval(cfg, rows)
        r["wall_s"] = time.time() - t0
        ix = get_index(cfg.index)
        r["n_chunks"] = len(ix.chunks)
        res[label] = r
        print(f"  {name:22s} {label:28s} R@5={r['recall@5']:.3f} P@5={r['precision@5']:.3f} MRR={r['mrr@10']:.3f} "
              f"nDCG={r['ndcg@5']:.3f} p50={r['latency_p50_s']:.2f}s", flush=True)
    return save(name, {"variable": variable, "split": split, "results": res})


def e2e_experiment(name: str, variable: str, configs: dict[str, RAGConfig], split: str = "dev", categories=None) -> dict:
    rows = load(split, categories)
    res = {}
    for label, cfg in configs.items():
        out = run_e2e(cfg, rows)
        res[label] = out
        s = out["summary"]
        print(f"  {name:22s} {label:28s} correct={s['answer_correctness']} cite_acc={s['citation_accuracy']} "
              f"abstain_acc={s['abstention_accuracy']} p95={s['latency_p95_s']:.2f}s", flush=True)
    return save(name, {"variable": variable, "split": split, "results": res})


def run_all() -> dict:
    t0 = time.time()
    print("E1/E2 retriever x reranking", flush=True)
    retrieval_experiment("E1_retriever", "retrieval method (no reranking)", {
        "bm25": variant(method="bm25", rerank=False), "vector": variant(method="vector", rerank=False),
        "hybrid_rrf": variant(method="hybrid", rerank=False)})
    retrieval_experiment("E2_rerank", "cross-encoder reranking on each retriever", {
        "bm25+rerank": variant(method="bm25"), "vector+rerank": variant(method="vector"), "hybrid+rerank": variant(method="hybrid")})
    print("E3 chunk size", flush=True)
    retrieval_experiment("E3_chunk_size", "fixed chunk size (overlap = 25%)", {
        "fixed-64-16": variant(index={"chunk_words": 64, "overlap": 16}), "fixed-140-30 (base)": variant(),
        "fixed-256-64": variant(index={"chunk_words": 256, "overlap": 64}), "fixed-512-128": variant(index={"chunk_words": 512, "overlap": 128})})
    print("E4 overlap", flush=True)
    retrieval_experiment("E4_overlap", "overlap at 140-word chunks", {
        "overlap-0": variant(index={"overlap": 0}), "overlap-30 (base)": variant(), "overlap-70": variant(index={"overlap": 70})})
    print("E5 chunking strategy", flush=True)
    retrieval_experiment("E5_chunk_strategy", "chunking strategy", {
        "fixed-140-30 (base)": variant(), "sentence-140": variant(index={"strategy": "sentence", "overlap": 0}),
        "section-400": variant(index={"strategy": "section", "chunk_words": 400, "overlap": 50})})
    print("E6 embedding model", flush=True)
    retrieval_experiment("E6_embedding", "embedding model (dense-only, no rerank)", {
        "bge-small": variant(method="vector", rerank=False), "lsa-tfidf-svd": variant(method="vector", rerank=False, index={"embedder": "lsa"})})
    print("E7 metadata filters", flush=True)
    retrieval_experiment("E7_filters", "issuer metadata filter from query rewriting", {
        "filters-on (base)": variant(), "filters-off": variant(use_filters=False)})
    print("E8 RRF k", flush=True)
    retrieval_experiment("E8_rrf_k", "RRF constant k (hybrid, no rerank)", {
        f"k={k}": variant(rerank=False, rrf_k=k) for k in (1, 10, 60, 200)})
    print("E9 multi-document decomposition", flush=True)
    rows_md = load("dev", {"multi_doc"})
    md = {lab: run_retrieval(cfg, rows_md) for lab, cfg in {"decompose-on (base)": variant(), "decompose-off": variant(decompose=False)}.items()}
    for lab, r in md.items():
        print(f"  E9_decomposition       {lab:28s} R@5={r['recall@5']:.3f} DocR@5={r['doc_recall@5']:.3f}", flush=True)
    save("E9_decomposition", {"variable": "per-issuer query decomposition (multi_doc questions only)", "split": "dev", "results": md})
    print("E10 abstention threshold (end-to-end)", flush=True)
    e2e_experiment("E10_abstain_threshold", "abstention threshold on best reranker logit", {
        f"t={t}": variant(abstain_threshold=t) for t in (-4.0, -2.0, 0.0, 2.0, 4.0)})
    print("E11 end-to-end: reranking and decomposition", flush=True)
    e2e_experiment("E11_e2e_components", "end-to-end effect of components", {
        "base": variant(), "no-rerank": variant(rerank=False), "no-decompose": variant(decompose=False),
        "no-clarify": variant(clarify=False), "bm25+rerank": variant(method="bm25")})
    summary = {"wall_minutes": (time.time() - t0) / 60}
    save("summary_dev", summary)
    return summary


def heldout(selected: dict | None = None) -> dict:
    """Run the baseline and the DEV-selected configuration ONCE on the held-out split."""
    sel = selected or json.loads((OUT / "selected_config.json").read_text())
    cfg = variant(**sel["overrides"])
    res = {}
    for label, c in {"baseline": variant(), "dev_selected": cfg}.items():
        r = run_retrieval(c, load("heldout"))
        e = run_e2e(c, load("heldout"))
        res[label] = {"retrieval": r, "e2e": e}
        print(f"  HELD-OUT {label:14s} R@5={r['recall@5']:.3f} MRR={r['mrr@10']:.3f} correct={e['summary']['answer_correctness']} "
              f"cite_acc={e['summary']['citation_accuracy']}", flush=True)
    return save("heldout_final", {"selected": sel, "results": res})


def ann_experiment() -> dict:
    """Exact vs HNSW: neighbour recall, retrieval quality, filtering behaviour, and a 100k scale test."""
    import hnswlib
    rows = load("dev")
    out: dict = {"corpus": {}, "scale": {}}
    exact = variant(method="vector", rerank=False)
    out["corpus"]["exact"] = run_retrieval(exact, rows)
    for mode in ("pre", "post"):
        for ef in (16, 64, 256):
            c = variant(method="vector", rerank=False, index={"ann": "hnsw", "hnsw_ef_search": ef, "filter_mode": mode})
            r = run_retrieval(c, rows)
            out["corpus"][f"hnsw-{mode}filter-ef{ef}"] = r
            print(f"  ANN corpus hnsw {mode}-filter ef={ef:3d} R@5={r['recall@5']:.3f} p50={r['latency_p50_s']:.3f}s", flush=True)
    # Scale test: 100k unit vectors = real chunk embeddings + Gaussian perturbations (labelled synthetic).
    ix = get_index(BASE.index)
    rng = np.random.default_rng(0)
    base = ix.emb
    reps = int(np.ceil(100_000 / len(base)))
    X = np.vstack([base + rng.normal(0, 0.05, base.shape).astype(np.float32) for _ in range(reps)])[:100_000]
    X /= np.linalg.norm(X, axis=1, keepdims=True)
    Q = X[rng.choice(len(X), 200, replace=False)] + rng.normal(0, 0.02, (200, X.shape[1])).astype(np.float32)
    Q /= np.linalg.norm(Q, axis=1, keepdims=True)
    t0 = time.time()
    gt = np.argsort(-(Q @ X.T), axis=1)[:, :10]
    exact_ms = (time.time() - t0) / len(Q) * 1000
    out["scale"]["exact_ms_per_query"] = exact_ms
    for m in (8, 16, 32):
        p = hnswlib.Index(space="cosine", dim=X.shape[1])
        t0 = time.time()
        p.init_index(max_elements=len(X), M=m, ef_construction=200, random_seed=7)
        p.add_items(X, num_threads=4)
        build = time.time() - t0
        for ef in (16, 64, 256):
            p.set_ef(ef)
            t0 = time.time()
            lab, _ = p.knn_query(Q, k=10, num_threads=1)
            ms = (time.time() - t0) / len(Q) * 1000
            rec = float(np.mean([len(set(lab[i]) & set(gt[i])) / 10 for i in range(len(Q))]))
            out["scale"][f"M={m},ef={ef}"] = {"recall@10_vs_exact": rec, "ms_per_query": ms, "build_s": build}
            print(f"  ANN 100k M={m:2d} ef={ef:3d} recall@10={rec:.3f} {ms:.3f} ms/q (exact {exact_ms:.2f} ms/q) build {build:.1f}s", flush=True)
    out["scale"]["note"] = "100,000 synthetic vectors = real chunk embeddings + Gaussian noise; 200 noisy queries; single-thread query timing."
    return save("E12_ann_hnsw", out)


def followup() -> dict:
    """E13 (added after E2): rank-fusion reranking; then select a configuration on DEV by the rule declared
    here, BEFORE looking at held-out:  maximise dev answer correctness; ties -> higher abstention accuracy ->
    higher Recall@5 -> lower p95 latency. Then run baseline + selected once on HELD-OUT, then ANN (E12)."""
    cands = {"base (replace-rerank, rrf k=60)": ({}, variant()),
             "fuse-rerank, rrf k=60": ({"rerank_mode": "fuse"}, variant(rerank_mode="fuse")),
             "fuse-rerank, rrf k=10": ({"rerank_mode": "fuse", "rrf_k": 10}, variant(rerank_mode="fuse", rrf_k=10)),
             "no-rerank, rrf k=10": ({"rerank": False, "rrf_k": 10}, variant(rerank=False, rrf_k=10))}
    rows = load("dev")
    res = {}
    for lab, (ov, cfg) in cands.items():
        r = run_retrieval(cfg, rows)
        e = run_e2e(cfg, rows)["summary"]
        res[lab] = {"overrides": ov, "retrieval": r, "e2e": e}
        print(f"  E13 {lab:32s} R@5={r['recall@5']:.3f} MRR={r['mrr@10']:.3f} correct={e['answer_correctness']:.3f} "
              f"cite={e['citation_accuracy']:.3f} abstain={e['abstention_accuracy']:.3f} p95={e['latency_p95_s']:.2f}", flush=True)
    key = lambda lab: (round(res[lab]["e2e"]["answer_correctness"], 4), round(res[lab]["e2e"]["abstention_accuracy"], 4),
                       round(res[lab]["retrieval"]["recall@5"], 4), -res[lab]["e2e"]["latency_p95_s"])  # noqa: E731
    best = max(res, key=key)
    sel = {"label": best, "overrides": res[best]["overrides"], "rule": "max dev correctness, then abstention accuracy, then Recall@5, then lower p95"}
    save("E13_rerank_fusion", {"variable": "reranking mode and RRF k (dev)", "split": "dev", "results": res, "selected": sel})
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "selected_config.json").write_text(json.dumps(sel, indent=2))
    print("  selected on DEV:", sel, flush=True)
    heldout(sel)
    ann_experiment()
    return sel


def generation_experiment() -> dict:
    """E14: extractive composer vs local LLM (Qwen2.5-0.5B) with per-sentence citation verification, on DEV
    answerable + unanswerable questions, using the DEV-selected retrieval configuration."""
    sel = json.loads((OUT / "selected_config.json").read_text())["overrides"]
    rows = load("dev", ANSWERABLE | {"unanswerable"})
    res = {}
    for gen in ("extractive", "local_hf"):
        out = run_e2e(variant(generator=gen, **sel), rows)
        ver = [x["verification"] for x in out["per_question"] if x.get("verification")]
        tot = {k: sum(v[k] for v in ver) for k in ("sentences", "uncited", "unsupported", "verified")} if ver else {}
        out["summary"]["llm_sentence_verification"] = tot
        res[gen] = out
        s = out["summary"]
        print(f"  E14 {gen:10s} correct={s['answer_correctness']:.3f} grounded={s['groundedness']} cite_acc={s['citation_accuracy']} "
              f"abstain={s['abstention_accuracy']:.3f} p95={s['latency_p95_s']:.1f}s tokens={s['tokens_per_query']:.0f} verification={tot}", flush=True)
    return save("E14_generation", {"variable": "answer generator (dev)", "split": "dev", "results": res})


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "all"
    if cmd == "ann":
        ann_experiment()
    elif cmd == "heldout":
        heldout()
    elif cmd == "followup":
        followup()
    elif cmd == "generation":
        generation_experiment()
    else:
        run_all()
