"""Retrieval index: BM25, dense vectors (exact or HNSW), hybrid RRF and cross-encoder reranking.

Retrievers (compared in finintel/genai_eval/experiments.py):
  keyword : boolean term-overlap count (classic enterprise search)
  bm25    : Okapi BM25 (k1=1.5, b=0.75) via rank_bm25
  vector  : cosine similarity of L2-normalised embeddings
             - "bge" : BAAI/bge-small-en-v1.5 (384-d, MIT)      - "lsa" : TF-IDF + truncated SVD (offline)
             search : "exact" (brute-force dot product)  or  "hnsw" (hnswlib graph index)
             filter : "pre"  -> HNSW traversal only accepts permitted chunks (filter callback)
                      "post" -> oversample k, then drop non-permitted chunks (may return too few)
  hybrid  : Reciprocal Rank Fusion RRF(d) = sum_r 1 / (k_rrf + rank_r(d)) over BM25 and vector rankings
  +rerank : cross-encoder/ms-marco-MiniLM-L-6-v2 rescoring of the fused top candidates
Permission / date / version / issuer filters build a candidate mask BEFORE scoring.
"""
from __future__ import annotations

import hashlib
import re
import time
from dataclasses import dataclass, field
from functools import lru_cache

import numpy as np

from finintel.rag.documents import ROOT, Chunk, chunk_documents, load_corpus
from finintel.llm.revisions import RERANKER, REV

TOKEN = re.compile(r"[a-z0-9]+(?:[.'][a-z0-9]+)*")
STOP = set("the a an of to and or in on for is are was were be by with as at from that this it its which what how has have "
           "our we any do does did which who whom been their there than then into over under about".split())


def tokenize(text: str) -> list[str]:
    return [t for t in TOKEN.findall(text.lower()) if t not in STOP]


class LSAEmbedder:
    name = "lsa-tfidf-svd256"

    def __init__(self, texts: list[str], dim: int = 256):
        from sklearn.decomposition import TruncatedSVD
        from sklearn.feature_extraction.text import TfidfVectorizer
        self.vec = TfidfVectorizer(tokenizer=tokenize, lowercase=False, ngram_range=(1, 2), sublinear_tf=True, token_pattern=None)
        m = self.vec.fit_transform(texts)
        self.svd = TruncatedSVD(n_components=min(dim, m.shape[1] - 1), random_state=0).fit(m)

    def encode(self, texts: list[str], query: bool = False) -> np.ndarray:
        e = self.svd.transform(self.vec.transform(texts))
        return e / np.maximum(np.linalg.norm(e, axis=1, keepdims=True), 1e-9)


class BGEEmbedder:
    name = "BAAI/bge-small-en-v1.5"
    QUERY_PREFIX = "Represent this sentence for searching relevant passages: "  # per model card

    def __init__(self):
        from sentence_transformers import SentenceTransformer
        self.model = SentenceTransformer(self.name, device="cpu", revision=REV.get(self.name))

    def encode(self, texts: list[str], query: bool = False) -> np.ndarray:
        if query:
            texts = [self.QUERY_PREFIX + t for t in texts]
        return np.asarray(self.model.encode(texts, batch_size=32, normalize_embeddings=True, show_progress_bar=False))


@lru_cache(maxsize=1)
def get_cross_encoder():
    try:
        from sentence_transformers import CrossEncoder
        return CrossEncoder(RERANKER, device="cpu", revision=REV[RERANKER])
    except Exception:  # pragma: no cover
        return None


@dataclass
class IndexConfig:
    embedder: str = "bge"
    strategy: str = "fixed"       # fixed | sentence | section
    chunk_words: int = 140
    overlap: int = 30
    ann: str = "exact"            # exact | hnsw
    hnsw_m: int = 16
    hnsw_ef_construction: int = 200
    hnsw_ef_search: int = 64
    filter_mode: str = "pre"      # pre | post (only matters for hnsw)

    @property
    def key(self) -> str:
        return f"{self.embedder}|{self.strategy}-{self.chunk_words}-{self.overlap}"


@dataclass
class Hit:
    chunk: Chunk
    score: float
    ranks: dict = field(default_factory=dict)


class HybridIndex:
    def __init__(self, cfg: IndexConfig | str = "bge"):
        from rank_bm25 import BM25Okapi
        self.cfg = IndexConfig(embedder=cfg) if isinstance(cfg, str) else cfg
        self.docs = load_corpus()
        self.chunks = chunk_documents(self.docs, self.cfg.chunk_words, self.cfg.overlap, self.cfg.strategy)
        texts = [c.text for c in self.chunks]
        self.tokens = [tokenize(t) for t in texts]
        self.token_sets = [set(t) for t in self.tokens]
        self.bm25 = BM25Okapi(self.tokens)
        try:
            self.embedder = BGEEmbedder() if self.cfg.embedder == "bge" else LSAEmbedder(texts)
        except Exception:
            self.embedder = LSAEmbedder(texts)
        corpus_hash = hashlib.sha256("".join(texts).encode()).hexdigest()[:16]
        # Embedding cache keyed by (model, corpus+chunking hash): a stale cache can never be reused.
        cache = ROOT / "artifacts" / "index" / f"{self.embedder.name.replace('/', '_')}_{corpus_hash}.npy"
        t0 = time.time()
        if cache.exists() and self.embedder.name != LSAEmbedder.name:
            self.emb = np.load(cache)
        else:
            self.emb = self.embedder.encode(texts).astype(np.float32)
            if self.embedder.name != LSAEmbedder.name:
                cache.parent.mkdir(parents=True, exist_ok=True)
                np.save(cache, self.emb)
        self.embed_seconds = time.time() - t0
        self.hnsw = None
        if self.cfg.ann == "hnsw":
            self.build_hnsw()
        self.version = {"embedding_model": self.embedder.name, "corpus_sha256_16": corpus_hash, "n_docs": len(self.docs),
                        "n_chunks": len(self.chunks), "chunking": f"{self.cfg.strategy}-{self.cfg.chunk_words}-{self.cfg.overlap}",
                        "vector_search": self.cfg.ann}

    # ---------------------------------------------------------------- HNSW
    def build_hnsw(self, m: int | None = None, ef_construction: int | None = None):
        import hnswlib
        t0 = time.time()
        p = hnswlib.Index(space="cosine", dim=self.emb.shape[1])
        p.init_index(max_elements=len(self.emb), M=m or self.cfg.hnsw_m, ef_construction=ef_construction or self.cfg.hnsw_ef_construction,
                     random_seed=7)
        p.add_items(self.emb, np.arange(len(self.emb)), num_threads=1)
        p.set_ef(self.cfg.hnsw_ef_search)
        self.hnsw = p
        self.hnsw_build_seconds = time.time() - t0
        return p

    # ---------------------------------------------------------------- filtering
    def candidate_mask(self, allowed: callable, as_of: str | None = None, include_history: bool = False,
                       tickers: list[str] | None = None, doc_types: list[str] | None = None) -> np.ndarray:
        latest: dict[str, int] = {}
        for d in self.docs:
            if as_of and d.effective_date > as_of:
                continue
            latest[d.doc_id] = max(latest.get(d.doc_id, 0), d.version)
        mask = np.zeros(len(self.chunks), dtype=bool)
        for i, c in enumerate(self.chunks):
            d = c.doc
            if not allowed(d.allowed_roles):
                continue  # permission pre-filter: never scored
            if as_of and d.effective_date > as_of:
                continue  # not yet published at the as-of date
            if not include_history and d.version != latest.get(d.doc_id):
                continue  # superseded version
            if doc_types and d.doc_type not in doc_types:
                continue
            if tickers and d.ticker is not None and d.ticker not in tickers:
                continue  # issuer filter; untagged multi-issuer docs (memos, sector notes) stay eligible
            mask[i] = True
        return mask

    # ---------------------------------------------------------------- retrievers
    def _rank(self, scores: np.ndarray, mask: np.ndarray, n: int) -> list[int]:
        s = np.where(mask, scores, -np.inf)
        idx = np.argsort(-s)[:n]
        return [int(i) for i in idx if np.isfinite(s[i])]

    def keyword_scores(self, q: str) -> np.ndarray:
        qt = set(tokenize(q))
        return np.array([len(qt & ts) for ts in self.token_sets], dtype=float)

    def bm25_scores(self, q: str) -> np.ndarray:
        return np.asarray(self.bm25.get_scores(tokenize(q)))

    def query_vector(self, q: str) -> np.ndarray:
        return self.embedder.encode([q], query=True)[0].astype(np.float32)

    def dense_rank(self, q: str, mask: np.ndarray, n: int) -> tuple[list[int], dict]:
        qv = self.query_vector(q)
        if self.hnsw is None:
            return self._rank(self.emb @ qv, mask, n), {"visited": int(mask.sum())}
        allowed = int(mask.sum())
        if self.cfg.filter_mode == "pre":
            k = min(n, allowed)
            if k == 0:
                return [], {}
            labels, _ = self.hnsw.knn_query(qv, k=k, filter=lambda i: bool(mask[i]))
            return [int(x) for x in labels[0]], {}
        # post-filter: oversample from the unfiltered graph, then drop non-permitted chunks
        k = min(len(self.emb), n * 4)
        labels, _ = self.hnsw.knn_query(qv, k=k)
        kept = [int(x) for x in labels[0] if mask[int(x)]][:n]
        return kept, {"post_filter_shortfall": max(0, min(n, allowed) - len(kept))}

    def search(self, q: str, mask: np.ndarray, method: str = "hybrid", k: int = 8, fetch: int = 40,
               rerank: bool = True, rrf_k: int = 60, rerank_depth: int = 20, rerank_mode: str = "replace") -> list[Hit]:
        if method in ("keyword", "bm25"):
            scores = self.keyword_scores(q) if method == "keyword" else self.bm25_scores(q)
            order = self._rank(scores, mask, fetch)
            hits = [Hit(self.chunks[i], float(scores[i]), {method: r + 1}) for r, i in enumerate(order)]
        elif method == "vector":
            order, _ = self.dense_rank(q, mask, fetch)
            hits = [Hit(self.chunks[i], 1.0 / (r + 1), {"vector": r + 1}) for r, i in enumerate(order)]
        else:  # hybrid = RRF(bm25, vector)
            rb = self._rank(self.bm25_scores(q), mask, fetch)
            rv, _ = self.dense_rank(q, mask, fetch)
            fused: dict[int, dict] = {}
            for name, ranking in (("bm25", rb), ("vector", rv)):
                for r, i in enumerate(ranking):
                    e = fused.setdefault(i, {"rrf": 0.0, "ranks": {}})
                    e["rrf"] += 1.0 / (rrf_k + r + 1)
                    e["ranks"][name] = r + 1
            order = sorted(fused, key=lambda i: -fused[i]["rrf"])[:fetch]
            hits = [Hit(self.chunks[i], fused[i]["rrf"], fused[i]["ranks"]) for i in order]
        if rerank and hits:
            hits = self.rerank(q, hits[:max(k, rerank_depth)], mode=rerank_mode, rrf_k=rrf_k)
        return hits[:k]

    def rerank(self, q: str, hits: list[Hit], mode: str = "replace", rrf_k: int = 60) -> list[Hit]:
        """mode="replace": order by cross-encoder logit (standard).
        mode="fuse": order by RRF(first-stage rank, cross-encoder rank). Added after experiment E2 showed the
        web-trained cross-encoder demoting terse financial table rows. In both modes h.score holds the
        cross-encoder logit, which the pipeline uses for abstention."""
        ce = get_cross_encoder()
        if ce is None:
            return hits
        scores = ce.predict([(q, h.chunk.text) for h in hits], show_progress_bar=False)
        for r, (h, s) in enumerate(zip(hits, scores)):
            h.ranks["pre_rerank_score"] = h.score
            h.ranks["first_stage_rank"] = r + 1
            h.score = float(s)  # logit; > 0 means "relevant" for ms-marco cross-encoders
        by_ce = sorted(hits, key=lambda h: -h.score)
        if mode == "replace":
            return by_ce
        for r, h in enumerate(by_ce):
            h.ranks["fused"] = 1 / (rrf_k + h.ranks["first_stage_rank"]) + 1 / (rrf_k + r + 1)
        return sorted(hits, key=lambda h: -h.ranks["fused"])


_INDEX: dict[str, HybridIndex] = {}


def get_index(cfg: IndexConfig | str = "bge") -> HybridIndex:
    cfg = IndexConfig(embedder=cfg) if isinstance(cfg, str) else cfg
    key = f"{cfg.key}|{cfg.ann}|{cfg.hnsw_m}|{cfg.hnsw_ef_construction}|{cfg.hnsw_ef_search}|{cfg.filter_mode}"
    if key not in _INDEX:
        _INDEX[key] = HybridIndex(cfg)
    return _INDEX[key]
