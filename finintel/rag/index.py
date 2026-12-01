"""Retrieval index: embeddings, keyword, BM25, vector, hybrid RRF and reranking (Module A).

Retrieval methods (all compared empirically in finintel/genai_eval/retrieval_eval.py):
  keyword : boolean term-match count over normalised tokens (classic enterprise search)
  bm25    : Okapi BM25 (k1=1.5, b=0.75) via rank_bm25
  vector  : cosine similarity of dense embeddings
             - "bge"  : BAAI/bge-small-en-v1.5 (384-d, local, MIT licence)
             - "lsa"  : TF-IDF + truncated SVD (256-d), fully offline fallback
  hybrid  : Reciprocal Rank Fusion  RRF(d) = sum_r 1 / (k + rank_r(d)),  k = 60
  +rerank : cross-encoder/ms-marco-MiniLM-L-6-v2 rescoring of the fused top-N
Filters (ACL, as-of date, version, issuer, doc type) are applied BEFORE scoring.
"""
from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from finintel.rag.documents import ROOT, Chunk, chunk_documents, load_corpus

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
        self.vec = TfidfVectorizer(tokenizer=tokenize, lowercase=False, ngram_range=(1, 2), min_df=1, sublinear_tf=True,
                                   token_pattern=None)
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
        self.model = SentenceTransformer(self.name, device="cpu")

    def encode(self, texts: list[str], query: bool = False) -> np.ndarray:
        if query:
            texts = [self.QUERY_PREFIX + t for t in texts]
        return np.asarray(self.model.encode(texts, batch_size=32, normalize_embeddings=True, show_progress_bar=False))


@lru_cache(maxsize=1)
def get_cross_encoder():
    try:
        from sentence_transformers import CrossEncoder
        return CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2", device="cpu")
    except Exception:  # pragma: no cover
        return None


@dataclass
class Hit:
    chunk: Chunk
    score: float
    ranks: dict


class HybridIndex:
    def __init__(self, embedder: str = "bge"):
        from rank_bm25 import BM25Okapi
        self.docs = load_corpus()
        self.chunks = chunk_documents(self.docs)
        texts = [c.text for c in self.chunks]
        self.tokens = [tokenize(t) for t in texts]
        self.token_sets = [set(t) for t in self.tokens]
        self.bm25 = BM25Okapi(self.tokens)
        try:
            self.embedder = BGEEmbedder() if embedder == "bge" else LSAEmbedder(texts)
        except Exception:
            self.embedder = LSAEmbedder(texts)
        corpus_hash = hashlib.sha256("".join(texts).encode()).hexdigest()[:16]
        # Embedding cache keyed by (model, corpus hash): a stale cache can never be reused.
        cache = ROOT / "artifacts" / "index" / f"{self.embedder.name.replace('/', '_')}_{corpus_hash}.npy"
        if cache.exists() and self.embedder.name != LSAEmbedder.name:
            self.emb = np.load(cache)
        else:
            self.emb = self.embedder.encode(texts)
            if self.embedder.name != LSAEmbedder.name:
                cache.parent.mkdir(parents=True, exist_ok=True)
                np.save(cache, self.emb)
        # Embedding versioning: a changed model OR changed corpus yields a new index version.
        self.version = {"embedding_model": self.embedder.name, "corpus_sha256_16": corpus_hash,
                        "n_docs": len(self.docs), "n_chunks": len(self.chunks), "chunk_words": 140, "chunk_overlap": 30}

    # ---------- candidate filtering (security + time + metadata) ----------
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
                continue  # ACL pre-filter: never scored
            if as_of and d.effective_date > as_of:
                continue  # document did not exist yet at the as-of date
            if not include_history and d.version != latest.get(d.doc_id):
                continue  # superseded version
            if doc_types and d.doc_type not in doc_types:
                continue
            if tickers and d.ticker not in tickers:
                # docs without a ticker (memos, procedures) stay eligible if they mention the issuer
                if d.ticker is not None:
                    continue
            mask[i] = True
        return mask

    # ---------- individual retrievers ----------
    def _rank(self, scores: np.ndarray, mask: np.ndarray, n: int) -> list[int]:
        s = np.where(mask, scores, -np.inf)
        idx = np.argsort(-s)[:n]
        return [int(i) for i in idx if np.isfinite(s[i]) and s[i] > -np.inf]

    def keyword_scores(self, q: str) -> np.ndarray:
        qt = set(tokenize(q))
        return np.array([len(qt & ts) for ts in self.token_sets], dtype=float)

    def bm25_scores(self, q: str) -> np.ndarray:
        return np.asarray(self.bm25.get_scores(tokenize(q)))

    def vector_scores(self, q: str) -> np.ndarray:
        return self.emb @ self.embedder.encode([q], query=True)[0]

    def search(self, q: str, mask: np.ndarray, method: str = "hybrid", k: int = 8, fetch: int = 40,
               rerank: bool = True) -> list[Hit]:
        if method in ("keyword", "bm25", "vector"):
            scores = {"keyword": self.keyword_scores, "bm25": self.bm25_scores, "vector": self.vector_scores}[method](q)
            order = self._rank(scores, mask, fetch)
            hits = [Hit(self.chunks[i], float(scores[i]), {method: r + 1}) for r, i in enumerate(order)]
        else:  # hybrid = RRF(bm25, vector)
            rb = self._rank(self.bm25_scores(q), mask, fetch)
            rv = self._rank(self.vector_scores(q), mask, fetch)
            fused: dict[int, dict] = {}
            for name, ranking in (("bm25", rb), ("vector", rv)):
                for r, i in enumerate(ranking):
                    e = fused.setdefault(i, {"rrf": 0.0, "ranks": {}})
                    e["rrf"] += 1.0 / (60 + r + 1)
                    e["ranks"][name] = r + 1
            order = sorted(fused, key=lambda i: -fused[i]["rrf"])[:fetch]
            hits = [Hit(self.chunks[i], fused[i]["rrf"], fused[i]["ranks"]) for i in order]
        if rerank and hits:
            hits = self.rerank(q, hits[:max(k * 3, 20)])
        return hits[:k]

    def rerank(self, q: str, hits: list[Hit]) -> list[Hit]:
        ce = get_cross_encoder()
        if ce is None:
            return hits
        scores = ce.predict([(q, h.chunk.text) for h in hits], show_progress_bar=False)
        for h, s in zip(hits, scores):
            h.ranks["pre_rerank_score"] = h.score
            h.score = float(s)  # logit; > 0 means "relevant" for ms-marco cross-encoders
        return sorted(hits, key=lambda h: -h.score)


_INDEX: dict[str, HybridIndex] = {}


def get_index(embedder: str = "bge") -> HybridIndex:
    if embedder not in _INDEX:
        _INDEX[embedder] = HybridIndex(embedder)
    return _INDEX[embedder]
