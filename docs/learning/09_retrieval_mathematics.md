# Learning module 09 — The mathematics of retrieval (and what it means in practice)

Companion to `docs/RAG_EXPERIMENT_REPORT.md` (measured results) and module 02 (system design). Every concept
below is implemented in this repository; the code reference is given so you can inspect it.

---
## 1. Embeddings
**What:** an encoder `f: text → ℝᵈ` maps text to a dense vector so that texts with similar meaning lie close
together. We use `BAAI/bge-small-en-v1.5`, d = 384, a BERT-style *bi-encoder*: query and passage are encoded
**independently** (`finintel/rag/index.py::BGEEmbedder`).

**How it is learned (intuition):** contrastive training — for a query q, a relevant passage p⁺ and negatives
p⁻ᵢ, minimise the InfoNCE loss
`L = −log( exp(sim(q,p⁺)/τ) / (exp(sim(q,p⁺)/τ) + Σᵢ exp(sim(q,p⁻ᵢ)/τ)) )`, pulling q towards p⁺ and away from
negatives (τ = temperature).

**Practical implications**
- Paraphrase-tolerant ("ability to service debt" ≈ "debt service obligations"), but weak on exact tokens:
  tickers, "T+1", "$11.94bn", dates. In our benchmark dense-only retrieval was the weakest single method.
- Query instruction prefix: bge expects queries prefixed with "Represent this sentence for searching relevant
  passages:" — asymmetric encoding of short queries vs long passages.
- Every embedding is tied to a model version; changing the model invalidates every stored vector. Our cache key
  is `(model name, corpus+chunking hash)`.
- Offline alternative implemented: LSA = TF-IDF + truncated SVD (`LSAEmbedder`), a 1990s "embedding" that is
  really compressed lexical overlap — useful as a baseline.

## 2. Cosine similarity
`cos(q, d) = (q · d) / (‖q‖ ‖d‖) ∈ [−1, 1]`. With L2-normalised vectors (‖x‖ = 1), cosine = dot product, so
exact search over N chunks is one matrix–vector product `E·q` — O(N·d). For our 1.4k–3k chunks that is < 1 ms.
- Cosine ignores vector length, so a long chunk is not favoured merely for being long.
- Squared Euclidean distance on unit vectors is a monotone transform of cosine: `‖q−d‖² = 2 − 2cos(q,d)` —
  identical rankings.
- Scores are **not probabilities** and not comparable across models; a cosine of 0.6 can be relevant for one
  model and noise for another. That is why we abstain on the *reranker* logit, not on cosine.

## 3. BM25 (Okapi BM25)
`BM25(d, q) = Σ_{t∈q} IDF(t) · f(t,d)·(k₁+1) / ( f(t,d) + k₁·(1 − b + b·|d|/avgdl) )`
`IDF(t) = ln( (N − n(t) + 0.5)/(n(t) + 0.5) + 1 )`
- `f(t,d)` term frequency; `|d|` document length; `avgdl` average length; N documents; n(t) documents with t.
- **k₁** (1.2–2.0; we use 1.5) controls **term-frequency saturation**: the 10th occurrence adds far less than the 1st.
- **b** (0.75) controls **length normalisation**: b = 1 fully penalises long documents, b = 0 ignores length.
- Strengths: exact identifiers, numbers, rare terms (high IDF) — "SOFR", "Lexmark", "8:30". Weakness: vocabulary
  mismatch (no synonyms). Code: `rank_bm25.BM25Okapi` in `HybridIndex`.
- Chunk size interacts with BM25: very long chunks dilute term frequency via length normalisation; very short
  chunks may lack the query terms altogether.

## 4. Approximate nearest neighbour (ANN) search
Exact k-NN costs O(N·d) per query. At 10⁷ vectors × 384 dims that is ~4×10⁹ multiply-adds per query, too slow
for interactive search, so ANN trades a little recall for large speed-ups. Families: tree partitioning, hashing
(LSH), clustering/inverted files (IVF), product quantisation (PQ, compresses vectors), and **graph** methods (HNSW).
**ANN recall@k** = |ANN top-k ∩ exact top-k| / k — measured against exhaustive search, which is why exhaustive
k-NN remains essential as ground truth even when production uses ANN.

## 5. HNSW (Hierarchical Navigable Small World)
- Each vector is a node; it is inserted at a random top layer `ℓ = ⌊−ln(U)·mL⌋` (U uniform, mL = 1/ln M), so
  upper layers are exponentially sparser — like an express-lane skip list.
- In each layer a node links to up to **M** neighbours (2M at layer 0), chosen by a heuristic that favours
  diverse directions.
- **Search:** greedy descent from the top entry point to the closest node on each layer, then at layer 0 a
  best-first search keeping a candidate list of size **efSearch**; return the top k. Complexity ≈ O(log N).
- **efConstruction** = candidate-list size while building (graph quality vs build time).
- Trade-offs: larger M / ef → higher recall, more memory and latency. The whole graph must be in RAM.
- **Filtering:** pre-filter (only permitted nodes are accepted during traversal; maximises recall, can explore
  more of the graph) vs post-filter (search the unfiltered graph, then drop non-permitted results; cheap, but can
  return fewer than k results under selective filters — false negatives). Both are implemented
  (`IndexConfig.filter_mode`) and measured in experiment E12.

## 6. Reciprocal Rank Fusion (RRF)
`RRF(d) = Σ_{r ∈ rankers} 1 / (k + rank_r(d))`, k = 60 by default.
- Uses only **ranks**, so BM25 scores (unbounded) and cosines (−1..1) need no normalisation.
- k damps the dominance of top ranks: with k = 1, rank 1 contributes 0.5 and rank 2 0.33 (top-heavy); with
  k = 60, 0.0164 vs 0.0161 (agreement across rankers matters more than any single first place).
- A document ranked moderately by both rankers beats one ranked first by only one — the source of hybrid's
  robustness. Measured in E1 (hybrid vs single retrievers) and E8 (k sweep).

## 7. Cross-encoder reranking
A cross-encoder reads the pair `[CLS] query [SEP] passage` jointly through a transformer and outputs a relevance
logit `s(q, p)`. It sees token-level interactions that a bi-encoder (two independent vectors) cannot.
- Cost: one transformer forward pass **per candidate**, so it is only feasible on a shortlist (we rerank the top
  20). Bi-encoders precompute passage vectors; cross-encoders cannot.
- The ms-marco MiniLM logit is roughly calibrated around 0 = "relevant vs not", which we use for **abstention**.
- Risk (observed in this project): it is trained on web search (MS MARCO), not financial tables, and may down-rank
  terse table rows lacking the query's wording — see the E2 result in the experiment report.

## 8. Chunk size and overlap
- **Small chunks** (e.g. 64 words): precise evidence, higher precision@k, sharper embeddings; but facts split
  across boundaries, less context for the reader, more vectors to store.
- **Large chunks** (512 words): context preserved and fewer boundary splits, but embeddings "average" several
  topics (diluted), BM25 length normalisation penalises them, and citations become coarse (a cited chunk proves
  less).
- **Overlap** `o`: the probability that a fact of length L words is split by a boundary is ≈ `max(0, L − o)/(S − o)`
  for chunk size S and stride S − o; overlap ≥ L guarantees every fact of length ≤ L sits wholly inside at least
  one chunk, at the cost of `S/(S − o)` × more chunks.
- **Structure-aware chunking** (sentence packing, sections, table linearisation) usually matters more than the
  exact number. This project's biggest single fix was table linearisation in the parser, not a chunk size.
- Measured in E3 (size), E4 (overlap), E5 (strategy) with span-level labels that are chunking-invariant.

## 9. Retrieval evaluation vs generation evaluation
| | Retrieval metrics | Generation / end-to-end metrics |
|---|---|---|
| Question answered | Did the right evidence reach the top-k? | Is the final answer correct, grounded and properly cited? |
| Metrics | Recall@K, Precision@K, MRR, nDCG@K, document recall | correctness, groundedness, citation accuracy/completeness, abstention, latency, cost |
| Labels | evidence spans per question | expected facts, forbidden strings, expected behaviour |
| Cost | cheap, deterministic, fast to iterate | slower; LLM judges need validation |
| Failure it catches | evidence never retrieved (generation cannot fix it) | evidence retrieved but misused, ignored or hallucinated over |
Formulas: `Recall@K = |relevant ∩ topK| / |relevant|`; `Precision@K = |relevant ∩ topK| / K`;
`MRR = mean(1/rank₁)`; `DCG@K = Σᵢ relᵢ / log₂(i+1)`, `nDCG = DCG/IDCG`.
Practical rule: **diagnose retrieval first.** If Recall@K is low, no prompt or model will fix the answer; if
recall is high but correctness is low, the problem is in reading/generation (in our case, sentence selection).
Our numerical questions showed exactly this split — see the experiment report.

## 10. Mapping to Azure AI Search (explanation only — Azure is out of scope for this repo)
Verified against Microsoft Learn on 2026-12-01 (the service is presented there as "Foundry IQ (Azure AI Search)").

| Concept in this repo | Azure AI Search equivalent |
|---|---|
| BM25 (`rank_bm25`, k₁=1.5, b=0.75) | `BM25Similarity` — the scoring algorithm for services created after July 2020; k₁ and b configurable per index |
| Exact vector search | `exhaustiveKnn` algorithm, or `"exhaustive": true` on an HNSW field (docs recommend it to build ANN ground truth) |
| HNSW (hnswlib M / efConstruction / efSearch) | `hnsw` algorithm with `m`, `efConstruction`, `efSearch`, `metric` (docs example: 4 / 400 / 500 / cosine) |
| Hybrid RRF, k = 60 | Hybrid query (text + vector in parallel) merged with RRF `1/(rank + k)`; docs: works best with small k "such as 60" |
| Cross-encoder rerank | Semantic ranker: secondary ranking over BM25- or RRF-ranked results using "multilingual, deep learning models adapted from Microsoft Bing"; also captions/answers |
| Pre- vs post-filter (`IndexConfig.filter_mode`) | `vectorFilterMode`: `preFilter` (maximises recall), `postFilter` (can create false negatives for selective filters), `strictPostFilter` (preview) |
| Document-level permissions (`allowed_roles` pre-filter) | Security-filter pattern: a filterable field of principal IDs + `search.in` OData filter (the docs note it "simulates" document-level authorisation) |
| Date / version / issuer metadata filters | OData `$filter` on filterable fields |
| Fixed / sentence chunking | Text Split skill (`textSplitMode` pages/sentences, `maximumPageLength` default 5000 characters, `pageOverlapLength`) in integrated vectorisation |
| Query rewriting | Semantic ranker query rewrite (generates query variants) |
| Contextual chunk header | Index title/metadata fields and the semantic configuration's prioritised fields |

## 11. Ten interview questions
1. *Why does hybrid beat either retriever alone?* Errors are partly independent: BM25 fails on paraphrase, dense
   fails on exact tokens; RRF rewards agreement. Measured: hybrid R@5 0.895 vs 0.826 BM25 and 0.802 dense on dev.
2. *Why RRF and not a weighted sum?* Score scales differ and drift by query; ranks are scale-free.
3. *What do M and efSearch do in HNSW?* M = graph degree (memory, recall); efSearch = search beam (latency, recall).
4. *How do you measure ANN quality?* Recall@k against exhaustive k-NN on the same queries.
5. *Pre- or post-filtering for permissions?* Pre-filter: post-filtering can silently return too few results for
   highly selective entitlements, and the filter must never be optional.
6. *Cross-encoder vs bi-encoder?* Joint vs independent encoding: accuracy vs precomputation/speed.
7. *Can reranking hurt?* Yes — domain shift (web-trained reranker, tabular finance text); measure per category.
8. *How do you choose chunk size?* By measured span recall and answer correctness per question type, not by rule
   of thumb; respect structure (tables, sections).
9. *Retrieval recall is 0.95 but correctness is 0.6 — where is the bug?* In reading/generation (sentence selection,
   prompt, citation logic), not retrieval.
10. *How do you keep labels valid when chunking changes?* Label evidence spans, not chunk IDs.

## 12. Do-it-yourself experiment
`python -c "from finintel.genai_eval.experiments import *; retrieval_experiment('my_b', 'BM25 b', {'b=0.75': variant()})"`
then change `BM25Okapi(self.tokens)` in `index.py` to `BM25Okapi(self.tokens, b=0.3)` and rerun: does reducing length
normalisation help the long 10-K chunks or hurt the short table chunks?
