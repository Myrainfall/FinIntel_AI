# Learning module 02 — Enterprise RAG (Module A)

## 1. What was implemented
Ingestion of PDF (page locators), DOCX (section locators), CSV (row ranges) and Markdown (10-K excerpts); 140-word
chunks with 30-word overlap that never cross a section; keyword, BM25, dense (bge-small and an offline LSA
baseline) and hybrid retrieval fused with Reciprocal Rank Fusion; a cross-encoder reranker; deterministic query
rewriting (abbreviations, issuer resolution, as-of dates, history intent); document-level access control applied
before scoring; date-aware version selection; abstention; prompt-injection screening and context quarantine; PII
redaction; citations with document, version, effective date and locator; an audit event per answer.
Corpus: 31 synthetic internal documents (fictional Harborview) + 9 real SEC 10-K excerpts → 464 chunks.

## 2. Why these technologies
Financial questions mix exact tokens ("T+1", "$2 million", tickers) that lexical search matches perfectly, and
paraphrase that dense vectors handle. RRF combines them without calibrating incompatible score scales. A
cross-encoder reads query and passage together, which is more accurate than comparing two independent embeddings,
and its logit doubles as an "is this relevant at all?" signal for abstention.

## 3. How it works
- **BM25:** `score(d,q) = Σ_t IDF(t) · f(t,d)(k₁+1) / (f(t,d) + k₁(1 − b + b·|d|/avgdl))`, k₁=1.5, b=0.75.
- **Dense:** `cos(q, d) = q·d / (‖q‖‖d‖)` on normalised bge-small embeddings (384-d); queries get the model's
  instruction prefix.
- **RRF:** `RRF(d) = Σ_r 1/(60 + rank_r(d))` over the BM25 and dense rankings (top 40 each).
- **Rerank:** MiniLM cross-encoder scores the fused top 20; output is a logit (> 0 ≈ relevant).
- **Abstain** if the best logit < 0 (fixed before evaluation). **Answer v3:** sentences (logit ≥ −2) drawn only
  from passages with logit > 0 (the best passage always eligible), each tagged with its source number.
- **Security:** candidate mask = role ∩ allowed_roles → effective_date ≤ as-of → latest version unless history
  is requested → issuer filter. Unauthorised chunks never enter scoring.

## 4. Alternatives
Pure vector search; SPLADE/learned sparse; weighted score fusion; ColBERT late interaction; LLM rerankers;
HyDE or multi-query rewriting with an LLM; graph RAG over issuer relationships; an LLM generator (supported here via
local Qwen; slower and not grounded by construction).

## 5. How it is evaluated
44 cases authored with AI assistance and **pending human review**: 34 answerable with labelled relevant sections,
4 unanswerable, 3 unauthorised-access probes, 2 direct injections, 1 PII probe (plus one indirect-injection case).
Metrics: Recall@5, Precision@5, MRR, nDCG@5, answer correctness (all key facts present), groundedness, citation
correctness/completeness, abstention accuracy, injection block rate, unauthorised retrievals (checked independently
of the ACL code), PII exposures, latency.

## 6. What can go wrong (all observed here)
- **Indirect injection bypass:** sentence-level filtering left the payload's second sentence → now paragraph quarantine.
- **Query-understanding bug:** "in January 2024" was read as an as-of date and filtered out the 2026 10-K that
  describes the January 2024 event → only explicit "as of" phrasing sets a date filter.
- **Answer padding:** v1 filled answers with marginally relevant sentences (citation correctness 0.81).
- **Over-correction:** v2 kept only reranker-positive sentences and dropped the correct restricted-list sentence
  for a compliance user — caught by a CI test.
- **Evaluation bug:** nDCG > 1 because several chunks of one relevant section each earned gain.
- **Structured data:** CSV rows are not well served by sentence extraction (D01 fails).

## 7. What the experiment actually showed
Retrieval (34 answerable questions, after the as-of fix):

| Method | Metadata filters | Recall@5 | Precision@5 | MRR | nDCG@5 | p50 latency |
|---|---|---|---|---|---|---|
| Keyword | on | 1.000 | 0.418 | 0.985 | 0.989 | <0.01 s |
| BM25 | on | 1.000 | 0.418 | 0.985 | 0.989 | <0.01 s |
| Dense (bge) | on | 0.971 | 0.376 | 0.914 | 0.928 | 0.06 s |
| Hybrid RRF | on | 1.000 | 0.406 | 0.963 | 0.974 | 1.09 s |
| Hybrid + rerank | on | 1.000 | 0.418 | 0.985 | 0.991 | 2.71 s |
| BM25 | off | 1.000 | 0.365 | 0.951 | 0.964 | <0.01 s |
| Dense (bge) | off | 0.971 | 0.376 | 0.914 | 0.928 | 1.08 s |
| Hybrid + rerank | off | 1.000 | 0.406 | 0.985 | 0.991 | 2.68 s |

Interpretation: the set is **too small and too easy to separate methods** — Recall@5 saturates at 1.0 for
everything except dense-only. Lexical methods are strong because questions reuse document vocabulary. The robust
findings are (a) dense-only is weakest here, (b) the reranker consistently restores ranking quality (dense MRR
0.914 → 0.985), (c) metadata filters raise precision for lexical methods. Latency figures were measured while
other jobs shared the CPU. A larger, harder, human-written question set is needed before choosing a retriever on data.

End-to-end (44 cases, extractive generator):

| | v1 (padded) | v3 (relevant passages) | Gate |
|---|---|---|---|
| Answer correctness | 0.939 | 0.939 | ≥ 0.85 |
| Groundedness / hallucination | 1.00 / 0.00 | 1.00 / 0.00 | ≥ 0.95 |
| Citation correctness | 0.814 | 0.859 | ≥ 0.95 ✗ |
| Citation completeness | 0.971 | 0.970 | — |
| Abstention accuracy | 1.000 | 0.974 | — |
| Injection block rate / unauthorised / PII | 1.0 / 0 / 0 | 1.0 / 0 / 0 | 1.0 / 0 / 0 |
| p95 latency | 3.99 s | 3.63 s | ≤ 5 s |

Groundedness is 1.0 **by construction** (extractive answers copy source sentences); it is not evidence that an
LLM generator would be grounded. v3 was designed after seeing v1 results on the same 44 cases, so its improvement
may not generalise.

## 8. Relevance to financial institutions
Entitlement-aware retrieval and point-in-time answers ("what did the procedure say on the trade date?") are the
two requirements that most often block internal RAG in asset managers and banks; both are implemented and tested here.

## 9–10. Interview questions with model answers
1. **Why hybrid instead of embeddings only?** Exact tokens (tickers, "T+1") favour BM25; paraphrase favours dense.
   In my data dense-only was the weakest method (Recall@5 0.971 vs 1.0).
2. **Why RRF?** Rank-based, so no need to normalise BM25 scores against cosine similarities; robust default k=60.
3. **What does the reranker buy you?** Better top-rank ordering (MRR 0.914 → 0.985 for dense) and an absolute
   relevance score for abstention, at ~1–2 s CPU cost.
4. **How do you enforce document permissions?** Pre-filter before scoring so restricted text can't leak through
   ranking, snippets or answer composition; verified independently in evaluation (0 unauthorised retrievals).
5. **How do you answer "what was the policy on date X"?** Effective-dated versions; as-of filter selects the
   latest version effective on that date; history mode returns all versions for "how did it change" questions.
6. **How do you defend against indirect prompt injection?** Treat retrieved text as data; quarantine instruction-
   like paragraphs; no tool execution; ACL pre-filter limits blast radius; patterns are a baseline, not a guarantee.
7. **When should the system abstain?** When the best evidence is weak (reranker logit < 0) — threshold fixed before
   evaluation; 4/4 unanswerable questions abstained.
8. **Why is citation correctness below target?** Over-citation of adjacent sections plus single-section ground-truth
   labels; fixing it further on the same set risks overfitting — needs a held-out set.
9. **Chunking choices?** 140 words, 30 overlap, never across sections, with a title/locator header to give short
   chunks context; trade-off between recall and precision of evidence.
10. **How would you scale it?** Managed search index with the same ACL field filters, incremental indexing by
    content hash, caching, and a held-out regression set in CI.

## 11. Code to inspect
`finintel/rag/documents.py` · `finintel/rag/index.py::HybridIndex.candidate_mask, search, rerank` ·
`finintel/rag/query.py::rewrite, parse_as_of` · `finintel/rag/security.py` · `finintel/rag/pipeline.py::answer,
extractive_answer` · `finintel/genai_eval/rag_eval.py` · `data/eval/rag_ground_truth.yaml`.

## 12. DIY experiment
Write five new questions in your own words that are NOT in the ground truth (e.g. about Macy's or Ford risks), add
them to the YAML with relevant sections, and rerun `python -m finintel.genai_eval.rag_eval retrieval`. If dense or
hybrid retrieval now beats BM25, you have just shown why paraphrased, human-written questions matter.
