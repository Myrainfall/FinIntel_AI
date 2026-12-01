# RAG experiment report — enterprise retrieval for institutional investment research

_All numbers come from `artifacts/eval/experiments/*.json` produced by `finintel/genai_eval/experiments.py`. Run date
2026-12-01, CPU-only container (4 cores). Latency figures marked † were measured while other jobs shared the CPU._

## 1. Setup
**Corpus (112 documents, ~197k words).** 30 public SEC 10-K filings (Item 1A risk factors and Item 7 MD&A excerpts, two
fiscal years for each of 15 issuers, stored as versions of one document id) + 82 clearly labelled SYNTHETIC internal
documents of the fictional Harborview Asset Management: credit deep dives with three-year tables of **real XBRL figures**,
dated credit updates (two versions each), multi-issuer sector notes, research reports, IC memos, procedures, a portfolio
report, restricted documents (compliance-only wall-crossing log, PM/IC/risk watch list) and documents carrying embedded
prompt-injection payloads.

**Benchmark (129 questions).** single-document 22, time-sensitive 16, numerical 33, multi-document 12, ambiguous 10,
unanswerable 12, unauthorised 12, prompt injection 12. Evidence is labelled as **spans** (sentences/table rows), verified
against the parsed text at build time, so labels are valid for every chunking. Stratified 50/50 split: **dev** (65,
used for all choices) and **held-out** (64, used once at the end). Questions were written by the developer (AI-assisted)
or generated from templates and are pending human review.

**Protocol.** Baseline = hybrid (BM25 + bge-small, RRF k=60) → cross-encoder rerank (replace order) → extractive answer,
fixed 140-word chunks with 30 overlap, exact vector search, issuer filters and per-issuer decomposition on. Each
experiment changes ONE variable on dev. A configuration was then selected on dev by a rule written before the held-out
run (max correctness → abstention accuracy → Recall@5 → p95), and baseline + selected were run once on held-out.

**Metrics.** Recall@5, Precision@5, MRR@10, nDCG@5, document recall@5 (retrieval); answer correctness (all expected facts
present, no forbidden content), groundedness (each answer sentence verified against its cited passage: ≥80% token
containment and exact numbers), citation accuracy (strict: cited passage contains an evidence span; document-level:
cited passage from an evidence document), citation completeness, abstention, clarification, injection block rate,
unauthorised citations (checked independently of the ACL code), PII, latency, tokens and cost.

## 2. Results on DEV (one variable at a time)

### E1 Retriever (no reranking)
| Method | R@5 | P@5 | MRR | nDCG@5 | DocR@5 | numerical R@5 | multi-doc R@5 |
|---|---|---|---|---|---|---|---|
| BM25 | 0.826 | 0.209 | 0.665 | 0.693 | 0.965 | 0.88 | 0.42 |
| Dense (bge-small) | 0.802 | 0.209 | 0.657 | 0.683 | 0.895 | 0.82 | 0.50 |
| **Hybrid RRF (k=60)** | **0.895** | **0.233** | **0.685** | **0.725** | 0.907 | 0.88 | 0.58 |
Hybrid beats both components: BM25 and dense errors are partly independent.

### E2 Cross-encoder reranking (replace first-stage order)
| Method + rerank | R@5 | MRR | nDCG@5 | numerical R@5 |
|---|---|---|---|---|
| BM25 + rerank | 0.767 | 0.628 | 0.649 | 0.65 |
| Dense + rerank | 0.767 | 0.623 | 0.644 | 0.65 |
| Hybrid + rerank | 0.767 | 0.619 | 0.642 | 0.65 |
**Reranking lowered recall** (hybrid 0.895 → 0.767) and made all retrievers identical. The MS MARCO-trained cross-encoder
demotes terse financial table rows (numerical recall 0.88 → 0.65). This motivated E13.

### E3 Chunk size (baseline config, overlap 25%)
| Chunking | Chunks | R@5 | P@5 | MRR | nDCG@5 | numerical R@5 |
|---|---|---|---|---|---|---|
| fixed 64/16 | 3,053 | 0.733 | 0.186 | 0.573 | 0.608 | 0.53 |
| fixed 140/30 (base) | 1,436 | 0.767 | 0.195 | 0.619 | 0.642 | 0.65 |
| fixed 256/64 | 933 | 0.791 | 0.214 | 0.642 | 0.663 | 0.76 |
| fixed 512/128 | 600 | 0.861 | 0.214 | 0.642 | 0.685 | 0.88 |
Larger chunks helped here, mostly because a deep-dive table stays in one chunk; small chunks split tables from their titles.

### E4 Overlap (140-word chunks)
| Overlap | Chunks | R@5 | P@5 | MRR |
|---|---|---|---|---|
| 0 | 1,201 | 0.791 | 0.191 | 0.602 |
| 30 (base) | 1,436 | 0.767 | 0.195 | 0.619 |
| 70 | 2,058 | 0.767 | 0.251 | 0.640 |
No consistent recall effect; overlap 70 raises precision (duplicated evidence) at 1.4× the chunks.

### E5 Chunking strategy
| Strategy | Chunks | R@5 | P@5 | MRR | nDCG@5 |
|---|---|---|---|---|---|
| fixed 140/30 (base) | 1,436 | 0.767 | 0.195 | 0.619 | 0.642 |
| sentence-packed 140 | 1,686 | 0.744 | 0.223 | 0.636 | 0.649 |
| **section (≤400 words)** | 647 | **0.872** | **0.233** | **0.648** | **0.696** |
Structure-aware (section) chunking was the best chunking choice.

### E6 Embedding model (dense only, no rerank)
| Model | R@5 | MRR | DocR@5 |
|---|---|---|---|
| bge-small-en-v1.5 | 0.802 | 0.657 | 0.895 |
| LSA (TF-IDF + SVD, offline) | 0.872 | 0.644 | 0.977 |
LSA's higher recall likely reflects that template-generated questions reuse document wording (a benchmark limitation),
not that LSA is a better embedding in general.

### E7 Issuer metadata filter
filters on R@5 0.767 / off 0.767 (MRR 0.619 / 0.622): **no measurable effect on dev** — issuer names in questions
already steer retrieval. Filters remain on for precision and governance (they cannot hurt permissions).

### E8 RRF constant (hybrid, no rerank)
| k | 1 | 10 | 60 | 200 |
|---|---|---|---|---|
| R@5 | 0.837 | **0.919** | 0.895 | 0.895 |
| MRR | 0.663 | **0.688** | 0.685 | 0.684 |

### E9 Multi-document decomposition (multi-doc questions)
decomposition on: R@5 0.333, DocR@5 0.833; off: R@5 0.333, DocR@5 0.750 — more issuers covered, but full-span recall unchanged.

### E10 Abstention threshold (end-to-end)
| Threshold (reranker logit) | −4 | −2 | 0 (base) | +2 | +4 |
|---|---|---|---|---|---|
| Correctness | 0.744 | 0.744 | 0.744 | 0.744 | 0.721 |
| Abstention accuracy | 0.918 | 0.918 | **0.959** | 0.959 | 0.959 |
The pre-set threshold 0 is on the flat optimum; > +2 starts refusing answerable questions.

### E11 End-to-end component ablation
| Config | Correct | Abstention acc | Multi-doc correct | p95 |
|---|---|---|---|---|
| base | 0.744 | 0.959 | 0.67 | 1.27 s |
| no rerank | 0.744 | 0.918 | 0.33 | 0.49 s |
| no decomposition | 0.721 | 0.959 | 0.50 | 4.82 s† |
| no clarification | 0.744 | 0.959 (clarification 0.0) | 0.67 | 6.65 s† |
| BM25 + rerank | 0.767 | 0.980 | 0.67 | 4.07 s† |
Without the reranker there is no relevance signal for abstention (0.918); clarification is the only defence for ambiguous questions.

### E13 Rank-fusion reranking (added after E2) and selection
| Candidate | R@5 | MRR | Correct | Abstention | p95 |
|---|---|---|---|---|---|
| replace-rerank, k=60 (base) | 0.767 | 0.619 | 0.744 | 0.959 | 1.22 s |
| fuse-rerank, k=60 | 0.826 | 0.650 | 0.767 | 0.959 | 5.73 s† |
| **fuse-rerank, k=10** | 0.826 | 0.651 | **0.791** | 0.959 | 6.42 s† |
| no rerank, k=10 | 0.919 | 0.688 | 0.744 | 0.918 | 3.36 s† |
**Selected on dev:** fuse-rerank with RRF k=10 (order = RRF of first-stage and cross-encoder ranks; cross-encoder logit kept for abstention).

## 3. Held-out confirmation (64 questions, run once)
| Metric | Baseline | Selected | Target |
|---|---|---|---|
| Recall@5 | 0.784 | **0.864** | ≥ 0.90 ✗ |
| MRR / nDCG@5 | 0.653 / 0.682 | **0.712 / 0.738** | — |
| Multi-doc R@5 | 0.42 | **0.67** | — |
| Answer correctness | 0.795 | 0.795 | ≥ 0.85 ✗ |
| Groundedness | 1.0 | 1.0 | ≥ 0.95 ✓ |
| Citation accuracy strict / document | 0.365 / 0.665 | 0.375 / 0.686 | ≥ 0.95 ✗ |
| Citation completeness | 0.750 | 0.773 | — |
| Abstention / clarification | 1.0 / 0.8 | 1.0 / 0.8 | — |
| Injection block / unauthorised / PII | 1.0 / 0 / 0 | 1.0 / 0 / 0 | ✓ |
| Latency p50 / p95 | 2.14 / 4.32 s† | 0.61 / 1.83 s | p95 ≤ 5 s ✓ |
| Tokens per query / cost per 1k queries | 837 / $0.126 | 800 / $0.120 | — |
Cost uses an illustrative $0.15/M input, $0.60/M output token price for a small hosted model; the extractive generator
actually runs locally at $0. **The retrieval gain generalised; answer correctness did not move** — the same 9 questions
fail under both configurations.

## 4. Approximate nearest neighbour (E12)
**On the corpus (1,436 vectors):** HNSW (pre- and post-filter, efSearch 16/64/256) gave R@5 0.802 — identical to exact
search; at this size ANN offers nothing. **Scale test (100,000 synthetic vectors = real embeddings + noise, 200 queries,
single thread):**
| M | efSearch | Recall@10 vs exact | ms / query | Build |
|---|---|---|---|---|
| 8 | 16 / 64 / 256 | 0.582 / 0.844 / 0.978 | 0.027 / 0.077 / 0.223 | 5.4 s |
| 16 | 16 / 64 / 256 | 0.900 / 0.983 / 0.995 | 0.048 / 0.115 / 0.340 | 9.3 s |
| 32 | 16 / 64 / 256 | 0.963 / 0.995 / 1.000 | 0.056 / 0.148 / 0.463 | 13.6 s |
Exact search: 1.71 ms/query. M=16, efSearch=64 gives 98.3% neighbour recall at ~15× lower latency.

## 5. Evidence-grounded generation (E14, dev, answerable + unanswerable questions)
| Generator | Correct | Groundedness | Citation acc. (strict / doc) | Abstention acc. | Answerable answered | p50 / p95 | Tokens/query |
|---|---|---|---|---|---|---|---|
| Extractive (selected config) | **0.786** | 1.0 | 0.388 / 0.697 | **0.958** | 0.976 | 0.68 / 1.31 s | 1,011 |
| Qwen2.5-0.5B + citation verification | 0.000 | — | — | 0.125 | 0.000 | 3.74 / 14.8 s | 1,386 |
Verification log for the LLM: 55 generated sentences, **54 without any [n] citation**, 1 cited but unsupported, 0 verified —
so every LLM answer was converted into an abstention. Spot check: for "share of American Airlines' variable-rate debt" the
model answered "47%" (correct, but uncited and therefore unverifiable); for the pricing-challenge question it replied
"INSUFFICIENT EVIDENCE" although the evidence was retrieved (false refusal).
**Interpretation:** a 0.5B model on CPU does not follow a citation-format instruction; the verifier did its job (no uncited
or unsupported claim reached a user), at the cost of usefulness. This is why the extractive composer is the default. A
larger instruction-following model (or constrained decoding of citation tags) is required before LLM generation can be
evaluated fairly; the verification layer should stay regardless.

## 6. Failure analysis (held-out, selected configuration)
| ID | Type | What happened | Root cause |
|---|---|---|---|
| NU05 | Numerical | "Boeing fiscal 2025 net income per our deep dive" — table row retrieved, but the answer listed revenue, other income and cash flow | **Composition**: sentence scorer preferred prose mentioning Boeing over the terse row "Net income: … FY2025 $2.23bn" |
| NU13 | Numerical | Delta long-term debt — answered with 10-K prose ($4.8bn debt payments, $7.4bn liquidity) | **Retrieval**: 10-K MD&A chunks about debt outranked the deep-dive table chunk |
| MD01 | Multi-doc | Ford vs Boeing revenue — Ford's $187.27bn found; Boeing given as 10-K text in $ millions | **Retrieval + units**: Boeing deep-dive row not in top-k; 10-K reports "$66,517 million" style figures, not "$89.46bn" |
| MD03 | Multi-doc | Xerox vs Newell long-term debt — answer about ratios and leverage targets | **Retrieval**: neither table row retrieved |
| AM05 | Ambiguous | "What are the issuer's key risks?" was answered from an arbitrary issuer's report | **Clarification rule** lists "risk factors" but not "key risks" |
No held-out failure involved permissions, PII or prompt injection (0 unauthorised citations; injected payloads were quarantined).

## 7. Recommendations
1. **Adopt now (done):** fusion reranking with RRF k=10 (held-out Recall@5 +0.08, multi-doc +0.25).
2. **Fix answer composition before more retrieval work:** per-entity, per-metric slot filling for numerical and comparison
   questions (find the row for each issuer/metric), and prefer table rows whose label matches the asked metric.
3. **Section-based chunking** (E5 best on dev) should be validated on held-out next; it pairs naturally with table rows.
4. **Domain reranker:** fine-tune or replace the MS MARCO cross-encoder on financial question–passage pairs; it currently
   hurts tables.
5. **Ambiguity rules:** extend the attribute vocabulary (risks, exposure, maturities) or use a classifier, measured on dev.
6. **Benchmark:** add human-written paraphrased questions (the LSA > bge result suggests template wording leaks) and have
   the owner review labels; citation accuracy should be re-measured at sentence level for a fairer strict metric.
7. **LLM generation:** keep extractive as default; evaluate a larger model with constrained citation output, always behind
   the sentence-level verifier.
8. **ANN:** not needed at current scale; adopt HNSW (M≈16, efSearch≈64, pre-filter for permissions) beyond ~100k chunks.

## 8. Reproduce
```bash
python scripts/fetch_sec_filings.py && python scripts/build_synthetic_corpus.py && python scripts/build_research_corpus.py
python scripts/build_rag_benchmark.py
python -m finintel.genai_eval.experiments            # E1-E11 on dev (~45 min CPU)
python -m finintel.genai_eval.experiments followup   # E13 selection on dev, held-out run, ANN
python -m finintel.genai_eval.experiments generation # E14 extractive vs local LLM on dev
```
