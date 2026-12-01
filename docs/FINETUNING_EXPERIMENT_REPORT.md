# Fine-tuning experiment report — financial risk extraction (v2)

**Question.** Does supervised fine-tuning (LoRA / QLoRA) of a small open model justify its complexity for
extracting structured credit-risk information from research text and SEC disclosures, compared with
prompting the same model?

**Answer (short).** Fine-tuning is the only configuration that does the task at all on this model size
(item F1 0.73 synthetic / 0.40 real vs ≤ 0.08 for every prompting variant), but it **fails the pre-declared
adoption rule** on real 10-K text because its raw hallucination rate (0.20) exceeds the 0.05 limit. It is
therefore shipped in FinIntel as an *experimental, guarded* extractor, not as a default. Details and every
number below come from `artifacts/finetune/v2/` (tables are rendered by `scripts/render_finetune_tables.py`;
no number is hand-copied).

Everything in this report really ran on one 4-vCPU CPU container on 2026-12-01. Nothing was run on a GPU or
in the cloud.

---

## 1. Setup

| Item | Choice | Why |
|---|---|---|
| Base model | `Qwen/Qwen2.5-0.5B-Instruct`, revision `7ae5576…` | Apache-2.0; instruction-tuned; 0.5 B params is trainable on CPU in about an hour |
| Task | text → JSON `{issuer, risks:[{category, driver, direction, severity, values, evidence}]}` | Mirrors what an analyst needs from a disclosure: what risk, how bad, which numbers, quoted evidence |
| Schema | 10 categories, 4 directions, 3 severities, `additionalProperties: false` (`finintel/finetune/schema.py`) | Closed vocabularies make outputs checkable |
| Training data | 560 synthetic passages (796 risk items, 84 no-risk passages) | Public/synthetic only; no employer data |
| Validation | 80 passages, different issuers and template variants | Checkpoint selection only |
| Synthetic test | 120 passages (190 items, 18 no-risk) using **test-only templates, issuers and distractor sentences** | Measures generalisation beyond memorised phrasing |
| Real test | 42 verbatim passages from public SEC 10-K filings (42 items, 8 no-risk), `data/finetune_v2/real_test.jsonl` | Measures transfer to real disclosure language. **Never used for training or tuning.** |
| Annotation | `docs/finetune/ANNOTATION_GUIDELINES.md`; real set is AI-assisted single-annotator, *pending human review* | Stated limitation, see §7 |
| Dedup | exact hash; within-train near-duplicates (Jaccard ≥ 0.9); val/test vs train (Jaccard ≥ 0.6) | 0 removed; issuer overlap across splits 0 (tested) |
| Tokenisation | Qwen chat template; loss only on answer tokens (prompt labels = −100) | Mean 239 tokens/example, p95 430, max 475; no truncation at 640 |
| LoRA | r = 16, α = 32, dropout 0.05, on q,k,v,o,gate,up,down | 8,798,208 trainable params (1.75 %) |
| Optimiser | AdamW, lr 2e-4, 10 warm-up steps then linear decay, clip 1.0, micro-batch 2 × accumulation 4, 2 epochs = 140 steps | |
| Checkpoints | every 20 steps + end of epoch; keep best (val loss) + last 2; automatic resume | |
| QLoRA | same LoRA on a 4-bit NF4 (double-quantised) frozen base via bitsandbytes on CPU | Tests the memory/accuracy trade-off |

**Decision rule — declared before any evaluation** (`artifacts/finetune/v2/decision_rule.json`, committed
2026-12-01T12:50Z, before the first test output existed). Adopt the fine-tuned extractor as the default iff,
on **both** the synthetic and real test sets: item F1 ≥ best prompting baseline + 0.05; schema validity ≥ 0.95;
hallucination rate ≤ 0.05; batched seconds/doc ≤ that baseline. QLoRA is acceptable if its real F1 is within
0.02 of LoRA. RAG mode is recommended if its recall ≥ 0.8 × the recall with the correct passage supplied.

**Systems compared.** 1 base model with a one-line instruction; 2 base with an engineered prompt (full rules,
schema, severity thresholds); 3 base with the engineered prompt + 3 demonstrations; 4 LoRA fine-tuned with the
one-line instruction; 4b QLoRA fine-tuned; 5 fine-tuned + RAG (retrieve then extract). Greedy decoding,
batch 8, at most 448 new tokens, identical stopping criterion for all.

**Metrics.** An item is matched when the category agrees and the evidence token-F1 ≥ 0.5 (greedy one-to-one).
Item P/R/F1; "all fields" F1 additionally requires direction, severity and values; exact match = whole JSON
equal after normalisation; JSON validity; schema validity (jsonschema); extraction accuracy (passage fully
correct); groundedness (evidence ≥ 90 % contained in the source and every value present in the source);
hallucination rate (share of predicted items not grounded); false-risk rate (no-risk passages with any
predicted item); latency and throughput.

## 2. Training

LoRA: 140 optimizer steps in 62 minutes (27 s/step), peak RSS ≈ 9.7 GB. Validation loss fell from 0.950
(step 0) to **0.1044 at step 70 (end of epoch 1)**, then rose (0.114–0.118) while training loss kept
falling to ≈ 0.001 — classic overfitting in epoch 2. The step-70 checkpoint was selected automatically.
The full curve is in `artifacts/finetune/v2/lora_r16/train_log.jsonl` and is plotted in the Fine-tuning Lab.

The QLoRA run was interrupted once by a container restart at step 11 (before its first checkpoint) and was
restarted from scratch; the run reported below is the complete second run.

## 3. Results

<!-- TABLES:BEGIN -->
<!-- TABLES:END -->

## 4. What the numbers say

**Prompting does not work at 0.5 B.** With the one-line instruction the base model returns syntactically valid
JSON in its own free-form shape (0 % schema-valid, 0 items). The engineered prompt gets the shape right ~75–79 %
of the time but picks the wrong evidence or category for almost every item (F1 0.08 / 0.04) and invents
risks in 38–44 % of no-risk passages. Few-shot demonstrations make the model copy the demonstrations'
structure and *values* — schema validity collapses to 7–23 % and hallucination rises to 0.32–0.67.
This is a capacity limit of a 0.5 B model, not a prompt-wording problem we could iterate away cheaply.

**Fine-tuning learns the task.** Schema-valid 0.99, zero hallucinated items and zero false risks on the
synthetic test; item F1 0.73. Of 190 synthetic gold items only 9 had no predicted item with matching
evidence; most remaining errors are **category confusions** (demand ↔ operational 12 times, operational →
legal_regulatory 4, interest_rate → profitability 4) and **severity off by one level** (medium ↔ low 20 times).

**Generalisation gap.** Item F1 is 0.93 on a 40-passage training sample, 0.73 on unseen synthetic templates
and 0.40 on real 10-K text. The model generalises to new phrasings of the same generator but only partly
to real disclosure language: real passages are longer, hedge more and mix several risks in one sentence.
On real text its typical mistakes are choosing a neighbouring category (refinancing vs leverage vs
liquidity) and extra items on passages the annotator marked as one risk.

**Hallucinations on real text are of a specific kind.** All 10 ungrounded items quote a real sentence from
the passage but either quote a number that is not in it or use a category outside the schema
("competition", "network"). FinIntel's serving guard (`finintel/finetune/extractor.postprocess`) rejects
exactly these items and shows them separately as rejected. Re-scoring the cached outputs after the guard
(a post-hoc analysis, defined after the first results were seen, and therefore *not* used for the decision)
keeps real F1 at 0.395 with a hallucination rate of 0 and a false-risk rate of 0.125 (1 of 8 no-risk passages).

**Issuer field.** Issuer accuracy on real text is 0.45, mostly because the model copies the header string
("BOEING CO.") while the label omits the trailing period ("BOEING CO"). This is a labelling inconsistency of
the real set, does not affect item scoring, and was left as is rather than relabelled after seeing results.

**RAG does not help here, because retrieval fails.** Asking "{issuer}: {category} risks" and extracting from
the top-3 retrieved chunks gives item recall 0.12 vs 0.43 with the correct passage supplied. Only 7 of 34
queries retrieved a chunk containing the annotated evidence; 14 retrieved the synthetic analyst reports in
the corpus ahead of the 10-K. When the right chunk was retrieved, extraction matched 4 of 8 items — the same
rate as with the passage supplied. So RAG is retrieval-limited, and the pre-declared rule says not to
recommend RAG mode. The fix is retrieval (filter to filings, or query rewriting), which we did not tune
against this test set.

**No catastrophic forgetting.** On 30 general questions the merged fine-tuned model scores 0.867 vs 0.833
for the base (one question; noise at n = 30). Perplexity on general English rises from 16.0 to 18.1 (+13 %),
a mild specialisation cost, and it never answers a general question in the risk-JSON format. The adapter
can be disabled at runtime to recover the base model exactly.

<!-- QLORA_BENCH:BEGIN -->
<!-- QLORA_BENCH:END -->

## 5. Does fine-tuning justify its complexity?

<!-- DECISION:BEGIN -->
<!-- DECISION:END -->

## 6. How it is integrated in FinIntel

* `finintel/finetune/extractor.py` loads the adapter merged into the base weights, generates, validates
  against the schema and **grounds every item** (evidence and values must occur in the source text; enums
  must be in the schema). Rejected items are returned separately, never silently shown.
* `POST /api/extract` (text, or a question for RAG mode with the same entitlement pre-filter and audit log as
  the Research Copilot) and `GET /api/finetune/v2` (dataset card, training curves, results, decision).
* Fine-tuning Lab in the UI: loss chart, per-split KPI tables, RAG/benchmark/forgetting tables, decision card,
  and a "try it" box.
* Governance: model GA-004 "Risk extractor (Qwen2.5-0.5B-Instruct + LoRA)" v2.0.0 in the model inventory with
  intended and prohibited use; release gate checks in `config/release_gates.yaml` (`finetune:` block).
* Reproduce: `make finetune-v2` (≈ 4–5 h on 4 CPU cores including all evaluations).

## 7. Limitations

* The real test set is small (42 passages, 42 items): a 95 % interval on an F1 of 0.40 is roughly ±0.15.
* Real labels are AI-assisted by a single annotator and pending human review; severity in particular is a
  judgement call (see the known ambiguities in the annotation guidelines).
* Training data are template-generated; the gap between synthetic and real F1 is the main evidence of what
  that costs. More diverse (real, human-labelled) training text is the obvious next lever.
* One seed, one rank (16), one learning rate. No hyper-parameter search was run against the test sets.
* CPU timing on a shared container; costs use an illustrative $0.20 per CPU-hour, not a quote.
