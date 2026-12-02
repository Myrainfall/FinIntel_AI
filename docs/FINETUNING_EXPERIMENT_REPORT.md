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
### Synthetic test (unseen templates, issuers, distractors)
| System | JSON valid | Schema valid | Exact match | Item P | Item R | Item F1 | F1 all fields | Extraction acc. | Direction acc.* | Severity acc.* | Values R* | Grounded | Halluc. items | False-risk (no-risk docs) | s/doc | in tok | out tok |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 Base model, minimal prompt | 0.992 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 1.000 | 0 | 0.000 | 5.77 | 109 | 103 |
| 2 Base, engineered prompt | 1.000 | 0.750 | 0.000 | 0.079 | 0.079 | 0.079 | 0.000 | 0.000 | 0.400 | 0.200 | 0.000 | 0.735 | 50 | 0.444 | 12.64 | 514 | 156 |
| 3 Base, few-shot (3 demos) | 1.000 | 0.225 | 0.033 | 0.061 | 0.068 | 0.065 | 0.000 | 0.000 | 0.154 | 0.308 | 0.885 | 0.681 | 68 | 0.778 | 10.21 | 986 | 138 |
| 4 LoRA fine-tuned | 1.000 | 0.992 | 0.475 | 0.738 | 0.726 | 0.732 | 0.552 | 0.547 | 0.949 | 0.768 | 0.986 | 1.000 | 0 | 0.000 | 8.58 | 109 | 143 |
| 4b QLoRA fine-tuned | 1.000 | 1.000 | 0.383 | 0.685 | 0.663 | 0.674 | 0.513 | 0.505 | 0.944 | 0.794 | 0.972 | 1.000 | 0 | 0.000 | 10.72 | 109 | 141 |

*On matched items. n = 120 passages, 190 gold items, 18 passages without risk.

### Real SEC 10-K passages (test only)
| System | JSON valid | Schema valid | Exact match | Item P | Item R | Item F1 | F1 all fields | Extraction acc. | Direction acc.* | Severity acc.* | Values R* | Grounded | Halluc. items | False-risk (no-risk docs) | s/doc | in tok | out tok |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 Base model, minimal prompt | 1.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 1.000 | 0 | 0.000 | 5.10 | 148 | 94 |
| 2 Base, engineered prompt | 1.000 | 0.786 | 0.000 | 0.032 | 0.048 | 0.038 | 0.000 | 0.000 | 0.500 | 0.500 | 0.000 | 0.683 | 20 | 0.375 | 13.61 | 554 | 178 |
| 3 Base, few-shot (3 demos) | 0.952 | 0.071 | 0.000 | 0.067 | 0.095 | 0.078 | 0.000 | 0.000 | 0.250 | 0.000 | 0.625 | 0.333 | 40 | 0.875 | 10.31 | 1026 | 118 |
| 4 LoRA fine-tuned | 0.976 | 0.905 | 0.143 | 0.367 | 0.429 | 0.396 | 0.308 | 0.333 | 0.889 | 0.778 | 0.639 | 0.796 | 10 | 0.500 | 7.46 | 148 | 132 |
| 4b QLoRA fine-tuned | 0.976 | 0.881 | 0.095 | 0.358 | 0.452 | 0.400 | 0.211 | 0.238 | 0.684 | 0.684 | 0.614 | 0.792 | 11 | 0.500 | 10.87 | 148 | 141 |

*On matched items. n = 42 passages, 42 gold items, 8 passages without risk.

### Training sample (40)
| System | JSON valid | Schema valid | Exact match | Item P | Item R | Item F1 | F1 all fields | Extraction acc. | Direction acc.* | Severity acc.* | Values R* | Grounded | Halluc. items | False-risk (no-risk docs) | s/doc | in tok | out tok |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 4 LoRA fine-tuned | 1.000 | 0.975 | 0.725 | 0.917 | 0.948 | 0.932 | 0.814 | 0.828 | 1.000 | 0.873 | 0.982 | 0.983 | 1 | 0.333 | 8.54 | 107 | 138 |

*On matched items. n = 40 passages, 58 gold items, 6 passages without risk.

### After the serving guard (post-hoc; not part of the decision rule)
Post-hoc: defined after the first results were seen; not part of the pre-declared decision rule.

| Split | System | Item P | Item R | Item F1 | F1 all fields | Halluc. rate | False-risk | Items rejected |
|---|---|---|---|---|---|---|---|---|
| test | 1 Base model, minimal prompt | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0 |
| test | 2 Base, engineered prompt | 0.094 | 0.063 | 0.075 | 0.000 | 0.000 | 0.389 | 61 |
| test | 3 Base, few-shot (3 demos) | 0.138 | 0.047 | 0.071 | 0.000 | 0.000 | 0.111 | 148 |
| test | 4 LoRA fine-tuned | 0.742 | 0.726 | 0.734 | 0.553 | 0.000 | 0.000 | 1 |
| test | 4b QLoRA fine-tuned | 0.685 | 0.663 | 0.674 | 0.513 | 0.000 | 0.000 | 0 |
| real_test | 1 Base model, minimal prompt | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0 |
| real_test | 2 Base, engineered prompt | 0.024 | 0.024 | 0.024 | 0.000 | 0.000 | 0.250 | 21 |
| real_test | 3 Base, few-shot (3 demos) | 0.286 | 0.048 | 0.082 | 0.000 | 0.000 | 0.000 | 53 |
| real_test | 4 LoRA fine-tuned | 0.410 | 0.381 | 0.395 | 0.321 | 0.000 | 0.125 | 10 |
| real_test | 4b QLoRA fine-tuned | 0.415 | 0.405 | 0.410 | 0.217 | 0.000 | 0.125 | 12 |

### Fine-tuned + RAG (real positives)
| Metric | Value |
|---|---|
| item_recall | 0.119 |
| item_precision_vs_annotated | 0.044 |
| item_f1 | 0.064 |
| gold_evidence_retrieved_rate | 0.190 |
| items_dropped_as_ungrounded | 64 |
| retrieval_seconds_per_query | 1.47 |
| extraction_seconds_per_query | 25.93 |

### Inference benchmark
| Variant | load_seconds | param_memory_mb | latency_p50_s | latency_p95_s | output_tokens_per_second_batch1 | batched_seconds_per_doc | item_f1_on_subset | exact_match_on_subset | schema_valid_rate_on_subset |
|---|---|---|---|---|---|---|---|---|---|
| lora_unmerged | 6.70 | 2011.30 | 9.86 | 23.79 | 10.20 | 8.46 | 0.62 | 0.44 | 1.00 |
| lora | 1.60 | 1976.10 | 7.48 | 20.84 | 12.90 | 7.59 | 0.62 | 0.44 | 1.00 |
| lora_int8 | 9.40 | 544.70 | 4.35 | 22.91 | 20.40 | 2.62 | 0.00 | 0.00 | 0.00 |
| qlora | 4.20 | 486.50 | 15.53 | 47.01 | 5.70 | 9.68 | 0.68 | 0.38 | 1.00 |

n=16 synthetic test passages, 4 CPU threads, greedy decoding. int8 = torch dynamic quantisation of Linear layers after merging the adapter. param_memory_mb counts parameters only. torch 2.15.0+cpu.

### Forgetting probe
| Model | General questions | General-text perplexity | Answers in risk JSON |
|---|---|---|---|
| base | 0.833 | 16.00 | 0 |
| lora | 0.867 | 18.09 | 0 |

### Training runs
| Run | Version | Steps | Selected | Val loss | Minutes | s/step | Trainable | Peak RSS MB |
|---|---|---|---|---|---|---|---|---|
| lora_r16 | 2.0.0 | 140 | step-70 | 0.1044 | 63.1 | 27.04 | 8,798,208 (1.75%) | 9723.1 |
| qlora_r16 | 2.0.0-qlora | 140 | step-70 | 0.0898 | 61.1 | 26.19 | 8,798,208 (2.716%) | 8316.8 |

### Costs (illustrative)
```
{
 "train_lora_r16_usd": 0.21,
 "train_qlora_r16_usd": 0.204,
 "inference_usd_per_1000_docs": {
  "real_test": {
   "base_engineered": 0.756,
   "base_fewshot": 0.573,
   "base_minimal": 0.283,
   "ft_lora": 0.414,
   "ft_qlora": 0.604
  },
  "test": {
   "base_engineered": 0.702,
   "base_fewshot": 0.567,
   "base_minimal": 0.321,
   "ft_lora": 0.477,
   "ft_qlora": 0.596
  },
  "train_sample": {
   "ft_lora": 0.474
  }
 },
 "assumption": "CPU time priced at an illustrative $0.2/hour for a 4-vCPU machine; all models run locally (no API fees)."
}
```
### Decision (rule declared before evaluation)
```
{
 "test_item_f1_gain": {
  "ft": 0.732,
  "best_prompting": "base_engineered",
  "baseline": 0.079,
  "pass": true
 },
 "test_validity_and_hallucination": {
  "schema_valid_rate": 0.992,
  "hallucination_rate": 0.0,
  "pass": true
 },
 "test_serving_cost": {
  "ft_s_per_doc": 8.58,
  "baseline_s_per_doc": 12.64,
  "pass": true
 },
 "real_test_item_f1_gain": {
  "ft": 0.396,
  "best_prompting": "base_fewshot",
  "baseline": 0.078,
  "pass": true
 },
 "real_test_validity_and_hallucination": {
  "schema_valid_rate": 0.905,
  "hallucination_rate": 0.204,
  "pass": false
 },
 "real_test_serving_cost": {
  "ft_s_per_doc": 7.46,
  "baseline_s_per_doc": 10.31,
  "pass": true
 }
}
```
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
**QLoRA vs LoRA.** QLoRA trained the same 8.8 M adapter weights on a 4-bit NF4 base in 61 minutes
(26.2 s/step) with peak RSS 8.3 GB vs 9.7 GB for LoRA, and reached a *lower* best validation loss
(0.0898 vs 0.1044, again at step 70). On the synthetic test it is slightly worse (item F1 0.674 vs 0.732,
exact match 0.383 vs 0.475); on real 10-K text it is equivalent (0.400 vs 0.396; the difference is one
item on 42). By the pre-declared rule (real F1 within 0.02 of LoRA) QLoRA is acceptable. Its raw
hallucination rate on real text is the same (0.208). The "trainable %" shown for QLoRA (2.716 %) is an
artefact of bitsandbytes storing two 4-bit values per byte, which halves the apparent base parameter
count; the trainable count itself is identical.

On CPU, QLoRA is *slower* at inference (batched 9.7 s/doc vs 7.6 s for the merged LoRA; batch-1 output
5.7 vs 12.9 tokens/s) because bitsandbytes de-quantises 4-bit weights on the fly and has no optimised CPU
kernels. Its value is memory: 487 MB of parameters vs 1,976 MB. On a GPU the trade-off would differ; that
was not measured.

**Serving options.** Merging the adapter into the base weights removes the adapter overhead: load 1.6 s vs
6.7 s and 12.9 vs 10.2 output tokens/s at batch 1, with identical outputs (F1 0.619 on the 16-passage
benchmark subset for both). The fine-tuned model is also *cheaper* per document than the engineered prompt
(7.5–8.6 s vs 10.3–12.6 s batched) because its instruction is one line instead of a long rule prompt.

**int8 dynamic quantisation broke the model.** PyTorch dynamic int8 quantisation of the merged model
(Linear layers) was the fastest variant (2.6 s/doc) but produced generic English prose instead of JSON:
item F1 0.0 and schema validity 0.0 on the benchmark subset. A follow-up check that kept `lm_head` in full
precision and used per-channel weight scales also produced prose (F1 0.0 on 4 passages). Our working
hypothesis — not verified here — is that dynamic quantisation's per-tensor uint8 *activation* quantisation
cannot represent the large activation outliers of this model family, while weight-only 4-bit NF4 (QLoRA)
preserves accuracy. The speed number for int8 is therefore meaningless and int8 is not a serving option.
<!-- QLORA_BENCH:END -->

## 5. Does fine-tuning justify its complexity?

<!-- DECISION:BEGIN -->
**Pre-declared rule outcome: do not adopt as the default** (`artifacts/finetune/v2/decision.json`).
Five of six checks pass — F1 gain on both test sets (+0.65 synthetic, +0.32 real), schema validity and
hallucination on the synthetic test, and serving cost on both. The failing check is real-text validity and
hallucination: schema-valid 0.905 (< 0.95) and hallucination 0.204 (> 0.05). QLoRA is acceptable as an
alternative training method; RAG mode is not recommended (recall 0.12 vs 0.43 with the correct passage).

**Our reading, separately from the rule.** For this task at this model size, fine-tuning clearly *does*
justify its complexity relative to prompting: prompting a 0.5 B model is not a working alternative (F1 ≤ 0.08),
the fine-tuned model is faster per document, the training cost was about one CPU-hour (≈ $0.21 at the
illustrative price) and the adapter is 35 MB and removable. What it does not yet justify is *unattended*
use on real disclosures: real-text recall of 0.43 means an analyst would miss more than half of the
annotated risks if they relied on it alone. The appropriate deployment is therefore what FinIntel ships —
an experimental, grounded extractor whose rejected items are visible, used to pre-fill a human review,
with the deterministic risk alerts and the cited RAG answers remaining the system of record.

What would change the decision: (1) human-labelled real training text (the synthetic→real gap is the main
error source); (2) a larger base model or a hosted model behind the same grounding guard, compared with
this adapter on the same frozen real test set; (3) a re-declared rule that scores the guarded output, set
*before* re-running, if the firm accepts that rejected items are shown separately rather than hidden.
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
* Reproduce: `make finetune-v2` (≈ 5 h on 4 CPU cores including all evaluations: 1 h LoRA, 1 h QLoRA, ≈ 3 h evaluation).

## 7. Limitations

* The real test set is small (42 passages, 42 items): a 95 % interval on an F1 of 0.40 is roughly ±0.15.
* Real labels are AI-assisted by a single annotator and pending human review; severity in particular is a
  judgement call (see the known ambiguities in the annotation guidelines).
* Training data are template-generated; the gap between synthetic and real F1 is the main evidence of what
  that costs. More diverse (real, human-labelled) training text is the obvious next lever.
* One seed, one rank (16), one learning rate. No hyper-parameter search was run against the test sets.
* CPU timing on a shared container; costs use an illustrative $0.20 per CPU-hour, not a quote.
