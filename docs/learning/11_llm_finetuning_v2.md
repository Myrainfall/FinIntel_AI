# Module 11 — Practical LLM fine-tuning and GenAI evaluation (v2 risk extractor)

Code to read alongside this module: `finintel/finetune/data_v2.py` (data), `scripts/build_real_extraction_set.py`
(real test set), `finintel/finetune/schema.py` (schema, prompts, scoring), `finintel/finetune/train_v2.py`
(SFT, LoRA/QLoRA, checkpoints), `finintel/finetune/eval_v2.py` (five-way comparison, RAG, benchmark, forgetting),
`finintel/finetune/extractor.py` (serving with grounding). Measured results: `docs/FINETUNING_EXPERIMENT_REPORT.md`.

---------------------------------------------------------------------------------------------------
## Part 1 — What we built
A model that reads a research paragraph or a 10-K excerpt and returns every specific credit risk as JSON:
category, driver, direction, severity, the numbers quoted, and the exact evidence sentence. It is served in
the Fine-tuning Lab (`POST /api/extract`) on pasted text, or after retrieval over the documents the user is
entitled to (fine-tuned model + RAG). Every item is verified against the source before it is shown.

## Part 2 — Why an institution would want it
Analysts read hundreds of filings and notes. A structured risk register (who, what metric, which way, how bad,
quoted evidence) feeds watchlists, limit reviews and IC memos. Extraction is a *behaviour* (follow a schema,
apply severity rules, copy evidence exactly) rather than *knowledge*, which is the classic case where
fine-tuning can beat prompting a small model — and where you must prove that it does before paying for it.

---------------------------------------------------------------------------------------------------
## Part 3 — How it works (theory and mathematics)

### 3.1 Pretraining versus fine-tuning
*Pretraining* fits a language model to raw text with the next-token objective

  L_pre(θ) = − Σ_t log p_θ(x_t | x_<t)

over trillions of tokens. The model learns grammar, facts and reasoning patterns, but not your task format.
*Instruction tuning* (done by Qwen before release) continues training on (instruction, response) pairs and
preference data so the model follows requests. *Task fine-tuning* (what we did) continues training on a few
hundred examples of one task. Compute differs by ~10 orders of magnitude: Qwen2.5 was pretrained on ~18T
tokens; our fine-tune saw 2 × 134k = 0.27M tokens.

### 3.2 Supervised fine-tuning (SFT)
SFT uses the same cross-entropy, but only on the **response** tokens:

  L_SFT(θ) = − (1/|A|) Σ_{t∈A} log p_θ(y_t | prompt, y_<t),   A = answer positions.

In code (`train_v2.encode`) the prompt positions get label −100 so they contribute no loss; the model is
not trained to reproduce the passage, only to produce the JSON given the passage. We average per **token**
across a micro-batch group (token-weighted mean), so long answers are not under-weighted. Prompt
masking matters here: 44% of each training sequence is prompt; without masking the model would spend
capacity learning to generate synthetic passages.

### 3.3 Transformer architecture (Qwen2.5-0.5B-Instruct, read from its `config.json`)
Decoder-only, 24 blocks, hidden size d = 896, vocabulary 151,936 (input and output embeddings are tied),
rotary position embeddings (RoPE, θ = 10⁶), context 32k. Each block:

  h  = x + Attention(RMSNorm(x))
  out = h + MLP(RMSNorm(h)),  MLP(z) = W_down · (SiLU(W_gate z) ⊙ W_up z)  (SwiGLU, 896 → 4,864 → 896)

RMSNorm(x) = x / sqrt(mean(x²) + ε) · g. Residual connections let gradients flow through 24 layers.
Parameters: 494M, of which 136M are the embedding matrix (151,936 × 896).

### 3.4 Attention
For one head with query/key/value projections Q = XW_Q, K = XW_K, V = XW_V:

  Attention(Q, K, V) = softmax( QKᵀ / √d_k + M ) V,   M_ij = −∞ for j > i (causal mask).

√d_k (here d_k = 64) keeps the dot products' variance near 1 so the softmax is not saturated. Qwen uses
**grouped-query attention**: 14 query heads share 2 key/value heads, so k_proj and v_proj are 896 → 128
instead of 896 → 896. That cuts the KV cache 7× — the cache of past keys/values that makes generation
O(n) per new token instead of recomputing the whole prefix. Cost of attention over a sequence is O(n²·d);
our sequences are short (mean 239 tokens), so the MLP dominates.

### 3.5 Loss functions
- **Cross-entropy** on the next token is the training loss; **perplexity** = exp(mean NLL). A validation
  loss of 0.03 means a per-token perplexity of ~1.03: the model is almost certain of each JSON token.
- Low loss ≠ correct extraction. One wrong token ("high" → "low") costs little loss but fails exact match.
  That is why we select checkpoints by validation loss but **report task metrics** (item F1, exact match).
- Other losses you may be asked about: label smoothing (spreads ε of the mass over the vocabulary; we did not
  use it because we want exact copying), DPO/RLHF preference losses (not needed for a deterministic schema).

### 3.6 Backpropagation (what actually moves)
The chain rule gives ∂L/∂θ layer by layer from the output back to the input. With LoRA, the base weights
W are frozen (`requires_grad = False`), so the optimizer state exists only for the adapters, but the
backward pass still flows **through** every layer (activations must be stored and multiplied by Wᵀ),
which is why training costs ~3× a forward pass even though only 1.75% of parameters change. For an adapter
y = Wx + (α/r)·B A x:

  ∂L/∂B = (α/r) · (∂L/∂y) (A x)ᵀ,    ∂L/∂A = (α/r) · Bᵀ (∂L/∂y) xᵀ.

AdamW then updates each adapter parameter with bias-corrected moment estimates
m ← β₁m + (1−β₁)g, v ← β₂v + (1−β₂)g², θ ← θ − η·m̂/(√v̂ + ε) − ηλθ. We clip the global gradient norm
at 1.0 (logged per step) and use linear warm-up (10 steps) then linear decay.

### 3.7 LoRA as a matrix decomposition
Full fine-tuning learns ΔW ∈ R^{d×k}. LoRA constrains it to rank r:

  W' = W + ΔW,  ΔW = (α/r) · B A,  B ∈ R^{d×r} (initialised to 0),  A ∈ R^{r×k} (random).

B = 0 at the start, so the fine-tuned model *begins exactly at the base model*. Trainable parameters per
matrix: r(d + k) instead of d·k. For Qwen's q_proj (896×896) with r = 16: 16·1,792 = 28,672 vs 802,816 (3.6%).
Summed over q,k,v,o,gate,up,down in 24 layers: **8,798,208 trainable parameters = 1.75% of 503M** (the number
printed by our run). After training, BA can be **merged** into W (`merge_and_unload`), so serving has zero
extra latency; or kept separate so one base model serves many adapters and the adapter can be switched off.
Why low rank works: fine-tuning updates have low "intrinsic dimension" — the task needs to steer existing
features (attend to the metric, copy the sentence, map "rose" + debt to deteriorating), not learn new ones.

### 3.8 Rank and alpha
r sets capacity; α sets the update scale. The effective learning rate of the adapter path scales with α/r,
so the common convention α = 2r keeps the scale fixed when you change r (rsLoRA uses α/√r to keep it stable
for large r). r = 4–16 is typical for narrow tasks; larger r helps when the task needs new knowledge (which
is better delivered by RAG). We used r = 16, α = 32, dropout 0.05, all linear layers; the adapter file is 35 MB.

### 3.9 Quantization and QLoRA
Quantization stores weights with fewer bits. Affine int8: q = round(x/s) + z, x̂ = s(q − z), error ≤ s/2.
**NF4** (QLoRA) uses 16 levels placed at quantiles of a standard normal (weights are roughly normal), with
a per-block (64 weights) absmax scale; **double quantization** also quantizes those scales. In QLoRA the
4-bit base is frozen and de-quantized on the fly for each matmul; gradients flow through it into fp32 LoRA
adapters. Memory: fp32 weights 494M × 4 B ≈ 2.0 GB; NF4 ≈ 0.25 GB for quantized matrices plus unquantized
embeddings/norms — we measured a 451 MB footprint. QLoRA trades compute (de-quantization) and a small
accuracy risk for memory: on a GPU it lets a 7–70B model fit; on our CPU with a 0.5B model memory was not
the constraint, so it is a **measured feasibility comparison**, not a necessity. Inference-time options we
benchmark: merged fp32, unmerged adapter, int8 dynamic quantization of Linear layers (`torch.ao`), QLoRA.

### 3.10 Catastrophic forgetting
Gradient descent on one task moves shared weights in directions that can damage unrelated abilities. Our
symptom to look for: a general question answered with `{"issuer": …, "risks": …}`. We measure it with 30
general questions and general-text perplexity, base vs fine-tuned. Mitigations: LoRA (small, separable
update — disable the adapter and the base is back), low learning rate and few epochs, mixing general
instruction data into training ("replay"), KL penalty to the base model, and serving the fine-tuned model
only for its task (routing).

### 3.11 Overfitting
Signs: training loss → 0 while validation loss rises; large gap between training-sample and test metrics;
failures on new phrasings. v1 showed it (train loss 0.0002, validation loss rising in epoch 2). Controls in
v2: template-disjoint, issuer-disjoint and distractor-disjoint splits; near-duplicate filter; checkpoint
selection by validation loss (early stopping); a training-sample evaluation to measure the memorisation gap;
and a real-text test set from a different distribution, which is the honest test of generalisation.

### 3.12 RAG versus fine-tuning, and when to combine them
| Need | Prefer |
|---|---|
| New or changing facts (filings, prices, positions); citations; entitlements; audit trail | RAG |
| A behaviour/format the base model cannot follow reliably (schema, rules, style, label taxonomy) | Fine-tuning |
| Lower serving cost: a small fine-tuned model replacing a large prompted one | Fine-tuning |
| Data that must not be baked into weights (confidential, revocable, permissioned) | RAG |
Combine them when the task needs both: retrieval selects permitted, current passages (knowledge, access
control); the fine-tuned model applies the behaviour (extraction) to each passage; the verifier grounds
the output. That is the `ft_lora_rag` system. The combination inherits both failure modes: if retrieval
misses the passage, extraction cannot recover it — which is why we report retrieval hit rate separately.

---------------------------------------------------------------------------------------------------
## Part 4 — Alternatives we considered
Full fine-tuning (494M parameters; ~4× the memory, no separable adapter); prompt tuning / prefix tuning
(fewer parameters, usually weaker on small models); larger base models (Qwen2.5-1.5B/3B: better prompting
baseline but 3–6× slower on CPU; note Qwen2.5-3B has a different licence); constrained decoding with a JSON
grammar (guarantees syntax, not content — complementary); classical pipeline (sentence classifier + regex
for numbers — strong for values, weak for direction reasoning); hosted frontier models (excluded: local-only
scope, no API keys, data residency).

## Part 5 — How we evaluate
Item-level precision / recall / F1 (a predicted risk matches a gold risk if the category agrees and evidence
token-F1 ≥ 0.5, one-to-one greedy matching); F1 with all fields correct; exact match per passage (all items,
categories, directions, severities and evidence); JSON and schema validity (`jsonschema`, enums enforced);
extraction accuracy (gold items recovered with category, direction and severity right); groundedness
(evidence present in the source and every quoted number present); hallucination rate (1 − groundedness);
false-risk rate on passages that contain no risk; generalisation (synthetic unseen templates vs real 10-K
text vs training sample); latency, throughput, memory; cost (CPU time × an illustrative price).

## Part 6 — Failure modes to expect
Schema drift (extra keys, wrong enum spelling); copying the header instead of the sentence; merging two
risks into one; extracting boilerplate; numeric hallucination (a figure not in the text); direction errors
when the verb is neutral ("rose" on a cost vs a revenue line); severity errors where a percentage must be
computed; domain-shift failures on long, legalistic 10-K sentences; retrieval misses in RAG mode.

## Part 7 — Actual results
Full tables: `docs/FINETUNING_EXPERIMENT_REPORT.md` §3 (rendered from `artifacts/finetune/v2/results_v2.json`).
What to remember, and what each number teaches:

| Observation (measured) | Concept it illustrates |
|---|---|
| Val loss 0.950 → 0.104 at step 70, then rising while train loss → 0.001 | Overfitting; early stopping by checkpoint selection |
| F1 0.93 train sample → 0.73 unseen synthetic → 0.40 real 10-K | Generalisation gap; distribution shift from template data |
| Prompted 0.5 B model: F1 ≤ 0.08; fine-tuned: 0.73 | Fine-tuning teaches *format and task*, which a small model cannot follow from instructions alone |
| Few-shot made schema validity *worse* (0.23 / 0.07) | Small models copy demonstrations, including their values |
| All real-text hallucinations quote real evidence but add a number or off-schema category | Why grounding checks are the key control |
| General QA 0.833 → 0.867, perplexity 16.0 → 18.1 | Little catastrophic forgetting with LoRA (frozen base, low rank) |
| QLoRA: same real F1 (0.400 vs 0.396), 8.3 vs 9.7 GB peak RAM, slower on CPU | 4-bit NF4 weights preserve quality; de-quantisation costs speed without GPU kernels |
| int8 dynamic quantisation: F1 0.0 | Quantisation can silently destroy behaviour — always re-evaluate after compressing |
| RAG mode recall 0.12 vs 0.43 with correct passage | Combining RAG and fine-tuning only helps if retrieval finds the evidence |


## Part 8 — Relevance to financial institutions
Fine-tuned extractors are model-risk objects: they need intended-use statements, data lineage, validation on
data like production, monitoring of hallucination and schema validity, and change control for every new
adapter version (our model card records base revision, data hashes, adapter hash and selected checkpoint).
Generative AI is outside SR 26-2's scope (footnote 3), so in FinIntel the model sits in the GenAI governance
track (inventory GA-004) with its own release gates; grounding checks are the key control because they turn
a free-text generator into something whose every output can be checked against a source.

## Parts 9–10 — Interview questions and answers
See `docs/INTERVIEW_FINETUNING_GENAI.md` (questions with model answers, maths and common mistakes).

## Part 11 — Code to inspect
`schema.match_items` (matching), `schema.score` (all metrics), `train_v2.answer_loss` (loss only at answer
positions — also an OOM fix), `train_v2.train` (accumulation, clipping, schedule, checkpoints, resume),
`eval_v2.JsonClosed` (stop decoding when the JSON closes), `eval_v2.run_rag`, `extractor.postprocess`.

## Part 12 — Do it yourself
1. Change `--rank 4` and retrain (`python -m finintel.finetune.train_v2 --rank 4 --run-name lora_r4`); compare
   real-text item F1. Prediction to test: little change on synthetic, possibly lower on real text.
2. Remove prompt masking (set labels = input ids) and compare validation task metrics.
3. Add 100 general instruction examples to training and re-run the forgetting probe.
4. Annotate 20 more real passages yourself using `docs/finetune/ANNOTATION_GUIDELINES.md`, then measure your
   agreement with the existing labels (Cohen's κ on category, exact agreement on evidence) before trusting any
   real-text metric to two decimals.
