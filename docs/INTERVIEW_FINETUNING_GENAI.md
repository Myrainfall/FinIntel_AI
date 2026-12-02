# Interview guide — LLM fine-tuning and GenAI evaluation (45 questions)

Grounded in the v2 risk-extraction experiment in this repository. Where a question cites a number, the
number comes from `docs/FINETUNING_EXPERIMENT_REPORT.md` / `artifacts/finetune/v2/`. Each answer gives the
core idea, the maths where it matters, an example, and the common mistake interviewers listen for.

## A. Foundations

**1. What is the difference between pretraining, instruction tuning and task fine-tuning?**
Pretraining minimises next-token cross-entropy −Σ log p(x_t|x_<t) on trillions of tokens and produces
general knowledge and language ability. Instruction tuning (plus preference optimisation) teaches the model
to follow requests. Task fine-tuning adapts it to one behaviour with hundreds to thousands of examples. Same
loss family, very different data scale and purpose. *Mistake:* saying fine-tuning "adds knowledge" as its
main use — for changing facts, retrieval is the right tool.

**2. What exactly is supervised fine-tuning (SFT)?**
Continued training on (prompt, target) pairs with cross-entropy on target tokens only:
L = −(1/|A|) Σ_{t∈A} log p(y_t | prompt, y_<t). Prompt positions are masked (label −100 in Hugging Face).
In our run 44% of tokens were prompt. *Mistake:* forgetting the mask, so the model learns to generate inputs.

**3. Why mask the prompt tokens?**
The loss should measure the behaviour you want (producing the JSON), not the ability to reproduce the
passage. Unmasked training wastes capacity, can increase memorisation of training passages, and changes
what the validation loss means.

**4. Walk me through one transformer block of the model you used.**
Qwen2.5-0.5B: x → RMSNorm → grouped-query self-attention (14 query heads, 2 KV heads, head dim 64, RoPE) →
residual add → RMSNorm → SwiGLU MLP 896→4,864→896 → residual add. 24 such blocks, tied input/output
embeddings, vocabulary 151,936. *Mistake:* describing an encoder-decoder or BERT-style model for a chat LLM.

**5. Write the attention formula and explain each term.**
softmax(QKᵀ/√d_k + M)V. QKᵀ scores each query against each key; dividing by √d_k keeps the score variance
≈ 1 so the softmax does not saturate; M is the causal mask (−∞ above the diagonal) so position t cannot see
the future; the weights average the values. Multi-head runs this in parallel subspaces. *Mistake:* forgetting
the scaling or the mask, or claiming attention is O(n) — it is O(n²·d) in sequence length.

**6. What is grouped-query attention and why does it matter in deployment?**
Several query heads share one key/value head (14:2 here). The KV cache — stored keys/values of past tokens
used to generate the next token — shrinks by the group factor (7×), which reduces memory bandwidth, the
bottleneck of autoregressive decoding.

**7. Explain cross-entropy, perplexity and why validation loss is not enough.**
CE = −log p(correct token); perplexity = exp(mean CE). Our selected checkpoint has a per-token perplexity
near 1, yet some passages are still wrong, because one wrong enum token costs little loss but fails the
item. Select on loss if you must, but decide on task metrics. *Mistake:* reporting only loss curves.

**8. How does backpropagation work when most weights are frozen?**
Gradients still propagate through every frozen layer (∂L/∂x = Wᵀ∂L/∂y) to reach earlier adapters; only the
parameters with requires_grad receive updates and optimizer state. So LoRA saves optimizer memory and
checkpoint size, not the backward computation. For y = Wx + s·BAx: ∂L/∂B = s·g(Ax)ᵀ, ∂L/∂A = s·Bᵀg xᵀ.

**9. Write the AdamW update.**
m ← β₁m + (1−β₁)g; v ← β₂v + (1−β₂)g²; m̂ = m/(1−β₁ᵗ), v̂ = v/(1−β₂ᵗ); θ ← θ − η(m̂/(√v̂+ε) + λθ). Decoupled
weight decay (the λθ term outside the adaptive scaling) distinguishes AdamW from Adam with L2.

## B. LoRA, QLoRA and PEFT

**10. Derive the LoRA parameter count for your model.**
Per matrix r(d_in + d_out). Per layer with r = 16: q,o 16·1,792 = 28,672 each; k,v 16·(896+128) = 16,384
each; gate, up, down 16·(896+4,864) = 92,160 each → 366,592 per layer × 24 = 8,798,208 = 1.75% of 503M.
That matches the count printed by `train_v2`. *Mistake:* computing r·d·k.

**11. Why is B initialised to zero?**
So ΔW = BA = 0 at step 0 and the fine-tuned model starts exactly at the base model; training then moves away
only as far as the data requires. A is random so gradients for B are non-zero from the first step.

**12. What do rank r and alpha do?**
r is capacity; α scales the update by α/r. With α = 2r the effective step size stays roughly constant as r
changes, so you can tune r without retuning the learning rate (rsLoRA uses α/√r for large r). Narrow
format tasks need small r; if a larger r keeps helping, the task probably needs knowledge (consider RAG).

**13. Which modules would you adapt and why?**
All linear projections (q,k,v,o and the MLP) give the best quality per parameter for most tasks; attention-
only adapters are cheaper but weaker for tasks that change the output vocabulary distribution (like a
schema). The MLP holds most of the parameters and much of the "knowledge-like" mapping.

**14. Merged versus unmerged adapters — trade-offs?**
Merged (W + s·BA): no extra latency, one artefact per task, cannot switch off. Unmerged: an extra small
matmul per layer (we measured the latency difference), but one base model can host many adapters and
the adapter can be disabled for rollback or to recover base behaviour.

**15. Explain NF4 and double quantization.**
NF4 places 16 code values at quantiles of N(0,1), so normally distributed weights use the levels evenly;
each block of 64 weights stores an absmax scale; double quantization quantizes those scales (8-bit, block 256),
saving ~0.37 bits/parameter. De-quantization happens on the fly per matmul.

**16. What is QLoRA and when is it appropriate?**
Freeze the base in 4-bit NF4, train fp16/fp32 LoRA adapters through it. Appropriate when GPU memory is the
binding constraint (e.g. fine-tuning 7–70B models on one GPU). On our CPU with a 0.5B model memory was not
binding, so QLoRA was a measured feasibility comparison: we report its footprint (451 MB vs ~2 GB of
parameters), step time and quality. *Mistake:* claiming QLoRA is always faster — de-quantization adds compute.

**17. How does int8 dynamic quantization differ from QLoRA?**
It is inference-only: weights stored as int8 with per-tensor/channel scales; activations quantized on the
fly per batch; matmuls in int8 kernels. No training through it. We applied it after merging the adapter and
measured speed and accuracy against the fp32 merged model.

**18. What is PEFT beyond LoRA?**
Prefix/prompt tuning (learn virtual tokens), adapters (small bottleneck MLPs between layers), IA³ (learned
rescaling vectors), DoRA (magnitude/direction decomposition of LoRA). LoRA dominates because it merges and
adds no inference latency.

## C. Data, splits and training practice

**19. How did you prevent leakage between training and test data?**
Template families disjoint across splits (per category: 4 train, 1 validation, 1 test change templates;
exposure templates 1/1/1), disjoint issuer-name pools, disjoint distractor sentences, exact de-duplication and
a 5-gram Jaccard near-duplicate filter (validation/test vs train ≥ 0.6 removed), and a real 10-K test set
never used for training or selection. *Mistake:* random row-level splitting of templated data, which tests
memorisation of templates.

**20. Why write annotation guidelines for a synthetic dataset?**
The generator implements the guidelines mechanically, the real test set is hand-annotated against the same
guidelines, and reviewers need them to adjudicate disagreements. Without them, real-text scores measure the
gap between two unwritten conventions.

**21. How do you detect overfitting in SFT?**
Train/validation loss divergence, training-sample vs test metric gap, failure on new phrasings, and
validation task metrics falling while loss falls. We log train loss every step and validation loss every 20
steps and keep the best checkpoint by validation loss.

**22. Describe your checkpoint management.**
Every evaluation step saves adapter + optimizer + scheduler + RNG state; retention keeps the best (lowest
validation loss) and the last two; training resumes automatically from the latest checkpoint after a crash
(a container restart killed a v1 run). The final adapter is a copy of the best checkpoint.

**23. How do you version a fine-tuned model?**
Model card: base model id and revision hash, licence, method and full config, data file SHA-256s, selected
checkpoint and its validation loss, adapter file SHA-256s, training time, hardware, intended use and
exclusions. Any change to base, data, config or adapter is a new version through change control.

**24. Why batch with dynamic padding and length bucketing?**
Padding wastes compute; sorting similar lengths into the same micro-batch minimises it while shuffling the
buckets keeps the gradient estimate unbiased enough. We also compute the vocabulary projection only at answer
positions — full 152k-way logits for every token caused an out-of-memory error at micro-batch 4.

**25. Gradient accumulation — what must you get right?**
The effective batch is micro-batch × accumulation steps; the loss must be normalised so the accumulated
gradient equals the gradient of the mean over all tokens in the group (we scale by token counts), and the
scheduler/clipping happen once per optimizer step, not per micro-batch.

## D. Evaluation

**26. Why is exact match not enough, and why is token-level accuracy not enough?**
Exact match per passage is strict and saturates at zero for multi-item outputs; field accuracy can be high
while items are missing. Item-level precision/recall/F1 with a matching rule captures both omissions and
inventions; we add F1 with all fields correct and exact match for the strict view.

**27. How did you match predicted items to gold items?**
Same category and evidence token-F1 ≥ 0.5, greedy one-to-one by F1. A span-only variant ignores category to
separate "found the sentence" from "classified it". The threshold is a design choice, stated in the report.

**28. How do you measure groundedness and hallucination for extraction?**
An item is grounded if its evidence appears (≥ 90% token containment) in the source and every number it
quotes appears in the source. Hallucination rate = ungrounded / all predicted items. Plus the false-risk
rate on passages that contain no risk. These checks are deterministic, so they can run in production.

**29. What is JSON schema validity and why measure it separately from parse rate?**
Parse rate: the output contains a valid JSON object. Schema validity: it has exactly the required keys, the
right types and allowed enum values. A model can emit perfectly parseable JSON with `"severity": "severe"`.

**30. How do you measure generalisation?**
Three tiers: training sample (memorisation), synthetic test with unseen templates and issuers (phrasing
generalisation), real 10-K passages (domain shift). The gap between tiers is the result; a model that is
great on tier 2 and poor on tier 3 has learned the generator, not the task.

**31. How did you make the comparison between systems fair?**
Same test sets, same decoding (greedy, stop when the JSON closes), same max tokens, same scorer; the
fine-tuned and minimal-prompt base model see the identical prompt; the engineered prompt and few-shot
demonstrations were fixed before looking at test outputs; the decision rule was written before evaluation.

**32. What is the risk of evaluating with an LLM judge here?**
Unnecessary — the targets are structured, so deterministic metrics are exact. LLM judges add order and
verbosity bias (we measured 75% order consistency for a small judge in round 1) and cost.

**33. How do you measure latency and cost honestly on CPU?**
Separate single-request latency (batch 1, p50/p95) from batched throughput; report tokens in and out,
memory, and convert CPU time to money with an explicitly illustrative price. Few-shot prompts cost more
because prefill grows with the demonstrations — that is a real serving cost, not a rounding error.

**34. What are the limitations of your real-text test set?**
42 passages, one AI-assisted annotator, no inter-annotator agreement, guideline ambiguities listed in
§6 of the guidelines. Differences under ~0.05 F1 are within noise. It needs human review before any
headline claim.

## E. Decisions, RAG and governance

**35. When would you fine-tune instead of prompting?**
When the behaviour is stable, measurable and poorly followed by the affordable model, you have (or can
generate) labelled data, and the volume makes per-request prompt cost or latency matter. Prove it against a
strong prompt-engineered and few-shot baseline, not a straw man.

**36. When is RAG the right answer instead?**
When the model must know facts that change, are permissioned or must be cited — filings, positions, prices.
Fine-tuning bakes data into weights: it cannot be revoked per user, goes stale and cannot cite.

**37. When do you combine RAG and fine-tuning?**
When the task needs current, permissioned context and a specialised behaviour: retrieve (with ACL filtering),
then run the fine-tuned extractor on each passage, then verify. The pipeline's recall is bounded by retrieval
recall, so measure both.

**38. What is catastrophic forgetting and how did you test for it?**
Loss of general ability after task training. We ran 30 general questions and measured general-text
perplexity, base vs fine-tuned, and counted answers that came back in the risk JSON schema. Mitigation in
serving: route only extraction requests to the adapter, or keep it unmerged and disable it otherwise.

**39. How would you mitigate forgetting if the model had to stay general?**
Mix general instruction data into training (replay), lower learning rate/fewer epochs, smaller rank, KL
regularisation to the base model's outputs, or multi-adapter routing.

**40. How would you govern this model in a bank or asset manager?**
Inventory record (GA-004) with owner, intended use and exclusions; data lineage and model card; validation on
production-like real text with human-reviewed labels; release gates on schema validity, hallucination and
real-text F1; monitoring of those metrics on samples; change control for each adapter version; grounding
checks as a runtime control. Generative AI is outside SR 26-2 (footnote 3), so it sits under the firm's GenAI
policy, but the same principles (conceptual soundness, outcomes analysis, effective challenge) apply.

**41. What would make you roll back an adapter?**
Release-gate breach on monitoring samples (schema validity or hallucination), a drift in input distribution
(new filing formats), user-reported errors above tolerance, or a base-model change. Rollback is cheap because
the adapter is versioned and separable.

**42. How would you scale this beyond a 0.5B CPU experiment?**
GPU training with QLoRA on a 7–8B model, human-annotated real data (with agreement measurement), constrained
JSON decoding, a larger real-text test set stratified by filing section, and A/B evaluation against a hosted
model on cost and accuracy.

**43. Your fine-tuned model scores much higher on synthetic test than on real text. What do you conclude?**
It learned the generator's distribution. Next steps: annotate real training data, diversify templates using
real sentence structures, and weight decisions on the real-text set. Do not report the synthetic number as
the headline.

**44. Constrained decoding versus fine-tuning for JSON?**
Grammar-constrained decoding guarantees syntactic validity and enum membership at decode time, cheaply,
for any model; it does not improve the content (which sentence, which severity). They are complementary;
constrained decoding would remove our schema-validity failures but not our extraction errors.

**45. What is the single most important control for an extraction LLM in production?**
Deterministic grounding of every output against its source (evidence and numbers), with ungrounded items
withheld and logged. It converts a model that can hallucinate into one whose displayed outputs are
checkable, and it produces the monitoring metric for free.
