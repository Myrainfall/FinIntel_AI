# Learning module 05 — LoRA fine-tuning for structured risk extraction (Module C)

## 1. What was implemented
A synthetic dataset (400 train / 59 validation / 80 test) of analyst-style paragraphs, each with one credit-risk
sentence among distractors, labelled with issuer, risk category, severity, financial driver, direction and an exact
evidence quote. LoRA supervised fine-tuning of Qwen2.5-0.5B-Instruct (Apache-2.0) on CPU, and a three-way comparison:
(1) base model + minimal prompt, (2) base model + engineered prompt (schema, allowed values, rules, two examples),
(3) fine-tuned model + the same minimal prompt as (1).

## 2. Why
Structured extraction from documents is a common, measurable fine-tuning use case in asset management (research
tagging, covenant/risk extraction). LoRA makes it feasible without a GPU, and the three-way design answers the
question interviewers actually ask: *was fine-tuning necessary, or would prompting do?*

## 3. How it works
- **LoRA:** freeze pretrained weight `W ∈ R^{d×k}`; learn `ΔW = B·A` with `B ∈ R^{d×r}`, `A ∈ R^{r×k}`, rank r=16;
  forward pass `h = Wx + (α/r)·BAx` with α=32. Applied to q/k/v/o and MLP gate/up/down projections →
  8.8M trainable parameters = **1.75%** of 503M.
- **Loss:** causal-LM cross-entropy on the answer tokens only (prompt tokens masked with −100).
- **Optimisation:** AdamW, lr 2e-4 with linear decay, effective batch 4 (gradient accumulation), 2 epochs, seed 13.
- **Leakage controls:** template families disjoint across splits (train templates never appear in test), issuer
  names disjoint, and a near-duplicate filter (Jaccard ≥ 0.6 on word 5-gram shingles) — removed 1 validation item.

## 4. Alternatives
Prompt engineering / few-shot only; constrained decoding with a JSON grammar (guarantees valid JSON without training);
QLoRA (4-bit base; needs CUDA); full fine-tuning; a larger model; classic NER/classification pipelines; hosted
fine-tuning APIs.

## 5. How it is evaluated
Held-out test (80 examples, unseen templates and issuers): JSON validity; exact-match accuracy per field after
normalisation; evidence token-F1; all-fields-exact; macro field accuracy; seconds per example.

## 6. What can go wrong
Template memorisation (mitigated by disjoint templates); exact-match scoring penalising correct paraphrases (the
`financial_driver` field); overfitting (validation loss rose slightly in epoch 2); synthetic-to-real gap; a weak
baseline making fine-tuning look better than it is (the minimal-prompt base model invents its own schema).

## 7. What the experiment actually showed (`artifacts/finetune/results.json`)

| Metric | Base, minimal | Base, engineered | LoRA, minimal |
|---|---|---|---|
| JSON valid | 0.950 | 1.000 | 0.975 |
| Issuer | 0.000 | 1.000 | 0.975 |
| Risk category | 0.000 | 0.450 | 0.688 |
| Severity | 0.000 | 0.675 | 0.975 |
| Financial driver (exact) | 0.000 | 0.425 | 0.487 |
| Direction | 0.000 | 0.613 | 0.975 |
| Evidence token-F1 | 0.000 | 0.683 | 0.968 |
| All fields exact | 0.000 | 0.062 | 0.312 |
| **Macro field accuracy** | **0.000** | **0.610** | **0.844** |
| Seconds / example (CPU) | 2.56 | 4.68 | 4.65 |

Training: 51 min on 4 CPU cores; validation loss 1.240 → 0.0775 (epoch 1) → 0.0802 (epoch 2). Run 1 was killed by a
container restart; run 2 reproduced identical training losses at every logged step (deterministic seed).

Interpretation:
- Fine-tuning beat the engineered prompt by **+23 points** macro accuracy and **5×** on all-fields-exact, with a
  much shorter prompt.
- The base model's zeros are a **schema-compliance failure**, not zero comprehension — the meaningful baseline is
  the engineered prompt.
- Biggest gains on fields with learnable conventions (severity cue words, direction, exact evidence copying);
  smallest on open-vocabulary `financial_driver` (e.g. "regulatory penalties" vs gold "fines" — arguably correct but
  scored wrong) and `risk_category` for unseen phrasings.
- Epoch 2 did not improve validation loss → early stopping after epoch 1 would be the cheaper choice.
- **External validity is low:** synthetic templates with explicit cue words are far easier than real 10-K language.

## 8. Relevance
Shows the decision process a model-risk-aware team needs: a fair baseline, held-out generalisation tests, leakage
controls and honest scoring before claiming fine-tuning value. The fine-tuned model is inventoried as GA-004
(generative → outside SR 26-2, governed by AI evaluation) and is *not approved for production*.

## 9–10. Interview questions with model answers
1. **When fine-tune vs prompt?** When the output format/conventions are stable and repeated at volume, prompts get
   long/expensive, or prompting plateaus; here prompting reached 0.61, fine-tuning 0.84.
2. **What does LoRA rank control?** Capacity of the update ΔW=BA; higher r = more expressive and more parameters;
   r=16 trained 1.75% of weights.
3. **Why mask the prompt tokens in the loss?** So the model learns to produce answers, not to re-predict the input;
   it also stops long prompts dominating the gradient.
4. **How did you prevent leakage?** Disjoint templates and issuers across splits plus near-duplicate filtering.
5. **Your base model scored 0 — is that fair?** No; it reflects schema non-compliance, so I compared against an
   engineered prompt; constrained decoding would be another fair baseline.
6. **Signs of overfitting?** Validation loss rose in epoch 2 while training loss fell to ~0.0002.
7. **Why exact match for financial driver?** Simple and strict; it under-credits paraphrases. Better: synonym lists,
   embedding similarity or human/LLM adjudication.
8. **QLoRA vs LoRA?** QLoRA quantises the frozen base to 4-bit to save GPU memory; on CPU without CUDA kernels it
   isn't practical, so plain LoRA in fp32.
9. **Would this work on real filings?** Unknown; needs a human-labelled real-text test set before any claim.
10. **How would you govern this model?** Inventory as generative AI, evaluation gates (field accuracy, evidence
    faithfulness), human review, change control on retraining data, monitoring for schema drift.

## 11. Code to inspect
`finintel/finetune/dataset.py` (TEMPLATE_SPLIT, shingles/jaccard, build) · `finintel/finetune/lora.py` (train,
build_messages, ENGINEERED_PROMPT, score, evaluate) · `data/finetune/dataset_card.json` · `tests/test_finetune_data.py`.

## 12. DIY experiment
Set `epochs=1` in `lora.train()` and rerun `make finetune`. Compare test macro accuracy with the 2-epoch result to
test whether early stopping would have been enough.
