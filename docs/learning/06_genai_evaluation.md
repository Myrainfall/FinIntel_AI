# Learning module 06 — GenAI evaluation and AI governance (Module E)

## 1. What was implemented
A separate governance track for generative AI (outside SR 26-2 per footnote 3): an evaluation harness with retrieval
metrics (Recall@K, Precision@K, MRR, nDCG), answer metrics (correctness, groundedness/faithfulness, hallucination
rate, citation correctness/completeness, abstention accuracy), security metrics (injection block rate, unauthorised
retrieval checked independently of the ACL code, PII exposure), operational metrics (latency, tokens, cost), release
gates in config, and an experiment that measures the reliability of an LLM judge and of the deterministic checker.

## 2. Why
LLM systems fail silently and fluently; you can't validate them by inspecting code. The validation mindset from MRM
— benchmarks, outcome analysis, effective challenge, documented limitations — carries over, but the metrics differ.
Crucially, **the evaluator itself must be validated**: a judge or checker with unknown error rates produces
unknown-quality scores.

## 3. How it works
- Retrieval: `Recall@K = |relevant ∩ top-K| / |relevant|`; `MRR = mean(1/rank_first_relevant)`;
  `nDCG@K = Σ rel_i/log₂(i+1) / IDCG` with one gain per relevant *unit* (bug fixed: per-chunk gain gave nDCG > 1).
- Correctness: all labelled key facts present. Citation correctness: cited passages that are labelled relevant.
- Groundedness checker v2: ≥ 80% content-token containment **and** exact match of every number/amount/%/T+n.
- Judge experiment: 22 true claims copied from sources + 18 with one fact perturbed (number scaled, T+1→T+3,
  Positive↔Negative, increase↔decrease, entity swap) → labels known by construction. Each judged twice
  (context-first, claim-first).

## 4. Alternatives
Human expert review (gold standard, expensive); NLI/entailment models for claim verification; larger judge models
with rubric prompts; pairwise preference judging; RAGAS-style frameworks; red-teaming suites for injection.

## 5. How it is evaluated
Ground truth: 44 cases authored with AI assistance, pending human review. Thresholds fixed in
`config/release_gates.yaml` before results; `python -m finintel.mlops.monitoring` exits non-zero on any failure.

## 6. What can go wrong (observed)
- Evaluation-harness bugs (nDCG > 1).
- A metric that cannot fail: token-overlap groundedness had **TNR 0.0** on perturbed claims.
- Judge position bias: verdicts changed with prompt order 25% of the time.
- Overfitting the system to a visible evaluation set (answer composer v2/v3 designed after seeing v1).
- Saturated benchmarks (Recall@5 = 1.0 for most methods) that can't discriminate.
- Latency measured under CPU contention (3.6 s p95) vs uncontended (0.57 s) — measurement conditions matter.

## 7. What the experiments actually showed
End-to-end (v3, 44 cases): correctness 0.939; groundedness 1.0 (strict checker); citation correctness 0.859
(**gate fails**); abstention accuracy 0.974; injection block 1.0; unauthorised retrievals 0; PII exposures 0;
latency p50 0.30 s / p95 0.57 s (uncontended); $0 inference cost (local models). Release gate: 10/11 pass.

Judge reliability (`artifacts/eval/judge_eval.json`, 40 claims):

| Evaluator | Accuracy | TPR (accepts true) | TNR (catches false) | Notes |
|---|---|---|---|---|
| Qwen-0.5B judge, context first | 0.975 | 1.000 | 0.944 | |
| Qwen-0.5B judge, claim first | 0.725 | — | — | order consistency only 0.75 |
| Deterministic v1 (overlap only) | 0.550 | 1.000 | **0.000** | blind to fact swaps |
| Deterministic v2 (+ exact numbers) | 0.800 | 1.000 | 0.556 | misses polarity/entity swaps |

Lessons: deterministic checks are reliable for numbers but blind to meaning; the small judge catches meaning
changes but is order-sensitive. Use both, randomise/average order, and calibrate any judge against human labels on
your own data before trusting its scores. The perturbations here are synthetic and easier than real hallucinations.

## 8. Relevance
For a bank or asset manager this is the core of AI governance for GenAI: evidence that answers are grounded and
cited, that entitlements hold, that the system abstains, and that the evaluation method itself has been challenged.
It mirrors SR 26-2 thinking (effective challenge, outcomes analysis) without claiming SR 26-2 applies to GenAI.

## 9–10. Interview questions with model answers
1. **How do you measure hallucination?** Sentence-level support against retrieved context with a validated checker;
   I found my first checker could not detect fact swaps (TNR 0) and fixed it with exact numeric matching.
2. **Can you trust an LLM judge?** Only after measuring it: accuracy, TNR, order consistency; mine flipped 25% of
   verdicts with prompt order.
3. **What is citation correctness vs completeness?** Correctness: cited sources that truly support the answer;
   completeness: required sources that were cited. Mine: 0.859 / 0.970.
4. **Your gate fails — what now?** Keep it failing; diagnose (over-citation, coarse labels); build a held-out set;
   fix without tuning to the visible cases; re-run.
5. **How do you test access control in RAG?** Probe questions targeting restricted documents per role, and an
   independent check of every retrieved citation's entitlement — 0 failures in the suite (not proof of absence).
6. **What does "0 failures" mean statistically?** With n tests and 0 failures, the 95% upper bound on the failure
   rate is ≈ 3/n (rule of three) — e.g. ~7% for 44 cases; more tests are needed for strong claims.
7. **Why separate GenAI governance from SR 26-2?** Footnote 3 excludes generative/agentic AI; but the principles
   (purpose, testing, challenge, monitoring) are borrowed.
8. **Latency target?** p95 ≤ 5 s set for interactive use; measured 0.57 s uncontended, 3.6 s under contention.
9. **How do you avoid overfitting to the eval set?** Freeze thresholds before results, keep a held-out set, version
   the ground truth, record every iteration (v1/v2/v3 are all kept).
10. **What is abstention accuracy and why does it matter?** Correct refusals on unanswerable questions plus correct
    answers on answerable ones; it prevents confident fabrication when evidence is missing.

## 11. Code to inspect
`finintel/genai_eval/rag_eval.py` (supported, e2e_eval, retrieval_eval, ndcg) · `finintel/genai_eval/judge.py` ·
`finintel/mlops/monitoring.py::release_gate` · `config/release_gates.yaml` · `artifacts/eval/*.json`.

## 12. DIY experiment
In `judge.py`, change `perturb()` to produce subtler changes (e.g. "quarterly" → "monthly") and rerun
`python -m finintel.genai_eval.judge`. Watch which evaluator's TNR drops first.
