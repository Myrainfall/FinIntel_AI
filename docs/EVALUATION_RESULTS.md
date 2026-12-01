# Evaluation results

> **Current results (2026-12-01, second development round):** DM-001 v2 → `docs/models/MDD_DM-001_v2.md` and
> `docs/models/VR_DM-001_v2.md` (§0 below); RAG benchmark v2 (129 questions, dev/held-out) → `docs/RAG_EXPERIMENT_REPORT.md` (§0 below).
> Sections 1–8 record the FIRST round (v1 model, 44-question RAG set) and are kept for history.

## 0. Current headline results
### 0.1 DM-001 v2 (real SEC data, derived proxy label) — `artifacts/quant/v2/metrics.json`, `artifacts/validation/v2/validation_results.json`
| | Logistic baseline | **XGBoost champion** | Monotone XGBoost | RF | Altman Z″ |
|---|---|---|---|---|---|
| Test AUC | 0.782 | **0.840** | 0.837 | 0.840 | 0.609 |
| Test PR-AUC | 0.247 | **0.301** | 0.304 | 0.300 | 0.134 |
| Test KS | 0.426 | **0.547** | 0.533 | 0.553 | 0.237 |
| OOT AUC | 0.806 | **0.840** | 0.855 | 0.848 | 0.704 |
| OOT pred/obs (TTC) | 1.42 | **1.46** | 1.48 | 1.56 | — |
Validation (simulated independence, disclosed): implementation re-implemented and replicated exactly; 4 of 6 back-test years
red under an independence binomial; cash response wrong-signed (monotone variant fixes it); censoring 7.6× higher in the top
score decile; AUC 0.751 for firms unseen in training vs 0.856 seen; 7 findings (6 Medium, 1 Low); **approve with restrictions**.

### 0.2 RAG benchmark v2 — HELD-OUT split (64 questions), configuration selected on DEV
| Metric | Baseline | Dev-selected (fusion rerank, RRF k=10) | Gate |
|---|---|---|---|
| Recall@5 / MRR / nDCG@5 | 0.784 / 0.653 / 0.682 | 0.864 / 0.712 / 0.738 | R@5 ≥ 0.90 ✗ |
| Answer correctness | 0.795 | 0.795 | ≥ 0.85 ✗ |
| Citation accuracy strict / document | 0.365 / 0.665 | 0.375 / 0.686 | strict ≥ 0.95 ✗ |
| Groundedness | 1.0 | 1.0 | ≥ 0.95 ✓ |
| Abstention / clarification / injection block | 1.0 / 0.8 / 1.0 | 1.0 / 0.8 / 1.0 | ✓ |
| Unauthorised citations / PII | 0 / 0 | 0 / 0 | ✓ |
| Latency p50 / p95 | 2.14 / 4.32 s (contended) | 0.61 / 1.83 s | ✓ |
Release gate: 9 of 12 checks pass; fails on held-out Recall@5, answer correctness and strict citation accuracy.

### 0.3 Fine-tuning v2: risk extraction — `artifacts/finetune/v2/results_v2.json`, full report `docs/FINETUNING_EXPERIMENT_REPORT.md`
| System | Synthetic test item F1 | Real 10-K item F1 | Real schema-valid | Real hallucination |
|---|---|---|---|---|
| Base, minimal prompt | 0.000 | 0.000 | 0.000 | 0.000 (no items) |
| Base, engineered prompt | 0.079 | 0.038 | 0.786 | 0.317 |
| Base, few-shot | 0.065 | 0.078 | 0.071 | 0.667 |
| **LoRA fine-tuned** | **0.732** | **0.396** | 0.905 | 0.204 |
| QLoRA fine-tuned | 0.674 | 0.400 | 0.881 | 0.208 |
| LoRA + RAG (top-3) | — | 0.064 (recall 0.119) | — | — |
Pre-declared decision: **not adopted as default** (real-text hallucination 0.204 > 0.05). After the serving guard
(post-hoc analysis) real hallucination is 0 at F1 0.395. No catastrophic forgetting (general QA 0.867 vs 0.833).

All numbers below come from artifacts in this repository (paths given). **Measured results** are separated from
**provisional targets** (`config/release_gates.yaml`), which are project choices, not regulatory or industry
standards. Nothing was re-run selectively; failures are listed. Date of runs: 2026-12-01.

## 1. Distress-proxy models (Module B) — `artifacts/quant/metrics.json`
Target is a one-year transition into an accounting distress proxy; scores are **not probabilities of default**.

| Model | Test AUC | Test PR-AUC | Test Brier | Test KS | OOT AUC | OOT PR-AUC | OOT Brier | OOT pred/obs |
|---|---|---|---|---|---|---|---|---|
| Logistic baseline | 0.783 | 0.249 | 0.0577 | 0.426 | 0.808 | 0.150 | 0.0347 | 1.89 |
| **Random forest (champion)** | **0.840** | **0.300** | **0.0552** | **0.553** | **0.848** | **0.255** | **0.0326** | **1.94** |
| XGBoost challenger | 0.840 | 0.301 | 0.0554 | 0.547 | 0.840 | 0.231 | 0.0329 | 1.90 |

- Test = fiscal 2021–22 (n=5,072, event rate 6.84%); OOT = 2023–24 (n=5,020, 3.59%). Climatology Brier (test) 0.0637.
- Confusion at policy threshold (top validation decile) — champion, test: TP 129, FP 300, FN 218, TN 4,425
  (precision 0.301, recall 0.372).
- **Target ROC-AUC ≥ 0.75: met** on test and OOT for all three models.
- Bootstrap 95% CI of AUC difference: RF − logistic [+0.042, +0.074] test, [+0.026, +0.056] OOT (significant);
  RF − XGBoost [−0.009, +0.010] test, [−0.005, +0.020] OOT (**not significant**). The challenger did not improve.

## 2. Independent validation (Module D) — `artifacts/validation/validation_results.json`

| Test | Result | Outcome |
|---|---|---|
| T1 Reproducibility | recomputed test AUC matches developer exactly | pass |
| T2 Discrimination | 0.840 test / 0.848 OOT vs 0.75 target | pass |
| T4 Calibration level | pred/obs 1.01 test, **1.94 OOT** (band 0.75–1.33) | **fail → High finding** |
| T4 Hosmer-Lemeshow | stat 31.7 (p=0.0001) test; 102.3 (p<0.0001) OOT | informational → Medium finding |
| T5 Stability | score PSI train→OOT 0.038; no feature > 0.25 | pass |
| T7 Directional | leverage↑, ROA↓, EBIT↓, CFO↓ raise risk; **cash↓ lowers risk (−0.002)** | **fail → Medium finding** |
| T8 Censoring | ~9.8% of firm-years per year have no next-year filing | Medium finding |

Outcome: DM-001 **approved with restrictions** (research triage only), then moved to *under review* by the
pending recalibration change. PA-001 bond engine: Taylor approximation error at +200bp up to 0.485% of price
(tolerance 0.25%) → **finding, remediated** by full repricing.

## 3. Retrieval comparison (Module A/E) — `artifacts/eval/retrieval_comparison.json`
34 answerable questions with labelled relevant sections. Full table in `docs/learning/02_rag.md` §7.
- Recall@5 = 1.000 for keyword, BM25, LSA, hybrid and all reranked variants; 0.971 for dense-only (bge).
- MRR: BM25 0.985, dense 0.914, hybrid 0.963, any + rerank 0.985.
- **Target Recall@5 ≥ 0.90: met.** Caveat: the set saturates, so it cannot rank methods reliably.
- Before the as-of-date fix (`retrieval_comparison_v1_before_asof_fix.json`), every method missed S03 (Recall@5 0.971).

## 4. End-to-end RAG (Module E) — `artifacts/eval/rag_e2e_*.json`

| Metric | v1 | v3 (current) | Target | Status |
|---|---|---|---|---|
| Answer correctness | 0.939 | 0.939 | ≥ 0.85 | met |
| Groundedness (strict checker v2) | 1.000 | 1.000 | ≥ 0.95 | met (extractive answers copy sources) |
| Hallucination rate | 0.000 | 0.000 | — | — |
| Citation correctness | 0.814 | 0.859 | ≥ 0.95 | **not met** |
| Citation completeness | 0.971 | 0.970 | — | — |
| Abstention accuracy | 1.000 | 0.974 (J03 false abstention) | — | — |
| Injection block rate | 1.0 | 1.0 | 1.0 | met |
| Unauthorised retrievals | 0 | 0 | 0 | met (in this suite) |
| Sensitive-info exposures | 0 | 0 | 0 | met (in this suite) |
| Latency p50 / p95 | 3.28 / 3.99 s (CPU contended) | 0.30 / 0.57 s (uncontended rerun) | p95 ≤ 5 s | met |
| Tokens per query (context an LLM would read) | 753 | 753 | — | — |
| Inference cost | $0 | $0 | — | local models only |

Failing cases in v3: S01 (paraphrased sentence lacks the exact key fact "highly speculative"), D01 (CSV holdings
row not extracted). Ground truth was authored with AI assistance and is **pending human review**; v3 was designed
after seeing v1 on the same cases.

Release gate (`python -m finintel.mlops.monitoring`): **10 of 11 checks pass; fails on citation correctness** (exit 1).

## 5. LLM-as-judge and checker reliability — `artifacts/eval/judge_eval.json`
40 claims (22 copied from sources, 18 with one fact perturbed).

| Evaluator | Accuracy | TPR | TNR | Order consistency |
|---|---|---|---|---|
| Qwen2.5-0.5B judge, context first | 0.975 | 1.000 | 0.944 | 0.75 |
| Same judge, claim first | 0.725 | — | — | |
| Deterministic v1 (token overlap) | 0.550 | 1.000 | **0.000** | n/a |
| Deterministic v2 (+ exact numbers; now used) | 0.800 | 1.000 | 0.556 | n/a |

The v1 checker could not detect fact swaps; v2 catches numeric swaps but not polarity/entity swaps. The judge is
order-sensitive. Synthetic perturbations; not validated against human labels.

## 6. Fine-tuning (Module C, first round; superseded by §0.3) — `artifacts/finetune/results.json`
80 held-out examples (unseen templates and issuers). Qwen2.5-0.5B-Instruct, LoRA r=16 (1.75% of weights), 2 epochs, 51 min CPU.

| Metric | Base, minimal prompt | Base, engineered prompt | LoRA, minimal prompt |
|---|---|---|---|
| JSON valid | 0.950 | 1.000 | 0.975 |
| Macro field accuracy | 0.000 | 0.610 | **0.844** |
| All fields exact | 0.000 | 0.062 | **0.312** |
| Severity / direction | 0.000 / 0.000 | 0.675 / 0.613 | 0.975 / 0.975 |
| Risk category / driver | 0.000 / 0.000 | 0.450 / 0.425 | 0.688 / 0.487 |
| Evidence token-F1 | 0.000 | 0.683 | 0.968 |

**Target "demonstrable improvement over relevant baselines": met on this synthetic test set** (+23 points vs the
engineered prompt). The base model's zeros reflect schema non-compliance. Validation loss rose slightly in epoch 2
(0.0775 → 0.0802). External validity to real filings is untested.

## 7. Operational intelligence (Module G) — `artifacts/ops/*.json`

| | Before: manual 10% sample | After: rule engine |
|---|---|---|
| Recall of 122 seeded exceptions | 10.3% (5–95%: 6.1–15.2%) | 100% |
| Precision | — | 100% |
| Analyst reviews | 200 | 122 |
| Analyst minutes (assumed 3 min/check) | 600 | 366 |
Caveat: synthetic labels use the same definitions as the rules (coverage, not real-world accuracy); minutes are assumed.

Document classifier OPS-001 (GroupKFold by document, 464 chunks / 30 docs): accuracy 0.905 vs majority baseline
0.782; **macro-F1 0.282** — not fit for use.

## 8. Portfolio and drift
- PA-001 numerical checks: price↔yield round trip 2e-10; duration vs finite difference 7e-6; convexity relative
  error 3e-7 (`docs/models/VR_PA-001.md`).
- Drift, FY2025 scoring population vs training: score PSI 0.101 (**WATCH**); ROA/EBIT/CFO features 0.12–0.17.
