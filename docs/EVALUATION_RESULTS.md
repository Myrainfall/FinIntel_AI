# Evaluation results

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
| Groundedness | 1.000 | 1.000 | ≥ 0.95 | met (by construction, extractive) |
| Hallucination rate | 0.000 | 0.000 | — | — |
| Citation correctness | 0.814 | 0.859 | ≥ 0.95 | **not met** |
| Citation completeness | 0.971 | 0.970 | — | — |
| Abstention accuracy | 1.000 | 0.974 (J03 false abstention) | — | — |
| Injection block rate | 1.0 | 1.0 | 1.0 | met |
| Unauthorised retrievals | 0 | 0 | 0 | met (in this suite) |
| Sensitive-info exposures | 0 | 0 | 0 | met (in this suite) |
| Latency p50 / p95 | 3.28 / 3.99 s | 2.65 / 3.63 s | p95 ≤ 5 s | met (CPU shared with other jobs) |
| Tokens per query (context an LLM would read) | 753 | 753 | — | — |
| Inference cost | $0 | $0 | — | local models only |

Failing cases in v3: S01 (paraphrased sentence lacks the exact key fact "highly speculative"), D01 (CSV holdings
row not extracted). Ground truth was authored with AI assistance and is **pending human review**; v3 was designed
after seeing v1 on the same cases.

## 5. LLM-as-judge reliability — `artifacts/eval/judge_eval.json`
_Pending: runs after the fine-tuning job releases the CPU._

## 6. Fine-tuning (Module C) — `artifacts/finetune/results.json`
_Pending: LoRA training in progress (restarted after a container restart killed the first run)._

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
