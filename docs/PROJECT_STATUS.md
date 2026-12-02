# Project status

_Last updated 2026-12-01. Scope: local-only (Azure dropped by owner decision, TD-15)._

## Implemented and tested
| Module | Status | Evidence |
|---|---|---|
| A — Enterprise RAG | Done: PDF/DOCX/CSV/MD ingestion, keyword/BM25/dense/hybrid + RRF, cross-encoder rerank, query rewriting, ACL pre-filter, versioning, as-of retrieval, abstention, injection defences, PII redaction, citations | `tests/test_rag.py`, `artifacts/eval/` |
| B — Quant model | Done: SEC XBRL panel, ratios, proxy label, logistic / RF / XGBoost, tuning, class weights, time splits, calibration, SHAP, sensitivity | `artifacts/quant/metrics.json`, `docs/models/MDD_DM-001.md` |
| C — Fine-tuning | Done: leakage-controlled synthetic dataset, LoRA on CPU, three-way comparison (0.000 / 0.610 / 0.844 macro accuracy) | `artifacts/finetune/results.json`, `docs/learning/05_finetuning.md` |
| D — SR 26-2 MRM | Done: inventory (11), tiering, workflow, independent validation, findings, challenge, approvals, change mgmt, retirement, MDD/VR for DM-001 and PA-001, 19-row mapping | `docs/SR_26_2_MAPPING.md`, `tests/test_governance.py` |
| E — AI governance & eval | Done: retrieval comparison, end-to-end metrics, release gates, LLM-judge and checker reliability | `docs/EVALUATION_RESULTS.md`, `docs/learning/06_genai_evaluation.md` |
| F — Portfolio | Done: holdings, weights, concentration, ratings, limits (incl. model-driven L6), duration/convexity/DV01, synthetic vol, full-repricing stress, research alerts | `tests/test_portfolio.py`, `docs/models/VR_PA-001.md` |
| G — Operations | Done: procedure summaries, rule extraction, exception engine, before/after, classifier (negative result), research note and IC memo drafting | `artifacts/ops/` |
| H — MLOps (local) | Done: MLflow, content-hash versioning, registry promote/rollback, drift PSI, release gates, audit chain, CI, Docker | `.github/workflows/ci.yml`, `finintel/mlops/` |
| UI | Done: one app, eight sections, demo RBAC | `finintel/web/static/` |

## Second development round (2026-12-01)
| Area | Status | Evidence |
|---|---|---|
| DM-001 v2 quant development | Done: EDA, missingness, VIF, imbalance, leakage tests, LR vs XGBoost (+monotone, RF, Altman), TTC calibration, SHAP, stress, stability | `docs/models/MDD_DM-001_v2.md` |
| DM-001 v2 validation (simulated) | Done: independent re-implementation, replication, back-test, validator challenger, censoring; approve with restrictions | `docs/models/VR_DM-001_v2.md` |
| SR 26-2 mapping v2 | Done: 21 areas; regulatory expectation vs implementation choice vs app functionality; applicability boundary | `docs/SR_26_2_MAPPING.md`, `docs/SR_26_2_APPLICABILITY.md` |
| RAG v2 | Done: 112-document corpus (30 real 10-Ks), 129-question benchmark, 14 controlled experiments, held-out confirmation, HNSW | `docs/RAG_EXPERIMENT_REPORT.md` |
| Interview material | 55 quant/MRM questions; retrieval mathematics module | `docs/INTERVIEW_QUANT_MRM.md`, `docs/learning/09_*`, `docs/learning/10_*` |

## Third development round (2026-12-01): fine-tuning and GenAI evaluation
| Area | Status | Evidence |
|---|---|---|
| Extraction task + data | Done: 10-category risk schema, annotation guidelines, 560/80/120 synthetic split with disjoint templates/issuers/distractors, dedup, 42-passage real 10-K test set (AI-assisted labels, pending human review) | `data/finetune_v2/`, `docs/finetune/ANNOTATION_GUIDELINES.md` |
| Training | Done and actually run: LoRA r=16 (63 min) and QLoRA NF4 (61 min) on CPU, answer-only loss, loss monitoring, checkpoint retention + resume, model cards with hashes | `artifacts/finetune/v2/*/model_card.json`, `train_log.jsonl` |
| Evaluation | Done: 5 systems × 2 test sets, RAG mode, inference benchmark (merged/unmerged/int8/QLoRA), forgetting probe, costs, pre-declared decision rule | `docs/FINETUNING_EXPERIMENT_REPORT.md`, `artifacts/finetune/v2/decision.json` |
| Integration | Done: `/api/extract` (text and entitlement-filtered RAG mode), Fine-tuning Lab UI, grounding guard, GA-004 v2.0.0 in inventory, release-gate checks | `finintel/finetune/extractor.py`, `tests/test_finetune_v2.py` |
| Teaching + interviews | Done: 12-part module, 45 interview questions | `docs/learning/11_llm_finetuning_v2.md`, `docs/INTERVIEW_FINETUNING_GENAI.md` |

## Fourth development round (2026-12-01): asset-management functions
| Area | Status | Evidence |
|---|---|---|
| Synthetic institution | Done: fund mandate + benchmark, IPS-001/002/003 in the RAG corpus, 96 rule-derived analyst notes, compliance lists (compliance-only), 14 trade test cases, ops log | `data/am/`, `scripts/build_am_data.py` |
| Investment research | Done: SEC comparison, Q&A, outlook changes, risk factors, IPS-002 alerts, evidence-audited IC memo, evidence summaries | `finintel/am/research.py` |
| Portfolio management | Done: exposures, active weights, concentration, credit quality, IPS-001 restrictions, pre-trade engine, scenarios, migration/default/reverse stress, risk indicators, DM-001 integration | `finintel/am/portfolio.py` |
| Operations | Done: policy assistant, document classification, policy extraction + reconciliation, exception register, automated report, workflow summary | `finintel/am/operations.py` |
| Business case | Done: per workflow manual vs automated, measured runtime, assumed minutes, measured accuracy, risks, oversight, controls | `docs/ASSET_MANAGEMENT_BUSINESS_CASE.md` |
| Demo + interview | Done: PM scenario (5 steps), 35 business-value questions | `docs/DEMO_PM_SCENARIO.md`, `docs/INTERVIEW_AM_BUSINESS_VALUE.md` |
| Governance | TL-002 and OPS-002 registered; PA-001 under review (new stress methods); GA-001 new-use change requests; two store bugs fixed | `finintel/governance/seed.py` |

## Sixth development round (2026-12-01/02): real estate analytics for job readiness
| Area | Status | Evidence |
|---|---|---|
| Real estate finance | Done: NOI, cap rate, GRM, mortgage, LTV, DSCR, debt yield, lender sizing, NPV/IRR, DCF, sensitivity, stress; 12 tests | `finintel/re/finance.py`, `tests/test_re_finance.py` |
| Data | Done: Ames, California 1990, Case-Shiller 20-city, 10y yield, CPI (public); synthetic CRE portfolio and transactions (documented rules) | `data/re/DATA_CARD.md` |
| Gradient boosting | Done: 7 model families on Ames out-of-time; from-scratch booster equal to sklearn; synthetic cap-rate experiment | `artifacts/re/valuation_results.json` |
| Forecasting | Done: rolling-origin 2008-2025, 7 models; AR(2) best (12m RMSE 7.33% vs random walk 9.33%, DM p=0.026); LSTM/Transformer not significant | `artifacts/re/forecast_results.json` |
| Validation | RE-VAL-001 (6 findings, approve with restrictions) and RE-FC-001 (AR(2)/ETS baseline; deep models challengers only) | `docs/models/VR_RE-*.md` |
| Governance | banking vs asset-management regimes; 3 models in inventory | `docs/RE_MODEL_GOVERNANCE.md` |
| MLOps | registry, gate, rollback, PSI monitoring; Azure mapping (conceptual) | `finintel/re/mlops.py`, `docs/AZURE_EQUIVALENCE.md` |
| GenAI | 21 real estate documents in the RAG corpus; 10/10 retrieval, citation and facts, 0 confidential leaks (small templated set) | `artifacts/re/rag_re_eval.json` |
| Learning | RE-01..07 with exercises and automatic checkers; study plan | `docs/learning/re/`, `exercises/` |

## Targets not met (reported, not hidden)
- Fine-tuning v2 on real 10-K text: item F1 0.396 (< 0.60 gate), schema validity 0.905 (< 0.95), raw hallucination
  0.204 (> 0.05) → pre-declared rule says **do not adopt as default**. RAG mode recall 0.12 vs 0.43 with the correct
  passage (retrieval-limited). PyTorch dynamic int8 quantisation destroyed the fine-tuned behaviour (F1 0.0).
- RAG v2 held-out: Recall@5 0.864 (< 0.90), answer correctness 0.795 (< 0.85), strict citation accuracy 0.375 (< 0.95);
  multi-document correctness 0.17 is the main weakness (answer composition, not retrieval).
- DM-001 v2: OOT calibration 1.46× (Medium finding), censoring and new-firm weaknesses (Medium findings).
- RAG citation correctness 0.859 vs 0.95 target.
- DM-001 out-of-time calibration level 1.94× (High validation finding; use restricted to ranking).
- OPS-001 classifier macro-F1 0.28 (not approved).
- Two end-to-end answer failures (S01 paraphrase, D01 CSV row).
- Release gate exits non-zero (11 of 17 checks pass after the fine-tuning round); merging to `main` would fail the CI gate job.

## Known limitations
- Ground truth (44 RAG cases) authored with AI assistance; **needs owner/human review**. No held-out set yet.
- Distress label is an accounting proxy; firms that stop filing are excluded (~9.8%/year).
- Validator independence is simulated (same author, separate code paths).
- Synthetic price history; synthetic positions, ratings, memos and procedures.
- Demo authentication only (X-User header); no real identity provider.
- Repository is **public** (the brief asked for private; visibility is an owner setting).

## Next steps (not started)
1. Owner review of the evaluation ground truth; add a held-out, human-written question set.
2. Address citation correctness without tuning to the visible set (e.g. one-citation-per-claim composition).
3. Real default labels (8-K Item 1.03 bankruptcy filings) and recalibration of DM-001 (open High finding).
4. Human review of the 42 real extraction labels; human-labelled real training text for the extractor.
5. Retrieval for extraction RAG mode (filter to filings) evaluated on a new held-out set.

## Verified achievements (candidate resume material — NOT added to any resume)
Independent personal project, not employer work. Each bullet cites its evidence in this repository.
- Built an end-to-end corporate distress-proxy modelling pipeline on public SEC XBRL data (73,785 firm-years):
  logistic baseline, random forest and XGBoost with time-based splits and calibration; champion AUC 0.84 test / 0.85
  out-of-time; documented why the challenger was not promoted. (`artifacts/quant/metrics.json`)
- Performed SR 26-2-referenced independent validation (reproducibility, benchmarking with bootstrap CIs, calibration,
  PSI, back-testing, sensitivity); identified a 1.94× out-of-time calibration drift and set use restrictions;
  maintained inventory, findings, effective-challenge and change records. (`docs/models/VR_DM-001.md`)
- Developed a hybrid RAG research assistant (BM25 + dense retrieval, rank fusion, cross-encoder reranking) with
  pre-retrieval document entitlements, point-in-time versioning and abstention: 94% answer correctness, 0 unauthorised
  retrievals and 0 PII exposures on a 44-case test suite. (`docs/EVALUATION_RESULTS.md` §4)
- Fine-tuned a 0.5B open-source LLM with LoRA for structured credit-risk extraction; improved held-out macro field
  accuracy from 61% (engineered prompt) to 84% under template- and issuer-disjoint splits. (`artifacts/finetune/results.json`)
- Designed GenAI evaluation and release gates; showed that a token-overlap groundedness check could not detect
  altered facts (TNR 0) and that an LLM judge was order-sensitive (75% consistency), and fixed the checker.
  (`artifacts/eval/judge_eval.json`)
Caveat for any use: data are public or synthetic; the RAG ground truth awaits human review.
