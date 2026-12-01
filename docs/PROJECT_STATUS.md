# Project status

_Last updated 2026-12-01. Scope: local-only (Azure dropped by owner decision, TD-15)._

## Implemented and tested
| Module | Status | Evidence |
|---|---|---|
| A — Enterprise RAG | Done: PDF/DOCX/CSV/MD ingestion, keyword/BM25/dense/hybrid + RRF, cross-encoder rerank, query rewriting, ACL pre-filter, versioning, as-of retrieval, abstention, injection defences, PII redaction, citations | `tests/test_rag.py`, `artifacts/eval/` |
| B — Quant model | Done: SEC XBRL panel, ratios, proxy label, logistic / RF / XGBoost, tuning, class weights, time splits, calibration, SHAP, sensitivity | `artifacts/quant/metrics.json`, `docs/models/MDD_DM-001.md` |
| C — Fine-tuning | **In progress**: dataset + LoRA code done; training run 2 running (run 1 killed by a container restart) | `data/finetune/`, `finintel/finetune/lora.py` |
| D — SR 26-2 MRM | Done: inventory (11), tiering, workflow, independent validation, findings, challenge, approvals, change mgmt, retirement, MDD/VR for DM-001 and PA-001, 19-row mapping | `docs/SR_26_2_MAPPING.md`, `tests/test_governance.py` |
| E — AI governance & eval | Done except judge run: retrieval comparison, end-to-end metrics, gates; LLM-judge experiment written, pending CPU | `docs/EVALUATION_RESULTS.md` |
| F — Portfolio | Done: holdings, weights, concentration, ratings, limits (incl. model-driven L6), duration/convexity/DV01, synthetic vol, full-repricing stress, research alerts | `tests/test_portfolio.py`, `docs/models/VR_PA-001.md` |
| G — Operations | Done: procedure summaries, rule extraction, exception engine, before/after, classifier (negative result), research note and IC memo drafting | `artifacts/ops/` |
| H — MLOps (local) | Done: MLflow, content-hash versioning, registry promote/rollback, drift PSI, release gates, audit chain, CI, Docker | `.github/workflows/ci.yml`, `finintel/mlops/` |
| UI | Done: one app, eight sections, demo RBAC | `finintel/web/static/` |

## Targets not met (reported, not hidden)
- RAG citation correctness 0.859 vs 0.95 target.
- DM-001 out-of-time calibration level 1.94× (High validation finding; use restricted to ranking).
- OPS-001 classifier macro-F1 0.28 (not approved).
- Two end-to-end answer failures (S01 paraphrase, D01 CSV row).

## Known limitations
- Ground truth (44 RAG cases) authored with AI assistance; **needs owner/human review**. No held-out set yet.
- Distress label is an accounting proxy; firms that stop filing are excluded (~9.8%/year).
- Validator independence is simulated (same author, separate code paths).
- Synthetic price history; synthetic positions, ratings, memos and procedures.
- Demo authentication only (X-User header); no real identity provider.
- Repository is **public** (the brief asked for private; visibility is an owner setting).

## Pending work
1. Finish LoRA training and the three-way comparison; write `docs/learning/05_finetuning.md`.
2. Run the LLM-judge experiment; write `docs/learning/06_genai_evaluation.md`.
3. Owner review of the evaluation ground truth; add a held-out, human-written question set.
4. Resume bullet suggestions — added below only after items 1–2 are verified.

## Verified achievements (candidate resume material — NOT added to any resume)
_To be completed once the fine-tuning and judge results are in; every bullet will cite an artifact._
