# FinIntel AI — Investment Intelligence & Model Governance (demonstration)

One integrated web application for a **fictional** institutional asset manager ("Harborview"). It combines:

1. **Investment Research Copilot** — hybrid retrieval (BM25 + dense embeddings, Reciprocal Rank Fusion, cross-encoder
   reranking) over real SEC 10-K excerpts and synthetic internal documents, with document-level access control,
   point-in-time (as-of) answers, citations to page/section, abstention and prompt-injection defences.
2. **Portfolio Analytics** — deterministic bond math, limits, concentration and full-repricing stress tests.
3. **Quantitative Models** — corporate distress-proxy models on public SEC XBRL data (logistic, random forest, XGBoost).
4. **Fine-tuning Lab** — LoRA and QLoRA on Qwen2.5-0.5B-Instruct for structured credit-risk extraction, compared with
   minimal, engineered and few-shot prompting on synthetic and real SEC 10-K text, with a grounded serving guard.
5. **Model Risk Management** — SR 26-2-referenced inventory, tiering, independent validation, findings, challenge, approvals.
6. **AI Governance & Evaluation** — retrieval and end-to-end GenAI metrics, release gates, LLM-judge reliability.
7. **MLOps Monitoring** — registry/rollback, drift (PSI), versioning, audit chain.
8. **Operational Intelligence** — procedure summaries, rule extraction, settlement exceptions, memo drafting.
9. **Asset-management workbench** — investment research, portfolio management and operations for the fictional
   Harborview Credit Fund: IPS-002 distress alerts, evidence-audited IC memos, IPS-001 restriction monitoring and
   pre-trade checks, migration/default/reverse stress, policy assistant, exception register, measured business case,
   and one end-to-end PM scenario ([docs/ASSET_MANAGEMENT.md](docs/ASSET_MANAGEMENT.md), [demo](docs/DEMO_PM_SCENARIO.md)).

10. **Real estate analytics** (sixth round) — NOI / cap rate / LTV / DSCR / DCF / IRR engine with stress tests,
   residential valuation on real Ames sales (linear → trees → XGBoost / LightGBM / CatBoost, out-of-time), commercial
   cap-rate modelling (synthetic, labelled), Case-Shiller forecasting (baselines vs LSTM vs Transformer), validation,
   MLOps and learning modules with exercises ([roadmap](docs/ROADMAP_REAL_ESTATE.md), [learning](docs/learning/re/)).

> **Data:** public SEC data and synthetic documents only — no employer information. Distress scores are relative
> rankings, **not probabilities of default**. Not investment advice. Runs entirely locally; no cloud services.

## Headline results (details: [docs/EVALUATION_RESULTS.md](docs/EVALUATION_RESULTS.md))
| Area | Result |
|---|---|
| Distress model v2 (2021–22 test / 2023–24 OOT) | XGBoost champion AUC 0.840 / 0.840 vs logistic baseline 0.782 / 0.806 vs Altman Z″ 0.609 / 0.704 |
| Validation v2 (simulated independence, disclosed) | implementation replicated exactly; OOT calibration 1.46×; censoring 7.6× in top decile → approve **with restrictions** |
| RAG benchmark v2 (129 questions, held-out) | Recall@5 0.864, correctness 0.795, 0 unauthorised citations, 0 PII; gates for recall/correctness/citations **not met** |
| RAG end-to-end (44 cases) | correctness 0.939, citation correctness 0.859 (target 0.95 **not met**), 0 unauthorised retrievals, 0 PII leaks, p95 0.57 s |
| Ops | exception recall 10% (manual sample) → 100% (rules, synthetic data) |
| Fine-tuning v2 (LoRA, 0.5B) | item F1 0.73 synthetic / 0.40 real 10-K vs ≤ 0.08 best prompting; real hallucination 0.20 → **not adopted as default** by pre-declared rule ([report](docs/FINETUNING_EXPERIMENT_REPORT.md)) |
| Asset management | pre-trade engine 14/14 hand-labelled cases; document classifier 94.8% (LOO); every workflow < 5 s; ~142 analyst-hours/month released under labelled assumptions |
| Real estate valuation (Ames, 2009-10 out-of-time) | ridge RMSE(log) 0.0955 vs XGBoost 0.0995, CatBoost 0.0978; gap not significant (bootstrap CI [-0.0081, +0.0002]); naive $/sqft 0.1759 |
| LLM judge | order-sensitive (75% consistency); token-overlap checker blind to fact swaps → fixed |

## Quick start
```bash
pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu
grep -v '^torch==' requirements.txt | pip install -r /dev/stdin
make run            # http://localhost:8000 — pick a demo user top-right
make test-fast      # seconds
make test           # includes model-loading tests
```
Rebuild everything from public data: `make data corpus train validate governance eval gate` (fine-tuning v2: `make finetune-v2`, ~5 h on CPU).

## Documentation
[Architecture](docs/ARCHITECTURE.md) · [Status](docs/PROJECT_STATUS.md) · [Technical decisions](docs/TECHNICAL_DECISIONS.md) ·
[SR 26-2 mapping](docs/SR_26_2_MAPPING.md) · [SR 26-2 applicability](docs/SR_26_2_APPLICABILITY.md) · [RAG experiment report](docs/RAG_EXPERIMENT_REPORT.md) · [Quant/MRM interview guide](docs/INTERVIEW_QUANT_MRM.md) · [Evaluation results](docs/EVALUATION_RESULTS.md) · [Demo script](docs/DEMO_SCRIPT.md) ·
[Learning curriculum](docs/LEARNING_CURRICULUM.md) · [Interview preparation](docs/INTERVIEW_PREPARATION.md) ·
Model documents: [MDD DM-001 v2](docs/models/MDD_DM-001_v2.md), [VR DM-001 v2](docs/models/VR_DM-001_v2.md), [MDD v1](docs/models/MDD_DM-001.md), [VR v1](docs/models/VR_DM-001.md), [MDD PA-001](docs/models/MDD_PA-001.md), [VR PA-001](docs/models/VR_PA-001.md)

## Regulatory note
SR 26-2 (Federal Reserve/OCC/FDIC, April 17, 2026; supersedes SR 11-7 and SR 21-8) is supervisory guidance for banking
organisations, most relevant above $30bn in assets. It is used here as a reference framework for a fictional firm.
Generative and agentic AI are outside its scope (footnote 3) and are governed by a separate evaluation framework.
