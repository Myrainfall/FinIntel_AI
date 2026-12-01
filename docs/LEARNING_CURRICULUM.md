# Learning curriculum

A progressive path through the system. Each module in `docs/learning/` follows the same 12 parts: what was built,
why, how it works (maths), alternatives, evaluation, failure modes, what the experiment showed, relevance to
financial institutions, 10 interview questions with answers, code to inspect, and a hands-on experiment.

| # | Module | Status | Builds on your background |
|---|---|---|---|
| 01 | [Distress-proxy model](learning/01_distress_model.md) | complete | wholesale PD modelling, calibration |
| 02 | [Enterprise RAG](learning/02_rag.md) | complete | new — retrieval, ranking, security trimming |
| 03 | [SR 26-2 model risk management](learning/03_sr26_2_model_risk.md) | complete | model validation, CCAR documentation |
| 04 | [Portfolio analytics & stress](learning/04_portfolio_analytics.md) | complete | stress testing, limit frameworks |
| 05 | [LoRA fine-tuning](learning/05_finetuning.md) | complete | new — LLM adaptation |
| 06 | [GenAI evaluation & AI governance](learning/06_genai_evaluation.md) | complete | validation mindset applied to LLMs |
| 07 | [MLOps / LLMOps (local)](learning/07_mlops.md) | complete | model change management |
| 08 | [Operational intelligence](learning/08_operational_intelligence.md) | complete | process controls |
| 09 | [Retrieval mathematics + Azure AI Search mapping](learning/09_retrieval_mathematics.md) | complete | new — embeddings, BM25, HNSW, RRF, reranking |
| 10 | [DM-001 v2 development and validation](learning/10_dm001_v2_development_and_validation.md) | complete | wholesale PD development and validation |
| 11 | [Practical LLM fine-tuning and GenAI evaluation (v2)](learning/11_llm_finetuning_v2.md) | complete | new — SFT, LoRA/QLoRA, quantization, forgetting, RAG vs fine-tuning |

## Suggested order (about 4 weeks, ~1 hour/day)
**Week 1 — strengths first (beginner→intermediate):** 01, 04, 03. Run `make train validate governance` and read the
generated `docs/models/VR_DM-001.md` line by line; be able to explain every finding.
**Week 2 — retrieval (beginner→intermediate):** 02. Run the copilot with each demo user; reproduce the ACL and
date-aware examples; run `python -m finintel.genai_eval.rag_eval retrieval`.
**Week 3 — GenAI depth (intermediate→advanced):** 06, 05, 11 (then `docs/INTERVIEW_FINETUNING_GENAI.md`). Re-run the judge experiment; read the fine-tuning
sample outputs; explain why the result is or isn't an improvement.
**Week 4 — production (advanced):** 07, 08. Walk through the release gates and registry rollback;
practise the demo script (`docs/DEMO_SCRIPT.md`) end to end in 10 minutes.

## Level guide
- **Beginner:** definitions with a formula and an example (AUC, PSI, BM25, embeddings, LoRA rank, content hash).
- **Intermediate:** trade-offs (RRF vs score fusion; isotonic vs Platt; extractive vs generative answers; class
  weights vs SMOTE; pre- vs post-filter ACL).
- **Advanced:** failure analysis from this repo's own incidents — OOT calibration drift, the indirect-injection
  bypass, the phantom-coupon bug, nDCG > 1 harness bug, classifier accuracy paradox, killed training run.

Interview question bank by level: `docs/INTERVIEW_PREPARATION.md`.
