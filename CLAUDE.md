# CLAUDE.md

Read `AGENTS.md` first — its rules apply to Claude. Then `docs/PROJECT_STATUS.md` for what exists and what is pending.

## Quick map
- App: `finintel/api/main.py` (FastAPI) + `finintel/web/static/` (UI). Run: `make run` → http://localhost:8000
- Quant: `finintel/quant/` · Validation: `finintel/validation/` · Governance: `finintel/governance/`
- RAG: `finintel/rag/` · Evaluation: `finintel/genai_eval/` · Fine-tuning: `finintel/finetune/`
- Portfolio: `finintel/portfolio/` · Ops: `finintel/ops/` · MLOps: `finintel/mlops/`
- Asset management (research / portfolio / operations, PM demo): `finintel/am/`, routes `finintel/api/am_routes.py`
- Scope: local-only. Azure was dropped by the owner on 2026-12-01 (no Azure account); do not add cloud code.

## Conventions
- Python 3.13, CPU only. Models cached under `~/.cache/huggingface` (bge-small, MiniLM cross-encoder, Qwen2.5-0.5B).
- Tests: `pytest -m "not slow"` for fast checks; slow tests load embedding/reranker models.
- Generated files — do not hand-edit: `docs/models/*.md`, `docs/ASSET_MANAGEMENT_BUSINESS_CASE.md`, `artifacts/**/*.json`, `data/DATA_MANIFEST.json`.
- Owner context and career positioning live in the private `Myrainfall/ai_shared_memory` repo; never copy personal
  details into this (public) repository.
