# Learning module 07 — MLOps / LLMOps (Module H, local)

## 1. What was implemented (all local; Azure dropped by owner decision 2026-12-01)
| Capability | Implementation |
|---|---|
| Experiment tracking | MLflow runs (params incl. dataset SHA-256, metrics, model artifacts) in `artifacts/mlflow.db` |
| Dataset / prompt versioning | SHA-256 manifest `data/DATA_MANIFEST.json`; CI fails if data changes without a manifest update |
| Embedding versioning | index version = model name + corpus hash; embedding cache keyed by both |
| Model registry & versioning | `CHAMPION` alias + append-only history; promote requires governance status; one-step rollback |
| Reproducible training | seeds, pinned `requirements.txt`, `Makefile` targets, deterministic data build (the LoRA rerun reproduced train loss 0.1602 at step 25 exactly) |
| Automated testing | pytest (unit + integration; `slow` marker for model-loading tests) |
| CI | GitHub Actions `ci.yml`: full test suite, data-manifest check, release-gate report; gate job blocks on `main` |
| Release gates | `config/release_gates.yaml` + `mlops/monitoring.release_gate()` (non-zero exit) |
| Drift detection | PSI per feature and on scores, training vs latest scoring population |
| Monitoring | request latency/error metrics endpoint (`/api/mlops/status`) |
| Audit logging | hash-chained JSONL, verified on every status call |
| Secrets | none required; `.env` files git-ignored |
| RBAC | role-guarded endpoints with demo users |
| Packaging | `Dockerfile` (CPU, weights baked in, runs offline, non-root user, health check) |

## 2. Why these choices
MLflow is the open, vendor-neutral tracking/registry API used across cloud ML platforms, so nothing here locks the
project to a provider. Content hashes give dataset/prompt/index versioning with zero infrastructure. Release gates
as code make "is this model/prompt allowed to ship?" a reproducible, reviewable decision rather than a judgement call.

## 3. How it works
- **PSI** = Σ (aᵢ − eᵢ)·ln(aᵢ/eᵢ) over expected-quantile bins; < 0.10 stable, 0.10–0.25 watch, > 0.25 alert.
  Current result: FY2025 population score PSI 0.101 → WATCH; ROA/EBIT/CFO features 0.12–0.17.
- **Release gate:** every metric compared with a threshold; any failure → exit code 1 → pipeline stops.
- **Hash chain:** `hash_i = SHA256(record_i ∪ hash_{i−1})`; editing any record breaks every later link (tested).

## 4. Alternatives
DVC or a managed ML platform for data/model registries; a model-serving framework instead of in-process scoring;
Kubernetes for scaling; a scheduler (cron/Airflow) plus alert routing for automated drift monitoring; dedicated
LLMOps evaluation tooling for prompt regression testing.

## 5. How it is evaluated
CI must be green; release gates must pass; data manifest must be unchanged or explicitly regenerated; audit chain
must verify; drift status reviewed each scoring cycle.

## 6. What can go wrong
Training-serving skew (different preprocessing at inference — avoided by serialising the winsorizer with the
model); stale embeddings after corpus edits (avoided by hash-keyed cache); promotion of an unapproved model (blocked by governance check); gates tuned to pass (thresholds fixed in a reviewed YAML file).

## 7. What the actual build showed
- A container restart killed a 25-minute LoRA run before it saved anything → added per-epoch checkpointing.
- CI caught a real regression (answer composer v2 dropped a correct restricted-list sentence for a compliance user)
  that the fast local suite did not cover; the fix (v3) was verified in CI before moving on.
- Gates honestly fail where targets are missed (see EVALUATION_RESULTS); the pipeline is designed to block, not
  to be made green.

## 8. Relevance
Asset-management AI roles ask for ML operations skills; the transferable part is the control surface — versioning,
gates, rollback, audit, access control — which is independent of any particular cloud.

## 9–10. Interview questions
1. **How do you roll back a bad model?** Registry alias to previous version (one call, audited); at app level shift
   Container Apps traffic to the prior revision.
2. **How do you know which data trained a model?** Dataset SHA-256 logged as an MLflow param; manifest in git.
3. **What drift do you monitor when labels arrive a year late?** Input (feature PSI) and output (score PSI) drift
   now; performance drift when labels mature (OOT back-test).
4. **How do you version prompts?** YAML with semantic version + changelog; content hash logged with every answer.
5. **How would you handle secrets in production?** A managed secrets store with workload identity so no keys
   live in code, config or CI logs; rotate automatically; least-privilege access per service.
6. **What goes in a release gate for a RAG system?** Recall@K, groundedness, citation correctness, abstention,
   unauthorised retrieval = 0, PII = 0, injection block rate, p95 latency.
7. **Blue/green vs canary?** Blue/green switches all traffic at once with instant rollback; canary shifts a small
   share first and watches error/latency/quality metrics before continuing.
8. **How do you keep tests fast?** `slow` marker for model-loading tests; fast unit suite < 10 s.
9. **How do you keep components swappable?** Narrow interfaces (index, LLM provider, storage) so an implementation
   can change without touching callers.
10. **What would you add next?** Scheduled monitoring jobs, alert routing, a held-out evaluation set in CI.

## 11. Code to inspect
`finintel/mlops/{versioning,registry,monitoring}.py` · `finintel/audit.py` · `finintel/llm/providers.py` ·
`.github/workflows/ci.yml` · `Dockerfile` · `config/release_gates.yaml`.

## 12. DIY experiment
Edit one word in `data/corpus/synthetic/vendor_note_retail_sector.md`, then run
`python -c "from finintel.mlops.versioning import verify_manifest; print(verify_manifest())"` — the file is flagged,
and the embedding index version changes on next start.
