# Learning module 07 — MLOps / LLMOps on Azure (Module H)

## 1. What was implemented (and at what level)
| Capability | Implementation | Level |
|---|---|---|
| Experiment tracking | MLflow runs (params incl. dataset SHA-256, metrics, model artifacts) in `artifacts/mlflow.db` | implemented locally |
| Dataset / prompt versioning | SHA-256 manifest `data/DATA_MANIFEST.json`; CI fails if data changes without a manifest update | implemented |
| Embedding versioning | index version = model name + corpus hash; embedding cache keyed by both | implemented |
| Model registry & versioning | `CHAMPION` alias + append-only history; promote requires governance status; one-step rollback | implemented |
| Reproducible training | seeds, pinned `requirements.txt`, `Makefile` targets, deterministic data build | implemented |
| Automated testing | pytest (unit + integration; `slow` marker for model-loading tests) | implemented |
| CI/CD | GitHub Actions `ci.yml` (tests + gates) and `deploy-azure.yml` (manual, OIDC) | CI authored; deploy authored not run |
| Release gates | `config/release_gates.yaml` + `mlops/monitoring.release_gate()` (non-zero exit) | implemented |
| Drift detection | PSI per feature and on scores, training vs latest scoring population | implemented |
| Monitoring | request latency/error metrics endpoint; App Insights via OpenTelemetry when configured | local implemented; Azure configured |
| Audit logging | hash-chained JSONL; WORM blob container in Bicep | local implemented; Azure authored |
| Secrets | env vars locally; Key Vault + managed identity client; no secrets in repo | configured integration |
| RBAC | role-guarded endpoints; Entra ID app-role mapping at ingress | demo implemented; Entra configured |
| IaC | Bicep: Storage, Key Vault, AI Search, Azure OpenAI, Document Intelligence, ACR, Container Apps, Log Analytics, App Insights, RBAC | authored, not deployed |

## 2. Why these choices
MLflow is the de-facto open tracking/registry API and is natively supported by Azure Machine Learning, so the local
setup migrates by changing the tracking URI. Bicep is Azure-native IaC with first-day support for new resource
APIs. Container Apps keeps multiple revisions, giving traffic-split rollbacks without Kubernetes operations.
Managed identity + `disableLocalAuth` removes keys entirely.

## 3. How it works
- **PSI** = Σ (aᵢ − eᵢ)·ln(aᵢ/eᵢ) over expected-quantile bins; < 0.10 stable, 0.10–0.25 watch, > 0.25 alert.
  Current result: FY2025 population score PSI 0.101 → WATCH; ROA/EBIT/CFO features 0.12–0.17.
- **Release gate:** every metric compared with a threshold; any failure → exit code 1 → pipeline stops.
- **Hash chain:** `hash_i = SHA256(record_i ∪ hash_{i−1})`; editing any record breaks every later link (tested).

## 4. Alternatives
DVC or Azure ML data assets for data versioning; Azure ML managed online endpoints for model serving; AKS for
fine-grained scaling; Terraform for multi-cloud IaC; Azure Monitor alerts + Event Grid for automated drift alerts;
Prompt flow / Azure AI Foundry evaluations for LLMOps.

## 5. How it is evaluated
CI must be green; release gates must pass; data manifest must be unchanged or explicitly regenerated; audit chain
must verify; drift status reviewed each scoring cycle.

## 6. What can go wrong
Training-serving skew (different preprocessing at inference — avoided by serialising the winsorizer with the
model); stale embeddings after corpus edits (avoided by hash-keyed cache); secret leakage into logs; promotion of an
unapproved model (blocked by governance check); gates tuned to pass (thresholds fixed in a reviewed YAML file).

## 7. What the actual build showed
- A container restart killed a 25-minute LoRA run before it saved anything → added per-epoch checkpointing.
- Gates honestly fail where targets are missed (see EVALUATION_RESULTS); the pipeline is designed to block, not
  to be made green.
- No Azure resource was created: deployment status is "authored, not deployed".

## 8. Relevance
Prudential's posting asks for ML operations on Azure; this demonstrates the full control surface (versioning,
gates, rollback, audit, identity) even though the live deployment awaits authorisation.

## 9–10. Interview questions
1. **How do you roll back a bad model?** Registry alias to previous version (one call, audited); at app level shift
   Container Apps traffic to the prior revision.
2. **How do you know which data trained a model?** Dataset SHA-256 logged as an MLflow param; manifest in git.
3. **What drift do you monitor when labels arrive a year late?** Input (feature PSI) and output (score PSI) drift
   now; performance drift when labels mature (OOT back-test).
4. **How do you version prompts?** YAML with semantic version + changelog; content hash logged with every answer.
5. **Why managed identity instead of keys?** No secret to leak/rotate; RBAC scoping; disable local auth.
6. **What goes in a release gate for a RAG system?** Recall@K, groundedness, citation correctness, abstention,
   unauthorised retrieval = 0, PII = 0, injection block rate, p95 latency.
7. **Blue/green vs canary on Container Apps?** Multiple revisions with traffic weights support both.
8. **How do you keep tests fast?** `slow` marker for model-loading tests; fast unit suite < 10 s.
9. **Local vs Azure parity?** Same interfaces (index, LLM provider, storage) with swappable implementations.
10. **What would you add next?** Scheduled monitoring jobs, alert routing, Azure ML registry, private endpoints.

## 11. Code to inspect
`finintel/mlops/{versioning,registry,monitoring}.py` · `finintel/audit.py` · `finintel/azure/clients.py` ·
`finintel/llm/providers.py::AzureOpenAIProvider` · `infra/bicep/main.bicep` · `.github/workflows/*.yml` · `tests/test_azure.py`.

## 12. DIY experiment
Edit one word in `data/corpus/synthetic/vendor_note_retail_sector.md`, then run
`python -c "from finintel.mlops.versioning import verify_manifest; print(verify_manifest())"` — the file is flagged,
and the embedding index version changes on next start.
