# Azure service equivalence (conceptual mapping only)

FinIntel runs locally at zero incremental cost. **No Azure resource has been provisioned** (owner decision TD-15,
2026-12-01). This page maps each local component to the Azure service a firm would typically use, so the design can
be discussed in Azure terms. Service names and features change; check current Microsoft documentation before relying
on any detail.

| Concern | FinIntel today (local) | Typical Azure equivalent | What changes when moving |
|---|---|---|---|
| Web app / API | FastAPI + uvicorn, one process | Azure Container Apps or App Service (containers); AKS at larger scale | multiple replicas behind a load balancer; health probes already exist (`/api/health`) |
| Authentication | demo `X-User` header or bearer tokens hashed in a file (`FININTEL_AUTH=token`) | Microsoft Entra ID (OIDC/OAuth2), app roles mapped to the same role names | `require()` reads role claims from the validated token instead of the tokens file |
| Secrets | none needed locally; tokens file outside git | Azure Key Vault + managed identities | no secrets in config or images |
| Raw and curated data | `data/` files with SHA-256 manifest | ADLS Gen2 / Blob Storage; Azure ML data assets (versioned) | manifest hashes become data-asset versions |
| Training jobs | `python -m finintel.re.valuation`, `forecast`, `train_v2` on 4 CPU cores | Azure ML jobs on compute clusters (CPU for trees, GPU NC-series for LSTM/Transformer/LoRA) | same scripts packaged as AML job components; `HF_HUB_OFFLINE` replaced by a private model registry |
| Hyperparameter search | fixed grids with chronological validation | Azure ML sweep jobs | keep the chronological split; never sweep on the test window |
| Experiment tracking | MLflow (local `artifacts/mlflow.db`), JSON artifacts | Azure ML workspace (MLflow-compatible tracking) | change the MLflow tracking URI |
| Model registry | `artifacts/re/registry/<model>/<version>` + `state.json`; DM-001 `CHAMPION` file | Azure ML model registry (MLflow models), registries shared across workspaces | `promote()`/`rollback()` become alias / deployment-traffic changes |
| Release gates | `finintel.mlops.monitoring` + `config/release_gates.yaml`; `re.mlops.promote` gate | GitHub Actions or Azure DevOps pipelines with environment approvals | the same gate code runs as a pipeline step; approval by a named reviewer |
| Deployment and rollback | in-process scoring (`re.mlops.score`) | Azure ML managed online endpoints with blue/green deployments and traffic splitting | rollback = shift traffic back to the previous deployment |
| Batch scoring | scripts | Azure ML batch endpoints / pipelines | scheduled runs |
| Drift monitoring | PSI in `finintel/mlops` and `re.mlops.monitor` | Azure ML model monitoring (data drift, prediction drift) + Azure Monitor alerts | thresholds kept in config; alerts routed to owners |
| Logs, metrics, audit | hash-chained JSONL audit log, request metrics | Application Insights / Log Analytics; immutable (WORM) Blob storage for the audit trail | tamper evidence moves to storage immutability policies |
| Retrieval (RAG) | in-process BM25 + bge-small vectors + RRF + cross-encoder, ACL pre-filter | Azure AI Search (hybrid keyword + vector, semantic ranker), security trimming by group filters | entitlements become index filter fields populated from Entra groups |
| LLM generation | extractive answers; local Qwen2.5-0.5B; LoRA adapters | Azure OpenAI deployments (or Azure ML for open-weight fine-tuning) | the citation verifier and grounding guard stay in front of any model |
| Governance store | SQLite (`artifacts/governance.db`) | Azure SQL Database | multi-user writes, backups, access control |
| Network | localhost | VNet integration, Private Endpoints for storage, Search, OpenAI, Key Vault | no public data-plane endpoints |

**Interview framing:** "I built and validated it locally so every result is reproducible at zero cost; the architecture
maps one-to-one onto Azure ML, AI Search, Azure OpenAI and Entra ID, and the parts that matter for risk - the gates,
the evaluation sets, the grounding checks and the audit trail - are code that moves unchanged."
