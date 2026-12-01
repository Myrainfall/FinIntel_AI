# Architecture

FinIntel AI is **one** FastAPI application with one web UI. All eight sections share the same
data, models, governance store and audit trail. Status labels used throughout this repo:

| Label | Meaning |
|---|---|
| **Implemented & tested locally** | Runs in this repository; covered by tests or reproducible scripts. |
| **Configured integration** | Code exists and is unit-tested against mocked HTTP; never called against a live Azure resource. |
| **Authored, not deployed** | IaC / pipeline written; never executed (no Azure subscription authorised). |

## 1. Component map

```
                         ┌──────────────────────── Web UI (finintel/web/static) ───────────────────────┐
                         │ 1 Copilot │ 2 Portfolio │ 3 Quant │ 4 Fine-tune │ 5 MRM │ 6 AI Gov │ 7 MLOps │ 8 Ops │
                         └───────────────────────────────┬────────────────────────────────────────────┘
                                                         │ REST (X-User demo auth | Entra ID via ingress)
┌────────────────────────────────── finintel/api/main.py (FastAPI, RBAC, timing middleware) ─────────────────────────┐
│                                                                                                                     │
│  research.py  ── integrated analyst workflow: score + SHAP drivers + position/limits + cited evidence + alerts      │
│     │                  │                          │                                                                 │
│  quant/  (Module B)  portfolio/ (Module F)    rag/ (Module A)            ops/ (Module G)     finetune/ (Module C)   │
│  sec_data → features  bond math, limits,      documents → chunks →      procedures, rule     dataset → LoRA →       │
│  → train → predict    full-repricing stress   BM25 + bge vectors → RRF  extraction, exception 3-way comparison      │
│                                               → cross-encoder → abstain  detection, drafting                        │
│                                               → extractive | LLM                                                    │
│  validation/ (indep.)   governance/ (Module D: inventory, tiering, workflow, findings, challenge, change, retire)   │
│  genai_eval/ (Module E: retrieval comparison, e2e metrics, LLM-judge reliability)                                   │
│  mlops/ (Module H: versioning manifest, registry promote/rollback, drift PSI, release gates, request metrics)       │
│  audit.py (hash-chained JSONL)   llm/providers.py (extractive | local Qwen | Azure OpenAI v1)   azure/clients.py      │
└─────────────────────────────────────────────────────────────────────────────────────────────────────────────────────┘
       data/processed (SEC panel)  data/corpus (synthetic + public 10-K)  data/portfolio  artifacts/ (models, metrics)
```

## 2. How the modules communicate (the end-to-end slice)

1. **SEC XBRL → distress model.** `quant/sec_data.py` builds a firm-year panel; `quant/train.py` fits three models;
   the champion named in `artifacts/quant/CHAMPION` is served by `quant/predict.py::score_issuer`.
2. **Model → portfolio.** `research.holding_scores()` scores every holding; issuers flagged by the model feed
   limit **L6** (exposure to distress-flagged issuers) in `portfolio/analytics.check_limits`.
3. **Model → RAG.** `research.issuer_dossier()` turns the top SHAP drivers that *raise* risk into evidence questions
   (e.g. `log_icr` → "ability to service debt") and runs them through the copilot restricted to that issuer.
4. **Governance gates use.** The dossier shows DM-001's inventory status and restrictions; the registry refuses to
   promote a model whose governance status does not permit use.
5. **Evaluation gates release.** `mlops/monitoring.release_gate()` reads quant metrics, validation results and
   GenAI evaluation outputs and applies `config/release_gates.yaml`; CI runs it.
6. **Everything is audited.** Copilot answers, blocked queries, governance transitions, registry actions and
   drafted documents write hash-chained audit events.

## 3. RAG request path

```
question ─► injection screen (override patterns) ─► rewrite (abbrev., issuer, as-of, history intent)
        ─► candidate mask: ACL (role ∩ allowed_roles) → effective_date ≤ as_of → latest version (unless history)
                           → issuer filter (ticker or untagged docs)
        ─► BM25 top-40 ┐
        ─► bge top-40  ┴─► RRF (k=60) ─► cross-encoder rerank top-20 ─► top-6
        ─► abstain if best rerank logit < 0 ─► context sanitisation (quarantine injected paragraphs)
        ─► generator: extractive (default) | local Qwen | Azure OpenAI with prompts/rag_answer.yaml
        ─► citation validation ─► PII redaction ─► audit event
```
Security property: an unauthorised chunk is removed **before scoring**, so it cannot be ranked, cited, shown as
a snippet, or influence the answer. This is tested independently of the ACL code in `genai_eval/rag_eval.py`.

## 4. Governance separation (SR 26-2 vs AI governance)

| System | Class | Framework |
|---|---|---|
| DM-001/002/003 distress models, PA-001 bond engine, OPS-001 classifier | traditional / non-generative | SR 26-2 principles as reference (inventory, validation, monitoring) |
| TL-001 limit rules | deterministic rules | not a model under SR 26-2 §II; change-controlled tool |
| GA-001 copilot, GA-004 LoRA model, GA-005 Azure OpenAI | generative | **outside** SR 26-2 (footnote 3); AI governance: evaluation suite + release gates + access-control tests |
| GA-002 embeddings, GA-003 reranker | non-generative third-party components of a GenAI system | assessed under AI governance; recorded as a judgement call |

SR 26-2 is supervisory guidance for banking organisations (most relevant above $30bn assets). This project uses
it as a reference framework for a fictional asset manager and does **not** claim it applies to every asset manager.

## 5. Azure target architecture (authored, not deployed)

| Local component | Azure service | Status |
|---|---|---|
| `data/` files | Blob Storage (versioning, soft delete, WORM `audit` container) | Bicep authored |
| pypdf / python-docx parsers | AI Document Intelligence `prebuilt-layout` | client: configured integration |
| `rag/index.py` | Azure AI Search: hybrid (BM25 + HNSW vectors) + semantic ranker; ACL via `allowed_roles` filter | client: configured integration; index schema tested |
| local Qwen / extractive | Azure OpenAI v1 API (`/openai/v1/chat/completions`) | client: configured integration |
| MLflow sqlite | Azure Machine Learning workspace (MLflow-compatible tracking & registry) | not implemented (documented option) |
| uvicorn | Azure Container Apps (multiple revisions for rollback) | Bicep + workflow authored |
| request metrics + audit.jsonl | Application Insights / Log Analytics via OpenTelemetry | `configure_telemetry()` configured integration |
| demo `X-User` header | Microsoft Entra ID (Easy Auth at ingress, app roles → RBAC roles) | header mapping implemented; tenant setup not done |
| environment variables | Key Vault (RBAC, purge protection), managed identity | client: configured integration |

All data-plane access uses a user-assigned managed identity with least-privilege role assignments; local auth
(keys) is disabled on Search, OpenAI, Document Intelligence and Storage in the Bicep.

## 6. Environments and promotion

`local` (this container, demo auth) → `dev` → `staging` → `prod` (Container Apps environments, parameterised
Bicep). CI (`.github/workflows/ci.yml`) runs tests and release gates on every push; the `release-gate` job on
`main` blocks progression when any gate fails; `deploy-azure.yml` is manual-dispatch and OIDC-authenticated.
Rollback: model level `mlops/registry.rollback()`; app level re-weighting traffic to the previous revision.
