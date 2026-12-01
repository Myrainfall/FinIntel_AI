# Architecture

FinIntel AI is **one** FastAPI application with one web UI. All eight sections share the same
data, models, governance store and audit trail. **Scope is local-only:** the owner dropped Azure on
2026-12-01 (no Azure account), so there are no cloud integrations; everything runs on one machine at
zero cost, optionally packaged as a Docker image.

## 1. Component map

```
                         ┌──────────────────────── Web UI (finintel/web/static) ───────────────────────┐
                         │ 1 Copilot │ 2 Portfolio │ 3 Quant │ 4 Fine-tune │ 5 MRM │ 6 AI Gov │ 7 MLOps │ 8 Ops │
                         └───────────────────────────────┬────────────────────────────────────────────┘
                                                         │ REST (X-User demo auth)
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
│  audit.py (hash-chained JSONL)   llm/providers.py (extractive | local Qwen)                               │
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
7. **Asset-management layer (`finintel/am/`, `/api/am/*`).** `am.portfolio.book()` joins PA-001 bond analytics with
   DM-001 flags; restriction monitoring and the pre-trade engine (TL-002) share one `restriction_status()` function;
   `am.research` reuses the RAG engine for evidence and `governance.store` for the model-status table of each memo;
   `am.operations` reuses the RAG engine (policy assistant), the corpus (classification, policy extraction) and the
   ops exception rules; `am.business_case` times every workflow and reads accuracy from the evaluation artifacts;
   `am.demo` chains them into the PM scenario. Compliance-list reasons and restricted document ids are redacted by
   role in `api/am_routes.py`.

## 3. RAG request path

```
question ─► injection screen (override patterns) ─► rewrite (abbrev., issuer, as-of, history intent)
        ─► candidate mask: ACL (role ∩ allowed_roles) → effective_date ≤ as_of → latest version (unless history)
                           → issuer filter (ticker or untagged docs)
        ─► BM25 top-40 ┐
        ─► bge top-40  ┴─► RRF (k=60) ─► cross-encoder rerank top-20 ─► top-6
        ─► abstain if best rerank logit < 0 ─► context sanitisation (quarantine injected paragraphs)
        ─► generator: extractive (default) | local Qwen with prompts/rag_answer.yaml
        ─► citation validation ─► PII redaction ─► audit event
```
Security property: an unauthorised chunk is removed **before scoring**, so it cannot be ranked, cited, shown as
a snippet, or influence the answer. This is tested independently of the ACL code in `genai_eval/rag_eval.py`.

## 4. Governance separation (SR 26-2 vs AI governance)

| System | Class | Framework |
|---|---|---|
| DM-001/002/003 distress models, PA-001 bond engine, OPS-001 classifier | traditional / non-generative | SR 26-2 principles as reference (inventory, validation, monitoring) |
| TL-001 limit rules | deterministic rules | not a model under SR 26-2 §II; change-controlled tool |
| GA-001 copilot, GA-004 LoRA model | generative | **outside** SR 26-2 (footnote 3); AI governance: evaluation suite + release gates + access-control tests |
| GA-002 embeddings, GA-003 reranker | non-generative third-party components of a GenAI system | assessed under AI governance; recorded as a judgement call |

SR 26-2 is supervisory guidance for banking organisations (most relevant above $30bn assets). This project uses
it as a reference framework for a fictional asset manager and does **not** claim it applies to every asset manager.

## 5. Deployment and environments

Local only: `make run` (uvicorn) or the `Dockerfile` (CPU image with model weights baked in, runs offline).
CI (`.github/workflows/ci.yml`, GitHub Actions) runs the full test suite and the release gates on every push;
the `release-gate` job on `main` fails when any gate fails. Rollback: model level via `mlops/registry.rollback()`
(one audited call); application level by redeploying the previous image tag.

What a production deployment would add (not built): a real identity provider (SSO) in front of the app mapping
group claims onto the existing roles, a managed secrets store, central logging with immutable audit storage, a
managed search index with the same ACL filter semantics, and scheduled monitoring jobs.
