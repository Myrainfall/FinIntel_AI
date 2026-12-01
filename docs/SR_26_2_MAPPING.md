# SR 26-2 regulatory mapping

_Generated from `finintel/governance/sr26_2_mapping.yaml` by `scripts/render_sr26_2_mapping.py`._

**Source:** SR 26-2, Revised Guidance on Model Risk Management (Board of Governors of the Federal Reserve System, April 17, 2026) — issued by Federal Reserve Board, OCC and FDIC (interagency). Supersedes SR 11-7 (April 4, 2011), SR 21-8 (April 9, 2021).
Letter: https://www.federalreserve.gov/supervisionreg/srletters/SR2602.htm · Guidance: https://www.federalreserve.gov/frrs/guidance/supervisory-guidance-on-model-risk-management.htm · Local copy of the text: `docs/reference/guidance.txt` (retrieved 2026-12-01).

## Applicability

- SR 26-2 is supervisory guidance for BANKING ORGANIZATIONS and is 'expected to be most relevant to banking organizations with over $30 billion in total assets' (Letter; Guidance II).
- It 'does not set forth enforceable standards or prescriptive requirements; accordingly, non-compliance with this guidance will not result in supervisory criticism' (Guidance I, footnote 1), although supervisory action may result from unsafe or unsound practices.
- An asset manager is NOT directly subject to SR 26-2 unless it is part of, or a model user/provider within, a supervised banking organization. This project uses SR 26-2 as a best-practice reference framework for a FICTIONAL firm.
- Generative AI and agentic AI models 'are not within the scope of this guidance' (Guidance II, footnote 3). The principles 'apply to traditional statistical and quantitative models and non-generative, non-agentic AI models'. FinIntel governs GA-* systems under a separate AI governance framework (docs/AI_GOVERNANCE.md section of ARCHITECTURE).

Every quote below is verified against the downloaded official text by `tests/test_governance.py::test_mapping_quotes_appear_in_official_text`.

## Mapping

### M01 — II. Purpose and Scope — definition of model

> the term 'model' refers to a complex quantitative method, system, or approach that applies statistical, economic, or financial theories to process input data into quantitative estimates ... excludes simple arithmetic calculations ... as well as deterministic rule-based processes

**Implementation:** Every inventory record carries model_class, sr26_2_scope and scope_rationale; the limit-monitoring rules (TL-001) are recorded as NOT a model; bond analytics (PA-001) is recorded as a model because it applies financial theory.

**Evidence:** `finintel/governance/seed.py::INVENTORY`, `finintel/governance/store.py (models.sr26_2_scope)`

**Remaining gaps:** Scope determinations are the developer's judgement; a real firm would have a documented model-definition policy and a second-line review of each determination.

### M02 — II. Purpose and Scope — footnote 3 (generative and agentic AI)

> Generative AI and agentic AI models are novel and rapidly evolving. As such, they are not within the scope of this guidance.

**Implementation:** GA-001 (RAG copilot), GA-004 (LoRA model) and GA-005 (Azure OpenAI) are flagged 'Out of scope - separate AI governance' and evaluated by the GenAI evaluation harness and release gates instead of SR 26-2 validation.

**Evidence:** `finintel/governance/seed.py::INVENTORY`, `finintel/genai_eval/rag_eval.py`, `config/release_gates.yaml`

**Remaining gaps:** Treatment of non-generative components inside a GenAI system (embedding model GA-002, reranker GA-003) is a judgement call; recorded explicitly.

### M03 — III. Overview — inherent risk, exposure, purpose, materiality

> Model purpose, together with model exposure, determines model materiality ... The overall magnitude of model risk reflects a model's inherent risk in the context of model materiality

**Implementation:** assess_materiality(exposure, purpose, inherent_risk): materiality = max(exposure, purpose); risk score = materiality x inherent risk -> Tier 1/2/3.

**Evidence:** `finintel/governance/store.py::assess_materiality`, `tests/test_governance.py`

**Remaining gaps:** Scoring weights are firm policy (fictional), not prescribed by SR 26-2; no quantitative exposure feed (e.g. $ AUM influenced) yet.

### M04 — III. Overview — aggregate model risk

> Sound practice involves assessing model risk both individually and in aggregate. Aggregate risk reflects interactions and dependencies among models; reliance on common assumptions, data, or methodologies

**Implementation:** Inventory records dependencies (e.g. TL-001 depends on PA-001 and DM-001); retirement is blocked when dependents exist without a replacement; DM-001/002/003 share one dataset hash.

**Evidence:** `finintel/governance/store.py::retire_model`, `artifacts/quant/metrics.json (dataset_sha256)`

**Remaining gaps:** No aggregate model-risk report or dependency graph visualisation.

### M05 — III. Overview — effective challenge

> 'effective challenge,' which refers to the critical analysis conducted by objective experts ... sufficient independence to maintain objectivity, as well as the organizational standing and influence to effect any change

**Implementation:** challenges table (topic, challenge, response, outcome) with audit events; validator and approver cannot be the developer or owner (enforced).

**Evidence:** `finintel/governance/store.py::add_challenge, start_validation, record_approval`, `docs/models/VR_DM-001.md §6`

**Remaining gaps:** In this solo project the 'independent' validator is simulated (open finding). Organisational standing cannot be demonstrated.

### M06 — IV. Model Development — statement of purpose, testing

> An effective development process generally begins with a clear statement of purpose ... Testing may include ... out-of-sample and out-of-time testing, to a comparison of alternative assumptions and methodologies, to a critical assessment of data quality

**Implementation:** MDD states purpose and prohibited uses; time-based train/validation/test/OOT splits; three methodologies compared; calibration alternatives compared; documented cleaning rules.

**Evidence:** `docs/models/MDD_DM-001.md`, `finintel/quant/train.py`, `finintel/quant/sec_data.py::clean_panel`

**Remaining gaps:** Model-user engagement (business feedback) is simulated through challenge records only.

### M07 — IV. Model Use — use beyond intended purpose

> Using a model beyond its intended purpose introduces additional uncertainty and risk.

**Implementation:** intended_use / prohibited_use / use_restrictions on each model; API returns 'already_in_distress_state' instead of scoring out-of-population issuers; every score carries a 'not a PD' caveat.

**Evidence:** `finintel/quant/predict.py::score_issuer`, `finintel/governance/seed.py (DM-001 prohibited_use)`

**Remaining gaps:** Restrictions are displayed, not technically enforced on downstream consumers (e.g. no block on exporting scores).

### M08 — V. Validation — conceptual soundness

> Validating conceptual soundness involves assessing and documenting model design (including key modeling choices, assumptions, qualitative judgments, and data selection), construction, and developmental testing.

**Implementation:** VR §4 conceptual soundness; directional sanity tests (T7) found a counter-intuitive cash response (finding).

**Evidence:** `finintel/validation/validate.py (T7)`, `docs/models/VR_DM-001.md`

**Remaining gaps:** No partial-dependence analysis yet for the cash finding.

### M09 — V. Validation — outcomes analysis and back-testing

> Outcomes analysis compares model outputs to corresponding real-world outcomes ... standalone activities such as back-testing or outlier analysis.

**Implementation:** Back-test by fiscal year 2019-2024 (observed vs predicted, AUC); Hosmer-Lemeshow; calibration ratio; out-of-time window 2023-2024.

**Evidence:** `finintel/validation/validate.py (T4, T6)`, `artifacts/validation/validation_results.json`

**Remaining gaps:** Outcomes are proxy-label outcomes, not defaults; censoring bias documented.

### M10 — V. Validation — benchmarking / challenger

> other assessments—such as interpretability measures or benchmarking to other models—may be more practical for other models

**Implementation:** Logistic baseline and XGBoost challenger; bootstrap CI of AUC differences; pre-declared champion rule.

**Evidence:** `finintel/validation/validate.py (T3)`, `finintel/governance/seed.py (challenge 'Champion selection')`

**Remaining gaps:** No external benchmark (e.g. agency ratings or market-implied PDs) because no licensed data.

### M11 — V. Validation — timing, use before validation

> certain circumstances (e.g., an urgent business need) may necessitate using the model before validation is completed ... determining appropriate controls (e.g., placing limits on model use or more closely monitoring its performance)

**Implementation:** Workflow requires pending_validation -> in_validation -> approved/approved_with_restrictions before in_use; unrestricted approval is blocked while High findings are open; OP-004 documents temporary approval.

**Evidence:** `finintel/governance/store.py::TRANSITIONS, transition`, `data/corpus/synthetic/OP-004_model_use_change_management.docx`

**Remaining gaps:** No explicit 'temporary approval with expiry' object.

### M12 — V. Validation — ongoing monitoring

> Ongoing model monitoring involves an evaluation of the extent to which a model is performing as expected given potential changes in products, exposures, activities, clients, data relevance, or market conditions.

**Implementation:** Feature and score PSI between training and the latest scoring population (WATCH/ALERT thresholds); OOT back-test; monitoring panel in the MLOps section.

**Evidence:** `finintel/mlops/monitoring.py::feature_drift`, `finintel/validation/validate.py (T5)`

**Remaining gaps:** Monitoring runs on demand / in CI, not on a scheduler; no automated alert routing.

### M13 — V. Validation — model limitations and uncertainty

> Even with sound modeling practices and rigorous validation, material model risk can remain. Users of model output benefit from understanding and communicating limitations

**Implementation:** MDD §11 limitations; UI and API caveats; research dossier disclaimer.

**Evidence:** `docs/models/MDD_DM-001.md`, `finintel/research.py::issuer_dossier`

**Remaining gaps:** No quantified score uncertainty (e.g. bootstrap intervals per issuer).

### M14 — VI. Governance — roles and responsibilities, conflicts of interest

> clear roles and responsibilities with well-defined accountability, including with respect to potential conflicts of interest (e.g., misalignment of incentives between different reporting lines, such as model development and validation groups)

**Implementation:** owner / developer / validator / approver recorded per model; independence checks; RBAC on MRM write endpoints.

**Evidence:** `finintel/governance/store.py`, `finintel/api/main.py::require`

**Remaining gaps:** Internal audit role not modelled beyond read access to the audit trail.

### M15 — VI. Governance — model inventory

> an effective model inventory includes sufficient information to understand model risks, so as to support effective model risk management at the individual and aggregate levels.

**Implementation:** SQLite inventory (12 records incl. one retired) with purpose, uses, methodology, vendor, tier, status, restrictions, dependencies, artifacts, validation dates.

**Evidence:** `finintel/governance/store.py (models table)`, `GET /api/mrm/models`

**Remaining gaps:** Single-user SQLite; production would use a managed database with row-level security.

### M16 — VI. Governance — documentation

> documentation can help maximize the likelihood of continuity of operations, including supporting the tracking of recommendations, responses, and exceptions

**Implementation:** MDD and VR generated from evidence artifacts; findings with owner/due date/status/remediation; hash-chained audit trail.

**Evidence:** `finintel/governance/docs.py`, `finintel/audit.py`

**Remaining gaps:** Documents are regenerated, not versioned with approvals/signatures.

### M17 — VI. Governance — change management (policies and controls)

> Effective policies define risk management expectations and establish a framework for assessing the magnitude of model risk and for applying model risk management practices commensurate with that risk.

**Implementation:** request_change() classifies change type -> materiality -> revalidation flag, and moves an in-use model to under_review; registry promotion requires governance status; rollback is one step.

**Evidence:** `finintel/governance/store.py::CHANGE_RULES, request_change`, `finintel/mlops/registry.py`

**Remaining gaps:** Change rules are a firm-policy example.

### M18 — VII. Vendor and Other Third-Party Products

> Sound practice includes developing an understanding of the vendor model, including its conceptual soundness, design, development data, and performance ... conducting ongoing monitoring and outcome analysis

**Implementation:** Third-party models (GA-002 embeddings, GA-003 reranker, Qwen base, Azure OpenAI) inventoried with vendor, licence and pinned revision; their performance is measured in our own retrieval and extraction evaluations.

**Evidence:** `finintel/governance/seed.py (GA-002, GA-003, GA-005)`, `artifacts/eval/retrieval_comparison.json`

**Remaining gaps:** No vendor due-diligence questionnaire or contract review; development data of third-party models not independently assessed.

### M19 — Model retirement (lifecycle; implied by inventory and governance sections)

> an effective model inventory includes sufficient information ... for models under development or in use

**Implementation:** retire_model() with dependency check and replacement; DM-000 legacy Altman screen retired in favour of DM-001.

**Evidence:** `finintel/governance/store.py::retire_model`

**Remaining gaps:** SR 26-2 does not prescribe a retirement process; this is firm practice.
