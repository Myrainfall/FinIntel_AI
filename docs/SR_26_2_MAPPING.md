# SR 26-2 regulatory mapping

_Generated from `finintel/governance/sr26_2_mapping.yaml` by `scripts/render_sr26_2_mapping.py`._

**Source:** SR 26-2, Revised Guidance on Model Risk Management (Board of Governors of the Federal Reserve System, April 17, 2026) — issued by Federal Reserve Board, OCC and FDIC (interagency). Supersedes SR 11-7 (April 4, 2011), SR 21-8 (April 9, 2021).
Letter: https://www.federalreserve.gov/supervisionreg/srletters/SR2602.htm · Guidance: https://www.federalreserve.gov/frrs/guidance/supervisory-guidance-on-model-risk-management.htm · Local copy of the text: `docs/reference/guidance.txt` (retrieved 2026-12-01).

_'quote' is verbatim official text (machine-checked against the downloaded guidance). 'regulatory_expectation' paraphrases what the guidance describes as sound practice; SR 26-2 states it "does not set forth enforceable standards or prescriptive requirements". 'implementation_choice' is a design decision of this project for a FICTIONAL firm - not something SR 26-2 prescribes. 'app_functionality' is where it can be seen in the running application._

## Applicability

- SR 26-2 is supervisory guidance for BANKING ORGANIZATIONS and is 'expected to be most relevant to banking organizations with over $30 billion in total assets' (Letter; Guidance II).
- It 'does not set forth enforceable standards or prescriptive requirements; accordingly, non-compliance with this guidance will not result in supervisory criticism' (Guidance I), although supervisory action may result from unsafe or unsound practices (footnote 1).
- An asset manager is NOT directly subject to SR 26-2 unless it is part of, or provides models to, a supervised banking organization. This project uses SR 26-2 as a reference framework for a FICTIONAL firm.
- Generative AI and agentic AI models 'are not within the scope of this guidance' (Guidance II, footnote 3). The principles 'apply to traditional statistical and quantitative models and non-generative, non-agentic AI models'. See docs/SR_26_2_APPLICABILITY.md.

Category boundary (traditional / non-generative AI / generative / agentic): [SR_26_2_APPLICABILITY.md](SR_26_2_APPLICABILITY.md).

## Summary table

| ID | Area | Regulatory expectation | Our implementation choice | Application functionality |
|---|---|---|---|---|
| M01 | Scope and model definition | Apply model risk management to quantitative methods built on statistical, economic or financial theory; simple arithmetic and deterministic rule-based processes are excluded. | Every inventory record carries model_class, sr26_2_scope and a written scope rationale. Limit rules (TL-001) recorded as not a model; bond analytics (PA-001) recorded as a model. | Section 5 Model Risk Mgmt > inventory table, 'SR 26-2 scope' column; GET /api/mrm/models |
| M02 | Scope - generative and agentic AI | Generative and agentic AI are outside SR 26-2; the organisation's own risk management and governance should determine appropriate controls for them. | GA-001 (RAG copilot) and GA-004 (LoRA model) are flagged 'Out of scope - separate AI governance' and gated by the GenAI evaluation harness and release gates. | Section 6 AI Governance & Evaluation; GET /api/eval/summary; release gates in Section 7 |
| M03 | Materiality and model risk | Assess risk from inherent risk in the context of materiality (exposure and purpose); more material models warrant more rigorous oversight. | assess_materiality(): materiality = max(exposure, purpose) on 1-5 scales; risk score = materiality x inherent risk; Tier 1 >= 12, Tier 2 >= 6, else Tier 3 (firm policy). | Inventory 'Materiality' and 'Tier' columns; model detail panel shows exposure/purpose/inherent scores |
| M04 | Aggregate model risk | Consider interactions and dependencies among models and common assumptions, data or methods. | Dependencies recorded (TL-001 depends on PA-001 and DM-001); retirement blocked while dependants exist; DM-001 candidates share one dataset hash. | Model detail panel; retirement workflow in store.retire_model() |
| M05 | Effective challenge | Critical analysis by objective, independent, influential experts across the model lifecycle. | Challenge log (topic, challenge, response, outcome); validator and approver may not be developer or owner (enforced in code). | Model detail panel > Effective challenge; POST /api/mrm/models/{id}/challenge (risk/validator/IC roles) |
| M06 | Model purpose and intended use | State the purpose first and align data, method and testing with the intended use. | MDD section 1 states purpose, intended use and prohibited uses; inventory stores intended/prohibited use; dossier shows them to analysts. | Section 1 Research Copilot > issuer dossier shows model status and restrictions; Section 5 model detail |
| M07 | Development testing and data quality | Out-of-sample/out-of-time tests, alternative methods and data-quality assessment, with rigor commensurate with complexity and materiality. | Time splits (train/validation/test/OOT), six candidate models, EDA, missing-value, correlation/VIF and leakage tests (permutation distribution, positive control). | Section 3 Quantitative Models; GET /api/quant/v2 |
| M08 | Model use and limitations | Understand limitations; extending use beyond the original application needs additional analysis and control review. | score_issuer() refuses out-of-population issuers; every score carries a 'not a PD' caveat; restricted-use conditions recorded at approval. | Issuer dossier and research alerts (Section 1); GET /api/quant/score/{ticker} |
| M09 | Validation scope and timing | Validate before use, with nature and rigor aligned to approach, use and materiality; if used earlier, add limits and monitoring. | Workflow requires pending_validation -> in_validation -> approved/approved_with_restrictions before in_use; unrestricted approval blocked while High findings are open; v2 champion not promoted until validated. | Section 5 status column; POST /api/mrm/models/{id}/transition enforces the state machine |
| M10 | Conceptual soundness | Assess design, assumptions, judgements and data selection; interpretability measures or benchmarking may substitute for theory for some models. | Validator directional tests against credit theory (V3), SHAP dependence review, monotone-constrained variant; independent re-implementation of ratios and label (V1). | Section 5 > DM-001 > Validation report v2 |
| M11 | Outcomes analysis and back-testing | Compare outputs with outcomes (e.g. back-testing); persistent deviations beyond thresholds may warrant adjustment, recalibration or redevelopment. | Yearly binomial back-test with traffic lights, Hosmer-Lemeshow, predicted/observed tolerance 0.75-1.33 (firm policy). | Section 3 back-test table; validation report V4 |
| M12 | Benchmarking | Benchmark against alternative models where theory-based assessment is impractical. | Champion vs logistic baseline, RF, unfitted Altman Z'' and a validator-built Altman logit; bootstrap CIs of AUC differences. | Section 3 model comparison table |
| M13 | Ongoing monitoring | Monitor performance given changes in products, exposures, data relevance or market conditions, with frequency tied to materiality. | Score and feature PSI (training vs latest scoring population) with WATCH 0.10 / ALERT 0.25; annual back-test; monitoring plan in the VR. | Section 7 MLOps Monitoring > drift panel; GET /api/mlops/status |
| M14 | Validation quality | Rigor and expertise of the review matter more than organisational form. | Validator recomputes everything from raw data and serialised models; findings derived from written severity rules. | Validation report v2 (Section 5) |
| M15 | Limitations and residual risk | Users understand and communicate limitations, monitor, review relevance and supplement with other information. | MDD limitations section; caveats in UI/API; dossier combines model score with documentary evidence and research views. | Issuer dossier / draft research note (Section 1) |
| M16 | Governance, roles and conflicts | Clear roles and accountability, attention to conflicts of interest; internal audit evaluates rather than duplicates. | Owner, developer, validator and approver recorded per model; RBAC on MRM write endpoints; audit-only read role for compliance. | User selector roles; GET /api/mlops/audit restricted to risk/compliance/validator |
| M17 | Model inventory | Maintain inventory information sufficient to understand risks individually and in aggregate. | SQLite inventory: purpose, uses, prohibited uses, methodology, vendor, tier, status, restrictions, dependencies, artifacts, validation dates, findings, challenges, changes, approvals. | Section 5 inventory and detail views; GET /api/mrm/models/{id} |
| M18 | Documentation, findings and remediation | Documentation supporting continuity and tracking of recommendations, responses and remediation. | MDD and VR generated from evidence artifacts; findings with owner, due date, status and remediation; hash-chained audit trail. | Section 5 > model documents; findings table; Section 7 audit trail |
| M19 | Change management | Changes in use or design call for additional analysis and control review. | request_change() classifies change type -> materiality -> revalidation flag; v2 methodology change (RF -> XGBoost champion, TTC calibration) triggered revalidation; registry promotion requires governance status. | Model detail > Changes table; Section 7 registry history and rollback |
| M20 | Third-party models | Principles apply to vendor models; validate, monitor and document customisations even without code access. | Third-party models (embeddings GA-002, reranker GA-003, Qwen base) inventoried with licence and pinned revision; measured in our own evaluations. | Inventory entries with vendor field |
| M21 | Retirement | Inventory covers the lifecycle; SR 26-2 does not prescribe a retirement procedure. | retire_model() with dependency check and named replacement; DM-000 (Altman screen) retired in favour of DM-001. | Inventory status 'retired' |

Every quote below is verified against the downloaded official text by `tests/test_governance.py::test_mapping_quotes_appear_in_official_text`.

## Mapping

### M01 — Scope and model definition (II. Purpose and Scope - definition of model)

> the term 'model' refers to a complex quantitative method, system, or approach that applies statistical, economic, or financial theories to process input data into quantitative estimates

**Regulatory expectation (paraphrase of guidance):** Apply model risk management to quantitative methods built on statistical, economic or financial theory; simple arithmetic and deterministic rule-based processes are excluded.

**Our implementation choice (fictional firm policy, not prescribed by SR 26-2):** Every inventory record carries model_class, sr26_2_scope and a written scope rationale. Limit rules (TL-001) recorded as not a model; bond analytics (PA-001) recorded as a model.

**Where in the application:** Section 5 Model Risk Mgmt > inventory table, 'SR 26-2 scope' column; GET /api/mrm/models

**Evidence:** `finintel/governance/seed.py`, `finintel/governance/store.py`

**Remaining gaps:** Scope determinations are the developer's judgement; a real firm needs a documented model-definition policy and second-line review.

### M02 — Scope - generative and agentic AI (II. Purpose and Scope - footnote 3)

> Generative AI and agentic AI models are novel and rapidly evolving. As such, they are not within the scope of this guidance.

**Regulatory expectation (paraphrase of guidance):** Generative and agentic AI are outside SR 26-2; the organisation's own risk management and governance should determine appropriate controls for them.

**Our implementation choice (fictional firm policy, not prescribed by SR 26-2):** GA-001 (RAG copilot) and GA-004 (LoRA model) are flagged 'Out of scope - separate AI governance' and gated by the GenAI evaluation harness and release gates.

**Where in the application:** Section 6 AI Governance & Evaluation; GET /api/eval/summary; release gates in Section 7

**Evidence:** `finintel/genai_eval/benchmark.py`, `config/release_gates.yaml`, `docs/SR_26_2_APPLICABILITY.md`

**Remaining gaps:** Non-generative components inside a GenAI system (embeddings GA-002, reranker GA-003) are a judgement call; recorded explicitly.

### M03 — Materiality and model risk (III. Overview - model exposure, purpose, materiality)

> Model purpose, together with model exposure, determines model materiality.

**Regulatory expectation (paraphrase of guidance):** Assess risk from inherent risk in the context of materiality (exposure and purpose); more material models warrant more rigorous oversight.

**Our implementation choice (fictional firm policy, not prescribed by SR 26-2):** assess_materiality(): materiality = max(exposure, purpose) on 1-5 scales; risk score = materiality x inherent risk; Tier 1 >= 12, Tier 2 >= 6, else Tier 3 (firm policy).

**Where in the application:** Inventory 'Materiality' and 'Tier' columns; model detail panel shows exposure/purpose/inherent scores

**Evidence:** `finintel/governance/store.py`, `tests/test_governance.py`

**Remaining gaps:** Scores are qualitative; no quantitative exposure feed (e.g. NAV influenced by the model).

### M04 — Aggregate model risk (III. Overview - aggregate risk)

> Sound practice involves assessing model risk both individually and in aggregate.

**Regulatory expectation (paraphrase of guidance):** Consider interactions and dependencies among models and common assumptions, data or methods.

**Our implementation choice (fictional firm policy, not prescribed by SR 26-2):** Dependencies recorded (TL-001 depends on PA-001 and DM-001); retirement blocked while dependants exist; DM-001 candidates share one dataset hash.

**Where in the application:** Model detail panel; retirement workflow in store.retire_model()

**Evidence:** `finintel/governance/store.py`, `artifacts/quant/v2/metrics.json`

**Remaining gaps:** No aggregate model-risk report or dependency graph.

### M05 — Effective challenge (III. Overview - effective challenge)

> Effective challenge is performed by individuals with the appropriate expertise to conduct a critical and objective challenge, sufficient independence to maintain objectivity, as well as the organizational standing and influence to effect any change.

**Regulatory expectation (paraphrase of guidance):** Critical analysis by objective, independent, influential experts across the model lifecycle.

**Our implementation choice (fictional firm policy, not prescribed by SR 26-2):** Challenge log (topic, challenge, response, outcome); validator and approver may not be developer or owner (enforced in code).

**Where in the application:** Model detail panel > Effective challenge; POST /api/mrm/models/{id}/challenge (risk/validator/IC roles)

**Evidence:** `finintel/governance/store.py`, `docs/models/VR_DM-001_v2.md`

**Remaining gaps:** Independence is SIMULATED: one author wrote developer and validator code (open finding V2-F7).

### M06 — Model purpose and intended use (IV. Model Development)

> An effective development process generally begins with a clear statement of purpose to maximize the likelihood that model development is aligned with the intended use.

**Regulatory expectation (paraphrase of guidance):** State the purpose first and align data, method and testing with the intended use.

**Our implementation choice (fictional firm policy, not prescribed by SR 26-2):** MDD section 1 states purpose, intended use and prohibited uses; inventory stores intended/prohibited use; dossier shows them to analysts.

**Where in the application:** Section 1 Research Copilot > issuer dossier shows model status and restrictions; Section 5 model detail

**Evidence:** `docs/models/MDD_DM-001_v2.md`, `finintel/research.py`

**Remaining gaps:** Business-user sign-off on the purpose statement is simulated.

### M07 — Development testing and data quality (IV. Model Development - model testing)

> Testing may include a range of activities, from out-of-sample and out-of-time testing, to a comparison of alternative assumptions and methodologies, to a critical assessment of data quality, relevance, and inputs.

**Regulatory expectation (paraphrase of guidance):** Out-of-sample/out-of-time tests, alternative methods and data-quality assessment, with rigor commensurate with complexity and materiality.

**Our implementation choice (fictional firm policy, not prescribed by SR 26-2):** Time splits (train/validation/test/OOT), six candidate models, EDA, missing-value, correlation/VIF and leakage tests (permutation distribution, positive control).

**Where in the application:** Section 3 Quantitative Models; GET /api/quant/v2

**Evidence:** `finintel/quant/analysis.py`, `finintel/quant/develop.py`, `artifacts/quant/v2/analysis.json`

**Remaining gaps:** Proxy label rather than observed default; censoring bias quantified but not corrected.

### M08 — Model use and limitations (IV. Model Use)

> Using a model beyond its intended purpose introduces additional uncertainty and risk.

**Regulatory expectation (paraphrase of guidance):** Understand limitations; extending use beyond the original application needs additional analysis and control review.

**Our implementation choice (fictional firm policy, not prescribed by SR 26-2):** score_issuer() refuses out-of-population issuers; every score carries a 'not a PD' caveat; restricted-use conditions recorded at approval.

**Where in the application:** Issuer dossier and research alerts (Section 1); GET /api/quant/score/{ticker}

**Evidence:** `finintel/quant/predict.py`, `finintel/governance/store.py`

**Remaining gaps:** Restrictions are displayed, not technically enforced on downstream exports.

### M09 — Validation scope and timing (V. Model Validation and Monitoring)

> Validation generally occurs prior to a model's first use.

**Regulatory expectation (paraphrase of guidance):** Validate before use, with nature and rigor aligned to approach, use and materiality; if used earlier, add limits and monitoring.

**Our implementation choice (fictional firm policy, not prescribed by SR 26-2):** Workflow requires pending_validation -> in_validation -> approved/approved_with_restrictions before in_use; unrestricted approval blocked while High findings are open; v2 champion not promoted until validated.

**Where in the application:** Section 5 status column; POST /api/mrm/models/{id}/transition enforces the state machine

**Evidence:** `finintel/governance/store.py`, `finintel/governance/seed.py`

**Remaining gaps:** No explicit time-limited temporary-approval object.

### M10 — Conceptual soundness (V. Components of Model Validation - Conceptual Soundness)

> Validating conceptual soundness involves assessing and documenting model design (including key modeling choices, assumptions, qualitative judgments, and data selection), construction, and developmental testing.

**Regulatory expectation (paraphrase of guidance):** Assess design, assumptions, judgements and data selection; interpretability measures or benchmarking may substitute for theory for some models.

**Our implementation choice (fictional firm policy, not prescribed by SR 26-2):** Validator directional tests against credit theory (V3), SHAP dependence review, monotone-constrained variant; independent re-implementation of ratios and label (V1).

**Where in the application:** Section 5 > DM-001 > Validation report v2

**Evidence:** `finintel/validation/validate_v2.py`, `docs/models/VR_DM-001_v2.md`

**Remaining gaps:** Theory-based expected signs are the validator's judgement.

### M11 — Outcomes analysis and back-testing (V. Components of Model Validation - Outcome Analysis)

> Outcomes analysis compares model outputs to corresponding real-world outcomes to assess model performance relative to model objectives and business use.

**Regulatory expectation (paraphrase of guidance):** Compare outputs with outcomes (e.g. back-testing); persistent deviations beyond thresholds may warrant adjustment, recalibration or redevelopment.

**Our implementation choice (fictional firm policy, not prescribed by SR 26-2):** Yearly binomial back-test with traffic lights, Hosmer-Lemeshow, predicted/observed tolerance 0.75-1.33 (firm policy).

**Where in the application:** Section 3 back-test table; validation report V4

**Evidence:** `finintel/validation/validate_v2.py`, `artifacts/validation/v2/validation_results.json`

**Remaining gaps:** Outcomes are proxy-label outcomes, not defaults.

### M12 — Benchmarking (V. Components of Model Validation - Conceptual Soundness (benchmarking))

> other assessments—such as interpretability measures or benchmarking to other models—may be more practical for other models

**Regulatory expectation (paraphrase of guidance):** Benchmark against alternative models where theory-based assessment is impractical.

**Our implementation choice (fictional firm policy, not prescribed by SR 26-2):** Champion vs logistic baseline, RF, unfitted Altman Z'' and a validator-built Altman logit; bootstrap CIs of AUC differences.

**Where in the application:** Section 3 model comparison table

**Evidence:** `finintel/validation/validate_v2.py`, `finintel/quant/develop.py`

**Remaining gaps:** No external benchmark such as agency ratings or market-implied default probabilities (no licensed data).

### M13 — Ongoing monitoring (V. Components of Model Validation - Ongoing Model Monitoring)

> A model that no longer performs as expected may warrant overlays, adjustment, or redevelopment of the model

**Regulatory expectation (paraphrase of guidance):** Monitor performance given changes in products, exposures, data relevance or market conditions, with frequency tied to materiality.

**Our implementation choice (fictional firm policy, not prescribed by SR 26-2):** Score and feature PSI (training vs latest scoring population) with WATCH 0.10 / ALERT 0.25; annual back-test; monitoring plan in the VR.

**Where in the application:** Section 7 MLOps Monitoring > drift panel; GET /api/mlops/status

**Evidence:** `finintel/mlops/monitoring.py`, `finintel/validation/validate_v2.py`

**Remaining gaps:** Monitoring is on demand / in CI, not scheduled; no alert routing.

### M14 — Validation quality (V. Model Validation and Monitoring)

> The quality of validation process depends on the rigor and effectiveness of the review rather than on organizational structure of the banking organization's risk management function.

**Regulatory expectation (paraphrase of guidance):** Rigor and expertise of the review matter more than organisational form.

**Our implementation choice (fictional firm policy, not prescribed by SR 26-2):** Validator recomputes everything from raw data and serialised models; findings derived from written severity rules.

**Where in the application:** Validation report v2 (Section 5)

**Evidence:** `finintel/validation/validate_v2.py`

**Remaining gaps:** Rigor is demonstrated; independence is not (V2-F7).

### M15 — Limitations and residual risk (V. Model Validation and Monitoring)

> Even with sound modeling practices and rigorous validation, material model risk can remain.

**Regulatory expectation (paraphrase of guidance):** Users understand and communicate limitations, monitor, review relevance and supplement with other information.

**Our implementation choice (fictional firm policy, not prescribed by SR 26-2):** MDD limitations section; caveats in UI/API; dossier combines model score with documentary evidence and research views.

**Where in the application:** Issuer dossier / draft research note (Section 1)

**Evidence:** `docs/models/MDD_DM-001_v2.md`, `finintel/research.py`

**Remaining gaps:** No per-issuer score uncertainty interval.

### M16 — Governance, roles and conflicts (VI. Governance and Controls - Roles and Responsibilities)

> Sound governance practices delineate the individual(s) responsible for key activities throughout the model lifecycle, from development through validation and ongoing monitoring.

**Regulatory expectation (paraphrase of guidance):** Clear roles and accountability, attention to conflicts of interest; internal audit evaluates rather than duplicates.

**Our implementation choice (fictional firm policy, not prescribed by SR 26-2):** Owner, developer, validator and approver recorded per model; RBAC on MRM write endpoints; audit-only read role for compliance.

**Where in the application:** User selector roles; GET /api/mlops/audit restricted to risk/compliance/validator

**Evidence:** `finintel/governance/store.py`, `finintel/api/main.py`

**Remaining gaps:** Internal audit not modelled beyond audit-trail access.

### M17 — Model inventory (VI. Governance and Controls - Model Inventory)

> an effective model inventory includes sufficient information to understand model risks, so as to support effective model risk management at the individual and aggregate levels.

**Regulatory expectation (paraphrase of guidance):** Maintain inventory information sufficient to understand risks individually and in aggregate.

**Our implementation choice (fictional firm policy, not prescribed by SR 26-2):** SQLite inventory: purpose, uses, prohibited uses, methodology, vendor, tier, status, restrictions, dependencies, artifacts, validation dates, findings, challenges, changes, approvals.

**Where in the application:** Section 5 inventory and detail views; GET /api/mrm/models/{id}

**Evidence:** `finintel/governance/store.py`

**Remaining gaps:** Single-user SQLite; production needs a managed store with access controls.

### M18 — Documentation, findings and remediation (VI. Governance and Controls - Documentation)

> documentation can help maximize the likelihood of continuity of operations, including supporting the tracking of recommendations, responses, and exceptions

**Regulatory expectation (paraphrase of guidance):** Documentation supporting continuity and tracking of recommendations, responses and remediation.

**Our implementation choice (fictional firm policy, not prescribed by SR 26-2):** MDD and VR generated from evidence artifacts; findings with owner, due date, status and remediation; hash-chained audit trail.

**Where in the application:** Section 5 > model documents; findings table; Section 7 audit trail

**Evidence:** `finintel/governance/docs_v2.py`, `finintel/audit.py`

**Remaining gaps:** Documents regenerated, not signed/versioned with approvals.

### M19 — Change management (IV. Model Use / VI. Governance and Controls)

> When extending a model's use beyond its original application, sound practice involves considering additional analysis of the new usage and its limitations, along with review of existing controls to manage the resulting risk.

**Regulatory expectation (paraphrase of guidance):** Changes in use or design call for additional analysis and control review.

**Our implementation choice (fictional firm policy, not prescribed by SR 26-2):** request_change() classifies change type -> materiality -> revalidation flag; v2 methodology change (RF -> XGBoost champion, TTC calibration) triggered revalidation; registry promotion requires governance status.

**Where in the application:** Model detail > Changes table; Section 7 registry history and rollback

**Evidence:** `finintel/governance/store.py`, `finintel/mlops/registry.py`

**Remaining gaps:** Change taxonomy is firm policy, not prescribed by SR 26-2.

### M20 — Third-party models (VII. Vendor and Other Third-Party Products)

> Sound practice includes developing an understanding of the vendor model, including its conceptual soundness, design, development data, and performance.

**Regulatory expectation (paraphrase of guidance):** Principles apply to vendor models; validate, monitor and document customisations even without code access.

**Our implementation choice (fictional firm policy, not prescribed by SR 26-2):** Third-party models (embeddings GA-002, reranker GA-003, Qwen base) inventoried with licence and pinned revision; measured in our own evaluations.

**Where in the application:** Inventory entries with vendor field

**Evidence:** `finintel/governance/seed.py`, `artifacts/eval/experiments`

**Remaining gaps:** No vendor due-diligence questionnaire or contract review.

### M21 — Retirement (VI. Governance and Controls - Model Inventory (models under development or in use))

> It is common industry practice for banking organizations to maintain a comprehensive set of information for models under development or in use

**Regulatory expectation (paraphrase of guidance):** Inventory covers the lifecycle; SR 26-2 does not prescribe a retirement procedure.

**Our implementation choice (fictional firm policy, not prescribed by SR 26-2):** retire_model() with dependency check and named replacement; DM-000 (Altman screen) retired in favour of DM-001.

**Where in the application:** Inventory status 'retired'

**Evidence:** `finintel/governance/store.py`

**Remaining gaps:** Retirement process is firm practice.
