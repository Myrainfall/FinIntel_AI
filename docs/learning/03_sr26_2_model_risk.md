# Learning module 03 — SR 26-2 model risk management (Module D)

## 1. What was implemented
A model inventory (12 records incl. one retired) with ownership, intended/prohibited use, SR 26-2 scope
determination, materiality and tier; a validation workflow state machine with independence checks; findings with
owners and due dates; effective-challenge records; approvals with restrictions; change management that forces
revalidation; model retirement with dependency checks; an independent validation engine (T1–T8); generated MDD and
validation reports for DM-001 and PA-001; a 19-row regulatory mapping quoting the official text; and a hash-chained
audit trail.

## 2. Why
SR 26-2 (April 17, 2026; Fed/OCC/FDIC) replaced SR 11-7 and SR 21-8. It is **principles-based and risk-based**:
it explicitly "does not set forth enforceable standards or prescriptive requirements". Interviewers at banks will
test whether you understand the *shift* from SR 11-7's uniform expectations to materiality-tailored practice, and
whether you know that generative/agentic AI is out of its scope.

## 3. How it works — the key concepts in the official text
- **Model definition (§II):** "a complex quantitative method, system, or approach that applies statistical,
  economic, or financial theories to process input data into quantitative estimates"; **excludes** simple
  arithmetic and deterministic rule-based processes. → our limit rules TL-001 are *not* a model; bond analytics
  PA-001 *is* (financial theory: discounting, duration).
- **Model risk (§III)** = inherent risk (assumptions, complexity, data) in the context of **materiality**, and
  "Model purpose, together with model exposure, determines model materiality."
  Our firm policy: `materiality = max(exposure, purpose)`; `risk score = materiality × inherent`; Tier 1 ≥ 12, Tier 2 ≥ 6.
- **Effective challenge (§III):** objective experts with expertise, independence and organisational standing.
- **Development (§IV):** purpose statement first; out-of-sample/out-of-time testing; using a model beyond its
  intended purpose adds risk.
- **Validation (§V):** conceptual soundness, outcomes analysis (incl. back-testing), ongoing monitoring;
  validation generally before first use; if used earlier, add restrictions and monitoring.
- **Governance (§VI):** roles and conflicts of interest, internal audit evaluates rather than duplicates,
  inventory sufficient for individual and aggregate risk, documentation.
- **Third parties (§VII):** principles still apply even without code access; ongoing monitoring and outcome
  analysis of vendor models.
- **Footnote 3:** "Generative AI and agentic AI models ... are not within the scope of this guidance", while the
  principles "apply to traditional statistical and quantitative models and non-generative, non-agentic AI models".

## 4. Alternatives / related frameworks
SR 11-7 (superseded — do not present as active); OCC 2011-12 (superseded alongside); PRA SS1/23 (UK, principles
for banks, explicitly includes AI); EU AI Act (risk-tiered AI regulation); NIST AI RMF 1.0 (voluntary AI risk
framework) — natural references for the GenAI side; ISO/IEC 42001 (AI management system).

## 5. How it is evaluated
Our validation tests: T1 reproducibility, T2 discrimination vs target, T3 benchmarking with bootstrap CIs, T4
calibration (deciles, HL, ratio), T5 PSI stability, T6 back-test by year, T7 directional sanity, T8 data quality
and censoring. Findings severity drives approval: open High findings block unrestricted approval (enforced).

## 6. What can go wrong
Checklist mentality (SR 26-2 explicitly rejects it); validator not truly independent (our open finding); scope
creep (scores used for sizing — prohibited use); stale inventory; findings without owners/dates; vendor models
treated as black boxes; claiming SR 26-2 governs GenAI or every asset manager.

## 7. What the actual exercise showed
- DM-001 passed discrimination (test 0.840, OOT 0.848) but **failed calibration level OOT (1.94×)** → High
  finding → *approved with restrictions* (triage only, not PDs).
- A directional anomaly (cash) → Medium finding. Censoring ≈10%/yr → Medium finding.
- PA-001's Taylor approximation exceeded tolerance at +200bp (0.485% of price) → Medium finding → **remediated in
  code** (full repricing) → closed.
- The pending recalibration change automatically moved DM-001 to `under_review`.

## 8. Relevance to financial institutions
Prudential (as an insurer/asset manager) is not a banking organisation under SR 26-2, but bank-affiliated asset
managers and any team building models used by banks meet it directly, and many non-bank firms adopt it as
best practice. The second employer explicitly asks for SR 26-2 + AI MRM experience: the strongest talking point
is how you separate in-scope non-generative ML from out-of-scope GenAI while still governing both.

## 9–10. Interview questions with model answers
1. **What changed from SR 11-7 to SR 26-2?** Supersedes SR 11-7 and SR 21-8; emphasises a risk-based approach
   tailored to model risk profile and firm size; most relevant to >$30bn banks; not a checklist; materiality from
   exposure and purpose; explicit carve-out of generative/agentic AI.
2. **Is a deterministic limit-check engine a model?** No — §II excludes deterministic rule-based processes without
   underlying statistical/economic/financial theory. Still govern it as an end-user tool with change control.
3. **Is an LLM-based research assistant in scope?** No (footnote 3). Govern it under an AI framework: evaluation
   of groundedness, citation accuracy, access control, injection resistance, human oversight. But its
   non-generative components (embeddings, rerankers) deserve a judgement call — I documented mine.
4. **How do you tier models?** Materiality from exposure and purpose, combined with inherent risk; show our formula
   and that it is firm policy, not regulation.
5. **A business head wants to use the model before validation finishes.** SR 26-2 §V allows it in urgent cases
   with attention to limitations, stakeholder communication and controls such as usage limits and closer monitoring.
6. **What is effective challenge, concretely?** Logged challenges with responses and outcomes; e.g. we challenged
   the champion choice and the calibration method and recorded the evidence-based responses.
7. **How do you validate a vendor model you cannot see inside?** Understand design and development data from
   documentation, benchmark on your own data, outcome analysis and ongoing monitoring; document customisations.
8. **Calibration fails out of time but AUC is fine — approve?** Approve with restrictions for ranking use; prohibit
   probability-dependent uses; require recalibration with a due date; monitor quarterly.
9. **What belongs in a model inventory?** Purpose, uses and prohibited uses, owner/developer/validator, methodology,
   data, vendor, materiality/tier, status, restrictions, validation dates, findings, dependencies.
10. **What does internal audit do under SR 26-2?** Evaluate whether MRM practices are rigorous and effective and
    policies are implemented — not duplicate development or validation.

## 11. Code to inspect
`finintel/governance/store.py` (assess_materiality, TRANSITIONS, start_validation, record_approval, request_change,
retire_model) · `finintel/validation/validate.py` · `finintel/governance/seed.py` · `finintel/governance/docs.py` ·
`finintel/governance/sr26_2_mapping.yaml` · `docs/models/VR_DM-001.md` · `tests/test_governance.py`.

## 12. Do-it-yourself experiment
As `rita.risk` in the UI (section 5), try to transition DM-001 to `approved`. It should fail while the High finding
is open. Then in Python close the finding with `store.close_finding(...)` and retry — note which audit events were
written (`GET /api/mlops/audit`).
