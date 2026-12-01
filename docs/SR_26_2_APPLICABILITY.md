# SR 26-2 applicability boundary: traditional models, non-generative AI, generative AI and agentic AI

_Source: SR 26-2 letter and "Revised Guidance on Model Risk Management" (Fed/OCC/FDIC, April 17, 2026), local copy
`docs/reference/guidance.txt`. Quotes are verbatim. Interpretations below are this project's, not regulatory text._

## 1. Two separate boundaries
1. **Who:** SR 26-2 is supervisory guidance to **banking organizations**; it is "expected to be most relevant to
   banking organizations with over $30 billion in total assets", and "does not set forth enforceable standards or
   prescriptive requirements". An asset manager is not directly subject to it unless it is part of (or supplies models
   to) a supervised banking organization. FinIntel AI applies it to a **fictional** firm as a best-practice reference.
2. **What:** within a covered organisation, the guidance applies to "models" — "a complex quantitative method, system,
   or approach that applies statistical, economic, or financial theories to process input data into quantitative
   estimates" — and excludes "simple arithmetic calculations ... as well as deterministic rule-based processes and
   software where there are no statistical, economic, or financial theories underpinning their design or use".
   Footnote 3: "Generative AI and agentic AI models are novel and rapidly evolving. As such, they are not within the
   scope of this guidance. Nonetheless, a banking organization's risk management and governance practices should guide
   the determination of appropriate governance and controls for any tools, processes, or systems not covered in this
   document. However, the principles described in this guidance apply to traditional statistical and quantitative
   models and non-generative, non-agentic AI models."

## 2. The four categories

| Category | Definition used here | SR 26-2 position | Examples in FinIntel AI | Governance applied |
|---|---|---|---|---|
| Deterministic tools | Arithmetic or rule-based logic with no statistical/economic/financial theory | **Excluded** from "model" | TL-001 limit checks; settlement-exception rules | Change control, testing, audit trail (not MRM validation) |
| Traditional statistical / quantitative models | Estimation or financial theory producing quantitative estimates | **In scope (principles apply)** | DM-003 logistic regression; PA-001 bond analytics (discounting, duration) | Full lifecycle: MDD, independent validation, monitoring, inventory |
| Non-generative, non-agentic AI / ML | Learned models producing scores, classes or rankings, not generated content, and not acting autonomously | **In scope (principles apply)** | DM-001 XGBoost champion; DM-002 RF; OPS-001 document classifier | Same as traditional, plus explainability (SHAP), monotonicity and stability tests |
| Generative AI | Models that generate text, code or other content | **Out of scope** (footnote 3) — firm's own AI governance | GA-001 RAG copilot; GA-004 LoRA extraction model | GenAI evaluation harness: groundedness, citation accuracy, abstention, injection, entitlement tests, release gates, human review |
| Agentic AI | Systems that plan and take actions (call tools, execute transactions) with some autonomy | **Out of scope** (footnote 3) — firm's own AI governance | **None in FinIntel AI.** The copilot retrieves and drafts; it takes no actions, calls no external tools and cannot change data | Would need action-level controls: permission scoping, human approval of actions, kill switch, action logging |

## 3. Boundary cases (judgement calls, documented)
- **Embedding model (GA-002) and cross-encoder reranker (GA-003):** non-generative AI, so their *type* is in scope,
  but they are only components of an out-of-scope generative system. Treated under AI governance with third-party
  model principles borrowed from SR 26-2 §VII (understand design and data; measure performance on our own data).
- **Bond analytics (PA-001):** contains no estimation, but applies financial theory (present value, duration) to
  produce estimates — treated as a model, validated numerically.
- **Research alerts:** deterministic rules that *consume* model outputs. Not a model, but they inherit DM-001's use
  restrictions (aggregate model risk, §III).
- **A GenAI system that outputs a number:** if an LLM were used to estimate a quantity (e.g. a PD), it would still be
  generative and out of SR 26-2 scope — but this project prohibits it: all financial numbers come from deterministic
  code or the governed quantitative model.

## 4. What changes in practice between the categories
| Control | Traditional / non-generative (SR 26-2 principles) | Generative / agentic (firm AI governance) |
|---|---|---|
| Ground truth | Observable outcomes (default, proxy events) | Expected facts, evidence spans, refusal behaviour |
| Core validation | Conceptual soundness, outcomes analysis, benchmarking | Groundedness, citation accuracy, abstention, robustness to adversarial input |
| Stability | Coefficients, PSI, back-testing | Prompt/model version drift, regression suites |
| Security | Data quality, access to model | Prompt injection, data exfiltration, entitlement leakage |
| Change trigger | New data, features, method, recalibration | New prompt, model version, retriever, corpus |

## 5. Interview-ready summary
"SR 26-2 is principles-based guidance for banks, mostly above $30bn. It covers traditional quantitative models and
non-generative AI, explicitly excludes generative and agentic AI, and excludes deterministic rule-based tools from the
definition of a model. In my project the XGBoost distress model gets full SR 26-2-style development and validation;
the RAG copilot is governed by a separate evaluation framework; and the limit rules are change-controlled tools. I
never claim SR 26-2 applies to an asset manager directly."
