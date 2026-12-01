# Learning module 08 — Operational intelligence (Module G)

## 1. What was implemented
Procedure search (copilot filtered to procedures), workflow summaries, regex-based structured extraction of
deadlines/amounts/percentages/roles, a settlement-exception rule engine implementing OP-001 v2 (T+1, 0.25%
tolerance, $2m PM escalation, repeat-counterparty reporting), a before/after evaluation, a document-type classifier
(OPS-001), and AI-assisted drafting of research notes and IC memos from computed figures plus cited evidence.

## 2. Why
Operations work is rule-heavy: deterministic rules give full-population coverage and auditability; ML is used only
where rules are impractical (classification), and generation only drafts text that humans approve.

## 3. How it works
- Exception rules: `late = settled > contractual ∨ (unsettled ∧ contractual ≤ as_of)`;
  `break = |custodian − OMS| / OMS > 0.25%`; repeat counterparty = ≥3 exceptions in any 30-day window.
- Before/after: BEFORE = legacy manual review of a random 10% sample (simulated 50 times); AFTER = rules on 100%.
- Classifier: TF-IDF (uni+bi-grams, sublinear tf) → class-balanced logistic regression; **GroupKFold by document**
  so chunks of one document never appear in both train and test.

## 4. Alternatives
LLM zero-shot classification; layout-aware extraction with Azure Document Intelligence custom models; process
mining on OMS logs; anomaly detection for unknown exception types.

## 5. Evaluation (measured)
| Metric | Before (10% manual sample) | After (rule engine) |
|---|---|---|
| Recall of 122 seeded exceptions | 10.3% (5–95%: 6.1–15.2%) | 100% |
| Precision | n/a | 100% |
| Items requiring analyst review | 200 | 122 |
| Analyst time (ASSUMED 3 min/check) | 600 min | 366 min |
**Caveat:** the synthetic exceptions were generated with the same definitions the rules check, so 100% recall shows
coverage of defined rules, not real-world accuracy. Analyst minutes are an assumption, not a measurement.

Classifier: accuracy 90.5% vs majority-class baseline 78.2%, but **macro-F1 0.28** — procedures (27 chunks) and
IC memos were essentially never identified under document-grouped CV. With 30 documents the training set is far too
small. OPS-001 stays in development (not approved).

## 6. What can go wrong
Rule drift when procedures change (we version procedures and the rules cite OP-001 v2); accuracy paradox in
imbalanced classification (seen here); chunk-level leakage in CV (prevented by grouping); AI drafts with invented
numbers (prevented: figures come only from analytics functions).

## 7. What the experiment demonstrated
Coverage gains from deterministic automation are large and cheap; the ML classifier result is a useful negative:
headline accuracy hid failure on every minority class.

## 8. Relevance
Prudential's posting highlights operational efficiency; the defensible story is measured before/after with explicit
assumptions, not "AI saved 80% of time".

## 9–10. Interview questions
1. **Why rules for settlement exceptions instead of ML?** The definition is regulatory/contractual and must be
   exact, explainable and complete; ML adds error without benefit.
2. **Your classifier has 90% accuracy — ship it?** No: macro-F1 0.28; majority baseline 78%; minority classes fail.
3. **Why GroupKFold?** Chunks of the same document are near-duplicates; random folds would leak.
4. **How do you measure time savings honestly?** Measure task time in a pilot (time-and-motion or system logs);
   until then label it an assumption, as here.
5. **How do you keep extraction rules current?** Re-extract when a procedure version changes; diff extracted rules.
6. **Where would an LLM help?** Summarising exception root causes, drafting counterparty emails — with review.
7. **How would you validate the IC memo drafter?** Fact-check every number against source functions (deterministic
   test), citation correctness, reviewer sign-off.
8. **How do you avoid alert fatigue?** Priority scoring (our research alerts rank by number/severity of signals).
9. **What about 4-eyes control?** Drafts are labelled DRAFT and require human approval; actions are audited.
10. **How does date-aware retrieval matter in ops?** Answers must follow the procedure in force on the date in
    question (v1 T+2 vs v2 T+1).

## 11. Code to inspect
`finintel/ops/workflows.py` (detect_exceptions, before_after_evaluation, train_classifier, ic_memo_markdown) ·
`finintel/research.py` · `artifacts/ops/*.json`.

## 12. DIY experiment
Change `make_settlements` so 1% of price breaks are 0.2% (below tolerance) but labelled as exceptions by a human;
rerun `before_after_evaluation()` and observe the rule engine's recall drop — this simulates rules lagging business reality.
