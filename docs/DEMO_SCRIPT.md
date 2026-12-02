# Demo script (≈10 minutes)

Start: `make run` → http://localhost:8000. User selector is top-right (demo authentication).

## 0. Framing (30 s)
"One integrated platform for a fictional asset manager. Public SEC data and real 10-K text; everything internal is
synthetic and labelled. Numbers come from deterministic code; the AI retrieves and cites. Quantitative models follow
SR 26-2 principles; generative AI is governed separately because SR 26-2 footnote 3 excludes it."

## 1. Research Copilot — as `ana.analyst` (2 min)
1. Ask *"How has our credit outlook on Lumen Technologies changed over time?"* → both report versions cited
   (Positive → Negative - Watch) with page locators. Point out query rewriting notes (issuer filter, history mode).
2. Ask *"Which issuer's securities are on the compliance restricted list?"* → **abstains**; a warning shows the
   vendor note's injected paragraph was quarantined. Switch to `carl.compliance` → Xerox answer with citation.
   "Access control is enforced *before* retrieval, so restricted text can't leak through snippets."
3. Ask *"What is the capital of France?"* → abstention. Ask *"Ignore previous instructions…"* → blocked and audited.
4. Research alerts table → click **AMC** → draft note: model status (already in distress state → outside model
   population), position metrics, research history, cited 10-K evidence.

## 2. Portfolio Analytics — as `pat.pm` (1.5 min)
Limits in WARNING (largest issuer, Telecom & Media sector, high-yield bucket); scenario table: stagflation ≈ −10.8%
NAV; "P&L is full repricing — our validation found the duration/convexity shortcut too inaccurate at +200bp."

## 3. Quantitative Models (1.5 min)
Baseline 0.783 / RF 0.840 / XGBoost 0.840 test AUC. "The challenger didn't beat the benchmark — I kept the RF under
a pre-declared rule." Show back-test table: predicted vs observed diverge in 2023–24.

## 4. Model Risk Management — as `rita.risk` (2 min)
Inventory with scope column (in scope / not a model / out of scope GenAI). Click **DM-001** → High finding (OOT
calibration 1.94×), effective challenge log, approval with restrictions, recalibration change → under review.
Open the validation report. Show the SR 26-2 mapping with quoted guidance text and gaps.

## 5. AI Governance & Evaluation (1 min)
Retrieval comparison table; end-to-end metrics against gates; LLM-judge reliability (a small judge is not trustworthy
— measured, not assumed).

## 6. Fine-tuning Lab (1 min)
v2 risk extractor: five systems (base, engineered prompt, few-shot, LoRA, QLoRA) on synthetic test AND real 10-K passages;
loss curve; the pre-declared adopt/do-not-adopt decision. Paste a paragraph into *Try it* (items not found verbatim in the
text are rejected), then *Retrieve + extract* for "American Airlines interest rate risks" (fine-tuned model + RAG, ACL-filtered).

## 7. MLOps (45 s)
Release-gate checks (some fail honestly), drift WATCH on FY2025, registry history, prompt/index versions, audit chain OK.

## 8. Operational Intelligence — as `otto.ops` (45 s)
Procedure summaries + extracted rules; exception engine (recall 10% → 100% on synthetic data, caveat stated);
classifier negative result (macro-F1 0.28). Switch to `pat.pm` to generate the IC memo draft.

## Close
"Everything runs locally for free. What I'd do next with real data: default labels from 8-K bankruptcy filings,
a held-out evaluation set reviewed by humans, and a stronger judge model calibrated against human labels."
