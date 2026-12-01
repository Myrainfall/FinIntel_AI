# Asset-management functions (fourth development round)

FinIntel now behaves like an internal application of a fictional institutional credit manager, the
**Harborview Credit Fund**, organised around three business functions: investment research, portfolio
management and operational efficiency. All three run on the platform built in earlier rounds — the same
RAG engine (GA-001), model registry and governance store, release gates and evaluation artefacts.

> **Data and scope.** Positions, prices, internal ratings, policies, analyst notes, trades and the
> operations log are **synthetic** and labelled as such in every file and screen. Issuer financials are
> public SEC XBRL data; 10-K excerpts are public filings. The workflows are generic industry patterns
> written for this demonstration. They do not describe, and make no claim to replicate, the systems or
> procedures of Prudential or any other firm.

Code: `finintel/am/` · API: `/api/am/*` (`finintel/api/am_routes.py`) · UI: *Workbench*, *Research Desk*,
*Risk & Compliance*, *Operations Center*, *Business Case* · Data: `scripts/build_am_data.py` → `data/am/`
· Tests: `tests/test_am.py` · Business case (generated): `docs/ASSET_MANAGEMENT_BUSINESS_CASE.md`
· Demo: `docs/DEMO_PM_SCENARIO.md`.

## 1. The synthetic institution

| Element | What exists | Where |
|---|---|---|
| Fund | NAV $157.4m, 24 fixed-rate bonds of 24 real SEC filers, 10 sectors, benchmark sector weights | `data/am/fund.json`, `data/portfolio/holdings.csv` |
| Policies | IPS-001 investment policy (limits, credit quality, lists, model use), IPS-002 watch-list and distress review, IPS-003 stress testing; plus OP-001…005 procedures | `data/corpus/synthetic/IPS-00*.docx` (ingested by the RAG engine) |
| Research | 30 research reports (two dated versions for 15 issuers), 16 credit updates, 3 sector notes, 4 IC memoranda, 96 structured analyst notes (24 issuers × 4 years) | corpus + `data/am/research_notes.csv` |
| Compliance | restricted list and watch list, readable only by the compliance role | `compliance_restricted_list.docx`, `data/am/compliance_lists.json` |
| Operations | 2,000-trade settlement file with seeded exceptions; one week of operations activity (60 events) | `data/ops/`, `data/am/workflow_events.csv` |
| Test cases | 14 proposed trades with hand-authored expected compliance outcomes | `data/am/proposed_trades.csv` |

Analyst notes are not free text invented for effect: each is produced by the documented rule in
`scripts/build_synthetic_corpus.outlook()` from the issuer's real reported leverage, ROA, equity sign and
operating cash flow. The rule is deliberately mechanical — it calls Microsoft "Negative" in 2024 because
ROA fell four points — and that crudeness is disclosed wherever outlooks are shown. A test checks that
the notes agree with the 30 PDF reports derived from the same rule.

## 2. Functions, workflows and controls

For every workflow the business case records the hypothetical manual workflow, the automated workflow,
**measured** automated runtime, **assumed** manual and review minutes, **measured** accuracy where a
ground truth exists, risks, required human oversight and governance controls. Full table:
`docs/ASSET_MANAGEMENT_BUSINESS_CASE.md` (regenerate with `make am`).

### 2.1 Investment research

| Capability | Implementation | Accuracy evidence (measured) | Oversight / controls |
|---|---|---|---|
| Cross-company comparison | Eight ratios + revenue growth from SEC XBRL, ranks, prior-year change (`research.compare_issuers`) | Ratios equal to the panel (test); 84% field coverage for the 4 deteriorating issuers — interest expense is not tagged by some filers and is shown as n/a, never imputed | Analyst spot-checks against filings; PA-001 lineage |
| Research document Q&A | GA-001 hybrid retrieval, entitlement pre-filter, cited extractive answers | Held-out benchmark: correctness 0.80, Recall@5 0.86, 0 unauthorised citations | Analyst opens cited source; GA-001 release gates (currently **not met**) |
| Outlook changes over time | Latest vs previous note for every issuer; transition matrix | Deterministic; 8 downgrades in the latest notes; persistence 25% (the rule is volatile) | Head of Credit Research confirms |
| Risk factor extraction | Issuer 10-K passages via RAG, then GA-004 (opt-in) or keyword tagging | GA-004 real-text F1 0.40, raw hallucination 0.20 → not adopted as default (`FINETUNING_EXPERIMENT_REPORT.md`) | Every item reviewed; extraction pre-fills, never replaces |
| Corporate distress alerts | IPS-002 §1 triggers: DM-001 state/flag/top quintile, price < 85, CCC bucket, outlook downgrade to Negative | Deterministic rules; 8 holdings triggered, 4 need an IC memo (LUMN, AMC, AAL, XRX) | DM-001 restricted to triage (not PDs); alerts never trade |
| IC memorandum | Triggers, comparison table, outlook history, cited evidence, migration/default stress, restriction status, model status table, decision options, sign-off | Evidence audit: 27 statements, 10 cited, 17 calculated, 1 fragment removed, support rate 1.0 | PM and Head of Credit Research sign; committee decides |
| Evidence-backed summary | Issuer dossier (score drivers, position, research history, cited answers) | Answers abstain when unsupported | OP-003 §3 AI-drafting rule |

### 2.2 Portfolio management

| Capability | Implementation | Evidence | Oversight / controls |
|---|---|---|---|
| Issuer and sector exposure, weights | Market-value weights, active sector weights vs benchmark, sector active share 15.2% | Unit-tested bond maths (PA-001 validated) | Risk daily review |
| Concentration | Top-5 weight, issuer HHI, effective number of issuers 20.3 | Deterministic | — |
| Restriction monitoring | IPS-001: issuer, sector, sub-IG, CCC, duration, distress-flag weight, **average rating**, enhanced monitoring | Finds a live breach: MV-weighted average rating 10.31 on a 1–19 scale (between BBB- and BB+) vs a BBB- floor — a rule present in the policy but **absent from the limit system** | Cure plan within 2 business days (OP-002) |
| Pre-trade checks | Universe → compliance lists → enhanced monitoring → oversell → post-trade limits; an existing breach blocks only trades that worsen it | 14/14 hand-labelled cases (status and rule); two of my own labels were wrong at first and corrected with the arithmetic recorded in the data file | Compliance reviews every BLOCK/REVIEW; list membership hidden from non-compliance users |
| Credit quality distribution | By rating and bucket, MV-weighted average with between-notch display (no rounding a breach away) | Deterministic | Ratings are internal and illustrative |
| Scenario analysis | Six hypothetical rate/spread scenarios, full repricing; recession −4.98% NAV vs IPS-003 6% escalation / 8% tolerance | PA-001 | Risk challenges scenario design |
| Stress testing | Two-notch migration of flagged issuers (−0.46% NAV, CCC limit breached passively), jump-to-default at 40% recovery (−4.75% NAV), reverse stress: 253bp uniform widening = −10% NAV | Reverse-stress root verified by repricing (test) | Spread table is illustrative; recorded as PA-001 change pending revalidation |
| Risk indicators | Duration 4.31, DV01 $67.8k, CS01, spread 285bp vs illustrative 4% risk-free, DTS 1,033, VaR95 1m $1.37m (synthetic history) | VaR illustrative only (35 synthetic monthly returns) | — |
| Quant model integration | DM-001 status/percentile per position, distress-flag weight in limit L6, model governance status shown | DM-001 OOT AUC 0.84 (validated with restrictions) | Use restriction: triage only, no sizing |

### 2.3 Operational efficiency

| Capability | Implementation | Evidence | Oversight / controls |
|---|---|---|---|
| Policy and procedure assistant | GA-001 restricted to `policy`/`procedure` documents; quotes with section citations; version-aware | Inherits GA-001 benchmark (correctness 0.80) | User opens cited section for any decision |
| Document classification | Document-level, leave-one-document-out; TF-IDF + logistic regression vs bge-small centroid | 94.8% accuracy / macro-F1 0.86 (majority baseline 39%); centroid 89.6% at 0.03 s for all documents. Synthetic, templated corpus overstates real accuracy | OPS-002 (low tier); classification never grants access |
| Structured information extraction | Numeric limits extracted from IPS-001 with section and quote | 7/7 fields correct against hand labels | Compliance confirms against the signed policy |
| Exception identification | One prioritised register: 122 settlement exceptions, the average-rating breach, 3 policy-system gaps, 4 distress reviews, 4 limit warnings — each with owner, due date and governing rule | Settlement rules: recall 1.0 vs 0.10 for a 10% manual sample (seeded synthetic data) | Owners per OP-001/OP-002/IPS-002 |
| Automated report preparation | Monthly risk report (summary, restrictions, sector vs benchmark, scenarios, reverse stress, concentration) in 0.3 s | Every figure produced by code (none typed) | Risk reviews and signs |
| Workflow summarisation | Deterministic digest of the activity log (counts by team/type, net open exceptions, max PSI) | Counts equal independent pandas counts (test) | Head of Operations edits before sending |

**Control findings the platform surfaced** (from synthetic data, not planted to make a point, and listed in
the exception register): (1) IPS-001's average-rating floor is not monitored by TL-001 and is currently
breached; (2) IPS-001 says warnings fire at 90% of a limit, but the system's warning levels are 80–93%;
(3) limit L6 (distress-flag weight ≤ 10%) has no basis in IPS-001. In a real firm each would go to the
policy owner and the limit-system change process.

## 3. Time savings: what is measured and what is assumed

`time saved per unit = manual minutes − (review minutes + measured runtime)`. Runtimes are measured by
executing every workflow on a 4-vCPU CPU container (all under 5 s; the IC memo is the slowest at 4.7 s).
Manual minutes, review minutes and monthly volumes are **hypothetical assumptions** in
`config/am_workflows.yaml` — change them and re-run. Under those assumptions the platform releases about
**142 analyst-hours per month** (research 60, portfolio 43, operations 38). The honest reading:

* The automation itself is nearly free; the remaining cost is human review, which the assumptions keep
  deliberately (25 of 45 minutes for risk extraction because the extractor misses half the risks; 60 of
  240 minutes for the IC memo because every citation must be checked).
* For settlement exceptions the main gain is coverage, not time: recall rises from ~10% to 100% while
  analyst minutes fall only 39%.
* Hours released are capacity, not headcount. The numbers are only as good as the assumptions, which a
  firm would replace with a time-and-motion study before any budget decision.

## 4. Governance applied to the new functions

| Component | Inventory | Status (seeded) | Why |
|---|---|---|---|
| Pre-trade rules engine | TL-002 (new) | in development | Deterministic tool, outside SR 26-2's model definition; regression-tested; needs independent review before production |
| Document classifier | OPS-002 (new) | in development | Statistical model, low tier; proportional validation |
| New stress methods | PA-001 change request | PA-001 **under review** | Migration, default, reverse stress and VaR are methodology changes → revalidation required |
| Policy assistant and memo evidence | GA-001 change requests (new use) | pending | A new use of a GenAI system needs evaluation for that use |
| Distress model | DM-001 | in use, with restrictions | Used only for triage and limit L6 |

The PM scenario's last step reads these records and tells the user which models the memo relied on with
caution (PA-001, TL-002, GA-001). Two governance defects were found and fixed while building this:
approvals never closed earlier change requests (DM-001 showed two stale "pending revalidation" changes),
and re-running the governance seed appended duplicate registry promotions.

## 5. Limitations

* One fictional fund, 24 positions; all positions, ratings, policies and notes are synthetic.
* Hand-labelled test sets are small (14 trades, 7 policy fields): they are regression tests, not
  statistical estimates.
* The RAG benchmark was measured before the three policy documents were added; re-measured in the review round.
* No real identity provider, no real OMS/custodian feeds, no intraday pricing.
