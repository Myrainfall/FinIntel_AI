# Demonstration scenario: a portfolio manager reviews deteriorating issuers

One continuous story through the platform, about 10 minutes. Run it in the UI (*Workbench → PM Scenario*,
user `pat.pm`) or from the command line: `make demo` (writes `artifacts/am/demo/pm_scenario.json` and
`artifacts/am/demo/ic_distress_memo.md`). All numbers below are from the committed run; the fund is
synthetic, the issuer financials are real SEC data.

## Setting
Pat is the PM of the (fictional) Harborview Credit Fund: $157.4m NAV, 24 corporate bonds. The weekly
IPS-002 distress screen is due, and the investment committee meets on Thursday.

## Step 1 - Identify deteriorating issuers (Workbench / Research Desk)
The screen applies IPS-002 §1 triggers to every holding: the distress-proxy model (DM-001), bond price
below 85, internal rating CCC+ or below, and research outlook downgrades.
* 8 holdings have at least one trigger; **4 have two or more** and therefore need an IC memorandum:
  Lumen (4 triggers), AMC (3), American Airlines (2), Xerox (2). Together 7.4% of NAV.
* Ford has one trigger (outlook Stable → Negative) - watch, no memo.

*Say:* the model is one trigger among several; its scores are rankings, not default probabilities, and
by policy they never size positions.

## Step 2 - Investigate the research evidence (Research Desk)
* **Cross-company comparison** (FY2025 SEC XBRL): liabilities exceed assets at Lumen (103%), AMC (124%) and
  American Airlines (106%); AMC's operating cash flow is negative. Interest coverage shows n/a for two
  issuers because they do not tag interest expense - the system shows the gap rather than guess.
* **Outlook history**: Lumen went Positive (2025) → Negative - Watch (2026).
* **Document Q&A**: "What do the filings and research say about liquidity and refinancing for LUMN?" returns
  quoted sentences with page citations, from documents Pat is entitled to read. Switch the user to
  `ana.analyst` and ask about the IC memos: they are not retrieved (confidential), and the restricted list
  is never visible outside Compliance.

## Step 3 - Quantify the portfolio impact (Risk & Compliance)
* A two-notch downgrade of the four issuers costs −$0.63m (−0.40% of NAV) and pushes the CCC bucket over its
  5% limit - a *passive* breach under OP-002 §4.
* Jump-to-default at 40% recovery: −$6.03m (−3.83% of NAV).
* Restriction monitor: the portfolio's average internal rating is between BBB- and BB+, below IPS-001's
  BBB- floor - a breach that the limit system does not monitor (see the exception register).
* Pre-trade: try `BUY CCL 5` → blocked (issuer limit); `BUY XRX 1` → blocked with "compliance pre-clearance
  required" (Pat is not told why; switch to `carl.compliance` to see the restricted-list reason).

## Step 4 - Generate the report (Workbench step 4 or Research Desk → IC memorandum)
FinIntel drafts the distress-review memorandum in about 5 seconds: triggers, comparison table, outlook
history, cited evidence, stress impact, restriction status, a model-status table, decision options and a
sign-off block. The evidence audit reports 27 statements: 10 cited to documents, 17 tagged as calculations,
and 1 retrieved fragment removed because it was a table-of-contents line, not evidence.

*Say:* the memo has no recommendation; it lists hold / reduce / exit for Pat to decide and record.

## Step 5 - Review the models' validation status (Workbench step 5 / Model Risk Mgmt)
Before sending the memo Pat checks every model it relied on:
| Model | Status | Reliance |
|---|---|---|
| DM-001 distress-proxy (XGBoost v2) | in use, approved with restrictions; 7 open findings | OK within restrictions (triage only) |
| PA-001 bond analytics | **under review** - new stress methods pending revalidation | rely with caution, disclose |
| TL-001 limit rules | in use | OK |
| TL-002 pre-trade engine | in development | rely with caution |
| GA-001 research copilot | pending validation; two new uses pending | rely with caution, disclose |

*Say:* this is the point of integrating governance into the workflow: the PM sees, at the moment of use,
that the stress figures come from a method not yet revalidated, and the memo says so.

## Close
Pat records the decision; nothing in FinIntel executes trades. Everything shown was computed by code
(bond maths, rules, ratios) or quoted from documents with citations; the only generative component used
is retrieval-and-quote, and the fine-tuned extractor stays off by default because it failed its
pre-declared adoption rule.
