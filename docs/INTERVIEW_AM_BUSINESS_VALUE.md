# Interview questions: how AI creates business value in an asset-management firm

Answers are grounded in what FinIntel actually built and measured (`docs/ASSET_MANAGEMENT.md`,
`docs/ASSET_MANAGEMENT_BUSINESS_CASE.md`). This is a personal portfolio project on synthetic business
data; it is not production experience and does not describe any real firm's systems. Levels: **B** basic,
**I** intermediate, **A** advanced. Practise answering in your own words before reading the model answer.

## A. Where the value is

**1. (B) Name three places AI creates value in an institutional credit manager, and what kind of value each is.**
Research (analyst capacity: less time finding and copying evidence, more time judging it), portfolio
management (risk reduction: restrictions checked on every trade and every day rather than sampled), and
operations (coverage and consistency: every settlement checked, every policy rule reconciled). Only the
first is mostly "time saved"; the other two are mostly "errors not made", which is harder to price but
often worth more.

**2. (I) In FinIntel the automated runtime of every workflow is under 5 seconds. Why is the time saving still only 39-92% per task, not ~100%?**
Because the remaining cost is human review, and the review cannot be removed where accuracy is imperfect:
25 of 45 minutes remain for risk extraction because the extractor misses more than half the annotated risks
on real 10-K text; 60 of 240 for an IC memo because every citation must be checked. The value of AI is
bounded by accuracy times the cost of a missed error, not by compute speed.

**3. (I) The business case says 142 hours a month. How would you defend or attack that number?**
Defend: runtimes and accuracy are measured, the formula is explicit, and assumptions are in one config file.
Attack: manual minutes and volumes are hypothetical, not from a time-and-motion study; hours released are
capacity, not cost savings, unless they are redeployed or avoid a hire. I would present it as a range with
the assumptions shown and propose measuring a two-week baseline before any budget decision.

**4. (A) For settlement exceptions, analyst minutes fall only 39% but recall rises from ~10% to 100%. Which number would you lead with to a COO, and why?**
Recall. A 10% sample means ~90% of failed or mismatched trades are found late, by a counterparty or not at
all; the cost of one missed large fail (claims, buy-ins, client impact) can exceed a year of analyst time.
Lead with risk reduction, then show the time number as a secondary benefit.

**5. (I) Which FinIntel function would you deploy first in a real firm, and why?**
The deterministic ones with measurable ground truth and low model risk: restriction monitoring and
pre-trade checks (TL-002), policy-to-system reconciliation, and the automated risk report. They are
auditable, their errors are testable, and they found real control gaps in the synthetic data (an
unmonitored average-rating floor). GenAI drafting comes second, behind evaluation gates.

**6. (A) Why can't you just quote "AI saves X% of analyst time" from a vendor study?**
Savings depend on the firm's document mix, review standards, error costs and existing tooling. A study's
baseline is not yours; its accuracy was measured on its data. FinIntel's own numbers show how sensitive the
result is: the same extractor saves 44% at 25 review minutes and nothing if analysts must re-read the whole
filing because they do not trust it.

## B. Research

**7. (B) What does the IC memo generator do, and what does it refuse to do?**
It assembles triggers, an SEC-based comparison, outlook history, cited evidence, stress impact, restriction
status and model status into a draft, and drops unsupported or fragmentary statements (1 removed in the demo).
It does not recommend: it lists hold / reduce / exit for the PM to decide, and requires sign-off.

**8. (I) Every memo statement carries a citation or a [calc] tag. Why is that the key design decision?**
It makes the memo checkable: a reviewer can verify each sentence against a source or a function, and the
evidence audit (statements, cited, calculated, removed) becomes a quality metric. It also enforces the
policy that figures come only from approved systems, never from a language model.

**9. (I) The outlook rule called Microsoft "Negative" in 2024. What does that teach about rule-based research signals?**
Mechanical rules are transparent but brittle: a one-point ROA decline from a very high level is not credit
deterioration. In practice the rule would be a screen that an analyst overrides with a recorded reason, and
override rates would be monitored. I disclosed it rather than tuning the rule until the demo looked good.

**10. (A) Cross-company comparison shows interest coverage as n/a for some issuers. Should you impute it?**
No, not silently. The XBRL tag is missing for those filers; imputing from another line (e.g. "interest paid")
would mix definitions across issuers and distort ranks. Show the gap, rank on the remaining metrics, and if
needed add a second, clearly labelled metric sourced from the cash-flow statement.

**11. (A) A PM asks the copilot a question and gets a confident, cited answer that is wrong. Where can that come from, and what limits the damage?**
Wrong chunk retrieved (held-out Recall@5 is 0.86), right chunk but stale version, or a sentence quoted out of
context. Damage is limited by: citations the reviewer can open, abstention when evidence is weak, as-of
version control, and the policy that answers are drafts, not decisions. Strict citation accuracy (0.38) is the
weak metric and is reported as a failed release gate.

## C. Portfolio management

**12. (B) Why does the pre-trade engine allow some buys while the portfolio is in breach?**
Because blocking every trade during a passive breach would also block the trades that cure it. The rule is: a
new breach blocks; an existing breach blocks only trades that worsen the breached metric (buying AAA improves
the average rating and passes; buying B+ worsens it and is blocked).

**13. (I) Why does the engine tell a PM "compliance pre-clearance required" instead of "restricted list"?**
Restricted-list membership can itself be material non-public information (it often signals a pending deal).
Need-to-know: Compliance sees the reason; others see the action required. The same separation applies in the
API, the evaluation endpoint and the business-case output.

**14. (I) Two of the hand-authored expected outcomes were wrong. What does that say about test design?**
The labels were written without doing the arithmetic (one ignored the average-rating rule, one assumed a
limit breach that was really 39.4% vs 40%). Expected outcomes must be derived independently and with the
calculation recorded; I corrected them, recorded the hand calculation in the data file and kept the history.
A test suite that only ever agrees with the code is not evidence.

**15. (I) Explain the reverse stress test result: 253bp uniform widening loses 10% of NAV.**
Find s such that Σᵢ MVᵢ·(P(yᵢ+s)/P(yᵢ) − 1) = −0.10·NAV by Brent's method, repricing every bond fully. It answers
"how bad must it get" rather than "what if", which is more useful for risk appetite: compare 253bp to
historical spread moves and decide if the tolerance is adequate.

**16. (A) The migration stress uses an illustrative rating-to-spread table. How would you replace it?**
Estimate spreads by rating and duration bucket from observable bond or CDS data, refreshed monthly, with
sector adjustments; treat the table as model input under change control (it is why PA-001 is under review).
Validate by back-testing: did past downgrades move spreads by roughly the table's difference?

**17. (A) Should DM-001 distress scores feed position sizing? Answer as the validator.**
No. They are relative rankings trained on an accounting proxy label, calibration drifts out of time, and
discrimination is weaker for new firms. Approved use is triage and limit L6 monitoring. Using them for sizing
is a new use requiring revalidation for that use and calibrated default probabilities, which the model does not produce.

**18. (I) Why is "effective number of issuers" (1/HHI = 20.3) more informative than "24 positions"?**
Positions are unequal: the effective number counts how many equal-weight issuers would give the same
concentration. It moves when weights change even if the count does not, and it is what diversification
arguments actually depend on.

## D. Operations

**19. (B) What did the policy-to-system reconciliation find, and why is that valuable?**
That IPS-001's average-rating floor is not monitored (and is currently breached), that warning levels in the
system are 80-93% of limits while policy says 90%, and that one system limit has no policy basis. These are
control gaps a sampling-based review rarely catches, found by extraction plus comparison in under a second.

**20. (I) The document classifier reaches 94.8% leave-one-document-out. Why would you still not trust it for access control?**
Classification is probabilistic and the corpus is synthetic and templated, so real accuracy will be lower; a
misclassified confidential document must never become visible. Access is set by the document owner and
enforced before retrieval; the classifier only routes.

**21. (I) Why compare TF-IDF + logistic regression with an embedding centroid?**
To justify complexity: the embedding approach is faster (0.03 s for all documents) and needs no training, the
linear model is more accurate here (94.8% vs 89.6%). Picking the simpler, more accurate model for routing and
keeping the other as a challenger is the same reasoning as any champion/challenger choice.

**22. (I) The workflow summary uses no language model. Isn't that a missed opportunity?**
For a status digest the content is counts; a template over exact aggregates is 100% accurate and free. An LLM
adds fluency but introduces a chance of miscounting. Use GenAI where language is the product (drafting
narrative from verified facts), not where arithmetic is.

## E. Risk, oversight and governance

**23. (B) What human oversight does every AI output in FinIntel retain?**
A named person reviews and signs (PM and Head of Credit Research for memos; Compliance for blocks; Risk for
reports); alerts and drafts never execute trades; overrides and decisions are logged in the audit chain.

**24. (I) Why was the pre-trade engine registered as TL-002 if it is "not a model"?**
SR 26-2 excludes deterministic rule-based processes from its model definition, but they still need inventory,
ownership, change control and testing because they control real risk. Registering it makes the PM scenario
show that it is still "in development".

**25. (A) Adding migration, default and reverse stress put PA-001 "under review". Isn't that bureaucracy?**
It is the control working: new methodology inside a validated model invalidates the validation for those
outputs. The cost is a disclosure in the memo until revalidation; the alternative is decision-makers relying on
an unvalidated spread table without knowing it.

**26. (A) What are the main financial risks of these automations, and which control addresses each?**
False pass in pre-trade (limit breach, regulatory issue) - regression tests, Compliance review of blocks,
policy reconciliation. Wrong evidence in a memo (bad decision) - citations, evidence audit, sign-off. Misused
model score (mis-sizing) - use restrictions shown at the point of use. Leakage of restricted information
(MNPI) - pre-retrieval ACL, reason redaction. Silent drift - monitoring alerts (PSI) and release gates.

**27. (A) How do operational risks differ from model risks here?**
Operational: stale inputs (prices, lists), a rule coded differently from policy, a job not run. Model:
methodology or calibration wrong for the use. FinIntel's reconciliation and exception register address the
first; validation, findings and change requests address the second. Both feed the same audit trail.

**28. (I) What happens if a policy document is updated but the system limits are not?**
The reconciliation flags MISMATCH or NOT_MONITORED on the next run and opens a register item owned by Risk /
Compliance with a 10-day due date. Version-aware retrieval means the assistant quotes the new text from its
effective date, so the two can be compared.

## F. Judgement and scaling

**29. (A) The firm wants to replace analysts' first-pass 10-K reading with the fine-tuned extractor. What do you say?**
Not yet: real-text recall 0.43 and raw hallucination 0.20 failed the pre-declared rule. It can pre-fill a
review with grounded items while rejected items stay visible. The path to more: human-labelled real training
text, a larger or hosted model behind the same guard, and a new pre-declared test.

**30. (A) What would you measure in a pilot to prove value?**
Baseline and pilot time per task (logged, not estimated), error rates found in second review, recall of known
issues (seeded tests), override rates, user adoption, and incidents (wrong citation, access errors). Decision
rule declared before the pilot, same as the fine-tuning experiment.

**31. (A) What breaks first if 50 PMs use the IC memo generator at once?**
The memo is ~5 s single-threaded and calls retrieval several times; CPU-bound reranking and an in-process index
would saturate. Remedies: retrieval as a separate service with an ANN index and cached embeddings, async
generation jobs, per-user rate limits; the deterministic analytics are cheap and cacheable.

**32. (I) How do you stop the "AI-generated" label from becoming meaningless boilerplate?**
Tie it to something checkable: the evidence audit counts, the model-status table and the decision-options
section. A reviewer who sees "10 cited, 17 calculated, 1 removed" has a reason to look at the 10.

**33. (A) Where would a large commercial LLM change the economics of this platform?**
Drafting narrative and extraction quality on real filings would improve, at the cost of API fees, data-transfer
controls and vendor risk (third-party model governance). The guard, citations, ACL and evaluation gates stay;
the decision should be another pre-declared comparison on the frozen real test set.

**34. (B) In one sentence, what business value does FinIntel demonstrate?**
That research, portfolio and operations workflows can be automated to seconds while every number stays
computed, every statement stays cited, every model's status is visible at the point of use, and every decision
stays with a named human.

**35. (A) What would make you cancel this programme?**
If, in a measured pilot, review time does not fall because users do not trust the outputs; if second review
finds error rates above the manual process; or if a control (ACL, pre-trade) fails in a way tests did not
predict. Each is measurable, which is why the measurement framework is built first.
