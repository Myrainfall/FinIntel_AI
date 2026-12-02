# Interview guide — quantitative credit modelling, independent validation and SR 26-2 (55 questions)

Every question has: **Answer** (with the mathematics where relevant), **Example** (numbers from this project where
possible — `docs/models/MDD_DM-001_v2.md`, `docs/models/VR_DM-001_v2.md`), and **Common mistake**.
Project numbers are from a demonstration on public SEC data with a *proxy* label; say so when you use them.

---
## A. Data, labels and design (1–10)

**1. How do you define the target for a corporate distress model when defaults are not observed?**
*Answer.* Choose an observable event that is economically close to default and measurable without look-ahead:
bankruptcy filings, payment default, distressed exchange, rating to D — or, failing those, an accounting proxy. Write
it as a function of data available only after the observation date: `y(t) = 1[event occurs in (t, t+h]]`.
*Example.* DM-001 uses `D(t) = 1[equity ≤ 0 ∨ (EBIT/interest < 1 ∧ CFO < 0)]`, `y(t) = 1[D(t)=0 ∧ D(t+1)=1]`; event rate 5.1%.
*Common mistake.* Calling a proxy model a "PD model", or defining the label with data from the same period as the features.

**2. What is censoring and why does it matter here?**
*Answer.* An observation is censored when the outcome is unobserved because the subject leaves the sample (stops
filing, is acquired, goes bankrupt). If exits correlate with risk, dropping them biases the label (missing not at random).
*Example.* In the validation, top-decile firms stopped filing 15.8% of the time vs 2.1% for the bottom decile (7.6×):
the riskiest firms' outcomes are under-observed. Remedy: label exits using 8-K Item 1.03 / delisting reasons, or a
survival model with competing risks.
*Common mistake.* Treating "no next-year record" as "no default", or silently dropping exits.

**3. Why time-based splits instead of random k-fold?**
*Answer.* Firm-years within a year share macro shocks; random folds leak the regime into training and inflate AUC.
Time splits (train 2010–18, validation 2019–20, test 2021–22, OOT 2023–24) mimic deployment: fit on the past, predict the future.
*Example.* Validation AUC (COVID years) 0.789 vs test 0.840 — performance itself moves with the regime.
*Common mistake.* Using `train_test_split(shuffle=True)` on panel data, or tuning hyper-parameters on the test years.

**4. List five leakage tests you would run.**
*Answer.* (1) Permutation-label distribution; (2) positive control (inject a known future feature and confirm the
harness catches it); (3) temporal ordering of splits and label horizon; (4) scan for any single feature with
suspiciously high univariate AUC; (5) preprocessing fitted only on training data; (6) entity overlap analysis.
*Example.* Permutation runs averaged AUC 0.467 (range 0.35–0.65); real model 0.783 beat all. Injecting next-year
equity raised AUC to 0.836 — the harness can see leakage.
*Common mistake.* Expecting a single permuted run to score exactly 0.5 — one run gave 0.379 here, because a random
combination of predictive features need not be uninformative.

**5. Missing data: when is it informative and how do you treat it?**
*Answer.* Compare event rates with and without the field (`P(y=1 | missing)` vs `P(y=1 | observed)`). If they differ,
missingness carries signal (MNAR) — keep an indicator. Treat with model-appropriate methods: trees can split on
missingness; logistic regression needs imputation (train medians) plus indicators.
*Example.* Interest expense is missing in ~40% of XBRL rows; `miss_interest` ranks in the top 10 SHAP features.
*Common mistake.* Imputing with full-sample statistics (leakage) or dropping rows (selection bias).

**6. How do you detect and handle multicollinearity?**
*Answer.* Spearman correlations and `VIF_j = 1/(1 − R²_j)` from regressing feature j on the others. High VIF inflates
coefficient variance (`Var(β̂_j) = σ²/((n−1)Var(x_j)) · VIF_j`), so signs/sizes become unstable; prediction may be fine.
*Example.* `eq_tl` vs `tl_ta` ρ = −0.98 (eq_tl = 1/tl_ta − 1, a non-linear identity that linear VIF under-detects);
`ebit_ta` vs `roa` ρ = 0.89, VIF 5.6. Dropped `eq_tl` from the logistic baseline; kept it in trees.
*Common mistake.* Removing variables from tree models for collinearity alone, or trusting VIF to catch non-linear redundancy.

**7. How do you handle class imbalance?**
*Answer.* Report imbalance (5.1% events overall ≈ 18.5:1; 20.8:1 in training), check events per variable (EPV; here 58.7, comfortably > 10), use
class weights or nothing, then recalibrate. Evaluate with PR-AUC, not accuracy.
*Example.* Class weighting *hurt* XGBoost (validation PR-AUC 0.249 weighted vs 0.258 unweighted) — imbalance
treatment is an empirical choice, not a default.
*Common mistake.* SMOTE on financial ratios (creates synthetic firms, distorts probabilities) and reporting accuracy (95% by predicting "no default").

**8. What is the difference between point-in-time and through-the-cycle calibration?**
*Answer.* PIT probabilities track current conditions (calibrated to a recent window); TTC probabilities reflect long-run
averages across a cycle. TTC shift: choose δ such that `mean_i σ(z_i + δ) = p̄_long-run`.
*Example.* PIT Platt on 2019–20 (7.4% event rate) over-predicted 2023–24 by 1.86×; TTC anchored to 2010–20 (5.1%)
reduced this to 1.46× — better but still outside 0.75–1.33.
*Common mistake.* Expecting TTC estimates to match each year's realised rate — they are designed not to.

**9. Why winsorise, and what must you be careful about?**
*Answer.* Ratios explode when denominators are small; clipping to the 1st/99th training percentiles limits leverage
of outliers. Fit the bounds on training data only and apply the same bounds at scoring time (serialise them with the model).
*Common mistake.* Winsorising per split (test bounds differ) or forgetting to apply bounds in production — training/serving skew.

**10. What features would you add with more data, and why?**
*Answer.* Market-based signals: equity volatility and distance-to-default `DD = (ln(V/D) + (μ − σ²/2)T)/(σ√T)`, CDS or
bond spreads, rating actions; macro variables for PIT calibration; industry dummies.
*Common mistake.* Adding market data that is only available after the observation date.

## B. Methods (11–20)

**11. Explain logistic regression for credit scoring.**
*Answer.* `P(y=1|x) = σ(β₀ + βᵀx)`, fitted by maximising the (penalised) log-likelihood
`ℓ = Σ[y log p + (1−y) log(1−p)] − λ‖β‖²`. Coefficients are log-odds effects: `exp(β_j)` is the odds ratio per unit of x_j.
*Example.* Baseline C = 0.01 after yearly CV; test AUC 0.782.
*Common mistake.* Interpreting coefficients of correlated, standardised features as independent causal effects.

**12. How does gradient boosting work?**
*Answer.* Additive trees `F_m(x) = F_{m−1}(x) + η f_m(x)`; each tree fits the negative gradient of the loss
(log-loss: residual `y − p`); XGBoost uses second-order (Newton) steps with regularisation
`Ω(f) = γT + ½λ‖w‖²`. Key knobs: depth, learning rate, number of trees, `min_child_weight`, subsampling.
*Example.* Tuned XGBoost: depth 6, η 0.03, 400 trees, `min_child_weight` 5.
*Common mistake.* Tuning `n_estimators` by watching test-set performance.

**13. Why might XGBoost beat logistic regression on financial ratios?**
*Answer.* Non-linearities (thresholds in coverage ratios), interactions (low cash matters more at high leverage), and
native handling of missingness. The gain must be shown on out-of-time data with confidence intervals.
*Example.* OOT AUC 0.840 vs 0.806; bootstrap CI of the difference [+0.013, +0.055] excludes zero.
*Common mistake.* Claiming superiority from a point estimate on one split.

**14. What are monotonic constraints and when would you use them?**
*Answer.* Force the model's partial response to move in one direction for a feature (e.g. higher leverage never lowers
risk). In XGBoost: `monotone_constraints`. Use when theory is clear and unconstrained responses are counter-intuitive.
*Example.* The unconstrained champion lowered risk when cash fell; the monotone variant passed every directional check
and had *higher* OOT AUC (0.855 vs 0.840).
*Common mistake.* Constraining features whose economic direction is genuinely ambiguous (e.g. revenue growth).

**15. How do you tune hyper-parameters without leaking?**
*Answer.* Expanding-window CV inside the training period: train ≤ year Y−1, validate on Y, average over Y. Score with the
metric that matches the use (PR-AUC for rare events). Never touch test/OOT.
*Example.* 12 XGBoost settings × 4 folds; logistic C over 5 values.
*Common mistake.* K-fold across years, or choosing among models by test results (which is why we did not switch to the
unweighted XGBoost).

**16. What is a champion/challenger framework and why pre-declare the rule?**
*Answer.* The champion is in production; challengers must beat it by a material margin under a rule fixed before results
to avoid "garden of forking paths" selection.
*Example.* Rule: XGBoost champion iff test PR-AUC ≥ logistic + 0.01 and OOT AUC ≥ logistic − 0.01 → XGBoost (+0.054).
In v1 the same logic kept the RF over XGBoost (+0.001).
*Common mistake.* Picking the best of many models on the test set and reporting that test score as unbiased.

**17. What is Platt scaling vs isotonic regression?**
*Answer.* Platt: `p = σ(a·s + b)` fitted on held-out scores — monotone, 2 parameters, preserves ranking. Isotonic:
non-parametric step function minimising squared error under monotonicity — flexible but needs data and creates ties.
*Example.* v1 isotonic gave tied scores that hurt issuer ranking; Platt chosen.
*Common mistake.* Calibrating on the training data (over-confident) or on the test set.

**18. Why might an unfitted benchmark like Altman Z″ still be useful?**
*Answer.* It is transparent, literature-based, and immune to overfitting; it tells you how much value your model adds.
`Z″ = 6.56·WC/TA + 3.26·RE/TA + 6.72·EBIT/TA + 1.05·BE/TL`.
*Example.* Altman Z″ AUC 0.609 test / 0.704 OOT vs champion 0.840 / 0.840.
*Common mistake.* Using Z-score cut-offs from 1968 manufacturing firms as probabilities.

**19. What does a survival (hazard) model add?**
*Answer.* Models time-to-event with censoring: `h(t|x) = h₀(t)·exp(βᵀx)`; uses all firm-years and handles exits
explicitly (competing risks for M&A vs bankruptcy). Shumway (2001) shows a discrete-time hazard is a logit on firm-years.
*Common mistake.* Running a cross-sectional logit on one year per firm and discarding the panel.

**20. How do you explain a gradient-boosted model to a credit committee?**
*Answer.* SHAP values: `f(x) = φ₀ + Σφ_j`, φ_j = average marginal contribution of feature j over feature orderings;
TreeSHAP is exact for trees. Show global importance, dependence plots and issuer-level waterfalls.
*Example.* Top drivers: EBIT/assets, size, retained earnings/assets, interest coverage.
*Common mistake.* Reading SHAP as causal, or ignoring that correlated features share attribution.

## C. Performance measurement (21–30)

**21. Define AUC and its probabilistic meaning.**
*Answer.* Area under ROC (TPR vs FPR); equals `P(s(x⁺) > s(x⁻))` — the Mann-Whitney statistic. Gini = 2·AUC − 1.
*Example.* Champion test AUC 0.840 → Gini 0.68.
*Common mistake.* Treating AUC as calibration evidence; it is invariant to any monotone transform.

**22. Why report PR-AUC as well?**
*Answer.* With 6.8% events, ROC can look strong while precision is low. PR-AUC (average precision) baseline = event rate.
*Example.* Champion PR-AUC 0.301 = 4.4× the random baseline 0.068.
*Common mistake.* Comparing PR-AUCs across samples with different event rates.

**23. What is the KS statistic?**
*Answer.* `KS = max_t |F₁(t) − F₀(t)|` = max(TPR − FPR) — the maximum separation of event and non-event score CDFs.
*Example.* Champion KS 0.547; logistic 0.426.
*Common mistake.* Quoting KS without the score at which it occurs (operationally that is the useful cut-off).

**24. Explain the Brier score and its decomposition.**
*Answer.* `BS = (1/N)Σ(p_i − y_i)²`. Murphy: `BS = reliability − resolution + uncertainty`, where reliability =
calibration error, resolution = how much forecasts separate outcomes, uncertainty = ȳ(1−ȳ). Brier skill score = 1 − BS/uncertainty.
*Example.* Reported per model in MDD §8.1.
*Common mistake.* Comparing Brier scores across samples with different base rates without the skill score.

**25. What is expected calibration error (ECE)?**
*Answer.* `ECE = Σ_b (n_b/N)|mean p_b − mean y_b|` over bins. Simple but bin-dependent.
*Example.* Champion TTC ECE ≈ 0.02 on test.
*Common mistake.* Using equal-width bins when most predictions are below 0.1 (empty bins).

**26. How do you choose a decision threshold?**
*Answer.* From the use case: cost of a false negative (missed deterioration) vs false positive (analyst time). Present a
threshold table (flag top x%: flagged, precision, recall) and pick a capacity-based policy.
*Example.* Policy flags the top validation decile; test TP 132, FP 313, FN 215.
*Common mistake.* Using 0.5 on a 5% event-rate problem.

**27. How do you put a confidence interval on AUC?**
*Answer.* Bootstrap resampling (or DeLong's analytic variance). For model comparisons, bootstrap the *difference* on the
same resamples (paired).
*Example.* Champion − RF OOT CI [−0.020, +0.005] → not distinguishable.
*Common mistake.* Comparing two separate CIs for overlap instead of the CI of the paired difference.

**28. What is the Hosmer-Lemeshow test and its weakness?**
*Answer.* `HL = Σ_g (O_g − E_g)² / (E_g(1 − p̄_g))` ~ χ²(G−2). With n in thousands it rejects tiny deviations; it is
also bin-sensitive.
*Common mistake.* Concluding a model is unusable from HL p < 0.05 at n = 5,000 without looking at decile magnitudes.

**29. What is a binomial back-test, and why does it over-reject in credit?**
*Answer.* For n obligors with predicted PD p, events ~ Binomial(n, p) if independent; test whether observed k is in the
range. Defaults are correlated (common factor), so the true variance is larger: in the Vasicek one-factor model the default
rate is `Φ((Φ⁻¹(p) − √ρ·Z)/√(1−ρ))`, giving much wider ranges. Independence-based tests therefore flag too many "red" years.
*Example.* 4 of 6 back-test years were red under the independence binomial — consistent with both TTC design and correlation.
*Common mistake.* Treating independence-binomial reds as conclusive evidence of a broken model.

**30. What is PSI and how is it interpreted?**
*Answer.* `PSI = Σ_b (a_b − e_b)·ln(a_b/e_b)` over expected-quantile bins; < 0.10 stable, 0.10–0.25 shift, > 0.25 major.
*Example.* Champion score PSI train→OOT 0.018; train→FY2025 population 0.046.
*Common mistake.* Low PSI does not mean good performance — the relationship can change while the distribution does not.

## D. Validation practice (31–42)

**31. What are the core components of model validation under SR 26-2?**
*Answer.* Conceptual soundness, outcomes analysis (including back-testing) and ongoing monitoring (§V), with rigor
aligned to the model's approach, use and materiality; effective challenge throughout (§III).
*Common mistake.* Reciting SR 11-7's older framing as if it were current; SR 26-2 superseded it on April 17, 2026.

**32. How do you test implementation accuracy?**
*Answer.* Independent re-implementation of key calculations from documentation, replication of reported metrics from
the serialised model, and code review.
*Example.* Validator's own ratio and label code matched the developer's on 100% of rows; reported AUCs replicated to 1e-9.
*Common mistake.* "Re-running the developer's notebook" — that tests reproducibility, not correctness.

**33. What makes a good validator challenger model?**
*Answer.* Simple, theory-based, built independently (different features/method), so that a large gap prompts scrutiny.
*Example.* Validator's logistic on the four Altman ratios: OOT AUC 0.726 vs champion 0.840 (CI of difference +0.08 to +0.14).
*Common mistake.* Building a near-copy of the champion as the challenger.

**34. How do you assess conceptual soundness of an ML model?**
*Answer.* Data and label appropriateness, feature theory, directional (monotonicity) checks, SHAP dependence review,
stability of drivers, and whether design choices were justified.
*Example.* Directional shock tests found the cash response wrong-signed for the champion; the monotone variant fixed it.
*Common mistake.* Equating high AUC with soundness.

**35. What are findings and how do you grade severity?**
*Answer.* Documented weaknesses with owner, due date and remediation, graded by impact on use (e.g. High = model unfit
for intended use without remediation; Medium = material weakness with compensating controls; Low = improvement).
*Example.* 7 findings, e.g. V2-F1 calibration (Medium after TTC; High would trigger at pred/obs > 1.5).
*Common mistake.* Grading by how hard the fix is rather than by risk to the use.

**36. When do you approve with restrictions?**
*Answer.* When the model is fit for a narrower use than requested, or weaknesses are mitigated by controls (usage limits,
monitoring, overlays). Restrictions must be specific and checkable.
*Example.* Ranking/triage only; percentile display; no sizing/pricing/capital; out-of-population routing; quarterly PSI.
*Common mistake.* Vague restrictions ("use with caution") that nobody can monitor.

**37. What is effective challenge, concretely?**
*Answer.* Documented critical questions by independent, competent people with standing to force change, plus the
developer's response and the outcome.
*Example.* "Why not the unweighted XGBoost?" → deferred to v3 because switching on test evidence is selection bias.
*Common mistake.* A sign-off checklist with no recorded disagreements.

**38. Your own project's validation was done by the same person. How do you present it?**
*Answer.* As a demonstration of method with an explicit disclosure; SR 26-2 effective challenge requires "sufficient
independence" and "organizational standing". The finding V2-F7 stays open until an independent function repeats it.
*Common mistake.* Calling a self-review "independent validation".

**39. How do you validate a model where outcomes take a year to arrive?**
*Answer.* Input/output drift monitoring now (PSI), outcome back-testing when labels mature, and benchmark/early-warning
proxies (rating actions, spread widening) in between.
*Common mistake.* Waiting a year before any monitoring.

**40. How do you validate a vendor model?**
*Answer.* SR 26-2 §VII: understand design, development data and performance; benchmark on your data; ongoing monitoring
and outcomes analysis; document customisations.
*Common mistake.* Accepting vendor validation reports as a substitute for your own use-specific testing.

**41. What changes trigger revalidation?**
*Answer.* Material changes in data, features, methodology, calibration or use. Our change taxonomy maps change type →
materiality → revalidation flag.
*Example.* v2 (methodology: RF → XGBoost, TTC) triggered full revalidation; v1's recalibration request moved the model to "under review".
*Common mistake.* Treating recalibration as "just a parameter update".

**42. How would you test robustness to a recession?**
*Answer.* Back-test through stress years (2019–20), fundamental stress scenarios (ROA −2pp, leverage +5pp), and check
score responses are directionally and quantitatively plausible.
*Example.* Validator stress raised mean scores; 2019–2021 back-test years were among the red years.
*Common mistake.* Shocking features independently in ways that break accounting identities (we recompute eq_tl from tl_ta).

## E. Financial risk context (43–48)

**43. PD, LGD, EAD and expected loss?**
*Answer.* `EL = PD × LGD × EAD`. PD: probability of default over a horizon; LGD: loss share given default (1 − recovery);
EAD: exposure at default. Unexpected loss requires correlation (Basel IRB uses the Vasicek formula).
*Common mistake.* Using a ranking score as PD in EL calculations — DM-001 is explicitly prohibited from this.

**44. How would a distress score be used in an asset manager vs a bank?**
*Answer.* Asset manager: research triage, watch lists, limit monitoring, portfolio construction inputs. Bank: credit
approval, pricing, provisioning (CECL/IFRS 9), capital — higher materiality and full SR 26-2 lifecycle where applicable.
*Common mistake.* Assuming SR 26-2 directly applies to an asset manager.

**45. How do CECL/IFRS 9 change PD requirements?**
*Answer.* Lifetime (CECL) or 12-month/lifetime staged (IFRS 9) expected losses, forward-looking and PIT, conditioned on
macro scenarios — so calibration to current conditions matters, unlike TTC capital PDs.
*Common mistake.* Reusing TTC capital PDs directly for CECL.

**46. What is rank-ordering vs calibration in business terms?**
*Answer.* Rank-ordering decides *who* to look at; calibration decides *how much* risk to price/reserve. A model can be
excellent at one and poor at the other.
*Example.* DM-001: strong ranking (OOT AUC 0.84), imperfect level (1.46×) → approved for ranking only.

**47. Why might a model work better on firms it has seen?**
*Answer.* Persistent firm characteristics act as implicit identity; the model partly "recognises" firms. For new issuers
there is less shared history.
*Example.* Test AUC 0.856 on seen firms vs 0.751 on new firms (30% of test firm-years).
*Common mistake.* Reporting only the pooled AUC when the business use is screening new issues.

**48. How would you set limits that use model outputs?**
*Answer.* Use relative flags (top decile, already-distressed) rather than absolute PDs if calibration is weak; document the
limit as a model-dependent control and monitor both.
*Example.* Limit L6: exposure to distress-flagged issuers ≤ 10% NAV (currently WARNING).

## F. SR 26-2 specifics (49–55)

**49. What is SR 26-2 and what did it replace?**
*Answer.* "Revised Guidance on Model Risk Management", Fed/OCC/FDIC, April 17, 2026; supersedes SR 11-7 (2011) and SR 21-8
(2021, BSA/AML models). Risk-based, tailored to model risk profile and firm size; most relevant above $30bn assets.
*Common mistake.* Saying SR 11-7 is the current framework.

**50. How does SR 26-2 define a model and what is excluded?**
*Answer.* "a complex quantitative method, system, or approach that applies statistical, economic, or financial theories to
process input data into quantitative estimates"; excludes simple arithmetic and "deterministic rule-based processes".
*Example.* Our limit rules (TL-001) are not a model; bond analytics (PA-001) is.

**51. Where are generative and agentic AI?**
*Answer.* Footnote 3: "not within the scope of this guidance"; firms' own governance should determine controls; the
principles "apply to traditional statistical and quantitative models and non-generative, non-agentic AI models".
*Example.* XGBoost DM-001 → in scope; RAG copilot → separate AI governance; no agentic systems in the project.
*Common mistake.* Claiming SR 26-2 governs LLMs, or that ML models are out of scope.

**52. What determines materiality under SR 26-2?**
*Answer.* "Model purpose, together with model exposure, determines model materiality"; overall model risk is inherent risk
in the context of materiality. The scoring formula is the firm's choice.
*Example.* Our policy: max(exposure, purpose) × inherent → Tier 1 for DM-001.

**53. Is SR 26-2 a checklist? What are the consequences of non-compliance?**
*Answer.* No — "This guidance does not set forth enforceable standards or prescriptive requirements; accordingly,
non-compliance with this guidance will not result in supervisory criticism", but supervisory action can follow from unsafe
or unsound practices or violations of law (footnote 1).
*Common mistake.* Building rigid checklists that apply Tier-1 rigor to immaterial models.

**54. What does SR 26-2 say about using a model before validation?**
*Answer.* Validation generally precedes first use; urgent needs may justify earlier use with "greater attention to the
model's limitations", informing stakeholders and controls such as limits on use or closer monitoring.
*Common mistake.* Treating "approved with restrictions" and "temporary use before validation" as the same thing.

**55. How would you explain the difference between our implementation and the regulation?**
*Answer.* The guidance states principles and sound practices; tier formulas, tolerance bands (0.75–1.33), PSI thresholds,
severity rules, the champion margin and the change taxonomy are *our* policy choices. The mapping table
(`docs/SR_26_2_MAPPING.md`) separates "regulatory expectation" from "implementation choice" for every area.
*Common mistake.* Citing firm-policy thresholds as if they were regulatory requirements.
