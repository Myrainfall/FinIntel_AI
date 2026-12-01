# Learning module 04 — Portfolio analytics and stress testing (Module F)

## 1. What was implemented
A hypothetical 24-bond credit fund (real issuers, synthetic positions/prices/ratings) with deterministic analytics:
yield-to-maturity, Macaulay/modified duration, convexity, DV01, weights, issuer/sector/rating concentration (HHI),
six investment limits with OK/WARNING/BREACH status (one of them driven by the distress model), historical
volatility (synthetic price paths), six hypothetical rate/spread stress scenarios with **full repricing**, and
research alerts combining model scores, research outlooks, price and rating signals.

## 2. Why
Critical financial numbers must be reproducible and auditable, so they are computed in Python, never by an LLM.
The copilot only retrieves and explains. This separation is the single most important design principle to defend
in a regulated-AI interview.

## 3. How it works
- Cash flows generated backwards from maturity in 6-month steps; price `P(y) = Σ CF_t / (1+y/2)^t`; yield solved by
  Brent's method.
- `D_mac = Σ (t/2)·PV_t / P`, `D_mod = D_mac/(1+y/2)`, `C = Σ t(t+1)/4 · CF_t·v^{t+2} / P`, `DV01 = D_mod·MV·1bp`.
- Scenario: shocked yield `y + Δr + Δs(rating bucket or sector)`; P&L by exact repricing; Taylor estimate
  `−D·Δy + ½C·Δy²` kept for explanation.
- Concentration: `HHI = Σ w_i²`; effective number of issuers `1/HHI`.
- Portfolio vol: `σ_p = sqrt(wᵀ Σ w)` with Σ from monthly log returns ×12.

## 4. Alternatives
Key-rate durations and spread-curve shocks; OAS models for callables; historical-simulation VaR/ES; factor risk
models (Barra-style); Monte Carlo credit-migration (CreditMetrics) for default/migration losses.

## 5. How it is evaluated
Independent checks (VR_PA-001): price↔yield round trip error 2e-10; duration vs finite difference 7e-6;
convexity relative error 3e-7; Taylor vs full repricing at +200bp max 0.485% of price → finding → fixed.
Unit tests: par bond yield = coupon; weights sum to 1; positive convexity asymmetry (gain at −100bp > loss at +100bp).

## 6. What can go wrong
Off-by-one coupon schedules (**we had one**: a 6% par bond showed 6.41% because `ceil(years×2)` added a phantom
coupon — caught by a unit test); ignoring accrued interest; Taylor approximations at large shocks; treating
synthetic vol as real; inconsistent limit design (our first draft breached three limits at once because 10 IG
names could not sit under a 5% cap with HY < 40%; issuer cap moved to 7.5%).

## 7. What the actual run showed
NAV $157.4m, modified duration 4.31, HY 38.6% (WARNING vs 40%), largest issuer 6.75% (WARNING vs 7.5%),
Telecom & Media 18.9% (WARNING vs 20%). Stress P&L: +200bp −8.0% NAV; stagflation −10.8%; recession −5.0%
(rates rally partly offsets spread widening); Leisure sector shock −1.9%.

## 8. Relevance
These are the daily outputs of a portfolio risk team at an asset manager; the integration point is that model
outputs (distress flags) feed a limit (L6) and research alerts — a typical "model-informed control" an MRM team
must inventory.

## 9–10. Interview questions with model answers
1. **Why can't the LLM compute duration?** Non-deterministic, unauditable, prone to arithmetic error; regulators
   and auditors require reproducible calculations. The LLM explains numbers produced by validated code.
2. **Modified vs Macaulay duration?** Macaulay is PV-weighted time to cash flows; modified = price sensitivity
   to yield: `ΔP/P ≈ −D_mod Δy`.
3. **Why does convexity matter in stress?** Second-order term grows with Δy²; for long bonds and large shocks the
   linear estimate understates gains and overstates losses.
4. **Why did your recession scenario lose less than stagflation?** Rates fall 100bp in recession, offsetting
   spread widening for IG; in stagflation both rates and spreads rise.
5. **How would you stress a CCC bond?** Spread shocks become default-driven: use price/recovery scenarios or
   jump-to-default rather than duration.
6. **What is a passive breach?** Caused by market moves or rating changes, not trading; OP-002 allows a longer
   cure period with IC approval.
7. **Is your bond engine a model under SR 26-2?** Yes — it applies financial theory to produce estimates, unlike
   pure arithmetic; so it was validated (VR_PA-001).
8. **HHI interpretation?** 1/HHI = number of equally weighted issuers giving the same concentration.
9. **Limits of the synthetic vol?** Not market data; illustrative only; real implementation needs evaluated
   pricing history (e.g. TRACE).
10. **How would you validate scenario design?** Compare shocks to historical episodes, check plausibility and
    severity ranking with the business, document assumptions, back-test against realised moves.

## 11. Code to inspect
`finintel/portfolio/analytics.py` (cashflows, bond_metrics, check_limits, run_scenario) ·
`finintel/research.py::research_alerts` · `finintel/governance/docs.py::validate_bond_engine` · `tests/test_portfolio.py`.

## 12. DIY experiment
Add a 2055 maturity bond to `scripts/build_portfolio.py`, rebuild, and compare `taylor_pnl_musd` with `pnl_musd`
for `rates_up_200`. Explain the gap with the convexity formula.
