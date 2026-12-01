# Learning module RE-01: Real estate investment mathematics

Code: `finintel/re/finance.py` · Tests: `tests/test_re_finance.py` · Portfolio run: `python -m finintel.re.portfolio`
· Exercise: `exercises/ex01_re_finance.py` (check with `python exercises/check.py 01`)

## 1. The business problem
An institutional investor owns or lends against buildings. Every week someone asks four questions:
*What is it worth? What income does it produce? Can it pay its debt? What happens if rates or rents move?*
Valuation, underwriting, portfolio monitoring and stress testing all reduce to a small set of formulas.
They are not "models" in the statistical sense, but a mistake in them moves billions, so they are written once,
tested against hand calculations and reused everywhere (the gradient-boosting and forecasting work later feeds them).

If you come from credit risk, map the vocabulary: **DSCR** is the real estate analogue of interest cover, **LTV**
of leverage/collateral coverage (it drives LGD), the **cap rate** is a yield (like a bond yield it moves
inversely to price), and stress testing is the same discipline as for a loan book.

## 2. The mathematical theory
**Income.** Potential gross income PGI = units x market rent. Effective gross income
`EGI = PGI (1 - v - c) + other income` with vacancy v and credit loss c. Net operating income `NOI = EGI - OpEx`.
NOI is before debt service and income tax: it is what the *property* earns, independent of how it is financed.

**Direct capitalisation.** If NOI grows at a constant g forever and investors require return k, the Gordon growth
model gives `V = NOI_1 / (k - g)`. The **cap rate** `c = NOI_1 / V = k - g` is therefore *required return minus
expected growth*. This is why cap rates rise when interest rates rise (k up) and fall for assets with strong rent
growth (g up), and why office cap rates rose after 2020 (lower expected g, higher risk premium in k).

**Debt.** A fully amortising loan L at monthly rate r = i/12 over n months has payment
`P = L r / (1 - (1 + r)^-n)` (the annuity formula: the PV of n payments equals L). Remaining balance after m
payments: `B_m = L(1+r)^m - P((1+r)^m - 1)/r`. Ratios: `LTV = L / V`, `DSCR = NOI / (12P)`, `debt yield = NOI / L`.
Debt yield does not depend on the interest rate or the appraisal, which is why lenders like it.

**Discounted cash flow.** With hold period T, discount rate k and exit cap c_exit:
`V_0 = sum_{t=1..T} CF_t/(1+k)^t + [NOI_{T+1}/c_exit](1 - s)/(1+k)^T` (s = selling cost).
The **IRR** is the k that makes NPV zero. Leverage raises equity IRR only when the property yield exceeds the
loan constant (12P/L): *positive leverage*.

**Identity worth knowing:** with zero growth, k = c_exit = going-in cap and s = 0, the DCF equals the direct cap
value exactly (it is a perpetuity truncated at T plus a terminal value that is the rest of the perpetuity). The
test suite checks this identity; it is a good way to catch a bug in any DCF.

## 3. The algorithm step by step
1. Build NOI for year 1: PGI, minus vacancy and credit loss, plus other income, minus OpEx.
2. Value: direct cap `NOI_1 / c`, or DCF: project NOI with rent and cost growth, add a terminal value, discount.
3. Debt: monthly payment by the annuity formula; annual debt service x 12; LTV, DSCR, debt yield.
4. Lender sizing: loan = min(max LTV x V, NOI / (min DSCR x loan constant)). The smaller constraint binds.
5. Returns: unlevered cash flows (-V, NOI_1, ..., NOI_T + TV) or levered (-(V-L), NOI - DS, ..., + TV - balance); IRR by root finding.
6. Sensitivity: grid of cap-rate shifts x interest-rate shifts -> value, LTV, DSCR.
7. Stress: apply a scenario (rent, vacancy, OpEx, rates, cap rate), recompute, compare with covenants.

## 4. The Python code, line by line (key parts)
```python
def mortgage_payment(loan, annual_rate, years, io=False):
    r, n = annual_rate / 12, years * 12          # monthly rate, number of payments
    if io:
        return loan * r                           # interest-only: just the interest
    return loan / n if r == 0 else loan * r / (1 - (1 + r) ** -n)   # annuity formula; r = 0 is a special case
```
```python
def irr(cashflows, lo=-0.99, hi=10.0):
    cf = np.asarray(cashflows, float)
    if not (np.any(cf < 0) and np.any(cf > 0)):   # no sign change -> no IRR exists
        raise ValueError(...)
    f = lambda r: npv(r, cf)
    if f(lo) * f(hi) > 0:                          # Brent's method needs a bracket with a sign change
        raise ValueError("no IRR in [lo, hi]")
    return brentq(f, lo, hi, xtol=1e-12)          # robust root finding (bisection + secant + inverse quadratic)
```
Why Brent and not Newton? Newton can diverge or jump to a second root when cash flows change sign more than once;
a bracketed method cannot leave the bracket. (Multiple IRRs exist when the sign changes several times, e.g. a big
capex year; report NPV alongside IRR for that reason.)
```python
def max_loan(noi_, value, annual_rate, years, max_ltv=0.65, min_dscr=1.25):
    by_ltv = max_ltv * value
    pay_per_dollar = 12 * mortgage_payment(1.0, annual_rate, years)   # loan constant
    by_dscr = noi_ / min_dscr / pay_per_dollar                        # loan whose DSCR equals the minimum
    return {"loan": min(by_ltv, by_dscr), ...}
```
`Property` is a dataclass holding one asset; `Property.noi(year)` grows rent and OpEx separately (they rarely grow at
the same rate, which is where operating leverage comes from). `dcf()` builds the cash-flow vector, adds the terminal
value and reports NPV, IRR, equity multiple and the **share of value from the terminal value** (often 50%+: a sign of
how much the answer depends on the exit cap assumption).

## 5. Input data and expected output
Input: a `Property` (PGI, vacancy, OpEx, value, loan terms, growth). Worked example in the tests:
PGI $1,000,000, vacancy 10%, OpEx $350,000, value $8,000,000, loan $5,000,000 at 6.5% over 30 years.
| Quantity | Expected |
|---|---|
| NOI | 900,000 - 350,000 = **$550,000** |
| Cap rate | 550,000 / 8,000,000 = **6.875%** |
| LTV | **62.5%** |
| Debt yield | **11.0%** |
| DSCR | 550,000 / (12 x 31,603.4) = **1.45** |
| 10-year unlevered IRR (8% discount, 7.5% exit cap, 2.5% rent / 3% cost growth) | **8.26%**, terminal value **51%** of value |

Portfolio run (40 synthetic properties priced off the real October 2026 10-year yield of 5.13%): gross value
$1,049m, debt $575m, LTV 54.8%, value-weighted cap rate 6.41%, DSCR 1.46; a "recession" stress lowers value 34%
and breaches covenants on 31 of 40 loans (`artifacts/re/portfolio_analytics.json`).

## 6. How to "train" it
There is nothing to fit: these are deterministic models. Their *inputs* are estimated: market rent and vacancy from
comparables, OpEx from budgets, cap rates from transactions (that is where module RE-03 comes in: predicting cap rates
with gradient boosting).

## 7. How to evaluate it
* Unit tests against hand calculations and closed forms (`tests/test_re_finance.py`, 12 tests).
* Identities: DCF = direct cap under zero growth; NPV(IRR) = 0; balance after the last payment = 0.
* Monotonicity: value falls when cap rates rise; DSCR falls when rates rise.
* Reconciliation: portfolio totals equal the sum of property values.

## 8. How to debug it
* Annual vs monthly mix-ups: payments are monthly, NOI annual. Debt service = 12 x payment.
* Percent vs decimal: `0.065`, never `6.5`.
* Year-1 NOI vs trailing NOI: a cap rate on trailing NOI is not comparable with one on forward NOI.
* IRR errors "no sign change": the cash-flow vector is missing the initial outlay.
* Terminal value off by a year: use NOI_{T+1}, not NOI_T.

## 9. How to validate it
For deterministic financial models validation means: independent re-implementation (e.g. in a spreadsheet) on a
sample of properties; boundary tests (zero rate, interest-only, 100% vacancy); reconciliation to source systems; and
assumption review (growth, exit cap, selling cost). The stress scenarios are illustrative and must be challenged:
are the shocks severe but plausible, and are they joint (rates and cap rates usually move together)?

## 10. Explaining it to a PhD-level colleague
"Direct capitalisation is the Gordon growth model, so the cap rate is the required return net of expected NOI
growth; its sensitivity to rates is partial because risk premia and growth expectations also move, which is why
cap-rate betas to the 10-year are well below one. DCF makes the growth path explicit but is dominated by the
terminal value, so the exit cap is the key assumption and should be tied to the going-in cap plus a spread
for ageing. Debt metrics come from the annuity identity; lender sizing is a min of two linear constraints, and
the stress test is a scenario-conditional revaluation, not a probability statement."

## 11. Hands-on exercise (do this yourself)
Open `exercises/ex01_re_finance.py` and implement the four functions marked `TODO` **without looking at
`finintel/re/finance.py`**:
1. `noi(pgi, vacancy, opex)`
2. `dscr(noi, loan, annual_rate, years)` - you must write the annuity payment yourself
3. `irr(cashflows)` - implement bisection on [-0.99, 1.0]
4. `breakeven_occupancy(pgi, opex, annual_debt_service)` - the occupancy at which DSCR = 1.0

Then run `python exercises/check.py 01`. It compares your answers with the tested engine on 200 random cases.
Stretch: extend `irr` to report *all* roots for the cash flows `[-100, 230, -132]` and explain why there are two.
