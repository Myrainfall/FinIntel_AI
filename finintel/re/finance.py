"""Real estate investment mathematics (deterministic, unit-tested). No model or LLM computes any number here.

Notation (annual unless stated):
  PGI  potential gross income      = rentable units x market rent (or area x rent per sq ft)
  EGI  effective gross income      = PGI x (1 - vacancy - credit loss) + other income
  NOI  net operating income        = EGI - operating expenses            (before debt service, capex reserves optional)
  cap rate                         = NOI / value          ->  direct-capitalisation value = NOI / cap rate
  LTV  loan-to-value               = loan balance / value
  DSCR debt service coverage ratio = NOI / annual debt service
  debt yield                       = NOI / loan balance
  mortgage payment (monthly)       = L * r / (1 - (1+r)^-n),  r = annual rate / 12, n = months
  DCF value                        = sum_t CF_t/(1+k)^t + (NOI_{T+1} / exit cap)(1 - selling cost)/(1+k)^T
  IRR                              = rate r such that NPV(r) = 0 (Brent's method on a bracketed interval)
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import brentq


# ----------------------------------------------------------------------------- income
def effective_gross_income(pgi: float, vacancy: float, credit_loss: float = 0.0, other_income: float = 0.0) -> float:
    if not (0 <= vacancy <= 1 and 0 <= credit_loss <= 1):
        raise ValueError("vacancy and credit_loss are fractions in [0, 1]")
    return pgi * (1 - vacancy - credit_loss) + other_income


def noi(pgi: float, vacancy: float, opex: float, credit_loss: float = 0.0, other_income: float = 0.0) -> float:
    return effective_gross_income(pgi, vacancy, credit_loss, other_income) - opex


def cap_rate(noi_: float, value: float) -> float:
    return noi_ / value


def value_direct_cap(noi_: float, cap: float) -> float:
    if cap <= 0:
        raise ValueError("cap rate must be positive")
    return noi_ / cap


def gross_rent_multiplier(price: float, annual_gross_rent: float) -> float:
    return price / annual_gross_rent


# ----------------------------------------------------------------------------- debt
def mortgage_payment(loan: float, annual_rate: float, years: int, io: bool = False) -> float:
    """Monthly payment; io=True gives interest-only."""
    r, n = annual_rate / 12, years * 12
    if io:
        return loan * r
    return loan / n if r == 0 else loan * r / (1 - (1 + r) ** -n)


def loan_balance(loan: float, annual_rate: float, years: int, months_paid: int) -> float:
    r, p = annual_rate / 12, mortgage_payment(loan, annual_rate, years)
    if r == 0:
        return loan - p * months_paid
    return loan * (1 + r) ** months_paid - p * ((1 + r) ** months_paid - 1) / r


def ltv(loan: float, value: float) -> float:
    return loan / value


def dscr(noi_: float, annual_debt_service: float) -> float:
    return noi_ / annual_debt_service


def debt_yield(noi_: float, loan: float) -> float:
    return noi_ / loan


def max_loan(noi_: float, value: float, annual_rate: float, years: int, max_ltv: float = 0.65, min_dscr: float = 1.25) -> dict:
    """Largest loan satisfying both the LTV and DSCR constraints (lender sizing)."""
    by_ltv = max_ltv * value
    pay_per_dollar = 12 * mortgage_payment(1.0, annual_rate, years)
    by_dscr = noi_ / min_dscr / pay_per_dollar
    return {"loan": min(by_ltv, by_dscr), "by_ltv": by_ltv, "by_dscr": by_dscr,
            "binding": "LTV" if by_ltv <= by_dscr else "DSCR"}


# ----------------------------------------------------------------------------- returns
def npv(rate: float, cashflows: list[float] | np.ndarray) -> float:
    cf = np.asarray(cashflows, float)
    return float(np.sum(cf / (1 + rate) ** np.arange(len(cf))))


def irr(cashflows: list[float] | np.ndarray, lo: float = -0.99, hi: float = 10.0) -> float:
    """Internal rate of return. Requires a sign change in the cash flows (otherwise IRR is undefined)."""
    cf = np.asarray(cashflows, float)
    if not (np.any(cf < 0) and np.any(cf > 0)):
        raise ValueError("IRR needs at least one negative and one positive cash flow")
    f = lambda r: npv(r, cf)  # noqa: E731
    if f(lo) * f(hi) > 0:
        raise ValueError("no IRR in [lo, hi]")
    return brentq(f, lo, hi, xtol=1e-12)


def equity_multiple(cashflows: list[float]) -> float:
    cf = np.asarray(cashflows, float)
    return float(cf[cf > 0].sum() / -cf[cf < 0].sum())


# ----------------------------------------------------------------------------- property and DCF
@dataclass
class Property:
    """One income-producing property. Rents and costs are annual; rates and growth are decimals."""
    name: str
    kind: str                      # office | industrial | retail | multifamily | single_family_rental
    pgi: float                     # potential gross income
    vacancy: float
    opex: float                    # operating expenses (taxes, insurance, management, repairs)
    value: float                   # current appraised / purchase value
    loan: float = 0.0
    rate: float = 0.06             # loan interest rate
    amort_years: int = 30
    interest_only: bool = False
    rent_growth: float = 0.025
    opex_growth: float = 0.03
    credit_loss: float = 0.0
    other_income: float = 0.0
    capex_reserve: float = 0.0     # annual reserve below NOI
    meta: dict = field(default_factory=dict)

    def noi(self, year: int = 1) -> float:
        g = (1 + self.rent_growth) ** (year - 1)
        e = (1 + self.opex_growth) ** (year - 1)
        return noi(self.pgi * g, self.vacancy, self.opex * e, self.credit_loss, self.other_income * g)

    def debt_service(self) -> float:
        return 12 * mortgage_payment(self.loan, self.rate, self.amort_years, self.interest_only) if self.loan else 0.0

    def metrics(self) -> dict:
        n1, ds = self.noi(1), self.debt_service()
        return {"name": self.name, "kind": self.kind, "noi": n1, "cap_rate": cap_rate(n1, self.value),
                "ltv": ltv(self.loan, self.value), "dscr": dscr(n1, ds) if ds else None,
                "debt_yield": debt_yield(n1, self.loan) if self.loan else None,
                "cash_on_cash": (n1 - ds - self.capex_reserve) / (self.value - self.loan)}


def dcf(p: Property, hold_years: int, discount_rate: float, exit_cap: float, selling_cost: float = 0.02,
        levered: bool = False) -> dict:
    """Unlevered (property) or levered (equity) DCF with a terminal value from the year-(T+1) NOI and an exit cap rate."""
    yrs = np.arange(1, hold_years + 1)
    nois = np.array([p.noi(int(t)) for t in yrs]) - p.capex_reserve
    terminal = p.noi(hold_years + 1) / exit_cap * (1 - selling_cost)
    if not levered:
        cfs = np.concatenate([[-p.value], nois])
        cfs[-1] += terminal
    else:
        ds = p.debt_service()
        bal = p.loan if p.interest_only else loan_balance(p.loan, p.rate, p.amort_years, 12 * hold_years)
        cfs = np.concatenate([[-(p.value - p.loan)], nois - ds])
        cfs[-1] += terminal - bal
    pv = npv(discount_rate, cfs)
    return {"cashflows": cfs.round(2).tolist(), "terminal_value": terminal, "npv": pv,
            "value_at_discount_rate": pv + (p.value if not levered else p.value - p.loan),
            "irr": irr(cfs), "equity_multiple": equity_multiple(cfs.tolist()),
            "terminal_share_of_value": terminal / (1 + discount_rate) ** hold_years / (pv + (p.value if not levered else p.value - p.loan))}


# ----------------------------------------------------------------------------- sensitivity and stress
def cap_rate_rate_grid(p: Property, cap_shifts_bp=(-100, -50, 0, 50, 100, 150, 200), rate_shifts_bp=(-100, 0, 100, 200, 300)) -> dict:
    """Value, LTV and DSCR when the market cap rate and the loan rate move (refinancing at the shocked rate)."""
    base_cap = cap_rate(p.noi(1), p.value)
    out = []
    for dc in cap_shifts_bp:
        v = value_direct_cap(p.noi(1), base_cap + dc / 1e4)
        for dr in rate_shifts_bp:
            ds = 12 * mortgage_payment(p.loan, p.rate + dr / 1e4, p.amort_years, p.interest_only) if p.loan else 0
            out.append({"cap_shift_bp": dc, "rate_shift_bp": dr, "value": v, "value_change": v / p.value - 1,
                        "ltv": p.loan / v, "dscr": p.noi(1) / ds if ds else None})
    return {"base_cap_rate": base_cap, "grid": out}


STRESS_SCENARIOS = {  # ILLUSTRATIVE shocks, not calibrated to a historical episode
    "rates_up_200": {"rate_bp": 200, "cap_bp": 75, "vacancy_pp": 0, "rent": 0.0},
    "recession": {"rate_bp": -50, "cap_bp": 100, "vacancy_pp": 8, "rent": -0.08},
    "office_downturn": {"rate_bp": 100, "cap_bp": 150, "vacancy_pp": 10, "rent": -0.10, "kinds": ["office"]},
    "stagflation": {"rate_bp": 250, "cap_bp": 125, "vacancy_pp": 4, "rent": -0.03, "opex": 0.10},
}


def stress(p: Property, scenario: str, covenants: dict | None = None) -> dict:
    s = STRESS_SCENARIOS[scenario]
    covenants = covenants or {"max_ltv": 0.75, "min_dscr": 1.20}
    applies = "kinds" not in s or p.kind in s["kinds"]
    q = Property(**{**p.__dict__})
    if applies:
        q.pgi = p.pgi * (1 + s["rent"])
        q.vacancy = min(0.95, p.vacancy + s["vacancy_pp"] / 100)
        q.opex = p.opex * (1 + s.get("opex", 0.0))
        q.rate = p.rate + s["rate_bp"] / 1e4
    base = p.metrics()
    cap = base["cap_rate"] + (s["cap_bp"] / 1e4 if applies else 0)
    v = value_direct_cap(q.noi(1), cap)
    ds = q.debt_service()
    after = {"value": v, "value_change": v / p.value - 1, "noi": q.noi(1), "ltv": q.loan / v,
             "dscr": q.noi(1) / ds if ds else None}
    breaches = [k for k, bad in (("LTV", after["ltv"] > covenants["max_ltv"]),
                                 ("DSCR", after["dscr"] is not None and after["dscr"] < covenants["min_dscr"])) if bad]
    return {"property": p.name, "scenario": scenario, "applies": applies, "before": base, "after": after, "covenant_breaches": breaches}
