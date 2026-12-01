"""Exercise RE-01 (docs/learning/re/01_real_estate_finance.md). Implement each TODO, then run:
    python exercises/check.py 01
Do not import finintel.re.finance here - the point is to write the formulas yourself.
"""


def noi(pgi: float, vacancy: float, opex: float) -> float:
    """Net operating income = PGI x (1 - vacancy) - opex."""
    raise NotImplementedError("TODO")


def dscr(noi_: float, loan: float, annual_rate: float, years: int) -> float:
    """NOI / annual debt service of a fully amortising monthly-pay loan (write the annuity formula yourself)."""
    raise NotImplementedError("TODO")


def irr(cashflows: list[float]) -> float:
    """Internal rate of return by bisection on [-0.99, 1.0] (tolerance 1e-10)."""
    raise NotImplementedError("TODO")


def breakeven_occupancy(pgi: float, opex: float, annual_debt_service: float) -> float:
    """Occupancy (0-1) at which NOI exactly covers debt service (DSCR = 1)."""
    raise NotImplementedError("TODO")
