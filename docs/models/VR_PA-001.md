# Validation Report — PA-001 Bond Analytics and Scenario Engine

_Generated 2026-12-01 from `finintel/governance/docs.py::validate_bond_engine`._

Independent numerical checks against brute-force repricing:

| Check | Result | Tolerance | Pass |
|---|---|---|---|
| Price ↔ yield round trip (max abs error, price points) | 2.08e-10 | 1e-6 | True |
| Modified duration vs central finite difference (max abs, years) | 6.71e-06 | 1e-3 | True |
| Convexity vs finite difference (max relative error) | 3.39e-07 | 1e-2 | True |
| Taylor P&L vs full repricing, +200bp (max abs, % of price) | 0.485% | 0.25% | False |

Mean Taylor error at +200bp: 0.0340% of price.

## Finding and remediation
F-PA-1 (Medium): the second-order Taylor approximation exceeded the 0.25%-of-price tolerance at +200bp for long-dated bonds. Remediation implemented: `run_scenario` now reprices every bond exactly at the shocked yield; the Taylor estimate is retained only as an explanatory decomposition (`taylor_pnl_musd`). Status: closed by code change, verified by unit test `tests/test_portfolio.py::test_scenario_uses_full_repricing`.

## Conclusion
Approved with restrictions: fixed-rate bullet bonds only; scenario P&L by full repricing.
