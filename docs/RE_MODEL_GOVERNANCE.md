# Governance of the real estate models: banking guidance vs asset-management requirements

The repository's model-risk framework was built around SR 26-2, a Federal Reserve supervisory letter for **banking
organisations** (see `docs/SR_26_2_APPLICABILITY.md`; the repo records its text in `docs/reference/`). An institutional
**asset manager** is generally not a banking organisation, and the employer's unspecified "SR" reference should not be
assumed to mean SR 26-2. This page separates the two so the real estate models can be governed sensibly either way.

> Regulatory statements below are general orientation written for a personal project, not legal advice. Verify each
> against the primary text and the firm's own policies before relying on it.

## 1. What applies, by type of firm (orientation)
| Regime / standard | Who it binds | What it means for these models |
|---|---|---|
| SR 26-2 (as recorded in this repo), and the OCC's corresponding guidance | Banking organisations and their model use | Full lifecycle model risk management: inventory, development standards, independent validation, effective challenge, ongoing monitoring. Applies directly if the asset manager is part of a bank holding company or the models are used by a bank. |
| Investment Advisers Act of 1940: fiduciary duty; compliance-program rule (Rule 206(4)-7) | SEC-registered investment advisers | Written policies and procedures reasonably designed to prevent violations, typically covering valuation and the use of models and data in portfolio management; annual review. No SR-style model rule, but models used for valuation or client reporting fall under these policies. |
| Investment Company Act Rule 2a-5 (fair value) | Registered investment companies (mutual funds, many interval funds) | Board or valuation designee must assess and manage valuation risk, select and test methodologies, and oversee pricing services. A property AVM or cap-rate model used to fair-value fund holdings is a "methodology" that must be tested. |
| ASC 820 fair value hierarchy | Entities reporting under US GAAP | Direct real estate is usually Level 3: unobservable inputs (cap rates, discount rates, rent growth) must be disclosed with sensitivities - exactly what `finintel/re/finance.py` sensitivity grids produce. |
| Appraisal standards (USPAP in the US; RICS Red Book internationally) | Appraisers and firms requiring appraisals | Model outputs complement but do not replace appraisals of record. |
| Interagency AVM quality-control rule (US, adopted 2024) | Mortgage originators and secondary-market issuers using AVMs for credit decisions | Quality-control standards for AVMs (confidence, data integrity, conflicts, random testing, non-discrimination). Relevant if RE-VAL-001-type models were used in mortgage lending; RE-VAL-001 is not. |
| Insurance supervision (e.g. the NAIC model bulletin on insurers' use of AI) | Insurers and insurer-owned asset managers | AI governance programme, risk management and third-party oversight for AI systems used by insurers. |
| Firm model risk policy | Any firm that adopts one | Many asset managers voluntarily adopt an SR-style policy scaled to materiality; this project's framework is an example. |

## 2. How the three real estate models are governed here
| Control | RE-VAL-001 residential AVM | RE-CAP-001 cap-rate model | RE-FC-001 forecasting suite |
|---|---|---|---|
| Inventory and tier | Tier 2, in development | Tier 3, research only (synthetic data) | Tier 2, in development |
| Intended use | first-pass valuation, analyst review | methodology research only | scenario inputs with baselines shown |
| Prohibited use | appraisal or fair-value determination; out-of-sample markets | any valuation or investment use | standalone basis for trading or valuation |
| Development evidence | `artifacts/re/valuation_results.json`, learning modules 02-04 | same file, `cap_rates` section | `artifacts/re/forecast_results.json` |
| Release gate | candidate must not be worse than the ridge benchmark out of time (`finintel/re/mlops.py`) | n/a (not deployable) | must beat the random walk with a Diebold-Mariano test before any use |
| Monitoring | PSI on inputs and target (`re.mlops.monitor`) | input drift on the 10y yield (PSI 3.46: ACTION) | forecast error vs random walk each refit |
| Validation | `docs/models/VR_RE-VAL-001.md` (simulated independence, disclosed) | covered as limitations | `docs/models/VR_RE-FC-001.md` |

## 3. Practical differences to expect in an asset-management team
* **Valuation governance comes first.** The sharpest scrutiny is on any model that touches a reported value (NAV,
  fair value, client reports). Research and screening models are governed lighter, in proportion to their use.
* **Independence is often organisational, not regulatory.** A valuation committee or risk function challenges
  methodologies; there may be no separate model validation department.
* **Data licensing and lineage matter.** Commercial real estate data (transactions, rents, cap-rate surveys) is mostly
  vendor-licensed; the licence, not only the model, limits use. This project uses only public data plus labelled
  synthetic data for exactly that reason.
* **Generative AI** is governed separately in this repo (AI governance track: grounding, citations, entitlement tests),
  consistent with SR 26-2's exclusion of generative AI as recorded in the repo and with how many firms structure it.
