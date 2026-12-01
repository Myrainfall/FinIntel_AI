# Real estate data card

All files downloaded 2026-12-01 through public GitHub mirrors (the environment's network policy blocks FRED, Zillow,
FHFA, Census and OpenML directly). SHA-256 hashes are recorded in `data/DATA_MANIFEST.json`.

## Public data
| File | What it is | Rows / span | Source and licence | Used for |
|---|---|---|---|---|
| `raw/ames_housing.csv` | Residential sales in Ames, Iowa, 80 property attributes + sale price and sale month | 2,930 sales, Jan 2006 - Jul 2010 (2,412 after De Cock's recommended filters: normal sales, < 4,000 sq ft) | De Cock (2011), *Journal of Statistics Education* 19(3), released for education; mirror github.com/wblakecannon/ames | Residential valuation, gradient boosting, out-of-time test across the 2008-09 housing downturn |
| `raw/california_housing_1990.csv` | Median house value by census block group with income, rooms, population, location | 20,640 block groups, 1990 | Pace & Barry (1997), StatLib; mirror github.com/ageron/handson-ml2 | Spatial cross-sectional valuation, cross-check of Ames conclusions |
| `raw/case_shiller_20city_nsa.csv`, `_sa.csv`, `case_shiller_national.csv` | S&P CoreLogic Case-Shiller home price indices (Jan 2000 = 100) | 20 metros monthly 1987-01 to 2026-09; national from 1975 | datahub.io `house-prices-us`, ODC-PDDL-1.0 | Market forecasting (naive, ETS/ARIMA, gradient boosting, LSTM, Transformer) |
| `raw/us_10y_yield_monthly.csv` | US 10-year Treasury constant-maturity yield, % | monthly 1953-04 to 2026-10 | datahub.io `bond-yields-us-10y` (Federal Reserve H.15 via FRED), PDDL | Interest-rate sensitivity; anchor for synthetic cap rates |
| `raw/us_cpi_monthly.csv` | US CPI-U index and inflation | monthly to 2026-10 | datahub.io `cpi-us` (BLS), PDDL | Real vs nominal adjustments, macro features |

Known issues: Case-Shiller has missing early observations for some metros (445 missing cells, mostly before 1991);
Ames covers one small city and five years; California is 1990 data and its target is capped at $500,001.

## Synthetic data (labelled SYNTHETIC wherever shown)
No public, property-level commercial real estate dataset with cap rates, rents, vacancy and loans is available.
The project therefore generates commercial data by **documented rules** in `finintel/re/data.py`:

| File | Generator | Real input | Rule |
|---|---|---|---|
| `synthetic/cre_transactions_synthetic.csv` | `synthetic_cre_transactions()` (seed 26) | the 10y yield in each sale month (2002-2026) | `cap_rate_rule`: 4.5% + 0.45 x (10y - 4%) + property-type spread + metro-tier + non-linear age, vacancy, lease-term, quality and rate-shock terms + N(0, 35bp) noise |
| `synthetic/re_portfolio_synthetic.csv` | `synthetic_portfolio()` (seed 7) | the latest 10y yield (5.13%, Oct 2026) | 40 holdings (office, industrial, retail, multifamily, single-family rental) valued at `cap_rate_rule`; loans sized to min(target LTV, DSCR >= 1.25) |

**Consequence for modelling:** a model trained on the synthetic transactions can at best recover `cap_rate_rule`.
Results on it demonstrate *method mechanics* (bias-variance, interactions, early stopping, explainability against
a known truth), not market behaviour. Real-world conclusions come only from the public datasets.
