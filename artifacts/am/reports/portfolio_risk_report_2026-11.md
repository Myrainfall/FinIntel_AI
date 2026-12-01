# Harborview Credit Fund - Portfolio Risk Report 2026-11 (DRAFT, auto-prepared)
_SYNTHETIC business data (fictional Harborview Credit Fund); issuer financials are public SEC XBRL data. Prepared by FinIntel from deterministic analytics (PA-001, TL-001, TL-002, DM-001 triage flags). Risk must review before distribution._

## Summary
- NAV $157.4m in 24 positions; modified duration 4.31; DV01 $67,837.
- Average internal rating BBB-/BB+ (numeric 10.312); sub-IG 38.6%; CCC 2.9%.
- Weighted spread 285bp (vs illustrative 4.00% risk-free); DTS 1033 bp-years.
- Illustrative 1-month 95% VaR $1.37m (parametric, synthetic history).
- Issuers flagged by DM-001 for review: AAL, AMC, BBWI, LUMN (8.6% of NAV).

## Restrictions (IPS-001)
| Rule | Subject | Value | Limit | Status |
|---|---|---|---|---|
| issuer_weight | F | 0.0675 | 0.075 | WARNING |
| sector_weight | Telecom & Media | 0.1885 | 0.2 | WARNING |
| high_yield_weight | portfolio | 0.3859 | 0.4 | WARNING |
| ccc_weight | portfolio | 0.0287 | 0.05 | OK |
| portfolio_duration | portfolio | 4.311 | 7.0 | OK |
| distress_flag_weight | AAL,AMC,BBWI,LUMN | 0.0856 | 0.1 | WARNING |
| average_rating | portfolio | 10.31 | 10 | BREACH |
| enhanced_monitoring_holdings | AMC,LUMN | 0.02869 | None | INFO |

## Sector weights vs benchmark
| Sector | Fund | Benchmark | Active |
|---|---|---|---|
| Energy | 5.9% | 12.0% | -6.0% |
| Healthcare | 5.5% | 11.0% | -5.5% |
| Airlines | 12.4% | 8.0% | +4.4% |
| Autos | 13.1% | 9.0% | +4.1% |
| Consumer Products | 2.4% | 6.0% | -3.6% |
| Telecom & Media | 18.9% | 16.0% | +2.9% |
| Technology | 14.3% | 12.0% | +2.3% |
| Retail | 9.0% | 8.0% | +1.0% |
| Aerospace & Defense | 6.3% | 6.0% | +0.3% |
| Leisure & Travel | 12.2% | 12.0% | +0.2% |

## Scenarios (full repricing; hypothetical shocks)
| Scenario | P&L $m | % NAV | IPS-003 |
|---|---|---|---|
| Parallel +100bp rates | -6.55 | -4.16% | - |
| Parallel +200bp rates | -12.65 | -8.04% | - |
| Parallel -100bp rates | +7.04 | +4.47% | - |
| Recession: rates -100bp; IG +150bp, HY +400bp, CCC +900bp | -7.83 | -4.98% | OK |
| Stagflation: rates +150bp; IG +75bp, HY +250bp, CCC +600bp | -17.12 | -10.88% | - |
| Leisure & Travel demand shock: sector spreads +600bp | -2.94 | -1.87% | - |

Reverse stress: a uniform 253bp spread widening produces a 10% NAV loss.

## Concentration
- Top-5 issuers 31.9%; effective number of issuers 20.3; sector active share 15.2%.
