# DRAFT Distress Review Memorandum - LUMN, AMC, AAL, XRX
_Prepared 2026-12-01 by FinIntel for pat.pm. SYNTHETIC business data (fictional Harborview Credit Fund); issuer financials are public SEC XBRL data. AI-assisted draft under IPS-002: requires portfolio manager and Head of Credit Research sign-off; it does not trigger trades._

## 1. Why these issuers are under review
- **Lumen Technologies (LUMN)** - weight 1.49%, internal rating CCC+, price 78.0. Triggers: DM-001: already in distress-proxy state (negative equity or coverage failure); Bond price 78.0 below 85; Internal rating CCC+ (CCC+ or below); Research outlook downgraded Positive -> Negative - Watch (2026-04-15). [calc: am.research.distress_alerts]
- **AMC Entertainment (AMC)** - weight 1.38%, internal rating CCC, price 72.5. Triggers: DM-001: already in distress-proxy state (negative equity or coverage failure); Bond price 72.5 below 85; Internal rating CCC (CCC+ or below). [calc: am.research.distress_alerts]
- **American Airlines Group (AAL)** - weight 2.47%, internal rating B, price 97.0. Triggers: DM-001: already in distress-proxy state (negative equity or coverage failure); Research outlook downgraded Negative -> Negative - Watch (2026-04-15). [calc: am.research.distress_alerts]
- **Xerox Holdings Corp (XRX)** - weight 2.06%, internal rating B+, price 81.0. Triggers: DM-001: top quintile (percentile 84); Bond price 81.0 below 85. [calc: am.research.distress_alerts]

## 2. Financial comparison (FY2025, SEC XBRL)
| Issuer | Liab./assets | Interest cover | Op. margin | CFO/liab. | Current ratio | Revenue growth |
|---|---|---|---|---|---|---|
| LUMN | 103.3% | -0.63x | -6.5% | 13.4% | 1.80x | -5.4% |
| AMC | 123.6% | -0.04x | -0.4% | -1.2% | 0.41x | 4.6% |
| AAL | 106.0% | n/a | 2.7% | 4.7% | 0.50x | 0.8% |
| XRX | 93.1% | n/a | n/a | 2.4% | 1.11x | 12.9% |
[calc: am.research.compare_issuers]

## 3. Research evidence (cited)
**LUMN outlook history:** Stable (2023) -> Negative (2024) -> Positive (2025) -> Negative - Watch (2026) [calc: research_notes]
- LUMN: Liquidity and refinancing Cash of $1.00bn compares with current liabilities of $4.39bn (current ratio 1.80x). [1]
- LUMN: The principal drivers are: leverage (liabilities/assets) rose from 98.6% to 103.3%; return on assets declined from -0.2% to -5.1%; book equity is negative ($-1.12bn). [2]
- LUMN: Key risks and research actions We recommend additional research on refinancing capacity, covenant headroom and recovery value, and escalation to the investment committee if the position exceeds limits. [3]
**AMC outlook history:** Negative - Watch (2023) -> Negative (2024) -> Negative - Watch (2025) -> Negative - Watch (2026) [calc: research_notes]
- AMC: Liquidity and refinancing Cash of $0.43bn compares with current liabilities of $1.77bn (current ratio 0.41x). [4]
- AMC: The principal drivers are: leverage (liabilities/assets) rose from 121.3% to 123.6%; return on assets declined from -4.3% to -7.9%; book equity is negative ($-1.89bn); operating cash flow was negative ($-0.12bn). [5]
- AMC: Key risks and research actions We recommend additional research on refinancing capacity, covenant headroom and recovery value, and escalation to the investment committee if the position exceeds limits. [6]
**AAL outlook history:** Stable (2023) -> Negative (2024) -> Negative (2025) -> Negative - Watch (2026) [calc: research_notes]
- AAL: Liquidity and refinancing Cash of n/a compares with current liabilities of $24.49bn (current ratio 0.50x). [7]
- AAL: Key risks and research actions We recommend additional research on refinancing capacity, covenant headroom and recovery value, and escalation to the investment committee if the position exceeds limits. [8]
**XRX outlook history:** Negative (2023) -> Stable (2024) -> Negative (2025) -> Stable (2026) [calc: research_notes]
- XRX: Liquidity and refinancing Cash of $0.51bn compares with current liabilities of $3.22bn (current ratio 1.11x). [9]
- XRX: The principal drivers are: leverage (liabilities/assets) rose from 84.4% to 93.1%; return on assets improved from -15.8% to -10.5%. [10]

## 4. Stress impact on the fund (IPS-003 methods)
- Two-notch downgrade of LUMN, AMC, AAL, XRX: P&L -0.63m (-0.40% of NAV); passive limit changes: {'ccc_weight': 'BREACH'}. [calc: am.portfolio.rating_migration_stress]
- Jump-to-default at 40% recovery: loss 6.03m (3.83% of NAV). [calc: am.portfolio.default_stress]

## 5. Current restriction status (IPS-001)
- issuer_weight (F): 0.0675 vs limit 0.075 -> **WARNING** (limits.csv). [calc: am.portfolio.restriction_status]
- sector_weight (Telecom & Media): 0.1885 vs limit 0.2 -> **WARNING** (limits.csv). [calc: am.portfolio.restriction_status]
- high_yield_weight (portfolio): 0.3859 vs limit 0.4 -> **WARNING** (limits.csv). [calc: am.portfolio.restriction_status]
- distress_flag_weight (AAL,AMC,BBWI,LUMN): 0.0856 vs limit 0.1 -> **WARNING** (limits.csv). [calc: am.portfolio.restriction_status]
- average_rating (portfolio): 10.31 vs limit 10 -> **BREACH** (IPS-001 §4). [calc: am.portfolio.restriction_status]
- enhanced_monitoring_holdings (AMC,LUMN): 0.02869 vs limit None -> **INFO** (IPS-001 §6 / IC memo 2026-02-11). [calc: am.portfolio.restriction_status]

## 6. Models used and their validation status
| Model | Version | Status | Open findings | Use restriction |
|---|---|---|---|---|
| DM-001 Corporate distress-proxy model (XGBoost, v2) | 2.0.0 | in_use | {'Low': 1, 'Medium': 6} | Research triage and ranking only; scores are not probabilities of default and must not be used for sizing, pricing, capi |
| PA-001 Bond analytics and scenario engine | 1.0.0 | under_review | none | Fixed-rate bullet bonds only; scenario P&L by full repricing |
| TL-001 Investment limit monitoring rules | 1.0.0 | in_use | none | - |
| GA-001 Investment Research Copilot (RAG) | 1.2.0 | pending_validation | none | - |
| GA-004 Risk extractor (Qwen2.5-0.5B-Instruct + LoRA) | 2.0.0 | pending_validation | none | - |
| TL-002 Pre-trade compliance rules engine | 1.0.0 | in_development | none | - |

## 7. Decision options for the portfolio manager (not a recommendation)
- Hold with enhanced monitoring; - Reduce to below the IPS-002 review threshold; - Exit.
Record the decision and rationale; the system does not choose.

## Sign-off
- Portfolio manager: ____________  - Head of Credit Research: ____________  - Date: ________

## Sources
[1] Harborview Credit Deep Dive - Lumen Technologies (LUMN) v1 (2026-06-30), p.3 - synthetic/research/deepdive_LUMN_2026-06-30.pdf
[2] Lumen Technologies credit research report v2 (2026-04-15), p.1 - synthetic/research_LUMN_v2_2026-04-15.pdf
[3] Lumen Technologies credit research report v2 (2026-04-15), p.3 - synthetic/research_LUMN_v2_2026-04-15.pdf
[4] Harborview Credit Deep Dive - AMC Entertainment Holdings (AMC) v1 (2026-06-30), p.3 - synthetic/research/deepdive_AMC_2026-06-30.pdf
[5] AMC Entertainment credit research report v2 (2026-04-15), p.1 - synthetic/research_AMC_v2_2026-04-15.pdf
[6] AMC Entertainment credit research report v2 (2026-04-15), p.3 - synthetic/research_AMC_v2_2026-04-15.pdf
[7] Harborview Credit Deep Dive - American Airlines Group (AAL) v1 (2026-06-30), p.3 - synthetic/research/deepdive_AAL_2026-06-30.pdf
[8] American Airlines Group credit research report v2 (2026-04-15), p.3 - synthetic/research_AAL_v2_2026-04-15.pdf
[9] Harborview Credit Deep Dive - Xerox Holdings (XRX) v1 (2026-06-30), p.3 - synthetic/research/deepdive_XRX_2026-06-30.pdf
[10] Xerox Holdings Corp credit research report v2 (2026-04-15), p.1 - synthetic/research_XRX_v2_2026-04-15.pdf
