# Annotation guidelines — credit-risk extraction (v2)

Applies to every label in `data/finetune_v2/`. The synthetic generator (`finintel/finetune/data_v2.py`)
implements these rules mechanically. The real 10-K test labels (`scripts/build_real_extraction_set.py`)
were written by hand against them by one annotator (AI-assisted) and **still need human review**.
Inter-annotator agreement has not been measured.

## 1. Unit of annotation
A *passage* is a research-note paragraph or a 10-K excerpt, optionally preceded by a one-line header
naming the issuer (for example "Excerpt from the fiscal 2025 Form 10-K of KOHLS Corp."). The output is

```json
{"issuer": "...", "risks": [{"category": "...", "driver": "...", "direction": "...",
                             "severity": "...", "values": ["..."], "evidence": "..."}]}
```

## 2. What counts as a risk item
Extract one item for each sentence that states a **specific, evidenced credit-relevant fact** about
the issuer:
- a **change** in a credit metric (cash, cash flow, debt, leverage, margins, revenue, costs,
  interest expense, equity, maturities, coupons, impairments), or
- an **exposure**: a quantified or specifically described vulnerability (variable-rate share,
  rate/FX/fuel sensitivities, covenants, concentration, substantial indebtedness, bankruptcy or
  going-concern language, labour-contract expiry, network outages).

Do **not** extract:
- boilerplate ("could be adversely affected by general economic conditions", forward-looking
  statement disclaimers, "investors should consider the risk factors");
- governance, corporate news, strategy, targets and plans ("we target leverage below 3.0x");
- a level reported without a comparison and without adverse framing ("we had $6.4 billion of liquidity");
- explanations of an already-extracted change (the "driven by …" clause), and segment-level
  breakdowns of an already-extracted total;
- favourable sensitivities (higher interest income when rates rise).

If two sentences describe the **same** risk, extract one item and prefer the sentence that contains
the figures; extract a second item only when it adds a different fact (for example the variable-rate
share AND a separate rate-sensitivity figure). A passage with nothing to extract gets `"risks": []`.

## 3. Fields
| Field | Rule |
|---|---|
| `issuer` | The company the passage is about, as written in the header or text (full legal name if given). Pronouns ("we", "the company") refer to it. |
| `category` | One of `liquidity, leverage, refinancing, interest_rate, currency, commodity, profitability, demand, operational, legal_regulatory` (table below). |
| `driver` | The metric or factor in 1–4 words ("operating cash flow", "variable-rate debt"). Scored by token-F1, not exact match. |
| `direction` | `deteriorating` / `improving` from the **credit** point of view (debt up = deteriorating; revenue up = improving; costs up = deteriorating); `stable` if described as unchanged/comparable; `exposure` if the sentence states a vulnerability without a change over time. A one-off charge recognised in the period (impairment, extinguishment cost) is `deteriorating`. |
| `severity` | See §4. |
| `values` | Every number in the evidence sentence, copied exactly, with currency symbol, scale word and `%`/`x` (`"$4,038.5 million"`, `"47%"`, `"1.8x"`). Unit words such as *basis points, years, times, days, cents* are dropped (`"100"`, `"7.7"`). Calendar dates and fiscal years are not values. Duplicates once. |
| `evidence` | The single supporting sentence copied verbatim from the passage. |

Category guide: liquidity (cash, cash flow, liquidity facilities, financing commitments, bankruptcy /
going-concern threats) · leverage (debt levels, leases, pension deficits, equity cushion) ·
refinancing (maturities, coupons on new debt, covenants, extinguishment costs, market access) ·
interest_rate (floating-rate share, rate sensitivity, interest expense, coverage, hedging of rates) ·
currency (FX revenue share, translation, FX sensitivity) · commodity (fuel, energy, raw materials) ·
profitability (margins, EBITDA, operating income, goodwill and impairments) · demand (revenue,
bookings, traffic, market share, customer concentration, fee revenue) · operational (unit costs,
inventory, labour, outages, suppliers, plant utilisation) · legal_regulatory (fines, litigation,
investigations, regulated revenue, tax disputes).

## 4. Severity
- **Deteriorating**: `high` if the adverse change is ≥ 20% (stated or computable from the passage) or
  described as sharp / significant / substantial / material; `medium` for 5–20% or moderate /
  noticeable wording, and the default when the magnitude cannot be computed from the passage;
  `low` below 5% or slight / marginal / modest wording.
- **Improving** and **stable**: always `low`.
- **Exposure**: `high` for threats to solvency or liquidity (default, bankruptcy, liquidation, going
  concern, no committed refinancing, "substantial indebtedness") or a share ≥ 40%; `medium` for a share
  of 20–40% and the default for quantified sensitivities and other material exposures; `low` for a
  share below 20%. Covenant headroom is inverted (< 10% high, 10–25% medium, > 25% low).

## 5. Worked examples (from the real test set)
- *"Variable-rate debt instruments represented 47% of our total long-term debt as of December 31, 2025."* →
  interest_rate / variable-rate debt / exposure / **high** (47% ≥ 40%) / ["47%"].
- *"Our net cash provided by operating activities was $3.1 billion and $4.0 billion in 2025 and 2024,
  respectively, an $884 million year-over-year decrease …"* → liquidity / deteriorating / **high**
  (884 / 4,000 = 22%).
- *"As of November 30, 2025, we had $6.4 billion of liquidity …"* → nothing (a level without comparison).
- *"In the second quarter of 2025, we issued $360 million … of 10.000% senior secured notes …; in addition
  $353 million … of our 4.25% notes matured and were repaid."* → refinancing / refinancing cost /
  deteriorating / **high** (coupon more than doubled).

## 6. Known ambiguities (where reviewers will disagree)
- Whether a level disclosed inside a risk factor (e.g. Macy's credit-card revenue at 3.1% of sales) is
  an exposure or just context.
- Which sentence is the evidence when a risk is stated qualitatively and quantified in the next sentence.
- Severity of quantified sensitivities with no denominator (defaulted to medium).
- Category for cross-cutting items (pension deficit as leverage; covenants as refinancing).
These are reasons the real-text scores carry label noise; reviewers should check these cases first.
