# Model Development Document — PA-001 Bond Analytics and Scenario Engine

_Generated 2026-12-02._

## Purpose
Duration, convexity, DV01, limit utilisation inputs and hypothetical scenario P&L for the synthetic Harborview Credit Fund. Fixed-rate bullet bonds only.

## Methodology
Yield solved from clean price by Brent's method on semi-annual cash flows; Macaulay/modified duration and convexity in closed form; scenario P&L by second-order Taylor expansion `dP/P ≈ −D·Δy + ½·C·Δy²` with rate and rating-bucket spread shocks.

## Assumptions and limitations
- Settlement = as-of date; accrued interest ignored (clean-price MV).
- Spread duration ≈ modified duration (bullets only). Callable/floating bonds out of scope.
- Scenario shocks are hypothetical, not calibrated to history. Price history for volatility is synthetic.
- Taylor approximation error grows with shock size (see VR).
