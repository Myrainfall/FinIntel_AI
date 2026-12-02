"""Financial ratios, feature engineering and the distress-PROXY label (Module B).

IMPORTANT — label honesty
-------------------------
Reliable public default/bankruptcy labels are not available in SEC XBRL frames. The target
is therefore a *financial distress proxy* derived from the next year's reported financials:

    D(t) = 1  if  book equity(t) <= 0
               or (EBIT(t) / interest expense(t) < 1  and  operating cash flow(t) < 0)

    y(t) = 1  if  D(t) = 0  and  D(t+1) = 1     (transition INTO distress next year)

Only firms that are NOT distressed at t and that file again at t+1 are scored. Firms that stop
filing (which includes many real bankruptcies, but also M&A and going-private deals) are
excluded — a known survivorship/censoring limitation. Model outputs are relative risk scores
for research triage. They are NOT probabilities of default and must not be used as PDs.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

FEATURES = [
    "wc_ta",            # working capital / total assets          (Altman X1)
    "re_ta",            # retained earnings / total assets        (Altman X2)
    "ebit_ta",          # EBIT / total assets                     (Altman X3)
    "eq_tl",            # book equity / total liabilities         (Altman X4, book version)
    "sales_ta",         # revenue / total assets                  (Altman X5)
    "tl_ta",            # total liabilities / total assets        (leverage)
    "ltd_ta",           # long-term debt / total assets
    "cash_ta",          # cash / total assets                     (liquidity)
    "cfo_tl",           # operating cash flow / total liabilities (debt service capacity)
    "roa",              # net income / total assets
    "current_ratio",    # current assets / current liabilities
    "log_icr",          # signed log(1+|EBIT/interest|), capped
    "log_assets",       # size
    "rev_growth",       # revenue growth y/y
    "d_tl_ta",          # change in leverage y/y
    "d_roa",            # change in ROA y/y
    "miss_interest",    # missing-data indicators are informative and keep rows usable
    "miss_ltd",
]

FEATURE_DESCRIPTIONS = {
    "wc_ta": "Working capital / total assets",
    "re_ta": "Retained earnings / total assets",
    "ebit_ta": "Operating income (EBIT) / total assets",
    "eq_tl": "Book equity / total liabilities",
    "sales_ta": "Revenue / total assets (asset turnover)",
    "tl_ta": "Total liabilities / total assets",
    "ltd_ta": "Long-term debt / total assets",
    "cash_ta": "Cash / total assets",
    "cfo_tl": "Operating cash flow / total liabilities",
    "roa": "Net income / total assets",
    "current_ratio": "Current assets / current liabilities",
    "log_icr": "Signed log interest coverage (EBIT / interest expense)",
    "log_assets": "Log total assets (size)",
    "rev_growth": "Revenue growth, year over year",
    "d_tl_ta": "Change in liabilities/assets, year over year",
    "d_roa": "Change in ROA, year over year",
    "miss_interest": "Interest expense not reported (indicator)",
    "miss_ltd": "Long-term debt not reported (indicator)",
}


def _safe_div(a: pd.Series, b: pd.Series) -> pd.Series:
    return a / b.where(b.abs() > 0)


def distress_state(df: pd.DataFrame) -> pd.Series:
    icr = _safe_div(df["operating_income"], df["interest_expense"])
    neg_equity = df["equity"] <= 0
    coverage_fail = (icr < 1) & (df["cfo"] < 0)
    return (neg_equity | coverage_fail.fillna(False)).astype(int)


def compute_ratios(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    ta = out["total_assets"]
    out["wc_ta"] = _safe_div(out["current_assets"] - out["current_liabilities"], ta)
    out["re_ta"] = _safe_div(out["retained_earnings"], ta)
    out["ebit_ta"] = _safe_div(out["operating_income"], ta)
    out["eq_tl"] = _safe_div(out["equity"], out["total_liabilities"])
    out["sales_ta"] = _safe_div(out["revenue"], ta)
    out["tl_ta"] = _safe_div(out["total_liabilities"], ta)
    out["ltd_ta"] = _safe_div(out["long_term_debt"], ta)
    out["cash_ta"] = _safe_div(out["cash"], ta)
    out["cfo_tl"] = _safe_div(out["cfo"], out["total_liabilities"])
    out["roa"] = _safe_div(out["net_income"], ta)
    out["current_ratio"] = _safe_div(out["current_assets"], out["current_liabilities"]).clip(upper=20)
    icr = _safe_div(out["operating_income"], out["interest_expense"]).clip(-100, 100)
    out["log_icr"] = np.sign(icr) * np.log1p(icr.abs())
    out["log_assets"] = np.log(ta)
    out["miss_interest"] = out["interest_expense"].isna().astype(int)
    out["miss_ltd"] = out["long_term_debt"].isna().astype(int)
    return out


def build_model_frame(panel: pd.DataFrame) -> pd.DataFrame:
    """Firm-year modelling frame with t-1 deltas and the t+1 proxy label.

    Leakage controls: features use only information at t and t-1; the label uses t+1; the
    t+1 row must be the *next consecutive* fiscal year (no gaps).
    """
    df = panel.sort_values(["cik", "fiscal_year"]).copy()
    # Scope: non-financial corporates with a classified balance sheet (banks/insurers do
    # not report current assets; their distress mechanics differ).
    df = df[df["current_assets"].notna() & df["current_liabilities"].notna()]
    df = compute_ratios(df)
    df["D"] = distress_state(df)
    g = df.groupby("cik")
    prev_year = g["fiscal_year"].shift(1)
    next_year = g["fiscal_year"].shift(-1)
    consecutive_prev = prev_year == df["fiscal_year"] - 1
    df["rev_growth"] = (_safe_div(df["revenue"], g["revenue"].shift(1)) - 1).where(consecutive_prev).clip(-1, 5)
    df["d_tl_ta"] = (df["tl_ta"] - g["tl_ta"].shift(1)).where(consecutive_prev)
    df["d_roa"] = (df["roa"] - g["roa"].shift(1)).where(consecutive_prev)
    df["D_next"] = g["D"].shift(-1).where(next_year == df["fiscal_year"] + 1)
    # Population: not distressed now, observed next year.
    df = df[(df["D"] == 0) & df["D_next"].notna()].copy()
    df["target"] = df["D_next"].astype(int)
    return df.reset_index(drop=True)


class Winsorizer:
    """Clip each feature to train-set quantiles. Fit on TRAIN ONLY (leakage control)."""

    def __init__(self, lower: float = 0.01, upper: float = 0.99):
        self.lower, self.upper = lower, upper
        self.bounds_: dict[str, tuple[float, float]] = {}

    def fit(self, X: pd.DataFrame) -> "Winsorizer":
        for c in X.columns:
            self.bounds_[c] = (float(X[c].quantile(self.lower)), float(X[c].quantile(self.upper)))
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        X = X.copy()
        for c, (lo, hi) in self.bounds_.items():
            X[c] = X[c].clip(lo, hi)
        return X
