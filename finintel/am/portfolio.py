"""Portfolio management: exposures, credit quality, restriction monitoring, stress tests, risk indicators.

Deterministic calculations only; no language model computes any number here. Bond pricing reuses
finintel.portfolio.analytics (full repricing; validated as PA-001). Assumptions that are not data are
labelled ILLUSTRATIVE and live in this file so a reviewer can see and challenge them:
  * risk-free yield: flat 4.00% (spread = YTM - 4.00%)
  * rating-to-spread table used only for the rating-migration stress
  * 40% recovery on default (IPS-003 default)
Distress-proxy scores (DM-001) are used as research-triage flags, never as default probabilities, as
required by the model's approved use and IPS-001 §7.
"""
from __future__ import annotations

from functools import lru_cache

import numpy as np
import pandas as pd
from scipy.optimize import brentq

from finintel.am import data
from finintel.portfolio import analytics as pa

RISK_FREE = 0.04  # ILLUSTRATIVE flat risk-free yield
RATING_NUM = {r: i + 1 for i, r in enumerate(pa.RATING_ORDER)}  # AAA = 1 ... CCC- = 19
ILLUSTRATIVE_SPREAD_BP = {  # ILLUSTRATIVE average spread by internal rating (migration stress only)
    "AAA": 40, "AA+": 50, "AA": 55, "AA-": 65, "A+": 75, "A": 85, "A-": 95, "BBB+": 110, "BBB": 130, "BBB-": 165,
    "BB+": 220, "BB": 260, "BB-": 300, "B+": 360, "B": 420, "B-": 500, "CCC+": 700, "CCC": 900, "CCC-": 1100}


def num_to_rating(x: float) -> str:
    """Nearest rating, or 'BBB-/BB+' when the average sits between two notches (avoids rounding a breach away)."""
    lo = int(np.clip(np.floor(x + 1e-9), 1, len(pa.RATING_ORDER)))
    if x - lo < 0.05 or lo == len(pa.RATING_ORDER):
        return pa.RATING_ORDER[lo - 1]
    if lo + 1 - x < 0.05:
        return pa.RATING_ORDER[lo]
    return f"{pa.RATING_ORDER[lo - 1]}/{pa.RATING_ORDER[lo]}"


def notch(rating: str, n: int) -> str:
    return pa.RATING_ORDER[min(RATING_NUM[rating] - 1 + n, len(pa.RATING_ORDER) - 1)]


# ----------------------------------------------------------------------------- book metrics
def reprice_book(h: pd.DataFrame) -> pd.DataFrame:
    """Recompute market value and weights after face or price changes (bond metrics stay per position)."""
    h = h.copy()
    h["market_value_musd"] = h.face_musd * h.price / 100
    h["weight"] = h.market_value_musd / h.market_value_musd.sum()
    return h


def book_metrics(h: pd.DataFrame) -> dict:
    """Everything the restriction checks need, from any (possibly hypothetical) book."""
    issuer = h.groupby("ticker").weight.sum()
    sector = h.groupby("sector").weight.sum()
    avg_num = float((h.weight * h.internal_rating.map(RATING_NUM)).sum())
    return {"issuer_weight": issuer.to_dict(), "sector_weight": sector.to_dict(),
            "max_issuer": (issuer.idxmax(), float(issuer.max())), "max_sector": (sector.idxmax(), float(sector.max())),
            "high_yield_weight": float(h[h.rating_bucket != "IG"].weight.sum()),
            "ccc_weight": float(h[h.rating_bucket == "CCC"].weight.sum()),
            "modified_duration": float((h.weight * h.modified_duration).sum()),
            "average_rating_num": avg_num, "average_rating": num_to_rating(avg_num),
            "nav_musd": float(h.market_value_musd.sum())}


@lru_cache(maxsize=1)
def book() -> pd.DataFrame:
    """Holdings with bond metrics, spreads and (governed) distress flags."""
    from finintel.research import holding_scores
    h = pa.holdings().copy()
    h["spread_bp"] = (h.ytm - RISK_FREE) * 1e4
    h["dts"] = h.modified_duration * h.spread_bp  # duration-times-spread (bp-years)
    s = {r["ticker"]: r for r in holding_scores()}
    h["dm001_status"] = h.ticker.map(lambda t: s[t]["status"])
    h["dm001_percentile"] = h.ticker.map(lambda t: s[t]["percentile"])
    h["distress_flag"] = h.ticker.map(lambda t: s[t]["status"] == "already_in_distress_state" or bool(s[t].get("elevated")))
    return h


# ----------------------------------------------------------------------------- exposures and credit quality
def exposures() -> dict:
    h, f = book(), data.fund()
    bench = f["benchmark_sector_weights"]
    sector = h.groupby("sector").weight.sum()
    active = {s: round(float(sector.get(s, 0) - bench.get(s, 0)), 4) for s in sorted(set(bench) | set(sector.index))}
    issuers = (h[["ticker", "issuer", "sector", "internal_rating", "face_musd", "price", "market_value_musd", "weight"]]
               .sort_values("weight", ascending=False))
    w = h.groupby("ticker").weight.sum().sort_values(ascending=False)
    return {"label": data.LABEL, "nav_musd": float(h.market_value_musd.sum()), "positions": int(len(h)),
            "issuers": issuers.round(4).to_dict(orient="records"),
            "sector_weights": sector.round(4).to_dict(), "benchmark_sector_weights": bench, "active_sector_weights": active,
            "sector_active_share": round(0.5 * sum(abs(v) for v in active.values()), 4),
            "concentration": {"top5_weight": float(w.head(5).sum()), "issuer_hhi": float((w ** 2).sum()),
                              "effective_number_of_issuers": float(1 / (w ** 2).sum()),
                              "sector_hhi": float((sector ** 2).sum())}}


def credit_quality() -> dict:
    h = book()
    by_rating = h.groupby("internal_rating").weight.sum()
    by_rating = by_rating.reindex([r for r in pa.RATING_ORDER if r in by_rating.index])
    m = book_metrics(h)
    return {"by_rating": by_rating.round(4).to_dict(), "by_bucket": h.groupby("rating_bucket").weight.sum().round(4).to_dict(),
            "average_rating": m["average_rating"], "average_rating_numeric": round(m["average_rating_num"], 3),
            "rating_scale": "AAA=1 ... BBB-=10 ... CCC-=19 (market-value weighted; internal ratings are illustrative, not agency ratings)",
            "weighted_spread_bp": float((h.weight * h.spread_bp).sum())}


# ----------------------------------------------------------------------------- restriction monitoring
def restriction_status(h: pd.DataFrame | None = None, distress: set[str] | None = None) -> list[dict]:
    """IPS-001 restrictions on a book (current book by default). Same function serves pre-trade checks."""
    h = book() if h is None else h
    f = data.fund()
    m = book_metrics(h)
    lim = {r.metric: r for r in pa.limits().itertuples()}
    distress = set(h[h.distress_flag].ticker) if distress is None and "distress_flag" in h else (distress or set())

    def row(rule, subject, value, limit, warning, source="limits.csv"):
        # every rule is "higher is worse" (the rating rule uses the numeric scale, where lower is better quality)
        status = "BREACH" if value > limit else "WARNING" if value >= warning else "OK"
        return {"rule": rule, "subject": subject, "value": round(float(value), 4), "limit": limit, "warning_level": warning,
                "status": status, "source": source}

    out = [row("issuer_weight", m["max_issuer"][0], m["max_issuer"][1], lim["issuer_weight"].max_value, lim["issuer_weight"].warning_level),
           row("sector_weight", m["max_sector"][0], m["max_sector"][1], lim["sector_weight"].max_value, lim["sector_weight"].warning_level),
           row("high_yield_weight", "portfolio", m["high_yield_weight"], lim["high_yield_weight"].max_value, lim["high_yield_weight"].warning_level),
           row("ccc_weight", "portfolio", m["ccc_weight"], lim["ccc_weight"].max_value, lim["ccc_weight"].warning_level),
           row("portfolio_duration", "portfolio", m["modified_duration"], lim["portfolio_duration"].max_value, lim["portfolio_duration"].warning_level),
           row("distress_flag_weight", ",".join(sorted(distress)), float(h[h.ticker.isin(distress)].weight.sum()),
               lim["distress_flag_weight"].max_value, lim["distress_flag_weight"].warning_level),
           # IPS-001 §4: average rating BBB- or better. Not in limits.csv (see operations.policy_reconciliation).
           {**row("average_rating", "portfolio", m["average_rating_num"], RATING_NUM[f["min_average_rating"]],
                  RATING_NUM[f["min_average_rating"]] - 0.5, source="IPS-001 §4"),
            "value_rating": m["average_rating"], "limit_rating": f["min_average_rating"]}]
    held_em = sorted(set(f["enhanced_monitoring"]) & set(h.ticker))
    out.append({"rule": "enhanced_monitoring_holdings", "subject": ",".join(held_em), "value": float(h[h.ticker.isin(held_em)].weight.sum()),
                "limit": None, "warning_level": None, "status": "INFO" if held_em else "OK", "source": "IPS-001 §6 / IC memo 2026-02-11"})
    return out


def pretrade_check(trades: pd.DataFrame, role: str = "portfolio_manager") -> list[dict]:
    """Check each proposed trade independently against the current book (IPS-001).

    Order: universe -> compliance lists -> enhanced monitoring -> position -> post-trade limits.
    Compliance-list reasons are disclosed only to the compliance role; others see 'compliance_preclearance_required'.
    """
    base, f, cl = book(), data.fund(), data.compliance_lists()
    before = {b["rule"]: b for b in restriction_status()}
    out = []
    for t in trades.itertuples():
        rules, status = [], "PASS"
        warnings = []
        if t.ticker not in set(base.ticker):
            rules.append("not_in_issuer_universe")
        if t.side == "BUY" and t.ticker in cl["restricted_list"]:
            rules.append("restricted_list")
        if t.side == "BUY" and t.ticker in f["enhanced_monitoring"]:
            rules.append("enhanced_monitoring")
        if not rules:
            h = base.copy()
            i = h.index[h.ticker == t.ticker][0]
            delta = t.face_musd if t.side == "BUY" else -t.face_musd
            if h.at[i, "face_musd"] + delta < -1e-9:
                rules.append("position_oversold")
            else:
                h.at[i, "face_musd"] += delta
                h = reprice_book(h[h.face_musd > 1e-9])
                for r in restriction_status(h):
                    b = before[r["rule"]]
                    if r["status"] != "BREACH" or r["limit"] is None:
                        if r["status"] == "WARNING" and b["status"] == "OK":
                            warnings.append(r["rule"])
                        continue
                    # A new breach blocks. An existing (e.g. passive) breach blocks only trades that worsen it,
                    # so risk-reducing trades remain possible while a cure plan is in place (OP-002 §3-4).
                    if b["status"] != "BREACH" or r["value"] > b["value"] + 1e-9:
                        rules.append(r["rule"])
        if rules:
            status = "BLOCK"
        elif t.ticker in cl["watch_list"]:  # surveillance reviews all trading in watch-list names
            status, rules = "REVIEW", ["watch_list"]
        shown = ["compliance_preclearance_required" if r in ("restricted_list", "watch_list") and role != "compliance" else r
                 for r in rules]
        out.append({"trade_id": t.trade_id, "side": t.side, "ticker": t.ticker, "face_musd": float(t.face_musd),
                    "status": status, "rules": shown, "_rules_internal": rules, "new_warnings": warnings})
    return out


def evaluate_pretrade() -> dict:
    """Score the engine against the hand-authored expected outcomes in proposed_trades.csv."""
    trades = data.proposed_trades()
    res = pretrade_check(trades, role="compliance")
    rows, correct_status, correct_rule = [], 0, 0
    for r, t in zip(res, trades.itertuples()):
        ok_s = r["status"] == t.expected_status
        ok_r = (t.expected_rule == "" and not r["_rules_internal"]) or (t.expected_rule in r["_rules_internal"])
        correct_status += ok_s
        correct_rule += ok_r
        rows.append({"trade_id": t.trade_id, "expected": f"{t.expected_status} {t.expected_rule}".strip(),
                     "actual": f"{r['status']} {','.join(r['_rules_internal'])}".strip(), "status_ok": ok_s, "rule_ok": ok_r})
    n = len(rows)
    blocks = [x for x in rows if x["expected"].startswith("BLOCK")]
    return {"n": n, "status_accuracy": correct_status / n, "rule_accuracy": correct_rule / n,
            "block_recall": sum(1 for x in blocks if x["actual"].startswith("BLOCK")) / len(blocks), "cases": rows,
            "note": f"{n} hand-authored test cases; expected outcomes written by applying IPS-001 by hand. Small n: a regression test, not a statistical estimate."}


# ----------------------------------------------------------------------------- stress testing
def _price_change(r, dy: float) -> float:
    t, cf = pa.cashflows(r.coupon_pct, r.maturity)
    return pa.price_from_yield(r.ytm + dy, t, cf) / pa.price_from_yield(r.ytm, t, cf) - 1


def standard_scenarios() -> list[dict]:
    f = data.fund()
    out = []
    for s in pa.all_scenarios():
        s = {k: v for k, v in s.items() if k != "by_sector_musd"}
        if s["scenario"] == "recession":
            loss = -s["pnl_pct_nav"]
            s["ips003_status"] = ("BREACH" if loss > f["recession_loss_tolerance_pct_nav"] else
                                  "ESCALATE" if loss > f["recession_loss_escalation_pct_nav"] else "OK")
        out.append(s)
    return out


def rating_migration_stress(tickers: list[str] | None = None, notches: int = 2) -> dict:
    """Downgrade the given issuers (default: DM-001-flagged) by n notches; reprice with ILLUSTRATIVE spread changes."""
    h = book().copy()
    tickers = tickers or sorted(h[h.distress_flag].ticker)
    rows, new_rating = [], h.internal_rating.copy()
    for i, r in h.iterrows():
        if r.ticker not in tickers:
            continue
        nr = notch(r.internal_rating, notches)
        dy = (ILLUSTRATIVE_SPREAD_BP[nr] - ILLUSTRATIVE_SPREAD_BP[r.internal_rating]) / 1e4
        pc = _price_change(r, dy)
        new_rating[i] = nr
        rows.append({"ticker": r.ticker, "from": r.internal_rating, "to": nr, "spread_change_bp": round(dy * 1e4),
                     "price_change_pct": round(pc, 4), "pnl_musd": round(pc * r.market_value_musd, 4)})
    pnl = sum(x["pnl_musd"] for x in rows)
    h2 = h.copy()
    h2["internal_rating"] = new_rating
    h2["rating_bucket"] = h2.internal_rating.map(pa.bucket)
    after = {r["rule"]: r["status"] for r in restriction_status(h2)}
    before = {r["rule"]: r["status"] for r in restriction_status(h)}
    return {"tickers": tickers, "notches": notches, "positions": rows, "pnl_musd": pnl, "pnl_pct_nav": pnl / h.market_value_musd.sum(),
            "passive_breaches_after": {k: v for k, v in after.items() if v in ("BREACH", "WARNING") and before.get(k) != v},
            "assumption": "ILLUSTRATIVE rating-to-spread table; full repricing; ratings are internal and illustrative."}


def default_stress(tickers: list[str] | None = None, recovery: float | None = None) -> dict:
    h = book()
    recovery = data.fund()["default_recovery_rate"] if recovery is None else recovery
    tickers = tickers or sorted(h[h.distress_flag].ticker)
    d = h[h.ticker.isin(tickers)]
    loss = d.market_value_musd - d.face_musd * recovery
    return {"tickers": tickers, "recovery_rate": recovery,
            "positions": [{"ticker": t, "market_value_musd": round(mv, 4), "loss_musd": round(lo, 4)}
                          for t, mv, lo in zip(d.ticker, d.market_value_musd, loss)],
            "loss_musd": float(loss.sum()), "loss_pct_nav": float(loss.sum() / h.market_value_musd.sum()),
            "assumption": "Jump-to-default at the stated recovery rate (IPS-003 default 40%); no correlation model."}


def reverse_stress(target_loss_pct_nav: float = 0.10) -> dict:
    """Uniform spread widening (bp) that produces the target loss under full repricing (IPS-003 §4)."""
    h = book()
    nav = h.market_value_musd.sum()

    def loss(bp):
        return -sum(_price_change(r, bp / 1e4) * r.market_value_musd for r in h.itertuples()) / nav - target_loss_pct_nav
    bp = brentq(loss, 0, 5000)
    return {"target_loss_pct_nav": target_loss_pct_nav, "uniform_spread_widening_bp": round(bp, 1),
            "method": "root-finding (Brent) on full-repricing portfolio P&L; rates unchanged"}


# ----------------------------------------------------------------------------- risk indicators
def risk_indicators() -> dict:
    h = book()
    nav = h.market_value_musd.sum()
    vol = pa.historical_vol()
    px = pd.read_csv(pa.PDIR / "price_history_synthetic.csv").set_index("date")
    rets = np.log(px).diff().dropna()
    w = h.set_index("ticker").loc[rets.columns, "weight"].to_numpy()
    port = rets.to_numpy() @ w
    sigma_m = vol["portfolio_vol_annualised"] / np.sqrt(12)
    m = book_metrics(h)
    return {"nav_musd": float(nav), "modified_duration": m["modified_duration"], "dv01_usd": float(h.dv01_usd.sum()),
            "spread_duration": float((h.weight * h.modified_duration).sum()),
            "cs01_usd": float((h.modified_duration * h.market_value_musd * 1e6 * 1e-4).sum()),
            "weighted_spread_bp": float((h.weight * h.spread_bp).sum()), "dts_bp_years": float((h.weight * h.dts).sum()),
            "high_yield_weight": m["high_yield_weight"], "ccc_weight": m["ccc_weight"], "average_rating": m["average_rating"],
            "distress_flag_weight": float(h[h.distress_flag].weight.sum()), "distress_flagged": sorted(h[h.distress_flag].ticker),
            "portfolio_vol_annualised": vol["portfolio_vol_annualised"],
            "var95_1m_parametric_musd": float(1.645 * sigma_m * nav),
            "var95_1m_historical_musd": float(-np.quantile(port, 0.05) * nav), "history_months": int(len(port)),
            "notes": ["Spread = YTM - ILLUSTRATIVE 4.00% flat risk-free yield.",
                      "Spread duration approximated by modified duration (fixed-rate bullets); CS01 equals DV01 under that approximation.",
                      "VaR uses SYNTHETIC price history (35 monthly returns): illustrative only.",
                      "Distress flags come from DM-001 (approved for research triage only; not default probabilities)."]}


def quant_integration() -> dict:
    """DM-001 outputs joined to positions, with the model's governance status and use restriction."""
    from finintel.research import model_status
    h = book()
    cols = ["ticker", "issuer", "internal_rating", "weight", "price", "dm001_status", "dm001_percentile", "distress_flag"]
    return {"model": model_status(), "positions": h[cols].sort_values("dm001_percentile", ascending=False, na_position="first")
            .round(4).to_dict(orient="records"),
            "use": "Research triage and limit L6 monitoring only (IPS-001 §7). Not used for sizing or as probabilities of default."}
