"""DM-001 v2 validation (SIMULATED validator role: val.mrm).

INDEPENDENCE DISCLOSURE: the developer code (finintel/quant/develop.py) and this validator code were written by
the same author (an AI assistant) in one project. Separation is procedural only: the validator (a) does not import
the developer's feature code for the implementation test, (b) recomputes every metric from the raw panel and the
serialised model, (c) builds its own challenger, and (d) records findings the developer must answer. This is NOT
genuine independent institutional validation as described in SR 26-2 (effective challenge by staff with
"sufficient independence" and "organizational standing").

Tests
  V1 implementation accuracy   independent re-implementation of ratios + label vs developer frame
  V2 replication               developer-reported metrics reproduced from the serialised champion
  V3 conceptual soundness      directional responses vs credit theory (champion and monotone variant)
  V4 outcomes analysis         yearly binomial back-test (traffic lights), Hosmer-Lemeshow, calibration ratio
  V5 benchmarking              champion vs logistic baseline, RF, Altman Z'' and a validator-built challenger
  V6 sensitivity / stress      fundamental stress must raise scores; magnitude plausibility
  V7 stability                 PSI train -> test / OOT / FY2025 scoring population
  V8 data quality / censoring  duplicates, extreme values, missing-rate drift, censoring by risk decile
  V9 population / use          seen vs new firms; out-of-population handling in the application
"""
from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy import stats
from scipy.special import expit
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[2]
PANEL = ROOT / "data" / "processed" / "fundamentals_panel.csv"
V2 = ROOT / "artifacts" / "quant" / "v2"
OUT = ROOT / "artifacts" / "validation" / "v2"
YEARS = {"train": (2010, 2018), "validation": (2019, 2020), "test": (2021, 2022), "oot": (2023, 2024)}


# ---------------------------------------------------------------------- V1: independent re-implementation
def validator_frame(panel: pd.DataFrame) -> pd.DataFrame:
    """Validator's own implementation of the documented ratio and label definitions (from the MDD text only)."""
    p = panel.sort_values(["cik", "fiscal_year"]).copy()
    p = p[p.current_assets.notna() & p.current_liabilities.notna()]
    div = lambda a, b: a / b.replace(0, np.nan)  # noqa: E731
    ta = p.total_assets
    p["v_tl_ta"] = div(p.total_liabilities, ta)
    p["v_roa"] = div(p.net_income, ta)
    p["v_ebit_ta"] = div(p.operating_income, ta)
    p["v_cash_ta"] = div(p.cash, ta)
    p["v_wc_ta"] = div(p.current_assets - p.current_liabilities, ta)
    icr = div(p.operating_income, p.interest_expense)
    distressed = (p.equity <= 0) | ((icr < 1) & (p.cfo < 0)).fillna(False)
    p["v_D"] = distressed.astype(int)
    nxt_year = p.groupby("cik").fiscal_year.shift(-1)
    p["v_D_next"] = p.groupby("cik").v_D.shift(-1).where(nxt_year == p.fiscal_year + 1)
    p = p[(p.v_D == 0) & p.v_D_next.notna()]
    p["v_target"] = p.v_D_next.astype(int)
    return p


def v1_implementation(panel, dev) -> dict:
    val = validator_frame(panel)
    m = dev.merge(val[["cik", "fiscal_year", "v_target", "v_tl_ta", "v_roa", "v_ebit_ta", "v_cash_ta", "v_wc_ta"]],
                  on=["cik", "fiscal_year"], how="outer", indicator=True)
    both = m[m._merge == "both"]
    feat = {}
    for f in ("tl_ta", "roa", "ebit_ta", "cash_ta", "wc_ta"):
        a, b = both[f], both[f"v_{f}"]
        same = ((a - b).abs() < 1e-9) | (a.isna() & b.isna())
        feat[f] = float(same.mean())
    return {"rows_developer": int(len(dev)), "rows_validator": int(len(val)),
            "rows_only_developer": int((m._merge == "left_only").sum()), "rows_only_validator": int((m._merge == "right_only").sum()),
            "label_agreement": float((both.target == both.v_target).mean()), "feature_match_rate": feat,
            "pass": bool((m._merge == "both").all() and (both.target == both.v_target).all() and min(feat.values()) > 0.9999)}


# ---------------------------------------------------------------------- helpers
def hosmer_lemeshow(y, p, g=10):
    d = pd.DataFrame({"y": y, "p": p})
    d["b"] = pd.qcut(d.p.rank(method="first"), g, labels=False)
    t = d.groupby("b").agg(n=("y", "size"), o=("y", "sum"), e=("p", "sum"), m=("p", "mean"))
    hl = float((((t.o - t.e) ** 2) / (t.e * (1 - t.m))).sum())
    return {"statistic": hl, "p_value": float(1 - stats.chi2.cdf(hl, g - 2))}


def psi(e, a, bins=10):
    e, a = e[~np.isnan(e)], a[~np.isnan(a)]
    edges = np.unique(np.quantile(e, np.linspace(0, 1, bins + 1)))
    if len(edges) < 3:
        return 0.0
    pe = np.clip(np.histogram(np.clip(e, edges[0], edges[-1]), edges)[0] / len(e), 1e-4, None)
    pa = np.clip(np.histogram(np.clip(a, edges[0], edges[-1]), edges)[0] / len(a), 1e-4, None)
    return float(np.sum((pa - pe) * np.log(pa / pe)))


def boot_diff(y, p1, p2, n=300, seed=1):
    rng = np.random.default_rng(seed)
    d = []
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        if y[i].min() != y[i].max():
            d.append(roc_auc_score(y[i], p1[i]) - roc_auc_score(y[i], p2[i]))
    return {"mean": float(np.mean(d)), "ci95": [float(np.quantile(d, 0.025)), float(np.quantile(d, 0.975))]}


def validate() -> dict:
    from finintel.quant.features import FEATURES, build_model_frame  # developer frame, used only as the object under test
    OUT.mkdir(parents=True, exist_ok=True)
    panel = pd.read_csv(PANEL)
    dev = build_model_frame(panel)
    sp = {k: dev[dev.fiscal_year.between(a, b)].reset_index(drop=True) for k, (a, b) in YEARS.items()}
    y = {k: v.target.to_numpy() for k, v in sp.items()}
    devm = json.loads((V2 / "metrics.json").read_text())
    champ_key = devm["champion_rule"]["champion"]
    champ = joblib.load(V2 / f"{champ_key.replace('|', '_')}.joblib")["model"]
    base = joblib.load(V2 / "logistic_baseline_ttc.joblib")["model"]
    mono = joblib.load(V2 / "xgboost_monotone_ttc.joblib")["model"]
    rf = joblib.load(V2 / "random_forest_benchmark_ttc.joblib")["model"]
    P = lambda m, s: m.predict_proba(sp[s][FEATURES])[:, 1]  # noqa: E731
    R: dict = {"champion": champ_key, "independence_disclosure": __doc__.split("Tests")[0].strip()}

    R["V1_implementation"] = v1_implementation(panel, dev)
    R["V2_replication"] = {s: {"developer": devm["models"][champ_key][s]["roc_auc"], "validator": float(roc_auc_score(y[s], P(champ, s)))}
                           for s in ("test", "oot")}
    R["V2_replication"]["pass"] = all(abs(v["developer"] - v["validator"]) < 1e-9 for k, v in R["V2_replication"].items() if k != "pass")

    def directional(m):
        X = sp["test"][FEATURES]
        b0 = m.predict_proba(X)[:, 1].mean()
        out = {}
        for f, sign in (("tl_ta", 1), ("roa", -1), ("ebit_ta", -1), ("cash_ta", -1), ("cfo_tl", -1), ("log_icr", -1), ("current_ratio", -1)):
            Xs = X.copy(); Xs[f] = Xs[f] + sign * X[f].std()
            d = float(m.predict_proba(Xs)[:, 1].mean() - b0)
            out[f"{f}_{'up' if sign > 0 else 'down'}_1sd"] = {"mean_change": d, "pass": d >= 0}
        return out
    R["V3_conceptual_soundness"] = {"champion": directional(champ), "monotone_variant": directional(mono)}

    oa = {}
    for s in ("test", "oot"):
        p = P(champ, s)
        oa[s] = {"auc": float(roc_auc_score(y[s], p)), "pr_auc": float(average_precision_score(y[s], p)),
                 "pred_to_obs": float(p.mean() / y[s].mean()), "hosmer_lemeshow": hosmer_lemeshow(y[s], p)}
    yearly = []
    for s in ("validation", "test", "oot"):
        p = P(champ, s)
        for yr in sorted(sp[s].fiscal_year.unique()):
            m = sp[s].fiscal_year.to_numpy() == yr
            n, k, exp = int(m.sum()), int(y[s][m].sum()), float(p[m].sum())
            lo, hi = stats.binom.ppf([0.025, 0.975], n, exp / n)
            light = "green" if lo <= k <= hi else ("amber" if stats.binom.ppf(0.0005, n, exp / n) <= k <= stats.binom.ppf(0.9995, n, exp / n) else "red")
            yearly.append({"fiscal_year": int(yr), "n": n, "observed_events": k, "expected_events": round(exp, 1),
                           "binomial_95_range": [int(lo), int(hi)], "traffic_light": light, "auc": float(roc_auc_score(y[s][m], p[m]))})
    oa["yearly_backtest"] = yearly
    R["V4_outcomes"] = oa

    # Validator-built challenger: logistic regression on the four Altman Z'' ratios only (parsimonious benchmark).
    alt = ["wc_ta", "re_ta", "ebit_ta", "eq_tl"]
    vc = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), LogisticRegression(max_iter=2000)).fit(sp["train"][alt].clip(-5, 5), y["train"])
    bench = {}
    for s in ("test", "oot"):
        pc = P(champ, s)
        z = expit(-(6.56 * sp[s].wc_ta.fillna(0) + 3.26 * sp[s].re_ta.fillna(0) + 6.72 * sp[s].ebit_ta.fillna(0) + 1.05 * sp[s].eq_tl.fillna(0))).to_numpy()
        pv = vc.predict_proba(sp[s][alt].clip(-5, 5))[:, 1]
        bench[s] = {"champion_auc": float(roc_auc_score(y[s], pc)), "logistic_baseline_auc": float(roc_auc_score(y[s], P(base, s))),
                    "random_forest_auc": float(roc_auc_score(y[s], P(rf, s))), "altman_zpp_auc": float(roc_auc_score(y[s], z)),
                    "validator_altman_logit_auc": float(roc_auc_score(y[s], pv)),
                    "champion_minus_baseline": boot_diff(y[s], pc, P(base, s)), "champion_minus_rf": boot_diff(y[s], pc, P(rf, s)),
                    "champion_minus_validator_challenger": boot_diff(y[s], pc, pv)}
    R["V5_benchmarking"] = bench

    X = sp["test"][FEATURES]
    Xs = X.copy()
    for f, d in (("roa", -0.02), ("ebit_ta", -0.02), ("cfo_tl", -0.02), ("tl_ta", 0.05)):
        Xs[f] = Xs[f] + d
    Xs["eq_tl"] = (1 - Xs.tl_ta) / Xs.tl_ta
    b, s_ = champ.predict_proba(X)[:, 1], champ.predict_proba(Xs)[:, 1]
    R["V6_stress"] = {"mean_base": float(b.mean()), "mean_stressed": float(s_.mean()), "share_of_firms_score_up": float((s_ > b).mean()),
                      "pass": bool(s_.mean() > b.mean())}

    from finintel.quant.predict import scoring_frame
    sf = scoring_frame()
    cur = sf[(sf.fiscal_year == sf.fiscal_year.max()) & (sf.D == 0)]
    tr_s = P(champ, "train")
    R["V7_stability"] = {"score_psi_train_to_test": psi(tr_s, P(champ, "test")), "score_psi_train_to_oot": psi(tr_s, P(champ, "oot")),
                         "score_psi_train_to_fy2025": psi(tr_s, champ.predict_proba(cur[FEATURES])[:, 1]),
                         "feature_psi_train_to_oot": {f: psi(sp["train"][f].to_numpy(float), sp["oot"][f].to_numpy(float)) for f in FEATURES if not f.startswith("miss_")}}

    # V8 data quality and censoring: are firms that stop filing concentrated in high predicted risk?
    p_all = panel[panel.current_assets.notna() & panel.current_liabilities.notna()].sort_values(["cik", "fiscal_year"])
    nxt = p_all.groupby("cik").fiscal_year.shift(-1)
    censored = p_all.assign(censored=~(nxt == p_all.fiscal_year + 1))
    from finintel.quant.features import compute_ratios, distress_state
    cz = compute_ratios(censored)
    cz["D"] = distress_state(cz)
    cz = cz[(cz.fiscal_year.between(2021, 2023)) & (cz.D == 0)].copy()
    g = cz.groupby("cik")
    cons = g.fiscal_year.shift(1) == cz.fiscal_year - 1
    cz["rev_growth"] = (cz.revenue / g.revenue.shift(1) - 1).where(cons).clip(-1, 5)
    cz["d_tl_ta"] = (cz.tl_ta - g.tl_ta.shift(1)).where(cons)
    cz["d_roa"] = (cz.roa - g.roa.shift(1)).where(cons)
    cz["score"] = champ.predict_proba(cz[FEATURES])[:, 1]
    cz["decile"] = pd.qcut(cz.score.rank(method="first"), 10, labels=False) + 1
    cens = cz.groupby("decile").censored.mean()
    R["V8_data_quality"] = {"duplicate_firm_years": int(panel.duplicated(["cik", "fiscal_year"]).sum()),
                            "censoring_rate_by_score_decile_2021_2023": {int(k): round(float(v), 4) for k, v in cens.items()},
                            "censoring_top_vs_bottom_decile": float(cens.iloc[-1] / max(cens.iloc[0], 1e-9)),
                            "missing_rate_train_vs_oot": {f: [float(sp["train"][f].isna().mean()), float(sp["oot"][f].isna().mean())]
                                                          for f in ("log_icr", "ltd_ta", "sales_ta", "cfo_tl")}}

    seen = set(sp["train"].cik)
    te = sp["test"]
    mseen, mnew = te.cik.isin(seen).to_numpy(), ~te.cik.isin(seen).to_numpy()
    pt = P(champ, "test")
    R["V9_population"] = {"auc_seen_firms": float(roc_auc_score(y["test"][mseen], pt[mseen])), "auc_new_firms": float(roc_auc_score(y["test"][mnew], pt[mnew])),
                          "share_new_firms_test": float(mnew.mean()),
                          "application_controls": ["score_issuer() returns 'already_in_distress_state' instead of a score for out-of-population issuers",
                                                   "every score carries a 'not a probability of default' caveat"]}
    R["findings"] = derive_findings(R)
    R["conclusion"] = conclusion(R)
    (OUT / "validation_results.json").write_text(json.dumps(R, indent=2, default=float))
    return R


def derive_findings(R: dict) -> list[dict]:
    """Findings follow written severity rules so that the validator cannot quietly soften them."""
    F = []
    oot = R["V4_outcomes"]["oot"]["pred_to_obs"]
    if not 0.75 <= oot <= 1.33:
        F.append({"id": "V2-F1", "severity": "High" if oot > 1.5 or oot < 0.67 else "Medium", "area": "Outcomes analysis / calibration",
                  "title": "Calibration level outside tolerance out of time",
                  "detail": f"OOT predicted/observed = {oot:.2f} (tolerance 0.75-1.33). TTC calibration reduced but did not remove the v1 drift."})
    reds = [y["fiscal_year"] for y in R["V4_outcomes"]["yearly_backtest"] if y["traffic_light"] == "red"]
    if reds:
        F.append({"id": "V2-F2", "severity": "Medium", "area": "Back-testing", "title": "Red back-test years",
                  "detail": f"Observed events outside the 99.9% binomial range in fiscal years {reds}."})
    bad = [k for k, v in R["V3_conceptual_soundness"]["champion"].items() if not v["pass"]]
    if bad:
        mono_ok = all(v["pass"] for v in R["V3_conceptual_soundness"]["monotone_variant"].values())
        F.append({"id": "V2-F3", "severity": "Medium", "area": "Conceptual soundness", "title": "Counter-intuitive directional responses in champion",
                  "detail": f"{bad} move scores against credit theory. Monotone-constrained variant {'passes all checks' if mono_ok else 'still fails some checks'}."})
    pop = R["V9_population"]
    if pop["auc_seen_firms"] - pop["auc_new_firms"] > 0.05:
        F.append({"id": "V2-F4", "severity": "Medium", "area": "Use / population", "title": "Weaker discrimination for firms not seen in training",
                  "detail": f"Test AUC {pop['auc_new_firms']:.3f} for new firms vs {pop['auc_seen_firms']:.3f} for firms seen in training ({100 * pop['share_new_firms_test']:.0f}% of test firm-years are new)."})
    c = R["V8_data_quality"]["censoring_top_vs_bottom_decile"]
    if c > 1.5:
        F.append({"id": "V2-F5", "severity": "Medium", "area": "Data / label", "title": "Censoring concentrated in high-risk firms",
                  "detail": f"Firms in the top score decile stop filing {c:.1f}x as often as the bottom decile; excluding them likely understates realised distress for the riskiest names."})
    if not R["V1_implementation"]["pass"]:
        F.append({"id": "V2-F6", "severity": "High", "area": "Implementation", "title": "Independent re-implementation differs", "detail": json.dumps(R["V1_implementation"])})
    F.append({"id": "V2-F7", "severity": "Medium", "area": "Governance", "title": "Validation independence is simulated",
              "detail": "Developer and validator code were produced by the same author. Organisationally independent validation is required before any real use."})
    F.append({"id": "V2-F8", "severity": "Low", "area": "Development process", "title": "Class-weighting choice not optimised",
              "detail": "Unweighted XGBoost scored higher on validation years (PR-AUC 0.258 vs 0.249) - below the 0.01 materiality margin, but should be revisited in the next version via cross-validation."})
    return F


def conclusion(R: dict) -> dict:
    high = [f for f in R["findings"] if f["severity"] == "High"]
    return {"recommendation": "Approve with restrictions" if R["V2_replication"]["pass"] else "Do not approve",
            "restrictions": ["Research triage and ranking only; scores are not probabilities of default and must not be used for sizing, "
                             "pricing, capital, provisioning or automated decisions",
                             "Non-financial corporates with a classified balance sheet only; issuers already in the distress-proxy state are routed to analyst review",
                             "Display scores as percentiles with the 'not a PD' caveat; no absolute-probability thresholds in policy",
                             "Quarterly monitoring of score PSI and annual back-test; recalibration review before 2027-06-30"],
            "open_high_findings": [f["id"] for f in high],
            "independence_note": "Simulated validation; must be repeated by an organisationally independent function before real use."}


if __name__ == "__main__":
    r = validate()
    print("V1", r["V1_implementation"]["pass"], r["V1_implementation"]["label_agreement"], r["V1_implementation"]["feature_match_rate"])
    print("V2", r["V2_replication"]["pass"], "| V4 oot", {k: round(v, 3) for k, v in r["V4_outcomes"]["oot"].items() if isinstance(v, float)})
    print("lights", [(y["fiscal_year"], y["traffic_light"]) for y in r["V4_outcomes"]["yearly_backtest"]])
    print("V3", {k: v["pass"] for k, v in r["V3_conceptual_soundness"]["champion"].items()}, "| mono", {k: v["pass"] for k, v in r["V3_conceptual_soundness"]["monotone_variant"].items()})
    print("V5 oot", {k: (round(v, 3) if isinstance(v, float) else v["ci95"]) for k, v in r["V5_benchmarking"]["oot"].items()})
    print("V7", {k: round(v, 3) for k, v in r["V7_stability"].items() if isinstance(v, float)}, "| V8 cens", r["V8_data_quality"]["censoring_rate_by_score_decile_2021_2023"])
    print("V9", r["V9_population"]["auc_seen_firms"], r["V9_population"]["auc_new_firms"])
    for f in r["findings"]:
        print(f["id"], f["severity"], f["title"])
    print(r["conclusion"]["recommendation"])
