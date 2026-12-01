"""Score issuers with the governed distress model and explain each score (Module B -> A/F link).

The score is a *relative distress-proxy risk score* (see features.py). Issuers already in the
distress state at t are OUTSIDE the model population: they are not scored, they are flagged.
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from finintel.quant.features import FEATURE_DESCRIPTIONS, FEATURES, compute_ratios, distress_state

ROOT = Path(__file__).resolve().parents[2]
PANEL = ROOT / "data" / "processed" / "fundamentals_panel.csv"
MODEL_DIR = ROOT / "artifacts" / "quant"
CHAMPION_FILE = MODEL_DIR / "CHAMPION"  # written by the registry / release process


def champion_name() -> str:
    return CHAMPION_FILE.read_text().strip() if CHAMPION_FILE.exists() else "random_forest_benchmark"


@lru_cache(maxsize=4)
def load_model(name: str | None = None) -> dict:
    return joblib.load(MODEL_DIR / f"{name or champion_name()}.joblib")


@lru_cache(maxsize=1)
def scoring_frame() -> pd.DataFrame:
    """All firm-years with features (no label needed)."""
    p = pd.read_csv(PANEL).sort_values(["cik", "fiscal_year"])
    p = p[p.current_assets.notna() & p.current_liabilities.notna()]
    df = compute_ratios(p)
    df["D"] = distress_state(df)
    g = df.groupby("cik")
    consecutive = g["fiscal_year"].shift(1) == df["fiscal_year"] - 1
    df["rev_growth"] = (df["revenue"] / g["revenue"].shift(1) - 1).where(consecutive).clip(-1, 5)
    df["d_tl_ta"] = (df["tl_ta"] - g["tl_ta"].shift(1)).where(consecutive)
    df["d_roa"] = (df["roa"] - g["roa"].shift(1)).where(consecutive)
    return df.reset_index(drop=True)


def _population_scores(year: int, bundle: dict) -> np.ndarray:
    df = scoring_frame()
    pop = df[(df.fiscal_year == year) & (df.D == 0)]
    return bundle["model"].predict_proba(bundle["winsorizer"].transform(pop[FEATURES]))[:, 1]


def score_issuer(cik: int, year: int | None = None, model_name: str | None = None) -> dict:
    bundle = load_model(model_name)
    df = scoring_frame()
    rows = df[df.cik == cik]
    if rows.empty:
        return {"cik": cik, "status": "no_data"}
    row = rows[rows.fiscal_year == (year or rows.fiscal_year.max())].iloc[-1]
    base = {"cik": int(cik), "name": row["name"], "fiscal_year": int(row.fiscal_year),
            "model": model_name or champion_name(),
            "label_caveat": "Relative distress-proxy score for research triage; NOT a probability of default."}
    if row["D"] == 1:
        return {**base, "status": "already_in_distress_state",
                "message": "Negative book equity or (EBIT/interest < 1 and negative operating cash flow) at the latest "
                           "fiscal year. Outside the model's intended population — route to analyst review."}
    X = bundle["winsorizer"].transform(row[FEATURES].to_frame().T.astype(float))
    s = float(bundle["model"].predict_proba(X)[:, 1][0])
    pop = _population_scores(int(row.fiscal_year), bundle)
    drivers = explain_row(X, bundle)
    return {**base, "status": "scored", "score": s, "percentile": float((pop < s).mean() * 100),
            "elevated": bool(s >= bundle["threshold"]), "threshold": bundle["threshold"],
            "drivers": drivers, "features": {f: (None if pd.isna(X.iloc[0][f]) else float(X.iloc[0][f])) for f in FEATURES}}


def explain_row(X: pd.DataFrame, bundle: dict) -> list[dict]:
    """Local explanation via SHAP on the XGBoost challenger (tree SHAP, exact for trees).

    The champion may be the RF; SHAP for the XGB challenger is used as the explanation model
    because it is fast/exact. This mismatch is a disclosed limitation in the MDD.
    """
    try:
        import shap
        champ = bundle["model"]
        if hasattr(champ, "model") and type(champ.model).__name__ == "XGBClassifier":
            booster = champ.model  # v2 champion: explain the champion itself (closes v1 surrogate finding)
        else:  # v1 random-forest champion: XGBoost challenger used as explanation surrogate
            booster = load_model("xgboost_challenger")["model"].estimator.estimator
        sv = shap.TreeExplainer(booster).shap_values(X)[0]
    except Exception:  # pragma: no cover - explanation is best-effort
        return []
    order = np.argsort(-np.abs(sv))[:5]
    return [{"feature": FEATURES[i], "description": FEATURE_DESCRIPTIONS[FEATURES[i]],
             "value": None if pd.isna(X.iloc[0, i]) else float(X.iloc[0, i]),
             "shap": float(sv[i]), "effect": "raises risk" if sv[i] > 0 else "lowers risk"} for i in order]
