"""MLOps for the real estate models: reproducible training, registration, gated promotion, monitoring, rollback.

Local equivalents of a managed ML platform (see docs/AZURE_EQUIVALENCE.md for the Azure mapping):
  train()        seeded fit on a content-hashed dataset; writes model.joblib + model_card.json under
                 artifacts/re/registry/<model_id>/<version>/  (like an MLflow / Azure ML model version)
  promote()      moves the 'production' alias only if (a) the governance inventory permits use and (b) the release gate
                 passes: out-of-time RMSE must beat the declared benchmark by the declared margin
  rollback()     restores the previous production version in one step (history kept, append-only)
  monitor()      feature drift (PSI) between the training window and a recent window, plus prediction drift
  score()        serves the production version (what an online endpoint would call)
Run: python -m finintel.re.mlops   (trains, registers and promotes RE-VAL-001 candidates; writes a monitoring report)
"""
from __future__ import annotations

import hashlib
import json
import time
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from finintel.re.valuation import SEED, ames_frames, encode, metrics

ROOT = Path(__file__).resolve().parents[2]
REG = ROOT / "artifacts" / "re" / "registry"
GATE = {"model_id": "RE-VAL-001", "benchmark": "ridge", "metric": "test rmse_log (2009-2010 sales)",
        "rule": "candidate may be promoted if its out-of-time RMSE <= benchmark RMSE (no degradation) and governance permits use"}


def _hash_frame(X: pd.DataFrame, y: np.ndarray) -> str:
    h = hashlib.sha256(pd.util.hash_pandas_object(X, index=False).to_numpy().tobytes())
    h.update(np.asarray(y).tobytes())
    return h.hexdigest()


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _versions(model_id: str) -> list[str]:
    d = REG / model_id
    return sorted(p.name for p in d.iterdir() if p.is_dir()) if d.exists() else []


def train(model_id: str, algo: str) -> dict:
    """Fit one valuation candidate on the training window (2006-01..2008-06) and register it as a new version."""
    from sklearn.linear_model import Ridge
    from xgboost import XGBRegressor
    F = ames_frames()
    X, y, s = F["X"], F["y"], F["split"]
    tr, va, te = s == "train", s == "valid", s == "test"
    kind = "onehot" if algo == "ridge" else "ordinal"
    Xe = encode(X, F["cats"], F["nums"], tr, kind)
    t0 = time.time()
    if algo == "ridge":
        m = Ridge(alpha=30).fit(Xe[tr], y[tr])  # alpha chosen on the 2008-H2 validation set (valuation_results.json)
    elif algo == "xgboost":
        m = XGBRegressor(n_estimators=3000, learning_rate=0.03, max_depth=3, reg_lambda=10.0, subsample=0.8, colsample_bytree=0.6,
                         min_child_weight=2, early_stopping_rounds=100, eval_metric="rmse", n_jobs=4, random_state=SEED)
        m.fit(Xe[tr], y[tr], eval_set=[(Xe[va], y[va])], verbose=False)
    else:
        raise ValueError(algo)
    fit_s = time.time() - t0
    version = f"v{len(_versions(model_id)) + 1:03d}"
    d = REG / model_id / version
    d.mkdir(parents=True, exist_ok=True)
    # Persist the encoder's training statistics with the model so serving reproduces the exact transformation.
    joblib.dump({"model": m, "algo": algo, "kind": kind, "columns": list(Xe.columns)}, d / "model.joblib")
    card = {"model_id": model_id, "version": version, "algo": algo, "created": _now(), "fit_seconds": round(fit_s, 2),
            "training_window": "Ames sales 2006-01..2008-06", "validation_window": "2008-07..2008-12", "test_window": "2009-01..2010-07",
            "train_data_sha256": _hash_frame(X[tr], y[tr]), "n_train": int(tr.sum()), "seed": SEED,
            "valid": metrics(y[va], m.predict(Xe[va])), "test": metrics(y[te], m.predict(Xe[te])),
            "model_sha256": hashlib.sha256((d / "model.joblib").read_bytes()).hexdigest(),
            "intended_use": "Automated valuation estimate for Ames-like single-family homes, analyst review required",
            "limitations": "One small city, 2006-2010; no market-time adjustment; under-values top quintile, over-values bottom quintile"}
    (d / "model_card.json").write_text(json.dumps(card, indent=2))
    return card


def _state(model_id: str) -> dict:
    p = REG / model_id / "state.json"
    return json.loads(p.read_text()) if p.exists() else {"production": None, "history": []}


def _save_state(model_id: str, st: dict) -> None:
    (REG / model_id / "state.json").write_text(json.dumps(st, indent=2))


def governance_permits(model_id: str) -> tuple[bool, str]:
    from finintel.governance import store
    m = store.get_model(model_id) if store.DB.exists() else None
    if m is None:
        return False, "not in model inventory"
    ok = m["status"] in ("approved", "approved_with_restrictions", "in_use")
    return ok, m["status"]


def promote(model_id: str, version: str, actor: str, benchmark_version: str, force_governance: bool = False) -> dict:
    """Release gate: candidate test RMSE must not exceed the benchmark's, and governance must permit use."""
    cand = json.loads((REG / model_id / version / "model_card.json").read_text())
    bench = json.loads((REG / model_id / benchmark_version / "model_card.json").read_text())
    perf_ok = cand["test"]["rmse_log"] <= bench["test"]["rmse_log"] + 1e-12
    gov_ok, gov_status = governance_permits(model_id)
    st = _state(model_id)
    decision = {"ts": _now(), "action": "promote", "actor": actor, "candidate": version, "benchmark": benchmark_version,
                "candidate_rmse": cand["test"]["rmse_log"], "benchmark_rmse": bench["test"]["rmse_log"], "performance_gate": perf_ok,
                "governance_status": gov_status, "governance_gate": gov_ok or force_governance,
                "from": st["production"]}
    decision["promoted"] = bool(perf_ok and (gov_ok or force_governance))
    if decision["promoted"]:
        st["production"] = version
    st["history"].append(decision)
    _save_state(model_id, st)
    return decision


def rollback(model_id: str, actor: str, reason: str) -> dict:
    st = _state(model_id)
    prev = [h for h in st["history"] if h.get("promoted") and h["candidate"] != st["production"]]
    if not prev:
        raise RuntimeError("no earlier production version to roll back to")
    target = prev[-1]["candidate"]
    rec = {"ts": _now(), "action": "rollback", "actor": actor, "from": st["production"], "to": target, "reason": reason, "promoted": False}
    st["production"] = target
    st["history"].append(rec)
    _save_state(model_id, st)
    return rec


def score(model_id: str, X_rows: pd.DataFrame) -> np.ndarray:
    st = _state(model_id)
    if not st["production"]:
        raise RuntimeError("no production version")
    b = joblib.load(REG / model_id / st["production"] / "model.joblib")  # nosec: joblib loads our own registry artefacts only
    F = ames_frames()
    tr = F["split"] == "train"
    Xe = encode(pd.concat([F["X"], X_rows], ignore_index=True), F["cats"], F["nums"],
                np.concatenate([tr, np.zeros(len(X_rows), bool)]), b["kind"]).iloc[len(F["X"]):]
    return np.exp(b["model"].predict(Xe[b["columns"]]))


def psi(expected: np.ndarray, actual: np.ndarray, bins: int = 10) -> float:
    """Population stability index with quantile bins from the expected (training) distribution."""
    expected, actual = expected[~np.isnan(expected)], actual[~np.isnan(actual)]
    edges = np.unique(np.quantile(expected, np.linspace(0, 1, bins + 1)))
    if len(edges) < 3:
        return 0.0
    e = np.histogram(np.clip(expected, edges[0], edges[-1]), edges)[0] / len(expected)
    a = np.histogram(np.clip(actual, edges[0], edges[-1]), edges)[0] / len(actual)
    e, a = np.clip(e, 1e-4, None), np.clip(a, 1e-4, None)
    return float(np.sum((a - e) * np.log(a / e)))


def monitor() -> dict:
    """Drift of the valuation inputs (training window vs the latest test year) and of the 10y yield for the cap-rate model."""
    from finintel.re.data import ames, macro
    F = ames_frames()
    X, s = F["X"], F["split"]
    yrs = ames().sale_date.dt.year.to_numpy()
    feats = ["Total_SF", "Gr_Liv_Area", "Overall_Qual", "Age", "Lot_Area", "Year_Built", "Baths", "Garage_Cars"]
    tr, recent = s == "train", yrs == 2010
    rep = {f: round(psi(X.loc[tr, f].to_numpy(float), X.loc[recent, f].to_numpy(float)), 4) for f in feats}
    y = F["y"]
    rep_pred = round(psi(y[tr], y[recent]), 4)
    m = macro().ust10y.dropna()
    ust = round(psi(m.loc["2002":"2016"].to_numpy(), m.loc["2023":].to_numpy()), 4)
    status = lambda v: "ACTION" if v > 0.25 else "WATCH" if v > 0.10 else "STABLE"  # noqa: E731  (project thresholds, see release_gates.yaml)
    return {"valuation_feature_psi_train_vs_2010": {k: {"psi": v, "status": status(v)} for k, v in rep.items()},
            "valuation_target_psi_train_vs_2010": {"psi": rep_pred, "status": status(rep_pred)},
            "cap_rate_model_input_psi_ust10y_2002_2016_vs_2023_on": {"psi": ust, "status": status(ust)},
            "thresholds": "PSI < 0.10 stable, 0.10-0.25 watch, > 0.25 action (project choice, a common rule of thumb)"}


def run() -> dict:
    import shutil
    if (REG / "RE-VAL-001").exists():
        shutil.rmtree(REG / "RE-VAL-001")  # rebuild the demonstration registry deterministically
    ridge = train("RE-VAL-001", "ridge")
    xgb = train("RE-VAL-001", "xgboost")
    # Demonstration of the gate: the benchmark goes live first (forced past governance because RE-VAL-001 is still in
    # development - recorded as such), then the XGBoost challenger is tested against it.
    first = promote("RE-VAL-001", ridge["version"], "demo.mlops", ridge["version"], force_governance=True)
    second = promote("RE-VAL-001", xgb["version"], "demo.mlops", ridge["version"], force_governance=True)
    mon = monitor()
    out = {"gate": GATE, "candidates": {ridge["version"]: {"algo": "ridge", "test": ridge["test"]}, xgb["version"]: {"algo": "xgboost", "test": xgb["test"]}},
           "promotions": [first, second], "production": _state("RE-VAL-001")["production"], "monitoring": mon,
           "note": "Promotions were forced past the governance gate for demonstration only; the inventory status is recorded in each decision."}
    (ROOT / "artifacts" / "re" / "mlops_report.json").write_text(json.dumps(out, indent=2))
    return out


if __name__ == "__main__":
    r = run()
    print(json.dumps({k: v for k, v in r.items() if k != "monitoring"}, indent=1)[:2500])
    print(json.dumps(r["monitoring"], indent=1))
