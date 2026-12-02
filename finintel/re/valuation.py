"""Residential valuation (Ames) and commercial cap-rate prediction (synthetic) experiments.

Residential (REAL data): predict log(sale price) of Ames homes from their attributes.
  chronological split: train 2006-01..2008-06 | validation 2008-07..2008-12 (tuning, early stopping) | test 2009-01..2010-07
  models: linear (OLS, ridge), decision tree, random forest, sklearn gradient boosting, XGBoost, LightGBM, CatBoost
  metrics: RMSE of log price (~ relative error), MAE ($), MAPE, PPE10 (share within +-10%, the AVM industry metric),
           median ratio (pred/actual, valuation bias)
Commercial (SYNTHETIC data, finintel/re/data.cap_rate_rule): predict cap rates; train <= 2016, validation 2017-2019,
  test 2020-2026 (includes the 2022 rate shock). The noise floor is known (35bp), so model error can be compared with it.
Run: python -m finintel.re.valuation   -> artifacts/re/valuation_results.json, artifacts/re/figures/*.png
"""
from __future__ import annotations

import json
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from finintel.re.data import ames, synthetic_cre_transactions

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "artifacts" / "re"
SEED = 2026
QUAL = {"Ex": 5, "Gd": 4, "TA": 3, "Fa": 2, "Po": 1}
QUAL_COLS = ["Exter_Qual", "Exter_Cond", "Bsmt_Qual", "Bsmt_Cond", "Heating_QC", "Kitchen_Qual", "Fireplace_Qu",
             "Garage_Qual", "Garage_Cond", "Pool_QC"]
DROP = ["Order", "PID", "SalePrice", "sale_date", "Sale_Condition", "Yr_Sold", "Mo_Sold", "Sale_Type"]
# Sale year/month and sale type are excluded: the model values a home from its characteristics, and the test period's
# sale years lie outside the training range (a tree would map them to the last training year).


# ----------------------------------------------------------------------------- data preparation
def ames_frames() -> dict:
    d = ames().copy()
    for c in QUAL_COLS:
        d[c] = d[c].map(QUAL).fillna(0)  # NA = no such feature (e.g. no basement) -> 0, an ordinal below "Poor"
    d["Total_SF"] = d.Total_Bsmt_SF.fillna(0) + d["1st_Flr_SF"] + d["2nd_Flr_SF"]
    d["Age"] = d.Yr_Sold - d.Year_Built
    d["Remod_Age"] = d.Yr_Sold - d.Year_Remod_Add
    d["Baths"] = d.Full_Bath + 0.5 * d.Half_Bath + d.Bsmt_Full_Bath.fillna(0) + 0.5 * d.Bsmt_Half_Bath.fillna(0)
    y = np.log(d.SalePrice.to_numpy())
    X = d.drop(columns=DROP)
    cats = [c for c in X.columns if X[c].dtype == object or str(X[c].dtype).startswith("str")]
    nums = [c for c in X.columns if c not in cats]
    t = d.sale_date
    split = np.where(t < "2008-07-01", "train", np.where(t < "2009-01-01", "valid", "test"))
    return {"X": X, "y": y, "cats": cats, "nums": nums, "split": split, "price": d.SalePrice.to_numpy(),
            "neighborhood": d.Neighborhood.to_numpy()}


def encode(X: pd.DataFrame, cats: list[str], nums: list[str], train_mask: np.ndarray, kind: str):
    """kind = onehot (linear models) | ordinal (trees, XGBoost) | native (LightGBM/CatBoost categoricals).
    All statistics (medians, category lists, scaling) come from the TRAINING rows only (no leakage)."""
    Xn = X[nums].copy()
    med = Xn[train_mask].median()
    Xn = Xn.fillna(med)
    Xc = X[cats].fillna("None").astype(str)
    if kind == "onehot":
        mu, sd = Xn[train_mask].mean(), Xn[train_mask].std().replace(0, 1)
        Xn = (Xn - mu) / sd
        levels = {c: sorted(Xc.loc[train_mask, c].unique()) for c in cats}
        dummies = pd.concat([pd.DataFrame({f"{c}={lv}": (Xc[c] == lv).astype(float) for lv in levels[c][1:]}) for c in cats], axis=1)
        return pd.concat([Xn.reset_index(drop=True), dummies.reset_index(drop=True)], axis=1)
    if kind == "ordinal":
        out = Xn.copy()
        for c in cats:
            lv = {v: i for i, v in enumerate(sorted(Xc.loc[train_mask, c].unique()))}
            out[c] = Xc[c].map(lv).fillna(-1)  # unseen category in validation/test -> -1
        return out
    out = pd.concat([Xn, Xc.astype("category")], axis=1)
    return out


def metrics(y_log: np.ndarray, p_log: np.ndarray) -> dict:
    y, p = np.exp(y_log), np.exp(p_log)
    ape = np.abs(p - y) / y
    return {"rmse_log": float(np.sqrt(np.mean((p_log - y_log) ** 2))), "mae_usd": float(np.mean(np.abs(p - y))),
            "mape": float(ape.mean()), "ppe10": float((ape <= 0.10).mean()), "ppe20": float((ape <= 0.20).mean()),
            "median_ratio": float(np.median(p / y)), "r2_log": float(1 - np.sum((y_log - p_log) ** 2) / np.sum((y_log - y_log.mean()) ** 2))}


# ----------------------------------------------------------------------------- residential experiment
def residential() -> dict:
    from catboost import CatBoostRegressor
    from lightgbm import LGBMRegressor, early_stopping, log_evaluation
    from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
    from sklearn.linear_model import LinearRegression, Ridge
    from sklearn.model_selection import KFold, cross_val_score
    from sklearn.tree import DecisionTreeRegressor
    from xgboost import XGBRegressor

    F = ames_frames()
    X, y, s = F["X"], F["y"], F["split"]
    tr, va, te = s == "train", s == "valid", s == "test"
    oh, od, nat = (encode(X, F["cats"], F["nums"], tr, k) for k in ("onehot", "ordinal", "native"))
    res, tuning, curves = {}, {}, {}

    def record(name, model, Xm, p_va, p_te, fit_s, extra=None):
        res[name] = {"valid": metrics(y[va], p_va), "test": metrics(y[te], p_te), "fit_seconds": round(fit_s, 2), **(extra or {})}

    # 1. Linear baselines (on standardised numerics + one-hot categoricals). Ridge alpha tuned on validation.
    t0 = time.time(); m = LinearRegression().fit(oh[tr], y[tr])
    record("linear_ols", m, oh, m.predict(oh[va]), m.predict(oh[te]), time.time() - t0)
    grid = {a: metrics(y[va], Ridge(alpha=a).fit(oh[tr], y[tr]).predict(oh[va]))["rmse_log"] for a in (0.1, 1, 3, 10, 30, 100, 300)}
    a = min(grid, key=grid.get); tuning["ridge_alpha"] = {"grid_valid_rmse": grid, "chosen": a}
    t0 = time.time(); m = Ridge(alpha=a).fit(oh[tr], y[tr])
    record("ridge", m, oh, m.predict(oh[va]), m.predict(oh[te]), time.time() - t0, {"alpha": a})
    # 2. Single decision tree: depth tuned on validation (shows the variance problem trees have alone).
    grid = {d: metrics(y[va], DecisionTreeRegressor(max_depth=d, min_samples_leaf=5, random_state=SEED).fit(od[tr], y[tr]).predict(od[va]))["rmse_log"]
            for d in (3, 4, 6, 8, 10, 14, None)}
    d = min(grid, key=lambda k: grid[k]); tuning["tree_depth"] = {"grid_valid_rmse": {str(k): v for k, v in grid.items()}, "chosen": d}
    t0 = time.time(); m = DecisionTreeRegressor(max_depth=d, min_samples_leaf=5, random_state=SEED).fit(od[tr], y[tr])
    record("decision_tree", m, od, m.predict(od[va]), m.predict(od[te]), time.time() - t0, {"max_depth": d})
    # 3. Random forest (bagging + feature subsampling reduces variance; trees grown deep).
    grid = {mf: metrics(y[va], RandomForestRegressor(n_estimators=300, max_features=mf, min_samples_leaf=1, n_jobs=4, random_state=SEED)
                        .fit(od[tr], y[tr]).predict(od[va]))["rmse_log"] for mf in (0.2, 0.33, 0.5, 1.0)}
    mf = min(grid, key=grid.get); tuning["rf_max_features"] = {"grid_valid_rmse": grid, "chosen": mf}
    t0 = time.time(); m = RandomForestRegressor(n_estimators=500, max_features=mf, n_jobs=4, random_state=SEED).fit(od[tr], y[tr])
    record("random_forest", m, od, m.predict(od[va]), m.predict(od[te]), time.time() - t0, {"max_features": mf})
    # 4. sklearn gradient boosting: choose the number of trees from the staged validation curve (manual early stopping).
    t0 = time.time()
    m = GradientBoostingRegressor(n_estimators=2000, learning_rate=0.05, max_depth=3, subsample=0.8, random_state=SEED).fit(od[tr], y[tr])
    val_curve = [metrics(y[va], p)["rmse_log"] for p in m.staged_predict(od[va])]
    best = int(np.argmin(val_curve)) + 1
    p_va = list(m.staged_predict(od[va]))[best - 1]; p_te = list(m.staged_predict(od[te]))[best - 1]
    curves["sklearn_gbm_valid_rmse"] = val_curve[::20]
    curves["sklearn_gbm_train_rmse"] = [float(np.sqrt(np.mean((p - y[tr]) ** 2))) for p in m.staged_predict(od[tr])][::20]
    record("sklearn_gbm", m, od, p_va, p_te, time.time() - t0, {"best_n_trees": best, "learning_rate": 0.05, "max_depth": 3})
    # 5. XGBoost: small grid over depth / learning rate / L2, each with early stopping on validation.
    grid = {}
    for depth in (2, 3, 4, 6):
        for lr in (0.03, 0.1):
            for lam in (1.0, 10.0):
                mm = XGBRegressor(n_estimators=3000, learning_rate=lr, max_depth=depth, reg_lambda=lam, subsample=0.8, colsample_bytree=0.6,
                                  min_child_weight=2, early_stopping_rounds=100, eval_metric="rmse", n_jobs=4, random_state=SEED)
                mm.fit(od[tr], y[tr], eval_set=[(od[va], y[va])], verbose=False)
                grid[(depth, lr, lam)] = (mm.best_score, mm.best_iteration + 1)
    (depth, lr, lam), (score, it) = min(grid.items(), key=lambda kv: kv[1][0])
    tuning["xgboost"] = {"grid_valid_rmse": {f"depth={k[0]},lr={k[1]},lambda={k[2]}": round(v[0], 5) for k, v in grid.items()},
                         "chosen": {"max_depth": depth, "learning_rate": lr, "reg_lambda": lam, "best_n_trees": it}}
    t0 = time.time()
    m = XGBRegressor(n_estimators=3000, learning_rate=lr, max_depth=depth, reg_lambda=lam, subsample=0.8, colsample_bytree=0.6,
                     min_child_weight=2, early_stopping_rounds=100, eval_metric="rmse", n_jobs=4, random_state=SEED)
    m.fit(od[tr], y[tr], eval_set=[(od[tr], y[tr]), (od[va], y[va])], verbose=False)
    ev = m.evals_result()
    curves["xgboost_train_rmse"] = ev["validation_0"]["rmse"][::10]
    curves["xgboost_valid_rmse"] = ev["validation_1"]["rmse"][::10]
    record("xgboost", m, od, m.predict(od[va]), m.predict(od[te]), time.time() - t0, tuning["xgboost"]["chosen"])
    xgb_model = m
    # Learning-rate experiment: same depth, three learning rates, trees needed and best validation error.
    lr_exp = {}
    for l in (0.01, 0.05, 0.3):
        mm = XGBRegressor(n_estimators=5000, learning_rate=l, max_depth=depth, reg_lambda=lam, subsample=0.8, colsample_bytree=0.6,
                          min_child_weight=2, early_stopping_rounds=200, eval_metric="rmse", n_jobs=4, random_state=SEED)
        mm.fit(od[tr], y[tr], eval_set=[(od[va], y[va])], verbose=False)
        lr_exp[str(l)] = {"best_n_trees": mm.best_iteration + 1, "valid_rmse": mm.best_score,
                          "test_rmse": metrics(y[te], mm.predict(od[te]))["rmse_log"]}
    tuning["learning_rate_experiment"] = lr_exp
    # 6. LightGBM with native categorical handling, early stopping.
    grid = {}
    for leaves in (7, 15, 31):
        for lr in (0.03, 0.1):
            mm = LGBMRegressor(n_estimators=3000, learning_rate=lr, num_leaves=leaves, min_child_samples=10, subsample=0.8, subsample_freq=1,
                               colsample_bytree=0.6, reg_lambda=1.0, random_state=SEED, verbose=-1, n_jobs=4)
            mm.fit(nat[tr], y[tr], eval_set=[(nat[va], y[va])], callbacks=[early_stopping(100, verbose=False), log_evaluation(0)])
            grid[(leaves, lr)] = (mm.best_score_["valid_0"]["l2"] ** 0.5, mm.best_iteration_)
    (leaves, lr), (score, it) = min(grid.items(), key=lambda kv: kv[1][0])
    tuning["lightgbm"] = {"grid_valid_rmse": {f"leaves={k[0]},lr={k[1]}": round(v[0], 5) for k, v in grid.items()},
                          "chosen": {"num_leaves": leaves, "learning_rate": lr, "best_n_trees": it}}
    t0 = time.time()
    m = LGBMRegressor(n_estimators=3000, learning_rate=lr, num_leaves=leaves, min_child_samples=10, subsample=0.8, subsample_freq=1,
                      colsample_bytree=0.6, reg_lambda=1.0, random_state=SEED, verbose=-1, n_jobs=4)
    m.fit(nat[tr], y[tr], eval_set=[(nat[va], y[va])], callbacks=[early_stopping(100, verbose=False), log_evaluation(0)])
    record("lightgbm", m, nat, m.predict(nat[va]), m.predict(nat[te]), time.time() - t0, tuning["lightgbm"]["chosen"])
    # 7. CatBoost with ordered target statistics for the categoricals, early stopping.
    t0 = time.time()
    cat_idx = [nat.columns.get_loc(c) for c in F["cats"]]
    natc = nat.copy()
    for c in F["cats"]:
        natc[c] = natc[c].astype(str)
    m = CatBoostRegressor(iterations=4000, learning_rate=0.05, depth=6, l2_leaf_reg=3, loss_function="RMSE", random_seed=SEED,
                          od_type="Iter", od_wait=150, verbose=False, thread_count=4, allow_writing_files=False)
    m.fit(natc[tr], y[tr], cat_features=cat_idx, eval_set=(natc[va], y[va]), use_best_model=True)
    record("catboost", m, natc, m.predict(natc[va]), m.predict(natc[te]), time.time() - t0, {"best_n_trees": m.get_best_iteration() + 1, "depth": 6})

    # Random 5-fold CV on the pre-test period (2006-2008), to compare with the chronological test.
    pre = tr | va
    cv = KFold(5, shuffle=True, random_state=SEED)
    rcv = {"ridge": float(-cross_val_score(Ridge(alpha=a), oh[pre], y[pre], cv=cv, scoring="neg_root_mean_squared_error").mean()),
           "xgboost": float(-cross_val_score(XGBRegressor(n_estimators=xgb_model.best_iteration + 1, learning_rate=xgb_model.learning_rate,
                                                          max_depth=depth, reg_lambda=lam, subsample=0.8, colsample_bytree=0.6, min_child_weight=2,
                                                          n_jobs=4, random_state=SEED), od[pre], y[pre], cv=cv,
                                             scoring="neg_root_mean_squared_error").mean())}
    # Residual analysis on the test period for the linear benchmark and XGBoost: is the error uniform across price levels?
    champ = min(res, key=lambda k: res[k]["valid"]["rmse_log"])
    price = F["price"][te]
    q = pd.qcut(price, 5, labels=["Q1 cheapest", "Q2", "Q3", "Q4", "Q5 dearest"]).astype(str).to_numpy()
    yrs = ames().sale_date[te].dt.year.to_numpy()
    resid = {}
    for name, p_te in (("ridge", Ridge(alpha=a).fit(oh[tr], y[tr]).predict(oh[te])), ("xgboost", xgb_model.predict(od[te]))):
        ratio = pd.Series(np.exp(p_te - y[te]))
        resid[name] = {"median_ratio_by_price_quintile": ratio.groupby(q).median().round(4).to_dict(),
                       "median_ratio_by_year": ratio.groupby(yrs).median().round(4).to_dict(),
                       "ppe10_by_price_quintile": (ratio.sub(1).abs() <= 0.10).groupby(q).mean().round(3).to_dict()}
    # SHAP for XGBoost on the test period (TreeSHAP, exact for trees).
    import shap
    sv = shap.TreeExplainer(xgb_model).shap_values(od[te])
    imp = pd.Series(np.abs(sv).mean(0), index=od.columns).sort_values(ascending=False)
    split_sizes = {k: int((s == k).sum()) for k in ("train", "valid", "test")}
    return {"split_sizes": split_sizes, "n_features": {"numeric": len(F["nums"]), "categorical": len(F["cats"]), "onehot_columns": oh.shape[1]},
            "results": res, "tuning": tuning, "curves": curves, "random_cv_rmse_2006_2008": rcv,
            "champion_by_validation": champ, "champion_test_residuals": resid,
            "xgboost_shap_top15": imp.head(15).round(4).to_dict()}


# ----------------------------------------------------------------------------- scratch vs library
def scratch_vs_library() -> dict:
    """The from-scratch booster on the Ames ordinal features, with early stopping, against sklearn's implementation."""
    from sklearn.ensemble import GradientBoostingRegressor
    from finintel.re.boosting import ScratchGBM
    F = ames_frames()
    X, y, s = F["X"], F["y"], F["split"]
    tr, va, te = s == "train", s == "valid", s == "test"
    od = encode(X, F["cats"], F["nums"], tr, "ordinal").to_numpy(float)
    out = {}
    for loss in ("squared", "huber"):
        t0 = time.time()
        m = ScratchGBM(n_estimators=1500, learning_rate=0.05, max_depth=3, loss=loss, huber_delta=0.1, early_stopping_rounds=100,
                       random_state=SEED).fit(od[tr], y[tr], od[va], y[va])
        out[f"scratch_{loss}"] = {"best_n_trees": m.best_iteration_, "valid": metrics(y[va], m.predict(od[va])),
                                  "test": metrics(y[te], m.predict(od[te])), "seconds": round(time.time() - t0, 1),
                                  "train_loss_curve": [round(v, 6) for v in m.history_["train"][::25]],
                                  "valid_loss_curve": [round(v, 6) for v in m.history_["valid"][::25]]}
    m1 = ScratchGBM(n_estimators=300, learning_rate=0.05, max_depth=3, random_state=SEED).fit(od[tr], y[tr])
    m2 = GradientBoostingRegressor(n_estimators=300, learning_rate=0.05, max_depth=3, random_state=SEED).fit(od[tr], y[tr])
    out["max_abs_prediction_difference_vs_sklearn_squared_loss"] = float(np.abs(m1.predict(od[te]) - m2.predict(od[te])).max())
    return out


# ----------------------------------------------------------------------------- commercial cap rates (synthetic)
def cap_rates() -> dict:
    from lightgbm import LGBMRegressor, early_stopping, log_evaluation
    from sklearn.ensemble import RandomForestRegressor
    from sklearn.linear_model import LinearRegression
    from sklearn.tree import DecisionTreeRegressor
    from xgboost import XGBRegressor
    t = synthetic_cre_transactions()
    t["year"] = t.sale_date.dt.year
    X = pd.get_dummies(t[["kind", "tier", "age", "occupancy", "lease_term_yrs", "quality", "sqft", "ust10y", "ust10y_chg12_bp"]],
                       columns=["kind"], dtype=float)
    X["log_sqft"] = np.log(X.pop("sqft"))
    y = t.cap_rate.to_numpy()
    tr, va, te = (t.year <= 2016).to_numpy(), ((t.year >= 2017) & (t.year <= 2019)).to_numpy(), (t.year >= 2020).to_numpy()
    bp = lambda a, b: float(np.sqrt(np.mean((a - b) ** 2)) * 1e4)  # noqa: E731  RMSE in basis points
    res = {}
    m = LinearRegression().fit(X[tr], y[tr]); res["linear"] = {"valid_rmse_bp": bp(m.predict(X[va]), y[va]), "test_rmse_bp": bp(m.predict(X[te]), y[te])}
    m = DecisionTreeRegressor(max_depth=8, min_samples_leaf=10, random_state=SEED).fit(X[tr], y[tr])
    res["decision_tree"] = {"valid_rmse_bp": bp(m.predict(X[va]), y[va]), "test_rmse_bp": bp(m.predict(X[te]), y[te])}
    m = RandomForestRegressor(n_estimators=400, max_features=0.5, n_jobs=4, random_state=SEED).fit(X[tr], y[tr])
    res["random_forest"] = {"valid_rmse_bp": bp(m.predict(X[va]), y[va]), "test_rmse_bp": bp(m.predict(X[te]), y[te])}
    m = XGBRegressor(n_estimators=4000, learning_rate=0.03, max_depth=4, reg_lambda=1.0, subsample=0.8, early_stopping_rounds=150,
                     eval_metric="rmse", n_jobs=4, random_state=SEED).fit(X[tr], y[tr], eval_set=[(X[va], y[va])], verbose=False)
    res["xgboost"] = {"valid_rmse_bp": bp(m.predict(X[va]), y[va]), "test_rmse_bp": bp(m.predict(X[te]), y[te]), "best_n_trees": m.best_iteration + 1}
    m = LGBMRegressor(n_estimators=4000, learning_rate=0.03, num_leaves=15, random_state=SEED, verbose=-1, n_jobs=4).fit(
        X[tr], y[tr], eval_set=[(X[va], y[va])], callbacks=[early_stopping(150, verbose=False), log_evaluation(0)])
    res["lightgbm"] = {"valid_rmse_bp": bp(m.predict(X[va]), y[va]), "test_rmse_bp": bp(m.predict(X[te]), y[te]), "best_n_trees": m.best_iteration_}
    # Range check: test-period 10y yields vs training range (trees cannot extrapolate beyond it).
    rng_tr, rng_te = (float(t.ust10y[tr].min()), float(t.ust10y[tr].max())), (float(t.ust10y[te].min()), float(t.ust10y[te].max()))
    return {"label": "SYNTHETIC data generated by cap_rate_rule; noise sd 35bp is the irreducible error floor",
            "n": {"train": int(tr.sum()), "valid": int(va.sum()), "test": int(te.sum())}, "noise_floor_bp": 35.0, "results": res,
            "ust10y_range_train": rng_tr, "ust10y_range_test": rng_te}


def figures(r: dict) -> list[str]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    d = OUT / "figures"
    d.mkdir(parents=True, exist_ok=True)
    c = r["residential"]["curves"]
    fig, ax = plt.subplots(figsize=(7, 4))
    x = np.arange(len(c["xgboost_train_rmse"])) * 10
    ax.plot(x, c["xgboost_train_rmse"], label="train"); ax.plot(x, c["xgboost_valid_rmse"], label="validation (2008 H2)")
    ax.set_xlabel("number of trees"); ax.set_ylabel("RMSE of log price"); ax.set_title("XGBoost on Ames: train vs validation error")
    ax.legend(); fig.tight_layout(); fig.savefig(d / "ames_xgb_learning_curve.png", dpi=120); plt.close(fig)
    names = list(r["residential"]["results"])
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.barh(names, [r["residential"]["results"][n]["test"]["rmse_log"] for n in names])
    ax.set_xlabel("test RMSE of log price (2009-2010 sales)"); ax.set_title("Ames out-of-time test error by model")
    fig.tight_layout(); fig.savefig(d / "ames_model_comparison.png", dpi=120); plt.close(fig)
    return [str(p.relative_to(ROOT)) for p in sorted(d.glob("ames_*.png"))]


def run() -> dict:
    t0 = time.time()
    r = {"residential": residential(), "scratch_boosting": scratch_vs_library(), "cap_rates_synthetic": cap_rates()}
    r["figures"] = figures(r)
    r["runtime_seconds"] = round(time.time() - t0, 1)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "valuation_results.json").write_text(json.dumps(r, indent=2, default=lambda o: o.item() if hasattr(o, "item") else str(o)))
    return r


if __name__ == "__main__":
    r = run()
    for k, v in r["residential"]["results"].items():
        print(f"{k:15s} valid {v['valid']['rmse_log']:.4f}  test {v['test']['rmse_log']:.4f}  PPE10 {v['test']['ppe10']:.3f}  MAPE {v['test']['mape']:.3f}  ratio {v['test']['median_ratio']:.3f}  {v['fit_seconds']}s")
    print("random CV", r["residential"]["random_cv_rmse_2006_2008"], "champion", r["residential"]["champion_by_validation"])
    print("scratch", {k: (v["best_n_trees"], round(v["test"]["rmse_log"], 4)) if isinstance(v, dict) else v for k, v in r["scratch_boosting"].items()})
    print("cap rates", r["cap_rates_synthetic"]["results"], r["cap_rates_synthetic"]["ust10y_range_train"], r["cap_rates_synthetic"]["ust10y_range_test"])
    print("runtime", r["runtime_seconds"])
