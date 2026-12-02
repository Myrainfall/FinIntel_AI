"""House-price forecasting on the S&P CoreLogic Case-Shiller 20-city indices (REAL data): baselines vs ML vs deep learning.

Target: the h-month change in the seasonally adjusted log index, y_h(c, t) = log I(c, t+h) - log I(c, t), h in {1, 12}.
Design (declared before any test result was produced):
  * Rolling origin, expanding window: every January from 2008 to 2025 each model is re-fitted on data up to
    December of the previous year and forecasts from each month-end origin of that year (12 origins x 20 cities).
  * Leakage prevention: features at origin t use only data dated <= t (CPI inflation lagged one month for its
    release delay); targets that end after the refit date are excluded from that refit's training set; scalers are
    fitted on the training window only. Caveat: Case-Shiller is published with a ~2-month lag, so "origin t" means
    "data through t are known"; in real time the forecaster sits two months later.
  * Hyperparameters are fixed in this file (no tuning on the test period).
Models: random walk (no change), drift (last-12-month change, scaled), AR(2) and damped-trend ETS per city
(statsmodels), LightGBM on lag features (global, all cities), LSTM and a small Transformer encoder (PyTorch, global).
Run: python -m finintel.re.forecast   -> artifacts/re/forecast_results.json
"""
from __future__ import annotations

import json
import math
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from finintel.re.data import case_shiller, macro

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "artifacts" / "re"
HORIZONS = (1, 12)
TEST_YEARS = range(2008, 2026)
WINDOW = 24          # months of history the sequence models see
SEEDS = (0, 1, 2)    # neural nets are averaged over three seeds
NN_CFG = {"lstm": {"hidden": 32, "layers": 1, "epochs": 40, "lr": 3e-3, "dropout": 0.1},
          "transformer": {"d_model": 32, "heads": 4, "layers": 2, "ff": 64, "epochs": 40, "lr": 2e-3, "dropout": 0.1}}
LGBM_CFG = {"n_estimators": 300, "learning_rate": 0.03, "num_leaves": 15, "min_child_samples": 40, "subsample": 0.8,
            "subsample_freq": 1, "colsample_bytree": 0.8, "reg_lambda": 1.0}


# ----------------------------------------------------------------------------- panel
def panel() -> dict:
    cs = case_shiller(sa=True).loc["1990-01-01":]
    cs = cs[[c for c in cs.columns if not c.startswith(("Composite", "National"))]]  # the 20 metros only
    L = np.log(cs)
    r = L.diff()
    m = macro().reindex(cs.index)
    mkt = r.mean(axis=1)  # equal-weighted 20-city market return (cross-sectional factor)
    return {"L": L, "r": r, "ust": m.ust10y, "dust12": m.ust10y.diff(12), "cpi": m.cpi_yoy.shift(1), "mkt": mkt,
            "cities": list(cs.columns), "dates": cs.index}


def tabular(P: dict) -> pd.DataFrame:
    """One row per (city, origin month) with lag features and targets y1, y12."""
    rows = []
    for ci, c in enumerate(P["cities"]):
        r, L = P["r"][c], P["L"][c]
        f = pd.DataFrame({f"r_lag{k}": r.shift(k) for k in range(12)})
        f["r_3m"], f["r_12m"] = r.rolling(3).sum(), r.rolling(12).sum()
        f["vol_12m"] = r.rolling(12).std()
        f["mkt_lag0"], f["mkt_12m"] = P["mkt"], P["mkt"].rolling(12).sum()
        f["ust10y"], f["dust12"], f["cpi_yoy"] = P["ust"], P["dust12"], P["cpi"]
        f["city"] = ci
        for h in HORIZONS:
            f[f"y{h}"] = L.shift(-h) - L
        f["city_name"], f["date"] = c, f.index
        rows.append(f)
    d = pd.concat(rows, ignore_index=True)
    return d


FEATS = [f"r_lag{k}" for k in range(12)] + ["r_3m", "r_12m", "vol_12m", "mkt_lag0", "mkt_12m", "ust10y", "dust12", "cpi_yoy", "city"]
SEQ_FEATS = ["r_lag0", "mkt_lag0", "ust10y", "dust12", "cpi_yoy"]


def sequences(d: pd.DataFrame, idx: np.ndarray) -> np.ndarray:
    """For each row index, the last WINDOW months of SEQ_FEATS for that city (rows are contiguous per city)."""
    v = d[SEQ_FEATS].to_numpy(np.float32)
    out = np.zeros((len(idx), WINDOW, len(SEQ_FEATS)), np.float32)
    for j, i in enumerate(idx):
        out[j] = v[i - WINDOW + 1: i + 1]
    return out


# ----------------------------------------------------------------------------- neural models
def _torch_models():
    import torch
    from torch import nn

    class LSTMNet(nn.Module):
        def __init__(self, n_in, hidden, layers, dropout, n_out):
            super().__init__()
            self.lstm = nn.LSTM(n_in, hidden, num_layers=layers, batch_first=True, dropout=dropout if layers > 1 else 0.0)
            self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(hidden, n_out))

        def forward(self, x):                    # x: (batch, time, features)
            out, (h, c) = self.lstm(x)           # h: final hidden state (layers, batch, hidden)
            return self.head(h[-1])

    class PositionalEncoding(nn.Module):
        def __init__(self, d_model, max_len=512):
            super().__init__()
            pos = torch.arange(max_len).unsqueeze(1)
            div = torch.exp(torch.arange(0, d_model, 2) * (-math.log(10000.0) / d_model))
            pe = torch.zeros(max_len, d_model)
            pe[:, 0::2], pe[:, 1::2] = torch.sin(pos * div), torch.cos(pos * div)
            self.register_buffer("pe", pe)

        def forward(self, x):
            return x + self.pe[: x.size(1)]

    class TSTransformer(nn.Module):
        def __init__(self, n_in, d_model, heads, layers, ff, dropout, n_out):
            super().__init__()
            self.inp = nn.Linear(n_in, d_model)
            self.pos = PositionalEncoding(d_model)
            enc = nn.TransformerEncoderLayer(d_model, heads, ff, dropout, batch_first=True, norm_first=True)
            self.enc = nn.TransformerEncoder(enc, layers)
            self.head = nn.Linear(d_model, n_out)

        def forward(self, x):
            z = self.enc(self.pos(self.inp(x)))  # self-attention over the 24-month window
            return self.head(z[:, -1])            # representation of the most recent month -> forecasts

    return torch, nn, LSTMNet, TSTransformer


def fit_predict_nn(kind: str, Xtr, Ytr, Xte, seed: int) -> np.ndarray:
    torch, nn, LSTMNet, TSTransformer = _torch_models()
    torch.manual_seed(seed)
    np.random.seed(seed)
    torch.set_num_threads(4)
    cfg = NN_CFG[kind]
    mu, sd = Xtr.reshape(-1, Xtr.shape[-1]).mean(0), Xtr.reshape(-1, Xtr.shape[-1]).std(0) + 1e-8
    ymu, ysd = Ytr.mean(0), Ytr.std(0) + 1e-8          # scale targets too: both horizons get comparable weight
    xt = torch.tensor((Xtr - mu) / sd)
    yt = torch.tensor((Ytr - ymu) / ysd, dtype=torch.float32)
    if kind == "lstm":
        net = LSTMNet(Xtr.shape[-1], cfg["hidden"], cfg["layers"], cfg["dropout"], Ytr.shape[1])
    else:
        net = TSTransformer(Xtr.shape[-1], cfg["d_model"], cfg["heads"], cfg["layers"], cfg["ff"], cfg["dropout"], Ytr.shape[1])
    opt = torch.optim.AdamW(net.parameters(), lr=cfg["lr"], weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, cfg["epochs"])
    loss_fn = nn.MSELoss()
    n = len(xt)
    for _ in range(cfg["epochs"]):
        net.train()
        perm = torch.randperm(n)
        for b in range(0, n, 256):
            i = perm[b: b + 256]
            opt.zero_grad()
            loss = loss_fn(net(xt[i]), yt[i])
            loss.backward()                                  # backpropagation (through time for the LSTM)
            nn.utils.clip_grad_norm_(net.parameters(), 1.0)  # guards against exploding gradients
            opt.step()
        sched.step()
    net.eval()
    with torch.no_grad():
        p = net(torch.tensor((Xte - mu) / sd)).numpy()
    return p * ysd + ymu


# ----------------------------------------------------------------------------- statistical baselines
def stat_forecasts(P: dict, city: str, fit_end: pd.Timestamp, origins: list[pd.Timestamp]) -> dict:
    from statsmodels.tsa.ar_model import AutoReg
    from statsmodels.tsa.holtwinters import ExponentialSmoothing
    r = P["r"][city].loc[:fit_end].dropna()
    L = P["L"][city].loc[:fit_end].dropna()
    ar = AutoReg(r.to_numpy(), lags=2, trend="c").fit()
    ets = ExponentialSmoothing(L.to_numpy(), trend="add", damped_trend=True).fit()
    c0, phi1, phi2 = ar.params
    alpha, beta, phi = ets.params["smoothing_level"], ets.params["smoothing_trend"], ets.params["damping_trend"]
    out = {"ar2": {}, "ets_damped": {}}
    full_r, full_L = P["r"][city], P["L"][city]
    # Apply the FIXED fitted parameters at each later origin, filtering the states forward with the new observations
    # (parameters are not re-estimated within the year, which is how a model frozen at refit time behaves).
    lvl, tr = ets.level[-1], ets.trend[-1]
    t_prev = L.index[-1]
    for o in origins:
        for t in full_L.loc[t_prev:o].index[1:]:   # ETS state update with observations after the fit window
            y = full_L.loc[t]
            new_lvl = alpha * y + (1 - alpha) * (lvl + phi * tr)
            tr = beta * (new_lvl - lvl) + (1 - beta) * phi * tr
            lvl = new_lvl
        t_prev = o
        for h in HORIZONS:
            damp = sum(phi ** k for k in range(1, h + 1))
            out["ets_damped"][(o, h)] = lvl + damp * tr - full_L.loc[o]
            x1, x2, s = full_r.loc[o], full_r.shift(1).loc[o], 0.0
            for _ in range(h):
                nxt = c0 + phi1 * x1 + phi2 * x2
                s += nxt
                x1, x2 = nxt, x1
            out["ar2"][(o, h)] = s
    return out


# ----------------------------------------------------------------------------- evaluation loop
def run(fast: bool = False) -> dict:
    from lightgbm import LGBMRegressor
    t_start = time.time()
    P = panel()
    d = tabular(P)
    d["row"] = np.arange(len(d))
    # A row can feed the sequence models only if its whole WINDOW of SEQ_FEATS (same city) is observed.
    complete = d[SEQ_FEATS].notna().all(axis=1).astype(int)
    valid_seq = complete.groupby(d.city_name).transform(lambda x: x.rolling(WINDOW).sum()) == WINDOW
    preds = []
    years = list(TEST_YEARS)[-3:] if fast else list(TEST_YEARS)
    parts_dir = OUT / "forecast_parts"
    parts_dir.mkdir(parents=True, exist_ok=True)
    for yr in years:
        cache = parts_dir / f"{yr}{'_fast' if fast else ''}.csv.gz"
        if cache.exists():  # resume after an interruption: each finished year is saved
            preds.append(pd.read_csv(cache, parse_dates=["date", "fit_end"]))
            print(f"  {yr}: loaded from {cache.name}", flush=True)
            continue
        fit_end = pd.Timestamp(f"{yr - 1}-12-01")
        origins = [o for o in pd.date_range(f"{yr}-01-01", f"{yr}-12-01", freq="MS") if o <= P["dates"][-1]]
        te_all = d[d.date.isin(origins)]
        base_tr = d[(d.date <= fit_end) & d[FEATS].notna().all(axis=1)]
        part = te_all[["city_name", "date", "y1", "y12", "r_12m"]].copy()
        part["rw_1"] = part["rw_12"] = 0.0
        part["drift_1"], part["drift_12"] = part.r_12m / 12, part.r_12m
        # LightGBM per horizon; training rows whose target ends after fit_end are excluded (no look-ahead).
        for h in HORIZONS:
            tr = base_tr[base_tr.date + pd.DateOffset(months=h) <= fit_end].dropna(subset=[f"y{h}"])
            m = LGBMRegressor(**LGBM_CFG, random_state=0, verbose=-1, n_jobs=4).fit(tr[FEATS], tr[f"y{h}"], categorical_feature=["city"])
            part[f"lgbm_{h}"] = m.predict(te_all[FEATS])
        # Statistical models per city.
        for col in ("ar2", "ets_damped"):
            for h in HORIZONS:
                part[f"{col}_{h}"] = np.nan
        for c in P["cities"]:
            if P["L"][c].loc[:fit_end].notna().sum() < 60:
                continue
            sf = stat_forecasts(P, c, fit_end, origins)
            for col in ("ar2", "ets_damped"):
                for h in HORIZONS:
                    mask = part.city_name == c
                    part.loc[mask, f"{col}_{h}"] = [sf[col].get((o, h), np.nan) for o in part.loc[mask, "date"]]
        # Sequence models: joint two-output head (h=1, h=12); training targets must be fully observed by fit_end.
        tr_rows = d[(d.date + pd.DateOffset(months=12) <= fit_end) & valid_seq & d.y1.notna() & d.y12.notna()]
        ok_seq = valid_seq.to_numpy()[te_all.row.to_numpy()]
        Xtr, Ytr = sequences(d, tr_rows.row.to_numpy()), tr_rows[["y1", "y12"]].to_numpy(np.float32)
        Xte = sequences(d, te_all.row.to_numpy()[ok_seq])
        for kind in ("lstm", "transformer"):
            ps = np.mean([fit_predict_nn(kind, Xtr, Ytr, Xte, s) for s in (SEEDS[:1] if fast else SEEDS)], axis=0)
            for j, h in enumerate(HORIZONS):
                col = np.full(len(part), np.nan)
                col[ok_seq] = ps[:, j]
                part[f"{kind}_{h}"] = col
        part["fit_end"] = fit_end
        part.to_csv(cache, index=False, compression="gzip")
        preds.append(part)
        print(f"  {yr}: {len(part)} forecasts, {time.time() - t_start:.0f}s", flush=True)
    F = pd.concat(preds, ignore_index=True)
    res = evaluate(F)
    res.update({"design": {"target": "h-month change in seasonally adjusted log Case-Shiller index", "horizons": HORIZONS,
                           "test_years": [years[0], years[-1]], "refit": "every January, expanding window", "window": WINDOW,
                           "seeds": list(SEEDS), "nn_config": NN_CFG, "lgbm_config": LGBM_CFG, "cities": P["cities"]},
                "runtime_seconds": round(time.time() - t_start, 1)})
    OUT.mkdir(parents=True, exist_ok=True)
    F.to_csv(OUT / "forecast_predictions.csv.gz", index=False, compression="gzip")
    (OUT / "forecast_results.json").write_text(json.dumps(res, indent=2, default=str))
    return res


MODELS = ["rw", "drift", "ar2", "ets_damped", "lgbm", "lstm", "transformer"]
PERIODS = {"2008-2011 crash": ("2008-01-01", "2011-12-01"), "2012-2019 recovery": ("2012-01-01", "2019-12-01"),
           "2020-2022 pandemic boom": ("2020-01-01", "2022-06-01"), "2022-2025 rate shock": ("2022-07-01", "2025-12-01")}


def _dm(e1: np.ndarray, e2: np.ndarray, h: int) -> dict:
    """Diebold-Mariano test on squared-error loss differential with a Newey-West variance (h-1 lags)."""
    dlt = e1 ** 2 - e2 ** 2
    n = len(dlt)
    g = [np.mean((dlt[k:] - dlt.mean()) * (dlt[: n - k] - dlt.mean())) for k in range(h)]
    var = (g[0] + 2 * sum((1 - k / h) * g[k] for k in range(1, h))) / n
    stat = dlt.mean() / math.sqrt(max(var, 1e-18))
    from scipy.stats import norm
    return {"dm_stat": float(stat), "p_value": float(2 * (1 - norm.cdf(abs(stat))))}


def evaluate(F: pd.DataFrame) -> dict:
    out = {"overall": {}, "by_period": {}, "vs_random_walk_dm": {}}
    for h in HORIZONS:
        cols = [f"{m}_{h}" for m in MODELS]
        G = F.dropna(subset=[f"y{h}", *cols])           # identical evaluation set for every model
        y = G[f"y{h}"].to_numpy()
        rw_rmse = float(np.sqrt(np.mean(y ** 2)))
        out["overall"][f"h{h}"] = {"n": int(len(G))}
        for m in MODELS:
            e = G[f"{m}_{h}"].to_numpy() - y
            out["overall"][f"h{h}"][m] = {"rmse_pct": float(np.sqrt(np.mean(e ** 2)) * 100), "mae_pct": float(np.mean(np.abs(e)) * 100),
                                          "skill_vs_rw": float(1 - np.sqrt(np.mean(e ** 2)) / rw_rmse),
                                          "direction_acc": float(np.mean(np.sign(G[f"{m}_{h}"]) == np.sign(y))) if m != "rw" else None}
            if m != "rw":
                # DM on the cross-sectional average error per origin (forecasts for 20 cities on one date are correlated)
                by_o = G.assign(e=e, e0=-y).groupby("date")[["e", "e0"]].mean()
                out["vs_random_walk_dm"].setdefault(f"h{h}", {})[m] = _dm(by_o.e.to_numpy(), by_o.e0.to_numpy(), h)
        for name, (a, b) in PERIODS.items():
            S = G[(G.date >= a) & (G.date <= b)]
            if len(S):
                out["by_period"].setdefault(f"h{h}", {})[name] = {m: float(np.sqrt(np.mean((S[f"{m}_{h}"] - S[f"y{h}"]) ** 2)) * 100) for m in MODELS} | {"n": int(len(S))}
    return out


if __name__ == "__main__":
    import sys
    r = run(fast="--fast" in sys.argv)
    for h in ("h1", "h12"):
        print(h, {m: round(v["rmse_pct"], 3) for m, v in r["overall"][h].items() if isinstance(v, dict)}, "n", r["overall"][h]["n"])
    print("runtime", r["runtime_seconds"])
