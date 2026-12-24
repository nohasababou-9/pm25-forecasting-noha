"""Diagnostic random K-fold (masked interpolation), spatial station-grouped CV and cluster-blocked spatial CV (parameter transfer)."""
import json
import numpy as np, pandas as pd
from joblib import Parallel, delayed
from sklearn.model_selection import KFold
from statsmodels.tsa.arima.model import ARIMA
from common import *
from tsdata import *
from models import *
from experiments import *

sel = pd.read_csv(TAB / "selected_stations.csv", index_col=0).index.tolist()
tsd = load_model_table(True)
G = pd.read_csv(RES / "grid_search_cv.csv"); G = G[G.scheme == "station"]
best = G.loc[G.groupby(["station", "fold", "family"]).aic.idxmin()]
MODAL = {fam: eval(best[best.family == fam].order.value_counts().index[0]) for fam in FAMILIES}   # modal AIC-selected order per family (development CV)
save_json({k: list(v) for k, v in MODAL.items()}, RES / "modal_orders.json")


# ------------------------------------------------------------------ random K-fold (diagnostic, optimistic by design)
def random_cv(sid):
    y, X, _ = station_grid(tsd, sid, end=DEV_END)
    obs = y.dropna().index; rows = []; kf = KFold(5, shuffle=True, random_state=SEED)
    for k, (tr, va) in enumerate(kf.split(obs)):
        vd = obs[va]; ym = y.copy(); ym.loc[vd] = np.nan
        sc = {}
        for fam, order in GRID:
            try:
                r = fit(ym, order); sc[(fam, order)] = (r.aic, pd.Series(r.smoother_results.smoothed_forecasts[0], index=y.index).loc[vd].clip(lower=0))
            except Exception:
                continue
        for fam in FAMILIES:
            c = {k_: v for k_, v in sc.items() if k_[0] == fam}
            if not c: continue
            kbest = min(c, key=lambda z: c[z][0]); m = metrics(y.loc[vd].values, c[kbest][1].values)
            rows.append({"scheme": "random", "station": sid, "fold": k, "model": fam, "order": str(kbest[1]), **m})
        m = metrics(y.loc[vd].values, np.full(len(vd), ym.mean())); rows.append({"scheme": "random", "station": sid, "fold": k, "model": "TrainMean", "order": "-", **m})
        pers = ym.shift(1).ffill().loc[vd]; rows.append({"scheme": "random", "station": sid, "fold": k, "model": "Persistence", "order": "-", **metrics(y.loc[vd].values, pers.values)})
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ spatial transfer
def spatial_fold(scheme, fold, folds_json):
    f = folds_json[fold]
    dev = tsd[tsd.date <= DEV_END]
    val_st = sorted(set(dev.set_index("row_id").id[f["validation_indices"]]))
    tr_st = sorted(set(dev.set_index("row_id").id[f["train_indices"]]))
    series = {s: station_grid(tsd, s, end=DEV_END)[0] for s in tr_st + val_st}
    rows = []
    for fam in FAMILIES:
        order = MODAL[fam]; P = []
        for s in tr_st:
            if series[s].notna().sum() < 60: continue
            try: P.append(fit(series[s], order).params)
            except Exception: pass
        P = pd.concat(P, axis=1); params = P.median(axis=1)               # robust regional parameter vector
        mod = ARIMA(series[val_st[0]], order=order, trend="c" if order[1] == 0 else "n")
        for s in val_st:
            y = series[s]; mod = ARIMA(y, order=order, trend="c" if order[1] == 0 else "n")
            try:
                r = mod.smooth(params.values)
                pr = pd.Series(r.get_prediction(dynamic=False).predicted_mean, index=y.index).clip(lower=0)
            except Exception:
                continue
            ob = y.dropna().index[1:]                                       # first observation has no history
            rows.append({"scheme": scheme, "station": s, "fold": fold, "model": fam, "order": str(order), **metrics(y.loc[ob].values, pr.loc[ob].values)})
    mu = pd.concat([series[s] for s in tr_st]).mean()
    for s in val_st:
        y = series[s]; ob = y.dropna().index[1:]
        rows.append({"scheme": scheme, "station": s, "fold": fold, "model": "TrainMean", "order": "-", **metrics(y.loc[ob].values, np.full(len(ob), mu))})
        rows.append({"scheme": scheme, "station": s, "fold": fold, "model": "Persistence", "order": "-", **metrics(y.loc[ob].values, y.shift(1).ffill().loc[ob].values)})
    return pd.DataFrame(rows)


if __name__ == "__main__":
    rc = pd.concat(Parallel(n_jobs=2)(delayed(random_cv)(s) for s in sel)); rc.to_csv(RES / "cv_random_station_fold.csv", index=False)
    print(rc.groupby("model")[["RMSE", "MAE", "R2"]].mean().round(3))
    sp = json.load(open(RES / "folds_spatial.json")); sb = json.load(open(RES / "folds_spatial_blocked.json"))
    jobs = [("spatial", k, sp) for k in range(5)] + [("spatial_blocked", k, sb) for k in range(5)]
    out = pd.concat(Parallel(n_jobs=2)(delayed(spatial_fold)(a, b, c) for a, b, c in jobs)); out.to_csv(RES / "cv_spatial_station_fold.csv", index=False)
    print(out.groupby(["scheme", "model"])[["RMSE", "MAE", "R2"]].mean().round(3)); print(MODAL)
