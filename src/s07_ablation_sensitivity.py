"""Step 11 (ablation) and robustness: feature-family, preprocessing and validation-scheme ablations; training-set-size sensitivity."""
import numpy as np, pandas as pd
from joblib import Parallel, delayed
from common import *
from tsdata import *
from models import *
from experiments import *

sel = pd.read_csv(TAB / "selected_stations.csv", index_col=0).index.tolist()
tsd = load_model_table(True); tsd_raw = load_model_table(False)
G = pd.read_csv(RES / "grid_search_cv.csv"); G = G[G.scheme == "station"]
best = G[G.converged].loc[G[G.converged].groupby(["station", "fold", "family"]).aic.idxmin()]
ARMA_ORD = {(r.station, r.fold): eval(r.order) for r in best[best.family == "ARMA"].itertuples()}

BASE = ["AOD", "NO2", "CO", "O3", "temperature_celsius", "pressure_mb", "wind_u", "wind_v"]
FAMS = {"AOD": ["AOD"], "S5P gases": ["NO2", "CO", "O3"], "Meteorology": ["temperature_celsius", "pressure_mb", "wind_u", "wind_v"], "Calendar": CAL}
ALL = [c for v in FAMS.values() for c in v]


def eval_variant(y_tr_series, y_eval, fold, order, exog_df=None, cols=None, transform="none", indicators=True):
    te, vs, ve = fold["train_end"], fold["val_start"], fold["val_end"]
    ytr = y_tr_series.loc[:te]; yfull = mask_gap(y_tr_series, te, ve)
    exg_tr = exg_full = None
    if exog_df is not None and cols:
        pp = ExogPreprocessor(cols, indicators=indicators).fit(exog_df.loc[:te])
        Z = pp.transform(exog_df.loc[:ve]); exg_tr, exg_full = Z.loc[:te], Z
    t0 = time.perf_counter(); r = fit(ytr, order, exog=exg_tr, transform=transform); tf = time.perf_counter() - t0
    p = one_step(r, yfull, vs, ve, exog_full=exg_full, transform=transform); p = pd.Series(clip_pred(p.values), index=p.index)
    yt = y_eval.loc[vs:ve]; m = metrics(yt.values, p.reindex(yt.index).values)
    coefs = r.params.to_dict()
    return m, tf, coefs


def station_job(sid):
    y, _, _ = station_grid(tsd, sid, end=DEV_END)
    y_raw = station_grid(tsd_raw, sid, end=DEV_END)[0]       # keeps confirmed isolated spikes (training variant only)
    rows = []
    for f in station_folds(y):
        o = ARMA_ORD.get((sid, f["fold"]))
        if o is None: continue
        X1 = station_exog_daily(sid, y.index, lag=1); X0 = station_exog_daily(sid, y.index, lag=0)
        def add(axis, variant, **kw):
            m, tf, c = eval_variant(**kw)
            rows.append({"axis": axis, "variant": variant, "station": sid, "fold": f["fold"], "order": str(kw["order"]), **m, "fit_time_s": tf})
        pq = (o[0], 0, o[2])
        add("reference", "ARMA (no exogenous)", y_tr_series=y, y_eval=y, fold=f, order=o)
        for lagname, X in (("lag1", X1), ("lag0", X0)):
            add("feature_group", f"ARMAX {lagname}: full", y_tr_series=y, y_eval=y, fold=f, order=o, exog_df=X, cols=ALL)
            for fam, cs in FAMS.items():
                add("feature_group", f"ARMAX {lagname}: without {fam}", y_tr_series=y, y_eval=y, fold=f, order=o, exog_df=X, cols=[c for c in ALL if c not in cs])
            add("preprocessing", f"ARMAX {lagname}: full, no missingness indicator", y_tr_series=y, y_eval=y, fold=f, order=o, exog_df=X, cols=ALL, indicators=False)
        add("lag_structure", "AR terms only", y_tr_series=y, y_eval=y, fold=f, order=(o[0], 0, 0)) if o[0] > 0 else None
        add("lag_structure", "MA terms only", y_tr_series=y, y_eval=y, fold=f, order=(0, 0, o[2])) if o[2] > 0 else None
        add("lag_structure", "No dynamics (constant mean)", y_tr_series=y, y_eval=y, fold=f, order=(0, 0, 0))
        add("preprocessing", "ARMA trained WITHOUT spike treatment", y_tr_series=y_raw, y_eval=y, fold=f, order=o)
        add("preprocessing", "ARMA on log1p(PM2.5) (scored on original scale)", y_tr_series=y, y_eval=y, fold=f, order=o, transform="log1p")
    return pd.DataFrame(rows)


def size_job(sid):
    """Training-set-size sensitivity: validation = last station-wise block; training = the most recent f of the observations before it."""
    y, _, _ = station_grid(tsd, sid, end=DEV_END)
    f = station_folds(y)[-1]; ytr_all = y.loc[:f["train_end"]]; obs = ytr_all.dropna().index; rows = []
    for frac in (0.10, 0.25, 0.50, 0.75, 1.0):
        n = max(int(round(frac * len(obs))), 10); start = obs[-n]
        ff = dict(f); yy = y.loc[start:]
        g, _ = run_candidates(yy, y, ff, grid=GRID)
        sel_ = select_by_aic(g)
        for fam, r in sel_.iterrows():
            rows.append({"station": sid, "fraction": frac, "n_train_obs": n, "model": fam, "order": str(r["order"]), "RMSE": r.RMSE, "MAE": r.MAE})
    return pd.DataFrame(rows)


if __name__ == "__main__":
    A = pd.concat(Parallel(n_jobs=2)(delayed(station_job)(s) for s in sel)); A.to_csv(RES / "ablation_station_fold.csv", index=False)
    S = pd.concat(Parallel(n_jobs=2)(delayed(size_job)(s) for s in sel)); S.to_csv(RES / "size_sensitivity_station.csv", index=False)
    print(A.groupby(["axis", "variant"])[["RMSE", "MAE"]].mean().round(3)); print(S.groupby(["model", "fraction"]).RMSE.mean().unstack().round(3))
    # evidence for the 'imputation not applicable' statement
    miss = []
    for s in sel:
        y, _, _ = station_grid(tsd, s, end=DEV_END); X = tsd[(tsd.id == s) & (tsd.date <= DEV_END)][["NO2", "CO", "O3"]]
        X1 = station_exog_daily(s, y.index, lag=1)
        miss.append({"station": s, "pct_S5P_missing_on_PM_days": X.isna().mean().mean() * 100, "pct_days_without_lag1_exog": X1["AOD"].isna().mean() * 100,
                     "share_missing_cells_in_fully_missing_rows": float((X1[BASE].isna().all(axis=1) & X1[BASE].isna().any(axis=1)).sum() / max(X1[BASE].isna().any(axis=1).sum(), 1))})
    pd.DataFrame(miss).to_csv(TAB / "exog_missingness_selected.csv", index=False); print(pd.DataFrame(miss).round(2))
