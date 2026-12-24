"""Experiment engine: fold generators, per-fold grid search, baselines."""
import time, pickle
import numpy as np, pandas as pd
from common import *
from tsdata import *
from models import *

MIN_TRAIN_OBS, MIN_VAL_OBS = 90, 20


def station_folds(y: pd.Series, n_splits=5, gap=GAP_DAYS):
    """Station-wise expanding-window folds on the station's own development calendar:
    the first 1/(n+1) of its observations is the initial training block, each following 1/(n+1) is a validation block."""
    t = y.dropna().index; n = len(t); c = n / (n_splits + 1)
    out = []
    for k in range(1, n_splits + 1):
        vs = t[int(round(k * c))]; ve = t[min(int(round((k + 1) * c)) - 1, n - 1)] if k < n_splits else t[-1]
        out.append({"fold": k - 1, "train_end": vs - pd.Timedelta(days=gap + 1), "val_start": vs, "val_end": ve})
    return out


def global_folds(y: pd.Series):
    out = []
    for b in temporal_blocks():
        ntr = y[:b["train_end"]].notna().sum(); nva = y[b["val_start"]:b["val_end"]].notna().sum()
        if ntr >= MIN_TRAIN_OBS and nva >= MIN_VAL_OBS: out.append(b)
    return out


def mask_gap(y: pd.Series, train_end, val_end):
    """Series visible at forecasting time for a fold: observations <= train_end, then the gap day(s) masked, then the validation block
    whose values are revealed one day at a time (rolling one-step) - standard walk-forward evaluation."""
    yy = y.loc[:val_end].copy()
    gap = yy.index[(yy.index > train_end) & (yy.index < train_end + pd.Timedelta(days=GAP_DAYS + 1))]
    yy.loc[gap] = np.nan
    return yy


def run_candidates(y_train_series: pd.Series, y_eval: pd.Series, fold: dict, transform="none", grid=GRID, exog=None, keep_pred=False):
    """Fit every candidate on the training window only (AIC/BIC computed there), then score its rolling one-step forecasts
    on the validation block against y_eval (scored on the same rows whatever the training variant)."""
    te, vs, ve = fold["train_end"], fold["val_start"], fold["val_end"]
    ytr = y_train_series.loc[:te]
    yfull = mask_gap(y_train_series, te, ve)
    exg_tr = None if exog is None else exog.loc[:te]
    exg_full = None if exog is None else exog.loc[:ve]
    ytrue = y_eval.loc[vs:ve]
    rows, preds = [], {}
    for fam, order in grid:
        rec = {"family": fam, "order": order, "p": order[0], "d": order[1], "q": order[2]}
        try:
            t0 = time.perf_counter(); res = fit(ytr, order, exog=exg_tr, transform=transform); tfit = time.perf_counter() - t0
            conv = bool(res.mle_retvals.get("converged", True)) if hasattr(res, "mle_retvals") and res.mle_retvals else True
            t0 = time.perf_counter(); pr = one_step(res, yfull, vs, ve, exog_full=exg_full, transform=transform); tinf = time.perf_counter() - t0
            pr = pd.Series(clip_pred(pr.values), index=pr.index)
            m = metrics(ytrue.values, pr.reindex(ytrue.index).values)
            rec.update({"aic": res.aic, "bic": res.bic, "converged": conv, "fit_time_s": tfit, "infer_time_s": tinf, "n_params": n_params(res), "n_pred": m["n"], **{k: m[k] for k in ("RMSE", "MAE", "R2", "MAPE")}})
            if keep_pred: preds[(fam, order)] = pr
            # explosive / unstable fits are never silently accepted
            if not np.isfinite(m["RMSE"]) or m["RMSE"] > 50 * max(ytrue.std(), 1.0): rec["converged"] = False
        except Exception as ex:
            rec.update({"aic": np.nan, "bic": np.nan, "converged": False, "error": str(ex)[:60]})
        rows.append(rec)
    return pd.DataFrame(rows), preds


def baselines(y_train_series: pd.Series, y_eval: pd.Series, fold: dict):
    te, vs, ve = fold["train_end"], fold["val_start"], fold["val_end"]
    ytrue = y_eval.loc[vs:ve]; yfull = mask_gap(y_train_series, te, ve)
    pers = persistence(yfull, vs, ve).reindex(ytrue.index)
    mean_tr = y_train_series.loc[:te].mean()
    out = {"Persistence": (pers, metrics(ytrue.values, pers.values)), "TrainMean": (pd.Series(mean_tr, index=ytrue.index), metrics(ytrue.values, np.full(len(ytrue), mean_tr)))}
    return out


def select_by_aic(grid_df: pd.DataFrame):
    """For each family keep the converged candidate with the lowest training AIC (AIC compared only inside a family, hence inside one d)."""
    ok = grid_df[grid_df.converged & grid_df.aic.notna()]
    return ok.loc[ok.groupby("family").aic.idxmin()].set_index("family")
