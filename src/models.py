"""AR / MA / ARMA / ARIMA tools: fitting, rolling one-step-ahead forecasting, baselines and metrics."""
import time, warnings
import numpy as np, pandas as pd
from statsmodels.tsa.arima.model import ARIMA
from common import *

warnings.filterwarnings("ignore")

# ---- search space (declared a priori; 30 candidates <= 50-evaluation budget of the brief) ----
GRID = []
for p in (1, 2, 3): GRID.append(("AR", (p, 0, 0)))
for q in (1, 2, 3): GRID.append(("MA", (0, 0, q)))
for p in (1, 2, 3):
    for q in (1, 2, 3): GRID.append(("ARMA", (p, 0, q)))
for p in (0, 1, 2, 3):
    for q in (0, 1, 2, 3):
        if (p, q) != (0, 0): GRID.append(("ARIMA", (p, 1, q)))
FAMILIES = ["AR", "MA", "ARMA", "ARIMA"]


def fit(y: pd.Series, order, exog=None, transform="none"):
    """Fit on a daily series with NaN gaps (state-space Kalman filter handles missing days, no imputation)."""
    tr = "c" if order[1] == 0 else "n"
    yy = np.log1p(y) if transform == "log1p" else y
    mod = ARIMA(yy, order=order, trend=tr, exog=exog, enforce_stationarity=True, enforce_invertibility=True)
    return mod.fit(method_kwargs={"maxiter": 200})


def one_step(res, y_full: pd.Series, start, end, exog_full=None, transform="none"):
    """Rolling one-step-ahead predictions of day t from observations <= t-1 (parameters frozen)."""
    yy = np.log1p(y_full) if transform == "log1p" else y_full
    r2 = res.apply(yy, exog=exog_full, refit=False)
    pm = r2.get_prediction(start=start, end=end, dynamic=False, exog=None if exog_full is None else exog_full.loc[start:end]).predicted_mean
    pm = pm.loc[start:end]
    return np.expm1(pm) if transform == "log1p" else pm


def persistence(y_full: pd.Series, start, end):
    """Last observed value strictly before day t (carried over gaps, the honest 'no-model' forecast)."""
    prev = y_full.shift(1).ffill()
    return prev.loc[start:end]


def metrics(yt, yp) -> dict:
    yt = np.asarray(yt, float); yp = np.asarray(yp, float)
    m = np.isfinite(yt) & np.isfinite(yp)
    yt, yp = yt[m], yp[m]
    if len(yt) < 2: return {"n": len(yt), "RMSE": np.nan, "MAE": np.nan, "R2": np.nan, "MAPE": np.nan}
    e = yt - yp
    ss = ((yt - yt.mean()) ** 2).sum()
    big = yt >= 1.0
    return {"n": int(len(yt)), "RMSE": float(np.sqrt(np.mean(e ** 2))), "MAE": float(np.mean(np.abs(e))),
            "R2": float(1 - (e ** 2).sum() / ss) if ss > 0 else np.nan,
            "MAPE": float(np.mean(np.abs(e[big]) / yt[big]) * 100) if big.sum() else np.nan}


def clip_pred(p):
    return np.clip(np.asarray(p, float), 0.0, None)      # concentrations cannot be negative


def n_params(res):
    return int(len(res.params))
