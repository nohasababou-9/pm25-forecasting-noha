"""Time-series helpers: daily grid per station, leak-free exogenous preprocessing, fold utilities."""
import numpy as np, pandas as pd
from sklearn.preprocessing import StandardScaler
from common import *

CAL = ["doy_sin", "doy_cos", "dow_sin", "dow_cos"]
S5P = ["NO2", "CO", "O3"]


def load_model_table(treat_spikes: bool = True) -> pd.DataFrame:
    """Cleaned table. treat_spikes=True sets confirmed isolated spikes to missing (never imputed);
    treat_spikes=False keeps them (used for the 'no outlier treatment' ablation)."""
    d = load_clean()
    d["target_raw"] = d.target
    d["is_error"] = d.spike_error
    if treat_spikes:
        d.loc[d.spike_error, "target"] = np.nan
    return d


def add_calendar(idx: pd.DatetimeIndex) -> pd.DataFrame:
    doy = idx.dayofyear.values; dow = idx.dayofweek.values
    return pd.DataFrame({"doy_sin": np.sin(2 * np.pi * doy / 365.25), "doy_cos": np.cos(2 * np.pi * doy / 365.25),
                         "dow_sin": np.sin(2 * np.pi * dow / 7), "dow_cos": np.cos(2 * np.pi * dow / 7)}, index=idx)


def station_grid(d: pd.DataFrame, sid: int, end: pd.Timestamp | None = None):
    """Regular daily grid for ONE station (never mixes stations). Missing days stay NaN: no interpolation,
    no forward fill of the target. Returns (y, X) with X = exogenous predictors on the same grid (NaN where unobserved)."""
    s = d[d.id == sid].sort_values("date").drop_duplicates("date").set_index("date")
    if end is not None:
        s = s[s.index <= end]
    idx = pd.date_range(s.index.min(), s.index.max(), freq="D")
    s = s.reindex(idx)
    y = s.target.astype(float); y.name = sid
    X = s[["AOD", "NO2", "CO", "O3", "temperature_celsius", "pressure_mb", "wind_u", "wind_v"]].copy()
    X = X.join(add_calendar(idx))
    y_raw = s.target_raw.astype(float)
    return y, X, y_raw


class ExogPreprocessor:
    """Median imputation + one missingness indicator (any Sentinel-5P gas unavailable) + standardisation.
    ALL parameters are learned on the training window only; transform() re-uses them unchanged on validation/test data."""
    def __init__(self, cols, indicators=True):
        self.cols, self.indicators = list(cols), indicators

    def fit(self, X: pd.DataFrame):
        self.median_ = X[self.cols].median().fillna(0.0)
        Z = X[self.cols].fillna(self.median_)
        self.scaler_ = StandardScaler().fit(Z.values)
        self.s5p_ = [c for c in self.cols if c in S5P]
        ind = self._ind(X) if (self.indicators and self.s5p_) else None
        self.use_ind_ = bool(ind is not None and ind.std() > 0)          # a constant indicator is dropped
        return self

    def _ind(self, X):
        return X[self.s5p_].isna().any(axis=1).astype(float)

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        Z = X[self.cols].fillna(self.median_)
        sd = np.where(self.scaler_.scale_ == 0, 1.0, self.scaler_.scale_)
        out = pd.DataFrame((Z.values - self.scaler_.mean_) / sd, index=X.index, columns=self.cols)
        if self.use_ind_:
            out["s5p_unavailable"] = self._ind(X).values
        return out.fillna(0.0)


_GEE = None
def station_exog_daily(sid: int, index: pd.DatetimeIndex, lag: int) -> pd.DataFrame:
    """Exogenous predictors on the station's regular daily grid taken from the raw daily GEE file (same values as the cleaned table on PM2.5 days,
    plus the days without PM2.5). lag=1 -> X(t-1) (operational, causal); lag=0 -> X(t) (contemporaneous). Calendar terms are deterministic (never lagged)."""
    global _GEE
    if _GEE is None:
        _GEE = pd.read_csv(DATA / "gee_features_daily.csv", parse_dates=["date"])
    g = _GEE[_GEE.id == sid].drop_duplicates("date").set_index("date")
    cols = ["AOD", "NO2", "CO", "O3", "temperature_celsius", "pressure_mb", "wind_u", "wind_v"]
    full = pd.date_range(index.min() - pd.Timedelta(days=5), index.max(), freq="D")
    X = g.reindex(full)[cols]
    if lag:
        X = X.shift(lag)
    X = X.reindex(index)
    return X.join(add_calendar(index))
