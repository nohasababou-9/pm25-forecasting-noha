"""pm25_core.py - shared data-preparation helpers for the PM2.5 AR/MA project.
Only the functions used by pipeline_prep.py (sections 1-9: data preparation)."""
import numpy as np
import pandas as pd

PM_MIN_EXCL = 0.0      # keep pm25 > 0
PM_MAX_EXCL = 500.0    # keep pm25 < 500
SPIKE_MULT, SPIKE_ADD = 3.0, 10.0   # spike if value > 3 * network median + 10

EXOG_COLS = ["temperature_celsius", "pressure_mb", "wind_u", "wind_v",
             "NO2", "CO", "O3", "AOD"]


def load_raw(path):
    """Read the combined CSV, parse the date column, drop nothing."""
    df = pd.read_csv(path)
    df["date"] = pd.to_datetime(df["date"]).dt.normalize()
    return df


def clean_target(df_raw):
    """Domain rule: remove pm25 <= 0 and pm25 >= 500. No imputation.
    Returns (clean_df, stats_dict)."""
    bad = (df_raw["pm25"] <= PM_MIN_EXCL) | (df_raw["pm25"] >= PM_MAX_EXCL)
    df = df_raw.loc[~bad].copy().sort_values(["id", "date"]).reset_index(drop=True)
    stats = {"n_raw": int(len(df_raw)),
             "n_removed_rule": int(bad.sum()),
             "pct_removed": round(float(100 * bad.mean()), 2),
             "n_clean": int(len(df))}
    return df, stats


def flag_spikes(df):
    """Single-station spikes: pm25 > 3 x (network median of that day) + 10.
    They are FLAGGED only (kept in the data)."""
    med = df.groupby("date")["pm25"].transform("median")
    thr = SPIKE_MULT * med + SPIKE_ADD
    out = df.loc[df["pm25"] > thr, ["date", "id", "sensor_name", "pm25"]].copy()
    out["network_median"] = med[out.index].values
    out["threshold"] = thr[out.index].values
    return out.reset_index(drop=True)


def station_table(df):
    """One row per station, sorted by number of observations (desc)."""
    g = df.groupby("id")
    t = g.agg(sensor_name=("sensor_name", "first"),
              latitude=("latitude", "first"), longitude=("longitude", "first"),
              n=("pm25", "size"), date_min=("date", "min"), date_max=("date", "max"),
              pm25_median=("pm25", "median"), pm25_mean=("pm25", "mean")).reset_index()
    t["span_days"] = (t["date_max"] - t["date_min"]).dt.days + 1
    t["coverage"] = (t["n"] / t["span_days"]).round(4)
    return t.sort_values(["n", "id"], ascending=[False, True]).reset_index(drop=True)


def build_daily_series(df, station_id):
    """Regular daily grid for one station; missing days stay NaN."""
    g = df[df["id"] == station_id].groupby("date")["pm25"].mean()
    idx = pd.date_range(g.index.min(), g.index.max(), freq="D")
    s = g.reindex(idx)
    s.index.name = "date"
    s.name = "pm25"
    return s


def build_exog(df, station_id, index):
    """Exogenous covariates on the same daily grid (exploration only)."""
    cols = [c for c in EXOG_COLS if c in df.columns]
    g = df[df["id"] == station_id].groupby("date")[cols].mean()
    return g.reindex(index)


def diagnostic_series(s):
    """Series used for ADF/KPSS/ACF/PACF/Ljung-Box, which cannot take NaN:
    keep observed days only (no imputation)."""
    return s.dropna()
