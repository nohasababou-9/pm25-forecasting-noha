# ============================================================
# pipeline_prep.py — PM2.5 forecasting with the AR/MA family
# DATA PREPARATION ONLY (original cells 1-9): setup, load, audit, cleaning,
# EDA, temporal EDA, station selection, stationarity/ACF-PACF, fold
# definitions and the chronological 80/20 split.
# Removed: model training (grid search, CV fits, final model, importance),
# statistical tests (Wilcoxon/Holm/Cohen), ablation, and deliverable
# files (results/hyperparameters/experiments/comparisons/... csv).
# Run:  python pipeline_prep.py [path/to/combined_gee_pm25.csv]
# Needs pm25_core.py in the same folder. Outputs go to outputs/.
# CORRECTIONS vs. the first version are marked with 'FIX' in the comments.
# ============================================================

# %% CELL 1 - SETUP
import sys, json, warnings
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import TimeSeriesSplit

from statsmodels.tsa.stattools import adfuller, kpss
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
from statsmodels.stats.diagnostic import acorr_ljungbox
from statsmodels.stats.outliers_influence import variance_inflation_factor
from statsmodels.tools.tools import add_constant

from pm25_core import *   # load_raw, clean_target, flag_spikes, station_table, build_daily_series, build_exog, diagnostic_series

warnings.filterwarnings("ignore")
sns.set_style("whitegrid")
plt.rcParams["figure.dpi"] = 110
np.random.seed(42)

DATA_PATH = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("combined_gee_pm25.csv")
OUT = Path("outputs"); OUT.mkdir(exist_ok=True)
TARGET_ID = 91          # station 91 = sensor 'CENMO1' (letter O, not zero) in the CSV and in the report
TEST_RATIO = 0.20
SEASON = 7

def savefig(name, fig=None):
    fig = fig or plt.gcf()
    fig.tight_layout()
    fig.savefig(OUT / name, dpi=130, bbox_inches="tight")
    plt.close(fig)


# %% CELL 2 - LOAD
if not DATA_PATH.exists():
    raise FileNotFoundError(f"{DATA_PATH} not found")
df_raw = load_raw(DATA_PATH)
print("shape:", df_raw.shape,
      "| range:", df_raw.date.min().date(), "->", df_raw.date.max().date(),
      "| stations:", df_raw.id.nunique())


# %% CELL 3 - AUDIT
meta = df_raw.groupby("id").agg(n_names=("sensor_name", "nunique"),
                                n_lat=("latitude", "nunique"),
                                n_lon=("longitude", "nunique"))
audit = {
    "source": "Kaggle — Air Quality Mediterranean Basin + GEE features",
    "n_rows": len(df_raw), "n_cols": df_raw.shape[1],
    "date_min": str(df_raw.date.min().date()), "date_max": str(df_raw.date.max().date()),
    "n_station_ids": int(df_raw.id.nunique()),
    "n_sensor_names": int(df_raw.sensor_name.nunique()),
    "duplicates_full": int(df_raw.duplicated().sum()),
    "duplicates_on_date_id": int(df_raw.duplicated(["date", "id"]).sum()),
    "pm25_le_0": int((df_raw.pm25 <= 0).sum()),
    "pm25_ge_500": int((df_raw.pm25 >= 500).sum()),
    "pm25_sentinel_values_lt_-100":
        sorted(df_raw.loc[df_raw.pm25 < -100, "pm25"].round(2).unique().tolist()),
    "ids_with_inconsistent_name_or_coords": int(((meta > 1).any(axis=1)).sum()),
    # FIX: verified from the column names instead of hard-coded
    "target_derived_columns": [c for c in df_raw.columns if "pm" in c.lower() and c != "pm25"],
    "missing_ratio": df_raw.isna().mean().round(4).to_dict(),
}
(OUT / "audit.json").write_text(json.dumps(audit, indent=2, default=str))
print(json.dumps({k: v for k, v in audit.items() if k != "missing_ratio"}, indent=2, default=str))


# %% CELL 3B - EXTENDED AUDIT
audit2 = {
    "duplicates_on_date_lat_lon_id": int(df_raw.duplicated(["date", "latitude", "longitude", "id"]).sum()),
    "n_rows_per_station_min": int(df_raw.groupby("id").size().min()),
    "n_rows_per_station_max": int(df_raw.groupby("id").size().max()),
    "n_sensor_name_per_station_max": int(df_raw.groupby("id")["sensor_name"].nunique().max()),
}
audit.update(audit2)
(OUT / "audit.json").write_text(json.dumps(audit, indent=2, default=str))


# %% CELL 4 - TARGET CLEANING
df, clean_stats = clean_target(df_raw)
print(clean_stats)
spikes = flag_spikes(df)
spikes.to_csv(OUT / "flagged_spikes.csv", index=False)
print(f"{len(spikes)} single-station spikes flagged (kept)")
pd.Series(clean_stats).to_json(OUT / "cleaning_stats.json")
df.to_csv(OUT / "clean_pm25.csv", index=False)


# %% CELL 4B - STATION TABLE
stations = station_table(df)   # already sorted by n desc
stations.to_csv(OUT / "station_table.csv", index=False)
print(stations.head(8).to_string(index=False))


# %% CELL 5 - EDA
num_cols = [c for c in ["pm25", "temperature_celsius", "pressure_mb", "wind_u", "wind_v",
                        "NO2", "CO", "O3", "AOD"] if c in df.columns]
rows = []
for c in num_cols:
    x = df[c].dropna()
    rows.append(dict(variable=c, n=len(x), missing_ratio=df[c].isna().mean(),
                     min=x.min(), q1=x.quantile(.25), median=x.median(),
                     mean=x.mean(), q3=x.quantile(.75), max=x.max(), std=x.std(),
                     skew=x.skew(), kurt=x.kurt()))
pd.DataFrame(rows).to_csv(OUT / "Exploratory_Data.csv", index=False)

fig, axes = plt.subplots((len(num_cols) + 2) // 3, 3, figsize=(15, 3.8 * ((len(num_cols) + 2) // 3)))
axes = axes.ravel()
for ax, c in zip(axes, num_cols):
    sns.histplot(df[c].dropna(), bins=50, kde=True, ax=ax); ax.set_yscale("log")
    ax.set_title(f"{c} (skew={df[c].skew():.2f})")
for ax in axes[len(num_cols):]: ax.set_visible(False)
savefig("fig_distributions.png", fig)

# FIX: correlation matrix (csv + figure) so that every correlation quoted in the report exists in outputs/
corr = df[num_cols].corr(method="spearman")
corr.to_csv(OUT / "spearman_correlation.csv")
fig, ax = plt.subplots(figsize=(8, 6.5))
sns.heatmap(corr, annot=True, fmt=".2f", cmap="RdBu_r", center=0, vmin=-1, vmax=1, ax=ax)
ax.set_title("Spearman correlation (all stations)")
savefig("fig_correlation.png", fig)


# %% CELL 5B - VIF
vif_vars = [c for c in num_cols if c != "pm25"]
sub = df[vif_vars].dropna()
if len(sub) > 50:
    Xv = add_constant(sub)
    vif = pd.DataFrame({"variable": Xv.columns,
                        "VIF": [variance_inflation_factor(Xv.values, i) for i in range(Xv.shape[1])]})
    vif.to_csv(OUT / "vif.csv", index=False)
    print(vif.round(2).to_string(index=False))


# %% CELL 5C - MISSINGNESS SENTINEL-5P
rows = []
for c in [c for c in ("NO2", "CO", "O3") if c in df.columns]:
    d = df.assign(month=df.date.dt.to_period("M").astype(str))
    by_month = d.groupby("month")[c].apply(lambda x: x.isna().mean())
    rows.append({"variable": c, "overall_missing": df[c].isna().mean(),
                 "worst_month": by_month.idxmax(), "worst_month_missing": by_month.max()})
pd.DataFrame(rows).to_csv(OUT / "missingness_sentinel5p.csv", index=False)


# %% CELL 5D - OUTLIER DETECTION
x = df["pm25"].dropna()
q1, q3 = x.quantile(.25), x.quantile(.75)
iqr = q3 - q1; lo, hi = q1 - 1.5 * iqr, q3 + 1.5 * iqr
z = (x - x.mean()) / x.std()
out_stats = pd.DataFrame([
    {"method": "IQR 1.5x", "n_flagged": int(((x < lo) | (x > hi)).sum())},
    {"method": "z-score |z|>3", "n_flagged": int((z.abs() > 3).sum())},
    {"method": "domain rule pm25>=500 (removed)", "n_flagged": int((df_raw.pm25 >= 500).sum())},
])
out_stats.to_csv(OUT / "outlier_stats.csv", index=False)
print(out_stats.to_string(index=False))


# %% CELL 6 - TEMPORAL EDA
d6 = df.assign(year=df.date.dt.year, month=df.date.dt.month)
monthly = (d6.groupby(["year", "month"])
           .agg(median_pm25=("pm25", "median"), n=("pm25", "size")).reset_index())
monthly.to_csv(OUT / "Exploratory_temporal.csv", index=False)
fig, ax = plt.subplots(figsize=(12, 5))
sns.heatmap(monthly.pivot(index="year", columns="month", values="median_pm25"),
            cmap="YlOrRd", ax=ax)
ax.set_title("Monthly median PM2.5 (all stations)")
savefig("fig_monthly_heatmap.png", fig)


# %% CELL 6B - LEAD-LAG
# FIX: the first version shifted rows of the stacked, multi-station, irregular table, so a "lag" mixed
# different stations and different days. Here each station is put on its own daily grid, shifted in
# days, and the pairs are pooled afterwards.
drivers = [c for c in ["AOD", "NO2", "CO", "O3", "temperature_celsius",
                       "pressure_mb", "wind_u", "wind_v"] if c in df.columns]
grids = {}
for sid, g in df.groupby("id"):
    g = g.groupby("date")[["pm25"] + drivers].mean()
    grids[sid] = g.reindex(pd.date_range(g.index.min(), g.index.max(), freq="D"))
ll = []
for v in drivers:
    for lag in range(-7, 8):                      # negative lag = driver leads PM2.5
        pairs = [pd.DataFrame({"x": g[v].shift(-lag), "y": g["pm25"]}).dropna()
                 for g in grids.values()]
        p = pd.concat(pairs)
        ll.append({"variable": v, "lag_days": lag, "n_pairs": len(p),
                   "spearman_r": p["x"].corr(p["y"], method="spearman")})
ll = pd.DataFrame(ll); ll.to_csv(OUT / "lead_lag.csv", index=False)
fig, ax = plt.subplots(figsize=(9, 5))
for v in drivers:
    d_ = ll[ll.variable == v]; ax.plot(d_.lag_days, d_.spearman_r, marker="o", ms=3, label=v)
ax.axhline(0, c="grey", lw=.8); ax.set_xlabel("Lag (days; negative = driver leads PM2.5)")
ax.set_ylabel("Spearman rho with PM2.5"); ax.legend(ncol=2, fontsize=8)
savefig("fig_lead_lag.png", fig)


# %% CELL 6C - TIMESTAMP QUALITY
rows = []
for sid, g in df.groupby("id"):
    dts = g.date.sort_values()
    diffs = dts.diff().dt.days.dropna()
    rows.append({"id": int(sid), "n_rows": len(g),
                 "span_days": int((dts.iloc[-1] - dts.iloc[0]).days + 1),
                 "n_irregular_gaps_gt_1": int((diffs > 1).sum()),
                 "max_gap_days": float(diffs.max()) if len(diffs) else np.nan})
ts_audit = pd.DataFrame(rows).sort_values("n_rows", ascending=False)
ts_audit.to_csv(OUT / "timestamp_quality_per_station.csv", index=False)


# %% CELL 6D - DOW / SEASON
dd = df.assign(dow=df.date.dt.dayofweek,
               season=df.date.dt.month.map({12:"DJF",1:"DJF",2:"DJF",3:"MAM",4:"MAM",5:"MAM",
                                            6:"JJA",7:"JJA",8:"JJA",9:"SON",10:"SON",11:"SON"}))
# FIX: the first version wrote the CSV with index=False, which dropped the dow / season labels.
a = dd.groupby("dow")["pm25"].agg(["median", "mean", "std", "size"]).reset_index().rename(columns={"dow": "group"})
a.insert(0, "dim", "dow")
b = dd.groupby("season")["pm25"].agg(["median", "mean", "std", "size"]).reset_index().rename(columns={"season": "group"})
b.insert(0, "dim", "season")
pd.concat([a, b]).to_csv(OUT / "pm25_dow_season.csv", index=False)
fig, ax = plt.subplots(1, 2, figsize=(13, 4.5))
sns.boxplot(data=dd, x="dow", y="pm25", ax=ax[0], fliersize=2); ax[0].set_title("PM2.5 by day of week (0 = Monday)")
sns.boxplot(data=dd, x="season", y="pm25", order=["DJF","MAM","JJA","SON"], ax=ax[1], fliersize=2); ax[1].set_title("PM2.5 by season")
savefig("fig_dow_season.png", fig)


# %% CELL 7 - STATION SELECTION
# FIX 2.12: fallback to the station with the MOST observations (stations is sorted desc).
if TARGET_ID is None or TARGET_ID not in set(stations.id):
    TARGET_ID = int(stations.iloc[0].id)
s = build_daily_series(df, TARGET_ID)
name = stations.set_index("id").loc[TARGET_ID, "sensor_name"]
print(f"\nStation {TARGET_ID} ({name}): {len(s)} days, {s.notna().sum()} observed "
      f"({s.notna().mean():.1%} coverage)")
X = build_exog(df, TARGET_ID, s.index)

fig, ax = plt.subplots(figsize=(14, 4)); ax.plot(s.index, s, ".", ms=3)
ax.set_title(f"Station {TARGET_ID} — {name}"); ax.set_ylabel("PM2.5 (ug/m3)")
savefig("fig_station_series.png", fig)


# %% CELL 8 - TRAIN / TEST SPLIT
# FIX: the split now comes BEFORE the stationarity diagnostics, which are computed on the training window
# only (the original ran ADF/KPSS/ACF on the full series, so the hold-out period influenced the choice of d).
split = int((1 - TEST_RATIO) * len(s))
y_train, y_test = s.iloc[:split], s.iloc[split:]
X_train, X_test = X.iloc[:split], X.iloc[split:]
print(f"train {y_train.index[0].date()}..{y_train.index[-1].date()} "
      f"({y_train.notna().sum()} obs) | test {y_test.index[0].date()}..{y_test.index[-1].date()} "
      f"({y_test.notna().sum()} obs)")


# %% CELL 9 - STATIONARITY / AUTOCORRELATION (training window only)
sd = diagnostic_series(y_train)
adf_p  = adfuller(sd, autolag="AIC")[1]
kpss_p = kpss(sd, regression="c", nlags="auto")[1]
lb = acorr_ljungbox(sd, lags=[7, 14, 30], return_df=True)
print(f"ADF level p={adf_p:.4f} | KPSS level p={kpss_p:.4f}")
fig, ax = plt.subplots(2, 2, figsize=(14, 8))
plot_acf(sd, lags=60, ax=ax[0, 0], title="ACF — level")
plot_pacf(sd, lags=60, ax=ax[0, 1], method="ywm", title="PACF — level")
# FIX: difference on the daily grid (NaN kept) so only true consecutive-day differences are used;
# diff() on the observed-only series would subtract values that are many days apart across the gaps.
d1 = y_train.diff().dropna()
plot_acf(d1, lags=60, ax=ax[1, 0], title="ACF — 1st diff (consecutive days only)")
plot_pacf(d1, lags=60, ax=ax[1, 1], method="ywm", title="PACF — 1st diff (consecutive days only)")
savefig("fig_acf_pacf.png", fig)
pd.DataFrame([{"test": "ADF (H0: unit root)", "p_value": adf_p},
              {"test": "KPSS (H0: stationary)", "p_value": kpss_p},
              *[{"test": f"Ljung-Box lag {i}", "p_value": p} for i, p in lb["lb_pvalue"].items()]]
             ).to_csv(OUT / "stationarity_tests.csv", index=False)
D_ORDER = 0 if adf_p < 0.05 else 1     # FIX: the original nested conditional reduced to exactly this


# %% CELL 9B - FOLD DEFINITIONS (training window only)
# FIX: in the first version the 5 folds were built on the FULL series (train + test), so the last CV
# folds overlapped the 20% hold-out period. The report states that CV is run on the training window,
# so the folds are now built on y_train, after the split.
folds_t = []
for k, (tr, te) in enumerate(TimeSeriesSplit(5, gap=1).split(y_train), 1):
    folds_t.append({"fold": k,
                    "train_start": str(y_train.index[tr[0]].date()), "train_end": str(y_train.index[tr[-1]].date()),
                    "test_start": str(y_train.index[te[0]].date()),  "test_end": str(y_train.index[te[-1]].date()),
                    "n_train_obs": int(y_train.iloc[tr].notna().sum()), "n_test_obs": int(y_train.iloc[te].notna().sum()),
                    "train_idx": [int(i) for i in tr], "test_idx": [int(i) for i in te]})
(OUT / "folds_temporal.json").write_text(json.dumps(folds_t, indent=2))
pd.DataFrame([{k: v for k, v in f.items() if not k.endswith("_idx")} for f in folds_t]
             ).to_csv(OUT / "folds_temporal.csv", index=False)

fig, ax = plt.subplots(figsize=(12, 3.8))
for f in folds_t:
    ax.hlines(f["fold"], pd.Timestamp(f["train_start"]), pd.Timestamp(f["train_end"]), color="tab:blue", lw=6)
    ax.hlines(f["fold"], pd.Timestamp(f["test_start"]), pd.Timestamp(f["test_end"]), color="tab:red", lw=6)
ax.axvline(y_test.index[0], color="k", ls=":", label="hold-out starts")
ax.set_yticks(range(1, 6)); ax.set_ylabel("fold"); ax.legend(loc="upper left")
ax.set_title("Expanding-window temporal CV on the training window (blue = train, red = test, 1-day gap)")
savefig("fig_cv_folds.png", fig)


# %% CELL 10 - PREPARATION SUMMARY
print("=" * 64)
print(f"Station        : {TARGET_ID} ({name})  | days={len(s)} observed={s.notna().sum()}")
print(f"Train/Test     : {len(y_train)} / {len(y_test)} days")
print(f"d (ADF/KPSS)   : {D_ORDER}")
print(f"Ljung-Box p    : {lb['lb_pvalue'].round(4).to_dict()}")
print("Outputs        :", OUT.resolve(), f"({len(list(OUT.iterdir()))} files)")
