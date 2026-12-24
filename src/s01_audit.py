"""Protocol steps 1-2: data verification/understanding and missing-value analysis (raw file)."""
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
from common import *

style_matplotlib()
raw = load_raw()
sh = pd.read_csv(SHARED_FILE, parse_dates=["date"])
A = {}

# ------------------------------------------------------------------ 1. dimensions / variables
A["n_rows"], A["n_cols"] = raw.shape
A["date_min"], A["date_max"] = raw.date.min(), raw.date.max()
A["n_stations_id"] = raw.id.nunique()
A["n_station_names"] = raw.sensor_name.nunique()
A["lat_range"] = [raw.latitude.min(), raw.latitude.max()]
A["lon_range"] = [raw.longitude.min(), raw.longitude.max()]

VARS = [
    ("date", "Observation day (daily mean)", "temporal", "-"),
    ("datetime_utc", "Same day at 00:00 UTC (redundant with date)", "temporal", "UTC"),
    ("id", "Station identifier (integer key)", "categorical (identifier)", "-"),
    ("sensor_name", "Station name", "categorical (identifier)", "-"),
    ("latitude", "Station latitude", "spatial", "deg N"),
    ("longitude", "Station longitude", "spatial", "deg E"),
    ("pm25 / target", "Daily surface PM2.5 concentration (TARGET)", "numeric", "ug/m3"),
    ("AOD", "Aerosol optical depth (satellite/reanalysis, grid cell)", "numeric", "-"),
    ("NO2", "Sentinel-5P tropospheric NO2 column", "numeric", "mol/m2"),
    ("CO", "Sentinel-5P CO column", "numeric", "mol/m2"),
    ("O3", "Sentinel-5P O3 column", "numeric", "mol/m2"),
    ("temperature_celsius", "2 m air temperature (reanalysis, grid cell)", "numeric", "deg C"),
    ("pressure_mb", "Surface pressure (reanalysis, grid cell)", "numeric", "mbar"),
    ("wind_u", "Zonal wind component (grid cell)", "numeric", "m/s"),
    ("wind_v", "Meridional wind component (grid cell)", "numeric", "m/s"),
]
pd.DataFrame(VARS, columns=["variable", "meaning", "type", "unit"]).to_csv(TAB / "variables.csv", index=False)

# ------------------------------------------------------------------ ids, duplicates, names, coordinates
A["dup_full"] = int(raw.duplicated().sum())
A["dup_date_id"] = int(raw.duplicated(["date", "id"]).sum())
A["dup_date_lat_lon_id"] = int(raw.duplicated(["date", "latitude", "longitude", "id"]).sum())
A["datetime_utc_not_midnight"] = int((~raw.datetime_utc.str.endswith("00:00:00")).sum())
A["datetime_vs_date_mismatch"] = int((pd.to_datetime(raw.datetime_utc).dt.normalize() != raw.date).sum())
g = raw.groupby("id").agg(n_names=("sensor_name", "nunique"), n_lat=("latitude", "nunique"), n_lon=("longitude", "nunique"))
A["ids_with_several_names_or_coords"] = int(((g > 1).any(axis=1)).sum())
nm = raw.groupby("sensor_name").id.unique()
shared_names = nm[nm.apply(len) > 1]
rows = []
st = raw.groupby("id").agg(sensor_name=("sensor_name", "first"), lat=("latitude", "first"), lon=("longitude", "first"))
for name, ids in shared_names.items():
    a, b = ids[0], ids[1]
    rows.append({"sensor_name": name, "id_a": a, "id_b": b,
                 "distance_km": haversine_km(st.loc[a, "lat"], st.loc[a, "lon"], st.loc[b, "lat"], st.loc[b, "lon"])})
shared_names_df = pd.DataFrame(rows)
shared_names_df.to_csv(TAB / "names_shared_by_two_ids.csv", index=False)
A["names_shared_by_two_ids"] = len(shared_names_df)

# coordinates: bounding box (western Mediterranean rim) + nearest-neighbour distances
A["coords_in_bbox_lat30_46_lon-10_12"] = bool(raw.latitude.between(30, 46).all() and raw.longitude.between(-10, 12).all())
st["region"] = [region_of(a, b) for a, b in zip(st.lat, st.lon)]
d = haversine_km(st.lat.values[:, None], st.lon.values[:, None], st.lat.values[None, :], st.lon.values[None, :])
np.fill_diagonal(d, np.inf)
st["nn_km"] = d.min(axis=1)
A["stations_per_region"] = st.region.value_counts().to_dict()
A["nn_distance_km_median"] = float(st.nn_km.median()); A["stations_closer_than_5km"] = int((st.nn_km < 5).sum())

# predictors are grid-cell values: how many rows share exactly the same (date, weather) tuple?
wcols = ["temperature_celsius", "pressure_mb", "wind_u", "wind_v", "AOD"]
A["rows_sharing_identical_gridcell_weather"] = int(len(raw) - raw[["date"] + wcols].drop_duplicates().shape[0])

# ------------------------------------------------------------------ time: frequency and continuity
raw = raw.sort_values(["id", "date"])
gaps = raw.groupby("id").date.diff().dt.days
raw["gap"] = gaps
ts = raw.groupby("id").agg(n=("date", "size"), first=("date", "min"), last=("date", "max"),
                           median_gap=("gap", "median"), max_gap=("gap", "max"),
                           share_gap_gt1=("gap", lambda s: (s > 1).mean()))
ts["span_days"] = (ts["last"] - ts["first"]).dt.days + 1
ts["coverage"] = ts.n / ts.span_days
ts = ts.join(st[["sensor_name", "lat", "lon", "region"]])
ts.to_csv(TAB / "timestamp_quality_per_station.csv")
A["daily_complete_stations"] = int((ts.coverage > 0.99).sum())
A["coverage_median"] = float(ts.coverage.median()); A["coverage_max"] = float(ts.coverage.max())
A["median_max_gap_days"] = float(ts.max_gap.median())
A["gap_distribution_days"] = raw.gap.value_counts().sort_index().head(10).astype(int).to_dict()
A["weekday_counts"] = raw.date.dt.dayofweek.value_counts().sort_index().tolist()
by_month = raw.groupby(raw.date.dt.to_period("M")).size()
all_m = pd.period_range(by_month.index.min(), by_month.index.max(), freq="M")
by_month = by_month.reindex(all_m, fill_value=0)
A["months_total"] = len(all_m)
A["months_below_100_obs"] = [str(m) for m in by_month[by_month < 100].index]
A["months_zero_obs"] = [str(m) for m in by_month[by_month == 0].index]
by_month.rename("n_obs").to_frame().rename_axis("month").to_csv(TAB / "observations_per_month.csv")
by_year = raw.groupby(raw.date.dt.year).size(); A["obs_per_year"] = by_year.to_dict()
A["stations_active_per_year"] = raw.groupby(raw.date.dt.year).id.nunique().to_dict()

# ------------------------------------------------------------------ physical range checks (non-target variables)
ranges = raw[["temperature_celsius", "pressure_mb", "wind_u", "wind_v", "NO2", "CO", "O3", "AOD"]].agg(["min", "max"]).T
ranges.to_csv(TAB / "physical_ranges.csv")
A["AOD_ge_3"] = int((raw.AOD >= 3).sum())

# ------------------------------------------------------------------ 2. missing values
miss = pd.DataFrame({"n_missing": raw.drop(columns="gap").isna().sum(), "pct_missing": raw.drop(columns="gap").isna().mean() * 100})
miss.to_csv(TAB / "missing_by_variable.csv")
A["missing_pct"] = miss.pct_missing.round(3).to_dict()
raw["year"] = raw.date.dt.year
my = raw.groupby("year")[["NO2", "CO", "O3"]].agg(lambda s: s.isna().mean() * 100).round(2)
my.to_csv(TAB / "missing_s5p_by_year.csv")
raw["ym"] = raw.date.dt.to_period("M")
ms = raw.groupby("id")[["NO2", "CO", "O3"]].agg(lambda s: s.isna().mean() * 100)
ms = ms.join(ts[["sensor_name", "n", "first"]]); ms.to_csv(TAB / "missing_s5p_by_station.csv")
first_obs_s5p = raw.loc[raw.NO2.notna(), "date"].min()
A["first_date_with_NO2"] = first_obs_s5p
A["missing_s5p_after_first_date"] = float(raw.loc[raw.date >= first_obs_s5p + pd.Timedelta(days=120), ["NO2", "CO", "O3"]].isna().mean().mean() * 100)
A["stations_with_s5p_missing_gt20pct"] = int((ms[["NO2", "CO", "O3"]].mean(axis=1) > 20).sum())
# target problems
A["target_le_0"] = int((raw.target <= 0).sum()); A["target_eq_0"] = int((raw.target == 0).sum())
A["target_ge_500"] = int((raw.target >= 500).sum())
A["target_sentinels"] = sorted(raw.loc[raw.target < -100, "target"].round(1).unique().tolist())[:12]
A["target_missing"] = int(raw.target.isna().sum())

# ------------------------------------------------------------------ cleaned view for the remaining EDA (documented removals)
valid = raw[(raw.target > PM_MIN_EXCL) & (raw.target < PM_MAX_EXCL)]
A["n_after_sentinel_removal"] = len(valid)
cnt = valid.groupby("id").size()
low = cnt[cnt < MIN_OBS_STATION].index.tolist()
no_valid = sorted(set(raw.id) - set(cnt.index))
A["stations_below_min_obs"] = sorted(low + no_valid)
A["n_stations_below_min_obs"] = len(low) + len(no_valid)
A["rows_in_low_obs_stations"] = int(cnt[cnt < MIN_OBS_STATION].sum())

# ------------------------------------------------------------------ Exploratory_Data.csv (long format)
rows = []
def add(section, name, metric, value): rows.append({"section": section, "variable": name, "metric": metric, "value": value})
for k in ["n_rows", "n_cols", "date_min", "date_max", "n_stations_id", "n_station_names", "dup_full", "dup_date_id",
          "dup_date_lat_lon_id", "ids_with_several_names_or_coords", "names_shared_by_two_ids",
          "daily_complete_stations", "coverage_median", "target_le_0", "target_eq_0", "target_ge_500",
          "n_after_sentinel_removal", "n_stations_below_min_obs", "rows_in_low_obs_stations"]:
    add("audit", "dataset", k, A[k])
for c, r in miss.iterrows():
    add("missingness", c, "n_missing", r.n_missing); add("missingness", c, "pct_missing", round(r.pct_missing, 3))
num = valid[["target", "AOD", "NO2", "CO", "O3", "temperature_celsius", "pressure_mb", "wind_u", "wind_v"]]
for c in num:
    s = num[c].dropna()
    for m, v in [("count", s.size), ("min", s.min()), ("q1", s.quantile(.25)), ("median", s.median()), ("mean", s.mean()),
                 ("q3", s.quantile(.75)), ("max", s.max()), ("std", s.std()), ("skewness", s.skew()), ("kurtosis", s.kurt())]:
        add("summary_valid_rows", c, m, v)
t = valid.target
for thr in (25, 50):
    add("target", "pm25", f"share_gt_{thr}", float((t > thr).mean()))
pd.DataFrame(rows).to_csv(RES / "Exploratory_Data.csv", index=False)
save_json(A, RES / "audit.json")
ts.to_csv(TAB / "station_table_raw.csv")

# ------------------------------------------------------------------ figures
# (a) map
fig, ax = plt.subplots(figsize=(7.2, 3.8))
col = {"Sardinia": "#7b5ea7", "Catalonia": "#c0504d", "Levante": "#1f4e79", "Andalusia": "#e69f00"}
for rg, sub in st.groupby("region"):
    ax.scatter(sub.lon, sub.lat, s=26, label=f"{rg} ({len(sub)})", color=col[rg], edgecolor="white", linewidth=.4)
ax.set_xlabel("Longitude (deg E)"); ax.set_ylabel("Latitude (deg N)"); ax.legend(loc="upper left", ncol=2); ax.set_title("Monitoring stations by region")
savefig(fig, "fig01_station_map.png")
# (b) station x month presence
valid2 = valid.copy(); valid2["ym"] = valid2.date.dt.to_period("M")
pres = valid2.groupby(["id", "ym"]).size().unstack(fill_value=0)
order = ts.loc[pres.index].sort_values("first").index
pres = pres.loc[order]
fig, ax = plt.subplots(figsize=(8.2, 4.6))
im = ax.imshow(np.log1p(pres.values), aspect="auto", cmap="Blues", interpolation="nearest")
yrs = [i for i, m in enumerate(pres.columns) if m.month == 1]
ax.set_xticks(yrs); ax.set_xticklabels([str(pres.columns[i].year) for i in yrs]); ax.set_yticks([]); ax.grid(False)
ax.set_ylabel("Stations (sorted by first observation)"); ax.set_title("Observation availability (valid PM2.5 days per station-month, log scale)")
ax.axvline(list(pres.columns).index(pd.Period("2025-01")), color="#c0504d", lw=1.2); ax.text(list(pres.columns).index(pd.Period("2025-01")) + .5, 3, "test", color="#c0504d")
savefig(fig, "fig02_availability_heatmap.png")
# (c) Sentinel-5P missingness
fig, ax = plt.subplots(figsize=(6.6, 3))
my.plot(kind="bar", ax=ax, width=.8); ax.set_ylabel("% missing"); ax.set_xlabel("Year"); ax.set_title("Sentinel-5P NO2/CO/O3 missingness by year"); ax.legend(ncol=3)
savefig(fig, "fig03_s5p_missing.png")
# (d) observations per month
fig, ax = plt.subplots(figsize=(7.5, 2.8))
ax.bar(by_month.index.to_timestamp(), by_month.values, width=25, color="#1f4e79")
ax.axvline(TEST_START, color="#c0504d"); ax.set_ylabel("Observations / month"); ax.set_title("Raw observations per month (note the 2022-12 to 2023-03 outage)")
savefig(fig, "fig04_obs_per_month.png")
# (e) coverage vs observations per station
fig, ax = plt.subplots(figsize=(5.2, 3.3))
ax.scatter(ts.n, ts.coverage * 100, s=18, color="#1f4e79"); ax.set_xscale("log"); ax.axvline(MIN_OBS_STATION, color="#c0504d", ls="--")
ax.set_xlabel("Raw observations per station"); ax.set_ylabel("Daily coverage of its active span (%)"); ax.set_title("No station is daily-complete")
savefig(fig, "fig05_coverage_vs_n.png")
print(json.dumps({k: A[k] for k in ["n_rows","n_cols","n_stations_id","n_station_names","dup_full","dup_date_id","coverage_median","coverage_max","median_max_gap_days","months_below_100_obs","months_zero_obs","rows_sharing_identical_gridcell_weather","stations_below_min_obs","missing_pct","stations_per_region","first_date_with_NO2","missing_s5p_after_first_date","stations_closer_than_5km","ids_with_several_names_or_coords"]}, default=str, indent=1))
print(shared_names_df)
