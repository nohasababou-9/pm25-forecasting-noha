"""Protocol steps 3-4: outlier detection/analysis and temporal & spatial coherence. Produces the cleaned dataset."""
import numpy as np, pandas as pd, itertools
import matplotlib.pyplot as plt
from scipy import stats
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor
from sklearn.preprocessing import RobustScaler
from common import *

style_matplotlib()
O = {}
raw = load_raw()
raw["region"] = [region_of(a, b) for a, b in zip(raw.latitude, raw.longitude)]
raw["row_id_raw"] = np.arange(len(raw))
n_raw = len(raw)

# ---------------------------------------------------------------- A. target validity + stations with too few observations
valid = raw[(raw.target > PM_MIN_EXCL) & (raw.target < PM_MAX_EXCL)].copy()
O["n_raw"] = n_raw; O["removed_le_0"] = int((raw.target <= 0).sum()); O["removed_ge_500"] = int((raw.target >= 500).sum())
O["n_after_sentinels"] = len(valid)
cnt = valid.groupby("id").size()
keep_ids = cnt[cnt >= MIN_OBS_STATION].index
O["stations_removed_low_obs"] = sorted(set(raw.id) - set(keep_ids)); O["rows_removed_low_obs"] = int(cnt[cnt < MIN_OBS_STATION].sum())
df = valid[valid.id.isin(keep_ids)].copy().sort_values(["date", "id"]).reset_index(drop=True)
O["n_after_station_filter"] = len(df); O["n_stations_kept"] = int(df.id.nunique())

# ---------------------------------------------------------------- B. outlier detection (several methods, compared)
df["y_log"] = np.log1p(df.target)
# B1 global Tukey fences on the log scale
q1, q3 = df.y_log.quantile([.25, .75]); iqr = q3 - q1
df["f_iqr_global"] = (df.y_log > q3 + 1.5 * iqr) | (df.y_log < q1 - 1.5 * iqr)
O["iqr_global_upper_fence_ugm3"] = float(np.expm1(q3 + 1.5 * iqr))
# B2 per-station Tukey fences (log scale)
def st_iqr(s, k=1.5):
    a, b = s.quantile([.25, .75]); r = b - a
    return (s > b + k * r) | (s < a - k * r)
df["f_iqr_station"] = df.groupby("id").y_log.transform(st_iqr)
df["f_iqr_station_3"] = df.groupby("id").y_log.transform(lambda s: st_iqr(s, 3.0))
# B3 z-score (global, log) and robust z (per station, MAD)
df["z_global"] = (df.y_log - df.y_log.mean()) / df.y_log.std()
df["f_z"] = df.z_global.abs() > 3
med = df.groupby("id").y_log.transform("median"); mad = df.groupby("id").y_log.transform(lambda s: (s - s.median()).abs().median())
df["rz"] = 0.6745 * (df.y_log - med) / mad.replace(0, np.nan)
df["f_robust_z"] = df.rz.abs() > 3.5
# B4 multivariate: Isolation Forest and LOF on [log PM2.5, AOD, T, P, u, v]
feat = ["y_log", "AOD", "temperature_celsius", "pressure_mb", "wind_u", "wind_v"]
X = RobustScaler().fit_transform(df[feat])
iso = IsolationForest(n_estimators=300, contamination=0.01, random_state=SEED, n_jobs=1).fit(X)
df["f_iforest"] = iso.predict(X) == -1
lof = LocalOutlierFactor(n_neighbors=35, contamination=0.01)
df["f_lof"] = lof.fit_predict(X) == -1
methods = {"IQR global (log)": "f_iqr_global", "IQR per station (log)": "f_iqr_station", "IQR per station k=3": "f_iqr_station_3",
           "Z-score |z|>3 (log)": "f_z", "Robust Z per station": "f_robust_z", "Isolation Forest 1%": "f_iforest", "LOF 1%": "f_lof"}
cmp = pd.DataFrame({"method": list(methods), "n_flagged": [int(df[c].sum()) for c in methods.values()],
                    "pct": [df[c].mean() * 100 for c in methods.values()],
                    "n_flagged_high_side": [int((df[c] & (df.y_log > df.groupby('id').y_log.transform('median'))).sum()) for c in methods.values()],
                    "n_flagged_gt_100ugm3": [int((df[c] & (df.target > 100)).sum()) for c in methods.values()]})
cmp.to_csv(TAB / "outlier_method_counts.csv", index=False)
J = pd.DataFrame(index=list(methods), columns=list(methods), dtype=float)
for a, b in itertools.product(methods, methods):
    x, y = df[methods[a]], df[methods[b]]
    J.loc[a, b] = (x & y).sum() / max((x | y).sum(), 1)
J.to_csv(TAB / "outlier_method_jaccard.csv")
df["n_methods"] = df[list(methods.values())].sum(axis=1)
O["n_flagged_by_ge2_methods"] = int((df.n_methods >= 2).sum()); O["n_flagged_by_ge4_methods"] = int((df.n_methods >= 4).sum())
O["n_target_gt_100"] = int((df.target > 100).sum()); O["n_target_gt_100_flagged_by_ge1"] = int(((df.target > 100) & (df.n_methods >= 1)).sum())
O["n_rows_flagged_any"] = int((df.n_methods >= 1).sum())

# ---------------------------------------------------------------- C. context: spatial neighbours (same day) and temporal neighbours (same station)
cand = df[(df.target >= 60) | (df.n_methods >= 3)].index   # candidate extremes to inspect individually
coords = df.groupby("id")[["latitude", "longitude"]].first()
day_groups = {d: g for d, g in df.groupby("date")}
rows = []
dfi = df.set_index(["id", "date"]).target
for i in cand:
    r = df.loc[i]
    g = day_groups[r.date]
    g = g[g.id != r.id]
    dist = haversine_km(r.latitude, r.longitude, g.latitude.values, g.longitude.values)
    nb = g.target.values[dist <= SPIKE_NEIGH_KM]
    sub = df[(df.id == r.id) & (df.date != r.date) & ((df.date - r.date).abs() <= pd.Timedelta(days=3))]
    prev = sub[sub.date < r.date].tail(1).target.values; nxt = sub[sub.date > r.date].head(1).target.values
    rows.append({"idx": i, "date": r.date, "id": r.id, "sensor_name": r.sensor_name, "region": r.region, "target": r.target,
                 "n_neigh_60km": len(nb), "neigh_median": np.median(nb) if len(nb) else np.nan, "neigh_max": nb.max() if len(nb) else np.nan,
                 "n_neigh_gt_50": int((nb > 50).sum()), "n_close_10km": int((dist <= SPIKE_CLOSE_KM).sum()),
                 "prev_obs": prev[0] if len(prev) else np.nan, "next_obs": nxt[0] if len(nxt) else np.nan,
                 "n_methods": r.n_methods, "AOD": r.AOD, "wind_speed": np.hypot(r.wind_u, r.wind_v)})
ctx = pd.DataFrame(rows)
ratio = ctx.target / ctx.neigh_median
temp_vals = ctx[["prev_obs", "next_obs"]]
temp_low = temp_vals.lt(SPIKE_TEMP_RATIO * ctx.target, axis=0) | temp_vals.isna()
temp_known = temp_vals.notna().any(axis=1)
ctx["ratio_to_neigh"] = ratio
verifiable = (ctx.n_neigh_60km >= SPIKE_MIN_NEIGH) | (ctx.n_close_10km >= 1)
isolated = (ctx.target >= SPIKE_MIN) & verifiable & (ratio > SPIKE_RATIO) & (ctx.n_neigh_gt_50 == 0) & temp_low.all(axis=1) & temp_known
regional = (ctx.n_neigh_gt_50 >= 2) | ((ctx.neigh_median >= 25) & (ctx.n_neigh_60km >= SPIKE_MIN_NEIGH))
persistent = temp_vals.ge(SPIKE_TEMP_RATIO * ctx.target, axis=0).any(axis=1) & ~isolated
ctx["category"] = np.select([isolated, regional, persistent, ~verifiable],
                            ["error: isolated spike", "real: regional episode", "plausible: persistent local episode", "kept: no neighbours to verify"],
                            "kept: plausible local peak")
ctx = ctx.sort_values("target", ascending=False)
ctx.to_csv(TAB / "extreme_values_context.csv", index=False)
O["extremes_inspected"] = len(ctx); O["extreme_categories"] = ctx.category.value_counts().to_dict()
err_idx = ctx.loc[ctx.category == "error: isolated spike", "idx"].values
df["spike_error"] = False; df.loc[err_idx, "spike_error"] = True
O["n_confirmed_errors"] = int(df.spike_error.sum())
O["confirmed_errors_values"] = df.loc[df.spike_error, "target"].round(1).tolist()
O["share_of_methods_agreeing_on_errors"] = float(df.loc[df.spike_error, "n_methods"].mean()) if df.spike_error.any() else None
# how many of the >=100 values did we keep, and the top values kept
O["kept_extremes_gt_100"] = int(((df.target > 100) & ~df.spike_error).sum())

# ---------------------------------------------------------------- D. stuck sensors / flat lines
df = df.sort_values(["id", "date"]).reset_index(drop=True)
same = df.groupby("id").target.diff() == 0
df["run_id"] = (~same).groupby(df.id).cumsum()
runlen = df.groupby(["id", "run_id"]).size().rename("run")
maxrun = runlen.groupby("id").max()
st = df.groupby("id").agg(sensor_name=("sensor_name", "first"), region=("region", "first"), lat=("latitude", "first"), lon=("longitude", "first"),
        n=("target", "size"), first=("date", "min"), last=("date", "max"), mean=("target", "mean"), median=("target", "median"), std=("target", "std"),
        p95=("target", lambda s: s.quantile(.95)), max=("target", "max"), share_gt25=("target", lambda s: (s > 25).mean()), skew=("target", "skew"))
st["max_identical_run"] = maxrun; st["share_equal_to_previous"] = same.groupby(df.id).mean()
st["cv"] = st["std"] / st["mean"]
rmed = st.groupby("region")["median"].transform("median"); rmad = st.groupby("region")["median"].transform(lambda s: (s - s.median()).abs().median() + 1e-9)
st["robust_z_station_median_in_region"] = 0.6745 * (st["median"] - rmed) / rmad
st["share_half_integer"] = df.groupby("id").target.apply(lambda s: float((np.abs(s * 2 - np.round(s * 2)) < 1e-6).mean()))
st["flag_stuck"] = (st.max_identical_run >= 8) | (st.share_equal_to_previous > 0.2)   # informational: repeated values (often low-resolution instruments)
st["flag_unusual_level"] = st.robust_z_station_median_in_region.abs() > 3.5
st.to_csv(TAB / "station_table_clean.csv")
O["stations_flat_line_flag"] = st.index[st.flag_stuck].tolist(); O["stations_unusual_level_flag"] = st.index[st.flag_unusual_level].tolist()
O["max_identical_run_overall"] = int(maxrun.max()); O["flat_line_stations_share_half_integer"] = st.loc[st.flag_stuck, "share_half_integer"].round(2).to_dict(); O["median_share_half_integer_all_stations"] = float(st.share_half_integer.median())

# ---------------------------------------------------------------- E. between-station / region / year differences
clean = df[~df.spike_error].copy()
groups = [g.target.values for _, g in clean.groupby("id") if len(g) > 30]
kw = stats.kruskal(*groups); O["kruskal_stations_H"] = float(kw.statistic); O["kruskal_stations_p"] = float(kw.pvalue)
kwr = stats.kruskal(*[g.target.values for _, g in clean.groupby("region")]); O["kruskal_regions_H"] = float(kwr.statistic); O["kruskal_regions_p"] = float(kwr.pvalue)
# intraclass correlation (share of log-variance between stations)
yl = np.log1p(clean.target); gm = yl.groupby(clean.id).transform("mean")
O["icc_log_between_station_share"] = float(((gm - yl.mean()) ** 2).sum() / ((yl - yl.mean()) ** 2).sum())
reg = clean.groupby("region").target.agg(["count", "median", "mean", "std", lambda s: (s > 25).mean(), lambda s: (s > 50).mean()])
reg.columns = ["n", "median", "mean", "std", "share_gt25", "share_gt50"]; reg.to_csv(TAB / "region_summary.csv")
clean["year"] = clean.date.dt.year; clean["month"] = clean.date.dt.month
yr = clean.groupby("year").target.agg(["count", "median", lambda s: s.quantile(.25), lambda s: s.quantile(.75), lambda s: (s > 25).mean()]); yr.columns = ["n", "median", "q1", "q3", "share_gt25"]
yr.to_csv(TAB / "target_by_year.csv")
mo = clean.groupby("month").target.agg(["count", "median", "mean", lambda s: (s > 25).mean()]); mo.columns = ["n", "median", "mean", "share_gt25"]; mo.to_csv(TAB / "target_by_month.csv")
# temporal drift within the stations that exist in both 2021 and 2024 (controls for station mix)
both = [i for i, g in clean.groupby("id") if g.year.min() <= 2021 and g.year.max() >= 2024]
O["n_stations_spanning_2021_2024"] = len(both)
dm = clean[clean.id.isin(both)].groupby("year").target.median(); O["median_by_year_constant_station_set"] = dm.round(2).to_dict()
# Spearman/Pearson relations with predictors
pred = ["AOD", "temperature_celsius", "pressure_mb", "wind_u", "wind_v", "NO2", "CO", "O3"]
sp = pd.DataFrame({"spearman": [clean[["target", c]].corr(method="spearman").iloc[0, 1] for c in pred],
                   "pearson": [clean[["target", c]].corr().iloc[0, 1] for c in pred]}, index=pred); sp.to_csv(TAB / "target_predictor_correlation.csv")
# unusual periods: monthly network median z-score (stations constant set)
mm = clean[clean.id.isin(both)].groupby(clean.date.dt.to_period("M")).target.median()
z = (mm - mm.median()) / (stats.median_abs_deviation(mm) / 0.6745 + 1e-9)
O["unusual_months_network_median"] = {str(k): round(float(v), 1) for k, v in z[z.abs() > 3].items()}

# ---------------------------------------------------------------- F. final decisions + persistence of the cleaned dataset
df["row_id"] = np.arange(len(df))
out_cols = ["row_id", "date", "id", "sensor_name", "region", "latitude", "longitude", "temperature_celsius", "pressure_mb", "wind_u", "wind_v",
            "NO2", "CO", "O3", "AOD", "target", "spike_error", "n_methods"]
df = df.sort_values(["date", "id"]).reset_index(drop=True); df["row_id"] = np.arange(len(df))
df[out_cols].to_csv(CLEAN_FILE, index=False)
removed = pd.concat([
    raw[(raw.target <= PM_MIN_EXCL) | (raw.target >= PM_MAX_EXCL)].assign(reason="invalid PM2.5 (<=0 or >=500)"),
    raw[(raw.target > PM_MIN_EXCL) & (raw.target < PM_MAX_EXCL) & ~raw.id.isin(keep_ids)].assign(reason=f"station with < {MIN_OBS_STATION} valid observations"),
])[["row_id_raw", "date", "id", "sensor_name", "target", "reason"]]
removed.to_csv(TAB / "removed_rows.csv", index=False)
O["n_final_rows_including_error_flags"] = len(df); O["n_final_rows_excluding_errors"] = int((~df.spike_error).sum())
O["target_summary_final"] = df.loc[~df.spike_error, "target"].describe().round(3).to_dict()
O["share_gt25_final"] = float((df.loc[~df.spike_error, "target"] > 25).mean()); O["share_gt50_final"] = float((df.loc[~df.spike_error, "target"] > 50).mean())
O["skew_final"] = float(df.loc[~df.spike_error, "target"].skew()); O["kurt_final"] = float(df.loc[~df.spike_error, "target"].kurt())

# ---------------------------------------------------------------- G. comparison with the shared dataset
sh = pd.read_csv(SHARED_FILE, parse_dates=["date"])
m = df.merge(sh[["date", "id", "target", "row_id"]].rename(columns={"target": "t_shared", "row_id": "row_id_shared"}), on=["date", "id"], how="outer", indicator=True)
O["shared_rows"] = len(sh); O["mine_rows_incl_flagged"] = len(df)
O["rows_only_in_shared"] = int((m._merge == "right_only").sum()); O["rows_only_in_mine"] = int((m._merge == "left_only").sum())
both_m = m[m._merge == "both"]; O["max_abs_target_diff_common_rows"] = float((both_m.target - both_m.t_shared).abs().max())
O["shared_has_spike_errors"] = int(both_m.spike_error.sum())
O["stations_shared"] = int(sh.id.nunique()); O["stations_mine"] = int(df.id.nunique())
O["stations_diff"] = sorted(set(sh.id) ^ set(df.id))
save_json(O, RES / "outliers_coherence.json")

# ---------------------------------------------------------------- figures
# F1 target distribution
fig, ax = plt.subplots(1, 3, figsize=(9.4, 2.9))
c = df[~df.spike_error].target
ax[0].hist(c, bins=np.linspace(0, 60, 61), color="#1f4e79"); ax[0].set_xlabel("PM2.5 (ug/m3), clipped at 60"); ax[0].set_ylabel("Observations"); ax[0].set_title("Raw scale")
ax[1].hist(np.log1p(c), bins=60, color="#2e8b57"); ax[1].set_xlabel("log(1 + PM2.5)"); ax[1].set_title("Log scale")
ax[2].hist(c[c > 25], bins=np.logspace(np.log10(25), np.log10(500), 40), color="#c0504d"); ax[2].set_xscale("log"); ax[2].set_xlabel("PM2.5 > 25 ug/m3 (log axis)"); ax[2].set_title("Upper tail")
savefig(fig, "fig06_target_distribution.png")
# F2 method comparison
fig, ax = plt.subplots(1, 2, figsize=(10, 3.7), gridspec_kw={"width_ratios": [1, 1.1]})
ax[0].barh(cmp.method[::-1], cmp.n_flagged[::-1], color="#1f4e79", label="all flagged"); ax[0].barh(cmp.method[::-1], cmp.n_flagged_gt_100ugm3[::-1], color="#c0504d", label="of which > 100 ug/m3")
ax[0].set_xscale("log"); ax[0].set_xlabel("Rows flagged (log axis)"); ax[0].legend(loc="lower right"); ax[0].set_title("Rows flagged by each method")
im = ax[1].imshow(J.values.astype(float), cmap="Blues", vmin=0, vmax=1); ax[1].set_xticks(range(len(J))); ax[1].set_yticks(range(len(J)))
short = ["IQR g", "IQR s", "IQR s3", "Z", "RZ", "IF", "LOF"]; ax[1].set_xticklabels(short, rotation=45); ax[1].set_yticklabels(short); ax[1].grid(False)
for a in range(len(J)):
    for b in range(len(J)): ax[1].text(b, a, f"{J.values[a, b]:.2f}", ha="center", va="center", fontsize=7, color="white" if J.values[a, b] > .55 else "black")
ax[1].set_title("Jaccard overlap between methods")
savefig(fig, "fig07_outlier_methods.png")
# F3 extreme episodes with neighbours (top 4 distinct dates/categories)
pick = []
for cat in ["error: isolated spike", "real: regional episode", "plausible: persistent local episode"]:
    sub = ctx[ctx.category == cat].head(2)
    pick += [(cat, r) for _, r in sub.iterrows()]
fig, axes = plt.subplots(2, 3, figsize=(10.5, 5.0)); axes = axes.ravel()
for ax, (cat, r) in zip(axes, pick):
    w = df[(df.date >= r.date - pd.Timedelta(days=12)) & (df.date <= r.date + pd.Timedelta(days=12))]
    near = w[(haversine_km(r.id and coords.loc[r.id, "latitude"], coords.loc[r.id, "longitude"], w.latitude, w.longitude) <= SPIKE_NEIGH_KM) & (w.id != r.id)]
    ax.scatter(near.date, near.target, s=7, color="#9aa7b4", label="stations < 60 km")
    own = w[w.id == r.id]; ax.plot(own.date, own.target, "-o", ms=3, lw=.8, color="#1f4e79", label=r.sensor_name)
    ax.scatter([r.date], [r.target], s=40, color="#c0504d", zorder=5); ax.set_yscale("log"); ax.set_title(f"{cat.split(': ')[0]} - {r.sensor_name}\n{r.date:%Y-%m-%d}, {r.target:.0f} ug/m3", fontsize=8.5)
    ax.tick_params(axis="x", labelrotation=35, labelsize=7)
axes[0].legend(fontsize=6.5, loc="upper left")
for ax in axes[len(pick):]: ax.axis("off")
fig.tight_layout(); savefig(fig, "fig08_extreme_episodes.png")
# F4 per-station boxplots (selected stations by region, sorted by median)
top = st.sort_values("n", ascending=False).head(30).index
fig, ax = plt.subplots(figsize=(9.2, 3.6))
data = [clean[clean.id == i].target.values for i in top]
bp = ax.boxplot(data, showfliers=False, patch_artist=True, medianprops={"color": "#c0504d"})
for p in bp["boxes"]: p.set_facecolor("#cfe0ee")
ax.set_xticks(range(1, len(top) + 1)); ax.set_xticklabels([f"{i}" for i in top], rotation=90, fontsize=7); ax.set_xlabel("Station id (30 most observed)"); ax.set_ylabel("PM2.5 (ug/m3)")
ax.set_title("Between-station differences (whiskers 1.5 IQR, outliers hidden)"); savefig(fig, "fig09_station_boxplots.png")
# F5 monthly seasonal + yearly drift
fig, ax = plt.subplots(1, 2, figsize=(9.4, 3))
ax[0].plot(mo.index, mo["median"], "-o", color="#1f4e79", label="median"); ax[0].plot(mo.index, mo["mean"], "-o", color="#c0504d", label="mean"); ax[0].set_xlabel("Month"); ax[0].set_ylabel("PM2.5 (ug/m3)"); ax[0].legend(); ax[0].set_title("Seasonal pattern")
ax[1].errorbar(yr.index, yr["median"], yerr=[yr["median"] - yr.q1, yr.q3 - yr["median"]], fmt="-o", color="#1f4e79", capsize=3); ax[1].set_xlabel("Year"); ax[1].set_title("Yearly median and IQR (all stations)")
savefig(fig, "fig10_seasonal_yearly.png")
# F6 target vs predictors (hexbin: AOD, wind speed)
fig, ax = plt.subplots(1, 3, figsize=(9.6, 2.9))
for a, (c_, lab) in zip(ax, [("AOD", "AOD"), ("temperature_celsius", "Temperature (deg C)"), ("pressure_mb", "Pressure (mbar)")]):
    s = clean[(clean[c_].notna()) & (clean.target < 60) & (clean.AOD < 1.5)]
    a.hexbin(s[c_], s.target, gridsize=40, cmap="Blues", mincnt=1, bins="log"); a.set_xlabel(lab); a.set_ylabel("PM2.5")
    rho = clean[["target", c_]].corr(method="spearman").iloc[0, 1]; a.set_title(f"Spearman rho = {rho:.2f}")
savefig(fig, "fig11_target_vs_predictors.png")
print(json.dumps({k: v for k, v in O.items()}, indent=1, default=str)[:6000])
print(cmp.to_string()); print(ctx.head(18)[["date","sensor_name","target","n_neigh_60km","neigh_median","n_neigh_gt_50","prev_obs","next_obs","n_methods","category"]].to_string())
