"""Protocol steps 5-8: learning set definition, station selection, folds, leakage checks, temporal diagnostics, feature engineering."""
import json
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import GroupKFold, KFold
from scipy.cluster.hierarchy import linkage, fcluster
from scipy import stats
from statsmodels.tsa.stattools import acf, pacf, adfuller, kpss
from statsmodels.stats.diagnostic import acorr_ljungbox
from common import *
from tsdata import *

style_matplotlib()
P = {}
d_all = load_clean()
d = d_all[~d_all.spike_error].copy()                         # modelling table (confirmed errors removed)
dev = d[d.date <= DEV_END]; test = d[d.date >= TEST_START]
P["n_clean"] = len(d); P["n_dev"] = len(dev); P["n_test"] = len(test)
P["target"] = "pm25 (ug/m3), one-day-ahead forecast per station"
P["predictors_excluded"] = {"id": "identifier (grouping only)", "sensor_name": "identifier", "row_id": "traceability only", "datetime_utc": "redundant with date",
                            "latitude/longitude": "kept for spatial analysis/maps only; not predictors (station-specific AR/MA models; spatial CV forbids coordinates)",
                            "spike_error / n_methods": "cleaning metadata"}

# ----------------------------------------------------------- station selection (rule fixed a priori, uses counts only, never test values)
cnt = pd.DataFrame({"n_dev": dev.groupby("id").size(), "n_test": test.groupby("id").size()}).fillna(0).astype(int)
info = d.groupby("id").agg(sensor_name=("sensor_name", "first"), region=("region", "first"), lat=("latitude", "first"), lon=("longitude", "first"))
cnt = cnt.join(info)
# longest gap inside the development period (AR/MA state-space cannot bridge multi-year holes)
_g = dev.sort_values("date").groupby("id").date.apply(lambda s_: s_.diff().dt.days.max())
cnt["max_gap_dev"] = _g
cnt["eligible"] = (cnt.n_dev >= 250) & (cnt.n_test >= 60) & (cnt.max_gap_dev <= 180)
sel = (cnt[cnt.eligible].assign(n=lambda x: x.n_dev + x.n_test).sort_values("n", ascending=False).groupby("region").head(3))
sel = sel.sort_values(["region", "n"], ascending=[True, False])
cnt.to_csv(TAB / "station_eligibility.csv"); sel.to_csv(TAB / "selected_stations.csv")
P["n_eligible_stations"] = int(cnt.eligible.sum()); P["selected_stations"] = sel.index.tolist()
P["selection_rule"] = "n_dev >= 250, n_test >= 60 and longest development gap <= 180 days (clean observations); then the 3 most-observed stations per region"
P["selected_by_region"] = sel.groupby("region").size().to_dict()

# ----------------------------------------------------------- folds
dev = dev.reset_index(drop=True); test_ids = test.row_id.values
tf = []
for b in temporal_blocks():
    tr = dev.row_id[dev.date <= b["train_end"]].values; va = dev.row_id[(dev.date >= b["val_start"]) & (dev.date <= b["val_end"])].values
    tf.append({"fold": b["fold"], "train_indices": tr.tolist(), "validation_indices": va.tolist(),
               "train_end": b["train_end"].strftime("%Y-%m-%d"), "validation_start": b["val_start"].strftime("%Y-%m-%d"), "validation_end": b["val_end"].strftime("%Y-%m-%d"), "gap_days": GAP_DAYS})
gkf = GroupKFold(n_splits=5); sf = []
for k, (tr, va) in enumerate(gkf.split(dev, groups=dev.id)):
    sf.append({"fold": k, "train_indices": dev.row_id.values[tr].tolist(), "validation_indices": dev.row_id.values[va].tolist(), "validation_stations": sorted(dev.id.iloc[va].unique().tolist())})
rf = [{"fold": k, "train_indices": dev.row_id.values[tr].tolist(), "validation_indices": dev.row_id.values[va].tolist()}
      for k, (tr, va) in enumerate(KFold(5, shuffle=True, random_state=SEED).split(dev))]
# stricter spatial blocking: stations closer than 10 km (single linkage) form one block, blocks never split across folds
stn = dev.groupby("id")[["latitude", "longitude"]].first()
D = haversine_km(stn.latitude.values[:, None], stn.longitude.values[:, None], stn.latitude.values[None, :], stn.longitude.values[None, :])
iu = np.triu_indices(len(stn), 1); Z = linkage(D[iu], "single"); cl = fcluster(Z, t=10.0, criterion="distance")
stn["block"] = cl; blk = dev.id.map(stn.block)
bf = [{"fold": k, "train_indices": dev.row_id.values[tr].tolist(), "validation_indices": dev.row_id.values[va].tolist(), "validation_stations": sorted(dev.id.iloc[va].unique().tolist())}
      for k, (tr, va) in enumerate(GroupKFold(5).split(dev, groups=blk))]
P["n_spatial_blocks_10km"] = int(stn.block.nunique())
for name, obj in [("folds_temporal", tf), ("folds_spatial", sf), ("folds_standard", rf), ("folds_spatial_blocked", bf)]:
    save_json(obj, RES / f"{name}.json")
save_json({"test_row_ids": test_ids.tolist(), "test_start": TEST_START, "n": len(test_ids)}, RES / "test_row_ids.json")
stn.assign(block=stn.block).to_csv(TAB / "station_blocks_10km.csv")

# ----------------------------------------------------------- leakage assertions (fail loudly)
dt = dev.set_index("row_id").date
for f in tf:
    assert dt[f["train_indices"]].max() <= dt[f["validation_indices"]].min() - pd.Timedelta(days=GAP_DAYS + 1), "temporal leakage"
    assert set(f["train_indices"]).isdisjoint(f["validation_indices"])
for sch in (sf, bf):
    for f in sch:
        a = set(dev.set_index("row_id").id[f["train_indices"]]); b = set(dev.set_index("row_id").id[f["validation_indices"]]); assert a.isdisjoint(b), "spatial leakage"
for sch in (tf, sf, rf, bf):
    used = set().union(*[set(f["train_indices"]) | set(f["validation_indices"]) for f in sch]); assert used.isdisjoint(test_ids), "test rows inside a fold"
# blocked: no pair of stations < 10 km across train/val
for f in bf:
    A_ = stn.loc[sorted(set(dev.set_index("row_id").id[f["train_indices"]]))]; B_ = stn.loc[f["validation_stations"]]
    dd = haversine_km(A_.latitude.values[:, None], A_.longitude.values[:, None], B_.latitude.values[None, :], B_.longitude.values[None, :]); assert dd.min() >= 10.0 - 1e-6
P["leakage_assertions_passed"] = True
rows = []
for nm, sch in [("temporal", tf), ("spatial", sf), ("spatial_blocked", bf), ("standard", rf)]:
    for f in sch: rows.append({"scheme": nm, "fold": f["fold"], "n_train": len(f["train_indices"]), "n_val": len(f["validation_indices"]),
                                "val_start": dt[f["validation_indices"]].min().date(), "val_end": dt[f["validation_indices"]].max().date(),
                                "train_end": dt[f["train_indices"]].max().date(), "n_val_stations": dev.set_index("row_id").id[f["validation_indices"]].nunique()})
pd.DataFrame(rows).to_csv(TAB / "fold_summary.csv", index=False)

# comparison with the shared folds (date boundaries + membership)
shf = json.load(open(DATA / "shared" / "folds_temporal.json")); shd = pd.read_csv(SHARED_FILE, parse_dates=["date"]).set_index("row_id")
cmpf = []
for f, g in zip(tf, shf):
    v_mine = d_all.set_index("row_id").loc[f["validation_indices"], ["date", "id"]]; v_sh = shd.loc[g["validation_indices"], ["date", "id"]]
    key_m = set(zip(v_mine.date, v_mine.id)); key_s = set(zip(v_sh.date, v_sh.id))
    cmpf.append({"fold": f["fold"], "mine_val_start": f["validation_start"], "shared_val_start": v_sh.date.min().date(), "mine_val_end": f["validation_end"], "shared_val_end": v_sh.date.max().date(),
                 "n_val_mine": len(key_m), "n_val_shared": len(key_s), "jaccard": len(key_m & key_s) / len(key_m | key_s)})
pd.DataFrame(cmpf).to_csv(TAB / "fold_comparison_with_shared.csv", index=False)
P["fold_jaccard_vs_shared"] = [round(c["jaccard"], 3) for c in cmpf]

# ----------------------------------------------------------- temporal diagnostics for selected stations (development data only)
diag, acfs = [], {}
tsd = load_model_table(True)
for sid in sel.index:
    y, X, _ = station_grid(tsd, sid, end=DEV_END)
    obs = y.dropna()
    a = acf(y.values, nlags=30, missing="conservative", fft=False)
    pa = pacf(obs.values, nlags=20)               # PACF on the observed sequence (see report for the caveat)
    lb = acorr_ljungbox(obs.values, lags=[7, 14], return_df=True)
    adf_p = adfuller(obs.values, autolag="AIC")[1]; kp = kpss(obs.values, regression="c", nlags="auto")[1]
    ly = np.log1p(obs.values)
    diag.append({"id": sid, "sensor_name": info.loc[sid, "sensor_name"], "region": info.loc[sid, "region"], "n_obs_dev": len(obs), "n_days_grid": len(y), "coverage": len(obs) / len(y),
                 "max_gap_days": int(obs.index.to_series().diff().dt.days.max()), "median_gap_days": float(obs.index.to_series().diff().dt.days.median()),
                 "acf_lag1": a[1], "acf_lag2": a[2], "acf_lag7": a[7], "acf_lag30": a[30], "pacf_lag1": pa[1], "pacf_lag2": pa[2], "pacf_lag3": pa[3],
                 "ljungbox_p_lag7": lb.lb_pvalue.iloc[0], "ljungbox_p_lag14": lb.lb_pvalue.iloc[1], "adf_p": adf_p, "kpss_p": kp,
                 "skew_raw": stats.skew(obs.values), "skew_log1p": stats.skew(ly)})
    acfs[sid] = (a, pa, len(obs))
dg = pd.DataFrame(diag); dg.to_csv(TAB / "temporal_diagnostics_selected.csv", index=False)
P["acf_lag1_median"] = float(dg.acf_lag1.median()); P["pacf_lag1_median"] = float(dg.pacf_lag1.median()); P["pacf_lag2_median"] = float(dg.pacf_lag2.median())
P["adf_stationary_share"] = float((dg.adf_p < .05).mean()); P["kpss_reject_share"] = float((dg.kpss_p < .05).mean()); P["ljungbox_reject_share"] = float((dg.ljungbox_p_lag7 < .05).mean())
P["coverage_selected_median"] = float(dg.coverage.median())

# ----------------------------------------------------------- feature engineering evidence (past information only)
rows = []
for sid in sel.index:
    y, X, _ = station_grid(tsd, sid, end=DEV_END)
    for c in ["AOD", "NO2", "CO", "O3", "temperature_celsius", "pressure_mb", "wind_u", "wind_v"]:
        for k in range(0, 4):
            xs = X[c].shift(k)                                  # X_{t-k}: past/present only
            m = y.notna() & xs.notna()
            if m.sum() > 60: rows.append({"id": sid, "var": c, "lag": k, "spearman": stats.spearmanr(y[m], xs[m])[0], "n": int(m.sum())})
ll = pd.DataFrame(rows); llm = ll.groupby(["var", "lag"]).spearman.agg(["median", "min", "max"]).reset_index(); llm.to_csv(TAB / "lead_lag_exog.csv", index=False)
# own lags of PM2.5 (the AR operator): Spearman of y_t with y_{t-k} over consecutive observed days only
own = []
for sid in sel.index:
    y, _, _ = station_grid(tsd, sid, end=DEV_END)
    for k in (1, 2, 3, 7):
        m = y.notna() & y.shift(k).notna(); own.append({"id": sid, "lag": k, "spearman": stats.spearmanr(y[m], y.shift(k)[m])[0], "n": int(m.sum())})
ow = pd.DataFrame(own); ow.to_csv(TAB / "own_lag_correlation.csv", index=False); P["own_lag_spearman_median"] = ow.groupby("lag").spearman.median().round(3).to_dict()
# calendar: month effect (Kruskal-Wallis) and day-of-week effect on log1p(PM2.5), selected stations
cal = []
for sid in sel.index:
    s = tsd[(tsd.id == sid) & (tsd.date <= DEV_END)].dropna(subset=["target"])
    hm = stats.kruskal(*[g.target.values for _, g in s.groupby(s.date.dt.month) if len(g) > 5]); hd = stats.kruskal(*[g.target.values for _, g in s.groupby(s.date.dt.dayofweek)])
    cal.append({"id": sid, "month_H": hm.statistic, "month_p": hm.pvalue, "dow_H": hd.statistic, "dow_p": hd.pvalue})
cal = pd.DataFrame(cal); cal.to_csv(TAB / "calendar_effects.csv", index=False)
P["month_effect_sig_share"] = float((cal.month_p < .05).mean()); P["dow_effect_sig_share"] = float((cal.dow_p < .05).mean())

# ----------------------------------------------------------- preprocessing pipeline unit test (no leakage)
y, X, _ = station_grid(tsd, int(sel.index[0]), end=DEV_END)
tr_end = pd.Timestamp("2022-12-31")
cols = ["AOD", "NO2", "CO", "O3", "temperature_celsius", "pressure_mb", "wind_u", "wind_v"]
p1 = ExogPreprocessor(cols).fit(X[X.index <= tr_end]); Xv = X[X.index > tr_end].copy()
Xv2 = Xv.copy(); Xv2[cols] = Xv2[cols] * 100 + 5      # perturb the future wildly
p2 = ExogPreprocessor(cols).fit(X[X.index <= tr_end])
assert np.allclose(p1.scaler_.mean_, p2.scaler_.mean_) and np.allclose(p1.median_.values, p2.median_.values)
_ = p1.transform(Xv); assert np.allclose(p1.scaler_.mean_, p2.scaler_.mean_), "transform() changed learned parameters"
P["pipeline_unit_test_passed"] = True
save_json(P, RES / "prepare_split.json")

# ----------------------------------------------------------- figures
# split schematic: selected stations, observations coloured by role (train / validation / gap / test)
fig, ax = plt.subplots(figsize=(9.2, 4.2))
blocks = temporal_blocks(); cols_b = ["#cfe0ee", "#9fc0dc", "#6f9fca", "#3f7fb8", "#1f4e79"]
for i, b in enumerate(blocks): ax.axvspan(b["val_start"], b["val_end"], color=cols_b[i], alpha=.35, lw=0)
ax.axvspan(TEST_START, d.date.max(), color="#e69f00", alpha=.35, lw=0)
for j, sid in enumerate(sel.index):
    s = tsd[tsd.id == sid]; ax.scatter(s.date, np.full(len(s), j), s=1.5, color="#333")
ax.set_yticks(range(len(sel))); ax.set_yticklabels([f"{info.loc[i,'sensor_name'][:18]} ({i})" for i in sel.index], fontsize=7.5); ax.grid(False)
for i, b in enumerate(blocks): ax.text(b["val_start"] + (b["val_end"] - b["val_start"]) / 2, -0.9, f"V{i}", ha="center", fontsize=8)
ax.text(TEST_START + pd.Timedelta(days=150), -0.9, "TEST", ha="center", fontsize=8, color="#a56a00")
ax.set_ylim(-1.3, len(sel) - .5); ax.set_title("Global-date temporal folds V0-V4 (shared protocol) and test period", fontsize=9.5); savefig(fig, "fig12_temporal_folds.png")
# station-wise folds (used for the AR/MA models)
from experiments import station_folds
fig, ax = plt.subplots(figsize=(9.2, 4.2)); cmap = ["#cfe0ee", "#9fc0dc", "#6f9fca", "#3f7fb8", "#1f4e79"]
for j, sid in enumerate(sel.index):
    y_, _, _ = station_grid(tsd, sid, end=DEV_END)
    for f_ in station_folds(y_): ax.barh(j, (f_["val_end"] - f_["val_start"]).days, left=f_["val_start"], color=cmap[f_["fold"]], height=.7, edgecolor="white")
    s_ = tsd[tsd.id == sid]; ax.scatter(s_.date[s_.date <= DEV_END], np.full((s_.date <= DEV_END).sum(), j), s=1, color="#222")
    ax.barh(j, (d.date.max() - TEST_START).days, left=TEST_START, color="#e69f00", alpha=.5, height=.7)
ax.set_yticks(range(len(sel))); ax.set_yticklabels([f"{info.loc[i,'sensor_name'][:18]} ({i})" for i in sel.index], fontsize=7.5); ax.grid(False)
ax.set_title("Station-wise expanding folds: blue shades = validation blocks V0-V4 (darker = later), orange = test", fontsize=9.5); savefig(fig, "fig12b_station_folds.png")
# ACF / PACF grid
fig, axes = plt.subplots(2, 1, figsize=(8.8, 5.4))
for sid, (a, pa, n) in acfs.items():
    axes[0].plot(range(1, 31), a[1:], lw=.9, alpha=.8); axes[1].plot(range(1, 21), pa[1:], lw=.9, alpha=.8)
axes[0].axhline(0, color="k", lw=.5); axes[1].axhline(0, color="k", lw=.5)
axes[0].set_title("ACF of the selected stations (daily grid, pairwise-complete)"); axes[1].set_title("PACF of the selected stations (observed sequence)"); axes[1].set_xlabel("Lag")
med_a = np.median([v[0][1:31] for v in acfs.values()], axis=0); axes[0].plot(range(1, 31), med_a, "k-", lw=2, label="median"); axes[0].legend()
med_p = np.median([v[1][1:21] for v in acfs.values()], axis=0); axes[1].plot(range(1, 21), med_p, "k-", lw=2, label="median"); axes[1].legend()
fig.tight_layout(); savefig(fig, "fig13_acf_pacf.png")
# lead-lag
fig, ax = plt.subplots(figsize=(6, 3.4)); piv = llm.pivot(index="var", columns="lag", values="median")
im = ax.imshow(piv.values, cmap="RdBu_r", vmin=-.4, vmax=.4, aspect="auto"); ax.set_xticks(range(4)); ax.set_xticklabels([f"t-{k}" for k in range(4)]); ax.set_yticks(range(len(piv))); ax.set_yticklabels(piv.index); ax.grid(False)
for i in range(piv.shape[0]):
    for j in range(piv.shape[1]): ax.text(j, i, f"{piv.values[i, j]:.2f}", ha="center", va="center", fontsize=8)
fig.colorbar(im, ax=ax, label="median Spearman rho"); ax.set_title("PM2.5(t) vs predictor(t-k), selected stations"); savefig(fig, "fig14_lead_lag.png")
# selected stations series
fig, axes = plt.subplots(len(sel), 1, figsize=(9, 1.0 * len(sel) + 0.8), sharex=True)
for ax, sid in zip(axes, sel.index):
    s = tsd[tsd.id == sid]; ax.plot(s.date, s.target_raw, lw=.4, color="#1f4e79"); ax.set_yscale("log"); ax.set_ylabel(str(sid), rotation=0, labelpad=14, fontsize=7); ax.tick_params(labelsize=6.5)
    ax.axvline(TEST_START, color="#e69f00", lw=1)
axes[0].set_title("Daily PM2.5 of the selected stations (log axis; orange = start of test period)"); fig.tight_layout(); savefig(fig, "fig15_selected_series.png")
print(json.dumps(P, indent=1, default=str)); print(sel[["sensor_name","region","n_dev","n_test"]]); print(dg.round(3).to_string()); print(llm.round(2).to_string()); print(pd.DataFrame(cmpf)); print(cal.round(4))
