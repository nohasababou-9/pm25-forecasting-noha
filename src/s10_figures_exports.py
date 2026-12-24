"""Result figures, test-period tables, Exploratory_temporal.csv and experiments.csv."""
import json, time
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
from common import *
from models import metrics, FAMILIES

style_matplotlib()
rng = np.random.default_rng(SEED)
MODELS = FAMILIES + ["Persistence", "TrainMean"]
COL = {"AR": "#1f4e79", "MA": "#56b4e9", "ARMA": "#2e8b57", "ARIMA": "#c0504d", "Persistence": "#e69f00", "TrainMean": "#888888"}
SUM = pd.read_csv(RES / "results_summary.csv"); F = pd.read_csv(TAB / "fold_level_pooled.csv"); R = pd.read_csv(RES / "results.csv")
sel = pd.read_csv(TAB / "selected_stations.csv", index_col=0)

if FINAL:
    T = pd.read_csv(RES / "test_predictions.csv", parse_dates=["date"])
    # ---- test tables: pooled metrics with bootstrap CI (resampling test days within station blocks of 7 days), monthly RMSE, per-station
    rows = []
    for mo in MODELS:
        d = T[T.model == mo].reset_index(drop=True); m = metrics(d.y, d.pred)
        idx = np.arange(len(d)); blocks = [idx[i:i + 7] for i in range(0, len(idx), 7)]
        bs = []
        for _ in range(1000):
            pick = np.concatenate([blocks[i] for i in rng.integers(0, len(blocks), len(blocks))]); bs.append(metrics(d.y.values[pick], d.pred.values[pick])["RMSE"])
        rows.append({"model": mo, **m, "RMSE_ci95_low": np.percentile(bs, 2.5), "RMSE_ci95_high": np.percentile(bs, 97.5)})
    TP = pd.DataFrame(rows); pers = TP[TP.model == "Persistence"].RMSE.iloc[0]; TP["skill_vs_persistence_pct"] = (1 - TP.RMSE / pers) * 100
    TP.to_csv(TAB / "test_pooled_metrics.csv", index=False)
    T["month"] = T.date.dt.to_period("M").astype(str)
    TM = T.groupby(["model", "month"]).apply(lambda d: pd.Series(metrics(d.y, d.pred))).reset_index(); TM.to_csv(TAB / "test_monthly_metrics.csv", index=False)
    TS = T.groupby(["station", "model"]).apply(lambda d: pd.Series(metrics(d.y, d.pred))).reset_index(); TS.to_csv(TAB / "test_per_station_metrics.csv", index=False)
    # high-concentration subset
    hi = T[T.y > 25].groupby("model").apply(lambda d: pd.Series(metrics(d.y, d.pred))).reset_index(); hi.to_csv(TAB / "test_high_values_gt25.csv", index=False)

# ---- Fig: CV comparison
fig, ax = plt.subplots(1, 2, figsize=(10, 3.4))
s = SUM[SUM.scheme == "temporal_station"].set_index("model").loc[MODELS]
ax[0].bar(range(6), s.RMSE_mean_over_folds, yerr=[s.RMSE_mean_over_folds - s.RMSE_ci95_folds_low, s.RMSE_ci95_folds_high - s.RMSE_mean_over_folds], color=[COL[m] for m in MODELS], capsize=3)
ax[0].set_xticks(range(6)); ax[0].set_xticklabels(MODELS, rotation=25); ax[0].set_ylabel("Pooled RMSE (ug/m3)"); ax[0].set_title("Temporal CV: mean over 5 folds, 95 % bootstrap CI")
pv = R[(R.scheme == "temporal_station") & R.model.isin(MODELS)].pivot_table(index="station", columns="model", values="RMSE", aggfunc="median")[MODELS]
im = ax[1].imshow(pv.values, aspect="auto", cmap="YlOrRd"); ax[1].set_xticks(range(6)); ax[1].set_xticklabels(MODELS, rotation=25); ax[1].set_yticks(range(len(pv))); ax[1].set_yticklabels([f"{i}" for i in pv.index]); ax[1].grid(False)
for i in range(pv.shape[0]):
    for j in range(6): ax[1].text(j, i, f"{pv.values[i, j]:.1f}", ha="center", va="center", fontsize=7)
ax[1].set_title("Median fold RMSE per station"); fig.colorbar(im, ax=ax[1], shrink=.8); savefig(fig, "fig16_cv_comparison.png")

if FINAL:
    # ---- Fig: test results
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.4))
    t = TP.set_index("model").loc[MODELS]
    ax[0].bar(range(6), t.RMSE, yerr=[t.RMSE - t.RMSE_ci95_low, t.RMSE_ci95_high - t.RMSE], color=[COL[m] for m in MODELS], capsize=3); ax[0].set_xticks(range(6)); ax[0].set_xticklabels(MODELS, rotation=25)
    ax[0].set_ylabel("Test RMSE (ug/m3)"); ax[0].set_title("Held-out test 2025-01 to 2026-04 (block-bootstrap 95 % CI)")
    sk = TS.pivot(index="station", columns="model", values="RMSE"); skill = (1 - sk[FAMILIES].div(sk["Persistence"], axis=0)) * 100
    skill.plot(kind="bar", ax=ax[1], color=[COL[m] for m in FAMILIES], width=.8); ax[1].axhline(0, color="k", lw=.7); ax[1].set_ylabel("RMSE skill vs persistence (%)"); ax[1].set_xlabel("Station id"); ax[1].set_title("Per-station skill (positive = better than persistence)"); ax[1].legend(ncol=4, fontsize=7)
    savefig(fig, "fig17_test_results.png")

# ---- Fig: validation scheme optimism
V = pd.read_csv(RES / "validation_scheme_comparison.csv").set_index("model").loc[MODELS]
vm = R[R.model.isin(MODELS)].groupby(["scheme", "model"]).RMSE.median().unstack()
fig, ax = plt.subplots(figsize=(7.4, 3.3)); w = .2
for k, (sc, lab) in enumerate([("temporal_station", "Temporal"), ("random", "Random K-fold"), ("spatial", "Spatial (stations)"), ("spatial_blocked", "Spatial blocked 10 km")]):
    ax.bar(np.arange(6) + (k - 1.5) * w, vm.loc[sc, MODELS], w, label=lab)
ax.set_xticks(range(6)); ax.set_xticklabels(MODELS); ax.set_ylabel("Median unit RMSE (ug/m3)"); ax.legend(ncol=2, fontsize=7.5); ax.set_title("Validation schemes compared (median over station-fold units)"); savefig(fig, "fig18_validation_schemes.png")

# ---- Fig: ablation
A = pd.read_csv(RES / "ablation.csv"); a = A[A.axis.isin(["feature_group", "lag_structure", "preprocessing", "exogenous_vs_arma"])].copy()
a = a[~a.variant.str.contains("lag0") & (a.delta_RMSE_mean != 0)]
a["lab"] = a.variant.str.replace("ARMAX lag1: ", "ARMAX: ", regex=False); a = a.sort_values("delta_RMSE_median")
fig, ax = plt.subplots(figsize=(8.6, 4.2)); y = np.arange(len(a))
ax.barh(y, a.delta_RMSE_median, color=["#2e8b57" if v < 0 else "#c0504d" for v in a.delta_RMSE_median]); ax.errorbar(a.delta_RMSE_mean, y, fmt="D", color="k", ms=3.5, label="mean (CI in table)")
ax.set_yticks(y); ax.set_yticklabels(a.lab, fontsize=7.5); ax.axvline(0, color="k", lw=.7); ax.set_xlabel("Change in RMSE (ug/m3) vs its baseline; bars = median, diamonds = mean"); ax.set_title("Ablation over 50 station-fold units"); ax.legend(loc="lower right", fontsize=7.5)
savefig(fig, "fig19_ablation.png")

if FINAL:
    # ---- Fig: test predictions
    fig, axes = plt.subplots(3, 1, figsize=(9, 6.2))
    for ax, sid in zip(axes, [91, 93, 50]):
        d = T[(T.station == sid)]
        o = d[d.model == "ARIMA"]; ax.plot(o.date, o.y, "o", ms=2.5, color="#333", label="observed")
        for mo in ("ARIMA", "AR", "Persistence"): q = d[d.model == mo]; ax.plot(q.date, q.pred, lw=.9, color=COL[mo], label=mo, alpha=.9)
        ax.set_ylabel("PM2.5"); ax.set_title(f"{sel.loc[sid, 'sensor_name']} (id {sid}), one-day-ahead forecasts on the test period", fontsize=9)
    axes[0].legend(ncol=4, fontsize=7.5); fig.tight_layout(); savefig(fig, "fig20_test_predictions.png")

    # ---- Fig: monthly test RMSE
    fig, ax = plt.subplots(figsize=(8.2, 3)); pm = TM.pivot(index="month", columns="model", values="RMSE")[["ARIMA", "AR", "Persistence", "TrainMean"]]
    pm.plot(ax=ax, marker="o", ms=3, color=[COL[c] for c in pm.columns]); ax.set_ylabel("RMSE"); ax.set_xlabel("Month"); ax.tick_params(axis="x", labelrotation=45); ax.set_title("Monthly test RMSE (pooled stations)"); savefig(fig, "fig21_test_monthly.png")

# ---- Fig: coefficients & importance
pim = pd.read_csv(TAB / "permutation_importance_summary.csv"); pim = pim[pim.model.str.contains("lag1")].sort_values("median")
fig, axs = plt.subplots(1, 2 if FINAL else 1, figsize=(10 if FINAL else 5.5, 3.5), squeeze=False); ax = axs[0]
if FINAL:
    co = pd.read_csv(TAB / "final_arma_coefficients.csv")
    for mo, c in [("ARMA", "#2e8b57")]:
        d = co[co.model == mo]; ax[0].scatter(d.param, d.estimate, color=c, s=12)
        ax[0].errorbar(d.param, d.estimate, yerr=[d.estimate - d.ci_low, d.ci_high - d.estimate], fmt="none", ecolor="#9aa7b4", lw=.6)
    ax[0].axhline(0, color="k", lw=.6); ax[0].set_ylim(-2.5, 2.5); ax[0].set_title("Final ARMA coefficients, 10 stations (95 % CI)"); ax[0].set_ylabel("Estimate"); ax[0].tick_params(axis="x", labelrotation=45)
ax[-1].barh(pim.feature, pim["median"], color="#1f4e79"); ax[-1].set_xlabel("Median RMSE increase when permuted"); ax[-1].set_title("ARMAX (lag-1) permutation importance"); savefig(fig, "fig22_importance.png")

# ---- Fig: training size + hyperparameter orders
z = pd.read_csv(RES / "size_sensitivity_station.csv"); zz = z.groupby(["model", "fraction"]).RMSE.median().unstack(0)
of = pd.read_csv(TAB / "selected_orders_frequency.csv")
fig, ax = plt.subplots(1, 2, figsize=(10, 3.2))
for m in FAMILIES: ax[0].plot(zz.index * 100, zz[m], "-o", ms=3, color=COL[m], label=m)
ax[0].set_xlabel("Share of available training observations (%)"); ax[0].set_ylabel("Median validation RMSE"); ax[0].legend(ncol=2); ax[0].set_title("Training-size sensitivity (last block)")
top = of.sort_values("count", ascending=False).groupby("family").head(3); ax[1].barh([f"{f} {o}" for f, o in zip(top.family, top.selected_order)], top["count"], color=[COL[f] for f in top.family]); ax[1].set_xlabel("Times selected (of 50 station-folds)"); ax[1].set_title("Most frequent AIC-selected orders")
savefig(fig, "fig23_size_orders.png")

# ---- Exploratory_temporal.csv
ts = pd.read_csv(TAB / "timestamp_quality_per_station.csv"); dg = pd.read_csv(TAB / "temporal_diagnostics_selected.csv"); mo_ = pd.read_csv(TAB / "target_by_month.csv"); yr = pd.read_csv(TAB / "target_by_year.csv")
rows = []
def add(sec, key, metric, val): rows.append({"section": sec, "key": key, "metric": metric, "value": val})
for r in ts.itertuples():
    for m in ("n", "median_gap", "max_gap", "coverage", "span_days"): add("timestamp_quality_raw", r.id, m, getattr(r, m))
for r in dg.itertuples():
    for m in dg.columns[4:]: add("diagnostics_selected", r.id, m, getattr(r, m))
for r in mo_.itertuples(): add("seasonal_month", r.month, "median_pm25", r.median); add("seasonal_month", r.month, "share_gt25", r.share_gt25)
for r in yr.itertuples(): add("yearly", r.year, "median_pm25", r.median); add("yearly", r.year, "n", r.n)
om = pd.read_csv(TAB / "observations_per_month.csv")
for r in om.itertuples(): add("observations_per_month", r.month, "n_obs", r.n_obs)
pd.DataFrame(rows).to_csv(RES / "Exploratory_temporal.csv", index=False)

# ---- experiments.csv (run log; timings measured by run_all.py)
env = env_info(); log = RES / "timings.json"; tm = json.load(open(log)) if log.exists() else {}
rows = [{"item": k, "value": str(v)} for k, v in env.items()] + [{"item": f"runtime_s::{k}", "value": round(v, 1)} for k, v in tm.items()]
rows += [{"item": "dev_period", "value": f"<= {DEV_END.date()}"}, {"item": "test_period", "value": f">= {TEST_START.date()} " + ("(evaluated in this run)" if FINAL else "(not evaluated in this run)")}, {"item": "gap_days", "value": GAP_DAYS},
         {"item": "search_budget_per_station_fold", "value": f"{len(__import__('models').GRID)} candidates (limit 50)"}]
pd.DataFrame(rows).to_csv(RES / "experiments.csv", index=False)
if FINAL:
    print(TP.round(3).to_string()); print(hi.round(2).to_string())
