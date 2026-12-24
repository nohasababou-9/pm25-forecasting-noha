"""Generate LaTeX macros and tables from the result files so that no number in the reports is typed by hand."""
import json, shutil
import numpy as np, pandas as pd
from common import *

OUT = ROOT / "report" / "generated"; OUT.mkdir(parents=True, exist_ok=True)
(ROOT / "report" / "figures").mkdir(exist_ok=True)
for f in FIG.glob("*.png"): shutil.copy(f, ROOT / "report" / "figures" / f.name)
A = json.load(open(RES / "audit.json")); O = json.load(open(RES / "outliers_coherence.json")); Pp = json.load(open(RES / "prepare_split.json"))
SUM = pd.read_csv(RES / "results_summary.csv"); COMP = pd.read_csv(RES / "comparisons.csv"); AB = pd.read_csv(RES / "ablation.csv"); VS = pd.read_csv(RES / "validation_scheme_comparison.csv")
HP = pd.read_csv(RES / "hyperparameters.csv"); ROB = pd.read_csv(TAB / "hyperparameter_robustness.csv")
RS = pd.read_csv(TAB / "ranking_stability_summary.csv"); SEL = pd.read_csv(TAB / "selected_stations.csv"); FS = pd.read_csv(TAB / "fold_summary.csv"); FC = pd.read_csv(TAB / "fold_comparison_with_shared.csv")
ZS = pd.read_csv(RES / "robustness_training_size.csv"); PI = pd.read_csv(TAB / "permutation_importance_summary.csv"); DG = pd.read_csv(TAB / "temporal_diagnostics_selected.csv")
MODELS = ["AR", "MA", "ARMA", "ARIMA", "Persistence", "TrainMean"]; FAM = MODELS[:4]
def n(x, d=0): return f"{x:,.{d}f}".replace(",", "{,}")
def f2(x, d=2): return f"{x:.{d}f}"
def pval(p): return "<0.001" if p < 0.001 else f"{p:.3f}"
M = {}
def m(k, v): M[k] = v

m("nRaw", n(A["n_rows"])); m("nStationsRaw", A["n_stations_id"]); m("nNames", A["n_station_names"]); m("dateMin", A["date_min"]); m("dateMax", A["date_max"])
m("nInvalid", n(O["removed_le_0"] + O["removed_ge_500"])); m("nLeZero", n(O["removed_le_0"])); m("nEqZero", n(A["target_eq_0"])); m("nGeFiveHundred", n(O["removed_ge_500"]))
m("nAfterSentinel", n(O["n_after_sentinels"])); m("nLowObsStations", O["stations_removed_low_obs"].__len__()); m("nLowObsRows", n(O["rows_removed_low_obs"]))
m("nAfterStation", n(O["n_after_station_filter"])); m("nStationsKept", O["n_stations_kept"]); m("nErrors", O["n_confirmed_errors"]); m("nFinal", n(O["n_final_rows_excluding_errors"]))
m("covMedian", f2(A["coverage_median"] * 100, 0)); m("nCompleteStations", A["daily_complete_stations"]); m("nCloseStations", A["stations_closer_than_5km"]); m("nnMedian", f2(A["nn_distance_km_median"], 1))
m("sharedGridRows", n(A["rows_sharing_identical_gridcell_weather"])); m("firstNOtwo", A["first_date_with_NO2"]); m("nTwoIdNames", A["names_shared_by_two_ids"])
m("nGtHundred", O["n_target_gt_100"]); m("nKeptGtHundred", O["kept_extremes_gt_100"]); m("iqrFence", f2(O["iqr_global_upper_fence_ugm3"], 1)); m("nFlagTwo", n(O["n_flagged_by_ge2_methods"])); m("nFlagFour", n(O["n_flagged_by_ge4_methods"]))
m("skewFinal", f2(O["skew_final"], 1)); m("kurtFinal", f2(O["kurt_final"], 0)); m("medianTarget", f2(O["target_summary_final"]["50%"], 1)); m("meanTarget", f2(O["target_summary_final"]["mean"], 1)); m("shareGtTwentyFive", f2(O["share_gt25_final"] * 100, 1))
m("iccBetween", f2(O["icc_log_between_station_share"] * 100, 0)); m("nDev", n(Pp["n_dev"])); m("nTest", n(Pp["n_test"])); m("nEligible", Pp["n_eligible_stations"]); m("nSelected", len(Pp["selected_stations"]))
m("nBlocks", Pp["n_spatial_blocks_10km"]); m("acfOne", f2(Pp["acf_lag1_median"])); m("pacfOne", f2(Pp["pacf_lag1_median"])); m("pacfTwo", f2(Pp["pacf_lag2_median"])); m("covSel", f2(Pp["coverage_selected_median"] * 100, 0))
m("adfShare", f2(Pp["adf_stationary_share"] * 100, 0)); m("kpssShare", f2(Pp["kpss_reject_share"] * 100, 0)); m("lbShare", f2(Pp["ljungbox_reject_share"] * 100, 0)); m("monthSig", f2(Pp["month_effect_sig_share"] * 100, 0)); m("dowSig", f2(Pp["dow_effect_sig_share"] * 100, 0))
m("ownLagOne", f2(Pp["own_lag_spearman_median"]["1"])); m("ownLagSeven", f2(Pp["own_lag_spearman_median"]["7"])); m("jaccardMin", f2(min(Pp["fold_jaccard_vs_shared"]), 3))
sv = SUM.set_index(["scheme", "model"])
if FINAL:
    TP = pd.read_csv(TAB / "test_pooled_metrics.csv"); TS = pd.read_csv(TAB / "test_per_station_metrics.csv"); LE = pd.read_csv(TAB / "local_explanations_test.csv")
for mo in MODELS:
    t = sv.loc[("temporal_station", mo)]; m(f"cv{mo}", f2(t.RMSE_mean_over_folds)); m(f"cvSd{mo}", f2(t.RMSE_sd_over_folds))
    if not FINAL: continue
    p = TP.set_index("model").loc[mo]; m(f"te{mo}", f2(p.RMSE)); m(f"teR{mo}", f2(p.R2)); m(f"teMAE{mo}", f2(p.MAE)); m(f"teLo{mo}", f2(p.RMSE_ci95_low)); m(f"teHi{mo}", f2(p.RMSE_ci95_high)); m(f"teSkill{mo}", f2(p.skill_vs_persistence_pct, 1))
best_cv = SUM[(SUM.scheme == "temporal_station") & SUM.model.isin(FAM)].sort_values("RMSE_mean_over_folds").model.iloc[0]; m("bestCV", best_cv)
if FINAL:
    m("nWorseMean", f2(TP.set_index("model").loc["TrainMean"].skill_vs_persistence_pct, 1))
    tsd = TS.pivot(index="station", columns="model", values="R2"); m("medRtwoARIMA", f2(tsd["ARIMA"].median())); m("medRtwoARMA", f2(tsd["ARMA"].median()))
    rm = TS.pivot(index="station", columns="model", values="RMSE"); m("nStationsBeatPers", int((rm["ARIMA"] < rm["Persistence"]).sum())); m("nStationsBeatMean", int((rm["ARIMA"] < rm["TrainMean"]).sum()))
a = AB.set_index("variant")
m("abNoSpike", f2(a.loc["ARMA trained WITHOUT spike treatment", "delta_RMSE_mean"])); m("abNoSpikeLo", f2(a.loc["ARMA trained WITHOUT spike treatment", "delta_RMSE_ci95_low"])); m("abNoSpikeHi", f2(a.loc["ARMA trained WITHOUT spike treatment", "delta_RMSE_ci95_high"]))
m("abLog", f2(a.loc["ARMA on log1p(PM2.5) (scored on original scale)", "delta_RMSE_mean"])); m("abConst", f2(a.loc["No dynamics (constant mean)", "delta_RMSE_mean"])); m("abConstLo", f2(a.loc["No dynamics (constant mean)", "delta_RMSE_ci95_low"])); m("abConstHi", f2(a.loc["No dynamics (constant mean)", "delta_RMSE_ci95_high"]))
x = AB[(AB.axis == "exogenous_vs_arma") & (AB.variant == "ARMAX lag1: full")].iloc[0]; m("abExoMean", f2(x.delta_RMSE_mean)); m("abExoMed", f2(x.delta_RMSE_median)); m("abExoLate", f2(x.delta_RMSE_mean_folds_2to4))
x = AB[(AB.axis == "exogenous_vs_arma") & (AB.variant == "ARMAX lag1: without Calendar")].iloc[0]; m("abExoNoCalMed", f2(x.delta_RMSE_median)); m("abExoNoCalLate", f2(x.delta_RMSE_mean_folds_2to4))
v = VS.set_index("model"); m("gapMedARIMA", f2(v.loc["ARIMA", "median_gap_random_minus_temporal_RMSE"])); m("gapMeanARIMA", f2(v.loc["ARIMA", "gap_random_minus_temporal_RMSE"])); m("gapPers", f2(v.loc["Persistence", "median_gap_random_minus_temporal_RMSE"]))
m("spARIMA", f2(v.loc["ARIMA", "RMSE_spatial_all80"])); m("spPers", f2(v.loc["Persistence", "RMSE_spatial_all80"])); m("spMean", f2(v.loc["TrainMean", "RMSE_spatial_all80"])); m("spBlkARIMA", f2(v.loc["ARIMA", "RMSE_spatial_blocked_selected10"])); m("spSelARIMA", f2(v.loc["ARIMA", "RMSE_spatial_selected10"]))
rs = RS.set_index(["comparison", "model"]); m("stabFoldsMed", f2(rs.loc[("across folds (same station)", "ARMAX lag1 (permutation)"), "rho_median"])); m("stabModelsMed", f2(rs.loc[("across models (lag1 vs lag0)", "ARMAX"), "rho_median"]))
m("robShareARMA", f2(ROB.set_index("family").loc["ARMA", "share_stable"] * 100, 0)); m("robShareARIMA", f2(ROB.set_index("family").loc["ARIMA", "share_stable"] * 100, 0))
pl = ZS.groupby("model").plateau_fraction.first(); m("plateauFrac", f2(pl.max() * 100, 0))
for k, vv in M.items(): pass
with open(OUT / "macros.tex", "w") as f:
    for k, vv in M.items(): f.write("\\newcommand{\\" + k + "}{" + str(vv) + "}\n")

def tab(df, name, colfmt=None, fmt=None):
    s = df.to_latex(index=False, escape=False, column_format=colfmt, float_format=(fmt or (lambda x: f"{x:.2f}")), na_rep="--")
    s = s.replace("\\toprule", "\\toprule").replace("_", "\\_") if False else s
    (OUT / f"{name}.tex").write_text(s)
def esc(s): return str(s).replace("_", "\\_").replace("&", "\\&").replace("%", "\\%")

# cleaning flow
tab(pd.DataFrame({"Stage": ["Raw file", "after removing PM2.5 $\\le 0$ or $\\ge 500$", f"after removing stations with $<{MIN_OBS_STATION}$ valid days", "after treating isolated spikes (set to missing)"],
                  "Rows": [n(O["n_raw"]), n(O["n_after_sentinels"]), n(O["n_after_station_filter"]), n(O["n_final_rows_excluding_errors"])],
                  "Stations": [A["n_stations_id"], A["n_stations_id"] - 0, O["n_stations_kept"], O["n_stations_kept"]]}), "tab_cleaning", "lrr")
cm = pd.read_csv(TAB / "outlier_method_counts.csv"); cm["pct"] = cm.pct.map(lambda x: f"{x:.2f}"); cm["method"] = cm.method.map(lambda t: t.replace("%", "\\%").replace("|z|", "$|z|$").replace(">3", "$>3$"))
tab(cm.rename(columns={"method": "Method", "n_flagged": "Flagged", "pct": "\\%", "n_flagged_high_side": "High side", "n_flagged_gt_100ugm3": "$>100$"}), "tab_outlier_methods", "lrrrr")
ec = pd.Series(O["extreme_categories"]).rename_axis("Category").reset_index(name="Rows"); ec["Category"] = ec.Category.map(esc); tab(ec, "tab_extremes", "lr")
sel = SEL[["id", "sensor_name", "region", "n_dev", "n_test", "max_gap_dev"]].copy(); sel["sensor_name"] = sel.sensor_name.map(esc); sel.columns = ["Id", "Station", "Region", "$n_{dev}$", "$n_{test}$", "Max gap (d)"]
tab(sel, "tab_selected", "rllrrr", lambda x: f"{x:.0f}")
fc = FC.copy(); fc["jaccard"] = fc.jaccard.map(lambda x: f"{x:.3f}"); fc = fc[["fold", "mine_val_start", "shared_val_start", "mine_val_end", "shared_val_end", "n_val_mine", "n_val_shared", "jaccard"]]
fc.columns = ["Fold", "Start (mine)", "Start (shared)", "End (mine)", "End (shared)", "$n$ mine", "$n$ shared", "Jaccard"]; tab(fc, "tab_fold_shared", "rllllrrr")
fs = FS[FS.scheme.isin(["temporal", "spatial", "spatial_blocked", "standard"])].copy(); fs = fs.groupby("scheme").agg(folds=("fold", "size"), train_min=("n_train", "min"), train_max=("n_train", "max"), val_min=("n_val", "min"), val_max=("n_val", "max"), stations=("n_val_stations", "median")).reset_index()
fs["scheme"] = fs.scheme.map(esc); fs.columns = ["Scheme", "Folds", "Train min", "Train max", "Val min", "Val max", "Val stations (median)"]; tab(fs, "tab_folds", "lrrrrrr", lambda x: f"{x:.0f}")
# diagnostics
dg = DG[["id", "n_obs_dev", "coverage", "acf_lag1", "pacf_lag1", "pacf_lag2", "adf_p", "kpss_p", "ljungbox_p_lag7", "skew_raw", "skew_log1p"]].copy(); dg.columns = ["Id", "$n$", "Cov.", "ACF1", "PACF1", "PACF2", "ADF $p$", "KPSS $p$", "LB(7) $p$", "Skew", "Skew log"]
tab(dg, "tab_diag", "rrrrrrrrrrr", lambda x: f"{x:.2f}")
# CV table
s = SUM[SUM.scheme == "temporal_station"].set_index("model").loc[MODELS]
cv = pd.DataFrame({"Model": MODELS, "RMSE (mean $\\pm$ sd over folds)": [f"{r.RMSE_mean_over_folds:.2f} $\\pm$ {r.RMSE_sd_over_folds:.2f}" for r in s.itertuples()],
                   "95\\% CI": [f"[{r.RMSE_ci95_folds_low:.2f}, {r.RMSE_ci95_folds_high:.2f}]" for r in s.itertuples()], "MAE": s.MAE_mean_over_folds.values,
                   "Median $R^2$": s.R2_median_units.values, "Median unit RMSE": s.RMSE_median_units.values}); tab(cv, "tab_cv", "lrrrrr")
rows = []
for sc, lab in [("temporal_station", "Temporal (station-wise)"), ("temporal_global", "Temporal (global dates)"), ("random", "Random K-fold (diagnostic)"), ("spatial", "Spatial GroupKFold (80 st.)"), ("spatial_blocked", "Spatial blocked 10 km")]:
    q = SUM[SUM.scheme == sc].set_index("model"); rows.append([lab] + [f"{q.loc[mo, 'RMSE_median_units']:.2f}" for mo in MODELS])
tab(pd.DataFrame(rows, columns=["Scheme"] + MODELS), "tab_schemes", "lrrrrrr")
if FINAL:
    # test
    t = TP.set_index("model").loc[MODELS]
    te = pd.DataFrame({"Model": MODELS, "RMSE": [f"{r.RMSE:.2f} [{r.RMSE_ci95_low:.2f}, {r.RMSE_ci95_high:.2f}]" for r in t.itertuples()], "MAE": t.MAE.values, "$R^2$": t.R2.values, "MAPE (\\%)": t.MAPE.values, "Skill vs pers. (\\%)": t.skill_vs_persistence_pct.values})
    tab(te, "tab_test", "lrrrrr")
# comparisons (station-fold units, temporal)
c = COMP[(COMP.scheme == "temporal_station") & (COMP.level == "station-fold unit")].copy()
c["Pair"] = c.model_a + " vs " + c.model_b; c["Mean $\\Delta$RMSE [95\\% CI]"] = [f"{r.mean_diff_RMSE:+.2f} [{r.boot_ci95_low:+.2f}, {r.boot_ci95_high:+.2f}]" for r in c.itertuples()]
c["Wilcoxon $p$ (Holm)"] = c.wilcoxon_p_holm.map(pval); c["Perm. $p$ (Holm)"] = c.permutation_p_holm.map(pval); c["$r$"] = c.effect_r.map(lambda x: f"{x:+.2f}")
tab(c[["Pair", "Mean $\\Delta$RMSE [95\\% CI]", "Wilcoxon $p$ (Holm)", "Perm. $p$ (Holm)", "$r$"]], "tab_comparisons", "lrrrr")
cf = COMP[(COMP.scheme == "temporal_station") & (COMP.level == "fold")]; m_min = cf.wilcoxon_p.min()
(OUT / "macros.tex").open("a").write("\\newcommand{\\minFoldP}{" + f"{m_min:.4f}" + "}\n")
# ablation
ab = AB[AB.axis.isin(["feature_group", "lag_structure", "preprocessing", "exogenous_vs_arma"])].copy(); ab = ab[ab.variant.str.contains("lag1") | ~ab.variant.str.contains("lag0")]
ab = ab[ab.delta_RMSE_mean != 0].copy(); ab["Axis"] = ab.axis.str.replace("_", " "); ab["Variant"] = ab.variant.map(esc); ab["vs"] = ab.baseline_for_delta.map(esc)
ab["$\\Delta$RMSE mean [95\\% CI]"] = [f"{r.delta_RMSE_mean:+.2f} [{r.delta_RMSE_ci95_low:+.2f}, {r.delta_RMSE_ci95_high:+.2f}]" for r in ab.itertuples()]
ab["Median $\\Delta$"] = ab.delta_RMSE_median.map(lambda x: f"{x:+.2f}"); ab["Folds 3-5 $\\Delta$"] = ab.delta_RMSE_mean_folds_2to4.map(lambda x: f"{x:+.2f}")
tab(ab[["Axis", "Variant", "$\\Delta$RMSE mean [95\\% CI]", "Median $\\Delta$", "Folds 3-5 $\\Delta$"]], "tab_ablation", "llrrr")
# hyper
orders = pd.read_csv(TAB / "selected_orders_frequency.csv"); to = orders.sort_values("count", ascending=False).groupby("family").head(2).sort_values(["family", "count"], ascending=[True, False]); to["selected_order"] = to.selected_order.map(esc)
to.columns = ["Family", "Order $(p,d,q)$", "Times selected"]; tab(to, "tab_orders", "llr", lambda x: f"{x:.0f}")
r = ROB.copy(); r["verdict"] = r.verdict; r = r[["family", "n", "median_rel_change_neighbours_pct", "share_stable", "median_top3_range", "verdict"]]; r["share_stable"] = r.share_stable.map(lambda x: f"{x * 100:.0f}\\%")
r.columns = ["Family", "$n$", "Median change when $p$ or $q$ moves by 1 (\\%)", "Stable ($\\le5\\%$)", "Median top-3 RMSE range", "Verdict"]; tab(r, "tab_robust", "lrrrrl")
z = ZS.pivot(index="fraction", columns="model", values="median").reset_index(); z["fraction"] = (z.fraction * 100).map(lambda x: f"{x:.0f}\\%"); z.columns = ["Training share"] + list(z.columns[1:]); tab(z, "tab_size", "lrrrr")
# importance + ranking stability + local explanations
pi = PI[PI.model.str.contains("lag1")].sort_values("median", ascending=False).head(8)[["feature", "mean", "median"]]; pi["feature"] = pi.feature.map(esc); pi.columns = ["Feature", "Mean $\\Delta$RMSE", "Median $\\Delta$RMSE"]; tab(pi, "tab_importance", "lrr", lambda x: f"{x:.3f}")
rs2 = RS.copy(); rs2["model"] = rs2.model.map(esc); rs2["comparison"] = rs2.comparison.map(esc); rs2 = rs2[["comparison", "model", "n", "rho_median", "share_rho_gt_0_8", "jaccard_top5_mean"]]
rs2.columns = ["Comparison", "Model", "$n$", "Median $\\rho$", "Share $\\rho>0.8$", "Mean top-5 Jaccard"]; tab(rs2, "tab_stability", "llrrrr", lambda x: f"{x:.2f}")
if FINAL:
    le = LE[LE.model.isin(["ARIMA", "AR", "Persistence", "TrainMean"])][["case", "station", "date", "observed", "model", "prediction", "error", "last_observed_value", "age_of_last_obs_days"]].copy(); le["case"] = le.case.map(esc)
    le.columns = ["Case", "St.", "Date", "Obs.", "Model", "Pred.", "Error", "Last obs.", "Age (d)"]; tab(le, "tab_local", "lrlrlrrrr")
print(open(OUT / "macros.tex").read()[:1500]); print(sorted(p.name for p in OUT.glob("*.tex")))
