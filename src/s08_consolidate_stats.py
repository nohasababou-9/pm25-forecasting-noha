"""Consolidation: results.csv, results_summary.csv, comparisons.csv (paired tests), validation-scheme optimism gaps, hyperparameters.csv, ablation.csv."""
import itertools, json
import numpy as np, pandas as pd
from scipy import stats
from common import *
from models import metrics, FAMILIES

rng = np.random.default_rng(SEED)
MODELS = FAMILIES + ["Persistence", "TrainMean"]
N_BOOT, N_PERM = 5000, 10000

# ---------------------------------------------------------------- 1. fold-level results.csv
P = pd.read_csv(RES / "cv_predictions.csv"); G = pd.read_csv(RES / "grid_search_cv.csv")
rows = []
for (sc, st, fo, mo, od), d in P.groupby(["scheme", "station", "fold", "model", "order"]):
    rows.append({"scheme": "temporal_station" if sc == "station" else "temporal_global", "station": st, "fold": fo, "model": mo, "order": od, **metrics(d.y, d.pred)})
T = pd.DataFrame(rows)
Gs = G.copy(); Gs["order"] = Gs["order"].astype(str)
timing = Gs.rename(columns={"family": "model", "scheme": "sc"}); timing["scheme"] = np.where(timing.sc == "station", "temporal_station", "temporal_global")
T = T.merge(timing[["scheme", "station", "fold", "model", "order", "fit_time_s", "infer_time_s", "n_params", "aic", "bic"]], on=["scheme", "station", "fold", "model", "order"], how="left")
R = pd.read_csv(RES / "cv_random_station_fold.csv"); S = pd.read_csv(RES / "cv_spatial_station_fold.csv")
Te = pd.DataFrame()
if FINAL:
    Tt = pd.read_csv(RES / "test_predictions.csv"); trows = []
    info = pd.read_csv(RES / "final_models_info.csv")
    for (st, mo, od), d in Tt.groupby(["station", "model", "order"]):
        trows.append({"scheme": "test", "station": st, "fold": 0, "model": mo, "order": od, **metrics(d.y, d.pred)})
    Te = pd.DataFrame(trows).merge(info[["station", "model", "order", "fit_time_s", "infer_time_s", "n_params", "aic", "bic", "serialized_bytes"]], on=["station", "model", "order"], how="left")
ALLR = pd.concat([T, R, S, Te], ignore_index=True)
ALLR.to_csv(RES / "results.csv", index=False)

# pooled fold-level RMSE (n-weighted MSE over stations)
def pooled(df):
    w = df.n; return pd.Series({"RMSE": np.sqrt((w * df.RMSE ** 2).sum() / w.sum()), "MAE": (w * df.MAE).sum() / w.sum(), "n": w.sum()})
F = ALLR.groupby(["scheme", "model", "fold"]).apply(pooled).reset_index()
F.to_csv(TAB / "fold_level_pooled.csv", index=False)

def boot_ci(x, n=N_BOOT):
    x = np.asarray(x, float); x = x[np.isfinite(x)]
    if len(x) < 2: return (np.nan, np.nan)
    b = rng.choice(x, (n, len(x)), replace=True).mean(axis=1); return tuple(np.percentile(b, [2.5, 97.5]))

summ = []
for (sc, mo), d in ALLR.groupby(["scheme", "model"]):
    f = F[(F.scheme == sc) & (F.model == mo)]
    # station-fold units: bootstrap CI of mean RMSE
    lo_u, hi_u = boot_ci(d.RMSE); lo_f, hi_f = boot_ci(f.RMSE)
    summ.append({"scheme": sc, "model": mo, "n_folds": len(f), "n_units": len(d), "RMSE_mean_over_folds": f.RMSE.mean(), "RMSE_sd_over_folds": f.RMSE.std(ddof=1) if len(f) > 1 else np.nan,
                 "RMSE_ci95_folds_low": lo_f, "RMSE_ci95_folds_high": hi_f, "RMSE_mean_units": d.RMSE.mean(), "RMSE_ci95_units_low": lo_u, "RMSE_ci95_units_high": hi_u,
                 "RMSE_median_units": d.RMSE.median(), "MAE_mean_over_folds": f.MAE.mean(), "MAE_sd_over_folds": f.MAE.std(ddof=1) if len(f) > 1 else np.nan,
                 "R2_mean_units": d.R2.mean(), "R2_median_units": d.R2.median(), "MAPE_mean_units": d.MAPE.mean(), "CV_RMSE_over_folds": (f.RMSE.std(ddof=1) / f.RMSE.mean()) if len(f) > 1 else np.nan,
                 "fit_time_s_mean": d.fit_time_s.mean() if "fit_time_s" in d else np.nan, "infer_time_s_mean": d.infer_time_s.mean() if "infer_time_s" in d else np.nan})
SUM = pd.DataFrame(summ); SUM.to_csv(RES / "results_summary.csv", index=False)

# ---------------------------------------------------------------- 2. paired comparisons
def holm(p):
    p = np.asarray(p, float); o = np.argsort(p); m = len(p); adj = np.empty(m); run = 0
    for rank, i in enumerate(o):
        run = max(run, (m - rank) * p[i]); adj[i] = min(1.0, run)
    return adj

def paired(a, b, label):
    d = np.asarray(a) - np.asarray(b); n = len(d)
    out = {"n_pairs": n, "mean_diff_RMSE": d.mean(), "median_diff_RMSE": np.median(d)}
    lo, hi = boot_ci(d); out.update({"boot_ci95_low": lo, "boot_ci95_high": hi})
    nz = d[d != 0]
    if len(nz) >= 1:
        try:
            w = stats.wilcoxon(a, b, zero_method="wilcox", alternative="two-sided"); out["wilcoxon_p"] = w.pvalue
            z = stats.norm.isf(w.pvalue / 2) if w.pvalue < 1 else 0.0; out["effect_r"] = z / np.sqrt(n) * np.sign(d.mean())      # r = Z / sqrt(N), sign: + => first model worse
        except Exception: out["wilcoxon_p"] = np.nan; out["effect_r"] = np.nan
        signs = rng.choice([-1, 1], (N_PERM, len(d))); out["permutation_p"] = (np.mean(np.abs((signs * d).mean(axis=1)) >= abs(d.mean()) - 1e-12))
    out["share_first_better"] = float((d < 0).mean()); return out

comp = []
for sc, level in [("temporal_station", "fold"), ("temporal_station", "station-fold unit"), ("temporal_global", "fold"), ("spatial", "fold"), ("spatial", "station-fold unit"), ("spatial_blocked", "station-fold unit"), ("random", "station-fold unit")]+ ([("test", "station")] if FINAL else []):
    if level == "fold": X = F[F.scheme == sc].pivot(index="fold", columns="model", values="RMSE")
    else: X = ALLR[ALLR.scheme == sc].pivot_table(index=["station", "fold"], columns="model", values="RMSE")
    X = X.dropna(); rows_ = []
    for a, b in itertools.combinations(MODELS, 2):
        if a in X and b in X and len(X) >= 3: rows_.append({"scheme": sc, "level": level, "model_a": a, "model_b": b, **paired(X[a].values, X[b].values, f"{a} vs {b}")})
    if rows_:
        df = pd.DataFrame(rows_)
        for col in ("wilcoxon_p", "permutation_p"): df[col + "_holm"] = holm(df[col].fillna(1.0).values)
        comp.append(df)
COMP = pd.concat(comp); COMP.to_csv(RES / "comparisons.csv", index=False)

# ---------------------------------------------------------------- 3. validation-scheme optimism gaps (same stations: temporal vs random)
sel = pd.read_csv(TAB / "selected_stations.csv", index_col=0).index.tolist()
vs = ALLR[(ALLR.model.isin(MODELS))].copy()
rows = []
for mo in MODELS:
    t = vs[(vs.scheme == "temporal_station") & (vs.model == mo)].groupby("station").RMSE.mean()
    r = vs[(vs.scheme == "random") & (vs.model == mo)].groupby("station").RMSE.mean()
    tm = vs[(vs.scheme == "temporal_station") & (vs.model == mo)].groupby("station").MAE.mean(); rm = vs[(vs.scheme == "random") & (vs.model == mo)].groupby("station").MAE.mean()
    sp = vs[(vs.scheme == "spatial") & (vs.model == mo)]; spb = vs[(vs.scheme == "spatial_blocked") & (vs.model == mo)]
    sp_sel = sp[sp.station.isin(sel)].RMSE.mean(); spb_sel = spb[spb.station.isin(sel)].RMSE.mean()
    gap = (r - t).dropna()
    rows.append({"model": mo, "RMSE_temporal": t.mean(), "RMSE_random": r.mean(), "RMSE_spatial_all80": sp.RMSE.mean(), "RMSE_spatial_selected10": sp_sel, "RMSE_spatial_blocked_selected10": spb_sel,
                 "gap_random_minus_temporal_RMSE": gap.mean(), "gap_ci95_low": boot_ci(gap)[0], "gap_ci95_high": boot_ci(gap)[1],
                 "gap_random_minus_temporal_MAE": (rm - tm).dropna().mean(), "gap_random_minus_spatial_selected10_RMSE": r.mean() - sp_sel,
                 "median_gap_random_minus_temporal_RMSE": gap.median()})
pd.DataFrame(rows).to_csv(RES / "validation_scheme_comparison.csv", index=False)

# ---------------------------------------------------------------- 4. hyperparameters.csv + robustness of the top configurations
Gs = G[G.scheme == "station"].copy(); Gs["order"] = Gs["order"].astype(str)
hp = []
for (st, fo, fam), d in Gs[Gs.converged].groupby(["station", "fold", "family"]):
    d = d.sort_values("aic"); top = d.head(3); selo = eval(top.iloc[0].order)
    def neigh(o):
        out = []
        for dp, dq in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            c = (o[0] + dp, o[1], o[2] + dq)
            m = d[d.order == str(c)]
            if len(m): out.append(m.iloc[0].RMSE)
        return out
    nb = neigh(selo); rel = (np.mean(nb) / top.iloc[0].RMSE - 1) * 100 if nb else np.nan
    hp.append({"station": st, "fold": fo, "family": fam, "selected_order": top.iloc[0].order, "aic": top.iloc[0].aic, "bic": top.iloc[0].bic, "val_RMSE_selected": top.iloc[0].RMSE,
               "top2_order": top.iloc[1].order if len(top) > 1 else None, "top2_val_RMSE": top.iloc[1].RMSE if len(top) > 1 else np.nan,
               "top3_order": top.iloc[2].order if len(top) > 2 else None, "top3_val_RMSE": top.iloc[2].RMSE if len(top) > 2 else np.nan,
               "top3_val_RMSE_range": (top.RMSE.max() - top.RMSE.min()) if len(top) == 3 else np.nan,
               "neighbour_orders_evaluated": len(nb), "neighbour_mean_val_RMSE": np.mean(nb) if nb else np.nan, "neighbour_rel_change_pct": rel,
               "stable_within_5pct": bool(abs(rel) <= 5) if nb else None, "n_candidates_evaluated": len(d), "search": "exhaustive grid, AIC on training window only", "seed": SEED})
HP = pd.DataFrame(hp); HP.to_csv(RES / "hyperparameters.csv", index=False)
rob = HP.groupby("family").agg(n=("station", "size"), median_rel_change_neighbours_pct=("neighbour_rel_change_pct", "median"), mean_rel_change_pct=("neighbour_rel_change_pct", "mean"), share_stable=("stable_within_5pct", "mean"),
                               median_top3_range=("top3_val_RMSE_range", "median")).reset_index()
rob["verdict"] = np.where(rob.share_stable >= 0.7, "stable", "sensitive"); rob.to_csv(TAB / "hyperparameter_robustness.csv", index=False)
orders = HP.groupby(["family", "selected_order"]).size().rename("count").reset_index().sort_values(["family", "count"], ascending=[True, False]); orders.to_csv(TAB / "selected_orders_frequency.csv", index=False)

# ---------------------------------------------------------------- 5. ablation.csv
A = pd.read_csv(RES / "ablation_station_fold.csv")
ref = A[A.variant == "ARMA (no exogenous)"].set_index(["station", "fold"]).RMSE
rows = []
def delta_vs(var, base_name):
    b = A[A.variant == base_name].set_index(["station", "fold"]); v = A[A.variant == var].set_index(["station", "fold"])
    j = v.join(b, lsuffix="_v", rsuffix="_b", how="inner"); return j
full_by_lag = {"lag1": "ARMAX lag1: full", "lag0": "ARMAX lag0: full"}
for (ax, var), d in A.groupby(["axis", "variant"]):
    if var.startswith("ARMAX lag1") or var.startswith("ARMAX lag0"): base = full_by_lag[var.split(":")[0].replace("ARMAX ", "")]
    else: base = "ARMA (no exogenous)"
    j = delta_vs(var, base); dd = (j.RMSE_v - j.RMSE_b).values
    big = j[(j.index.get_level_values("fold") >= 2)]; dd_big = (big.RMSE_v - big.RMSE_b).values
    fl = d.groupby("fold").apply(lambda x: np.sqrt((x.n * x.RMSE ** 2).sum() / x.n.sum()))
    rows.append({"axis": ax, "variant": var, "baseline_for_delta": base, "RMSE_mean_over_folds": fl.mean(), "RMSE_sd_over_folds": fl.std(ddof=1), "RMSE_median_units": d.RMSE.median(), "MAE_mean_units": d.MAE.mean(),
                 "delta_RMSE_mean": dd.mean() if len(dd) else np.nan, "delta_RMSE_ci95_low": boot_ci(dd)[0], "delta_RMSE_ci95_high": boot_ci(dd)[1], "delta_RMSE_median": np.median(dd) if len(dd) else np.nan,
                 "delta_RMSE_mean_folds_2to4": dd_big.mean() if len(dd_big) else np.nan, "n_units": len(d), "n_fits_seed": SEED})
AB = pd.DataFrame(rows)
for lag in ("lag1", "lag0"):                     # exogenous information versus pure dynamics: ARMAX(full) and the best exogenous subset against ARMA
    for var, nm in ((f"ARMAX {lag}: full", "full"), (f"ARMAX {lag}: without Calendar", "without Calendar")):
        j = delta_vs(var, "ARMA (no exogenous)"); dd = (j.RMSE_v - j.RMSE_b).values; big = j[(j.index.get_level_values("fold") >= 2)]; ddb = (big.RMSE_v - big.RMSE_b).values
        AB = pd.concat([AB, pd.DataFrame([{"axis": "exogenous_vs_arma", "variant": var, "baseline_for_delta": "ARMA (no exogenous)", "delta_RMSE_mean": dd.mean(), "delta_RMSE_ci95_low": boot_ci(dd)[0], "delta_RMSE_ci95_high": boot_ci(dd)[1],
                                           "delta_RMSE_median": np.median(dd), "delta_RMSE_mean_folds_2to4": ddb.mean(), "n_units": len(dd), "n_fits_seed": SEED}])])
sv = pd.read_csv(RES / "validation_scheme_comparison.csv"); sv = sv[sv.model.isin(["ARMA", "ARIMA", "AR", "MA"])]
for r in sv.itertuples():
    for nm, col in (("Temporal (station-wise 5 folds, gap=3)", "RMSE_temporal"), ("Spatial GroupKFold (selected stations)", "RMSE_spatial_selected10"), ("Random K-fold (diagnostic)", "RMSE_random")):
        AB = pd.concat([AB, pd.DataFrame([{"axis": "validation_scheme", "variant": f"{r.model}: {nm}", "baseline_for_delta": f"{r.model}: temporal", "RMSE_mean_over_folds": getattr(r, col), "delta_RMSE_mean": getattr(r, col) - r.RMSE_temporal}])])
AB.to_csv(RES / "ablation.csv", index=False)
# training size
Z = pd.read_csv(RES / "size_sensitivity_station.csv"); z = Z.groupby(["model", "fraction"]).RMSE.agg(["mean", "median"]).reset_index()
def plateau(g):
    g = g.sort_values("fraction"); m = g["mean"].values; fr = g.fraction.values
    for i in range(len(m) - 1):
        if all((m[j] - m[j + 1]) / m[j] < 0.05 for j in range(i, len(m) - 1)): return fr[i]
    return fr[-1]
pl = z.groupby("model").apply(plateau).rename("plateau_fraction").reset_index(); z = z.merge(pl, on="model"); z.to_csv(RES / "robustness_training_size.csv", index=False)
print(SUM[SUM.scheme.isin(["temporal_station", "spatial", "random", "test"])][["scheme", "model", "n_folds", "RMSE_mean_over_folds", "RMSE_sd_over_folds", "RMSE_ci95_folds_low", "RMSE_ci95_folds_high", "R2_median_units"]].round(3).to_string())
print(COMP[(COMP.scheme == "temporal_station")].sort_values("wilcoxon_p")[["level", "model_a", "model_b", "n_pairs", "mean_diff_RMSE", "boot_ci95_low", "boot_ci95_high", "wilcoxon_p", "wilcoxon_p_holm", "permutation_p_holm", "effect_r"]].round(4).head(14).to_string())
print(pd.read_csv(RES / "validation_scheme_comparison.csv").round(3).to_string()); print(rob.round(3)); print(z.round(3).to_string()); print(AB[AB.axis != "validation_scheme"].round(3).to_string())
