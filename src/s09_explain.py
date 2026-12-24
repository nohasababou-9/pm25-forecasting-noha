"""Step 12 (explainability): term knock-out importance (AR/MA), permutation importance (ARMAX), ranking stability, local explanations."""
import itertools
import numpy as np, pandas as pd
from scipy import stats
from joblib import Parallel, delayed
from statsmodels.tsa.arima.model import ARIMA
from common import *
from tsdata import *
from models import *
from experiments import *

sel = pd.read_csv(TAB / "selected_stations.csv", index_col=0).index.tolist()
tsd = load_model_table(True)
G = pd.read_csv(RES / "grid_search_cv.csv"); G = G[(G.scheme == "station") & G.converged]
best = G.loc[G.groupby(["station", "fold", "family"]).aic.idxmin()]
ARMA_ORD = {(r.station, r.fold): eval(r.order) for r in best[best.family == "ARMA"].itertuples()}
COLS = ["AOD", "NO2", "CO", "O3", "temperature_celsius", "pressure_mb", "wind_u", "wind_v"] + CAL
N_REP = 5


def pred_with_params(yfull, order, params, start, end):
    mod = ARIMA(yfull, order=order, trend="c" if order[1] == 0 else "n"); r = mod.smooth(params)
    return pd.Series(r.get_prediction(dynamic=False).predicted_mean, index=yfull.index).loc[start:end].clip(lower=0)


def job(sid):
    y, _, _ = station_grid(tsd, sid, end=DEV_END); X1 = station_exog_daily(sid, y.index, 1); X0 = station_exog_daily(sid, y.index, 0)
    rows = []
    for f in station_folds(y):
        o = ARMA_ORD.get((sid, f["fold"]))
        if o is None: continue
        te, vs, ve = f["train_end"], f["val_start"], f["val_end"]; ytr = y.loc[:te]; yfull = mask_gap(y, te, ve); yt = y.loc[vs:ve].dropna()
        # --- (a) term knock-out on ARMA
        r = fit(ytr, o); base = metrics(yt.values, pred_with_params(yfull, o, r.params.values, vs, ve).reindex(yt.index).values)["RMSE"]
        for i, nm in enumerate(r.params.index):
            if nm.startswith(("ar.", "ma.")):
                pp = r.params.values.copy(); pp[i] = 0.0
                rm = metrics(yt.values, pred_with_params(yfull, o, pp, vs, ve).reindex(yt.index).values)["RMSE"]
                rows.append({"model": "ARMA (term knock-out)", "station": sid, "fold": f["fold"], "feature": nm, "importance_dRMSE": rm - base, "coef": r.params[nm], "base_RMSE": base})
        # --- (b) permutation importance on ARMAX (lag1 and lag0), exogenous standardised with training-window parameters
        for lag, X in ((1, X1), (0, X0)):
            pp_ = ExogPreprocessor(COLS).fit(X.loc[:te]); Z = pp_.transform(X.loc[:ve])
            ra = fit(ytr, o, exog=Z.loc[:te]); r2 = ra.apply(yfull, exog=Z, refit=False)
            def score(Zm):
                rr = ra.apply(yfull, exog=Zm, refit=False); p = rr.get_prediction(start=vs, end=ve, dynamic=False).predicted_mean.clip(lower=0)
                return metrics(yt.values, p.reindex(yt.index).values)["RMSE"]
            b0 = score(Z); rng = np.random.default_rng(SEED)
            for c in Z.columns:
                d = []
                for _ in range(N_REP):
                    Zp = Z.copy(); idx = Zp.index[(Zp.index >= vs) & (Zp.index <= ve)]; Zp.loc[idx, c] = rng.permutation(Zp.loc[idx, c].values); d.append(score(Zp) - b0)
                rows.append({"model": f"ARMAX lag{lag} (permutation)", "station": sid, "fold": f["fold"], "feature": c, "importance_dRMSE": float(np.mean(d)), "coef": float(ra.params.get(c, np.nan)), "base_RMSE": b0})
    return pd.DataFrame(rows)


if __name__ == "__main__":
    FI = pd.concat(Parallel(n_jobs=2)(delayed(job)(s) for s in sel)); FI.to_csv(RES / "feature_importance.csv", index=False)
    # final-model standardised parameters (dimensionless AR/MA coefficients) with analytical 95% CI
    if FINAL:
        co = pd.read_csv(RES / "final_coefficients.csv"); co[co.param.str.startswith(("ar.", "ma."))].to_csv(TAB / "final_arma_coefficients.csv", index=False)
    # ---- ranking stability (ARMAX permutation importance)
    rows = []; ax = FI[FI.model.str.startswith("ARMAX")]
    for mo, d in ax.groupby("model"):
        # across folds, same station
        for sid, ds in d.groupby("station"):
            P = ds.pivot(index="feature", columns="fold", values="importance_dRMSE")
            for a, b in itertools.combinations(P.columns, 2):
                rho = stats.spearmanr(P[a], P[b])[0]; ja = len(set(P[a].nlargest(5).index) & set(P[b].nlargest(5).index)) / len(set(P[a].nlargest(5).index) | set(P[b].nlargest(5).index))
                rows.append({"comparison": "across folds (same station)", "model": mo, "unit": sid, "a": a, "b": b, "spearman_rho": rho, "jaccard_top5": ja})
        # across stations (fold-averaged importance)
        M = d.groupby(["feature", "station"]).importance_dRMSE.mean().unstack()
        for a, b in itertools.combinations(M.columns, 2):
            rho = stats.spearmanr(M[a], M[b])[0]; ja = len(set(M[a].nlargest(5).index) & set(M[b].nlargest(5).index)) / len(set(M[a].nlargest(5).index) | set(M[b].nlargest(5).index))
            rows.append({"comparison": "across stations (fold-averaged)", "model": mo, "unit": f"{a}-{b}", "a": a, "b": b, "spearman_rho": rho, "jaccard_top5": ja})
    # across models of the same group: ARMAX lag1 vs ARMAX lag0, per station-fold
    A1 = ax[ax.model == "ARMAX lag1 (permutation)"].set_index(["station", "fold", "feature"]).importance_dRMSE; A0 = ax[ax.model == "ARMAX lag0 (permutation)"].set_index(["station", "fold", "feature"]).importance_dRMSE
    for (sid, fo), _ in A1.groupby(level=[0, 1]):
        a = A1.loc[sid, fo]; b = A0.loc[sid, fo].reindex(a.index)
        rows.append({"comparison": "across models (lag1 vs lag0)", "model": "ARMAX", "unit": f"{sid}/{fo}", "a": "lag1", "b": "lag0", "spearman_rho": stats.spearmanr(a, b)[0],
                     "jaccard_top5": len(set(a.nlargest(5).index) & set(b.nlargest(5).index)) / len(set(a.nlargest(5).index) | set(b.nlargest(5).index))})
    RS = pd.DataFrame(rows); RS.to_csv(RES / "ranking_stability.csv", index=False)
    sm = RS.groupby(["comparison", "model"]).agg(n=("spearman_rho", "size"), rho_median=("spearman_rho", "median"), share_rho_gt_0_8=("spearman_rho", lambda s: (s > .8).mean()), jaccard_top5_mean=("jaccard_top5", "mean"), share_top5_gt_60=("jaccard_top5", lambda s: (s > .6).mean())).reset_index()
    sm.to_csv(TAB / "ranking_stability_summary.csv", index=False)
    g = ax.groupby(["model", "feature"]).importance_dRMSE.agg(["mean", "median"]).reset_index(); g.to_csv(TAB / "permutation_importance_summary.csv", index=False)
    knf = FI[FI.model.str.startswith("ARMA (term")].copy(); knf["importance_dRMSE"] = knf.importance_dRMSE.replace([np.inf, -np.inf], np.nan)
    # zeroing one term of a near-cancelling ARMA pair (phi ~ theta) can make the filter explode: report robust statistics only
    kn = knf.groupby("feature").importance_dRMSE.agg(median="median", q25=lambda s: s.quantile(.25), q75=lambda s: s.quantile(.75), count="count", share_exploding=lambda s: (s.abs() > 50).mean()).reset_index(); kn.to_csv(TAB / "knockout_importance_summary.csv", index=False)
    print(sm.round(3).to_string()); print(g[g.model.str.contains("lag1")].sort_values("mean", ascending=False).round(4).to_string()); print(kn.round(3))

    if FINAL:
        # ---- local explanations on the test period: term contributions for the 3 best families
        T = pd.read_csv(RES / "test_predictions.csv", parse_dates=["date"]); info = pd.read_csv(RES / "final_models_info.csv")
        summ = pd.read_csv(RES / "results_summary.csv"); rank = summ[(summ.scheme == "temporal_station") & summ.model.isin(FAMILIES)].sort_values("RMSE_mean_over_folds").model.tolist()[:3]
        ref = T[T.model == rank[0]].copy(); ref["abs_err"] = (ref.y - ref.pred).abs()
        cases = {"low (<10)": ref[ref.y < 10].sample(1, random_state=SEED).iloc[0], "medium (10-25)": ref[(ref.y >= 10) & (ref.y < 25)].sample(1, random_state=SEED).iloc[0],
                 "high (25-50)": ref[(ref.y >= 25) & (ref.y < 50)].sample(1, random_state=SEED).iloc[0]}
        if (ref.y > 50).any(): cases["extreme (>50)"] = ref[ref.y > 50].sort_values("y", ascending=False).iloc[0]
        cases["largest error"] = ref.sort_values("abs_err", ascending=False).iloc[0]
        rows = []
        for cname, c in cases.items():
            sid, dt = int(c.station), c.date; y, _, _ = station_grid(tsd, sid); TE = DEV_END - pd.Timedelta(days=GAP_DAYS); yfull = y.copy(); yfull.loc[TE + pd.Timedelta(days=1):DEV_END] = np.nan
            prev = y.loc[:dt - pd.Timedelta(days=1)].dropna(); last_obs, age = prev.iloc[-1], (dt - prev.index[-1]).days
            for mo in rank + ["Persistence", "TrainMean"]:
                pr = T[(T.station == sid) & (T.model == mo) & (T.date == dt)].pred.iloc[0]
                rec = {"case": cname, "station": sid, "date": dt.date(), "observed": c.y, "model": mo, "prediction": pr, "error": c.y - pr, "last_observed_value": last_obs, "age_of_last_obs_days": age}
                if mo in FAMILIES:
                    o = eval(info[(info.station == sid) & (info.model == mo)].order.iloc[0]); r = fit(y.loc[:TE], o); full = pred_with_params(yfull, o, r.params.values, dt, dt).iloc[0]
                    for i, nm in enumerate(r.params.index):
                        if nm.startswith(("ar.", "ma.")):
                            pp = r.params.values.copy(); pp[i] = 0.0; rec[f"contribution_{nm}"] = full - pred_with_params(yfull, o, pp, dt, dt).iloc[0]
                    rec["intercept_mean_level"] = float(r.params.get("const", np.nan))
                rows.append(rec)
        pd.DataFrame(rows).to_csv(TAB / "local_explanations_test.csv", index=False); print(pd.DataFrame(rows)[["case", "station", "date", "observed", "model", "prediction", "error", "last_observed_value", "age_of_last_obs_days"]].round(2).to_string())
