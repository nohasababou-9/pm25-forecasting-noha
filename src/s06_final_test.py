"""Step 10: final evaluation on the untouched test period (2025-01-01 -> 2026-04-06). Test labels are used exactly once, after all choices are fixed."""
import pickle, time
import numpy as np, pandas as pd
from joblib import Parallel, delayed
from common import *
from tsdata import *
from models import *
from experiments import *

sel = pd.read_csv(TAB / "selected_stations.csv", index_col=0).index.tolist()
tsd = load_model_table(True)
TRAIN_END = DEV_END - pd.Timedelta(days=GAP_DAYS)       # 2024-12-28; 2024-12-29..31 are the 3 gap days (masked)


def work(sid):
    y, X, y_raw = station_grid(tsd, sid)
    ytr = y.loc[:TRAIN_END]; yfull = y.copy(); yfull.loc[TRAIN_END + pd.Timedelta(days=1):DEV_END] = np.nan
    ytrue = y.loc[TEST_START:].dropna()
    grid_rows, preds = [], {}
    t_search = time.perf_counter()
    for fam, order in GRID:
        try:
            t0 = time.perf_counter(); r = fit(ytr, order); tf = time.perf_counter() - t0
            t0 = time.perf_counter(); p = one_step(r, yfull, TEST_START, y.index.max()); ti = time.perf_counter() - t0
            p = pd.Series(clip_pred(p.values), index=p.index)
            grid_rows.append({"station": sid, "family": fam, "order": str(order), "aic": r.aic, "bic": r.bic, "fit_time_s": tf, "infer_time_s": ti, "n_pred": len(ytrue), "n_params": n_params(r)})
            preds[(fam, order)] = (r, p)
        except Exception as ex:
            grid_rows.append({"station": sid, "family": fam, "order": str(order), "aic": np.nan})
    search_time = time.perf_counter() - t_search
    g = pd.DataFrame(grid_rows)
    out, coef, models_info = [], [], []
    for fam in FAMILIES:
        c = g[(g.family == fam) & g.aic.notna()]; b = c.loc[c.aic.idxmin()]; order = eval(b["order"])
        r, p = preds[(fam, order)]
        pk = pickle.dumps(r._results.__class__) if False else None
        r2 = fit(ytr, order); r2.remove_data(); size = len(pickle.dumps(r2))
        out.append(pd.DataFrame({"station": sid, "model": fam, "order": str(order), "date": ytrue.index, "y": ytrue.values, "pred": p.reindex(ytrue.index).values}))
        ci = r.conf_int(); se = r.bse
        for nm in r.params.index: coef.append({"station": sid, "model": fam, "order": str(order), "param": nm, "estimate": r.params[nm], "se": se[nm], "ci_low": ci.loc[nm, 0], "ci_high": ci.loc[nm, 1]})
        models_info.append({"station": sid, "model": fam, "order": str(order), "aic": b.aic, "bic": b.bic, "fit_time_s": b.fit_time_s, "search_time_s_all_30": search_time, "infer_time_s": b.infer_time_s, "n_pred": len(ytrue), "n_params": int(b.n_params), "serialized_bytes": size})
    pers = persistence(yfull, TEST_START, y.index.max()).reindex(ytrue.index); mu = ytr.mean()
    out.append(pd.DataFrame({"station": sid, "model": "Persistence", "order": "-", "date": ytrue.index, "y": ytrue.values, "pred": pers.values}))
    out.append(pd.DataFrame({"station": sid, "model": "TrainMean", "order": "-", "date": ytrue.index, "y": ytrue.values, "pred": mu}))
    return pd.concat(out), pd.DataFrame(coef), pd.DataFrame(models_info), g


if __name__ == "__main__":
    res = Parallel(n_jobs=2)(delayed(work)(s) for s in sel)
    pd.concat([r[0] for r in res]).to_csv(RES / "test_predictions.csv", index=False)
    pd.concat([r[1] for r in res]).to_csv(RES / "final_coefficients.csv", index=False)
    pd.concat([r[2] for r in res]).to_csv(RES / "final_models_info.csv", index=False)
    pd.concat([r[3] for r in res]).to_csv(RES / "final_grid_dev_aic.csv", index=False)
    T = pd.concat([r[0] for r in res])
    print(T.groupby("model").apply(lambda d: pd.Series(metrics(d.y, d.pred))).round(3))
