"""Steps 9-10 (development part): per-station temporal CV, order search on training windows only. Also the global-date protocol folds."""
import sys, pickle
import numpy as np, pandas as pd
from joblib import Parallel, delayed
from common import *
from tsdata import *
from models import *
from experiments import *

sel = pd.read_csv(TAB / "selected_stations.csv", index_col=0).index.tolist()
tsd = load_model_table(True)


def work(sid, scheme):
    y, X, y_raw = station_grid(tsd, sid, end=DEV_END)
    folds = station_folds(y) if scheme == "station" else global_folds(y)
    out_grid, out_pred = [], []
    for f in folds:
        g, preds = run_candidates(y, y, f, keep_pred=True)
        g.insert(0, "fold", f["fold"]); g.insert(0, "station", sid); g["scheme"] = scheme
        g["train_end"] = f["train_end"]; g["val_start"] = f["val_start"]; g["val_end"] = f["val_end"]
        g["n_train"] = int(y.loc[:f["train_end"]].notna().sum())
        out_grid.append(g)
        sel_f = select_by_aic(g)
        ytrue = y.loc[f["val_start"]:f["val_end"]].dropna()
        for fam, r in sel_f.iterrows():
            p = preds[(fam, r["order"])]
            out_pred.append(pd.DataFrame({"scheme": scheme, "station": sid, "fold": f["fold"], "model": fam, "order": str(r["order"]), "date": ytrue.index, "y": ytrue.values, "pred": p.reindex(ytrue.index).values}))
        for nm, (p, m) in baselines(y, y, f).items():
            out_pred.append(pd.DataFrame({"scheme": scheme, "station": sid, "fold": f["fold"], "model": nm, "order": "-", "date": ytrue.index, "y": ytrue.values, "pred": p.reindex(ytrue.index).values}))
    return (pd.concat(out_grid) if out_grid else None), (pd.concat(out_pred) if out_pred else None)


if __name__ == "__main__":
    jobs = [(s, sc) for sc in ("station", "global") for s in sel]
    res = Parallel(n_jobs=2, verbose=0)(delayed(work)(s, sc) for s, sc in jobs)
    G = pd.concat([r[0] for r in res if r[0] is not None]); Pd = pd.concat([r[1] for r in res if r[1] is not None])
    G["order"] = G["order"].astype(str)
    G.to_csv(RES / "grid_search_cv.csv", index=False); Pd.to_csv(RES / "cv_predictions.csv", index=False)
    print(G.groupby("scheme").agg(n=("fold", "size"), conv=("converged", "mean")))
    print(G[G.scheme == "station"].groupby("station").fold.nunique().to_dict()); print(G[G.scheme == "global"].groupby("station").fold.nunique().to_dict())
