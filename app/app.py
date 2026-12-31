"""PM2.5 AR/MA mini-project - interactive results explorer (Streamlit).
Run:  streamlit run app/app.py     (from the project root, after `python run_all.py`)"""
import sys, json
from pathlib import Path
import numpy as np, pandas as pd
import plotly.express as px, plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT / "src"))
RES, TAB, DATA = ROOT / "results", ROOT / "results" / "tables", ROOT / "data"
st.set_page_config(page_title="PM2.5 AR/MA Forecasting", page_icon="🌫️", layout="wide")
COL = {"AR": "#1f4e79", "MA": "#56b4e9", "ARMA": "#2e8b57", "ARIMA": "#c0504d", "Persistence": "#e69f00", "TrainMean": "#888888"}
MODELS = list(COL); FAM = MODELS[:4]
st.markdown("""<style>
.kpi{background:linear-gradient(135deg,#1f4e79,#2e7ab8);color:#fff;border-radius:14px;padding:16px 18px;box-shadow:0 2px 8px rgba(0,0,0,.15)}
.kpi h2{margin:0;font-size:2rem;color:#fff}.kpi p{margin:0;opacity:.85;font-size:.9rem}
.hero{background:linear-gradient(120deg,#0f2b46,#1f4e79 60%,#3b8bc4);color:#fff;padding:26px 30px;border-radius:18px;margin-bottom:14px}
.hero h1{color:#fff;margin:0 0 6px 0}.hero p{margin:0;opacity:.9}
</style>""", unsafe_allow_html=True)

def kpi(col, val, label): col.markdown(f'<div class="kpi"><h2>{val}</h2><p>{label}</p></div>', unsafe_allow_html=True)
@st.cache_data
def csv(p, **k): return pd.read_csv(p, **k)
@st.cache_data
def jsn(p): return json.load(open(p))
def have(p): return Path(p).exists()

page = st.sidebar.radio("Navigation", ["🌤️ Air-quality forecast center", "🎬 Time machine", "🏁 Model race", "Overview", "Data audit", "Splitting", "Models & validation", "Test results", "Forecast lab", "Ablation & explainability"])
st.sidebar.markdown("---"); st.sidebar.caption("M1 Data Science - PM2.5 forecasting with AR / MA / ARMA / ARIMA")
S = csv(RES / "results_summary.csv"); HAS_TEST = have(TAB / "test_pooled_metrics.csv")


# ---------------------------------------------------------------- smart / weather-style pages
import ast
BANDS = [(15, "Good", "#2e9e5b", "Within the WHO 24-h guideline (15 ug/m3). Enjoy outdoor activities."),
         (25, "Fair", "#9ccc3c", "Slightly above the WHO guideline. No action needed for most people."),
         (50, "Moderate", "#f2b705", "Sensitive people (asthma, heart or lung disease, children, elderly) should reduce long outdoor effort."),
         (75, "Poor", "#e8702a", "Everyone should limit intense outdoor activity; keep windows closed near traffic."),
         (1e9, "Very poor", "#c0392b", "Avoid outdoor exercise; sensitive groups should stay indoors.")]
def band(v):
    for hi, name, colr, tip in BANDS:
        if v <= hi: return name, colr, tip
@st.cache_data
def stations(): return csv(TAB / "selected_stations.csv")
@st.cache_data
def orders():
    m = csv(RES / "final_models_info.csv"); m["order"] = m["order"].apply(ast.literal_eval); return {(int(r.station), r.model): r.order for r in m.itertuples()}
@st.cache_resource
def series(sid):
    from common import DEV_END
    from tsdata import load_model_table, station_grid
    y, _, _ = station_grid(load_model_table(True), sid); return y
@st.cache_resource
def dev_fit(sid, fam):
    from common import DEV_END, GAP_DAYS
    from models import fit
    y = series(sid); return fit(y.loc[:DEV_END - pd.Timedelta(days=GAP_DAYS)], orders()[(sid, fam)])
def forecast_from(sid, fam, origin, h=7):
    """Forecast of days origin+1..origin+h using observations <= origin (parameters fitted on the development window, frozen)."""
    y = series(sid); yy = y.copy(); yy.loc[origin + pd.Timedelta(days=1):] = np.nan
    r = dev_fit(sid, fam).apply(yy.loc[:origin], refit=False); f = r.get_forecast(h)
    ci = f.conf_int(alpha=0.2); m = f.predicted_mean
    return pd.DataFrame({"mean": m.clip(lower=0), "lo": ci.iloc[:, 0].clip(lower=0), "hi": ci.iloc[:, 1]})
def gauge(v, title):
    n, c, _ = band(v)
    g = go.Figure(go.Indicator(mode="gauge+number", value=v, number={"suffix": " ug/m3", "valueformat": ".1f"}, title={"text": f"{title}<br><b style='color:{c}'>{n}</b>"},
        gauge={"axis": {"range": [0, 80]}, "bar": {"color": c}, "steps": [{"range": [lo, hi], "color": col + "33"} for (lo, hi, col) in [(0, 15, "#2e9e5b"), (15, 25, "#9ccc3c"), (25, 50, "#f2b705"), (50, 75, "#e8702a"), (75, 80, "#c0392b")]]}))
    g.update_layout(height=260, margin=dict(t=70, b=10, l=20, r=20)); return g
def tile(day, v, lo=None, hi=None):
    n, c, _ = band(v); rng = f"{lo:.0f}-{hi:.0f}" if lo is not None else ""
    return f'<div style="background:{c};color:#fff;border-radius:14px;padding:10px 6px;text-align:center"><div style="font-size:.8rem;opacity:.9">{day:%a %d %b}</div><div style="font-size:1.6rem;font-weight:700">{v:.0f}</div><div style="font-size:.75rem">{n}</div><div style="font-size:.7rem;opacity:.85">{rng}</div></div>'

if page.startswith("🌤"):
    st.markdown('<div class="hero"><h1>🌤️ PM2.5 air-quality forecast center</h1><p>Weather-style 7-day outlook from the AR / MA / ARMA / ARIMA models of the project - pick a city station</p></div>', unsafe_allow_html=True)
    S10 = stations(); names = {int(r.id): f"{r.sensor_name.title()} - {r.region}" for r in S10.itertuples()}
    c = st.columns([2, 1]); sid = c[0].selectbox("Station", list(names), format_func=names.get); fam = c[1].selectbox("Model", FAM, index=3)
    y = series(sid); last = y.dropna().index.max(); lastv = float(y.dropna().iloc[-1])
    fc = forecast_from(sid, fam, last, 7)
    k = st.columns([1, 1, 2])
    k[0].plotly_chart(gauge(lastv, f"Latest ({last:%d %b})"), width="stretch")
    k[1].plotly_chart(gauge(float(fc["mean"].iloc[0]), f"Next day ({fc.index[0]:%d %b})"), width="stretch")
    n, cl, tip = band(float(fc["mean"].iloc[0]))
    k[2].markdown(f'<div style="border-left:8px solid {cl};background:#eef3f8;border-radius:10px;padding:16px;margin-top:14px"><h3 style="margin:0">Advice for tomorrow: <span style="color:{cl}">{n}</span></h3><p style="margin:6px 0 0 0">{tip}</p><p style="margin:10px 0 0 0;font-size:.85rem;opacity:.75">Forecast = {fam}{orders()[(sid, fam)]} fitted on 2022-2024 data; origin = last available measurement. It is a smoothed continuation of recent values: pollution episodes are <b>not</b> anticipated (see Test results).</p></div>', unsafe_allow_html=True)
    cols = st.columns(7)
    for i, (d, r) in enumerate(fc.iterrows()): cols[i].markdown(tile(d, r["mean"], r["lo"], r["hi"]), unsafe_allow_html=True)
    hist = y.loc[last - pd.Timedelta(days=60):last]
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=hist.index, y=hist.values, mode="lines+markers", name="measured", line=dict(color="#222"), marker=dict(size=4)))
    fig.add_trace(go.Scatter(x=list(fc.index) + list(fc.index[::-1]), y=list(fc.hi) + list(fc.lo[::-1]), fill="toself", fillcolor="rgba(192,80,77,.18)", line=dict(width=0), name="80% interval"))
    fig.add_trace(go.Scatter(x=fc.index, y=fc["mean"], mode="lines+markers", name="forecast", line=dict(color=COL[fam], width=3)))
    for hi, nm, colr, _ in BANDS[:-1]: fig.add_hline(y=hi, line=dict(color=colr, dash="dot", width=1))
    fig.update_layout(height=400, yaxis_title="PM2.5 (ug/m3)", margin=dict(t=20)); st.plotly_chart(fig, width="stretch")
    st.subheader("Network overview: tomorrow's forecast at all stations")
    rows = []
    for r in S10.itertuples():
        yy = series(int(r.id)); lt = yy.dropna().index.max(); f1 = forecast_from(int(r.id), fam, lt, 1)["mean"].iloc[0]; n1, c1, _ = band(float(f1))
        rows.append(dict(station=r.sensor_name.title(), region=r.region, lat=r.lat, lon=r.lon, forecast=round(float(f1), 1), category=n1, color=c1))
    N = pd.DataFrame(rows)
    mp = px.scatter_map(N, lat="lat", lon="lon", color="category", size="forecast", size_max=28, hover_name="station", hover_data={"forecast": True, "region": True, "lat": False, "lon": False},
                        color_discrete_map={n: c for _, n, c, _ in [(a, b, d, e) for a, b, d, e in BANDS]}, zoom=5, height=430, map_style="carto-positron")
    st.plotly_chart(mp, width="stretch")
    st.caption("Categories are application-defined bands anchored on the WHO 2021 daily guideline (15 ug/m3); they are not an official air-quality index.")

elif page.startswith("🎬"):
    st.header("🎬 Time machine - what would the model have said?")
    st.write("Travel to any day of the **test period** (never used for any model choice) and compare the 1-to-7-day forecast issued that evening with what really happened.")
    S10 = stations(); names = {int(r.id): f"{r.sensor_name.title()} - {r.region}" for r in S10.itertuples()}
    c = st.columns([2, 1]); sid = c[0].selectbox("Station", list(names), format_func=names.get); fam = c[1].selectbox("Model", FAM, index=3)
    y = series(sid); ts = y.loc["2025-01-01":].dropna().index
    day = st.select_slider("Forecast issued on the evening of", options=list(ts[:-1]), value=ts[len(ts) // 2], format_func=lambda d: f"{d:%a %d %b %Y}")
    fc = forecast_from(sid, fam, day, 7); real = y.reindex(fc.index)
    hist = y.loc[day - pd.Timedelta(days=30):day]; fig = go.Figure()
    fig.add_trace(go.Scatter(x=hist.index, y=hist.values, mode="lines+markers", name="known at forecast time", line=dict(color="#222")))
    fig.add_trace(go.Scatter(x=list(fc.index) + list(fc.index[::-1]), y=list(fc.hi) + list(fc.lo[::-1]), fill="toself", fillcolor="rgba(192,80,77,.18)", line=dict(width=0), name="80% interval"))
    fig.add_trace(go.Scatter(x=fc.index, y=fc["mean"], name=f"{fam} forecast", line=dict(color=COL[fam], width=3)))
    fig.add_trace(go.Scatter(x=real.index, y=real.values, mode="markers", name="what really happened", marker=dict(color="#2e9e5b", size=11, symbol="star")))
    fig.add_vline(x=day, line=dict(dash="dash", color="#888")); fig.update_layout(height=430, yaxis_title="PM2.5 (ug/m3)"); st.plotly_chart(fig, width="stretch")
    ok = real.dropna()
    if len(ok):
        err = (fc["mean"].reindex(ok.index) - ok); pers = float(y.loc[:day].dropna().iloc[-1])
        k = st.columns(3); kpi(k[0], f"{np.sqrt((err ** 2).mean()):.1f}", "RMSE of this 7-day forecast"); kpi(k[1], f"{np.sqrt(((pers - ok) ** 2).mean()):.1f}", "RMSE of persistence"); kpi(k[2], f"{(fc.lo.reindex(ok.index).le(ok) & fc.hi.reindex(ok.index).ge(ok)).mean() * 100:.0f}%", "days inside the 80% interval")
    st.caption("Multi-step forecasts converge to the station mean after 2-3 days: the memory of AR/MA models is short, which is also why accuracy decays with the horizon.")

elif page.startswith("🏁"):
    st.header("🏁 Model race on the test period")
    st.write("Cumulative RMSE of each model as the test days go by. Press play to watch the race.")
    T = csv(RES / "test_predictions.csv", parse_dates=["date"]); S10 = stations()
    sid = st.selectbox("Station (or all)", ["All stations"] + [int(i) for i in S10.id])
    d = T if sid == "All stations" else T[T.station == sid]
    d = d.assign(se=(d.pred - d.y) ** 2).sort_values("date"); days = sorted(d.date.unique()); step = max(1, len(days) // 40); frames = []
    for i in range(step, len(days) + 1, step):
        g = d[d.date <= days[i - 1]].groupby("model").se.mean() ** .5; g = g.reindex(MODELS).dropna().sort_values(); frames.append((pd.Timestamp(days[i - 1]), g))
    if frames:
        rm = max(g.max() for _, g in frames) * 1.1
        fig = go.Figure(data=[go.Bar(x=frames[0][1].values, y=frames[0][1].index, orientation="h", marker_color=[COL[m] for m in frames[0][1].index])],
                        frames=[go.Frame(data=[go.Bar(x=g.values, y=g.index, orientation="h", marker_color=[COL[m] for m in g.index])], name=f"{t:%Y-%m-%d}") for t, g in frames])
        fig.update_layout(height=420, xaxis=dict(range=[0, rm], title="cumulative RMSE (ug/m3), lower is better"), yaxis=dict(autorange="reversed"),
            updatemenus=[dict(type="buttons", showactive=False, buttons=[dict(label="▶ Play", method="animate", args=[None, {"frame": {"duration": 300}, "fromcurrent": True}]), dict(label="⏸ Pause", method="animate", args=[[None], {"mode": "immediate"}])])],
            sliders=[dict(steps=[dict(method="animate", label=f.name, args=[[f.name], {"mode": "immediate"}]) for f in fig.frames], currentvalue={"prefix": "up to "})])
        st.plotly_chart(fig, width="stretch")
        fin = frames[-1][1]; st.success(f"Winner after {len(days)} test days: **{fin.index[0]}** ({fin.iloc[0]:.2f} ug/m3). Differences between the AR/MA families are small compared with the gap to the naive baselines.")

elif page == "Overview":
    st.markdown('<div class="hero"><h1>Daily PM2.5 forecasting with AR/MA models</h1><p>Western Mediterranean monitoring network - one-day-ahead forecasts, 10 stations, 4 regions</p></div>', unsafe_allow_html=True)
    A = jsn(RES / "audit.json"); O = jsn(RES / "outliers_coherence.json"); c = st.columns(4)
    kpi(c[0], f"{A['n_rows']:,}", "raw records"); kpi(c[1], f"{O['n_final_rows_excluding_errors']:,}", f"clean rows, {O['n_stations_kept']} stations"); kpi(c[2], O["n_confirmed_errors"], "isolated spikes treated"); kpi(c[3], "10", "stations modelled")
    st.write("")
    cv = S[(S.scheme == "temporal_station") & S.model.isin(MODELS)].set_index("model").loc[MODELS]
    fig = go.Figure(go.Bar(x=MODELS, y=cv.RMSE_mean_over_folds, marker_color=[COL[m] for m in MODELS],
                           error_y=dict(type="data", symmetric=False, array=cv.RMSE_ci95_folds_high - cv.RMSE_mean_over_folds, arrayminus=cv.RMSE_mean_over_folds - cv.RMSE_ci95_folds_low)))
    fig.update_layout(title="Temporal cross-validation RMSE (ug/m3, mean over 5 folds, 95% bootstrap CI)", height=380, margin=dict(t=50, b=20)); st.plotly_chart(fig, width="stretch")
    if HAS_TEST:
        t = csv(TAB / "test_pooled_metrics.csv").set_index("model"); c = st.columns(3)
        kpi(c[0], f"{t.loc['ARIMA','RMSE']:.2f}", "test RMSE, ARIMA (ug/m3)"); kpi(c[1], f"{t.loc['Persistence','RMSE']:.2f}", "test RMSE, persistence"); kpi(c[2], f"{t.loc['ARIMA','skill_vs_persistence_pct']:.1f}%", "skill vs persistence")
    st.info("Key message: AR/MA models beat the naive baselines by a small but significant margin; the four families are statistically equivalent; covariates do not help; peaks above 25 ug/m3 are not anticipated.")

elif page == "Data audit":
    st.header("Data audit and cleaning")
    ts = csv(TAB / "station_table_clean.csv"); sel = csv(TAB / "selected_stations.csv")
    ts["selected"] = ts.id.isin(sel.id) if "id" in ts else ts.iloc[:, 0].isin(sel.id)
    idc = "id" if "id" in ts else ts.columns[0]
    m = px.scatter_map(ts, lat="lat", lon="lon", color="region", size="n", hover_name="sensor_name", hover_data={idc: True, "median": ":.1f", "n": True}, zoom=4.2, height=460, map_style="carto-positron")
    st.plotly_chart(m, width="stretch")
    c1, c2 = st.columns(2)
    O = jsn(RES / "outliers_coherence.json")
    c1.subheader("Cleaning flow"); c1.table(pd.DataFrame({"stage": ["raw", "PM2.5 in (0,500)", "stations >= 100 days", "isolated spikes treated"], "rows": [O["n_raw"], O["n_after_sentinels"], O["n_after_station_filter"], O["n_final_rows_excluding_errors"]]}))
    c2.subheader("Outlier detectors"); c2.dataframe(csv(TAB / "outlier_method_counts.csv"), hide_index=True)
    st.subheader("Extreme-value explorer")
    ex = csv(TAB / "extreme_values_context.csv"); cats = st.multiselect("Decision", sorted(ex.category.unique()), default=["error: isolated spike"])
    st.dataframe(ex[ex.category.isin(cats)][["date", "sensor_name", "region", "target", "n_neigh_60km", "neigh_median", "prev_obs", "next_obs", "n_methods", "category"]], hide_index=True, width="stretch")
    st.image(str(RES / "figures" / "fig02_availability_heatmap.png"), caption="Availability of valid PM2.5 days per station and month")

elif page == "Splitting":
    st.header("Splitting design")
    st.write("Development data up to 2024-12-31, test from 2025-01-01. AR/MA models use **station-wise expanding windows** (5 folds, 3-day gap); the shared global-date folds, spatial, cluster-blocked and random schemes are kept as sensitivity analyses.")
    st.image(str(RES / "figures" / "fig12b_station_folds.png")); st.image(str(RES / "figures" / "fig12_temporal_folds.png"))
    st.dataframe(csv(TAB / "fold_summary.csv"), hide_index=True, width="stretch"); st.dataframe(csv(TAB / "selected_stations.csv"), hide_index=True)

elif page == "Models & validation":
    st.header("Validation results")
    sc = st.selectbox("Validation scheme", ["temporal_station", "temporal_global", "random", "spatial", "spatial_blocked"])
    d = S[(S.scheme == sc) & S.model.isin(MODELS)]
    st.plotly_chart(px.bar(d, x="model", y="RMSE_median_units", color="model", color_discrete_map=COL, title=f"Median RMSE over units - {sc}", height=360), width="stretch")
    st.dataframe(d[["model", "n_units", "RMSE_mean_over_folds", "RMSE_sd_over_folds", "RMSE_median_units", "MAE_mean_over_folds", "R2_median_units"]].round(3), hide_index=True, width="stretch")
    st.subheader("Paired tests (Holm-corrected)"); cp = csv(RES / "comparisons.csv"); lv = st.radio("Level", ["station-fold unit", "fold"], horizontal=True)
    st.dataframe(cp[(cp.scheme == "temporal_station") & (cp.level == lv)][["model_a", "model_b", "n_pairs", "mean_diff_RMSE", "boot_ci95_low", "boot_ci95_high", "wilcoxon_p_holm", "permutation_p_holm", "effect_r"]].round(4), hide_index=True, width="stretch")
    st.subheader("Hyper-parameters"); st.dataframe(csv(TAB / "hyperparameter_robustness.csv").round(3), hide_index=True); st.image(str(RES / "figures" / "fig23_size_orders.png"))

elif page == "Test results":
    st.header("Held-out test (2025-01-01 -> 2026-04-06)")
    if not HAS_TEST: st.warning("Test results are not part of this package (Part 2 deliverable).")
    else:
        T = csv(RES / "test_predictions.csv", parse_dates=["date"]); tp = csv(TAB / "test_pooled_metrics.csv")
        st.dataframe(tp.round(3), hide_index=True, width="stretch")
        sid = st.selectbox("Station", sorted(T.station.unique())); ms = st.multiselect("Models", MODELS, default=["ARIMA", "Persistence"])
        d = T[T.station == sid]; fig = go.Figure(); o = d[d.model == "ARIMA"]
        fig.add_trace(go.Scatter(x=o.date, y=o.y, mode="markers", name="observed", marker=dict(color="#222", size=5)))
        for mo in ms: q = d[d.model == mo]; fig.add_trace(go.Scatter(x=q.date, y=q.pred, mode="lines", name=mo, line=dict(color=COL[mo])))
        fig.update_layout(height=420, yaxis_title="PM2.5 (ug/m3)"); st.plotly_chart(fig, width="stretch")
        st.image(str(RES / "figures" / "fig17_test_results.png")); st.dataframe(csv(TAB / "test_monthly_metrics.csv").pivot(index="month", columns="model", values="RMSE").round(2))

elif page == "Forecast lab":
    st.header("Forecast lab - fit a model live")
    from common import DEV_END, TEST_START, GAP_DAYS
    from tsdata import load_model_table, station_grid
    from models import fit, one_step, persistence, metrics, clip_pred
    sel = csv(TAB / "selected_stations.csv"); names = {int(r.id): f"{r.sensor_name} ({r.id})" for r in sel.itertuples()}
    c = st.columns(4); sid = c[0].selectbox("Station", list(names), format_func=names.get); p = c[1].slider("AR order p", 0, 3, 1); d = c[2].slider("Differencing d", 0, 1, 0); q = c[3].slider("MA order q", 0, 3, 1)
    if p == 0 and q == 0 and d == 0: st.warning("(0,0,0) is the constant-mean model.")
    @st.cache_data
    def run(sid, p, d, q):
        tsd = load_model_table(True); y, _, _ = station_grid(tsd, sid); te = DEV_END - pd.Timedelta(days=GAP_DAYS); yf = y.copy(); yf.loc[te + pd.Timedelta(days=1):DEV_END] = np.nan
        r = fit(y.loc[:te], (p, d, q)); pr = one_step(r, yf, TEST_START, y.index.max()); pr = pd.Series(clip_pred(pr.values), index=pr.index)
        pe = persistence(yf, TEST_START, y.index.max()); yt = y.loc[TEST_START:].dropna()
        return yt, pr.reindex(yt.index), pe.reindex(yt.index), r.params.round(3).to_dict(), r.aic
    try:
        yt, pr, pe, params, aic = run(sid, p, d, q)
        m1, m2 = metrics(yt.values, pr.values), metrics(yt.values, pe.values); k = st.columns(4)
        kpi(k[0], f"{m1['RMSE']:.2f}", "RMSE of your model"); kpi(k[1], f"{m2['RMSE']:.2f}", "RMSE of persistence"); kpi(k[2], f"{(1 - m1['RMSE'] / m2['RMSE']) * 100:.1f}%", "skill vs persistence"); kpi(k[3], f"{aic:.0f}", "AIC (training window)")
        fig = go.Figure([go.Scatter(x=yt.index, y=yt.values, mode="markers", name="observed", marker=dict(color="#222", size=5)), go.Scatter(x=pr.index, y=pr.values, name=f"ARIMA{(p, d, q)}", line=dict(color="#c0504d")), go.Scatter(x=pe.index, y=pe.values, name="persistence", line=dict(color="#e69f00", dash="dot"))])
        fig.update_layout(height=430, yaxis_title="PM2.5 (ug/m3)"); st.plotly_chart(fig, width="stretch"); st.json(params)
        st.caption("Fitted on data up to 2024-12-28 (3-day gap before the test); one-day-ahead rolling forecasts; missing days are handled by the Kalman filter, never interpolated.")
    except Exception as e: st.error(f"Could not fit this configuration: {e}")

else:
    st.header("Ablation and explainability")
    ab = csv(RES / "ablation.csv"); ax = st.selectbox("Axis", sorted(ab.axis.unique())); st.dataframe(ab[ab.axis == ax][["variant", "baseline_for_delta", "delta_RMSE_mean", "delta_RMSE_ci95_low", "delta_RMSE_ci95_high", "delta_RMSE_median"]].round(3), hide_index=True, width="stretch")
    st.image(str(RES / "figures" / "fig19_ablation.png"))
    if have(TAB / "permutation_importance_summary.csv"):
        pi = csv(TAB / "permutation_importance_summary.csv"); pi = pi[pi.model.str.contains("lag1")].sort_values("median")
        st.plotly_chart(px.bar(pi, x="median", y="feature", orientation="h", title="ARMAX (lag-1) permutation importance (median dRMSE)", height=420), width="stretch")
        st.dataframe(csv(TAB / "ranking_stability_summary.csv").round(3), hide_index=True, width="stretch")
        st.subheader("Local explanations (test)"); st.dataframe(csv(TAB / "local_explanations_test.csv").round(2), hide_index=True, width="stretch")
