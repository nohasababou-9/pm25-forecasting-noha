"""Shared helpers for the PM2.5 AR/MA mini-project (Master 1 Data Science, 2026-2027).

Every script imports this module, so paths, seeds, cleaning constants and the fold
definitions are defined exactly once.
"""
from __future__ import annotations
import hashlib, json, os, random, platform, warnings
from pathlib import Path
import numpy as np
import pandas as pd

SEED = 42
FINAL = os.environ.get("FINAL_EVAL") == "1"   # set by run_all.py --final; Part 2 never evaluates the test period
random.seed(SEED); np.random.seed(SEED)

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
RES = ROOT / "results"
FIG = RES / "figures"
TAB = RES / "tables"
for p in (RES, FIG, TAB):
    p.mkdir(parents=True, exist_ok=True)

RAW_FILE = DATA / "combined_gee_pm25.csv"
SHARED_FILE = DATA / "shared" / "shared_cleaned_dataset.csv"
CLEAN_FILE = DATA / "clean_pm25.csv"

# ---- cleaning constants (fixed a priori, never learned from validation/test data) ----
PM_MIN_EXCL, PM_MAX_EXCL = 0.0, 500.0     # brief 5.1: remove PM2.5 <= 0 or >= 500 (sentinels)
MIN_OBS_STATION = 100                      # stations with fewer valid observations are excluded
DEV_END = pd.Timestamp("2024-12-31")       # last development day; 2025-01-01 -> test (shared protocol)
TEST_START = pd.Timestamp("2025-01-01")
GAP_DAYS = 3                               # gap (days) between a training block and its validation block (3 days, as in the accepted Part 1)
# validation blocks of the shared temporal protocol (first day of each block)
VAL_STARTS = [pd.Timestamp(d) for d in ("2019-05-04", "2020-10-25", "2021-11-08", "2023-03-30", "2024-02-21")]

# ---- error-spike rule constants (see s02_outliers.py) ----
SPIKE_RATIO = 8.0          # value > 8 x median of neighbouring stations on the same day
SPIKE_MIN = 100.0          # and above 100 ug/m3 in absolute terms
SPIKE_NEIGH_KM = 60.0      # neighbourhood radius
SPIKE_MIN_NEIGH = 3        # at least 3 neighbours observed that day ...
SPIKE_CLOSE_KM = 10.0      # ... or at least one collocated neighbour (<= 10 km)
SPIKE_TEMP_RATIO = 0.35    # previous/next observation of the station (<=3 days) below 35 % of the value

EXOG_FAMILIES = {
    "AOD": ["AOD"],
    "S5P_gases": ["NO2", "CO", "O3"],
    "Meteorology": ["temperature_celsius", "pressure_mb", "wind_u", "wind_v"],
    "Calendar": ["doy_sin", "doy_cos", "dow_sin", "dow_cos"],
}


def haversine_km(lat1, lon1, lat2, lon2):
    r = 6371.0
    p1, p2 = np.radians(lat1), np.radians(lat2)
    dphi = p2 - p1
    dl = np.radians(lon2) - np.radians(lon1)
    a = np.sin(dphi / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dl / 2) ** 2
    return 2 * r * np.arcsin(np.sqrt(a))


def region_of(lat: float, lon: float) -> str:
    if lon > 5:
        return "Sardinia"
    if lat > 40.5:
        return "Catalonia"
    if lon < -2.2:
        return "Andalusia"
    return "Levante"


def load_raw() -> pd.DataFrame:
    df = pd.read_csv(RAW_FILE, parse_dates=["date"])
    return df.rename(columns={"pm25": "target"})


def load_clean() -> pd.DataFrame:
    return pd.read_csv(CLEAN_FILE, parse_dates=["date"])


def save_json(obj, path):
    def conv(o):
        if isinstance(o, (np.integer,)): return int(o)
        if isinstance(o, (np.floating,)): return None if np.isnan(o) else float(o)
        if isinstance(o, (pd.Timestamp,)): return o.strftime("%Y-%m-%d")
        if isinstance(o, (np.ndarray,)): return o.tolist()
        raise TypeError(type(o))
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False, default=conv)


def config_hash() -> str:
    """SHA-256 (12 hex chars) of the constants that define the experiment."""
    cfg = [SEED, PM_MIN_EXCL, PM_MAX_EXCL, MIN_OBS_STATION, str(DEV_END), str(TEST_START), GAP_DAYS, [str(d) for d in VAL_STARTS],
           SPIKE_RATIO, SPIKE_MIN, SPIKE_NEIGH_KM, SPIKE_MIN_NEIGH, SPIKE_CLOSE_KM, SPIKE_TEMP_RATIO, EXOG_FAMILIES]
    return hashlib.sha256(json.dumps(cfg).encode()).hexdigest()[:12]


def _ram_gb():
    try:
        return round(os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 1e9, 1)
    except (AttributeError, ValueError, OSError):   # not available on Windows
        return "unknown"


def env_info() -> dict:
    import sklearn, scipy, statsmodels
    return {"python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__,
            "scipy": scipy.__version__, "sklearn": sklearn.__version__, "statsmodels": statsmodels.__version__,
            "platform": platform.platform(), "cpu_count": os.cpu_count(), "machine": platform.machine(), "processor": platform.processor() or "unknown",
            "ram_gb": _ram_gb(), "seed": SEED, "run_date": pd.Timestamp.now().strftime("%Y-%m-%d"), "config_hash": config_hash()}


def temporal_blocks():
    """Expanding-window temporal folds: list of dicts with train_end, val_start, val_end."""
    out = []
    for k, vs in enumerate(VAL_STARTS):
        ve = (VAL_STARTS[k + 1] - pd.Timedelta(days=1)) if k + 1 < len(VAL_STARTS) else DEV_END
        out.append({"fold": k, "train_end": vs - pd.Timedelta(days=GAP_DAYS + 1), "val_start": vs, "val_end": ve})
    return out


def style_matplotlib():
    import matplotlib as mpl
    mpl.rcParams.update({
        "figure.dpi": 110, "savefig.dpi": 200, "savefig.bbox": "tight",
        "font.size": 9.5, "axes.titlesize": 10.5, "axes.labelsize": 9.5,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.alpha": 0.25, "legend.frameon": False,
        "axes.prop_cycle": mpl.cycler(color=["#1f4e79", "#c0504d", "#2e8b57", "#e69f00", "#7b5ea7", "#56b4e9", "#555555"]),
    })
    warnings.filterwarnings("ignore")


def savefig(fig, name):
    fig.savefig(FIG / name)
    import matplotlib.pyplot as plt
    plt.close(fig)
