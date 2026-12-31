"""Regenerates the results of the project: data audit -> cleaning -> splits -> CV -> test -> ablation -> stats -> explain -> figures.
Usage: python run_all.py   (about 15 minutes on 2 CPUs; writes results/ and results/figures/ and results/tables/)"""
import subprocess, sys, time, json
from pathlib import Path
ROOT = Path(__file__).resolve().parent; SRC = ROOT / "src"
STEPS = ["s01_audit", "s02_outliers_coherence", "s03_prepare_split", "s04_cv_temporal", "s05_random_spatial", "s06_final_test",
         "s07_ablation_sensitivity", "s08_consolidate_stats", "s09_explain", "s10_figures_exports"]
(ROOT / "results").mkdir(exist_ok=True)
tim = {}
for s in STEPS:
    t = time.time(); print(f"== {s}", flush=True)
    subprocess.run([sys.executable, str(SRC / f"{s}.py")], cwd=ROOT, check=True)
    tim[s] = round(time.time() - t, 1)
    json.dump(tim, open(ROOT / "results" / "timings.json", "w"), indent=1)
print("done")
