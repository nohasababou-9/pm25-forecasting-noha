"""Regenerates the whole project: data audit -> cleaning -> splits -> CV -> (test, --final only) -> ablation -> stats -> explain -> figures -> LaTeX assets -> PDFs.
Usage: python run_all.py [--no-latex] [--final]   (--final evaluates the test period: final deliverable only)"""
import os, subprocess, sys, time, json
from pathlib import Path
ROOT = Path(__file__).resolve().parent; SRC = ROOT / "src"
STEPS = ["s01_audit", "s02_outliers_coherence", "s03_prepare_split", "s04_cv_temporal", "s05_random_spatial", "s06_final_test",
         "s07_ablation_sensitivity", "s08_consolidate_stats", "s09_explain", "s10_figures_exports", "s11_latex_assets"]
FINAL = "--final" in sys.argv
os.environ["FINAL_EVAL"] = "1" if FINAL else "0"
if not FINAL: STEPS.remove("s06_final_test")
tim = {}
for s in STEPS:
    if not (SRC / f"{s}.py").exists(): continue
    t = time.time(); print(f"== {s}", flush=True)
    subprocess.run([sys.executable, str(SRC / f"{s}.py")], cwd=ROOT, check=True); tim[s] = round(time.time() - t, 1)
    (ROOT / "results").mkdir(exist_ok=True); json.dump(tim, open(ROOT / "results" / "timings.json", "w"), indent=1)
if (SRC / "s10_figures_exports.py").exists():
    subprocess.run([sys.executable, str(SRC / "s10_figures_exports.py")], cwd=ROOT, check=True)
if "--no-latex" not in sys.argv:
    for doc in (("part2", "final") if FINAL else ("part2",)):
        if (ROOT / "report" / f"{doc}.tex").exists():
            for _ in range(3): subprocess.run(["pdflatex", "-interaction=nonstopmode", f"{doc}.tex"], cwd=ROOT / "report", stdout=subprocess.DEVNULL)
subprocess.run([sys.executable, str(SRC / "s12_layout.py")], cwd=ROOT, check=True)
print("done")
