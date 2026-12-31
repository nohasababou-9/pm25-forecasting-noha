# PM2.5 forecasting with AR / MA / ARMA / ARIMA — M1 Data Science mini-project

Members: TALEB Razika, SABABOU Noha Tammela, YACEF Shiraz Zouina (Group 3), AYAD Sarah (Group 1). Professor: BELATTAR Khadidja.

## Contents
- `report/part2.pdf` — Part 2 report (data analysis, cleaning and validation design; 18 pages). Test period not evaluated.
- `report/final.pdf` — Final report (complete mini-project; 25 pages).
- `src/` — pipeline `s01`…`s10` plus `common.py`, `models.py`, `tsdata.py`, `experiments.py`.
- `results/` — CSV and JSON outputs; `results/tables/` (tables), `results/figures/` (figures).
- `app/app.py` — Streamlit interface (10 pages).
- `data/` — input files and the cleaned file written by the pipeline.
- `run_all.py` — runs the pipeline end to end.

The LaTeX sources are not included; the two PDFs are the report deliverables.

## Data
Source: Kaggle, "Air Quality Mediterranean Basin 2016–2026": https://www.kaggle.com/datasets/sarahameziane/air-quality-mediterranean-basin20162026/

Place these files in `data/` before running:
- `combined_gee_pm25.csv` (raw ground measurements merged with Google Earth Engine covariates)
- `gee_features_daily.csv`
- `shared/shared_cleaned_dataset.csv`, `shared/folds_temporal.json`, `shared/folds_spatial.json`, `shared/folds_standard.json` (teacher files)

`clean_pm25.csv` is written by the pipeline.

## Reproduce
```
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python run_all.py
streamlit run app/app.py           # optional interface
```
The recorded run used Python 3.13.18 on 2 CPUs and took about 14 minutes (`results/timings.json`). Seed 42 everywhere; every model order is selected by AIC on the training window only.

## Method in brief
- Cleaning: PM2.5 ≤ 0 or ≥ 500 µg m⁻³ removed (735 rows); stations with fewer than 100 valid days removed (40,393 rows, 80 stations, identical to the shared file). 20 isolated spikes are then set to missing for training only (40,373 values).
- Ten stations in four regions selected by a rule fixed in advance (`results/tables/selected_stations.csv`).
- Models: AR, MA, ARMA and ARIMA per station, with 30 candidate orders per station and fold. ARMAX (GEE covariates) is compared with ARMA on the validation blocks only (ablation). SARIMA and SARIMAX were not run. The full list is in Section 7.1 of the Final report.
- Validation: station-wise expanding windows with a 3-day gap (the project brief asks for 1 day; the reason is in the Part 2 report, Section 4). Spatial, cluster-blocked and random schemes are diagnostics.
- Test period: 2025-01-01 to 2026-04-06, evaluated once in `s06_final_test.py`. Part 2 results do not include it.

## Verification
The figures and tables in both PDFs were checked against the files in `results/` (summary tables, paired comparisons, ablation, test metrics, cleaning counts). Section 2 of the Final report (review of Part 1) describes an earlier package and was not re-checked here. Rerunning `python src/s10_figures_exports.py` reproduces every CSV and JSON table in `results/` exactly (the environment log is updated with the run's date and configuration hash).
