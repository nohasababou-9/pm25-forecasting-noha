# PM2.5 forecasting with AR / MA / ARMA / ARIMA — M1 Data Science mini-project

Members: TALEB Razika, SABABOU Noha Tammela, YACEF Shiraz Zouina (Group 3), AYAD Sarah (Group 1); professor BELATTAR Khadidja. Edit `report/authors.tex` to change them.

## Layout
- `data/` raw file (`combined_gee_pm25.csv`), shared teacher files (`shared/`), cleaned file (`clean_pm25.csv`), GEE daily covariates. The data files are not in Git (see Data).
- `src/` pipeline `s01`…`s11` (audit, outliers/coherence, splits, temporal CV, random/spatial CV, final test, ablation, statistics, explainability, figures, LaTeX assets).
- `results/` CSV/JSON outputs (copies in `results/B03-XX/` and `results/consolidated/`), `tables/`, `figures/`.
- `report/` LaTeX (`part2.tex` = Part 2 report, PDF included).

## Data
Source: Kaggle, TODO_ADD_DATASET_LINK. Before running, place these files:
- `data/combined_gee_pm25.csv`
- `data/gee_features_daily.csv`
- `data/shared/shared_cleaned_dataset.csv`, `folds_temporal.json`, `folds_spatial.json`, `folds_standard.json`

`data/clean_pm25.csv` is created by the pipeline.

## Reproduce (Python 3.13.18)
```
git clone TODO_ADD_REPOSITORY_URL pm25 && cd pm25
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python run_all.py --no-latex       # recorded run: about 15 min on 2 CPUs, including a test step now skipped
cd report && pdflatex part2.tex    # run 3 times
```

## Test period
Test results (>= 2025-01-01) are not part of the Part 2 package. `python run_all.py --final` evaluates them, for the final deliverable only. Seed 42; orders are selected by AIC on the training window only.

## Assumptions
Reports are in English (as in the project description). Sentinel removal and the 100-valid-day station filter reproduce the teacher's shared dataset exactly (40,393 rows, 80 stations). Setting 20 isolated spikes to missing then leaves 40,373 valid target values.
