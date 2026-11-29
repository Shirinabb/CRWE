# CRWE: Causal Rolling-Window Ensemble for Electricity Forecasting

Code accompanying the Renewable Energy paper (title: Causality-Preserving Adaptive Ensemble Weighting for Energy Forecasting).
Targets: DEMAND, NET_LOAD, share_RE_dem. Regions: NSW1, SA1. Horizons: 24, 168, 720 h.

## Data
Raw data (AEMO demand, AEMO Market  weather) are not redistributed here. Obtain them from the providers under their own terms.
The base-model forecasts (Ridge, LightGBM, XGBoost) used for the tables are the `predictions.csv` files in `predictions/`.
Columns: `y_true, pred_ridge, pred_lgbm, pred_xgb`.

## Environment
Versions from the paper: numpy 1.26.4, pandas 2.2.2, scikit-learn 1.5.1, matplotlib 3.9.2, xgboost 2.1.1, lightgbm 4.5.0.
Install: `pip install -r requirements.txt`
Python version: [INSERT]

## Reproduce Tables 7, 8, 11 from the saved forecasts
Run from this folder. `<dir>` is the folder that contains `Output03_*/REGION/*_hH/` subfolders.

```
# 1. Each predictions.csv must also exist as predictions_plus.csv (the baseline scripts write to it)
#    Windows: copy predictions.csv predictions_plus.csv   |   Linux/macOS: cp predictions.csv predictions_plus.csv
python add_baselines.py <dir>               # EqualWeight, best-validation, InvMAE, Stacking
python add_adaptive.py <dir>                # Hedge, Fixed Share
python rollopt_eval.py <dir> ro.csv         # CRWE; writes predictions_rollopt.csv (needed next)
python rollopt_eval_all.py <dir> all.csv    # CRWE vs all baselines, MAE, DM tests (Tables 7, 8)
python rollopt_rmse.py <dir> rmse.csv       # RMSE and DM, squared loss (Table 11)
python base_models_compare.py <dir> bm.csv  # CRWE vs each base model
```

Reference outputs: `results/all.csv`, `results/rmse.csv`.

## Extra analyses
- `crwe_sensitivity.py`: sensitivity to validation share, step and window set.
- `timing_crwe.py`: run time of the combination step.
- `ablation_crwe.py`: component ablation.
- `make_figures_fin.py`: figures.

## Retraining base models (needs raw data)
`features.py` builds features; `main_run_full.py` trains Ridge, LightGBM, XGBoost (and SARIMAX/LSTM as in the code). Not re-run for this release.

## Method
CRWE: at each origin, weights of the three base models are convex and lie on a 0.1 simplex grid (66 combinations).
Weights minimise MAE over past labels with index < t − h. Weights are refreshed every 168 h. Base models are fixed.
Validation: first 40% of each series for selection; metrics on the last 60%.

## License
Code: [CHOOSE LICENSE]. Data remain under AEMO and ECMWF terms.
