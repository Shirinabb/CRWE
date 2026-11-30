# CRWE: Causal Rolling-Window Ensemble for Electricity Forecasting

Code accompanying the CRWE Paper (Submitted on engineering applications in AI on june 2026/ revised on November 2026/ under Review/ Authors : Shirin Abbasi/Bahareh Rezazadeh/ Amir Masoud Rahmani).
Targets: DEMAND, NET_LOAD, share_RE_dem. Regions: NSW1, SA1. Horizons: 24, 168, 720 h.

## Data
Raw data (AEMO demand, NetLoad and SHARE_RE) are not redistributed here. Obtain them from the providers under their own terms.
The base-model forecasts (Ridge, LightGBM, XGBoost) used for the tables are the `predictions.csv` files, one per `Output03_<TARGET>/<REGION>/<TARGET>_h<H>/`.
Columns: `time, y_true, pred_ridge, pred_lgbm, pred_xgb, pred_ensemble`.
`pred_ensemble` is the earlier OSGE ensemble (EMA losses, softmax weights, beta = 6.0, alpha = 0.10); it is the OSGE comparator in the tables, not CRWE.

## Environment
Versions from the paper: numpy 1.26.4, pandas 2.2.2, scikit-learn 1.5.1, matplotlib 3.9.2, xgboost 2.1.1, lightgbm 4.5.0.
Install: `pip install -r requirements.txt`


## Step 0: base-model forecasts
`run_soft_ensemble.py` trains Ridge, LightGBM and XGBoost (70/15/15 time split) and writes `predictions.csv`, `summary_metrics.csv` and `ALL_summary_metrics.csv` per target.
It imports the `src/` package (`io, features, models, ensemble, metrics, plots`), which must be in the repository. 
Run once per target (DEMAND, NET_LOAD, share_RE_dem); `--target` selects it. Example:
`python run_soft_ensemble.py --nsw-file <NSW1.csv> --sa-file <SA1.csv> --target DEMAND --out Output03_DEMAND`
Not re-run in this release; the shipped `predictions.csv` files were checked against the `ALL_summary_metrics.csv` files (MAE agrees to <1e-5).

## Reproduce Tables 7, 8, 11 from the saved forecasts
Run from this folder. `<dir>` is the folder that contains `Output03_*/REGION/*_hH/` subfolders.

```
# 1. Each predictions.csv must also exist as predictions_plus.csv (the baseline scripts write to it)
#    Windows: copy predictions.csv predictions_plus.csv   |   Linux/macOS: cp predictions.csv predictions_plus.csv
#    add_baselines.py and add_adaptive.py take ONE target folder (e.g. Output03_DEMAND); run them three times.
python add_baselines.py <target_dir>        # EqualWeight, best-validation, InvMAE, Stacking
python add_adaptive.py <target_dir>         # Hedge, Fixed Share
python rollopt_eval.py <dir> rollopt.csv         # CRWE; writes predictions_rollopt.csv (needed next)
python rollopt_eval_all.py <dir> rollopt_eval_all.csv    # CRWE vs all baselines, MAE, DM tests (Tables 7, 8)
python rollopt_rmse.py <dir> rollopt_rmse.csv       # RMSE and DM, squared loss (Table 11)
python base_models_compare.py <dir> base_models_compare.csv  # CRWE vs each base model
```

Reference outputs:
- `results/rollopt_eval_all.csv` (Tables 7, 8)
- `results/rollopt_rmse.csv` (Table 11)
- `results/DEMAND|NET_LOAD|SHARE_RE/ALL_summary_metrics.csv`: base-model and OSGE MAE/RMSE per target.
The RMSE reference file must be produced with the scripts in this repository (InvMAE and Stacking columns depend on `add_baselines.py`).

## Extra analyses
- `crwe_sensitivity.py`: sensitivity to validation share, step and window set.
- `timing_crwe.py`: run time of the combination step.
- `ablation_crwe.py`: component ablation.
- `make_figures_fin.py`: figures.

## Retraining base models (needs raw data)
`features.py` and `main_run_full.py` are an additional pipeline (SARIMAX/LSTM variants). Not re-run for this release. 

## Method
CRWE: at each origin, weights of the three base models are convex and lie on a 0.1 simplex grid (66 combinations).
Weights minimise MAE over past labels with index < t − h. Weights are refreshed every 168 h. Base models are fixed.
Validation: first 40% of each series for selection; metrics on the last 60%.

