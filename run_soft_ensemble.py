from __future__ import annotations
import argparse, os, json
import numpy as np
import pandas as pd

from src.io import load_hourly_csv
from src.features import ensure_share_re_dem, add_time_features, add_lag_rolling, make_supervised, select_feature_columns
from src.models import build_models
from src.ensemble import online_soft_ensemble
from src.metrics import mae, rmse, mape
from src.plots import plot_weights, plot_pred_vs_true, plot_metrics_bar

def time_split(df: pd.DataFrame, train_frac=0.70, cal_frac=0.15):
    n = len(df)
    n_train = int(n*train_frac)
    n_cal   = int(n*cal_frac)
    train = df.iloc[:n_train].copy()
    cal   = df.iloc[n_train:n_train+n_cal].copy()
    test  = df.iloc[n_train+n_cal:].copy()
    return train, cal, test

def run_one_region(df: pd.DataFrame, region_name: str, target: str, horizons: list[int], outdir: str,
                   models_sel: list[str], beta: float, ema_alpha: float):
    region_dir = os.path.join(outdir, region_name)
    os.makedirs(region_dir, exist_ok=True)

    results = []
    for h in horizons:
        dfh = df.copy()
        dfh = add_time_features(dfh)
        dfh = add_lag_rolling(dfh, target=target)
        dfh = make_supervised(dfh, target=target, horizon=h)
        dfh = dfh.dropna().reset_index(drop=True)

        feat_cols = select_feature_columns(dfh, target=target)
        train, cal, test = time_split(dfh)

        Xtr, ytr = train[feat_cols].values, train[f'{target}_y'].values
        Xte, yte = test[feat_cols].values,  test[f'{target}_y'].values

        models = build_models(models_sel)
        preds_test = {}

        for name, bm in models.items():
            bm.fit(Xtr, ytr)
            preds_test[name] = bm.predict(Xte)

        yhat_ens, model_names, W, E = online_soft_ensemble(preds_test, yte, horizon=h, beta=beta, ema_alpha=ema_alpha)

        row = {'region': region_name, 'horizon': h}
        for name in model_names:
            row[f'MAE_{name}']  = mae(yte, preds_test[name])
            row[f'RMSE_{name}'] = rmse(yte, preds_test[name])
        row['MAE_ens']  = mae(yte, yhat_ens)
        row['RMSE_ens'] = rmse(yte, yhat_ens)
        row['MAPE_ens'] = mape(yte, yhat_ens)
        results.append(row)

        hdir = os.path.join(region_dir, f'{target}_h{h}')
        os.makedirs(hdir, exist_ok=True)

        pd.DataFrame({
            'time': test['time'].values,
            'y_true': yte,
            **{f'pred_{k}': v for k,v in preds_test.items()},
            'pred_ensemble': yhat_ens
        }).to_csv(os.path.join(hdir, 'predictions.csv'), index=False)

        np.save(os.path.join(hdir, 'weights.npy'), W)
        np.save(os.path.join(hdir, 'ema_losses.npy'), E)
        json.dump({'models': model_names, 'beta': beta, 'ema_alpha': ema_alpha, 'features': feat_cols},
                  open(os.path.join(hdir, 'run_config.json'), 'w', encoding='utf-8'), indent=2)

        Nplot = min(400, len(test))
        T = test['time'].values[:Nplot]
        plot_weights(T, model_names, W[:Nplot], os.path.join(hdir, 'weights.png'))
        plot_pred_vs_true(T, yte[:Nplot], {k:v[:Nplot] for k,v in preds_test.items()}, yhat_ens[:Nplot],
                          os.path.join(hdir, 'pred_vs_true.png'))

        names = [*model_names, 'ensemble']
        vals  = [row[f'MAE_{n}'] for n in model_names] + [row['MAE_ens']]
        plot_metrics_bar(names, vals, f'{region_name} {target} h={h} MAE', os.path.join(hdir, 'mae_bar.png'))

    dfres = pd.DataFrame(results)
    dfres.to_csv(os.path.join(region_dir, 'summary_metrics.csv'), index=False)
    return dfres

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--nsw-file', required=True)
    p.add_argument('--sa-file', required=True)
    p.add_argument('--target', default='share_RE_dem')
    p.add_argument('--horizons', nargs='+', type=int, default=[24,168,720])
    p.add_argument('--out', default='Output02')
    p.add_argument('--models', nargs='+', default=['ridge','lgbm','xgb'], choices=['ridge','lgbm','xgb'])
    p.add_argument('--beta', type=float, default=6.0)
    p.add_argument('--ema-alpha', type=float, default=0.10)
    args = p.parse_args()

    os.makedirs(args.out, exist_ok=True)
    nsw = ensure_share_re_dem(load_hourly_csv(args.nsw_file))
    sa  = ensure_share_re_dem(load_hourly_csv(args.sa_file))

    res_nsw = run_one_region(nsw, 'NSW1', args.target, args.horizons, args.out, args.models, args.beta, args.ema_alpha)
    res_sa  = run_one_region(sa,  'SA1',  args.target, args.horizons, args.out, args.models, args.beta, args.ema_alpha)

    allres = pd.concat([res_nsw, res_sa], ignore_index=True)
    allres.to_csv(os.path.join(args.out, 'ALL_summary_metrics.csv'), index=False)
    print('Done. Results saved to:', os.path.abspath(args.out))
    print(allres)

if __name__ == '__main__':
    main()
