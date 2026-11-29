"""MAE and RMSE of the individual base models (Ridge, LightGBM, XGBoost) versus RollOpt.
Read-only: does not change any existing file.
Usage: python base_models_compare.py <folder_with_predictions> <out.csv>
Evaluation part = last 60% of each scenario (same split as rollopt_eval.py).
DM test on absolute error (MAE) and squared error (RMSE): HAC lag h-1, Harvey correction, two-sided 5%.
Sign: s < 0 means RollOpt has lower loss."""
import sys, glob, os, re, numpy as np, pandas as pd
from scipy import stats

VAL = 0.4
BASE = {'Ridge': 'pred_ridge', 'LightGBM': 'pred_lgbm', 'XGBoost': 'pred_xgb'}


def dm(d, h):
    n = len(d); d0 = d - d.mean(); L = max(h - 1, 0)
    v = np.sum(d0 * d0) / n
    for k in range(1, L + 1):
        v += 2 * (1 - k / (L + 1)) * np.sum(d0[k:] * d0[:-k]) / n
    s = d.mean() / np.sqrt(max(v, 1e-18) / n) * np.sqrt((n + 1 - 2 * h + h * (h - 1) / n) / n)
    return s, 2 * (1 - stats.t.cdf(abs(s), n - 1))


def verdict(s, p):
    return 'better' if (p < .05 and s < 0) else 'worse' if (p < .05 and s > 0) else 'n.s.'


rows = []
for f in sorted(glob.glob(os.path.join(sys.argv[1], '**', 'predictions_rollopt.csv'), recursive=True)):
    d = os.path.dirname(f)
    src = os.path.join(d, 'predictions_plus.csv')
    if not os.path.exists(src):
        src = os.path.join(d, 'predictions.csv')
    if not os.path.exists(src):
        print('skip (no base predictions)', f); continue
    R = pd.read_csv(f); D = pd.read_csv(src)
    if len(R) != len(D) or 'y_true' not in D or not set(BASE.values()) <= set(D.columns):
        print('skip (mismatch)', f); continue
    if not np.allclose(R.y_true.values, D.y_true.values):
        print('skip (y_true differs)', f); continue
    parts = d.replace('\\', '/').split('/')
    tag = [x for x in parts if re.match(r'.*_h\d+$', x)][0]
    h = int(re.search(r'_h(\d+)$', tag).group(1))
    tg = tag.rsplit('_h', 1)[0]
    rg = [x for x in parts if x in ('NSW1', 'SA1')][0]
    y = D.y_true.values; ro = R.pred_rollopt.values
    n = int(len(D) * VAL); E = slice(n, None)
    yE = y[E]; roE = ro[E]
    r = dict(target=tg, region=rg, horizon=h,
             MAE_RollOpt=np.mean(np.abs(roE - yE)), RMSE_RollOpt=np.sqrt(np.mean((roE - yE) ** 2)))
    for name, col in BASE.items():
        pE = D[col].values[E]
        mae_b = np.mean(np.abs(pE - yE)); rmse_b = np.sqrt(np.mean((pE - yE) ** 2))
        s1, p1 = dm(np.abs(roE - yE) - np.abs(pE - yE), h)
        s2, p2 = dm((roE - yE) ** 2 - (pE - yE) ** 2, h)
        r[f'MAE_{name}'] = mae_b
        r[f'RMSE_{name}'] = rmse_b
        r[f'gainMAE_vs_{name}_%'] = 100 * (1 - r['MAE_RollOpt'] / mae_b)
        r[f'gainRMSE_vs_{name}_%'] = 100 * (1 - r['RMSE_RollOpt'] / rmse_b)
        r[f'DMabs_vs_{name}'] = verdict(s1, p1)
        r[f'DMsq_vs_{name}'] = verdict(s2, p2)
    rows.append(r)

O = pd.DataFrame(rows).sort_values(['target', 'region', 'horizon'])
O.to_csv(sys.argv[2], index=False)
print(len(O), 'scenarios')
for name in BASE:
    for kind in ['DMabs', 'DMsq']:
        c = O[f'{kind}_vs_{name}']
        print(f'RollOpt vs {name} [{kind}]: better/worse/n.s. =',
              (c == 'better').sum(), (c == 'worse').sum(), (c == 'n.s.').sum())
    print(f'  mean MAE gain % vs {name}:', round(O[f'gainMAE_vs_{name}_%'].mean(), 2),
          '| mean RMSE gain %:', round(O[f'gainRMSE_vs_{name}_%'].mean(), 2))
