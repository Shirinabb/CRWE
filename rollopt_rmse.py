"""RMSE for RollOpt and its rivals (separate script; does NOT touch rollopt.csv).
Usage: python rollopt_rmse.py <folder_with_predictions> <out.csv>
Needs predictions_rollopt.csv (made by rollopt_eval.py) next to each predictions(_plus).csv.
Same split as rollopt_eval.py: first 40% = selection, last 60% = evaluation.
Best base model is chosen on the first 40% by MAE (same rule as rollopt_eval.py).
DM test: squared-error loss, HAC lag h-1, Harvey correction, two-sided t, 5%."""
import sys, glob, os, re, numpy as np, pandas as pd
from scipy import stats
VAL = 0.4
BASE = ['pred_ridge', 'pred_lgbm', 'pred_xgb']
mae = lambda a, b: float(np.mean(np.abs(a - b)))
rmse = lambda a, b: float(np.sqrt(np.mean((a - b) ** 2)))

def dm_sq(e1, e2, h):
    d = e1 ** 2 - e2 ** 2
    n = len(d); d0 = d - d.mean(); L = max(h - 1, 0)
    v = np.sum(d0 * d0) / n
    for k in range(1, L + 1):
        v += 2 * (1 - k / (L + 1)) * np.sum(d0[k:] * d0[:-k]) / n
    s = d.mean() / np.sqrt(max(v, 1e-18) / n) * np.sqrt((n + 1 - 2 * h + h * (h - 1) / n) / n)
    return s, 2 * (1 - stats.t.cdf(abs(s), n - 1))  # s<0 => model1 has lower loss

rows = []
for f in sorted(glob.glob(os.path.join(sys.argv[1], '**', 'predictions_rollopt.csv'), recursive=True)):
    d = os.path.dirname(f)
    src = os.path.join(d, 'predictions_plus.csv')
    if not os.path.exists(src):
        src = os.path.join(d, 'predictions.csv')
    if not os.path.exists(src):
        print('skip (no base predictions)', f); continue
    R = pd.read_csv(f); D = pd.read_csv(src)
    if len(R) != len(D) or not set(['y_true'] + BASE) <= set(D.columns):
        print('skip (mismatch)', f); continue
    if not np.allclose(R.y_true.values, D.y_true.values):
        print('skip (y_true differs)', f); continue
    p = d.replace('\\', '/').split('/')
    h = int(re.search(r'_h(\d+)$', [x for x in p if re.match(r'.*_h\d+$', x)][0]).group(1))
    tg = [x for x in p if re.match(r'.*_h\d+$', x)][0].rsplit('_h', 1)[0]
    rg = [x for x in p if x in ('NSW1', 'SA1')][0]
    y = D.y_true.values; P = D[BASE].values; ro = R.pred_rollopt.values
    n = int(len(D) * VAL); V = slice(0, n); E = slice(n, None)
    bi = int(np.argmin([mae(P[V, j], y[V]) for j in range(3)]))
    riv = {'best_base(val)': P[:, bi], 'equal_weight': P.mean(1)}
    for c, nm in [('pred_invmae', 'invmae'), ('pred_stack', 'stack'), ('pred_ensemble', 'OSGE')]:
        if c in D: riv[nm] = D[c].values
    r = dict(target=tg, region=rg, horizon=h, RMSE_rollopt=rmse(ro[E], y[E]))
    for k, v in riv.items():
        s, pv = dm_sq(ro[E] - y[E], v[E] - y[E], h)
        r[f'RMSE_{k}'] = rmse(v[E], y[E])
        r[f'gain_rmse_vs_{k}_%'] = 100 * (1 - r['RMSE_rollopt'] / r[f'RMSE_{k}'])
        r[f'DMsq_{k}'] = 'better' if (pv < .05 and s < 0) else 'worse' if (pv < .05 and s > 0) else 'n.s.'
    rows.append(r)

O = pd.DataFrame(rows).sort_values(['target', 'region', 'horizon'])
O.to_csv(sys.argv[2], index=False)
print(len(O), 'scenarios')
for k in [c[5:] for c in O.columns if c.startswith('DMsq_')]:
    c = O[f'DMsq_{k}']
    print(f'vs {k}: better/worse/n.s. =', (c == 'better').sum(), (c == 'worse').sum(), (c == 'n.s.').sum(),
          '| mean RMSE gain %', round(O[f'gain_rmse_vs_{k}_%'].mean(), 2))
