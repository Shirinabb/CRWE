"""Sensitivity of CRWE (rolling-optimal weights, causal) to its own knobs.
Usage: python crwe_sensitivity.py <folder with Output03_* dirs> <out_dir>
Knobs: STEP (re-weighting period) in {24,168,720}; VAL (validation share) in {0.2,0.3,0.4};
window set WINS in {all, short (720,2160), long (4320,8760,10^9)}.
Per (target, region, horizon, STEP, WINS, VAL): window chosen on the validation part only;
gain reported on the evaluation part only vs best_base chosen on validation.
Labels at row t are used only if index <= t-h (no leakage)."""
import sys, glob, os, re, numpy as np, pandas as pd
G = np.array([(i/10, j/10, (10-i-j)/10) for i in range(11) for j in range(11-i)])
BASE = ['pred_ridge', 'pred_lgbm', 'pred_xgb']
mae = lambda a, b: float(np.mean(np.abs(a-b)))
STEPS = [24, 168, 720]
VALS = [0.2, 0.3, 0.4]
WINSETS = {'all': (720, 2160, 4320, 8760, 10**9), 'short': (720, 2160), 'long': (4320, 8760, 10**9)}

def best_w(P, y): return G[np.argmin(np.abs(P@G.T-y[:, None]).mean(0))]

def rollopt(P, y, h, win, step):
    N = len(y); out = np.empty(N)
    for t0 in range(0, N, step):
        e = t0-h
        w = best_w(P[max(0, e-win):e], y[max(0, e-win):e]) if e >= 200 else np.full(3, 1/3)
        out[t0:t0+step] = P[t0:t0+step] @ w
    return out

rows = []
root, out = sys.argv[1], sys.argv[2]
os.makedirs(out, exist_ok=True)
for f in sorted(glob.glob(os.path.join(root, '**', 'predictions.csv'), recursive=True)):
    p = f.replace('\\', '/')
    if not re.search(r'Output03_[^/]+/(NSW1|SA1)/[^/]*_h\d+/predictions\.csv$', p): continue
    D = pd.read_csv(f)
    y = D.y_true.values; P = D[BASE].values
    h = int(re.search(r'_h(\d+)', p).group(1))
    tg = p.split('/')[-2].rsplit('_h', 1)[0]
    rg = p.split('/')[-4+1] if False else [x for x in p.split('/') if x in ('NSW1', 'SA1')][0]
    cache = {}
    for step in STEPS:
        for w in (720, 2160, 4320, 8760, 10**9):
            cache[(step, w)] = rollopt(P, y, h, w, step)
    for VAL in VALS:
        n = int(len(D)*VAL); V = slice(0, n); E = slice(n, None)
        bi = int(np.argmin([mae(P[V, j], y[V]) for j in range(3)]))
        base_e = mae(P[E, bi], y[E])
        for step in STEPS:
            for wn, wins in WINSETS.items():
                win = min((mae(cache[(step, w)][V], y[V]), w) for w in wins)[1]
                ro = cache[(step, win)]
                rows.append(dict(target=tg, region=rg, horizon=h, VAL=VAL, STEP=step,
                                 WINS=wn, window=win, MAE_crwe=mae(ro[E], y[E]),
                                 MAE_best_base=base_e,
                                 gain_vs_best_base_pct=100*(1-mae(ro[E], y[E])/base_e)))
    print('done', tg, rg, h, flush=True)
R = pd.DataFrame(rows)
R.to_csv(os.path.join(out, 'crwe_sensitivity_all.csv'), index=False)
# default setting of the paper: VAL=0.4, STEP=168, WINS=all
D0 = R[(R.VAL == 0.4) & (R.STEP == 168) & (R.WINS == 'all')]
D0.to_csv(os.path.join(out, 'crwe_default.csv'), index=False)
# spread of gain across all knob settings, per scenario
S = R.groupby(['target', 'region', 'horizon']).gain_vs_best_base_pct.agg(['min', 'max', 'median']).round(2)
S.to_csv(os.path.join(out, 'crwe_spread.csv'))
print(D0[['target', 'region', 'horizon', 'window', 'gain_vs_best_base_pct']].round(2).to_string(index=False))
print(S.to_string())
