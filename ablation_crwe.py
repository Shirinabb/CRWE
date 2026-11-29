"""Ablation of CRWE. Usage: python ablation_crwe.py FINAL3 [out.csv]
Variants (all: window picked on first VAL=40%, gain on remaining 60% vs validation-selected best base):
 full            default CRWE (MAE objective, simplex grid 0.1, STEP 168, window by validation)
 fixed_720/2160/8760/all   no window selection, one fixed window
 mse_obj         weights minimise MSE instead of MAE
 selection_only  one-hot weights (pick the single best base model in the window)
 grid_0.05       finer simplex grid
 equal_weights   no optimisation (reference)
 no_h_guard      labels up to t0 used (ignores horizon gap; LEAKS for h>1) -> diagnostic only
 oracle_block    weights fitted on the block being predicted (non-causal) -> UPPER BOUND, not a usable method"""
import sys, glob, os, re, numpy as np, pandas as pd
VAL=0.4; STEP=168; WINS=(720,2160,4320,8760,10**9)
BASE=['pred_ridge','pred_lgbm','pred_xgb']
def grid(k): return np.array([(i/k,j/k,(k-i-j)/k) for i in range(k+1) for j in range(k+1-i)])
G10,G20=grid(10),grid(20); ONE=np.eye(3)
mae=lambda a,b: float(np.mean(np.abs(a-b)))
def best_w(P,y,G,obj):
    R=P@G.T-y[:,None]
    s=np.abs(R).mean(0) if obj=='mae' else (R**2).mean(0)
    return G[np.argmin(s)]
def roll(P,y,h,win,G=G10,obj='mae',guard=True,oracle=False):
    N=len(y); out=np.empty(N)
    for t0 in range(0,N,STEP):
        if oracle: a,b=t0,min(t0+STEP,N); w=best_w(P[a:b],y[a:b],G,obj)
        else:
            e=t0-h if guard else t0
            w=best_w(P[max(0,e-win):e],y[max(0,e-win):e],G,obj) if e>=200 else np.full(3,1/3)
        out[t0:t0+STEP]=P[t0:t0+STEP]@w
    return out
def pick(P,y,h,V,**kw):
    win=min((mae(roll(P,y,h,w,**kw)[V],y[V]),w) for w in WINS)[1]
    return roll(P,y,h,win,**kw),win
root=sys.argv[1]; outf=sys.argv[2] if len(sys.argv)>2 else os.path.join(root,'ablation_crwe.csv')
rows=[]
for f in sorted(glob.glob(os.path.join(root,'**','predictions.csv'),recursive=True)):
    p=f.replace('\\','/')
    if not re.search(r'Output03_[^/]+/(NSW1|SA1)/[^/]*_h\d+/predictions\.csv$',p): continue
    D=pd.read_csv(f); y=D.y_true.values; P=D[BASE].values
    h=int(re.search(r'_h(\d+)',p).group(1)); tg=p.split('/')[-2].rsplit('_h',1)[0]
    rg=[x for x in p.split('/') if x in('NSW1','SA1')][0]
    n=int(len(D)*VAL); V=slice(0,n); E=slice(n,None)
    bi=int(np.argmin([mae(P[V,j],y[V]) for j in range(3)])); base=mae(P[E,bi],y[E])
    out={'full':pick(P,y,h,V)[0],
         'mse_obj':pick(P,y,h,V,obj='mse')[0],
         'selection_only':pick(P,y,h,V,G=ONE)[0],
         'grid_0.05':pick(P,y,h,V,G=G20)[0],
         'equal_weights':P.mean(1),
         'no_h_guard(diagnostic,leaks)':pick(P,y,h,V,guard=False)[0],
         'oracle_block(UPPER BOUND)':roll(P,y,h,0,oracle=True)}
    for w in (720,2160,8760,10**9): out[f'fixed_{w if w<10**9 else "all"}']=roll(P,y,h,w)
    for k,v in out.items():
        rows.append(dict(target=tg,region=rg,horizon=h,variant=k,MAE=mae(v[E],y[E]),MAE_best_base=base,
                         gain_vs_best_base_pct=100*(1-mae(v[E],y[E])/base)))
    print('done',tg,rg,h,flush=True)
R=pd.DataFrame(rows); R.to_csv(outf,index=False)
S=R.pivot_table(index='variant',values='gain_vs_best_base_pct',aggfunc=['median','mean','min','max']).round(2)
S['wins_over_full']=[(R[R.variant==v].set_index(['target','region','horizon']).MAE<R[R.variant=='full'].set_index(['target','region','horizon']).MAE).sum() for v in S.index]
print(S.to_string()); S.to_csv(outf.replace('.csv','_summary.csv'))
print('saved',outf)
