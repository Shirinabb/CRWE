"""Rolling optimal-weight ensemble (causal) + DM tests.
Usage: python rollopt_eval.py <folder_with_predictions> <out.csv>
Weights: every STEP hours, convex weights (simplex grid 0.1) minimising MAE over a past
window; only labels with index <= t-h are used. Window chosen on first 40% (validation)."""
import sys,glob,os,re,numpy as np,pandas as pd
from scipy import stats
VAL=0.4;STEP=168;WINS=(720,2160,4320,8760,10**9)
G=np.array([(i/10,j/10,(10-i-j)/10) for i in range(11) for j in range(11-i)])
BASE=['pred_ridge','pred_lgbm','pred_xgb']
mae=lambda a,b:float(np.mean(np.abs(a-b)))
def best_w(P,y): return G[np.argmin(np.abs(P@G.T-y[:,None]).mean(0))]
def rollopt(P,y,h,win):
    N=len(y);out=np.empty(N)
    for t0 in range(0,N,STEP):
        e=t0-h
        w=best_w(P[max(0,e-win):e],y[max(0,e-win):e]) if e>=200 else np.full(3,1/3)
        out[t0:t0+STEP]=P[t0:t0+STEP]@w
    return out
def dm(e1,e2,h):
    d=np.abs(e1)-np.abs(e2);n=len(d);d0=d-d.mean();L=max(h-1,0)
    v=np.sum(d0*d0)/n
    for k in range(1,L+1): v+=2*(1-k/(L+1))*np.sum(d0[k:]*d0[:-k])/n
    s=d.mean()/np.sqrt(max(v,1e-18)/n)*np.sqrt((n+1-2*h+h*(h-1)/n)/n)
    return s,2*(1-stats.t.cdf(abs(s),n-1))   # s<0 => model1 has lower loss
rows=[]
for f in sorted(glob.glob(os.path.join(sys.argv[1],'**','predictions*.csv'),recursive=True)):
    if 'predictions_plus' not in f and os.path.exists(os.path.join(os.path.dirname(f),'predictions_plus.csv')): continue
    if not re.search(r'Output03_[^/\\]+[/\\](NSW1|SA1)[/\\][^/\\]*_h\d+[/\\]predictions(_plus)?\.csv$',f): continue
    D=pd.read_csv(f)
    if not set(['y_true']+BASE)<=set(D.columns): print('skip',f); continue
    y=D.y_true.values;P=D[BASE].values
    m=re.search(r'_h(\d+)',f.replace('\\','/'));h=int(m.group(1))
    parts=f.replace('\\','/').split('/');tg=[p for p in parts if re.match(r'.*_h\d+$',p)][0].rsplit('_h',1)[0]
    rg=[p for p in parts if p in('NSW1','SA1')][0]
    n=int(len(D)*VAL);V=slice(0,n);E=slice(n,None)
    win=min((mae(rollopt(P,y,h,w)[V],y[V]),w) for w in WINS)[1]
    ro=rollopt(P,y,h,win)
    pd.DataFrame({'time':D.time,'y_true':y,'pred_rollopt':ro}).to_csv(os.path.join(os.path.dirname(f),'predictions_rollopt.csv'),index=False)
    bi=int(np.argmin([mae(P[V,j],y[V]) for j in range(3)]))
    riv={'best_base(val)':P[:,bi],'equal_weight':P.mean(1)}
    for c,nm in [('pred_hedge','Hedge'),('pred_fshare','FixedShare'),('pred_invmae','invmae'),('pred_stack','stack'),('pred_ensemble','OSGE')]:
        if c in D: riv[nm]=D[c].values
    r=dict(target=tg,region=rg,horizon=h,window=win,MAE_rollopt=mae(ro[E],y[E]))
    for k,v in riv.items():
        s,p=dm(ro[E]-y[E],v[E]-y[E],h)
        r[f'MAE_{k}']=mae(v[E],y[E]);r[f'gain_vs_{k}_%']=100*(1-r['MAE_rollopt']/r[f'MAE_{k}'])
        r[f'DM_{k}']='better' if (p<.05 and s<0) else 'worse' if (p<.05 and s>0) else 'n.s.'
    rows.append(r)
R=pd.DataFrame(rows).sort_values(['target','region','horizon']);R.to_csv(sys.argv[2],index=False)
for k in [c[8:-2] for c in R.columns if c.startswith('gain_vs_')]:
    print(f'vs {k}: DM better/worse/n.s. =',(R[f'DM_{k}']=='better').sum(),(R[f'DM_{k}']=='worse').sum(),(R[f'DM_{k}']=='n.s.').sum(),'| mean gain %',round(R[f'gain_vs_{k}_%'].mean(),2))
