"""Computational cost of the CRWE combination step (base-model training NOT included).
Usage: python timing_crwe.py FINAL3 [out.csv]   Run on an otherwise idle machine; same session for all rows."""
import sys, glob, os, re, time, platform, numpy as np, pandas as pd
VAL=0.4; STEP=168; WINS=(720,2160,4320,8760,10**9)
BASE=['pred_ridge','pred_lgbm','pred_xgb']
G=np.array([(i/10,j/10,(10-i-j)/10) for i in range(11) for j in range(11-i)])
def best_w(P,y): return G[np.argmin(np.abs(P@G.T-y[:,None]).mean(0))]
def roll(P,y,h,win):
    N=len(y); out=np.empty(N)
    for t0 in range(0,N,STEP):
        e=t0-h
        w=best_w(P[max(0,e-win):e],y[max(0,e-win):e]) if e>=200 else np.full(3,1/3)
        out[t0:t0+STEP]=P[t0:t0+STEP]@w
    return out
root=sys.argv[1]; outf=sys.argv[2] if len(sys.argv)>2 else os.path.join(root,'timing_crwe.csv')
rows=[]
for f in sorted(glob.glob(os.path.join(root,'**','predictions.csv'),recursive=True)):
    p=f.replace('\\','/')
    if not re.search(r'Output03_[^/]+/(NSW1|SA1)/[^/]*_h\d+/predictions\.csv$',p): continue
    D=pd.read_csv(f); y=D.y_true.values; P=D[BASE].values; N=len(y)
    h=int(re.search(r'_h(\d+)',p).group(1)); tg=p.split('/')[-2].rsplit('_h',1)[0]
    rg=[x for x in p.split('/') if x in('NSW1','SA1')][0]
    roll(P,y,h,720)  # warm-up
    t=time.perf_counter(); n=int(N*VAL)
    for w in WINS: roll(P[:n],y[:n],h,w)               # validation: window selection
    t_sel=time.perf_counter()-t
    t=time.perf_counter(); roll(P,y,h,2160); t_full=time.perf_counter()-t   # one full pass
    nupd=len(range(0,N,STEP))
    # one weight update with the largest window
    t=time.perf_counter(); 
    for _ in range(20): best_w(P[:8760],y[:8760])
    t_upd=(time.perf_counter()-t)/20
    t=time.perf_counter(); 
    for _ in range(200): P[:STEP]@np.array([.3,.3,.4])
    t_pred=(time.perf_counter()-t)/200
    rows.append(dict(target=tg,region=rg,horizon=h,N=N,n_updates=nupd,window_selection_s=t_sel,
                     full_pass_s=t_full,one_update_ms=1e3*t_upd,one_block_forecast_ms=1e3*t_pred))
    print('done',tg,rg,h,flush=True)
R=pd.DataFrame(rows); R.to_csv(outf,index=False)
print(R.round(4).to_string()); print(R.drop(columns=['target','region']).groupby('horizon').median().round(4).to_string())
print('machine:',platform.processor(),platform.platform(),'numpy',np.__version__)
print('saved',outf)
