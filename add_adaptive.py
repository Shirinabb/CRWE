"""Adds causal Hedge (EWA) and Fixed Share baselines to predictions_plus.csv.
Weights at row t use only labels of rows <= t-h. eta (and share) chosen on first VAL of rows."""
import sys,glob,os,re,numpy as np,pandas as pd
BASE=['pred_ridge','pred_lgbm','pred_xgb'];VAL=0.4
ETAS=[0.5,1,2,5,10,20];SHARES=[0,0.01,0.05]   # share=0 -> Hedge
def run(P,y,h,eta,a,sc):
    N=len(y);lw=np.zeros(3);out=np.empty(N)
    for t in range(N):
        s=t-h
        if s>=0:
            lw-=eta*np.abs(P[s]-y[s])/sc;lw-=lw.max()
            if a>0:
                w=np.exp(lw);w/=w.sum();w=(1-a)*w+a/3;lw=np.log(w)
        w=np.exp(lw);w/=w.sum();out[t]=P[t]@w
    return out
def go(f):
    D=pd.read_csv(f);y=D.y_true.values;P=D[BASE].values
    h=int(re.search(r'_h(\d+)',f.replace('\\','/')).group(1));n=int(len(D)*VAL)
    sc=np.mean(np.abs(y[:n]))
    def best(shares):
        c=[(np.mean(np.abs(run(P,y,h,e,a,sc)[:n]-y[:n])),e,a) for e in ETAS for a in shares]
        _,e,a=min(c);return run(P,y,h,e,a,sc)
    D['pred_hedge']=best([0]);D['pred_fshare']=best(SHARES[1:]);D.to_csv(f,index=False)
    print(f,'ok')
if __name__=='__main__':
    for f in glob.glob(os.path.join(sys.argv[1],'**','predictions_plus.csv'),recursive=True): go(f)
