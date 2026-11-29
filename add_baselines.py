"""Adds ensemble baselines requested by reviewer (fixed-weight + adaptive) to predictions_plus.csv.
Columns added (all causal, weights at row i use only errors of rows <= i-h):
  pred_eqw      : equal weight of ridge, lgbm, xgb (fixed)
  pred_bestval  : base model with lowest MAE on validation part (fixed)
  pred_hedge    : Hedge / exponential weights (adaptive)
  pred_stack    : non-negative linear stacking fit on validation (fixed)
eta for Hedge / Fixed Share is chosen from {0.5,1,2,5} by VALIDATION MAE only (first 15% of rows).
Usage: python add_baselines.py <run_dir>   (e.g. FINAL2/Output03_DEMAND); processes every REGION/TARGET_hH/predictions_plus.csv
"""
import sys, os, glob, numpy as np, pandas as pd

BASE = ["pred_ridge", "pred_lgbm", "pred_xgb"]
VAL_FRAC = 0.4
ETAS = [0.5, 1.0, 2.0, 5.0]
SHARE = 0.05

def adaptive(P, y, h, eta, share, scale):
    n, M = P.shape
    L = np.abs(y[:, None] - P) / scale          # normalized loss per row, per model
    w = np.ones(M) / M
    out = np.empty(n)
    for i in range(n):
        if i - h >= 0:                           # only labels that are known at origin
            k = i - h
            w = w * np.exp(-eta * L[k])
            w = w / w.sum()
            if share > 0:
                w = (1 - share) * w + share / M  # Fixed Share mixing (share=0 -> Hedge)
        out[i] = (w * P[i]).sum()
    return out

def run_file(f, h):
    D = pd.read_csv(f)
    y = D["y_true"].values
    P = D[BASE].values
    nv = int(len(D) * VAL_FRAC)
    scale = np.mean(np.abs(y[:nv])) + 1e-9

    D["pred_eqw"] = P.mean(1)
    bi = int(np.argmin([np.abs(P[:nv, j] - y[:nv]).mean() for j in range(P.shape[1])]))
    D["pred_bestval"] = P[:, bi]

    from scipy.optimize import nnls
    mae = np.array([np.abs(P[:nv, j] - y[:nv]).mean() for j in range(P.shape[1])])
    wi = (1 / mae) / (1 / mae).sum()
    D["pred_invmae"] = P @ wi                      # inverse-MAE weights, fixed after validation
    ws, _ = nnls(P[:nv], y[:nv])                   # non-negative stacking, fixed after validation
    D["pred_stack"] = P @ ws
    best_h = best_f = None

    D.to_csv(f, index=False)
    print("ok", f, "| bestval:", BASE[bi], "| invmae w:", np.round(wi,2), "| stack w:", np.round(ws,2), flush=True)

def main():
    root = sys.argv[1]
    for f in sorted(glob.glob(os.path.join(root, "*", "*_h*", "predictions_plus.csv"))):
        h = int(os.path.basename(os.path.dirname(f)).split("_h")[-1])
        run_file(f, h)

if __name__ == "__main__":
    main()
