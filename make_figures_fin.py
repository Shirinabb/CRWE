"""All paper figures + extras from FINAL3.
Usage: python make_figures_final.py --final FINAL3 --out FINAL3/paper_figs
Needs predictions_plus.csv (add_baselines/add_adaptive) and predictions_rollopt.csv (rollopt_eval_all)."""
import argparse, os
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

T = {"DEMAND": ("Output03_DEMAND", "DEMAND", {"gain": 4, "bars": 8, "pred": (5, 6, 7)}),
     "NET_LOAD": ("Output03_NETLOAD", "NET_LOAD", {"gain": 9, "bars": 10, "pred": (11, 12, 13)}),
     "SHARE_RE": ("Output03_ShareRe", "share_RE_dem", {"gain": 14, "bars": 15, "pred": (16, 17, 18)})}
H = [24, 168, 720]; R = ["NSW1", "SA1"]
BASE = [("ridge", "Ridge"), ("lgbm", "LightGBM"), ("xgb", "XGBoost")]
M = BASE + [("ensemble", "OSGE"), ("rollopt", "CRWE"), ("eqw", "EqualWeight"),
            ("invmae", "InvMAE"), ("stack", "Stacking"), ("hedge", "Hedge"), ("fshare", "FixedShare")]
GAIN = M[3:]
mae = lambda y, p: float(np.mean(np.abs(y - p)))
rmse = lambda y, p: float(np.sqrt(np.mean((y - p) ** 2)))
tail = lambda df: df.iloc[int(len(df) * 0.4):]

def load(final, folder, tgt, r, h):
    d = os.path.join(final, folder, r, f"{tgt}_h{h}")
    f = os.path.join(d, "predictions_plus.csv")
    if not os.path.exists(f): f = os.path.join(d, "predictions.csv")
    if not os.path.exists(f): return None
    df = pd.read_csv(f, parse_dates=["time"])
    g = os.path.join(d, "predictions_rollopt.csv")
    if os.path.exists(g):
        df = df.drop(columns=["pred_rollopt"], errors="ignore").merge(
            pd.read_csv(g, parse_dates=["time"])[["time", "pred_rollopt"]], on="time", how="left")
    return df

def gain(df, col):
    df = tail(df)
    if col not in df: return np.nan
    b = min(mae(df.y_true, df[f"pred_{m}"]) for m, _ in BASE)
    return 100 * (b - mae(df.y_true, df[col])) / b

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--final", default="FINAL3"); ap.add_argument("--out", default="FINAL3/paper_figs")
    ap.add_argument("--days", type=int, default=14)
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    summ = []
    for name, (folder, tgt, fig) in T.items():
        D = {(r, h): load(a.final, folder, tgt, r, h) for r in R for h in H}
        if all(v is None for v in D.values()): print("skip", name); continue
        # 1) gain heatmaps, one per method
        for m, lab in GAIN:
            G = np.full((2, 3), np.nan)
            for i, r in enumerate(R):
                for j, h in enumerate(H):
                    if D[(r, h)] is not None: G[i, j] = gain(D[(r, h)], f"pred_{m}")
            if np.all(np.isnan(G)): continue
            v = np.nanmax(np.abs(G)) or 1
            plt.figure(figsize=(5, 2.8)); plt.imshow(G, cmap="RdYlGn", vmin=-v, vmax=v)
            plt.xticks(range(3), [f"{h}h" for h in H]); plt.yticks(range(2), R)
            for i in range(2):
                for j in range(3): plt.text(j, i, f"{G[i,j]:.2f}%", ha="center", va="center")
            plt.colorbar(label="MAE gain vs best base (%)"); plt.title(f"{name}: {lab} gain")
            plt.tight_layout(); plt.savefig(f"{a.out}/Fig{fig['gain']}_{name}_gain_{lab}.png", dpi=300); plt.close()
        # 2) radar per region/horizon (outer = better)
        ang = np.linspace(0, 2*np.pi, 3, endpoint=False).tolist(); ang += ang[:1]
        for r in R:
            for h in H:
                df = D[(r, h)]
                if df is None: continue
                df = tail(df); y = df.y_true; rows = {}
                for m, nm in M:
                    if f"pred_{m}" in df:
                        p = df[f"pred_{m}"]
                        rows[nm] = (mae(y, p), rmse(y, p), float(np.clip(1-np.sum((y-p)**2)/np.sum((y-y.mean())**2), 0, 1)))
                bm = min(v[0] for v in rows.values()); br = min(v[1] for v in rows.values())
                fg = plt.figure(figsize=(7, 7)); ax = fg.add_subplot(111, polar=True)
                for nm, (e1, e2, r2) in rows.items():
                    v = [bm/e1, br/e2, r2]; v += v[:1]
                    ax.plot(ang, v, lw=(2.6 if nm == "CRWE" else 1.2), zorder=(5 if nm == "CRWE" else 2), label=nm); ax.fill(ang, v, alpha=.06)
                ax.set_ylim(0, 1.05); ax.set_xticks(ang[:-1]); ax.set_xticklabels(["MAE score", "RMSE score", "R2"])
                ax.set_title(f"{name} {r} h{h} (outer = better)")
                ax.legend(loc="upper right", bbox_to_anchor=(1.38, 1.1), fontsize=8)
                fg.tight_layout(); fg.savefig(f"{a.out}/Fig{fig['bars']}_{name}_{r}_h{h}_radar.png", dpi=300); plt.close(fg)
                for nm, (e1, e2, r2) in rows.items():
                    summ.append(dict(target=name, region=r, horizon=h, model=nm, MAE=e1, RMSE=e2, R2=r2))
        # 3) forecast plots (test part)
        for h, n in zip(H, fig["pred"]):
            fg, ax = plt.subplots(2, 1, figsize=(12, 7))
            for i, r in enumerate(R):
                if D[(r, h)] is None: continue
                s = tail(D[(r, h)]).iloc[:a.days * 24]
                ax[i].plot(s.time, s.y_true, "k", lw=1.6, label="Actual")
                for m, nm in M:
                    if f"pred_{m}" in s: ax[i].plot(s.time, s[f"pred_{m}"], lw=(2.0 if nm == "CRWE" else .8), zorder=(5 if nm == "CRWE" else 2), label=nm)
                ax[i].set_title(f"{r} - {name} - {h}h"); ax[i].legend(ncol=6, fontsize=6, loc="upper center", bbox_to_anchor=(0.5, -0.12), frameon=False)
            ax[i].xaxis.set_major_locator(mdates.DayLocator(interval=2)); ax[i].xaxis.set_major_formatter(mdates.DateFormatter("%m-%d")); plt.setp(ax[i].get_xticklabels(), rotation=30, ha="right", fontsize=7)
            fg.tight_layout(h_pad=3.0); fg.savefig(f"{a.out}/Fig{n}_{name}_{h}h.png", dpi=300, bbox_inches="tight"); plt.close(fg)
        # 4) EXTRA: MAE bars of all models per region/horizon
        fg, ax = plt.subplots(2, 3, figsize=(15, 7))
        for i, r in enumerate(R):
            for j, h in enumerate(H):
                if D[(r, h)] is None: continue
                df = tail(D[(r, h)]); nm_, v = zip(*[(nm, mae(df.y_true, df[f"pred_{m}"])) for m, nm in M if f"pred_{m}" in df])
                c = ["tab:red" if v_ == min(v) else "tab:blue" for v_ in v]
                ax[i, j].bar(range(len(v)), v, color=c); ax[i, j].set_xticks(range(len(v)))
                ax[i, j].set_xticklabels(nm_, rotation=60, ha="right", fontsize=7); ax[i, j].set_title(f"{r} h{h}")
                ax[i, j].set_ylim(min(v)*0.9, max(v)*1.03)
        fg.suptitle(f"{name}: test MAE (red = best)"); fg.tight_layout()
        fg.savefig(f"{a.out}/FigX_{name}_MAE_bars.png", dpi=300); plt.close(fg)
        # 5) EXTRA: error by hour of day (RollOpt vs best base), h=24
        fg, ax = plt.subplots(1, 2, figsize=(11, 3.5))
        for i, r in enumerate(R):
            df = D[(r, 24)]
            if df is None: continue
            df = tail(df); hr = df.time.dt.hour
            for m, nm in [("ridge", "Ridge"), ("ensemble", "OSGE"), ("rollopt", "CRWE")]:
                if f"pred_{m}" in df: ax[i].plot(sorted(hr.unique()), (df.y_true - df[f"pred_{m}"]).abs().groupby(hr).mean().values, label=nm)
            ax[i].set_title(f"{r} {name} h24: MAE by hour"); ax[i].set_xlabel("hour"); ax[i].legend(fontsize=7)
        fg.tight_layout(); fg.savefig(f"{a.out}/FigX_{name}_hourly_error.png", dpi=300); plt.close(fg)
    pd.DataFrame(summ).to_csv(f"{a.out}/metrics_all_models.csv", index=False)
    # 6) EXTRA: CRWE/RollOpt sensitivity spread
    f = os.path.join(a.final, "crwe_sens_out", "crwe_spread.csv")
    if os.path.exists(f):
        S = pd.read_csv(f); S["lab"] = S.target + "\n" + S.region + " h" + S.horizon.astype(str)
        plt.figure(figsize=(12, 4)); x = np.arange(len(S))
        plt.vlines(x, S["min"], S["max"], color="gray", lw=4); plt.plot(x, S["median"], "ro", label="median")
        plt.axhline(0, color="k", lw=.8); plt.xticks(x, S.lab, fontsize=6, rotation=90)
        plt.ylabel("gain vs best base (%)"); plt.title("Sensitivity to VAL/STEP/window (min-max)"); plt.legend()
        plt.tight_layout(); plt.savefig(f"{a.out}/FigX_sensitivity_spread.png", dpi=300); plt.close()
    print("done ->", a.out)
if __name__ == "__main__": main()
