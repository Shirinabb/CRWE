# main_run_full.py
import os, argparse, random, warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.preprocessing import StandardScaler

from statsmodels.tsa.statespace.sarimax import SARIMAX

import lightgbm as lgb
import xgboost as xgb

import tensorflow as tf
from tensorflow.keras import Sequential
from tensorflow.keras.layers import LSTM, Dense

warnings.filterwarnings("ignore")


# ---------------------------
# Reproducibility
# ---------------------------
def seed_all(seed=42):
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)


# ---------------------------
# I/O
# ---------------------------
def load_hourly(path: str) -> pd.DataFrame:
    if not os.path.exists(path):
        raise FileNotFoundError(f"Not found: {path}")

    df = pd.read_csv(path)

    # find time column
    time_col = None
    for c in ["time", "SETTLEMENTDATE", "DATETIME", "TIMESTAMP", "DATE", "Time"]:
        if c in df.columns:
            time_col = c
            break
    if time_col is None:
        time_col = df.columns[0]

    df[time_col] = pd.to_datetime(df[time_col], errors="coerce")
    df = df.dropna(subset=[time_col]).sort_values(time_col).rename(columns={time_col: "time"})
    df = df.set_index("time")

    # try convert columns to numeric
    for c in df.columns:
        df[c] = pd.to_numeric(df[c], errors="ignore")

    return df


def ensure_target(df: pd.DataFrame, target: str) -> pd.DataFrame:
    out = df.copy()
    if target in out.columns:
        return out

    # only if someone wants share_RE_dem and it's missing:
    if target == "share_RE_dem":
        # heuristic: numerator "renew/solar/wind" and denominator "DEMAND"
        den_candidates = [c for c in out.columns if c.upper() == "DEMAND" or "demand" in c.lower()]
        num_candidates = [c for c in out.columns if any(k in c.lower() for k in ["renew", "solar", "wind", "rooftop"])]

        if den_candidates and num_candidates:
            den = pd.to_numeric(out[den_candidates[0]], errors="coerce").clip(lower=1e-9)
            num = pd.to_numeric(out[num_candidates[0]], errors="coerce")
            out[target] = (num / den).clip(0, 1)
            return out

        raise RuntimeError(
            "Target share_RE_dem not found and cannot be built automatically. "
            "Please ensure the column exists in your CSV."
        )

    raise RuntimeError(f"Target '{target}' not found in dataset columns.")


# ---------------------------
# Features
# ---------------------------
def add_time_features(df: pd.DataFrame) -> pd.DataFrame:
    x = df.copy()
    x["hour"] = x.index.hour
    x["dow"] = x.index.dayofweek
    x["month"] = x.index.month

    # cyclic
    x["hour_sin"] = np.sin(2 * np.pi * x["hour"] / 24.0)
    x["hour_cos"] = np.cos(2 * np.pi * x["hour"] / 24.0)
    x["dow_sin"] = np.sin(2 * np.pi * x["dow"] / 7.0)
    x["dow_cos"] = np.cos(2 * np.pi * x["dow"] / 7.0)
    return x


def make_supervised(df: pd.DataFrame, target: str, horizon: int,
                    lags=(1, 2, 6, 24, 168),
                    rolls=(6, 24, 72)):

    df = ensure_target(df, target)
    df = add_time_features(df)

    y = pd.to_numeric(df[target], errors="coerce")

    X = df.drop(columns=[target]).copy()

    # target lags
    for L in lags:
        X[f"{target}_lag{L}"] = y.shift(L)

    # rolling on target (shifted)
    for W in rolls:
        X[f"{target}_roll_mean{W}"] = y.shift(1).rolling(W).mean()
        X[f"{target}_roll_std{W}"] = y.shift(1).rolling(W).std()

    # label for horizon
    y_h = y.shift(-horizon).rename("y")

    X = X.apply(pd.to_numeric, errors="coerce")
    data = pd.concat([X, y_h], axis=1).dropna()

    X = data.drop(columns=["y"])
    y = data["y"].astype(float)
    t = data.index
    return X, y, t


def temporal_split(X, y, t, train_ratio=0.7, cal_ratio=0.15):
    n = len(X)
    n_train = int(n * train_ratio)
    n_cal = int(n * cal_ratio)

    Xtr, ytr, ttr = X.iloc[:n_train], y.iloc[:n_train], t[:n_train]
    Xcal, ycal, tcal = X.iloc[n_train:n_train + n_cal], y.iloc[n_train:n_train + n_cal], t[n_train:n_train + n_cal]
    Xte, yte, tte = X.iloc[n_train + n_cal:], y.iloc[n_train + n_cal:], t[n_train + n_cal:]
    return (Xtr, ytr, ttr), (Xcal, ycal, tcal), (Xte, yte, tte)


# ---------------------------
# Metrics
# ---------------------------
def point_metrics(y_true, y_pred):
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    mae = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    r2 = r2_score(y_true, y_pred)
    smape = np.mean(2 * np.abs(y_pred - y_true) / (np.abs(y_true) + np.abs(y_pred) + 1e-9)) * 100
    return {"MAE": float(mae), "RMSE": float(rmse), "R2": float(r2), "sMAPE": float(smape)}


def interval_metrics(y_true, lo, hi):
    y_true_toggle = np.asarray(y_true)
    lo = np.asarray(lo)
    hi = np.asarray(hi)
    picp = np.mean((y_true_toggle >= lo) & (y_true_toggle <= hi))
    mpiw = np.mean(hi - lo)
    return {"PICP": float(picp), "MPIW": float(mpiw)}


# ---------------------------
# CQR (offline + adaptive)
# ---------------------------
def cqr_radius(y, lo, hi, alpha):
    s = np.maximum(lo - y, y - hi)
    n = len(s)
    k = int(np.ceil((n + 1) * (1.0 - alpha)))
    k = min(max(k, 1), n)
    s_hat = float(np.sort(s)[k - 1])
    return s_hat, s


def cqr_offline(y_cal, lo_cal, hi_cal, lo_te, hi_te, alpha):
    s_hat, s_cal = cqr_radius(np.asarray(y_cal), np.asarray(lo_cal), np.asarray(hi_cal), alpha)
    return lo_te - s_hat, hi_te + s_hat, s_hat, s_cal


def cqr_adaptive(y_te, lo_te, hi_te, init_scores, alpha, window=24 * 30):
    scores = list(np.asarray(init_scores)[-window:])
    lo_c = np.zeros_like(lo_te, dtype=float)
    hi_c = np.zeros_like(hi_te, dtype=float)
    rad = np.zeros_like(lo_te, dtype=float)

    for i in range(len(y_te)):
        s_arr = np.array(scores, dtype=float)
        if len(s_arr) == 0:
            s_hat = 0.0
        else:
            n = len(s_arr)
            k = int(np.ceil((n + 1) * (1.0 - alpha)))
            k = min(max(k, 1), n)
            s_hat = float(np.sort(s_arr)[k - 1])

        rad[i] = s_hat
        lo_c[i] = lo_te[i] - s_hat
        hi_c[i] = hi_te[i] + s_hat

        s_new = max(lo_te[i] - y_te[i], y_te[i] - hi_te[i])
        scores.append(s_new)
        if len(scores) > window:
            scores.pop(0)

    return lo_c, hi_c, rad


# ---------------------------
# Models
# ---------------------------
def run_ridge(Xtr, ytr, Xte):
    model = Ridge(alpha=1.0, random_state=42)
    model.fit(Xtr, ytr)
    return model.predict(Xte)


def run_sarimax(ytr, steps):
    # minimal seasonal daily pattern
    model = SARIMAX(
        ytr,
        order=(1, 0, 1),
        seasonal_order=(1, 0, 1, 24),
        trend="c",
        enforce_stationarity=False,
        enforce_invertibility=False,
    )
    res = model.fit(disp=False)
    return np.asarray(res.forecast(steps=steps))


def run_lgbm_quantiles(Xtr, ytr, Xcal, Xte, quantiles):
    preds_cal = {}
    preds_te = {}
    for q in quantiles:
        m = lgb.LGBMRegressor(
            objective="quantile",
            alpha=q,
            n_estimators=800,
            learning_rate=0.05,
            num_leaves=64,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=42,
        )
        m.fit(Xtr, ytr)
        preds_cal[q] = m.predict(Xcal)
        preds_te[q] = m.predict(Xte)
    return preds_cal, preds_te


def run_xgb_quantiles(Xtr, ytr, Xcal, Xte, quantiles):
    preds_cal = {}
    preds_te = {}
    # train one model per quantile (robust across versions)
    for q in quantiles:
        m = xgb.XGBRegressor(
            n_estimators=900,
            learning_rate=0.05,
            max_depth=6,
            subsample=0.8,
            colsample_bytree=0.8,
            reg_lambda=1.0,
            objective="reg:quantileerror",
            quantile_alpha=float(q),
            random_state=42,
            tree_method="hist",
        )
        m.fit(Xtr, ytr)
        preds_cal[q] = m.predict(Xcal)
        preds_te[q] = m.predict(Xte)
    return preds_cal, preds_te


def pinball_loss_multi(quantiles):
    q = tf.constant(quantiles, dtype=tf.float32)

    def loss(y_true, y_pred):
        y_true_k = tf.tile(y_true, [1, tf.shape(y_pred)[1]])
        e = y_true_k - y_pred
        return tf.reduce_mean(tf.maximum(q * e, (q - 1.0) * e))

    return loss


def to_sequences(X, y, n_steps):
    Xs, ys = [], []
    for i in range(len(X) - n_steps):
        Xs.append(X[i : i + n_steps, :])
        ys.append(y[i + n_steps])
    return np.asarray(Xs), np.asarray(ys).reshape(-1, 1)


def run_lstm_quantiles(Xtr, ytr, Xcal, ycal, Xte, yte, quantiles, epochs=15, n_steps=24):
    # scale features for LSTM
    sx = StandardScaler()
    sy = StandardScaler()

    Xtr_s = sx.fit_transform(Xtr.values)
    Xcal_s = sx.transform(Xcal.values)
    Xte_s = sx.transform(Xte.values)

    ytr_s = sy.fit_transform(ytr.values.reshape(-1, 1)).ravel()
    ycal_s = sy.transform(ycal.values.reshape(-1, 1)).ravel()
    yte_s = sy.transform(yte.values.reshape(-1, 1)).ravel()

    Xtr_seq, ytr_seq = to_sequences(Xtr_s, ytr_s, n_steps)
    Xcal_seq, ycal_seq = to_sequences(Xcal_s, ycal_s, n_steps)
    Xte_seq, yte_seq = to_sequences(Xte_s, yte_s, n_steps)

    model = Sequential(
        [
            LSTM(64, activation="tanh", input_shape=(n_steps, Xtr.shape[1])),
            Dense(len(quantiles), activation="linear"),
        ]
    )
    model.compile(optimizer="adam", loss=pinball_loss_multi(quantiles))
    model.fit(Xtr_seq, ytr_seq, epochs=epochs, batch_size=32, verbose=0)

    pred_cal = model.predict(Xcal_seq, verbose=0)
    pred_te = model.predict(Xte_seq, verbose=0)

    # inverse transform
    def inv_col(v):
        return sy.inverse_transform(v.reshape(-1, 1)).ravel()

    preds_cal = {quantiles[i]: inv_col(pred_cal[:, i]) for i in range(len(quantiles))}
    preds_te = {quantiles[i]: inv_col(pred_te[:, i]) for i in range(len(quantiles))}

    ycal_true = sy.inverse_transform(ycal_seq).ravel()
    yte_true = sy.inverse_transform(yte_seq).ravel()
    return preds_cal, preds_te, ycal_true, yte_true, n_steps


# ---------------------------
# Save helpers
# ---------------------------
def save_xlsx(df, path):
    # ensures .xlsx
    if not path.lower().endswith(".xlsx"):
        path += ".xlsx"
    df.to_excel(path, index=False)


def plot_picp_mpiw(all_summary, outdir):
    os.makedirs(outdir, exist_ok=True)
    for region in sorted(all_summary["region"].unique()):
        d = all_summary[all_summary["region"] == region].sort_values("horizon")
        h = d["horizon"].to_numpy()

        plt.figure()
        plt.plot(h, d["PICP_raw"], label="Raw")
        plt.plot(h, d["PICP_cqr"], label="Offline CQR")
        plt.plot(h, d["PICP_adp"], label="Adaptive CQR")
        plt.xlabel("Horizon")
        plt.ylabel("PICP")
        plt.title(f"{region}: PICP vs Horizon")
        plt.legend()
        plt.tight_layout()
        plt.savefig(os.path.join(outdir, f"{region}_PICP_vs_horizon.png"), dpi=300)
        plt.close()

        plt.figure()
        plt.plot(h, d["MPIW_raw"], label="Raw")
        plt.plot(h, d["MPIW_cqr"], label="Offline CQR")
        plt.plot(h, d["MPIW_adp"], label="Adaptive CQR")
        plt.xlabel("Horizon")
        plt.ylabel("MPIW")
        plt.title(f"{region}: MPIW vs Horizon")
        plt.legend()
        plt.tight_layout()
        plt.savefig(os.path.join(outdir, f"{region}_MPIW_vs_horizon.png"), dpi=300)
        plt.close()


# ---------------------------
# Core runner per region
# ---------------------------
def run_region(region_name, df, target, horizons, out_base, quantiles, alpha, epochs):
    q_lo, q_med, q_hi = quantiles
    region_out = os.path.join(out_base, region_name, target)
    os.makedirs(region_out, exist_ok=True)

    rows = []

    for H in horizons:
        print(f"[{region_name}] target={target} horizon={H}")

        X, y, t = make_supervised(df, target=target, horizon=H)
        (Xtr, ytr, ttr), (Xcal, ycal, tcal), (Xte, yte, tte) = temporal_split(X, y, t)

        # ---------- Point baselines ----------
        yhat_ridge = run_ridge(Xtr, ytr, Xte)
        yhat_sar = run_sarimax(ytr, steps=len(yte))

        # ---------- ML quantiles ----------
        lgb_cal, lgb_te = run_lgbm_quantiles(Xtr, ytr, Xcal, Xte, quantiles)
        xgb_cal, xgb_te = run_xgb_quantiles(Xtr, ytr, Xcal, Xte, quantiles)

        # ---------- DL quantiles (LSTM) ----------
        lstm_cal, lstm_te, ycal_lstm_true, yte_lstm_true, n_steps = run_lstm_quantiles(
            Xtr, ytr, Xcal, ycal, Xte, yte, quantiles, epochs=epochs, n_steps=24
        )

        # Note: LSTM predictions are shorter due to sequences (n_steps)
        # Align times accordingly:
        tcal_lstm = tcal[n_steps:]
        tte_lstm = tte[n_steps:]
        yte_lstm = yte_lstm_true

        # ---------- CQR on each model family ----------
        # LGBM
        lgb_lo_cal, lgb_hi_cal = lgb_cal[q_lo], lgb_cal[q_hi]
        lgb_lo_te, lgb_hi_te = lgb_te[q_lo], lgb_te[q_hi]
        lgb_lo_cqr, lgb_hi_cqr, lgb_s_hat, lgb_s_cal = cqr_offline(ycal, lgb_lo_cal, lgb_hi_cal, lgb_lo_te, lgb_hi_te, alpha)
        lgb_lo_adp, lgb_hi_adp, lgb_rad = cqr_adaptive(yte, lgb_lo_te, lgb_hi_te, init_scores=lgb_s_cal, alpha=alpha)

        # XGB
        xgb_lo_cal, xgb_hi_cal = xgb_cal[q_lo], xgb_cal[q_hi]
        xgb_lo_te, xgb_hi_te = xgb_te[q_lo], xgb_te[q_hi]
        xgb_lo_cqr, xgb_hi_cqr, xgb_s_hat, xgb_s_cal = cqr_offline(ycal, xgb_lo_cal, xgb_hi_cal, xgb_lo_te, xgb_hi_te, alpha)
        xgb_lo_adp, xgb_hi_adp, xgb_rad = cqr_adaptive(yte, xgb_lo_te, xgb_hi_te, init_scores=xgb_s_cal, alpha=alpha)

        # LSTM (use aligned y/cal/test)
        lstm_lo_cal, lstm_hi_cal = lstm_cal[q_lo], lstm_cal[q_hi]
        lstm_lo_te, lstm_hi_te = lstm_te[q_lo], lstm_te[q_hi]
        lstm_lo_cqr, lstm_hi_cqr, lstm_s_hat, lstm_s_cal = cqr_offline(ycal_lstm_true, lstm_lo_cal, lstm_hi_cal, lstm_lo_te, lstm_hi_te, alpha)
        lstm_lo_adp, lstm_hi_adp, lstm_rad = cqr_adaptive(yte_lstm, lstm_lo_te, lstm_hi_te, init_scores=lstm_s_cal, alpha=alpha)

        # ---------- Metrics summary for journal tables ----------
        # Point metrics (use median quantile q_med for ML/DL)
        pm_ridge = point_metrics(yte, yhat_ridge)
        pm_sar = point_metrics(yte, yhat_sar[: len(yte)])

        pm_lgb = point_metrics(yte, lgb_te[q_med])
        pm_xgb = point_metrics(yte, xgb_te[q_med])
        pm_lstm = point_metrics(yte_lstm, lstm_te[q_med])

        # Interval metrics (RAW/CQR/ADP)
        im_lgb_raw = interval_metrics(yte, lgb_lo_te, lgb_hi_te)
        im_lgb_cqr = interval_metrics(yte, lgb_lo_cqr, lgb_hi_cqr)
        im_lgb_adp = interval_metrics(yte, lgb_lo_adp, lgb_hi_adp)

        im_xgb_raw = interval_metrics(yte, xgb_lo_te, xgb_hi_te)
        im_xgb_cqr = interval_metrics(yte, xgb_lo_cqr, xgb_hi_cqr)
        im_xgb_adp = interval_metrics(yte, xgb_lo_adp, xgb_hi_adp)

        im_lstm_raw = interval_metrics(yte_lstm, lstm_lo_te, lstm_hi_te)
        im_lstm_cqr = interval_metrics(yte_lstm, lstm_lo_cqr, lstm_hi_cqr)
        im_lstm_adp = interval_metrics(yte_lstm, lstm_lo_adp, lstm_hi_adp)

        # ---------- Save predictions (CSV + XLSX) ----------
        # (1) Ridge/SAR/LGB/XGB on full test timeline
        pred_main = pd.DataFrame({
            "time": tte.astype(str),
            "actual": np.asarray(yte),

            "ridge": yhat_ridge,
            "sarimax": yhat_sar[: len(yte)],

            "lgb_qlo": lgb_te[q_lo], "lgb_q50": lgb_te[q_med], "lgb_qhi": lgb_te[q_hi],
            "lgb_lo_cqr": lgb_lo_cqr, "lgb_hi_cqr": lgb_hi_cqr,
            "lgb_lo_adp": lgb_lo_adp, "lgb_hi_adp": lgb_hi_adp,

            "xgb_qlo": xgb_te[q_lo], "xgb_q50": xgb_te[q_med], "xgb_qhi": xgb_te[q_hi],
            "xgb_lo_cqr": xgb_lo_cqr, "xgb_hi_cqr": xgb_hi_cqr,
            "xgb_lo_adp": xgb_lo_adp, "xgb_hi_adp": xgb_hi_adp,
        })
        pred_main_csv = os.path.join(region_out, f"predictions_{region_name}_{target}_h{H}_ML.csv")
        pred_main.to_csv(pred_main_csv, index=False)
        save_xlsx(pred_main, pred_main_csv.replace(".csv", ".xlsx"))

        # (2) LSTM aligned timeline
        pred_lstm = pd.DataFrame({
            "time": tte_lstm.astype(str),
            "actual": yte_lstm,
            "lstm_qlo": lstm_te[q_lo], "lstm_q50": lstm_te[q_med], "lstm_qhi": lstm_te[q_hi],
            "lstm_lo_cqr": lstm_lo_cqr, "lstm_hi_cqr": lstm_hi_cqr,
            "lstm_lo_adp": lstm_lo_adp, "lstm_hi_adp": lstm_hi_adp,
        })
        pred_lstm_csv = os.path.join(region_out, f"predictions_{region_name}_{target}_h{H}_LSTM.csv")
        pred_lstm.to_csv(pred_lstm_csv, index=False)
        save_xlsx(pred_lstm, pred_lstm_csv.replace(".csv", ".xlsx"))

        # ---------- Collect horizon-level summary ----------
        rows.append({
            "region": region_name,
            "target": target,
            "horizon": H,

            "MAE_ridge": pm_ridge["MAE"], "RMSE_ridge": pm_ridge["RMSE"],
            "MAE_sarimax": pm_sar["MAE"], "RMSE_sarimax": pm_sar["RMSE"],

            "MAE_LGB_q50": pm_lgb["MAE"], "RMSE_LGB_q50": pm_lgb["RMSE"], "R2_LGB_q50": pm_lgb["R2"], "sMAPE_LGB_q50": pm_lgb["sMAPE"],
            "MAE_XGB_q50": pm_xgb["MAE"], "RMSE_XGB_q50": pm_xgb["RMSE"], "R2_XGB_q50": pm_xgb["R2"], "sMAPE_XGB_q50": pm_xgb["sMAPE"],
            "MAE_LSTM_q50": pm_lstm["MAE"], "RMSE_LSTM_q50": pm_lstm["RMSE"], "R2_LSTM_q50": pm_lstm["R2"], "sMAPE_LSTM_q50": pm_lstm["sMAPE"],

            # For plots: we track LGBM intervals as main (plus you have full CSVs for XGB/LSTM too)
            "PICP_raw": im_lgb_raw["PICP"], "MPIW_raw": im_lgb_raw["MPIW"],
            "PICP_cqr": im_lgb_cqr["PICP"], "MPIW_cqr": im_lgb_cqr["MPIW"],
            "PICP_adp": im_lgb_adp["PICP"], "MPIW_adp": im_lgb_adp["MPIW"],

            "PICP_raw_XGB": im_xgb_raw["PICP"], "MPIW_raw_XGB": im_xgb_raw["MPIW"],
            "PICP_cqr_XGB": im_xgb_cqr["PICP"], "MPIW_cqr_XGB": im_xgb_cqr["MPIW"],
            "PICP_adp_XGB": im_xgb_adp["PICP"], "MPIW_adp_XGB": im_xgb_adp["MPIW"],

            "PICP_raw_LSTM": im_lstm_raw["PICP"], "MPIW_raw_LSTM": im_lstm_raw["MPIW"],
            "PICP_cqr_LSTM": im_lstm_cqr["PICP"], "MPIW_cqr_LSTM": im_lstm_cqr["MPIW"],
            "PICP_adp_LSTM": im_lstm_adp["PICP"], "MPIW_adp_LSTM": im_lstm_adp["MPIW"],
        })

    summary = pd.DataFrame(rows).sort_values("horizon")
    summary_csv = os.path.join(region_out, "summary_by_horizon.csv")
    summary.to_csv(summary_csv, index=False)
    save_xlsx(summary, summary_csv.replace(".csv", ".xlsx"))
    return summary


def parse_horizons(h_list):
    out = []
    for item in h_list:
        s = str(item).strip()
        if "-" in s:
            a, b = s.split("-")
            out += list(range(int(a), int(b) + 1))
        else:
            out.append(int(s))
    return sorted(set(out))


# ---------------------------
# Main
# ---------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--nsw-file", required=True)
    ap.add_argument("--sa-file", required=True)
    ap.add_argument("--targets", nargs="+", default=["share_RE_dem"])
    ap.add_argument("--horizons", nargs="+", default=["24", "168", "720"])
    ap.add_argument("--out", default="Output02")
    ap.add_argument("--quantiles", nargs=3, type=float, default=[0.1, 0.5, 0.9])
    ap.add_argument("--picp", type=float, default=0.8, help="target coverage (e.g., 0.8)")
    ap.add_argument("--epochs", type=int, default=15, help="LSTM epochs")
    args = ap.parse_args()

    seed_all(42)
    os.makedirs(args.out, exist_ok=True)

    alpha = 1.0 - float(args.picp)
    horizons = parse_horizons(args.horizons)

    nsw = load_hourly(args.nsw_file)
    sa = load_hourly(args.sa_file)

    all_summaries = []
    for tgt in args.targets:
        s1 = run_region("NSW1", nsw, tgt, horizons, args.out, args.quantiles, alpha, args.epochs)
        s2 = run_region("SA1", sa, tgt, horizons, args.out, args.quantiles, alpha, args.epochs)
        all_summaries.append(s1)
        all_summaries.append(s2)

    all_sum = pd.concat(all_summaries, axis=0).reset_index(drop=True)
    all_csv = os.path.join(args.out, "ALL_summary.csv")
    all_sum.to_csv(all_csv, index=False)
    save_xlsx(all_sum, all_csv.replace(".csv", ".xlsx"))

    plot_dir = os.path.join(args.out, "plots")
    plot_picp_mpiw(all_sum, plot_dir)

    print("Saved:", all_csv)
    print("Plots:", plot_dir)
    print("Done.")


if __name__ == "__main__":
    main()
