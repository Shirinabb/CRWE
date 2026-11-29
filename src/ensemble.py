from __future__ import annotations
import numpy as np

def ema_update(prev: float | None, x: float, alpha: float) -> float:
    if prev is None:
        return float(x)
    return float(alpha * x + (1-alpha) * prev)

def softmax_neg_beta(losses: np.ndarray, beta: float) -> np.ndarray:
    z = -beta * losses
    z = z - np.max(z)
    w = np.exp(z)
    w = w / np.sum(w)
    return w

def online_soft_ensemble(preds: dict[str, np.ndarray], y_true: np.ndarray, horizon: int = 1,
                         beta: float = 6.0, ema_alpha: float = 0.10):
    """Causal online ensemble.
    Forecast at origin t uses only losses of origins s <= t - horizon,
    because the target of origin s (y[s+horizon]) is known only at time t."""
    model_names = list(preds.keys())
    P = np.vstack([preds[m] for m in model_names]).T  # N x M
    y = np.asarray(y_true).reshape(-1)
    N, M = P.shape

    ema = [None]*M
    yhat_ens = np.zeros(N)
    W = np.zeros((N, M))
    E = np.zeros((N, M))

    for t in range(N):
        s = t - horizon
        if s >= 0:
            for j in range(M):
                loss = abs(y[s] - P[s, j])  # MAE loss of origin s, label known at time t
                ema[j] = ema_update(ema[j], loss, ema_alpha)
        if ema[0] is None:
            w = np.full(M, 1.0 / M)  # warm-up: no label yet available
        else:
            E[t] = np.array(ema, dtype=float)
            w = softmax_neg_beta(E[t], beta)
        W[t] = w
        yhat_ens[t] = float(np.dot(w, P[t]))

    return yhat_ens, model_names, W, E
