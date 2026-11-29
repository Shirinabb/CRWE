from __future__ import annotations
import numpy as np

def mae(y, yhat):
    y = np.asarray(y); yhat = np.asarray(yhat)
    return float(np.mean(np.abs(y-yhat)))

def rmse(y, yhat):
    y = np.asarray(y); yhat = np.asarray(yhat)
    return float(np.sqrt(np.mean((y-yhat)**2)))

def mape(y, yhat, eps=1e-9):
    y = np.asarray(y); yhat = np.asarray(yhat)
    denom = np.maximum(np.abs(y), eps)
    return float(np.mean(np.abs((y-yhat)/denom))*100.0)
