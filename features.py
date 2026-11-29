from __future__ import annotations
import numpy as np
import pandas as pd

def ensure_share_re_dem(df: pd.DataFrame) -> pd.DataFrame:
    if 'share_RE_dem' in df.columns:
        return df
    if 'DEMAND' not in df.columns:
        raise ValueError('DEMAND column is required to build share_RE_dem.')
    denom = df['DEMAND'].replace(0, np.nan)

    if 'RENEW_WITH_ROOFTOP' in df.columns:
        num = df['RENEW_WITH_ROOFTOP']
    elif ('RENEW_UTILITY' in df.columns) and ('ROOFTOP_PV' in df.columns):
        num = df['RENEW_UTILITY'] + df['ROOFTOP_PV']
    elif ('VRE_UTILITY' in df.columns) and ('ROOFTOP_PV' in df.columns):
        num = df['VRE_UTILITY'] + df['ROOFTOP_PV']
    else:
        raise ValueError(
            'Cannot build share_RE_dem: need RENEW_WITH_ROOFTOP, '
            'or (RENEW_UTILITY+ROOFTOP_PV), or (VRE_UTILITY+ROOFTOP_PV).'
        )

    out = df.copy()
    out['share_RE_dem'] = (num / denom).clip(lower=0)
    return out

def add_time_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    t = df['time']
    df['hour'] = t.dt.hour
    df['dow'] = t.dt.dayofweek
    df['month'] = t.dt.month

    df['hour_sin'] = np.sin(2*np.pi*df['hour']/24.0)
    df['hour_cos'] = np.cos(2*np.pi*df['hour']/24.0)
    df['dow_sin']  = np.sin(2*np.pi*df['dow']/7.0)
    df['dow_cos']  = np.cos(2*np.pi*df['dow']/7.0)
    df['month_sin']= np.sin(2*np.pi*df['month']/12.0)
    df['month_cos']= np.cos(2*np.pi*df['month']/12.0)
    return df

def add_lag_rolling(df: pd.DataFrame, target: str, lags=(1,2,24,168), rolls=(24,168)) -> pd.DataFrame:
    df = df.copy()
    for L in lags:
        df[f'{target}_lag{L}'] = df[target].shift(L)
    for W in rolls:
        df[f'{target}_rollmean{W}'] = df[target].shift(1).rolling(W).mean()
        df[f'{target}_rollstd{W}']  = df[target].shift(1).rolling(W).std()
    return df

def make_supervised(df: pd.DataFrame, target: str, horizon: int) -> pd.DataFrame:
    df = df.copy()
    df[f'{target}_y'] = df[target].shift(-horizon)
    return df

def select_feature_columns(df: pd.DataFrame, target: str) -> list[str]:
    drop = {'time', f'{target}_y', target}
    cols = []
    for c in df.columns:
        if c in drop:
            continue
        if pd.api.types.is_numeric_dtype(df[c]):
            cols.append(c)
    return cols
