from __future__ import annotations
import pandas as pd

def load_hourly_csv(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    time_col = None
    for c in ['time','timestamp','datetime','DateTime','settlementdate','SETTLEMENTDATE']:
        if c in df.columns:
            time_col = c
            break
    if time_col is None:
        raise ValueError(
            f'Could not find a time column in {path}. Expected one of: '
            'time/timestamp/datetime/SETTLEMENTDATE'
        )
    df[time_col] = pd.to_datetime(df[time_col])
    df = df.sort_values(time_col).reset_index(drop=True)
    df = df.rename(columns={time_col:'time'})
    return df
