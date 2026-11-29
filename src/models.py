from __future__ import annotations
from dataclasses import dataclass
from typing import Dict, List

from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline

try:
    import lightgbm as lgb
except Exception:
    lgb = None

try:
    import xgboost as xgb
except Exception:
    xgb = None

@dataclass
class BaseModel:
    name: str
    model: object

    def fit(self, X, y):
        self.model.fit(X, y)
        return self

    def predict(self, X):
        return self.model.predict(X)

def build_models(which: List[str]) -> Dict[str, BaseModel]:
    out: Dict[str, BaseModel] = {}

    if 'ridge' in which:
        ridge = Pipeline([('scaler', StandardScaler()), ('ridge', Ridge(alpha=5.0, random_state=42))])
        out['ridge'] = BaseModel('ridge', ridge)

    if 'lgbm' in which:
        if lgb is None:
            raise ImportError('lightgbm is not installed. Remove lgbm from --models or install lightgbm.')
        mdl = lgb.LGBMRegressor(
            n_estimators=800,
            learning_rate=0.03,
            num_leaves=64,
            subsample=0.8,
            colsample_bytree=0.8,
            reg_lambda=1.0,
            random_state=42,
        )
        out['lgbm'] = BaseModel('lgbm', mdl)

    if 'xgb' in which:
        if xgb is None:
            raise ImportError('xgboost is not installed. Remove xgb from --models or install xgboost.')
        mdl = xgb.XGBRegressor(
            n_estimators=900,
            learning_rate=0.03,
            max_depth=6,
            subsample=0.8,
            colsample_bytree=0.8,
            reg_lambda=1.0,
            objective='reg:squarederror',
            random_state=42,
            n_jobs=0,
        )
        out['xgb'] = BaseModel('xgb', mdl)

    if not out:
        raise ValueError('No models selected. Use --models ridge lgbm xgb (any subset).')
    return out
