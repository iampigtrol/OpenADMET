"""
src/models/gradient_boosting.py
---------------------------------
Thin wrappers around XGBoost, LightGBM, and CatBoost
with a unified sklearn-compatible interface.
"""
from __future__ import annotations

from sklearn.base import BaseEstimator, RegressorMixin


class GBWrapper(BaseEstimator, RegressorMixin):
    """Generic gradient-boosting wrapper (XGB / LGBM / CatBoost)."""

    SUPPORTED = {"xgb", "lgbm", "catboost"}

    def __init__(self, backend: str = "xgb", **params):
        if backend not in self.SUPPORTED:
            raise ValueError(f"backend must be one of {self.SUPPORTED}")
        self.backend = backend
        self.params = params
        self._model = None

    def _build(self):
        if self.backend == "xgb":
            from xgboost import XGBRegressor
            return XGBRegressor(**self.params)
        if self.backend == "lgbm":
            from lightgbm import LGBMRegressor
            return LGBMRegressor(**self.params)
        from catboost import CatBoostRegressor
        return CatBoostRegressor(**self.params)

    def fit(self, X, y, **fit_params):
        self._model = self._build()
        self._model.fit(X, y, **fit_params)
        return self

    def predict(self, X):
        return self._model.predict(X)
