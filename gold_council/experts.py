"""Numeric experts. Each returns the expected log change from the last close."""
from __future__ import annotations

import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from sklearn.linear_model import RidgeCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .features import LIGHTHOUSE, inputs


class Zero:
    """Tomorrow equals today: the benchmark every other expert has to beat."""

    def fit(self, x, y):
        return self

    def predict(self, x):
        return np.zeros(len(x))


class Drift(Zero):
    def fit(self, x, y):
        self.mean = float(np.mean(y))
        return self

    def predict(self, x):
        return np.full(len(x), self.mean)


class _Columns:
    """Fits a scikit-learn style model on some columns, with extreme moves clipped."""

    def __init__(self, columns, build):
        self.columns, self.build = columns, build

    def _x(self, x):
        return x[self.columns].clip(self.low, self.high, axis=1).fillna(0.0)

    def fit(self, x, y):
        self.low, self.high = x[self.columns].quantile(0.01), x[self.columns].quantile(0.99)
        lo, hi = np.quantile(y, [0.01, 0.99])
        self.model = self.build().fit(self._x(x), np.clip(y, lo, hi))
        return self

    def predict(self, x):
        return self.model.predict(self._x(x))


def _ridge():
    return make_pipeline(StandardScaler(), RidgeCV(np.logspace(0, 4, 13)))


def _boost():
    return LGBMRegressor(n_estimators=150, learning_rate=0.03, num_leaves=7, min_child_samples=40,
                         subsample=0.8, subsample_freq=1, colsample_bytree=0.7, reg_lambda=5.0,
                         objective="mae", random_state=0, n_jobs=1, verbose=-1)


def roster(table: pd.DataFrame) -> dict:
    """Experts available for a feature table; the lighthouse pair needs 24/7 shadow prices."""
    columns = inputs(table)
    history = [c for c in columns if c not in LIGHTHOUSE]
    experts = {
        "no_change": Zero,
        "drift": Drift,
        "momentum": lambda: _Columns(history, _ridge),
        "boosting": lambda: _Columns(history, _boost),
    }
    if set(LIGHTHOUSE) <= set(columns):
        experts["lighthouse"] = lambda: _Columns(LIGHTHOUSE, _ridge)
        experts["lighthouse_boosting"] = lambda: _Columns(columns, _boost)
    return experts
