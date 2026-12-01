"""Candidate models for estimating daily oil volume per well.

Two families are compared:
- Sensor-only models map today's sensor readings straight to oil volume.
- Well-test models start from the latest well test and correct it using how the sensors moved since.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.base import clone as sklearn_clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import HuberRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OrdinalEncoder, StandardScaler

from production_estimator.data import SENSOR_COLUMNS

SENSORS = list(SENSOR_COLUMNS.values())
CHANGES = [
    "days_since_test",
    "on_stream_hours",
    "choke_opening_pct_change",
    "wellhead_pressure_change",
    "tubing_pressure_drop_change",
    "downhole_pressure_change",
]
FEATURES = ["well", "last_test_rate", *SENSORS, *[c for c in CHANGES if c not in SENSORS]]


class LastWellTest(BaseEstimator, RegressorMixin):
    """What operators do today: the hourly rate from the latest well test, times hours on stream."""

    def fit(self, X: pd.DataFrame, y):
        return self

    def predict(self, X: pd.DataFrame):
        return (X["last_test_rate"] * X["on_stream_hours"]).to_numpy()


class CorrectedWellTest(BaseEstimator, RegressorMixin):
    """Last well test times a learned correction factor.

    The inner model predicts today's hourly rate divided by the last test rate, from how the choke and
    pressures changed since the test. Learning a correction instead of the raw volume keeps the estimate
    anchored to the latest measurement, so it does not drift as the field declines.
    """

    def __init__(self, inner=None, clip=(0.0, 3.0)):
        self.inner = inner
        self.clip = clip

    def fit(self, X: pd.DataFrame, y):
        rate = np.asarray(y) / X["on_stream_hours"].to_numpy()
        base = X["last_test_rate"].to_numpy()
        usable = base > 1.0  # a test with almost no oil gives no meaningful ratio
        ratio = np.clip(rate[usable] / base[usable], *self.clip)
        self.inner_ = sklearn_clone(self.inner).fit(X[usable], ratio)
        return self

    def predict(self, X: pd.DataFrame):
        base = X["last_test_rate"].to_numpy()
        ratio = np.where(base > 1.0, np.clip(self.inner_.predict(X), *self.clip), 1.0)
        return base * ratio * X["on_stream_hours"].to_numpy()


def _select(columns) -> ColumnTransformer:
    return ColumnTransformer([("numeric", SimpleImputer(strategy="median"), columns)])


def sensor_only_boosting() -> Pipeline:
    features = ColumnTransformer(
        [
            ("numeric", "passthrough", SENSORS),  # handles dead gauges (NaN) natively
            ("well", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1), ["well"]),
        ]
    )
    model = HistGradientBoostingRegressor(max_iter=400, learning_rate=0.05, categorical_features=[len(SENSORS)], random_state=0)
    return Pipeline([("features", features), ("model", model)])


def linear_correction() -> CorrectedWellTest:
    # Huber loss so a few bad sensor days don't pull the fit.
    return CorrectedWellTest(Pipeline([("features", _select(CHANGES)), ("scale", StandardScaler()), ("model", HuberRegressor(max_iter=500))]))


def boosting_correction() -> CorrectedWellTest:
    model = HistGradientBoostingRegressor(max_iter=200, learning_rate=0.05, max_depth=3, min_samples_leaf=50, loss="absolute_error", random_state=0)
    return CorrectedWellTest(Pipeline([("features", _select(CHANGES)), ("model", model)]))


def build_candidates() -> dict:
    return {
        "last_well_test": LastWellTest(),
        "sensor_only_boosting": sensor_only_boosting(),
        "well_test_linear_correction": linear_correction(),
        "well_test_boosting_correction": boosting_correction(),
    }
