from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import f1_score, mean_absolute_error
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder


CATEGORICAL = ["location", "location_type"]
CONTEXT_NUMERIC = [
    "capacity",
    "hour",
    "weekday",
    "weekend",
    "temperature_c",
    "rain",
    "exam_week",
    "event_intensity",
    "sin_hour",
    "cos_hour",
    "sin_weekday",
    "cos_weekday",
]
RECENT_NUMERIC = CONTEXT_NUMERIC + ["lag_30", "lag_60", "rolling_90"]


@dataclass
class Evaluation:
    model: str
    mae: float
    wmape: float
    high_crowd_f1: float


def chronological_split(df: pd.DataFrame, train_fraction: float = 0.75) -> tuple[pd.DataFrame, pd.DataFrame]:
    times = np.sort(df["timestamp"].unique())
    cutoff = times[int(len(times) * train_fraction)]
    train = df[df["timestamp"] < cutoff].copy()
    test = df[df["timestamp"] >= cutoff].copy()
    return train, test


def _pipeline(numeric: list[str], seed: int = 42) -> Pipeline:
    pre = ColumnTransformer(
        [("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATEGORICAL)],
        remainder="passthrough",
    )
    model = RandomForestRegressor(
        n_estimators=120,
        max_depth=12,
        min_samples_leaf=3,
        random_state=seed,
        n_jobs=-1,
    )
    return Pipeline([("pre", pre), ("model", model)])


def fit_context_model(train: pd.DataFrame) -> Pipeline:
    cols = CATEGORICAL + CONTEXT_NUMERIC
    pipe = _pipeline(CONTEXT_NUMERIC)
    pipe.fit(train[cols], train["occupancy_count"])
    return pipe


def fit_recent_model(train: pd.DataFrame) -> Pipeline:
    cols = CATEGORICAL + RECENT_NUMERIC
    pipe = _pipeline(RECENT_NUMERIC)
    pipe.fit(train[cols], train["occupancy_count"])
    return pipe


def seasonal_baseline(train: pd.DataFrame, test: pd.DataFrame) -> np.ndarray:
    med = train.groupby(["location", "weekday", "slot"])["occupancy_count"].median()
    loc_med = train.groupby("location")["occupancy_count"].median()
    preds = []
    for row in test.itertuples():
        key = (row.location, row.weekday, row.slot)
        preds.append(float(med.get(key, loc_med[row.location])))
    return np.asarray(preds)


def predict_context(model: Pipeline, df: pd.DataFrame) -> np.ndarray:
    cols = CATEGORICAL + CONTEXT_NUMERIC
    return model.predict(df[cols])


def predict_recent(model: Pipeline, df: pd.DataFrame) -> np.ndarray:
    cols = CATEGORICAL + RECENT_NUMERIC
    return model.predict(df[cols])


def evaluate_predictions(name: str, actual: np.ndarray, pred: np.ndarray, capacity: np.ndarray) -> Evaluation:
    pred = np.clip(pred, 0, capacity)
    mae = mean_absolute_error(actual, pred)
    wmape = float(np.abs(actual - pred).sum() / max(actual.sum(), 1))
    y_true = (actual / capacity >= 0.70).astype(int)
    y_pred = (pred / capacity >= 0.70).astype(int)
    f1 = float(f1_score(y_true, y_pred, zero_division=0))
    return Evaluation(name, float(mae), wmape, f1)
