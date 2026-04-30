from __future__ import annotations

import numpy as np
import pandas as pd


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy().sort_values(["location", "timestamp"]).reset_index(drop=True)
    out["timestamp"] = pd.to_datetime(out["timestamp"])
    out["hour"] = out["timestamp"].dt.hour + out["timestamp"].dt.minute / 60.0
    out["weekday"] = out["timestamp"].dt.weekday
    out["weekend"] = (out["weekday"] >= 5).astype(int)
    out["slot"] = ((out["timestamp"].dt.hour * 60 + out["timestamp"].dt.minute - 7 * 60) // 30).astype(int)
    out["sin_hour"] = np.sin(2 * np.pi * out["hour"] / 24)
    out["cos_hour"] = np.cos(2 * np.pi * out["hour"] / 24)
    out["sin_weekday"] = np.sin(2 * np.pi * out["weekday"] / 7)
    out["cos_weekday"] = np.cos(2 * np.pi * out["weekday"] / 7)
    out["lag_30"] = out.groupby("location")["occupancy_count"].shift(1)
    out["lag_60"] = out.groupby("location")["occupancy_count"].shift(2)
    out["rolling_90"] = out.groupby("location")["occupancy_count"].transform(
        lambda s: s.shift(1).rolling(3, min_periods=1).mean()
    )
    out["target_ratio"] = out["occupancy_count"] / out["capacity"]
    out["high_crowd"] = (out["target_ratio"] >= 0.70).astype(int)
    return out.dropna(subset=["lag_30", "lag_60"]).reset_index(drop=True)
