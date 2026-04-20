from __future__ import annotations

import numpy as np
import pandas as pd

from .config import FREQ_MINUTES, LOCATIONS, SEED


def _gaussian_peak(hour: float, center: float, width: float, height: float) -> float:
    return float(height * np.exp(-0.5 * ((hour - center) / width) ** 2))


def _base_ratio(kind: str, hour: float, weekday: int) -> float:
    weekend = weekday >= 5
    if kind == "food":
        return 0.06 + _gaussian_peak(hour, 8.0, 0.65, 0.38) + _gaussian_peak(hour, 13.0, 0.75, 0.72) + _gaussian_peak(hour, 20.0, 0.8, 0.64)
    if kind == "study":
        return 0.12 + _gaussian_peak(hour, 11.5, 2.2, 0.33) + _gaussian_peak(hour, 19.0, 2.5, 0.40) + (0.10 if weekend else 0.0)
    if kind == "academic":
        if weekend:
            return 0.04 + _gaussian_peak(hour, 11.0, 1.7, 0.10)
        return 0.08 + _gaussian_peak(hour, 10.5, 2.0, 0.58) + _gaussian_peak(hour, 15.0, 1.8, 0.50)
    if kind == "fitness":
        return 0.07 + _gaussian_peak(hour, 7.5, 1.0, 0.26) + _gaussian_peak(hour, 18.5, 1.6, 0.52)
    if kind == "social":
        return 0.10 + _gaussian_peak(hour, 13.5, 2.0, 0.28) + _gaussian_peak(hour, 19.5, 2.0, 0.45)
    if kind == "outdoor":
        return 0.04 + _gaussian_peak(hour, 7.0, 1.1, 0.18) + _gaussian_peak(hour, 18.0, 1.8, 0.42)
    return 0.1


def simulate_campus(start: str = "2026-01-05", weeks: int = 12, seed: int = SEED) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    days = pd.date_range(start=start, periods=weeks * 7, freq="D")
    rows: list[dict] = []

    n_days = len(days)
    exam_start_idx = max(0, int(n_days * 0.76))
    exam_end_idx = max(exam_start_idx, min(n_days - 1, int(n_days * 0.88)))
    exam_start = days[exam_start_idx]
    exam_end = days[exam_end_idx]
    event_indices = sorted({min(n_days - 1, max(0, int(n_days * frac))) for frac in (0.22, 0.50, 0.82)})
    event_days = {days[i] for i in event_indices}

    for loc in LOCATIONS:
        previous = 0.10 * loc.capacity
        for day in days:
            weekday = day.weekday()
            daily_temperature = 28 + 3.5 * np.sin((day.dayofyear % 365) / 365 * 2 * np.pi) + rng.normal(0, 1.1)
            rainy_day = bool(rng.random() < 0.18)
            exam_week = exam_start <= day <= exam_end
            campus_event = day in event_days
            for minutes in range(7 * 60, 23 * 60 + 1, FREQ_MINUTES):
                hour = minutes / 60
                ts = day + pd.Timedelta(minutes=minutes)
                ratio = _base_ratio(loc.kind, hour, weekday)

                if exam_week:
                    if loc.kind == "study":
                        ratio += 0.24
                    elif loc.kind == "academic":
                        ratio += 0.09
                    elif loc.kind in {"social", "fitness"}:
                        ratio -= 0.10

                event_intensity = 0
                if campus_event and hour >= 17:
                    event_intensity = 2
                    if loc.kind in {"social", "outdoor", "food"}:
                        ratio += 0.22
                    if loc.kind == "study":
                        ratio -= 0.05

                rain = rainy_day and (11 <= hour <= 21)
                if rain:
                    if loc.kind == "outdoor":
                        ratio -= 0.30
                    elif loc.kind in {"study", "food", "social"}:
                        ratio += 0.05

                if weekday >= 5 and loc.kind == "academic":
                    ratio -= 0.06

                expected = np.clip(ratio, 0.015, 0.95) * loc.capacity
                # Autocorrelation makes the previous observation informative without making it deterministic.
                occupancy = 0.72 * expected + 0.28 * previous + rng.normal(0, max(4, loc.capacity * 0.045))
                occupancy = int(np.clip(round(occupancy), 0, loc.capacity))
                previous = occupancy

                rows.append(
                    {
                        "timestamp": ts,
                        "location": loc.name,
                        "location_type": loc.kind,
                        "capacity": loc.capacity,
                        "occupancy_count": occupancy,
                        "temperature_c": round(float(daily_temperature + 1.8 * np.sin((hour - 12) / 12 * np.pi)), 2),
                        "rain": int(rain),
                        "exam_week": int(exam_week),
                        "event_intensity": event_intensity,
                    }
                )

    df = pd.DataFrame(rows).sort_values(["location", "timestamp"]).reset_index(drop=True)
    return df
