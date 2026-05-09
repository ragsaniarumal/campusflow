from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .features import add_features
from .models import (
    chronological_split,
    evaluate_predictions,
    fit_context_model,
    fit_recent_model,
    predict_context,
    predict_recent,
    seasonal_baseline,
)
from .simulate import simulate_campus


def run_analysis(output_dir: str | Path = "artifacts", weeks: int = 12) -> dict[str, pd.DataFrame]:
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    figures = output / "figures"
    figures.mkdir(exist_ok=True)

    raw = simulate_campus(weeks=weeks)
    feat = add_features(raw)
    train, test = chronological_split(feat)

    context = fit_context_model(train)
    recent = fit_recent_model(train)

    preds = {
        "Seasonal median": seasonal_baseline(train, test),
        "Context model": predict_context(context, test),
        "Context + recent crowd": predict_recent(recent, test),
    }

    metric_rows = []
    for name, pred in preds.items():
        ev = evaluate_predictions(
            name,
            test["occupancy_count"].to_numpy(),
            pred,
            test["capacity"].to_numpy(),
        )
        metric_rows.append(ev.__dict__)
    metrics = pd.DataFrame(metric_rows)
    for col in ["mae", "wmape", "high_crowd_f1"]:
        metrics[col] = metrics[col].round(6)

    best_name = metrics.sort_values("mae").iloc[0]["model"]
    best_pred = np.clip(preds[best_name], 0, test["capacity"].to_numpy())
    predictions = test[
        ["timestamp", "location", "location_type", "capacity", "occupancy_count", "rain", "exam_week", "event_intensity"]
    ].copy()
    predictions["prediction"] = np.round(best_pred, 2)
    predictions["actual_ratio"] = predictions["occupancy_count"] / predictions["capacity"]
    predictions["predicted_ratio"] = predictions["prediction"] / predictions["capacity"]

    segments = []
    for label, mask in {
        "All test periods": np.ones(len(test), dtype=bool),
        "Rainy periods": test["rain"].to_numpy().astype(bool),
        "Exam week": test["exam_week"].to_numpy().astype(bool),
        "Campus event": (test["event_intensity"].to_numpy() > 0),
    }.items():
        if mask.sum() == 0:
            continue
        actual = test.loc[mask, "occupancy_count"].to_numpy()
        pred = best_pred[mask]
        segments.append(
            {
                "segment": label,
                "n": int(mask.sum()),
                "mae": float(mean_abs(actual, pred)),
                "wmape": float(np.abs(actual - pred).sum() / max(actual.sum(), 1)),
            }
        )
    segment_metrics = pd.DataFrame(segments)
    for col in ["mae", "wmape"]:
        if col in segment_metrics:
            segment_metrics[col] = segment_metrics[col].round(6)

    location_summary = predictions.groupby("location", as_index=False).agg(
        observations=("occupancy_count", "size"),
        avg_actual_occupancy=("occupancy_count", "mean"),
        avg_predicted_occupancy=("prediction", "mean"),
        high_crowd_share=("actual_ratio", lambda s: float((s >= 0.70).mean())),
    )
    mae_by_location = (
        predictions.assign(abs_error=np.abs(predictions["occupancy_count"] - predictions["prediction"]))
        .groupby("location", as_index=False)["abs_error"]
        .mean()
        .rename(columns={"abs_error": "mae"})
    )
    location_summary = location_summary.merge(mae_by_location, on="location", how="left")
    numeric_cols = [c for c in location_summary.columns if c != "location"]
    location_summary[numeric_cols] = location_summary[numeric_cols].round(6)

    raw.to_csv(output / "campus_observations.csv", index=False)
    metrics.to_csv(output / "model_metrics.csv", index=False)
    predictions.to_csv(output / "predictions.csv", index=False)
    segment_metrics.to_csv(output / "segment_metrics.csv", index=False)
    location_summary.to_csv(output / "location_summary.csv", index=False)

    _plot_model_comparison(metrics, figures / "model_comparison.png")
    _plot_week(predictions, figures / "example_week.png")
    _plot_heatmap(predictions, figures / "crowd_heatmap.png")

    return {
        "metrics": metrics,
        "predictions": predictions,
        "segments": segment_metrics,
        "locations": location_summary,
    }


def mean_abs(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.abs(a - b).mean())


def _plot_model_comparison(metrics: pd.DataFrame, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.bar(metrics["model"], metrics["mae"])
    ax.set_ylabel("MAE (people)")
    ax.set_title("30-minute crowd forecast error")
    ax.tick_params(axis="x", rotation=12)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def _plot_week(predictions: pd.DataFrame, path: Path) -> None:
    loc = "Central Library"
    g = predictions[predictions["location"] == loc].copy()
    first = g["timestamp"].min()
    g = g[g["timestamp"] < first + pd.Timedelta(days=7)]
    fig, ax = plt.subplots(figsize=(10, 4.5))
    ax.plot(pd.to_datetime(g["timestamp"]), g["occupancy_count"], label="Observed")
    ax.plot(pd.to_datetime(g["timestamp"]), g["prediction"], label="Forecast")
    ax.set_title(f"Example forecast — {loc}")
    ax.set_ylabel("People")
    ax.legend()
    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def _plot_heatmap(predictions: pd.DataFrame, path: Path) -> None:
    p = predictions.copy()
    p["hour"] = pd.to_datetime(p["timestamp"]).dt.hour
    pivot = p.groupby(["location", "hour"])["actual_ratio"].mean().unstack(fill_value=0)
    fig, ax = plt.subplots(figsize=(10, 5))
    im = ax.imshow(pivot.values, aspect="auto", interpolation="nearest")
    ax.set_yticks(range(len(pivot.index)), labels=pivot.index)
    ax.set_xticks(range(len(pivot.columns)), labels=pivot.columns)
    ax.set_xlabel("Hour of day")
    ax.set_title("Average occupancy ratio in held-out period")
    fig.colorbar(im, ax=ax, label="Occupancy / capacity")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
