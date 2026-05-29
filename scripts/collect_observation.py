from __future__ import annotations

import argparse
from pathlib import Path
import pandas as pd


def main() -> None:
    parser = argparse.ArgumentParser(description="Append one manually observed campus crowd count.")
    parser.add_argument("--location", required=True)
    parser.add_argument("--count", required=True, type=int)
    parser.add_argument("--capacity", required=True, type=int)
    parser.add_argument("--rain", action="store_true")
    parser.add_argument("--exam-week", action="store_true")
    parser.add_argument("--event-intensity", type=int, default=0, choices=[0, 1, 2])
    parser.add_argument("--output", default="data/field_observations.csv")
    args = parser.parse_args()

    path = Path(args.output)
    row = pd.DataFrame([
        {
            "timestamp": pd.Timestamp.now().floor("min").isoformat(),
            "location": args.location,
            "capacity": args.capacity,
            "occupancy_count": args.count,
            "rain": int(args.rain),
            "exam_week": int(args.exam_week),
            "event_intensity": args.event_intensity,
        }
    ])
    row.to_csv(path, mode="a", header=not path.exists(), index=False)
    print(f"Saved observation to {path}")


if __name__ == "__main__":
    main()
