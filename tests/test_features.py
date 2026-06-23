from campusflow.features import add_features
from campusflow.simulate import simulate_campus


def test_lags_are_past_only():
    raw = simulate_campus(weeks=1)
    feat = add_features(raw)
    loc = feat["location"].iloc[0]
    row = feat[feat["location"] == loc].iloc[0]
    original = raw[raw["location"] == loc].sort_values("timestamp").reset_index(drop=True)
    assert row["lag_30"] == original.iloc[1]["occupancy_count"]
    assert row["lag_60"] == original.iloc[0]["occupancy_count"]


def test_high_crowd_threshold():
    feat = add_features(simulate_campus(weeks=1))
    expected = (feat["occupancy_count"] / feat["capacity"] >= 0.70).astype(int)
    assert (feat["high_crowd"] == expected).all()
