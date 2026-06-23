import pandas as pd

from campusflow.simulate import simulate_campus


def test_simulation_is_deterministic():
    a = simulate_campus(weeks=2)
    b = simulate_campus(weeks=2)
    pd.testing.assert_frame_equal(a, b)


def test_counts_stay_within_capacity():
    df = simulate_campus(weeks=1)
    assert (df["occupancy_count"] >= 0).all()
    assert (df["occupancy_count"] <= df["capacity"]).all()
