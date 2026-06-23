from campusflow.features import add_features
from campusflow.models import chronological_split, fit_recent_model, predict_recent, seasonal_baseline
from campusflow.simulate import simulate_campus


def test_temporal_split_has_no_overlap():
    df = add_features(simulate_campus(weeks=4))
    train, test = chronological_split(df)
    assert train["timestamp"].max() < test["timestamp"].min()


def test_model_produces_one_prediction_per_row():
    df = add_features(simulate_campus(weeks=3))
    train, test = chronological_split(df)
    model = fit_recent_model(train)
    pred = predict_recent(model, test)
    assert len(pred) == len(test)


def test_seasonal_baseline_produces_predictions():
    df = add_features(simulate_campus(weeks=3))
    train, test = chronological_split(df)
    pred = seasonal_baseline(train, test)
    assert len(pred) == len(test)
