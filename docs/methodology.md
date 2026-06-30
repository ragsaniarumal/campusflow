# Methodology

CampusFlow studies short-horizon crowd forecasting as a supervised time-series problem. Each observation represents one campus location at a 30-minute interval.

## Prediction target

The target is the number of people present in a location for the next observation slot. The model receives context that would be available before that slot: location identity and capacity, time/calendar features, weather/event indicators, and optionally the two most recent crowd counts.

## Models

Three deliberately simple approaches are compared:

1. **Seasonal median** — historical median for the same location, weekday and half-hour slot.
2. **Context model** — random forest using schedule, weather, event and location features.
3. **Context + recent crowd** — the same model augmented with 30-minute, 60-minute and 90-minute rolling crowd history.

The point is not to maximize model complexity. The experiment asks whether recent observations materially improve a schedule-based forecast.

## Evaluation

The split is chronological: the first 75% of timestamps form the training set and the final 25% form the test set. No random row split is used.

Reported metrics are:

- MAE in people,
- WMAPE across all crowd counts,
- F1 for high-crowd periods, defined as at least 70% of location capacity.

Stress-period error is also reported for rain, exam weeks and campus events.

## Data status

The bundled campus-wide dataset is deterministic synthetic data designed to reproduce realistic daily schedules, meal peaks, exam effects, events, rain effects and autocorrelation. It is a methodological demonstration rather than a claim about any named university.

A field-observation CLI is included for collecting real counts without changing the modeling code. An optional UCI room-occupancy adapter provides a path to experiment with real sensor-derived occupancy data at room scale.
