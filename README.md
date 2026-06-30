# CampusFlow

**Can timetable, weather, exams, campus events, and the most recent crowd count predict how busy a campus location will be 30 minutes later?**

CampusFlow is a small data-science study of short-horizon crowd forecasting. It compares a simple historical baseline with context-aware machine-learning models and includes a lightweight result explorer for viewing typical crowd patterns across seven campus locations.

The project is intentionally scoped like a semester project: one forecasting question, three models, a chronological holdout, a few stress tests, and a simple dashboard.

![Crowd heatmap](artifacts/figures/crowd_heatmap.png)

## What is in the experiment?

The bundled demo models seven generic campus locations:

- Central Library
- Main Cafeteria
- Student Center
- Campus Gym
- Lecture Complex
- Hostel Mess
- Sports Ground

Each 30-minute observation includes:

- time and weekday,
- location type and capacity,
- temperature and rain,
- exam-week indicator,
- campus-event intensity,
- recent crowd counts.

The target is the crowd count for the next observation slot.

## Models compared

| Model | Idea |
|---|---|
| Seasonal median | Historical median for the same location, weekday and half-hour slot |
| Context model | Random forest using time, weather, event and location context |
| Context + recent crowd | Context model plus the previous 30/60 minutes and a 90-minute rolling mean |

A chronological split is used instead of randomly mixing observations from the semester.

## Reproducible demo result

The committed deterministic demo contains **19,404 location-time observations**.

| Model | MAE (people) | WMAPE | High-crowd F1 |
|---|---:|---:|---:|
| Seasonal median | 20.58 | 22.49% | 0.122 |
| Context model | 19.12 | 20.90% | 0.182 |
| **Context + recent crowd** | **14.46** | **15.80%** | **0.443** |

Adding recent crowd observations lowers MAE by about **29.7% compared with the seasonal baseline**. The gain is intuitive: campus occupancy has short-term persistence that calendar features alone cannot capture.

![Model comparison](artifacts/figures/model_comparison.png)

The model is not equally reliable everywhere. The held-out stress analysis shows larger errors during campus events than during routine periods, which is useful for understanding when a short-horizon crowd model may need richer event information.

## Example forecast

![Example week](artifacts/figures/example_week.png)

The browser dashboard in [`dashboard/index.html`](dashboard/index.html) lets you switch between locations and inspect their typical observed and predicted hourly patterns.

## Data

The committed campus-wide dataset is **synthetic and deterministic**. It is designed to reproduce plausible effects such as class-time peaks, meal peaks, exam weeks, rain, events and short-term crowd persistence. It is not presented as measured data from IIT Bombay or any other named university.

This choice keeps the repository reproducible while avoiding invented claims about campus observations.

Two real-data paths are included:

1. [`scripts/collect_observation.py`](scripts/collect_observation.py) records anonymous aggregate field observations for a small self-collected study.
2. [`scripts/download_uci_room.py`](scripts/download_uci_room.py) downloads the optional UCI **Room Occupancy Estimation** dataset for experiments with real sensor-derived occupancy counts at room scale.

The UCI dataset contains 10,129 observations collected from temperature, light, sound, CO2 and PIR sensors and is licensed CC BY 4.0.

## Repository layout

```text
campusflow/
├── artifacts/                 # committed reproducible results and figures
├── dashboard/                 # standalone result explorer
├── data/                      # data notes; field/downloaded data are gitignored
├── docs/                      # methodology, results and collection protocol
├── notebooks/                 # compact analysis walkthrough
├── scripts/                   # demo, dashboard and data utilities
├── src/campusflow/
│   ├── analyze.py
│   ├── config.py
│   ├── features.py
│   ├── models.py
│   ├── simulate.py
│   └── uci_room.py
└── tests/
```

## Run locally

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
make demo
make test
```

Rebuild the standalone dashboard after regenerating the analysis:

```bash
PYTHONPATH=src python scripts/build_dashboard.py
```

Then open `dashboard/index.html` in a browser.

## Field observation mode

A real small-scale campus study can be collected without changing the project code:

```bash
PYTHONPATH=src python scripts/collect_observation.py \
  --location "Central Library" \
  --count 146 \
  --capacity 250 \
  --exam-week
```

The field-observation CSV is ignored by Git by default. See [`docs/data_collection.md`](docs/data_collection.md) for the collection protocol.

## Why this project?

Crowd prediction is a useful example of a data-science problem where context matters. A timetable tells us what usually happens, but rain, exams, events, and the crowd present a few minutes ago can all shift the pattern. The project focuses on measuring how much those extra signals help rather than using a needlessly complex forecasting architecture.

## Limitations

- The bundled campus-wide observations are simulated, not measured campus footfall.
- Weather and event variables are coarse indicators.
- A random forest is adequate for the study but does not explicitly model spatial movement between locations.
- The high-crowd class is uncommon, so high-crowd detection is harder than average-count prediction.
- A real deployment would need a privacy-preserving source of aggregate occupancy counts, such as manual sampling or suitably anonymized sensors.

## References

- UCI Machine Learning Repository, *Room Occupancy Estimation*.
- I. Pasquel Mohottige, H. Habibi Gharakheili, V. Sivaraman, and T. Moors, *Modeling Classroom Occupancy using Data of WiFi Infrastructure in a University Campus*, 2021.

## License

Code in this repository is released under the MIT License. Third-party datasets retain their original licenses.
