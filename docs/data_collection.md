# Field observation protocol

CampusFlow can accept manually observed crowd counts in addition to the bundled simulation.

For a small student study, use a fixed set of locations and sample at the same interval each day. A 30-minute interval is enough to capture lunch, class-change and evening peaks without requiring continuous monitoring.

Each observation should record:

- timestamp,
- location,
- approximate capacity,
- observed crowd count,
- whether it is raining,
- whether the campus is in an exam period,
- whether a nearby event is occurring.

Use the collection script:

```bash
PYTHONPATH=src python scripts/collect_observation.py \
  --location "Central Library" \
  --count 146 \
  --capacity 250 \
  --exam-week
```

The output file is excluded from Git by default so personally collected observations are not accidentally committed.

The project intentionally stores aggregate counts only. It does not require names, device identifiers, faces or individual trajectories.
