from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Location:
    name: str
    kind: str
    capacity: int


LOCATIONS = (
    Location("Central Library", "study", 250),
    Location("Main Cafeteria", "food", 350),
    Location("Student Center", "social", 180),
    Location("Campus Gym", "fitness", 120),
    Location("Lecture Complex", "academic", 500),
    Location("Hostel Mess", "food", 450),
    Location("Sports Ground", "outdoor", 300),
)

SEED = 42
FREQ_MINUTES = 30
