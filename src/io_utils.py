"""CSV input/output helpers for Crew Scheduling problem instances and solutions."""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

INSTANCE_FIELDS = ("route_id", "dep_station", "dep_time", "arr_station", "arr_time")
SOLUTION_FIELDS = ("person_id", "route_id")


@dataclass(frozen=True)
class Route:
    """Single timetable route from an instance CSV."""

    route_id: int
    dep_station: int
    dep_time: int
    arr_station: int
    arr_time: int


def load_instance(instance_csv: str | Path) -> list[Route]:
    """Load a problem instance CSV into a list of :class:`Route` objects.

    Expected CSV header:
        ``route_id,dep_station,dep_time,arr_station,arr_time``
    """
    path = Path(instance_csv)
    with path.open(newline="", encoding="utf-8-sig") as f:
        rows = [r for r in csv.reader(f) if any(cell.strip() for cell in r)]

    if not rows:
        raise ValueError(f"Instance CSV '{path}' is empty.")

    header = tuple(col.strip() for col in rows[0])
    if header != INSTANCE_FIELDS:
        raise ValueError(
            f"Invalid instance header in '{path}': expected {list(INSTANCE_FIELDS)}, "
            f"got {list(header)}."
        )

    routes: list[Route] = []
    for line_no, row in enumerate(rows[1:], start=2):
        if len(row) != 5:
            raise ValueError(
                f"Line {line_no} in '{path}': expected 5 columns, got {len(row)}."
            )
        route_id, dep_station, dep_time, arr_station, arr_time = (
            int(v.strip()) for v in row
        )
        routes.append(
            Route(
                route_id=route_id,
                dep_station=dep_station,
                dep_time=dep_time,
                arr_station=arr_station,
                arr_time=arr_time,
            )
        )
    return routes


def save_solution(
    assignments: Sequence[tuple[int, int]],
    output_csv: str | Path,
) -> Path:
    """Write ``(person_id, route_id)`` assignments to a solution CSV file.

    Parent directories are created automatically if they do not exist.
    """
    path = Path(output_csv)
    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(SOLUTION_FIELDS)
        for person_id, route_id in assignments:
            writer.writerow([int(person_id), int(route_id)])

    return path
