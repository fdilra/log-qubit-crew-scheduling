#!/usr/bin/env python3
"""
Automatic judge - Accenture Challenge "Crew Scheduling: Cost-driven Quantum Optimization"
QubiTO Quantum Hackathon 2026

Usage:
    python judge.py <instance.csv> <solution.csv> [--json]

Checks that the solution file is a valid solution of the instance:
  1. Format     - header exactly "person_id,route_id"; integer values;
                  person_id values are exactly 1..N; route_id values exist in the instance;
                  no duplicated (person_id, route_id) rows.
  2. Coverage   - every route of the instance is covered by at least one person.
  3. Continuity - in each person's schedule (routes sorted by departure time) every route
                  departs from the arrival station of the previous one, at a time not
                  earlier than its arrival.
  4. Home       - the last route of each schedule arrives at the departure station
                  of the first route (the person's home station).

Outputs whether the solution is VALID and the number of people used (N).
Exit code: 0 = valid solution, 1 = invalid solution, 2 = invalid instance file or usage error.
Python 3.8+, standard library only.
"""
import csv
import json
import sys

INSTANCE_FIELDS = ["route_id", "dep_station", "dep_time", "arr_station", "arr_time"]
SOLUTION_FIELDS = ["person_id", "route_id"]
MAX_SHOWN = 20  # max number of errors listed per category


class InstanceError(Exception):
    pass


def to_int(value):
    try:
        return int(str(value).strip())
    except (TypeError, ValueError):
        return None


def read_rows(path):
    with open(path, newline="", encoding="utf-8-sig") as f:
        rows = [r for r in csv.reader(f) if any(c.strip() for c in r)]
    if not rows:
        return None, []
    return [h.strip() for h in rows[0]], rows[1:]


def load_instance(path):
    header, rows = read_rows(path)
    if header != INSTANCE_FIELDS:
        raise InstanceError(f"header must be {','.join(INSTANCE_FIELDS)}, found {header}")
    routes = {}
    for line, row in enumerate(rows, start=2):
        vals = [to_int(v) for v in row]
        if len(row) != 5 or None in vals:
            raise InstanceError(f"line {line}: expected 5 integer values, found {row}")
        rid, ds, dt, as_, at = vals
        if rid in routes:
            raise InstanceError(f"line {line}: duplicated route_id {rid}")
        if not (0 <= dt < at <= 1440):
            raise InstanceError(f"line {line}: route {rid} has invalid times ({dt} -> {at})")
        routes[rid] = {"dep_station": ds, "dep_time": dt, "arr_station": as_, "arr_time": at}
    if not routes:
        raise InstanceError("no routes found")
    return routes


def judge(routes, solution_path):
    errors = {"format": [], "coverage": [], "continuity": [], "home": []}
    try:
        header, rows = read_rows(solution_path)
    except (OSError, UnicodeDecodeError) as e:
        errors["format"].append(f"cannot read solution file: {e}")
        return errors, 0

    if header is None:
        errors["format"].append("solution file is empty")
        return errors, 0
    if header != SOLUTION_FIELDS:
        errors["format"].append(f"header must be {','.join(SOLUTION_FIELDS)}, found {header}")
        return errors, 0

    schedules = {}      # person_id -> list of route_ids
    seen = set()
    for line, row in enumerate(rows, start=2):
        if len(row) != 2:
            errors["format"].append(f"line {line}: expected 2 values, found {len(row)}")
            continue
        pid, rid = to_int(row[0]), to_int(row[1])
        if pid is None or rid is None:
            errors["format"].append(f"line {line}: non-integer value in {row}")
            continue
        if pid < 1:
            errors["format"].append(f"line {line}: person_id {pid} must be >= 1")
            continue
        if rid not in routes:
            errors["format"].append(f"line {line}: route_id {rid} does not exist in the instance")
            continue
        if (pid, rid) in seen:
            errors["format"].append(f"line {line}: route {rid} assigned twice to person {pid}")
            continue
        seen.add((pid, rid))
        schedules.setdefault(pid, []).append(rid)

    n = len(schedules)
    if n == 0:
        errors["format"].append("no valid assignment rows found")
        return errors, 0

    missing_ids = sorted(set(range(1, n + 1)) - set(schedules))
    if missing_ids:
        errors["format"].append(
            f"person_id values must be exactly 1..N (N = {n} people found); "
            f"missing: {missing_ids[:MAX_SHOWN]}{' ...' if len(missing_ids) > MAX_SHOWN else ''}")

    covered = {rid for _, rid in seen}
    for rid in sorted(set(routes) - covered):
        errors["coverage"].append(f"route {rid} is not covered by anyone")

    for pid in sorted(schedules):
        sched = sorted(schedules[pid], key=lambda r: (routes[r]["dep_time"], routes[r]["arr_time"], r))
        for prev, curr in zip(sched, sched[1:]):
            p, c = routes[prev], routes[curr]
            if c["dep_station"] != p["arr_station"]:
                errors["continuity"].append(
                    f"person {pid}: route {curr} departs from station {c['dep_station']}, "
                    f"but previous route {prev} arrives at station {p['arr_station']}")
            if c["dep_time"] < p["arr_time"]:
                errors["continuity"].append(
                    f"person {pid}: route {curr} departs at {c['dep_time']}, "
                    f"before previous route {prev} arrives at {p['arr_time']}")
        first, last = routes[sched[0]], routes[sched[-1]]
        if last["arr_station"] != first["dep_station"]:
            errors["home"].append(
                f"person {pid}: starts from station {first['dep_station']} (route {sched[0]}) "
                f"but ends at station {last['arr_station']} (route {sched[-1]})")
    return errors, n


def main():
    args = [a for a in sys.argv[1:] if a != "--json"]
    as_json = "--json" in sys.argv[1:]
    if len(args) != 2:
        print(__doc__.strip().split("\n\n")[1])
        sys.exit(2)
    instance_path, solution_path = args

    try:
        routes = load_instance(instance_path)
    except (OSError, UnicodeDecodeError, InstanceError) as e:
        msg = f"Invalid instance file '{instance_path}': {e}"
        print(json.dumps({"valid": False, "instance_error": msg}) if as_json else msg)
        sys.exit(2)

    errors, n = judge(routes, solution_path)
    valid = not any(errors.values())

    if as_json:
        print(json.dumps({"valid": valid, "people": n if valid else None,
                          "people_found": n, "errors": errors}, indent=2))
    else:
        print(f"Instance : {instance_path} ({len(routes)} routes)")
        print(f"Solution : {solution_path}")
        if valid:
            print(f"Result   : VALID")
            print(f"People   : N = {n}")
        else:
            total = sum(len(v) for v in errors.values())
            print(f"Result   : INVALID ({total} error{'s' if total != 1 else ''})")
            print(f"People   : {n} found (not scored, solution invalid)")
            for cat, errs in errors.items():
                if errs:
                    print(f"\n[{cat}] {len(errs)} error{'s' if len(errs) != 1 else ''}")
                    for e in errs[:MAX_SHOWN]:
                        print(f"  - {e}")
                    if len(errs) > MAX_SHOWN:
                        print(f"  ... and {len(errs) - MAX_SHOWN} more")
    sys.exit(0 if valid else 1)


if __name__ == "__main__":
    main()
