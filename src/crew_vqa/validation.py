"""Independent checks on original trips. No local search or repair."""
import csv
from pathlib import Path


def overlap_lower_bound(graph):
    """Sweep half-open trip intervals. Finishing and starting together is legal."""
    events = []
    for r in graph.nodes.values():
        if r.arr_time > r.dep_time:
            events.extend([(r.dep_time, 1), (r.arr_time, -1)])
    active, peak = 0, int(bool(graph.nodes))
    for _, delta in sorted(events):
        active += delta
        peak = max(active, peak)
    return peak


def validate(graph, persons):
    covered = set()
    for pid, path in enumerate(persons, 1):
        if not path or len(path) != len(set(path)):
            raise ValueError(f'Person {pid} has an empty or repeated trip')
        if any(r not in graph.nodes for r in path):
            raise ValueError(f'Unknown trip for person {pid}')
        trips = [graph.nodes[i] for i in path]
        if trips[0].dep_station != trips[-1].arr_station:
            raise ValueError(f'No return home for person {pid}')
        for a,b in zip(trips, trips[1:]):
            if a.arr_station != b.dep_station or a.arr_time > b.dep_time:
                raise ValueError(f'Invalid connection for person {pid}: {a.route_id} -> {b.route_id}')
        covered.update(path)
    missing = graph.nodes.keys() - covered
    if missing:
        raise ValueError(f'Uncovered trips {sorted(missing)}')
    return True


def write_solution(graph, persons, path):
    validate(graph, persons)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow(['person_id', 'route_id'])
        writer.writerows((pid, rid) for pid, seq in enumerate(persons, 1) for rid in seq)
    return path
