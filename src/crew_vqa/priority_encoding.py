"""Stable mapping between maximal schedule IDs and little-endian register indices."""
from dataclasses import dataclass


@dataclass
class Register:
    column_ids: list
    paths: list
    route_ids: list
    rows: list
    fixed_ids: list
    fixed: list

    @property
    def qubits(self):
        return max(0, len(self.paths) - 1).bit_length()

    @property
    def unused(self):
        return (1 << self.qubits) - len(self.paths) if self.paths else 0


def encode(graph, kernel):
    def order(j):
        start = graph.nodes[kernel.paths[j][0]]
        return start.dep_station, start.dep_time, j

    ids = sorted(kernel.paths, key=order)
    pos = {j: i for i, j in enumerate(ids)}
    routes = sorted(kernel.rows)
    rows = [sorted(pos[j] for j in kernel.rows[r]) for r in routes]
    if any(not row for row in rows):
        raise ValueError('Empty covering list')
    return Register(ids, [kernel.paths[j] for j in ids], routes, rows,
                    list(kernel.fixed), list(kernel.fixed.values()))
