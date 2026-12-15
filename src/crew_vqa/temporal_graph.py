"""Grafo temporale implicito delle corse. Non memorizza gli archi."""

import csv
from bisect import bisect_left
from typing import Dict, Iterator, List, Mapping, NamedTuple, Tuple


class Route(NamedTuple):
    route_id: int
    dep_station: int
    dep_time: int
    arr_station: int
    arr_time: int


class TemporalGraph(NamedTuple):
    nodes: Dict[int, Route]
    departures: Dict[int, List[Tuple[int, int]]]  # stazione -> [(minuto, ID corsa)]
    first_available: Dict[int, int]               # corsa -> indice nella stazione di arrivo
    station_index: Dict[int, int]                 # stazione -> posizione del bit

    def iter_successors(self, route_id: int) -> Iterator[int]:
        """Scorre le coincidenze in ordine di partenza senza copiare la lista."""
        station = self.nodes[route_id].arr_station
        trips = self.departures[station]
        for i in range(self.first_available[route_id], len(trips)):
            next_id = trips[i][1]
            if next_id != route_id:  # possibile solo per un anello di durata nulla
                yield next_id

    def get_successors(self, route_id: int) -> List[int]:
        return list(self.iter_successors(route_id))

    @property
    def successors(self) -> Mapping[int, List[int]]:
        """Compatibilità con graph.successors[id]. Calcola solo la lista richiesta."""
        return _Successors(self)


class _Successors(Mapping[int, List[int]]):
    def __init__(self, graph: TemporalGraph):
        self.graph = graph

    def __getitem__(self, route_id):
        return self.graph.get_successors(route_id)

    def __iter__(self):
        return iter(self.graph.nodes)

    def __len__(self):
        return len(self.graph.nodes)


def build_temporal_graph_from_routes(routes) -> TemporalGraph:
    """Costruisce il grafo temporale a partire da un iterabile di oggetti Route."""
    nodes = {}
    departures = {}

    for item in routes:
        route = Route(
            int(item.route_id),
            int(item.dep_station),
            int(item.dep_time),
            int(item.arr_station),
            int(item.arr_time),
        )
        if route.route_id in nodes:
            raise ValueError(f"route_id duplicato: {route.route_id}")
        if route.arr_time < route.dep_time:
            raise ValueError(f"Arrivo precedente alla partenza: {route.route_id}")
        nodes[route.route_id] = route
        departures.setdefault(route.dep_station, []).append(
            (route.dep_time, route.route_id)
        )
        # Anche una stazione di solo arrivo ha un tabellone (vuoto).
        departures.setdefault(route.arr_station, [])

    for trips in departures.values():
        trips.sort()

    # La tupla corta precede tutte le partenze allo stesso minuto, per ogni ID.
    # Se non ci sono coincidenze, l'indice coincide con len(trips).
    first_available = {
        rid: bisect_left(departures[r.arr_station], (r.arr_time,))
        for rid, r in nodes.items()
    }
    station_index = {s: i for i, s in enumerate(sorted(departures))}
    return TemporalGraph(nodes, departures, first_available, station_index)


def build_temporal_graph(csv_path) -> TemporalGraph:
    """Legge il CSV e indicizza le corse in O(N log N) tempo e O(N) spazio."""
    routes = []

    with open(csv_path, encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        missing = set(Route._fields) - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"Colonne mancanti: {sorted(missing)}")
        for row in reader:
            routes.append(Route(*(int(row[field]) for field in Route._fields)))

    return build_temporal_graph_from_routes(routes)
