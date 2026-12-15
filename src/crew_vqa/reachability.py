"""Indice temporale. Le query generiche sono lazy, il solver usa le finestre."""
from collections import defaultdict
from functools import cached_property
from graphlib import TopologicalSorter, CycleError
from heapq import heappush
from typing import Mapping, Set

if __package__:
    from .temporal_graph import TemporalGraph
else:
    from temporal_graph import TemporalGraph


def _times(graph):
    """Ordine stretto equivalente. In un minuto si entra, si può fare un
    anello istantaneo, poi si riparte. Le altre corse istantanee seguono il DAG.
    """
    topo = TopologicalSorter()
    loops = set()
    for r in graph.nodes.values():
        if r.dep_time == r.arr_time:
            u, v = (r.dep_time, r.dep_station), (r.arr_time, r.arr_station)
            if u == v:
                if u in loops:
                    raise ValueError("Ciclo istantaneo: due anelli simultanei")
                loops.add(u)
            else:
                topo.add(v, u)
    try:
        rank = {key: i for i, key in enumerate(topo.static_order())}
    except CycleError as exc:
        raise ValueError("Ciclo istantaneo: serve una regola per l'ordine a pari minuto") from exc
    dep, arr = {}, {}
    for i, r in graph.nodes.items():
        u, v = (r.dep_time, r.dep_station), (r.arr_time, r.arr_station)
        dep[i] = (u[0], rank.get(u, 0), int(u != v))
        arr[i] = (v[0], rank.get(v, 0), int(u == v))
    return dep, arr


def _cycle_width(graph):
    """Limite per turni senza ripetizioni, se esistono cicli istantanei."""
    freq = defaultdict(int)
    for r in graph.nodes.values():
        if r.arr_time == r.dep_time:
            freq[r.dep_time, r.dep_station, r.arr_station] += 1
    # Soglia minima m per rendere aciclici gli archi con molteplicità > m.
    lo, hi = 0, max(freq.values())
    while lo < hi:
        mid = (lo + hi) // 2
        order = TopologicalSorter()
        for (t, a, b), count in freq.items():
            if count > mid:
                order.add((t, b), (t, a))
        try:
            order.prepare()
            hi = mid
        except CycleError:
            lo = mid + 1
    s = len(graph.departures)
    light = sum(k for k in freq.values() if k <= lo)
    # Ogni minuto riparte da un nuovo DAG. Se ci sono l corse leggere
    # restano al più l+1 blocchi pesanti, ciascuno lungo al massimo S-1.
    minutes = len({t for t, _, _ in freq})
    positive = len({r.dep_time for r in graph.nodes.values() if r.dep_time < r.arr_time})
    return min(len(graph.nodes), positive + light + (light + minutes) * (s - 1))


class Reachability(Mapping[int, Set[int]]):
    """Compatibilità con reach[id], can_reach e le maschere su richiesta.

    La pipeline usa soltanto dep, arr, incoming e windows. Le query di
    diagnostica su tutte le destinazioni sono estranee al preprocessing.
    """
    def __init__(self, graph, allow_cycles=False):
        self.graph = graph
        self.cycle_bound = None
        try:
            self.dep, self.arr = _times(graph)
        except ValueError:
            if not allow_cycles:
                raise
            self.cycle_bound = _cycle_width(graph)
            self.dep = {i: r.dep_time for i, r in graph.nodes.items()}
            self.arr = {i: r.arr_time for i, r in graph.nodes.items()}
            return
        self.order = sorted(graph.nodes, key=self.dep.get, reverse=True)
        self.incoming = {s: [] for s in graph.departures}
        for i, r in graph.nodes.items():
            self.incoming[r.arr_station].append(i)
        self.windows = {}
        for s, board in graph.departures.items():
            if board and self.incoming[s]:
                low = min(self.dep[i] for _, i in board)
                high = max(self.arr[i] for i in self.incoming[s])
                if low < high:
                    self.windows[s] = low, high

    def candidates(self, home=None):
        """Sweep sulle partenze. Il min-heap si interroga senza estrazioni.
        Ogni visita accettata genera un candidato, ogni scarto pota un sottoalbero.
        """
        if home is None:
            homes = sorted(self.windows, key=lambda s: self.windows[s][0], reverse=True)
        else:
            if home not in self.graph.departures:
                raise KeyError(home)
            homes = [home] if home in self.windows else []
        heap, cursor = [], 0
        for h in homes:
            low, high = self.windows[h]
            while cursor < len(self.order) and self.dep[self.order[cursor]] > low:
                rid = self.order[cursor]
                heappush(heap, (self.arr[rid], rid))
                cursor += 1
            def scan(h, high):
                # Prima e ultima corsa. Gli anelli compaiono una volta sola.
                for _, i in self.graph.departures[h]:
                    yield i
                for i in self.incoming[h]:
                    if self.graph.nodes[i].dep_station != h:
                        yield i
                todo = [0]
                while todo:
                    k = todo.pop()
                    if k >= len(heap) or heap[k][0] >= high:
                        continue
                    rid = heap[k][1]
                    r = self.graph.nodes[rid]
                    if r.dep_station != h and r.arr_station != h:
                        yield rid
                    todo.extend((2*k+1, 2*k+2))
            # Il chiamante consuma scan prima di avanzare lo sweep.
            yield h, scan(h, high)

    def __iter__(self):
        return iter(self.graph.nodes)

    def __len__(self):
        return len(self.graph.nodes)

    @cached_property
    def route_masks(self):
        # Solo debug, richiesto esplicitamente. Sottoinsieme temporale per stazione.
        result = {}
        if self.cycle_bound is not None:
            raise ValueError("Le query diagnostiche richiedono un DAG")
        events = []
        for rid in self.order:
            events.append((self.dep[rid], 1, rid))
            events.append((self.arr[rid], 0, rid))
        after = defaultdict(int)
        for _, departure, rid in sorted(events, reverse=True):
            r = self.graph.nodes[rid]
            if departure:
                after[r.dep_station] |= result[rid]
            else:
                bit = 1 << self.graph.station_index[r.arr_station]
                result[rid] = bit | after[r.arr_station]
        return result

    @cached_property
    def suffix_masks(self):
        out = {}
        for s, board in self.graph.departures.items():
            suffix = [0] * (len(board) + 1)
            for k in range(len(board)-1, -1, -1):
                suffix[k] = suffix[k+1] | self.route_masks[board[k][1]]
            out[s] = suffix
        return out

    def can_reach(self, route_id, station_id):
        bit = self.graph.station_index.get(station_id)
        return bit is not None and bool(self.route_masks[route_id] & (1 << bit))

    def __getitem__(self, route_id):
        mask = self.route_masks[route_id]
        return {s for s, i in self.graph.station_index.items() if mask & (1 << i)}


def compute_reachability(graph: TemporalGraph) -> Reachability:
    return Reachability(graph)
