"""Esempio: PYTHONPATH=src python -m crew_vqa.schedule_generator instances/instance_small.csv --count-only"""
import argparse
from bisect import bisect_right
from collections import defaultdict
from dataclasses import dataclass
from itertools import islice
from typing import Iterator, Optional, Tuple

if __package__:
    from .temporal_graph import TemporalGraph, build_temporal_graph
    from .reachability import Reachability, compute_reachability
    from .slot_model import SlotModel
else:
    from temporal_graph import TemporalGraph, build_temporal_graph
    from reachability import Reachability, compute_reachability
    from slot_model import SlotModel

Schedule = Tuple[int, ...]


def _home_dp(index, home, candidates):
    """Liste persistenti. Un nodo contiene ID, primo figlio e prossima alternativa."""
    graph = index.graph
    # Tabellone al contrario, tempi compressi per bisect.
    history = defaultdict(list)
    times = defaultdict(list)
    ranks = {t: j for j, t in enumerate(sorted(
        {t for i in candidates for t in (index.dep[i], index.arr[i])}
    ))}
    for i in sorted(candidates, key=index.dep.get, reverse=True):
        r = graph.nodes[i]
        s, a = r.dep_station, r.arr_station
        # Sono valide tutte le partenze >= arrivo, inclusa la coincidenza esatta.
        end = bisect_right(times[a], -ranks[index.arr[i]])
        child, count = history[a][end-1] if end else (None, 0)
        count += int(a == home)
        if not count:
            continue
        sibling, older = history[s][-1] if history[s] else (None, 0)
        node = (i, child, sibling)
        history[s].append((node, count + older))
        times[s].append(-ranks[index.dep[i]])
    return history[home][-1] if history[home] else (None, 0)


@dataclass
class SchedulePool:
    graph: TemporalGraph
    roots: list
    count: int
    candidates: int
    budget: int
    global_pool: bool = True
    mode = "explicit"

    def __iter__(self) -> Iterator[Schedule]:
        for home, root in self.roots:
            path, stack = [], [root]
            while stack:
                node = stack.pop()
                if node is None:
                    if path:
                        path.pop()
                    continue
                rid, child, sibling = node
                stack.append(sibling)
                path.append(rid)
                if self.graph.nodes[rid].arr_station == home:
                    yield tuple(path)
                stack.append(child)

    def incidence(self):
        """Sparse Set Cover. columns[j] è il turno, rows[i] elenca le colonne."""
        rows = {rid: [] for rid in self.graph.nodes}
        columns = []
        for j, path in enumerate(self):
            columns.append(path)
            for rid in path:
                rows[rid].append(j)
        return columns, rows

    def qubo(self, emit, trace=False):
        """Invia termini QUBO sparsi a emit(i,j,coeff). Restituisce la codifica."""
        if __package__:
            from .slot_model import cover_qubo
        else:
            from slot_model import cover_qubo
        return cover_qubo(self, emit, trace)


def prepare(graph: TemporalGraph, reach: Optional[Reachability] = None, *,
            home_station=None, budget=None):
    """Ingresso del solver. O(N log³(N+2) + L) fino al Set Cover sparso.

    Se le finestre sono troppo larghe, restituisce un modello esatto a slot.
    Nessun turno viene troncato. budget può solo abbassare il limite di lavoro.
    """
    if reach is None:
        reach = Reachability(graph, allow_cycles=True)
    if reach.graph is not graph:
        raise ValueError("Il grafo e l'indice devono corrispondere")
    n = len(graph.nodes)
    bound = n * max(2, n.bit_length())**2
    if budget is not None:
        if budget < 0:
            raise ValueError("Budget negativo")
        bound = min(bound, budget)
    if reach.cycle_bound is not None:
        if home_station is not None:
            raise ValueError("Con cicli istantanei è disponibile solo il modello globale")
        return SlotModel(reach, 0, bound)
    if home_station is not None:
        # Una singola base ha al massimo N candidati.
        bound = n
    roots, attempts, total = [], 0, 0
    for home, stream in reach.candidates(home_station):
        ids = []
        for rid in stream:
            attempts += 1
            if attempts > bound:
                return SlotModel(reach, attempts, bound)
            ids.append(rid)
        root, count = _home_dp(reach, home, ids)
        if root:
            roots.append((home, root))
            total += count
    return SchedulePool(graph, roots, total, attempts, bound, home_station is None)


def _pool(graph, reach, home_station):
    model = prepare(graph, reach, home_station=home_station)
    if isinstance(model, SlotModel):
        raise RuntimeError("Modello a slot: usa prepare(graph).qubo(emit). "
                           "Il modello implicito non enumera e non conta i turni.")
    return model


def generate_schedules(graph, reach=None, *, home_station=None):
    return iter(_pool(graph, reach, home_station))


def count_schedules(graph, *, home_station=None):
    return _pool(graph, None, home_station).count


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv_file")
    parser.add_argument("--home", type=int)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--count-only", action="store_true")
    group.add_argument("--limit", type=int, default=10)
    parser.add_argument("--stats", action="store_true")
    args = parser.parse_args()
    if args.limit < 0:
        parser.error("--limit deve essere non negativo")
    graph = build_temporal_graph(args.csv_file)
    if args.home is not None and args.home not in graph.station_index:
        parser.error("Stazione sconosciuta")
    model = prepare(graph, home_station=args.home)
    if args.stats:
        print(f"mode={model.mode} candidates={model.candidates} budget={model.budget}")
    if isinstance(model, SlotModel):
        print(f"Modello a slot esatto: {len(graph.nodes)} persone, "
              f"{model.width} posizioni ciascuna. Conteggio non disponibile.")
        return
    print(f"Turni validi: {model.count}")
    if not args.count_only:
        for path in islice(model, args.limit):
            print(" -> ".join(map(str, path)))
        if args.limit < model.count:
            print(f"Mostrati solo i primi {args.limit} turni.")


if __name__ == "__main__":
    main()
