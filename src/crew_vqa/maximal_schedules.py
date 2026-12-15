"""Turni massimali esatti in due passate sul pool esplicito completo.

Esempio: PYTHONPATH=src python -m crew_vqa.maximal_schedules instances/instance_small.csv instances/instance_large.csv
"""
import argparse
from dataclasses import dataclass

if __package__:
    from .schedule_generator import prepare, SchedulePool
    from .temporal_graph import build_temporal_graph
    from .slot_model import cover_qubo
else:
    from schedule_generator import prepare, SchedulePool
    from temporal_graph import build_temporal_graph
    from slot_model import cover_qubo


@dataclass
class MaximalPool:
    graph: object
    paths: list
    original_count: int
    mode = "maximal"

    def __iter__(self):
        return iter(self.paths)

    @property
    def count(self):
        return len(self.paths)

    def incidence(self):
        rows = {rid: [] for rid in self.graph.nodes}
        for j, path in enumerate(self.paths):
            for rid in path:
                rows[rid].append(j)
        if any(not ids for ids in rows.values()):
            raise ValueError("Istanza non copribile")
        return self.paths, rows

    def qubo(self, emit, trace=False):
        return cover_qubo(self, emit, trace)


def reduce_maximal(pool):
    """Richiede il pool globale completo prodotto da prepare(graph).

    Il modello implicito passa invariato. Ogni marcatore è giustificato da
    un cammino effettivo. Il costo atteso è O(L) su dizionari e insiemi.
    """
    if not isinstance(pool, SchedulePool):
        return pool
    if not pool.global_pool:
        raise ValueError("La massimalità richiede tutte le basi, senza --home")
    nodes = pool.graph.nodes
    prepend, append, gaps, wrap = set(), set(), set(), set()

    # s[j] è la stazione dopo j corse, quindi s[0] è la home.
    for path in pool:
        k = len(path)
        home = nodes[path[0]].dep_station
        first, last = {home: 0}, {home: 0}
        for j, rid in enumerate(path, 1):
            station = nodes[rid].arr_station
            if station in last:
                i = last[station]
                # path[i:j] è un giro chiuso dalla stazione a se stessa.
                if j < k:
                    prepend.add(path[j])
                if i > 0:
                    append.add(path[i-1])
                if i > 0 and j < k:
                    gaps.add((path[i-1], path[j]))
            else:
                first[station] = j
            last[station] = j

        for station, i in first.items():
            j = last[station]
            if station != home and i < j:
                # Si può cambiare base aggiungendo un prefisso e un suffisso.
                wrap.add((path[i], path[j-1]))

    def maximal(path):
        if path[0] in prepend or path[-1] in append:
            return False
        if (path[0], path[-1]) in wrap:
            return False
        return all((path[j-1], path[j]) not in gaps for j in range(1,len(path)))

    return MaximalPool(pool.graph, [p for p in pool if maximal(p)], pool.count)


def prepare_maximal(graph):
    return reduce_maximal(prepare(graph))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('csv', nargs='+')
    parser.add_argument('--show', type=int, default=0, help='Numero di turni da mostrare')
    args = parser.parse_args()
    for path in args.csv:
        model = prepare_maximal(build_temporal_graph(path))
        if model.mode == 'slots':
            print(path, 'modello implicito invariato')
            continue
        p, m = model.original_count, model.count
        columns, rows = model.incidence()
        print(f'{path}  P={p}  massimali={m}  rimossi={p-m}  '
              f'riduzione={100*(p-m)/max(1,p):.1f}%  corse coperte={len(rows)}')
        for turn in columns[:max(0,args.show)]:
            print(' -> '.join(map(str,turn)))


if __name__ == '__main__':
    main()
