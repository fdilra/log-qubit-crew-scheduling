"""Notebook and CLI share the same functions. Run as python -m crew_vqa.pipeline."""
import argparse
from datetime import datetime
from pathlib import Path
from time import perf_counter

from .temporal_graph import build_temporal_graph
from .reachability import Reachability
from .schedule_generator import prepare
from .maximal_schedules import reduce_maximal
from .set_cover import reduce_set_cover
from .priority_encoding import encode
from .vqa import train, Settings, ORIGINAL
from .decoding import decode
from .export import save_run, save_table


OFFICIAL = ('small', 'mediumA', 'mediumB', 'large')


def discover(directory=None):
    """An explicit directory never falls back to demo inputs."""
    repo_instances = Path(__file__).resolve().parents[2] / 'instances'
    roots = (
        [Path(directory)]
        if directory is not None
        else [repo_instances, Path('instances'), Path('../instances'), Path('..'), Path('.'), Path('data')]
    )
    for root in roots:
        found = [root/f'instance_{k}.csv' for k in OFFICIAL if (root/f'instance_{k}.csv').is_file()]
        if found:
            return found
    if directory is not None:
        raise FileNotFoundError(f'No official CSVs in {directory}')
    toy = repo_instances / 'instance_toy.csv'
    if toy.is_file():
        return [toy]
    raise FileNotFoundError('No official instance CSVs found in instances/')


def new_run(parent='outputs'):
    root = Path(parent)/datetime.now().strftime('run_%Y%m%d_%H%M%S_%f')
    root.mkdir(parents=True, exist_ok=False)
    return root


def require_explicit(pool):
    if pool.mode != 'explicit':
        raise ValueError('This instance requires the original slot model. '
                         'The priority VQA cannot use a partial schedule list. '
                         'Use prepare(graph).qubo(emit) for the separate QUBO path.')


def solve(path, root, settings=Settings(), *, essential=True, dominance=True):
    start = perf_counter()
    graph = build_temporal_graph(path)
    pool = prepare(graph, Reachability(graph, allow_cycles=True))
    require_explicit(pool)
    maximal = reduce_maximal(pool)
    kernel = reduce_set_cover(maximal, essential=essential, dominance=dominance)
    register = encode(graph, kernel)
    training = train(register, settings)
    readout = decode(register, training.probabilities)
    return save_run(Path(root)/Path(path).stem, path, maximal, kernel, register, training,
                    readout, perf_counter()-start)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('csv', nargs='*', type=Path)
    parser.add_argument('--out', default='outputs')
    parser.add_argument('--full', action='store_true', help='Original 8 restarts and 10 hops')
    parser.add_argument('--no-essential', action='store_true', help='Retain mandatory decisions')
    parser.add_argument('--no-dominance', action='store_true', help='Skip strict inclusion checks')
    args = parser.parse_args()
    root = new_run(args.out)
    print(root, flush=True)
    results = []
    for path in args.csv or discover():
        print('Running', path, flush=True)
        s = solve(path, root, ORIGINAL if args.full else Settings(),
                  essential=not args.no_essential, dominance=not args.no_dominance)
        print(f"P={s['P']} maximal={s['maximal']} fixed={s['fixed']} "
              f"remaining={s['candidates']} qubits={s['qubits']} "
              f"people={s['people']} LB={s['overlap_lower_bound']} local validation OK", flush=True)
        results.append(s)
        save_table(root, results)


if __name__ == '__main__':
    main()
