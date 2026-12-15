"""Write a self-contained experiment directory for each instance."""
from dataclasses import asdict
from pathlib import Path
import json
import csv

import numpy as np
import scipy

from .validation import validate, write_solution, overlap_lower_bound


def save_run(folder, instance, maximal, kernel, register, training, readout, seconds):
    """Use a fresh folder so a classical run cannot inherit stale circuit files."""
    graph = maximal.graph
    validate(graph, readout.persons)
    root = Path(folder)
    name = Path(instance).stem.removeprefix('instance_')
    root.mkdir(exist_ok=False, parents=True)

    def save(filename, value):
        (root / filename).write_text(json.dumps(value, indent=2, allow_nan=False), encoding='utf-8')

    ansatz = training.ansatz
    lb = overlap_lower_bound(graph)
    summary = dict(instance=Path(instance).name, trips=len(graph.nodes),
                   P=maximal.original_count, maximal=maximal.count, fixed=len(kernel.fixed),
                   residual_trips=len(register.rows), candidates=len(register.paths),
                   reduction_options=kernel.options, reduction_stop=kernel.stop, rules=kernel.stats, passes=kernel.passes,
                   work=kernel.comparisons, budget=kernel.budget,
                   backend='NumPy ideal statevector' if ansatz else 'classical only',
                   qubits=register.qubits, unused_states=register.unused,
                   parameters=ansatz.n_params if ansatz else 0,
                   layers=ansatz.layers if ansatz else 0, cnots=ansatz.cnot_count() if ansatz else 0,
                   settings=asdict(training.settings), best_checkpoint=training.best_step,
                   training_steps=len(training.history),
                   objective_evaluations=sum(s['evaluations'] for s in training.history),
                   unused_mass=readout.unused_mass, zero_support_routes=readout.zero_support_routes,
                   selected_indices=readout.indices, people=len(readout.persons),
                   overlap_lower_bound=lb, meets_lower_bound=(len(readout.persons)==lb),
                   validated_locally=True, compute_seconds=round(seconds, 4),
                   numpy=np.__version__, scipy=scipy.__version__)
    write_solution(graph, readout.persons, root/f'solution_{name}.csv')
    save('summary.json', summary)
    save('register.json', asdict(register))
    save('reductions.json', kernel.trace)
    save('maximal_paths.json', maximal.paths)
    save('training.json', training.history)
    if ansatz:
        np.save(root/'theta.npy', training.theta)
        np.save(root/'probabilities.npy', training.probabilities)
        (root/'circuit.qasm').write_text(ansatz.to_qasm(training.theta), encoding='utf-8')
    return summary


def save_table(root, summaries):
    keys = ('instance', 'P', 'maximal', 'fixed', 'candidates', 'residual_trips',
            'qubits', 'layers', 'parameters', 'cnots', 'backend', 'training_steps',
            'people', 'overlap_lower_bound', 'meets_lower_bound', 'validated_locally')
    with (Path(root)/'results.csv').open('w', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=keys, extrasaction='ignore')
        writer.writeheader()
        writer.writerows(summaries)
