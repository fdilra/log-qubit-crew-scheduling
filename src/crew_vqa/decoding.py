"""Fixed deterministic readout. A sample is never repaired or improved."""
from dataclasses import dataclass
from numbers import Integral

import numpy as np


@dataclass
class Readout:
    indices: list
    persons: list
    zero_support_routes: list
    unused_mass: float


def winners(register, weights):
    """Rows are sorted, so argmax breaks ties by smallest register index."""
    return sorted({max(row, key=weights.__getitem__) for row in register.rows})


def decode(register, probabilities):
    w = np.asarray(probabilities, dtype=float)
    m = len(register.paths)
    if w.shape != (1 << register.qubits,) or not np.isfinite(w).all() or (w < 0).any():
        raise ValueError('Expected finite nonnegative weights for the full register')
    if w.sum() <= 0 or not np.isfinite(w.sum()):
        raise ValueError('No probability mass')
    w = w / w.sum()
    if m and not w[:m].any():
        raise ValueError('Only unused basis states were observed')
    chosen = winners(register, w)
    zero = [r for r, row in zip(register.route_ids, register.rows)
            if not any(w[i] > 0 for i in row)]
    paths = list(register.fixed) + [register.paths[j] for j in chosen]
    return Readout(chosen, paths, zero, float(w[m:].sum()) if m else 0.0)


def decode_counts(register, counts):
    """Counts use q[0] at the right. Report zero-support ties explicitly."""
    if not register.qubits:
        raise ValueError('No quantum circuit exists for this kernel')
    if not isinstance(counts, dict) or not counts:
        raise ValueError('Counts must be a non-empty dictionary')
    weights = np.zeros(1 << register.qubits)
    for raw, value in counts.items():
        word = raw.replace(' ', '') if isinstance(raw, str) else ''
        if len(word) != register.qubits or set(word) - {'0', '1'}:
            raise ValueError(f'Malformed outcome {raw!r}')
        if isinstance(value, bool) or not isinstance(value, Integral) or value < 0:
            raise ValueError(f'Malformed count {value!r}')
        weights[int(word, 2)] += value
    return decode(register, weights)
