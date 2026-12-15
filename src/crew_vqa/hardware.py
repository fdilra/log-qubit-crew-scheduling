"""Independent small-circuit QASM check and replay of external counts."""
import json
import re
from pathlib import Path
from functools import reduce

import numpy as np

from .temporal_graph import build_temporal_graph
from .priority_encoding import Register
from .decoding import decode_counts, decode
from .validation import write_solution


def from_counts(instance, register_file, counts, output):
    """Use the mapping saved with the exact submitted circuit, without retraining."""
    data = json.loads(Path(register_file).read_text(encoding='utf-8'))
    reg = Register(**data)
    if isinstance(counts, (str, Path)):
        counts = json.loads(Path(counts).read_text(encoding='utf-8'))
    plan = decode_counts(reg, counts)
    write_solution(build_temporal_graph(instance), plan.persons, output)
    return plan


def sample_counts(training, shots=4096, seed=42):
    """Synthetic finite shots for testing. These are not QPU measurements."""
    if training.ansatz is None or shots < 1:
        raise ValueError('Sampling requires a circuit and positive shots')
    counts = np.random.default_rng(seed).multinomial(shots, training.probabilities)
    return {format(i, f'0{training.ansatz.n}b'): int(c) for i,c in enumerate(counts) if c}


def simulate_qasm(path):
    lines = Path(path).read_text(encoding="utf-8").splitlines()
    n = int(re.search(r"qreg q\[(\d+)\]", "\n".join(lines)).group(1))
    I = np.eye(2); H = np.array([[1, 1], [1, -1]]) / np.sqrt(2)

    def op1(U, q):                     # qubit q = bit q of the index (Qiskit little-endian)
        return reduce(np.kron, [U if k == q else I for k in reversed(range(n))])

    def cx(c, t):
        d = 2 ** n; M = np.zeros((d, d))
        for i in range(d):
            M[i ^ (1 << t) if (i >> c) & 1 else i, i] = 1
        return M

    psi = np.zeros(2 ** n); psi[0] = 1
    for ln in lines:
        if ln.startswith("h "):
            psi = op1(H, int(re.search(r"q\[(\d+)\]", ln).group(1))) @ psi
        elif ln.startswith("ry("):
            th = float(re.search(r"ry\(([^)]+)\)", ln).group(1))
            q = int(re.search(r"q\[(\d+)\]", ln).group(1))
            c, s = np.cos(th / 2), np.sin(th / 2)
            psi = op1(np.array([[c, -s], [s, c]]), q) @ psi
        elif ln.startswith("cx "):
            c, t = map(int, re.findall(r"q\[(\d+)\]", ln))
            psi = cx(c, t) @ psi
    return psi ** 2


def verify_qasm(path, register, training):
    """Re-simulate the emitted gate subset on at most eight qubits."""
    if training.ansatz is None or register.qubits > 8:
        return None
    p = simulate_qasm(path)
    return {'max_abs_error': float(np.max(np.abs(p - training.probabilities))),
            'same_readout': decode(register, p).indices == decode(register, training.probabilities).indices}
