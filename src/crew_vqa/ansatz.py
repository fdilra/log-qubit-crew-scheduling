"""Real hardware-efficient ansatz: initial Hadamards, then layers of RY + a linear chain of CNOTs.

Statevector simulation (real amplitudes) and exact gradient by the adjoint method.
The linear CNOT chain of each layer is applied as a single permutation of the state vector.
"""


import math

import numpy as np


class RealAnsatz:
    def __init__(self, n, layers, h_qubits=None):
        if n < 1 or layers < 0:
            raise ValueError("An active circuit needs >=1 qubit and nonnegative depth")
        self.n = n
        self.dim = 1 << n
        self.layers = layers
        idx = np.arange(self.dim)

        def cx_perm(c, t):
            return np.where((idx >> c) & 1, idx ^ (1 << t), idx)

        pairs = [(q, q + 1) for q in range(n - 1)]
        comp = idx.copy()
        for c, t in pairs:
            comp = comp[cx_perm(c, t)]
        ent = ("ent", comp, np.argsort(comp), tuple(pairs))
        self.gates = [("h", q) for q in (range(n) if h_qubits is None else h_qubits)]
        self.n_params = 0
        for l in range(layers + 1):
            for q in range(n):
                self.gates.append(("ry", q, self.n_params)); self.n_params += 1
            if l < layers:
                self.gates.append(ent)

    @staticmethod
    def _ry(psi, q, theta):
        v = psi.reshape(-1, 2, 1 << q)
        c, s = math.cos(theta / 2), math.sin(theta / 2)
        a0, a1 = v[:, 0, :].copy(), v[:, 1, :].copy()
        v[:, 0, :] = c * a0 - s * a1
        v[:, 1, :] = s * a0 + c * a1
        return psi

    @staticmethod
    def _h(psi, q):
        v = psi.reshape(-1, 2, 1 << q)
        a0, a1 = v[:, 0, :].copy(), v[:, 1, :].copy()
        v[:, 0, :] = (a0 + a1) / math.sqrt(2)
        v[:, 1, :] = (a0 - a1) / math.sqrt(2)
        return psi

    def state(self, theta):
        psi = np.zeros(self.dim); psi[0] = 1.0
        for g in self.gates:
            if g[0] == "ry":
                psi = self._ry(psi, g[1], theta[g[2]])
            elif g[0] == "h":
                psi = self._h(psi, g[1])
            else:
                psi = psi[g[1]]
        return psi

    def backprop(self, theta, psi, dE_dpsi):
        """Gradient w.r.t. the parameters, given dE/dpsi at the final state psi."""
        lam = dE_dpsi.copy(); psi = psi.copy()
        grad = np.zeros(self.n_params)
        for g in reversed(self.gates):
            if g[0] == "ry":
                q, k = g[1], g[2]
                psi = self._ry(psi, q, -theta[k])
                grad[k] = 0.5 * lam @ self._ry(psi.copy(), q, theta[k] + math.pi)
                lam = self._ry(lam, q, -theta[k])
            elif g[0] == "h":
                psi = self._h(psi, g[1]); lam = self._h(lam, g[1])
            else:
                psi = psi[g[2]]; lam = lam[g[2]]
        return grad

    def cnot_count(self):
        return sum(len(g[3]) for g in self.gates if g[0] == "ent")

    def to_qasm(self, theta):
        lines = ["OPENQASM 2.0;", 'include "qelib1.inc";', f"qreg q[{self.n}];", f"creg c[{self.n}];"]
        for g in self.gates:
            if g[0] == "h":
                lines.append(f"h q[{g[1]}];")
            elif g[0] == "ry":
                lines.append(f"ry({float(theta[g[2]])!r}) q[{g[1]}];")
            else:
                lines += [f"cx q[{c}],q[{t}];" for c, t in g[3]]
        lines.append("measure q -> c;")
        return "\n".join(lines) + "\n"

    def to_qiskit_circuit(self, theta, name="priority_vqa"):
        """Build an equivalent Qiskit QuantumCircuit with little-endian measurement."""
        from qiskit import QuantumCircuit

        qc = QuantumCircuit(self.n, self.n, name=name)
        for g in self.gates:
            if g[0] == "h":
                qc.h(g[1])
            elif g[0] == "ry":
                qc.ry(float(theta[g[2]]), g[1])
            else:
                for c, t in g[3]:
                    qc.cx(c, t)
        qc.measure(range(self.n), range(self.n))
        return qc
