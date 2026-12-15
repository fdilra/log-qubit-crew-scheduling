"""Priority VQA. The surrogate counts distinct winners under independent soft choices."""
import numpy as np

from .ansatz import RealAnsatz


class PriorityVQA:
    def __init__(self, encoding, layers, eps=5e-4):
        if encoding.qubits == 0:
            raise ValueError("No variational choice remains")
        self.M, self.R = len(encoding.paths), len(encoding.route_ids)
        self.pair_r = np.repeat(np.arange(self.R), [len(row) for row in encoding.rows])
        self.pair_s = np.fromiter((j for row in encoding.rows for j in row), dtype=np.intp)
        self.n = encoding.qubits
        self.ansatz = RealAnsatz(self.n, layers)
        self.n_params = self.ansatz.n_params
        self.eps = float(eps)

    def _softchoice(self, w, beta):
        a = beta * np.log(w[self.pair_s] + self.eps)  # <--- was + 1e-300
        mx = np.full(self.R, -np.inf); np.maximum.at(mx, self.pair_r, a)
        e = np.exp(a - mx[self.pair_r])
        Z = np.bincount(self.pair_r, weights=e, minlength=self.R)
        return e / Z[self.pair_r]

    def energy_grad(self, theta, beta=1.0, mu=0.0):
        psi = self.ansatz.state(theta)
        P = psi * psi
        w = P[: self.M]
        q = self._softchoice(w, beta)
        om = np.clip(1.0 - q, 1e-12, 1.0)
        logV = np.bincount(self.pair_s, weights=np.log(om), minlength=self.M)
        V = np.exp(logV)
        used = np.bincount(self.pair_s, minlength=self.M) > 0
        E = float((1.0 - V[used]).sum())
        g = V[self.pair_s] / om                                   # dE/dq(r,s)
        gbar = np.bincount(self.pair_r, weights=q * g, minlength=self.R)
        dA = q * (g - gbar[self.pair_r])                         # dE/da, a = beta*log w
        dlogw = beta * np.bincount(self.pair_s, weights=dA, minlength=self.M)
        dP = np.zeros(self.ansatz.dim)
        dP[: self.M] = dlogw / (w + self.eps)         # <--- was + 1e-300
        if mu:   # optional barrier: no schedule with exactly zero probability
            E += -mu * float(np.log(self.M * w + 1e-300).sum())
            dP[: self.M] += -mu / (w + 1e-300)
        return E, self.ansatz.backprop(theta, psi, 2 * psi * dP)
