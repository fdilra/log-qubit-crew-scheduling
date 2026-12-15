"""Train an ideal statevector circuit. The optimizer only receives parameters and energy."""
from dataclasses import dataclass
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from scipy.optimize import minimize

from .energy import PriorityVQA


@dataclass(frozen=True)
class Settings:
    layers: int = 0            # auto depth: 2 or 24, as in the team notebook
    restarts: int = 2
    hops: int = 0
    maxiter: int = 120
    seed: int = 0
    workers: int = 1
    betas: tuple = (1., 2., 4., 8., 16., 32., 64.)
    hop_betas: tuple = (2., 4., 8., 16., 32., 64.)
    init_scale: float = 0.1
    hop_sigma: float = 0.3
    mu: float = 0.

    def __post_init__(self):
        if self.layers < 0 or self.hops < 0 or min(self.restarts, self.workers, self.maxiter) < 1:
            raise ValueError('Invalid depth, restart, hop, iteration or worker count')
        for seq in (self.betas, self.hop_betas):
            if not seq or any(b <= 0 or not np.isfinite(b) for b in seq):
                raise ValueError('Annealing temperatures must be positive and finite')


ORIGINAL = Settings(restarts=8, hops=10, maxiter=1000,
                    betas=(1., 1.5, 2., 3., 4., 6., 8., 12., 16., 24., 32., 64.))


@dataclass
class Training:
    ansatz: object
    theta: object
    probabilities: np.ndarray
    history: list
    best_step: object
    settings: Settings


def _restart(register, depth, settings, run):
    """One seeded restart (annealing + hops). Module-level so it can run in a worker process."""
    model = PriorityVQA(register, depth)
    # Checkpoints are compared by the energy at one fixed reference temperature.
    # Energies at different betas are not on the same scale, so the reference is
    # the coldest beta used anywhere. Selection never decodes a schedule cover:
    # it only uses the circuit's output probabilities through the energy.
    beta_ref = max(max(settings.betas), max(settings.hop_betas))
    rng = np.random.default_rng(settings.seed + run)
    theta = rng.normal(0, settings.init_scale, model.n_params)
    best = None
    trace = []
    t0 = time.perf_counter()
    for hop in range(settings.hops + 1):
        if hop:
            theta = best[1] + rng.normal(0, settings.hop_sigma, model.n_params)
        for beta in (settings.hop_betas if hop else settings.betas):
            res = minimize(model.energy_grad, theta, args=(beta, settings.mu), jac=True,
                           method='L-BFGS-B', options={'maxiter': settings.maxiter})
            theta = res.x
            p = model.ansatz.state(theta)**2
            if not np.isfinite(res.fun) or not np.isfinite(p).all():
                raise FloatingPointError('Non-finite training result')
            if not p[:model.M].any():
                raise ValueError('No probability on a candidate')
            score = float(model.energy_grad(theta, beta_ref, settings.mu)[0])
            step = dict(restart=run, hop=hop, beta=beta, energy=float(res.fun),
                        energy_ref=score, beta_ref=beta_ref,
                        iterations=int(res.nit), evaluations=int(res.nfev),
                        converged=bool(res.success), message=str(res.message))
            trace.append(step)
            if best is None or score < best[0]:
                best = (score, theta.copy(), step)
    print(f"[train] restart {run} done in {time.perf_counter() - t0:.0f}s, "
          f"best energy_ref={best[0]:.4f}", flush=True)
    return best, trace


def train(register, settings=Settings()):
    """A zero-qubit kernel bypasses variational training.

    With workers > 1 the seeded restarts run in separate processes (true multi-core:
    threads would serialize on the GIL). Results are identical to a serial run.
    """
    if register.qubits == 0:
        return Training(None, None, np.ones(1), [], None, settings)
    depth = settings.layers or (2 if register.qubits <= 5 else 24)
    model = PriorityVQA(register, depth)

    n = settings.restarts
    if settings.workers == 1 or n == 1:
        runs = [_restart(register, depth, settings, i) for i in range(n)]
    else:
        with ProcessPoolExecutor(min(settings.workers, n)) as executor:
            runs = list(executor.map(_restart, [register] * n, [depth] * n,
                                     [settings] * n, range(n)))
    # The restart with the lowest reference energy wins (ties: lowest restart index).
    _, theta, step = min((r[0] for r in runs), key=lambda r: (r[0], r[2]['restart']))
    history = [checkpoint for _, trace in runs for checkpoint in trace]
    return Training(model.ansatz, theta, model.ansatz.state(theta)**2, history, step, settings)
