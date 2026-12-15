"""Quantum execution platform abstractions for Qiskit backends.

Supported platforms:
- :class:`IdealSimulatorPlatform` (Qiskit AerSimulator with BasicSimulator fallback)
- :class:`LagrangePlatform` (PoliTo Lagrange IQM Spark QPU via IQMProvider)
- :class:`GarnetPlatform` (IQM Resonance Garnet QPU via IQMProvider)
"""

from __future__ import annotations

import os
import time
from abc import ABC, abstractmethod
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Iterator, Sequence

if TYPE_CHECKING:
    from qiskit import QuantumCircuit

    from algorithm import QuantumAlgorithm


@dataclass(frozen=True)
class ExperimentConfig:
    """Configuration for a single algorithm run on a platform."""

    instance_csv: str | Path
    output_csv: str | Path
    shots: int | None = None
    params: dict[str, Any] = field(default_factory=dict)


@dataclass
class RunResult:
    """Structured result returned by :meth:`QuantumPlatform.run`."""

    platform_name: str
    algorithm_name: str
    instance_csv: Path
    output_csv: Path
    shots: int
    params: dict[str, Any]
    job_ids: list[str]
    elapsed_seconds: float
    metadata: dict[str, Any] = field(default_factory=dict)


@contextmanager
def _scoped_env(
    *,
    set_vars: dict[str, str] | None = None,
    unset_vars: Sequence[str] = (),
) -> Iterator[None]:
    """Temporarily adjust environment variables and restore them on exit."""
    keys = set(unset_vars) | set((set_vars or {}).keys())
    previous = {k: os.environ.get(k) for k in keys}
    try:
        for k in unset_vars:
            os.environ.pop(k, None)
        for k, v in (set_vars or {}).items():
            os.environ[k] = v
        yield
    finally:
        for k, old_val in previous.items():
            if old_val is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = old_val


class QuantumPlatform(ABC):
    """Base interface for quantum execution backends.

    Algorithms are injected into a platform via :meth:`run` (or
    :meth:`run_experiments`). Inside ``algorithm.solve(...)``, the algorithm
    executes Qiskit circuits through :meth:`execute_circuit`.
    """

    name: str = "base"

    def __init__(
        self,
        *,
        default_shots: int = 1024,
        transpile_optimization_level: int = 1,
    ) -> None:
        self.default_shots = default_shots
        self.transpile_optimization_level = transpile_optimization_level
        self._backend: Any = None
        self._current_run_job_ids: list[str] = []
        self._last_transpiled_metrics: dict[str, Any] | None = None
        self._current_run_transpiled_metrics: list[dict[str, Any]] = []

    @abstractmethod
    def _create_backend(self) -> Any:
        """Create and return the underlying Qiskit backend instance."""

    @contextmanager
    def _execution_context(self) -> Iterator[None]:
        """Optional context entered around backend connection and job calls."""
        yield

    def connect(self) -> Any:
        """Lazily initialize and return the underlying Qiskit backend."""
        if self._backend is None:
            with self._execution_context():
                self._backend = self._create_backend()
        return self._backend

    def disconnect(self) -> None:
        """Drop the cached backend handle so the next call reconnects."""
        self._backend = None

    @property
    def backend(self) -> Any:
        """Connected Qiskit backend (connects lazily on first access)."""
        return self.connect()

    def _prepare_transpiled_circuit(
        self,
        transpiled: QuantumCircuit,
    ) -> QuantumCircuit:
        """Hook for platform-specific circuit metadata or adjustments."""
        return transpiled

    @property
    def last_transpiled_metrics(self) -> dict[str, Any] | None:
        """Metrics of the most recently transpiled circuit."""
        return dict(self._last_transpiled_metrics) if self._last_transpiled_metrics else None

    @staticmethod
    def _extract_circuit_metrics(
        circuit: QuantumCircuit,
        optimization_level: int | None = None,
    ) -> dict[str, Any]:
        """Extract backend-agnostic structural metrics from a Qiskit circuit."""
        op_counts = {str(k): int(v) for k, v in circuit.count_ops().items()}
        two_qubit_gates = 0
        for instr in getattr(circuit, "data", ()):
            op = getattr(instr, "operation", None)
            if op is None:
                continue
            if getattr(op, "name", "") in {"barrier", "measure", "delay", "reset"}:
                continue
            if getattr(op, "num_qubits", 0) >= 2:
                two_qubit_gates += 1
        return {
            "num_qubits": int(circuit.num_qubits),
            "depth": int(circuit.depth()),
            "size": int(circuit.size()),
            "two_qubit_gates": int(two_qubit_gates),
            "op_counts": op_counts,
            "optimization_level": optimization_level,
        }

    def transpile(
        self,
        circuit: QuantumCircuit,
        **transpile_kwargs: Any,
    ) -> QuantumCircuit:
        """Transpile a circuit for this platform's backend."""
        from qiskit import transpile as qiskit_transpile

        with self._execution_context():
            backend = self.connect()
            kwargs = {"optimization_level": self.transpile_optimization_level}
            kwargs.update(transpile_kwargs)
            transpiled = qiskit_transpile(circuit, backend=backend, **kwargs)
            prepared = self._prepare_transpiled_circuit(transpiled)
            self._last_transpiled_metrics = self._extract_circuit_metrics(
                prepared,
                optimization_level=kwargs.get("optimization_level"),
            )
            return prepared

    def execute_circuit(
        self,
        circuit: QuantumCircuit,
        *,
        shots: int | None = None,
        transpile_kwargs: dict[str, Any] | None = None,
        already_transpiled: bool = False,
        **run_kwargs: Any,
    ) -> dict[str, int]:
        """Transpile and execute a single circuit, returning its measurement counts."""
        effective_shots = shots if shots is not None else self.default_shots
        if already_transpiled:
            transpiled = self._prepare_transpiled_circuit(circuit)
            metrics = self._extract_circuit_metrics(
                transpiled,
                optimization_level=self.transpile_optimization_level,
            )
            self._last_transpiled_metrics = metrics
        else:
            transpiled = self.transpile(circuit, **(transpile_kwargs or {}))
            metrics = self._last_transpiled_metrics

        if metrics is not None:
            self._current_run_transpiled_metrics.append(dict(metrics))

        with self._execution_context():
            backend = self.connect()
            job = backend.run([transpiled], shots=effective_shots, **run_kwargs)
            if callable(getattr(job, "job_id", None)):
                self._current_run_job_ids.append(str(job.job_id()))
            raw_counts = job.result().get_counts()

        if isinstance(raw_counts, dict):
            return dict(raw_counts)
        return dict(raw_counts[0])

    def run(
        self,
        algorithm: QuantumAlgorithm,
        instance_csv: str | Path,
        output_csv: str | Path,
        *,
        shots: int | None = None,
        **algo_params: Any,
    ) -> RunResult:
        """Inject ``algorithm`` into this platform and execute it on ``instance_csv``."""
        effective_shots = shots if shots is not None else self.default_shots
        self._current_run_job_ids = []
        self._current_run_transpiled_metrics = []
        self._last_transpiled_metrics = None
        start = time.perf_counter()

        saved_path, metadata = algorithm.solve(
            platform=self,
            instance_csv=instance_csv,
            output_csv=output_csv,
            shots=effective_shots,
            **algo_params,
        )

        elapsed = time.perf_counter() - start
        enriched_metadata = dict(metadata)
        if self._current_run_transpiled_metrics and "transpiled_metrics" not in enriched_metadata:
            enriched_metadata["transpiled_metrics"] = self._current_run_transpiled_metrics[-1]
        return RunResult(
            platform_name=self.name,
            algorithm_name=algorithm.name,
            instance_csv=Path(instance_csv),
            output_csv=Path(saved_path),
            shots=effective_shots,
            params=dict(algo_params),
            job_ids=list(self._current_run_job_ids),
            elapsed_seconds=elapsed,
            metadata=enriched_metadata,
        )

    def run_experiments(
        self,
        algorithm: QuantumAlgorithm,
        experiments: Sequence[ExperimentConfig],
    ) -> list[RunResult]:
        """Run ``algorithm`` sequentially over multiple :class:`ExperimentConfig` entries."""
        results: list[RunResult] = []
        for exp in experiments:
            res = self.run(
                algorithm=algorithm,
                instance_csv=exp.instance_csv,
                output_csv=exp.output_csv,
                shots=exp.shots,
                **exp.params,
            )
            results.append(res)
        return results


class IdealSimulatorPlatform(QuantumPlatform):
    """Local noiseless Qiskit simulator (AerSimulator, falling back to BasicSimulator)."""

    name = "ideal_simulator"

    def __init__(
        self,
        *,
        default_shots: int = 1024,
        seed_simulator: int | None = None,
        transpile_optimization_level: int = 1,
    ) -> None:
        super().__init__(
            default_shots=default_shots,
            transpile_optimization_level=transpile_optimization_level,
        )
        self.seed_simulator = seed_simulator

    def _create_backend(self) -> Any:
        try:
            from qiskit_aer import AerSimulator

            kwargs: dict[str, Any] = {}
            if self.seed_simulator is not None:
                kwargs["seed_simulator"] = self.seed_simulator
            return AerSimulator(**kwargs)
        except ImportError:
            from qiskit.providers.basic_provider import BasicSimulator

            return BasicSimulator()


class LagrangePlatform(QuantumPlatform):
    """PoliTo Lagrange (IQM Spark) QPU via ``iqm.qiskit_iqm.IQMProvider``.

    Requires a token file generated by the ``lagrangeclient`` device login flow
    (default: ``LAGRANGE_TOKENS_FILE`` env var or ``secrets/tokens.json``).
    """

    name = "lagrange"

    def __init__(
        self,
        *,
        tokens_file: str | Path | None = None,
        server_url: str = "https://spark.quantum.linksfoundation.com/",
        quantum_computer: str = "default",
        project: str | None = None,
        default_shots: int = 1024,
        transpile_optimization_level: int = 1,
    ) -> None:
        super().__init__(
            default_shots=default_shots,
            transpile_optimization_level=transpile_optimization_level,
        )
        resolved = tokens_file or os.environ.get("LAGRANGE_TOKENS_FILE") or "secrets/tokens.json"
        self.tokens_file = Path(resolved)
        self.server_url = server_url
        self.quantum_computer = quantum_computer
        self.project = project

    @contextmanager
    def _execution_context(self) -> Iterator[None]:
        if not self.tokens_file.exists():
            raise FileNotFoundError(
                f"Lagrange tokens file not found at '{self.tokens_file}'. "
                "Run `lagrangeclient` first to authenticate."
            )
        # Ensure IQM_TOKEN (used by Resonance/Garnet) does not conflict with IQM_TOKENS_FILE.
        with _scoped_env(
            set_vars={"IQM_TOKENS_FILE": str(self.tokens_file.resolve())},
            unset_vars=("IQM_TOKEN",),
        ):
            yield

    def _create_backend(self) -> Any:
        from iqm.qiskit_iqm import IQMProvider

        provider = IQMProvider(
            self.server_url,
            quantum_computer=self.quantum_computer,
        )
        return provider.get_backend()

    def _prepare_transpiled_circuit(
        self,
        transpiled: QuantumCircuit,
    ) -> QuantumCircuit:
        if self.project:
            transpiled.metadata = dict(transpiled.metadata or {})
            transpiled.metadata["project"] = self.project
        return transpiled


class GarnetPlatform(QuantumPlatform):
    """IQM Resonance Garnet QPU via ``iqm.qiskit_iqm.IQMProvider``.

    Authentication uses ``api_token`` if provided, otherwise the ``IQM_TOKEN``
    environment variable.
    """

    name = "garnet"

    def __init__(
        self,
        *,
        api_token: str | None = None,
        server_url: str = "https://resonance.iqm.tech/",
        device_instance: str = "garnet",
        use_timeslot: bool = False,
        default_shots: int = 1024,
        transpile_optimization_level: int = 1,
    ) -> None:
        super().__init__(
            default_shots=default_shots,
            transpile_optimization_level=transpile_optimization_level,
        )
        self.api_token = api_token
        self.server_url = server_url
        self.device_instance = device_instance
        self.use_timeslot = use_timeslot

    @property
    def quantum_computer(self) -> str:
        if self.use_timeslot and not self.device_instance.endswith(":timeslot"):
            return f"{self.device_instance}:timeslot"
        return self.device_instance

    def _resolve_token(self) -> str:
        token = self.api_token or os.environ.get("IQM_TOKEN")
        if not token:
            raise ValueError(
                "Missing IQM Resonance API token. Pass `api_token=...` to "
                "GarnetPlatform or set the `IQM_TOKEN` environment variable."
            )
        return token

    @contextmanager
    def _execution_context(self) -> Iterator[None]:
        token = self._resolve_token()
        # Ensure IQM_TOKENS_FILE (used by Lagrange) does not conflict with IQM_TOKEN.
        with _scoped_env(
            set_vars={"IQM_TOKEN": token},
            unset_vars=("IQM_TOKENS_FILE",),
        ):
            yield

    def _create_backend(self) -> Any:
        from iqm.qiskit_iqm import IQMProvider

        provider = IQMProvider(
            self.server_url,
            quantum_computer=self.quantum_computer,
        )
        return provider.get_backend()
