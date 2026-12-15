"""Quantum algorithm base interface and Priority VQA Crew Scheduling implementation."""

from __future__ import annotations

import hashlib
import json
import time
from abc import ABC, abstractmethod
from dataclasses import asdict
from pathlib import Path
from typing import TYPE_CHECKING, Any

from io_utils import Route, load_instance, save_solution

if TYPE_CHECKING:
    from qiskit import QuantumCircuit

    from platforms import QuantumPlatform


# Tag stored with cached trained angles. Parameters trained under an older
# checkpoint-selection rule are never reused.
SELECTION_RULE = "energy_beta_ref"


def _to_jsonable(obj: Any) -> Any:
    """Recursively convert NumPy/Path/dataclass values to JSON-serializable Python types."""
    if obj is None or isinstance(obj, (bool, int, float, str)):
        return obj
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, dict):
        return {str(k): _to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_jsonable(v) for v in obj]
    if hasattr(obj, "item") and callable(obj.item):
        return obj.item()
    if hasattr(obj, "tolist") and callable(obj.tolist):
        return obj.tolist()
    return str(obj)


class QuantumAlgorithm(ABC):
    """Base interface for quantum algorithms injected into a :class:`QuantumPlatform`.

    Standard lifecycle executed by :meth:`solve`:
        1. ``load_instance(instance_csv)`` -> ``list[Route]``
        2. :meth:`preprocess` -> problem representation
        3. :meth:`execute` -> measurement counts from ``platform``
           (default implementation builds circuits via :meth:`build_circuits`
           and executes each circuit individually via ``platform.execute_circuit``;
           override :meth:`execute` for iterative/variational loops such as QAOA or VQE)
        4. :meth:`postprocess` -> ``list[tuple[person_id, route_id]]``
        5. ``save_solution(assignments, output_csv)`` -> ``Path``
    """

    name: str = "quantum_algorithm"

    def __init__(self, **default_params: Any) -> None:
        self.default_params = dict(default_params)

    def preprocess(self, routes: list[Route], **params: Any) -> Any:
        """Optional optimality-preserving preprocessing of the timetable routes."""
        return routes

    @abstractmethod
    def build_circuits(
        self,
        problem_data: Any,
        **params: Any,
    ) -> list[QuantumCircuit]:
        """Build the Qiskit circuit(s) representing the problem."""

    def execute(
        self,
        platform: QuantumPlatform,
        problem_data: Any,
        *,
        shots: int,
        **params: Any,
    ) -> tuple[list[dict[str, int]], dict[str, Any]]:
        """Execute circuit(s) sequentially on ``platform``, one circuit per job.

        Override this method for variational / hybrid algorithms that need
        multiple rounds of circuit evaluations driven by a classical optimizer.
        """
        circuits = self.build_circuits(problem_data, **params)
        all_counts = [
            platform.execute_circuit(circuit, shots=shots)
            for circuit in circuits
        ]

        metadata = {
            "num_circuits": len(circuits),
            "counts": all_counts,
        }
        return all_counts, metadata

    @abstractmethod
    def postprocess(
        self,
        counts_list: list[dict[str, int]],
        routes: list[Route],
        problem_data: Any,
        **params: Any,
    ) -> list[tuple[int, int]]:
        """Decode quantum measurement counts into ``(person_id, route_id)`` rows."""

    def solve(
        self,
        platform: QuantumPlatform,
        instance_csv: str | Path,
        output_csv: str | Path,
        *,
        shots: int,
        **params: Any,
    ) -> tuple[Path, dict[str, Any]]:
        """Run the full pipeline from input CSV to saved solution CSV."""
        merged_params = {**self.default_params, **params}

        routes = load_instance(instance_csv)
        problem_data = self.preprocess(routes, **merged_params)
        counts_list, metadata = self.execute(
            platform=platform,
            problem_data=problem_data,
            shots=shots,
            **merged_params,
        )
        assignments = self.postprocess(
            counts_list=counts_list,
            routes=routes,
            problem_data=problem_data,
            **merged_params,
        )
        saved_path = save_solution(assignments, output_csv)

        metadata = dict(metadata)
        metadata["num_routes"] = len(routes)
        metadata["num_assignments"] = len(assignments)
        return saved_path, metadata


class CrewSchedulingAlgorithm(QuantumAlgorithm):
    """Priority VQA algorithm for Crew Scheduling.

    Pipeline stages (strictly compliant with the hackathon rules):
        1. **Pre-processing** (:meth:`preprocess`):
           Builds the implicit temporal graph, enumerates all feasible schedules via
           exact DP, retains only maximal schedules, applies optimality-preserving
           exact set-cover reductions (essential columns, duplicate rows/columns,
           row/column dominance with exact work cap), and assigns each surviving
           schedule to a little-endian computational basis state using
           ``ceil(log2(M))`` qubits.
        2. **Quantum circuit & execution** (:meth:`build_circuits`, :meth:`execute`):
           Trains the hardware-efficient real ansatz (``H`` + ``layers + 1`` of ``RY``
           interleaved with linear CNOT chains) on the exact statevector Priority VQA surrogate via
           SciPy L-BFGS-B (operating strictly on quantum energies and angles),
           caches trained angles by exact register fingerprint and circuit depth,
           compiles the trained ansatz to a Qiskit ``QuantumCircuit``, and samples
           it on the injected ``QuantumPlatform`` (Ideal Simulator, Lagrange, or
           IQM Garnet).
        3. **Post-processing** (:meth:`postprocess`):
           Pure deterministic priority readout (``decode_counts``): for each
           residual route, selects the covering schedule with highest measured
           count (ties broken by smallest register index) and unions with fixed
           essential schedules. No classical repair or local search is performed.
    """

    name = "priority_vqa_crew_scheduling"

    def __init__(
        self,
        *,
        essential: bool = True,
        dominance: bool = True,
        layers: int = 0,
        restarts: int = 8,
        hops: int = 10,
        maxiter: int = 1000,
        seed: int = 0,
        workers: int = 1,
        betas: tuple[float, ...] = (
            1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 8.0, 12.0, 16.0, 24.0, 32.0, 64.0
        ),
        hop_betas: tuple[float, ...] = (2.0, 4.0, 8.0, 16.0, 32.0, 64.0),
        init_scale: float = 0.1,
        hop_sigma: float = 0.3,
        mu: float = 0.0,
        reuse_trained: bool = True,
        cache_dir: str | Path | None = None,
        num_runs: int = 1,
        save_artifacts: bool = True,
        transpile_kwargs: dict[str, Any] | None = None,
        **default_params: Any,
    ) -> None:
        super().__init__(
            essential=essential,
            dominance=dominance,
            layers=layers,
            restarts=restarts,
            hops=hops,
            maxiter=maxiter,
            seed=seed,
            workers=workers,
            betas=tuple(betas),
            hop_betas=tuple(hop_betas),
            init_scale=init_scale,
            hop_sigma=hop_sigma,
            mu=mu,
            reuse_trained=reuse_trained,
            cache_dir=cache_dir,
            num_runs=num_runs,
            save_artifacts=save_artifacts,
            transpile_kwargs=transpile_kwargs,
            **default_params,
        )
        # Keyed by (register_fingerprint, qubits, effective_layers) -> (Training, train_seconds)
        self._trained_cache: dict[tuple[str, int, int], tuple[Any, float]] = {}

    @staticmethod
    def _register_fingerprint(register: Any) -> str:
        """Deterministic hash of the exact register encoding to guard parameter reuse."""
        payload = json.dumps(
            {
                "column_ids": register.column_ids,
                "paths": register.paths,
                "route_ids": register.route_ids,
                "rows": register.rows,
                "fixed_ids": register.fixed_ids,
                "fixed": register.fixed,
            },
            sort_keys=True,
            separators=(",", ":"),
        )
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]

    @staticmethod
    def _effective_layers(qubits: int, layers: int) -> int:
        if qubits == 0:
            return 0
        return int(layers) if int(layers) > 0 else (2 if qubits <= 5 else 24)

    @staticmethod
    def _build_settings(params: dict[str, Any]) -> Any:
        from crew_vqa.vqa import Settings

        settings_override = params.get("settings")
        if settings_override is not None:
            if "layers" in params and params["layers"] is not None:
                return Settings(
                    **{
                        **asdict(settings_override),
                        "layers": int(params["layers"]),
                    }
                )
            return settings_override

        return Settings(
            layers=int(params.get("layers", 0)),
            restarts=int(params.get("restarts", 8)),
            hops=int(params.get("hops", 10)),
            maxiter=int(params.get("maxiter", 1000)),
            seed=int(params.get("seed", 0)),
            workers=int(params.get("workers", 1)),
            betas=tuple(float(b) for b in params.get(
                "betas",
                (1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 8.0, 12.0, 16.0, 24.0, 32.0, 64.0),
            )),
            hop_betas=tuple(float(b) for b in params.get(
                "hop_betas",
                (2.0, 4.0, 8.0, 16.0, 32.0, 64.0),
            )),
            init_scale=float(params.get("init_scale", 0.1)),
            hop_sigma=float(params.get("hop_sigma", 0.3)),
            mu=float(params.get("mu", 0.0)),
        )

    def _disk_cache_path(
        self,
        cache_dir: str | Path | None,
        fingerprint: str,
        qubits: int,
        layers: int,
    ) -> Path | None:
        if cache_dir is None:
            return None
        return Path(cache_dir) / f"reg_{fingerprint}_q{qubits}_l{layers}_{SELECTION_RULE}"

    def _load_cached_training(
        self,
        register: Any,
        fingerprint: str,
        effective_layers: int,
        settings: Any,
        cache_dir: str | Path | None,
    ) -> tuple[Any, float] | None:
        key = (fingerprint, register.qubits, effective_layers)
        if key in self._trained_cache:
            return self._trained_cache[key]

        folder = self._disk_cache_path(cache_dir, fingerprint, register.qubits, effective_layers)
        if folder is None or not (folder / "theta.npy").is_file() or not (folder / "meta.json").is_file():
            return None

        import numpy as np
        from crew_vqa.ansatz import RealAnsatz
        from crew_vqa.vqa import Settings, Training

        meta = json.loads((folder / "meta.json").read_text(encoding="utf-8"))
        if (
            meta.get("fingerprint") != fingerprint
            or meta.get("qubits") != register.qubits
            or meta.get("layers") != effective_layers
            or meta.get("selection_rule") != SELECTION_RULE
        ):
            return None

        theta = np.load(folder / "theta.npy")
        ansatz = RealAnsatz(register.qubits, effective_layers)
        if theta.shape != (ansatz.n_params,):
            return None
        probabilities = ansatz.state(theta) ** 2
        saved_settings = meta.get("settings")
        if isinstance(saved_settings, dict):
            saved_settings = dict(saved_settings)
            saved_settings["betas"] = tuple(saved_settings["betas"])
            saved_settings["hop_betas"] = tuple(saved_settings["hop_betas"])
            loaded_settings = Settings(**saved_settings)
        else:
            loaded_settings = settings

        training = Training(
            ansatz=ansatz,
            theta=theta,
            probabilities=probabilities,
            history=meta.get("history", []),
            best_step=meta.get("best_step"),
            settings=loaded_settings,
        )
        train_seconds = float(meta.get("train_seconds", 0.0))
        self._trained_cache[key] = (training, train_seconds)
        return training, train_seconds

    def _save_cached_training(
        self,
        register: Any,
        fingerprint: str,
        effective_layers: int,
        training: Any,
        train_seconds: float,
        cache_dir: str | Path | None,
    ) -> None:
        key = (fingerprint, register.qubits, effective_layers)
        self._trained_cache[key] = (training, train_seconds)

        folder = self._disk_cache_path(cache_dir, fingerprint, register.qubits, effective_layers)
        if folder is None or training.ansatz is None or training.theta is None:
            return

        import numpy as np

        folder.mkdir(parents=True, exist_ok=True)
        np.save(folder / "theta.npy", training.theta)
        meta = {
            "fingerprint": fingerprint,
            "qubits": register.qubits,
            "layers": effective_layers,
            "selection_rule": SELECTION_RULE,
            "train_seconds": train_seconds,
            "settings": _to_jsonable(asdict(training.settings)),
            "best_step": _to_jsonable(training.best_step),
            "history": _to_jsonable(training.history),
        }
        (folder / "meta.json").write_text(
            json.dumps(meta, indent=2, allow_nan=False),
            encoding="utf-8",
        )

    def _obtain_training(
        self,
        problem_data: dict[str, Any],
        params: dict[str, Any],
    ) -> tuple[Any, float, bool]:
        """Return ``(training, train_seconds, reused_flag)`` for ``problem_data``."""
        from crew_vqa.vqa import train

        register = problem_data["register"]
        fingerprint = problem_data["fingerprint"]
        settings = self._build_settings(params)
        effective_layers = self._effective_layers(register.qubits, settings.layers)
        reuse_trained = bool(params.get("reuse_trained", True))
        cache_dir = params.get("cache_dir")

        if register.qubits == 0:
            return train(register, settings), 0.0, False

        if reuse_trained:
            cached = self._load_cached_training(
                register=register,
                fingerprint=fingerprint,
                effective_layers=effective_layers,
                settings=settings,
                cache_dir=cache_dir,
            )
            if cached is not None:
                training, orig_train_seconds = cached
                return training, orig_train_seconds, True

        t0 = time.perf_counter()
        training = train(register, settings)
        train_seconds = time.perf_counter() - t0
        self._save_cached_training(
            register=register,
            fingerprint=fingerprint,
            effective_layers=effective_layers,
            training=training,
            train_seconds=train_seconds,
            cache_dir=cache_dir,
        )
        return training, train_seconds, False

    def preprocess(self, routes: list[Route], **params: Any) -> dict[str, Any]:
        """Run exact optimality-preserving preprocessing from timetable routes."""
        from crew_vqa.maximal_schedules import reduce_maximal
        from crew_vqa.priority_encoding import encode
        from crew_vqa.reachability import Reachability
        from crew_vqa.schedule_generator import prepare
        from crew_vqa.set_cover import reduce_set_cover
        from crew_vqa.temporal_graph import build_temporal_graph_from_routes
        from crew_vqa.validation import overlap_lower_bound

        t0 = time.perf_counter()
        essential = bool(params.get("essential", True))
        dominance = bool(params.get("dominance", True))

        graph = build_temporal_graph_from_routes(routes)
        reach = Reachability(graph, allow_cycles=True)
        pool = prepare(graph, reach)
        if pool.mode != "explicit":
            raise ValueError(
                "This instance requires the implicit slot model. "
                "Priority VQA requires the complete explicit schedule pool."
            )
        maximal = reduce_maximal(pool)
        kernel = reduce_set_cover(maximal, essential=essential, dominance=dominance)
        register = encode(graph, kernel)
        lb = overlap_lower_bound(graph)
        fingerprint = self._register_fingerprint(register)
        preprocess_seconds = time.perf_counter() - t0

        return {
            "routes": routes,
            "num_routes": len(routes),
            "graph": graph,
            "pool": pool,
            "maximal": maximal,
            "kernel": kernel,
            "register": register,
            "overlap_lower_bound": lb,
            "fingerprint": fingerprint,
            "preprocess_seconds": preprocess_seconds,
        }

    def build_circuits(
        self,
        problem_data: dict[str, Any],
        **params: Any,
    ) -> list[QuantumCircuit]:
        """Train (or reuse cached) variational angles and build the Qiskit circuit."""
        register = problem_data["register"]
        training, train_seconds, reused = self._obtain_training(problem_data, params)
        problem_data["_last_training"] = training
        problem_data["_last_train_seconds"] = train_seconds
        problem_data["_last_reused_trained"] = reused

        if register.qubits == 0 or training.ansatz is None:
            return []

        circuit_name = str(
            params.get(
                "circuit_name",
                f"priority_vqa_q{register.qubits}_l{training.ansatz.layers}",
            )
        )
        circuit = training.ansatz.to_qiskit_circuit(training.theta, name=circuit_name)
        return [circuit]

    def execute(
        self,
        platform: QuantumPlatform,
        problem_data: dict[str, Any],
        *,
        shots: int,
        **params: Any,
    ) -> tuple[list[dict[str, int]], dict[str, Any]]:
        """Train/build the Priority VQA circuit and execute it ``num_runs`` times on ``platform``."""
        from crew_vqa.decoding import decode

        register = problem_data["register"]
        maximal = problem_data["maximal"]
        kernel = problem_data["kernel"]

        circuits = self.build_circuits(problem_data, **params)
        training = problem_data["_last_training"]
        train_seconds = float(problem_data["_last_train_seconds"])
        reused_trained = bool(problem_data["_last_reused_trained"])
        ansatz = training.ansatz

        statevector_readout = decode(register, training.probabilities)
        num_runs = max(1, int(params.get("num_runs", 1)))
        transpile_kwargs = dict(params.get("transpile_kwargs") or {})

        counts_list: list[dict[str, int]] = []
        transpiled_metrics: dict[str, Any] | None = None

        exec_start = time.perf_counter()
        if circuits:
            circuit = circuits[0]
            if num_runs == 1:
                raw_counts = platform.execute_circuit(
                    circuit,
                    shots=shots,
                    transpile_kwargs=transpile_kwargs,
                )
                counts_list.append({str(k): int(v) for k, v in raw_counts.items()})
                transpiled_metrics = platform.last_transpiled_metrics
            else:
                transpiled = platform.transpile(circuit, **transpile_kwargs)
                transpiled_metrics = platform.last_transpiled_metrics
                for _ in range(num_runs):
                    raw_counts = platform.execute_circuit(
                        transpiled,
                        shots=shots,
                        already_transpiled=True,
                    )
                    counts_list.append({str(k): int(v) for k, v in raw_counts.items()})
        exec_seconds = time.perf_counter() - exec_start

        metadata: dict[str, Any] = {
            "platform": platform.name,
            "P": int(maximal.original_count),
            "maximal": int(maximal.count),
            "fixed": int(len(kernel.fixed)),
            "candidates": int(len(register.paths)),
            "residual_trips": int(len(register.rows)),
            "overlap_lower_bound": int(problem_data["overlap_lower_bound"]),
            "reduction_options": dict(kernel.options),
            "reduction_stop": str(kernel.stop),
            "reduction_rules": dict(kernel.stats),
            "reduction_passes": int(kernel.passes),
            "reduction_work": int(kernel.comparisons),
            "reduction_budget": int(kernel.budget),
            "register_fingerprint": str(problem_data["fingerprint"]),
            "qubits": int(register.qubits),
            "unused_states": int(register.unused),
            "layers": int(ansatz.layers) if ansatz is not None else 0,
            "parameters": int(ansatz.n_params) if ansatz is not None else 0,
            "logical_cnots": int(ansatz.cnot_count()) if ansatz is not None else 0,
            "reused_trained_params": reused_trained,
            "training_settings": _to_jsonable(asdict(training.settings)),
            "best_training_checkpoint": _to_jsonable(training.best_step),
            "training_steps": len(training.history),
            "objective_evaluations": sum(int(s["evaluations"]) for s in training.history),
            "statevector_people": len(statevector_readout.persons),
            "num_circuits": len(circuits),
            "num_runs": num_runs if circuits else 0,
            "shots": int(shots) if circuits else 0,
            "transpiled_metrics": transpiled_metrics,
            "preprocess_seconds": round(float(problem_data["preprocess_seconds"]), 4),
            "train_seconds": round(train_seconds, 4),
            "quantum_exec_seconds": round(exec_seconds, 4),
            "counts_per_run": counts_list,
            "qasm": ansatz.to_qasm(training.theta) if ansatz is not None else None,
        }
        return counts_list, metadata

    def postprocess(
        self,
        counts_list: list[dict[str, int]],
        routes: list[Route],
        problem_data: dict[str, Any],
        **params: Any,
    ) -> list[tuple[int, int]]:
        """Deterministically decode measurement counts into ``(person_id, route_id)`` rows.

        Strictly follows the Priority VQA readout without classical repair or local search.
        When multiple QPU runs are provided in ``counts_list``, decodes each run
        independently and selects the valid run with the fewest people.
        """
        from crew_vqa.decoding import Readout, decode_counts
        from crew_vqa.validation import validate

        register = problem_data["register"]
        graph = problem_data["graph"]

        if register.qubits == 0:
            persons = list(register.fixed)
            validate(graph, persons)
            readout = Readout([], persons, [], 0.0)
            problem_data["_last_readout"] = {
                "readout": readout,
                "selected_run_index": None,
                "people": len(persons),
                "people_per_run": [],
                "run_errors": [],
                "zero_support_routes": [],
                "unused_mass": 0.0,
                "selected_indices": [],
                "validated_locally": True,
            }
            return [
                (person_id, int(route_id))
                for person_id, path in enumerate(persons, start=1)
                for route_id in path
            ]

        if not counts_list:
            raise ValueError("Expected at least one measurement counts dict for a non-zero qubit circuit.")

        decoded_runs: list[tuple[int, Any]] = []
        people_per_run: list[int | None] = []
        run_errors: list[str | None] = []

        for idx, counts in enumerate(counts_list):
            try:
                readout = decode_counts(register, counts)
                validate(graph, readout.persons)
                decoded_runs.append((idx, readout))
                people_per_run.append(len(readout.persons))
                run_errors.append(None)
            except Exception as exc:
                people_per_run.append(None)
                run_errors.append(str(exc))

        if not decoded_runs:
            raise RuntimeError(
                f"All {len(counts_list)} quantum run(s) failed deterministic decoding: {run_errors}"
            )

        best_idx, best_readout = min(
            decoded_runs,
            key=lambda item: (
                len(item[1].persons),
                len(item[1].zero_support_routes),
                item[1].unused_mass,
                item[0],
            ),
        )

        problem_data["_last_readout"] = {
            "readout": best_readout,
            "selected_run_index": best_idx,
            "people": len(best_readout.persons),
            "people_per_run": people_per_run,
            "run_errors": run_errors,
            "zero_support_routes": list(best_readout.zero_support_routes),
            "unused_mass": float(best_readout.unused_mass),
            "selected_indices": list(best_readout.indices),
            "validated_locally": True,
        }

        return [
            (person_id, int(route_id))
            for person_id, path in enumerate(best_readout.persons, start=1)
            for route_id in path
        ]

    def _save_run_artifacts(
        self,
        *,
        instance_csv: Path,
        output_csv: Path,
        problem_data: dict[str, Any],
        metadata: dict[str, Any],
    ) -> Path:
        """Persist reproducible sidecar artifacts (circuit, register, counts, training, summary)."""
        artifact_dir = output_csv.parent / "artifacts" / output_csv.stem
        artifact_dir.mkdir(parents=True, exist_ok=True)

        register = problem_data["register"]
        kernel = problem_data["kernel"]
        training = problem_data.get("_last_training")

        def write_json(filename: str, data: Any) -> None:
            (artifact_dir / filename).write_text(
                json.dumps(_to_jsonable(data), indent=2, allow_nan=False),
                encoding="utf-8",
            )

        summary = {
            k: v
            for k, v in metadata.items()
            if k not in {"counts_per_run", "qasm"}
        }
        summary["instance_csv"] = str(instance_csv)
        summary["output_csv"] = str(output_csv)

        write_json("summary.json", summary)
        write_json("register.json", asdict(register))
        write_json("reductions.json", kernel.trace)
        write_json("counts.json", metadata.get("counts_per_run", []))
        if training is not None:
            write_json("training.json", training.history)
            if training.ansatz is not None and training.theta is not None:
                import numpy as np

                np.save(artifact_dir / "theta.npy", training.theta)
                np.save(artifact_dir / "probabilities.npy", training.probabilities)
                qasm = metadata.get("qasm") or training.ansatz.to_qasm(training.theta)
                (artifact_dir / "circuit.qasm").write_text(qasm, encoding="utf-8")

        return artifact_dir

    def solve(
        self,
        platform: QuantumPlatform,
        instance_csv: str | Path,
        output_csv: str | Path,
        *,
        shots: int,
        **params: Any,
    ) -> tuple[Path, dict[str, Any]]:
        """Execute preprocessing, quantum circuit sampling, deterministic decoding, and artifact export."""
        merged_params = {**self.default_params, **params}

        routes = load_instance(instance_csv)
        problem_data = self.preprocess(routes, **merged_params)
        counts_list, metadata = self.execute(
            platform=platform,
            problem_data=problem_data,
            shots=shots,
            **merged_params,
        )
        assignments = self.postprocess(
            counts_list=counts_list,
            routes=routes,
            problem_data=problem_data,
            **merged_params,
        )
        saved_path = save_solution(assignments, output_csv)

        readout_info = problem_data.get("_last_readout", {})
        metadata = dict(metadata)
        metadata["num_routes"] = len(routes)
        metadata["num_assignments"] = len(assignments)
        metadata["people"] = readout_info.get("people")
        metadata["meets_lower_bound"] = (
            readout_info.get("people") == metadata.get("overlap_lower_bound")
        )
        metadata["selected_run_index"] = readout_info.get("selected_run_index")
        metadata["people_per_run"] = readout_info.get("people_per_run", [])
        metadata["run_errors"] = readout_info.get("run_errors", [])
        metadata["zero_support_routes"] = readout_info.get("zero_support_routes", [])
        metadata["unused_mass"] = readout_info.get("unused_mass", 0.0)
        metadata["selected_indices"] = readout_info.get("selected_indices", [])
        metadata["validated_locally"] = readout_info.get("validated_locally", False)

        if bool(merged_params.get("save_artifacts", True)):
            artifact_dir = self._save_run_artifacts(
                instance_csv=Path(instance_csv),
                output_csv=saved_path,
                problem_data=problem_data,
                metadata=metadata,
            )
            metadata["artifact_dir"] = str(artifact_dir)

        return saved_path, metadata
