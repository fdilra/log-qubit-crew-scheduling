"""Official judge integration and hackathon Resource Summary Table reporting."""

from __future__ import annotations

import csv
import importlib.util
import json
from pathlib import Path
from typing import Any, Sequence

from platforms import RunResult


def _load_official_judge() -> Any:
    """Import ``judge.py`` from the repository root (or Python path)."""
    try:
        import judge as official_judge

        return official_judge
    except ImportError:
        judge_path = Path(__file__).resolve().parent.parent / "judge.py"
        if not judge_path.is_file():
            raise FileNotFoundError(f"Could not locate official judge.py at {judge_path}")
        spec = importlib.util.spec_from_file_location("judge", judge_path)
        assert spec is not None and spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module


official_judge = _load_official_judge()

# Proven classical global optima from benchmark/benchmark_report.md (for internal reference).
BENCHMARK_OPTIMA: dict[str, int] = {
    "small": 5,
    "mediumA": 16,
    "mediumB": 10,
    "large": 40,
}

SUMMARY_COLUMNS: tuple[str, ...] = (
    "instance",
    "platform",
    "judge_valid",
    "people",
    "benchmark_opt",
    "statevector_people",
    "overlap_lower_bound",
    "qubits",
    "layers",
    "parameters",
    "logical_cnots",
    "transpiled_depth",
    "transpiled_2q_gates",
    "shots",
    "num_runs",
    "selected_run_index",
    "reused_trained_params",
    "restarts",
    "hops",
    "maxiter",
    "P",
    "maximal",
    "fixed",
    "candidates",
    "zero_support_routes_count",
    "unused_mass",
    "elapsed_seconds",
    "job_ids",
    "output_csv",
)


def _instance_label(instance_csv: str | Path) -> str:
    stem = Path(instance_csv).stem
    return stem.removeprefix("instance_")


def validate_with_judge(
    instance_csv: str | Path,
    solution_csv: str | Path,
) -> dict[str, Any]:
    """Validate ``solution_csv`` against ``instance_csv`` using ``judge.py``."""
    routes = official_judge.load_instance(str(instance_csv))
    errors, people_found = official_judge.judge(routes, str(solution_csv))
    valid = not any(errors.values())
    return {
        "valid": valid,
        "people": people_found if valid else None,
        "people_found": people_found,
        "errors": errors,
        "error_count": sum(len(v) for v in errors.values()),
    }


def validate_results(results: Sequence[RunResult]) -> list[dict[str, Any]]:
    """Run the official judge on every :class:`RunResult` in ``results``."""
    reports: list[dict[str, Any]] = []
    for res in results:
        report = validate_with_judge(res.instance_csv, res.output_csv)
        reports.append(report)
    return reports


def build_resource_summary_rows(
    results: Sequence[RunResult],
    judge_reports: Sequence[dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    """Convert pipeline :class:`RunResult` objects into hackathon Resource Summary rows."""
    if judge_reports is None:
        judge_reports = validate_results(results)

    rows: list[dict[str, Any]] = []
    for res, jrep in zip(results, judge_reports):
        meta = res.metadata or {}
        t_metrics = meta.get("transpiled_metrics") or {}
        t_settings = meta.get("training_settings") or {}
        inst = _instance_label(res.instance_csv)

        rows.append(
            {
                "instance": inst,
                "platform": res.platform_name,
                "judge_valid": bool(jrep["valid"]),
                "people": jrep["people"] if jrep["valid"] else meta.get("people"),
                "benchmark_opt": BENCHMARK_OPTIMA.get(inst),
                "statevector_people": meta.get("statevector_people"),
                "overlap_lower_bound": meta.get("overlap_lower_bound"),
                "qubits": meta.get("qubits"),
                "layers": meta.get("layers"),
                "parameters": meta.get("parameters"),
                "logical_cnots": meta.get("logical_cnots"),
                "transpiled_depth": t_metrics.get("depth"),
                "transpiled_2q_gates": t_metrics.get("two_qubit_gates"),
                "shots": meta.get("shots", res.shots),
                "num_runs": meta.get("num_runs", len(res.job_ids)),
                "selected_run_index": meta.get("selected_run_index"),
                "reused_trained_params": meta.get("reused_trained_params"),
                "restarts": t_settings.get("restarts"),
                "hops": t_settings.get("hops"),
                "maxiter": t_settings.get("maxiter"),
                "P": meta.get("P"),
                "maximal": meta.get("maximal"),
                "fixed": meta.get("fixed"),
                "candidates": meta.get("candidates"),
                "zero_support_routes_count": len(meta.get("zero_support_routes") or []),
                "unused_mass": round(float(meta.get("unused_mass", 0.0)), 6),
                "elapsed_seconds": round(float(res.elapsed_seconds), 3),
                "job_ids": ";".join(res.job_ids),
                "output_csv": str(res.output_csv),
            }
        )
    return rows


def format_markdown_table(rows: Sequence[dict[str, Any]]) -> str:
    """Format a compact Markdown Resource Summary Table for hackathon deliverables."""
    md_cols = [
        ("Instance", "instance"),
        ("Platform / QPU", "platform"),
        ("Valid", "judge_valid"),
        ("N (People)", "people"),
        ("Opt N*", "benchmark_opt"),
        ("Qubits", "qubits"),
        ("Layers", "layers"),
        ("Logical CNOTs", "logical_cnots"),
        ("Transpiled Depth", "transpiled_depth"),
        ("Transpiled 2Q", "transpiled_2q_gates"),
        ("Shots", "shots"),
        ("Runs (Best-of)", "num_runs"),
        ("Time (s)", "elapsed_seconds"),
        ("Solution CSV", "output_csv"),
    ]
    header = "| " + " | ".join(label for label, _ in md_cols) + " |"
    sep = "| " + " | ".join("---" for _ in md_cols) + " |"
    lines = [header, sep]
    for row in rows:
        vals = [
            "-" if row.get(key) is None else str(row.get(key))
            for _, key in md_cols
        ]
        lines.append("| " + " | ".join(vals) + " |")
    return "\n".join(lines) + "\n"


def save_resource_summary(
    output_dir: str | Path,
    rows: Sequence[dict[str, Any]],
) -> dict[str, Path]:
    """Write ``resource_summary.{csv,json,md}`` into ``output_dir``."""
    root = Path(output_dir)
    root.mkdir(parents=True, exist_ok=True)

    csv_path = root / "resource_summary.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=SUMMARY_COLUMNS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)

    json_path = root / "resource_summary.json"
    json_path.write_text(json.dumps(list(rows), indent=2), encoding="utf-8")

    md_path = root / "resource_summary.md"
    md_path.write_text(format_markdown_table(rows), encoding="utf-8")

    return {"csv": csv_path, "json": json_path, "md": md_path}
