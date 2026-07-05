"""Read and write the JSON and JSONL artifacts produced by experiment runs."""

from __future__ import annotations

import json
from dataclasses import asdict
from datetime import datetime
from pathlib import Path

from grounded_context.execution.records import Case, CaseScenarioResult


DEFAULT_RESULTS_DIR = Path("experiment_results")


def load_json(path: str | Path) -> dict[str, object]:
    """Load one UTF-8 JSON file."""

    path = Path(path)
    return json.loads(path.read_text(encoding="utf-8"))


def load_jsonl(path: str | Path) -> list[dict[str, object]]:
    """Load one UTF-8 JSONL file into plain dictionaries."""

    path = Path(path)
    rows: list[dict[str, object]] = []

    for line in path.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if stripped:
            rows.append(json.loads(stripped))

    return rows


def load_jsonl_tolerant(path: str | Path) -> tuple[list[dict[str, object]], bool]:
    """Load JSONL rows and tolerate one truncated final line."""

    path = Path(path)
    if not path.exists():
        return [], False

    rows: list[dict[str, object]] = []
    had_partial_last_line = False
    lines = path.read_text(encoding="utf-8").splitlines()
    for index, raw_line in enumerate(lines):
        stripped = raw_line.strip()
        if not stripped:
            continue
        try:
            payload = json.loads(stripped)
        except json.JSONDecodeError:
            if index == len(lines) - 1:
                had_partial_last_line = True
                break
            raise
        if isinstance(payload, dict):
            rows.append(payload)
    return rows, had_partial_last_line


def write_json(payload: object, path: str | Path) -> None:
    """Write one UTF-8 JSON file with stable formatting."""

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=True) + "\n",
        encoding="utf-8",
    )


def write_jsonl(rows: list[dict[str, object]], path: str | Path) -> None:
    """Write one UTF-8 JSONL file from plain dictionaries."""

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=True))
            handle.write("\n")


def append_jsonl_row(row: dict[str, object], path: str | Path) -> None:
    """Append one plain dictionary row to a UTF-8 JSONL file."""

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8", newline="\n") as handle:
        handle.write(json.dumps(row, ensure_ascii=True))
        handle.write("\n")


def resolve_run_paths(
    *,
    output_file: str | None = None,
    output_dir: str | None = None,
) -> tuple[Path, Path]:
    """Resolve the run directory and the `responses.jsonl` path for one execution."""

    timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    if output_file:
        output_path = Path(output_file)
        if output_path.parent == DEFAULT_RESULTS_DIR:
            run_dir = DEFAULT_RESULTS_DIR / output_path.stem
            output_path = run_dir / output_path.name
        else:
            run_dir = output_path.parent
    elif output_dir:
        run_dir = Path(output_dir)
        output_path = run_dir / "responses.jsonl"
    else:
        run_dir = DEFAULT_RESULTS_DIR / f"experiment-{timestamp}"
        output_path = run_dir / "responses.jsonl"
    return run_dir, output_path


def load_cases(path: str | Path) -> list[Case]:
    """Load benchmark cases from one UTF-8 JSONL file."""

    path = Path(path)
    cases: list[Case] = []

    for line in path.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if not stripped:
            continue

        payload = json.loads(stripped)
        cases.append(
            Case(
                case_id=payload["case_id"],
                question=payload["question"],
                context=payload.get("context"),
                benchmark=payload.get("benchmark", "manual"),
                task_type=payload.get("task_type"),
                source=payload.get("source"),
                metadata=payload.get("metadata", {}),
            )
        )

    return cases


def load_frozen_experiment_cases(
    run_dir: str | Path,
) -> tuple[list[Case], int | None] | None:
    """Load the frozen experiment cases for one run when they already exist."""

    run_dir = Path(run_dir)
    experiment_cases_path = run_dir / "experiment_cases.jsonl"
    if not experiment_cases_path.exists():
        return None

    cases = load_cases(experiment_cases_path)
    if not cases:
        raise SystemExit("The frozen experiment_cases.jsonl file is empty.")

    selection_seed = None
    order_path = run_dir / "experiment_case_order.json"
    if order_path.exists():
        selection_seed = load_json(order_path).get("selection_seed")
    return cases, selection_seed


def load_run_master_seed(run_dir: str | Path) -> int | None:
    """Read the master seed recorded for one run when that metadata is available."""

    run_dir = Path(run_dir)
    resource_plan_path = run_dir / "resource_plan.json"
    if resource_plan_path.exists():
        resource_plan = load_json(resource_plan_path)
        seeds = resource_plan.get("seeds") or {}
        master_seed = seeds.get("master_seed")
        if master_seed is not None:
            return int(master_seed)

    execution_config_path = run_dir / "execution_config.json"
    if not execution_config_path.exists():
        return None

    experiment_settings = load_json(execution_config_path).get("experiment") or {}
    master_seed = experiment_settings.get("master_seed")
    if master_seed is None:
        master_seed = experiment_settings.get("experiment_random_seed")
    if master_seed is None:
        return None
    return int(master_seed)


def write_cases_jsonl(cases: list[Case], path: str | Path) -> None:
    """Write benchmark cases to one UTF-8 JSONL file."""

    write_jsonl([asdict(case) for case in cases], path)


def load_results_jsonl(path: str | Path) -> list[CaseScenarioResult]:
    """Load previously generated experiment rows from JSONL."""

    path = Path(path)
    if not path.exists():
        return []

    rows: list[CaseScenarioResult] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        rows.append(CaseScenarioResult(**json.loads(stripped)))
    return rows


def append_result_jsonl(result: CaseScenarioResult, path: str | Path) -> None:
    """Append one generated row to the incremental responses file."""

    append_jsonl_row(asdict(result), path)


def write_results_jsonl(results: list[CaseScenarioResult], path: str | Path) -> None:
    """Write the full `responses.jsonl` file for one completed generation stage."""

    write_jsonl([asdict(result) for result in results], path)
