"""Checkpoint payload builders for resumable generation and judge stages."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path

from grounded_context.artifacts.io import write_json
from grounded_context.scenarios.catalog import get_scenario_names


def build_checkpoint_payload(
    *,
    run_dir: str | Path,
    input_file: str,
    selected_scenarios: list[str] | None,
    case_count: int,
    rows_written: int,
    wall_elapsed_s: float,
    status: str,
    experiment_case_selection_seed: int | None = None,
    last_case_id: str | None = None,
    last_scenario_name: str | None = None,
    started_at: str | None = None,
) -> dict[str, object]:
    """Build the checkpoint payload for one resumable generation run."""

    return {
        "run_dir": str(Path(run_dir)),
        "input_file": input_file,
        "selected_scenarios": selected_scenarios or list(get_scenario_names()),
        "case_count": case_count,
        "experiment_case_selection_seed": experiment_case_selection_seed,
        "rows_written": rows_written,
        "wall_elapsed_s": wall_elapsed_s,
        "status": status,
        "started_at": started_at,
        "last_write_at": datetime.now().isoformat(timespec="seconds"),
        "last_case_id": last_case_id,
        "last_scenario_name": last_scenario_name,
    }


def build_judge_checkpoint_payload(
    *,
    input_file: str | Path,
    output_file: str | Path,
    judge_name: str,
    judge_model: str,
    total_rows: int,
    completed_rows: int,
    status: str,
    elapsed_s: float,
    last_case_id: str | None = None,
    last_scenario_name: str | None = None,
) -> dict[str, object]:
    """Build the checkpoint payload for one resumable judge stage."""

    return {
        "input_file": str(Path(input_file)),
        "output_file": str(Path(output_file)),
        "judge_name": judge_name,
        "judge_model": judge_model,
        "total_rows": total_rows,
        "completed_rows": completed_rows,
        "status": status,
        "elapsed_s": elapsed_s,
        "last_case_id": last_case_id,
        "last_scenario_name": last_scenario_name,
    }


def write_checkpoint(payload: dict[str, object], path: str | Path) -> Path:
    """Persist one checkpoint payload and return the written path."""

    path = Path(path)
    write_json(payload, path)
    return path
