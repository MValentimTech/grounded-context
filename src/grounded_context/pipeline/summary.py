"""Aggregate experiment outputs into one stable summary artifact."""

from __future__ import annotations

import json
from pathlib import Path

from grounded_context.evaluation.context_metrics import write_summary


def build_experiment_summary(run_dir: str | Path) -> dict[str, object]:
    run_dir = Path(run_dir)
    judge_dir = run_dir / "judge_eval"

    run_summary = _read_json_if_exists(run_dir / "run.json")
    context_metrics_summary = _read_json_if_exists(run_dir / "context_metrics_summary.json")
    judge_eval_summary = _read_json_if_exists(judge_dir / "judge_eval_summary.json")
    human_audit_summary = _read_json_if_exists(
        judge_dir / "human_audit_vs_judges_summary.json"
    )

    return {
        "run_dir": str(run_dir),
        "artifacts": {
            "responses_file": str(run_dir / "responses.jsonl"),
            "checkpoint_file": str(run_dir / "checkpoint.json"),
            "run_manifest": str(run_dir / "run.json"),
            "scenario_catalog": str(run_dir / "scenario_catalog.json"),
            "execution_config": str(run_dir / "execution_config.json"),
            "examples_dir": str(run_dir / "examples"),
            "context_metrics_file": str(run_dir / "context_metrics.jsonl"),
            "context_metrics_summary": str(run_dir / "context_metrics_summary.json"),
            "judge_eval_summary": str(judge_dir / "judge_eval_summary.json"),
            "human_audit_review_sheet": str(
                judge_dir / "human_audit_review_sheet.jsonl"
            ),
            "human_audit_vs_judges_summary": str(
                judge_dir / "human_audit_vs_judges_summary.json"
            ),
        },
        "available_sections": {
            "run": run_summary is not None,
            "context_metrics": context_metrics_summary is not None,
            "judge_eval": judge_eval_summary is not None,
            "human_audit": human_audit_summary is not None,
        },
        "run": run_summary,
        "context_metrics": context_metrics_summary,
        "judge_eval": judge_eval_summary,
        "human_audit": human_audit_summary,
    }


def write_experiment_summary(
    summary: dict[str, object],
    *,
    output_path: str | Path,
) -> None:
    write_summary(summary, output_path)


def summarize_experiment_directory(
    run_dir: str | Path,
    *,
    output_path: str | Path | None = None,
) -> Path:
    run_dir = Path(run_dir)
    resolved_output = Path(output_path) if output_path else run_dir / "experiment_summary.json"
    summary = build_experiment_summary(run_dir)
    write_experiment_summary(summary, output_path=resolved_output)
    return resolved_output


def _read_json_if_exists(path: Path) -> dict[str, object] | None:
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))

