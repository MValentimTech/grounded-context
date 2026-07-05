"""Run judge evaluation with resumable per-judge JSONL outputs."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import perf_counter

from grounded_context.artifacts.io import (
    append_jsonl_row,
    load_jsonl_tolerant,
    write_jsonl,
)
from grounded_context.config.judges import JudgeConfig
from grounded_context.evaluation.judges.consensus import merge_judge_rows
from grounded_context.evaluation.judges.evaluator import evaluate_rows_with_judge
from grounded_context.evaluation.judges.metrics import summarize_merged_judgments
from grounded_context.execution.checkpoints import (
    build_judge_checkpoint_payload,
    write_checkpoint,
)


def _row_key(row: dict[str, object]) -> tuple[str, str]:
    return str(row["case_id"]), str(row["scenario_name"])


def _should_print_progress(completed_rows: int, total_rows: int) -> bool:
    return completed_rows == 1 or completed_rows % 25 == 0 or completed_rows == total_rows


def _validate_existing_rows(
    rows: list[dict[str, object]],
    *,
    judge_config: JudgeConfig,
    path: Path,
) -> None:
    for row in rows:
        judge_name = str(row.get("judge_name") or "")
        judge_model = str(row.get("judge_model") or "")
        if judge_name != judge_config.judge_name or judge_model != judge_config.model:
            raise SystemExit(
                f"Existing judge output at {path} was created for "
                f"{judge_name}/{judge_model}, not "
                f"{judge_config.judge_name}/{judge_config.model}."
            )


def _rewrite_partial_output(
    path: Path,
    rows: list[dict[str, object]],
    had_partial_last_line: bool,
) -> None:
    if path.exists() and (had_partial_last_line or rows):
        write_jsonl(rows, path)


def _write_judge_checkpoint(
    *,
    path: Path,
    input_file: Path,
    output_file: Path,
    judge_config: JudgeConfig,
    total_rows: int,
    completed_rows: int,
    status: str,
    started_at: float,
    last_case_id: str | None = None,
    last_scenario_name: str | None = None,
) -> None:
    write_checkpoint(
        build_judge_checkpoint_payload(
            input_file=input_file,
            output_file=output_file,
            judge_name=judge_config.judge_name,
            judge_model=judge_config.model,
            total_rows=total_rows,
            completed_rows=completed_rows,
            status=status,
            elapsed_s=perf_counter() - started_at,
            last_case_id=last_case_id,
            last_scenario_name=last_scenario_name,
        ),
        path,
    )


def format_duration(seconds: float | None) -> str:
    """Render a compact human-readable duration."""

    if seconds is None or seconds < 0:
        return "unknown"
    total_seconds = int(round(seconds))
    hours, remainder = divmod(total_seconds, 3600)
    minutes, secs = divmod(remainder, 60)
    if hours:
        return f"{hours}h{minutes:02d}m{secs:02d}s"
    if minutes:
        return f"{minutes}m{secs:02d}s"
    return f"{secs}s"


def run_resumable_judge(
    *,
    run_rows: list[dict[str, object]],
    input_path: Path,
    output_path: Path,
    checkpoint_path: Path,
    judge_config: JudgeConfig,
) -> list[dict[str, object]]:
    """Resume or execute one judge over all pending run rows."""

    existing_rows, had_partial_last_line = load_jsonl_tolerant(output_path)
    _validate_existing_rows(existing_rows, judge_config=judge_config, path=output_path)
    _rewrite_partial_output(output_path, existing_rows, had_partial_last_line)

    completed_keys = {_row_key(row) for row in existing_rows}
    pending_rows = [row for row in run_rows if _row_key(row) not in completed_keys]
    total_rows = len(run_rows)
    stage_started_at = perf_counter()
    initial_completed_rows = len(existing_rows)
    completed_rows = len(existing_rows)
    total_inference_latency_s = sum(
        float(row.get("judge_latency_s") or 0.0) for row in existing_rows
    )

    print(
        f"[{judge_config.judge_name}] recovered {completed_rows}/{total_rows} rows",
        flush=True,
    )
    _write_judge_checkpoint(
        path=checkpoint_path,
        input_file=input_path,
        output_file=output_path,
        judge_config=judge_config,
        total_rows=total_rows,
        completed_rows=completed_rows,
        status="running",
        started_at=stage_started_at,
    )

    if not pending_rows:
        print(f"[{judge_config.judge_name}] nothing to do", flush=True)
        _write_judge_checkpoint(
            path=checkpoint_path,
            input_file=input_path,
            output_file=output_path,
            judge_config=judge_config,
            total_rows=total_rows,
            completed_rows=completed_rows,
            status="completed",
            started_at=stage_started_at,
        )
        return existing_rows

    next_row = pending_rows[0]
    print(
        f"[{judge_config.judge_name}] resuming at {completed_rows + 1}/{total_rows} | "
        f"case {next_row.get('case_id')} | scenario {next_row.get('scenario_name')}",
        flush=True,
    )

    def _on_row(evaluated_row: dict[str, object]) -> None:
        nonlocal completed_rows, total_inference_latency_s

        append_jsonl_row(evaluated_row, output_path)
        completed_rows += 1
        total_inference_latency_s += float(evaluated_row.get("judge_latency_s") or 0.0)

        if _should_print_progress(completed_rows, total_rows):
            stage_elapsed_s = perf_counter() - stage_started_at
            processed_this_session = completed_rows - initial_completed_rows
            avg_inference_latency_s = (
                total_inference_latency_s / completed_rows if completed_rows else None
            )
            avg_wall_per_row_s = (
                stage_elapsed_s / processed_this_session
                if processed_this_session > 0
                else None
            )
            remaining_rows = max(total_rows - completed_rows, 0)
            eta_s = (
                avg_wall_per_row_s * remaining_rows
                if avg_wall_per_row_s is not None
                else None
            )
            print(
                f"[{judge_config.judge_name}] {completed_rows}/{total_rows} | "
                f"stage wall {stage_elapsed_s:.1f}s | "
                f"avg infer {avg_inference_latency_s:.2f}s | "
                f"eta {format_duration(eta_s)}",
                flush=True,
            )

        _write_judge_checkpoint(
            path=checkpoint_path,
            input_file=input_path,
            output_file=output_path,
            judge_config=judge_config,
            total_rows=total_rows,
            completed_rows=completed_rows,
            status="running",
            started_at=stage_started_at,
            last_case_id=str(evaluated_row.get("case_id") or ""),
            last_scenario_name=str(evaluated_row.get("scenario_name") or ""),
        )

    new_rows = evaluate_rows_with_judge(
        pending_rows,
        judge_config=judge_config,
        on_row=_on_row,
    )
    all_rows = existing_rows + new_rows
    write_jsonl(all_rows, output_path)
    _write_judge_checkpoint(
        path=checkpoint_path,
        input_file=input_path,
        output_file=output_path,
        judge_config=judge_config,
        total_rows=total_rows,
        completed_rows=len(all_rows),
        status="completed",
        started_at=stage_started_at,
    )
    return all_rows


def run_parallel_judges(
    *,
    run_rows: list[dict[str, object]],
    input_path: Path,
    judge_a_output_path: Path,
    judge_b_output_path: Path,
    judge_a_checkpoint_path: Path,
    judge_b_checkpoint_path: Path,
    judge_a_config: JudgeConfig,
    judge_b_config: JudgeConfig,
) -> tuple[list[dict[str, object]], list[dict[str, object]], list[dict[str, object]], dict[str, object]]:
    """Run both judges in parallel and return their merged outputs plus summary."""

    with ThreadPoolExecutor(max_workers=2) as executor:
        future_a = executor.submit(
            run_resumable_judge,
            run_rows=run_rows,
            input_path=input_path,
            output_path=judge_a_output_path,
            checkpoint_path=judge_a_checkpoint_path,
            judge_config=judge_a_config,
        )
        future_b = executor.submit(
            run_resumable_judge,
            run_rows=run_rows,
            input_path=input_path,
            output_path=judge_b_output_path,
            checkpoint_path=judge_b_checkpoint_path,
            judge_config=judge_b_config,
        )
        judge_a_rows = future_a.result()
        judge_b_rows = future_b.result()

    merged_rows = merge_judge_rows(judge_a_rows, judge_b_rows)
    summary = summarize_merged_judgments(
        merged_rows,
        judge_names=(judge_a_config.judge_name, judge_b_config.judge_name),
    )
    return judge_a_rows, judge_b_rows, merged_rows, summary
