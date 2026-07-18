"""Run judge evaluation with resumable per-judge JSONL outputs."""

from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter

from grounded_context.artifacts.io import load_jsonl_tolerant, write_jsonl
from grounded_context.config.judges import JudgeConfig
from grounded_context.evaluation.judges.consensus import merge_judge_rows
from grounded_context.evaluation.judges.evaluator import evaluate_rows_with_judge
from grounded_context.evaluation.judges.metrics import summarize_merged_judgments
from grounded_context.execution.checkpoints import (
    build_judge_checkpoint_payload,
    write_checkpoint,
)
from grounded_context.inference.azure import (
    clear_azure_request_label,
    set_azure_request_label,
)

_JUDGE_PERSIST_BATCH_SIZE = 50


@dataclass(frozen=True)
class JudgeRunOutcome:
    """Observed state for one judge output after one execution attempt."""

    judge_name: str
    judge_model: str
    rows: list[dict[str, object]]
    total_rows: int
    error_message: str | None = None

    @property
    def completed_rows(self) -> int:
        return len(self.rows)

    @property
    def completed(self) -> bool:
        return self.error_message is None and self.completed_rows == self.total_rows


@dataclass(frozen=True)
class JudgeEvaluationOutcome:
    """Consolidated result of one judge-evaluation stage."""

    judge_a: JudgeRunOutcome
    judge_b: JudgeRunOutcome
    merged_rows: list[dict[str, object]] | None
    summary: dict[str, object] | None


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


def _load_persisted_rows(
    path: Path,
    *,
    judge_config: JudgeConfig,
    allow_mismatch: bool,
) -> list[dict[str, object]] | None:
    rows, had_partial_last_line = load_jsonl_tolerant(path)
    try:
        _validate_existing_rows(rows, judge_config=judge_config, path=path)
    except SystemExit:
        if allow_mismatch:
            return None
        raise
    _rewrite_partial_output(path, rows, had_partial_last_line)
    return rows


def _append_jsonl_rows(
    rows: list[dict[str, object]],
    path: Path,
) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=True))
            handle.write("\n")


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


def _write_failed_judge_checkpoint(
    *,
    path: Path,
    input_file: Path,
    output_file: Path,
    judge_config: JudgeConfig,
    total_rows: int,
    completed_rows: int,
    started_at: float,
    error_message: str,
    last_case_id: str | None = None,
    last_scenario_name: str | None = None,
) -> None:
    checkpoint_payload = build_judge_checkpoint_payload(
        input_file=input_file,
        output_file=output_file,
        judge_name=judge_config.judge_name,
        judge_model=judge_config.model,
        total_rows=total_rows,
        completed_rows=completed_rows,
        status="failed",
        elapsed_s=perf_counter() - started_at,
        last_case_id=last_case_id,
        last_scenario_name=last_scenario_name,
    )
    checkpoint_payload["error_message"] = error_message
    write_checkpoint(checkpoint_payload, path)


def _build_judge_outcome(
    *,
    judge_config: JudgeConfig,
    rows: list[dict[str, object]] | None,
    total_rows: int,
    error_message: str | None,
) -> JudgeRunOutcome:
    return JudgeRunOutcome(
        judge_name=judge_config.judge_name,
        judge_model=judge_config.model,
        rows=rows or [],
        total_rows=total_rows,
        error_message=error_message,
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


def _run_resumable_judge_impl(
    *,
    run_rows: list[dict[str, object]],
    input_path: Path,
    output_path: Path,
    checkpoint_path: Path,
    judge_config: JudgeConfig,
) -> list[dict[str, object]]:
    """Execute one judge while the thread-local request label is already bound."""

    existing_rows = _load_persisted_rows(
        output_path,
        judge_config=judge_config,
        allow_mismatch=False,
    ) or []
    completed_keys = {_row_key(row) for row in existing_rows}
    pending_rows = [row for row in run_rows if _row_key(row) not in completed_keys]
    total_rows = len(run_rows)
    stage_started_at = perf_counter()
    initial_completed_rows = len(existing_rows)
    processed_rows = len(existing_rows)
    persisted_rows = len(existing_rows)
    total_inference_latency_s = sum(
        float(row.get("judge_latency_s") or 0.0) for row in existing_rows
    )
    buffered_rows: list[dict[str, object]] = []

    print(
        f"[{judge_config.judge_name}] recovered {persisted_rows}/{total_rows} rows",
        flush=True,
    )
    _write_judge_checkpoint(
        path=checkpoint_path,
        input_file=input_path,
        output_file=output_path,
        judge_config=judge_config,
        total_rows=total_rows,
        completed_rows=persisted_rows,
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
            completed_rows=persisted_rows,
            status="completed",
            started_at=stage_started_at,
        )
        return existing_rows

    next_row = pending_rows[0]
    print(
        f"[{judge_config.judge_name}] resuming at {processed_rows + 1}/{total_rows} | "
        f"case {next_row.get('case_id')} | scenario {next_row.get('scenario_name')}",
        flush=True,
    )

    def _on_row(evaluated_row: dict[str, object]) -> None:
        nonlocal processed_rows, persisted_rows, total_inference_latency_s

        buffered_rows.append(evaluated_row)
        processed_rows += 1
        total_inference_latency_s += float(evaluated_row.get("judge_latency_s") or 0.0)

        if _should_print_progress(processed_rows, total_rows):
            stage_elapsed_s = perf_counter() - stage_started_at
            processed_this_session = processed_rows - initial_completed_rows
            avg_inference_latency_s = (
                total_inference_latency_s / processed_rows if processed_rows else None
            )
            avg_wall_per_row_s = (
                stage_elapsed_s / processed_this_session
                if processed_this_session > 0
                else None
            )
            remaining_rows = max(total_rows - processed_rows, 0)
            eta_s = (
                avg_wall_per_row_s * remaining_rows
                if avg_wall_per_row_s is not None
                else None
            )
            print(
                f"[{judge_config.judge_name}] {processed_rows}/{total_rows} | "
                f"stage wall {stage_elapsed_s:.1f}s | "
                f"avg infer {avg_inference_latency_s:.2f}s | "
                f"eta {format_duration(eta_s)}",
                flush=True,
            )

        if len(buffered_rows) < _JUDGE_PERSIST_BATCH_SIZE:
            return

        _append_jsonl_rows(buffered_rows, output_path)
        persisted_rows += len(buffered_rows)
        last_persisted_row = buffered_rows[-1]
        buffered_rows.clear()
        _write_judge_checkpoint(
            path=checkpoint_path,
            input_file=input_path,
            output_file=output_path,
            judge_config=judge_config,
            total_rows=total_rows,
            completed_rows=persisted_rows,
            status="running",
            started_at=stage_started_at,
            last_case_id=str(last_persisted_row.get("case_id") or ""),
            last_scenario_name=str(last_persisted_row.get("scenario_name") or ""),
        )

    try:
        new_rows = evaluate_rows_with_judge(
            pending_rows,
            judge_config=judge_config,
            on_row=_on_row,
        )
    except Exception as exc:
        last_failed_row = buffered_rows[-1] if buffered_rows else None
        if buffered_rows:
            _append_jsonl_rows(buffered_rows, output_path)
            persisted_rows += len(buffered_rows)
            buffered_rows.clear()
        _write_failed_judge_checkpoint(
            path=checkpoint_path,
            input_file=input_path,
            output_file=output_path,
            judge_config=judge_config,
            total_rows=total_rows,
            completed_rows=persisted_rows,
            started_at=stage_started_at,
            error_message=f"{type(exc).__name__}: {exc}",
            last_case_id=(
                str(last_failed_row.get("case_id") or "")
                if last_failed_row is not None
                else None
            ),
            last_scenario_name=(
                str(last_failed_row.get("scenario_name") or "")
                if last_failed_row is not None
                else None
            ),
        )
        raise

    all_rows = existing_rows + new_rows
    if buffered_rows:
        _append_jsonl_rows(buffered_rows, output_path)
        persisted_rows += len(buffered_rows)
        buffered_rows.clear()
    last_completed_row = all_rows[-1] if all_rows else None
    _write_judge_checkpoint(
        path=checkpoint_path,
        input_file=input_path,
        output_file=output_path,
        judge_config=judge_config,
        total_rows=total_rows,
        completed_rows=persisted_rows,
        status="completed",
        started_at=stage_started_at,
        last_case_id=(
            str(last_completed_row.get("case_id") or "")
            if last_completed_row is not None
            else None
        ),
        last_scenario_name=(
            str(last_completed_row.get("scenario_name") or "")
            if last_completed_row is not None
            else None
        ),
    )
    return all_rows


def run_resumable_judge(
    *,
    run_rows: list[dict[str, object]],
    input_path: Path,
    output_path: Path,
    checkpoint_path: Path,
    judge_config: JudgeConfig,
) -> list[dict[str, object]]:
    """Resume or execute one judge over all pending run rows."""

    set_azure_request_label(judge_config.judge_name)
    try:
        return _run_resumable_judge_impl(
            run_rows=run_rows,
            input_path=input_path,
            output_path=output_path,
            checkpoint_path=checkpoint_path,
            judge_config=judge_config,
        )
    finally:
        clear_azure_request_label()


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
    selected_judges: tuple[str, ...] = ("a", "b"),
) -> JudgeEvaluationOutcome:
    """Run the selected judges and merge outputs only when both complete."""

    requested_judges = tuple(dict.fromkeys(selected_judges))
    if not requested_judges:
        raise SystemExit("At least one judge must be selected.")
    if any(judge_code not in {"a", "b"} for judge_code in requested_judges):
        raise SystemExit("selected_judges must contain only 'a' and/or 'b'.")

    future_metadata: dict[object, tuple[str, Path, Path, JudgeConfig]] = {}
    worker_count = len(requested_judges)
    with ThreadPoolExecutor(max_workers=worker_count) as executor:
        if "a" in requested_judges:
            future_metadata[
                executor.submit(
                    run_resumable_judge,
                    run_rows=run_rows,
                    input_path=input_path,
                    output_path=judge_a_output_path,
                    checkpoint_path=judge_a_checkpoint_path,
                    judge_config=judge_a_config,
                )
            ] = (
                "a",
                judge_a_output_path,
                judge_a_checkpoint_path,
                judge_a_config,
            )
        if "b" in requested_judges:
            future_metadata[
                executor.submit(
                    run_resumable_judge,
                    run_rows=run_rows,
                    input_path=input_path,
                    output_path=judge_b_output_path,
                    checkpoint_path=judge_b_checkpoint_path,
                    judge_config=judge_b_config,
                )
            ] = (
                "b",
                judge_b_output_path,
                judge_b_checkpoint_path,
                judge_b_config,
            )

        judge_errors: dict[str, str] = {}
        for future in as_completed(future_metadata):
            judge_code, _output_path, _checkpoint_path, _judge_config = future_metadata[future]
            try:
                future.result()
            except Exception as exc:
                judge_errors[judge_code] = f"{type(exc).__name__}: {exc}"

    judge_a_rows = _load_persisted_rows(
        judge_a_output_path,
        judge_config=judge_a_config,
        allow_mismatch=("a" not in requested_judges),
    )
    judge_b_rows = _load_persisted_rows(
        judge_b_output_path,
        judge_config=judge_b_config,
        allow_mismatch=("b" not in requested_judges),
    )

    judge_a_outcome = _build_judge_outcome(
        judge_config=judge_a_config,
        rows=judge_a_rows,
        total_rows=len(run_rows),
        error_message=judge_errors.get("a"),
    )
    judge_b_outcome = _build_judge_outcome(
        judge_config=judge_b_config,
        rows=judge_b_rows,
        total_rows=len(run_rows),
        error_message=judge_errors.get("b"),
    )

    merged_rows: list[dict[str, object]] | None = None
    summary: dict[str, object] | None = None
    if judge_a_outcome.completed and judge_b_outcome.completed:
        merged_rows = merge_judge_rows(judge_a_outcome.rows, judge_b_outcome.rows)
        summary = summarize_merged_judgments(
            merged_rows,
            judge_names=(judge_a_config.judge_name, judge_b_config.judge_name),
        )

    return JudgeEvaluationOutcome(
        judge_a=judge_a_outcome,
        judge_b=judge_b_outcome,
        merged_rows=merged_rows,
        summary=summary,
    )
