"""Run the main experiment suite and store one timestamped run directory."""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
from pathlib import Path
from time import perf_counter
from traceback import format_exc

from grounded_context.artifacts.io import (
    append_jsonl_row,
    append_result_jsonl,
    load_frozen_experiment_cases,
    load_json,
    load_jsonl_tolerant,
    load_results_jsonl,
    resolve_run_paths,
    write_json,
    write_jsonl,
)
from grounded_context.execution.backend_profiles import (
    add_backend_profile_arguments,
    apply_backend_profile,
)
from grounded_context.artifacts.outputs import (
    write_execution_config,
    write_run_case_inputs,
    write_run_artifacts,
    write_scenario_catalog,
)
from grounded_context.execution.checkpoints import (
    build_checkpoint_payload,
    write_checkpoint,
)
from grounded_context.execution.resources import (
    prepare_experiment_resources,
    select_experiment_cases,
)
from grounded_context.inference.backend_selection import build_chat_client
from grounded_context.execution.experiment import (
    CaseScenarioExecutionError,
    run_experiment,
)
from grounded_context.config.experiment import (
    load_experiment_config,
    resolve_experiment_case_selection_seed,
)
from grounded_context.config.structured_context import load_structuring_config
from grounded_context.scenarios.catalog import get_scenario_names
from grounded_context.execution.run_inputs import (
    describe_rag_refinement_subset,
    load_filtered_experiment_cases,
    resolve_selected_scenario_names,
    safe_model_info,
    safe_runtime_model_info,
)


@dataclass(frozen=True)
class _GenerationFailureRecord:
    """Record one skipped case-scenario generation failure for later audit and resume."""

    case_id: str
    scenario_name: str
    model: str
    error_type: str
    error_message: str


@dataclass(frozen=True)
class _ResumeState:
    """Capture the frozen state required to resume one interrupted generation run."""

    run_dir: Path
    output_path: Path
    input_file: str
    selected_scenario_names: list[str]
    experiment_cases: list
    experiment_case_selection_seed: int | None
    completed_results: list
    completed_pairs: set[tuple[str, str]]
    failed_pairs: set[tuple[str, str]]
    generation_failure_records: list[_GenerationFailureRecord]
    elapsed_offset_s: float


def _generation_failure_rows_path(run_dir: Path) -> Path:
    return run_dir / "generation_failures.jsonl"


def _serialize_generation_failure_rows(
    rows: list[_GenerationFailureRecord],
) -> list[dict[str, object]]:
    return [asdict(row) for row in rows]


def _load_generation_failure_records(
    run_dir: Path,
) -> list[_GenerationFailureRecord]:
    failure_rows_path = _generation_failure_rows_path(run_dir)
    failure_rows, had_partial_last_line = load_jsonl_tolerant(failure_rows_path)
    if failure_rows_path.exists() and (had_partial_last_line or failure_rows):
        write_jsonl(failure_rows, failure_rows_path)

    records: list[_GenerationFailureRecord] = []
    for row in failure_rows:
        records.append(
            _GenerationFailureRecord(
                case_id=str(row["case_id"]),
                scenario_name=str(row["scenario_name"]),
                model=str(row.get("model") or ""),
                error_type=str(row.get("error_type") or ""),
                error_message=str(row.get("error_message") or ""),
            )
        )
    return records


def _build_legacy_inference_failure_record(
    run_dir: Path,
) -> _GenerationFailureRecord | None:
    error_path = run_dir / "generation_error.json"
    if not error_path.exists():
        return None

    payload = load_json(error_path)
    if str(payload.get("error_type") or "") != "CaseScenarioExecutionError":
        return None

    error_message = str(payload.get("error_message") or "")
    if "error_type=InferenceError" not in error_message:
        return None

    failed_case_id = payload.get("failed_case_id")
    failed_scenario_name = payload.get("failed_scenario_name")
    if not failed_case_id or not failed_scenario_name:
        return None

    model = ""
    model_marker = " model="
    error_type_marker = " error_type="
    if model_marker in error_message and error_type_marker in error_message:
        model = error_message.split(model_marker, maxsplit=1)[1].split(
            error_type_marker,
            maxsplit=1,
        )[0]

    return _GenerationFailureRecord(
        case_id=str(failed_case_id),
        scenario_name=str(failed_scenario_name),
        model=model,
        error_type="InferenceError",
        error_message=error_message,
    )


def _load_resume_failure_records(
    *,
    run_dir: Path,
    continue_on_inference_error: bool,
) -> list[_GenerationFailureRecord]:
    records = _load_generation_failure_records(run_dir)
    if not continue_on_inference_error:
        return records

    legacy_record = _build_legacy_inference_failure_record(run_dir)
    if legacy_record is None:
        return records

    existing_pairs = {
        (record.case_id, record.scenario_name)
        for record in records
    }
    if (legacy_record.case_id, legacy_record.scenario_name) not in existing_pairs:
        records.append(legacy_record)
    return records


def _write_generation_checkpoint(
    *,
    checkpoint_path,
    run_dir,
    input_file: str,
    selected_scenario_names: list[str],
    case_count: int,
    experiment_case_selection_seed: int | None,
    rows_written: int,
    wall_elapsed_s: float,
    skipped_inference_error_count: int,
    status: str,
    last_case_id: str | None,
    last_scenario_name: str | None,
) -> None:
    """Persist the current generation progress for one run."""

    payload = build_checkpoint_payload(
        run_dir=run_dir,
        input_file=input_file,
        selected_scenarios=selected_scenario_names,
        case_count=case_count,
        experiment_case_selection_seed=experiment_case_selection_seed,
        rows_written=rows_written,
        wall_elapsed_s=wall_elapsed_s,
        status=status,
        last_case_id=last_case_id,
        last_scenario_name=last_scenario_name,
    )
    payload["skipped_inference_error_count"] = skipped_inference_error_count
    payload["processed_pair_count"] = rows_written + skipped_inference_error_count
    write_checkpoint(payload, checkpoint_path)


def _load_resume_state(
    *,
    resume_run_dir: str,
    continue_on_inference_error: bool,
) -> _ResumeState:
    """Load the frozen inputs and completed rows for one interrupted run."""

    run_dir = Path(resume_run_dir)
    checkpoint_path = run_dir / "checkpoint.json"
    if not checkpoint_path.exists():
        raise SystemExit(
            f"Cannot resume without checkpoint.json in {run_dir}."
        )

    frozen_cases = load_frozen_experiment_cases(run_dir)
    if frozen_cases is None:
        raise SystemExit(
            f"Cannot resume {run_dir}: experiment_cases.jsonl is missing."
        )

    checkpoint_payload = load_json(checkpoint_path)
    input_file = str(checkpoint_payload["input_file"])
    selected_scenario_names = list(checkpoint_payload["selected_scenarios"])
    elapsed_offset_s = float(checkpoint_payload.get("wall_elapsed_s") or 0.0)
    experiment_cases, experiment_case_selection_seed = frozen_cases
    output_path = run_dir / "responses.jsonl"
    completed_results = load_results_jsonl(output_path)
    generation_failure_records = _load_resume_failure_records(
        run_dir=run_dir,
        continue_on_inference_error=continue_on_inference_error,
    )
    completed_pairs: set[tuple[str, str]] = set()
    failed_pairs = {
        (record.case_id, record.scenario_name)
        for record in generation_failure_records
    }

    for result in completed_results:
        key = (result.case_id, result.scenario_name)
        if key in completed_pairs:
            raise SystemExit(
                "Cannot resume because responses.jsonl already contains duplicate "
                f"case-scenario rows: case_id={result.case_id} "
                f"scenario={result.scenario_name}."
            )
        completed_pairs.add(key)

    if len(experiment_cases) != int(checkpoint_payload["case_count"]):
        raise SystemExit(
            "Cannot resume because the frozen experiment case count no longer matches "
            "the checkpoint metadata."
        )

    return _ResumeState(
        run_dir=run_dir,
        output_path=output_path,
        input_file=input_file,
        selected_scenario_names=selected_scenario_names,
        experiment_cases=experiment_cases,
        experiment_case_selection_seed=experiment_case_selection_seed,
        completed_results=completed_results,
        completed_pairs=completed_pairs,
        failed_pairs=failed_pairs,
        generation_failure_records=generation_failure_records,
        elapsed_offset_s=elapsed_offset_s,
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run the experiment suite through the configured inference backend."
    )
    add_backend_profile_arguments(parser)
    parser.add_argument(
        "--input-file",
        default=None,
        help="JSONL file with benchmark cases.",
    )
    parser.add_argument(
        "--rag-refinement-cases-file",
        default=None,
        help="Optional JSONL file with cases reserved for RAG refinement.",
    )
    parser.add_argument(
        "--output-file",
        default=None,
        help="Destination JSONL file for experiment results.",
    )
    parser.add_argument(
        "--output-dir",
        default=None,
        help="Destination directory for organized experiment output.",
    )
    parser.add_argument(
        "--resume-run-dir",
        default=None,
        help="Existing run directory to resume from its frozen inputs and checkpoint.",
    )
    parser.add_argument(
        "--scenario",
        action="append",
        choices=get_scenario_names(),
        help="Experiment scenario to run. Repeat the flag to select more than one.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Maximum number of cases to load from the input file.",
    )
    parser.add_argument(
        "--experiment-case-selection-seed",
        type=int,
        default=None,
        help="Explicit seed override for deterministic experiment-case ordering.",
    )
    parser.add_argument(
        "--continue-on-inference-error",
        action="store_true",
        help=(
            "Record case-scenario inference failures in generation_failures.jsonl "
            "and continue the run instead of aborting."
        ),
    )
    args = parser.parse_args()
    if args.resume_run_dir and any(
        value is not None
        for value in (
            args.output_file,
            args.output_dir,
            args.scenario,
            args.limit,
            args.experiment_case_selection_seed,
            args.rag_refinement_cases_file,
        )
    ):
        raise SystemExit(
            "--resume-run-dir cannot be combined with output, scenario, limit, "
            "seed override, or rag-refinement subset selection flags."
        )
    runtime_config = apply_backend_profile(args)
    experiment_config = load_experiment_config()
    resume_state = (
        _load_resume_state(
            resume_run_dir=args.resume_run_dir,
            continue_on_inference_error=args.continue_on_inference_error,
        )
        if args.resume_run_dir
        else None
    )
    if resume_state is None and not args.input_file:
        raise SystemExit("--input-file is required when --resume-run-dir is not used.")

    if resume_state is not None:
        selected_scenario_names = list(resume_state.selected_scenario_names)
        rag_refinement_subset = describe_rag_refinement_subset(None)
        experiment_case_selection_seed = resume_state.experiment_case_selection_seed
        experiment_cases = list(resume_state.experiment_cases)
        run_dir = resume_state.run_dir
        output_path = resume_state.output_path
    else:
        selected_scenario_names = resolve_selected_scenario_names(args.scenario)
        rag_refinement_subset = describe_rag_refinement_subset(
            args.rag_refinement_cases_file
        )
        experiment_case_selection_seed = resolve_experiment_case_selection_seed(
            experiment_config,
            override_seed=args.experiment_case_selection_seed,
        )
        experiment_cases, experiment_case_selection_seed = select_experiment_cases(
            load_filtered_experiment_cases(
                input_file=args.input_file,
                rag_refinement_cases_file=args.rag_refinement_cases_file,
            ),
            limit=args.limit,
            selection_seed=experiment_case_selection_seed,
        )
        run_dir, output_path = resolve_run_paths(
            output_file=args.output_file,
            output_dir=args.output_dir,
        )

    run_dir.mkdir(parents=True, exist_ok=True)
    print(f"[run_experiment] run_dir={run_dir}", flush=True)
    client = build_chat_client(runtime_config)
    if resume_state is not None and resume_state.completed_results:
        print(
            "[run_experiment] resume_warning "
            "execution_config.json is not available for failed runs; keep the same "
            "backend flags and model environment used by the original run.",
            flush=True,
        )
        print(
            "[run_experiment] resuming_generation "
            f"completed_rows={len(resume_state.completed_results)}/"
            f"{len(experiment_cases) * len(selected_scenario_names)}",
            flush=True,
        )
        if resume_state.generation_failure_records:
            print(
                "[run_experiment] recovered_generation_failures "
                f"count={len(resume_state.generation_failure_records)}",
                flush=True,
            )
    print(
        "[run_experiment] preparing_resources "
        f"cases={len(experiment_cases)} scenarios={len(selected_scenario_names)}",
        flush=True,
    )
    shared_resources = prepare_experiment_resources(
        cases=experiment_cases,
        scenario_names=selected_scenario_names,
        client=client,
        runtime_config=runtime_config,
        experiment_config=experiment_config,
        experiment_case_selection_seed=experiment_case_selection_seed,
    )
    print("[run_experiment] resource_preparation_done", flush=True)
    if resume_state is None:
        write_run_case_inputs(
            run_dir=run_dir,
            experiment_cases=experiment_cases,
            experiment_case_selection_seed=experiment_case_selection_seed,
            case_scenario_validation_rows=shared_resources.case_scenario_validation_rows,
            global_summary_artifacts=shared_resources.global_summary_artifacts,
            resource_plan=shared_resources.resource_plan,
        )
    print("[run_experiment] starting_case_scenario_execution", flush=True)
    checkpoint_path = run_dir / "checkpoint.json"
    error_path = run_dir / "generation_error.json"
    generation_failures_path = _generation_failure_rows_path(run_dir)
    suite_start = perf_counter()
    existing_results = (
        list(resume_state.completed_results) if resume_state is not None else []
    )
    generation_failure_records = (
        list(resume_state.generation_failure_records)
        if resume_state is not None
        else []
    )
    rows_written = len(existing_results)
    skipped_inference_error_count = len(generation_failure_records)
    total_expected_rows = len(experiment_cases) * len(selected_scenario_names)
    last_case_id = existing_results[-1].case_id if existing_results else None
    last_scenario_name = (
        existing_results[-1].scenario_name if existing_results else None
    )
    elapsed_offset_s = resume_state.elapsed_offset_s if resume_state is not None else 0.0
    if generation_failure_records:
        write_jsonl(
            _serialize_generation_failure_rows(generation_failure_records),
            generation_failures_path,
        )

    def _persist_result(result) -> None:
        nonlocal rows_written, last_case_id, last_scenario_name
        append_result_jsonl(result, output_path)
        rows_written += 1
        last_case_id = result.case_id
        last_scenario_name = result.scenario_name
        print(
            f"[generation] rows {rows_written}/{total_expected_rows} "
            f"case={result.case_id} scenario={result.scenario_name}",
            flush=True,
        )
        _write_generation_checkpoint(
            checkpoint_path=checkpoint_path,
            run_dir=run_dir,
            input_file=resume_state.input_file if resume_state is not None else args.input_file,
            selected_scenario_names=selected_scenario_names,
            case_count=len(experiment_cases),
            experiment_case_selection_seed=experiment_case_selection_seed,
            rows_written=rows_written,
            wall_elapsed_s=elapsed_offset_s + (perf_counter() - suite_start),
            skipped_inference_error_count=skipped_inference_error_count,
            status="running",
            last_case_id=last_case_id,
            last_scenario_name=last_scenario_name,
        )

    def _persist_inference_failure(error: CaseScenarioExecutionError) -> None:
        nonlocal skipped_inference_error_count, last_case_id, last_scenario_name

        record = _GenerationFailureRecord(
            case_id=error.case_id,
            scenario_name=error.scenario_name,
            model=error.model,
            error_type=error.error_type,
            error_message=error.error_message,
        )
        generation_failure_records.append(record)
        append_jsonl_row(asdict(record), generation_failures_path)
        skipped_inference_error_count += 1
        last_case_id = error.case_id
        last_scenario_name = error.scenario_name
        print(
            "[generation] skipped_inference_error "
            f"processed={rows_written + skipped_inference_error_count}/{total_expected_rows} "
            f"case={error.case_id} scenario={error.scenario_name}",
            flush=True,
        )
        _write_generation_checkpoint(
            checkpoint_path=checkpoint_path,
            run_dir=run_dir,
            input_file=resume_state.input_file if resume_state is not None else args.input_file,
            selected_scenario_names=selected_scenario_names,
            case_count=len(experiment_cases),
            experiment_case_selection_seed=experiment_case_selection_seed,
            rows_written=rows_written,
            wall_elapsed_s=elapsed_offset_s + (perf_counter() - suite_start),
            skipped_inference_error_count=skipped_inference_error_count,
            status="running",
            last_case_id=last_case_id,
            last_scenario_name=last_scenario_name,
        )

    if resume_state is None:
        _write_generation_checkpoint(
            checkpoint_path=checkpoint_path,
            run_dir=run_dir,
            input_file=args.input_file,
            selected_scenario_names=selected_scenario_names,
            case_count=len(experiment_cases),
            experiment_case_selection_seed=experiment_case_selection_seed,
            rows_written=0,
            wall_elapsed_s=0.0,
            skipped_inference_error_count=0,
            status="running",
            last_case_id=None,
            last_scenario_name=None,
        )
    try:
        new_results = run_experiment(
            experiment_cases,
            scenario_names=selected_scenario_names,
            shared_resources=shared_resources,
            client=client,
            skip_pairs=(
                (
                    resume_state.completed_pairs | resume_state.failed_pairs
                    if resume_state is not None
                    else None
                )
            ),
            continue_on_inference_error=args.continue_on_inference_error,
            on_inference_error=(
                _persist_inference_failure
                if args.continue_on_inference_error
                else None
            ),
            on_result=_persist_result,
        )
    except Exception as error:
        suite_elapsed_s = elapsed_offset_s + (perf_counter() - suite_start)
        failed_case_id = (
            error.case_id if isinstance(error, CaseScenarioExecutionError) else None
        )
        failed_scenario_name = (
            error.scenario_name
            if isinstance(error, CaseScenarioExecutionError)
            else None
        )
        write_json(
            {
                "status": "failed",
                "error_type": type(error).__name__,
                "error_message": str(error),
                "failed_case_id": failed_case_id,
                "failed_scenario_name": failed_scenario_name,
                "rows_written": rows_written,
                "total_expected_rows": total_expected_rows,
                "skipped_inference_error_count": skipped_inference_error_count,
                "last_completed_case_id": last_case_id,
                "last_completed_scenario_name": last_scenario_name,
                "elapsed_s": suite_elapsed_s,
                "resume_run_dir": str(run_dir) if resume_state is not None else None,
                "traceback": format_exc(),
            },
            error_path,
        )
        _write_generation_checkpoint(
            checkpoint_path=checkpoint_path,
            run_dir=run_dir,
            input_file=resume_state.input_file if resume_state is not None else args.input_file,
            selected_scenario_names=selected_scenario_names,
            case_count=len(experiment_cases),
            experiment_case_selection_seed=experiment_case_selection_seed,
            rows_written=rows_written,
            wall_elapsed_s=suite_elapsed_s,
            skipped_inference_error_count=skipped_inference_error_count,
            status="failed",
            last_case_id=failed_case_id or last_case_id,
            last_scenario_name=failed_scenario_name or last_scenario_name,
        )
        print(
            "[run_experiment] generation_failed "
            f"type={type(error).__name__} "
            f"case={failed_case_id} scenario={failed_scenario_name} "
            f"details={error_path}",
            flush=True,
        )
        raise
    results = existing_results + new_results
    suite_elapsed_s = elapsed_offset_s + (perf_counter() - suite_start)
    if error_path.exists():
        error_path.unlink()
    run_manifest = write_run_artifacts(
        results=results,
        run_dir=run_dir,
        output_path=output_path,
        input_file=resume_state.input_file if resume_state is not None else args.input_file,
        selected_scenarios=selected_scenario_names,
        case_count=len(experiment_cases),
        elapsed_s=suite_elapsed_s,
    )
    run_manifest["expected_row_count"] = total_expected_rows
    run_manifest["completed_row_count"] = rows_written
    run_manifest["skipped_inference_error_count"] = skipped_inference_error_count
    run_manifest["processed_pair_count"] = rows_written + skipped_inference_error_count
    if generation_failures_path.exists():
        run_manifest["generation_failures_file"] = str(generation_failures_path)
    write_json(run_manifest, run_dir / "run.json")
    _write_generation_checkpoint(
        checkpoint_path=checkpoint_path,
        run_dir=run_dir,
        input_file=resume_state.input_file if resume_state is not None else args.input_file,
        selected_scenario_names=selected_scenario_names,
        case_count=len(experiment_cases),
        experiment_case_selection_seed=experiment_case_selection_seed,
        rows_written=rows_written,
        wall_elapsed_s=suite_elapsed_s,
        skipped_inference_error_count=skipped_inference_error_count,
        status="generation_completed",
        last_case_id=last_case_id,
        last_scenario_name=last_scenario_name,
    )
    write_scenario_catalog(run_dir=run_dir, selected_scenarios=selected_scenario_names)
    summary_config = None
    summary_model_info = None
    structuring_config = load_structuring_config()
    if shared_resources.global_summary_artifacts:
        summary_config = {
            "provider": runtime_config.summary_execution_provider,
            "model": runtime_config.summary_model,
            "temperature": 0.0,
            "top_p": None,
            "top_k": None,
            "num_ctx": experiment_config.experiment_context_window_limit,
            "num_predict": structuring_config.structured_summary_output_tokens,
            "seed": None,
            "timeout_s": runtime_config.request_timeout_s,
            "keep_alive": runtime_config.summary_keep_alive,
            "disable_thinking": None,
            "reasoning_effort": (
                "none"
                if runtime_config.summary_execution_provider == "azure"
                else None
            ),
            "base_url": runtime_config.summary_base_url,
        }
        summary_model_info = safe_runtime_model_info(
            runtime_config=runtime_config,
            provider=runtime_config.summary_execution_provider,
            model=runtime_config.summary_model,
            reuse_client=client,
        )
    write_execution_config(
        run_dir=run_dir,
        input_file=resume_state.input_file if resume_state is not None else args.input_file,
        selected_scenarios=selected_scenario_names,
        experiment_settings={
            "experiment_context_window_limit": experiment_config.experiment_context_window_limit,
            "prompt_safety_margin_tokens": experiment_config.prompt_safety_margin_tokens,
            "moderate_noise_ratio": experiment_config.moderate_noise_ratio,
            "master_seed": experiment_config.experiment_random_seed,
            "experiment_case_selection_seed": experiment_case_selection_seed,
            **(rag_refinement_subset or {}),
        },
        generator_config={
            "provider": runtime_config.llm_provider,
            "model": runtime_config.generator_model,
            "temperature": runtime_config.temperature,
            "top_p": None,
            "top_k": None,
            "num_ctx": experiment_config.experiment_context_window_limit,
            "num_predict": runtime_config.num_predict,
            "seed": None,
            "timeout_s": runtime_config.request_timeout_s,
            "keep_alive": runtime_config.llm_keep_alive,
            "disable_thinking": runtime_config.disable_thinking,
            "base_url": runtime_config.llm_base_url,
        },
        summary_config=summary_config,
        generator_model_info=safe_model_info(client, runtime_config.generator_model),
        summary_model_info=summary_model_info,
    )

    print(f"Cases: {len(experiment_cases)}")
    print(f"Scenarios: {len(selected_scenario_names)}")
    print(f"Master seed: {experiment_config.experiment_random_seed}")
    print(f"Experiment case selection seed: {experiment_case_selection_seed}")
    print(f"Provider: {runtime_config.llm_provider}")
    print(f"Generator model: {runtime_config.generator_model}")
    print(f"Elapsed (s): {suite_elapsed_s:.2f}")
    print(f"Skipped inference errors: {skipped_inference_error_count}")
    print(f"Results written to: {output_path}")
    print(f"Run directory: {run_dir}")


if __name__ == "__main__":
    main()



