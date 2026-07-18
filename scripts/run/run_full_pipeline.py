"""Run one experiment suite through intrinsic metrics, judges, and human-audit preparation."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from dataclasses import asdict, replace
from pathlib import Path
from time import perf_counter

from grounded_context.execution.backend_profiles import (
    add_backend_profile_arguments,
    apply_backend_profile,
)
from grounded_context.config.judges import (
    JudgeConfig,
    resolve_default_judge_models,
    resolve_judge_model_override,
)
from grounded_context.evaluation.human_audit.sampling import prepare_human_audit_sample
from grounded_context.evaluation.human_audit.workbook import export_human_audit_workbook
from grounded_context.evaluation.judges.evaluator import evaluate_run_with_judges
from grounded_context.evaluation.judges.metrics import write_judge_outputs
from grounded_context.evaluation.response.intrinsic_metrics import (
    analyze_context_metric_rows,
    build_reference_index,
    summarize_context_metric_rows,
)
from grounded_context.execution.checkpoints import (
    build_checkpoint_payload,
    write_checkpoint,
)
from grounded_context.artifacts.outputs import (
    write_execution_config,
    write_run_case_inputs,
    write_run_artifacts,
    write_scenario_catalog,
)
from grounded_context.artifacts.outputs import summarize_experiment_directory
from grounded_context.artifacts.io import (
    append_result_jsonl,
    load_frozen_experiment_cases,
    load_json,
    load_run_master_seed,
    load_results_jsonl,
    resolve_run_paths,
    write_json,
    write_jsonl,
)
from grounded_context.execution.resources import (
    prepare_experiment_resources,
    select_experiment_cases,
)
from grounded_context.inference.backend_selection import build_chat_client
from grounded_context.execution.experiment import (
    run_experiment,
)
from grounded_context.config.experiment import (
    load_experiment_config,
    resolve_audit_sample_seed,
    resolve_experiment_case_selection_seed,
)
from grounded_context.config.structured_context import load_structuring_config
from grounded_context.context.shared.semantic_models import get_runtime_snapshot
from grounded_context.datasets.ragtruth import DEFAULT_RAGTRUTH_REFERENCE_FILE
from grounded_context.scenarios.catalog import get_scenario_names
from grounded_context.execution.run_inputs import (
    describe_rag_refinement_subset,
    load_filtered_experiment_cases,
    resolve_selected_scenario_names,
    safe_model_info,
    safe_runtime_model_info,
)


def _compute_response_intrinsic_metrics(
    *,
    run_rows: list[dict[str, object]],
    reference_file: str,
    split: str,
) -> tuple[list[dict[str, object]], dict[str, object]]:
    reference_index = build_reference_index(reference_file, split=split)
    context_metric_rows = analyze_context_metric_rows(
        run_rows,
        reference_index=reference_index,
    )
    response_intrinsic_metrics_summary = summarize_context_metric_rows(context_metric_rows)
    return context_metric_rows, response_intrinsic_metrics_summary


def _build_parser() -> argparse.ArgumentParser:
    experiment_config = load_experiment_config()
    parser = argparse.ArgumentParser(
        description=(
            "Run the full automatic pipeline: experiment suite, response intrinsic metrics, "
            "judge evaluation, and human-audit sample preparation."
        )
    )
    add_backend_profile_arguments(parser)
    parser.add_argument(
        "--input-file",
        required=True,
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
        "--reference-file",
        default=str(DEFAULT_RAGTRUTH_REFERENCE_FILE),
        help="Path to the raw RAGTruth response.jsonl file.",
    )
    parser.add_argument(
        "--split",
        default="test",
        choices=("train", "test"),
        help="Benchmark split to use when building reference sets.",
    )
    parser.add_argument(
        "--experiment-case-selection-seed",
        type=int,
        default=None,
        help="Explicit seed override for deterministic experiment-case ordering.",
    )
    parser.add_argument(
        "--judge-a-model",
        default=None,
        help="Model deployment/name for judge A.",
    )
    parser.add_argument(
        "--judge-b-model",
        default=None,
        help="Model deployment/name for judge B.",
    )
    parser.add_argument(
        "--judge-a-name",
        default="judge_a",
        help="Logical name used for judge A in the output files.",
    )
    parser.add_argument(
        "--judge-b-name",
        default="judge_b",
        help="Logical name used for judge B in the output files.",
    )
    parser.add_argument(
        "--audit-sample-rate",
        type=float,
        default=experiment_config.audit_sample_rate,
        help="Target proportion for the stratified human-audit sample.",
    )
    parser.add_argument(
        "--audit-seed",
        type=int,
        default=None,
        help="Explicit seed override for deterministic human-audit sampling.",
    )
    return parser


def _load_frozen_global_summary_artifacts(
    run_dir: Path,
) -> dict[str, dict[str, object]] | None:
    summary_path = run_dir / "global_summary_artifacts.json"
    if not summary_path.exists():
        return None

    payload = load_json(summary_path)
    return dict(payload.get("artifacts") or {})


def _load_resume_state(
    *,
    checkpoint_path: Path,
    output_path: Path,
    input_file: str,
    selected_scenarios: list[str] | None,
    case_count: int,
    experiment_case_selection_seed: int | None,
) -> tuple[list, set[tuple[str, str]], str, float]:
    existing_results = load_results_jsonl(output_path)
    existing_pairs = {(result.case_id, result.scenario_name) for result in existing_results}
    started_at: str | None = None
    base_wall_elapsed_s = 0.0

    if checkpoint_path.exists():
        checkpoint_payload = load_json(checkpoint_path)
        checkpoint_scenarios = checkpoint_payload.get("selected_scenarios") or list(
            get_scenario_names()
        )
        current_scenarios = selected_scenarios or list(get_scenario_names())
        if checkpoint_payload.get("input_file") != input_file:
            raise SystemExit("Existing checkpoint was created from a different input file.")
        if list(checkpoint_scenarios) != list(current_scenarios):
            raise SystemExit("Existing checkpoint was created with a different scenario selection.")
        if int(checkpoint_payload.get("case_count") or 0) != case_count:
            raise SystemExit("Existing checkpoint was created with a different case limit.")
        checkpoint_selection_seed = checkpoint_payload.get(
            "experiment_case_selection_seed"
        )
        if (
            checkpoint_selection_seed is not None
            and experiment_case_selection_seed is not None
            and int(checkpoint_selection_seed) != int(experiment_case_selection_seed)
        ):
            raise SystemExit(
                "Existing checkpoint was created with a different experiment case selection seed."
            )
        started_at = checkpoint_payload.get("started_at")
        base_wall_elapsed_s = float(checkpoint_payload.get("wall_elapsed_s") or 0.0)

    if started_at is None:
        started_at = datetime.now().isoformat(timespec="seconds")

    return existing_results, existing_pairs, started_at, base_wall_elapsed_s


def _write_pipeline_checkpoint(
    *,
    checkpoint_path: Path,
    run_dir: Path,
    input_file: str,
    selected_scenarios: list[str] | None,
    case_count: int,
    experiment_case_selection_seed: int | None,
    rows_written: int,
    wall_elapsed_s: float,
    status: str,
    started_at: str,
    last_case_id: str | None,
    last_scenario_name: str | None,
) -> None:
    write_checkpoint(
        build_checkpoint_payload(
            run_dir=run_dir,
            input_file=input_file,
            selected_scenarios=selected_scenarios,
            case_count=case_count,
            experiment_case_selection_seed=experiment_case_selection_seed,
            rows_written=rows_written,
            wall_elapsed_s=wall_elapsed_s,
            status=status,
            last_case_id=last_case_id,
            last_scenario_name=last_scenario_name,
            started_at=started_at,
        ),
        checkpoint_path,
    )


def main() -> None:
    parser = _build_parser()
    args = parser.parse_args()
    runtime_config = apply_backend_profile(args)
    experiment_config = load_experiment_config()
    selected_scenario_names = resolve_selected_scenario_names(args.scenario)
    default_judge_a_model, default_judge_b_model = resolve_default_judge_models(
        runtime_config.llm_provider
    )
    judge_a_model = resolve_judge_model_override(
        args.judge_a_model,
        "JUDGE_A_MODEL",
        default_judge_a_model,
    )
    judge_b_model = resolve_judge_model_override(
        args.judge_b_model,
        "JUDGE_B_MODEL",
        default_judge_b_model,
    )

    run_dir, output_path = resolve_run_paths(
        output_file=args.output_file,
        output_dir=args.output_dir,
    )
    run_dir.mkdir(parents=True, exist_ok=True)
    master_seed = load_run_master_seed(run_dir)
    if master_seed is None:
        master_seed = experiment_config.experiment_random_seed
    experiment_config = replace(experiment_config, experiment_random_seed=master_seed)
    rag_refinement_subset = describe_rag_refinement_subset(
        args.rag_refinement_cases_file
    )
    frozen_case_bundle = load_frozen_experiment_cases(run_dir)
    if frozen_case_bundle is None:
        base_cases = load_filtered_experiment_cases(
            input_file=args.input_file,
            rag_refinement_cases_file=args.rag_refinement_cases_file,
        )
        frozen_experiment_case_selection_seed = None
    else:
        base_cases, frozen_experiment_case_selection_seed = frozen_case_bundle
    audit_sample_seed = resolve_audit_sample_seed(
        experiment_config,
        master_seed=master_seed,
        override_seed=args.audit_seed,
    )
    if frozen_experiment_case_selection_seed is None:
        experiment_case_selection_seed = resolve_experiment_case_selection_seed(
            experiment_config,
            master_seed=master_seed,
            override_seed=args.experiment_case_selection_seed,
        )
        experiment_cases, experiment_case_selection_seed = select_experiment_cases(
            base_cases,
            limit=args.limit,
            selection_seed=experiment_case_selection_seed,
        )
    else:
        experiment_cases = base_cases
        experiment_case_selection_seed = int(frozen_experiment_case_selection_seed)
    frozen_global_summary_artifacts = _load_frozen_global_summary_artifacts(run_dir)
    client = build_chat_client(runtime_config)
    shared_resources = prepare_experiment_resources(
        cases=experiment_cases,
        scenario_names=selected_scenario_names,
        client=client,
        runtime_config=runtime_config,
        experiment_config=experiment_config,
        experiment_case_selection_seed=experiment_case_selection_seed,
        frozen_global_summary_artifacts=frozen_global_summary_artifacts,
    )
    resource_plan = dict(shared_resources.resource_plan)
    resource_plan["seeds"] = {
        **dict(resource_plan.get("seeds") or {}),
        "audit_sample_seed": audit_sample_seed,
    }
    write_run_case_inputs(
        run_dir=run_dir,
        experiment_cases=experiment_cases,
        experiment_case_selection_seed=experiment_case_selection_seed,
        case_scenario_validation_rows=shared_resources.case_scenario_validation_rows,
        global_summary_artifacts=shared_resources.global_summary_artifacts,
        resource_plan=resource_plan,
    )
    checkpoint_path = run_dir / "checkpoint.json"
    existing_results, existing_pairs, started_at, base_wall_elapsed_s = _load_resume_state(
        checkpoint_path=checkpoint_path,
        output_path=output_path,
        input_file=args.input_file,
        selected_scenarios=selected_scenario_names,
        case_count=len(experiment_cases),
        experiment_case_selection_seed=experiment_case_selection_seed,
    )

    pipeline_start = perf_counter()
    rows_written = len(existing_results)
    recovered_count = len(existing_results)
    selected_scenario_count = len(selected_scenario_names)
    total_expected_rows = len(experiment_cases) * selected_scenario_count

    def _persist_result(result) -> None:
        nonlocal rows_written
        append_result_jsonl(result, output_path)
        rows_written += 1
        new_rows_written = rows_written - recovered_count
        if (
            new_rows_written == 1
            or new_rows_written % 25 == 0
            or new_rows_written % selected_scenario_count == 0
        ):
            completed_cases = min(
                new_rows_written // selected_scenario_count,
                len(experiment_cases),
            )
            print(
                f"[generation] rows {rows_written}/{total_expected_rows} | "
                f"new {new_rows_written} | approx cases {completed_cases}/{len(experiment_cases)} | "
                f"wall {base_wall_elapsed_s + (perf_counter() - pipeline_start):.1f}s",
                flush=True,
            )
        _write_pipeline_checkpoint(
            checkpoint_path=checkpoint_path,
            run_dir=run_dir,
            input_file=args.input_file,
            selected_scenarios=selected_scenario_names,
            case_count=len(experiment_cases),
            experiment_case_selection_seed=experiment_case_selection_seed,
            rows_written=rows_written,
            wall_elapsed_s=base_wall_elapsed_s + (perf_counter() - pipeline_start),
            status="running",
            started_at=started_at,
            last_case_id=result.case_id,
            last_scenario_name=result.scenario_name,
        )

    _write_pipeline_checkpoint(
        checkpoint_path=checkpoint_path,
        run_dir=run_dir,
        input_file=args.input_file,
        selected_scenarios=selected_scenario_names,
        case_count=len(experiment_cases),
        experiment_case_selection_seed=experiment_case_selection_seed,
        rows_written=rows_written,
        wall_elapsed_s=base_wall_elapsed_s,
        status="running",
        started_at=started_at,
        last_case_id=None,
        last_scenario_name=None,
    )
    print(
        "[generation] preparing shared retrieval resources before the first row",
        flush=True,
    )
    results = run_experiment(
        experiment_cases,
        scenario_names=selected_scenario_names,
        shared_resources=shared_resources,
        client=client,
        skip_pairs=existing_pairs,
        on_result=_persist_result,
    )
    suite_elapsed_s = base_wall_elapsed_s + (perf_counter() - pipeline_start)
    all_results = existing_results + results
    write_run_artifacts(
        results=all_results,
        run_dir=run_dir,
        output_path=output_path,
        input_file=args.input_file,
        selected_scenarios=selected_scenario_names,
        case_count=len(experiment_cases),
        elapsed_s=suite_elapsed_s,
    )
    final_last_result = all_results[-1] if all_results else None
    _write_pipeline_checkpoint(
        checkpoint_path=checkpoint_path,
        run_dir=run_dir,
        input_file=args.input_file,
        selected_scenarios=selected_scenario_names,
        case_count=len(experiment_cases),
        experiment_case_selection_seed=experiment_case_selection_seed,
        rows_written=len(all_results),
        wall_elapsed_s=suite_elapsed_s,
        status="generation_completed",
        started_at=started_at,
        last_case_id=final_last_result.case_id if final_last_result else None,
        last_scenario_name=final_last_result.scenario_name if final_last_result else None,
    )

    run_rows = [asdict(result) for result in all_results]

    with ThreadPoolExecutor(max_workers=1) as executor:
        print("[response_intrinsic_metrics] scheduling intrinsic metrics in background", flush=True)
        response_intrinsic_metrics_future = executor.submit(
            _compute_response_intrinsic_metrics,
            run_rows=run_rows,
            reference_file=args.reference_file,
            split=args.split,
        )

        judge_a_config = JudgeConfig(judge_name=args.judge_a_name, model=judge_a_model)
        judge_b_config = JudgeConfig(judge_name=args.judge_b_name, model=judge_b_model)
        judge_stage_start = perf_counter()

        def _judge_progress(judge_name: str, completed: int, total: int) -> None:
            if completed == 1 or completed % 25 == 0 or completed == total:
                print(
                    f"[{judge_name}] {completed}/{total} | "
                    f"stage wall {perf_counter() - judge_stage_start:.1f}s",
                    flush=True,
                )

        judge_a_rows, judge_b_rows, merged_rows, judge_summary = evaluate_run_with_judges(
            run_rows,
            judge_configs=(
                judge_a_config,
                judge_b_config,
            ),
            progress_callback=_judge_progress,
        )

        context_metric_rows, response_intrinsic_metrics_summary = (
            response_intrinsic_metrics_future.result()
        )
        print("[response_intrinsic_metrics] completed", flush=True)

    write_jsonl(context_metric_rows, run_dir / "response_intrinsic_metrics.jsonl")
    write_json(
        response_intrinsic_metrics_summary,
        run_dir / "response_intrinsic_metrics_summary.json",
    )
    evaluation_dir = run_dir / "evaluation"
    judges_dir = evaluation_dir / "judges"
    human_audit_dir = evaluation_dir / "human_audit"
    write_judge_outputs(
        judge_a_rows=judge_a_rows,
        judge_b_rows=judge_b_rows,
        merged_rows=merged_rows,
        summary=judge_summary,
        output_dir=judges_dir,
    )

    audit_rows = prepare_human_audit_sample(
        merged_rows,
        sample_rate=args.audit_sample_rate,
        seed=audit_sample_seed,
    )
    audit_path = human_audit_dir / "human_audit_sample.jsonl"
    write_jsonl(audit_rows, audit_path)
    write_json(
        {
            "master_seed": master_seed,
            "audit_sample_seed": audit_sample_seed,
            "audit_sample_rate": args.audit_sample_rate,
            "merged_row_count": len(merged_rows),
            "sample_row_count": len(audit_rows),
        },
        human_audit_dir / "human_audit_sampling.json",
    )
    audit_workbook_path = human_audit_dir / "human_audit_workbook.xlsx"
    try:
        export_human_audit_workbook(
            audit_rows,
            source_jsonl=audit_path.resolve(),
            output_path=audit_workbook_path,
        )
    except ModuleNotFoundError as exc:
        print(f"[human-audit] workbook export skipped: {exc}")
        audit_workbook_path = None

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
        input_file=args.input_file,
        selected_scenarios=selected_scenario_names,
        experiment_settings={
            "experiment_context_window_limit": experiment_config.experiment_context_window_limit,
            "prompt_safety_margin_tokens": experiment_config.prompt_safety_margin_tokens,
            "moderate_noise_ratio": experiment_config.moderate_noise_ratio,
            "master_seed": master_seed,
            "experiment_case_selection_seed": experiment_case_selection_seed,
            **(rag_refinement_subset or {}),
            "audit_sample_rate": args.audit_sample_rate,
            "audit_sample_seed": audit_sample_seed,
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
        judge_configs=[
            {
                "provider": runtime_config.llm_provider,
                "model": judge_a_model,
                "temperature": 0.0,
                "top_p": None,
                "top_k": None,
                "num_ctx": None,
                "num_predict": judge_a_config.num_predict,
                "seed": None,
                "timeout_s": judge_a_config.timeout_s,
                "keep_alive": runtime_config.llm_keep_alive,
                "disable_thinking": None,
                "base_url": runtime_config.llm_base_url,
                "model_info": safe_model_info(client, judge_a_model),
            },
            {
                "provider": runtime_config.llm_provider,
                "model": judge_b_model,
                "temperature": 0.0,
                "top_p": None,
                "top_k": None,
                "num_ctx": None,
                "num_predict": judge_b_config.num_predict,
                "seed": None,
                "timeout_s": judge_b_config.timeout_s,
                "keep_alive": runtime_config.llm_keep_alive,
                "disable_thinking": None,
                "base_url": runtime_config.llm_base_url,
                "model_info": safe_model_info(client, judge_b_model),
            },
        ],
        semantic_runtime=get_runtime_snapshot(),
    )

    experiment_summary_path = summarize_experiment_directory(run_dir)
    pipeline_elapsed_s = base_wall_elapsed_s + (perf_counter() - pipeline_start)
    _write_pipeline_checkpoint(
        checkpoint_path=checkpoint_path,
        run_dir=run_dir,
        input_file=args.input_file,
        selected_scenarios=selected_scenario_names,
        case_count=len(experiment_cases),
        experiment_case_selection_seed=experiment_case_selection_seed,
        rows_written=len(all_results),
        wall_elapsed_s=pipeline_elapsed_s,
        status="pipeline_completed",
        started_at=started_at,
        last_case_id=final_last_result.case_id if final_last_result else None,
        last_scenario_name=final_last_result.scenario_name if final_last_result else None,
    )

    print(f"Cases: {len(experiment_cases)}")
    print(f"Scenarios: {len(selected_scenario_names)}")
    print(f"Generation elapsed (s): {suite_elapsed_s:.2f}")
    print(f"Pipeline elapsed (s): {pipeline_elapsed_s:.2f}")
    print(f"Recovered rows: {len(existing_results)}")
    print(f"New rows: {len(results)}")
    print(f"Master seed: {master_seed}")
    print(f"Experiment case selection seed: {experiment_case_selection_seed}")
    print(f"Audit sample seed: {audit_sample_seed}")
    print(f"Provider: {runtime_config.llm_provider}")
    print(f"Generator model: {runtime_config.generator_model}")
    print(f"Judge A model: {judge_a_model}")
    print(f"Judge B model: {judge_b_model}")
    print(f"Run directory: {run_dir}")
    print(f"Checkpoint: {checkpoint_path}")
    print(f"Judges dir: {judges_dir}")
    print(f"Human audit sample: {audit_path}")
    if audit_workbook_path is not None:
        print(f"Human audit workbook: {audit_workbook_path}")
    print(f"Experiment summary: {experiment_summary_path}")


if __name__ == "__main__":
    main()


