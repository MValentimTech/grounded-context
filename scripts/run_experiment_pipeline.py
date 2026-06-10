"""Run one experiment suite through context metrics, judges, and human audit preparation."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from datetime import datetime
from dataclasses import asdict
from pathlib import Path
from time import perf_counter

from grounded_context.runtime.cli_profiles import (
    add_backend_profile_arguments,
    apply_backend_profile,
    resolve_default_judge_models,
    resolve_named_override,
)
from grounded_context.evaluation.context_metrics import (
    analyze_context_metric_rows,
    build_reference_index,
    summarize_context_metric_rows,
    write_jsonl,
    write_summary,
)
from grounded_context.pipeline.artifacts import (
    build_checkpoint_payload,
    resolve_run_paths,
    write_checkpoint,
    write_canonical_examples,
    write_execution_config,
    write_run_artifacts,
    write_scenario_catalog,
)
from grounded_context.pipeline.summary import summarize_experiment_directory
from grounded_context.evaluation.judge_eval import (
    DEFAULT_AUDIT_SAMPLE_RATE,
    DEFAULT_AUDIT_SAMPLE_SEED,
    JUDGE_OUTPUT_SCHEMA,
    JudgeConfig,
    evaluate_run_with_judges,
    prepare_human_audit_sample,
    write_human_audit_sample,
    write_judge_outputs,
)
from grounded_context.inference.factory import build_chat_client
from grounded_context.inference.common import InferenceError
from grounded_context.prompts.variants import list_prompt_variants
from grounded_context.pipeline.io import (
    append_result_jsonl,
    load_prompt_cases,
    load_results_jsonl,
)
from grounded_context.pipeline.runner import (
    run_prompt_suite,
)
from grounded_context.runtime.semantic_runtime import get_runtime_snapshot


DEFAULT_REFERENCE_PATH = Path("data") / "raw" / "ragtruth" / "response.jsonl"


def _safe_model_info(
    config,
    model: str,
) -> dict[str, object] | None:
    client = build_chat_client(config)
    try:
        model_info = client.show_model(model)
        return {
            "context_window": model_info.context_window,
            "raw": model_info.raw,
        }
    except InferenceError:
        return None


def _write_json(path: Path, payload: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=True) + "\n",
        encoding="utf-8",
    )


def _write_judge_examples(
    *,
    run_dir: Path,
    judge_rows: list[dict[str, object]],
) -> None:
    if not judge_rows:
        return
    examples_dir = run_dir / "examples"
    examples_dir.mkdir(parents=True, exist_ok=True)
    first_row = judge_rows[0]
    _write_json(
        examples_dir / "judge_prompt_example.json",
        {
            "case_id": first_row.get("case_id"),
            "prompt_name": first_row.get("prompt_name"),
            "judge_name": first_row.get("judge_name"),
            "judge_model": first_row.get("judge_model"),
            "guideline_version": first_row.get("guideline_version"),
            "instruction_profile": first_row.get("instruction_profile", {}),
            "judge_prompt_messages": first_row.get("judge_prompt_messages", []),
        },
    )
    _write_json(
        examples_dir / "judge_output_schema.json",
        JUDGE_OUTPUT_SCHEMA,
    )


def _compute_context_metrics(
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
    context_metrics_summary = summarize_context_metric_rows(context_metric_rows)
    return context_metric_rows, context_metrics_summary


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Run the full automatic pipeline: experiment suite, context metrics, "
            "judge-eval, and human audit sample preparation."
        )
    )
    add_backend_profile_arguments(parser)
    parser.add_argument(
        "--input-file",
        default="data/ready/examples/smoke_prompt_cases.jsonl",
        help="JSONL file with prompt cases.",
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
        "--variant",
        action="append",
        choices=list_prompt_variants(),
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
        default=str(DEFAULT_REFERENCE_PATH),
        help="Path to the raw RAGTruth response.jsonl file.",
    )
    parser.add_argument(
        "--split",
        default="test",
        choices=("train", "test"),
        help="Benchmark split to use when building reference sets.",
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
        default=DEFAULT_AUDIT_SAMPLE_RATE,
        help="Random sample rate per scenario applied only to judge agreements.",
    )
    parser.add_argument(
        "--audit-seed",
        type=int,
        default=DEFAULT_AUDIT_SAMPLE_SEED,
        help="Seed used for deterministic human audit sampling.",
    )
    parser.add_argument(
        "--exclude-disagreements",
        action="store_true",
        help="Do not force all judge disagreements into the human audit sample.",
    )
    return parser


def _load_cases(input_file: str, limit: int | None) -> list:
    cases = load_prompt_cases(input_file)
    if limit is not None:
        cases = cases[:limit]
    if not cases:
        raise SystemExit("No prompt cases were loaded.")
    return cases


def _load_resume_state(
    *,
    checkpoint_path: Path,
    output_path: Path,
    input_file: str,
    selected_variants: list[str] | None,
    case_count: int,
) -> tuple[list, set[tuple[str, str]], str, float]:
    existing_results = load_results_jsonl(output_path)
    existing_pairs = {(result.case_id, result.prompt_name) for result in existing_results}
    started_at: str | None = None
    base_wall_elapsed_s = 0.0

    if checkpoint_path.exists():
        checkpoint_payload = json.loads(checkpoint_path.read_text(encoding="utf-8"))
        checkpoint_variants = checkpoint_payload.get("selected_variants") or list_prompt_variants()
        current_variants = selected_variants or list(list_prompt_variants())
        if checkpoint_payload.get("input_file") != input_file:
            raise SystemExit("Existing checkpoint was created from a different input file.")
        if list(checkpoint_variants) != list(current_variants):
            raise SystemExit("Existing checkpoint was created with a different variant selection.")
        if int(checkpoint_payload.get("case_count") or 0) != case_count:
            raise SystemExit("Existing checkpoint was created with a different case limit.")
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
    selected_variants: list[str] | None,
    case_count: int,
    rows_written: int,
    wall_elapsed_s: float,
    status: str,
    started_at: str,
    last_case_id: str | None,
    last_prompt_name: str | None,
) -> None:
    write_checkpoint(
        build_checkpoint_payload(
            run_dir=run_dir,
            input_file=input_file,
            selected_variants=selected_variants,
            case_count=case_count,
            rows_written=rows_written,
            wall_elapsed_s=wall_elapsed_s,
            status=status,
            last_case_id=last_case_id,
            last_prompt_name=last_prompt_name,
            started_at=started_at,
        ),
        checkpoint_path,
    )


def main() -> None:
    parser = _build_parser()
    args = parser.parse_args()
    runtime_config = apply_backend_profile(args)
    default_judge_a_model, default_judge_b_model = resolve_default_judge_models(
        runtime_config.llm_provider
    )
    judge_a_model = resolve_named_override(
        args.judge_a_model,
        "JUDGE_A_MODEL",
        default_judge_a_model,
    )
    judge_b_model = resolve_named_override(
        args.judge_b_model,
        "JUDGE_B_MODEL",
        default_judge_b_model,
    )

    cases = _load_cases(args.input_file, args.limit)

    run_dir, output_path = resolve_run_paths(
        output_file=args.output_file,
        output_dir=args.output_dir,
    )
    run_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = run_dir / "checkpoint.json"
    existing_results, existing_pairs, started_at, base_wall_elapsed_s = _load_resume_state(
        checkpoint_path=checkpoint_path,
        output_path=output_path,
        input_file=args.input_file,
        selected_variants=args.variant,
        case_count=len(cases),
    )

    pipeline_start = perf_counter()
    rows_written = len(existing_results)
    recovered_count = len(existing_results)
    selected_variant_count = len(args.variant) if args.variant else len(list_prompt_variants())
    total_expected_rows = len(cases) * selected_variant_count

    def _persist_result(result) -> None:
        nonlocal rows_written
        append_result_jsonl(result, output_path)
        rows_written += 1
        new_rows_written = rows_written - recovered_count
        if (
            new_rows_written == 1
            or new_rows_written % 25 == 0
            or new_rows_written % selected_variant_count == 0
        ):
            completed_cases = min(new_rows_written // selected_variant_count, len(cases))
            print(
                f"[generation] rows {rows_written}/{total_expected_rows} | "
                f"new {new_rows_written} | approx cases {completed_cases}/{len(cases)} | "
                f"wall {base_wall_elapsed_s + (perf_counter() - pipeline_start):.1f}s",
                flush=True,
            )
        _write_pipeline_checkpoint(
            checkpoint_path=checkpoint_path,
            run_dir=run_dir,
            input_file=args.input_file,
            selected_variants=args.variant,
            case_count=len(cases),
            rows_written=rows_written,
            wall_elapsed_s=base_wall_elapsed_s + (perf_counter() - pipeline_start),
            status="running",
            started_at=started_at,
            last_case_id=result.case_id,
            last_prompt_name=result.prompt_name,
        )

    _write_pipeline_checkpoint(
        checkpoint_path=checkpoint_path,
        run_dir=run_dir,
        input_file=args.input_file,
        selected_variants=args.variant,
        case_count=len(cases),
        rows_written=rows_written,
        wall_elapsed_s=base_wall_elapsed_s,
        status="running",
        started_at=started_at,
        last_case_id=None,
        last_prompt_name=None,
    )
    print(
        "[generation] preparing shared retrieval resources before the first row",
        flush=True,
    )
    results = run_prompt_suite(
        cases,
        prompt_names=args.variant,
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
        selected_variants=args.variant,
        case_count=len(cases),
        elapsed_s=suite_elapsed_s,
    )
    final_last_result = all_results[-1] if all_results else None
    _write_pipeline_checkpoint(
        checkpoint_path=checkpoint_path,
        run_dir=run_dir,
        input_file=args.input_file,
        selected_variants=args.variant,
        case_count=len(cases),
        rows_written=len(all_results),
        wall_elapsed_s=suite_elapsed_s,
        status="generation_completed",
        started_at=started_at,
        last_case_id=final_last_result.case_id if final_last_result else None,
        last_prompt_name=final_last_result.prompt_name if final_last_result else None,
    )

    run_rows = [asdict(result) for result in all_results]

    with ThreadPoolExecutor(max_workers=1) as executor:
        print("[context_metrics] scheduling intrinsic metrics in background", flush=True)
        context_metrics_future = executor.submit(
            _compute_context_metrics,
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

        context_metric_rows, context_metrics_summary = context_metrics_future.result()
        print("[context_metrics] completed", flush=True)

    write_jsonl(context_metric_rows, run_dir / "context_metrics.jsonl")
    write_summary(
        context_metrics_summary,
        run_dir / "context_metrics_summary.json",
    )
    judge_dir = run_dir / "judge_eval"
    write_judge_outputs(
        judge_a_rows=judge_a_rows,
        judge_b_rows=judge_b_rows,
        merged_rows=merged_rows,
        summary=judge_summary,
        output_dir=judge_dir,
    )
    _write_judge_examples(run_dir=run_dir, judge_rows=judge_a_rows)

    audit_rows = prepare_human_audit_sample(
        merged_rows,
        sample_rate=args.audit_sample_rate,
        seed=args.audit_seed,
        include_all_disagreements=not args.exclude_disagreements,
    )
    audit_path = judge_dir / "human_audit_review_sheet.jsonl"
    write_human_audit_sample(audit_rows, audit_path)

    write_scenario_catalog(run_dir=run_dir, selected_variants=args.variant)
    write_execution_config(
        run_dir=run_dir,
        input_file=args.input_file,
        selected_variants=args.variant,
        generator_config={
            "provider": runtime_config.llm_provider,
            "model": runtime_config.generator_model,
            "temperature": runtime_config.temperature,
            "top_p": None,
            "top_k": None,
            "num_ctx": runtime_config.model_context_window,
            "num_predict": runtime_config.num_predict,
            "seed": None,
            "timeout_s": runtime_config.request_timeout_s,
            "api_version": runtime_config.azure_openai_api_version if runtime_config.llm_provider == "azure" else None,
            "keep_alive": runtime_config.llm_keep_alive,
            "disable_thinking": runtime_config.disable_thinking,
            "base_url": runtime_config.llm_base_url,
        },
        generator_model_info=_safe_model_info(runtime_config, runtime_config.generator_model),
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
                "api_version": runtime_config.azure_openai_api_version if runtime_config.llm_provider == "azure" else None,
                "keep_alive": runtime_config.llm_keep_alive,
                "disable_thinking": None,
                "base_url": runtime_config.llm_base_url,
                "model_info": _safe_model_info(runtime_config, judge_a_model),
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
                "api_version": runtime_config.azure_openai_api_version if runtime_config.llm_provider == "azure" else None,
                "keep_alive": runtime_config.llm_keep_alive,
                "disable_thinking": None,
                "base_url": runtime_config.llm_base_url,
                "model_info": _safe_model_info(runtime_config, judge_b_model),
            },
        ],
        semantic_runtime=get_runtime_snapshot(),
    )
    write_canonical_examples(run_dir=run_dir, results=all_results)

    experiment_summary_path = summarize_experiment_directory(run_dir)
    pipeline_elapsed_s = base_wall_elapsed_s + (perf_counter() - pipeline_start)
    _write_pipeline_checkpoint(
        checkpoint_path=checkpoint_path,
        run_dir=run_dir,
        input_file=args.input_file,
        selected_variants=args.variant,
        case_count=len(cases),
        rows_written=len(all_results),
        wall_elapsed_s=pipeline_elapsed_s,
        status="pipeline_completed",
        started_at=started_at,
        last_case_id=final_last_result.case_id if final_last_result else None,
        last_prompt_name=final_last_result.prompt_name if final_last_result else None,
    )

    print(f"Cases: {len(cases)}")
    print(
        f"Variants: {len(args.variant) if args.variant else len(list_prompt_variants())}"
    )
    print(f"Generation elapsed (s): {suite_elapsed_s:.2f}")
    print(f"Pipeline elapsed (s): {pipeline_elapsed_s:.2f}")
    print(f"Recovered rows: {len(existing_results)}")
    print(f"New rows: {len(results)}")
    print(f"Provider: {runtime_config.llm_provider}")
    print(f"Generator model: {runtime_config.generator_model}")
    print(f"Judge A model: {judge_a_model}")
    print(f"Judge B model: {judge_b_model}")
    print(f"Run directory: {run_dir}")
    print(f"Checkpoint: {checkpoint_path}")
    print(f"Judge dir: {judge_dir}")
    print(f"Human audit review sheet: {audit_path}")
    print(f"Experiment summary: {experiment_summary_path}")


if __name__ == "__main__":
    main()

