"""Prepare and freeze run-level resources without running generation."""

from __future__ import annotations

import argparse
from dataclasses import replace
from datetime import datetime
from pathlib import Path
from time import perf_counter

from grounded_context.artifacts.io import (
    load_frozen_experiment_cases,
    load_json,
    load_run_master_seed,
)
from grounded_context.artifacts.outputs import (
    summarize_experiment_directory,
    write_execution_config,
    write_resource_preparation_summary,
    write_run_case_inputs,
    write_scenario_catalog,
)
from grounded_context.config.experiment import (
    load_experiment_config,
    resolve_experiment_case_selection_seed,
)
from grounded_context.config.structured_context import load_structuring_config
from grounded_context.context.shared.semantic_models import get_runtime_snapshot
from grounded_context.execution.backend_profiles import (
    add_backend_profile_arguments,
    apply_backend_profile,
)
from grounded_context.execution.resources import (
    prepare_experiment_resources,
    select_experiment_cases,
)
from grounded_context.execution.run_inputs import (
    describe_rag_refinement_subset,
    load_filtered_experiment_cases,
    resolve_selected_scenario_names,
    safe_model_info,
    safe_runtime_model_info,
)
from grounded_context.inference.backend_selection import build_chat_client
from grounded_context.scenarios.catalog import get_scenario_names


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Prepare and freeze run-level resources without generation."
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
        "--output-dir",
        default=None,
        help="Destination directory for the frozen preparation artifacts.",
    )
    parser.add_argument(
        "--scenario",
        action="append",
        choices=get_scenario_names(),
        help="Experiment scenario to prepare. Repeat the flag to select more than one.",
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
    return parser


def _resolve_run_dir(output_dir: str | None) -> Path:
    if output_dir:
        return Path(output_dir)
    timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    return Path("experiment_results") / f"resource_preparation-{timestamp}"


def main() -> None:
    parser = _build_parser()
    args = parser.parse_args()
    runtime_config = apply_backend_profile(args)
    experiment_config = load_experiment_config()
    selected_scenario_names = resolve_selected_scenario_names(args.scenario)
    run_dir = _resolve_run_dir(args.output_dir)
    run_dir.mkdir(parents=True, exist_ok=True)

    execution_config_path = run_dir / "execution_config.json"
    if execution_config_path.exists():
        existing_execution_config = load_json(execution_config_path)
        existing_input_file = existing_execution_config.get("input_file")
        if existing_input_file != args.input_file:
            raise SystemExit(
                "Existing preparation directory was created from a different input file."
            )
        existing_scenarios = existing_execution_config.get("selected_scenarios") or list(
            get_scenario_names()
        )
        if list(existing_scenarios) != list(selected_scenario_names):
            raise SystemExit(
                "Existing preparation directory was created with a different scenario selection."
            )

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
        experiment_cases, frozen_selection_seed = frozen_case_bundle
        experiment_case_selection_seed = (
            None
            if frozen_selection_seed is None
            else int(frozen_selection_seed)
        )

    frozen_global_summary_artifacts = None
    summary_artifacts_path = run_dir / "global_summary_artifacts.json"
    if summary_artifacts_path.exists():
        frozen_global_summary_artifacts = dict(
            (load_json(summary_artifacts_path).get("artifacts") or {})
        )

    client = build_chat_client(runtime_config)
    prepare_start = perf_counter()
    shared_resources = prepare_experiment_resources(
        cases=experiment_cases,
        scenario_names=selected_scenario_names,
        client=client,
        runtime_config=runtime_config,
        experiment_config=experiment_config,
        experiment_case_selection_seed=experiment_case_selection_seed,
        frozen_global_summary_artifacts=frozen_global_summary_artifacts,
    )
    prepare_elapsed_s = perf_counter() - prepare_start

    write_run_case_inputs(
        run_dir=run_dir,
        experiment_cases=experiment_cases,
        experiment_case_selection_seed=experiment_case_selection_seed,
        case_scenario_validation_rows=shared_resources.case_scenario_validation_rows,
        global_summary_artifacts=shared_resources.global_summary_artifacts,
        resource_plan=shared_resources.resource_plan,
    )
    write_scenario_catalog(
        run_dir=run_dir,
        selected_scenarios=selected_scenario_names,
    )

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
            "experiment_context_window_limit": (
                experiment_config.experiment_context_window_limit
            ),
            "prompt_safety_margin_tokens": (
                experiment_config.prompt_safety_margin_tokens
            ),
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
        semantic_runtime=get_runtime_snapshot(),
    )
    write_resource_preparation_summary(
        run_dir=run_dir,
        input_file=args.input_file,
        selected_scenarios=selected_scenario_names,
        case_count=len(experiment_cases),
        elapsed_s=prepare_elapsed_s,
        structured_case_count=len(shared_resources.structured_case_blocks),
        retrieval_corpus_count=len(shared_resources.retrieval_corpora),
        global_summary_artifact_count=len(shared_resources.global_summary_artifacts),
    )
    experiment_summary_path = summarize_experiment_directory(run_dir)

    print(f"Cases: {len(experiment_cases)}")
    print(f"Scenarios: {len(selected_scenario_names)}")
    print(f"Master seed: {experiment_config.experiment_random_seed}")
    print(f"Experiment case selection seed: {experiment_case_selection_seed}")
    print(f"Provider: {runtime_config.llm_provider}")
    print(f"Generator model: {runtime_config.generator_model}")
    print(f"Resource preparation elapsed (s): {prepare_elapsed_s:.2f}")
    print(f"Run directory: {run_dir}")
    print(f"Experiment summary: {experiment_summary_path}")


if __name__ == "__main__":
    main()
