"""Run the main experiment suite and store one timestamped run directory."""

from __future__ import annotations

import argparse
from time import perf_counter

from grounded_context.runtime.cli_profiles import add_backend_profile_arguments, apply_backend_profile
from grounded_context.pipeline.artifacts import (
    resolve_run_paths,
    write_canonical_examples,
    write_execution_config,
    write_run_artifacts,
    write_scenario_catalog,
)
from grounded_context.inference.common import InferenceError
from grounded_context.inference.factory import build_chat_client
from grounded_context.prompts.variants import list_prompt_variants
from grounded_context.pipeline.io import load_prompt_cases
from grounded_context.pipeline.runner import run_prompt_suite


def _safe_model_info(runtime_config) -> dict[str, object] | None:
    client = build_chat_client(runtime_config)
    try:
        model_info = client.show_model(runtime_config.generator_model)
        return {
            "context_window": model_info.context_window,
            "raw": model_info.raw,
        }
    except InferenceError:
        return None


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run the experiment suite through the configured inference backend."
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
    args = parser.parse_args()
    runtime_config = apply_backend_profile(args)

    cases = load_prompt_cases(args.input_file)
    if args.limit is not None:
        cases = cases[: args.limit]
    if not cases:
        raise SystemExit("No prompt cases were loaded.")

    run_dir, output_path = resolve_run_paths(
        output_file=args.output_file,
        output_dir=args.output_dir,
    )
    suite_start = perf_counter()
    results = run_prompt_suite(cases, prompt_names=args.variant)
    suite_elapsed_s = perf_counter() - suite_start
    write_run_artifacts(
        results=results,
        run_dir=run_dir,
        output_path=output_path,
        input_file=args.input_file,
        selected_variants=args.variant,
        case_count=len(cases),
        elapsed_s=suite_elapsed_s,
    )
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
        generator_model_info=_safe_model_info(runtime_config),
    )
    write_canonical_examples(run_dir=run_dir, results=results)

    print(f"Cases: {len(cases)}")
    print(
        f"Variants: {len(args.variant) if args.variant else len(list_prompt_variants())}"
    )
    print(f"Provider: {runtime_config.llm_provider}")
    print(f"Generator model: {runtime_config.generator_model}")
    print(f"Elapsed (s): {suite_elapsed_s:.2f}")
    print(f"Results written to: {output_path}")
    print(f"Run directory: {run_dir}")


if __name__ == "__main__":
    main()


