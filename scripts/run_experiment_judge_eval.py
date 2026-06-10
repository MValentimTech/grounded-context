"""Run two automatic judges over one experiment responses file."""

from __future__ import annotations

import argparse
from pathlib import Path

from grounded_context.runtime.cli_profiles import (
    add_backend_profile_arguments,
    apply_backend_profile,
    resolve_default_judge_models,
    resolve_named_override,
)
from grounded_context.evaluation.context_metrics import load_jsonl
from grounded_context.pipeline.summary import summarize_experiment_directory
from grounded_context.evaluation.judge_eval import (
    JudgeConfig,
    evaluate_run_with_judges,
    write_judge_outputs,
)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate one experiment responses.jsonl file with two configured LLM judges."
    )
    add_backend_profile_arguments(parser)
    parser.add_argument(
        "--input-file",
        required=True,
        help="Path to a responses.jsonl file produced by the experiment suite.",
    )
    parser.add_argument(
        "--output-dir",
        default=None,
        help="Directory used to store judge outputs. Defaults to a sibling judge_eval directory.",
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

    input_path = Path(args.input_file)
    output_dir = Path(args.output_dir) if args.output_dir else input_path.with_name("judge_eval")

    run_rows = load_jsonl(input_path)
    judge_a_config = JudgeConfig(
        judge_name=args.judge_a_name,
        model=judge_a_model,
    )
    judge_b_config = JudgeConfig(
        judge_name=args.judge_b_name,
        model=judge_b_model,
    )

    judge_a_rows, judge_b_rows, merged_rows, summary = evaluate_run_with_judges(
        run_rows,
        judge_configs=(judge_a_config, judge_b_config),
    )
    write_judge_outputs(
        judge_a_rows=judge_a_rows,
        judge_b_rows=judge_b_rows,
        merged_rows=merged_rows,
        summary=summary,
        output_dir=output_dir,
    )
    experiment_summary_path = summarize_experiment_directory(input_path.parent)

    print(f"Input rows: {len(run_rows)}")
    print(f"Provider: {runtime_config.llm_provider}")
    print(f"Judge A model: {judge_a_model}")
    print(f"Judge B model: {judge_b_model}")
    print(f"Output dir: {output_dir}")
    print(f"Experiment summary: {experiment_summary_path}")


if __name__ == "__main__":
    main()


