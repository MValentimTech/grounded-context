"""Run two automatic judges over one experiment responses file."""

from __future__ import annotations

import argparse
from pathlib import Path

from grounded_context.artifacts.io import load_jsonl, write_json, write_jsonl
from grounded_context.artifacts.outputs import summarize_experiment_directory
from grounded_context.execution.backend_profiles import (
    add_backend_profile_arguments,
    apply_backend_profile,
)
from grounded_context.config.judges import (
    JudgeConfig,
    resolve_default_judge_models,
    resolve_judge_model_override,
)
from grounded_context.execution.judges import run_parallel_judges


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
        help="Directory used to store judge outputs. Defaults to evaluation/judges beside the input.",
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

    input_path = Path(args.input_file)
    output_dir = (
        Path(args.output_dir)
        if args.output_dir
        else input_path.parent / "evaluation" / "judges"
    )
    output_dir.mkdir(parents=True, exist_ok=True)

    judge_a_path = output_dir / "judge_a.jsonl"
    judge_b_path = output_dir / "judge_b.jsonl"
    judge_a_checkpoint_path = output_dir / "judge_a_checkpoint.json"
    judge_b_checkpoint_path = output_dir / "judge_b_checkpoint.json"
    consensus_path = output_dir / "judge_consensus.jsonl"
    summary_path = output_dir / "judge_summary.json"

    run_rows = load_jsonl(input_path)
    judge_a_config = JudgeConfig(
        judge_name=args.judge_a_name,
        model=judge_a_model,
    )
    judge_b_config = JudgeConfig(
        judge_name=args.judge_b_name,
        model=judge_b_model,
    )

    print(f"Provider: {runtime_config.llm_provider}", flush=True)
    print(
        f"Juez A: {judge_a_config.judge_name} -> {judge_a_config.model}",
        flush=True,
    )
    print(
        f"Juez B: {judge_b_config.judge_name} -> {judge_b_config.model}",
        flush=True,
    )
    print(f"Input rows: {len(run_rows)}", flush=True)
    print(f"Output dir: {output_dir}", flush=True)

    judge_a_rows, judge_b_rows, merged_rows, summary = run_parallel_judges(
        run_rows=run_rows,
        input_path=input_path,
        judge_a_output_path=judge_a_path,
        judge_b_output_path=judge_b_path,
        judge_a_checkpoint_path=judge_a_checkpoint_path,
        judge_b_checkpoint_path=judge_b_checkpoint_path,
        judge_a_config=judge_a_config,
        judge_b_config=judge_b_config,
    )
    write_jsonl(merged_rows, consensus_path)
    write_json(summary, summary_path)
    experiment_summary_path = summarize_experiment_directory(input_path.parent)

    print(f"Juez A rows: {len(judge_a_rows)}")
    print(f"Juez B rows: {len(judge_b_rows)}")
    print(f"Juez A model: {judge_a_model}")
    print(f"Juez B model: {judge_b_model}")
    print(f"Juez A checkpoint: {judge_a_checkpoint_path}")
    print(f"Juez B checkpoint: {judge_b_checkpoint_path}")
    print(f"Experiment summary: {experiment_summary_path}")


if __name__ == "__main__":
    main()
