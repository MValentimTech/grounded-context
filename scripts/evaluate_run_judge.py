"""Run two local LLM judges over one prompt_ablation responses file."""

from __future__ import annotations

import argparse
from pathlib import Path

from grounded_context.auto_eval import load_jsonl
from grounded_context.judge_eval import (
    DEFAULT_JUDGE_A_MODEL,
    DEFAULT_JUDGE_B_MODEL,
    JudgeConfig,
    evaluate_run_with_judges,
    write_judge_outputs,
)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate one responses.jsonl file with two local LLM judges."
    )
    parser.add_argument(
        "--input-file",
        required=True,
        help="Path to a responses.jsonl file produced by the prompt runner.",
    )
    parser.add_argument(
        "--output-dir",
        default=None,
        help="Directory used to store judge outputs. Defaults to a sibling judge_eval directory.",
    )
    parser.add_argument(
        "--judge-a-model",
        default=DEFAULT_JUDGE_A_MODEL,
        help="Ollama model name for judge A.",
    )
    parser.add_argument(
        "--judge-b-model",
        default=DEFAULT_JUDGE_B_MODEL,
        help="Ollama model name for judge B.",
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

    input_path = Path(args.input_file)
    output_dir = (
        Path(args.output_dir)
        if args.output_dir
        else input_path.with_name("judge_eval")
    )

    run_rows = load_jsonl(input_path)
    judge_a_config = JudgeConfig(
        judge_name=args.judge_a_name,
        model=args.judge_a_model,
    )
    judge_b_config = JudgeConfig(
        judge_name=args.judge_b_name,
        model=args.judge_b_model,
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

    print(f"Input rows: {len(run_rows)}")
    print(f"Judge A model: {args.judge_a_model}")
    print(f"Judge B model: {args.judge_b_model}")
    print(f"Output dir: {output_dir}")


if __name__ == "__main__":
    main()
