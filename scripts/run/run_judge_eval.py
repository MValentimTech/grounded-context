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
from grounded_context.execution.judges import (
    JudgeEvaluationOutcome,
    run_parallel_judges,
)


def _remove_if_exists(path: Path) -> None:
    if path.exists():
        path.unlink()


def _resolve_selected_judges(mode: str) -> tuple[str, ...]:
    if mode == "both":
        return ("a", "b")
    if mode == "a":
        return ("a",)
    if mode == "b":
        return ("b",)
    raise SystemExit(f"Unsupported judge selection mode: {mode!r}")


def _write_consensus_artifacts(
    *,
    result: JudgeEvaluationOutcome,
    consensus_path: Path,
    summary_path: Path,
) -> bool:
    if result.merged_rows is None or result.summary is None:
        _remove_if_exists(consensus_path)
        _remove_if_exists(summary_path)
        return False
    write_jsonl(result.merged_rows, consensus_path)
    write_json(result.summary, summary_path)
    return True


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
    parser.add_argument(
        "--judges",
        choices=("both", "a", "b"),
        default="both",
        help=(
            "Run both judges or only one side. "
            "When only one side is executed, consensus is rebuilt only if the other judge output already exists and is complete."
        ),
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
    selected_judges = _resolve_selected_judges(args.judges)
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
        f"Judge A: {judge_a_config.judge_name} -> {judge_a_config.model}",
        flush=True,
    )
    print(
        f"Judge B: {judge_b_config.judge_name} -> {judge_b_config.model}",
        flush=True,
    )
    print(f"Selected judges: {args.judges}", flush=True)
    print(f"Input rows: {len(run_rows)}", flush=True)
    print(f"Output dir: {output_dir}", flush=True)

    result = run_parallel_judges(
        run_rows=run_rows,
        input_path=input_path,
        judge_a_output_path=judge_a_path,
        judge_b_output_path=judge_b_path,
        judge_a_checkpoint_path=judge_a_checkpoint_path,
        judge_b_checkpoint_path=judge_b_checkpoint_path,
        judge_a_config=judge_a_config,
        judge_b_config=judge_b_config,
        selected_judges=selected_judges,
    )
    consensus_written = _write_consensus_artifacts(
        result=result,
        consensus_path=consensus_path,
        summary_path=summary_path,
    )
    experiment_summary_path = summarize_experiment_directory(input_path.parent)

    print(
        f"Judge A rows: {result.judge_a.completed_rows}/{result.judge_a.total_rows}",
        flush=True,
    )
    print(
        f"Judge B rows: {result.judge_b.completed_rows}/{result.judge_b.total_rows}",
        flush=True,
    )
    print(f"Judge A model: {judge_a_model}")
    print(f"Judge B model: {judge_b_model}")
    print(f"Judge A checkpoint: {judge_a_checkpoint_path}")
    print(f"Judge B checkpoint: {judge_b_checkpoint_path}")
    if consensus_written:
        print(f"Consensus file: {consensus_path}", flush=True)
        print(f"Judge summary: {summary_path}", flush=True)
    else:
        print(
            "Consensus skipped because both judge outputs are not yet complete.",
            flush=True,
        )
    print(f"Experiment summary: {experiment_summary_path}")

    failed_requested_judges: list[str] = []
    if "a" in selected_judges and result.judge_a.error_message is not None:
        failed_requested_judges.append(
            f"{result.judge_a.judge_name} ({result.judge_a.error_message})"
        )
    if "b" in selected_judges and result.judge_b.error_message is not None:
        failed_requested_judges.append(
            f"{result.judge_b.judge_name} ({result.judge_b.error_message})"
        )
    if failed_requested_judges:
        raise SystemExit(
            "One or more selected judges failed after preserving partial progress: "
            + "; ".join(failed_requested_judges)
        )


if __name__ == "__main__":
    main()
