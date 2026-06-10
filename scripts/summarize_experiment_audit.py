"""Summarize the filled human audit sheet and refresh the experiment-level summary."""

from __future__ import annotations

import argparse
from pathlib import Path

from grounded_context.evaluation.context_metrics import load_jsonl, write_summary
from grounded_context.pipeline.summary import summarize_experiment_directory
from grounded_context.evaluation.judge_eval import summarize_human_audit_rows


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Summarize the filled human audit review sheet and refresh "
            "the aggregated experiment summary."
        )
    )
    parser.add_argument(
        "--input-file",
        required=True,
        help="Path to a filled human_audit_review_sheet.jsonl file.",
    )
    parser.add_argument(
        "--output-file",
        default=None,
        help="Destination JSON summary file. Defaults to human_audit_vs_judges_summary.json beside the input.",
    )
    parser.add_argument(
        "--experiment-summary-file",
        default=None,
        help="Destination JSON file for the refreshed aggregated experiment summary.",
    )
    args = parser.parse_args()

    input_path = Path(args.input_file)
    output_path = (
        Path(args.output_file)
        if args.output_file
        else input_path.with_name("human_audit_vs_judges_summary.json")
    )
    audit_rows = load_jsonl(input_path)
    summary = summarize_human_audit_rows(audit_rows)
    write_summary(summary, output_path)

    run_dir = input_path.parent.parent
    experiment_summary_path = summarize_experiment_directory(
        run_dir,
        output_path=args.experiment_summary_file,
    )

    print(f"Input audit rows: {len(audit_rows)}")
    print(f"Reviewed rows: {summary['overall']['row_count']}")
    print(f"Human audit summary: {output_path}")
    print(f"Experiment summary: {experiment_summary_path}")


if __name__ == "__main__":
    main()

