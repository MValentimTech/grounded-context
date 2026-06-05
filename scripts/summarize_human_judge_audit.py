"""Summarize agreement between human audit rows and judge outputs."""

from __future__ import annotations

import argparse
from pathlib import Path

from grounded_context.auto_eval import load_jsonl, write_summary
from grounded_context.judge_eval import summarize_human_audit_rows


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Summarize human audit results against judge A, judge B, and consensus."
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

    print(f"Input audit rows: {len(audit_rows)}")
    print(f"Reviewed rows: {summary['overall']['row_count']}")
    print(f"Summary file: {output_path}")


if __name__ == "__main__":
    main()
