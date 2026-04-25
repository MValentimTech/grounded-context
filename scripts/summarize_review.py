"""Summarize a completed review file."""

from __future__ import annotations

import argparse
from pathlib import Path

from grounded_context.evaluation import load_jsonl, summarize_review_rows, write_summary


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Summarize review labels from a review.jsonl file."
    )
    parser.add_argument(
        "--input-file",
        required=True,
        help="Path to a review.jsonl file.",
    )
    parser.add_argument(
        "--output-file",
        default=None,
        help="Destination JSON file for the summary.",
    )
    args = parser.parse_args()

    input_path = Path(args.input_file)
    output_path = Path(args.output_file) if args.output_file else input_path.with_name("summary.json")

    review_rows = load_jsonl(input_path)
    summary = summarize_review_rows(review_rows)
    write_summary(summary, output_path)

    print(f"Rows: {summary['total_rows']}")
    print(f"Summary file: {output_path}")


if __name__ == "__main__":
    main()
