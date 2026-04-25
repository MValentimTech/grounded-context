"""Prepare a review file from one prompt run output."""

from __future__ import annotations

import argparse
from pathlib import Path

from grounded_context.evaluation import build_review_rows, load_jsonl, write_jsonl


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Create a review template from a prompt run output file."
    )
    parser.add_argument(
        "--input-file",
        required=True,
        help="Path to a responses.jsonl file produced by the prompt runner.",
    )
    parser.add_argument(
        "--output-file",
        default=None,
        help="Destination JSONL file for the review template.",
    )
    args = parser.parse_args()

    input_path = Path(args.input_file)
    output_path = Path(args.output_file) if args.output_file else input_path.with_name("review.jsonl")

    run_rows = load_jsonl(input_path)
    review_rows = build_review_rows(run_rows)
    write_jsonl(review_rows, output_path)

    print(f"Prepared {len(review_rows)} review rows.")
    print(f"Review file: {output_path}")


if __name__ == "__main__":
    main()
