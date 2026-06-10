"""Prepare the human audit review sheet for one experiment run."""

from __future__ import annotations

import argparse
from pathlib import Path

from grounded_context.evaluation.context_metrics import load_jsonl
from grounded_context.evaluation.judge_eval import (
    DEFAULT_AUDIT_SAMPLE_RATE,
    DEFAULT_AUDIT_SAMPLE_SEED,
    prepare_human_audit_sample,
    write_human_audit_sample,
)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Prepare a human audit review sheet from judge_merged.jsonl."
    )
    parser.add_argument(
        "--input-file",
        required=True,
        help="Path to judge_merged.jsonl.",
    )
    parser.add_argument(
        "--output-file",
        default=None,
        help="Destination JSONL file. Defaults to human_audit_review_sheet.jsonl beside the input.",
    )
    parser.add_argument(
        "--sample-rate",
        type=float,
        default=DEFAULT_AUDIT_SAMPLE_RATE,
        help="Random sample rate per scenario applied only to rows where both judges agree.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=DEFAULT_AUDIT_SAMPLE_SEED,
        help="Seed used for deterministic sampling.",
    )
    parser.add_argument(
        "--exclude-disagreements",
        action="store_true",
        help="Do not force all judge disagreements into the human audit sample.",
    )
    args = parser.parse_args()

    input_path = Path(args.input_file)
    output_path = (
        Path(args.output_file)
        if args.output_file
        else input_path.with_name("human_audit_review_sheet.jsonl")
    )

    merged_rows = load_jsonl(input_path)
    sample_rows = prepare_human_audit_sample(
        merged_rows,
        sample_rate=args.sample_rate,
        seed=args.seed,
        include_all_disagreements=not args.exclude_disagreements,
    )
    write_human_audit_sample(sample_rows, output_path)

    print(f"Input merged rows: {len(merged_rows)}")
    print(f"Human audit sample rows: {len(sample_rows)}")
    print(f"Output file: {output_path}")


if __name__ == "__main__":
    main()

