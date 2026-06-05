"""Compute automatic analysis metrics for one prompt run output."""

from __future__ import annotations

import argparse
from pathlib import Path

from grounded_context.auto_eval import (
    analyze_run_rows,
    build_reference_index,
    load_jsonl,
    summarize_auto_rows,
    write_jsonl,
    write_summary,
)


DEFAULT_REFERENCE_PATH = Path("data") / "raw" / "ragtruth" / "response.jsonl"


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compute automatic metrics for a prompt run without human labels."
    )
    parser.add_argument(
        "--input-file",
        required=True,
        help="Path to a responses.jsonl file produced by the prompt runner.",
    )
    parser.add_argument(
        "--reference-file",
        default=str(DEFAULT_REFERENCE_PATH),
        help="Path to the raw RAGTruth response.jsonl file.",
    )
    parser.add_argument(
        "--split",
        default="test",
        choices=("train", "test"),
        help="Benchmark split to use when building reference sets.",
    )
    parser.add_argument(
        "--output-file",
        default=None,
        help="Destination JSONL file for per-row automatic metrics.",
    )
    parser.add_argument(
        "--summary-file",
        default=None,
        help="Destination JSON file for aggregate automatic metrics.",
    )
    args = parser.parse_args()

    input_path = Path(args.input_file)
    output_path = (
        Path(args.output_file) if args.output_file else input_path.with_name("auto_eval.jsonl")
    )
    summary_path = (
        Path(args.summary_file)
        if args.summary_file
        else input_path.with_name("auto_eval_summary.json")
    )

    run_rows = load_jsonl(input_path)
    reference_index = build_reference_index(args.reference_file, split=args.split)
    auto_rows = analyze_run_rows(run_rows, reference_index=reference_index)
    summary = summarize_auto_rows(auto_rows)

    write_jsonl(auto_rows, output_path)
    write_summary(summary, summary_path)

    print(f"Rows: {len(auto_rows)}")
    print(f"Auto metrics file: {output_path}")
    print(f"Summary file: {summary_path}")


if __name__ == "__main__":
    main()
