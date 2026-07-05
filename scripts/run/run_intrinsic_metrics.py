"""Compute response-level intrinsic metrics for one experiment run."""

from __future__ import annotations

import argparse
from pathlib import Path

from grounded_context.artifacts.io import load_jsonl, write_json, write_jsonl
from grounded_context.artifacts.outputs import summarize_experiment_directory
from grounded_context.datasets.ragtruth import DEFAULT_RAGTRUTH_REFERENCE_FILE
from grounded_context.evaluation.response.intrinsic_metrics import (
    analyze_context_metric_rows,
    build_reference_index,
    summarize_context_metric_rows,
)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compute response-level intrinsic metrics for one experiment run."
    )
    parser.add_argument(
        "--input-file",
        required=True,
        help="Path to a responses.jsonl file produced by the experiment suite.",
    )
    parser.add_argument(
        "--reference-file",
        default=str(DEFAULT_RAGTRUTH_REFERENCE_FILE),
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
        help="Destination JSONL file for per-row intrinsic metrics.",
    )
    parser.add_argument(
        "--summary-file",
        default=None,
        help="Destination JSON file for aggregate intrinsic metrics.",
    )
    args = parser.parse_args()

    input_path = Path(args.input_file)
    output_path = (
        Path(args.output_file)
        if args.output_file
        else input_path.with_name("response_intrinsic_metrics.jsonl")
    )
    summary_path = (
        Path(args.summary_file)
        if args.summary_file
        else input_path.with_name("response_intrinsic_metrics_summary.json")
    )

    run_rows = load_jsonl(input_path)
    reference_index = build_reference_index(args.reference_file, split=args.split)
    metric_rows = analyze_context_metric_rows(
        run_rows,
        reference_index=reference_index,
    )
    summary = summarize_context_metric_rows(metric_rows)

    write_jsonl(metric_rows, output_path)
    write_json(summary, summary_path)
    experiment_summary_path = summarize_experiment_directory(input_path.parent)

    print(f"Rows: {len(metric_rows)}")
    print(f"Response intrinsic metrics file: {output_path}")
    print(f"Summary file: {summary_path}")
    print(f"Experiment summary: {experiment_summary_path}")


if __name__ == "__main__":
    main()
