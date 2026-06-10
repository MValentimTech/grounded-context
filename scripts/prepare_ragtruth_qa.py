"""Prepare a small QA subset from the official RAGTruth benchmark."""

from __future__ import annotations

import argparse
from pathlib import Path

from grounded_context.datasets.ragtruth import (
    build_ragtruth_qa_cases,
    download_ragtruth_files,
    write_benchmark_cases_jsonl,
)


DEFAULT_DOWNLOAD_DIR = Path("data") / "raw" / "ragtruth"
DEFAULT_OUTPUT_PATH = Path("data") / "ready" / "ragtruth" / "qa_subset.jsonl"
DEFAULT_LIMIT = 150


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Prepare a local QA subset from the official RAGTruth files."
    )
    parser.add_argument(
        "--download-dir",
        default=str(DEFAULT_DOWNLOAD_DIR),
        help="Directory used to store the raw official files.",
    )
    parser.add_argument(
        "--output-file",
        default=str(DEFAULT_OUTPUT_PATH),
        help="Destination JSONL file for the internal QA subset.",
    )
    parser.add_argument(
        "--split",
        default="test",
        choices=("train", "test"),
        help="RAGTruth split to extract.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=DEFAULT_LIMIT,
        help="Maximum number of QA source cases to keep.",
    )
    args = parser.parse_args()

    response_path, source_info_path = download_ragtruth_files(args.download_dir)
    cases = build_ragtruth_qa_cases(
        response_path=response_path,
        source_info_path=source_info_path,
        split=args.split,
        limit=args.limit,
    )
    write_benchmark_cases_jsonl(cases, args.output_file)

    print(f"Prepared {len(cases)} QA cases from RAGTruth.")
    print(f"Raw files: {response_path.parent}")
    print(f"Output file: {args.output_file}")


if __name__ == "__main__":
    main()

