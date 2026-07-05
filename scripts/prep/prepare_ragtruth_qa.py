"""Prepare the QA experiment subset from the RAGTruth test split."""

from __future__ import annotations

import argparse

from grounded_context.datasets.ragtruth import (
    DEFAULT_RAGTRUTH_DOWNLOAD_DIR,
    DEFAULT_RAGTRUTH_QA_SUBSET_FILE,
    DEFAULT_RAGTRUTH_QA_TEST_LIMIT,
    build_ragtruth_qa_cases,
    download_ragtruth_files,
    write_benchmark_cases_jsonl,
)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Prepare the QA experiment subset from the official "
            "RAGTruth test split."
        )
    )
    parser.add_argument(
        "--download-dir",
        default=str(DEFAULT_RAGTRUTH_DOWNLOAD_DIR),
        help="Directory used to store the raw official files.",
    )
    parser.add_argument(
        "--output-file",
        default=str(DEFAULT_RAGTRUTH_QA_SUBSET_FILE),
        help="Destination JSONL file for the experiment QA subset.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=DEFAULT_RAGTRUTH_QA_TEST_LIMIT,
        help="Maximum number of QA source cases to keep from the fixed test split.",
    )
    args = parser.parse_args()

    if args.limit <= 0:
        raise SystemExit("--limit must be a positive integer.")

    response_path, source_info_path = download_ragtruth_files(args.download_dir)
    available_cases = build_ragtruth_qa_cases(
        response_path=response_path,
        source_info_path=source_info_path,
        split="test",
        limit=None,
    )
    if args.limit > len(available_cases):
        print(
            "[warning] Requested limit exceeds the available RAGTruth QA test cases. "
            f"Using all available cases ({len(available_cases)})."
        )
    cases = available_cases[: args.limit]
    write_benchmark_cases_jsonl(cases, args.output_file)

    print(f"Prepared {len(cases)} QA test cases from RAGTruth.")
    print(f"Raw files: {response_path.parent}")
    print(f"Output file: {args.output_file}")


if __name__ == "__main__":
    main()
