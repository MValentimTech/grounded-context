"""Prepare the deterministic RAG refinement subset from the RAGTruth train split."""

from __future__ import annotations

import argparse
import random

from grounded_context.config.experiment import (
    DEFAULT_EXPERIMENT_RANDOM_SEED,
    derive_experiment_seed,
)
from grounded_context.datasets.prepared_subsets import write_prepared_subset_metadata
from grounded_context.datasets.ragtruth import (
    DEFAULT_RAGTRUTH_DOWNLOAD_DIR,
    DEFAULT_RAGTRUTH_RAG_REFINEMENT_SUBSET_FILE,
    build_ragtruth_qa_cases,
    download_ragtruth_files,
    write_benchmark_cases_jsonl,
)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Prepare the deterministic RAG refinement subset from the official "
            "RAGTruth train split."
        )
    )
    parser.add_argument(
        "--download-dir",
        default=str(DEFAULT_RAGTRUTH_DOWNLOAD_DIR),
        help="Directory used to store the raw official files.",
    )
    parser.add_argument(
        "--output-file",
        default=str(DEFAULT_RAGTRUTH_RAG_REFINEMENT_SUBSET_FILE),
        help="Destination JSONL file for the RAG refinement subset.",
    )
    parser.add_argument(
        "--sample-size",
        type=int,
        default=None,
        help=(
            "Number of train QA cases to reserve for RAG refinement. "
            "If omitted, the script keeps the full available train pool."
        ),
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=DEFAULT_EXPERIMENT_RANDOM_SEED,
        help="Master seed used to derive the deterministic refinement split.",
    )
    args = parser.parse_args()

    if args.sample_size is not None and args.sample_size <= 0:
        raise SystemExit("--sample-size must be a positive integer when provided.")

    response_path, source_info_path = download_ragtruth_files(args.download_dir)
    train_cases = build_ragtruth_qa_cases(
        response_path=response_path,
        source_info_path=source_info_path,
        split="train",
        limit=None,
    )

    if args.sample_size is None:
        selected_cases = train_cases
        selection_seed = None
    else:
        selection_seed = derive_experiment_seed(args.seed, "rag_refinement_split")
        shuffled_cases = list(train_cases)
        random.Random(selection_seed).shuffle(shuffled_cases)
        if args.sample_size > len(shuffled_cases):
            print(
                "[warning] Requested sample size exceeds the available RAGTruth QA "
                f"train cases. Using all available cases ({len(shuffled_cases)})."
            )
        selected_cases = shuffled_cases[: min(args.sample_size, len(shuffled_cases))]

    write_benchmark_cases_jsonl(selected_cases, args.output_file)
    metadata_path = write_prepared_subset_metadata(
        args.output_file,
        {
            "source_split": "train",
            "selection_seed": selection_seed,
            "available_case_count": len(train_cases),
            "requested_sample_size": args.sample_size,
            "selected_case_count": len(selected_cases),
            "selected_case_ids": [str(case["case_id"]) for case in selected_cases],
        },
    )

    print(f"Available train QA cases: {len(train_cases)}")
    print(f"Reserved refinement cases: {len(selected_cases)}")
    print(f"Selection seed: {selection_seed}")
    print(f"Raw files: {response_path.parent}")
    print(f"Output: {args.output_file}")
    print(f"Metadata: {metadata_path}")


if __name__ == "__main__":
    main()
