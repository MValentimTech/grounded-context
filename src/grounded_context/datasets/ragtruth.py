"""Utilities for downloading and converting the local RAGTruth benchmark."""

from __future__ import annotations

import json
import urllib.request
from collections import Counter
from pathlib import Path

from grounded_context.artifacts.io import load_jsonl, write_jsonl


DEFAULT_RAGTRUTH_DOWNLOAD_DIR = Path("data") / "raw" / "ragtruth"
DEFAULT_RAGTRUTH_REFERENCE_FILE = DEFAULT_RAGTRUTH_DOWNLOAD_DIR / "response.jsonl"
DEFAULT_RAGTRUTH_READY_DIR = Path("data") / "ready" / "ragtruth"
DEFAULT_RAGTRUTH_DATASETS_DIR = DEFAULT_RAGTRUTH_READY_DIR / "datasets"
DEFAULT_RAGTRUTH_QA_SUBSET_FILE = (
    DEFAULT_RAGTRUTH_DATASETS_DIR / "qa_subset.jsonl"
)
DEFAULT_RAGTRUTH_RAG_REFINEMENT_SUBSET_FILE = (
    DEFAULT_RAGTRUTH_DATASETS_DIR / "rag_refinement_subset.jsonl"
)
DEFAULT_RAGTRUTH_QA_TEST_LIMIT = 150

RAGTRUTH_RESPONSE_URL = (
    "https://raw.githubusercontent.com/ParticleMedia/RAGTruth/main/dataset/response.jsonl"
)
RAGTRUTH_SOURCE_INFO_URL = (
    "https://raw.githubusercontent.com/ParticleMedia/RAGTruth/main/dataset/source_info.jsonl"
)


def _download_file(url: str, destination: Path) -> None:
    if destination.exists():
        return

    with urllib.request.urlopen(url, timeout=60) as response:
        destination.write_bytes(response.read())


def _load_qa_source_records(path: str | Path) -> dict[str, dict[str, object]]:
    records: dict[str, dict[str, object]] = {}
    for payload in _iter_jsonl(path):
        if payload["task_type"] != "QA":
            continue

        source_info = payload["source_info"]
        if "question" not in source_info or "passages" not in source_info:
            continue

        records[payload["source_id"]] = payload

    return records


def _collect_response_stats(
    path: str | Path, *, split: str
) -> dict[str, dict[str, object]]:
    stats: dict[str, dict[str, object]] = {}

    for payload in _iter_jsonl(path):
        if payload["split"] != split:
            continue

        source_id = payload["source_id"]
        bucket = stats.setdefault(
            source_id,
            {
                "response_count": 0,
                "hallucinated_response_count": 0,
                "hallucination_span_count": 0,
                "quality_counts": Counter(),
            },
        )

        labels = payload.get("labels", [])
        bucket["response_count"] += 1
        bucket["hallucination_span_count"] += len(labels)
        if labels:
            bucket["hallucinated_response_count"] += 1

        quality = payload.get("quality") or "unknown"
        bucket["quality_counts"][quality] += 1

    return stats


def _iter_jsonl(path: str | Path) -> list[dict[str, object]]:
    return load_jsonl(path)


def download_ragtruth_files(download_dir: str | Path) -> tuple[Path, Path]:
    """Download the official RAGTruth files into a local raw data folder."""

    download_dir = Path(download_dir)
    download_dir.mkdir(parents=True, exist_ok=True)

    response_path = download_dir / "response.jsonl"
    source_info_path = download_dir / "source_info.jsonl"

    _download_file(RAGTRUTH_RESPONSE_URL, response_path)
    _download_file(RAGTRUTH_SOURCE_INFO_URL, source_info_path)
    return response_path, source_info_path


def build_ragtruth_qa_cases(
    *,
    response_path: str | Path,
    source_info_path: str | Path,
    split: str = "test",
    limit: int | None = None,
) -> list[dict[str, object]]:
    """Build internal benchmark cases from the QA portion of RAGTruth."""

    source_records = _load_qa_source_records(source_info_path)
    response_stats = _collect_response_stats(response_path, split=split)

    selected_case_ids = sorted(
        source_id for source_id in source_records if source_id in response_stats
    )
    if limit is not None:
        selected_case_ids = selected_case_ids[:limit]

    cases: list[dict[str, object]] = []
    for case_id in selected_case_ids:
        source_record = source_records[case_id]
        source_payload = source_record["source_info"]
        stats = response_stats[case_id]

        cases.append(
            {
                "case_id": case_id,
                "benchmark": "ragtruth",
                "task_type": "qa",
                "source": source_record["source"],
                "question": source_payload["question"].strip(),
                "context": source_payload["passages"].strip(),
                "metadata": {
                    "split": split,
                    "benchmark_response_count": stats["response_count"],
                    "benchmark_hallucinated_response_count": stats[
                        "hallucinated_response_count"
                    ],
                    "benchmark_hallucination_span_count": stats[
                        "hallucination_span_count"
                    ],
                    "benchmark_quality_counts": dict(stats["quality_counts"]),
                },
            }
        )

    return cases


def write_benchmark_cases_jsonl(
    cases: list[dict[str, object]], output_path: str | Path
) -> None:
    """Write prepared benchmark cases as UTF-8 JSONL rows."""

    write_jsonl(cases, output_path)
