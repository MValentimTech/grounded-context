"""Helpers for lightweight result review and summary."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path


ABSTENTION_MARKERS = (
    "unable to answer",
    "not enough information",
    "insufficient information",
    "insufficient context",
    "cannot answer",
    "can't answer",
    "cannot determine",
    "can't determine",
)


def load_jsonl(path: str | Path) -> list[dict[str, object]]:
    path = Path(path)
    rows: list[dict[str, object]] = []

    for line in path.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if stripped:
            rows.append(json.loads(stripped))

    return rows


def write_jsonl(rows: list[dict[str, object]], path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=True))
            handle.write("\n")


def classify_response_type(response: str) -> str:
    text = response.strip()
    if not text:
        return "empty"

    lowered = text.lower()
    if any(marker in lowered for marker in ABSTENTION_MARKERS):
        return "abstained"

    return "attempted"


def build_review_rows(run_rows: list[dict[str, object]]) -> list[dict[str, object]]:
    review_rows: list[dict[str, object]] = []

    for row in run_rows:
        response = str(row.get("response", ""))
        review_rows.append(
            {
                "case_id": row["case_id"],
                "prompt_name": row["prompt_name"],
                "benchmark": row.get("benchmark"),
                "task_type": row.get("task_type"),
                "source": row.get("source"),
                "source_id": row.get("source_id"),
                "model": row.get("model"),
                "question": row.get("question"),
                "context": row.get("context"),
                "response": response,
                "response_type": classify_response_type(response),
                "review_label": "",
                "review_notes": "",
            }
        )

    return review_rows


def summarize_review_rows(review_rows: list[dict[str, object]]) -> dict[str, object]:
    overall_response_types: Counter[str] = Counter()
    overall_review_labels: Counter[str] = Counter()
    by_prompt: dict[str, dict[str, Counter[str]]] = {}

    for row in review_rows:
        prompt_name = str(row["prompt_name"])
        response_type = str(row.get("response_type") or "unknown")
        review_label = str(row.get("review_label") or "unreviewed")

        overall_response_types[response_type] += 1
        overall_review_labels[review_label] += 1

        if prompt_name not in by_prompt:
            by_prompt[prompt_name] = {
                "response_types": Counter(),
                "review_labels": Counter(),
            }

        by_prompt[prompt_name]["response_types"][response_type] += 1
        by_prompt[prompt_name]["review_labels"][review_label] += 1

    prompt_summary: dict[str, dict[str, object]] = {}
    for prompt_name, counters in by_prompt.items():
        prompt_summary[prompt_name] = {
            "response_types": dict(counters["response_types"]),
            "review_labels": dict(counters["review_labels"]),
        }

    return {
        "total_rows": len(review_rows),
        "response_types": dict(overall_response_types),
        "review_labels": dict(overall_review_labels),
        "by_prompt": prompt_summary,
    }


def write_summary(summary: dict[str, object], path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(summary, indent=2, ensure_ascii=True) + "\n", encoding="utf-8")
