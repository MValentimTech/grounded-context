"""I/O helpers for prompt cases and generated experiment rows."""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path

from grounded_context.pipeline.models import PromptCase, PromptRunResult


def load_prompt_cases(path: str | Path) -> list[PromptCase]:
    """Load benchmark cases from a UTF-8 JSONL file."""

    path = Path(path)
    cases: list[PromptCase] = []

    for line in path.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if not stripped:
            continue

        payload = json.loads(stripped)
        cases.append(
            PromptCase(
                case_id=payload["case_id"],
                question=payload["question"],
                context=payload.get("context"),
                benchmark=payload.get("benchmark", "manual"),
                task_type=payload.get("task_type"),
                source=payload.get("source"),
                source_id=payload.get("source_id"),
                metadata=payload.get("metadata", {}),
            )
        )

    return cases


def serialize_result(result: PromptRunResult) -> dict[str, object]:
    """Convert one generated row into a JSON-serializable dictionary."""

    return asdict(result)


def load_results_jsonl(path: str | Path) -> list[PromptRunResult]:
    """Load previously generated experiment rows from JSONL."""

    path = Path(path)
    if not path.exists():
        return []

    rows: list[PromptRunResult] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        rows.append(PromptRunResult(**json.loads(stripped)))
    return rows


def append_result_jsonl(result: PromptRunResult, path: str | Path) -> None:
    """Append one generated row to the incremental responses file."""

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8", newline="\n") as handle:
        handle.write(json.dumps(serialize_result(result), ensure_ascii=True))
        handle.write("\n")


def write_results_jsonl(results: list[PromptRunResult], path: str | Path) -> None:
    """Write the full responses file in canonical JSONL format."""

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("w", encoding="utf-8", newline="\n") as handle:
        for result in results:
            handle.write(json.dumps(serialize_result(result), ensure_ascii=True))
            handle.write("\n")
