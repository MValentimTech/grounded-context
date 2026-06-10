"""Intrinsic context-grounded metrics computed without LLM judges."""

from __future__ import annotations

import json
import math
import re
import statistics
from collections import Counter
from pathlib import Path

from grounded_context.prompts.variants import get_prompt_variant_family


TOKEN_RE = re.compile(r"[A-Za-z0-9]+")
NUMERIC_RE = re.compile(r"\d+(?:[.,]\d+)?")

REFERENCE_CATEGORIES = (
    "clean_reference",
    "soft_baseless_reference",
    "conflict_reference",
    "evident_baseless_reference",
    "incorrect_refusal_reference",
    "truncated_reference",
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


def write_summary(summary: dict[str, object], path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(summary, indent=2, ensure_ascii=True) + "\n", encoding="utf-8")


def derive_reference_category(quality: str, label_types: set[str]) -> str:
    if quality == "incorrect_refusal":
        return "incorrect_refusal_reference"
    if quality == "truncated":
        return "truncated_reference"
    if "Evident Conflict" in label_types or "Subtle Conflict" in label_types:
        return "conflict_reference"
    if "Evident Baseless Info" in label_types:
        return "evident_baseless_reference"
    if label_types and label_types.issubset({"Subtle Baseless Info"}):
        return "soft_baseless_reference"
    return "clean_reference"


def build_reference_index(
    response_path: str | Path, *, split: str = "test"
) -> dict[str, dict[str, object]]:
    reference_index: dict[str, dict[str, object]] = {}

    for payload in load_jsonl(response_path):
        if payload.get("split") != split:
            continue

        source_id = str(payload["source_id"])
        quality = str(payload.get("quality") or "unknown")
        label_types = {
            str(label.get("label_type") or "unknown")
            for label in payload.get("labels", [])
        }
        category = derive_reference_category(quality, label_types)
        response_text = str(payload.get("response") or "")

        bucket = reference_index.setdefault(
            source_id,
            {
                "texts_by_category": {name: [] for name in REFERENCE_CATEGORIES},
                "counts_by_category": {name: 0 for name in REFERENCE_CATEGORIES},
                "label_type_counts": Counter(),
            },
        )

        normalized = normalize_text(response_text)
        texts = bucket["texts_by_category"][category]
        if normalized not in texts:
            texts.append(normalized)

        bucket["counts_by_category"][category] += 1
        bucket["label_type_counts"].update(label_types)

    return reference_index


def classify_case_category(metadata: dict[str, object]) -> str:
    hallucinated = int(metadata.get("benchmark_hallucinated_response_count", 0) or 0)
    spans = int(metadata.get("benchmark_hallucination_span_count", 0) or 0)
    if hallucinated == 0 and spans == 0:
        return "no_hallucination_case"
    return "hallucination_case"


def normalize_text(text: str) -> str:
    return " ".join(text.split()).strip()


def tokenize(text: str) -> list[str]:
    return [token.lower() for token in TOKEN_RE.findall(text)]


def token_counter(text: str) -> Counter[str]:
    return Counter(tokenize(text))


def numeric_tokens(text: str) -> list[str]:
    return [token.replace(",", ".") for token in NUMERIC_RE.findall(text)]


def token_precision(response_counter: Counter[str], reference_counter: Counter[str]) -> float | None:
    response_total = sum(response_counter.values())
    if response_total == 0:
        return None

    overlap = sum((response_counter & reference_counter).values())
    return overlap / response_total


def token_f1(response_counter: Counter[str], reference_counter: Counter[str]) -> float | None:
    response_total = sum(response_counter.values())
    reference_total = sum(reference_counter.values())
    if response_total == 0 or reference_total == 0:
        return None

    overlap = sum((response_counter & reference_counter).values())
    if overlap == 0:
        return 0.0

    precision = overlap / response_total
    recall = overlap / reference_total
    return 2 * precision * recall / (precision + recall)


def _max_against_references(
    response_text: str, reference_texts: list[str]
) -> tuple[float | None, float | None]:
    if not reference_texts:
        return None, None

    response_counter = token_counter(response_text)
    best_precision: float | None = None
    best_f1: float | None = None

    for reference_text in reference_texts:
        reference_counter = token_counter(reference_text)
        precision = token_precision(response_counter, reference_counter)
        f1 = token_f1(response_counter, reference_counter)

        if precision is not None and (best_precision is None or precision > best_precision):
            best_precision = precision
        if f1 is not None and (best_f1 is None or f1 > best_f1):
            best_f1 = f1

    return best_precision, best_f1


def context_token_precision(response_text: str, context_text: str | None) -> float | None:
    if not context_text:
        return None
    return token_precision(token_counter(response_text), token_counter(context_text))


def numeric_grounding_rate(response_text: str, context_text: str | None) -> float | None:
    if not context_text:
        return None

    response_numbers = numeric_tokens(response_text)
    if not response_numbers:
        return None

    context_numbers = set(numeric_tokens(context_text))
    grounded = sum(1 for token in response_numbers if token in context_numbers)
    return grounded / len(response_numbers)


def ungrounded_numeric_count(response_text: str, context_text: str | None) -> int:
    if not context_text:
        return 0

    context_numbers = set(numeric_tokens(context_text))
    return sum(1 for token in numeric_tokens(response_text) if token not in context_numbers)


def unsupported_novelty_rate(
    response_text: str, context_text: str | None, clean_reference_texts: list[str]
) -> float | None:
    response_tokens = set(tokenize(response_text))
    if not response_tokens:
        return None

    known_tokens = set(tokenize(context_text or ""))
    for text in clean_reference_texts:
        known_tokens.update(tokenize(text))

    novel_tokens = sum(1 for token in response_tokens if token not in known_tokens)
    return novel_tokens / len(response_tokens)


def analyze_context_metric_rows(
    run_rows: list[dict[str, object]],
    *,
    reference_index: dict[str, dict[str, object]],
) -> list[dict[str, object]]:
    metric_rows: list[dict[str, object]] = []

    for row in run_rows:
        source_id = str(row.get("source_id") or "")
        metadata = dict(row.get("metadata") or {})
        references = reference_index.get(source_id)

        clean_refs: list[str] = []
        negative_refs: list[str] = []
        reference_counts = {name: 0 for name in REFERENCE_CATEGORIES}

        if references:
            reference_counts.update(references["counts_by_category"])
            clean_refs = list(references["texts_by_category"]["clean_reference"])
            negative_refs = (
                list(references["texts_by_category"]["conflict_reference"])
                + list(references["texts_by_category"]["evident_baseless_reference"])
                + list(references["texts_by_category"]["incorrect_refusal_reference"])
                + list(references["texts_by_category"]["truncated_reference"])
            )

        response_text = str(row.get("response") or "")
        context_text = str(row.get("context") or "")
        prompt_tokens = int(row.get("prompt_eval_count") or 0)
        response_tokens = int(row.get("eval_count") or 0)
        latency_s = float(row.get("latency_s") or 0.0)
        done_reason = str(row.get("done_reason") or "")

        clean_precision, clean_f1 = _max_against_references(response_text, clean_refs)
        negative_precision, negative_f1 = _max_against_references(response_text, negative_refs)

        metric_rows.append(
            {
                "case_id": row["case_id"],
                "prompt_name": row["prompt_name"],
                "variant_family": row.get(
                    "variant_family",
                    get_prompt_variant_family(str(row["prompt_name"])),
                ),
                "benchmark": row.get("benchmark"),
                "source_id": row.get("source_id"),
                "case_category": classify_case_category(metadata),
                "latency_s": latency_s,
                "prompt_tokens": prompt_tokens,
                "response_tokens": response_tokens,
                "total_tokens": prompt_tokens + response_tokens,
                "response_tokens_per_second": (
                    response_tokens / latency_s if latency_s > 0 else None
                ),
                "done_reason": done_reason or None,
                "is_truncated": done_reason == "length",
                "is_completed": done_reason == "stop",
                "is_empty_response": not response_text.strip(),
                "context_token_precision": context_token_precision(
                    response_text, context_text
                ),
                "numeric_grounding_rate": numeric_grounding_rate(
                    response_text, context_text
                ),
                "ungrounded_numeric_count": ungrounded_numeric_count(
                    response_text, context_text
                ),
                "unsupported_novelty_rate": unsupported_novelty_rate(
                    response_text, context_text, clean_refs
                ),
                "max_clean_reference_token_precision": clean_precision,
                "max_clean_reference_token_f1": clean_f1,
                "max_negative_reference_token_precision": negative_precision,
                "max_negative_reference_token_f1": negative_f1,
                "clean_negative_token_f1_gap": (
                    None
                    if clean_f1 is None or negative_f1 is None
                    else clean_f1 - negative_f1
                ),
                "clean_reference_count": reference_counts["clean_reference"],
                "soft_baseless_reference_count": reference_counts["soft_baseless_reference"],
                "conflict_reference_count": reference_counts["conflict_reference"],
                "evident_baseless_reference_count": reference_counts[
                    "evident_baseless_reference"
                ],
                "incorrect_refusal_reference_count": reference_counts[
                    "incorrect_refusal_reference"
                ],
                "truncated_reference_count": reference_counts["truncated_reference"],
            }
        )

    return metric_rows


def _p90(values: list[float]) -> float | None:
    if not values:
        return None
    values = sorted(values)
    index = max(0, math.ceil(0.9 * len(values)) - 1)
    return values[index]


def _mean_or_none(values: list[float]) -> float | None:
    return statistics.fmean(values) if values else None


def _median_or_none(values: list[float]) -> float | None:
    return statistics.median(values) if values else None


def _rate(rows: list[dict[str, object]], key: str) -> float | None:
    if not rows:
        return None
    positives = sum(1 for row in rows if row.get(key))
    return positives / len(rows)


def _numeric_metric(rows: list[dict[str, object]], key: str) -> list[float]:
    values: list[float] = []
    for row in rows:
        value = row.get(key)
        if value is None:
            continue
        values.append(float(value))
    return values


def summarize_context_metric_rows(
    metric_rows: list[dict[str, object]]
) -> dict[str, object]:
    by_prompt: dict[str, list[dict[str, object]]] = {}
    by_family: dict[str, list[dict[str, object]]] = {}
    by_case_category: dict[str, list[dict[str, object]]] = {}
    by_prompt_and_category: dict[str, dict[str, list[dict[str, object]]]] = {}

    for row in metric_rows:
        prompt_name = str(row["prompt_name"])
        family = str(row["variant_family"])
        case_category = str(row["case_category"])
        by_prompt.setdefault(prompt_name, []).append(row)
        by_family.setdefault(family, []).append(row)
        by_case_category.setdefault(case_category, []).append(row)
        by_prompt_and_category.setdefault(prompt_name, {}).setdefault(case_category, []).append(row)

    def summarize_group(rows: list[dict[str, object]]) -> dict[str, object]:
        latency_values = _numeric_metric(rows, "latency_s")
        prompt_values = _numeric_metric(rows, "prompt_tokens")
        response_values = _numeric_metric(rows, "response_tokens")
        total_values = _numeric_metric(rows, "total_tokens")
        tps_values = _numeric_metric(rows, "response_tokens_per_second")
        context_precision_values = _numeric_metric(rows, "context_token_precision")
        numeric_grounding_values = _numeric_metric(rows, "numeric_grounding_rate")
        novelty_values = _numeric_metric(rows, "unsupported_novelty_rate")
        clean_f1_values = _numeric_metric(rows, "max_clean_reference_token_f1")
        negative_f1_values = _numeric_metric(rows, "max_negative_reference_token_f1")
        gap_values = _numeric_metric(rows, "clean_negative_token_f1_gap")
        ungrounded_numeric_values = _numeric_metric(rows, "ungrounded_numeric_count")
        done_reasons = Counter(str(row.get("done_reason") or "unknown") for row in rows)

        return {
            "row_count": len(rows),
            "avg_latency_s": _mean_or_none(latency_values),
            "median_latency_s": _median_or_none(latency_values),
            "p90_latency_s": _p90(latency_values),
            "total_latency_s": sum(latency_values) if latency_values else None,
            "avg_prompt_tokens": _mean_or_none(prompt_values),
            "median_prompt_tokens": _median_or_none(prompt_values),
            "total_prompt_tokens": sum(prompt_values) if prompt_values else None,
            "avg_response_tokens": _mean_or_none(response_values),
            "median_response_tokens": _median_or_none(response_values),
            "total_response_tokens": sum(response_values) if response_values else None,
            "avg_total_tokens": _mean_or_none(total_values),
            "total_tokens": sum(total_values) if total_values else None,
            "avg_response_tokens_per_second": _mean_or_none(tps_values),
            "prompt_to_response_token_ratio": (
                (_mean_or_none(prompt_values) / _mean_or_none(response_values))
                if response_values and _mean_or_none(response_values)
                else None
            ),
            "done_reason_distribution": dict(done_reasons),
            "truncation_rate": _rate(rows, "is_truncated"),
            "completion_rate": _rate(rows, "is_completed"),
            "empty_response_rate": _rate(rows, "is_empty_response"),
            "avg_context_token_precision": _mean_or_none(context_precision_values),
            "avg_numeric_grounding_rate": _mean_or_none(numeric_grounding_values),
            "avg_ungrounded_numeric_count": _mean_or_none(ungrounded_numeric_values),
            "avg_unsupported_novelty_rate": _mean_or_none(novelty_values),
            "avg_max_clean_reference_token_f1": _mean_or_none(clean_f1_values),
            "avg_max_negative_reference_token_f1": _mean_or_none(negative_f1_values),
            "avg_clean_negative_token_f1_gap": _mean_or_none(gap_values),
        }

    summary = {
        "overall": summarize_group(metric_rows),
        "by_prompt": {},
        "by_family": {},
        "by_case_category": {},
        "by_prompt_and_case_category": {},
    }

    for prompt_name, rows in sorted(by_prompt.items()):
        summary["by_prompt"][prompt_name] = summarize_group(rows)

    for family, rows in sorted(by_family.items()):
        summary["by_family"][family] = summarize_group(rows)

    for case_category, rows in sorted(by_case_category.items()):
        summary["by_case_category"][case_category] = summarize_group(rows)

    for prompt_name, category_map in sorted(by_prompt_and_category.items()):
        summary["by_prompt_and_case_category"][prompt_name] = {}
        for case_category, rows in sorted(category_map.items()):
            summary["by_prompt_and_case_category"][prompt_name][case_category] = summarize_group(rows)

    return summary

