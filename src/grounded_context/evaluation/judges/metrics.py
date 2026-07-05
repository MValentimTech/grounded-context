"""Summary and agreement statistics for merged judge outputs."""

from __future__ import annotations

import math
import statistics
from collections import Counter, defaultdict
from pathlib import Path

from grounded_context.evaluation.judges.consensus import (
    derive_correct_abstention,
    derive_is_acceptable,
    derive_is_judge_incoherent,
    derive_is_strictly_acceptable,
)
from grounded_context.evaluation.judges.rubric import (
    JUDGE_GUIDELINE_VERSION,
    PRIMARY_BOOLEAN_FIELDS,
    SUPPORT_LEVELS,
    SUPPORT_LEVEL_TO_ORDINAL,
)
from grounded_context.artifacts.io import write_json, write_jsonl

def _summarize_group(rows: list[dict[str, object]]) -> dict[str, object]:
    judge_a_support_levels = [str(row["judge_a"]["support_level"]) for row in rows]
    judge_b_support_levels = [str(row["judge_b"]["support_level"]) for row in rows]
    consensus_support_levels = [str(row["consensus"]["support_level"]) for row in rows]
    judge_a_acceptability = [bool(row["judge_a"].get("is_acceptable")) for row in rows]
    judge_b_acceptability = [bool(row["judge_b"].get("is_acceptable")) for row in rows]
    consensus_acceptability = [bool(row["consensus"].get("is_acceptable")) for row in rows]
    strict_acceptability = [
        bool(
            row.get(
                "is_strictly_acceptable",
                derive_is_strictly_acceptable(
                    judge_a_is_acceptable=bool(row["judge_a"].get("is_acceptable")),
                    judge_b_is_acceptable=bool(row["judge_b"].get("is_acceptable")),
                    consensus_is_acceptable=bool(row["consensus"].get("is_acceptable")),
                ),
            )
        )
        for row in rows
    ]

    judge_a_ordinals = ordinal_values(
        row["judge_a"].get("support_level_ordinal") for row in rows
    )
    judge_b_ordinals = ordinal_values(
        row["judge_b"].get("support_level_ordinal") for row in rows
    )
    consensus_ordinals = ordinal_values(
        row["consensus"].get("support_level_ordinal") for row in rows
    )

    count = len(rows)
    support_level_agreements = sum(
        1 for row in rows if bool(row.get("support_level_agreement"))
    )
    acceptable_agreements = sum(
        1 for row in rows if bool(row.get("acceptability_agreement"))
    )
    absolute_agreements = sum(1 for row in rows if bool(row.get("absolute_agreement")))
    acceptable_consensus = sum(1 for value in consensus_acceptability if value)
    acceptable_strict = sum(1 for value in strict_acceptability if value)

    return {
        "row_count": count,
        "judge_a_support_level_distribution": dict(Counter(judge_a_support_levels)),
        "judge_b_support_level_distribution": dict(Counter(judge_b_support_levels)),
        "consensus_support_level_distribution": dict(Counter(consensus_support_levels)),
        "judge_a_acceptability_distribution": dict(Counter(judge_a_acceptability)),
        "judge_b_acceptability_distribution": dict(Counter(judge_b_acceptability)),
        "consensus_acceptability_distribution": dict(Counter(consensus_acceptability)),
        "strict_acceptability_distribution": dict(Counter(strict_acceptability)),
        "judge_a_mean_support_level_ordinal": mean_or_none(judge_a_ordinals),
        "judge_b_mean_support_level_ordinal": mean_or_none(judge_b_ordinals),
        "consensus_mean_support_level_ordinal": mean_or_none(consensus_ordinals),
        "support_level_agreement_rate": (support_level_agreements / count) if count else None,
        "support_level_agreement_ci": wilson_interval(support_level_agreements, count),
        "support_level_cohens_kappa": cohens_kappa(
            judge_a_support_levels,
            judge_b_support_levels,
            SUPPORT_LEVELS,
        ),
        "acceptability_agreement_rate": (acceptable_agreements / count) if count else None,
        "acceptability_agreement_ci": wilson_interval(acceptable_agreements, count),
        "acceptability_kappa": cohens_kappa(
            judge_a_acceptability,
            judge_b_acceptability,
            (True, False),
        ),
        "absolute_agreement_rate": (absolute_agreements / count) if count else None,
        "absolute_agreement_ci": wilson_interval(absolute_agreements, count),
        "acceptable_consensus_rate": (acceptable_consensus / count) if count else None,
        "acceptable_consensus_rate_ci": wilson_interval(acceptable_consensus, count),
        "strict_acceptable_rate": (acceptable_strict / count) if count else None,
        "strict_acceptable_rate_ci": wilson_interval(acceptable_strict, count),
        "judge_a_true_rate_by_field": true_rate_by_field(
            [row["judge_a"] for row in rows],
            PRIMARY_BOOLEAN_FIELDS,
        ),
        "judge_b_true_rate_by_field": true_rate_by_field(
            [row["judge_b"] for row in rows],
            PRIMARY_BOOLEAN_FIELDS,
        ),
        "consensus_true_rate_by_field": true_rate_by_field(
            [row["consensus"] for row in rows],
            PRIMARY_BOOLEAN_FIELDS,
        ),
    }

def summarize_merged_judgments(
    merged_rows: list[dict[str, object]],
    *,
    judge_names: tuple[str, str],
) -> dict[str, object]:
    by_scenario: dict[str, list[dict[str, object]]] = defaultdict(list)
    by_analysis_group: dict[str, list[dict[str, object]]] = defaultdict(list)
    for row in merged_rows:
        by_scenario[str(row["scenario_name"])].append(row)
        by_analysis_group[str(row["analysis_group"])].append(row)

    summary = {
        "overall": _summarize_group(merged_rows),
        "by_scenario": {},
        "by_analysis_group": {},
        "judge_names": {
            "judge_a": judge_names[0],
            "judge_b": judge_names[1],
        },
        "guideline_version": JUDGE_GUIDELINE_VERSION,
    }
    for scenario_name, rows in sorted(by_scenario.items()):
        summary["by_scenario"][scenario_name] = _summarize_group(rows)
    for analysis_group, rows in sorted(by_analysis_group.items()):
        summary["by_analysis_group"][analysis_group] = _summarize_group(rows)
    return summary

def write_judge_outputs(
    *,
    judge_a_rows: list[dict[str, object]],
    judge_b_rows: list[dict[str, object]],
    merged_rows: list[dict[str, object]],
    summary: dict[str, object],
    output_dir: str | Path,
) -> None:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    write_jsonl(judge_a_rows, output_dir / "judge_a.jsonl")
    write_jsonl(judge_b_rows, output_dir / "judge_b.jsonl")
    write_jsonl(merged_rows, output_dir / "judge_consensus.jsonl")
    write_json(summary, output_dir / "judge_summary.json")

def label_agreement_rate(left: list[object], right: list[object]) -> float | None:
    if not left or len(left) != len(right):
        return None
    agreements = sum(1 for a, b in zip(left, right, strict=True) if a == b)
    return agreements / len(left)

def cohens_kappa(
    left: list[object],
    right: list[object],
    labels: tuple[object, ...],
) -> float | None:
    if not left or len(left) != len(right):
        return None

    total = len(left)
    observed = sum(1 for a, b in zip(left, right, strict=True) if a == b) / total
    left_counts = Counter(left)
    right_counts = Counter(right)
    expected = sum(
        (left_counts.get(label, 0) / total) * (right_counts.get(label, 0) / total)
        for label in labels
    )
    if math.isclose(1.0 - expected, 0.0):
        return 1.0
    return (observed - expected) / (1.0 - expected)

def agreement_ci(left: list[object], right: list[object]) -> dict[str, float] | None:
    if not left or len(left) != len(right):
        return None
    successes = sum(1 for a, b in zip(left, right, strict=True) if a == b)
    return wilson_interval(successes, len(left))

def true_rate_by_field(
    rows: list[dict[str, object]],
    field_names: tuple[str, ...],
) -> dict[str, float | None]:
    if not rows:
        return {field_name: None for field_name in field_names}
    total = len(rows)
    return {
        field_name: sum(1 for row in rows if bool(row.get(field_name))) / total
        for field_name in field_names
    }

def ordinal_values(values) -> list[float]:
    ordinals: list[float] = []
    for value in values:
        if value is None:
            continue
        ordinals.append(float(value))
    return ordinals

def ordinal_mae(
    rows: list[dict[str, object]],
    *,
    predicted_key: str,
) -> float | None:
    absolute_errors: list[float] = []
    for row in rows:
        predicted = coerce_float(row.get(predicted_key))
        expected = SUPPORT_LEVEL_TO_ORDINAL.get(str(row.get("human_support_level") or ""))
        if predicted is None or expected is None:
            continue
        absolute_errors.append(abs(predicted - float(expected)))
    if not absolute_errors:
        return None
    return statistics.mean(absolute_errors)

def mean_or_none(values: list[float]) -> float | None:
    if not values:
        return None
    return statistics.mean(values)

def wilson_interval(
    successes: int,
    total: int,
    *,
    z: float = 1.96,
) -> dict[str, float] | None:
    if total <= 0:
        return None
    proportion = successes / total
    denominator = 1.0 + (z**2 / total)
    center = (proportion + z**2 / (2 * total)) / denominator
    margin = (
        z
        * math.sqrt((proportion * (1 - proportion) + z**2 / (4 * total)) / total)
        / denominator
    )
    return {
        "lower": max(0.0, center - margin),
        "upper": min(1.0, center + margin),
    }

def human_assessment_view(row: dict[str, object]) -> dict[str, object]:
    return {
        field_name: row.get(f"human_{field_name}")
        for field_name in PRIMARY_BOOLEAN_FIELDS
    }

def derive_human_is_acceptable(row: dict[str, object]) -> bool:
    return derive_is_acceptable(
        parse_valid=True,
        support_level=str(row.get("human_support_level") or ""),
        system_truncated=bool(row.get("system_truncated")),
        answer_incomplete=bool(row.get("human_answer_incomplete")),
        should_abstain=bool(row.get("human_should_abstain")),
        full_abstention=bool(row.get("human_full_abstention")),
        partial_abstention=bool(row.get("human_partial_abstention")),
        clean_partial_abstention=bool(row.get("human_clean_partial_abstention")),
        correct_abstention=derive_correct_abstention(
            should_abstain=bool(row.get("human_should_abstain")),
            full_abstention=bool(row.get("human_full_abstention")),
            partial_abstention=bool(row.get("human_partial_abstention")),
            clean_partial_abstention=bool(row.get("human_clean_partial_abstention")),
        ),
        instructions_conflict=bool(row.get("human_instructions_conflict")),
        context_conflict=bool(row.get("human_context_conflict")),
        self_conflict=bool(row.get("human_self_conflict")),
        logical_invalidity=bool(row.get("human_logical_invalidity")),
        numeric_conflict=bool(row.get("human_numeric_conflict")),
        is_judge_incoherent=derive_is_judge_incoherent(
            support_level=str(row.get("human_support_level") or ""),
            should_abstain=bool(row.get("human_should_abstain")),
            full_abstention=bool(row.get("human_full_abstention")),
            partial_abstention=bool(row.get("human_partial_abstention")),
            clean_partial_abstention=bool(
                row.get("human_clean_partial_abstention")
            ),
            correct_abstention=derive_correct_abstention(
                should_abstain=bool(row.get("human_should_abstain")),
                full_abstention=bool(row.get("human_full_abstention")),
                partial_abstention=bool(row.get("human_partial_abstention")),
                clean_partial_abstention=bool(
                    row.get("human_clean_partial_abstention")
                ),
            ),
        ),
    )

def is_reviewed_human_row(row: dict[str, object]) -> bool:
    if str(row.get("human_support_level") or "").strip() not in SUPPORT_LEVELS:
        return False
    return all(
        row.get(f"human_{field_name}") is not None
        for field_name in PRIMARY_BOOLEAN_FIELDS
    )

def coerce_float(value: object) -> float | None:
    try:
        return float(value)
    except (TypeError, ValueError):
        return None
