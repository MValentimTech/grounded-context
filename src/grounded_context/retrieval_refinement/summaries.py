"""Summary builders for retrieval-refinement candidates and phases."""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from statistics import fmean

from grounded_context.artifacts.io import write_json
from grounded_context.execution.records import Case

from .candidates import RefinementCandidate
from .resources import ResourceCacheSummary

__all__ = [
    "build_candidate_summary",
    "build_phase_summary",
    "choose_best_parser_backend",
    "candidate_sort_key",
    "summarize_by_field",
    "summarize_group",
    "write_root_summary",
]


def _sort_float_desc(value: object) -> float:
    """Return one sortable descending value where None ranks last."""

    if value is None:
        return float("-inf")
    return float(value)


def _sort_float_asc(value: object) -> float:
    """Return one sortable ascending value where None ranks last."""

    if value is None:
        return float("inf")
    return float(value)


def _mean(rows: list[dict[str, object]], key: str) -> float | None:
    """Return the arithmetic mean for one numeric row field."""

    values = [
        float(value)
        for row in rows
        for value in [row.get(key)]
        if value is not None
    ]
    return fmean(values) if values else None


def _mean_bool(rows: list[dict[str, object]], key: str) -> float | None:
    """Return the arithmetic mean for one boolean row field."""

    values = [
        1.0 if bool(value) else 0.0
        for row in rows
        for value in [row.get(key)]
        if value is not None
    ]
    return fmean(values) if values else None


def summarize_group(rows: list[dict[str, object]]) -> dict[str, object]:
    """Summarize one group of refinement rows."""

    return {
        "row_count": len(rows),
        "avg_context_token_precision": _mean(rows, "context_token_precision"),
        "avg_context_token_f1": _mean(rows, "context_token_f1"),
        "avg_same_case_share": _mean(rows, "same_case_share"),
        "avg_foreign_case_share": _mean(rows, "foreign_case_share"),
        "own_case_hit_rate": _mean_bool(rows, "own_case_hit"),
        "avg_selected_case_count": _mean(rows, "selected_case_count"),
        "avg_selected_distinct_case_count": _mean(rows, "selected_distinct_case_count"),
        "avg_latency_s": _mean(rows, "latency_s"),
        "avg_first_hop_count": _mean(rows, "first_hop_count"),
        "avg_second_hop_count": _mean(rows, "second_hop_count"),
        "avg_third_hop_count": _mean(rows, "third_hop_count"),
    }


def summarize_by_field(
    rows: list[dict[str, object]],
    field_name: str,
) -> dict[str, dict[str, object]]:
    """Group rows by one field and summarize each group."""

    grouped: dict[str, list[dict[str, object]]] = defaultdict(list)
    for row in rows:
        field_value = row.get(field_name)
        if field_value is None:
            continue
        grouped[str(field_value)].append(row)
    return {
        field_value: summarize_group(field_rows)
        for field_value, field_rows in sorted(grouped.items())
    }


def candidate_sort_key(row: dict[str, object]) -> tuple[float, float, float, float, float]:
    """Return the ranking rule used to compare refinement candidates."""

    return (
        -_sort_float_desc(row.get("avg_context_token_f1")),
        -_sort_float_desc(row.get("avg_same_case_share")),
        -_sort_float_desc(row.get("own_case_hit_rate")),
        _sort_float_asc(row.get("avg_foreign_case_share")),
        _sort_float_asc(row.get("avg_latency_s")),
    )


def build_candidate_summary(
    *,
    candidate: RefinementCandidate,
    rows: list[dict[str, object]],
    preparation_metrics: dict[str, object] | None = None,
) -> dict[str, object]:
    """Build the aggregated summary row for one refinement candidate."""

    candidate_summary = summarize_group(rows)
    candidate_summary.update(
        {
            "candidate_id": candidate.candidate_id,
            "phase": candidate.phase,
            "scenario_names": list(candidate.scenario_names),
            "retrieval_overrides": dict(candidate.retrieval_overrides),
        }
    )
    if preparation_metrics:
        candidate_summary.update(preparation_metrics)
    return candidate_summary


def build_phase_summary(
    *,
    candidates: tuple[RefinementCandidate, ...],
    rows_by_candidate: dict[str, list[dict[str, object]]],
    summaries_by_candidate: dict[str, dict[str, object]],
    failures_by_candidate: dict[str, dict[str, object]],
) -> tuple[dict[str, object], list[dict[str, object]]]:
    """Build the flattened summary payload for one refinement phase."""

    ordered_rows: list[dict[str, object]] = []
    ordered_summaries: list[dict[str, object]] = []
    for candidate in candidates:
        ordered_rows.extend(rows_by_candidate.get(candidate.candidate_id, ()))
        candidate_summary = summaries_by_candidate.get(candidate.candidate_id)
        if candidate_summary is not None:
            ordered_summaries.append(candidate_summary)

    candidate_ranking = sorted(ordered_summaries, key=candidate_sort_key)
    phase_summary = {
        "row_count": len(ordered_rows),
        "candidate_count": len(ordered_summaries),
        "total_candidate_count": len(candidates),
        "completed_candidate_count": len(ordered_summaries),
        "remaining_candidate_count": len(candidates) - len(ordered_summaries),
        "failure_count": len(failures_by_candidate),
        "candidate_ranking": candidate_ranking,
        "by_scenario": summarize_by_field(ordered_rows, "scenario_name"),
        "by_parser_backend": summarize_by_field(ordered_rows, "sentence_parser_backend"),
        "failures": [
            failures_by_candidate[candidate.candidate_id]
            for candidate in candidates
            if candidate.candidate_id in failures_by_candidate
        ],
    }
    return phase_summary, ordered_rows


def choose_best_parser_backend(
    parser_phase_summary: dict[str, object] | None,
) -> str | None:
    """Choose the parser backend that ranks best under the current scoring rule."""

    if parser_phase_summary is None:
        return None
    parser_rows = parser_phase_summary.get("by_parser_backend") or {}
    ranked = sorted(
        (
            {"parser_backend": parser_backend, **summary}
            for parser_backend, summary in parser_rows.items()
            if parser_backend
        ),
        key=candidate_sort_key,
    )
    return ranked[0]["parser_backend"] if ranked else None


def write_root_summary(
    *,
    output_dir: Path,
    cases: list[Case],
    run_type: str,
    phase_summary: dict[str, object],
    selected_parser_backend: str | None,
    resource_cache_summary: ResourceCacheSummary,
) -> dict[str, object]:
    """Write and return the top-level summary for one refinement run."""

    summary = {
        "run_type": run_type,
        "case_count": len(cases),
        "case_ids": [case.case_id for case in cases],
        "selected_parser_backend": selected_parser_backend,
        "resource_cache": resource_cache_summary.to_payload(),
        run_type: phase_summary,
    }
    if run_type == "graph_tuning":
        best_graph_candidate = (phase_summary.get("candidate_ranking") or [None])[0]
        summary["selected_graph_candidate_id"] = (
            best_graph_candidate.get("candidate_id")
            if isinstance(best_graph_candidate, dict)
            else None
        )
    write_json(summary, output_dir / "retrieval_refinement_summary.json")
    return summary
