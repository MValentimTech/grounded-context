"""Aggregate several finished runs into one campaign-level statistical summary."""

from __future__ import annotations

import csv
import statistics
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from grounded_context.analysis.statistical_analysis import (
    build_analysis_group_metric_rows,
    build_scenario_metric_rows,
)
from grounded_context.artifacts.io import (
    DEFAULT_RESULTS_DIR,
    load_json,
    load_run_master_seed,
    write_json,
)


SCENARIO_NUMERIC_COLUMNS = (
    "row_count",
    "avg_context_token_precision",
    "avg_unsupported_novelty_rate",
    "supported_cleanliness",
    "avg_numeric_grounding_rate",
    "avg_max_clean_reference_token_f1",
    "avg_latency_s",
    "median_latency_s",
    "p90_latency_s",
    "avg_prompt_tokens",
    "avg_response_tokens",
    "avg_total_tokens",
    "sum_prompt_tokens",
    "sum_response_tokens",
    "sum_total_tokens",
    "truncation_rate",
    "completion_rate",
    "avg_response_tokens_per_second",
    "avg_build_latency_s",
    "avg_total_latency_s",
    "judge_row_count",
    "consensus_high_support_rate",
    "consensus_supported_bucket_rate",
    "consensus_unsupported_bucket_rate",
    "consensus_abstention_bucket_rate",
    "consensus_acceptable_rate",
    "strict_acceptable_rate",
    "consensus_problematic_rate",
    "strict_problematic_rate",
    "consensus_unsupported_rate",
    "consensus_not_applicable_rate",
    "consensus_instructions_conflict_rate",
    "consensus_context_conflict_rate",
    "consensus_self_conflict_rate",
    "consensus_logical_invalidity_rate",
    "consensus_numeric_conflict_rate",
    "consensus_any_conflict_rate",
    "consensus_no_conflict_rate",
    "consensus_answer_incomplete_rate",
    "consensus_should_abstain_rate",
    "consensus_full_abstention_rate",
    "consensus_partial_abstention_rate",
    "consensus_clean_partial_abstention_rate",
    "correct_abstention_consensus_rate",
    "support_level_agreement_rate",
    "acceptability_agreement_rate",
    "absolute_agreement_rate",
)
GROUP_NUMERIC_COLUMNS = (
    "scenario_count",
    "avg_context_token_precision",
    "avg_unsupported_novelty_rate",
    "supported_cleanliness",
    "avg_numeric_grounding_rate",
    "avg_max_clean_reference_token_f1",
    "avg_latency_s",
    "avg_prompt_tokens",
    "avg_response_tokens",
    "avg_total_tokens",
    "sum_prompt_tokens",
    "sum_response_tokens",
    "sum_total_tokens",
    "truncation_rate",
    "completion_rate",
    "row_count",
    "consensus_high_support_rate",
    "consensus_supported_bucket_rate",
    "consensus_unsupported_bucket_rate",
    "consensus_abstention_bucket_rate",
    "consensus_acceptable_rate",
    "strict_acceptable_rate",
    "consensus_problematic_rate",
    "strict_problematic_rate",
    "consensus_unsupported_rate",
    "consensus_not_applicable_rate",
    "consensus_instructions_conflict_rate",
    "consensus_context_conflict_rate",
    "consensus_self_conflict_rate",
    "consensus_logical_invalidity_rate",
    "consensus_numeric_conflict_rate",
    "consensus_any_conflict_rate",
    "consensus_no_conflict_rate",
    "consensus_answer_incomplete_rate",
    "consensus_should_abstain_rate",
    "consensus_full_abstention_rate",
    "consensus_partial_abstention_rate",
    "consensus_clean_partial_abstention_rate",
    "correct_abstention_consensus_rate",
    "support_level_agreement_rate",
    "acceptability_agreement_rate",
    "absolute_agreement_rate",
)
SCENARIO_GROUPING_COLUMNS = (
    "scenario_name",
    "plot_label",
    "presentation_label",
    "analysis_group",
    "analysis_group_label",
)
GROUP_GROUPING_COLUMNS = (
    "analysis_group",
    "group_label",
)


@dataclass(frozen=True)
class RunAnalysisSnapshot:
    """Scenario and group tables extracted from one finished run."""

    run_id: str
    run_dir: Path
    master_seed: int | None
    scenario_rows: tuple[dict[str, object], ...]
    group_rows: tuple[dict[str, object], ...]


def _mean(values: list[float]) -> float | None:
    if not values:
        return None
    return statistics.mean(values)


def _stdev(values: list[float]) -> float | None:
    if len(values) < 2:
        return None
    return statistics.stdev(values)


def _collect_numeric_values(
    rows: list[dict[str, object]],
    column_name: str,
) -> list[float]:
    values: list[float] = []
    for row in rows:
        value = row.get(column_name)
        if value is None:
            continue
        try:
            values.append(float(value))
        except (TypeError, ValueError):
            continue
    return values


def _copy_grouping_columns(
    source_row: dict[str, object],
    column_names: tuple[str, ...],
) -> dict[str, object]:
    return {column_name: source_row.get(column_name) for column_name in column_names}


def _rank_scenario_row(row: dict[str, object]) -> tuple[float, float, float, float]:
    mean_precision = float(row.get("avg_context_token_precision") or 0.0)
    mean_novelty = float(row.get("avg_unsupported_novelty_rate") or 1.0)
    mean_acceptability = float(row.get("consensus_acceptable_rate") or 0.0)
    mean_latency = float(row.get("avg_total_latency_s") or row.get("avg_latency_s") or 1e18)
    return (-mean_precision, mean_novelty, -mean_acceptability, mean_latency)


def _summarize_rows(
    rows: list[dict[str, object]],
    *,
    grouping_columns: tuple[str, ...],
    numeric_columns: tuple[str, ...],
) -> list[dict[str, object]]:
    grouped_rows: dict[tuple[object, ...], list[dict[str, object]]] = {}
    for row in rows:
        key = tuple(row.get(column_name) for column_name in grouping_columns)
        grouped_rows.setdefault(key, []).append(row)

    summary_rows: list[dict[str, object]] = []
    for key in sorted(grouped_rows):
        group_slice = grouped_rows[key]
        base_row = group_slice[0]
        summary_row = _copy_grouping_columns(base_row, grouping_columns)
        summary_row["run_count"] = len(group_slice)
        summary_row["run_ids"] = [str(row["run_id"]) for row in group_slice]
        summary_row["master_seeds"] = [
            int(row["master_seed"])
            for row in group_slice
            if row.get("master_seed") is not None
        ]

        for column_name in numeric_columns:
            values = _collect_numeric_values(group_slice, column_name)
            summary_row[column_name] = _mean(values)
            summary_row[f"std_{column_name}"] = _stdev(values)
            summary_row[f"min_{column_name}"] = min(values) if values else None
            summary_row[f"max_{column_name}"] = max(values) if values else None

        summary_rows.append(summary_row)

    return summary_rows


def _build_best_of_group_rows(
    scenario_summary_rows: list[dict[str, object]],
) -> list[dict[str, object]]:
    best_rows: list[dict[str, object]] = []
    rows_by_group: dict[str, list[dict[str, object]]] = {}
    for row in scenario_summary_rows:
        rows_by_group.setdefault(str(row["analysis_group"]), []).append(row)

    for group_name in sorted(rows_by_group):
        ordered = sorted(rows_by_group[group_name], key=_rank_scenario_row)
        if ordered:
            best_rows.append(ordered[0])

    return best_rows


def _write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def _render_campaign_markdown(
    *,
    snapshots: tuple[RunAnalysisSnapshot, ...],
    scenario_summary_rows: list[dict[str, object]],
    best_rows: list[dict[str, object]],
    output_path: Path,
) -> None:
    """Write a compact Markdown summary for one aggregated campaign analysis."""

    lines = [
        "# Resumen de la campaña",
        "",
        "Los valores representativos por escenario y por grupo son medias simples entre los runs completados.",
        "La dispersión se informa en las tablas CSV mediante desviación típica, mínimo y máximo.",
        "",
        "## Runs incluidos",
        "",
    ]
    for snapshot in snapshots:
        seed_text = "N/D" if snapshot.master_seed is None else str(snapshot.master_seed)
        lines.append(
            f"- `{snapshot.run_id}`: master_seed = {seed_text}, path = `{snapshot.run_dir}`"
        )

    lines.extend(["", "## Mejor escenario por grupo analítico", ""])
    for row in best_rows:
        lines.append(
            f"- `{row['analysis_group']}` -> `{row['scenario_name']}`: "
            f"precisión contextual media = {float(row['avg_context_token_precision']):.3f}, "
            f"novedad no soportada media = {float(row['avg_unsupported_novelty_rate']):.3f}, "
            f"aceptabilidad media del consenso = {float(row.get('consensus_acceptable_rate') or 0.0):.3f}"
        )

    top_rows = sorted(scenario_summary_rows, key=_rank_scenario_row)[:10]
    lines.extend(["", "## Escenarios agregados mejor posicionados", ""])
    for row in top_rows:
        std_text = row.get("std_avg_context_token_precision")
        std_rendered = "N/D" if std_text is None else f"{float(std_text):.3f}"
        lines.append(
            f"- `{row['scenario_name']}`: precisión media = {float(row['avg_context_token_precision']):.3f}, "
            f"desviación típica = {std_rendered}, runs = {int(row['run_count'])}"
        )

    output_path.write_text("\n".join(lines).strip() + "\n", encoding="utf-8")


def _default_campaign_output_dir() -> Path:
    timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    return DEFAULT_RESULTS_DIR / f"campaign-{timestamp}" / "analysis"


def build_run_analysis_snapshot(run_dir: str | Path) -> RunAnalysisSnapshot:
    """Load the finalized scenario and group summaries for one completed run."""

    resolved_run_dir = Path(run_dir).resolve()
    return RunAnalysisSnapshot(
        run_id=resolved_run_dir.name,
        run_dir=resolved_run_dir,
        master_seed=load_run_master_seed(resolved_run_dir),
        scenario_rows=tuple(build_scenario_metric_rows(resolved_run_dir)),
        group_rows=tuple(build_analysis_group_metric_rows(resolved_run_dir)),
    )


def run_campaign_analysis(
    run_dirs: tuple[str | Path, ...],
    *,
    output_dir: str | Path | None = None,
) -> Path:
    """Aggregate several finalized runs into one cross-seed campaign summary."""

    snapshots = tuple(build_run_analysis_snapshot(run_dir) for run_dir in run_dirs)
    if len(snapshots) < 2:
        raise ValueError("Campaign analysis requires at least two finalized run directories.")

    output_path = (
        Path(output_dir).resolve() if output_dir is not None else _default_campaign_output_dir().resolve()
    )
    output_path.mkdir(parents=True, exist_ok=True)
    tables_dir = output_path / "tables"
    tables_dir.mkdir(parents=True, exist_ok=True)

    seed_scenario_rows: list[dict[str, object]] = []
    seed_group_rows: list[dict[str, object]] = []
    for snapshot in snapshots:
        for row in snapshot.scenario_rows:
            seed_scenario_rows.append(
                {
                    "run_id": snapshot.run_id,
                    "master_seed": snapshot.master_seed,
                    **dict(row),
                }
            )
        for row in snapshot.group_rows:
            seed_group_rows.append(
                {
                    "run_id": snapshot.run_id,
                    "master_seed": snapshot.master_seed,
                    **dict(row),
                }
            )

    scenario_summary_rows = _summarize_rows(
        seed_scenario_rows,
        grouping_columns=SCENARIO_GROUPING_COLUMNS,
        numeric_columns=SCENARIO_NUMERIC_COLUMNS,
    )
    group_summary_rows = _summarize_rows(
        seed_group_rows,
        grouping_columns=GROUP_GROUPING_COLUMNS,
        numeric_columns=GROUP_NUMERIC_COLUMNS,
    )
    best_rows = _build_best_of_group_rows(scenario_summary_rows)

    _write_csv(tables_dir / "seed_scenario_rows.csv", seed_scenario_rows)
    _write_csv(tables_dir / "seed_analysis_group_rows.csv", seed_group_rows)
    _write_csv(tables_dir / "campaign_scenario_summary.csv", scenario_summary_rows)
    _write_csv(tables_dir / "campaign_analysis_group_summary.csv", group_summary_rows)
    _write_csv(tables_dir / "campaign_best_of_group.csv", best_rows)

    payload = {
        "output_dir": str(output_path),
        "representative_value_rule": "mean_across_completed_runs",
        "run_manifest": [
            {
                "run_id": snapshot.run_id,
                "run_dir": str(snapshot.run_dir),
                "master_seed": snapshot.master_seed,
            }
            for snapshot in snapshots
        ],
        "scenario_summary_rows": scenario_summary_rows,
        "analysis_group_summary_rows": group_summary_rows,
        "best_of_group_rows": best_rows,
    }
    write_json(payload, output_path / "campaign_summary.json")
    _render_campaign_markdown(
        snapshots=snapshots,
        scenario_summary_rows=scenario_summary_rows,
        best_rows=best_rows,
        output_path=output_path / "campaign_summary.md",
    )
    return output_path
