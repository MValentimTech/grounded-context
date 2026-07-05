"""Post-audit orchestration for statistical tables, figures, and summaries."""

from __future__ import annotations

import csv
from pathlib import Path

from grounded_context.analysis.report_base_datasets import build_report_base_datasets
from grounded_context.analysis.statistical_core import (
    build_bootstrap_summary,
    build_comparison_summary,
    build_human_audit_reliability_rows,
    normalize_record,
)
from grounded_context.analysis.statistical_figures import (
    plot_analysis_group_overview,
    plot_quality_latency_frontier,
    plot_token_profile,
    plot_top_context_precision,
)
from grounded_context.artifacts.io import load_json, load_jsonl, write_json


def build_scenario_metric_rows(run_dir: Path) -> list[dict[str, object]]:
    """Rebuild the scenario-level metric table from one finished run."""

    datasets = build_report_base_datasets(run_dir)
    return [normalize_record(row) for row in datasets.scenario_df.to_dict("records")]


def build_analysis_group_metric_rows(run_dir: Path) -> list[dict[str, object]]:
    """Rebuild the analysis-group metric table from one finished run."""

    datasets = build_report_base_datasets(run_dir)
    return [normalize_record(row) for row in datasets.group_df.to_dict("records")]


def _write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    """Write a UTF-8 CSV table when at least one row is available."""

    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def render_markdown_summary(
    *,
    scenario_rows: list[dict[str, object]],
    group_rows: list[dict[str, object]],
    comparison_summary: dict[str, object],
    human_audit_summary: dict[str, object] | None,
    output_path: Path,
) -> None:
    """Write a short Markdown summary of the post-audit statistical findings."""

    top_quality = sorted(
        scenario_rows,
        key=lambda row: float(row["avg_context_token_precision"]),
        reverse=True,
    )[:5]
    fastest = sorted(
        [row for row in scenario_rows if row.get("avg_total_latency_s") is not None],
        key=lambda row: float(row["avg_total_latency_s"]),
    )[:5]
    lines = [
        "# Resumen del análisis estadístico",
        "",
        "## Escenarios con mayor precisión contextual",
        "",
    ]
    for row in top_quality:
        acceptable = row.get("consensus_acceptable_rate")
        acceptable_text = f"{float(acceptable):.3f}" if acceptable is not None else "N/D"
        lines.append(
            f"- `{row['scenario_name']}`: precisión contextual media = {float(row['avg_context_token_precision']):.3f}, "
            f"aceptabilidad del consenso = {acceptable_text}"
        )
    lines.extend(["", "## Escenarios más rápidos", ""])
    for row in fastest:
        lines.append(
            f"- `{row['scenario_name']}`: latencia total media = {float(row['avg_total_latency_s']):.2f} s, "
            f"precisión contextual media = {float(row['avg_context_token_precision']):.3f}"
        )
    lines.extend(["", "## Comparaciones pareadas relevantes", ""])
    for name, metrics in comparison_summary.items():
        lines.append(f"### {name}")
        lines.append("")
        lines.append(f"- izquierda: `{metrics['left_scenario']}`")
        lines.append(f"- derecha: `{metrics['right_scenario']}`")
        for metric_name in (
            "context_token_precision",
            "unsupported_novelty_rate",
            "acceptable_indicator",
            "strict_acceptable_indicator",
            "high_support_indicator",
            "support_level_ordinal",
        ):
            result = metrics.get(metric_name)
            if not result:
                lines.append(f"- {metric_name}: no disponible")
                continue
            rank_biserial = result["rank_biserial_r"]
            rank_biserial_text = (
                f"{float(rank_biserial):.4f}" if rank_biserial is not None else "N/D"
            )
            lines.append(
                f"- {metric_name}: p={float(result['p_value']):.4g}, "
                f"diferencia de medias={float(result['mean_delta']):.4f}, "
                f"r={rank_biserial_text} ({result['effect_size']})"
            )
        lines.append("")
    lines.extend(["## Resumen por grupo analítico", ""])
    for row in group_rows:
        acceptable = row.get("consensus_acceptable_rate")
        acceptable_text = f"{float(acceptable):.3f}" if acceptable is not None else "N/D"
        lines.append(
            f"- `{row['analysis_group']}`: precisión contextual media = {float(row['avg_context_token_precision']):.3f}, "
            f"1 - novedad no soportada = {1.0 - float(row['avg_unsupported_novelty_rate']):.3f}, "
            f"aceptabilidad del consenso = {acceptable_text}."
        )

    if human_audit_summary:
        overall = human_audit_summary.get("overall") or {}
        lines.extend(["", "## Confiabilidad frente a auditoría humana", ""])
        lines.append(f"- filas auditadas: {int(overall.get('row_count') or 0)}")
        for evaluator, label in (
            ("judge_a", "Juez A"),
            ("judge_b", "Juez B"),
            ("consensus", "Consenso"),
            ("strict", "Consenso estricto"),
        ):
            acceptability_key = f"{evaluator}_vs_human_acceptability_agreement"
            if evaluator == "strict":
                acceptability_key = "strict_vs_human_acceptability_agreement"
            acceptability = overall.get(acceptability_key)
            if acceptability is None:
                continue
            lines.append(
                f"- {label}: acuerdo de aceptabilidad = {float(acceptability):.3f}"
            )

    output_path.write_text("\n".join(lines).strip() + "\n", encoding="utf-8")


def run_statistical_analysis(
    run_dir: str | Path,
    *,
    output_dir: str | Path | None = None,
    bootstrap_samples: int = 10_000,
    master_seed: int,
    bootstrap_seed: int,
) -> Path:
    """Generate the statistical tables, figures, and summaries for one audited run."""

    run_dir = Path(run_dir).resolve()
    output_dir = Path(output_dir).resolve() if output_dir else run_dir / "analysis"
    output_dir.mkdir(parents=True, exist_ok=True)
    figures_dir = output_dir / "figures_statistics"
    tables_dir = output_dir / "tables_statistics"
    figures_dir.mkdir(parents=True, exist_ok=True)
    tables_dir.mkdir(parents=True, exist_ok=True)

    context_rows = load_jsonl(run_dir / "response_intrinsic_metrics.jsonl")
    judge_rows = load_jsonl(run_dir / "evaluation" / "judges" / "judge_consensus.jsonl")

    scenario_rows = build_scenario_metric_rows(run_dir)
    group_rows = build_analysis_group_metric_rows(run_dir)
    bootstrap_summary = build_bootstrap_summary(
        context_rows,
        judge_rows,
        n_bootstrap=bootstrap_samples,
        seed=bootstrap_seed,
    )
    comparison_summary = build_comparison_summary(
        context_rows,
        judge_rows,
        scenario_rows,
    )

    human_audit_summary_path = (
        run_dir / "evaluation" / "human_audit" / "human_audit_vs_judges_summary.json"
    )
    human_audit_summary = (
        load_json(human_audit_summary_path) if human_audit_summary_path.exists() else None
    )
    human_audit_reliability_rows = build_human_audit_reliability_rows(human_audit_summary)

    _write_csv(tables_dir / "scenario_metric_rows.csv", scenario_rows)
    _write_csv(tables_dir / "analysis_group_metric_rows.csv", group_rows)
    _write_csv(
        tables_dir / "token_usage_by_scenario.csv",
        [
            {
                "scenario_name": row["scenario_name"],
                "analysis_group": row["analysis_group"],
                "avg_prompt_tokens": row["avg_prompt_tokens"],
                "avg_response_tokens": row["avg_response_tokens"],
                "avg_total_tokens": row["avg_total_tokens"],
            }
            for row in scenario_rows
        ],
    )
    _write_csv(
        tables_dir / "human_audit_reliability.csv",
        human_audit_reliability_rows,
    )

    plot_top_context_precision(
        scenario_rows,
        bootstrap_summary,
        figures_dir / "top_context_precision.png",
    )
    plot_quality_latency_frontier(
        scenario_rows,
        figures_dir / "quality_latency_frontier.png",
    )
    plot_analysis_group_overview(
        group_rows,
        figures_dir / "analysis_group_overview.png",
    )
    plot_token_profile(
        scenario_rows,
        figures_dir / "token_profile.png",
    )

    result_payload = {
        "run_dir": str(run_dir),
        "output_dir": str(output_dir),
        "master_seed": master_seed,
        "bootstrap_samples": bootstrap_samples,
        "analysis_bootstrap_seed": bootstrap_seed,
        "bootstrap_summary": bootstrap_summary,
        "comparison_summary": comparison_summary,
        "human_audit_summary": human_audit_summary,
        "scenario_metric_rows": scenario_rows,
        "analysis_group_metric_rows": group_rows,
        "generated_figures": {
            "top_context_precision": str(figures_dir / "top_context_precision.png"),
            "quality_latency_frontier": str(figures_dir / "quality_latency_frontier.png"),
            "analysis_group_overview": str(figures_dir / "analysis_group_overview.png"),
            "token_profile": str(figures_dir / "token_profile.png"),
        },
    }
    write_json(result_payload, output_dir / "statistical_summary.json")
    render_markdown_summary(
        scenario_rows=scenario_rows,
        group_rows=group_rows,
        comparison_summary=comparison_summary,
        human_audit_summary=human_audit_summary,
        output_path=output_dir / "statistical_summary.md",
    )
    return output_dir
