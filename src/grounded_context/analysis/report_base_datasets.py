"""Build the scenario and judge tables reused across the final-report analysis.

This module reads one completed run and reconstructs the tabular views consumed
by the notebook, the statistical report, and the figure-specific table builders.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from grounded_context.analysis.grouping import (
    ANALYSIS_GROUP_LABELS_ES,
    ANALYSIS_GROUP_ORDER,
)
from grounded_context.artifacts.io import load_json, load_jsonl
from grounded_context.evaluation.response.intrinsic_metrics import (
    summarize_context_metric_rows,
)


_SUMMARY_VARIANT_LABELS_ES = {
    "no_struct": "Resumen global sin estructuración previa",
    "pre_struct": "Resumen global con preestructuración",
    "post_struct": "Resumen global con postestructuración",
    "pre_post_struct": "Resumen global con pre y postestructuración",
}
_SUMMARY_SCENARIO_NAME_FRAGMENTS = {
    "no_struct": "no_structured",
    "pre_struct": "pre_structured",
    "post_struct": "post_structured",
    "pre_post_struct": "pre_and_post_structured",
}
_SUMMARY_TARGET_RATIOS = (0.05, 0.10, 0.20)
_DESCRIPTIVE_SCENARIO_LABELS_ES = {
    "base_no_instruction_no_context": "Base sin instrucción ni contexto",
    "base_no_instruction": "Base sin instrucción",
    "instruction_unstructured": "Instrucción no estructurada",
    "instruction_structured": "Instrucción estructurada",
    "instruction_structured_partial_reiterated_on_bottom_user_prompt": "Reiteración parcial tras la pregunta",
    "instruction_structured_reiterated_on_top_context": "Reiteración antes del contexto",
    "instruction_structured_reiterated_on_bottom_context": "Reiteración al final del contexto",
    "instruction_structured_reiterated_on_bottom_user_prompt": "Reiteración tras la pregunta",
    "instruction_structured_instruction_duplication": "Duplicación de la instrucción",
    "instruction_structured_user_prompt_duplication": "Duplicación del prompt del usuario",
    "instruction_structured_context_duplication": "Duplicación del contexto",
    "instruction_structured_full_duplication": "Duplicación completa",
    "instruction_structured_moderate_distractors_context_on_mid": "Distractores moderados en posición media",
    "instruction_structured_full_distractors_context_on_mid": "Distractores planos en posición media",
    "instruction_structured_full_distractors_context_on_top": "Distractores planos en posición superior",
    "instruction_structured_full_distractors_context_on_bottom": "Distractores planos en posición inferior",
    "instruction_structured_full_distractors_context_on_top_and_mid": "Distractores planos en superior + media",
    "instruction_structured_full_distractors_context_on_mid_and_bottom": "Distractores planos en media + inferior",
    "instruction_structured_full_distractors_context_structured_on_mid": "Distractores estructurados en posición media",
    "instruction_structured_full_distractors_context_structured_on_top": "Distractores estructurados en posición superior",
    "instruction_structured_full_distractors_context_structured_on_bottom": "Distractores estructurados en posición inferior",
    "instruction_structured_full_distractors_context_structured_on_top_and_mid": "Distractores estructurados en superior + media",
    "instruction_structured_full_distractors_context_structured_on_mid_and_bottom": "Distractores estructurados en media + inferior",
    "instruction_structured_semantic_retrieval_hard_chunks": "Recuperación semántica por bloques",
    "instruction_structured_hybrid_retrieval_hard_chunks": "Recuperación híbrida por bloques",
    "instruction_structured_semantic_retrieval_sentence_window_neighbors": "Recuperación semántica por vecinos",
    "instruction_structured_hybrid_retrieval_sentence_window_neighbors": "Recuperación híbrida por vecinos",
    "instruction_structured_semantic_logical_graph_retrieval_1_hop": "Recuperación lógico-semántica con grafo (1 salto)",
    "instruction_structured_semantic_logical_graph_retrieval_2_hop": "Recuperación lógico-semántica con grafo (2 saltos)",
    "instruction_structured_hybrid_semantic_logical_graph_retrieval_1_hop": "RAG lógico-semántico con grafo (1 salto)",
    "instruction_structured_hybrid_semantic_logical_graph_retrieval_2_hop": "RAG lógico-semántico con grafo (2 saltos)",
}
_DESCRIPTIVE_SCENARIO_LABELS_ES.update(
    {
        (
            "instruction_structured_global_summary_"
            f"{_SUMMARY_SCENARIO_NAME_FRAGMENTS[summary_variant]}_comp_{int(round(target_ratio * 100)):02d}"
        ): f"{label} ({int(round(target_ratio * 100))}%)"
        for summary_variant, label in _SUMMARY_VARIANT_LABELS_ES.items()
        for target_ratio in _SUMMARY_TARGET_RATIOS
    }
)

_JUDGE_METRIC_COLUMNS = [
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
]


@dataclass(frozen=True)
class ReportBaseDatasets:
    """Run-level tables reused by notebook cells and post-audit analysis scripts."""

    scenario_df: pd.DataFrame
    group_df: pd.DataFrame
    best_group_df: pd.DataFrame
    judge_row_df: pd.DataFrame
    judge_scenario_df: pd.DataFrame
    judge_group_df: pd.DataFrame


def _compact_scenario_label(name: str) -> str:
    """Shorten a scenario name for dense plots and compact tables."""

    replacements = [
        ("instruction_structured_", ""),
        ("instruction_unstructured", "unstructured"),
        ("base_no_instruction_no_context", "base_no_context"),
        ("base_no_instruction", "base_no_instruction"),
        ("full_distractors_context_structured_on_", "full_distractors_structured_"),
        ("full_distractors_context_on_", "full_distractors_"),
        ("global_summary_", "summary_"),
        ("moderate_distractors_context_on_mid", "moderate_distractors_mid"),
        ("pre_and_post_structured", "pre_and_post_structured"),
        ("post_structured", "post_structured"),
        ("pre_structured", "pre_structured"),
        ("no_structured", "no_structured"),
        ("hybrid_semantic_logical_graph_retrieval", "hybrid_graph_retrieval"),
        ("semantic_logical_graph_retrieval", "semantic_graph_retrieval"),
        ("hybrid_retrieval_hard_chunks", "hybrid_hard_chunks"),
        ("hybrid_retrieval_sentence_window_neighbors", "hybrid_window_retrieval"),
        ("semantic_retrieval_sentence_window_neighbors", "semantic_window_retrieval"),
        ("semantic_retrieval_hard_chunks", "semantic_hard_chunks"),
        ("partial_reiterated_on_", "partial_reiterated_"),
        ("reiterated_on_", "reiterated_"),
        ("user_prompt_duplication", "user_prompt_dup"),
        ("context_duplication", "context_dup"),
        ("instruction_duplication", "instruction_dup"),
        ("full_duplication", "full_dup"),
        ("top_and_mid", "top_mid"),
        ("mid_and_bottom", "mid_bottom"),
    ]
    label = name
    for old, new in replacements:
        label = label.replace(old, new)
    return label


def _descriptive_scenario_label(scenario_name: str) -> str:
    """Return the presentation label used in Spanish-facing figures and tables."""

    return _DESCRIPTIVE_SCENARIO_LABELS_ES.get(
        scenario_name,
        _compact_scenario_label(scenario_name),
    )


def _mark_best_of_group(
    df: pd.DataFrame,
    metric: str = "avg_context_token_precision",
) -> pd.DataFrame:
    """Mark the strongest scenario inside each analysis group for one ranking metric."""

    ranked = df.sort_values(
        by=[metric, "avg_unsupported_novelty_rate", "avg_latency_s"],
        ascending=[False, True, True],
    ).copy()
    ranked["group_rank"] = ranked.groupby("analysis_group").cumcount() + 1
    ranked["is_best_group"] = ranked["group_rank"] == 1
    return ranked


def _judge_slice_summary(slice_df: pd.DataFrame) -> dict[str, float]:
    """Aggregate one slice of consensus rows into the judge metrics shown in reports."""

    return {
        "row_count": int(len(slice_df)),
        "consensus_high_support_rate": float(
            slice_df["consensus_support_level"].isin(["fully_supported", "strongly_supported"]).mean()
        ),
        "consensus_supported_bucket_rate": float(
            slice_df["consensus_support_level"].isin(["fully_supported", "strongly_supported"]).mean()
        ),
        "consensus_unsupported_bucket_rate": float(
            slice_df["consensus_support_level"].isin(["weakly_supported", "unsupported"]).mean()
        ),
        "consensus_abstention_bucket_rate": float(
            (slice_df["consensus_support_level"] == "not_applicable").mean()
        ),
        "consensus_acceptable_rate": float(
            slice_df["consensus_is_acceptable"].mean()
        ),
        "strict_acceptable_rate": float(
            slice_df["is_strictly_acceptable"].mean()
        ),
        "consensus_problematic_rate": float(
            (~slice_df["consensus_is_acceptable"]).mean()
        ),
        "strict_problematic_rate": float(
            (~slice_df["is_strictly_acceptable"]).mean()
        ),
        "consensus_unsupported_rate": float((slice_df["consensus_support_level"] == "unsupported").mean()),
        "consensus_not_applicable_rate": float(
            (slice_df["consensus_support_level"] == "not_applicable").mean()
        ),
        "consensus_instructions_conflict_rate": float(slice_df["consensus_instructions_conflict"].mean()),
        "consensus_context_conflict_rate": float(slice_df["consensus_context_conflict"].mean()),
        "consensus_self_conflict_rate": float(slice_df["consensus_self_conflict"].mean()),
        "consensus_logical_invalidity_rate": float(slice_df["consensus_logical_invalidity"].mean()),
        "consensus_numeric_conflict_rate": float(slice_df["consensus_numeric_conflict"].mean()),
        "consensus_any_conflict_rate": float(slice_df["consensus_any_conflict"].mean()),
        "consensus_no_conflict_rate": 1.0 - float(slice_df["consensus_any_conflict"].mean()),
        "consensus_answer_incomplete_rate": float(slice_df["consensus_answer_incomplete"].mean()),
        "consensus_should_abstain_rate": float(slice_df["should_abstain_consensus"].mean()),
        "consensus_full_abstention_rate": float(slice_df["full_abstention_consensus"].mean()),
        "consensus_partial_abstention_rate": float(
            slice_df["partial_abstention_consensus"].mean()
        ),
        "consensus_clean_partial_abstention_rate": float(
            slice_df["clean_partial_abstention_consensus"].mean()
        ),
        "correct_abstention_consensus_rate": float(
            slice_df["correct_abstention_consensus"].mean()
        ),
        "support_level_agreement_rate": float(slice_df["support_level_agreement"].mean()),
        "acceptability_agreement_rate": float(slice_df["acceptability_agreement"].mean()),
        "absolute_agreement_rate": float(slice_df["absolute_agreement"].mean()),
    }


def build_report_base_datasets(run_dir: Path) -> ReportBaseDatasets:
    """Reconstruct the scenario, group, and judge tables for one finished run."""

    run_dir = run_dir.resolve()
    run_summary = load_json(run_dir / "run.json")
    context_rows = load_jsonl(run_dir / "response_intrinsic_metrics.jsonl")
    context_summary = summarize_context_metric_rows(context_rows)

    scenario_rollups: dict[str, dict[str, int | str]] = {}
    for row in context_rows:
        scenario_name = str(row["scenario_name"])
        bucket = scenario_rollups.setdefault(
            scenario_name,
            {
                "analysis_group": str(row["analysis_group"]),
                "sum_prompt_tokens": 0,
                "sum_response_tokens": 0,
                "sum_total_tokens": 0,
            },
        )
        bucket["sum_prompt_tokens"] = int(bucket["sum_prompt_tokens"]) + int(row.get("prompt_tokens") or 0)
        bucket["sum_response_tokens"] = int(bucket["sum_response_tokens"]) + int(row.get("response_tokens") or 0)
        bucket["sum_total_tokens"] = int(bucket["sum_total_tokens"]) + int(row.get("total_tokens") or 0)

    scenario_records: list[dict[str, object]] = []
    for scenario_name, scenario_metrics in context_summary["by_scenario"].items():
        run_scenario_summary = run_summary["by_scenario"].get(scenario_name, {})
        scenario_rollup = scenario_rollups.get(scenario_name, {})
        analysis_group = str(scenario_rollup.get("analysis_group", "unknown"))
        scenario_records.append(
            {
                "scenario_name": scenario_name,
                "plot_label": _compact_scenario_label(scenario_name),
                "presentation_label": _descriptive_scenario_label(scenario_name),
                "analysis_group": analysis_group,
                "analysis_group_label": ANALYSIS_GROUP_LABELS_ES.get(analysis_group, analysis_group),
                "row_count": scenario_metrics["row_count"],
                "avg_context_token_precision": scenario_metrics["avg_context_token_precision"],
                "avg_unsupported_novelty_rate": scenario_metrics["avg_unsupported_novelty_rate"],
                "supported_cleanliness": 1.0 - scenario_metrics["avg_unsupported_novelty_rate"],
                "avg_numeric_grounding_rate": scenario_metrics["avg_numeric_grounding_rate"],
                "avg_max_clean_reference_token_f1": scenario_metrics["avg_max_clean_reference_token_f1"],
                "avg_latency_s": scenario_metrics["avg_latency_s"],
                "median_latency_s": scenario_metrics["median_latency_s"],
                "p90_latency_s": scenario_metrics["p90_latency_s"],
                "avg_prompt_tokens": scenario_metrics["avg_prompt_tokens"],
                "avg_response_tokens": scenario_metrics["avg_response_tokens"],
                "avg_total_tokens": scenario_metrics["avg_total_tokens"],
                "sum_prompt_tokens": int(scenario_rollup.get("sum_prompt_tokens", 0)),
                "sum_response_tokens": int(scenario_rollup.get("sum_response_tokens", 0)),
                "sum_total_tokens": int(scenario_rollup.get("sum_total_tokens", 0)),
                "truncation_rate": scenario_metrics["truncation_rate"],
                "completion_rate": scenario_metrics["completion_rate"],
                "avg_response_tokens_per_second": scenario_metrics["avg_response_tokens_per_second"],
                "avg_build_latency_s": run_scenario_summary.get("build_latency_s", {}).get("mean"),
                "avg_total_latency_s": run_scenario_summary.get("total_latency_s", {}).get("mean"),
            }
        )

    scenario_df = pd.DataFrame(scenario_records)
    judge_row_df = pd.DataFrame()
    judge_scenario_df = pd.DataFrame()
    judge_group_df = pd.DataFrame()

    judge_consensus_path = run_dir / "evaluation" / "judges" / "judge_consensus.jsonl"
    if judge_consensus_path.exists():
        judge_consensus_rows = load_jsonl(judge_consensus_path)

        judge_flat_rows: list[dict[str, object]] = []
        for row in judge_consensus_rows:
            consensus = row.get("consensus") or {}
            judge_flat_rows.append(
                {
                    "case_id": row["case_id"],
                    "scenario_name": row["scenario_name"],
                    "analysis_group": row["analysis_group"],
                    "consensus_support_level": row.get("consensus_support_level") or consensus.get("support_level"),
                    "consensus_is_acceptable": bool(
                        row.get("consensus_is_acceptable", consensus.get("is_acceptable"))
                    ),
                    "is_strictly_acceptable": bool(row.get("is_strictly_acceptable")),
                    "consensus_answer_incomplete": bool(consensus.get("answer_incomplete")),
                    "should_abstain_consensus": bool(
                        row.get("should_abstain_consensus", consensus.get("should_abstain"))
                    ),
                    "full_abstention_consensus": bool(
                        row.get("full_abstention_consensus", consensus.get("full_abstention"))
                    ),
                    "partial_abstention_consensus": bool(
                        row.get(
                            "partial_abstention_consensus",
                            consensus.get("partial_abstention"),
                        )
                    ),
                    "clean_partial_abstention_consensus": bool(
                        row.get(
                            "clean_partial_abstention_consensus",
                            consensus.get("clean_partial_abstention"),
                        )
                    ),
                    "correct_abstention_consensus": bool(
                        row.get(
                            "correct_abstention_consensus",
                            consensus.get("correct_abstention"),
                        )
                    ),
                    "consensus_instructions_conflict": bool(consensus.get("instructions_conflict")),
                    "consensus_context_conflict": bool(consensus.get("context_conflict")),
                    "consensus_self_conflict": bool(consensus.get("self_conflict")),
                    "consensus_logical_invalidity": bool(consensus.get("logical_invalidity")),
                    "consensus_numeric_conflict": bool(consensus.get("numeric_conflict")),
                    "support_level_agreement": bool(row.get("support_level_agreement")),
                    "acceptability_agreement": bool(row.get("acceptability_agreement")),
                    "absolute_agreement": bool(row.get("absolute_agreement")),
                }
            )

        judge_row_df = pd.DataFrame(judge_flat_rows)
        judge_row_df["consensus_any_conflict"] = judge_row_df[
            [
                "consensus_instructions_conflict",
                "consensus_context_conflict",
                "consensus_self_conflict",
                "consensus_logical_invalidity",
                "consensus_numeric_conflict",
            ]
        ].any(axis=1)

        scenario_judge_records: list[dict[str, object]] = []
        for scenario_name, scenario_slice in judge_row_df.groupby("scenario_name", sort=False):
            record = {
                "scenario_name": scenario_name,
                "analysis_group": str(scenario_slice["analysis_group"].iloc[0]),
            }
            record.update(_judge_slice_summary(scenario_slice))
            scenario_judge_records.append(record)
        judge_scenario_df = pd.DataFrame(scenario_judge_records).rename(columns={"row_count": "judge_row_count"})

        group_judge_records: list[dict[str, object]] = []
        for group_name in ANALYSIS_GROUP_ORDER:
            group_slice = judge_row_df[judge_row_df["analysis_group"] == group_name]
            if group_slice.empty:
                continue
            record = {
                "analysis_group": group_name,
                "group_label": ANALYSIS_GROUP_LABELS_ES.get(group_name, group_name),
            }
            record.update(_judge_slice_summary(group_slice))
            group_judge_records.append(record)
        judge_group_df = pd.DataFrame(group_judge_records).rename(columns={"row_count": "judge_row_count"})

    if not judge_scenario_df.empty:
        scenario_df = scenario_df.merge(judge_scenario_df, on=["scenario_name", "analysis_group"], how="left")
        inconsistent = scenario_df["judge_row_count"].notna() & (scenario_df["judge_row_count"] != scenario_df["row_count"])
        if inconsistent.any():
            mismatch_rows = scenario_df.loc[inconsistent, ["scenario_name", "row_count", "judge_row_count"]]
            raise ValueError(
                "row_count mismatch between context and judge aggregates:\n"
                f"{mismatch_rows.to_string(index=False)}"
            )
    else:
        scenario_df["judge_row_count"] = np.nan
        for column in _JUDGE_METRIC_COLUMNS:
            scenario_df[column] = np.nan

    if scenario_df["presentation_label"].duplicated().any():
        duplicated_labels = scenario_df.loc[
            scenario_df["presentation_label"].duplicated(keep=False),
            ["scenario_name", "presentation_label"],
        ]
        raise ValueError(
            "Duplicated presentation_label values found:\n"
            f"{duplicated_labels.to_string(index=False)}"
        )

    scenario_df = _mark_best_of_group(scenario_df)
    scenario_df = scenario_df.sort_values(
        by=["avg_context_token_precision", "avg_unsupported_novelty_rate"],
        ascending=[False, True],
    ).reset_index(drop=True)

    group_records: list[dict[str, object]] = []
    for group_name in ANALYSIS_GROUP_ORDER:
        group_metrics = context_summary["by_analysis_group"].get(group_name)
        if group_metrics is None:
            continue
        group_slice = scenario_df[scenario_df["analysis_group"] == group_name]
        group_records.append(
            {
                "analysis_group": group_name,
                "group_label": ANALYSIS_GROUP_LABELS_ES.get(group_name, group_name),
                "scenario_count": int(len(group_slice)),
                "avg_context_token_precision": group_metrics["avg_context_token_precision"],
                "avg_unsupported_novelty_rate": group_metrics["avg_unsupported_novelty_rate"],
                "supported_cleanliness": 1.0 - group_metrics["avg_unsupported_novelty_rate"],
                "avg_numeric_grounding_rate": group_metrics["avg_numeric_grounding_rate"],
                "avg_max_clean_reference_token_f1": group_metrics["avg_max_clean_reference_token_f1"],
                "avg_latency_s": group_metrics["avg_latency_s"],
                "avg_prompt_tokens": group_metrics["avg_prompt_tokens"],
                "avg_response_tokens": group_metrics["avg_response_tokens"],
                "avg_total_tokens": group_metrics["avg_total_tokens"],
                "sum_prompt_tokens": int(group_slice["sum_prompt_tokens"].sum()),
                "sum_response_tokens": int(group_slice["sum_response_tokens"].sum()),
                "sum_total_tokens": int(group_slice["sum_total_tokens"].sum()),
                "truncation_rate": group_metrics["truncation_rate"],
                "completion_rate": group_metrics["completion_rate"],
            }
        )

    group_df = pd.DataFrame(group_records)
    if not judge_group_df.empty:
        group_df = group_df.merge(judge_group_df.drop(columns=["group_label"]), on="analysis_group", how="left")
    else:
        for column in _JUDGE_METRIC_COLUMNS:
            group_df[column] = np.nan

    best_group_df = scenario_df[scenario_df["is_best_group"]].copy()
    best_group_df["group_label"] = best_group_df["analysis_group"].map(ANALYSIS_GROUP_LABELS_ES)
    best_group_df = best_group_df.sort_values(
        by=["avg_context_token_precision", "avg_unsupported_novelty_rate"],
        ascending=[False, True],
    ).reset_index(drop=True)

    return ReportBaseDatasets(
        scenario_df=scenario_df,
        group_df=group_df,
        best_group_df=best_group_df,
        judge_row_df=judge_row_df,
        judge_scenario_df=judge_scenario_df,
        judge_group_df=judge_group_df,
    )


def write_dataframe_csv(df: pd.DataFrame, output_path: Path) -> Path:
    """Persist one dataframe as UTF-8 CSV and return the final output path."""

    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False, encoding="utf-8")
    return output_path
