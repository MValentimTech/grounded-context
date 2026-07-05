"""Build figure-oriented tables from the run-level scenario summary."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from grounded_context.analysis.report_base_datasets import (
    ReportBaseDatasets,
    build_report_base_datasets,
)


_POSITION_ORDER = {
    "top": 1,
    "mid": 2,
    "bottom": 3,
    "top_mid": 4,
    "mid_bottom": 5,
}
_POSITION_LABELS = {
    "top": "Superior",
    "mid": "Media",
    "bottom": "Inferior",
    "top_mid": "Superior + media",
    "mid_bottom": "Media + inferior",
}
_INSTRUCTION_POSITION_LABELS = {
    "top_context": "Antes del contexto",
    "bottom_context": "Final del contexto",
    "bottom_user_prompt": "Tras la pregunta",
}
_INSTRUCTION_POSITION_ORDER = {
    "top_context": 0,
    "bottom_context": 1,
    "bottom_user_prompt": 2,
}
_DUPLICATION_TARGET_LABELS = {
    "instruction": "Instrucción",
    "context": "Contexto",
    "user_prompt": "Prompt del usuario",
    "full": "Duplicado completo",
}
_DUPLICATION_TARGET_ORDER = {
    "instruction": 0,
    "context": 1,
    "user_prompt": 2,
    "full": 3,
}


@dataclass(frozen=True)
class ReportFigureTables:
    """Scenario subsets already reshaped for the main final-report figures."""

    scenario_df: pd.DataFrame
    best_group_df: pd.DataFrame
    instruction_df: pd.DataFrame
    duplication_df: pd.DataFrame
    distractor_df: pd.DataFrame
    retrieval_df: pd.DataFrame


def _parse_distractor_variant(scenario_name: str) -> tuple[str | None, str | None]:
    """Decode distractor structure and placement from one scenario name."""

    if "full_distractors_context_structured_on_top_and_mid" in scenario_name:
        return "structured", "top_mid"
    if "full_distractors_context_structured_on_mid_and_bottom" in scenario_name:
        return "structured", "mid_bottom"
    if "full_distractors_context_structured_on_top" in scenario_name:
        return "structured", "top"
    if "full_distractors_context_structured_on_mid" in scenario_name:
        return "structured", "mid"
    if "full_distractors_context_structured_on_bottom" in scenario_name:
        return "structured", "bottom"
    if "full_distractors_context_on_top_and_mid" in scenario_name:
        return "plain", "top_mid"
    if "full_distractors_context_on_mid_and_bottom" in scenario_name:
        return "plain", "mid_bottom"
    if "full_distractors_context_on_top" in scenario_name:
        return "plain", "top"
    if "full_distractors_context_on_mid" in scenario_name:
        return "plain", "mid"
    if "full_distractors_context_on_bottom" in scenario_name:
        return "plain", "bottom"
    return None, None


def _parse_instruction_position_variant(
    scenario_name: str,
) -> tuple[str | None, str | None]:
    """Decode instruction repetition scope and location from one scenario name."""

    if scenario_name == "instruction_structured_reiterated_on_top_context":
        return "complete", "top_context"
    if scenario_name == "instruction_structured_reiterated_on_bottom_context":
        return "complete", "bottom_context"
    if scenario_name == "instruction_structured_reiterated_on_bottom_user_prompt":
        return "complete", "bottom_user_prompt"
    if scenario_name == "instruction_structured_partial_reiterated_on_bottom_user_prompt":
        return "partial", "bottom_user_prompt"
    return None, None


def _parse_duplication_target(scenario_name: str) -> str | None:
    """Decode which prompt block was duplicated in one scenario."""

    if scenario_name == "instruction_structured_instruction_duplication":
        return "instruction"
    if scenario_name == "instruction_structured_context_duplication":
        return "context"
    if scenario_name == "instruction_structured_user_prompt_duplication":
        return "user_prompt"
    if scenario_name == "instruction_structured_full_duplication":
        return "full"
    return None


def derive_report_figure_tables(base: ReportBaseDatasets) -> ReportFigureTables:
    """Split the scenario summary into the table slices used by the final figures."""

    scenario_df = base.scenario_df.copy()
    best_group_df = base.best_group_df.copy()

    instruction_rows: list[dict[str, object]] = []
    duplication_rows: list[dict[str, object]] = []
    distractor_rows: list[dict[str, object]] = []

    for _, row in scenario_df.iterrows():
        scenario_name = str(row["scenario_name"])

        reiteration_scope, instruction_position = _parse_instruction_position_variant(
            scenario_name
        )
        if reiteration_scope is not None and instruction_position is not None:
            instruction_rows.append(
                {
                    "scenario_name": scenario_name,
                    "presentation_label": row["presentation_label"],
                    "reiteration_scope": reiteration_scope,
                    "instruction_position": instruction_position,
                    "instruction_position_order": _INSTRUCTION_POSITION_ORDER[instruction_position],
                    "instruction_position_label": _INSTRUCTION_POSITION_LABELS[instruction_position],
                    "avg_context_token_precision": row["avg_context_token_precision"],
                    "consensus_high_support_rate": row.get("consensus_high_support_rate"),
                    "consensus_acceptable_rate": row.get("consensus_acceptable_rate"),
                    "consensus_any_conflict_rate": row.get("consensus_any_conflict_rate"),
                    "avg_prompt_tokens": row["avg_prompt_tokens"],
                    "avg_latency_s": row["avg_latency_s"],
                }
            )

        duplication_target = _parse_duplication_target(scenario_name)
        if duplication_target is not None:
            duplication_rows.append(
                {
                    "scenario_name": scenario_name,
                    "presentation_label": row["presentation_label"],
                    "duplication_target": duplication_target,
                    "duplication_target_order": _DUPLICATION_TARGET_ORDER[duplication_target],
                    "duplication_target_label": _DUPLICATION_TARGET_LABELS[duplication_target],
                    "avg_context_token_precision": row["avg_context_token_precision"],
                    "consensus_high_support_rate": row.get("consensus_high_support_rate"),
                    "consensus_acceptable_rate": row.get("consensus_acceptable_rate"),
                    "consensus_any_conflict_rate": row.get("consensus_any_conflict_rate"),
                    "avg_prompt_tokens": row["avg_prompt_tokens"],
                    "avg_latency_s": row["avg_latency_s"],
                }
            )

        structure_variant, context_position = _parse_distractor_variant(scenario_name)
        if structure_variant is None or context_position is None:
            continue
        distractor_rows.append(
            {
                "scenario_name": scenario_name,
                "plot_label": row["plot_label"],
                "presentation_label": row["presentation_label"],
                "structure_variant": structure_variant,
                "context_position": context_position,
                "context_position_order": _POSITION_ORDER[context_position],
                "context_position_label": _POSITION_LABELS[context_position],
                "avg_context_token_precision": row["avg_context_token_precision"],
                "avg_unsupported_novelty_rate": row["avg_unsupported_novelty_rate"],
                "supported_cleanliness": row["supported_cleanliness"],
                "consensus_high_support_rate": row.get("consensus_high_support_rate"),
                "consensus_acceptable_rate": row.get("consensus_acceptable_rate"),
                "consensus_any_conflict_rate": row.get("consensus_any_conflict_rate"),
                "avg_prompt_tokens": row["avg_prompt_tokens"],
                "avg_response_tokens": row["avg_response_tokens"],
                "avg_total_tokens": row["avg_total_tokens"],
                "avg_latency_s": row["avg_latency_s"],
                "truncation_rate": row["truncation_rate"],
            }
        )

    instruction_df = pd.DataFrame(instruction_rows).sort_values(
        by=["instruction_position_order", "reiteration_scope"]
    ).reset_index(drop=True)
    duplication_df = pd.DataFrame(duplication_rows).sort_values(by="duplication_target_order").reset_index(drop=True)
    distractor_df = pd.DataFrame(distractor_rows).sort_values(
        by=["structure_variant", "avg_context_token_precision", "avg_unsupported_novelty_rate"],
        ascending=[True, False, True],
    ).reset_index(drop=True)
    if not distractor_df.empty:
        distractor_df["structure_label"] = distractor_df["structure_variant"].map(
            {"plain": "Contexto plano", "structured": "Contexto estructurado"}
        )

    retrieval_df = scenario_df[
        scenario_df["analysis_group"].isin(["retrieval_standard", "retrieval_logical_semantic_graph"])
    ].copy()

    return ReportFigureTables(
        scenario_df=scenario_df,
        best_group_df=best_group_df,
        instruction_df=instruction_df,
        duplication_df=duplication_df,
        distractor_df=distractor_df,
        retrieval_df=retrieval_df,
    )


def build_report_figure_tables(run_dir: Path) -> ReportFigureTables:
    """Load one run and derive the figure tables consumed by the notebook."""

    return derive_report_figure_tables(build_report_base_datasets(run_dir))
