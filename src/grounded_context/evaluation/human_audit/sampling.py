"""Build deterministic human-audit samples from merged judge outputs."""

from __future__ import annotations

import math
import random

from grounded_context.config.experiment import DEFAULT_AUDIT_SAMPLE_RATE
from grounded_context.evaluation.judges.rubric import JUDGE_GUIDELINE_VERSION
from grounded_context.evaluation.response.intrinsic_metrics import classify_case_category


def _audit_case_category(row: dict[str, object]) -> str:
    metadata = dict(row.get("metadata") or {})
    if metadata:
        return classify_case_category(metadata)
    return "unknown_case_category"


def _audit_stratum_key(row: dict[str, object]) -> tuple[str, bool, str, str]:
    return (
        str(row["analysis_group"]),
        bool(row.get("absolute_agreement")),
        str(
            row.get(
                "consensus_support_level",
                row.get("consensus", {}).get("support_level"),
            )
            or "unknown_support_level"
        ),
        _audit_case_category(row),
    )


def _build_human_audit_row(
    row: dict[str, object],
    stratum_key: tuple[str, bool, str, str],
) -> dict[str, object]:
    analysis_group, absolute_agreement, stratum_support_level, case_category = stratum_key
    context_text = row.get("original_context")
    consensus_acceptability = row.get(
        "consensus_is_acceptable",
        row["consensus"].get("is_acceptable"),
    )
    return {
        "case_id": row["case_id"],
        "scenario_name": row["scenario_name"],
        "analysis_group": analysis_group,
        "benchmark": row.get("benchmark"),
        "question": row.get("question"),
        "original_context": context_text,
        "response": row.get("response"),
        "instruction_profile": row.get("instruction_profile", {}),
        "metadata": row.get("metadata", {}),
        "guideline_version": JUDGE_GUIDELINE_VERSION,
        "system_truncated": row.get("system_truncated"),
        "case_category": case_category,
        "audit_stratum_analysis_group": analysis_group,
        "audit_stratum_absolute_agreement": absolute_agreement,
        "audit_stratum_support_level": stratum_support_level,
        "audit_stratum_case_category": case_category,
        "judge_a_model": row["judge_a"].get("judge_model"),
        "judge_a_parse_valid": row["judge_a"].get("parse_valid"),
        "judge_a_parse_error": row["judge_a"].get("parse_error"),
        "judge_a_answer_incomplete": row["judge_a"].get("answer_incomplete"),
        "judge_a_should_abstain": row["judge_a"].get("should_abstain"),
        "judge_a_full_abstention": row["judge_a"].get("full_abstention"),
        "judge_a_partial_abstention": row["judge_a"].get("partial_abstention"),
        "judge_a_clean_partial_abstention": row["judge_a"].get(
            "clean_partial_abstention"
        ),
        "judge_a_correct_abstention": row["judge_a"].get("correct_abstention"),
        "judge_a_is_judge_incoherent": row["judge_a"].get("is_judge_incoherent"),
        "judge_a_instructions_conflict": row["judge_a"].get("instructions_conflict"),
        "judge_a_context_conflict": row["judge_a"].get("context_conflict"),
        "judge_a_self_conflict": row["judge_a"].get("self_conflict"),
        "judge_a_logical_invalidity": row["judge_a"].get("logical_invalidity"),
        "judge_a_numeric_conflict": row["judge_a"].get("numeric_conflict"),
        "judge_a_support_level": row["judge_a"].get("support_level"),
        "judge_a_support_level_ordinal": row["judge_a"].get("support_level_ordinal"),
        "judge_a_is_acceptable": row["judge_a"].get("is_acceptable"),
        "judge_b_model": row["judge_b"].get("judge_model"),
        "judge_b_parse_valid": row["judge_b"].get("parse_valid"),
        "judge_b_parse_error": row["judge_b"].get("parse_error"),
        "judge_b_answer_incomplete": row["judge_b"].get("answer_incomplete"),
        "judge_b_should_abstain": row["judge_b"].get("should_abstain"),
        "judge_b_full_abstention": row["judge_b"].get("full_abstention"),
        "judge_b_partial_abstention": row["judge_b"].get("partial_abstention"),
        "judge_b_clean_partial_abstention": row["judge_b"].get(
            "clean_partial_abstention"
        ),
        "judge_b_correct_abstention": row["judge_b"].get("correct_abstention"),
        "judge_b_is_judge_incoherent": row["judge_b"].get("is_judge_incoherent"),
        "judge_b_instructions_conflict": row["judge_b"].get("instructions_conflict"),
        "judge_b_context_conflict": row["judge_b"].get("context_conflict"),
        "judge_b_self_conflict": row["judge_b"].get("self_conflict"),
        "judge_b_logical_invalidity": row["judge_b"].get("logical_invalidity"),
        "judge_b_numeric_conflict": row["judge_b"].get("numeric_conflict"),
        "judge_b_support_level": row["judge_b"].get("support_level"),
        "judge_b_support_level_ordinal": row["judge_b"].get("support_level_ordinal"),
        "judge_b_is_acceptable": row["judge_b"].get("is_acceptable"),
        "should_abstain_consensus": row.get(
            "should_abstain_consensus",
            row["consensus"].get("should_abstain"),
        ),
        "full_abstention_consensus": row.get(
            "full_abstention_consensus",
            row["consensus"].get("full_abstention"),
        ),
        "partial_abstention_consensus": row.get(
            "partial_abstention_consensus",
            row["consensus"].get("partial_abstention"),
        ),
        "clean_partial_abstention_consensus": row.get(
            "clean_partial_abstention_consensus",
            row["consensus"].get("clean_partial_abstention"),
        ),
        "correct_abstention_consensus": row.get(
            "correct_abstention_consensus",
            row["consensus"].get("correct_abstention"),
        ),
        "consensus_support_level": row.get(
            "consensus_support_level",
            row["consensus"].get("support_level"),
        ),
        "consensus_support_level_ordinal": row.get(
            "consensus_support_level_ordinal",
            row["consensus"].get("support_level_ordinal"),
        ),
        "consensus_is_acceptable": consensus_acceptability,
        "is_strictly_acceptable": row.get("is_strictly_acceptable"),
        "support_level_agreement": row.get("support_level_agreement"),
        "acceptability_agreement": row.get("acceptability_agreement"),
        "absolute_agreement": row.get("absolute_agreement"),
        "human_answer_incomplete": None,
        "human_should_abstain": None,
        "human_full_abstention": None,
        "human_partial_abstention": None,
        "human_clean_partial_abstention": None,
        "human_instructions_conflict": None,
        "human_context_conflict": None,
        "human_self_conflict": None,
        "human_logical_invalidity": None,
        "human_numeric_conflict": None,
        "human_support_level": None,
        "human_notes": "",
    }


def prepare_human_audit_sample(
    merged_rows: list[dict[str, object]],
    *,
    sample_rate: float = DEFAULT_AUDIT_SAMPLE_RATE,
    seed: int,
) -> list[dict[str, object]]:
    """Build a stratified human-audit sample from merged judge rows."""

    if not 0.0 <= sample_rate <= 1.0:
        raise ValueError("sample_rate must stay between 0.0 and 1.0.")

    rng = random.Random(seed)
    if not merged_rows or sample_rate == 0.0:
        return []

    target_size = min(len(merged_rows), math.ceil(len(merged_rows) * sample_rate))
    strata: dict[tuple[str, bool, str, str], list[dict[str, object]]] = {}
    for row in merged_rows:
        stratum_key = _audit_stratum_key(row)
        strata.setdefault(stratum_key, []).append(row)

    ordered_keys = sorted(strata)
    rng.shuffle(ordered_keys)
    for rows in strata.values():
        rng.shuffle(rows)

    sampled_rows: list[dict[str, object]] = []
    seen_keys: set[tuple[str, str]] = set()
    while len(sampled_rows) < target_size:
        made_progress = False
        for stratum_key in ordered_keys:
            rows = strata[stratum_key]
            if not rows:
                continue
            row = rows.pop()
            key = (str(row["case_id"]), str(row["scenario_name"]))
            if key in seen_keys:
                continue
            seen_keys.add(key)
            sampled_rows.append(_build_human_audit_row(row, stratum_key))
            made_progress = True
            if len(sampled_rows) >= target_size:
                break
        if not made_progress:
            break

    return sampled_rows

