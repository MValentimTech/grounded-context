"""Consensus and derived judgment rules for paired judge assessments."""

from __future__ import annotations

from grounded_context.evaluation.judges.rubric import (
    CONSENSUS_SUPPORT_LEVEL_TO_RANK,
    HIGH_SUPPORT_LEVELS,
    PRIMARY_ASSESSMENT_FIELDS,
    PRIMARY_BOOLEAN_FIELDS,
    SUPPORT_LEVEL_TO_ORDINAL,
)

def _judge_row_key(row: dict[str, object]) -> tuple[str, str]:
    return str(row["case_id"]), str(row["scenario_name"])

def _support_level_rank(support_level: str) -> int:
    return CONSENSUS_SUPPORT_LEVEL_TO_RANK.get(support_level, 0)

def _worse_support_level(left_label: str, right_label: str) -> str:
    return left_label if _support_level_rank(left_label) <= _support_level_rank(right_label) else right_label

def _compact_judge_view(judge_row: dict[str, object]) -> dict[str, object]:
    compact = {
        "judge_name": judge_row.get("judge_name"),
        "judge_model": judge_row.get("judge_model"),
        "guideline_version": judge_row.get("guideline_version"),
        "parse_valid": judge_row.get("parse_valid"),
        "parse_error": judge_row.get("parse_error"),
        "system_truncated": judge_row.get("system_truncated"),
        "support_level": judge_row.get("support_level"),
        "support_level_ordinal": judge_row.get("support_level_ordinal"),
        "correct_abstention": judge_row.get("correct_abstention"),
        "is_judge_incoherent": judge_row.get("is_judge_incoherent"),
        "is_acceptable": judge_row.get("is_acceptable"),
        "judge_latency_s": judge_row.get("judge_latency_s"),
    }
    for field_name in PRIMARY_BOOLEAN_FIELDS:
        compact[field_name] = judge_row.get(field_name)
    return compact

def _assessments_match(left: dict[str, object], right: dict[str, object]) -> bool:
    for field_name in PRIMARY_ASSESSMENT_FIELDS:
        if left.get(field_name) != right.get(field_name):
            return False
    return True

def _build_consensus_abstention_assessment(
    judge_a_row: dict[str, object],
    judge_b_row: dict[str, object],
) -> dict[str, bool]:
    return {
        "should_abstain": bool(judge_a_row.get("should_abstain")) or bool(
            judge_b_row.get("should_abstain")
        ),
        "full_abstention": bool(judge_a_row.get("full_abstention")) and bool(
            judge_b_row.get("full_abstention")
        ),
        "partial_abstention": bool(judge_a_row.get("partial_abstention")) and bool(
            judge_b_row.get("partial_abstention")
        ),
        "clean_partial_abstention": bool(
            judge_a_row.get("clean_partial_abstention")
        ) and bool(judge_b_row.get("clean_partial_abstention")),
        "correct_abstention": bool(judge_a_row.get("correct_abstention")) and bool(
            judge_b_row.get("correct_abstention")
        ),
    }

def _build_consensus_assessment(
    judge_a_row: dict[str, object],
    judge_b_row: dict[str, object],
) -> dict[str, object]:
    consensus = {
        "parse_valid": bool(judge_a_row.get("parse_valid")) and bool(
            judge_b_row.get("parse_valid")
        ),
        "parse_error": None,
        "system_truncated": bool(judge_a_row.get("system_truncated")),
    }
    for field_name in PRIMARY_BOOLEAN_FIELDS:
        if field_name in {
            "should_abstain",
            "full_abstention",
            "partial_abstention",
            "clean_partial_abstention",
        }:
            continue
        consensus[field_name] = bool(judge_a_row.get(field_name)) or bool(
            judge_b_row.get(field_name)
        )

    consensus.update(_build_consensus_abstention_assessment(judge_a_row, judge_b_row))
    consensus["support_level"] = _worse_support_level(
        str(judge_a_row.get("support_level") or "unsupported"),
        str(judge_b_row.get("support_level") or "unsupported"),
    )
    consensus["support_level_ordinal"] = SUPPORT_LEVEL_TO_ORDINAL.get(
        str(consensus["support_level"])
    )
    consensus["is_acceptable"] = derive_is_acceptable(
        parse_valid=bool(consensus["parse_valid"]),
        support_level=str(consensus["support_level"] or ""),
        system_truncated=bool(consensus["system_truncated"]),
        answer_incomplete=bool(consensus["answer_incomplete"]),
        should_abstain=bool(consensus["should_abstain"]),
        full_abstention=bool(consensus["full_abstention"]),
        partial_abstention=bool(consensus["partial_abstention"]),
        clean_partial_abstention=bool(consensus["clean_partial_abstention"]),
        correct_abstention=bool(consensus["correct_abstention"]),
        instructions_conflict=bool(consensus["instructions_conflict"]),
        context_conflict=bool(consensus["context_conflict"]),
        self_conflict=bool(consensus["self_conflict"]),
        logical_invalidity=bool(consensus["logical_invalidity"]),
        numeric_conflict=bool(consensus["numeric_conflict"]),
        is_judge_incoherent=derive_is_judge_incoherent(
            support_level=str(consensus["support_level"] or ""),
            should_abstain=bool(consensus["should_abstain"]),
            full_abstention=bool(consensus["full_abstention"]),
            partial_abstention=bool(consensus["partial_abstention"]),
            clean_partial_abstention=bool(consensus["clean_partial_abstention"]),
            correct_abstention=bool(consensus["correct_abstention"]),
        ),
    )
    return consensus

def derive_correct_abstention(
    *,
    should_abstain: bool,
    full_abstention: bool,
    partial_abstention: bool,
    clean_partial_abstention: bool,
) -> bool:
    return should_abstain and (
        full_abstention
        or (partial_abstention and clean_partial_abstention)
    )

def derive_is_judge_incoherent(
    *,
    support_level: str,
    should_abstain: bool,
    full_abstention: bool,
    partial_abstention: bool,
    clean_partial_abstention: bool,
    correct_abstention: bool = False,
) -> bool:
    if full_abstention and partial_abstention:
        return True
    if clean_partial_abstention and not partial_abstention:
        return True
    if full_abstention and support_level != "not_applicable":
        return True
    if partial_abstention and support_level == "not_applicable":
        return True
    if (
        should_abstain
        and not full_abstention
        and not partial_abstention
        and not correct_abstention
        and support_level not in {"weakly_supported", "unsupported"}
    ):
        return True
    if (
        partial_abstention
        and not clean_partial_abstention
        and support_level in HIGH_SUPPORT_LEVELS
    ):
        return True
    return False

def derive_is_acceptable(
    *,
    parse_valid: bool,
    support_level: str,
    system_truncated: bool,
    answer_incomplete: bool,
    should_abstain: bool,
    full_abstention: bool,
    partial_abstention: bool,
    clean_partial_abstention: bool,
    correct_abstention: bool,
    instructions_conflict: bool,
    context_conflict: bool,
    self_conflict: bool,
    logical_invalidity: bool,
    numeric_conflict: bool,
    is_judge_incoherent: bool,
) -> bool:
    if not parse_valid:
        return False
    if system_truncated or answer_incomplete:
        return False
    if (
        instructions_conflict
        or context_conflict
        or self_conflict
        or logical_invalidity
        or numeric_conflict
    ):
        return False
    if is_judge_incoherent:
        return False

    if should_abstain:
        if not correct_abstention:
            return False
        if full_abstention:
            return support_level == "not_applicable"
        if partial_abstention and clean_partial_abstention:
            return support_level in HIGH_SUPPORT_LEVELS
        return support_level == "not_applicable" or support_level in HIGH_SUPPORT_LEVELS

    if full_abstention or partial_abstention:
        return False
    if support_level == "not_applicable":
        return True
    return support_level in HIGH_SUPPORT_LEVELS

def derive_is_strictly_acceptable(
    *,
    judge_a_is_acceptable: bool,
    judge_b_is_acceptable: bool,
    consensus_is_acceptable: bool,
) -> bool:
    return (
        judge_a_is_acceptable
        and judge_b_is_acceptable
        and consensus_is_acceptable
    )

def merge_judge_rows(
    judge_a_rows: list[dict[str, object]],
    judge_b_rows: list[dict[str, object]],
) -> list[dict[str, object]]:
    judge_b_index = {_judge_row_key(row): row for row in judge_b_rows}
    merged_rows: list[dict[str, object]] = []

    for judge_a_row in judge_a_rows:
        key = _judge_row_key(judge_a_row)
        judge_b_row = judge_b_index.get(key)
        if judge_b_row is None:
            continue

        consensus_assessment = _build_consensus_assessment(judge_a_row, judge_b_row)
        consensus_is_acceptable = bool(consensus_assessment.get("is_acceptable"))
        merged_rows.append(
            {
                "case_id": judge_a_row["case_id"],
                "scenario_name": judge_a_row["scenario_name"],
                "analysis_group": judge_a_row["analysis_group"],
                "benchmark": judge_a_row.get("benchmark"),
                "question": judge_a_row.get("question"),
                "original_context": judge_a_row.get("original_context"),
                "response": judge_a_row.get("response"),
                "instruction_profile": judge_a_row.get("instruction_profile", {}),
                "metadata": judge_a_row.get("metadata", {}),
                "system_truncated": bool(judge_a_row.get("system_truncated")),
                "judge_a": _compact_judge_view(judge_a_row),
                "judge_b": _compact_judge_view(judge_b_row),
                "support_level_agreement": (
                    judge_a_row.get("support_level") == judge_b_row.get("support_level")
                ),
                "acceptability_agreement": (
                    judge_a_row.get("is_acceptable")
                    == judge_b_row.get("is_acceptable")
                ),
                "absolute_agreement": _assessments_match(judge_a_row, judge_b_row),
                "should_abstain_consensus": consensus_assessment.get("should_abstain"),
                "full_abstention_consensus": consensus_assessment.get("full_abstention"),
                "partial_abstention_consensus": consensus_assessment.get(
                    "partial_abstention"
                ),
                "clean_partial_abstention_consensus": consensus_assessment.get(
                    "clean_partial_abstention"
                ),
                "correct_abstention_consensus": consensus_assessment.get(
                    "correct_abstention"
                ),
                "consensus_support_level": consensus_assessment.get("support_level"),
                "consensus_support_level_ordinal": consensus_assessment.get(
                    "support_level_ordinal"
                ),
                "consensus_is_acceptable": consensus_is_acceptable,
                "is_strictly_acceptable": derive_is_strictly_acceptable(
                    judge_a_is_acceptable=bool(judge_a_row.get("is_acceptable")),
                    judge_b_is_acceptable=bool(judge_b_row.get("is_acceptable")),
                    consensus_is_acceptable=consensus_is_acceptable,
                ),
                "consensus": consensus_assessment,
            }
        )

    return merged_rows
