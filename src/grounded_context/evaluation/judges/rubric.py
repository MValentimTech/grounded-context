"""Evaluation rubric shared by judge evaluation, consensus, and human audit."""

from __future__ import annotations


JUDGE_GUIDELINE_VERSION = "support-rubric-v6-2026-07-05"

SUPPORT_LEVELS = (
    "fully_supported",
    "strongly_supported",
    "weakly_supported",
    "unsupported",
    "not_applicable",
)
HIGH_SUPPORT_LEVELS = ("fully_supported", "strongly_supported")
LOW_SUPPORT_LEVELS = ("weakly_supported", "unsupported")
PRIMARY_BOOLEAN_FIELDS = (
    "answer_incomplete",
    "should_abstain",
    "full_abstention",
    "partial_abstention",
    "clean_partial_abstention",
    "instructions_conflict",
    "context_conflict",
    "self_conflict",
    "logical_invalidity",
    "numeric_conflict",
)
PRIMARY_ASSESSMENT_FIELDS = PRIMARY_BOOLEAN_FIELDS + ("support_level",)
SUPPORT_LEVEL_TO_ORDINAL = {
    "fully_supported": 3,
    "strongly_supported": 2,
    "weakly_supported": 1,
    "unsupported": 0,
    "not_applicable": None,
}
CONSENSUS_SUPPORT_LEVEL_TO_RANK = {
    "fully_supported": 4,
    "strongly_supported": 3,
    "not_applicable": 2,
    "weakly_supported": 1,
    "unsupported": 0,
}
