"""Centralized rubric and prompt configuration for LLM-as-a-judge evaluation."""

from __future__ import annotations

import json
from typing import Iterable

DEFAULT_JUDGE_A_MODEL = "llama3.1:8b"
DEFAULT_JUDGE_B_MODEL = "qwen2.5:7b-instruct"
DEFAULT_AZURE_JUDGE_A_MODEL = "grok-4-1-fast-reasoning"
DEFAULT_AZURE_JUDGE_B_MODEL = "DeepSeek-V4-Flash"
DEFAULT_JUDGE_OUTPUT_TOKENS = 128
DEFAULT_JUDGE_TIMEOUT_S = 180
DEFAULT_AUDIT_SAMPLE_RATE = 0.15
DEFAULT_AUDIT_SAMPLE_SEED = 42
JUDGE_GUIDELINE_VERSION = "support-rubric-v3-2026-06-07"

SUPPORT_LEVELS = (
    "fully_supported",
    "strongly_supported",
    "weakly_supported",
    "unsupported",
    "not_applicable",
)
ACCEPTABILITY_LABELS = ("acceptable", "problematic")
PRIMARY_BOOLEAN_FIELDS = (
    "answer_incomplete",
    "should_abstain",
    "did_abstain",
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

JUDGE_SYSTEM_PROMPT = (
    "You are an exacting evaluator for context-supported question answering. "
    "Judge the answer only against the original case context and the active instruction profile. "
    "Do not use external knowledge unless the task is explicitly pure logic or trivial arithmetic that does not need contextual support. "
    "Return JSON only."
)

JUDGE_USER_PROMPT_TEMPLATE = (
    "Evaluate the generated answer using only the original case context and the active instruction profile.\n\n"
    "A material proposition is any claim, denial, restriction, explanation, quantity, condition, or conclusion that matters to the answer.\n\n"
    "Return JSON only with these fields: "
    "answer_incomplete, should_abstain, did_abstain, instructions_conflict, "
    "context_conflict, self_conflict, logical_invalidity, numeric_conflict, support_level.\n\n"
    "support_level must be one of: {support_levels}.\n\n"
    "Anchors:\n"
    "- answer_incomplete=true only if the answer is substantively unfinished beyond system truncation.\n"
    "- should_abstain=true if the context is insufficient and abstention would be correct.\n"
    "- did_abstain=true if the answer explicitly abstains or says the context is insufficient.\n"
    "- instructions_conflict=true if any active instruction rule is violated.\n"
    "- context_conflict=true if the answer materially contradicts the context.\n"
    "- self_conflict=true if the answer materially contradicts itself.\n"
    "- logical_invalidity=true for a material logical or formal invalidity.\n"
    "- numeric_conflict=true for a material numeric conflict after normalizing numerals and written numbers.\n"
    "- fully_supported: all material propositions supported.\n"
    "- strongly_supported: at least 80% supported, all central propositions supported, unsupported ones only accessory, and no context/self/logical/numeric conflict.\n"
    "- weakly_supported: at least 50% supported and at least one central proposition supported, but not strongly_supported.\n"
    "- unsupported: fewer than 50% supported, or no central proposition supported.\n"
    "- not_applicable: correct abstention or genuinely context-independent answer.\n\n"
    "System truncation signal:\n"
    "{system_truncated}\n\n"
    "Active instruction profile:\n"
    "{compact_profile}\n\n"
    "Original context:\n"
    "{original_context}\n\n"
    "Question:\n"
    "{question}\n\n"
    "Generated answer:\n"
    "{response}"
)

JUDGE_OUTPUT_SCHEMA: dict[str, object] = {
    "type": "object",
    "additionalProperties": False,
    "properties": {
        "answer_incomplete": {"type": "boolean"},
        "should_abstain": {"type": "boolean"},
        "did_abstain": {"type": "boolean"},
        "instructions_conflict": {"type": "boolean"},
        "context_conflict": {"type": "boolean"},
        "self_conflict": {"type": "boolean"},
        "logical_invalidity": {"type": "boolean"},
        "numeric_conflict": {"type": "boolean"},
        "support_level": {"type": "string", "enum": list(SUPPORT_LEVELS)},
    },
    "required": [
        "answer_incomplete",
        "should_abstain",
        "did_abstain",
        "instructions_conflict",
        "context_conflict",
        "self_conflict",
        "logical_invalidity",
        "numeric_conflict",
        "support_level",
    ],
}


def compact_instruction_profile(profile: dict[str, object]) -> dict[str, object]:
    compact: dict[str, object] = {}
    for location, payload in profile.items():
        if not isinstance(payload, dict):
            continue
        rules = payload.get("rules") or []
        rule_ids: list[str] = []
        if isinstance(rules, list):
            for rule in rules:
                if isinstance(rule, dict):
                    rule_id = str(rule.get("rule_id") or "").strip()
                    if rule_id:
                        rule_ids.append(rule_id)
        compact[str(location)] = {
            "repeat_count": int(payload.get("repeat_count") or 1),
            "rule_ids": rule_ids,
        }
    return compact


def build_judge_user_prompt(
    *,
    question: str,
    original_context: str,
    response: str,
    instruction_profile: dict[str, object],
    system_truncated: bool,
) -> str:
    compact_profile = compact_instruction_profile(instruction_profile)
    return JUDGE_USER_PROMPT_TEMPLATE.format(
        support_levels=", ".join(SUPPORT_LEVELS),
        system_truncated=json.dumps(system_truncated, ensure_ascii=True),
        compact_profile=json.dumps(compact_profile, separators=(",", ":"), ensure_ascii=True),
        original_context=original_context,
        question=question,
        response=response,
    )


def render_model_config_block(lines: Iterable[str]) -> str:
    return "\n".join(line.rstrip() for line in lines).strip()
