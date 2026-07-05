"""Parse and validate structured JSON responses produced by the judges."""

from __future__ import annotations

import json

from grounded_context.evaluation.judges.rubric import PRIMARY_BOOLEAN_FIELDS, SUPPORT_LEVELS


def _extract_json_payload(raw_text: str) -> dict[str, object] | None:
    start = raw_text.find("{")
    end = raw_text.rfind("}")
    if start < 0 or end < start:
        return None
    try:
        payload = json.loads(raw_text[start : end + 1])
    except json.JSONDecodeError:
        return None
    return payload if isinstance(payload, dict) else None


def _invalid_judgment(parse_error: str) -> dict[str, object]:
    return {
        "parse_valid": False,
        "parse_error": parse_error,
        "answer_incomplete": True,
        "should_abstain": False,
        "full_abstention": False,
        "partial_abstention": False,
        "clean_partial_abstention": False,
        "instructions_conflict": False,
        "context_conflict": False,
        "self_conflict": False,
        "logical_invalidity": False,
        "numeric_conflict": False,
        "support_level": "unsupported",
    }


def parse_judge_response(raw_text: str) -> dict[str, object]:
    """Normalize one judge JSON response into the row schema used downstream."""

    payload = _extract_json_payload(raw_text)
    if payload is None:
        return _invalid_judgment("invalid_json")

    support_level = str(payload.get("support_level") or "").strip()
    if support_level not in SUPPORT_LEVELS:
        return _invalid_judgment("invalid_support_level")

    parsed = {
        "parse_valid": True,
        "parse_error": None,
        "support_level": support_level,
    }
    for field_name in PRIMARY_BOOLEAN_FIELDS:
        value = payload.get(field_name)
        if not isinstance(value, bool):
            return _invalid_judgment(f"invalid_{field_name}")
        parsed[field_name] = value
    return parsed
