"""Canonical instruction rules and builders used by experiment scenarios."""

from __future__ import annotations

from grounded_context.scenarios.catalog import get_scenario_spec


RULE_TEXTS: dict[str, str] = {
    "careful_research_assistant": "You answer questions as a careful research assistant.",
    "use_context_when_available": "Use the supplied context when it is available.",
    "do_not_invent_when_context_available": (
        "When context is provided, do not invent supporting details that are not grounded in the provided evidence."
    ),
    "abstain_if_insufficient_context": (
        "When context is provided and remains insufficient, say so clearly."
    ),
    "keep_answer_concise_and_factual": (
        "Keep the answer concise and factual. Prefer the shortest complete answer, and avoid unnecessary background or repetition."
    ),
    "careful_research_assistant_unstructured": "You are a careful research assistant.",
    "keep_answer_concise_and_factual_unstructured": (
        "Keep the answer concise and factual. Prefer the shortest complete answer."
    ),
    "do_not_invent_when_context_available_partial": (
        "When context is provided, rely on it instead of inventing details."
    ),
    "abstain_if_insufficient_context_partial": (
        "When context is provided and remains insufficient, say so clearly."
    ),
}

STRUCTURED_SYSTEM_RULE_IDS = (
    "careful_research_assistant",
    "use_context_when_available",
    "do_not_invent_when_context_available",
    "abstain_if_insufficient_context",
    "keep_answer_concise_and_factual",
)

UNSTRUCTURED_SYSTEM_RULE_IDS = (
    "careful_research_assistant_unstructured",
    "keep_answer_concise_and_factual_unstructured",
)

PARTIAL_REITERATION_RULE_IDS = (
    "do_not_invent_when_context_available_partial",
    "abstain_if_insufficient_context_partial",
)

STRUCTURED_SYSTEM_RULES = tuple(
    RULE_TEXTS[rule_id] for rule_id in STRUCTURED_SYSTEM_RULE_IDS
)
UNSTRUCTURED_SYSTEM_RULES = tuple(
    RULE_TEXTS[rule_id] for rule_id in UNSTRUCTURED_SYSTEM_RULE_IDS
)
PARTIAL_REITERATION_RULES = tuple(
    RULE_TEXTS[rule_id] for rule_id in PARTIAL_REITERATION_RULE_IDS
)


def get_instruction_rule_ids(style: str) -> tuple[str, ...]:
    """Return the rule identifiers associated with one instruction style."""

    if style == "structured":
        return STRUCTURED_SYSTEM_RULE_IDS
    if style == "partial":
        return PARTIAL_REITERATION_RULE_IDS
    if style == "unstructured":
        return UNSTRUCTURED_SYSTEM_RULE_IDS
    if style == "none":
        return ()
    raise ValueError(f"Unsupported instruction style: {style}")


def build_structured_instruction() -> str:
    """Render one structured instruction block."""

    return "\n".join(f"- {rule}" for rule in STRUCTURED_SYSTEM_RULES)


def build_partial_instruction() -> str:
    """Render the short partial-reiteration instruction block."""

    return "\n".join(
        [
            "Important rules",
            "---------------",
            *[f"- {rule}" for rule in PARTIAL_REITERATION_RULES],
        ]
    )


def build_reiterated_instruction(style: str) -> str:
    """Render one reusable instruction block for reiteration positions."""

    if style == "structured":
        return build_structured_instruction()
    if style == "partial":
        return build_partial_instruction()
    raise ValueError(f"Unsupported instruction block style: {style}")


def build_unstructured_system_message(*, repetitions: int = 1) -> str:
    """Render the compact unstructured system instructions."""

    rendered_once = " ".join(rule.strip() for rule in UNSTRUCTURED_SYSTEM_RULES)
    return "\n\n".join(rendered_once for _ in range(max(1, repetitions)))


def build_structured_system_message(*, repetitions: int = 1) -> str:
    """Render the structured instruction block used by instruction-based scenarios."""

    rendered_once = build_structured_instruction()
    return "\n\n".join(rendered_once for _ in range(max(1, repetitions)))


def build_system_message(style: str, *, repetitions: int = 1) -> str | None:
    """Render the system message for one experiment scenario."""

    if style == "none":
        return None
    if style == "unstructured":
        return build_unstructured_system_message(repetitions=repetitions)
    if style == "structured":
        return build_structured_system_message(repetitions=repetitions)
    raise ValueError(f"Unsupported system instruction style: {style}")


def build_instruction_metadata(scenario_name: str) -> dict[str, dict[str, object]]:
    """Describe where instructions appear for one experiment scenario."""

    spec = get_scenario_spec(scenario_name)
    metadata: dict[str, dict[str, object]] = {}

    if spec.system_instruction_style != "none":
        metadata["system"] = {
            "style": spec.system_instruction_style,
            "repeat_count": spec.duplication.system_repetitions,
            "rendered_text": build_system_message(
                spec.system_instruction_style,
                repetitions=spec.duplication.system_repetitions,
            ),
            "rules": [
                {
                    "rule_id": rule_id,
                    "rule_text": RULE_TEXTS[rule_id],
                }
                for rule_id in get_instruction_rule_ids(spec.system_instruction_style)
            ],
        }

    if spec.reiteration is None:
        return metadata

    location_key = {
        "context_top": "before_context",
        "context_bottom": "between_context_and_question",
        "user_prompt_bottom": "after_question",
    }[spec.reiteration.position]
    metadata[location_key] = {
        "style": spec.reiteration.instruction_style,
        "repeat_count": 1,
        "rendered_text": build_reiterated_instruction(spec.reiteration.instruction_style),
        "rules": [
            {
                "rule_id": rule_id,
                "rule_text": RULE_TEXTS[rule_id],
            }
            for rule_id in get_instruction_rule_ids(spec.reiteration.instruction_style)
        ],
    }
    return metadata
