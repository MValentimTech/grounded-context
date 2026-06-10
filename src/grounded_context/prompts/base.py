"""Prompt assembly helpers used by the local smoke test."""

from __future__ import annotations

from dataclasses import dataclass


SYSTEM_RULES = (
    "You answer questions as a careful research assistant.",
    "Use the supplied context when it is available.",
    "When context is provided, do not invent supporting details that are not grounded in the provided evidence.",
    "When context is provided and remains insufficient, say so clearly.",
    "Keep the answer concise and factual. Prefer the shortest complete answer, and avoid unnecessary background or repetition.",
)

PARTIAL_REITERATION_RULES = (
    "When context is provided, rely on it instead of inventing details.",
    "When context is provided and remains insufficient, say so clearly.",
)


@dataclass(frozen=True)
class PromptInput:
    """Input used to build a single structured chat request."""

    question: str
    context: str | None = None


def build_system_message() -> str:
    """Create the shared system instruction block."""

    return "\n".join(f"- {rule}" for rule in SYSTEM_RULES)


def build_partial_reiteration_block() -> str:
    """Create the short reiterated rule block used by one prompt variant."""

    return "\n".join(
        [
            "Important rules",
            "---------------",
            *[f"- {rule}" for rule in PARTIAL_REITERATION_RULES],
        ]
    )


def build_titled_block(title: str, content: str) -> str:
    """Create a titled text block with a matching underline."""

    normalized = content.strip()
    return "\n".join([title, "-" * len(title), normalized])


def build_context_block(context: str | None) -> str | None:
    if not context:
        return None

    normalized = context.strip()
    if not normalized:
        return None

    return build_titled_block("Context", normalized)


def build_question_block(question: str) -> str:
    return build_titled_block("Question", question.strip())


def build_user_message(prompt_input: PromptInput) -> str:
    """Create the user message with explicit section boundaries."""

    blocks: list[str] = []
    context_block = build_context_block(prompt_input.context)
    if context_block:
        blocks.extend([context_block, ""])

    blocks.append(build_question_block(prompt_input.question))

    return "\n".join(blocks)


def build_chat_messages(
    prompt_input: PromptInput, *, disable_thinking: bool = False
) -> list[dict[str, str]]:
    """Build a minimal chat payload for the local model."""

    user_message = build_user_message(prompt_input)
    if disable_thinking:
        user_message = f"{user_message}\n\n/no_think"

    return [
        {"role": "system", "content": build_system_message()},
        {"role": "user", "content": user_message},
    ]
