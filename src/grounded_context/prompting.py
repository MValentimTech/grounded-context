"""Prompt assembly helpers used by the local smoke test."""

from __future__ import annotations

from dataclasses import dataclass


SYSTEM_RULES = (
    "You answer questions as a careful research assistant.",
    "Use the supplied context when it is available.",
    "When context is provided, do not invent supporting details that are not grounded in the provided evidence.",
    "When context is provided and remains insufficient, say so clearly.",
    "Keep the answer concise and factual.",
)


@dataclass(frozen=True)
class PromptInput:
    """Input used to build a single structured chat request."""

    question: str
    context: str | None = None


def build_system_message() -> str:
    """Create the shared system instruction block."""

    return "\n".join(f"- {rule}" for rule in SYSTEM_RULES)


def build_user_message(prompt_input: PromptInput) -> str:
    """Create the user message with explicit section boundaries."""

    blocks: list[str] = []

    if prompt_input.context:
        context = prompt_input.context.strip()
        if context:
            blocks.extend(
                [
                    "Context",
                    "-------",
                    context,
                    "",
                ]
            )

    blocks.extend(
        [
            "Question",
            "--------",
            prompt_input.question.strip(),
        ]
    )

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
